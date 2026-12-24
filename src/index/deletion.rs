//! Deletion policies (Lucene's `IndexDeletionPolicy` family): which commit points
//! survive file cleanup.
//!
//! The writer calls a policy with every on-disk commit at open and after each commit;
//! policies mark commits with [`IndexCommit::delete`], and the writer then removes the
//! files of deleted commits.

use crate::codec::store::{In, Out};
use crate::error::{Error, Result, corrupt};
use crate::index::codec_util::{check_header, verify_checksum, write_footer, write_header};
use crate::index::commit::IndexCommit;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

/// Decides which commit points survive file cleanup (Lucene's `IndexDeletionPolicy`).
///
/// Commits arrive oldest first, newest last: [`Self::on_init`] runs with every on-disk
/// commit at writer open, [`Self::on_commit`] after each commit. Mark a commit with
/// [`IndexCommit::delete`] to have its files removed at the next cleanup; the newest
/// commit is always written to disk and must not be deleted before a newer one exists.
pub trait IndexDeletionPolicy: Send + Sync {
    /// Called once when a writer opens the index.
    fn on_init(&self, commits: &[IndexCommit]);
    /// Called after every commit.
    fn on_commit(&self, commits: &[IndexCommit]);
}

/// Keeps only the newest commit — the default policy (Lucene's
/// `KeepOnlyLastCommitDeletionPolicy`).
#[derive(Clone, Copy, Debug, Default)]
pub struct KeepOnlyLastCommitDeletionPolicy;

impl IndexDeletionPolicy for KeepOnlyLastCommitDeletionPolicy {
    fn on_init(&self, commits: &[IndexCommit]) {
        self.on_commit(commits);
    }

    fn on_commit(&self, commits: &[IndexCommit]) {
        for commit in commits.iter().rev().skip(1) {
            commit.delete();
        }
    }
}

#[derive(Debug, Default)]
struct SnapshotState {
    /// Generation -> hold count.
    ref_counts: BTreeMap<u64, usize>,
    /// The commit point of every snapshotted generation.
    commits: BTreeMap<u64, IndexCommit>,
    /// The newest commit seen (the target of [`SnapshotDeletionPolicy::snapshot`]).
    last: Option<IndexCommit>,
    init_called: bool,
}

impl SnapshotState {
    /// Delegates to `primary` over throwaway copies, carrying over deletions of
    /// non-snapshotted commits only (Lucene's `SnapshotCommitPoint` suppression).
    fn delegate(
        &mut self,
        primary: &Arc<dyn IndexDeletionPolicy>,
        phase: fn(&dyn IndexDeletionPolicy, &[IndexCommit]),
        commits: &[IndexCommit],
    ) {
        let shadows: Vec<IndexCommit> = commits.iter().map(IndexCommit::shadow).collect();
        phase(primary.as_ref(), &shadows);
        for (real, shadow) in commits.iter().zip(&shadows) {
            if shadow.is_deleted() && !self.ref_counts.contains_key(&real.generation()) {
                real.delete();
            }
        }
        for commit in commits {
            if self.ref_counts.contains_key(&commit.generation()) {
                self.commits.insert(commit.generation(), commit.clone());
            }
        }
        self.last = commits.last().cloned();
    }
}

fn call_init(policy: &dyn IndexDeletionPolicy, commits: &[IndexCommit]) {
    policy.on_init(commits);
}

fn call_commit(policy: &dyn IndexDeletionPolicy, commits: &[IndexCommit]) {
    policy.on_commit(commits);
}

/// Wraps a primary policy and protects snapshotted commits from deletion (Lucene's
/// `SnapshotDeletionPolicy`).
///
/// `snapshot` refcounts the latest commit; its files survive every cleanup until each
/// hold is [`SnapshotDeletionPolicy::release`]d. Snapshots are in-memory by design
/// (Lucene's default): they end with this object, and a writer opened later without
/// them will clean their files. Use [`PersistentSnapshotDeletionPolicy`] when snapshots
/// must survive a reopen.
pub struct SnapshotDeletionPolicy {
    primary: Arc<dyn IndexDeletionPolicy>,
    state: Mutex<SnapshotState>,
}

impl SnapshotDeletionPolicy {
    /// Wraps `primary` (the policy that decides among the non-snapshotted commits).
    pub fn new(primary: Arc<dyn IndexDeletionPolicy>) -> Self {
        Self {
            primary,
            state: Mutex::new(SnapshotState::default()),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, SnapshotState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Snapshots the latest commit and returns it, adding one hold.
    ///
    /// # Errors
    /// [`Error::IllegalArgument`] if this instance is not configured on a writer, or the
    /// index has no commit yet.
    pub fn snapshot(&self) -> Result<IndexCommit> {
        let commit = {
            let mut state = self.state();
            if !state.init_called {
                return Err(Error::IllegalArgument(
                    "this instance is not used by an IndexWriter; configure it with \
                     IndexWriterConfig::index_deletion_policy"
                        .into(),
                ));
            }
            let Some(last) = state.last.clone() else {
                return Err(Error::IllegalArgument("no index commit to snapshot".into()));
            };
            let holds = state.ref_counts.entry(last.generation()).or_insert(0);
            *holds = holds.saturating_add(1);
            state.commits.insert(last.generation(), last.clone());
            last
        };
        Ok(commit)
    }

    /// Releases one hold of a snapshot.
    ///
    /// # Errors
    /// [`Error::IllegalArgument`] if the generation is not currently snapshotted or this
    /// instance is not configured on a writer.
    pub fn release(&self, commit: &IndexCommit) -> Result<()> {
        self.release_generation(commit.generation())
    }

    /// Releases one hold of the snapshot at `generation`.
    ///
    /// # Errors
    /// As for [`SnapshotDeletionPolicy::release`].
    pub fn release_generation(&self, generation: u64) -> Result<()> {
        {
            let mut state = self.state();
            if !state.init_called {
                return Err(Error::IllegalArgument(
                    "this instance is not used by an IndexWriter; configure it with \
                     IndexWriterConfig::index_deletion_policy"
                        .into(),
                ));
            }
            let Some(holds) = state.ref_counts.get_mut(&generation) else {
                return Err(Error::IllegalArgument(format!(
                    "commit gen={generation} is not currently snapshotted"
                )));
            };
            *holds = holds.saturating_sub(1);
            if *holds == 0 {
                state.ref_counts.remove(&generation);
                state.commits.remove(&generation);
            }
        }
        Ok(())
    }

    /// Every commit currently held by at least one snapshot, oldest first.
    #[must_use]
    pub fn get_snapshots(&self) -> Vec<IndexCommit> {
        self.state().commits.values().cloned().collect()
    }

    /// How many snapshot holds are outstanding.
    #[must_use]
    pub fn get_snapshot_count(&self) -> usize {
        self.state().ref_counts.values().sum()
    }

    /// The snapshotted commit at `generation`, if any hold covers it.
    #[must_use]
    pub fn index_commit(&self, generation: u64) -> Option<IndexCommit> {
        self.state().commits.get(&generation).cloned()
    }
}

impl IndexDeletionPolicy for SnapshotDeletionPolicy {
    fn on_init(&self, commits: &[IndexCommit]) {
        let mut state = self.state();
        state.init_called = true;
        state.delegate(&self.primary, call_init, commits);
    }

    fn on_commit(&self, commits: &[IndexCommit]) {
        let mut state = self.state();
        state.delegate(&self.primary, call_commit, commits);
    }
}

const SNAPSHOTS_PREFIX: &str = "snapshots_";
const SNAPSHOTS_CODEC: &str = "LuceneRsSnapshots";

/// A [`SnapshotDeletionPolicy`] that persists its refcounts into the index directory
/// (Lucene's `PersistentSnapshotDeletionPolicy`).
///
/// Snapshots survive the writer: a reopened writer configured with a policy over the
/// same directory reloads them and keeps the pinned commits' files.
pub struct PersistentSnapshotDeletionPolicy {
    inner: SnapshotDeletionPolicy,
    dir: PathBuf,
    next_write_generation: AtomicU64,
}

impl PersistentSnapshotDeletionPolicy {
    /// Loads any prior snapshots from `dir` (and adopts a fresh one otherwise).
    ///
    /// # Errors
    /// [`Error::Corrupt`] if the newest `snapshots_N` file cannot be read, I/O errors.
    pub fn new(primary: Arc<dyn IndexDeletionPolicy>, dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let inner = SnapshotDeletionPolicy::new(primary);
        let mut newest: Option<u64> = None;
        for entry in fs::read_dir(&dir)? {
            let name = entry?.file_name();
            let Some(g) = name
                .to_string_lossy()
                .strip_prefix(SNAPSHOTS_PREFIX)
                .and_then(|g| g.parse::<u64>().ok())
            else {
                continue;
            };
            newest = Some(newest.map_or(g, |n: u64| n.max(g)));
        }
        let next = newest.map_or(1, |g| g.saturating_add(1));
        if let Some(g) = newest {
            let file = format!("{SNAPSHOTS_PREFIX}{g}");
            let data = fs::read(dir.join(&file))?;
            verify_checksum(&data, &file)?;
            let start = check_header(&data, SNAPSHOTS_CODEC, 1, &file)?;
            let mut input = In::new(&data, start);
            let count = input.read_vint();
            let mut loaded = BTreeMap::new();
            for _ in 0..count {
                let generation = input.read_vlong();
                let holds = usize::try_from(input.read_vint()).unwrap_or(0);
                if holds > 0 {
                    loaded.insert(generation, holds);
                }
            }
            if input.read_vlong() != 0 {
                return Err(corrupt(format!("{file}: trailing snapshot data")));
            }
            inner.state().ref_counts = loaded;
        }
        Ok(Self {
            inner,
            dir,
            next_write_generation: AtomicU64::new(next),
        })
    }

    /// Snapshots the latest commit and persists the refcounts.
    ///
    /// # Errors
    /// As for [`SnapshotDeletionPolicy::snapshot`], plus I/O errors while persisting.
    pub fn snapshot(&self) -> Result<IndexCommit> {
        let commit = self.inner.snapshot()?;
        self.persist()?;
        Ok(commit)
    }

    /// Releases one hold of a snapshot and persists the refcounts.
    ///
    /// # Errors
    /// As for [`SnapshotDeletionPolicy::release`], plus I/O errors while persisting.
    pub fn release(&self, commit: &IndexCommit) -> Result<()> {
        self.inner.release(commit)?;
        self.persist()?;
        Ok(())
    }

    /// As for [`SnapshotDeletionPolicy::get_snapshots`].
    #[must_use]
    pub fn get_snapshots(&self) -> Vec<IndexCommit> {
        self.inner.get_snapshots()
    }

    /// As for [`SnapshotDeletionPolicy::get_snapshot_count`].
    #[must_use]
    pub fn get_snapshot_count(&self) -> usize {
        self.inner.get_snapshot_count()
    }

    /// As for [`SnapshotDeletionPolicy::index_commit`].
    #[must_use]
    pub fn index_commit(&self, generation: u64) -> Option<IndexCommit> {
        self.inner.index_commit(generation)
    }

    /// The file the last snapshot save wrote (Lucene's `getLastSaveFile`), if any.
    #[must_use]
    pub fn last_save_file(&self) -> Option<String> {
        let n = self.next_write_generation.load(AtomicOrdering::Relaxed);
        (n > 1).then(|| format!("{SNAPSHOTS_PREFIX}{}", n.saturating_sub(1)))
    }

    fn persist(&self) -> Result<()> {
        let snapshots = self.inner.get_snapshots();
        let holds: BTreeMap<u64, usize> = self.inner.state().ref_counts.clone();
        let generation = self
            .next_write_generation
            .fetch_add(1, AtomicOrdering::Relaxed);
        let mut out = Out::new();
        write_header(&mut out, SNAPSHOTS_CODEC, 1);
        out.write_vint(u32::try_from(snapshots.len()).unwrap_or(u32::MAX));
        for commit in &snapshots {
            out.write_vlong(commit.generation());
            let count =
                u32::try_from(holds.get(&commit.generation()).copied().unwrap_or(1)).unwrap_or(1);
            out.write_vint(count.max(1));
        }
        out.write_vlong(0); // reserved terminator (also guards against truncated reads)
        write_footer(&mut out);
        let file = format!("{SNAPSHOTS_PREFIX}{generation}");
        fs::write(self.dir.join(&file), &out.buf)?;
        // only the newest save file stays (Lucene removes the older ones)
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with(SNAPSHOTS_PREFIX) && name != file {
                    let _ = fs::remove_file(self.dir.join(name.as_ref()));
                }
            }
        }
        Ok(())
    }
}

impl IndexDeletionPolicy for PersistentSnapshotDeletionPolicy {
    fn on_init(&self, commits: &[IndexCommit]) {
        self.inner.on_init(commits);
    }

    fn on_commit(&self, commits: &[IndexCommit]) {
        self.inner.on_commit(commits);
    }
}
