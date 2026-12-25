//! `IndexWriter`: adds, updates and deletes documents, flushes segments, merges, commits.

use crate::analysis::{Analyzer, StandardAnalyzer};
use crate::codec::postings_reader::NO_MORE_DOCS;
use crate::document::Document;
use crate::error::{Error, Result};
use crate::index::Term;
use crate::index::buffer::DocumentsBuffer;
use crate::index::commit::{
    PREFIX, SegmentCommitInfo, SegmentInfos, sync_dir, sync_file, write_unsynced,
};
use crate::index::field_infos::FieldInfos;
use crate::index::live_docs::LiveDocs;
use crate::index::live_docs::SoftDeletes;
use crate::index::merge::merge_segments;
use crate::index::segment::{SegmentReader, live_docs_file};
use crate::num::usize_from;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

const WRITE_LOCK: &str = "write.lock";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenMode {
    /// Start a new, empty index (an existing one is replaced on the next commit).
    Create,
    /// Append to the existing index, or create one.
    CreateOrAppend,
}

#[derive(Clone)]
pub struct IndexWriterConfig {
    pub analyzer: Arc<dyn Analyzer>,
    /// Flush a segment once buffered documents use about this many megabytes.
    pub ram_buffer_size_mb: u32,
    /// Also flush after this many buffered documents.
    pub max_buffered_docs: Option<u32>,
    pub merge_policy: crate::index::merge::MergePolicy,
    pub open_mode: OpenMode,
    /// Deletes mark documents (Lucene's `_soft_deletes`) instead of removing them from
    /// live docs; soft-deleted docs stay recoverable per the retention policy.
    pub soft_deletes: bool,
    /// What a merge does with soft-deleted documents.
    pub soft_retention: SoftDeletesPolicy,
    /// The index sort (Lucene's `IndexSortConfig`): every segment this writer produces
    /// stores its documents in this order.
    pub index_sort: Option<Vec<crate::search::SortField>>,
    /// Which commits survive file cleanup (Lucene's `IndexDeletionPolicy`). The default
    /// keeps only the newest commit; wrap a `SnapshotDeletionPolicy` to pin commits.
    pub index_deletion_policy: Arc<dyn crate::index::deletion::IndexDeletionPolicy>,
    /// A specific commit to open from (Lucene's `IndexWriterConfig.setIndexCommit`);
    /// `None` opens the latest. Only valid with `OpenMode::CreateOrAppend`.
    pub index_commit: Option<crate::index::commit::IndexCommit>,
    /// User data carried into the next commit (Lucene's live commit data).
    pub commit_user_data: std::collections::BTreeMap<String, String>,
    /// Which on-disk format this writer produces (native by default; the Apache
    /// Lucene 10.6.1 formats are under construction — see
    /// [`crate::index::lucene_writer`]).
    pub write_format: crate::index::lucene_writer::WriteFormat,
}

/// What a merge does with soft-deleted documents (Lucene's retention policy).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SoftDeletesPolicy {
    /// Carries soft-deleted documents (still marked) into merged segments — they stay
    /// recoverable until hard-removed.
    #[default]
    Retain,
    /// Physically drops soft-deleted documents at merge, like hard deletes.
    Drop,
}

impl Default for IndexWriterConfig {
    fn default() -> Self {
        Self {
            analyzer: Arc::new(StandardAnalyzer::new()),
            ram_buffer_size_mb: 64,
            max_buffered_docs: None,
            merge_policy: crate::index::merge::MergePolicy::default(),
            open_mode: OpenMode::CreateOrAppend,
            soft_deletes: false,
            soft_retention: SoftDeletesPolicy::default(),
            index_sort: None,
            index_deletion_policy: Arc::new(
                crate::index::deletion::KeepOnlyLastCommitDeletionPolicy,
            ),
            index_commit: None,
            commit_user_data: std::collections::BTreeMap::new(),
            write_format: crate::index::lucene_writer::WriteFormat::Native,
        }
    }
}

impl IndexWriterConfig {
    pub fn new(analyzer: impl Analyzer + 'static) -> Self {
        Self {
            analyzer: Arc::new(analyzer),
            ..Self::default()
        }
    }
    #[must_use]
    pub const fn ram_buffer_size_mb(mut self, mb: u32) -> Self {
        self.ram_buffer_size_mb = mb;
        self
    }
    #[must_use]
    pub fn max_buffered_docs(mut self, n: u32) -> Self {
        self.max_buffered_docs = Some(n.max(1));
        self
    }
    #[must_use]
    pub const fn merge_policy(mut self, p: crate::index::merge::MergePolicy) -> Self {
        self.merge_policy = p;
        self
    }
    #[must_use]
    pub const fn open_mode(mut self, m: OpenMode) -> Self {
        self.open_mode = m;
        self
    }
    /// Enables soft deletes: deletes mark documents instead of removing them from live
    /// docs; soft-deleted documents stay recoverable per the retention policy.
    #[must_use]
    pub const fn soft_deletes(mut self, enable: bool) -> Self {
        self.soft_deletes = enable;
        self
    }
    /// Sets what a merge does with soft-deleted documents.
    #[must_use]
    pub const fn soft_retention(mut self, policy: SoftDeletesPolicy) -> Self {
        self.soft_retention = policy;
        self
    }
    /// Sets the index sort: every segment stores its documents in this order (Lucene's
    /// `IndexWriterConfig::setIndexSort`). Documents missing a sort field sort first.
    ///
    /// # Errors
    /// [`Error::IllegalArgument`] for an empty sort.
    pub fn index_sort(mut self, fields: Vec<crate::search::SortField>) -> Result<Self> {
        if fields.is_empty() {
            return Err(Error::IllegalArgument(
                "index sort needs at least one field".into(),
            ));
        }
        self.index_sort = Some(fields);
        Ok(self)
    }
    /// Sets the deletion policy that decides which commits survive cleanup (Lucene's
    /// `IndexWriterConfig.setIndexDeletionPolicy`). Keep a handle on the concrete policy
    /// (e.g. [`SnapshotDeletionPolicy`](crate::index::SnapshotDeletionPolicy)) to call
    /// its methods.
    #[must_use]
    pub fn index_deletion_policy(
        mut self,
        policy: Arc<dyn crate::index::deletion::IndexDeletionPolicy>,
    ) -> Self {
        self.index_deletion_policy = policy;
        self
    }
    /// Opens the writer from a specific commit instead of the latest one (Lucene's
    /// `IndexWriterConfig.setIndexCommit`); requires `OpenMode::CreateOrAppend`.
    #[must_use]
    pub fn index_commit(mut self, commit: crate::index::commit::IndexCommit) -> Self {
        self.index_commit = Some(commit);
        self
    }
    /// Sets the user data carried into the next commit (Lucene's live commit data);
    /// readable afterwards via [`IndexCommit::user_data`](crate::index::IndexCommit).
    #[must_use]
    pub fn commit_user_data(mut self, data: std::collections::BTreeMap<String, String>) -> Self {
        self.commit_user_data = data;
        self
    }
    /// Selects the on-disk format this writer produces (Lucene's
    /// `IndexWriterConfig` codec choice). The native formats remain the default.
    #[must_use]
    pub const fn write_format(mut self, format: crate::index::lucene_writer::WriteFormat) -> Self {
        self.write_format = format;
        self
    }
}

/// The writer's mutable state, mutex-guarded so [`IndexWriter`] is callable from
/// concurrent indexing threads. Document processing does NOT touch this lock: each
/// indexing thread appends to its own [`ThreadBuffer`] (Lucene's
/// `DocumentsWriterPerThread`) and only flushes take the state lock briefly.
struct WriterState {
    infos: SegmentInfos,
    /// Shared field schema: every flushed segment's fields merge in here, so
    /// `load_field_infos` and merges see the union.
    field_infos: FieldInfos,
    /// (term, doc watermark, segment bound, visible segments): applied on the next
    /// flush. `Some(seg)` binds the delete to the first `watermark` docs of that
    /// segment (a per-thread buffer's own segment); `None` covers exactly the segments
    /// that existed when the delete was issued (the snapshot), never segments flushed
    /// afterwards — later docs are covered by their own buffers' bound copies.
    pending_deletes: Vec<(Term, u32, Option<String>, Vec<String>)>,
    readers: HashMap<String, Arc<SegmentReader>>,
    live: HashMap<String, LiveDocs>,
    dirty_live: HashSet<String>,
    /// Soft-delete marks per segment (soft-deletes-enabled writers only).
    soft: HashMap<String, crate::index::live_docs::SoftDeletes>,
    dirty_soft: HashSet<String>,
    /// Segment names written since the last commit (flush or merge) — `commit` fsyncs
    /// their files before publishing `segments_N` (Lucene's prepareCommit semantics).
    pending_segments: Vec<String>,
    /// Per field: whether a COMMITTED segment already declares its doc values
    /// multi-valued. A later promotion (a document carrying a second value)
    /// would change the field's `.fnm` type across segments — Lucene fixes a
    /// field's doc-values type for the whole index, so it is rejected.
    committed_dv_multi: HashMap<u32, bool>,
    /// `.liv` files written since the last commit; synced with `pending_segments`.
    pending_liv: Vec<String>,
    /// Every on-disk commit point, oldest first, with the deletion policy's flags
    /// (Lucene's `IndexFileDeleter` commit points): cleanup keeps the files of commits
    /// that are not deleted.
    commits: Vec<crate::index::commit::IndexCommit>,
    /// The files of each segment written by THIS writer session (Lucene-format
    /// segments enumerate their files explicitly).
    segment_files: HashMap<String, Vec<String>>,
    /// User data carried into the next commit (Lucene's live commit data).
    commit_user_data: std::collections::BTreeMap<String, String>,
    changed: bool,
}

/// One indexing thread's segment builder (Lucene's `DocumentsWriterPerThread`): document
/// processing appends here under this buffer's OWN lock, so concurrent threads never
/// contend. Carries the thread's field-schema copy (segments are self-describing in
/// `.si`, so per-thread field numbers are consistent) and the deletes that were issued
/// while this buffer held docs — a delete must not reach documents added after it.
struct ThreadBuffer {
    buffer: DocumentsBuffer,
    field_infos: Option<FieldInfos>,
    /// (term, number of docs buffered here when the delete was issued)
    pending_deletes: Vec<(Term, u32)>,
}

/// Writes an index in a directory.
///
/// One writer per directory at a time (enforced with an OS lock on `write.lock`); the
/// writer is thread-safe — concurrent [`IndexWriter::add_document`] calls append to
/// per-thread buffers and never contend on shared state. Changes become visible to
/// other processes after [`IndexWriter::commit`]; in-process readers see flushed state
/// via [`IndexWriter::get_reader`]. Dropping a writer without committing discards
/// uncommitted changes.
pub struct IndexWriter {
    dir: PathBuf,
    config: IndexWriterConfig,
    state: Mutex<WriterState>,
    /// Registered per-thread buffers; flush drains all of them. The registry lock is
    /// taken only on thread registration and at flush.
    buffers: Mutex<HashMap<thread::ThreadId, Arc<Mutex<ThreadBuffer>>>>,
    _lock: File,
}

impl IndexWriter {
    #![allow(
        clippy::missing_panics_doc, // every lock below recovers with map_err
        // the state guard intentionally spans the whole method (all mutation is
        // serialized behind it)
        clippy::significant_drop_tightening
    )]

    /// Opens (or creates) the index in `dir` for writing.
    ///
    /// # Errors
    /// [`Error::LockObtainFailed`] if another writer holds the lock, I/O errors, or
    /// [`Error::Corrupt`] if the existing commit cannot be read.
    #[allow(clippy::too_many_lines)] // open validates, parses, restores soft gens
    pub fn open(dir: impl AsRef<Path>, config: IndexWriterConfig) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join(WRITE_LOCK))?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => {
                return Err(Error::LockObtainFailed(format!(
                    "{} is locked by another IndexWriter",
                    dir.display()
                )));
            }
            Err(fs::TryLockError::Error(e)) => return Err(e.into()),
        }
        if config.index_commit.is_some() && config.open_mode == OpenMode::Create {
            return Err(Error::IllegalArgument(
                "opening from an index_commit requires OpenMode::CreateOrAppend".into(),
            ));
        }
        let (infos, changed) = match (SegmentInfos::latest_generation(&dir)?, config.open_mode) {
            (Some(g), OpenMode::CreateOrAppend) => {
                let infos = match &config.index_commit {
                    // open from the configured commit point, not the latest one
                    Some(commit) if commit.generation() != g => commit.infos()?,
                    _ => SegmentInfos::read(&dir, g)?,
                };
                (infos, false)
            }
            (Some(g), OpenMode::Create) => {
                let old = SegmentInfos::read(&dir, g)?;
                (
                    SegmentInfos {
                        generation: g,
                        counter: old.counter,
                        next_del_gen: old.next_del_gen,
                        segments: vec![],
                        user_data: old.user_data,
                    },
                    true,
                )
            }
            (None, _) => (SegmentInfos::default(), true),
        };
        if config.index_sort.as_ref().is_some_and(Vec::is_empty) {
            return Err(Error::IllegalArgument(
                "index sort needs at least one field".into(),
            ));
        }
        let commit_user_data = config.commit_user_data.clone();
        let w = Self {
            dir,
            config,
            state: Mutex::new(WriterState {
                infos,
                field_infos: FieldInfos::default(),
                pending_deletes: Vec::new(),
                readers: HashMap::new(),
                live: HashMap::new(),
                dirty_live: HashSet::new(),
                soft: HashMap::new(),
                dirty_soft: HashSet::new(),
                pending_segments: Vec::new(),
                committed_dv_multi: HashMap::new(),
                pending_liv: Vec::new(),
                commits: Vec::new(),
                segment_files: HashMap::new(),
                commit_user_data,
                changed,
            }),
            buffers: Mutex::new(HashMap::new()),
            _lock: lock,
        };
        w.load_field_infos()?;
        {
            let mut state = w
                .state
                .lock()
                .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
            let numbers: Vec<(u32, bool)> = state
                .field_infos
                .iter()
                .map(|f| (f.number, f.dv_multi))
                .collect();
            for (number, multi) in numbers {
                state.committed_dv_multi.insert(number, multi);
            }
        }
        {
            let mut state = w
                .state
                .lock()
                .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
            // every on-disk commit point becomes a policy-managed commit (Lucene's
            // IndexFileDeleter + onInit); cleanup then honors the policy's flags
            let mut max_del_gen = 0u64;
            for g in crate::index::commit::all_commit_generations(&w.dir)? {
                // the exact per-segment file lists live in the commit point:
                // the segment's base files ride its .si, the commit-specific
                // deletions and updates its segments_N entry — restore both so
                // cleanup keeps exactly what each commit references (the
                // in-memory lists of the current session take precedence)
                let mut written = std::collections::HashMap::new();
                let mut max_soft_gen = 0u64;
                if let Ok(lucene) = crate::index::lucene::read_segments_n(&w.dir, g) {
                    for s in &lucene.segments {
                        let mut files = crate::index::lucene::read_si_files(&w.dir, &s.name)
                            .unwrap_or_default();
                        for f in &s.files {
                            if !files.contains(f) {
                                files.push(f.clone());
                            }
                        }
                        max_del_gen = max_del_gen.max(u64::try_from(s.del_gen).unwrap_or(0));
                        max_soft_gen = max_soft_gen.max(
                            crate::index::segment::soft_del_gen_from_files(&s.name, &files),
                        );
                        written.insert(s.name.clone(), files);
                    }
                }
                let mut infos = SegmentInfos::read(&w.dir, g)?;
                for s in &mut infos.segments {
                    // the in-memory infos gain the restore-worthy file lists and
                    // the commit-referenced soft-delete generation
                    if let Some(files) = written.get(&s.name) {
                        s.files = files.clone();
                        s.soft_del_gen =
                            crate::index::segment::soft_del_gen_from_files(&s.name, files);
                    }
                }
                state
                    .commits
                    .push(crate::index::commit::IndexCommit::from_infos_with(
                        &w.dir, g, &infos, &written,
                    ));
                for (name, files) in written {
                    state.segment_files.entry(name).or_insert(files);
                }
                let _ = max_soft_gen;
            }
            // retained commits may reference deletion generations above the
            // newest segments list: never reuse one
            state.infos.next_del_gen = state.infos.next_del_gen.max(max_del_gen);
            w.config.index_deletion_policy.on_init(&state.commits);
            Self::delete_unreferenced_files(&state, &w.dir, w.config.write_format)?;
        }
        Ok(w)
    }

    fn load_field_infos(&self) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        let segments: Vec<SegmentCommitInfo> = state.infos.segments.clone();
        for seg in &segments {
            let r = Self::reader(&self.dir, &mut state.readers, seg)?;
            for f in r.field_infos().iter() {
                state.field_infos.insert(f.clone())?;
            }
        }
        Ok(())
    }

    #[must_use]
    pub const fn config(&self) -> &IndexWriterConfig {
        &self.config
    }

    /// Sets the user data carried into the NEXT commit (Lucene's
    /// `setLiveCommitData`); readable afterwards via
    /// [`IndexCommit::user_data`](crate::index::IndexCommit).
    pub fn set_commit_user_data(&self, data: std::collections::BTreeMap<String, String>) {
        if let Ok(mut state) = self.state.lock() {
            state.commit_user_data = data;
        }
    }

    /// The user data the next commit will carry (Lucene's `getLiveCommitData`).
    ///
    /// # Errors
    /// [`Error::Corrupt`] if the writer state is poisoned.
    pub fn commit_user_data(&self) -> Result<std::collections::BTreeMap<String, String>> {
        let state = self
            .state
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        Ok(state.commit_user_data.clone())
    }

    /// Removes files that no commit point references (Lucene's
    /// `deleteUnusedFiles`): leftover temporary files and files of commits the deletion
    /// policy has marked deleted. Runs automatically after every commit and at open.
    ///
    /// # Errors
    /// I/O errors while listing or removing files.
    pub fn delete_unused_files(&self) -> Result<()> {
        let state = self
            .state
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        Self::delete_unreferenced_files(&state, &self.dir, self.config.write_format)
    }

    /// Closes the writer WITHOUT committing, discarding everything since the last commit
    /// (Lucene's `rollback`): buffered documents, pending deletes, flushed-but-
    /// uncommitted segments and merges are dropped, their files removed, and the write
    /// lock released. The index is left exactly as [`IndexWriter::commit`] last left it.
    ///
    /// # Errors
    /// I/O errors while restoring the last commit or cleaning files.
    pub fn rollback(self) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        let reg = self
            .buffers
            .lock()
            .map_err(|_| Error::Corrupt("buffer registry poisoned".into()))?;
        let (infos, _) = match SegmentInfos::latest_generation(&self.dir)? {
            Some(g) => (SegmentInfos::read(&self.dir, g)?, false),
            None => (SegmentInfos::default(), true),
        };
        state.infos = infos;
        state.readers.clear();
        state.live.clear();
        state.dirty_live.clear();
        state.soft.clear();
        state.dirty_soft.clear();
        state.pending_deletes.clear();
        state.pending_segments.clear();
        state.pending_liv.clear();
        state.changed = false;
        for buf in reg.values() {
            if let Ok(mut tb) = buf.lock() {
                tb.buffer = DocumentsBuffer::new();
                tb.pending_deletes.clear();
            }
        }
        Self::delete_unreferenced_files(&state, &self.dir, self.config.write_format)?;
        drop(state);
        drop(reg);
        Ok(())
    }

    /// Live documents, including buffered ones (buffered deletes are not yet applied).
    #[must_use]
    pub fn num_docs(&self) -> u64 {
        let mut buffered = 0u64;
        if let Ok(reg) = self.buffers.lock() {
            for buf in reg.values() {
                if let Ok(tb) = buf.lock() {
                    buffered = buffered.saturating_add(u64::from(tb.buffer.max_doc));
                }
            }
        }
        if let Ok(state) = self.state.lock() {
            return state.infos.num_docs().saturating_add(buffered);
        }
        buffered // poisoned writer: report the buffered fallback
    }

    /// The calling thread's buffer, registered on first use. The hot path takes only
    /// the registry lock (a lookup) and the buffer's own lock — never the state lock.
    /// Lock order note: the state lock must never be taken while holding the registry
    /// lock (flush takes state first, then the registry).
    fn thread_buffer(&self) -> Result<Arc<Mutex<ThreadBuffer>>> {
        let id = thread::current().id();
        if let Ok(reg) = self.buffers.lock()
            && let Some(existing) = reg.get(&id)
        {
            return Ok(Arc::clone(existing));
        }
        let base = self
            .state
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?
            .field_infos
            .clone();
        let mut reg = self
            .buffers
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        Ok(Arc::clone(reg.entry(id).or_insert_with(|| {
            Arc::new(Mutex::new(ThreadBuffer {
                buffer: DocumentsBuffer::new(),
                field_infos: Some(base),
                pending_deletes: Vec::new(),
            }))
        })))
    }

    /// Drains one thread buffer into its own segment (if it holds docs), binding its
    /// local deletes to that segment and committing the buffer's field schema to the
    /// shared one. The state lock is held by the caller; the buffer lock is taken here,
    /// never the other way around.
    fn flush_one_buffer(
        state: &mut WriterState,
        dir: &Path,
        tb: &Arc<Mutex<ThreadBuffer>>,
        index_sort: Option<&[crate::search::SortField]>,
        write_format: crate::index::lucene_writer::WriteFormat,
    ) -> Result<()> {
        let Ok(mut b) = tb.lock() else {
            return Err(Error::Corrupt("thread buffer poisoned".into()));
        };
        let infos = b
            .field_infos
            .take()
            .unwrap_or_else(|| state.field_infos.clone());
        if b.buffer.is_empty() {
            b.field_infos = Some(infos);
            return Ok(());
        }
        let name = state.infos.new_segment_name();
        let buffer = std::mem::replace(&mut b.buffer, DocumentsBuffer::new());
        if write_format == crate::index::lucene_writer::WriteFormat::Lucene104 {
            // Lucene104 mode: native state stays in sync by name/max_doc only
            let id = crate::index::lucene_writer::segment_id(&name);
            let max_doc = buffer.max_doc_snapshot();
            buffer.flush_lucene(dir, &name, &infos, &id)?;
            state.infos.segments.push(SegmentCommitInfo {
                name: name.clone(),
                max_doc,
                del_gen: 0,
                del_count: 0,
                soft_del_gen: 0,
                soft_del_count: 0,
            });
            state.pending_segments.push(name.clone());
            state.changed = true;
            for (term, upto) in b.pending_deletes.drain(..) {
                state
                    .pending_deletes
                    .push((term, upto, Some(name.clone()), Vec::new()));
            }
            // the shared schema must learn this buffer's fields (positions/freqs
            // flags drive the segment file lists at commit + cleanup)
            for f in infos.iter() {
                state.field_infos.insert(f.clone())?;
            }
            b.field_infos = Some(state.field_infos.clone());
            let _ = id;
            return Ok(());
        }
        let info = buffer.flush(dir, name.clone(), &infos, index_sort)?;
        for f in info.fields.iter() {
            state.field_infos.insert(f.clone())?;
            state.committed_dv_multi.insert(f.number, f.dv_multi);
        }
        if !info.files.is_empty() {
            state.segment_files.insert(name.clone(), info.files.clone());
        }
        state.infos.segments.push(SegmentCommitInfo {
            name: name.clone(),
            max_doc: info.max_doc,
            del_gen: 0,
            del_count: 0,
            soft_del_gen: 0,
            soft_del_count: 0,
            field_infos_gen: -1,
            doc_values_gen: -1,
            id: crate::index::lucene::segment_id(&name),
            files: info.files,
        });
        state.pending_segments.push(name.clone());
        state.changed = true;
        // deletes issued while this buffer held docs: bound to this segment's
        // first-`watermark` docs (committed segments are covered by the unbound
        // copies recorded at delete time)
        for (term, upto) in b.pending_deletes.drain(..) {
            state
                .pending_deletes
                .push((term, upto, Some(name.clone()), Vec::new()));
        }
        // re-seed the thread's schema from the merged shared one: a fresh default
        // would let the next segment re-register a field with a different type
        b.field_infos = Some(state.field_infos.clone());
        Ok(())
    }

    /// Buffers a document into the calling thread's own segment builder; may flush that
    /// builder (and merge) when it exceeds the RAM/doc limits. Thread-safe: concurrent
    /// calls append to per-thread buffers and never contend on shared state.
    ///
    /// # Errors
    /// [`Error::IllegalArgument`] for an invalid document (e.g. a field indexed
    /// inconsistently), or I/O errors from an automatic flush.
    pub fn add_document(&self, doc: &Document) -> Result<()> {
        let buf = self.thread_buffer()?;
        let ram_limit = usize_from(self.config.ram_buffer_size_mb).saturating_mul(1 << 20);
        let (over_ram, over_docs) = {
            let Ok(mut tb) = buf.lock() else {
                return Err(Error::Corrupt("thread buffer poisoned".into()));
            };
            let analyzer = self.config.analyzer.clone();
            let mut infos = tb.field_infos.take().unwrap_or_else(FieldInfos::default);
            // restore the schema even on error: validate() mutates its own clone, so
            // `infos` is unchanged when add fails — losing it would strand the buffer's
            // buffered docs with no field schema at flush
            let res = tb.buffer.add_document(doc, &*analyzer, &mut infos);
            tb.field_infos = Some(infos);
            res?;
            (
                tb.buffer.ram_bytes_used() > ram_limit,
                self.config
                    .max_buffered_docs
                    .is_some_and(|n| tb.buffer.max_doc >= n),
            )
        };
        if over_ram || over_docs {
            let mut state = self
                .state
                .lock()
                .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
            Self::flush_one_buffer(
                &mut state,
                &self.dir,
                &buf,
                self.config.index_sort.as_deref(),
                self.config.write_format,
            )?;
            Self::maybe_merge(&self.config, &mut state, &self.dir)?;
        }
        Ok(())
    }

    /// Deletes all documents containing `term` (including buffered ones added before this
    /// call). Applied on the next flush or commit.
    pub fn delete_documents(&self, term: &Term) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        let visible: Vec<String> = state
            .infos
            .segments
            .iter()
            .map(|s| s.name.clone())
            .collect();
        state
            .pending_deletes
            .push((term.clone(), u32::MAX, None, visible));
        drop(state);
        if let Ok(reg) = self.buffers.lock() {
            for buf in reg.values() {
                if let Ok(mut tb) = buf.lock() {
                    let upto = tb.buffer.max_doc;
                    tb.pending_deletes.push((term.clone(), upto));
                }
            }
        }
        if let Ok(mut state) = self.state.lock() {
            state.changed = true;
        }
    }

    /// Atomically deletes documents containing `term` and adds `doc`.
    ///
    /// # Errors
    /// As for [`IndexWriter::add_document`].
    pub fn update_document(&self, term: &Term, doc: &Document) -> Result<()> {
        {
            // validate against the calling thread's schema FIRST: a rejected update
            // must not delete the document it was meant to replace
            let buf = self.thread_buffer()?;
            let Ok(tb) = buf.lock() else {
                return Err(Error::Corrupt("thread buffer poisoned".into()));
            };
            let mut infos = tb.field_infos.clone().unwrap_or_default();
            crate::index::buffer::validate(doc, &mut infos)?;
        }
        self.delete_documents(term);
        self.add_document(doc)
    }

    /// Deletes every document (on the next commit).
    pub fn delete_all(&self) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        state.pending_deletes.clear();
        state.infos.segments.clear();
        state.readers.clear();
        state.live.clear();
        state.dirty_live.clear();
        state.soft.clear();
        state.dirty_soft.clear();
        state.pending_segments.clear();
        state.pending_liv.clear();
        state.changed = true;
        drop(state);
        if let Ok(reg) = self.buffers.lock() {
            for buf in reg.values() {
                if let Ok(mut tb) = buf.lock() {
                    tb.buffer = DocumentsBuffer::new();
                    tb.pending_deletes.clear();
                }
            }
        }
    }

    /// A non-commit reader over the writer's current state, INCLUDING flushed-but-
    /// uncommitted segments (Lucene's near-real-time `DirectoryReader`). Reuses open
    /// segment readers, so repeat calls are cheap; `reopen` the result to pick up later
    /// flushes.
    ///
    /// # Errors
    /// [`Error::Corrupt`] if a flushed segment cannot be opened.
    pub fn get_reader(&self) -> Result<crate::index::reader::DirectoryReader> {
        let state = self
            .state
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        let reuse: Vec<Arc<SegmentReader>> = state.readers.values().cloned().collect();
        crate::index::reader::DirectoryReader::from_infos(self.dir.clone(), &state.infos, &reuse)
    }

    fn reader(
        dir: &Path,
        readers: &mut HashMap<String, Arc<SegmentReader>>,
        seg: &SegmentCommitInfo,
    ) -> Result<Arc<SegmentReader>> {
        let name = &seg.name;
        if let Some(r) = readers.get(name) {
            return Ok(r.clone());
        }
        let r = Arc::new(SegmentReader::open(
            dir,
            name,
            seg.del_gen,
            seg.soft_del_gen,
            seg.field_infos_gen,
            seg.doc_values_gen,
        )?);
        readers.insert(name.clone(), r.clone());
        Ok(r)
    }

    fn live_docs_mut<'a>(
        dir: &Path,
        live: &'a mut HashMap<String, LiveDocs>,
        seg: &SegmentCommitInfo,
    ) -> Result<&'a mut LiveDocs> {
        let live_doc = match live.entry(seg.name.clone()) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(if seg.del_gen > 0 {
                let file = live_docs_file(&seg.name, seg.del_gen);
                let data = fs::read(dir.join(&file))?;
                crate::index::lucene::read_liv(&data, seg.max_doc)?
            } else {
                LiveDocs::all_live(seg.max_doc)
            }),
        };
        Ok(live_doc)
    }

    /// Writes buffered documents as a new segment and applies buffered deletes. The result
    /// is not visible to other processes until `commit`; see [`IndexWriter::get_reader`]
    /// for in-process near-real-time visibility.
    ///
    /// # Errors
    /// I/O errors while writing segment files.
    pub fn flush(&self) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        let mut reg = self
            .buffers
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        let soft_deletes = self.config.soft_deletes;
        let index_sort = self.config.index_sort.as_deref();
        Self::flush_state_with(
            &mut state,
            Some(&mut reg),
            &self.dir,
            soft_deletes,
            index_sort,
            self.config.write_format,
        )
    }

    /// Drains every registered thread buffer (one segment each), then applies buffered
    /// deletes. Lock order: the state lock is already held; each buffer is locked
    /// briefly inside [`Self::flush_one_buffer`].
    fn flush_state_with(
        state: &mut WriterState,
        buffers: Option<&mut HashMap<thread::ThreadId, Arc<Mutex<ThreadBuffer>>>>,
        dir: &Path,
        soft_deletes: bool,
        index_sort: Option<&[crate::search::SortField]>,
        write_format: crate::index::lucene_writer::WriteFormat,
    ) -> Result<()> {
        if std::env::var_os("FLUSH_DBG").is_some() {
            eprintln!("flush_state_with enter");
        }
        // segments flushed by this pass; their docs are covered by their buffers' bound
        // deletes, so unbound deletes skip them
        if let Some(reg) = buffers {
            let all: Vec<Arc<Mutex<ThreadBuffer>>> = reg.values().cloned().collect();
            for tb in &all {
                Self::flush_one_buffer(state, dir, tb, index_sort, write_format)?;
            }
        }
        let deletes = std::mem::take(&mut state.pending_deletes);
        let segments = state.infos.segments.clone();
        for (term, upto, bound, visible) in &deletes {
            for seg in &segments {
                // A bound delete applies only to its own segment's first `upto` docs;
                // an unbound delete applies exactly to the segments that existed when
                // the delete was issued — later segments are covered by their own
                // buffers' bound copies (a delete never reaches docs added after it).
                let limit = if let Some(name) = bound {
                    if seg.name != *name {
                        continue;
                    }
                    *upto
                } else {
                    if !visible.contains(&seg.name) {
                        continue;
                    }
                    u32::MAX
                };
                let reader = Self::reader(dir, &mut state.readers, seg)?;
                let Some((field, meta)) = reader.term_meta(&term.field, &term.bytes) else {
                    if std::env::var_os("DEL_DBG").is_some() {
                        eprintln!(
                            "delete: term {} missing in {}",
                            String::from_utf8_lossy(&term.bytes),
                            seg.name
                        );
                    }
                    continue;
                };
                if std::env::var_os("DEL_DBG").is_some() {
                    eprintln!(
                        "delete: term {} found in {}",
                        String::from_utf8_lossy(&term.bytes),
                        seg.name
                    );
                }
                let mut docs = Vec::new();
                let mut pe = reader.postings(&field, &meta, false, false);
                while let Ok(d) = u32::try_from(pe.next_doc()) {
                    if d >= limit || pe.doc_id() == NO_MORE_DOCS {
                        break;
                    }
                    docs.push(d);
                }
                if soft_deletes {
                    let soft = state.soft.entry(seg.name.clone()).or_insert_with(|| {
                        crate::index::live_docs::SoftDeletes::all_clear(seg.max_doc)
                    });
                    for d in docs {
                        soft.mark(d);
                    }
                    state.dirty_soft.insert(seg.name.clone());
                } else {
                    let live = Self::live_docs_mut(dir, &mut state.live, seg)?;
                    let changed = docs.into_iter().fold(false, |acc, d| live.delete(d) | acc);
                    if changed {
                        state.dirty_live.insert(seg.name.clone());
                    }
                }
            }
        }
        Self::write_live_docs(state, dir)?;
        Self::write_soft_docs(state, dir)
    }

    /// Persists soft-delete marks: one `.sdel` generation per dirty segment (the
    /// private recovery channel), with the marks ALSO materialized into the
    /// segment's Lucene live docs — Java resolves visibility through the
    /// published `.liv`/counts, so hidden documents must be hidden there too.
    fn write_soft_docs(state: &mut WriterState, dir: &Path) -> Result<()> {
        let dirty: Vec<String> = state.dirty_soft.drain().collect();
        for name in dirty {
            let Some(soft) = state.soft.get(&name).cloned() else {
                continue;
            };
            let Some(seg) = state.infos.segments.iter().find(|s| s.name == name) else {
                continue;
            };
            let (max_doc, prev_live_del_gen) = (seg.max_doc, seg.del_gen);
            // the private sidecar: full mark set for recovery and retention
            let generation = seg.soft_del_gen.saturating_add(1);
            let file = crate::index::segment::soft_deletes_file(&name, generation);
            write_unsynced(&dir.join(&file), &soft.encode())?;
            state.pending_liv.push(file.clone());
            // the cleanup keeps exactly the files the segment references
            state
                .segment_files
                .entry(name.clone())
                .or_default()
                .push(file);
            // the published live docs: every mark becomes a deletion, and the
            // deletion generation advances so readers see the new mask
            let live = if prev_live_del_gen > 0 {
                let liv = live_docs_file(&name, prev_live_del_gen);
                crate::index::lucene::read_liv(&fs::read(dir.join(&liv))?, max_doc)?
            } else {
                LiveDocs::all_live(max_doc)
            };
            let mut eff = live;
            for d in soft.iter_marked() {
                eff.delete(d);
            }
            // del_count stays the HARD count; soft_del_count carries the marks
            // (Lucene's numDocs = maxDoc - delCount - softDelCount)
            let hard = max_doc
                .saturating_sub(eff.num_live())
                .saturating_sub(soft.num_marked());
            let del_gen = state.infos.new_del_gen();
            let liv_file = live_docs_file(&name, del_gen);
            let bytes = crate::index::lucene::liv_image(
                &crate::index::lucene::segment_id(&name),
                del_gen,
                eff.words(),
            );
            // the segment STAYS even when every document is soft-deleted: the
            // marks remain recoverable (only hard deletes purge segments)
            let Some(s) = state.infos.segments.iter_mut().find(|s| s.name == name) else {
                continue;
            };
            s.soft_del_gen = generation;
            s.soft_del_count = soft.num_marked();
            s.del_count = hard;
            s.del_gen = del_gen;
            write_unsynced(&dir.join(&liv_file), &bytes)?;
            if let Some(files) = state.segment_files.get_mut(&name) {
                files.push(liv_file.clone());
            }
            state.pending_liv.push(liv_file);
            // the in-memory cache must reflect the published generation
            state.live.remove(&name);
        }
        Ok(())
    }

    fn write_live_docs(state: &mut WriterState, dir: &Path) -> Result<()> {
        let dirty: Vec<String> = state.dirty_live.drain().collect();
        for name in dirty {
            let Some(live) = state.live.get(&name).cloned() else {
                continue;
            };
            let del_count = live.max_doc().saturating_sub(live.num_live());
            if del_count == live.max_doc() {
                state.infos.segments.retain(|s| s.name != name); // fully deleted segment
                state.live.remove(&name);
                state.readers.remove(&name);
                continue;
            }
            let del_gen = state.infos.new_del_gen();
            let file = live_docs_file(&name, del_gen);
            let bytes = crate::index::lucene::liv_image(
                &crate::index::lucene::segment_id(&name),
                del_gen,
                live.words(),
            );
            write_unsynced(&dir.join(&file), &bytes)?;
            // the deletion generation belongs to the segment's recorded file set
            // (the Lucene cleanup keeps exactly those files)
            if let Some(files) = state.segment_files.get_mut(&name) {
                files.push(file.clone());
            }
            state.pending_liv.push(file);
            if let Some(s) = state.infos.segments.iter_mut().find(|s| s.name == name) {
                s.del_gen = del_gen;
                s.del_count = del_count;
            }
        }
        Ok(())
    }

    fn merge_range(
        config: &IndexWriterConfig,
        state: &mut WriterState,
        dir: &Path,
        range: Range<usize>,
    ) -> Result<()> {
        let indices: Vec<usize> = range.collect();
        Self::merge_indices(config, state, dir, &indices)
    }

    /// Merge the segments at `indices` (any positions; sources are processed in
    /// ascending index order).
    fn merge_indices(
        config: &IndexWriterConfig,
        state: &mut WriterState,
        dir: &Path,
        indices: &[usize],
    ) -> Result<()> {
        let segs: Vec<SegmentCommitInfo> = indices
            .iter()
            .filter_map(|&i| state.infos.segments.get(i).cloned())
            .collect();
        Self::merge_commit_infos(config, state, dir, &segs)
    }

    /// Merge segments by name (a policy specification survives index shifts while
    /// earlier merges of the same specification run). Missing names are skipped —
    /// an earlier merge of this specification already consumed them.
    fn merge_names(
        config: &IndexWriterConfig,
        state: &mut WriterState,
        dir: &Path,
        names: &[String],
    ) -> Result<()> {
        let mut indices = Vec::with_capacity(names.len());
        for n in names {
            let Some(i) = state.infos.segments.iter().position(|s| &s.name == n) else {
                return Ok(());
            };
            indices.push(i);
        }
        indices.sort_unstable();
        Self::merge_indices(config, state, dir, &indices)
    }

    fn merge_commit_infos(
        config: &IndexWriterConfig,
        state: &mut WriterState,
        dir: &Path,
        segs: &[SegmentCommitInfo],
    ) -> Result<()> {
        let first_index = segs
            .first()
            .and_then(|s| state.infos.segments.iter().position(|x| x.name == s.name))
            .unwrap_or(0);
        let readers: Vec<SegmentReader> = segs
            .iter()
            .map(|s| {
                SegmentReader::open(
                    dir,
                    &s.name,
                    s.del_gen,
                    s.soft_del_gen,
                    s.field_infos_gen,
                    s.doc_values_gen,
                )
            })
            .collect::<Result<_>>()?;
        let name = state.infos.new_segment_name();
        let refs: Vec<&SegmentReader> = readers.iter().collect();
        let retain = config.soft_retention == SoftDeletesPolicy::Retain;
        let merged = merge_segments(
            dir,
            &refs,
            name.clone(),
            &state.field_infos,
            retain,
            config.index_sort.as_deref(),
        )?;
        let soft = merged.as_ref().and_then(|(_, soft)| soft.clone());
        if let Some((info, _)) = merged.as_ref()
            && !info.files.is_empty()
        {
            state.segment_files.insert(name.clone(), info.files.clone());
        }
        // retained marks are materialized into the merged segment's published
        // live docs right away (the commit must not show them as live), with the
        // .sdel sidecar keeping them recoverable
        let mut liv_materialized = None;
        if let Some(soft) = &soft {
            let max_doc = merged.as_ref().map_or(0, |(info, _)| info.max_doc);
            let mut eff = LiveDocs::all_live(max_doc);
            for d in soft.iter_marked() {
                eff.delete(d);
            }
            let del_gen = state.infos.new_del_gen();
            let bytes = crate::index::lucene::liv_image(
                &crate::index::lucene::segment_id(&name),
                del_gen,
                eff.words(),
            );
            let file = live_docs_file(&name, del_gen);
            write_unsynced(&dir.join(&file), &bytes)?;
            if let Some(files) = state.segment_files.get_mut(&name) {
                files.push(file.clone());
            }
            state.pending_liv.push(file);
            liv_materialized = Some((del_gen, soft.num_marked()));
            let file = crate::index::segment::soft_deletes_file(&name, 1);
            write_unsynced(&dir.join(&file), &soft.encode())?;
            state.pending_liv.push(file.clone());
            // the merged segment's own file list gains its .sdel so the cleanup
            // keeps exactly the files it references
            state
                .segment_files
                .entry(name.clone())
                .or_default()
                .push(file);
        }
        // remove exactly the merged sources by name and insert the merged segment at
        // the first source's position (tiered sources need not be adjacent)
        let source_names: Vec<String> = segs.iter().map(|s| s.name.clone()).collect();
        state
            .infos
            .segments
            .retain(|s| !source_names.contains(&s.name));
        let merged_info = merged.as_ref().map(|(info, soft)| {
            let (del_gen, hard) = liv_materialized.unwrap_or((0, 0));
            SegmentCommitInfo {
                name: name.clone(),
                max_doc: info.max_doc,
                del_gen,
                // the retained marks are already deletions in the published
                // live docs; the sidecar keeps the soft accounting
                del_count: if soft.is_some() { hard } else { 0 },
                soft_del_gen: u64::from(soft.is_some()),
                soft_del_count: soft.as_ref().map_or(0, SoftDeletes::num_marked),
                field_infos_gen: -1,
                doc_values_gen: -1,
                id: crate::index::lucene::segment_id(&name),
                files: info.files.clone(),
            }
        });
        if let Some(info) = merged_info {
            let at = first_index.min(state.infos.segments.len());
            state.infos.segments.insert(at, info);
        }
        state.pending_segments.push(name);
        for s in segs {
            state.readers.remove(&s.name);
            state.live.remove(&s.name);
            state.soft.remove(&s.name);
        }
        state.changed = true;
        Ok(())
    }

    /// Per-segment merge-policy inputs: file sizes (stat'ed, pro-rated by the deleted
    /// ratio like Lucene's `MergePolicy#size`), hard deletion count, max doc, name.
    // The float pro-rating mirrors Lucene's `MergePolicy#size` casts.
    #[allow(
        clippy::arithmetic_side_effects,
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        clippy::map_unwrap_or,
        clippy::indexing_slicing
    )]
    fn segment_stats(state: &WriterState, dir: &Path) -> Vec<crate::index::merge::SegStat> {
        state
            .infos
            .segments
            .iter()
            .map(|s| {
                let raw: u64 = s
                    .files
                    .iter()
                    .map(|f| std::fs::metadata(dir.join(f)).map(|m| m.len()).unwrap_or(0))
                    .sum();
                let del_ratio = if s.max_doc == 0 {
                    0.0
                } else {
                    f64::from(s.del_count) / f64::from(s.max_doc)
                };
                let size = if s.max_doc == 0 {
                    raw as f64
                } else {
                    raw as f64 * (1.0 - del_ratio)
                };
                crate::index::merge::SegStat {
                    size_bytes: size as u64,
                    raw_size_bytes: raw,
                    del_count: s.del_count,
                    max_doc: s.max_doc,
                    name: s.name.clone(),
                }
            })
            .collect()
    }

    fn live_sizes(state: &WriterState) -> Vec<u32> {
        state
            .infos
            .segments
            .iter()
            .map(|s| {
                s.max_doc
                    .saturating_sub(s.del_count)
                    .saturating_sub(s.soft_del_count)
            })
            .collect()
    }

    fn maybe_merge(config: &IndexWriterConfig, state: &mut WriterState, dir: &Path) -> Result<()> {
        let mut before = state.infos.segments.len();
        loop {
            match &config.merge_policy {
                crate::index::merge::MergePolicy::Log(p) => {
                    let merges = p.find_merges(&Self::live_sizes(state));
                    if merges.is_empty() {
                        return Ok(());
                    }
                    for r in merges.into_iter().rev() {
                        Self::merge_range(config, state, dir, r)?;
                    }
                }
                crate::index::merge::MergePolicy::Tiered(p) => {
                    let seg_stats = Self::segment_stats(state, dir);
                    let merges = p.find_merges(&seg_stats);
                    if merges.is_empty() {
                        return Ok(());
                    }
                    for m in merges {
                        let names: Vec<String> = m
                            .iter()
                            .filter_map(|&i| seg_stats.get(i).map(|s| s.name.clone()))
                            .collect();
                        Self::merge_names(config, state, dir, &names)?;
                    }
                    // A merge that changes neither the segment count nor any published
                    // deletion count cannot make progress: under a soft-deletes
                    // retention policy the marks re-materialize in every merged
                    // segment, so the deleted-percentage budget would keep re-selecting
                    // the same singleton merge forever. Stop instead (Lucene never hits
                    // this because its merges expunge deletions outright).
                    if state.infos.segments.len() == before {
                        return Ok(());
                    }
                    before = state.infos.segments.len();
                }
            }
        }
    }

    /// Merges down to at most `max_segments` segments (expunging deletions); `commit`
    /// afterwards to publish. With `max_segments == 1` the index ends up as one segment.
    ///
    /// # Errors
    /// [`Error::IllegalArgument`] if `max_segments` is 0, or I/O errors.
    pub fn force_merge(&self, max_segments: usize) -> Result<()> {
        if max_segments == 0 {
            return Err(Error::IllegalArgument(
                "max_segments must be at least 1".into(),
            ));
        }
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        let mut reg = self
            .buffers
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        Self::flush_state_with(
            &mut state,
            Some(&mut reg),
            &self.dir,
            self.config.soft_deletes,
            self.config.index_sort.as_deref(),
            self.config.write_format,
        )?;
        let n = state.infos.segments.len();
        if max_segments == 1 {
            if n > 1
                || state
                    .infos
                    .segments
                    .first()
                    .is_some_and(|s| s.del_count > 0 || s.soft_del_count > 0)
            {
                Self::merge_range(&self.config, &mut state, &self.dir, 0..n)?;
            }
            return Ok(());
        }
        match &self.config.merge_policy {
            crate::index::merge::MergePolicy::Log(_) => {
                while state.infos.segments.len() > max_segments {
                    let sizes = Self::live_sizes(&state);
                    // merge the adjacent pair with the fewest live docs
                    let best = sizes
                        .windows(2)
                        .enumerate()
                        .min_by_key(|(_, w)| w.iter().map(|&s| u64::from(s)).sum::<u64>())
                        .map(|(i, _)| i);
                    let Some(i) = best else { break };
                    Self::merge_range(&self.config, &mut state, &self.dir, i..i.saturating_add(2))?;
                }
            }
            crate::index::merge::MergePolicy::Tiered(p) => {
                // Lucene's findForcedMerges bin-packing, one specification at a time
                loop {
                    let seg_stats = Self::segment_stats(&state, &self.dir);
                    let merges = p.find_forced_merges(&seg_stats, max_segments);
                    if merges.is_empty() {
                        break;
                    }
                    for m in merges {
                        let names: Vec<String> = m
                            .iter()
                            .filter_map(|&i| seg_stats.get(i).map(|s| s.name.clone()))
                            .collect();
                        Self::merge_names(&self.config, &mut state, &self.dir, &names)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Flushes, runs merges, and atomically publishes a new commit point.
    ///
    /// # Errors
    /// I/O errors; on error the previous commit stays intact.
    pub fn commit(&self) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        let mut reg = self
            .buffers
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        Self::flush_state_with(
            &mut state,
            Some(&mut reg),
            &self.dir,
            self.config.soft_deletes,
            self.config.index_sort.as_deref(),
            self.config.write_format,
        )?;
        Self::maybe_merge(&self.config, &mut state, &self.dir)?;
        Self::sync_pending(&mut state, &self.dir)?;
        if !state.changed {
            return Ok(());
        }
        state.infos.user_data = std::mem::take(&mut state.commit_user_data);
        state.infos.generation = state.infos.generation.saturating_add(1);
        if self.config.write_format == crate::index::lucene_writer::WriteFormat::Lucene104 {
            // Lucene-layout segments_N: segment ids derive deterministically from
            // the segment name (the same derivation flush_lucene used for .si/.fdx)
            let refs: Vec<crate::index::lucene_writer::LuceneSegmentRef> = state
                .infos
                .segments
                .iter()
                .map(|seg| {
                    let id = crate::index::lucene_writer::segment_id(&seg.name);
                    let files: Vec<String> = crate::index::lucene_writer::lucene_segment_files(
                        &seg.name,
                        &crate::index::lucene_writer::postings_suffix(0),
                        crate::index::lucene_writer::SegmentFileFlags {
                            positions: state
                                .field_infos
                                .iter()
                                .any(|f| f.index_options.has_positions()),
                            offsets: state
                                .field_infos
                                .iter()
                                .any(|f| f.index_options.has_offsets()),
                            norms: state.field_infos.iter().any(|f| f.has_norms),
                            doc_values: state.field_infos.iter().any(|f| f.doc_values.is_some()),
                            points: state.field_infos.iter().any(|f| f.point_kind.is_some()),
                        },
                    );
                    crate::index::lucene_writer::LuceneSegmentRef {
                        name: &seg.name,
                        id,
                        codec_name: "Lucene104",
                        del_gen: -1,
                        del_count: seg.del_count,
                        max_doc: seg.max_doc,
                        files,
                    }
                })
                .collect();
            crate::index::lucene_writer::write_segments_n(
                &self.dir,
                state.infos.generation,
                state.infos.counter,
                i64::try_from(state.infos.generation).unwrap_or(i64::MAX),
                &refs,
                &state
                    .infos
                    .user_data
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect::<Vec<_>>(),
            )?;
        } else {
            state.infos.write(&self.dir)?;
        }
        let commit = crate::index::commit::IndexCommit::from_infos(
            &self.dir,
            state.infos.generation,
            &state.infos,
            &state.segment_files,
        );
        state.commits.push(commit);
        self.config.index_deletion_policy.on_commit(&state.commits);
        state.changed = false;
        Self::delete_unreferenced_files(&state, &self.dir, self.config.write_format)
    }

    /// fsyncs every segment/`.liv` file written since the last commit, so the published
    /// `segments_N` never references un-synced bytes (Lucene's prepareCommit step).
    fn sync_pending(state: &mut WriterState, dir: &Path) -> Result<()> {
        if state.pending_segments.is_empty() && state.pending_liv.is_empty() {
            return Ok(());
        }
        // a pending segment's whole recorded list must reach the disk before the
        // commit publishes its name — suffixed codec files included
        let mut to_sync: Vec<String> = state.pending_liv.clone();
        for name in &state.pending_segments {
            if let Some(files) = state.segment_files.get(name) {
                to_sync.extend(files.iter().cloned());
            }
        }
        to_sync.sort_unstable();
        to_sync.dedup();
        for file in &to_sync {
            let path = dir.join(file);
            if path.is_file() {
                sync_file(&path)?;
            }
        }
        state.pending_segments.clear();
        state.pending_liv.clear();
        sync_dir(dir);
        Ok(())
    }

    /// Commits. The write lock releases when the writer (and every `Arc` to it) drops.
    ///
    /// # Errors
    /// As for [`IndexWriter::commit`].
    pub fn close(&self) -> Result<()> {
        self.commit()
    }

    /// Deletes index files that neither the newest commit nor pending state reference.
    fn delete_unreferenced_files(
        state: &WriterState,
        dir: &Path,
        write_format: crate::index::lucene_writer::WriteFormat,
    ) -> Result<()> {
        let mut keep: HashSet<String> = HashSet::new();
        keep.insert(WRITE_LOCK.to_string());
        let lucene = write_format == crate::index::lucene_writer::WriteFormat::Lucene104;
        // Non-deleted commit points keep their files; a deleted commit's files go at
        // this cleanup (Lucene's IndexFileDeleter drops deleted commit points).
        for commit in &state.commits {
            if !commit.is_deleted() {
                keep.insert(commit.segments_file_name());
                if lucene {
                    for seg in &state.infos.segments {
                        keep.extend(crate::index::lucene_writer::lucene_segment_files(
                            &seg.name,
                            &crate::index::lucene_writer::postings_suffix(0),
                            crate::index::lucene_writer::SegmentFileFlags {
                                positions: state
                                    .field_infos
                                    .iter()
                                    .any(|f| f.index_options.has_positions()),
                                offsets: state
                                    .field_infos
                                    .iter()
                                    .any(|f| f.index_options.has_offsets()),
                                norms: state.field_infos.iter().any(|f| f.has_norms),
                                doc_values: state
                                    .field_infos
                                    .iter()
                                    .any(|f| f.doc_values.is_some()),
                                points: state.field_infos.iter().any(|f| f.point_kind.is_some()),
                            },
                        ));
                    }
                } else {
                    keep.extend(commit.file_names().iter().cloned());
                }
            }
        }
        // Lucene segments list their files as written (which tiers a segment carries
        // varies per segment); a segment without a recorded list keeps every file of
        // its name rather than risking the loss of a tier
        let mut unknown = Vec::new();
        for s in &state.infos.segments {
            if lucene {
                keep.extend(crate::index::lucene_writer::lucene_segment_files(
                    &s.name,
                    &crate::index::lucene_writer::postings_suffix(0),
                    crate::index::lucene_writer::SegmentFileFlags {
                        positions: state
                            .field_infos
                            .iter()
                            .any(|f| f.index_options.has_positions()),
                        offsets: state
                            .field_infos
                            .iter()
                            .any(|f| f.index_options.has_offsets()),
                        norms: state.field_infos.iter().any(|f| f.has_norms),
                        doc_values: state.field_infos.iter().any(|f| f.doc_values.is_some()),
                        points: state.field_infos.iter().any(|f| f.point_kind.is_some()),
                    },
                ));
            } else {
                keep.extend(segment_files(s));
            }
        }
        for e in fs::read_dir(dir)? {
            let name = e?.file_name().to_string_lossy().into_owned();
            let ours =
                name.starts_with('_') || name.starts_with(PREFIX) || name.starts_with("pending_");
            let unlisted = unknown.iter().any(|segment| {
                name.starts_with(&format!("{segment}.")) || name.starts_with(&format!("{segment}_"))
            });
            if ours && !unlisted && !keep.contains(&name) {
                let _ = fs::remove_file(dir.join(&name)); // may fail on Windows if open
            }
        }
        sync_dir(dir);
        Ok(())
    }
}
