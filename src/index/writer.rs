//! `IndexWriter`: adds, updates and deletes documents, flushes segments, merges, commits.

use crate::analysis::{Analyzer, StandardAnalyzer};
use crate::codec::postings_reader::NO_MORE_DOCS;
use crate::document::Document;
use crate::error::{Error, Result};
use crate::index::Term;
use crate::index::buffer::DocumentsBuffer;
use crate::index::commit::{
    PREFIX, SegmentCommitInfo, SegmentInfos, segment_files, sync_dir, sync_file, write_unsynced,
};
use crate::index::field_infos::FieldInfos;
use crate::index::live_docs::LiveDocs;
use crate::index::live_docs::SoftDeletes;
use crate::index::merge::{LogMergePolicy, merge_segments};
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
    pub merge_policy: LogMergePolicy,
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
            merge_policy: LogMergePolicy::default(),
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
    pub const fn merge_policy(mut self, p: LogMergePolicy) -> Self {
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
    /// `.liv` files written since the last commit; synced with `pending_segments`.
    pending_liv: Vec<String>,
    /// Every on-disk commit point, oldest first, with the deletion policy's flags
    /// (Lucene's `IndexFileDeleter` commit points): cleanup keeps the files of commits
    /// that are not deleted.
    commits: Vec<crate::index::commit::IndexCommit>,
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
                pending_liv: Vec::new(),
                commits: Vec::new(),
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
            // every on-disk commit point becomes a policy-managed commit (Lucene's
            // IndexFileDeleter + onInit); cleanup then honors the policy's flags
            for g in crate::index::commit::all_commit_generations(&w.dir)? {
                let infos = SegmentInfos::read(&w.dir, g)?;
                state
                    .commits
                    .push(crate::index::commit::IndexCommit::from_infos(
                        &w.dir, g, &infos,
                    ));
            }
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
        let names: Vec<String> = state
            .infos
            .segments
            .iter()
            .map(|s| s.name.clone())
            .collect();
        for name in names {
            let r = Self::reader(&self.dir, &mut state.readers, &name)?;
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
        }
        state.infos.segments.push(SegmentCommitInfo {
            name: name.clone(),
            max_doc: info.max_doc,
            del_gen: 0,
            del_count: 0,
            soft_del_gen: 0,
            soft_del_count: 0,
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
        name: &str,
    ) -> Result<Arc<SegmentReader>> {
        if let Some(r) = readers.get(name) {
            return Ok(r.clone());
        }
        let r = Arc::new(SegmentReader::open(dir, name, 0, 0)?);
        readers.insert(name.to_string(), r.clone());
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
                LiveDocs::decode(&fs::read(dir.join(&file))?, seg.max_doc, &file)?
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
                let reader = Self::reader(dir, &mut state.readers, &seg.name)?;
                let Some((field, meta)) = reader.term_meta(&term.field, &term.bytes) else {
                    continue;
                };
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

    /// Persists soft-delete marks: one `.sdel` generation per dirty segment, with the
    /// generation and count recorded in the segment infos.
    fn write_soft_docs(state: &mut WriterState, dir: &Path) -> Result<()> {
        let dirty: Vec<String> = state.dirty_soft.drain().collect();
        for name in dirty {
            let Some(soft) = state.soft.get(&name).cloned() else {
                continue;
            };
            if let Some(s) = state.infos.segments.iter_mut().find(|s| s.name == name) {
                let generation = s.soft_del_gen.saturating_add(1);
                let file = crate::index::segment::soft_deletes_file(&name, generation);
                write_unsynced(&dir.join(&file), &soft.encode())?;
                state.pending_liv.push(file);
                s.soft_del_gen = generation;
                s.soft_del_count = soft.num_marked();
            }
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
            write_unsynced(&dir.join(&file), &live.encode())?;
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
        let segs: Vec<SegmentCommitInfo> = state
            .infos
            .segments
            .get(range.clone())
            .unwrap_or_default()
            .to_vec();
        let readers: Vec<SegmentReader> = segs
            .iter()
            .map(|s| SegmentReader::open(dir, &s.name, s.del_gen, s.soft_del_gen))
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
        state.infos.segments.splice(
            range,
            merged.as_ref().map(|(info, soft)| SegmentCommitInfo {
                name: name.clone(),
                max_doc: info.max_doc,
                del_gen: 0,
                del_count: 0,
                soft_del_gen: u64::from(soft.is_some()),
                soft_del_count: soft.as_ref().map_or(0, SoftDeletes::num_marked),
            }),
        );
        if let Some(soft) = &soft {
            let file = crate::index::segment::soft_deletes_file(&name, 1);
            write_unsynced(&dir.join(&file), &soft.encode())?;
            state.pending_liv.push(file);
        }
        state.pending_segments.push(name);
        for s in &segs {
            state.readers.remove(&s.name);
            state.live.remove(&s.name);
            state.soft.remove(&s.name);
        }
        state.changed = true;
        Ok(())
    }

    fn live_sizes(state: &WriterState) -> Vec<u32> {
        state
            .infos
            .segments
            .iter()
            .map(|s| s.max_doc.saturating_sub(s.del_count))
            .collect()
    }

    fn maybe_merge(config: &IndexWriterConfig, state: &mut WriterState, dir: &Path) -> Result<()> {
        loop {
            let merges = config.merge_policy.find_merges(&Self::live_sizes(state));
            if merges.is_empty() {
                return Ok(());
            }
            for r in merges.into_iter().rev() {
                Self::merge_range(config, state, dir, r)?;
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
        for e in fs::read_dir(dir)? {
            let name = e?.file_name().to_string_lossy().into_owned();
            let stem = name.split('.').next().unwrap_or_default();
            if state.pending_segments.iter().any(|s| s == stem) || state.pending_liv.contains(&name)
            {
                sync_file(&dir.join(&name))?;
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
            if ours && !keep.contains(&name) {
                let _ = fs::remove_file(dir.join(&name)); // may fail on Windows if open
            }
        }
        sync_dir(dir);
        Ok(())
    }
}
