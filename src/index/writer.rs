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
use crate::index::merge::{LogMergePolicy, merge_segments};
use crate::index::segment::{EXTENSIONS, SegmentReader, live_docs_file};
use crate::num::usize_from;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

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
}

impl Default for IndexWriterConfig {
    fn default() -> Self {
        Self {
            analyzer: Arc::new(StandardAnalyzer::new()),
            ram_buffer_size_mb: 64,
            max_buffered_docs: None,
            merge_policy: LogMergePolicy::default(),
            open_mode: OpenMode::CreateOrAppend,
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
}

/// The writer's mutable state, mutex-guarded so [`IndexWriter`] is callable from
/// concurrent indexing threads (Lucene's thread-safe `IndexWriter`; document processing
/// itself serializes on the lock).
struct WriterState {
    infos: SegmentInfos,
    field_infos: FieldInfos,
    buffer: DocumentsBuffer,
    /// (term, number of buffered docs when the delete was issued)
    pending_deletes: Vec<(Term, u32)>,
    readers: HashMap<String, Arc<SegmentReader>>,
    live: HashMap<String, LiveDocs>,
    dirty_live: HashSet<String>,
    /// Segment names written since the last commit (flush or merge) — `commit` fsyncs
    /// their files before publishing `segments_N` (Lucene's prepareCommit semantics).
    pending_segments: Vec<String>,
    /// `.liv` files written since the last commit; synced with `pending_segments`.
    pending_liv: Vec<String>,
    changed: bool,
}

/// Writes an index in a directory.
///
/// One writer per directory at a time (enforced with an OS lock on `write.lock`); the
/// writer is thread-safe — concurrent [`IndexWriter::add_document`] calls serialize on
/// the internal state lock. Changes become visible to other processes after
/// [`IndexWriter::commit`]; in-process readers see flushed state via
/// [`IndexWriter::get_reader`]. Dropping a writer without committing discards
/// uncommitted changes.
pub struct IndexWriter {
    dir: PathBuf,
    config: IndexWriterConfig,
    state: Mutex<WriterState>,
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
        let (infos, changed) = match (SegmentInfos::latest_generation(&dir)?, config.open_mode) {
            (Some(g), OpenMode::CreateOrAppend) => (SegmentInfos::read(&dir, g)?, false),
            (Some(g), OpenMode::Create) => {
                let old = SegmentInfos::read(&dir, g)?;
                (
                    SegmentInfos {
                        generation: g,
                        counter: old.counter,
                        next_del_gen: old.next_del_gen,
                        segments: vec![],
                    },
                    true,
                )
            }
            (None, _) => (SegmentInfos::default(), true),
        };
        let w = Self {
            dir,
            config,
            state: Mutex::new(WriterState {
                infos,
                field_infos: FieldInfos::default(),
                buffer: DocumentsBuffer::new(),
                pending_deletes: Vec::new(),
                readers: HashMap::new(),
                live: HashMap::new(),
                dirty_live: HashSet::new(),
                pending_segments: Vec::new(),
                pending_liv: Vec::new(),
                changed,
            }),
            _lock: lock,
        };
        w.load_field_infos()?;
        {
            let state = w
                .state
                .lock()
                .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
            Self::delete_unreferenced_files(&state, &w.dir)?;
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

    /// Live documents, including buffered ones (buffered deletes are not yet applied).
    #[must_use]
    pub fn num_docs(&self) -> u64 {
        let Ok(state) = self.state.lock() else {
            return 0; // poisoned writer: report the committed fallback
        };
        state
            .infos
            .num_docs()
            .saturating_add(u64::from(state.buffer.max_doc))
    }

    /// Buffers a document; may flush a segment (and merge) when the buffer is full.
    /// Thread-safe: concurrent calls serialize on the writer's state lock.
    ///
    /// # Errors
    /// [`Error::IllegalArgument`] for an invalid document (e.g. a field indexed
    /// inconsistently), or I/O errors from an automatic flush.
    pub fn add_document(&self, doc: &Document) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        {
            let analyzer = self.config.analyzer.clone();
            let WriterState {
                buffer,
                field_infos,
                ..
            } = &mut *state;
            buffer.add_document(doc, &*analyzer, field_infos)?;
        }
        state.changed = true;
        let ram_limit = usize_from(self.config.ram_buffer_size_mb).saturating_mul(1 << 20);
        let over_ram = state.buffer.ram_bytes_used() > ram_limit;
        let over_docs = self
            .config
            .max_buffered_docs
            .is_some_and(|n| state.buffer.max_doc >= n);
        if over_ram || over_docs {
            Self::flush_state(&mut state, &self.dir)?;
            Self::maybe_merge(&self.config, &mut state, &self.dir)?;
        }
        Ok(())
    }

    /// Deletes all documents containing `term` (including buffered ones added before this
    /// call). Applied on the next flush or commit.
    pub fn delete_documents(&self, term: Term) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        let upto = state.buffer.max_doc;
        state.pending_deletes.push((term, upto));
        state.changed = true;
    }

    /// Atomically deletes documents containing `term` and adds `doc`.
    ///
    /// # Errors
    /// As for [`IndexWriter::add_document`].
    pub fn update_document(&self, term: Term, doc: &Document) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Corrupt("writer state poisoned".into()))?;
        {
            crate::index::buffer::validate(doc, &mut state.field_infos.clone())?;
            let upto = state.buffer.max_doc;
            state.pending_deletes.push((term, upto));
            state.changed = true;
            let analyzer = self.config.analyzer.clone();
            let WriterState {
                buffer,
                field_infos,
                ..
            } = &mut *state;
            buffer.add_document(doc, &*analyzer, field_infos)?;
        }
        let ram_limit = usize_from(self.config.ram_buffer_size_mb).saturating_mul(1 << 20);
        let over_ram = state.buffer.ram_bytes_used() > ram_limit;
        let over_docs = self
            .config
            .max_buffered_docs
            .is_some_and(|n| state.buffer.max_doc >= n);
        if over_ram || over_docs {
            Self::flush_state(&mut state, &self.dir)?;
            Self::maybe_merge(&self.config, &mut state, &self.dir)?;
        }
        Ok(())
    }

    /// Deletes every document (on the next commit).
    pub fn delete_all(&self) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        state.buffer = DocumentsBuffer::new();
        state.pending_deletes.clear();
        state.infos.segments.clear();
        state.readers.clear();
        state.live.clear();
        state.dirty_live.clear();
        state.pending_segments.clear();
        state.pending_liv.clear();
        state.changed = true;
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
        let r = Arc::new(SegmentReader::open(dir, name, 0)?);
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
        Self::flush_state(&mut state, &self.dir)
    }

    fn flush_state(state: &mut WriterState, dir: &Path) -> Result<()> {
        let new_segment = if state.buffer.is_empty() {
            None
        } else {
            let name = state.infos.new_segment_name();
            let buffer = std::mem::replace(&mut state.buffer, DocumentsBuffer::new());
            let info = buffer.flush(dir, name.clone(), &state.field_infos)?;
            state.infos.segments.push(SegmentCommitInfo {
                name: name.clone(),
                max_doc: info.max_doc,
                del_gen: 0,
                del_count: 0,
            });
            state.pending_segments.push(name.clone());
            Some(name)
        };
        let deletes = std::mem::take(&mut state.pending_deletes);
        let segments = state.infos.segments.clone();
        for (term, upto) in &deletes {
            for seg in &segments {
                // Deletes apply to docs added before them: all docs of older segments, the
                // first `upto` docs of the segment just flushed.
                let limit = if new_segment.as_deref() == Some(seg.name.as_str()) {
                    *upto
                } else {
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
                let live = Self::live_docs_mut(dir, &mut state.live, seg)?;
                let changed = docs.into_iter().fold(false, |acc, d| live.delete(d) | acc);
                if changed {
                    state.dirty_live.insert(seg.name.clone());
                }
            }
        }
        Self::write_live_docs(state, dir)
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
            .map(|s| SegmentReader::open(dir, &s.name, s.del_gen))
            .collect::<Result<_>>()?;
        let name = state.infos.new_segment_name();
        let refs: Vec<&SegmentReader> = readers.iter().collect();
        let merged = merge_segments(dir, &refs, name.clone(), &state.field_infos)?;
        let replacement = merged.map(|info| SegmentCommitInfo {
            name: name.clone(),
            max_doc: info.max_doc,
            del_gen: 0,
            del_count: 0,
        });
        state.infos.segments.splice(range, replacement);
        state.pending_segments.push(name);
        for s in &segs {
            state.readers.remove(&s.name);
            state.live.remove(&s.name);
        }
        state.changed = true;
        let _ = config;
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
        Self::flush_state(&mut state, &self.dir)?;
        let n = state.infos.segments.len();
        if max_segments == 1 {
            if n > 1
                || state
                    .infos
                    .segments
                    .first()
                    .is_some_and(|s| s.del_count > 0)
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
        Self::flush_state(&mut state, &self.dir)?;
        Self::maybe_merge(&self.config, &mut state, &self.dir)?;
        Self::sync_pending(&mut state, &self.dir)?;
        if !state.changed {
            return Ok(());
        }
        state.infos.generation = state.infos.generation.saturating_add(1);
        state.infos.write(&self.dir)?;
        state.changed = false;
        Self::delete_unreferenced_files(&state, &self.dir)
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
    fn delete_unreferenced_files(state: &WriterState, dir: &Path) -> Result<()> {
        let mut keep: HashSet<String> = HashSet::new();
        keep.insert(WRITE_LOCK.to_string());
        if let Some(g) = SegmentInfos::latest_generation(dir)? {
            keep.insert(crate::index::commit::segments_file(g));
            if g != state.infos.generation {
                // keep what the newest on-disk commit references
                for s in SegmentInfos::read(dir, g)?.segments {
                    keep_segment(&mut keep, &s);
                }
            }
        }
        for s in &state.infos.segments {
            keep_segment(&mut keep, s);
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

fn keep_segment(keep: &mut HashSet<String>, s: &SegmentCommitInfo) {
    for ext in EXTENSIONS {
        keep.insert(format!("{}.{ext}", s.name));
    }
    if s.del_gen > 0 {
        keep.insert(live_docs_file(&s.name, s.del_gen));
    }
}
