//! Commit points (Lucene's `SegmentInfos`): `segments_N` lists the segments of generation N and
//! their deletion generations. Written to a temporary file, fsynced, then renamed.

use crate::codec::store::In;
use crate::error::{Error, Result, corrupt};
use crate::index::codec_util::{check_header, read_string, verify_checksum};
use crate::index::segment::{EXTENSIONS, live_docs_file, soft_deletes_file};
use crate::num::usize_from;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

const CODEC: &str = "LuceneRsSegments";
const VERSION: u32 = 3;
pub const PREFIX: &str = "segments_";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentCommitInfo {
    pub name: String,
    pub max_doc: u32,
    /// 0 = no deletions; otherwise the `.liv` generation.
    pub del_gen: u64,
    pub del_count: u32,
    /// 0 = no soft deletions; otherwise the `.sdel` generation.
    pub soft_del_gen: u64,
    /// Documents marked soft-deleted in the current `.sdel`.
    pub soft_del_count: u32,
    /// The field-infos update generation (-1 = none, Lucene's fieldInfosGen).
    pub field_infos_gen: i64,
    /// The doc-values update generation (-1 = none, Lucene's docValuesGen).
    pub doc_values_gen: i64,
    /// The segment id every file header of the segment carries (Lucene's
    /// `SegmentInfo.id`); preserved across commits so file headers stay valid.
    pub id: [u8; 16],
    /// The segment's recorded file list (base files from `.si` plus the
    /// commit-specific deletions and updates).
    pub files: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SegmentInfos {
    pub generation: u64,
    /// Source of new segment names (`_0`, `_1`, ... in base 36, like Lucene).
    pub counter: u64,
    /// Source of new `.liv` generations.
    pub next_del_gen: u64,
    pub segments: Vec<SegmentCommitInfo>,
    /// Commit user data (Lucene's `SegmentInfos.userData`), carried with every commit.
    pub user_data: BTreeMap<String, String>,
}

pub fn segments_file(generation: u64) -> String {
    format!("{PREFIX}{generation}")
}

fn to_base36(mut n: u64) -> String {
    let mut digits = Vec::new();
    loop {
        let d = u32::try_from(n.rem_euclid(36)).unwrap_or(0);
        digits.push(char::from_digit(d, 36).unwrap_or('0'));
        n = n.div_euclid(36);
        if n == 0 {
            break;
        }
    }
    digits.iter().rev().collect()
}

impl SegmentInfos {
    pub fn new_segment_name(&mut self) -> String {
        let n = self.counter;
        self.counter = self.counter.saturating_add(1);
        format!("_{}", to_base36(n))
    }

    pub const fn new_del_gen(&mut self) -> u64 {
        self.next_del_gen = self.next_del_gen.saturating_add(1);
        self.next_del_gen
    }

    /// Generation of the newest `segments_N` in `dir`, if any.
    pub fn latest_generation(dir: &Path) -> Result<Option<u64>> {
        // Native commits name files `segments_{gen}` in decimal; Lucene's are
        // base-36. The header content decides: the codec name in the header and
        // (for Lucene) the header suffix, which carries the generation in base 36.
        let mut best = None;
        for e in fs::read_dir(dir)? {
            let name = e?.file_name();
            let name = name.to_string_lossy().into_owned();
            let Some(suffix) = name.strip_prefix(PREFIX) else {
                continue;
            };
            let candidates: Vec<u64> = suffix.parse::<u64>().map_or_else(
                |_| u64::from_str_radix(suffix, 36).map_or_else(|_| Vec::new(), |g| vec![g]),
                |dec| {
                    let base36 = u64::from_str_radix(suffix, 36).unwrap_or(dec);
                    if base36 == dec {
                        vec![dec]
                    } else {
                        // all-decimal suffix: both readings possible, decide by content
                        vec![dec, base36]
                    }
                },
            );
            let is_real = |generation: u64| {
                std::fs::read(dir.join(&name)).is_ok_and(|data| {
                    if crate::index::lucene::is_lucene_segments(&data) {
                        crate::index::lucene::segments_generation_from_header(&data)
                            == Some(generation)
                    } else {
                        // native files only ever exist under decimal names
                        suffix.parse::<u64>() == Ok(generation)
                    }
                })
            };
            for g in candidates {
                if is_real(g) {
                    best = best.max(Some(g));
                }
            }
        }
        Ok(best)
    }

    pub fn read_latest(dir: &Path) -> Result<Self> {
        let generation = Self::latest_generation(dir)?.ok_or_else(|| {
            Error::IndexNotFound(format!("no {PREFIX}N file in {}", dir.display()))
        })?;
        Self::read(dir, generation)
    }

    /// The Lucene-layout read path: per segment the `.si` base files plus the
    /// commit's field-infos update files and doc-values update generations.
    fn read_lucene(dir: &Path, generation: u64) -> Result<Self> {
        let infos = crate::index::lucene::read_segments_n(dir, generation)?;
        let segments: Vec<SegmentCommitInfo> = infos
            .segments
            .iter()
            .map(|s| {
                // the base files ride the segment's `.si`; Java-written
                // segments_N list the field-infos update files and the
                // doc-values update generations, so combine all of them
                let mut files =
                    crate::index::lucene::read_si_files(dir, &s.name).unwrap_or_default();
                for f in &s.files {
                    if !files.contains(f) {
                        files.push(f.clone());
                    }
                }
                for (_field, gens) in &s.dv_updates {
                    for update_gen in gens {
                        for ext in [".dvd", ".dvm", ".dvp", ".dvs"] {
                            let f = format!("{}_{update_gen}_{}{ext}", s.name, dv_suffix(0));
                            if !files.contains(&f) {
                                files.push(f);
                            }
                        }
                    }
                }
                SegmentCommitInfo {
                    name: s.name.clone(),
                    max_doc: s.max_doc,
                    del_gen: u64::try_from(s.del_gen).unwrap_or(0),
                    del_count: s.del_count,
                    // segments_N carries no soft-delete generation: the
                    // sidecar file in the commit's list is the reference
                    soft_del_gen: crate::index::segment::soft_del_gen_from_files(&s.name, &files),
                    soft_del_count: s.soft_del_count,
                    field_infos_gen: s.field_infos_gen,
                    doc_values_gen: s.doc_values_gen,
                    id: s.id,
                    files,
                }
            })
            .collect();
        Ok(Self {
            generation,
            counter: infos.counter,
            // the next deletion generation must not reuse one a retained
            // commit already references
            next_del_gen: segments.iter().map(|s| s.del_gen).max().unwrap_or(0),
            segments,
            user_data: infos.user_data.into_iter().collect(),
        })
    }

    pub fn read(dir: &Path, generation: u64) -> Result<Self> {
        let native_file = segments_file(generation);
        let (file, data) = match fs::read(dir.join(&native_file)) {
            Ok(data) => (native_file.clone(), data),
            Err(_) if native_file != crate::index::lucene::lucene_segments_file(generation) => {
                let f = crate::index::lucene::lucene_segments_file(generation);
                (f.clone(), fs::read(dir.join(&f))?)
            }
            Err(e) => return Err(e.into()),
        };
        if crate::index::lucene::is_lucene_segments(&data) {
            let infos = crate::index::lucene::read_segments_n(dir, generation)?;
            return Ok(Self {
                generation,
                counter: infos.counter,
                next_del_gen: 0,
                segments: infos
                    .segments
                    .iter()
                    .map(|s| SegmentCommitInfo {
                        name: s.name.clone(),
                        max_doc: s.max_doc,
                        del_gen: u64::try_from(s.del_gen).unwrap_or(0),
                        del_count: s.del_count,
                        soft_del_gen: 0,
                        soft_del_count: s.soft_del_count,
                    })
                    .collect(),
                user_data: infos.user_data.into_iter().collect(),
            });
        }
        let _ = &file;
        let file = native_file;
        verify_checksum(&data, &file)?;
        // v2 adds per-segment soft-delete fields, v3 adds commit user data; older files
        // read with the missing fields empty/zeroed
        let (version, start) = match check_header(&data, CODEC, VERSION, &file) {
            Ok(start) => (VERSION, start),
            Err(_) => match check_header(&data, CODEC, 2, &file) {
                Ok(start) => (2, start),
                Err(_) => (1, check_header(&data, CODEC, 1, &file)?),
            },
        };
        let mut i = In::new(&data, start);
        let g = i.read_vlong();
        if g != generation {
            return Err(corrupt(format!("{file}: generation {g} != {generation}")));
        }
        let counter = i.read_vlong();
        let next_del_gen = i.read_vlong();
        let n = i.read_vint();
        let mut segments = Vec::with_capacity(usize_from(n.min(4096)));
        for _ in 0..n {
            let name = read_string(&mut i, &file)?;
            segments.push(SegmentCommitInfo {
                name: name.clone(),
                max_doc: i.read_vint(),
                del_gen: i.read_vlong(),
                del_count: i.read_vint(),
                soft_del_gen: if version >= 2 { i.read_vlong() } else { 0 },
                soft_del_count: if version >= 2 { i.read_vint() } else { 0 },
                field_infos_gen: -1,
                doc_values_gen: -1,
                id: crate::index::lucene::segment_id(&name),
                files: Vec::new(),
            });
        }
        let user_data = if version >= 3 {
            let count = i.read_vint();
            let mut user_data = BTreeMap::new();
            for _ in 0..count {
                let key = read_string(&mut i, &file)?;
                let value = read_string(&mut i, &file)?;
                if user_data.insert(key, value).is_some() {
                    return Err(corrupt(format!("{file}: duplicate commit user data key")));
                }
            }
            user_data
        } else {
            BTreeMap::new()
        };
        Ok(Self {
            generation,
            counter,
            next_del_gen,
            segments,
            user_data,
        })
    }

    pub fn num_docs(&self) -> u64 {
        self.segments
            .iter()
            .map(|s| {
                u64::from(
                    s.max_doc
                        .saturating_sub(s.del_count)
                        .saturating_sub(s.soft_del_count),
                )
            })
            .sum()
    }
}

/// A point-in-time view of the index at one `segments_N` generation (Lucene's
/// `IndexCommit`).
///
/// Deletion policies mark commits with [`IndexCommit::delete`]; the writer removes the
/// files of deleted commits at its next cleanup. Two commits compare equal when they
/// share directory and generation, and commits order by generation.
#[derive(Debug)]
pub struct IndexCommit {
    dir: PathBuf,
    generation: u64,
    segment_names: Vec<String>,
    files: Vec<String>,
    user_data: BTreeMap<String, String>,
    deleted: AtomicBool,
}

impl Clone for IndexCommit {
    fn clone(&self) -> Self {
        Self {
            dir: self.dir.clone(),
            generation: self.generation,
            segment_names: self.segment_names.clone(),
            files: self.files.clone(),
            user_data: self.user_data.clone(),
            deleted: AtomicBool::new(self.deleted.load(AtomicOrdering::Relaxed)),
        }
    }
}

impl PartialEq for IndexCommit {
    fn eq(&self, other: &Self) -> bool {
        self.dir == other.dir && self.generation == other.generation
    }
}

impl Eq for IndexCommit {}

impl PartialOrd for IndexCommit {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for IndexCommit {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.generation.cmp(&other.generation)
    }
}

impl IndexCommit {
    /// Parses commit `generation` from `dir`.
    ///
    /// # Errors
    /// [`Error::Corrupt`] if the commit's `segments_N` cannot be read.
    pub fn open(dir: impl AsRef<Path>, generation: u64) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let infos = SegmentInfos::read(&dir, generation)?;
        Ok(Self::from_infos(&dir, generation, &infos))
    }

    pub(crate) fn from_infos(dir: &Path, generation: u64, infos: &SegmentInfos) -> Self {
        Self::from_infos_with(dir, generation, infos, &HashMap::new())
    }

    /// Like [`Self::from_infos`], taking each segment's files from `written` (the
    /// lists the writer recorded as it laid the segments out) and falling back to
    /// the native extension set for segments it does not know.
    pub(crate) fn from_infos_with(
        dir: &Path,
        generation: u64,
        infos: &SegmentInfos,
        written: &HashMap<String, Vec<String>>,
    ) -> Self {
        let mut files = vec![segments_file(generation)];
        let lucene_name = crate::index::lucene::lucene_segments_file(generation);
        if lucene_name != segments_file(generation) {
            files.push(lucene_name);
        }
        for s in &infos.segments {
            files.extend(
                written
                    .get(&s.name)
                    .cloned()
                    .unwrap_or_else(|| segment_files(s)),
            );
        }
        Self {
            dir: dir.to_path_buf(),
            generation,
            segment_names: infos.segments.iter().map(|s| s.name.clone()).collect(),
            files,
            user_data: infos.user_data.clone(),
            deleted: AtomicBool::new(false),
        }
    }

    /// A copy with the same identity but its own (clear) deleted flag — deletion
    /// policies wrap commits to suppress deletions (Lucene's `SnapshotCommitPoint`).
    pub(crate) fn shadow(&self) -> Self {
        Self {
            dir: self.dir.clone(),
            generation: self.generation,
            segment_names: self.segment_names.clone(),
            files: self.files.clone(),
            user_data: self.user_data.clone(),
            deleted: AtomicBool::new(false),
        }
    }

    /// The commit's `segments_N` generation.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// The directory the index lives in.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The commit's `segments_N` file name (Lucene's base-36 naming).
    #[must_use]
    pub fn segments_file_name(&self) -> String {
        crate::index::lucene::lucene_segments_file(self.generation)
    }

    /// How many segments the commit references.
    #[must_use]
    pub const fn segment_count(&self) -> usize {
        self.segment_names.len()
    }

    /// The commit's user data (Lucene's `getUserData`): key/value pairs carried with the
    /// commit, written from `IndexWriterConfig::commit_user_data`.
    #[must_use]
    pub const fn user_data(&self) -> &BTreeMap<String, String> {
        &self.user_data
    }

    /// Marks this commit deletable: the writer's next cleanup removes its files
    /// (deletion policies call this; see [`crate::index::IndexDeletionPolicy`]).
    pub fn delete(&self) {
        self.deleted.store(true, AtomicOrdering::Relaxed);
    }

    /// Whether [`IndexCommit::delete`] has been called on this commit.
    #[must_use]
    pub fn is_deleted(&self) -> bool {
        self.deleted.load(AtomicOrdering::Relaxed)
    }

    /// Parses the commit's `segments_N`.
    pub(crate) fn infos(&self) -> Result<SegmentInfos> {
        SegmentInfos::read(&self.dir, self.generation)
    }

    /// Every file this commit references: its `segments_N`, each segment's data files,
    /// and the deletions files of the exact generations the commit pins.
    #[must_use]
    pub fn file_names(&self) -> &[String] {
        &self.files
    }
}

/// Generations of every `segments_N` in `dir`, ascending.
pub fn all_commit_generations(dir: &Path) -> Result<Vec<u64>> {
    // Lucene names commit points `segments_` + base-36 generation: enumerate
    // every suffix that decodes as base 36 and verify the content agrees
    let mut gens = Vec::new();
    for e in fs::read_dir(dir)? {
        let name = e?.file_name();
        let lossy = name.to_string_lossy().into_owned();
        let Some(suffix) = lossy.strip_prefix(PREFIX) else {
            continue;
        };
        if suffix.is_empty() || !suffix.chars().all(|c| c.is_ascii_alphanumeric()) {
            continue;
        }
        let Ok(g) = u64::from_str_radix(suffix, 36) else {
            continue;
        };
        let agrees = std::fs::read(dir.join(name)).is_ok_and(|data| {
            !crate::index::lucene::is_lucene_segments(&data)
                || crate::index::lucene::segments_generation_from_header(&data) == Some(g)
        });
        if agrees {
            gens.push(g);
        }
    }
    gens.sort_unstable();
    gens.dedup();
    Ok(gens)
}

/// Writes `data` to `path` WITHOUT fsync — Lucene's NRT semantics: `flush` only makes the
/// segment visible to `get_reader`; durability is deferred to `commit`, which syncs every
/// pending file before publishing `segments_N`. A crash between flush and commit may leave
/// garbage files, which are unreferenced and removed by the next commit.
pub fn write_unsynced(path: &Path, data: &[u8]) -> Result<()> {
    let mut f = File::create(path)?;
    f.write_all(data)?;
    Ok(())
}

/// fsyncs a previously written file through a write handle (see [`write_synced`]). Files that
/// vanished since (deleted before the commit landed) are skipped.
pub fn sync_file(path: &Path) -> Result<()> {
    match OpenOptions::new().write(true).open(path) {
        Ok(f) => f.sync_all()?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

/// Best-effort directory fsync so renames survive a crash (no-op where unsupported).
pub fn sync_dir(dir: &Path) {
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
}
