//! Reads Apache Lucene's container files (`segments_N` v11, `.si`, `.fnm`, `.liv`)
//! and Lucene90 stored fields (`.fdt`/`.fdx`/`.fdm`) — the inverse of the verified
//! writers in this module tree.
//!
//! Stored documents decode into the native record representation (field number, tag,
//! value) so the document/highlight paths work unchanged over either format.

#![allow(unsafe_code)]
#![allow(dead_code)]
#![allow(clippy::wildcard_imports)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::indexing_slicing
)]

use super::*;
use crate::codec::store::In;
use crate::document::{DocValuesType, IndexOptions, VectorSim};
use crate::error::{Result, corrupt};
use crate::index::field_infos::{FieldInfo, FieldInfos};
use crate::index::live_docs::LiveDocs;
use crate::index::segment::{FieldStats, SegmentInfo};
use crate::search::{MissingValue, Selector, SortField, SortOrder};
use memmap2::{Mmap, MmapOptions};
use std::collections::HashMap;
use std::path::Path;

/// How a segment's files resolve: plain files in the index directory, or slices
/// of the segment's compound file. Lucene packs every segment file except `.si`
/// (and the deletions it gains later) into the `.cfs`; the `.cfe` entry table
/// maps the segment-name-stripped file name to an offset/length of the `.cfs`.
pub enum SegmentFiles {
    Plain {
        dir: std::path::PathBuf,
        name: String,
    },
    Compound {
        cfs: std::fs::File,
        entries: HashMap<String, (u64, u64)>,
        name: String,
    },
}

/// Whether the `.si` marks the segment compound — parsed ahead of the full read
/// because the `.fnm` it precedes lives inside the `.cfs`.
fn si_uses_compound(data: &[u8]) -> Result<bool> {
    let (codec, version, _, _, pos) = parse_index_header(data, ".si")?;
    if codec != "Lucene90SegmentInfo" || version != 0 {
        return Err(corrupt(format!(".si: unsupported {codec} v{version}")));
    }
    let mut i = In::new(data, pos);
    let _ = (i.read_int_le(), i.read_int_le(), i.read_int_le());
    let has_min_version = i.read_byte();
    if has_min_version != 0 {
        let _ = (i.read_int_le(), i.read_int_le(), i.read_int_le());
    }
    let _max_doc = i.read_int_le();
    Ok(i.read_byte() == 1)
}

impl SegmentFiles {
    /// Opens the accessor, following the compound flag from the segment's `.si`.
    ///
    /// # Errors
    /// On missing files or malformed `.cfe`.
    pub fn open(dir: &Path, name: &str) -> Result<Self> {
        let si_data = std::fs::read(dir.join(format!("{name}.si")))?;
        if !si_uses_compound(&si_data)? {
            return Ok(Self::Plain {
                dir: dir.to_path_buf(),
                name: name.to_string(),
            });
        }
        let cfe = std::fs::read(dir.join(format!("{name}.cfe")))?;
        verify_lucene_footer(&cfe, ".cfe")?;
        let (codec, version, _, _, pos) = parse_index_header(&cfe, ".cfe")?;
        if codec != "Lucene90CompoundEntries" || version != 0 {
            return Err(corrupt(format!(".cfe: unsupported {codec} v{version}")));
        }
        let mut i = In::new(&cfe, pos);
        let count = i.read_vint();
        let mut entries = HashMap::with_capacity(count as usize);
        for _ in 0..count {
            let file = read_lucene_string(&mut i, ".cfe")?;
            let offset = i.read_long();
            let len = i.read_long();
            entries.insert(file, (offset, len));
        }
        let cfs = std::fs::File::open(dir.join(format!("{name}.cfs")))?;
        Ok(Self::Compound {
            cfs,
            entries,
            name: name.to_string(),
        })
    }

    /// The segment's name (with its leading underscore).
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Plain { name, .. } | Self::Compound { name, .. } => name,
        }
    }

    /// Maps the segment file with `part` (`.fnm`, `_{suffix}.doc`).
    ///
    /// # Errors
    /// When the file is absent or the OS map fails.
    pub fn mmap(&self, part: &str) -> Result<Mmap> {
        match self {
            Self::Plain { dir, .. } => {
                let path = dir.join(format!("{}{}", self.name(), part));
                // the OS error names the segment file: a map failure on Windows
                // (e.g. a zero-length file) is meaningless without it
                let f = std::fs::File::open(&path).map_err(|e| {
                    crate::error::Error::Corrupt(format!(
                        "{}{}: open failed: {e}",
                        self.name(),
                        part
                    ))
                })?;
                // SAFETY: index files are written once and never modified in place.
                // SAFETY: index files are written once and never modified in place.
                unsafe { Mmap::map(&f) }.map_err(|e| {
                    crate::error::Error::Corrupt(format!(
                        "{}{}: map failed: {e}",
                        self.name(),
                        part
                    ))
                })
            }
            Self::Compound { cfs, entries, .. } => {
                // compound entries carry full segment file names, like the part
                // the Plain arm builds
                let key = format!("{}{}", self.name(), part);
                let Some(&(offset, len)) = entries.get(&key) else {
                    return Err(corrupt(format!(
                        ".cfs: {}{} is not in the compound file",
                        self.name(),
                        part
                    )));
                };
                let len = usize::try_from(len).map_err(|_| corrupt(".cfs: entry too large"))?;
                // SAFETY: compound entries are read-only slices of a read-only
                // file; memmap2 rounds non-page-aligned offsets itself.
                Ok(unsafe { MmapOptions::new().offset(offset).len(len).map(cfs)? })
            }
        }
    }

    /// Maps the segment file with `part`, `None` when it does not exist.
    ///
    /// # Errors
    /// When the OS map fails.
    pub fn mmap_opt(&self, part: &str) -> Result<Option<Mmap>> {
        match self {
            Self::Plain { dir, .. } => {
                match std::fs::File::open(dir.join(format!("{}{}", self.name(), part))) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                    Err(e) => Err(crate::error::Error::Corrupt(format!(
                        "{}{}: open failed: {e}",
                        self.name(),
                        part
                    ))),
                    Ok(f) => {
                        // SAFETY: index files are written once and never modified in place.
                        unsafe { Mmap::map(&f) }.map(Some).map_err(|e| {
                            crate::error::Error::Corrupt(format!(
                                "{}{}: map failed: {e}",
                                self.name(),
                                part
                            ))
                        })
                    }
                }
            }
            Self::Compound { entries, .. } => {
                let key = format!("{}{}", self.name(), part);
                if entries.contains_key(&key) {
                    Ok(Some(self.mmap(part)?))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Reads the segment file with `part`.
    ///
    /// # Errors
    /// When the file is absent or the OS read fails.
    pub fn read(&self, part: &str) -> Result<Vec<u8>> {
        Ok(self.mmap(part)?.to_vec())
    }

    /// Reads the segment file with `part`, `None` when it does not exist.
    ///
    /// # Errors
    /// When the OS read fails.
    pub fn read_opt(&self, part: &str) -> Result<Option<Vec<u8>>> {
        match self {
            Self::Plain { dir, .. } => {
                match std::fs::read(dir.join(format!("{}{}", self.name(), part))) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                    Err(e) => Err(e.into()),
                    Ok(data) => Ok(Some(data)),
                }
            }
            Self::Compound { entries, .. } => {
                let key = format!("{}{}", self.name(), part);
                if entries.contains_key(&key) {
                    Ok(Some(self.read(part)?))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Whether the segment carries the file with `part`.
    #[must_use]
    pub fn exists(&self, part: &str) -> bool {
        match self {
            Self::Plain { dir, .. } => dir.join(format!("{}{}", self.name(), part)).is_file(),
            Self::Compound { entries, .. } => {
                entries.contains_key(&format!("{}{}", self.name(), part))
            }
        }
    }
}

/// One segment of a `segments_N` commit point (Lucene's `SegmentCommitInfo`).
#[derive(Clone, Debug)]
pub struct LuceneSegmentCommit {
    pub name: String,
    pub id: [u8; 16],
    pub codec: String,
    pub del_gen: i64,
    pub del_count: u32,
    /// The field-infos update generation (-1 = none): `>= 0` selects the
    /// `_X_N.fnm` update file that replaces the segment's base field infos.
    pub field_infos_gen: i64,
    /// The doc-values update generation (-1 = none): `>= 0` selects the
    /// `_X_N_{suffix}.dvd/.dvm` update files carrying updated columns.
    pub doc_values_gen: i64,
    pub soft_del_count: u32,
    pub max_doc: u32,
    /// The commit's per-segment file set: Lucene records the field-infos update
    /// files here (deletions ride `del_gen`).
    pub files: Vec<String>,
    /// Per field number, the doc-values update generations (dvUpdatesFiles).
    pub dv_updates: Vec<(u32, Vec<String>)>,
}

/// A parsed commit point (Lucene's `SegmentInfos`).
#[derive(Clone, Debug)]
pub struct LuceneInfos {
    pub generation: u64,
    pub counter: u64,
    pub segments: Vec<LuceneSegmentCommit>,
    pub user_data: Vec<(String, String)>,
}

/// Parses the index header every Lucene file starts with: BE magic, codec name,
/// BE version, 16-byte id, suffix string. Returns the fields and the body start.
pub fn parse_index_header(
    data: &[u8],
    file: &str,
) -> Result<(String, u32, [u8; 16], String, usize)> {
    if data.len() < 4 || data.get(..4) != Some(&LUCENE_MAGIC.to_be_bytes()[..]) {
        return Err(corrupt(format!("{file}: bad header magic")));
    }
    let mut i = In::new(data, 4);
    let codec = read_lucene_string(&mut i, file)?;
    let mut version_bytes = [0u8; 4];
    for b in &mut version_bytes {
        *b = i.read_byte();
    }
    let version = u32::from_be_bytes(version_bytes);
    let mut id = [0u8; 16];
    for b in &mut id {
        *b = i.read_byte();
    }
    let suffix = read_lucene_string(&mut i, file)?;
    Ok((codec, version, id, suffix, i.pos))
}

/// The codec name of a Lucene index-header file, without validating the rest.
fn header_codec(data: &[u8]) -> Option<String> {
    if data.len() < 4 || data.get(..4) != Some(&LUCENE_MAGIC.to_be_bytes()[..]) {
        return None;
    }
    let mut i = In::new(data, 4);
    read_lucene_string(&mut i, "").ok()
}

/// Lucene's `writeString`: vint length + UTF-8 bytes.
pub fn read_lucene_string(i: &mut In<'_>, file: &str) -> Result<String> {
    let len = i.read_vint() as usize;
    let bytes = i
        .data
        .get(i.pos..i.pos + len)
        .ok_or_else(|| corrupt(format!("{file}: truncated string")))?;
    i.pos += len;
    String::from_utf8(bytes.to_vec()).map_err(|_| corrupt(format!("{file}: bad UTF-8")))
}

/// Lucene's `writeMapOfStrings`.
fn read_string_map(i: &mut In<'_>, file: &str) -> Result<Vec<(String, String)>> {
    let count = i.read_vint() as usize;
    let mut out = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        let key = read_lucene_string(i, file)?;
        let value = read_lucene_string(i, file)?;
        out.push((key, value));
    }
    Ok(out)
}

/// Lucene's `writeSetOfStrings`.
fn read_string_set(i: &mut In<'_>, file: &str) -> Result<Vec<String>> {
    let count = i.read_vint() as usize;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        out.push(read_lucene_string(i, file)?);
    }
    Ok(out)
}

/// Validates a Lucene footer: BE ~magic + BE algorithm 0 + BE CRC32 over the file
/// bytes plus the footer's own magic and algorithm bytes.
pub fn verify_lucene_footer(data: &[u8], file: &str) -> Result<()> {
    let n = data.len();
    if n < 16 {
        return Err(corrupt(format!("{file}: too short for a footer")));
    }
    let expected_magic = (!LUCENE_MAGIC).to_be_bytes();
    if data[n - 16..n - 12] != expected_magic {
        return Err(corrupt(format!("{file}: bad footer magic")));
    }
    if data[n - 12..n - 8] != [0, 0, 0, 0] {
        return Err(corrupt(format!("{file}: bad footer algorithm")));
    }
    // the CRC covers all file bytes plus the 8 footer magic/algorithm bytes —
    // the stored CRC long itself is excluded
    let stored = data
        .get(n - 8..)
        .and_then(|b| <[u8; 8]>::try_from(b).ok())
        .map_or(0, u64::from_be_bytes);
    if u64::from(crc32fast::hash(&data[..n - 8])) != stored {
        return Err(corrupt(format!("{file}: footer checksum mismatch")));
    }
    Ok(())
}

/// Whether `.si` bytes carry Lucene's `Lucene90SegmentInfo` codec.
#[must_use]
pub fn is_lucene_si(data: &[u8]) -> bool {
    header_codec(data).as_deref() == Some("Lucene90SegmentInfo")
}

/// The generation a Lucene `segments_N` header carries (its suffix, base-36).
#[must_use]
pub fn segments_generation_from_header(data: &[u8]) -> Option<u64> {
    if header_codec(data).as_deref() != Some("segments") {
        return None;
    }
    let mut i = In::new(data, 4);
    let codec_len = i.read_vint() as usize;
    i.pos += codec_len + 4 + 16;
    let suffix_len = i.read_vint() as usize;
    let suffix = data.get(i.pos..i.pos + suffix_len)?;
    u64::from_str_radix(std::str::from_utf8(suffix).ok()?, 36).ok()
}

/// Whether a `segments_N` file carries Lucene's layout (codec `segments`).
#[must_use]
pub fn is_lucene_segments(data: &[u8]) -> bool {
    header_codec(data).as_deref() == Some("segments")
}

/// Lucene's `segments_N` file name: `segments_` + base-36 generation
/// (`SegmentInfos.getSegmentFileName`).
#[must_use]
pub fn lucene_segments_file(generation: u64) -> String {
    format!("segments_{}", base36(generation))
}

/// A `u64` in base 36 (Lucene's `Long.toString(generation, MAX_RADIX)`): most
/// significant digit first.
#[must_use]
pub fn base36(mut g: u64) -> String {
    let mut digits = Vec::new();
    loop {
        digits.push(BASE36[usize::try_from(g % 36).unwrap_or(0)]);
        g /= 36;
        if g == 0 {
            break;
        }
    }
    digits.reverse();
    String::from_utf8(digits).unwrap_or_default()
}

/// Reads a `segments_N` commit point in Lucene's v11 layout. Every segment's
/// `max_doc` comes from its `.si`.
///
/// # Errors
/// On malformed files.
pub fn read_segments_n(dir: &Path, generation: u64) -> Result<LuceneInfos> {
    let file = lucene_segments_file(generation);
    let data = std::fs::read(dir.join(&file))?;
    verify_lucene_footer(&data, &file)?;
    let (_, version, _, _, pos) = parse_index_header(&data, &file)?;
    if version != SEGMENTS_VERSION {
        return Err(corrupt(format!(
            "{file}: unsupported version {version} (expected {SEGMENTS_VERSION})"
        )));
    }
    let mut i = In::new(&data, pos);
    // version major/minor/bugfix, then indexCreatedVersionMajor
    let major = i.read_vint();
    let _minor = i.read_vint();
    let _bugfix = i.read_vint();
    let _index_created_version = i.read_vint();
    if major != LUCENE_VERSION.0 {
        return Err(corrupt(format!("{file}: version {major}")));
    }
    let _version_counter = be_long(&mut i)?;
    let counter = i.read_vlong();
    let n = be_int(&mut i)?;
    if n < 0 {
        return Err(corrupt(format!("{file}: negative segment count")));
    }
    if n > 0 {
        // minSegmentVersion
        let _ = (i.read_vint(), i.read_vint(), i.read_vint());
    }
    let mut segments = Vec::with_capacity(usize::try_from(n).unwrap_or(1024));
    for _ in 0..n {
        let name = read_lucene_string(&mut i, &file)?;
        let mut id = [0u8; 16];
        for b in &mut id {
            *b = i.read_byte();
        }
        let codec = read_lucene_string(&mut i, &file)?;
        let del_gen = be_long(&mut i)?;
        let del_count = be_int(&mut i)?;
        if del_count < 0 {
            return Err(corrupt(format!("{file}: negative delCount for {name}")));
        }
        let field_infos_gen = be_long(&mut i)?;
        let doc_values_gen = be_long(&mut i)?;
        let soft_del_count = be_int(&mut i)?;
        if soft_del_count < 0 {
            return Err(corrupt(format!("{file}: negative softDelCount for {name}")));
        }
        // the commit info's own id: absent (0) or 16 bytes (1)
        if i.read_byte() != 0 {
            let _ = take_bytes(&mut i, 16)?;
        }
        let files = read_string_set(&mut i, &file)?;
        let dv_updates_len = be_int(&mut i)?;
        let mut dv_updates = Vec::with_capacity(usize::try_from(dv_updates_len).unwrap_or(0));
        for _ in 0..dv_updates_len {
            let field = be_int(&mut i)?;
            let gens = read_string_set(&mut i, &file)?;
            let field = u32::try_from(field).unwrap_or(u32::MAX);
            dv_updates.push((field, gens));
        }
        let dv_overlays = be_int(&mut i)?;
        for _ in 0..dv_overlays {
            let _field = be_int(&mut i)?;
            let _base_gen = be_long(&mut i)?;
            let deltas = be_int(&mut i)?;
            let _ = take_bytes(&mut i, usize::try_from(deltas).unwrap_or(0) * 8)?;
        }
        // max_doc lives in the .si, not in segments_N
        let max_doc = read_si_max_doc(dir, &name)?;
        segments.push(LuceneSegmentCommit {
            name,
            id,
            codec,
            del_gen,
            del_count: u32::try_from(del_count).unwrap_or(u32::MAX),
            field_infos_gen,
            doc_values_gen,
            max_doc,
            soft_del_count: u32::try_from(soft_del_count).unwrap_or(u32::MAX),
            files,
            dv_updates,
        });
    }
    let user_data = read_string_map(&mut i, &file)?;
    Ok(LuceneInfos {
        generation,
        counter,
        segments,
        user_data,
    })
}

fn be_long(i: &mut In<'_>) -> Result<i64> {
    let b = take_bytes(i, 8)?;
    <[u8; 8]>::try_from(b)
        .map(i64::from_be_bytes)
        .map_err(|_| corrupt("truncated meta"))
}

fn be_int(i: &mut In<'_>) -> Result<i32> {
    let b = take_bytes(i, 4)?;
    <[u8; 4]>::try_from(b)
        .map(i32::from_be_bytes)
        .map_err(|_| corrupt("truncated meta"))
}

/// A `.si`'s recorded file set (the segment's base files, `.si` included) —
/// parsed without the field infos because the sort section that needs them
/// comes after the files.
///
/// # Errors
/// On malformed files.
pub fn read_si_files(dir: &Path, name: &str) -> Result<Vec<String>> {
    let file = format!("{name}.si");
    let data = std::fs::read(dir.join(&file))?;
    verify_lucene_footer(&data, &file)?;
    let (codec, _, _, _, pos) = parse_index_header(&data, &file)?;
    if codec != "Lucene90SegmentInfo" {
        return Err(corrupt(format!(".si: unsupported {codec}")));
    }
    let mut i = In::new(&data, pos);
    let _ = (i.read_int_le(), i.read_int_le(), i.read_int_le());
    let has_min_version = i.read_byte();
    if has_min_version != 0 {
        let _ = (i.read_int_le(), i.read_int_le(), i.read_int_le());
    }
    let _max_doc = i.read_int_le();
    let _compound = i.read_byte();
    let _has_blocks = i.read_byte();
    let _diagnostics = read_string_map(&mut i, &file)?;
    read_string_set(&mut i, &file)
}

/// Just a `.si`'s maxDoc (header + version fields + the int after hasMinVersion).
fn read_si_max_doc(dir: &Path, name: &str) -> Result<u32> {
    let file = format!("{name}.si");
    let data = std::fs::read(dir.join(&file))?;
    let (_, _, _, _, pos) = parse_index_header(&data, &file)?;
    let mut i = In::new(&data, pos);
    let _ = (i.read_int_le(), i.read_int_le(), i.read_int_le());
    let has_min_version = i.read_byte();
    if has_min_version != 0 {
        let _ = (i.read_int_le(), i.read_int_le(), i.read_int_le());
    }
    Ok(u32::try_from(i.read_int_le()).unwrap_or(0))
}

/// A parsed `.si` (`Lucene99SegmentInfoFormat`).
pub struct LuceneSi {
    pub id: [u8; 16],
    pub max_doc: u32,
    pub files: Vec<String>,
    pub index_sort: Option<Vec<SortField>>,
}

/// Reads `_X.si`. The segment's field infos come separately from `.fnm`.
///
/// # Errors
/// On malformed files or an unsupported sort provider.
pub fn read_si(data: &[u8], fields: &FieldInfos) -> Result<LuceneSi> {
    let file = ".si";
    verify_lucene_footer(data, file)?;
    let (codec, version, id, _, pos) = parse_index_header(data, file)?;
    if codec != "Lucene90SegmentInfo" || version != 0 {
        return Err(corrupt(format!(".si: unsupported {codec} v{version}")));
    }
    let mut i = In::new(data, pos);
    let _ = (i.read_int_le(), i.read_int_le(), i.read_int_le());
    let has_min_version = i.read_byte();
    if has_min_version != 0 {
        let _ = (i.read_int_le(), i.read_int_le(), i.read_int_le());
    }
    let max_doc = u32::try_from(i.read_int_le()).unwrap_or(0);
    let _compound = i.read_byte();
    let _has_blocks = i.read_byte();
    let _diagnostics = read_string_map(&mut i, file)?;
    let files = read_string_set(&mut i, file)?;
    let _attributes = read_string_map(&mut i, file)?;
    let sort_count = i.read_vint();
    let mut index_sort = Vec::new();
    for _ in 0..sort_count {
        index_sort.push(read_sort_field(&mut i, fields)?);
    }
    Ok(LuceneSi {
        id,
        max_doc,
        files,
        index_sort: (!index_sort.is_empty()).then_some(index_sort),
    })
}

/// Restores the missing placement from a numeric sentinel. The sentinel sits
/// at the requested END OF RESULTS after the reverse flag flips the comparison
/// (see `write_sort_field`): a low sentinel sorts first ascending but last
/// descending.
fn apply_numeric_missing(
    field: &mut SortField,
    i: &mut In<'_>,
    type_name: &str,
    reverse: i32,
) -> Result<()> {
    let low = match type_name {
        "LONG" => i.read_long() as i64 == i64::MIN,
        "DOUBLE" => {
            // the stored bits are the sortable transform of the f64 bits,
            // which is its own inverse
            f64::from_bits(crate::index::doc_values::sortable_f64_bits(i.read_long()))
                == f64::NEG_INFINITY
        }
        _ => return Err(corrupt(".si: unsupported sort type")),
    };
    if low == (reverse == 0) {
        field.missing = MissingValue::First;
    } else {
        field.missing = MissingValue::Last;
    }
    Ok(())
}

/// Inverts [`super::write_sort_field`]: provider name already consumed.
fn read_sort_field(i: &mut In<'_>, fields: &FieldInfos) -> Result<SortField> {
    let provider = read_lucene_string(i, ".si")?;
    let name = read_lucene_string(i, ".si")?;
    let info = fields.get(&name);
    let multi = info.is_some_and(|f| f.dv_multi);
    let kind = info.and_then(|f| f.doc_values);
    let mut field = SortField::new(name, SortOrder::Asc, MissingValue::Last);
    let numeric = kind.is_some_and(DocValuesType::is_numeric);
    if provider == "SortField" {
        let type_name = read_lucene_string(i, ".si")?;
        let reverse = i.read_int_le();
        field.order = if reverse == 1 {
            SortOrder::Desc
        } else {
            SortOrder::Asc
        };
        let missing_flag = i.read_int_le();
        if numeric {
            if multi {
                let _max_selector = i.read_int_le();
            }
            if missing_flag == 1 {
                apply_numeric_missing(&mut field, i, &type_name, reverse)?;
            }
        } else {
            if type_name != "STRING" {
                return Err(corrupt(".si: unsupported sort type"));
            }
            // 1 = STRING_FIRST, anything else STRING_LAST (or no missing value)
            field.missing = if missing_flag == 1 {
                MissingValue::First
            } else {
                MissingValue::Last
            };
        }
        Ok(field)
    } else if provider == "SortedNumericSortField" {
        // the numeric provider serializes its type name and, when a missing
        // value is set, the concrete sentinel after the selector
        let type_name = read_lucene_string(i, ".si")?;
        let reverse = i.read_int_le();
        let selector = i.read_int_le();
        let missing_flag = i.read_int_le();
        field.order = if reverse == 1 {
            SortOrder::Desc
        } else {
            SortOrder::Asc
        };
        field.selector = if selector == 1 {
            Selector::Max
        } else {
            Selector::Min
        };
        if missing_flag == 1 {
            apply_numeric_missing(&mut field, i, &type_name, reverse)?;
        }
        Ok(field)
    } else if provider == "SortedSetSortField" {
        let reverse = i.read_int_le();
        let selector = i.read_int_le();
        let missing_kind = i.read_int_le();
        field.order = if reverse == 1 {
            SortOrder::Desc
        } else {
            SortOrder::Asc
        };
        field.selector = if selector == 1 {
            Selector::Max
        } else {
            Selector::Min
        };
        // 1 = STRING_FIRST, 2 = STRING_LAST, 0 = unset
        field.missing = if missing_kind == 1 {
            MissingValue::First
        } else {
            MissingValue::Last
        };
        Ok(field)
    } else {
        Err(corrupt(format!(
            ".si: unsupported sort provider {provider}"
        )))
    }
}

/// Restores the crate's doc-values kind from the field's attribute map: the
/// f64/binary distinctions ride the attributes (Lucene treats them as opaque;
/// binary restores multi-valued `SORTED_SET` fields whose default reopen type is
/// keyword).
fn restore_dv_kind(
    attributes: &[(String, String)],
    doc_values: Option<DocValuesType>,
) -> Option<DocValuesType> {
    let has = |v: &str| {
        attributes
            .iter()
            .any(|(k, val)| k == "lucene-rs.dv" && val == v)
    };
    if has("f64") {
        Some(DocValuesType::F64)
    } else if has("binary") {
        Some(DocValuesType::Binary)
    } else {
        doc_values
    }
}

/// Per-field codec dispatch: this engine writes (and reads) exactly one format
/// per tier — reject anything else loudly instead of silently dropping the
/// field at open.
///
/// # Errors
fn validate_per_field_formats(attributes: &[(String, String)]) -> Result<()> {
    for (key, value) in attributes {
        let unsupported = match key.as_str() {
            "PerFieldPostingsFormat.format" => value != "Lucene104",
            "PerFieldDocValuesFormat.format" => value != "Lucene90",
            "PerFieldKnnVectorsFormat.format" => {
                value != crate::index::lucene::vectors::VECTORS_FORMAT
                    && value != crate::index::lucene::quantized::QUANT_FORMAT
            }
            "PerFieldPostingsFormat.suffix"
            | "PerFieldDocValuesFormat.suffix"
            | "PerFieldKnnVectorsFormat.suffix" => value != "0",
            _ => false,
        };
        if unsupported {
            return Err(corrupt(format!(
                ".fnm: unsupported per-field format {key}={value}"
            )));
        }
    }
    Ok(())
}

/// The field's point value kind and dimension count: 8-byte points are i64
/// unless the attribute map restores the crate's f64 distinction (the on-disk
/// bytes are the same domain).
///
/// # Errors
fn read_point_kind(
    i: &mut In<'_>,
    attributes: &[(String, String)],
) -> Result<(Option<DocValuesType>, u32, u32)> {
    let dims = i.read_vint();
    if dims == 0 {
        return Ok((None, 0, 0));
    }
    let index_dims = i.read_vint();
    if index_dims != dims {
        return Err(corrupt(format!(
            ".fnm: point index dims {index_dims} != dims {dims}"
        )));
    }
    match i.read_vint() {
        8 => {
            let f64_points = attributes
                .iter()
                .any(|(k, v)| k == "lucene-rs.point" && v == "f64");
            Ok((
                Some(if f64_points {
                    DocValuesType::F64
                } else {
                    DocValuesType::I64
                }),
                dims,
                8,
            ))
        }
        4 => Ok((Some(DocValuesType::I64), dims, 4)),
        v => Err(corrupt(format!(".fnm: bad point num bytes {v}"))),
    }
}

/// Reads `_X.fnm` (`Lucene94FieldInfos`, version 2) into the crate's field infos.
///
/// # Errors
/// On malformed files.
pub fn read_fnm(data: &[u8]) -> Result<FieldInfos> {
    let file = ".fnm";
    verify_lucene_footer(data, file)?;
    let (codec, version, _, _, start) = parse_index_header(data, file)?;
    if codec != "Lucene94FieldInfos" || version != 2 {
        return Err(corrupt(format!(".fnm: unsupported {codec} v{version}")));
    }
    let mut i = In::new(data, start);
    let count = i.read_vint();
    let mut infos = FieldInfos::default();
    for _ in 0..count {
        let name = read_lucene_string(&mut i, file)?;
        let number = i.read_vint();
        let bits = i.read_byte();
        let index_options = match i.read_byte() {
            0 => IndexOptions::None,
            1 => IndexOptions::Docs,
            2 => IndexOptions::DocsAndFreqs,
            3 => IndexOptions::DocsAndFreqsAndPositions,
            4 => IndexOptions::DocsAndFreqsAndPositionsAndOffsets,
            v => return Err(corrupt(format!(".fnm: bad index options {v}"))),
        };
        // OMIT_NORMS (0x2) is only meaningful for indexed fields; 0x8 marks the
        // soft-deletes field (Lucene94FieldInfosFormat.SOFT_DELETES_FIELD)
        let omits_norms = bits & 0x2 != 0;
        let soft_deletes = bits & 0x8 != 0;
        let store_payloads = bits & 0x4 != 0; // STORE_PAYLOADS
        let has_norms = index_options == IndexOptions::None || !omits_norms;
        let dv_type = i.read_byte();
        let (mut doc_values, dv_multi) = match dv_type {
            0 => (None, false),
            1 => (Some(DocValuesType::I64), false),
            2 => (Some(DocValuesType::Binary), false),
            3 => (Some(DocValuesType::Keyword), false),
            4 => (Some(DocValuesType::Keyword), true), // SORTED_SET
            5 => (Some(DocValuesType::I64), true),     // SORTED_NUMERIC
            v => return Err(corrupt(format!(".fnm: bad doc values type {v}"))),
        };
        let _dv_skip_index = i.read_byte();
        let _dv_gen = i.read_long();
        let attributes = read_string_map(&mut i, file)?;
        doc_values = restore_dv_kind(&attributes, doc_values);
        validate_per_field_formats(&attributes)?;
        let vector_quantized = attributes.iter().any(|(k, v)| {
            k == "PerFieldKnnVectorsFormat.format" && v == "Lucene104ScalarQuantizedVectorsFormat"
        });
        let (point_kind, point_dims, point_num_bytes) = read_point_kind(&mut i, &attributes)?;
        let vector_dim = i.read_vint();
        // encoding and similarity follow unconditionally (Lucene's reader reads
        // them even for dimension 0)
        let encoding = i.read_byte();
        let vector = if vector_dim > 0 {
            if encoding != 1 {
                return Err(corrupt(format!(
                    ".fnm: unsupported vector encoding {encoding}"
                )));
            }
            let sim = match i.read_byte() {
                0 => VectorSim::Euclidean,
                1 => VectorSim::DotProduct,
                2 => VectorSim::Cosine,
                v => return Err(corrupt(format!(".fnm: bad similarity {v}"))),
            };
            Some((vector_dim, sim))
        } else {
            let _sim = i.read_byte();
            None
        };
        infos.insert(FieldInfo {
            doc_values,
            name,
            number,
            index_options,
            has_norms,
            point_kind,
            point_dims,
            point_num_bytes,
            vector,
            vector_quantized,
            dv_multi,
            soft_deletes,
            store_payloads,
        })?;
    }
    Ok(infos)
}

/// Reads a `.liv` deletions file (`Lucene90LiveDocsFormat`).
///
/// # Errors
/// On malformed files.
pub fn read_liv(data: &[u8], max_doc: u32) -> Result<LiveDocs> {
    let file = ".liv";
    verify_lucene_footer(data, file)?;
    let (codec, version, _, _, start) = parse_index_header(data, file)?;
    if codec != "Lucene90LiveDocs" || version != 0 {
        return Err(corrupt(format!(".liv: unsupported {codec} v{version}")));
    }
    let mut i = In::new(data, start);
    // dense words only (the reader's sparse path decodes the same words in memory)
    let longs = usize::try_from(max_doc).unwrap_or(0).div_ceil(64);
    let mut words = Vec::with_capacity(longs);
    for _ in 0..longs {
        words.push(i.read_long());
    }
    Ok(LiveDocs::from_words(words, max_doc))
}

/// The image of a `.liv` deletions file (`Lucene90LiveDocsFormat`): dense words,
/// the base-36 del generation as the header suffix.
#[must_use]
pub fn liv_image(id: &[u8; 16], del_gen: u64, words: &[u64]) -> Vec<u8> {
    let mut out = LuceneOut::new();
    index_header(&mut out, "Lucene90LiveDocs", 0, id, &base36(del_gen));
    for &w in words {
        out.write_long(w);
    }
    out.footer();
    out.buf().to_vec()
}

/// The Lucene-backed state of an opened segment. Points and vectors are
/// optional: a segment carries them only when it has such fields.
pub struct LuceneSegmentData {
    /// The segment's file access (plain directory files or `.cfs` slices).
    files: SegmentFiles,
    name: String,
    id: [u8; 16],
    stored: LuceneStoredReader,
    pub(crate) terms: LuceneTermsReader,
    /// Doc values and norms, materialized at open.
    pub(crate) dv: LuceneDvReader,
    /// BKD points, decoded at open (`None` for segments without points).
    pub(crate) points: Option<points_reader::LucenePointsReader>,
    /// Dense vectors with their HNSW graphs (`None` for segments without).
    pub(crate) vectors: Option<vectors_reader::LuceneVectorsReader>,
}

impl LuceneSegmentData {
    /// The segment's file access (plain or compound slices).
    #[must_use]
    pub const fn files(&self) -> &SegmentFiles {
        &self.files
    }

    /// The segment's 16-byte id (every file header carries it).
    #[must_use]
    pub const fn id(&self) -> &[u8; 16] {
        &self.id
    }

    /// Opens the Lucene-format files of segment `name`, returning the segment's
    /// [`SegmentInfo`] (from `.si` + `.fnm`) and the readable state. Compound
    /// segments (the `.si` flag) resolve every file but `.si` through the
    /// segment's `.cfs`.
    ///
    /// # Errors
    /// On malformed files.
    pub fn open(dir: &Path, name: &str) -> Result<(SegmentInfo, Self)> {
        // `.si` always stands alone; it says whether the rest rides in `.cfs`
        let si_bytes = std::fs::read(dir.join(format!("{name}.si")))?;
        let files = SegmentFiles::open(dir, name)?;
        let fnm_bytes = files.read(".fnm")?;
        let fields = read_fnm(&fnm_bytes)?;
        let si = read_si(&si_bytes, &fields)?;
        // the postings files are per-field dispatched under one suffix group
        let postings_suffix = postings_suffix(0);
        let terms = LuceneTermsReader::open(&files, &si.id, &postings_suffix, &fields)?;
        // per-field term stats from the .tmd records; field numbers are
        // index-wide and sparse, so the slots follow the highest number
        let max_number = fields.iter().map(|f| f.number).max().unwrap_or(0);
        let mut stats: Vec<Option<FieldStats>> =
            vec![None; usize::try_from(max_number).unwrap_or(0) + 1];
        for (number, field_terms) in &terms.fields {
            let at = usize::try_from(*number).unwrap_or(usize::MAX);
            if at < stats.len() {
                stats[at] = Some(field_terms.stats());
            }
        }
        let info = SegmentInfo {
            format_version: LUCENE_FORMAT_VERSION,
            name: name.to_string(),
            max_doc: si.max_doc,
            fields,
            stats,
            index_sort: si.index_sort,
            files: si.files,
        };
        let stored = LuceneStoredReader::open(&files, &si.id, si.max_doc)?;
        let dv = LuceneDvReader::open(&files, &si.id, &dv_suffix(0), &info.fields, si.max_doc)?;
        // points have no per-format suffix; vectors ride the per-field one —
        // the HNSW group for plain fields, the quantized format's raw-float
        // delegate for quantized fields (both are Lucene99 flat layouts)
        let points = points_reader::LucenePointsReader::open(&files, &si.id)?;
        let mut vectors = vectors_reader::LuceneVectorsReader::open(
            &files,
            &si.id,
            &crate::index::lucene::vectors::vectors_suffix(0),
        )?;
        if let Some(quant) = vectors_reader::LuceneVectorsReader::open(
            &files,
            &si.id,
            &crate::index::lucene::quantized::quantized_suffix(0),
        )? {
            match &mut vectors {
                Some(v) => v.fields.extend(quant.fields),
                None => vectors = Some(quant),
            }
        }
        Ok((
            info,
            Self {
                files,
                name: name.to_string(),
                id: si.id,
                stored,
                terms,
                dv,
                points,
                vectors,
            },
        ))
    }

    /// One document's stored fields as a native-format record.
    ///
    /// # Errors
    /// On malformed files.
    pub fn stored_raw(&self, doc: u32) -> Result<Vec<u8>> {
        self.stored.raw(doc)
    }

    /// Verifies the stored fields' footers and body checksums, plus the
    /// checksummed footer of every postings and doc values file.
    ///
    /// # Errors
    /// On malformed files.
    pub fn check_integrity(&self) -> Result<()> {
        self.stored.check_integrity()?;
        for part in [
            format!("{}_{}.doc", self.name, postings_suffix(0)),
            format!("{}_{}.pos", self.name, postings_suffix(0)),
            format!("{}_{}.pay", self.name, postings_suffix(0)),
            format!("{}_{}.tim", self.name, postings_suffix(0)),
            format!("{}_{}.tip", self.name, postings_suffix(0)),
            format!("{}_{}.tmd", self.name, postings_suffix(0)),
            format!("{}_{}.dvd", self.name, dv_suffix(0)),
            format!("{}_{}.dvm", self.name, dv_suffix(0)),
            format!("{}.nvd", self.name),
            format!("{}.nvm", self.name),
        ] {
            let Some(data) = self.files.read_opt(&part)? else {
                continue; // optional per field set
            };
            verify_lucene_footer(&data, &format!("{}{}", self.name, part))?;
        }
        Ok(())
    }

    /// The field's terms structures.
    #[must_use]
    pub fn terms_field(&self, number: u32) -> Option<&LuceneFieldTerms> {
        self.terms.field(number)
    }

    /// The decoded doc values column of a field.
    #[must_use]
    pub fn dv_column(&self, number: u32) -> Option<&[Vec<crate::index::doc_values::SortValue>]> {
        self.dv.columns.get(&number).map(Vec::as_slice)
    }

    /// The field's decoded norms.
    #[must_use]
    pub fn norms(&self, number: u32) -> Option<&[u8]> {
        self.dv.norms(number)
    }

    /// Looks up a term's postings state.
    ///
    /// # Errors
    /// On malformed blocks.
    #[must_use]
    pub fn term_meta(
        &self,
        number: u32,
        term: &[u8],
    ) -> Option<crate::codec::postings_reader::TermMeta> {
        self.terms
            .field(number)
            .and_then(|f| self.terms.lookup(f, term))
    }

    /// Every (term, meta) of the field in dictionary order.
    ///
    /// # Errors
    /// On malformed blocks.
    #[must_use]
    pub fn iter_terms(
        &self,
        number: u32,
    ) -> Vec<(Vec<u8>, crate::codec::postings_reader::TermMeta)> {
        self.terms
            .field(number)
            .map_or_else(Vec::new, |f| self.terms.iter_terms(f))
    }
}

/// One `DirectMonotonic` block's meta values.
#[derive(Clone, Copy, Debug)]
struct MonoBlock {
    min: i64,
    avg_inc: f32,
    offset: u64,
    bits: u8,
}

/// A parsed `DirectMonotonicWriter` table: block metas plus the packed data bytes
/// they index into.
struct MonoTable {
    block_shift: u32,
    blocks: Vec<MonoBlock>,
}

impl MonoTable {
    /// Parses `num_blocks` metas from `meta` (the metas stream), the packed data
    /// living in `data` from `base`.
    ///
    /// # Errors
    /// On malformed metas.
    fn parse(meta: &mut In<'_>, num_blocks: usize) -> Result<Self> {
        let mut blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            let min = i64::from_le_bytes(take8(meta)?);
            let avg_inc = f32::from_bits(u32::from_le_bytes(take4(meta)?));
            let offset = u64::from_le_bytes(take8(meta)?);
            let bits = meta.read_byte();
            blocks.push(MonoBlock {
                min,
                avg_inc,
                offset,
                bits,
            });
        }
        Ok(Self {
            block_shift: 0, // set by the caller
            blocks,
        })
    }

    /// The value at `index`; `data` is the whole packed-data file, `base` this
    /// table's data base.
    ///
    /// # Errors
    /// On truncated data.
    fn get(&self, index: usize, data: &[u8], base: usize) -> Result<i64> {
        let block = index >> self.block_shift;
        let in_block = index & ((1usize << self.block_shift) - 1);
        let meta = self
            .blocks
            .get(block)
            .ok_or_else(|| corrupt("monotonic table: index out of range"))?;
        let bits = u32::from(meta.bits);
        // Java evaluates (long) (avgs[block] * blockIndex) in f32
        #[allow(clippy::cast_precision_loss)] // the reference arithmetic is f32
        let expected = meta.min + (meta.avg_inc * in_block as f32) as i64;
        if bits == 0 {
            return Ok(expected);
        }
        // blocks start on the writer's alignment boundary
        let block_start =
            base + usize::try_from(meta.offset).map_err(|_| corrupt("bad block offset"))?;
        let packed = read_direct_bits(data, block_start, in_block, bits)?;
        Ok(expected + packed as i64)
    }
}

fn take4(i: &mut In<'_>) -> Result<[u8; 4]> {
    let b = take_bytes(i, 4)?;
    <[u8; 4]>::try_from(b).map_err(|_| corrupt("truncated meta"))
}

fn take8(i: &mut In<'_>) -> Result<[u8; 8]> {
    let b = take_bytes(i, 8)?;
    <[u8; 8]>::try_from(b).map_err(|_| corrupt("truncated meta"))
}

pub fn take_bytes<'a>(i: &mut In<'a>, len: usize) -> Result<&'a [u8]> {
    i.data
        .get(i.pos..i.pos + len)
        .ok_or_else(|| corrupt("truncated data"))
        .inspect(|_| i.pos += len)
}

/// Reads the `bits`-packed value at `index` of a block starting at `start`
/// (LSB-first packing; the writer's word-width padding is irrelevant inside a
/// block because blocks never share bytes).
fn read_direct_bits(data: &[u8], start: usize, index: usize, bits: u32) -> Result<u64> {
    let mut value = 0u64;
    let mut bitpos = start * 8 + index * bits as usize;
    let mut left = bits;
    let mut shift = 0u32;
    while left > 0 {
        let byte = *data
            .get(bitpos / 8)
            .ok_or_else(|| corrupt("truncated packed data"))?;
        let off = (bitpos % 8) as u32;
        let take = left.min(8 - off);
        value |= u64::from((byte >> off) & ((1u16 << take) - 1) as u8) << shift;
        shift += take;
        bitpos += take as usize;
        left -= take;
    }
    Ok(value)
}

/// Lucene90 stored fields: `.fdm` metas, `.fdx` chunk tables, `.fdt` chunk bodies.
struct LuceneStoredReader {
    fdt: Mmap,
    fdx: Mmap,
    docs: MonoTable,
    pointers: MonoTable,
    docs_base: usize,
    pointers_base: usize,
    num_chunks: usize,
    max_doc: u32,
}

impl LuceneStoredReader {
    /// Opens the stored fields files (`.fdm`/`.fdx`/`.fdt`).
    ///
    /// # Errors
    /// On malformed files.
    fn open(files: &SegmentFiles, id: &[u8; 16], max_doc: u32) -> Result<Self> {
        let fdm = files.read(".fdm")?;
        let fdx = files.mmap(".fdx")?;
        let fdt = files.mmap(".fdt")?;
        verify_lucene_footer(&fdm, ".fdm")?;
        verify_lucene_footer(&fdx, ".fdx")?;
        verify_lucene_footer(&fdt, ".fdt")?;
        let (codec, version, header_id, _, start) = parse_index_header(&fdm, ".fdm")?;
        if codec != "Lucene90FieldsIndexMeta" || version != 1 {
            return Err(corrupt(format!(".fdm: unsupported {codec} v{version}")));
        }
        if &header_id != id {
            return Err(corrupt(".fdm: segment id mismatch"));
        }
        let mut i = In::new(&fdm, start);
        let _chunk_size = i.read_vint();
        let num_docs = i.read_int_le();
        if num_docs != i32::try_from(max_doc).unwrap_or(-1) {
            return Err(corrupt(".fdm: doc count mismatch with .si"));
        }
        let block_shift = u32::try_from(i.read_int_le()).map_err(|_| corrupt(".fdm: shift"))?;
        let num_values = usize::try_from(i.read_int_le()).map_err(|_| corrupt(".fdm: blocks"))?;
        // the tables hold num_values entries over ceil(values / (1 << shift)) blocks
        let num_blocks = num_values.div_ceil(1usize << block_shift);
        let docs_base = usize::try_from(i.read_long()).map_err(|_| corrupt(".fdm: base"))?;
        let mut docs = MonoTable::parse(&mut i, num_blocks)?;
        docs.block_shift = block_shift;
        let pointers_base = usize::try_from(i.read_long()).map_err(|_| corrupt(".fdm: base"))?;
        let mut pointers = MonoTable::parse(&mut i, num_blocks)?;
        pointers.block_shift = block_shift;
        let _data_end = i.read_long();
        let _max_pointer = i.read_long();
        let num_chunks_v = i.read_vlong() as usize;
        if num_values != num_chunks_v.saturating_add(1) {
            return Err(corrupt(".fdm: chunk count mismatch"));
        }
        Ok(Self {
            fdt,
            fdx,
            docs,
            pointers,
            docs_base,
            pointers_base,
            num_chunks: num_chunks_v,
            max_doc,
        })
    }

    /// The chunk containing `doc`: (chunk index, its `.fdt` pointer).
    fn locate_chunk(&self, doc: u32) -> Result<(usize, u64)> {
        if doc >= self.max_doc {
            return Err(corrupt(format!("doc {doc} out of range")));
        }
        // the docs table holds numChunks+1 cumulative doc bases, ascending
        let mut lo = 0usize;
        let mut hi = self.num_chunks;
        while lo + 1 < hi {
            let mid = usize::midpoint(lo, hi);
            let base = self.docs.get(mid, self.fdx_bytes(), self.docs_base)?;
            if u64::try_from(base).unwrap_or(u64::MAX) > u64::from(doc) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let pointer = self
            .pointers
            .get(lo, self.fdx_bytes(), self.pointers_base)?;
        Ok((
            lo,
            u64::try_from(pointer).map_err(|_| corrupt("bad chunk pointer"))?,
        ))
    }

    fn fdx_bytes(&self) -> &[u8] {
        &self.fdx
    }

    /// Decompresses the chunk starting at `pointer` in `.fdt`, returning
    /// `(num_docs, num_stored_fields per doc, lengths per doc, body)`.
    #[allow(clippy::type_complexity)]
    fn chunk(&self, pointer: u64) -> Result<(u32, Vec<i32>, Vec<i32>, Vec<u8>)> {
        let start = usize::try_from(pointer).map_err(|_| corrupt("bad pointer"))?;
        let mut i = In::new(&self.fdt, start);
        let _doc_base = i.read_vint();
        let code = i.read_vint();
        let num_docs = code >> 2;
        let sliced = code & 1 != 0;
        if sliced {
            return Err(corrupt(".fdt: sliced chunks are not produced"));
        }
        let fields = read_stored_ints(&mut i, num_docs as usize)?;
        let lengths = read_stored_ints(&mut i, num_docs as usize)?;
        // LZ4WithPresetDict framing: [vint dictLen][vint blockLen]
        // [vint dictCompLen][vint subCompLen x N][concatenated LZ4 streams]
        let dict_len = i.read_vint() as usize;
        let block_len = i.read_vint() as usize;
        let total = body_capacity(num_docs as usize, &lengths)?;
        let dict_comp = i.read_vint() as usize;
        let mut sub_comps = Vec::new();
        let mut at = dict_len;
        while at < total {
            sub_comps.push(i.read_vint() as usize);
            at += block_len.min(total - at);
        }
        let mut body = decompress_stored_stream(take_bytes(&mut i, dict_comp)?, dict_len, &[])?;
        if body.len() != dict_len {
            return Err(corrupt(".fdt: dict stream too short"));
        }
        for comp in sub_comps {
            let start = body.len();
            let want = block_len.min(total - start);
            // Lucene's window for every sub block is the chunk dictionary only
            // (earlier sub blocks are not addressable)
            let dict = &body[..dict_len];
            let sub = decompress_stored_stream(take_bytes(&mut i, comp)?, want, dict)?;
            body.extend_from_slice(&sub);
        }
        if body.len() != total {
            return Err(corrupt(".fdt: chunk body length mismatch"));
        }
        Ok((num_docs, fields, lengths, body))
    }

    /// One document's stored values as a native-format record.
    ///
    /// # Errors
    /// On malformed files.
    fn raw(&self, doc: u32) -> Result<Vec<u8>> {
        let (chunk_index, pointer) = self.locate_chunk(doc)?;
        let (num_docs, fields, lengths, body) = self.chunk(pointer)?;
        let chunk_base = self
            .docs
            .get(chunk_index, self.fdx_bytes(), self.docs_base)?;
        let in_chunk = doc - u32::try_from(chunk_base).map_err(|_| corrupt("bad chunk base"))?;
        let in_chunk = usize::try_from(in_chunk).map_err(|_| corrupt("bad chunk base"))?;
        if in_chunk >= num_docs as usize {
            return Err(corrupt(".fdt: doc outside its chunk"));
        }
        let mut offset = 0usize;
        for &len in lengths.iter().take(in_chunk) {
            offset += usize::try_from(len).map_err(|_| corrupt("bad length"))?;
        }
        let len = usize::try_from(
            *lengths
                .get(in_chunk)
                .ok_or_else(|| corrupt(".fdt: missing doc length"))?,
        )
        .map_err(|_| corrupt("bad length"))?;
        let record = body.get(offset..offset + len).ok_or_else(|| {
            corrupt(format!(
                ".fdt: truncated body: doc {doc} offset {offset} len {len} body {}",
                body.len()
            ))
        })?;
        let num_fields = usize::try_from(
            *fields
                .get(in_chunk)
                .ok_or_else(|| corrupt(".fdt: missing count"))?,
        )
        .map_err(|_| corrupt("bad count"))?;
        decode_stored_record(record, num_fields)
    }

    /// # Errors
    /// On malformed files.
    fn check_integrity(&self) -> Result<()> {
        for chunk in 0..self.num_chunks {
            let pointer = self
                .pointers
                .get(chunk, self.fdx_bytes(), self.pointers_base)?;
            self.chunk(u64::try_from(pointer).map_err(|_| corrupt("bad pointer"))?)?;
        }
        Ok(())
    }
}

fn body_capacity(num_docs: usize, lengths: &[i32]) -> Result<usize> {
    let total: usize = lengths
        .iter()
        .take(num_docs)
        .map(|&l| usize::try_from(l).map_err(|_| corrupt("bad length")))
        .sum::<Result<usize>>()?;
    Ok(total)
}

/// `StoredFieldsInts.writeInts` inverse: all-equal marker or width-prefixed lanes.
fn read_stored_ints(i: &mut In<'_>, count: usize) -> Result<Vec<i32>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let flag = i.read_byte();
    if flag == 0 {
        let v = i.read_vint();
        return Ok(vec![v as i32; count]);
    }
    let width = usize::from(flag);
    let mut out = Vec::with_capacity(count);
    // full blocks interleave values across `lane_longs` BE longs: value
    // `block_base + i + j * lane_longs` is long `i`'s lane `j`
    let (width, lane_longs, lanes) = match width {
        8 => (8usize, 16usize, 8usize),
        16 => (16, 32, 4),
        32 => (32, 64, 2),
        v => return Err(corrupt(format!(".fdt: bad ints width {v}"))),
    };
    let mut k = 0;
    while count - k >= 128 {
        let mut longs = [0u64; 64];
        for slot in longs.iter_mut().take(lane_longs) {
            *slot = i.read_long();
        }
        for j in 0..lanes {
            let shift = 64 - (j + 1) * width;
            for &l in longs.iter().take(lane_longs) {
                out.push(((l >> shift) as i32) & mask_of(width));
            }
        }
        k += 128;
    }
    for _ in k..count {
        out.push(match width {
            8 => i32::from(i.read_byte()),
            16 => i32::from(i.read_short()),
            _ => i.read_int_le(),
        });
    }
    Ok(out)
}

const fn mask_of(width: usize) -> i32 {
    if width >= 32 {
        i32::MAX
    } else {
        (1i32 << width) - 1
    }
}

/// Decompresses one LZ4 stream to `expected` bytes. Sub blocks of a chunk use
/// the chunk dictionary as their preset window (Lucene's preset-dict mode).
fn decompress_stored_stream(stream: &[u8], expected: usize, dict: &[u8]) -> Result<Vec<u8>> {
    crate::codec::lz4::decompress_with_dict(stream, expected, dict)
        .map_err(|e| corrupt(format!(".fdt: LZ4: {e:?}")))
}

/// Decodes a Lucene90 stored record (fields with type tags) into the native
/// record representation: vint count, then per field vint number + native tag +
/// native value.
fn decode_stored_record(record: &[u8], num_fields: usize) -> Result<Vec<u8>> {
    let mut input = In::new(record, 0);
    let mut out = LuceneOut::new();
    out.write_vint(u32::try_from(num_fields).unwrap_or(u32::MAX));
    for _ in 0..num_fields {
        let info_and_bits = input.read_vlong();
        let number = (info_and_bits >> 3) as u32;
        let kind = (info_and_bits & 7) as u8;
        match kind {
            0 | 1 => {
                // STRING / BYTE_ARR: vint length + bytes
                let len = input.read_vint() as usize;
                let bytes = take_bytes(&mut input, len)?;
                out.write_vint(number);
                out.write_byte(native_tag(kind));
                out.write_vint(u32::try_from(len).unwrap_or(u32::MAX));
                out.write_bytes(bytes);
            }
            2 => {
                // NUMERIC_INT: writeInt (LE)
                let bits = u64::from_le_bytes(take8_pad4(&mut input)?);
                out.write_vint(number);
                out.write_byte(crate::index::stored::T_I64);
                out.write_zlong(i64::from(u32::try_from(bits).unwrap_or(u32::MAX)));
            }
            3 => {
                // NUMERIC_FLOAT: 4 bytes of float bits
                let b = take_bytes(&mut input, 4)?;
                let f = f32::from_bits(u32::from_le_bytes(
                    <[u8; 4]>::try_from(b).unwrap_or_default(),
                ));
                out.write_vint(number);
                out.write_byte(crate::index::stored::T_F64);
                out.write_long(f64::from(f).to_bits());
            }
            4 => {
                // NUMERIC_LONG: writeTLong
                let v = read_tlong(&mut input)?;
                out.write_vint(number);
                out.write_byte(crate::index::stored::T_I64);
                out.write_zlong(v);
            }
            5 => {
                // NUMERIC_DOUBLE: writeZDouble
                let v = read_zdouble(&mut input)?;
                out.write_vint(number);
                out.write_byte(crate::index::stored::T_F64);
                out.write_long(v.to_bits());
            }
            v => return Err(corrupt(format!(".fdt: bad stored value type {v}"))),
        }
    }
    Ok(out.buf().to_vec())
}

fn take8_pad4(i: &mut In<'_>) -> Result<[u8; 8]> {
    let b = take_bytes(i, 4)?;
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(b);
    Ok(out)
}

const fn native_tag(lucene_kind: u8) -> u8 {
    match lucene_kind {
        0 => crate::index::stored::T_TEXT,
        _ => crate::index::stored::T_BYTES,
    }
}

/// `writeTLong` inverse: timestamp-aware zigzag.
fn read_tlong(i: &mut In<'_>) -> Result<i64> {
    let header = i.read_byte();
    let scheme = header >> 6;
    let mut zig = u64::from(header & 0x1F);
    if header & 0x20 != 0 {
        zig |= i.read_vlong() << 5;
    }
    let l = ((zig >> 1) as i64) ^ -((zig & 1) as i64);
    let scale: [i64; 4] = [1, 1_000, 3_600_000, 86_400_000];
    l.checked_mul(scale[usize::from(scheme)])
        .ok_or_else(|| corrupt(".fdt: TLong overflow"))
}

/// `writeZDouble` inverse.
fn read_zdouble(i: &mut In<'_>) -> Result<f64> {
    let b = i.read_byte();
    match b {
        0xFF => Ok(f64::from_bits(i.read_long())),
        0xFE => Ok(f64::from(f32::from_bits(u32::from_le_bytes(
            <[u8; 4]>::try_from(take_bytes(i, 4)?).unwrap_or_default(),
        )))),
        v if v & 0x80 != 0 => Ok(f64::from(i32::from(v & 0x7F) - 1)),
        v => {
            // positive double: sign/exponent byte, then LE int32 group and LE
            // int16 group (the writer's writeInt/writeShort of shifted bits)
            let int_group = u64::from_le_bytes(take8_pad4(i)?) & 0xFFFF_FFFF;
            let mut short_bytes = [0u8; 2];
            short_bytes.copy_from_slice(take_bytes(i, 2)?);
            let short_group = u64::from(u16::from_le_bytes(short_bytes));
            let bits = (u64::from(v) << 56)
                | (int_group << 24)
                | (short_group << 8)
                | u64::from(i.read_byte());
            Ok(f64::from_bits(bits))
        }
    }
}

impl In<'_> {
    fn read_int_le(&mut self) -> i32 {
        let mut b = [0u8; 4];
        for v in &mut b {
            *v = self.data.get(self.pos).copied().unwrap_or(0);
            self.pos += 1;
        }
        i32::from_le_bytes(b)
    }
}

#[cfg(test)]
mod liv_tests {
    use super::*;

    /// `liv_image` and `read_liv` round trip; the header suffix is the base-36
    /// del generation.
    #[test]
    fn liv_round_trip() {
        let id = [7u8; 16];
        let max_doc = 130u32;
        // a masked live bit set: ghost bits are clear, deleted docs are clear
        let words = vec![
            u64::MAX ^ (1 << 5), // doc 5 deleted
            u64::MAX,
            0b01, // doc 128 live, doc 129 deleted, no ghosts
        ];
        let image = liv_image(&id, 11, &words);
        let (_, version, header_id, suffix, _) = parse_index_header(&image, ".liv").unwrap();
        assert_eq!(version, 0);
        assert_eq!(header_id, id);
        assert_eq!(suffix, "b"); // base-36 of the del generation 11
        let parsed = read_liv(&image, max_doc).unwrap();
        assert_eq!(parsed.num_live(), max_doc - 2);
        for doc in 0..max_doc {
            assert_eq!(parsed.get(doc), doc != 5 && doc != 129, "doc {doc}");
        }
    }
}

/// Repacks a written plain segment into compound form: `_0.cfs` concatenates the
/// segment's files, `_0.cfe` carries `Lucene90CompoundEntries`, and the `.si`
/// compound flag flips (with the footer CRC re-stamped). Exercises the whole
/// Compound mmap/read path, which the writer itself never produces.
#[cfg(test)]
mod compound_tests {
    use super::*;

    fn repack_into_compound(dir: &std::path::Path) {
        // every file of the segment except the ones compound excludes
        let mut parts: Vec<(String, Vec<u8>)> = Vec::new();
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().to_string()))
            .filter(|n| {
                n.starts_with('_')
                    && !n.to_lowercase().ends_with(".si")
                    && !n.to_lowercase().ends_with(".cfe")
                    && !n.to_lowercase().ends_with(".cfs")
            })
            .collect();
        names.sort();
        for name in &names {
            let data = std::fs::read(dir.join(name)).unwrap();
            parts.push((name.clone(), data));
        }
        // cfs: raw concatenation
        let mut cfs = Vec::new();
        let mut cfe = LuceneOut::new();
        index_header(&mut cfe, "Lucene90CompoundEntries", 0, &[3u8; 16], "");
        cfe.write_vint(u32::try_from(parts.len()).unwrap_or(u32::MAX));
        let mut running = 0u64;
        for (name, data) in &parts {
            cfs.extend_from_slice(data);
            cfe.write_string(name);
            cfe.write_long(running);
            cfe.write_long(u64::try_from(data.len()).unwrap_or(u64::MAX));
            running += u64::try_from(data.len()).unwrap_or(u64::MAX);
        }
        footer(&mut cfe);
        std::fs::write(dir.join("_0.cfs"), &cfs).unwrap();
        crate::index::commit::write_unsynced(&dir.join("_0.cfe"), cfe.buf()).unwrap();

        // flip the .si compound byte and re-stamp its footer
        let mut si = std::fs::read(dir.join("_0.si")).unwrap();
        let (_, _, _, _, pos) = parse_index_header(&si, ".si").unwrap();
        let mut i = In::new(&si, pos);
        let _ = (i.read_int_le(), i.read_int_le(), i.read_int_le());
        let has_min_version = i.read_byte();
        if has_min_version != 0 {
            let _ = (i.read_int_le(), i.read_int_le(), i.read_int_le());
        }
        let _max_doc = i.read_int_le();
        let compound_at = i.pos;
        si[compound_at] = 1;
        // re-stamp: strip the old footer (16 bytes), recompute the CRC
        let content = &si[..si.len() - 16];
        let mut cs = Vec::with_capacity(content.len() + 8);
        cs.extend_from_slice(content);
        cs.extend_from_slice(&LUCENE_FOOTER_MAGIC.to_be_bytes());
        cs.extend_from_slice(&0u32.to_be_bytes());
        let mut restamped = content.to_vec();
        restamped.extend_from_slice(&LUCENE_FOOTER_MAGIC.to_be_bytes());
        restamped.extend_from_slice(&0u32.to_be_bytes());
        restamped.extend_from_slice(&u64::from(crc32fast::hash(&cs)).to_be_bytes());
        crate::index::commit::write_unsynced(&dir.join("_0.si"), &restamped).unwrap();
    }

    #[test]
    fn compound_segment_opens_and_serves_queries() {
        let dir = tempfile::tempdir().unwrap();
        {
            let w = crate::IndexWriter::open(
                dir.path(),
                crate::IndexWriterConfig::new(crate::analysis::WhitespaceAnalyzer)
                    .open_mode(crate::index::OpenMode::Create),
            )
            .unwrap();
            for i in 0..12 {
                let doc = crate::Document::new().with(crate::Field::text(
                    "body",
                    if i % 3 == 0 {
                        "alpha beta"
                    } else {
                        "gamma delta"
                    },
                    crate::Store::Yes,
                ));
                w.add_document(&doc).unwrap();
            }
            w.commit().unwrap();
            w.close().unwrap();
        }
        repack_into_compound(dir.path());

        let r = crate::DirectoryReader::open(dir.path()).unwrap();
        assert_eq!(r.segments().len(), 1);
        let s = crate::IndexSearcher::new(r);
        let hits_alpha = s.search(&crate::Query::term("body", "alpha"), 100).unwrap();
        assert_eq!(hits_alpha.total_hits.value, 4);
        let hits_gamma = s.search(&crate::Query::term("body", "gamma"), 100).unwrap();
        assert_eq!(hits_gamma.total_hits.value, 8);
        // stored fields ride the compound entries too
        let doc = s.doc(0).unwrap();
        assert!(!doc.is_empty());
    }
}
