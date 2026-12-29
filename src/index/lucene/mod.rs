//! Apache Lucene 10.6.1 disk formats: shared output primitives, the segment
//! container writers, and the per-format writers/readers under `lucene/`.
//!
//! Compatibility target: Lucene must be able to OPEN and SEARCH what we write —
//! byte-identity with Lucene's own output is NOT a goal (any layout Lucene's readers
//! accept is valid).
//!
//! Conventions: Lucene `DataOutput.writeInt`/`writeLong`/`writeShort` emit
//! LITTLE-endian bytes; only `CodecUtil.writeBEInt`/`writeBELong` (header magic +
//! version, footer magic + algorithm + CRC, and a handful of `segments_N` fields) are
//! BIG-endian. The footer CRC is IEEE CRC-32 over ALL raw file bytes (both writer and
//! reader decompose every primitive to `writeByte`/`readByte`, so the checksum stream
//! is the file stream). Segment ids are 16 bytes shared by every file header of a
//! segment; vint/vlong/zlong match our native conventions.
//!
//! Study source: bench/jars/lucene-core-10.6.1-sources.jar.

#![allow(dead_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::indexing_slicing
)]

use crate::codec::store::{In, Out};
use crate::error::{Error, Result};
use crate::num::{u32_from, usize_from};
use std::io::Write as IoWrite;
use std::path::Path;

pub(crate) mod doc_values;
pub(crate) mod dv_reader;
pub(crate) mod points;
pub(crate) mod points_nd;
pub(crate) mod points_reader;
pub(crate) mod postings;
pub mod quantized;
pub mod quantizer;
pub(crate) mod reader;
pub(crate) mod segment_writer;
pub(crate) mod stored;
pub(crate) mod terms;
pub(crate) mod terms_reader;
pub(crate) mod vectors;
pub(crate) mod vectors_reader;

pub(crate) use doc_values::*;
pub(crate) use dv_reader::LuceneDvReader;
pub(crate) use points::*;
pub(crate) use postings::*;
pub(crate) use reader::*;
pub(crate) use segment_writer::*;
pub(crate) use stored::*;
pub(crate) use terms::*;
pub(crate) use terms_reader::*;
pub(crate) use vectors::*;

pub(crate) const LUCENE_MAGIC: u32 = 0x3FD7_6C17;
const LUCENE_FOOTER_MAGIC: u32 = !LUCENE_MAGIC;
/// `SegmentInfos.VERSION_10_6`.
const SEGMENTS_VERSION: u32 = 11;

const BASE36: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";

/// The Lucene version stamped into metadata (the pinned bench version).
const LUCENE_VERSION: (u32, u32, u32) = (10, 6, 1);

/// One committed segment as Lucene's container sees it.
pub(crate) struct LuceneSegmentRef<'a> {
    pub name: &'a str,
    /// 16-byte segment id (the same bytes every file header of this segment carries).
    pub id: [u8; 16],
    /// Lucene codec name recorded in `segments_N` and `.si` ("Lucene104").
    pub codec_name: &'a str,
    /// -1 when the segment has no deletions file.
    pub del_gen: i64,
    pub del_count: u32,
    /// Documents soft-deleted in this segment (Lucene's `SegmentCommitInfo`
    /// softDelCount; 0 = none).
    pub soft_del_count: u32,
    pub max_doc: u32,
    /// Every file this segment references, including its `.si`.
    pub files: Vec<String>,
}

/// Lucene file output. `DataOutput.writeInt`/`writeLong`/`writeShort` are LITTLE-endian
/// (they decompose to `writeByte` low-byte-first, so the CRC — fed byte-wise on both
/// sides — covers exactly the file bytes); use `write_be_*` for the `CodecUtil` BE
/// sites (header magic/version, footer, a few `segments_N` fields).
#[derive(Default)]
pub(crate) struct LuceneOut {
    pub(crate) buf: Out,
}

impl LuceneOut {
    pub(crate) fn new() -> Self {
        Self { buf: Out::new() }
    }

    pub(crate) fn write_byte(&mut self, b: u8) {
        self.buf.write_byte(b);
    }

    pub(crate) fn write_vint(&mut self, v: u32) {
        let mut value = v;
        while value & !0x7F != 0 {
            self.write_byte(((value & 0x7F) | 0x80) as u8);
            value >>= 7;
        }
        self.write_byte(value as u8);
    }

    pub(crate) fn write_vlong(&mut self, v: u64) {
        let mut value = v;
        while value & !0x7F != 0 {
            self.write_byte(((value & 0x7F) | 0x80) as u8);
            value >>= 7;
        }
        self.write_byte(value as u8);
    }

    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) {
        self.buf.write_bytes(bytes);
    }

    pub(crate) fn write_string(&mut self, s: &str) {
        self.write_vint(u32::try_from(s.len()).unwrap_or(u32::MAX));
        self.write_bytes(s.as_bytes());
    }

    /// `DataOutput.writeInt`: LITTLE-endian in the file. Signed values are written as
    /// their u32 bit patterns (`(-1i32) as u32`) — identical bytes either way.
    pub(crate) fn write_int(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// `DataOutput.writeLong`: LITTLE-endian in the file.
    pub(crate) fn write_long(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// `DataOutput.writeShort`: LITTLE-endian in the file.
    pub(crate) fn write_short(&mut self, v: u16) {
        self.write_bytes(&v.to_le_bytes());
    }

    /// `DataOutput.writeZLong`: zigzag-encoded vlong.
    pub(crate) fn write_zlong(&mut self, v: i64) {
        let zigzag = ((v << 1) ^ (v >> 63)) as u64;
        self.write_vlong(zigzag);
    }

    /// `CodecUtil.writeBEInt` (header magic/version, `segments_N` numeric fields,
    /// footer).
    pub(crate) fn write_be_int32(&mut self, v: u32) {
        self.write_bytes(&v.to_be_bytes());
    }

    /// `CodecUtil.writeBELong`.
    pub(crate) fn write_be_long(&mut self, v: u64) {
        self.write_bytes(&v.to_be_bytes());
    }

    /// Splices another buffer's bytes in.
    pub(crate) fn append_from(&mut self, other: &Self) {
        self.write_bytes(other.buf());
    }

    /// Splices a plain `Out` buffer in (bit-packed blocks).
    pub(crate) fn append_out(&mut self, other: &Out) {
        self.write_bytes(&other.buf);
    }

    /// `writeLongNBytes`: n bytes LSB-first through `writeByte`.
    pub(crate) fn write_long_n(&mut self, v: u64, n: usize) {
        let mut value = v;
        for _ in 0..n {
            self.write_byte((value & 0xFF) as u8);
            value >>= 8;
        }
    }

    /// The file bytes so far.
    pub(crate) fn buf(&self) -> &[u8] {
        &self.buf.buf
    }

    /// `CodecUtil.writeFooter`: BE ~magic + BE algorithm 0 + BE CRC-32. The reader's
    /// checksum is captured AFTER re-reading the footer magic + algorithm (raw, through
    /// `readByte`), so the CRC covers all file bytes PLUS those eight footer bytes —
    /// excluding the CRC long itself.
    pub(crate) fn footer(&mut self) {
        let mut cs = Vec::with_capacity(self.buf().len() + 8);
        cs.extend_from_slice(self.buf());
        cs.extend_from_slice(&LUCENE_FOOTER_MAGIC.to_be_bytes());
        cs.extend_from_slice(&0u32.to_be_bytes());
        let crc = u64::from(crc32fast::hash(&cs));
        self.write_be_int32(LUCENE_FOOTER_MAGIC);
        self.write_be_int32(0);
        self.write_be_long(crc);
    }
}

pub(crate) fn write_string(out: &mut LuceneOut, s: &str) {
    out.write_vint(u32::try_from(s.len()).unwrap_or(u32::MAX));
    out.write_bytes(s.as_bytes());
}

pub(crate) fn write_map_of_strings(out: &mut LuceneOut, entries: &[(String, String)]) {
    out.write_vint(u32::try_from(entries.len()).unwrap_or(u32::MAX));
    for (k, v) in entries {
        write_string(out, k);
        write_string(out, v);
    }
}

pub(crate) fn write_set_of_strings(out: &mut LuceneOut, files: &[String]) {
    out.write_vint(u32::try_from(files.len()).unwrap_or(u32::MAX));
    for f in files {
        write_string(out, f);
    }
}

/// `CodecUtil.writeIndexHeader`: BE magic + codec string + BE int32 version + 16-byte
/// id + suffix string.
pub(crate) fn index_header(
    out: &mut LuceneOut,
    codec: &str,
    version: u32,
    id: &[u8; 16],
    suffix: &str,
) {
    out.write_be_int32(LUCENE_MAGIC);
    write_string(out, codec);
    out.write_be_int32(version);
    out.write_bytes(id);
    write_string(out, suffix);
}

/// `CodecUtil.writeFooter`: BE ~magic + BE algorithm id (0 = CRC32) + BE CRC over the
/// whole buffer before the footer.
pub(crate) fn footer(out: &mut LuceneOut) {
    out.footer();
}

/// Writes a file and fsyncs it (the commit point itself).
pub(crate) fn write_synced_lucene(path: &Path, data: &[u8]) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    f.write_all(data)?;
    f.sync_all()?;
    Ok(())
}

/// A segment file image: the file-name part after the segment name (for example
/// `.fdt` or `_Lucene104_0.doc`) and the file bytes.
pub type SegmentFile = (String, Vec<u8>);

/// Writes segment files unsynced (durability comes with the commit's fsync pass)
/// and returns their names.
pub(crate) fn write_segment_files(
    dir: &Path,
    name: &str,
    files: &[SegmentFile],
) -> Result<Vec<String>> {
    let mut names = Vec::with_capacity(files.len());
    for (ext, bytes) in files {
        let file = format!("{name}{ext}");
        crate::index::commit::write_unsynced(&dir.join(&file), bytes)?;
        names.push(file);
    }
    Ok(names)
}

/// Writes `segments_{generation}` (Lucene's `SegmentInfos.write`, format version 11).
pub(crate) fn write_segments_n(
    dir: &Path,
    generation: u64,
    counter: u64,
    version_counter: i64,
    segments: &[LuceneSegmentRef<'_>],
    user_data: &[(String, String)],
) -> Result<()> {
    let mut out = LuceneOut::new();
    let suffix = base36(generation);
    index_header(
        &mut out,
        "segments",
        SEGMENTS_VERSION,
        &random_id(),
        &suffix,
    );
    let (major, minor, bugfix) = LUCENE_VERSION;
    out.write_vint(major);
    out.write_vint(minor);
    out.write_vint(bugfix);
    out.write_vint(major); // indexCreatedVersionMajor
    out.write_be_long(version_counter as u64); // CodecUtil.writeBELong
    out.write_vlong(counter);
    out.write_be_int32(u32::try_from(segments.len()).unwrap_or(u32::MAX));
    if !segments.is_empty() {
        // minSegmentVersion: the minimum version across segments (all ours: LATEST)
        out.write_vint(major);
        out.write_vint(minor);
        out.write_vint(bugfix);
    }
    for s in segments {
        write_string(&mut out, s.name);
        out.write_bytes(&s.id);
        write_string(&mut out, s.codec_name);
        out.write_be_long(s.del_gen as u64); // CodecUtil.writeBELong
        out.write_be_int32(s.del_count); // CodecUtil.writeBEInt
        out.write_be_long(-1i64 as u64); // fieldInfosGen: none
        out.write_be_long(-1i64 as u64); // docValuesGen: none
        out.write_be_int32(s.soft_del_count); // CodecUtil.writeBEInt: softDelCount
        out.write_byte(0); // sciId: absent
        write_set_of_strings(&mut out, &s.files);
        out.write_be_int32(0); // dvUpdatesFiles: empty (CodecUtil.writeBEInt)
        out.write_be_int32(0); // dvOverlays: empty
    }
    write_map_of_strings(&mut out, user_data);
    footer(&mut out);
    let file = lucene_segments_file(generation);
    // publish atomically (`SegmentInfos.prepareCommit`/`commit`): the pending
    // file is written and fsynced under Lucene's pending name, renamed over the
    // commit point, then the directory is synced — a concurrent reader never
    // sees a partial commit and a crash cannot leave one behind
    let pending = dir.join(format!("pending_{file}"));
    write_synced_lucene(&pending, out.buf())?;
    std::fs::rename(&pending, dir.join(&file))?;
    crate::index::commit::sync_dir(dir);
    Ok(())
}

/// The image of `_X.si` (`Lucene99SegmentInfoFormat`, codec `Lucene90SegmentInfo`,
/// version 0): version, doc count, the segment's files, its attributes and its
/// index sort.
#[must_use]
pub fn si_image(
    id: &[u8; 16],
    max_doc: u32,
    files: &[String],
    attributes: &[(String, String)],
    index_sort: Option<&[crate::search::SortField]>,
    fields: &crate::index::field_infos::FieldInfos,
) -> Vec<u8> {
    let mut out = LuceneOut::new();
    index_header(&mut out, "Lucene90SegmentInfo", 0, id, "");
    let (major, minor, bugfix) = LUCENE_VERSION;
    out.write_int(major);
    out.write_int(minor);
    out.write_int(bugfix);
    out.write_byte(1); // hasMinVersion
    out.write_int(major);
    out.write_int(minor);
    out.write_int(bugfix);
    out.write_int(max_doc);
    out.write_byte(0); // not a compound file
    out.write_byte(0); // hasBlocks: no
    write_map_of_strings(&mut out, &[]); // diagnostics
    write_set_of_strings(&mut out, files);
    write_map_of_strings(&mut out, attributes);
    let sort = index_sort.unwrap_or(&[]);
    out.write_vint(u32::try_from(sort.len()).unwrap_or(u32::MAX));
    for field in sort {
        write_string(&mut out, &sort_provider(field, fields));
        write_sort_field(&mut out, field, fields);
    }
    footer(&mut out);
    out.buf().to_vec()
}

/// The `SortFieldProvider` name of an index sort field: numbers and single-valued
/// keywords use the plain `SortField`, multi-valued fields their selecting variants.
fn sort_provider(
    field: &crate::search::SortField,
    fields: &crate::index::field_infos::FieldInfos,
) -> String {
    let info = fields.get(&field.field);
    let multi = info.is_some_and(|i| i.dv_multi);
    let numeric = info.is_some_and(|i| {
        i.doc_values
            .is_some_and(crate::document::DocValuesType::is_numeric)
    });
    match (multi, numeric) {
        (false, _) => "SortField",
        (true, true) => "SortedNumericSortField",
        (true, false) => "SortedSetSortField",
    }
    .to_string()
}

/// `SortField.serialize` / `SortedNumericSortField.serialize` /
/// `SortedSetSortField.serialize`: the provider-specific bytes after its name.
fn write_sort_field(
    out: &mut LuceneOut,
    field: &crate::search::SortField,
    fields: &crate::index::field_infos::FieldInfos,
) {
    let info = fields.get(&field.field);
    let multi = info.is_some_and(|i| i.dv_multi);
    let kind = info.and_then(|i| i.doc_values);
    let reverse = u32::from(field.order == crate::search::SortOrder::Desc);
    let missing_first = field.missing == crate::search::MissingValue::First;
    let max = u32::from(field.selector == crate::search::Selector::Max);
    let numeric = kind.is_some_and(crate::document::DocValuesType::is_numeric);
    if !numeric {
        // strings: SortedSetSortField carries no type name
        write_string(out, &field.field);
        if multi {
            out.write_int(reverse);
            out.write_int(max);
            out.write_int(u32::from(missing_first) + 1);
        } else {
            write_string(out, "STRING");
            out.write_int(reverse);
            out.write_int(u32::from(missing_first));
        }
        return;
    }
    write_string(out, &field.field);
    write_string(
        out,
        if kind == Some(crate::document::DocValuesType::I64) {
            "LONG"
        } else {
            "DOUBLE"
        },
    );
    out.write_int(reverse);
    if multi {
        out.write_int(max); // SortedNumericSelector: MIN = 0, MAX = 1
    }
    // numeric sorts carry a concrete missing value: the sentinel replaces the
    // missing document's sort key, and the reverse flag flips the comparison —
    // so "first" on a descending sort needs the LARGEST value, not the smallest
    out.write_int(1);
    let missing_low = matches!((missing_first, reverse == 1), (true, false) | (false, true));
    if kind == Some(crate::document::DocValuesType::I64) {
        out.write_long(if missing_low {
            i64::MIN as u64
        } else {
            i64::MAX as u64
        });
    } else {
        let missing = if missing_low {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        out.write_long(crate::index::doc_values::sortable_f64_bits(
            missing.to_bits(),
        ));
    }
}

/// The `DocValuesType` ordinal a field carries in `.fnm` — not the per-entry type
/// byte of `.dvm`, which uses its own numbering.
///
/// None is 0, numeric 1, binary 2, sorted 3, sorted set 4, sorted numeric 5.
#[must_use]
pub const fn dv_type_byte(kind: Option<crate::document::DocValuesType>, multi: bool) -> u8 {
    use crate::document::DocValuesType as K;
    match (kind, multi) {
        (None, _) => 0,
        (Some(K::I64 | K::F64), false) => 1,
        (Some(K::I64 | K::F64), true) => 5,
        (Some(K::Binary | K::Keyword), true) => 4,
        (Some(K::Binary), false) => 2,
        (Some(K::Keyword), false) => 3,
    }
}

/// The image of `_X.fnm` (`Lucene94FieldInfosFormat`, version 2) for the fields a
/// segment actually carries.
///
/// # Errors
///
/// When the field count does not fit the format's vint.
pub fn fnm_image(id: &[u8; 16], infos: &crate::index::field_infos::FieldInfos) -> Result<Vec<u8>> {
    use crate::document::IndexOptions;
    let mut out = LuceneOut::new();
    index_header(&mut out, "Lucene94FieldInfos", 2, id, "");
    out.write_vint(u32_from(infos.len(), "fields")?);
    for f in infos.iter() {
        write_string(&mut out, &f.name);
        out.write_vint(f.number);
        // OMIT_NORMS only means something for indexed fields (non-indexed fields
        // always read back with norms omitted)
        let mut bits = 0u8;
        if f.index_options != IndexOptions::None && !f.has_norms {
            bits |= 0x2; // OMIT_NORMS
        }
        if f.store_payloads {
            bits |= 0x4; // STORE_PAYLOADS
        }
        out.write_byte(bits);
        out.write_byte(match f.index_options {
            IndexOptions::None => 0,
            IndexOptions::Docs => 1,
            IndexOptions::DocsAndFreqs => 2,
            IndexOptions::DocsAndFreqsAndPositions => 3,
            IndexOptions::DocsAndFreqsAndPositionsAndOffsets => 4,
        });
        out.write_byte(dv_type_byte(f.doc_values, f.dv_multi));
        out.write_byte(0); // dvSkipIndex: none
        out.write_long(-1i64 as u64); // docValuesGen: none
        // per-field format dispatch attributes: the default codec sends every
        // indexed field to Lucene104 postings group 0 and every dv field to
        // Lucene90 doc values group 0
        let mut attributes: Vec<(String, String)> = Vec::new();
        if f.index_options != IndexOptions::None {
            attributes.push((
                "PerFieldPostingsFormat.format".to_string(),
                "Lucene104".to_string(),
            ));
            attributes.push(("PerFieldPostingsFormat.suffix".to_string(), "0".to_string()));
        }
        if f.vector.is_some() {
            attributes.push((
                "PerFieldKnnVectorsFormat.format".to_string(),
                if f.vector_quantized {
                    crate::index::lucene::quantized::QUANT_FORMAT.to_string()
                } else {
                    VECTORS_FORMAT.to_string()
                },
            ));
            attributes.push((
                "PerFieldKnnVectorsFormat.suffix".to_string(),
                "0".to_string(),
            ));
        }
        // Lucene94FieldInfos has no f64 dv type and no point value type: both
        // distinctions ride the field's attribute map, which Lucene treats as
        // opaque
        if f.doc_values == Some(crate::document::DocValuesType::F64) {
            attributes.push(("lucene-rs.dv".to_string(), "f64".to_string()));
        }
        if f.doc_values == Some(crate::document::DocValuesType::Binary) {
            // a multi-valued binary field reopens as SORTED_SET (keyword by
            // default); the attribute restores its bytes
            attributes.push(("lucene-rs.dv".to_string(), "binary".to_string()));
        }
        if f.point_kind == Some(crate::document::DocValuesType::F64) {
            attributes.push(("lucene-rs.point".to_string(), "f64".to_string()));
        }
        if f.doc_values.is_some() {
            attributes.push((
                "PerFieldDocValuesFormat.format".to_string(),
                "Lucene90".to_string(),
            ));
            attributes.push((
                "PerFieldDocValuesFormat.suffix".to_string(),
                "0".to_string(),
            ));
        }
        write_map_of_strings(&mut out, &attributes);
        out.write_vint(if f.point_kind.is_some() {
            f.point_dims
        } else {
            0
        }); // pointDimensionCount
        if f.point_kind.is_some() {
            out.write_vint(f.point_dims); // pointIndexDimensionCount
            out.write_vint(f.point_num_bytes); // pointNumBytes
        }
        let (dim, sim) = f.vector.unwrap_or((0, crate::VectorSim::Euclidean));
        out.write_vint(dim);
        out.write_byte(1); // VectorEncoding.FLOAT32
        out.write_byte(match sim {
            crate::VectorSim::Euclidean => 0,
            crate::VectorSim::DotProduct => 1,
            crate::VectorSim::Cosine => 2,
        });
    }
    footer(&mut out);
    Ok(out.buf().to_vec())
}

/// The deterministic 16-byte segment id every file header of a segment carries
/// (derived from the segment name; any stable 16 bytes are valid).
pub(crate) fn segment_id(name: &str) -> [u8; 16] {
    let mut id = [0u8; 16];
    for (slot, b) in name.bytes().enumerate() {
        id[slot % 16] ^= b.wrapping_add(u8::try_from(slot % 16).unwrap_or(u8::MAX) << 1);
    }
    id
}

/// A fresh random 16-byte segment id.
pub(crate) fn random_id() -> [u8; 16] {
    let mut id = [0u8; 16];
    // Deterministic-enough entropy for segment ids: OS randomness via a Temporary-ish
    // source. rand is not a dependency; derive from time + address entropy.
    let nanos = u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    )
    .unwrap_or(u64::MAX);
    let stack = u64::try_from(std::ptr::from_ref(&id).addr()).unwrap_or(0);
    let mut state = nanos ^ stack.rotate_left(32) ^ 0xA5A5_5A5A_5A5A_A5A5;
    for slot in &mut id {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *slot = u8::try_from(state >> 33).unwrap_or(0);
    }
    id
}

/// Parses nothing yet: reads a Lucene-written file's header for the GATE to sanity check.
pub(crate) fn read_header_codec(data: &[u8]) -> Result<(String, u32)> {
    if data.len() < 4 {
        return Err(Error::Corrupt("lucene header truncated".into()));
    }
    let magic = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    if magic != LUCENE_MAGIC {
        return Err(Error::Corrupt("not a Lucene file (magic)".into()));
    }
    let mut i = In::new(data, 4);
    let len = usize_from(i.read_vint());
    let end = i.pos.saturating_add(len);
    let bytes = data
        .get(i.pos..end)
        .ok_or_else(|| Error::Corrupt("lucene header codec name truncated".into()))?;
    let codec = String::from_utf8_lossy(bytes).into_owned();
    i.pos = end;
    // CodecUtil writes the version as a BE int32
    let version = u32::from_be_bytes([
        *data
            .get(i.pos)
            .ok_or_else(|| Error::Corrupt("lucene header truncated".into()))?,
        *data
            .get(i.pos + 1)
            .ok_or_else(|| Error::Corrupt("lucene header truncated".into()))?,
        *data
            .get(i.pos + 2)
            .ok_or_else(|| Error::Corrupt("lucene header truncated".into()))?,
        *data
            .get(i.pos + 3)
            .ok_or_else(|| Error::Corrupt("lucene header truncated".into()))?,
    ]);
    Ok((codec, version))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    /// The container layout is byte-checked against the Lucene 10.6.1
    /// `SegmentInfos.write` source by hand: header (magic/codec/version/id/suffix),
    /// latest-version triple, created-major, BE version counter, counter, BE count,
    /// min-segment-version triple, per-segment records, user data, footer.
    #[test]
    fn segments_n_layout() {
        let dir = tempfile::tempdir().unwrap();
        let id = [7u8; 16];
        let seg = LuceneSegmentRef {
            name: "_0",
            id,
            codec_name: "Lucene104",
            del_gen: -1,
            del_count: 0,
            soft_del_count: 0,
            max_doc: 3,
            files: vec!["_0.si".into(), "_0.doc".into()],
        };
        write_segments_n(dir.path(), 1, 1, 42, &[seg], &[]).unwrap();
        let data = std::fs::read(dir.path().join("segments_1")).unwrap();
        if std::env::var_os("DUMP").is_some() {
            for (at, b) in data.iter().enumerate().take(96) {
                print!(
                    "{at:3}:{b:02X} {}",
                    if b.is_ascii_graphic() {
                        *b as char
                    } else {
                        '.'
                    }
                );
                if (at + 1) % 8 == 0 {
                    println!();
                }
            }
            println!();
        }

        // magic + "segments" + version 11
        assert_eq!(&data[..4], &LUCENE_MAGIC.to_be_bytes());
        let (codec, version) = read_header_codec(&data).unwrap();
        assert_eq!(codec, "segments");
        assert_eq!(version, 11);
        // walk the header sequentially, then the body
        let mut i = In::new(&data, 4);
        let name_len = i.read_vint();
        i.pos += name_len as usize;
        assert_eq!(
            u32::from_be_bytes(data[i.pos..i.pos + 4].try_into().unwrap()),
            11
        ); // version: BE int32 (CodecUtil.writeBEInt)
        i.pos += 4;
        // the segments file header carries its own random id (not the segment's)
        i.pos += 16;
        let suffix_len = i.read_vint();
        assert_eq!(suffix_len, 1); // generation 1 -> "1"
        i.pos += suffix_len as usize;
        assert_eq!(i.read_vint(), 10);
        assert_eq!(i.read_vint(), 6);
        assert_eq!(i.read_vint(), 1);
        assert_eq!(i.read_vint(), 10); // indexCreatedVersionMajor
        assert_eq!(
            i64::from_be_bytes(data[i.pos..i.pos + 8].try_into().unwrap()),
            42
        );
        i.pos += 8;
        assert_eq!(i.read_vlong(), 1); // counter
        let count_at = i.pos;
        assert_eq!(&data[count_at..count_at + 4], &1i32.to_be_bytes());
        i.pos = count_at + 4;
        assert_eq!(i.read_vint(), 10); // min segment version
        assert_eq!(i.read_vint(), 6);
        assert_eq!(i.read_vint(), 1);
        // per-segment record: name
        let name_len = i.read_vint();
        assert_eq!(name_len, 2); // "_0"
        i.pos += 2;
        let mut seg_id = [0u8; 16];
        seg_id.copy_from_slice(&data[i.pos..i.pos + 16]);
        assert_eq!(seg_id, [7u8; 16]);
        i.pos += 16;
        let codec_len = i.read_vint();
        assert_eq!(codec_len, 9); // "Lucene104"
        // footer magic at the end (footer = 4 magic + 4 algo + 8 crc)
        let n = data.len();
        if std::env::var_os("DUMP").is_some() {
            println!("tail:");
            for (at, b) in data.iter().enumerate().skip(n.saturating_sub(24)) {
                println!("{at:4}:{b:02X}");
            }
        }
        assert_eq!(&data[n - 16..n - 12], &(!LUCENE_MAGIC).to_be_bytes());
    }

    #[test]
    fn si_and_fnm_headers_parse() {
        let id = [9u8; 16];
        let si = si_image(
            &id,
            5,
            &["_0.si".to_string()],
            &[],
            None,
            &crate::index::field_infos::FieldInfos::default(),
        );
        assert_eq!(
            read_header_codec(&si).unwrap(),
            ("Lucene90SegmentInfo".into(), 0)
        );

        let mut infos = crate::index::field_infos::FieldInfos::default();
        infos
            .insert(crate::index::field_infos::FieldInfo {
                name: "body".into(),
                number: 0,
                index_options: crate::document::IndexOptions::Docs,
                has_norms: false,
                doc_values: None,
                point_kind: None,
                point_dims: 1,
                point_num_bytes: 8,
                vector: None,
                dv_multi: false,
                soft_deletes: false,
                store_payloads: false,
                vector_quantized: false,
            })
            .unwrap();
        let fnm = fnm_image(&id, &infos).unwrap();
        assert_eq!(
            read_header_codec(&fnm).unwrap(),
            ("Lucene94FieldInfos".into(), 2)
        );
    }
}
