//! Writers for the Apache Lucene 10.6.1 disk formats (the `Lucene104` default codec
//! set), enabled per index via `IndexWriterConfig::write_format`.
//!
//! Compatibility target: Lucene must be able to OPEN and SEARCH what we write —
//! byte-identity with Lucene's own output is NOT a goal (any layout Lucene's readers
//! accept is valid).
//!
//! Conventions (vs our native formats): Lucene `DataOutput.writeInt`/`writeLong`/
//! `writeShort` emit LITTLE-endian bytes; only `CodecUtil.writeBEInt`/`writeBELong`
//! (header magic + version, footer magic + algorithm + CRC, and a handful of
//! `segments_N` fields) are BIG-endian. The footer CRC is IEEE CRC-32 over ALL raw
//! file bytes (both writer and reader decompose every primitive to `writeByte`/
//! `readByte`, so the checksum stream is the file stream). Segment ids are 16 bytes
//! shared by every file header of a segment; vint/vlong/zlong match our native
//! conventions.
//!
//! Study source: bench/jars/lucene-core-10.6.1-sources.jar (durable notes in
//! ../lucene-rs-local/GOALS.md, section "#47 study notes").
//!
//! Under construction, tier by tier (#47-#53): pieces not yet called from the writer
//! pipeline are expected to be dead until their tier lands.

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

/// Which on-disk format a writer produces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WriteFormat {
    /// This project's own formats (default).
    #[default]
    Native,
    /// The Apache Lucene 10.6.1 `Lucene104` default codec set (under construction).
    Lucene104,
}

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
    buf: Out,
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

fn write_string(out: &mut LuceneOut, s: &str) {
    out.write_vint(u32::try_from(s.len()).unwrap_or(u32::MAX));
    out.write_bytes(s.as_bytes());
}

fn write_map_of_strings(out: &mut LuceneOut, entries: &[(String, String)]) {
    out.write_vint(u32::try_from(entries.len()).unwrap_or(u32::MAX));
    for (k, v) in entries {
        write_string(out, k);
        write_string(out, v);
    }
}

fn write_set_of_strings(out: &mut LuceneOut, files: &[String]) {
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
fn footer(out: &mut LuceneOut) {
    out.footer();
}

fn write_synced_lucene(path: &Path, data: &[u8]) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    f.write_all(data)?;
    f.sync_all()?;
    Ok(())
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
    let suffix = {
        let mut s = String::new();
        let mut g = generation;
        loop {
            s.push(BASE36[usize_from(u32::try_from(g % 36).unwrap_or(0))] as char);
            g /= 36;
            if g == 0 {
                break;
            }
        }
        s
    };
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
        out.write_be_int32(0); // softDelCount
        out.write_byte(0); // sciId: absent
        write_set_of_strings(&mut out, &s.files);
        out.write_be_int32(0); // dvUpdatesFiles: empty (CodecUtil.writeBEInt)
        out.write_be_int32(0); // dvOverlays: empty
    }
    write_map_of_strings(&mut out, user_data);
    footer(&mut out);
    let file = format!("segments_{generation}");
    write_synced_lucene(&dir.join(&file), out.buf())?;
    Ok(())
}

/// Writes `_X.si` (`Lucene99SegmentInfoFormat`, codec `Lucene90SegmentInfo`, version 0).
pub(crate) fn write_si(
    dir: &Path,
    name: &str,
    id: &[u8; 16],
    max_doc: u32,
    files: &[String],
) -> Result<()> {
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
    write_map_of_strings(&mut out, &[]); // diagnostics: empty
    write_set_of_strings(&mut out, files);
    write_map_of_strings(&mut out, &[]); // attributes: empty
    out.write_vint(0); // index sort: none
    footer(&mut out);
    write_synced_lucene(&dir.join(format!("{name}.si")), out.buf())
}

/// Writes `_X.fnm` (`Lucene94FieldInfosFormat`, version 2).
pub(crate) fn write_fnm(
    dir: &Path,
    name: &str,
    id: &[u8; 16],
    infos: &crate::index::field_infos::FieldInfos,
) -> Result<()> {
    let mut out = LuceneOut::new();
    index_header(&mut out, "Lucene94FieldInfos", 2, id, "");
    out.write_vint(u32_from(infos.len(), "fields")?);
    for f in infos.iter() {
        write_string(&mut out, &f.name);
        out.write_vint(f.number);
        let mut bits = 0u8;
        if !f.has_norms {
            bits |= 0x2; // OMIT_NORMS
        }
        out.write_byte(bits);
        out.write_byte(match f.index_options {
            crate::document::IndexOptions::None => 0,
            crate::document::IndexOptions::Docs => 1,
            crate::document::IndexOptions::DocsAndFreqs => 2,
            crate::document::IndexOptions::DocsAndFreqsAndPositions => 3,
            crate::document::IndexOptions::DocsAndFreqsAndPositionsAndOffsets => 4,
        });
        out.write_byte(match f.doc_values {
            None => 0,
            Some(crate::document::DocValuesType::I64 | crate::document::DocValuesType::F64) => 1,
            Some(crate::document::DocValuesType::Binary) => 2,
            Some(crate::document::DocValuesType::Keyword) => 3,
        });
        out.write_byte(0); // dvSkipIndex: none
        out.write_long(-1i64 as u64); // docValuesGen: none
        // PerFieldPostingsFormat dispatch attributes: the default codec sends every
        // field to Lucene104 group 0 (indexed fields only)
        // per-field format dispatch attributes: the default codec sends every
        // indexed field to Lucene104 postings group 0 and every dv field to
        // Lucene90 doc values group 0
        let mut attributes: Vec<(String, String)> = Vec::new();
        if f.index_options != crate::document::IndexOptions::None {
            attributes.push((
                "PerFieldPostingsFormat.format".to_string(),
                "Lucene104".to_string(),
            ));
            attributes.push(("PerFieldPostingsFormat.suffix".to_string(), "0".to_string()));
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
        out.write_vint(u32::from(f.point_kind.is_some()));
        if f.point_kind.is_some() {
            out.write_vint(1); // pointIndexDimensionCount
            out.write_vint(8); // pointNumBytes (i64/f64)
        }
        let (dim, sim) = f.vector.unwrap_or((0, crate::VectorSim::Euclidean));
        out.write_vint(dim);
        out.write_byte(0); // VectorEncoding.FLOAT32
        out.write_byte(match sim {
            crate::VectorSim::Euclidean => 0,
            crate::VectorSim::DotProduct => 1,
            crate::VectorSim::Cosine => 2,
        });
    }
    footer(&mut out);
    write_synced_lucene(&dir.join(format!("{name}.fnm")), out.buf())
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
        let dir = tempfile::tempdir().unwrap();
        let id = [9u8; 16];
        write_si(dir.path(), "_0", &id, 5, &["_0.si".into()]).unwrap();
        let si = std::fs::read(dir.path().join("_0.si")).unwrap();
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
                vector: None,
            })
            .unwrap();
        write_fnm(dir.path(), "_0", &id, &infos).unwrap();
        let fnm = std::fs::read(dir.path().join("_0.fnm")).unwrap();
        assert_eq!(
            read_header_codec(&fnm).unwrap(),
            ("Lucene94FieldInfos".into(), 2)
        );
    }
}

// ===== docs-only Lucene104 postings (.doc + .psm) =====

pub(crate) const POSTINGS_VERSION: u32 = 0; // Lucene104PostingsFormat.VERSION_CURRENT
const DOC_CODEC: &str = "Lucene104PostingsWriterDoc";
const META_CODEC: &str = "Lucene104PostingsWriterMeta";
const POS_CODEC: &str = "Lucene104PostingsWriterPos";
const PAY_CODEC: &str = "Lucene104PostingsWriterPay";
const NORMS_VERSION: u32 = 0;
pub(crate) const TERMS_CODEC: &str = "Lucene104PostingsWriterTerms";
pub(crate) const P_BLOCK: usize = 256;
const P_LEVEL1_MASK: u32 = (32 * P_BLOCK as u32) - 1;
const P_MAX_EXCEPTIONS: usize = 7;

/// `Lucene104PostingsWriter.encodeTerm` for docs-only fields: docStartFP delta
/// (<<1), singleton-run zigzag delta (<<1|1), optional raw singleton doc id.
fn encode_term_docs_only(meta: &mut LuceneOut, prev: Option<&TermMeta>, state: &TermMeta) {
    let prev_singleton = prev.and_then(|p| p.singleton_doc_id);
    let prev_fp = prev.map_or(0, |p| p.doc_start_fp);
    match (prev_singleton, state.singleton_doc_id) {
        (Some(prev_s), Some(cur_s)) if prev_fp == state.doc_start_fp => {
            let delta = i64::from(cur_s) - i64::from(prev_s);
            meta.write_vlong((zigzag_encode(delta) << 1) | 1);
        }
        (_, Some(cur_s)) => {
            meta.write_vlong((state.doc_start_fp.saturating_sub(prev_fp)) << 1);
            meta.write_vint(u32::try_from(cur_s).unwrap_or(u32::MAX));
        }
        (_, None) => {
            meta.write_vlong((state.doc_start_fp.saturating_sub(prev_fp)) << 1);
        }
    }
    if state.pos_start_fp != 0 || state.last_pos_block_offset != -1 {
        let prev_pos_fp = prev.map_or(0, |p| p.pos_start_fp);
        meta.write_vlong(state.pos_start_fp.saturating_sub(prev_pos_fp));
        if state.pay_start_fp != 0 {
            // pay delta comes BEFORE the pos-block offset (decodeTerm order)
            let prev_pay_fp = prev.map_or(0, |p| p.pay_start_fp);
            meta.write_vlong(state.pay_start_fp.saturating_sub(prev_pay_fp));
        }
        if state.last_pos_block_offset != -1 {
            meta.write_vlong(u64::try_from(state.last_pos_block_offset).unwrap_or(u64::MAX));
        }
    }
}

/// Term metadata carried into the terms dictionary.
#[derive(Clone)]
pub(crate) struct TermMeta {
    pub doc_start_fp: u64,
    /// `df == 1` terms pulse their doc id into the terms dict instead of a block.
    pub singleton_doc_id: Option<i32>,
    pub doc_freq: u32,
    /// Total term freq (== `doc_freq` for docs-only fields).
    pub total_term_freq: u64,
    /// Absolute `.pos` start pointer for the term (0 when positions are absent).
    pub pos_start_fp: u64,
    /// `.pos` offset of the last full pos block, -1 when the term fits one block.
    pub last_pos_block_offset: i64,
    /// Absolute `.pay` start pointer (0 when offsets are absent).
    pub pay_start_fp: u64,
    /// `.pay` offset of the last full pay block, -1 when absent.
    pub last_pay_block_offset: i64,
}

/// `Lucene104PostingsWriter.writeVInt15/writeVLong15`: two bytes when the value fits
/// 15 bits (LE short — `DataOutput.writeShort`), else a marked LE short of the low 15
/// bits + a vLong extension.
fn write_vint15(out: &mut LuceneOut, v: u32) {
    if v & !0x7FFF == 0 {
        out.write_short(v as u16);
    } else {
        out.write_short(0x8000 | (v & 0x7FFF) as u16);
        out.write_vlong(u64::from(v >> 15));
    }
}

fn num_group_bytes(v: i32) -> usize {
    let v = u32::try_from(v).unwrap_or(u32::MAX);
    4 - usize::try_from(v.leading_zeros() / 8).unwrap_or(0)
}

/// `GroupVIntUtil.writeGroupVInts`: groups of 4 values behind one control byte
/// (2 bits of encoded-size-minus-1 per value, values little-endian), vint tail.
fn write_group_vints(out: &mut LuceneOut, values: &[i32]) {
    let mut at = 0;
    while values.len() - at >= 4 {
        let n = [
            num_group_bytes(values[at]),
            num_group_bytes(values[at + 1]),
            num_group_bytes(values[at + 2]),
            num_group_bytes(values[at + 3]),
        ];
        out.write_byte(((n[0] - 1) << 6 | (n[1] - 1) << 4 | (n[2] - 1) << 2 | (n[3] - 1)) as u8);
        for (k, v) in values[at..at + 4].iter().enumerate() {
            let bytes = (*v as u32).to_le_bytes();
            out.write_bytes(&bytes[..n[k]]);
        }
        at += 4;
    }
    for v in &values[at..] {
        out.write_vint(u32::try_from(*v).unwrap_or(u32::MAX));
    }
}

/// `PForUtil.encode`: 256 freqs as patched FOR — at most 7 exceptions carry their
/// high bits in trailing (index, value) byte pairs; an all-equal low block collapses
/// to a vInt.
fn pfor_util_encode(freqs: &mut [u32; P_BLOCK], out: &mut LuceneOut) {
    let mut histogram = [0usize; 32];
    let mut max_bits = 0u32;
    for v in freqs.iter() {
        let bits = 32 - v.leading_zeros();
        histogram[bits as usize] += 1;
        max_bits = max_bits.max(bits);
    }
    let min_bits = max_bits.saturating_sub(8);
    let mut cumulative = 0usize;
    let mut patched_bits = max_bits;
    let mut num_exceptions = 0usize;
    let mut b = max_bits;
    while b >= min_bits && b > 0 {
        if cumulative > P_MAX_EXCEPTIONS {
            break;
        }
        patched_bits = b;
        num_exceptions = cumulative;
        cumulative += histogram[b as usize];
        b -= 1;
    }
    let max_unpatched = (1u32 << patched_bits).wrapping_sub(1);
    let mut exceptions = Vec::with_capacity(num_exceptions * 2);
    if num_exceptions > 0 {
        for (i, v) in freqs.iter_mut().enumerate() {
            if *v > max_unpatched {
                exceptions.push(i as u8);
                exceptions.push((*v >> patched_bits) as u8);
                *v &= max_unpatched;
            }
        }
    }
    let all_equal = freqs[1..].iter().all(|v| *v == freqs[0]);
    if all_equal && max_bits <= 8 {
        // all-equal blocks drop the bit width entirely; exception high bits are
        // pre-shifted so the decoder can add them onto the collapsed value
        if !exceptions.is_empty() {
            for e in exceptions[1..].iter_mut().step_by(2) {
                *e = e.checked_shl(patched_bits).unwrap_or(0);
            }
        }
        out.write_byte((num_exceptions as u8) << 5);
        out.write_vint(freqs[0]);
    } else {
        out.write_byte(((num_exceptions as u8) << 5) | patched_bits as u8);
        let mut packed = Out::new();
        crate::codec::forutil::encode(freqs, patched_bits, &mut packed);
        out.append_out(&packed);
    }
    out.write_bytes(&exceptions);
}

/// `Lucene104PostingsWriter.writeImpacts`: (freq, norm) pairs, strictly increasing
/// in both; most norms step by one so normDelta usually folds into one vInt.
fn write_impacts(impacts: &[(u32, u8)], out: &mut LuceneOut) {
    let mut prev_freq = 0u32;
    let mut prev_norm = 0u64;
    for (freq, norm) in impacts {
        let freq_delta = freq - prev_freq - 1;
        let norm_delta = u64::from(*norm) - prev_norm - 1;
        if norm_delta == 0 {
            out.write_vint(freq_delta << 1);
        } else {
            out.write_vint((freq_delta << 1) | 1);
            out.write_zlong(i64::try_from(norm_delta).unwrap_or(i64::MAX));
        }
        prev_freq = *freq;
        prev_norm = u64::from(*norm);
    }
}

/// The competitive (freq, norm) pairs over a per-norm-byte max-freq accumulator
/// (`CompetitiveImpactAccumulator.getCompetitiveFreqNormPairs`): norms ascending,
/// only entries that raise the running max freq.
fn competitive_impacts(max_freqs: &[u32; 256]) -> Vec<(u32, u8)> {
    let mut impacts = Vec::new();
    let mut running_max = 0u32;
    for (norm, &freq) in max_freqs.iter().enumerate() {
        if freq > running_max {
            impacts.push((freq, norm as u8));
            running_max = freq;
        }
    }
    impacts
}

/// `PostingsUtil.writeVIntBlock`: combined (docDelta<<1 | freq==1) group-vints, then
/// the freqs > 1 as plain vints.
fn write_vint_block(out: &mut LuceneOut, deltas: &[i32], freqs: &[u32]) {
    let mut combined: Vec<i32> = Vec::with_capacity(deltas.len());
    for (d, f) in deltas.iter().zip(freqs) {
        combined.push(d << 1 | i32::from(*f == 1));
    }
    write_group_vints(out, &combined);
    for f in freqs {
        if *f != 1 {
            out.write_vint(*f);
        }
    }
}

/// The per-field postings features (`Lucene104PostingsWriter.setField`).
#[allow(clippy::struct_excessive_bools)] // mirrors the field's index options
#[derive(Clone, Copy, Default)]
pub(crate) struct FieldModes {
    pub freqs: bool,
    pub positions: bool,
    pub offsets: bool,
    pub norms: bool,
}

// ===== Lucene90 doc values (numeric + sorted; dense single-valued) =====

const DV_VERSION: u32 = 0;
const DV_DATA_CODEC: &str = "Lucene90DocValuesData";
const DV_META_CODEC: &str = "Lucene90DocValuesMetadata";
const DV_DIRECT_MONOTONIC_BLOCK_SHIFT: u32 = 16;
const DV_TERMS_DICT_BLOCK_SHIFT: u32 = 6;
const DV_TERMS_DICT_BLOCK_SIZE: usize = 1 << DV_TERMS_DICT_BLOCK_SHIFT;
const DV_REVERSE_INDEX_SHIFT: u32 = 10;
const DV_NUMERIC_TYPE: u8 = 0;
const DV_SORTED_TYPE: u8 = 2;
const DV_BINARY_TYPE: u8 = 1;

/// Lucene90 doc values for the dense single-valued fields this port writes.
/// Numeric values use the DELTA single-block strategy (always valid; blocks are
/// only a space optimization); sorted fields append the LZ4-compressed terms
/// dict and the reverse index per `Lucene90DocValuesConsumer`.
pub(crate) struct LuceneDocValuesWriter {
    dvd: LuceneOut,
    dvm: LuceneOut,
}

impl LuceneDocValuesWriter {
    pub(crate) fn new(id: &[u8; 16]) -> Self {
        let suffix = &dv_suffix(0);
        let mut dvd = LuceneOut::new();
        index_header(&mut dvd, DV_DATA_CODEC, DV_VERSION, id, suffix);
        let mut dvm = LuceneOut::new();
        index_header(&mut dvm, DV_META_CODEC, DV_VERSION, id, suffix);
        Self { dvd, dvm }
    }

    /// `writeValues` (numeric path): dense marker, DELTA single-block over
    /// `(v - min) / gcd` packed with `DirectWriter`. `values` covers every doc.
    pub(crate) fn numeric(&mut self, field_number: u32, values: &[i64]) {
        let min = *values.iter().min().unwrap_or(&0);
        let max = *values.iter().max().unwrap_or(&0);
        let first = values.first().copied().unwrap_or(0);
        let mut gcd: u64 = 0;
        for v in values {
            if gcd == 1 {
                break;
            }
            let diff = v.wrapping_sub(first);
            if diff.unsigned_abs() > u64::try_from(i64::MAX).unwrap_or(u64::MAX) / 2 {
                gcd = 1;
            } else {
                gcd = gcd_of(gcd, diff.unsigned_abs());
            }
        }
        let gcd = gcd.max(1);
        let span = (max.wrapping_sub(min) as u64) / gcd;
        let bits = direct_bits_required(span);
        self.dvm.write_int(field_number);
        self.dvm.write_byte(DV_NUMERIC_TYPE);
        // dense: every doc has a value
        self.dvm.write_long(-1i64 as u64);
        self.dvm.write_long(0);
        self.dvm.write_short(u16::MAX - 1); // -1
        self.dvm.write_byte(u8::MAX); // -1
        self.dvm.write_long(values.len() as u64);
        self.dvm.write_int(u32::MAX); // tableSize: -1 (no table)
        self.dvm.write_byte(bits as u8);
        self.dvm.write_long(min as u64);
        self.dvm.write_long(gcd);
        let start_offset = self.dvd.buf().len() as u64;
        self.dvm.write_long(start_offset);
        // single-block DELTA data
        let total_bits = values.len() * bits as usize;
        let mut data = vec![0u8; total_bits.div_ceil(8)];
        for (i, v) in values.iter().enumerate() {
            let packed = (v.wrapping_sub(min) as u64) / gcd;
            write_direct_bits(&mut data, i, bits, packed);
        }
        self.dvd.write_bytes(&data);
        let padding = direct_padding(bits);
        for _ in 0..padding {
            self.dvd.write_byte(0);
        }
        self.dvm
            .write_long(self.dvd.buf().len() as u64 - start_offset);
        self.dvm.write_long(-1i64 as u64); // jumpTableOffset
    }

    /// `doAddSortedField` + `addTermsDict` + `writeTermsIndex`: DELTA ords,
    /// LZ4-compressed 64-term blocks with prefix-coded suffixes, reverse index.
    pub(crate) fn sorted(&mut self, field_number: u32, ords: &[u32], terms: &[Vec<u8>]) {
        // numeric ords entry
        let min_ord = *ords.iter().min().unwrap_or(&0);
        let max_ord = *ords.iter().max().unwrap_or(&0);
        let bits = direct_bits_required(u64::from(max_ord - min_ord));
        self.dvm.write_int(field_number);
        self.dvm.write_byte(DV_SORTED_TYPE);
        self.dvm.write_long(-1i64 as u64);
        self.dvm.write_long(0);
        self.dvm.write_short(u16::MAX - 1);
        self.dvm.write_byte(u8::MAX);
        self.dvm.write_long(ords.len() as u64);
        self.dvm.write_int(u32::MAX);
        self.dvm.write_byte(bits as u8);
        self.dvm.write_long(u64::from(min_ord));
        self.dvm.write_long(1);
        let start_offset = self.dvd.buf().len() as u64;
        self.dvm.write_long(start_offset);
        let total_bits = ords.len() * bits as usize;
        let mut data = vec![0u8; total_bits.div_ceil(8)];
        for (i, ord) in ords.iter().enumerate() {
            write_direct_bits(&mut data, i, bits, u64::from(ord - min_ord));
        }
        self.dvd.write_bytes(&data);
        let padding = direct_padding(bits);
        for _ in 0..padding {
            self.dvd.write_byte(0);
        }
        self.dvm
            .write_long(self.dvd.buf().len() as u64 - start_offset);
        self.dvm.write_long(-1i64 as u64);

        self.add_terms_dict(terms);
    }

    /// `addTermsDict`: LZ4-with-dictionary compressed 64-term blocks, block
    /// addresses via `DirectMonotonic`, then the reverse index (groups of 1024).
    fn add_terms_dict(&mut self, terms: &[Vec<u8>]) {
        let size = terms.len();
        self.dvm.write_vlong(size as u64);
        self.dvm.write_int(DV_DIRECT_MONOTONIC_BLOCK_SHIFT);

        // term blocks into .dvd, block addresses buffered then appended
        let start = self.dvd.buf().len() as u64;
        let mut address_buffer = LuceneOut::new();
        let num_blocks = size.div_ceil(DV_TERMS_DICT_BLOCK_SIZE);
        let mut address_meta = LuceneOut::new();
        {
            let mut dmw = DmwBytes::new(
                &mut address_meta,
                &mut address_buffer,
                num_blocks as u64,
                DV_DIRECT_MONOTONIC_BLOCK_SHIFT,
            );
            let mut previous: &[u8] = &[];
            let mut block_open = false;
            let mut block_body: Vec<u8> = Vec::new();
            let mut block_first_len = 0usize;
            for (ord, term) in terms.iter().enumerate() {
                if ord % DV_TERMS_DICT_BLOCK_SIZE == 0 {
                    if block_open {
                        // flush the closed block: [vint suffixLen][LZ4 of the
                        // suffixes]; the dict term is already in the stream and
                        // not counted
                        let suffix_len = block_body.len() - block_first_len;
                        if suffix_len > 0 {
                            let compressed = compress_stored_block(&block_body[block_first_len..]);
                            self.dvd
                                .write_vint(u32::try_from(suffix_len).unwrap_or(u32::MAX));
                            self.dvd.write_bytes(&compressed);
                        }
                        block_body = Vec::new();
                    }
                    dmw.add(self.dvd.buf().len() as u64 - start);
                    self.dvd
                        .write_vint(u32::try_from(term.len()).unwrap_or(u32::MAX));
                    self.dvd.write_bytes(term);
                    block_first_len = term.len();
                    block_body.extend_from_slice(term);
                    block_open = true;
                } else {
                    let prefix = prefix_len(previous, term);
                    let suffix = term.len() - prefix;
                    block_body.push(
                        u8::try_from(prefix.min(15)).unwrap_or(15)
                            | u8::try_from(suffix.saturating_sub(1).min(15)).unwrap_or(15) << 4,
                    );
                    if prefix >= 15 {
                        block_body.extend_from_slice(&vint_bytes_u64(
                            u64::try_from(prefix - 15).unwrap_or(0),
                        ));
                    }
                    if suffix >= 16 {
                        block_body.extend_from_slice(&vint_bytes_u64(
                            u64::try_from(suffix - 16).unwrap_or(0),
                        ));
                    }
                    block_body.extend_from_slice(&term[prefix..]);
                }
                previous = term;
            }
            if block_open && block_body.len() > block_first_len {
                let suffix_len = block_body.len() - block_first_len;
                let compressed = compress_stored_block(&block_body[block_first_len..]);
                self.dvd
                    .write_vint(u32::try_from(suffix_len).unwrap_or(u32::MAX));
                self.dvd.write_bytes(&compressed);
            }
            dmw.finish();
        }
        // the DMW metas belong in the .dvm before maxLength (written during add/finish)
        self.dvm.append_from(&address_meta);
        let max_length = terms.iter().map(Vec::len).max().unwrap_or(0);
        let max_block_length = terms
            .chunks(DV_TERMS_DICT_BLOCK_SIZE)
            .map(|c| c.iter().map(Vec::len).sum::<usize>())
            .max()
            .unwrap_or(0);
        self.dvm
            .write_int(u32::try_from(max_length).unwrap_or(u32::MAX));
        self.dvm
            .write_int(u32::try_from(max_block_length).unwrap_or(u32::MAX));
        self.dvm.write_long(start);
        self.dvm.write_long(self.dvd.buf().len() as u64 - start);
        let addr_start = self.dvd.buf().len() as u64;
        self.dvd.append_from(&address_buffer);
        self.dvm.write_long(addr_start);
        self.dvm
            .write_long(self.dvd.buf().len() as u64 - addr_start);

        self.write_reverse_index(terms);
    }

    /// `writeTermsIndex`: groups of 1024 terms, each group carrying the sort-key
    /// prefix bytes of its first term, addressed by `DirectMonotonic`.
    fn write_reverse_index(&mut self, terms: &[Vec<u8>]) {
        self.dvm.write_int(DV_REVERSE_INDEX_SHIFT);
        let start = self.dvd.buf().len() as u64;
        let group_size = 1usize << DV_REVERSE_INDEX_SHIFT;
        let num_blocks = 1 + terms.len().div_ceil(group_size);
        let mut address_meta = LuceneOut::new();
        let mut address_buffer = LuceneOut::new();
        {
            let mut dmw = DmwBytes::new(
                &mut address_meta,
                &mut address_buffer,
                num_blocks as u64,
                DV_DIRECT_MONOTONIC_BLOCK_SHIFT,
            );
            let mut offset = 0usize;
            let mut previous: &[u8] = &[];
            for (ord, term) in terms.iter().enumerate() {
                if ord % group_size == 0 {
                    dmw.add(offset as u64);
                    let sort_key_len = if ord == 0 {
                        0
                    } else {
                        prefix_len(previous, term)
                    };
                    offset += sort_key_len;
                    self.dvd.write_bytes(&term[..sort_key_len]);
                }
                if ord % group_size == group_size - 1 {
                    previous = term;
                }
            }
            dmw.add(offset as u64);
            dmw.finish();
        }
        self.dvm.append_from(&address_meta);
        self.dvm.write_long(start);
        self.dvm.write_long(self.dvd.buf().len() as u64 - start);
        let addr_start = self.dvd.buf().len() as u64;
        self.dvd.append_from(&address_buffer);
        self.dvm.write_long(addr_start);
        self.dvm
            .write_long(self.dvd.buf().len() as u64 - addr_start);
        let _ = &mut address_meta;
    }

    /// `addBinaryField` (dense single-valued): raw concatenation + per-doc
    /// addresses via `DirectMonotonic` when lengths vary.
    pub(crate) fn binary(&mut self, field_number: u32, values: &[Vec<u8>]) {
        self.dvm.write_int(field_number);
        self.dvm.write_byte(DV_BINARY_TYPE);
        let start = self.dvd.buf().len() as u64;
        self.dvm.write_long(start);
        for v in values {
            self.dvd.write_bytes(v);
        }
        self.dvm.write_long(self.dvd.buf().len() as u64 - start);
        // dense quad
        self.dvm.write_long(-1i64 as u64);
        self.dvm.write_long(0);
        self.dvm.write_short(u16::MAX - 1);
        self.dvm.write_byte(u8::MAX);
        self.dvm
            .write_int(u32::try_from(values.len()).unwrap_or(u32::MAX));
        let min_len = values.iter().map(Vec::len).min().unwrap_or(0);
        let max_len = values.iter().map(Vec::len).max().unwrap_or(0);
        self.dvm
            .write_int(u32::try_from(min_len).unwrap_or(u32::MAX));
        self.dvm
            .write_int(u32::try_from(max_len).unwrap_or(u32::MAX));
        if max_len > min_len {
            let addr_start = self.dvd.buf().len() as u64;
            self.dvm.write_long(addr_start);
            self.dvm.write_vint(DV_DIRECT_MONOTONIC_BLOCK_SHIFT);
            let mut address_meta = LuceneOut::new();
            let mut address_buffer = LuceneOut::new();
            {
                let mut dmw = DmwBytes::new(
                    &mut address_meta,
                    &mut address_buffer,
                    u64::try_from(values.len() + 1).unwrap_or(u64::MAX),
                    DV_DIRECT_MONOTONIC_BLOCK_SHIFT,
                );
                let mut addr = 0u64;
                dmw.add(addr);
                for v in values {
                    addr += v.len() as u64;
                    dmw.add(addr);
                }
                dmw.finish();
            }
            self.dvm.append_from(&address_meta);
            self.dvm
                .write_long(self.dvd.buf().len() as u64 - addr_start);
            let data_start = self.dvd.buf().len() as u64;
            self.dvd.append_from(&address_buffer);
            self.dvm.write_long(data_start);
            self.dvm
                .write_long(self.dvd.buf().len() as u64 - data_start);
        }
    }

    /// `.dvm` EOF marker + footer, `.dvd` footer; writes both files.
    pub(crate) fn close(mut self, dir: &Path, name: &str, suffix: &str) -> Result<()> {
        self.dvm.write_int(u32::MAX); // writeInt(-1): EOF marker
        footer(&mut self.dvm);
        footer(&mut self.dvd);
        write_synced_lucene(&dir.join(format!("{name}_{suffix}.dvd")), self.dvd.buf())?;
        write_synced_lucene(&dir.join(format!("{name}_{suffix}.dvm")), self.dvm.buf())?;
        Ok(())
    }
}

/// Byte-wise common prefix length (the ASCII-safe stand-in for
/// `StringHelper::sortKeyLength`; differs only for non-UTF8-order byte sequences).
fn prefix_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

const fn gcd_of(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `DirectWriter` bit writing into a fully sized buffer (LSB-first, Lucene order).
fn write_direct_bits(buf: &mut [u8], index: usize, bits: u32, value: u64) {
    let mut bitpos = index * bits as usize;
    let mut rest = value;
    let mut left = bits;
    while left > 0 {
        let at = bitpos / 8;
        let off = (bitpos % 8) as u32;
        let take = left.min(8 - off);
        let chunk = (rest & ((1u64 << take) - 1)) as u8;
        buf[at] |= chunk << off;
        rest >>= take;
        bitpos += take as usize;
        left -= take;
    }
}

/// `DirectWriter.unsignedBitsRequired`: bits required rounded up to the widths
/// `DirectWriter` (and thus the dv readers) support.
fn direct_bits_required(values_span: u64) -> u32 {
    const SUPPORTED: [u32; 14] = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64];
    let raw = 64u32 - (values_span | 1).leading_zeros();
    SUPPORTED.iter().copied().find(|&b| b >= raw).unwrap_or(64)
}

/// `DirectWriter.paddingBytesNeeded`: reader alignment padding after the data.
const fn direct_padding(bits: u32) -> u32 {
    if bits > 32 {
        64 - bits
    } else if bits > 16 {
        32 - bits
    } else if bits > 8 {
        16 - bits
    } else {
        0
    }
}

/// `vint` bytes (our native convention, same as Lucene's writeVInt).
fn vint_bytes_u64(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while v & !0x7F != 0 {
        out.push(((v & 0x7F) | 0x80) as u8);
        v >>= 7;
    }
    out.push(v as u8);
    out
}

/// A `DirectMonotonicWriter` over raw byte buffers (meta stream + data stream).
struct DmwBytes<'a> {
    meta: &'a mut LuceneOut,
    data: &'a mut LuceneOut,
    values: Vec<i64>,
    block_shift: u32,
}

impl<'a> DmwBytes<'a> {
    fn new(
        meta: &'a mut LuceneOut,
        data: &'a mut LuceneOut,
        num_values: u64,
        block_shift: u32,
    ) -> Self {
        Self {
            meta,
            data,
            values: Vec::with_capacity(usize::try_from(num_values).unwrap_or(0)),
            block_shift,
        }
    }

    fn add(&mut self, v: u64) {
        self.values.push(v as i64);
    }

    fn finish(&mut self) {
        DirectMonotonic {
            values: std::mem::take(&mut self.values),
            block_shift: self.block_shift,
        }
        .write(self.meta, self.data);
    }
}

// ===== Lucene90 points (BKD, 1-D) =====

const BKD_FILE_VERSION: u32 = 1; // Lucene90PointsFormat VERSION_CURRENT
const BKD_VERSION: u32 = 10; // BKDWriter VERSION_CURRENT (vectorized BPV24 + BPV21)
const BKD_DATA_CODEC: &str = "Lucene90PointsFormatData";
const BKD_INDEX_CODEC: &str = "Lucene90PointsFormatIndex";
const BKD_META_CODEC: &str = "Lucene90PointsFormatMeta";
const BKD_BYTES_PER_DIM: usize = 8;
const BKD_MAX_POINTS_IN_LEAF: usize = 512;
const BKD_LAST_LITERALS: usize = 5; // matches Lucene's LZ4 tail rule

/// Lucene90 BKD points for 1-D i64/f64 fields (dense, one value per doc):
/// sorted leaf blocks with Lucene doc-id encodings + prefix-coded split
/// values, and the recursive packed index in .kdi per `BKDWriter.packIndex`.
pub(crate) struct LucenePointsWriter {
    kdd: LuceneOut,
    kdm: LuceneOut,
    kdi: LuceneOut,
}

struct LeafBlock {
    /// sorted packed values (BE bytes), one per point
    values: Vec<u64>,
    /// doc ids aligned with values (ascending values; ties by doc id)
    docs: Vec<u32>,
}

impl LucenePointsWriter {
    pub(crate) fn new(id: &[u8; 16]) -> Self {
        let mut kdd = LuceneOut::new();
        index_header(&mut kdd, BKD_DATA_CODEC, BKD_FILE_VERSION, id, "");
        let mut kdm = LuceneOut::new();
        index_header(&mut kdm, BKD_META_CODEC, BKD_FILE_VERSION, id, "");
        let mut kdi = LuceneOut::new();
        index_header(&mut kdi, BKD_INDEX_CODEC, BKD_FILE_VERSION, id, "");
        Self { kdd, kdm, kdi }
    }

    /// `BKDWriter.writeField` + `finish` for one 1-D field. `points` are the
    /// buffered (bits, doc) pairs; duplicates allowed (ties sorted by doc).
    pub(crate) fn write_field(&mut self, field_number: u32, mut points: Vec<(u64, u32)>) {
        points.sort_by_key(|(v, d)| (*v, *d));
        // leaf blocks of 512 sorted points
        let leaves: Vec<LeafBlock> = points
            .chunks(BKD_MAX_POINTS_IN_LEAF)
            .map(|c| LeafBlock {
                values: c.iter().map(|(v, _)| *v).collect(),
                docs: c.iter().map(|(_, d)| *d).collect(),
            })
            .collect();
        let num_leaves = leaves.len();
        let min_packed = leaves[0].values[0];
        let max_packed = leaves[num_leaves - 1].values[leaves[num_leaves - 1].values.len() - 1];
        let point_count = points.len();
        let mut docs_seen: Vec<u32> = Vec::new();
        for (_, doc) in &points {
            if docs_seen.last() != Some(doc) {
                docs_seen.push(*doc);
            }
        }

        // data: leaf blocks
        let data_start = self.kdd.buf().len() as u64;
        let mut leaf_fps: Vec<u64> = Vec::with_capacity(num_leaves);
        for leaf in &leaves {
            leaf_fps.push(self.kdd.buf().len() as u64);
            // writeLeafBlockDocs: the point count precedes the doc-id block
            self.kdd
                .write_vint(u32::try_from(leaf.docs.len()).unwrap_or(u32::MAX));
            write_doc_ids(&mut self.kdd, &leaf.docs);
            // common prefixes (1-D): between the first and last values
            let prefix = prefix_len_be(min_packed_of(leaf), max_packed_of(leaf));
            self.kdd
                .write_vint(u32::try_from(prefix).unwrap_or(u32::MAX));
            self.kdd
                .write_bytes(&min_packed_of(leaf).to_be_bytes()[..prefix]);
            write_leaf_values(&mut self.kdd, &leaf.values, prefix);
        }

        // meta: per-field entry
        self.kdm.write_int(field_number);
        // CodecUtil.writeHeader: BE magic + codec string + BE int version (no id)
        self.kdm.write_be_int32(LUCENE_MAGIC);
        write_string(&mut self.kdm, "BKD");
        self.kdm.write_be_int32(BKD_VERSION);
        self.kdm.write_vint(1); // numDims
        self.kdm.write_vint(1); // numIndexDims
        self.kdm.write_vint(BKD_MAX_POINTS_IN_LEAF as u32);
        self.kdm.write_vint(BKD_BYTES_PER_DIM as u32);
        self.kdm.write_vint(num_leaves as u32);
        self.kdm.write_bytes(&min_packed.to_be_bytes());
        self.kdm.write_bytes(&max_packed.to_be_bytes());
        self.kdm.write_vlong(point_count as u64);
        self.kdm.write_vint(docs_seen.len() as u32);
        let leaf_first_values: Vec<u64> = leaves.iter().map(|l| l.values[0]).collect();
        let packed_index = pack_index(&leaf_fps, &leaf_first_values);
        self.kdm
            .write_vint(u32::try_from(packed_index.len()).unwrap_or(u32::MAX));
        self.kdm.write_long(data_start);
        let index_out_len = self.kdi.buf().len() as u64;
        self.kdm.write_long(index_out_len);
        self.kdi.write_bytes(&packed_index);
    }

    /// `Lucene90PointsWriter.finish`: EOF marker, footers ×3, index/data lengths.
    pub(crate) fn close(mut self, dir: &Path, name: &str) -> Result<()> {
        self.kdm.write_int(u32::MAX); // writeInt(-1): EOF marker
        footer(&mut self.kdi);
        footer(&mut self.kdd);
        self.kdm
            .write_long(u64::try_from(self.kdi.buf().len()).unwrap_or(u64::MAX));
        self.kdm
            .write_long(u64::try_from(self.kdd.buf().len()).unwrap_or(u64::MAX));
        footer(&mut self.kdm);
        write_synced_lucene(&dir.join(format!("{name}.kdd")), self.kdd.buf())?;
        write_synced_lucene(&dir.join(format!("{name}.kdi")), self.kdi.buf())?;
        write_synced_lucene(&dir.join(format!("{name}.kdm")), self.kdm.buf())?;
        Ok(())
    }
}

fn min_packed_of(leaf: &LeafBlock) -> u64 {
    leaf.values[0]
}

fn max_packed_of(leaf: &LeafBlock) -> u64 {
    leaf.values[leaf.values.len() - 1]
}

/// `DocIdsWriter::writeDocIds` (ascending doc ids): `CONTINUOUS_IDS` / `BITSET_IDS` /
/// `DELTA_BPV_16` / `BPV_21`, exactly per Lucene.
fn write_doc_ids(out: &mut LuceneOut, docs: &[u32]) {
    let mut strictly_sorted = true;
    let mut min = docs[0];
    let mut max = docs[0];
    for w in docs.windows(2) {
        if w[0] >= w[1] {
            strictly_sorted = false;
        }
        min = min.min(w[1]);
        max = max.max(w[1]);
    }
    let min2max = u64::from(max - min + 1);
    let count = docs.len();
    if strictly_sorted && min2max == count as u64 {
        out.write_byte(0xFE); // CONTINUOUS_IDS = (byte) -2
        out.write_vint(docs[0]);
        return;
    }
    if strictly_sorted && min2max <= (count as u64) << 4 {
        out.write_byte(0xFF); // BITSET_IDS = (byte) -1
        // FixedBitSet: vInt word length + LE longs
        let words = count
            .div_ceil(64)
            .max((usize::try_from(max).unwrap_or(0) + 64) / 64);
        let num_words = usize::try_from(max).unwrap_or(0) / 64 + 1;
        let _ = words;
        out.write_vint(u32::try_from(num_words).unwrap_or(u32::MAX));
        for word in 0..num_words {
            let mut bits = 0u64;
            for (i, doc) in docs.iter().enumerate() {
                let bit = (*doc as usize) / 64;
                if bit == word {
                    bits |= 1u64 << ((*doc as usize) % 64);
                }
                let _ = i;
            }
            out.write_long(bits);
        }
        return;
    }
    if min2max <= 0xFFFF {
        out.write_byte(16); // DELTA_BPV_16
        out.write_vint(min);
        let mut shifted: Vec<u64> = docs.iter().map(|doc| u64::from(doc - min)).collect();
        let half = count / 2;
        for i in 0..half {
            shifted[i] = shifted[half + i] | (shifted[i] << 16);
        }
        for v in &shifted[..half] {
            out.write_int(*v as u32);
        }
        if count & 1 == 1 {
            out.write_short((shifted[half] & 0xFFFF) as u16);
        }
        return;
    }
    // BPV_21: 21-bit values packed 7 per 3 ints... per Lucene: 2/3 in the high
    // bits of ints, remainders in the low 11 bits — 21 bits does not fit u32x3,
    // so values must be <= 0x1FFFFF
    out.write_byte(21); // BPV_21
    let one_third = count / 3 / 16 * 16;
    let num_ints = one_third * 2;
    let mut scratch: Vec<u32> = vec![0; count.max(num_ints)];
    for (i, doc) in docs.iter().enumerate() {
        scratch[i] = (doc - min) << 11;
    }
    for i in 0..one_third {
        let long_idx = i + num_ints;
        scratch[i] |= (docs[long_idx] - min) & 0x7FF;
        scratch[i + one_third] |= ((docs[long_idx] - min) >> 11) & 0x7FF;
    }
    for v in &scratch[..num_ints] {
        out.write_int(*v);
    }
    for v in &scratch[num_ints..] {
        out.write_int(*v);
    }
}

fn prefix_len_be(a: u64, b: u64) -> usize {
    let (a, b) = (a.to_be_bytes(), b.to_be_bytes());
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// `writeLeafBlockPackedValues` (1-D): byte -1 when every value byte is the
/// common prefix; byte 0 (high cardinality) with run groups when values share a
/// byte at compressedByteOffset; byte -2 (low cardinality) with dedup runs.
fn write_leaf_values(out: &mut LuceneOut, values: &[u64], prefix: usize) {
    let count = values.len();
    let bytes: Vec<[u8; 8]> = values.iter().map(|v| v.to_be_bytes()).collect();
    if prefix == BKD_BYTES_PER_DIM {
        out.write_byte(0xFF); // (byte) -1: all equal
        return;
    }
    let compressed_byte_offset = prefix;
    // cardinality: unique values in the block (values are sorted)
    let cardinality = {
        let mut c = 1;
        for w in values.windows(2) {
            if w[0] != w[1] {
                c += 1;
            }
        }
        c
    };
    let (high_cardinality_cost, low_cardinality_cost) = if count == cardinality {
        (0, 1)
    } else {
        let mut num_run_lens = 0;
        let mut i = 0;
        while i < count {
            let b = bytes[i][compressed_byte_offset];
            let mut run = 1;
            while i + run < count && run < 0xFF && bytes[i + run][compressed_byte_offset] == b {
                run += 1;
            }
            num_run_lens += 1;
            i += run;
        }
        (
            count * (BKD_BYTES_PER_DIM - prefix - 1) + 2 * num_run_lens,
            cardinality * (BKD_BYTES_PER_DIM - prefix + 1),
        )
    };
    if low_cardinality_cost <= high_cardinality_cost {
        out.write_byte(0xFE); // (byte) -2: low cardinality
        // runs of equal values: vInt(runLen) + suffix bytes (prefix excluded)
        let mut i = 0;
        while i < count {
            let mut run = 1;
            while i + run < count && values[i + run] == values[i] {
                run += 1;
            }
            out.write_vint(run as u32);
            out.write_bytes(&bytes[i][prefix..]);
            i += run;
        }
    } else {
        out.write_byte(0); // sortedDim = 0: high cardinality
        let mut i = 0;
        while i < count {
            let b = bytes[i][compressed_byte_offset];
            let mut run = 1;
            while i + run < count && run < 0xFF && bytes[i + run][compressed_byte_offset] == b {
                run += 1;
            }
            out.write_byte(b);
            out.write_byte(run as u8);
            // per point: suffix bytes AFTER the common prefix, with the
            // compressed-byte-offset byte consumed by the group header
            for v in &bytes[i..i + run] {
                for (dim_byte, value_byte) in v.iter().enumerate() {
                    if dim_byte != compressed_byte_offset && dim_byte >= prefix {
                        out.write_byte(*value_byte);
                    }
                }
            }
            i += run;
        }
    }
}

/// `BKDWriter::packIndex` for a full balanced tree: recursive prefix-coded split
/// values, post-order left-then-right with vInt(leftNumBytes) separators.
/// `leaf_fps` are the leaf-block data offsets (ascending).
fn pack_index(leaf_fps: &[u64], leaf_first_values: &[u64]) -> Vec<u8> {
    let num_leaves = leaf_fps.len();
    let mut blocks: Vec<Vec<u8>> = Vec::new();
    let mut last_split = [0u8; BKD_BYTES_PER_DIM];
    let mut negative_deltas = [false; 1];
    let total = recurse_pack_index(
        &mut PackCtx {
            blocks: &mut blocks,
            leaf_fps,
            leaf_first_values,
            last_split: &mut last_split,
            negative_deltas: &mut negative_deltas,
        },
        0,
        false,
        0,
        num_leaves,
    );
    let mut index = Vec::with_capacity(total);
    for block in &blocks {
        index.extend_from_slice(block);
    }
    index
}

/// split values for the packed index: the split value at index (rightOffset - 1)
/// is the first value of leaf[rightOffset - 1], supplied via `leaf_first_values`.
/// Recursion state for `pack_index` (kept under the clippy arg limit).
struct PackCtx<'a> {
    blocks: &'a mut Vec<Vec<u8>>,
    leaf_fps: &'a [u64],
    leaf_first_values: &'a [u64],
    last_split: &'a mut [u8; BKD_BYTES_PER_DIM],
    negative_deltas: &'a mut [bool; 1],
}

#[allow(clippy::too_many_arguments)]
fn recurse_pack_index(
    ctx: &mut PackCtx<'_>,
    min_block_fp: u64,
    is_left: bool,
    leaves_offset: usize,
    num_leaves: usize,
) -> usize {
    let mut buf: Vec<u8> = Vec::new();
    if num_leaves == 1 {
        if is_left {
            return 0;
        }
        let delta = ctx.leaf_fps[leaves_offset] - min_block_fp;
        buf.extend_from_slice(&vint_bytes_u64(delta));
        ctx.blocks.push(std::mem::take(&mut buf));
        return buf.len();
    }
    let left_block_fp;
    if is_left {
        left_block_fp = min_block_fp;
    } else {
        left_block_fp = ctx.leaf_fps[leaves_offset];
        let delta = left_block_fp - min_block_fp;
        buf.extend_from_slice(&vint_bytes_u64(delta));
    }
    let num_left_leaf_nodes = num_left_leaf_nodes(num_leaves);
    let right_offset = leaves_offset + num_left_leaf_nodes;
    let split_offset = right_offset - 1;
    // split value: caller supplies via closure — see pack_index_with_splits
    // leafBlockStartValues entry i = first value of leaf i+1 (the first leaf is
    // skipped when appending), so the split value is the first value of the RIGHT
    // subtree's first leaf
    let split_value = ctx.leaf_first_values[split_offset + 1].to_be_bytes();
    let mut prefix = 0usize;
    while prefix < BKD_BYTES_PER_DIM && split_value[prefix] == ctx.last_split[prefix] {
        prefix += 1;
    }
    let mut first_diff_byte_delta =
        i32::from(split_value[prefix]) - i32::from(ctx.last_split[prefix]);
    // negativeDeltas: the left descent flips the diff so the stored code stays positive
    if ctx.negative_deltas[0] {
        first_diff_byte_delta = -first_diff_byte_delta;
    }
    let code = first_diff_byte_delta * i32::try_from(BKD_BYTES_PER_DIM + 1).unwrap_or(1)
        + i32::try_from(prefix).unwrap_or(0); // * numIndexDims(1) + splitDim(0)
    buf.extend_from_slice(&vint_bytes_u64(u64::try_from(code).unwrap_or(u64::MAX)));
    let suffix = BKD_BYTES_PER_DIM - prefix;
    if suffix > 1 {
        buf.extend_from_slice(&split_value[prefix + 1..]);
    }
    let saved_last_split = *ctx.last_split;
    ctx.last_split[prefix..].copy_from_slice(&split_value[prefix..]);
    let num_bytes = {
        let block = std::mem::take(&mut buf);
        let n = block.len();
        ctx.blocks.push(block);
        n
    };
    let idx_sav = ctx.blocks.len();
    ctx.blocks.push(Vec::new());
    ctx.negative_deltas[0] = true;
    let left_num_bytes =
        recurse_pack_index(ctx, left_block_fp, true, leaves_offset, num_left_leaf_nodes);
    if num_left_leaf_nodes != 1 {
        buf.extend_from_slice(&vint_bytes_u64(left_num_bytes as u64));
    }
    let bytes2 = std::mem::take(&mut buf);
    ctx.blocks[idx_sav] = bytes2;
    ctx.negative_deltas[0] = false;
    *ctx.last_split = saved_last_split;
    let right_num_bytes = recurse_pack_index(
        ctx,
        left_block_fp,
        false,
        right_offset,
        num_leaves - num_left_leaf_nodes,
    );
    // total size = node block + separator vint + left + right
    let separator_len = ctx.blocks[idx_sav].len();
    num_bytes + separator_len + left_num_bytes + right_num_bytes
}

fn num_left_leaf_nodes(num_leaves: usize) -> usize {
    let last_full_level =
        usize::try_from(u32::try_from(num_leaves).unwrap_or(1).ilog2()).unwrap_or(0);
    let leaves_full_level = 1usize << last_full_level;
    let num_left = leaves_full_level / 2;
    let unbalanced = num_leaves - leaves_full_level;
    num_left + unbalanced.min(num_left)
}

#[allow(clippy::struct_excessive_bools)] // mirrors the per-field index options
pub(crate) struct LucenePostingsWriter {
    doc: LuceneOut,
    psm: LuceneOut,
    level0: LuceneOut,
    level1: LuceneOut,
    scratch: LuceneOut,
    deltas: Vec<i32>,
    freqs: Vec<u32>,
    /// Per-field mode (`Lucene104PostingsWriter.setField`): freqs fields write
    /// packed freq blocks and impact-carrying skip data.
    write_freqs: bool,
    /// Positions mode: writes the `.pos` stream and pos pointers in skip entries.
    write_positions: bool,
    /// Offsets mode: offset blocks go to `.pay`, tails interleave into `.pos`.
    write_offsets: bool,
    pos: LuceneOut,
    pay: LuceneOut,
    offset_starts: Vec<i32>,
    offset_lengths: Vec<i32>,
    last_start_offset: i32,
    level0_last_pay_fp: u64,
    level1_last_pay_fp: u64,
    pos_deltas: Vec<i32>,
    pos_start_fp: u64,
    pay_start_fp: u64,
    level0_last_pos_fp: u64,
    level1_last_pos_fp: u64,
    last_position: i32,
    /// The four `.psm` impact stats (max over the segment, LE writeInts at close).
    max_impacts_l0: u32,
    max_impact_bytes_l0: u32,
    max_impacts_l1: u32,
    max_impact_bytes_l1: u32,
    /// Running max freq across the current level-1 span (impacts for its skip entry).
    level1_max_freq: Option<u32>,
    /// Norms mode: impacts carry per-norm competitive pairs instead of norm 1.
    has_norms: bool,
    /// Per-norm-byte max freq accumulators for the current block / level-1 span.
    level0_acc: [u32; 256],
    level1_acc: [u32; 256],
    doc_count: u32,
    last_doc_id: i32,
    level0_last_doc: i32,
    level1_last_doc: i32,
    doc_start_fp: u64,
}

impl LucenePostingsWriter {
    pub(crate) fn new(id: &[u8; 16], suffix: &str) -> Self {
        let mut doc = LuceneOut::new();
        index_header(&mut doc, DOC_CODEC, POSTINGS_VERSION, id, suffix);
        let mut psm = LuceneOut::new();
        index_header(&mut psm, META_CODEC, POSTINGS_VERSION, id, suffix);
        let mut pos = LuceneOut::new();
        index_header(&mut pos, POS_CODEC, POSTINGS_VERSION, id, suffix);
        let mut pay = LuceneOut::new();
        index_header(&mut pay, PAY_CODEC, POSTINGS_VERSION, id, suffix);
        Self {
            pay,
            doc,
            psm,
            pos,
            level0: LuceneOut::new(),
            level1: LuceneOut::new(),
            scratch: LuceneOut::new(),
            deltas: Vec::with_capacity(P_BLOCK),
            freqs: Vec::with_capacity(P_BLOCK),
            write_freqs: false,
            write_positions: false,
            write_offsets: false,
            offset_starts: Vec::with_capacity(P_BLOCK),
            offset_lengths: Vec::with_capacity(P_BLOCK),
            last_start_offset: 0,
            level0_last_pay_fp: 0,
            level1_last_pay_fp: 0,
            pos_deltas: Vec::with_capacity(P_BLOCK),
            pos_start_fp: 0,
            pay_start_fp: 0,
            level0_last_pos_fp: 0,
            level1_last_pos_fp: 0,
            last_position: 0,
            max_impacts_l0: 0,
            max_impact_bytes_l0: 0,
            max_impacts_l1: 0,
            max_impact_bytes_l1: 0,
            level1_max_freq: None,
            has_norms: false,
            level0_acc: [0; 256],
            level1_acc: [0; 256],
            doc_count: 0,
            last_doc_id: -1,
            level0_last_doc: -1,
            level1_last_doc: -1,
            doc_start_fp: 0,
        }
    }

    /// `Lucene104PostingsWriter.setField`: which postings features this field carries.
    pub(crate) const fn set_field(&mut self, field: FieldModes) {
        self.write_freqs = field.freqs;
        self.write_positions = field.positions;
        self.write_offsets = field.offsets;
        self.has_norms = field.norms;
    }

    pub(crate) fn start_term(&mut self) {
        self.doc_start_fp = u64::try_from(self.doc.buf().len()).unwrap_or(u64::MAX);
        self.pos_start_fp = u64::try_from(self.pos.buf().len()).unwrap_or(u64::MAX);
        self.pay_start_fp = u64::try_from(self.pay.buf().len()).unwrap_or(u64::MAX);
        // skip-entry pos deltas are relative to the term's start (the reader seeds
        // level0/level1PosEndFP from posStartFP)
        self.level0_last_pos_fp = self.pos_start_fp;
        self.level1_last_pos_fp = self.pos_start_fp;
        self.last_doc_id = -1;
        self.level0_last_doc = -1;
        self.level1_last_doc = -1;
        self.doc_count = 0;
        self.deltas.clear();
        self.freqs.clear();
        self.pos_deltas.clear();
        self.offset_starts.clear();
        self.offset_lengths.clear();
        self.last_position = 0;
        self.last_start_offset = 0;
        self.level0_last_pay_fp = u64::try_from(self.pay.buf().len()).unwrap_or(u64::MAX);
        self.level1_last_pay_fp = self.level0_last_pay_fp;
        self.level1_max_freq = None;
    }

    /// `addPosition` (no payloads in this port): pfor blocks every 256 positions;
    /// offset blocks land in `.pay`.
    pub(crate) fn write_position(&mut self, position: u32, start_offset: u32, end_offset: u32) {
        let delta = i32::try_from(position).unwrap_or(i32::MAX) - self.last_position;
        self.pos_deltas.push(delta);
        self.last_position = i32::try_from(position).unwrap_or(i32::MAX);
        if self.write_offsets {
            let start = i32::try_from(start_offset).unwrap_or(i32::MAX);
            self.offset_starts.push(start - self.last_start_offset);
            self.offset_lengths
                .push(i32::try_from(end_offset).unwrap_or(i32::MAX) - start);
            self.last_start_offset = start;
        }
        if self.pos_deltas.len() == P_BLOCK {
            let mut block = [0u32; P_BLOCK];
            for (slot, d) in block.iter_mut().zip(&self.pos_deltas) {
                *slot = u32::try_from(*d).unwrap_or(0);
            }
            pfor_util_encode(&mut block, &mut self.pos);
            self.pos_deltas.clear();
            if self.write_offsets {
                let mut starts = [0u32; P_BLOCK];
                let mut lengths = [0u32; P_BLOCK];
                for (slot, d) in starts.iter_mut().zip(&self.offset_starts) {
                    *slot = u32::try_from(*d).unwrap_or(0);
                }
                for (slot, d) in lengths.iter_mut().zip(&self.offset_lengths) {
                    *slot = u32::try_from(*d).unwrap_or(0);
                }
                pfor_util_encode(&mut starts, &mut self.pay);
                pfor_util_encode(&mut lengths, &mut self.pay);
                self.offset_starts.clear();
                self.offset_lengths.clear();
            }
        }
    }

    pub(crate) fn write_doc(&mut self, doc_id: u32, freq: u32, norm: u8) {
        if self.deltas.len() == P_BLOCK {
            self.flush_block(false);
        }
        let delta = i32::try_from(doc_id).unwrap_or(i32::MAX) - self.last_doc_id;
        self.deltas.push(delta);
        if self.write_freqs {
            self.freqs.push(freq);
            self.level1_max_freq = Some(self.level1_max_freq.unwrap_or(1).max(freq));
            // competitive (freq, norm) accumulator: norm 1 when the field omits norms
            let norm_byte = if self.has_norms { norm } else { 1 };
            self.level0_acc[usize::from(norm_byte)] =
                self.level0_acc[usize::from(norm_byte)].max(freq);
            self.level1_acc[usize::from(norm_byte)] =
                self.level1_acc[usize::from(norm_byte)].max(freq);
        }
        self.last_doc_id = i32::try_from(doc_id).unwrap_or(i32::MAX);
        self.last_position = 0; // Lucene's startDoc resets the position base per doc
        self.last_start_offset = 0;
        self.doc_count += 1; // Lucene's finishDoc
    }

    /// `Lucene104PostingsWriter.finishDoc` + `flushDocBlock`. Freq fields lead each
    /// skip entry with the block's competitive impacts (norm-less fields emit a
    /// single `(maxFreq, 1)` impact).
    fn flush_block(&mut self, finish_term: bool) {
        if self.deltas.len() < P_BLOCK {
            if self.write_freqs {
                write_vint_block(&mut self.level0, &self.deltas, &self.freqs);
            } else {
                write_group_vints(&mut self.level0, &self.deltas);
            }
        } else {
            if self.write_freqs {
                // impacts precede the block in the level-0 skip entry
                let impacts = competitive_impacts(&self.level0_acc);
                write_impacts(&impacts, &mut self.scratch);
                let num_impact_bytes = self.scratch.buf.len() as u64;
                self.max_impacts_l0 = self.max_impacts_l0.max(impacts.len() as u32);
                self.max_impact_bytes_l0 = self.max_impact_bytes_l0.max(num_impact_bytes as u32);
                self.level0_acc = [0; 256];
                self.level0.write_vlong(num_impact_bytes);
                let scratch = std::mem::take(&mut self.scratch);
                self.level0.append_from(&scratch);
                if self.write_positions {
                    // [vlong posFpDelta][byte posUpto] follow the impacts
                    self.level0.write_vlong(
                        u64::try_from(
                            self.pos
                                .buf
                                .len()
                                .saturating_sub(self.level0_last_pos_fp as usize),
                        )
                        .unwrap_or(u64::MAX),
                    );
                    self.level0
                        .write_byte(u8::try_from(self.pos_deltas.len()).unwrap_or(u8::MAX));
                    self.level0_last_pos_fp = u64::try_from(self.pos.buf.len()).unwrap_or(u64::MAX);
                    if self.write_offsets {
                        // [vlong payFpDelta][vint payloadBytes so far (0 here)]
                        self.level0.write_vlong(
                            u64::try_from(
                                self.pay
                                    .buf
                                    .len()
                                    .saturating_sub(self.level0_last_pay_fp as usize),
                            )
                            .unwrap_or(u64::MAX),
                        );
                        self.level0.write_vint(0);
                        self.level0_last_pay_fp =
                            u64::try_from(self.pay.buf.len()).unwrap_or(u64::MAX);
                    }
                }
            }
            let num_skip_bytes = self.level0.buf.len();
            self.encode_doc_block();
            if self.write_freqs {
                let mut freq_block = [0u32; P_BLOCK];
                freq_block[..self.freqs.len()].copy_from_slice(&self.freqs);
                pfor_util_encode(&mut freq_block, &mut self.level0);
            }
            write_vint15(
                &mut self.scratch,
                u32::try_from(self.last_doc_id - self.level0_last_doc).unwrap_or(u32::MAX),
            );
            write_vint15(
                &mut self.scratch,
                u32::try_from(self.level0.buf.len()).unwrap_or(u32::MAX),
            );
            let num_skip_bytes = num_skip_bytes + self.scratch.buf.len();
            self.level1
                .write_vlong(u64::try_from(num_skip_bytes).unwrap_or(u64::MAX));
            let scratch = std::mem::take(&mut self.scratch);
            self.level1.append_from(&scratch);
        }
        let block = std::mem::take(&mut self.level0);
        self.level1.append_from(&block);
        self.deltas.clear();
        self.freqs.clear();
        self.level0_last_doc = self.last_doc_id;
        if self.doc_count & P_LEVEL1_MASK == 0 {
            self.write_level1_skip();
        } else if finish_term {
            let level1 = std::mem::take(&mut self.level1);
            self.doc.append_from(&level1);
        }
    }

    /// The full-block body: dense marker, FOR packed deltas, or a doc-id bit set.
    fn encode_doc_block(&mut self) {
        let mut or = 0u32;
        for d in &self.deltas {
            or |= u32::try_from(*d).unwrap_or(0);
        }
        let doc_range = self.last_doc_id - self.level0_last_doc;
        if doc_range == P_BLOCK as i32 {
            self.level0.write_byte(0); // dense: every doc of the range is a hit
            return;
        }
        let bpv = 32 - or.leading_zeros();
        let doc_range = u32::try_from(doc_range).unwrap_or(u32::MAX);
        if u32::min(32, bpv + 1) * P_BLOCK as u32 <= doc_range {
            self.level0.write_byte(bpv as u8);
            let mut deltas: [u32; P_BLOCK] = [0; P_BLOCK];
            for (slot, d) in deltas.iter_mut().zip(&self.deltas) {
                *slot = u32::try_from(*d).unwrap_or(0);
            }
            let mut packed = Out::new();
            crate::codec::forutil::encode(&mut deltas, bpv, &mut packed);
            self.level0.append_out(&packed);
        } else {
            let num_longs = doc_range.div_ceil(64);
            self.level0.write_byte((-(i64::from(num_longs))) as u8);
            let mut bits = vec![0u64; usize::try_from(num_longs).unwrap_or(0)];
            let mut s: i64 = -1;
            for d in &self.deltas {
                s += i64::from(*d);
                let s = usize::try_from(s).unwrap_or(0);
                bits[s / 64] |= 1 << (s % 64);
            }
            for word in bits {
                self.level0.write_long(word);
            }
        }
    }

    fn write_level1_skip(&mut self) {
        self.doc
            .write_vint(u32::try_from(self.last_doc_id - self.level1_last_doc).unwrap_or(u32::MAX));
        if self.write_freqs {
            // level-1 entry: [vlong level1Len][short skipBytes][short numImpactBytes]
            // [impacts][the accumulated level-0 entries]
            let impacts = competitive_impacts(&self.level1_acc);
            write_impacts(&impacts, &mut self.scratch);
            let num_impact_bytes = self.scratch.buf.len() as u64;
            self.max_impacts_l1 = self.max_impacts_l1.max(impacts.len() as u32);
            self.max_impact_bytes_l1 = self.max_impact_bytes_l1.max(num_impact_bytes as u32);
            self.level1_acc = [0; 256];
            if self.write_positions {
                self.scratch.write_vlong(
                    self.pos
                        .buf
                        .len()
                        .saturating_sub(self.level1_last_pos_fp as usize)
                        as u64,
                );
                self.scratch
                    .write_byte(u8::try_from(self.pos_deltas.len()).unwrap_or(u8::MAX));
                self.level1_last_pos_fp = u64::try_from(self.pos.buf.len()).unwrap_or(u64::MAX);
                if self.write_offsets {
                    self.scratch.write_vlong(
                        self.pay
                            .buf
                            .len()
                            .saturating_sub(self.level1_last_pay_fp as usize)
                            as u64,
                    );
                    self.scratch.write_vint(0);
                    self.level1_last_pay_fp = u64::try_from(self.pay.buf.len()).unwrap_or(u64::MAX);
                }
            }
            let level1_len = 2 * 2 + self.scratch.buf.len() + self.level1.buf.len();
            self.doc
                .write_vlong(u64::try_from(level1_len).unwrap_or(u64::MAX));
            self.doc.write_short((self.scratch.buf.len() + 2) as u16);
            self.doc.write_short(num_impact_bytes as u16);
            let scratch = std::mem::take(&mut self.scratch);
            self.doc.append_from(&scratch);
        } else {
            self.doc
                .write_vlong(u64::try_from(self.level1.buf.len()).unwrap_or(u64::MAX));
        }
        let level1 = std::mem::take(&mut self.level1);
        self.doc.append_from(&level1);
        self.level1_last_doc = self.last_doc_id;
    }

    pub(crate) fn finish_term(&mut self, doc_freq: u32, total_term_freq: u64) -> TermMeta {
        let singleton = if doc_freq == 1 {
            Some(self.deltas[0] - 1)
        } else {
            self.flush_block(true);
            None
        };
        // positions: vInt-encode the tail (< 256) when the term has positions left;
        // offset tails interleave as (startDelta<<1 | lengthChanged) codes
        let mut last_pos_block_offset = -1i64;
        let mut last_pay_block_offset = -1i64;
        if self.write_positions {
            if total_term_freq > u64::try_from(P_BLOCK).unwrap_or(u64::MAX) {
                last_pos_block_offset = i64::try_from(
                    self.pos
                        .buf
                        .len()
                        .saturating_sub(self.pos_start_fp as usize),
                )
                .unwrap_or(i64::MAX);
                if self.write_offsets {
                    last_pay_block_offset = i64::try_from(
                        self.pay
                            .buf
                            .len()
                            .saturating_sub(self.pay_start_fp as usize),
                    )
                    .unwrap_or(i64::MAX);
                }
            }
            let mut last_offset_length = -1i32;
            for (i, d) in self.pos_deltas.iter().enumerate() {
                self.pos.write_vint(u32::try_from(*d).unwrap_or(u32::MAX));
                if self.write_offsets {
                    let delta = self.offset_starts[i];
                    let length = self.offset_lengths[i];
                    if length == last_offset_length {
                        self.pos.write_vint((delta << 1) as u32);
                    } else {
                        self.pos.write_vint((delta << 1 | 1) as u32);
                        self.pos
                            .write_vint(u32::try_from(length).unwrap_or(u32::MAX));
                        last_offset_length = length;
                    }
                }
            }
            self.pos_deltas.clear();
            self.offset_starts.clear();
            self.offset_lengths.clear();
        }
        self.deltas.clear();
        self.doc_count = 0;
        TermMeta {
            doc_start_fp: self.doc_start_fp,
            singleton_doc_id: singleton,
            doc_freq,
            total_term_freq,
            // the meta encodes pos/pay pointers only for fields carrying them
            // (decodeTerm reads them conditionally on the field's index options)
            pos_start_fp: if self.write_positions {
                self.pos_start_fp
            } else {
                0
            },
            last_pos_block_offset: if self.write_positions {
                last_pos_block_offset
            } else {
                -1
            },
            pay_start_fp: if self.write_offsets {
                self.pay_start_fp
            } else {
                0
            },
            last_pay_block_offset: if self.write_offsets {
                last_pay_block_offset
            } else {
                -1
            },
        }
    }

    /// `.psm` meta + `.doc` footer; returns the absolute `.doc` end pointer.
    pub(crate) fn close(mut self, dir: &Path, name: &str) -> Result<u64> {
        // Lucene footers .doc first and stamps the POST-footer length into .psm
        footer(&mut self.doc);
        let doc_end = u64::try_from(self.doc.buf().len()).unwrap_or(u64::MAX);
        if self.write_positions {
            footer(&mut self.pos);
        }
        if self.write_offsets {
            footer(&mut self.pay);
        }
        let pos_end = u64::try_from(self.pos.buf().len()).unwrap_or(u64::MAX);
        let pay_end = u64::try_from(self.pay.buf().len()).unwrap_or(u64::MAX);
        self.psm.write_int(self.max_impacts_l0);
        self.psm.write_int(self.max_impact_bytes_l0);
        self.psm.write_int(self.max_impacts_l1);
        self.psm.write_int(self.max_impact_bytes_l1);
        self.psm.write_long(doc_end);
        if self.write_positions {
            self.psm.write_long(pos_end);
            if self.write_offsets {
                self.psm.write_long(pay_end);
            }
        }
        footer(&mut self.psm);
        write_synced_lucene(&dir.join(format!("{name}.psm")), self.psm.buf())?;
        write_synced_lucene(&dir.join(format!("{name}.doc")), self.doc.buf())?;
        if self.write_positions {
            write_synced_lucene(&dir.join(format!("{name}.pos")), self.pos.buf())?;
            if self.write_offsets {
                write_synced_lucene(&dir.join(format!("{name}.pay")), self.pay.buf())?;
            }
        }
        Ok(doc_end)
    }
}

#[cfg(test)]
mod postings_tests {
    #![allow(
        clippy::unwrap_used,
        clippy::arithmetic_side_effects,
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        clippy::indexing_slicing
    )]
    use super::*;

    fn read_vint_at(data: &[u8], pos: &mut usize) -> u32 {
        let mut v = 0u32;
        let mut shift = 0;
        loop {
            let b = data[*pos];
            *pos += 1;
            v |= u32::from(b & 0x7F) << shift;
            if b & 0x80 == 0 {
                return v;
            }
            shift += 7;
        }
    }

    fn read_vlong_at(data: &[u8], pos: &mut usize) -> u64 {
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let b = data[*pos];
            *pos += 1;
            v |= u64::from(b & 0x7F) << shift;
            if b & 0x80 == 0 {
                return v;
            }
            shift += 7;
        }
    }

    fn read_vint15(data: &[u8], at: usize) -> u32 {
        // LE short: low byte first
        let lo = u32::from(data[at]);
        let hi = u32::from(data[at + 1]) & 0x7F;
        let mut v = lo | (hi << 8);
        if data[at + 1] & 0x80 != 0 {
            let mut ext = at + 2;
            let high = read_vlong_at(data, &mut ext);
            v = v.saturating_add(u32::try_from(high.saturating_mul(1 << 15)).unwrap_or(u32::MAX));
        }
        v
    }

    fn decode_block(data: &[u8], at: usize, bytes: u32, span: i64, doc: i64, docs: &mut Vec<u32>) {
        let tag = data[at];
        let input = at + 1;
        // `doc` arrived at the block's LAST doc; the block spans the `span` docs before it
        let first = doc + 1 - span;
        if tag == 0 {
            for d in first..first + i64::from(P_BLOCK as u32) {
                docs.push(u32::try_from(d).unwrap_or(u32::MAX));
            }
        } else if (tag as i8) < 0 {
            let num_longs = usize::try_from((-(tag as i8)) as u32).unwrap_or(0);
            let mut seen = 0u32;
            for w in 0..num_longs {
                let at = input + w * 8;
                let word = u64::from_be_bytes(data[at..at + 8].try_into().unwrap());
                for bit in 0..64 {
                    let d = first
                        + i64::from(u32::try_from(w.saturating_mul(64)).unwrap_or(u32::MAX))
                        + i64::from(bit);
                    if i64::from(seen) == span {
                        break;
                    }
                    if word & (1 << bit) != 0 {
                        docs.push(u32::try_from(d).unwrap_or(u32::MAX));
                        seen += 1;
                    }
                }
            }
        } else {
            // FOR at `tag` bits per value: values are block-RELATIVE deltas off `first - 1`
            let bpv = u32::from(tag);
            let collapsed = if bpv <= 8 {
                8
            } else if bpv <= 16 {
                16
            } else {
                32
            };
            let mut block = [0u32; P_BLOCK];
            let mut bitpos = 0usize;
            for v in &mut block {
                let mut value = 0u32;
                for b in 0..bpv {
                    let bit = bitpos + usize::try_from(b).unwrap_or(0);
                    value |= (u32::from(data[input + bit / 8]) >> (bit % 8) & 1) << b;
                }
                bitpos += usize::try_from(bpv).unwrap_or(0);
                *v = value;
            }
            let mut tmp = [0u32; P_BLOCK];
            if collapsed == 8 {
                for (i, v) in block.iter().enumerate() {
                    tmp[i % 8 * 32 + i / 8] = *v;
                }
            } else if collapsed == 16 {
                for (i, v) in block.iter().enumerate() {
                    tmp[i % 16 * 16 + i / 16] = *v;
                }
            } else {
                tmp = block;
            }
            let mut d = first - 1;
            for v in tmp {
                d += i64::from(v);
                docs.push(u32::try_from(d).unwrap_or(u32::MAX));
            }
        }
        let _ = bytes;
    }

    fn test_decode_docs(data: &[u8], from: u64, doc_freq: u32, singleton: Option<i32>) -> Vec<u32> {
        if let Some(s) = singleton {
            return vec![u32::try_from(s).unwrap_or(0)];
        }
        let mut pos = usize::try_from(from).unwrap_or(0);
        let mut doc = -1i64;
        let mut seen = 0u32;
        let mut docs_out: Vec<u32> = Vec::new();
        while seen < doc_freq {
            let full_blocks_left = (doc_freq - seen) / P_BLOCK as u32;
            let level1_boundary =
                seen.is_multiple_of(32 * P_BLOCK as u32) && full_blocks_left >= 32;
            if level1_boundary {
                // the writer's first level-1 entry sits AT docStartFP; later ones
                // appear inline after every 32 blocks. The entry covers the next
                // min(32, remaining full blocks) blocks inside its content.
                read_vint_at(data, &mut pos); // doc delta to the entry's last block
                let len = usize::try_from(read_vlong_at(data, &mut pos)).unwrap_or(0);
                let content = pos..pos + len;
                let blocks = u32::min(32, full_blocks_left);
                let mut cpos = content.start;
                for _ in 0..blocks {
                    let mut docs = Vec::new();
                    let header_len = usize::try_from(read_vlong_at(data, &mut cpos)).unwrap_or(0);
                    let doc_delta = read_vint15(data, cpos);
                    let block_bytes = read_vint15(data, cpos + header_len / 2);
                    cpos += header_len;
                    doc += i64::from(doc_delta);
                    decode_block(
                        data,
                        cpos,
                        block_bytes,
                        i64::from(doc_delta),
                        doc,
                        &mut docs,
                    );
                    cpos += usize::try_from(block_bytes).unwrap_or(0);
                    docs_out.append(&mut docs);
                    seen += P_BLOCK as u32;
                }
                pos = content.end;
                continue;
            }
            let remaining = u32::min(doc_freq - seen, P_BLOCK as u32);
            if remaining == P_BLOCK as u32 {
                let mut docs = Vec::new();
                let header_len = usize::try_from(read_vlong_at(data, &mut pos)).unwrap_or(0);
                let doc_delta = read_vint15(data, pos);
                let block_bytes = read_vint15(data, pos + header_len / 2);
                pos += header_len;
                doc += i64::from(doc_delta);
                decode_block(data, pos, block_bytes, i64::from(doc_delta), doc, &mut docs);
                pos += usize::try_from(block_bytes).unwrap_or(0);
                docs_out.append(&mut docs);
                seen += P_BLOCK as u32;
            } else {
                // tail: full groups of 4 (control byte + 4 LE values), then plain
                // vints for the remainder — exactly `GroupVIntUtil.writeGroupVInts`
                let remaining = u32::min(doc_freq - seen, P_BLOCK as u32);
                let mut values = Vec::new();
                let count = usize::try_from(remaining).unwrap_or(0);
                while values.len() < count {
                    if count - values.len() >= 4 {
                        let control = data[pos];
                        pos += 1;
                        for slot in 0..4 {
                            let n = usize::from((control >> (slot * 2)) & 3) + 1;
                            let mut v = 0u32;
                            for (k, b) in data[pos..pos + n].iter().enumerate() {
                                v |= u32::from(*b) << (k * 8);
                            }
                            pos += n;
                            values.push(i32::try_from(v).unwrap_or(0));
                        }
                    } else {
                        values.push(i32::try_from(read_vlong_at(data, &mut pos)).unwrap_or(0));
                    }
                }
                for v in values {
                    doc += i64::from(v);
                    docs_out.push(u32::try_from(doc).unwrap_or(u32::MAX));
                }
                seen += remaining;
            }
        }
        docs_out
    }

    #[test]
    fn singleton_and_tail_terms() {
        let dir = tempfile::tempdir().unwrap();
        let id = [3u8; 16];
        let mut w = LucenePostingsWriter::new(&id, "");
        w.start_term();
        w.write_doc(5, 1, 1);
        let meta1 = w.finish_term(1, 1);
        // delta 5-(-1)=6 pulses singletonDocID = 6-1 = 5 (the doc id itself)
        assert_eq!(meta1.singleton_doc_id, Some(5));

        w.start_term();
        for d in [2u32, 7, 9] {
            w.write_doc(d, 1, 1);
        }
        let meta2 = w.finish_term(3, 3);
        assert_eq!(meta2.singleton_doc_id, None);
        assert_eq!(meta2.doc_start_fp, meta1.doc_start_fp);
        let doc_end = w.close(dir.path(), "_0").unwrap();

        let data = std::fs::read(dir.path().join("_0.doc")).unwrap();
        // .psm stamps the POST-footer length (Lucene footers .doc before writing the
        // pointer), so doc_end == the whole file length
        assert_eq!(u64::try_from(data.len()).unwrap(), doc_end);
        let docs = test_decode_docs(&data, meta2.doc_start_fp, 3, None);
        assert_eq!(docs, vec![2, 7, 9]);
        let singles = test_decode_docs(&data, meta1.doc_start_fp, 1, meta1.singleton_doc_id);
        assert_eq!(singles, vec![5]);

        if std::env::var_os("DUMP").is_some() {
            println!(
                "doc len={} head={:02X?} meta1={} meta2={}",
                data.len(),
                &data[..60.min(data.len())],
                meta1.doc_start_fp,
                meta2.doc_start_fp
            );
        }
        let psm = std::fs::read(dir.path().join("_0.psm")).unwrap();
        assert_eq!(read_header_codec(&psm).unwrap(), (META_CODEC.into(), 0));
        let n = psm.len();
        assert_eq!(&psm[n - 16..n - 12], &(!LUCENE_MAGIC).to_be_bytes());
        // .psm layout: 4 impact ints + docEnd long (LE writeLong), then the footer
        assert_eq!(
            i64::from_le_bytes(psm[n - 24..n - 16].try_into().unwrap()),
            i64::try_from(doc_end).unwrap()
        );
    }

    #[test]
    fn dense_blocks_600_docs() {
        let dir = tempfile::tempdir().unwrap();
        let id = [4u8; 16];
        let mut w = LucenePostingsWriter::new(&id, "");
        w.start_term();
        for d in 0..600u32 {
            w.write_doc(d, 1, 1);
        }
        let meta = w.finish_term(600, 600);
        w.close(dir.path(), "_0").unwrap();
        let data = std::fs::read(dir.path().join("_0.doc")).unwrap();
        let docs = test_decode_docs(&data, meta.doc_start_fp, 600, None);
        let want: Vec<u32> = (0..600).collect();
        assert_eq!(docs, want);
    }

    #[test]
    fn level1_skip_fires_at_8192() {
        let dir = tempfile::tempdir().unwrap();
        let id = [5u8; 16];
        let mut w = LucenePostingsWriter::new(&id, "");
        w.start_term();
        for d in 0..9000u32 {
            w.write_doc(d, 1, 1);
        }
        let meta = w.finish_term(9000, 9000);
        w.close(dir.path(), "_0").unwrap();
        let data = std::fs::read(dir.path().join("_0.doc")).unwrap();
        if std::env::var_os("DUMP").is_some() {
            println!(
                "len={} start={} head44_54={:02X?}",
                data.len(),
                meta.doc_start_fp,
                &data[44..54]
            );
            for (at, b) in data.iter().enumerate().skip(240).take(50) {
                print!("{at}:{b:02X} ");
                if (at + 1) % 10 == 0 {
                    println!();
                }
            }
            println!();
        }
        let docs = test_decode_docs(&data, meta.doc_start_fp, 9000, None);
        let want: Vec<u32> = (0..9000).collect();
        assert_eq!(docs, want);
    }

    #[test]
    fn sparse_block_uses_bitset() {
        let dir = tempfile::tempdir().unwrap();
        let id = [6u8; 16];
        let mut w = LucenePostingsWriter::new(&id, "");
        w.start_term();
        // 256-doc span with 10 sparse hits -> bit set encoding, not FOR
        let hits = [0u32, 5, 30, 61, 62, 63, 64, 130, 200, 255];
        for d in hits {
            w.write_doc(d, 1, 1);
        }
        let meta = w.finish_term(10, 10);
        w.close(dir.path(), "_0").unwrap();
        let data = std::fs::read(dir.path().join("_0.doc")).unwrap();
        let docs = test_decode_docs(&data, meta.doc_start_fp, 10, None);
        assert_eq!(docs, hits.to_vec());
    }
}

// ===== docs-only Lucene103 BlockTree terms dict (.tim/.tmd/.tip) =====

pub(crate) const TERMS_DICT_CODEC: &str = "BlockTreeTermsDict";
pub(crate) const TERMS_INDEX_CODEC: &str = "BlockTreeTermsIndex";
pub(crate) const TERMS_META_CODEC: &str = "BlockTreeTermsMeta";
pub(crate) const TERMS_VERSION: u32 = 0; // Lucene103BlockTreeTermsReader.VERSION_CURRENT
const MIN_ITEMS_IN_BLOCK: usize = 25;
const MAX_ITEMS_IN_BLOCK: usize = 48;

const fn zigzag_encode(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn write_bytes_ref(out: &mut LuceneOut, bytes: &[u8]) {
    out.write_vint(u32::try_from(bytes.len()).unwrap_or(u32::MAX));
    out.write_bytes(bytes);
}

/// `writeLongNBytes`: n bytes LSB-first (differs from writeVLong — may write more).
fn write_long_n_bytes(out: &mut LuceneOut, v: u64, n: usize) {
    out.write_long_n(v, n);
}

const fn bytes_required_vlong(v: u64) -> usize {
    8 - ((v | 1).leading_zeros() / 8) as usize
}

// ----- the trie (TrieBuilder port) -----

#[derive(Clone, Debug, Default)]
struct TrieOutput {
    fp: u64,
    has_terms: bool,
    floor_data: Vec<u8>,
}

fn push_vint(out: &mut Vec<u8>, v: u32) {
    let mut value = v;
    while value & !0x7F != 0 {
        out.push(((value & 0x7F) | 0x80) as u8);
        value >>= 7;
    }
    out.push(value as u8);
}

fn push_vlong(out: &mut Vec<u8>, v: u64) {
    let mut value = v;
    while value & !0x7F != 0 {
        out.push(((value & 0x7F) | 0x80) as u8);
        value >>= 7;
    }
    out.push(value as u8);
}

/// A prefix-coded trie under construction: sorted (prefix -> Output) entries, the
/// smallest key stored whole, later entries prefix-coded against their predecessor
/// (Lucene's `TrieBuilder` entry format).
#[derive(Clone, Debug)]
struct TrieBuilder {
    empty_output: Option<TrieOutput>,
    min_key: Vec<u8>,
    min_output: Option<TrieOutput>,
    buffer: Vec<u8>,
    last_key: Vec<u8>,
    max_key_depth: usize,
}

impl TrieBuilder {
    fn new(key: &[u8], output: TrieOutput) -> Self {
        let mut b = Self {
            empty_output: None,
            min_key: Vec::new(),
            min_output: None,
            buffer: Vec::new(),
            last_key: Vec::new(),
            max_key_depth: key.len(),
        };
        if key.is_empty() {
            b.empty_output = Some(output);
        } else {
            b.min_key = key.to_vec();
            b.min_output = Some(output);
            b.last_key = key.to_vec();
        }
        b
    }

    /// `append`: merge `other` (keys strictly greater than this trie's last key).
    fn append(&mut self, other: Self) {
        debug_assert!(self.last_key.as_slice() < other.min_key.as_slice());
        if other.empty_output.is_some() && self.empty_output.is_none() {
            self.empty_output = other.empty_output;
        }
        if let Some(min_output) = other.min_output {
            let mismatch = self
                .last_key
                .iter()
                .zip(other.min_key.iter())
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| self.last_key.len().min(other.min_key.len()));
            let suffix_len = other.min_key.len() - mismatch;
            push_vint(
                &mut self.buffer,
                u32::try_from(mismatch).unwrap_or(u32::MAX),
            );
            push_vint(
                &mut self.buffer,
                u32::try_from(suffix_len).unwrap_or(u32::MAX),
            );
            self.buffer
                .extend_from_slice(&other.min_key[mismatch..mismatch + suffix_len]);
            push_vlong(&mut self.buffer, min_output.fp);
            self.buffer.push(u8::from(min_output.has_terms));
            push_vint(&mut self.buffer, min_output.floor_data.len() as u32);
            self.buffer.extend_from_slice(&min_output.floor_data);
            if !other.buffer.is_empty() {
                let tail = other.buffer.clone();
                self.buffer.extend_from_slice(&tail);
            }
        }
        self.last_key = other.last_key;
        self.max_key_depth = self.max_key_depth.max(other.max_key_depth);
    }

    fn save(&mut self, meta: &mut Vec<u8>, index: &mut LuceneOut) {
        push_vlong(meta, u64::try_from(index.buf.len()).unwrap_or(u64::MAX));
        let root_fp = self.save_nodes(index);
        push_vlong(meta, root_fp);
        index.write_bytes(&0u64.to_be_bytes()); // over-read guard
        push_vlong(meta, u64::try_from(index.buf.len()).unwrap_or(u64::MAX));
    }

    fn save_nodes(&mut self, index: &mut LuceneOut) -> u64 {
        let start_fp = index.buf.len();
        let mut frontier: Vec<FrontierNode> = (0..=self.max_key_depth)
            .map(|_| FrontierNode::default())
            .collect();
        frontier[0].output.clone_from(&self.empty_output);

        let entries = self.drain_entries();
        let mut key: Vec<u8> = Vec::new();
        let mut prev_key_len = 0usize;
        for (prefix_len, suffix, output) in entries {
            freeze_from(
                &key,
                prev_key_len,
                prefix_len,
                &mut frontier,
                start_fp,
                index,
            );
            key.truncate(prefix_len);
            key.extend_from_slice(&suffix);
            prev_key_len = key.len();
            frontier[key.len()].output = Some(output);
        }
        freeze_from(&key, prev_key_len, 0, &mut frontier, start_fp, index);
        freeze_node(frontier[0].output.clone(), &frontier[0], start_fp, index)
    }

    /// Sorted (prefixLen, suffix, output) entries: minKey first, then the buffer.
    fn drain_entries(&mut self) -> Vec<(usize, Vec<u8>, TrieOutput)> {
        let mut out = Vec::new();
        if let Some(min_output) = self.min_output.take() {
            out.push((0usize, self.min_key.clone(), min_output));
        }
        let buffer = std::mem::take(&mut self.buffer);
        let mut input = In::new(&buffer, 0);
        let mut key: Vec<u8> = Vec::new();
        while input.pos < buffer.len() {
            let prefix_len = usize::try_from(input.read_vint()).unwrap_or(0);
            let suffix_len = usize::try_from(input.read_vint()).unwrap_or(0);
            let mut entry_key = key[..prefix_len.min(key.len())].to_vec();
            let suffix = data_slice(&buffer, input.pos, suffix_len).to_vec();
            input.pos += suffix_len;
            entry_key.extend_from_slice(&suffix);
            let fp = input.read_vlong();
            let has_terms = input.read_byte() == 1;
            let floor_len = usize::try_from(input.read_vint()).unwrap_or(0);
            let floor_data = data_slice(&buffer, input.pos, floor_len).to_vec();
            input.pos += floor_len;
            key = entry_key;
            out.push((
                prefix_len,
                suffix,
                TrieOutput {
                    fp,
                    has_terms,
                    floor_data,
                },
            ));
        }
        out
    }
}

fn data_slice(data: &[u8], at: usize, len: usize) -> &[u8] {
    data.get(at..at.saturating_add(len)).unwrap_or(&[])
}

#[derive(Default, Debug)]
struct FrontierNode {
    output: Option<TrieOutput>,
    children_num: usize,
    child_labels: Vec<u32>,
    child_fps: Vec<u64>,
}

impl FrontierNode {
    fn reset(&mut self) {
        self.output = None;
        self.children_num = 0;
    }

    fn add_child(&mut self, label: u8, fp: u64) {
        self.child_labels.push(u32::from(label));
        self.child_fps.push(fp);
        self.children_num += 1;
    }
}

fn freeze_from(
    key: &[u8],
    key_len: usize,
    to_depth: usize,
    frontier: &mut [FrontierNode],
    start_fp: usize,
    index: &mut LuceneOut,
) {
    for d in (to_depth + 1..=key_len).rev() {
        let (node_output, children) = take_frontier(&mut frontier[d]);
        let fp = freeze_node(node_output, &children, start_fp, index);
        let label = *key.get(d - 1).unwrap_or(&0);
        frontier[d - 1].add_child(label, fp);
    }
}

fn take_frontier(node: &mut FrontierNode) -> (Option<TrieOutput>, FrontierNode) {
    let output = node.output.take();
    let children = FrontierNode {
        output: None,
        children_num: node.children_num,
        child_labels: std::mem::take(&mut node.child_labels),
        child_fps: std::mem::take(&mut node.child_fps),
    };
    node.reset();
    (output, children)
}

const SIGN_NO_CHILDREN: u8 = 0x00;
const SIGN_SINGLE_WITH_OUTPUT: u8 = 0x01;
const SIGN_SINGLE_WITHOUT_OUTPUT: u8 = 0x02;
const SIGN_MULTI: u8 = 0x03;
const LEAF_HAS_TERMS: u8 = 1 << 5;
const LEAF_HAS_FLOOR: u8 = 1 << 6;
const NON_LEAF_HAS_TERMS: u64 = 1 << 1;
const NON_LEAF_HAS_FLOOR: u64 = 1;

fn freeze_node(
    output: Option<TrieOutput>,
    node: &FrontierNode,
    start_fp: usize,
    index: &mut LuceneOut,
) -> u64 {
    let bottom_fp = u64::try_from(index.buf.len().saturating_sub(start_fp)).unwrap_or(u64::MAX);
    let children_num = node.children_num;
    if children_num == 0 {
        let out = output.unwrap_or_default();
        let fp_bytes = bytes_required_vlong(out.fp);
        let header = SIGN_NO_CHILDREN
            | (((fp_bytes - 1) as u8) << 2)
            | if out.has_terms { LEAF_HAS_TERMS } else { 0 }
            | if out.floor_data.is_empty() {
                0
            } else {
                LEAF_HAS_FLOOR
            };
        index.write_byte(header);
        write_long_n_bytes(index, out.fp, fp_bytes);
        if !out.floor_data.is_empty() {
            index.write_bytes(&out.floor_data);
        }
        return bottom_fp;
    }

    if children_num == 1 {
        let child_delta = bottom_fp - node.child_fps[0];
        let child_fp_bytes = bytes_required_vlong(child_delta);
        let encoded = output.as_ref().map(|out| {
            let enc_bytes = bytes_required_vlong(encode_fp(out));
            (encode_fp(out), enc_bytes)
        });
        let sign = if output.is_some() {
            SIGN_SINGLE_WITH_OUTPUT
        } else {
            SIGN_SINGLE_WITHOUT_OUTPUT
        };
        let enc_bytes = encoded.as_ref().map_or(1, |(_, b)| *b);
        index.write_byte(
            sign | (((child_fp_bytes - 1) as u8) << 2) | (((enc_bytes - 1) as u8) << 5),
        );
        index.write_byte(node.child_labels[0] as u8);
        write_long_n_bytes(index, child_delta, child_fp_bytes);
        if let Some((enc, enc_bytes)) = encoded {
            write_long_n_bytes(index, enc, enc_bytes);
            if let Some(out) = &output
                && !out.floor_data.is_empty()
            {
                index.write_bytes(&out.floor_data);
            }
        }
        return bottom_fp;
    }

    // multi-children
    let bottom_fp = u64::try_from(index.buf.len().saturating_sub(start_fp)).unwrap_or(u64::MAX);
    let min_label = node.child_labels[0];
    let max_label = node.child_labels[children_num - 1];
    let (strategy_code, strategy_bytes) = choose_strategy(min_label, max_label, children_num);
    let children_fp_bytes = bytes_required_vlong(bottom_fp.saturating_sub(node.child_fps[0]));
    let encoded_output_fp_bytes = output
        .as_ref()
        .map_or(1, |out| bytes_required_vlong(encode_fp(out) << 2).max(1));
    let header = u64::from(SIGN_MULTI)
        | ((children_fp_bytes as u64 - 1) << 2)
        | (u64::from(output.is_some()) << 5)
        | ((encoded_output_fp_bytes as u64 - 1) << 6)
        | (u64::from(strategy_code) << 9)
        | ((strategy_bytes as u64 - 1) << 11)
        | (u64::from(min_label) << 16);
    write_long_n_bytes(index, header, 3);

    if let Some(out) = &output {
        write_long_n_bytes(index, encode_fp(out), encoded_output_fp_bytes);
        if !out.floor_data.is_empty() {
            index.write_byte((children_num - 1) as u8);
        }
    }

    save_strategy_bytes(
        &node.child_labels,
        strategy_code,
        min_label,
        strategy_bytes,
        index,
    );

    for child_fp in &node.child_fps {
        write_long_n_bytes(
            index,
            bottom_fp.saturating_sub(*child_fp),
            children_fp_bytes,
        );
    }

    if let Some(out) = &output
        && !out.floor_data.is_empty()
    {
        index.write_bytes(&out.floor_data);
    }

    bottom_fp
}

const fn encode_fp(out: &TrieOutput) -> u64 {
    let floor = if out.floor_data.is_empty() {
        0
    } else {
        NON_LEAF_HAS_FLOOR
    };
    floor | if out.has_terms { NON_LEAF_HAS_TERMS } else { 0 } | (out.fp << 2)
}

/// `ChildSaveStrategy`: codes 0 = reverse array (absent labels), 1 = array, 2 = bit
/// set; `choose` = fewest bytes wins, ties to the higher priority (bit set first).
fn choose_strategy(min_label: u32, max_label: u32, count: usize) -> (u32, usize) {
    let bits = (max_label - min_label + 1).div_ceil(8) as usize;
    let array = count - 1;
    let reverse = usize::try_from(max_label - min_label + 1)
        .unwrap_or(0)
        .saturating_sub(count)
        + 1;
    if bits <= array && bits <= reverse {
        (2, bits)
    } else if array <= reverse {
        (1, array)
    } else {
        (0, reverse)
    }
}

fn save_strategy_bytes(
    labels: &[u32],
    code: u32,
    min_label: u32,
    strategy_bytes: usize,
    index: &mut LuceneOut,
) {
    match code {
        2 => {
            // presence bit set of labels offset by minLabel, LSB-first per byte
            let mut presence = vec![0u8; strategy_bytes];
            for (i, label) in labels.iter().enumerate() {
                if i == 0 {
                    presence[0] |= 1;
                    continue;
                }
                let bit = usize::try_from(label - min_label).unwrap_or(0);
                presence[bit / 8] |= 1 << (bit % 8);
            }
            index.write_bytes(&presence);
        }
        1 => {
            for label in labels.iter().skip(1) {
                index.write_byte(*label as u8);
            }
        }
        _ => {
            index.write_byte(*labels.last().unwrap_or(&0) as u8);
            let mut last = labels.first().copied().unwrap_or(0);
            for label in labels.iter().skip(1) {
                last += 1;
                while last < *label {
                    index.write_byte(last as u8);
                    last += 1;
                }
            }
        }
    }
    let _ = min_label;
}

// ----- pending entries + terms writer -----

struct PendingTerm {
    bytes: Vec<u8>,
    meta: TermMeta,
}

struct PendingBlock {
    prefix: Vec<u8>,
    fp: u64,
    has_terms: bool,
    is_floor: bool,
    floor_lead: i32,
    trie: Option<TrieBuilder>,
}

/// Block-wide flags threaded through a floor group's `write_block` calls.
#[derive(Default)]
struct BlockFlags {
    has_terms: bool,
    has_sub_blocks: bool,
}

enum PendingEntry {
    Term(PendingTerm),
    Block(PendingBlock),
}

/// Writes one docs-only field's terms dict into `.tim` (blocks), `.tip` (trie) and
/// returns the field's `.tmd` meta record.
pub(crate) struct LuceneFieldTermsWriter {
    terms_out: LuceneOut,
    index_out: LuceneOut,
    meta: Vec<u8>,
    field_number: u32,
    pending: Vec<PendingEntry>,
    last_term: Vec<u8>,
    prefix_starts: Vec<usize>,
    num_terms: u64,
    sum_doc_freq: u64,
    sum_total_term_freq: u64,
    /// Whether the field carries freqs (stats blob gains the ttf-delta vlong).
    has_freqs: bool,
    docs_seen: u32,
    first_term: Option<Vec<u8>>,
    last_term_written: Option<Vec<u8>>,
}

impl LuceneFieldTermsWriter {
    /// The `.tim` bytes written so far (block data for the fields written).
    pub(crate) fn tim_buf(&self) -> &[u8] {
        self.terms_out.buf()
    }

    /// Footers `.tim` (call once after all fields are written).
    pub(crate) fn finish_tim(&mut self) {
        footer(&mut self.terms_out);
    }

    pub(crate) fn new(field_number: u32, id: &[u8; 16], suffix: &str, has_freqs: bool) -> Self {
        let mut terms_out = LuceneOut::new();
        index_header(&mut terms_out, TERMS_DICT_CODEC, TERMS_VERSION, id, suffix);
        Self {
            terms_out,
            index_out: LuceneOut::new(),
            meta: Vec::new(),
            field_number,
            has_freqs,
            pending: Vec::new(),
            last_term: Vec::new(),
            prefix_starts: Vec::new(),
            num_terms: 0,
            sum_doc_freq: 0,
            sum_total_term_freq: 0,
            docs_seen: 0,
            first_term: None,
            last_term_written: None,
        }
    }

    /// Terms in dictionary order, each with its postings term state.
    pub(crate) fn write_field(
        &mut self,
        terms: &[(Vec<u8>, TermMeta)],
        docs_seen: u32,
        index_out: &mut LuceneOut,
    ) -> Vec<u8> {
        for (bytes, term_meta) in terms {
            self.push_term(bytes);
            self.pending.push(PendingEntry::Term(PendingTerm {
                bytes: bytes.clone(),
                meta: term_meta.clone(),
            }));
            self.num_terms += 1;
            self.sum_doc_freq += u64::from(term_meta.doc_freq);
            self.sum_total_term_freq += term_meta.total_term_freq;
            self.docs_seen = self.docs_seen.max(docs_seen);
            if self.first_term.is_none() {
                self.first_term = Some(bytes.clone());
            }
            self.last_term_written = Some(bytes.clone());
        }
        // two empty pushes force every remaining block, then the root block
        self.push_term(&[]);
        self.push_term(&[]);
        self.write_blocks(0, self.pending.len());

        let mut meta = std::mem::take(&mut self.meta);
        push_vint(&mut meta, self.field_number);
        push_vlong(&mut meta, self.num_terms);
        if self.has_freqs {
            push_vlong(&mut meta, self.sum_total_term_freq);
        }
        push_vlong(&mut meta, self.sum_doc_freq);
        push_vint(&mut meta, self.docs_seen);
        let min_term = self.first_term.clone().unwrap_or_default();
        let max_term = self.last_term_written.clone().unwrap_or_default();
        push_vint(&mut meta, min_term.len() as u32);
        meta.extend_from_slice(&min_term);
        push_vint(&mut meta, max_term.len() as u32);
        meta.extend_from_slice(&max_term);
        if let Some(PendingEntry::Block(root)) = self.pending.pop()
            && let Some(mut trie) = root.trie
        {
            trie.save(&mut meta, index_out);
        }
        self.meta = meta;
        std::mem::take(&mut self.meta)
    }

    /// `TermsWriter.pushTerm`: close suffixes abandoned by the new term when they
    /// accumulated at least `MIN_ITEMS_IN_BLOCK` entries.
    fn push_term(&mut self, text: &[u8]) {
        let prefix_len = self
            .last_term
            .iter()
            .zip(text.iter())
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| self.last_term.len().min(text.len()));
        for i in (prefix_len..self.last_term.len()).rev() {
            let prefix_top = self
                .pending
                .len()
                .saturating_sub(*self.prefix_starts.get(i).unwrap_or(&0));
            if prefix_top >= MIN_ITEMS_IN_BLOCK {
                self.write_blocks(i + 1, prefix_top);
                if let Some(slot) = self.prefix_starts.get_mut(i) {
                    *slot -= prefix_top - 1;
                }
            }
        }
        if self.prefix_starts.len() < text.len() {
            self.prefix_starts.resize(text.len(), 0);
        }
        for (i, b) in text.iter().enumerate() {
            let _ = b;
            self.prefix_starts[i] = self.pending.len();
        }
        self.last_term = text.to_vec();
    }

    /// `TermsWriter.writeBlocks`: greedy floor segmentation by suffix lead label.
    fn write_blocks(&mut self, prefix_len: usize, count: usize) {
        let start = self.pending.len() - count;
        let end = self.pending.len();
        let mut new_blocks: Vec<PendingBlock> = Vec::new();
        let mut last_suffix_lead: i32 = -1;
        let mut flags = BlockFlags::default();
        let mut next_block_start = start;
        let mut next_floor_lead: i32 = -1;

        for i in start..end {
            let suffix_lead: i32 = match &self.pending[i] {
                PendingEntry::Term(t) => {
                    if t.bytes.len() == prefix_len {
                        -1
                    } else {
                        i32::from(t.bytes[prefix_len])
                    }
                }
                PendingEntry::Block(b) => i32::from(
                    *b.prefix
                        .get(prefix_len)
                        .unwrap_or_else(|| b.prefix.last().unwrap_or(&0)),
                ),
            };
            if suffix_lead != last_suffix_lead {
                let items = i - next_block_start;
                if items >= MIN_ITEMS_IN_BLOCK && end - next_block_start > MAX_ITEMS_IN_BLOCK {
                    let is_floor = items < count;
                    new_blocks.push(self.write_block(
                        prefix_len,
                        is_floor,
                        next_floor_lead,
                        next_block_start,
                        i,
                        &mut flags,
                    ));
                    flags = BlockFlags::default();
                    next_floor_lead = suffix_lead;
                    next_block_start = i;
                }
                last_suffix_lead = suffix_lead;
            }
            match self.pending[i] {
                PendingEntry::Term(_) => flags.has_terms = true,
                PendingEntry::Block(_) => flags.has_sub_blocks = true,
            }
        }

        if next_block_start < end {
            let items = end - next_block_start;
            let is_floor = items < count;
            new_blocks.push(self.write_block(
                prefix_len,
                is_floor,
                next_floor_lead,
                next_block_start,
                end,
                &mut flags,
            ));
        }

        let mut blocks = std::mem::take(&mut new_blocks);
        let first_fp = blocks[0].fp;
        let first_is_empty_key = blocks[0].prefix.is_empty();
        if blocks.len() > 1 {
            Self::attach_floor_data(&mut blocks, first_fp, first_is_empty_key);
        }
        let merged = Self::merge_sub_tries(&mut blocks);
        if let Some(first) = blocks.first_mut() {
            first.trie = merged;
        }

        let entries: Vec<PendingEntry> = blocks.into_iter().map(PendingEntry::Block).collect();
        self.pending.splice(self.pending.len() - count.., entries);
    }

    /// `PendingBlock.compileIndex`: the first block's trie entry carries the floor
    /// data describing its sibling floor blocks.
    fn attach_floor_data(blocks: &mut [PendingBlock], first_fp: u64, first_is_empty_key: bool) {
        let mut floor_data = Vec::new();
        push_vint(
            &mut floor_data,
            u32::try_from(blocks.len() - 1).unwrap_or(u32::MAX),
        );
        for sub in blocks.iter().skip(1) {
            floor_data.push(sub.floor_lead as u8);
            let delta = sub.fp.saturating_sub(first_fp);
            push_vlong(&mut floor_data, (delta << 1) | u64::from(sub.has_terms));
        }
        let Some(trie) = &mut blocks[0].trie else {
            return;
        };
        if first_is_empty_key || trie.empty_output.is_some() {
            if let Some(o) = trie.empty_output.as_mut() {
                o.floor_data = floor_data;
            }
        } else if let Some(o) = trie.min_output.as_mut() {
            o.floor_data = floor_data;
        }
    }

    /// Appends every sub-block's trie into the first block's trie (the field trie).
    fn merge_sub_tries(blocks: &mut [PendingBlock]) -> Option<TrieBuilder> {
        let mut merged: Option<TrieBuilder> = None;
        for b in blocks.iter_mut() {
            if let Some(trie) = b.trie.take() {
                merged = Some(match merged {
                    None => trie,
                    Some(ref mut m) => {
                        m.append(trie);
                        m.clone()
                    }
                });
            }
        }
        merged
    }

    /// `TermsWriter.writeBlock`: serializes one block of entries into `.tim`.
    #[allow(clippy::too_many_arguments)]
    /// Emits the four block sections: suffix blob (always `NO_COMPRESSION` — a valid
    /// encoder choice), run-length-able suffix lengths, stats, per-term meta.
    fn emit_block_sections(
        out: &mut LuceneOut,
        is_leaf_block: bool,
        suffix_bytes: &LuceneOut,
        suffix_lengths: &LuceneOut,
        stats: &LuceneOut,
        meta: &LuceneOut,
    ) {
        out.write_vlong(
            (u64::try_from(suffix_bytes.buf.len()).unwrap_or(u64::MAX) << 3)
                | u64::from(is_leaf_block) << 2,
        );
        out.append_from(suffix_bytes);

        // suffix lengths: run-length when all equal
        if !suffix_lengths.buf.is_empty()
            && suffix_lengths.buf()[1..]
                .iter()
                .all(|b| *b == suffix_lengths.buf()[0])
        {
            out.write_vint(((suffix_lengths.buf.len() as u32) << 1) | 1);
            out.write_byte(suffix_lengths.buf()[0]);
        } else {
            // bit 0 of the marker carries the allEqual flag (Lucene103BlockTreeTermsWriter)
            out.write_vint((u32::try_from(suffix_lengths.buf.len()).unwrap_or(u32::MAX)) << 1);
            out.append_from(suffix_lengths);
        }

        out.write_vint(u32::try_from(stats.buf.len()).unwrap_or(u32::MAX));
        out.append_from(stats);
        out.write_vint(u32::try_from(meta.buf.len()).unwrap_or(u32::MAX));
        out.append_from(meta);
    }
    fn write_block(
        &mut self,
        prefix_len: usize,
        is_floor: bool,
        floor_lead: i32,
        start: usize,
        end: usize,
        flags: &mut BlockFlags,
    ) -> PendingBlock {
        let start_fp = u64::try_from(self.terms_out.buf().len()).unwrap_or(u64::MAX);
        let has_floor_lead = is_floor && floor_lead != -1;
        let mut prefix = self.last_term[..prefix_len.min(self.last_term.len())].to_vec();
        if has_floor_lead {
            prefix.push(floor_lead as u8);
        }

        let num_entries = end - start;
        let is_last = end == self.pending.len();
        self.terms_out
            .write_vint((num_entries as u32) << 1 | u32::from(is_last));

        let mut suffix_lengths = LuceneOut::new();
        let mut suffix_bytes = LuceneOut::new();
        let mut stats = LuceneOut::new();
        let mut meta = LuceneOut::new();

        let mut sub_tries: Vec<TrieBuilder> = Vec::new();
        let mut singleton_count = 0u32;
        let mut last_state: Option<TermMeta> = None;
        // leaf blocks (terms only) store plain suffix lengths; non-leaf blocks borrow
        // bit 0 of each length to mark sub-block entries
        let is_leaf_block = !self.pending[start..end]
            .iter()
            .any(|e| matches!(e, PendingEntry::Block(_)));

        for i in start..end {
            match &self.pending[i] {
                PendingEntry::Term(t) => {
                    let suffix = t.bytes.len() - prefix_len;
                    let ttf = t.meta.total_term_freq;
                    if is_leaf_block {
                        suffix_lengths.write_vint(suffix as u32);
                    } else {
                        suffix_lengths.write_vint((suffix as u32) << 1);
                    }
                    suffix_bytes.write_bytes(&t.bytes[prefix_len..]);
                    // StatsWriter: df==1 singletons run-length encoded (docs-only
                    // fields, or freq fields whose only doc has freq 1)
                    if t.meta.doc_freq == 1 && (!self.has_freqs || ttf == 1) {
                        singleton_count += 1;
                    } else {
                        if singleton_count > 0 {
                            stats.write_vint(((singleton_count - 1) << 1) | 1);
                            singleton_count = 0;
                        }
                        stats.write_vint(t.meta.doc_freq << 1);
                        if self.has_freqs {
                            stats.write_vlong(ttf - u64::from(t.meta.doc_freq));
                        }
                    }
                    encode_term_docs_only(&mut meta, last_state.as_ref(), &t.meta);
                    last_state = Some(t.meta.clone());
                    flags.has_terms = true;
                }
                PendingEntry::Block(b) => {
                    let suffix = b.prefix.len() - prefix_len;
                    suffix_lengths.write_vint(((suffix as u32) << 1) | 1);
                    suffix_bytes.write_bytes(&b.prefix[prefix_len..]);
                    suffix_lengths.write_vlong(start_fp.saturating_sub(b.fp));
                    if let Some(trie) = &b.trie {
                        sub_tries.push(trie.clone());
                    }
                    flags.has_sub_blocks = true;
                }
            }
        }
        if singleton_count > 0 {
            stats.write_vint(((singleton_count - 1) << 1) | 1);
        }

        Self::emit_block_sections(
            &mut self.terms_out,
            is_leaf_block,
            &suffix_bytes,
            &suffix_lengths,
            &stats,
            &meta,
        );

        // build this block's trie entry (prefix -> Output(fp, hasTerms, floor))
        let mut trie = TrieBuilder::new(
            &prefix,
            TrieOutput {
                fp: start_fp,
                has_terms: flags.has_terms,
                floor_data: Vec::new(),
            },
        );
        for t in sub_tries {
            trie.append(t);
        }

        PendingBlock {
            prefix,
            fp: start_fp,
            has_terms: flags.has_terms,
            is_floor,
            floor_lead,
            trie: Some(trie),
        }
    }
}

#[cfg(test)]
mod terms_tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn meta(df: u32, fp: u64, singleton: Option<i32>) -> TermMeta {
        TermMeta {
            doc_start_fp: fp,
            singleton_doc_id: singleton,
            doc_freq: df,
            total_term_freq: u64::from(df),
            pos_start_fp: 0,
            last_pos_block_offset: -1,
            pay_start_fp: 0,
            last_pay_block_offset: -1,
        }
    }

    /// A docs-only field's terms written end-to-end produce .tim blocks whose
    /// entry count + suffix sections parse, and a .tip trie whose root node
    /// loads with a plausible fp chain.
    #[test]
    fn terms_writer_roundtrip_structure() {
        let dir = tempfile::tempdir().unwrap();
        let id = [8u8; 16];
        let mut terms_out = LuceneOut::new();
        let mut index_out = LuceneOut::new();
        let mut meta_out = LuceneOut::new();
        index_header(&mut terms_out, TERMS_DICT_CODEC, TERMS_VERSION, &id, "");
        index_header(&mut index_out, TERMS_INDEX_CODEC, TERMS_VERSION, &id, "");
        index_header(&mut meta_out, TERMS_META_CODEC, TERMS_VERSION, &id, "");
        // postings TERMS header goes into .tmd (metaOut), then block size
        index_header(&mut meta_out, TERMS_CODEC, POSTINGS_VERSION, &id, "");
        meta_out.write_vint(u32::try_from(P_BLOCK).unwrap_or(u32::MAX));

        // 30 terms "w00".."w29" with doc ids spread; 30 < 25*2? block split: 25..48
        let mut terms: Vec<(Vec<u8>, TermMeta)> = Vec::new();
        for i in 0..30u32 {
            terms.push((
                format!("w{i:02}").into_bytes(),
                meta(3, u64::from(100 + i * 10), None),
            ));
        }
        let docs_seen = 12u32;
        let mut writer = LuceneFieldTermsWriter::new(0, &id, "", false);
        let field_meta = writer.write_field(&terms, docs_seen, &mut index_out);
        // close(): vint(fields=1) + field meta + footer(.tip) + BE .tip len
        //          + footer(.tim) len ref + footer(.tmd)
        meta_out.write_vint(1);
        meta_out.write_bytes(&field_meta);
        finish_terms_close(&mut index_out, &mut meta_out, writer.tim_buf());
        writer.finish_tim();

        std::fs::write(dir.path().join("_0.tim"), writer.tim_buf()).unwrap();
        std::fs::write(dir.path().join("_0.tip"), index_out.buf()).unwrap();
        std::fs::write(dir.path().join("_0.tmd"), meta_out.buf()).unwrap();

        let tim = std::fs::read(dir.path().join("_0.tim")).unwrap();
        let tip = std::fs::read(dir.path().join("_0.tip")).unwrap();
        let tmd = std::fs::read(dir.path().join("_0.tmd")).unwrap();
        if std::env::var_os("DUMP").is_some() {
            for (name, f) in [("tim", &tim), ("tip", &tip), ("tmd", &tmd)] {
                println!("{name} len={} head={:02X?}", f.len(), &f[..20.min(f.len())]);
            }
            println!("tim[38..56]={:02X?}", &tim[38..tim.len().min(56)]);
        }
        assert_eq!(
            read_header_codec(&tim).unwrap(),
            (TERMS_DICT_CODEC.into(), TERMS_VERSION)
        );
        assert_eq!(
            read_header_codec(&tip).unwrap(),
            (TERMS_INDEX_CODEC.into(), TERMS_VERSION)
        );
        assert_eq!(
            read_header_codec(&tmd).unwrap(),
            (TERMS_META_CODEC.into(), TERMS_VERSION)
        );
        // .tim: header + postings TERMS header + vint(256) start the field section
        let (codec, version) = read_header_codec(&tim).unwrap();
        assert_eq!((codec, version), (TERMS_DICT_CODEC.into(), TERMS_VERSION));
        let mut i = In::new(&tim, 0);
        i.pos = 4;
        let name_len = usize::try_from(i.read_vint()).unwrap_or(0);
        i.pos += name_len;
        assert_eq!(
            u32::from_be_bytes(tim[i.pos..i.pos + 4].try_into().unwrap()),
            TERMS_VERSION
        ); // version: BE int32
        i.pos += 4;
        // id (16 bytes) precedes the suffix in CodecUtil's index header
        let mut id_bytes = [0u8; 16];
        id_bytes.copy_from_slice(&tim[i.pos..i.pos + 16]);
        assert_eq!(id_bytes, [8u8; 16]);
        i.pos += 16;
        let suf_len = usize::try_from(i.read_vint()).unwrap_or(0);
        i.pos += suf_len;
        // field section begins with block 1's code vint: 30 entries, last-in-field bit
        assert_eq!(i.read_vint(), (30u32 << 1) | 1);
        let _ = docs_seen;
    }
}

/// `write_si` with a segment attributes map (the stored-format mode attribute is
/// required by Lucene's `Lucene90StoredFieldsFormat.fieldsReader`).
pub(crate) fn write_si_with_attributes(
    dir: &Path,
    name: &str,
    id: &[u8; 16],
    max_doc: u32,
    files: &[String],
    attributes: &[(String, String)],
) -> Result<()> {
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
    write_map_of_strings(&mut out, &[]); // diagnostics: empty
    write_set_of_strings(&mut out, files);
    write_map_of_strings(&mut out, attributes);
    out.write_vint(0); // index sort: none
    out.footer();
    write_synced_lucene(&dir.join(format!("{name}.si")), out.buf())
}

/// The `.tmd` trailer: footer(.tip) + BE .tip length + footer(.tim) + BE .tim
/// length + footer(.tmd) — the blocktree writer's close sequence.
pub(crate) fn finish_terms_close(index_out: &mut LuceneOut, meta_out: &mut LuceneOut, tim: &[u8]) {
    index_out.footer();
    meta_out.write_long(u64::try_from(index_out.buf().len()).unwrap_or(u64::MAX));
    meta_out.write_long(u64::try_from(tim.len()).unwrap_or(u64::MAX));
    meta_out.footer();
}

/// The per-field postings group suffix the default codec derives for the first
/// `Lucene104` fields group (`PerFieldPostingsFormat.getSuffix`). Every segment's
/// fieldsConsumer starts its own group counter, so a single-format segment is
/// always group 0.
pub(crate) fn postings_suffix(group: u32) -> String {
    format!("Lucene104_{group}")
}

/// The per-field doc values group suffix (first `Lucene90` group).
pub(crate) fn dv_suffix(group: u32) -> String {
    format!("Lucene90_{group}")
}

/// Persists the terms-dictionary trio: `.tim` (block data), `.tip` (trie index),
/// `.tmd` (field metadata). All three carry the per-field postings suffix.
pub(crate) fn write_terms_files(
    dir: &Path,
    base: &str,
    tim: &[u8],
    index_out: &LuceneOut,
    meta_out: &LuceneOut,
) -> Result<()> {
    write_synced_lucene(&dir.join(format!("{base}.tim")), tim)?;
    write_synced_lucene(&dir.join(format!("{base}.tip")), index_out.buf())?;
    write_synced_lucene(&dir.join(format!("{base}.tmd")), meta_out.buf())
}

/// Lucene90 norms: one quantized norm long per doc per field. Dense fields (every
/// doc carries a norm — the only shape this port writes) use the direct layout.
pub(crate) struct LuceneNormsWriter {
    nvd: LuceneOut,
    nvm: LuceneOut,
}

impl LuceneNormsWriter {
    pub(crate) fn new(id: &[u8; 16]) -> Self {
        let mut nvd = LuceneOut::new();
        index_header(&mut nvd, "Lucene90NormsData", NORMS_VERSION, id, "");
        let mut nvm = LuceneOut::new();
        index_header(&mut nvm, "Lucene90NormsMetadata", NORMS_VERSION, id, "");
        Self { nvd, nvm }
    }

    /// `addNormsField` (dense: numDocsWithValue == maxDoc). `norms` holds the
    /// `SmallFloat.intToByte4`-quantized byte per doc, in doc order.
    pub(crate) fn add_field(&mut self, field_number: u32, max_doc: u32, norms: &[u8]) {
        let values: Vec<i64> = norms.iter().map(|&b| i64::from(b)).collect();
        let min = values.iter().copied().min().unwrap_or(0);
        let max = values.iter().copied().max().unwrap_or(0);
        self.nvm.write_int(field_number);
        self.nvm.write_long(-1i64 as u64); // docsWithFieldOffset: dense
        self.nvm.write_long(0); // docsWithFieldLength
        self.nvm.write_short(u16::MAX - 1); // jumpTableEntryCount: -1 short
        self.nvm.write_byte(u8::MAX); // denseRankPower: -1 byte
        self.nvm.write_int(max_doc);
        let num_bytes = num_bytes_per_value(min, max);
        self.nvm.write_byte(num_bytes);
        if num_bytes == 0 {
            self.nvm.write_long(min as u64);
        } else {
            self.nvm
                .write_long(u64::try_from(self.nvd.buf().len()).unwrap_or(u64::MAX));
            for v in &values {
                match num_bytes {
                    1 => self.nvd.write_byte(*v as u8),
                    2 => self.nvd.write_short(*v as u16),
                    4 => self.nvd.write_int(*v as u32),
                    _ => self.nvd.write_long(*v as u64),
                }
            }
        }
    }

    pub(crate) fn close(mut self, dir: &Path, name: &str) -> Result<()> {
        self.nvm.write_int(u32::MAX); // writeInt(-1): EOF marker
        footer(&mut self.nvm);
        footer(&mut self.nvd);
        // norms are segment-level (not per-field dispatched): unsuffixed names
        write_synced_lucene(&dir.join(format!("{name}.nvd")), self.nvd.buf())?;
        write_synced_lucene(&dir.join(format!("{name}.nvm")), self.nvm.buf())?;
        Ok(())
    }
}

/// LZ4 for one stored-fields sub block: strips the trailing no-op literal token
/// (lit 0, no match part) our encoder emits when a match ends at the boundary —
/// Lucene's encoder never emits it and its reader decodes by production size,
/// so a kept token would start the next sub block one byte early.
fn compress_stored_block(input: &[u8]) -> Vec<u8> {
    let mut out = crate::codec::lz4::compress(input);
    // at most one trailing no-op token is ever emitted
    if out.len() > 1
        && out[out.len() - 1] == 0
        && crate::codec::lz4::decompress(&out[..out.len() - 1], input.len())
            .is_ok_and(|decoded| decoded == input)
    {
        out.pop();
    }
    out
}

/// `Lucene90NormsConsumer.numBytesPerValue`: width class of the value range.
fn num_bytes_per_value(min: i64, max: i64) -> u8 {
    if min >= max {
        0
    } else if min >= i64::from(i8::MIN) && max <= i64::from(i8::MAX) {
        1
    } else if min >= i64::from(i16::MIN) && max <= i64::from(i16::MAX) {
        2
    } else if min >= i64::from(i32::MIN) && max <= i64::from(i32::MAX) {
        4
    } else {
        8
    }
}

/// The on-disk files a docs-only Lucene104 segment references (incl. `.si`).
/// Postings/terms files carry the per-field suffix; stored/container files do not.
/// Which optional per-tier files a segment's file list carries.
#[allow(clippy::struct_excessive_bools)] // one flag per optional tier
#[derive(Clone, Copy, Default)]
pub(crate) struct SegmentFileFlags {
    pub positions: bool,
    pub offsets: bool,
    pub norms: bool,
    pub doc_values: bool,
    pub points: bool,
}

pub(crate) fn lucene_segment_files(
    name: &str,
    postings_suffix: &str,
    flags: SegmentFileFlags,
) -> Vec<String> {
    let mut files: Vec<String> = [".si", ".fnm", ".fdt", ".fdx", ".fdm"]
        .iter()
        .map(|ext| format!("{name}{ext}"))
        .collect();
    let mut postings_exts = vec![".doc", ".psm", ".tim", ".tmd", ".tip"];
    if flags.positions {
        postings_exts.push(".pos");
        if flags.offsets {
            postings_exts.push(".pay");
        }
    }
    if flags.norms {
        // segment-level files: no postings suffix
        files.push(format!("{name}.nvd"));
        files.push(format!("{name}.nvm"));
    }
    if flags.doc_values {
        files.push(format!("{name}_{}.dvd", dv_suffix(0)));
        files.push(format!("{name}_{}.dvm", dv_suffix(0)));
    }
    if flags.points {
        // segment-level files: no postings suffix
        files.push(format!("{name}.kdd"));
        files.push(format!("{name}.kdm"));
        files.push(format!("{name}.kdi"));
    }
    for ext in postings_exts {
        files.push(format!("{name}_{postings_suffix}{ext}"));
    }
    files
}

/// `Lucene90StoredFieldsFormat.mode = BEST_SPEED` parameters (checked against the
/// sources): data codec `Lucene90StoredFieldsFastData` v1, LZ4, 81920-byte chunks,
/// at most 10 docs per chunk, fields-index block shift 10.
const STORED_DATA_CODEC: &str = "Lucene90StoredFieldsFastData";
const STORED_INDEX_CODEC: &str = "Lucene90FieldsIndex";
const STORED_META_VERSION: u32 = 1;
const STORED_INDEX_VERSION: u32 = 0;
const STORED_CHUNK_SIZE: u32 = 10 * 8 * 1024;
const STORED_MAX_DOCS_PER_CHUNK: u32 = 10;
const STORED_BLOCK_SHIFT: u32 = 10;
const NUM_SUB_BLOCKS: usize = 10;
const DICT_SIZE_FACTOR: usize = 2;
const LZ4_MAX_DISTANCE: usize = 1 << 16;

/// `StoredFieldsInts.writeInts` — the only shape this tier writes is all-equal
/// (empty docs), but the general body is implemented for #49's content tier.
fn write_stored_ints(values: &[i32], out: &mut LuceneOut) {
    let all_equal = values.iter().all(|v| *v == values[0]);
    if all_equal {
        out.write_byte(0);
        out.write_vint(u32::try_from(values[0]).unwrap_or(u32::MAX));
        return;
    }
    let mut max = 0u32;
    for v in values {
        max |= *v as u32;
    }
    // Full blocks interleave 8/16/32-bit lanes through BE longs (8/32/64 values
    // per long); the tail emits plain BE shorts/ints. Only widths 8/16/32 exist.
    let (width, lane_longs, lanes) = if max <= 0xFF {
        (8usize, 16usize, 8usize)
    } else if max <= 0xFFFF {
        (16usize, 32usize, 4usize)
    } else {
        (32usize, 64usize, 2usize)
    };
    out.write_byte(width as u8);
    let mut k = 0usize;
    while values.len() - k >= 128 {
        for i in 0..lane_longs {
            // lane j sits at bit offset 64 - (j+1)*width inside the BE long
            let mut l = 0u64;
            for j in 0..lanes {
                l |= (values[k + i + j * lane_longs] as u64) << (64 - (j + 1) * width);
            }
            out.write_long(l);
        }
        k += 128;
    }
    for v in &values[k..] {
        match width {
            8 => out.write_byte(*v as u8),
            16 => out.write_short(*v as u16),
            _ => out.write_int(*v as u32),
        }
    }
}

/// A `DirectMonotonicWriter` block set: monotonic values split into
/// `1 << block_shift` blocks, metas into one stream, packed data into another.
struct DirectMonotonic {
    values: Vec<i64>,
    block_shift: u32,
}

impl DirectMonotonic {
    // the float casts reproduce Java's (long)(avgInc * (long) i) semantics exactly
    #[allow(clippy::cast_precision_loss)]
    fn write(&self, meta: &mut LuceneOut, data: &mut LuceneOut) {
        if self.values.is_empty() {
            return;
        }
        // block data offsets are relative to the table's data base (the reader
        // slices the data stream at the pointer recorded in the .fdm)
        let base = data.buf().len();
        let block_size = 1usize << self.block_shift;
        for chunk in self.values.chunks(block_size) {
            let first = chunk[0];
            let last = chunk[chunk.len() - 1];
            let avg_inc = ((last - first) as f64 / usize::max(1, chunk.len() - 1) as f64) as f32;
            let mut adjusted: Vec<i64> = Vec::with_capacity(chunk.len());
            for (i, v) in chunk.iter().enumerate() {
                let expected = (avg_inc * (i as f32)) as i64;
                adjusted.push(v - expected);
            }
            let min = *adjusted.iter().min().unwrap_or(&0);
            let mut max_delta = 0i64;
            for a in &mut adjusted {
                *a -= min;
                max_delta |= *a;
            }
            meta.write_long(min as u64);
            meta.write_int(avg_inc.to_bits());
            meta.write_long(u64::try_from(data.buf().len() - base).unwrap_or(u64::MAX));
            if max_delta == 0 {
                meta.write_byte(0);
            } else {
                // DirectWriter only supports these widths; round up to the next
                const SUPPORTED: [u32; 14] = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64];
                let raw = 64u32 - (max_delta as u64 | 1).leading_zeros();
                let bits = SUPPORTED.iter().copied().find(|&b| b >= raw).unwrap_or(64);
                pack_direct(&adjusted, bits, data);
                meta.write_byte(bits as u8);
            }
        }
    }
}

/// `DirectWriter` packing: values LSB-first, `ceil(n * bits / 8)` data bytes plus
/// the reader's alignment padding (16/32/64-bit lanes).
fn pack_direct(values: &[i64], bits: u32, out: &mut LuceneOut) {
    if bits == 0 {
        return;
    }
    let total_bits = values.len() * bits as usize;
    let mut buf = vec![0u8; total_bits.div_ceil(8)];
    for (i, v) in values.iter().enumerate() {
        let mut uv = *v as u64;
        let mut bitpos = i * bits as usize;
        let mut left = bits;
        while left > 0 {
            let at = bitpos / 8;
            let off = (bitpos % 8) as u32;
            let take = left.min(8 - off);
            let chunk = (uv & ((1u64 << take) - 1)) as u8;
            buf[at] |= chunk << off;
            uv >>= take;
            bitpos += take as usize;
            left -= take;
        }
    }
    out.write_bytes(&buf);
    let padding = if bits > 32 {
        64 - bits
    } else if bits > 16 {
        32 - bits
    } else if bits > 8 {
        16 - bits
    } else {
        0
    };
    for _ in 0..padding {
        out.write_byte(0);
    }
}

/// Lucene90 stored fields for docs-only segments: empty `.fdt` chunks, the
/// three-stream `.fdx` index (chunk doc bases + chunk start pointers as
/// `DirectMonotonic` tables), and the `.fdm` meta stream that binds them.
///
/// Mirrors `Lucene90CompressingStoredFieldsWriter` + `FieldsIndexWriter`. The
/// temp `doc_ids`/`file_pointers` streams Lucene copies through are kept in
/// memory here (same values, no temp files).
pub(crate) struct LuceneStoredFieldsWriter {
    id: [u8; 16],
    fdt: LuceneOut,
    fdm: LuceneOut,
    /// (start pointer in .fdt, docs) per flushed chunk, in flush order.
    chunks: Vec<(u64, u32)>,
    buffered_docs: u32,
    doc_base: u32,
    num_chunks: u64,
    num_dirty_chunks: u64,
    num_dirty_docs: u64,
    /// The buffered chunk body (documents concatenated) and per-doc counters.
    buffered_body: Vec<u8>,
    num_stored_fields: Vec<i32>,
    end_offsets: Vec<i32>,
}

impl LuceneStoredFieldsWriter {
    pub(crate) fn new(name: &str, id: &[u8; 16]) -> Self {
        let _ = name;
        let mut fdt = LuceneOut::new();
        index_header(&mut fdt, STORED_DATA_CODEC, STORED_META_VERSION, id, "");
        let mut fdm = LuceneOut::new();
        index_header(
            &mut fdm,
            &format!("{STORED_INDEX_CODEC}Meta"),
            STORED_META_VERSION,
            id,
            "",
        );
        fdm.write_vint(STORED_CHUNK_SIZE);
        Self {
            id: *id,
            fdt,
            fdm,
            chunks: Vec::new(),
            buffered_docs: 0,
            doc_base: 0,
            num_chunks: 0,
            num_dirty_chunks: 0,
            num_dirty_docs: 0,
            buffered_body: Vec::new(),
            num_stored_fields: Vec::new(),
            end_offsets: Vec::new(),
        }
    }

    /// `startDocument` for a doc with no stored fields.
    pub(crate) fn start_empty_document(&mut self) {
        self.start_document();
        self.finish_document();
    }

    /// `startDocument`: begins buffering one stored document.
    pub(crate) fn start_document(&mut self) {
        self.num_stored_fields.push(0);
    }

    /// `writeField` for a raw value blob (already type-tagged by the caller).
    pub(crate) fn write_field(&mut self, bytes: &[u8]) {
        *self.num_stored_fields.last_mut().unwrap_or(&mut 0) += 1;
        self.buffered_body.extend_from_slice(bytes);
    }

    /// `finishDocument`: closes the buffered doc; flushes at chunk boundaries.
    pub(crate) fn finish_document(&mut self) {
        let doc_bytes = self.buffered_body.len();
        self.end_offsets
            .push(i32::try_from(doc_bytes).unwrap_or(i32::MAX));
        self.buffered_docs += 1;
        if self.buffered_docs >= STORED_MAX_DOCS_PER_CHUNK {
            self.flush(false);
        }
    }

    /// `flush(force)`: chunk header + stored-fields counts + lengths + LZ4 body.
    /// The sliced path (bodies ≥ 2× chunk size) is never produced by this port.
    fn flush(&mut self, force: bool) {
        self.num_chunks += 1;
        if force {
            self.num_dirty_chunks += 1;
            self.num_dirty_docs += u64::from(self.buffered_docs);
        }
        self.chunks.push((
            u64::try_from(self.fdt.buf().len()).unwrap_or(u64::MAX),
            self.buffered_docs,
        ));
        let dirty_bit = u32::from(force) << 1;
        self.fdt.write_vint(self.doc_base);
        self.fdt.write_vint(self.buffered_docs << 2 | dirty_bit);
        let lengths: Vec<i32> = self
            .end_offsets
            .iter()
            .scan(0i32, |prev, &end| {
                let delta = end - *prev;
                *prev = end;
                Some(delta)
            })
            .collect();
        write_stored_ints(&self.num_stored_fields, &mut self.fdt);
        write_stored_ints(&lengths, &mut self.fdt);
        // LZ4WithPresetDictCompressionMode framing: [vint dictLen][vint blockLen]
        // [vint compressedLen per sub block][LZ4 streams]. Sub blocks compress
        // standalone (their match offsets stay inside the block), which decodes
        // identically to Lucene's dictionary-seeded variant.
        let len = self.buffered_body.len();
        let dict_len = usize::min(LZ4_MAX_DISTANCE, len / (NUM_SUB_BLOCKS * DICT_SIZE_FACTOR));
        let block_len = (len - dict_len).div_ceil(NUM_SUB_BLOCKS);
        self.fdt
            .write_vint(u32::try_from(dict_len).unwrap_or(u32::MAX));
        self.fdt
            .write_vint(u32::try_from(block_len).unwrap_or(u32::MAX));
        let mut streams = compress_stored_block(&self.buffered_body[..dict_len]);
        self.fdt
            .write_vint(u32::try_from(streams.len()).unwrap_or(u32::MAX));
        let mut at = dict_len;
        while at < len {
            let l = usize::min(block_len, len - at);
            let sub = compress_stored_block(&self.buffered_body[at..at + l]);
            self.fdt
                .write_vint(u32::try_from(sub.len()).unwrap_or(u32::MAX));
            streams.extend_from_slice(&sub);
            at += l;
        }
        self.fdt.write_bytes(&streams);
        self.doc_base += self.buffered_docs;
        self.buffered_docs = 0;
        self.buffered_body.clear();
        self.num_stored_fields.clear();
        self.end_offsets.clear();
    }

    /// `finish` + both closes: builds `.fdx`, finishes `.fdm`, footers, writes all
    /// three files.
    pub(crate) fn close(mut self, dir: &Path, name: &str) -> Result<()> {
        if self.buffered_docs > 0 {
            self.flush(true);
        }
        let num_docs = self.doc_base;
        let max_pointer = u64::try_from(self.fdt.buf().len()).unwrap_or(u64::MAX);

        // FieldsIndexWriter.finish: .fdx header, then the two monotonic tables.
        let mut fdx = LuceneOut::new();
        index_header(
            &mut fdx,
            &format!("{STORED_INDEX_CODEC}Idx"),
            STORED_INDEX_VERSION,
            &self.id,
            "",
        );
        self.fdm.write_int(num_docs);
        self.fdm.write_int(STORED_BLOCK_SHIFT);
        self.fdm
            .write_int(u32::try_from(self.chunks.len() + 1).unwrap_or(u32::MAX));
        self.fdm
            .write_long(u64::try_from(fdx.buf().len()).unwrap_or(u64::MAX));
        let mut docs_values = Vec::with_capacity(self.chunks.len() + 1);
        let mut doc = 0i64;
        docs_values.push(doc);
        for (_, chunk_docs) in &self.chunks {
            doc += i64::from(*chunk_docs);
            docs_values.push(doc);
        }
        DirectMonotonic {
            values: docs_values,
            block_shift: STORED_BLOCK_SHIFT,
        }
        .write(&mut self.fdm, &mut fdx);
        self.fdm
            .write_long(u64::try_from(fdx.buf().len()).unwrap_or(u64::MAX));
        let mut fp_values: Vec<i64> = self
            .chunks
            .iter()
            .map(|(fp, _)| i64::try_from(*fp).unwrap_or(i64::MAX))
            .collect();
        fp_values.push(i64::try_from(max_pointer).unwrap_or(i64::MAX));
        DirectMonotonic {
            values: fp_values,
            block_shift: STORED_BLOCK_SHIFT,
        }
        .write(&mut self.fdm, &mut fdx);
        self.fdm
            .write_long(u64::try_from(fdx.buf().len()).unwrap_or(u64::MAX));
        self.fdm.write_long(max_pointer);
        fdx.footer();

        // back in Lucene90CompressingStoredFieldsWriter.finish
        self.fdm.write_vlong(self.num_chunks);
        self.fdm.write_vlong(self.num_dirty_chunks);
        self.fdm.write_vlong(self.num_dirty_docs);
        self.fdm.footer();
        self.fdt.footer();

        write_synced_lucene(&dir.join(format!("{name}.fdx")), fdx.buf())?;
        write_synced_lucene(&dir.join(format!("{name}.fdm")), self.fdm.buf())?;
        write_synced_lucene(&dir.join(format!("{name}.fdt")), self.fdt.buf())?;
        Ok(())
    }
}
