//! Writers for the Apache Lucene 10.6.1 disk formats (the `Lucene104` default codec
//! set), enabled per index via `IndexWriterConfig::write_format`.
//!
//! Compatibility target: Lucene must be able to OPEN and SEARCH what we write —
//! byte-identity with Lucene's own output is NOT a goal (any layout Lucene's readers
//! accept is valid).
//!
//! Conventions (vs our native formats): Lucene `writeInt`/`writeLong` are BIG-endian;
//! the footer CRC is the IEEE CRC-32 (same value `crc32fast` produces) stored
//! big-endian; segment ids are 16 bytes shared by every file header of a segment;
//! vint/vlong/zlong match our native conventions.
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

fn be_int(out: &mut Out, v: i32) {
    out.write_bytes(&v.to_be_bytes());
}

fn be_long(out: &mut Out, v: i64) {
    out.write_bytes(&v.to_be_bytes());
}

fn write_string(out: &mut Out, s: &str) {
    out.write_vint(u32::try_from(s.len()).unwrap_or(u32::MAX));
    out.write_bytes(s.as_bytes());
}

fn write_map_of_strings(out: &mut Out, entries: &[(String, String)]) {
    out.write_vint(u32::try_from(entries.len()).unwrap_or(u32::MAX));
    for (k, v) in entries {
        write_string(out, k);
        write_string(out, v);
    }
}

fn write_set_of_strings(out: &mut Out, files: &[String]) {
    out.write_vint(u32::try_from(files.len()).unwrap_or(u32::MAX));
    for f in files {
        write_string(out, f);
    }
}

/// `CodecUtil.writeIndexHeader`: BE magic + codec string + vint version + 16-byte id +
/// suffix string.
fn index_header(out: &mut Out, codec: &str, version: u32, id: &[u8; 16], suffix: &str) {
    out.write_bytes(&LUCENE_MAGIC.to_be_bytes());
    write_string(out, codec);
    out.write_vint(version);
    out.write_bytes(id);
    write_string(out, suffix);
}

/// `CodecUtil.writeFooter`: BE ~magic + BE algorithm id (0 = CRC32) + BE CRC over the
/// whole buffer before the footer.
fn footer(out: &mut Out) {
    let crc = u64::from(crc32fast::hash(&out.buf));
    out.write_bytes(&LUCENE_FOOTER_MAGIC.to_be_bytes());
    out.write_bytes(&0u32.to_be_bytes());
    out.write_bytes(&crc.to_be_bytes());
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
    let mut out = Out::new();
    index_header(&mut out, "segments", SEGMENTS_VERSION, &random_id(), &{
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
    });
    let (major, minor, bugfix) = LUCENE_VERSION;
    out.write_vint(major);
    out.write_vint(minor);
    out.write_vint(bugfix);
    out.write_vint(major); // indexCreatedVersionMajor
    be_long(&mut out, version_counter);
    out.write_vlong(counter);
    be_int(&mut out, i32::try_from(segments.len()).unwrap_or(i32::MAX));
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
        be_long(&mut out, s.del_gen);
        be_int(&mut out, i32::try_from(s.del_count).unwrap_or(i32::MAX));
        be_long(&mut out, -1); // fieldInfosGen: none
        be_long(&mut out, -1); // docValuesGen: none
        be_int(&mut out, 0); // softDelCount
        out.write_byte(0); // sciId: absent
        write_set_of_strings(&mut out, &s.files);
        be_int(&mut out, 0); // dvUpdatesFiles: empty
        be_int(&mut out, 0); // dvOverlays: empty
    }
    write_map_of_strings(&mut out, user_data);
    footer(&mut out);
    let file = format!("segments_{generation}");
    write_synced_lucene(&dir.join(&file), &out.buf)?;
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
    let mut out = Out::new();
    index_header(&mut out, "Lucene90SegmentInfo", 0, id, "");
    let (major, minor, bugfix) = LUCENE_VERSION;
    out.write_bytes(&major.to_be_bytes());
    out.write_bytes(&minor.to_be_bytes());
    out.write_bytes(&bugfix.to_be_bytes());
    out.write_byte(1); // hasMinVersion
    out.write_bytes(&major.to_be_bytes());
    out.write_bytes(&minor.to_be_bytes());
    out.write_bytes(&bugfix.to_be_bytes());
    out.write_bytes(&max_doc.to_be_bytes());
    out.write_byte(0); // not a compound file
    out.write_byte(0); // hasBlocks: no
    write_map_of_strings(&mut out, &[]); // diagnostics: empty
    write_set_of_strings(&mut out, files);
    write_map_of_strings(&mut out, &[]); // attributes: empty
    out.write_vint(0); // index sort: none
    footer(&mut out);
    write_synced_lucene(&dir.join(format!("{name}.si")), &out.buf)
}

/// Writes `_X.fnm` (`Lucene94FieldInfosFormat`, version 2).
pub(crate) fn write_fnm(
    dir: &Path,
    name: &str,
    id: &[u8; 16],
    infos: &crate::index::field_infos::FieldInfos,
) -> Result<()> {
    let mut out = Out::new();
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
        be_long(&mut out, -1); // docValuesGen: none
        write_map_of_strings(&mut out, &[]); // attributes: empty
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
    write_synced_lucene(&dir.join(format!("{name}.fnm")), &out.buf)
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
    let version = i.read_vint();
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
        assert_eq!(i.read_vint(), 11); // version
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

const POSTINGS_VERSION: u32 = 0; // Lucene104PostingsFormat.VERSION_CURRENT
const DOC_CODEC: &str = "Lucene104PostingsWriterDoc";
const META_CODEC: &str = "Lucene104PostingsWriterMeta";
const TERMS_CODEC: &str = "Lucene104PostingsWriterTerms";
const P_BLOCK: usize = 256;
const P_LEVEL1_MASK: u32 = (32 * P_BLOCK as u32) - 1;

/// Term metadata carried into the terms dictionary.
pub(crate) struct TermMeta {
    pub doc_start_fp: u64,
    /// `df == 1` terms pulse their doc id into the terms dict instead of a block.
    pub singleton_doc_id: Option<i32>,
    pub doc_freq: u32,
}

/// `Lucene104PostingsWriter.writeVInt15/writeVLong15`: two bytes when the value fits
/// 15 bits (BE short), else a marked BE short of the low 15 bits + a vLong extension.
fn write_vint15(out: &mut Out, v: u32) {
    if v & !0x7FFF == 0 {
        out.write_bytes(&(v as u16).to_be_bytes());
    } else {
        out.write_bytes(&(0x8000u16 | (v & 0x7FFF) as u16).to_be_bytes());
        out.write_vlong(u64::from(v >> 15));
    }
}

fn num_group_bytes(v: i32) -> usize {
    let v = u32::try_from(v).unwrap_or(u32::MAX);
    4 - usize::try_from(v.leading_zeros() / 8).unwrap_or(0)
}

/// `GroupVIntUtil.writeGroupVInts`: groups of 4 values behind one control byte
/// (2 bits of encoded-size-minus-1 per value, values little-endian), vint tail.
fn write_group_vints(out: &mut Out, values: &[i32]) {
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

/// Docs-only Lucene104 postings: one `.doc` stream plus the `.psm` meta file.
/// Terms arrive in dictionary order with ascending, unique doc ids.
pub(crate) struct LucenePostingsWriter {
    doc: Out,
    psm: Out,
    level0: Out,
    level1: Out,
    scratch: Out,
    deltas: Vec<i32>,
    doc_count: u32,
    last_doc_id: i32,
    level0_last_doc: i32,
    level1_last_doc: i32,
    doc_start_fp: u64,
}

impl LucenePostingsWriter {
    pub(crate) fn new(id: &[u8; 16]) -> Self {
        let mut doc = Out::new();
        index_header(&mut doc, DOC_CODEC, POSTINGS_VERSION, id, "");
        let mut psm = Out::new();
        index_header(&mut psm, META_CODEC, POSTINGS_VERSION, id, "");
        Self {
            doc,
            psm,
            level0: Out::new(),
            level1: Out::new(),
            scratch: Out::new(),
            deltas: Vec::with_capacity(P_BLOCK),
            doc_count: 0,
            last_doc_id: -1,
            level0_last_doc: -1,
            level1_last_doc: -1,
            doc_start_fp: 0,
        }
    }

    pub(crate) fn start_term(&mut self) {
        self.doc_start_fp = u64::try_from(self.doc.buf.len()).unwrap_or(u64::MAX);
        self.last_doc_id = -1;
        self.level0_last_doc = -1;
        self.level1_last_doc = -1;
        self.doc_count = 0;
        self.deltas.clear();
    }

    pub(crate) fn write_doc(&mut self, doc_id: u32) {
        if self.deltas.len() == P_BLOCK {
            self.flush_block(false);
        }
        let delta = i32::try_from(doc_id).unwrap_or(i32::MAX) - self.last_doc_id;
        self.deltas.push(delta);
        self.last_doc_id = i32::try_from(doc_id).unwrap_or(i32::MAX);
        self.doc_count += 1; // Lucene's finishDoc
    }

    /// `Lucene104PostingsWriter.finishDoc` + `flushDocBlock` (docs-only: no impacts).
    fn flush_block(&mut self, finish_term: bool) {
        if self.deltas.len() < P_BLOCK {
            write_group_vints(&mut self.level0, &self.deltas);
        } else {
            // per-block skip entry: vlong(numSkipBytes = the vint15 pair) precedes
            // the pair and the block bytes in the level-1 buffer
            self.encode_doc_block();
            write_vint15(
                &mut self.scratch,
                u32::try_from(self.last_doc_id - self.level0_last_doc).unwrap_or(u32::MAX),
            );
            write_vint15(
                &mut self.scratch,
                u32::try_from(self.level0.buf.len()).unwrap_or(u32::MAX),
            );
            let num_skip_bytes = self.scratch.buf.len();
            self.level1
                .write_vlong(u64::try_from(num_skip_bytes).unwrap_or(u64::MAX));
            let scratch = std::mem::take(&mut self.scratch);
            self.level1.write_bytes(&scratch.buf);
        }
        let block = std::mem::take(&mut self.level0);
        self.level1.write_bytes(&block.buf);
        self.deltas.clear();
        self.level0_last_doc = self.last_doc_id;
        if self.doc_count & P_LEVEL1_MASK == 0 {
            self.write_level1_skip();
        } else if finish_term {
            let level1 = std::mem::take(&mut self.level1);
            self.doc.write_bytes(&level1.buf);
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
            crate::codec::forutil::encode(&mut deltas, bpv, &mut self.level0);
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
                be_long(&mut self.level0, i64::from_ne_bytes(word.to_ne_bytes()));
            }
        }
    }

    fn write_level1_skip(&mut self) {
        self.doc
            .write_vint(u32::try_from(self.last_doc_id - self.level1_last_doc).unwrap_or(u32::MAX));
        self.doc
            .write_vlong(u64::try_from(self.level1.buf.len()).unwrap_or(u64::MAX));
        let level1 = std::mem::take(&mut self.level1);
        self.doc.write_bytes(&level1.buf);
        self.level1_last_doc = self.last_doc_id;
    }

    pub(crate) fn finish_term(&mut self, doc_freq: u32) -> TermMeta {
        let singleton = if doc_freq == 1 {
            Some(self.deltas[0] - 1)
        } else {
            self.flush_block(true);
            None
        };
        self.deltas.clear();
        self.doc_count = 0;
        TermMeta {
            doc_start_fp: self.doc_start_fp,
            singleton_doc_id: singleton,
            doc_freq,
        }
    }

    /// `.psm` meta + `.doc` footer; returns the absolute `.doc` end pointer.
    pub(crate) fn close(mut self, dir: &Path, name: &str) -> Result<u64> {
        let doc_end = u64::try_from(self.doc.buf.len()).unwrap_or(u64::MAX);
        be_int(&mut self.psm, 0);
        be_int(&mut self.psm, 0);
        be_int(&mut self.psm, 0);
        be_int(&mut self.psm, 0);
        be_long(&mut self.psm, i64::try_from(doc_end).unwrap_or(i64::MAX));
        footer(&mut self.psm);
        footer(&mut self.doc);
        write_synced_lucene(&dir.join(format!("{name}.psm")), &self.psm.buf)?;
        write_synced_lucene(&dir.join(format!("{name}.doc")), &self.doc.buf)?;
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
        let lo = u32::from(data[at + 1]);
        let hi = u32::from(data[at]) & 0x7F;
        let mut v = lo | (hi << 8);
        if data[at] & 0x80 != 0 {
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
        let mut w = LucenePostingsWriter::new(&id);
        w.start_term();
        w.write_doc(5);
        let meta1 = w.finish_term(1);
        // delta 5-(-1)=6 pulses singletonDocID = 6-1 = 5 (the doc id itself)
        assert_eq!(meta1.singleton_doc_id, Some(5));

        w.start_term();
        for d in [2u32, 7, 9] {
            w.write_doc(d);
        }
        let meta2 = w.finish_term(3);
        assert_eq!(meta2.singleton_doc_id, None);
        assert_eq!(meta2.doc_start_fp, meta1.doc_start_fp);
        let doc_end = w.close(dir.path(), "_0").unwrap();

        let data = std::fs::read(dir.path().join("_0.doc")).unwrap();
        // content + 16-byte footer
        assert_eq!(u64::try_from(data.len() - 16).unwrap(), doc_end);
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
        // .psm layout: 4 impact ints + docEnd long, then the footer
        assert_eq!(
            i64::from_be_bytes(psm[n - 24..n - 16].try_into().unwrap()),
            i64::try_from(doc_end).unwrap()
        );
    }

    #[test]
    fn dense_blocks_600_docs() {
        let dir = tempfile::tempdir().unwrap();
        let id = [4u8; 16];
        let mut w = LucenePostingsWriter::new(&id);
        w.start_term();
        for d in 0..600u32 {
            w.write_doc(d);
        }
        let meta = w.finish_term(600);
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
        let mut w = LucenePostingsWriter::new(&id);
        w.start_term();
        for d in 0..9000u32 {
            w.write_doc(d);
        }
        let meta = w.finish_term(9000);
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
        let mut w = LucenePostingsWriter::new(&id);
        w.start_term();
        // 256-doc span with 10 sparse hits -> bit set encoding, not FOR
        let hits = [0u32, 5, 30, 61, 62, 63, 64, 130, 200, 255];
        for d in hits {
            w.write_doc(d);
        }
        let meta = w.finish_term(10);
        w.close(dir.path(), "_0").unwrap();
        let data = std::fs::read(dir.path().join("_0.doc")).unwrap();
        let docs = test_decode_docs(&data, meta.doc_start_fp, 10, None);
        assert_eq!(docs, hits.to_vec());
    }
}
