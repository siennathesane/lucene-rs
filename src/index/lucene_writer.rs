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
