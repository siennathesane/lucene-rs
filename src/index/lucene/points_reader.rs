//! Lucene90 BKD points reader: the inverse of [`super::points`] (`.kdm` meta,
//! `.kdd` leaf blocks, 1-D). Leaf blocks decode in sequence — each is
//! self-delimiting (point count, doc ids, prefix, values) — so the packed index
//! in `.kdi` is not consulted.

#![allow(unsafe_code)]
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
use crate::error::{Result, corrupt};
use memmap2::Mmap;
use std::ops::Bound;
use std::path::Path;

fn read_int_le(i: &mut In<'_>) -> u32 {
    let mut b = [0u8; 4];
    for byte in &mut b {
        *byte = i.read_byte();
    }
    u32::from_le_bytes(b)
}

fn read_int_be(i: &mut In<'_>) -> u32 {
    let mut b = [0u8; 4];
    for byte in &mut b {
        *byte = i.read_byte();
    }
    u32::from_be_bytes(b)
}

/// One field's decoded points: `(sortable bits, doc)` pairs, values ascending
/// with ties by doc id (the on-disk leaf order).
pub struct PointsField {
    pub count: u64,
    pub num_docs: u32,
    pub min: u64,
    pub max: u64,
    pub points: Vec<(u64, u32)>,
}

impl PointsField {
    /// Segment-local ids of documents with a point inside the bounds.
    #[must_use]
    pub fn range_docs(&self, lower: &Bound<u64>, upper: &Bound<u64>) -> Vec<u32> {
        // multi-valued documents appear once per in-range value: the pairs sit
        // value-sorted, so the doc ids dedup only after the sort
        let mut docs: Vec<u32> = self
            .points
            .iter()
            .filter(|(value, _)| in_bounds(*value, lower, upper))
            .map(|(_, doc)| *doc)
            .collect();
        docs.sort_unstable();
        docs.dedup();
        docs
    }

    /// Distinct documents with a point inside the bounds.
    #[must_use]
    pub fn count_range(&self, lower: &Bound<u64>, upper: &Bound<u64>) -> u64 {
        let mut docs: Vec<u32> = self
            .points
            .iter()
            .filter(|(value, _)| in_bounds(*value, lower, upper))
            .map(|(_, doc)| *doc)
            .collect();
        docs.sort_unstable();
        docs.dedup();
        u64::try_from(docs.len()).unwrap_or(u64::MAX)
    }

    /// Per-document values, ascending per doc, for merges.
    #[must_use]
    pub fn rows(&self, max_doc: u32) -> Vec<Vec<u64>> {
        let mut rows: Vec<Vec<u64>> =
            vec![Vec::new(); usize::try_from(max_doc).unwrap_or(usize::MAX)];
        for &(value, doc) in &self.points {
            if let Some(row) = rows.get_mut(usize::try_from(doc).unwrap_or(usize::MAX)) {
                row.push(value);
            }
        }
        rows
    }
}

const fn in_bounds(value: u64, lower: &Bound<u64>, upper: &Bound<u64>) -> bool {
    let low_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(v) => value >= *v,
        Bound::Excluded(v) => value > *v,
    };
    let high_ok = match upper {
        Bound::Unbounded => true,
        Bound::Included(v) => value <= *v,
        Bound::Excluded(v) => value < *v,
    };
    low_ok && high_ok
}

/// The segment's BKD fields, decoded at open.
pub struct LucenePointsReader {
    pub fields: std::collections::HashMap<u32, PointsField>,
}

impl LucenePointsReader {
    /// Opens `.kdm`/`.kdd` when present; a segment without points yields `None`.
    ///
    /// # Errors
    /// On malformed files.
    pub fn open(dir: &Path, name: &str, id: &[u8; 16], suffix: &str) -> Result<Option<Self>> {
        // points carry no per-format infix: `_0.kdm`, `_0.kdd`
        let Some(kdm) = map_opt_file(dir, &format!("{name}{suffix}.kdm"))? else {
            return Ok(None);
        };
        let Some(kdd) = map_opt_file(dir, &format!("{name}{suffix}.kdd"))? else {
            return Ok(None);
        };
        verify_lucene_footer(&kdm, ".kdm")?;
        verify_lucene_footer(&kdd, ".kdd")?;
        let (codec, version, header_id, _, at) = parse_index_header(&kdm, ".kdm")?;
        if codec != super::points::BKD_META_CODEC || version != super::points::BKD_FILE_VERSION {
            return Err(corrupt(format!(".kdm: unsupported {codec} v{version}")));
        }
        if &header_id != id {
            return Err(corrupt(".kdm: segment id mismatch"));
        }
        let kdd_view: &[u8] = &kdd;
        let mut fields = std::collections::HashMap::new();
        let mut meta = In::new(&kdm, at);
        loop {
            let number = read_int_le(&mut meta);
            if number == u32::MAX {
                break; // writeInt(-1): end of fields
            }
            // the field's inline BKD header: BE magic + codec string + BE version
            if read_int_be(&mut meta) != LUCENE_MAGIC {
                return Err(corrupt(".kdm: bad BKD header magic"));
            }
            let codec_len = meta.read_vint() as usize;
            let bkd_codec = take_bytes(&mut meta, codec_len)?.to_vec();
            if bkd_codec.as_slice() != b"BKD" {
                return Err(corrupt(".kdm: unexpected BKD codec"));
            }
            let bkd_version = read_int_be(&mut meta);
            if bkd_version != super::points::BKD_VERSION {
                return Err(corrupt(format!(".kdm: BKD version {bkd_version}")));
            }
            let num_dims = meta.read_vint();
            let num_index_dims = meta.read_vint();
            if num_dims != 1 || num_index_dims != 1 {
                return Err(corrupt(".kdm: only 1-D points are readable"));
            }
            let _max_points_in_leaf = meta.read_vint();
            let bytes_per_dim = meta.read_vint() as usize;
            if bytes_per_dim != super::points::BKD_BYTES_PER_DIM {
                return Err(corrupt(".kdm: unexpected bytes per dimension"));
            }
            let num_leaves = meta.read_vint() as usize;
            let min = be_value(take_bytes(&mut meta, bytes_per_dim)?, bytes_per_dim)?;
            let max = be_value(take_bytes(&mut meta, bytes_per_dim)?, bytes_per_dim)?;
            let count = meta.read_vlong();
            let num_docs = meta.read_vint();
            let _index_len = meta.read_vint();
            let data_start = meta.read_long() as usize;
            let _index_out_len = meta.read_long();
            // leaf blocks decode in sequence; each is self-delimiting
            let mut points = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
            let mut input = In::new(kdd_view, data_start);
            for _ in 0..num_leaves {
                decode_leaf(&mut input, bytes_per_dim, &mut points)?;
            }
            fields.insert(
                number,
                PointsField {
                    count,
                    num_docs,
                    min,
                    max,
                    points,
                },
            );
        }
        Ok(Some(Self { fields }))
    }

    /// The field's points, if the segment carries any.
    #[must_use]
    pub fn field(&self, number: u32) -> Option<&PointsField> {
        self.fields.get(&number)
    }
}

/// Decodes one leaf block: point count, doc ids, shared prefix, packed values.
fn decode_leaf(
    input: &mut In<'_>,
    bytes_per_dim: usize,
    points: &mut Vec<(u64, u32)>,
) -> Result<()> {
    let count = input.read_vint() as usize;
    let docs = decode_doc_ids(input, count)?;
    let prefix = input.read_vint() as usize;
    let prefix_bytes = take_bytes(input, prefix)?.to_vec();
    let mut values: Vec<u64> = Vec::with_capacity(count);
    match input.read_byte() {
        0xFF => {
            // every byte is the shared prefix: one value, count times
            let value = be_value(&prefix_bytes, bytes_per_dim)?;
            values.resize(count, value);
        }
        0xFE => {
            // low cardinality: vInt run length + suffix bytes per distinct value
            while values.len() < count {
                let run = input.read_vint() as usize;
                let mut bytes = prefix_bytes.clone();
                bytes.extend_from_slice(take_bytes(input, bytes_per_dim - prefix)?);
                let value = be_value(&bytes, bytes_per_dim)?;
                let run = run.min(count - values.len());
                values.resize(values.len() + run, value);
            }
        }
        0 => {
            // high cardinality: (compressed byte, run length) groups; per point
            // the bytes after the prefix with the compressed byte elided
            while values.len() < count {
                let compressed = input.read_byte();
                let run = usize::from(input.read_byte()).min(count - values.len());
                for _ in 0..run {
                    let mut bytes = prefix_bytes.clone();
                    bytes.push(compressed);
                    bytes.extend_from_slice(take_bytes(input, bytes_per_dim - prefix - 1)?);
                    values.push(be_value(&bytes, bytes_per_dim)?);
                }
            }
        }
        other => return Err(corrupt(format!(".kdd: leaf value tag {other}"))),
    }
    for (value, doc) in values.into_iter().zip(docs) {
        points.push((value, doc));
    }
    Ok(())
}

fn be_value(bytes: &[u8], bytes_per_dim: usize) -> Result<u64> {
    let mut v = 0u64;
    let mut k = 0;
    while k < bytes_per_dim {
        let Some(b) = bytes.get(k) else {
            return Err(corrupt(".kdd: truncated value"));
        };
        v = (v << 8) | u64::from(*b);
        k += 1;
    }
    Ok(v)
}

/// `DocIdsWriter.readDocIds` inverse: ascending doc ids per the lead-byte scheme.
#[allow(clippy::too_many_lines)]
fn decode_doc_ids(input: &mut In<'_>, count: usize) -> Result<Vec<u32>> {
    let mut docs = Vec::with_capacity(count);
    match input.read_byte() {
        0xFE => {
            // CONTINUOUS_IDS: vInt first, then every id
            let first = input.read_vint();
            for k in 0..count as u32 {
                docs.push(first.wrapping_add(k));
            }
        }
        0xFF => {
            // BITSET_IDS: vInt word offset + vInt word count + the words
            let offset_bits = input.read_vint() << 6;
            let words = input.read_vint() as usize;
            for word in 0..words {
                let bits = input.read_long();
                let mut bit = 0u32;
                while bit < 64 {
                    if bits & (1u64 << bit) != 0 {
                        docs.push(offset_bits + (word as u32) * 64 + bit);
                    }
                    bit += 1;
                }
            }
        }
        16 => {
            // DELTA_BPV_16: vInt min, interleaved halves as LE ints + tail short.
            // The packed ints hold docs[i] << 16 | docs[half + i] — the halves
            // decode back into their array slots, not into consumption order.
            let min = input.read_vint();
            let half = count >> 1;
            docs.resize(count, 0);
            for i in 0..half {
                let packed = read_int_le(input);
                docs[i] = min + (packed >> 16);
                docs[half + i] = min + (packed & 0xFFFF);
            }
            if count & 1 == 1 {
                docs[2 * half] = min + (u32::from(input.read_short() as u16));
            }
        }
        21 => {
            // BPV_21: vectorized thirds + trailing longs + short/byte tail. The
            // scratch ints cover docs[0..2*third] shifted by 11 with the third
            // block's high bits overlaid low; each third decodes into its slot.
            let one_third = (count / 3) & !15;
            let num_ints = one_third * 2;
            let mut rest = Vec::with_capacity(num_ints);
            for _ in 0..num_ints {
                rest.push(read_int_le(input));
            }
            docs.resize(count, 0);
            for (i, slot) in rest.iter().enumerate() {
                docs[i] = slot >> 11;
            }
            for (i, slot) in rest[one_third..].iter().enumerate() {
                docs[one_third + i] = slot >> 11;
                docs[2 * one_third + i] = (((slot & 0x7FF) << 11) | (rest[i] & 0x7FF)) & 0x1F_FFFF;
            }
            let mut i = one_third * 3;
            while i + 2 < count {
                let packed = input.read_long();
                docs.push((packed & 0x1F_FFFF) as u32);
                docs.push(((packed >> 21) & 0x1F_FFFF) as u32);
                docs.push(((packed >> 42) & 0x1F_FFFF) as u32);
                i += 3;
            }
            while i < count {
                let doc =
                    u32::from(input.read_short() as u16) | (u32::from(input.read_byte()) << 16);
                docs.push(doc);
                i += 1;
            }
        }
        24 => {
            // BPV_24: vectorized quarters + short/byte tail
            let quarter = count >> 2;
            let num_ints = quarter * 3;
            let mut rest = Vec::with_capacity(num_ints);
            for _ in 0..num_ints {
                rest.push(read_int_le(input));
            }
            let (lo, mid, high) = (
                &rest[..quarter],
                &rest[quarter..quarter * 2],
                &rest[quarter * 2..],
            );
            docs.extend(lo.iter().map(|v| v >> 8));
            docs.extend(mid.iter().map(|v| v >> 8));
            docs.extend(high.iter().map(|v| v >> 8));
            for ((lo, mid), high) in lo.iter().zip(mid).zip(high) {
                docs.push((lo & 0xFF) | ((mid & 0xFF) << 8) | ((high & 0xFF) << 16));
            }
            let mut i = quarter << 2;
            while i < count {
                let doc =
                    u32::from(input.read_short() as u16) | (u32::from(input.read_byte()) << 16);
                docs.push(doc);
                i += 1;
            }
        }
        32 => {
            for _ in 0..count {
                docs.push(read_int_le(input));
            }
        }
        other => return Err(corrupt(format!(".kdd: doc id tag {other}"))),
    }
    if docs.len() != count {
        return Err(corrupt(".kdd: doc id count mismatch"));
    }
    Ok(docs)
}

fn map_opt_file(dir: &Path, file: &str) -> Result<Option<Mmap>> {
    match std::fs::File::open(dir.join(file)) {
        // SAFETY: index files are written once and never modified in place.
        Ok(f) => Ok(Some(unsafe { Mmap::map(&f)? })),
        Err(_) => Ok(None),
    }
}
