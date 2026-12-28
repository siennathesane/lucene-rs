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
use crate::index::doc_values::sortable_i64;
use std::ops::Bound;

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
        // the matching values are a contiguous slice of the value-sorted points —
        // binary-search its ends instead of filtering the whole field; docs appear
        // once per in-range value, so the ids dedup only after the sort
        let (lo, hi) = self.matching_slice(lower, upper);
        let mut docs: Vec<u32> = self.points[lo..hi].iter().map(|(_, doc)| *doc).collect();
        docs.sort_unstable();
        docs.dedup();
        docs
    }

    /// Distinct documents with a point inside the bounds.
    #[must_use]
    pub fn count_range(&self, lower: &Bound<u64>, upper: &Bound<u64>) -> u64 {
        // a range covering the field's whole [min, max] matches every doc with
        // the field — the count is the metadata's distinct-doc count (Lucene
        // rewrites such ranges into a FieldExistsQuery)
        if bounds_cover_field(lower, upper, self.min, self.max) {
            return u64::from(self.num_docs);
        }
        let (lo, hi) = self.matching_slice(lower, upper);
        // Lucene's 1-D fast path (PointRangeQuery.count): on a single-valued
        // field the matching points ARE the matching documents — the slice
        // length is the answer and no dedup pass decodes anything
        if self.count == u64::from(self.num_docs) {
            return u64::try_from(hi - lo).unwrap_or(u64::MAX);
        }
        // points are value-sorted, so the matching slice is contiguous: binary
        // search its ends, then count distinct documents over it with a bitset
        let slice = &self.points[lo..hi];
        // the bitset is indexed by doc id, which can exceed the distinct-doc
        // count on sparse fields: size it from the slice's largest id
        let highest = slice.iter().map(|(_, doc)| *doc).max().unwrap_or(0);
        let mut seen = vec![0u64; highest as usize / 64 + 1];
        let mut distinct = 0u64;
        for (_, doc) in slice {
            let word = (*doc as usize) / 64;
            let bit = 1u64 << (*doc as usize % 64);
            if seen[word] & bit == 0 {
                seen[word] |= bit;
                distinct += 1;
            }
        }
        distinct
    }

    /// The value-sorted `[start, end)` slice of points inside the bounds: the
    /// matching values are contiguous, so conjunction counting needs no scan of
    /// the other points.
    #[must_use]
    pub(crate) fn matching_slice(&self, lower: &Bound<u64>, upper: &Bound<u64>) -> (usize, usize) {
        let lo = self
            .points
            .partition_point(|(value, _)| !in_lower_bound(*value, lower));
        let hi = lo + self.points[lo..].partition_point(|(value, _)| in_upper_bound(*value, upper));
        (lo, hi)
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

/// One decoded leaf's cell: the packed min/max bounds and the row range inside
/// the field's N-dim points vector. Whole cells inside a query box count their
/// documents without decoding values (the per-dimension whole-leaf shortcut).
#[derive(Clone, Debug)]
pub struct LeafCell {
    pub min: Vec<u8>,
    pub max: Vec<u8>,
    pub rows: std::ops::Range<usize>,
}

/// One N-dimensional field's decoded points: packed sortable byte rows (dims ×
/// bytes per dim) plus the leaf cells for whole-cell counting.
pub struct NdPointsField {
    pub count: u64,
    pub num_docs: u32,
    pub num_dims: u32,
    pub bytes_per_dim: usize,
    pub min_packed: Vec<u8>,
    pub max_packed: Vec<u8>,
    pub points: Vec<(Vec<u8>, u32)>,
    pub cells: Vec<LeafCell>,
}

/// The sortable big-endian bytes of one dimension's bound at the field's
/// width: 8-byte dimensions carry the full sortable long, 4-byte dimensions
/// the sortable int (Lucene's `NumericUtils.intToSortableBytes`).
fn bound_bytes(value: i64, bytes_per_dim: usize) -> Vec<u8> {
    if bytes_per_dim == 4 {
        let v =
            i64::from(i32::try_from(value).unwrap_or(if value < 0 { i32::MIN } else { i32::MAX }));
        let sortable = v ^ i64::from(i32::MIN);
        let bytes = u32::try_from(sortable & 0xFFFF_FFFF).unwrap_or(0);
        bytes.to_be_bytes().to_vec()
    } else {
        sortable_i64(value).to_be_bytes().to_vec()
    }
}

impl NdPointsField {
    fn packed_len(&self) -> usize {
        usize::try_from(self.num_dims).unwrap_or(0) * self.bytes_per_dim
    }

    /// Segment-local ids of documents with ANY point inside the box, ascending
    /// and deduplicated. Whole cells inside the box contribute their documents
    /// without per-value filtering (the per-dimension whole-leaf shortcut);
    /// boundary cells filter per point.
    #[must_use]
    pub fn box_docs(&self, lower: &[i64], upper: &[i64]) -> Vec<u32> {
        let dims = usize::try_from(self.num_dims).unwrap_or(0);
        let bytes_per_dim = self.bytes_per_dim;
        // value-space bounds to sortable big-endian byte slices for the
        // packed-byte comparisons (4-byte dimensions are int-quantized, like
        // the geo halves: their sortable form flips the 32-bit sign bit)
        let mut lower_bytes = Vec::with_capacity(lower.len() * bytes_per_dim);
        let mut upper_bytes = Vec::with_capacity(upper.len() * bytes_per_dim);
        for (lo, hi) in lower.iter().zip(upper.iter()) {
            lower_bytes.extend_from_slice(&bound_bytes(*lo, bytes_per_dim));
            upper_bytes.extend_from_slice(&bound_bytes(*hi, bytes_per_dim));
        }
        let cell_inside = |cell: &LeafCell| {
            (0..dims).all(|d| {
                let off = d * bytes_per_dim;
                let end = off + bytes_per_dim;
                cell.min[off..end] >= lower_bytes[off..end]
                    && cell.max[off..end] <= upper_bytes[off..end]
            })
        };
        let point_in_box = |packed: &[u8]| {
            (0..dims).all(|d| {
                let off = d * bytes_per_dim;
                let end = off + bytes_per_dim;
                let v = &packed[off..end];
                v >= &lower_bytes[off..end] && v <= &upper_bytes[off..end]
            })
        };
        let mut docs: Vec<u32> = Vec::new();
        for cell in &self.cells {
            if cell_inside(cell) {
                // whole-leaf counting: every row in the cell, no value decode
                docs.extend(self.points[cell.rows.clone()].iter().map(|(_, doc)| *doc));
            } else {
                docs.extend(
                    self.points[cell.rows.clone()]
                        .iter()
                        .filter(|(packed, _)| point_in_box(packed))
                        .map(|(_, doc)| *doc),
                );
            }
        }
        docs.sort_unstable();
        docs.dedup();
        docs
    }

    /// Per-document packed rows (row index = document ordinal) for merges.
    #[must_use]
    pub fn rows_by_doc(&self, max_doc: u32) -> Vec<Vec<Vec<u8>>> {
        let mut by_doc: Vec<Vec<Vec<u8>>> = vec![Vec::new(); usize::try_from(max_doc).unwrap_or(0)];
        for (packed, doc) in &self.points {
            let slot = usize::try_from(*doc).unwrap_or(0);
            if slot < by_doc.len() {
                by_doc[slot].push(packed.clone());
            }
        }
        by_doc
    }
}

/// The segment's BKD fields, decoded at open.
pub struct LucenePointsReader {
    pub fields: std::collections::HashMap<u32, PointsField>,
    /// N-dimensional fields, keyed by field number.
    pub nd_fields: std::collections::HashMap<u32, NdPointsField>,
}

impl LucenePointsReader {
    /// Opens `.kdm`/`.kdd` when present; a segment without points yields `None`.
    /// A `.kdm` without its companion `.kdd` is corruption, not an absence.
    ///
    /// # Errors
    /// On malformed files.
    #[allow(clippy::too_many_lines)] // walks the meta entries then the leaves
    pub fn open(files: &super::reader::SegmentFiles, id: &[u8; 16]) -> Result<Option<Self>> {
        // points carry no per-format infix: `_0.kdm`, `_0.kdd`
        let Some(kdm) = files.mmap_opt(".kdm")? else {
            return Ok(None);
        };
        let kdd = files.mmap(".kdd")?;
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
        let mut fields_nd = std::collections::HashMap::new();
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
            if num_dims != num_index_dims {
                return Err(corrupt(format!(
                    ".kdm: index dims {num_index_dims} != dims {num_dims}"
                )));
            }
            let _max_points_in_leaf = meta.read_vint();
            let bytes_per_dim = meta.read_vint() as usize;
            if bytes_per_dim != super::points::BKD_BYTES_PER_DIM && bytes_per_dim != 4 {
                return Err(corrupt(".kdm: unexpected bytes per dimension"));
            }
            let packed_len = usize::try_from(num_dims).unwrap_or(0) * bytes_per_dim;
            let num_leaves = meta.read_vint() as usize;
            let min_packed = take_bytes(&mut meta, packed_len)?.to_vec();
            let max_packed = take_bytes(&mut meta, packed_len)?.to_vec();
            let count = meta.read_vlong();
            let num_docs = meta.read_vint();
            let _index_len = meta.read_vint();
            let data_start = meta.read_long() as usize;
            let _index_out_len = meta.read_long();
            // leaf blocks decode in sequence; each is self-delimiting
            let mut input = In::new(kdd_view, data_start);
            if num_dims > 1 {
                let mut points = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
                let mut cells = Vec::with_capacity(num_leaves);
                for _ in 0..num_leaves {
                    cells.push(decode_leaf_nd(
                        &mut input,
                        usize::try_from(num_dims).unwrap_or(1),
                        bytes_per_dim,
                        &mut points,
                    )?);
                }
                fields_nd.insert(
                    number,
                    NdPointsField {
                        count,
                        num_docs,
                        num_dims,
                        bytes_per_dim,
                        min_packed,
                        max_packed,
                        points,
                        cells,
                    },
                );
                continue;
            }
            let min = be_value(&min_packed, bytes_per_dim)?;
            let max = be_value(&max_packed, bytes_per_dim)?;
            let mut points = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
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
        Ok(Some(Self {
            fields,
            nd_fields: fields_nd,
        }))
    }

    /// The N-dimensional field's points, if the segment carries any.
    #[must_use]
    pub fn nd_field(&self, number: u32) -> Option<&NdPointsField> {
        self.nd_fields.get(&number)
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

/// Decodes one N-dimensional leaf block: point count, doc ids, per-dimension
/// common prefixes, the per-dimension actual bounds (index dims > 1), then the
/// coded values — `0xFF` all-equal, `0xFE` low-cardinality runs, or the sort
/// dimension's high-cardinality run groups. Returns the leaf's packed bounds.
pub fn decode_leaf_nd(
    input: &mut In<'_>,
    num_dims: usize,
    bytes_per_dim: usize,
    points: &mut Vec<(Vec<u8>, u32)>,
) -> Result<LeafCell> {
    let packed_len = num_dims * bytes_per_dim;
    let count = input.read_vint() as usize;
    let docs = decode_doc_ids(input, count)?;
    let mut prefixes = vec![0usize; num_dims];
    let mut prefix_bytes = vec![Vec::new(); num_dims];
    for (dim, prefix) in prefixes.iter_mut().enumerate() {
        *prefix = input.read_vint() as usize;
        prefix_bytes[dim] = take_bytes(input, *prefix)?.to_vec();
    }
    let tag = input.read_byte();
    // the low/high cardinality paths write per-dimension actual bounds right
    // after the tag: per dimension with a suffix, min suffix bytes then max
    let skip_bounds = |input: &mut In<'_>| -> Result<()> {
        for prefix in &prefixes {
            let suffix = bytes_per_dim - prefix;
            if suffix > 0 {
                let _min = take_bytes(input, suffix)?;
                let _max = take_bytes(input, suffix)?;
            }
        }
        Ok(())
    };
    let mut values: Vec<Vec<u8>> = Vec::with_capacity(count);
    let prefix_len_sum: usize = prefixes.iter().sum();
    match tag {
        0xFF if prefix_len_sum == packed_len => {
            // every byte is a shared prefix: one value, count times
            let mut value = Vec::with_capacity(packed_len);
            for bytes in &prefix_bytes {
                value.extend_from_slice(bytes);
            }
            values.resize(count, value);
        }
        0xFE => {
            // low cardinality: actual bounds, then vInt run length +
            // per-dimension suffix bytes per distinct value
            skip_bounds(input)?;
            while values.len() < count {
                let run = input.read_vint() as usize;
                // per distinct value: each dimension's prefix bytes then its
                // suffix bytes — prefix bytes occupy the FRONT of each slice
                let mut value = Vec::with_capacity(packed_len);
                for (dim, prefix) in prefixes.iter().enumerate() {
                    value.extend_from_slice(&prefix_bytes[dim][..*prefix]);
                    value.extend_from_slice(take_bytes(input, bytes_per_dim - prefix)?);
                }
                let run = run.min(count - values.len());
                values.resize(values.len() + run, value);
            }
        }
        sorted_dim if (sorted_dim as usize) < num_dims => {
            // high cardinality: (group byte, run length) pairs on the sort
            // dimension's first non-prefix byte; per point the per-dimension
            // suffixes with the sort dimension's group byte re-inserted after
            // its (unshifted) prefix bytes
            let sd = sorted_dim as usize;
            let mut cpl = prefixes.clone();
            cpl[sd] += 1;
            skip_bounds(input)?;
            while values.len() < count {
                let group = input.read_byte();
                let run = usize::from(input.read_byte()).min(count - values.len());
                for _ in 0..run {
                    // each dimension: prefix bytes, then (sort dimension) the
                    // group byte, then the suffix bytes after it
                    let mut value = Vec::with_capacity(packed_len);
                    for dim in 0..num_dims {
                        value.extend_from_slice(&prefix_bytes[dim][..prefixes[dim]]);
                        if dim == sd {
                            value.push(group);
                        }
                        value.extend_from_slice(take_bytes(input, bytes_per_dim - cpl[dim])?);
                    }
                    values.push(value);
                }
            }
        }
        other => return Err(corrupt(format!(".kdd: leaf value tag {other}"))),
    }
    for (value, doc) in values.into_iter().zip(docs) {
        points.push((value, doc));
    }
    let min = points
        .get(points.len() - count)
        .map(|(v, _)| v.clone())
        .unwrap_or_default();
    let max = points.last().map(|(v, _)| v.clone()).unwrap_or_default();
    Ok(LeafCell {
        min,
        max,
        rows: points.len() - count..points.len(),
    })
}

/// The lower bound's half of `in_bounds`.
const fn in_lower_bound(value: u64, lower: &Bound<u64>) -> bool {
    match lower {
        Bound::Unbounded => true,
        Bound::Included(v) => value >= *v,
        Bound::Excluded(v) => value > *v,
    }
}

/// The upper bound's half of `in_bounds`.
const fn in_upper_bound(value: u64, upper: &Bound<u64>) -> bool {
    match upper {
        Bound::Unbounded => true,
        Bound::Included(v) => value <= *v,
        Bound::Excluded(v) => value < *v,
    }
}

/// Whether the bounds cover the field's entire `[min, max]` span.
const fn bounds_cover_field(lower: &Bound<u64>, upper: &Bound<u64>, min: u64, max: u64) -> bool {
    let low_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(v) => *v <= min,
        Bound::Excluded(v) => *v < min,
    };
    let high_ok = match upper {
        Bound::Unbounded => true,
        Bound::Included(v) => *v >= max,
        Bound::Excluded(v) => *v > max,
    };
    low_ok && high_ok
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
                docs[i] = (packed & 0x1F_FFFF) as u32;
                docs[i + 1] = ((packed >> 21) & 0x1F_FFFF) as u32;
                docs[i + 2] = ((packed >> 42) & 0x1F_FFFF) as u32;
                i += 3;
            }
            while i < count {
                let doc =
                    u32::from(input.read_short() as u16) | (u32::from(input.read_byte()) << 16);
                docs[i] = doc;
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

#[cfg(test)]
mod nd_tests {
    use crate::analysis::WhitespaceAnalyzer;
    use crate::index::OpenMode;
    use crate::{Document, Field, IndexWriter, IndexWriterConfig};

    const DOCS: u64 = 600;

    fn point_of(i: u64) -> [i64; 2] {
        [
            i64::try_from((i * 7) % 5000).unwrap_or(0),
            i64::try_from((i * 13) % 5000).unwrap_or(0),
        ]
    }

    fn build(dir: &std::path::Path, segments: usize) {
        let w = IndexWriter::open(
            dir,
            IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
        )
        .unwrap();
        for i in 0..DOCS {
            let mut doc = Document::new().with(Field::point_i64_nd("pt", &point_of(i)));
            if i % 10 == 0 {
                // multi-valued: the swapped pair
                doc = doc.with(Field::point_i64_nd("pt", &[point_of(i)[1], point_of(i)[0]]));
            }
            w.add_document(&doc).unwrap();
            if (i + 1) % (DOCS / u64::try_from(segments).unwrap_or(1)) == 0 {
                w.commit().unwrap();
            }
        }
        w.commit().unwrap();
        w.close().unwrap();
    }

    fn expected_in_box(lo: [i64; 2], hi: [i64; 2]) -> Vec<u32> {
        let mut docs = Vec::new();
        for i in 0..DOCS {
            let mut pts = vec![point_of(i)];
            if i % 10 == 0 {
                pts.push([point_of(i)[1], point_of(i)[0]]);
            }
            if pts
                .iter()
                .any(|p| p[0] >= lo[0] && p[0] <= hi[0] && p[1] >= lo[1] && p[1] <= hi[1])
            {
                docs.push(u32::try_from(i).unwrap_or(u32::MAX));
            }
        }
        docs
    }

    #[test]
    fn nd_points_reopen_decode_and_box_count() {
        let dir = tempfile::tempdir().unwrap();
        build(dir.path(), 3);
        let r = crate::DirectoryReader::open(dir.path()).unwrap();
        assert_eq!(r.segments().len(), 3);
        let mut total_points = 0u64;
        let mut total_docs = 0u32;
        for seg in r.segments() {
            let points = seg.points_nd_for_test();
            let field = points.values().next().expect("the nd field decodes");
            assert_eq!(field.num_dims, 2);
            assert_eq!(field.bytes_per_dim, 8);
            assert_eq!(field.cells.len(), field.points.len().div_ceil(512));
            total_points += field.count;
            total_docs += field.num_docs;
            // the packed min/max are the PER-DIMENSION componentwise bounds
            // (Lucene's semantics), not rows: verify each dimension's slice
            let bpd = field.bytes_per_dim;
            let dims = usize::try_from(field.num_dims).unwrap_or(0);
            for d in 0..dims {
                let off = d * bpd;
                let end = off + bpd;
                let min_slice = field
                    .points
                    .iter()
                    .map(|(v, _)| &v[off..end])
                    .min()
                    .unwrap();
                let max_slice = field
                    .points
                    .iter()
                    .map(|(v, _)| &v[off..end])
                    .max()
                    .unwrap();
                assert_eq!(min_slice, &field.min_packed[off..end], "dim {d} min");
                assert_eq!(max_slice, &field.max_packed[off..end], "dim {d} max");
            }
        }
        assert_eq!(total_points, DOCS + DOCS / 10);
        assert_eq!(total_docs, u32::try_from(DOCS).unwrap_or(u32::MAX));

        // box queries against the first segment's field: exact sets including
        // whole-cell shortcuts and multi-valued documents
        let seg = r.segments().first().unwrap().clone();
        let points = seg.points_nd_for_test();
        let field = points.values().next().unwrap();
        for (lo, hi) in [
            ([0i64, 0], [1000, 1000]),
            ([2000, 3000], [2500, 3500]),
            ([4990, 4990], [5000, 5000]),
            ([0, 0], [4999, 4999]),
            ([900, 900], [999, 999]),
        ] {
            let want = expected_in_box(lo, hi)
                .into_iter()
                .filter(|&d| d < seg.max_doc())
                .collect::<Vec<_>>();
            let got = field.box_docs(&[lo[0], lo[1]], &[hi[0], hi[1]]);
            assert_eq!(got, want, "box {lo:?}..{hi:?}");
        }
    }

    /// The crate-side box query over the flushed N-dim field: result sets and
    /// counts equal the corpus expectations (Lucene's `LongPoint.newRangeQuery`
    /// semantics — the Java read gate verifies the same sets against real
    /// Lucene on this corpus).
    #[test]
    fn point_box_query_matches_expected_sets() {
        let dir = tempfile::tempdir().unwrap();
        build(dir.path(), 3);
        let r = crate::DirectoryReader::open(dir.path()).unwrap();
        let s = crate::IndexSearcher::new(r);
        for (lo, hi) in [
            ([0i64, 0], [1000, 1000]),
            ([2000, 3000], [2500, 3500]),
            ([0, 0], [4999, 4999]),
            ([900, 900], [999, 999]),
            ([4500, 500], [5000, 510]),
        ] {
            let q = crate::Query::point_box("pt", &lo, &hi);
            let want = expected_in_box(lo, hi);
            let hits = s.search(&q, 10_000).unwrap();
            let mut got: Vec<u32> = hits.score_docs.iter().map(|h| h.doc).collect();
            got.sort_unstable();
            assert_eq!(got, want, "box {lo:?}..{hi:?}");
            assert_eq!(
                s.count(&q).unwrap(),
                u64::try_from(want.len()).unwrap_or(u64::MAX),
                "count box {lo:?}..{hi:?}"
            );
        }
    }

    /// Geo points (`LatLonPoint` encoding, 4-byte dimensions): flush, reopen and
    /// box queries with the ceil/floor quantization convention, including a
    /// date-line-crossing box.
    #[test]
    fn lat_lon_points_flush_box_queries() {
        let dir = tempfile::tempdir().unwrap();
        let w = crate::IndexWriter::open(
            dir.path(),
            crate::IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
        )
        .unwrap();
        // (lat, lon) sample across the globe, including exact pole/line values
        let samples: [(f64, f64); 12] = [
            (0.0, 0.0),
            (41.8919, 12.5113),   // Rome
            (-33.8688, 151.2093), // Sydney
            (35.6762, 139.6503),  // Tokyo
            (55.7558, 37.6173),   // Moscow
            (-22.9068, -43.1729), // Rio
            (64.1466, -21.9426),  // Reykjavik
            (89.999_999_9, 179.999_999_9),
            (-89.0, -179.5),
            (10.0, 179.0),
            (-10.0, -179.0),
            (45.0, 90.0),
        ];
        for (lat, lon) in &samples {
            w.add_document(&crate::Document::new().with(crate::Field::lat_lon("loc", *lat, *lon)))
                .unwrap();
        }
        w.commit().unwrap();
        w.close().unwrap();
        let r = crate::DirectoryReader::open(dir.path()).unwrap();
        let s = crate::IndexSearcher::new(r);

        let hits_of = |q: &crate::Query| -> Vec<u32> {
            let mut docs: Vec<u32> = s
                .search(q, 100)
                .unwrap()
                .score_docs
                .iter()
                .map(|h| h.doc)
                .collect();
            docs.sort_unstable();
            docs
        };

        // Europe-ish box: Rome (12.5E) + Moscow (37.6E)
        let got = hits_of(&crate::Query::lat_lon_box("loc", 30.0, 60.0, 10.0, 45.0));
        assert_eq!(got, vec![1, 4], "europe box");
        // a box whose minimum is a document's exact coordinate excludes that
        // document: the minimum quantizes through CEIL, so the lower bound
        // sits one cell above the doc's floor-encoded value (verified against
        // real Lucene's newBoxQuery construction — its own toString shows the
        // dequantized minimum at 41.89190003, one cell above)
        let got = hits_of(&crate::Query::lat_lon_box(
            "loc", 41.8919, 41.892, 12.5113, 12.512,
        ));
        assert!(got.is_empty(), "edge-exclusive box: {got:?}");
        // nudging BOTH minima below Rome's cell includes it (each dimension's
        // ceil must clear the doc's floor-encoded value)
        let got = hits_of(&crate::Query::lat_lon_box(
            "loc", 41.89189, 41.892, 12.51129, 12.512,
        ));
        assert_eq!(got, vec![1], "box nudged below the cell edges");
        // no docs in the south pacific here
        let got = hits_of(&crate::Query::lat_lon_box(
            "loc", -50.0, -20.0, 170.0, 180.0,
        ));
        assert_eq!(got, Vec::<u32>::new(), "south pacific");
        // date-line crossing: docs on BOTH sides (179 and -179)
        let got = hits_of(&crate::Query::lat_lon_box(
            "loc", -12.0, 12.0, 178.0, -178.0,
        ));
        assert_eq!(got, vec![9, 10], "date-line box");
        // lat = 90 as the minimum can never match
        let got = hits_of(&crate::Query::lat_lon_box("loc", 90.0, 91.0, 0.0, 1.0));
        assert_eq!(got, Vec::<u32>::new(), "pole minimum");
    }

    /// Distance queries over the geo corpus: result sets computed by the same
    /// quantized haversin predicate Lucene applies (the Java gate then verifies
    /// those sets against real Lucene's newDistanceQuery).
    #[test]
    fn lat_lon_distance_queries() {
        let dir = tempfile::tempdir().unwrap();
        let w = crate::IndexWriter::open(
            dir.path(),
            crate::IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
        )
        .unwrap();
        // reuse the gate corpus shapes: deterministic spread + extremes
        let samples: [(f64, f64); 12] = [
            (0.0, 0.0),
            (41.8919, 12.5113),
            (-33.8688, 151.2093),
            (35.6762, 139.6503),
            (55.7558, 37.6173),
            (-22.9068, -43.1729),
            (64.1466, -21.9426),
            (89.999_999_9, 179.999_999_9),
            (-89.0, -179.5),
            (10.0, 179.0),
            (-10.0, -179.0),
            (45.0, 90.0),
        ];
        for (lat, lon) in &samples {
            w.add_document(&crate::Document::new().with(crate::Field::lat_lon("loc", *lat, *lon)))
                .unwrap();
        }
        w.commit().unwrap();
        w.close().unwrap();
        let r = crate::DirectoryReader::open(dir.path()).unwrap();
        let s = crate::IndexSearcher::new(r);

        // Rome-centered: 1000 km reaches nothing else (Geneva is ~700km away —
        // none indexed); 8000 km reaches Moscow, Reykjavik, the zero point
        let near = s
            .count(&crate::Query::lat_lon_distance(
                "loc",
                41.8919,
                12.5113,
                1_000_000.0,
            ))
            .unwrap();
        assert_eq!(near, 1, "1km radius around Rome");
        let mid = s
            .search(
                &crate::Query::lat_lon_distance("loc", 41.8919, 12.5113, 8_000_000.0),
                100,
            )
            .unwrap();
        let mut docs: Vec<u32> = mid.score_docs.iter().map(|h| h.doc).collect();
        docs.sort_unstable();
        // the 8000km ring around Rome: Rome itself, the zero point (~1180 km),
        // Moscow (~2370 km), Reykjavik (~3260 km), (45, 90) (~4100 km), and
        // (89N, 180E) (~4700 km); Tokyo (~9870 km) and Sydney stay outside
        assert_eq!(docs, vec![0, 1, 4, 6, 7, 11], "8000km ring around Rome");
        // antipodal sanity: a huge radius reaches everything
        let all = s
            .count(&crate::Query::lat_lon_distance(
                "loc",
                0.0,
                0.0,
                20_016_000.0,
            ))
            .unwrap();
        assert_eq!(all, 12);
    }

    /// Merges re-partition the packed rows: after a forced merge the single
    /// segment answers the same boxes with the same document ids.
    #[test]
    fn nd_points_merge_preserves_boxes() {
        let dir = tempfile::tempdir().unwrap();
        build(dir.path(), 3);
        let w = IndexWriter::open(
            dir.path(),
            IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::CreateOrAppend),
        )
        .unwrap();
        w.force_merge(1).unwrap();
        w.commit().unwrap();
        w.close().unwrap();
        let r = crate::DirectoryReader::open(dir.path()).unwrap();
        assert_eq!(r.segments().len(), 1);
        let seg = r.segments().first().unwrap().clone();
        let points = seg.points_nd_for_test();
        let field = points.values().next().unwrap();
        assert_eq!(field.count, DOCS + DOCS / 10);
        assert_eq!(field.num_docs, u32::try_from(DOCS).unwrap_or(u32::MAX));
        for (lo, hi) in [([0i64, 0], [1000, 1000]), ([2000, 3000], [2500, 3500])] {
            let got = field.box_docs(&[lo[0], lo[1]], &[hi[0], hi[1]]);
            let want = expected_in_box(lo, hi);
            assert_eq!(got, want, "box {lo:?}..{hi:?} after merge");
        }
    }
}

#[cfg(test)]
mod count_range_tests {
    use super::*;

    fn field(pairs: &[(u64, u32)], num_docs: u32) -> PointsField {
        let mut points = pairs.to_vec();
        points.sort_unstable();
        PointsField {
            count: u64::try_from(points.len()).unwrap_or(u64::MAX),
            num_docs,
            min: points.first().map_or(0, |(v, _)| *v),
            max: points.last().map_or(0, |(v, _)| *v),
            points,
        }
    }

    fn band(lo: u64, hi: u64) -> (Bound<u64>, Bound<u64>) {
        (Bound::Included(lo), Bound::Included(hi))
    }

    #[test]
    fn single_valued_counts_the_slice_without_dedup() {
        let f = field(&[(10, 0), (20, 1), (30, 2), (40, 3), (50, 4)], 5);
        let (lo, hi) = band(20, 40);
        assert_eq!(f.count_range(&lo, &hi), 3);
        // an open bound excludes its edge value
        let (lo, hi) = (Bound::Excluded(20), Bound::Included(40));
        assert_eq!(f.count_range(&lo, &hi), 2);
        // an empty band is zero
        let (lo, hi) = band(21, 22);
        assert_eq!(f.count_range(&lo, &hi), 0);
    }

    #[test]
    fn multi_valued_dedups_documents() {
        // doc 0 carries two in-band values: the count is documents, not points
        let f = field(&[(20, 0), (22, 0), (30, 1), (40, 2)], 3);
        let (lo, hi) = band(20, 40);
        assert_eq!(f.count_range(&lo, &hi), 3);
    }

    #[test]
    fn field_covering_bounds_take_the_metadata_count() {
        let f = field(&[(10, 0), (20, 1), (30, 2)], 3);
        let (lo, hi) = band(0, 100);
        assert_eq!(f.count_range(&lo, &hi), 3);
    }

    #[test]
    fn sparse_fields_count_only_docs_with_points() {
        // 2 docs of a 5-doc segment carry points; max_doc is irrelevant here
        let f = field(&[(7, 2), (9, 4)], 2);
        let (lo, hi) = band(8, 100);
        assert_eq!(f.count_range(&lo, &hi), 1);
    }
}
