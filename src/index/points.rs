//! Indexed numeric points (Lucene's BKD points, 1-dimensional): one sorted leaf-block
//! file per segment for exact and range filtering without doc values.
//!
//! Format v1 (`.pts`): per field, the points sorted by value then doc, in leaf blocks of
//! 512. Values are order-preserving sortable `u64` bits ([`sortable_i64`] /
//! [`sortable_f64_bits`]) compressed with the packed sequences the doc values use;
//! document IDs are zigzag deltas against the previous point within the leaf, anchored by
//! the leaf table (first value and first document of each leaf). A range intersection
//! binary-searches the leaf table and decodes only the leaves that can overlap.
//!
//! Bit-level kernels sit on the range hot path, so the numeric lints are relaxed here
//! (as in `doc_values.rs`); reader-side parsing bounds-checks and reports [`corrupt`].
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless
)]

use crate::codec::store::Out;
use crate::document::{DocValuesType, FieldValue};
use crate::error::{Result, corrupt};
use crate::index::codec_util::{
    FOOTER_LEN, check_header, verify_checksum, write_footer, write_header,
};
use crate::index::doc_values::{
    SeqLayout, encode_seq, parse_seq, seq_get, sortable_f64_bits, sortable_i64,
};
use crate::index::field_infos::FieldInfos;
use crate::num::{u32_from, usize_from};
use std::collections::BTreeMap;
use std::ops::Bound;

const CODEC: &str = "LuceneRsPoints";
/// Points per leaf block.
const LEAF: u32 = 512;

/// One point to index: order-preserving value bits and the document.
#[derive(Clone, Debug)]
pub struct Point {
    pub value: u64,
    pub doc: u32,
}

/// Writer-side accumulation per field number.
pub type PointFields = BTreeMap<u32, Vec<Point>>;

/// Sortable bits of a numeric point value (rejects NaN doubles and non-numeric values).
pub const fn point_bits(kind: DocValuesType, v: &FieldValue) -> Option<u64> {
    match (kind, v) {
        (DocValuesType::I64, FieldValue::I64(x)) => Some(sortable_i64(*x)),
        (DocValuesType::F64, FieldValue::F64(x)) if x.is_finite() => {
            Some(sortable_f64_bits(x.to_bits()))
        }
        _ => None,
    }
}

/// A parsed field layout: byte ranges into the mapped `.pts`, validated at open.
#[derive(Clone, Debug)]
pub struct PointsLayout {
    n_points: u32,
    /// Every document carries at most one point (counts read straight from leaf tables).
    single_valued: bool,
    /// First sortable value of each leaf (u64 per leaf).
    leaf_values: std::ops::Range<usize>,
    /// First document of each leaf (u32 per leaf).
    leaf_docs: std::ops::Range<usize>,
    values: SeqLayout,
    docs: SeqLayout,
}

/// All parsed point fields of one segment.
pub struct ParsedPoints {
    pub(crate) fields: BTreeMap<u32, PointsLayout>,
}

/// Encodes all point fields (the caller writes the file footer).
pub fn encode(fields: &PointFields, max_doc: u32) -> Result<Vec<u8>> {
    let mut out = Out::new();
    write_header(&mut out, CODEC, 1);
    out.write_int(u32_from(fields.len(), "point fields")?);
    out.write_int(max_doc);
    for (&number, points) in fields {
        let n = u32_from(points.len(), "points")?;
        out.write_int(number);
        out.write_bytes(&n.to_le_bytes());
        let leaves = ceil_div(points.len(), usize_from(LEAF));
        out.write_bytes(
            &u32::try_from(leaves)
                .map_err(|_| corrupt("too many point leaves"))?
                .to_le_bytes(),
        );
        let mut distinct_docs: Vec<u32> = points.iter().map(|p| p.doc).collect();
        distinct_docs.sort_unstable();
        distinct_docs.dedup();
        let single_valued = distinct_docs.len() == points.len();
        out.write_byte(u8::from(single_valued));
        let mut sorted = points.clone();
        sorted.sort_unstable_by(|a, b| a.value.cmp(&b.value).then(a.doc.cmp(&b.doc)));
        // Leaf table: two arrays — the first sortable value of each leaf, then the first
        // document of each leaf (matching the parser).
        let values_pos = out.len();
        out.buf.resize(out.buf.len() + 8 * leaves, 0);
        let docs_pos = out.len();
        out.buf.resize(out.buf.len() + 4 * leaves, 0);
        let mut values: Vec<u64> = Vec::with_capacity(sorted.len());
        let mut deltas: Vec<u64> = Vec::with_capacity(sorted.len());
        for (leaf, chunk) in sorted.chunks(usize_from(LEAF)).enumerate() {
            let Some(first) = chunk.first() else {
                continue;
            };
            out.buf[values_pos + 8 * leaf..values_pos + 8 * leaf + 8]
                .copy_from_slice(&first.value.to_le_bytes());
            out.buf[docs_pos + 4 * leaf..docs_pos + 4 * leaf + 4]
                .copy_from_slice(&first.doc.to_le_bytes());
            values.push(first.value);
            deltas.push(0);
            let mut prev_doc = first.doc;
            for point in chunk.iter().skip(1) {
                values.push(point.value);
                deltas.push(zigzag(i64::from(point.doc) - i64::from(prev_doc)));
                prev_doc = point.doc;
            }
        }
        encode_seq(&mut out, &values)?;
        encode_seq(&mut out, &deltas)?;
    }
    write_footer(&mut out);
    Ok(out.buf)
}

/// Parses the point table of a `.pts` file, validating every byte range against `data`.
pub fn parse(data: &[u8], fields: &FieldInfos) -> Result<ParsedPoints> {
    verify_checksum(data, ".pts")?;
    let start = check_header(data, CODEC, 1, ".pts")?;
    let end = data.len().saturating_sub(FOOTER_LEN);
    if start > end {
        return Err(corrupt("truncated points"));
    }
    let mut pos = start;
    let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
        let bytes = data
            .get(*pos..pos.saturating_add(n))
            .ok_or_else(|| corrupt("truncated points"))?;
        *pos += n;
        Ok(bytes)
    };
    let u32_at = |bytes: &[u8]| -> Result<u32> {
        Ok(u32::from_le_bytes(
            bytes.try_into().map_err(|_| corrupt("truncated points"))?,
        ))
    };
    let count = u32_at(take(&mut pos, 4)?)?;
    let _max_doc = u32_at(take(&mut pos, 4)?)?;
    let mut fields_out = BTreeMap::new();
    for _ in 0..count {
        let number = u32_at(take(&mut pos, 4)?)?;
        let n_points = u32_at(take(&mut pos, 4)?)?;
        let leaves = usize_from(u32_at(take(&mut pos, 4)?)?);
        let single_valued_byte = take(&mut pos, 1)?[0];
        if fields
            .by_number(number)
            .and_then(|f| f.point_kind)
            .is_none()
        {
            return Err(corrupt("unknown point field"));
        }
        if leaves != ceil_div(usize_from(n_points), usize_from(LEAF)) {
            return Err(corrupt("point leaf count mismatch"));
        }
        let leaf_values = pos..pos + 8 * leaves;
        take(&mut pos, 8 * leaves)?;
        let leaf_docs = pos..pos + 4 * leaves;
        take(&mut pos, 4 * leaves)?;
        let values = parse_seq(data, &mut pos, end)?;
        if values.n != n_points {
            return Err(corrupt("point values length mismatch"));
        }
        let docs = parse_seq(data, &mut pos, end)?;
        if docs.n != n_points {
            return Err(corrupt("point docs length mismatch"));
        }
        let layout = PointsLayout {
            n_points,
            single_valued: single_valued_byte == 1,
            leaf_values,
            leaf_docs,
            values,
            docs,
        };
        if fields_out.insert(number, layout).is_some() {
            return Err(corrupt("duplicate point field"));
        }
    }
    if pos != end {
        return Err(corrupt("trailing points"));
    }
    Ok(ParsedPoints { fields: fields_out })
}

/// A parsed point field plus the mapped bytes it points into.
pub struct PointsView<'a> {
    layout: &'a PointsLayout,
    data: &'a [u8],
}

impl<'a> PointsView<'a> {
    pub(crate) const fn new(layout: &'a PointsLayout, data: &'a [u8]) -> Self {
        Self { layout, data }
    }

    /// Document IDs with at least one point inside the bounds, ascending, deduplicated.
    /// Leaves outside the value bounds are skipped without decoding; `Bound` values are
    /// sortable bits (see [`point_bits`]).
    pub fn range_docs(&self, lower: &Bound<u64>, upper: &Bound<u64>) -> Vec<u32> {
        if self.layout.n_points == 0 {
            return Vec::new();
        }
        let leaves = ceil_div(usize_from(self.layout.n_points), usize_from(LEAF));
        // Leaf first values ascend, so the candidate leaves form one contiguous run.
        // The first candidate leaf may begin below the range and still contain in-range
        // points, so step back one leaf from the partition point.
        let start = match lower {
            Bound::Unbounded => 0,
            Bound::Included(v) => self.first_leaf_ge(*v).saturating_sub(1),
            Bound::Excluded(v) => {
                let Some(next) = v.checked_add(1) else {
                    return Vec::new();
                };
                self.first_leaf_ge(next).saturating_sub(1)
            }
        };
        let mut docs: Vec<u32> = Vec::new();
        for leaf in start..leaves {
            let Some(leaf_first) = read_u64(self.data, self.layout.leaf_values.start + 8 * leaf)
            else {
                break;
            };
            if match upper {
                Bound::Unbounded => false,
                Bound::Included(u) => leaf_first > *u,
                Bound::Excluded(u) => leaf_first >= *u,
            } {
                break; // this leaf and every later one start above the range
            }
            let base = leaf * usize_from(LEAF);
            let in_leaf = usize::min(
                usize_from(self.layout.n_points).saturating_sub(base),
                usize_from(LEAF),
            );
            let mut doc = read_u32(self.data, self.layout.leaf_docs.start + 4 * leaf).unwrap_or(0);
            for k in 0..in_leaf {
                let at = base + k;
                let at_u32 = u32::try_from(at).unwrap_or(u32::MAX);
                let value = if k == 0 {
                    leaf_first
                } else {
                    seq_get(self.data, &self.layout.values, at_u32).unwrap_or(leaf_first)
                };
                if k > 0 {
                    let delta =
                        unzigzag(seq_get(self.data, &self.layout.docs, at_u32).unwrap_or(0));
                    doc = (i64::from(doc).wrapping_add(delta)) as u32;
                }
                let in_range = match lower {
                    Bound::Unbounded => true,
                    Bound::Included(v) => value >= *v,
                    Bound::Excluded(v) => value > *v,
                } && match upper {
                    Bound::Unbounded => true,
                    Bound::Included(v) => value <= *v,
                    Bound::Excluded(v) => value < *v,
                };
                if in_range {
                    docs.push(doc);
                }
            }
        }
        docs.sort_unstable();
        docs.dedup();
        docs
    }

    /// First leaf whose first value is >= `v`.
    fn first_leaf_ge(&self, v: u64) -> usize {
        let leaves = ceil_div(usize_from(self.layout.n_points), usize_from(LEAF));
        let mut lo = 0usize;
        let mut hi = leaves;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let first = read_u64(self.data, self.layout.leaf_values.start + 8 * mid).unwrap_or(0);
            if first < v {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Number of distinct documents with a point inside the bounds. Single-valued fields
    /// sum whole-in-range leaf counts in O(leaves in range); multi-valued fields decode
    /// the overlapping leaves sequentially and count doc transitions (no allocation).
    pub fn count_range(&self, lower: &Bound<u64>, upper: &Bound<u64>) -> u64 {
        if self.layout.n_points == 0 {
            return 0;
        }
        let leaves = ceil_div(usize_from(self.layout.n_points), usize_from(LEAF));
        let start = self.first_candidate_leaf(lower);
        let first_over = self.first_leaf_over(start, upper);
        if self.layout.single_valued {
            self.count_single_valued(start, first_over, leaves, lower, upper)
        } else {
            self.count_multi_valued(lower, upper)
        }
    }

    /// First leaf that may contain a point at or after `lower`.
    fn first_candidate_leaf(&self, lower: &Bound<u64>) -> usize {
        match lower {
            Bound::Unbounded => 0,
            Bound::Included(v) => self.first_leaf_ge(*v).saturating_sub(1),
            Bound::Excluded(v) => {
                let Some(next) = v.checked_add(1) else {
                    return ceil_div(usize_from(self.layout.n_points), usize_from(LEAF));
                };
                self.first_leaf_ge(next).saturating_sub(1)
            }
        }
    }

    /// First leaf whose first value is past `upper` (whole leaves from there are out).
    fn first_leaf_over(&self, start: usize, upper: &Bound<u64>) -> usize {
        let leaves = ceil_div(usize_from(self.layout.n_points), usize_from(LEAF));
        let strict = matches!(upper, Bound::Excluded(_));
        let bound = match upper {
            Bound::Included(u) | Bound::Excluded(u) => *u,
            Bound::Unbounded => u64::MAX,
        };
        let mut lo = start;
        let mut hi = leaves;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let first = read_u64(self.data, self.layout.leaf_values.start + 8 * mid).unwrap_or(0);
            let past = if strict {
                first >= bound
            } else {
                first > bound
            };
            if past {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    /// Single-valued: whole-in-range leaves contribute exactly their point count; only
    /// the (at most two) boundary leaves need a per-point pass.
    fn count_single_valued(
        &self,
        start: usize,
        first_over: usize,
        leaves: usize,
        lower: &Bound<u64>,
        upper: &Bound<u64>,
    ) -> u64 {
        let mut total = 0u64;
        for leaf in start..first_over.min(leaves) {
            let base = leaf * usize_from(LEAF);
            let in_leaf = usize::min(
                usize_from(self.layout.n_points).saturating_sub(base),
                usize_from(LEAF),
            );
            let first_value =
                read_u64(self.data, self.layout.leaf_values.start + 8 * leaf).unwrap_or(0);
            let last_value = if in_leaf == usize_from(LEAF) {
                seq_get(
                    self.data,
                    &self.layout.values,
                    u32::try_from(base + in_leaf - 1).unwrap_or(u32::MAX),
                )
                .unwrap_or(first_value)
            } else {
                first_value
            };
            let fully_in = range_covers(first_value, last_value, lower, upper);
            if fully_in {
                total += in_leaf as u64;
            } else {
                total += u64::from(self.count_leaf_partial(leaf, lower, upper));
            }
        }
        total
    }

    /// Multi-valued: doc transitions in the (value, doc)-sorted stream are not adjacent,
    /// so transition counting would double-count; decode the exact doc set instead.
    fn count_multi_valued(&self, lower: &Bound<u64>, upper: &Bound<u64>) -> u64 {
        u64::try_from(self.range_docs(lower, upper).len()).unwrap_or(u64::MAX)
    }

    /// Distinct docs in one (partially-in-range) leaf.
    fn count_leaf_partial(&self, leaf: usize, lower: &Bound<u64>, upper: &Bound<u64>) -> u32 {
        let base = leaf * usize_from(LEAF);
        let in_leaf = usize::min(
            usize_from(self.layout.n_points).saturating_sub(base),
            usize_from(LEAF),
        );
        let first_value =
            read_u64(self.data, self.layout.leaf_values.start + 8 * leaf).unwrap_or(0);
        let mut doc = read_u32(self.data, self.layout.leaf_docs.start + 4 * leaf).unwrap_or(0);
        let mut count = 0u32;
        let mut prev: Option<u32> = None;
        for k in 0..in_leaf {
            let at_u32 = u32::try_from(base + k).unwrap_or(u32::MAX);
            let value = if k == 0 {
                first_value
            } else {
                seq_get(self.data, &self.layout.values, at_u32).unwrap_or(first_value)
            };
            if k > 0 {
                let delta = unzigzag(seq_get(self.data, &self.layout.docs, at_u32).unwrap_or(0));
                doc = (i64::from(doc).wrapping_add(delta)) as u32;
            }
            let in_range = match lower {
                Bound::Unbounded => true,
                Bound::Included(v) => value >= *v,
                Bound::Excluded(v) => value > *v,
            } && match upper {
                Bound::Unbounded => true,
                Bound::Included(v) => value <= *v,
                Bound::Excluded(v) => value < *v,
            };
            if in_range && prev != Some(doc) {
                count += 1;
                prev = Some(doc);
            }
        }
        count
    }

    /// Per-document point values (ascending within each document), for merges.
    pub fn rows(&self, max_doc: u32) -> Vec<Vec<u64>> {
        let mut rows: Vec<Vec<u64>> = vec![Vec::new(); usize_from(max_doc)];
        let total = usize_from(self.layout.n_points);
        let mut doc = 0u32;
        let mut value = 0u64;
        for k in 0..total {
            let leaf = k / usize_from(LEAF);
            let k_in_leaf = k % usize_from(LEAF);
            let k_u32 = u32::try_from(k).unwrap_or(u32::MAX);
            if k_in_leaf == 0 {
                // each leaf restarts the chain from its table entry
                doc = read_u32(self.data, self.layout.leaf_docs.start + 4 * leaf).unwrap_or(0);
                value = read_u64(self.data, self.layout.leaf_values.start + 8 * leaf).unwrap_or(0);
            } else {
                let delta = unzigzag(seq_get(self.data, &self.layout.docs, k_u32).unwrap_or(0));
                doc = (i64::from(doc).wrapping_add(delta)) as u32;
                value = seq_get(self.data, &self.layout.values, k_u32).unwrap_or(value);
            }
            if let Some(row) = rows.get_mut(usize_from(doc)) {
                row.push(value);
            }
        }
        rows
    }
}

/// Whether a fully-sorted leaf span `[first, last]` lies entirely inside the bounds.
const fn range_covers(first: u64, last: u64, lower: &Bound<u64>, upper: &Bound<u64>) -> bool {
    let lo_ok = match lower {
        Bound::Included(lo) => first >= *lo,
        Bound::Excluded(lo) => first > *lo,
        Bound::Unbounded => true,
    };
    let hi_ok = match upper {
        Bound::Included(hi) => last <= *hi,
        Bound::Excluded(hi) => last < *hi,
        Bound::Unbounded => true,
    };
    lo_ok && hi_ok
}

const fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

const fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

const fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

fn read_u32(data: &[u8], pos: usize) -> Option<u32> {
    let bytes = data.get(pos..pos.saturating_add(4))?;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

fn read_u64(data: &[u8], pos: usize) -> Option<u64> {
    let bytes = data.get(pos..pos.saturating_add(8))?;
    Some(u64::from_le_bytes(bytes.try_into().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field_infos() -> FieldInfos {
        let mut fields = FieldInfos::default();
        fields
            .insert(crate::index::field_infos::FieldInfo {
                doc_values: None,
                name: "p".into(),
                number: 0,
                index_options: crate::IndexOptions::None,
                has_norms: false,
                point_kind: Some(DocValuesType::I64),
                vector: None,
                dv_multi: false,
            })
            .unwrap();
        fields
    }

    #[test]
    fn leaf_with_descending_docs() {
        // Doc 1 carries i64::MIN (sortable 0), doc 0 carries 7 (sortable 0x8000..07):
        // the leaf's first point is doc 1, and the delta chain must walk back to doc 0.
        let mut fields = PointFields::new();
        fields.insert(
            0,
            vec![
                Point {
                    value: sortable_i64(7),
                    doc: 0,
                },
                Point {
                    value: sortable_i64(i64::MIN),
                    doc: 1,
                },
            ],
        );
        let bytes = encode(&fields, 2).unwrap();
        let parsed = parse(&bytes, &field_infos()).unwrap();
        let view = PointsView::new(parsed.fields.get(&0).unwrap(), &bytes);
        let all = view.range_docs(&Bound::Included(0), &Bound::Included(u64::MAX));
        assert_eq!(all, vec![0, 1]);
        let rows = view.rows(2);
        assert_eq!(
            rows,
            vec![vec![sortable_i64(7)], vec![sortable_i64(i64::MIN)]]
        );
    }
}

#[cfg(test)]
mod narrow_probe {
    use super::*;

    #[test]
    fn narrow_range_multi_leaf() {
        let mut fields = PointFields::new();
        let mut pts: Vec<Point> = Vec::new();
        let mut doc = 0u32;
        let mut values: Vec<i64> = Vec::new();
        // 1500 points across docs, values spread over [-100, 100]
        for k in 0..1500i64 {
            let v = (k * 7 % 201) - 100;
            pts.push(Point {
                value: sortable_i64(v),
                doc,
            });
            values.push(v);
            doc = (doc + 1) % 1000;
        }
        fields.insert(0, pts);
        let bytes = encode(&fields, 1000).unwrap();
        let mut fields_meta = FieldInfos::default();
        fields_meta
            .insert(crate::index::field_infos::FieldInfo {
                doc_values: None,
                name: "p".into(),
                number: 0,
                index_options: crate::IndexOptions::None,
                has_norms: false,
                point_kind: Some(DocValuesType::I64),
                vector: None,
                dv_multi: false,
            })
            .unwrap();
        let parsed = parse(&bytes, &fields_meta).unwrap();
        let view = PointsView::new(parsed.fields.get(&0).unwrap(), &bytes);
        let got = view.range_docs(
            &Bound::Excluded(sortable_i64(5)),
            &Bound::Excluded(sortable_i64(28)),
        );
        let want_docs: Vec<u32> = values
            .iter()
            .enumerate()
            .filter(|(_, v)| **v > 5 && **v < 28)
            .map(|(i, _)| u32::try_from(i % 1000).unwrap())
            .collect();
        let mut want_sorted = want_docs;
        want_sorted.sort_unstable();
        want_sorted.dedup();
        assert_eq!(got, want_sorted, "narrow range");
    }
}
