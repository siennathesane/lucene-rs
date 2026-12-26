////! Doc values columns: per-document values shared by search sorting and the
//! Doc values: shared value types and sort-key machinery for search sorting
//! and the Lucene doc values reader.
//!
//! Legacy text: exactly one value (the single-valued case). Sequences are compressed one of two ways:
//! a table of at most 16 distinct values with 4-bit ordinals, or blocks of 16 values
//! compressed against their block minimum (Lucene90-style forward encoding, our own bit
//! layout). Dictionary ordinals are zigzag-delta encoded against the previous ordinal, so
//! runs of nearby terms stay narrow; per-block anchors (`starts`/`bases`, or numeric
//! `flat_starts`) make any document reachable in O(count of its block). Everything is
//! byte-aligned, so readers slice the mapped file directly and never copy the column into
//! RAM; only numeric ranges keep a small sorted in-memory index.
//!
//! v1/v2 segments (single-valued tag-per-doc columns) are still read through the
//! legacy decoder into RAM at open.
//!
//! The bit-level kernels follow Lucene's `PackedInts` and sit on hot sort paths, so the
//! numeric lints are relaxed here (as in `buffer.rs`). Writers index trusted in-memory data
//! directly; reader-side parsing bounds-checks through `get` and reports errors.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless
)]

use crate::document::{DocValuesType, FieldValue};
use crate::error::{Error, Result};
use crate::num::usize_from;
use crate::search::{MissingValue, SortField, SortOrder};
use std::cmp::Ordering;
use std::collections::BTreeMap;

/// Values per compressed block (Lucene90 doc values use 16 as well).

#[derive(Clone, Debug, PartialEq)]
pub enum SortValue {
    I64(i64),
    F64(f64),
    Keyword(String),
    Binary(Vec<u8>),
}

impl SortValue {
    pub(crate) fn from_field(value: &FieldValue, kind: DocValuesType) -> Result<Self> {
        match (value, kind) {
            (FieldValue::I64(v), DocValuesType::I64) => Ok(Self::I64(*v)),
            (FieldValue::F64(v), DocValuesType::F64) if v.is_finite() => Ok(Self::F64(*v)),
            (FieldValue::Text(v), DocValuesType::Keyword) => Ok(Self::Keyword(v.clone())),
            (FieldValue::Bytes(v), DocValuesType::Binary) => Ok(Self::Binary(v.clone())),
            _ => Err(Error::IllegalArgument(
                "doc value has wrong type or is not finite".into(),
            )),
        }
    }

    /// Total order over values of one column kind (keyword order is byte order, which
    /// matches UTF-8 code-point order). Cross-kind values order by kind.
    #[must_use]
    pub fn compare(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::I64(a), Self::I64(b)) => a.cmp(b),
            (Self::F64(a), Self::F64(b)) => a.total_cmp(b),
            (Self::Keyword(a), Self::Keyword(b)) => a.as_bytes().cmp(b.as_bytes()),
            (Self::Binary(a), Self::Binary(b)) => a.cmp(b),
            _ => self.kind().cmp(&other.kind()),
        }
    }

    const fn kind(&self) -> u8 {
        match self {
            Self::I64(_) => 1,
            Self::F64(_) => 2,
            Self::Keyword(_) => 3,
            Self::Binary(_) => 4,
        }
    }
}

/// A borrowed sort key: the same ordering as [`SortValue`] without materializing
/// dictionary terms (keyword sorts compare mapped bytes in place).
#[derive(Clone, Copy, Debug)]
pub(crate) enum DvKey<'a> {
    I64(i64),
    F64(f64),
    Bytes(&'a [u8]),
}

impl DvKey<'_> {
    pub(crate) fn compare(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::I64(a), Self::I64(b)) => a.cmp(b),
            (Self::F64(a), Self::F64(b)) => a.total_cmp(b),
            (Self::Bytes(a), Self::Bytes(b)) => a.cmp(b),
            _ => self.rank().cmp(&other.rank()),
        }
    }

    const fn rank(&self) -> u8 {
        match self {
            Self::I64(_) => 1,
            Self::F64(_) => 2,
            Self::Bytes(_) => 3,
        }
    }
}

impl<'a> From<&'a SortValue> for DvKey<'a> {
    fn from(value: &'a SortValue) -> Self {
        match value {
            SortValue::I64(v) => Self::I64(*v),
            SortValue::F64(v) => Self::F64(*v),
            SortValue::Keyword(s) => Self::Bytes(s.as_bytes()),
            SortValue::Binary(b) => Self::Bytes(b),
        }
    }
}

/// The field-sort ordering of two documents' keys (Lucene's `IndexSorter` comparators):
/// per field, direction-aware value compare with missing-value placement
/// (`MissingValue::First` sorts missing before present values whatever the direction).
/// Equal keys keep the caller's tie-break (stable sorts preserve document order).
pub(crate) fn compare_keys(
    a: &[Option<DvKey<'_>>],
    b: &[Option<DvKey<'_>>],
    fields: &[SortField],
) -> Ordering {
    for (f, (x, y)) in fields.iter().zip(a.iter().zip(b.iter())) {
        let ord = match (x, y) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => {
                if f.missing == MissingValue::First {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            }
            (Some(_), None) => {
                if f.missing == MissingValue::First {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            (Some(x), Some(y)) => {
                if f.order == SortOrder::Asc {
                    x.compare(y)
                } else {
                    y.compare(x)
                }
            }
        };
        if !ord.is_eq() {
            return ord;
        }
    }
    Ordering::Equal
}

/// Writer-side accumulation: per field number, the values of each document in field order.
pub(crate) type Columns = BTreeMap<u32, Vec<Vec<SortValue>>>;

// ---------------------------------------------------------------------------
// Bit packing: sequences of u64 in blocks of 16.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Column encoding (v3)
// ---------------------------------------------------------------------------

/// Order-preserving transform of an `i64` into a sortable `u64` (Lucene's sortable
/// numeric bits): plain `u64` order of the result matches signed order.
#[must_use]
pub(crate) const fn sortable_i64(v: i64) -> u64 {
    (v ^ i64::MIN) as u64
}

/// Order-preserving transform of `f64` bits into a sortable `u64` (total order for
/// non-NaN floats; NaN is rejected at index time).
#[must_use]
pub(crate) const fn sortable_f64_bits(bits: u64) -> u64 {
    if bits & 0x8000_0000_0000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000_0000_0000
    }
}

/// The inverse of [`sortable_f64_bits`]: the transform is branch-asymmetric, so
/// decoding a stored value is not the same call as encoding it.
pub(crate) const fn unsortable_f64_bits(sortable: u64) -> u64 {
    if sortable & 0x8000_0000_0000_0000 != 0 {
        sortable ^ 0x8000_0000_0000_0000
    } else {
        !sortable
    }
}

/// Zigzags a signed delta into an unsigned value.
const fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

/// Inverse of [`zigzag`].
const fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

/// Flat values of a numeric column as u64 (`i64` cast or `f64` bits).
const fn numeric_bits(kind: DocValuesType, v: &SortValue) -> u64 {
    match (kind, v) {
        (DocValuesType::I64, SortValue::I64(x)) => *x as u64,
        (DocValuesType::F64, SortValue::F64(x)) => x.to_bits(),
        _ => 0,
    }
}

fn encode_column(out: &mut Out, plan: &ColumnPlan, max_doc: u32) -> Result<()> {
    if u32_from(plan.values.len(), "doc values")? != max_doc {
        return Err(corrupt("doc values column does not cover the segment"));
    }
    let style = match plan.kind {
        DocValuesType::I64 | DocValuesType::F64 => STYLE_NUMERIC,
        DocValuesType::Keyword | DocValuesType::Binary => STYLE_DICT,
    };
    // Dictionary rows collapse duplicate terms into distinct ascending ordinals (Lucene
    // SortedSet semantics), so counts describe the deduplicated rows.
    let dict: Vec<&[u8]> = if style == STYLE_DICT {
        let mut dict: Vec<&[u8]> = Vec::new();
        for v in plan.values.iter().flatten() {
            let bytes: &[u8] = match v {
                SortValue::Keyword(s) => s.as_bytes(),
                SortValue::Binary(b) => b,
                _ => continue,
            };
            if let Err(pos) = dict.binary_search(&bytes) {
                dict.insert(pos, bytes);
            }
        }
        dict
    } else {
        !sortable
    }
}

// ---------------------------------------------------------------------------
// Column parsing and views (v3)
// ---------------------------------------------------------------------------

/// Per-document key access over one column, for either storage generation.
pub(crate) enum ColumnKeys<'a> {
    /// v1/v2: the column decoded to RAM (at most one value per document).
    Ram(&'a [Vec<SortValue>]),
}

impl<'a> ColumnKeys<'a> {
    pub(crate) fn selector_key(&self, doc: u32, want_max: bool) -> Option<DvKey<'a>> {
        match self {
            Self::Ram(column) => {
                let values = column.get(usize_from(doc))?;
                let v = if want_max {
                    values.last()?
                } else {
                    values.first()?
                };
                Some(DvKey::from(v))
            }
        }
    }

    pub(crate) fn selector_value(&self, doc: u32, want_max: bool) -> Option<SortValue> {
        match self {
            Self::Ram(column) => {
                let values = column.get(usize_from(doc))?;
                let v = if want_max {
                    values.last()?
                } else {
                    values.first()?
                };
                Some(v.clone())
            }
            Self::View(view) => view.selector_value(doc, want_max),
        }
    }

    /// A sequential selector scanner, for sort walks that visit documents in order.
    /// Available for mmap views only; RAM columns use the per-document key path.
    pub(crate) fn scanner(&self) -> Option<SortScanner<'_>> {
        match self {
            Self::View(view) => {
                let mut scanner = SortScanner {
                    view: ColumnView::new(view.layout, view.data),
                    cur: 0,
                    at: 0,
                    ord: 0,
                    anchor_flat: usize::MAX,
                    anchor_ord: 0,
                    block_start: 0,
                    numeric: view.layout.kind.is_numeric(),
                };
                scanner.enter_block(0);
                Some(scanner)
            }
            Self::Ram(_) => None,
        }
    }
}

/// Missing-value placement for walk keys (direction-independent, like `MissingValue`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Missing {
    First,
    Last,
}

/// Sequential selector scanner for the sort fast path. Sort walks visit documents in
/// ascending order, so the delta stream is consumed once instead of re-anchoring at every
/// document: O(values of the documents visited) total, not per document.
pub(crate) struct SortScanner<'a> {
    view: ColumnView<'a>,
    /// Next document to serve.
    cur: u32,
    /// Index of the next delta/value slot in the flat sequence.
    at: usize,
    /// Running ordinal for dictionary columns (undefined for numeric).
    ord: i64,
    /// `flat` of the current block's dummy slot (first value of the block).
    anchor_flat: usize,
    /// First ordinal of the current block.
    anchor_ord: u64,
    /// First document of the current block.
    block_start: u32,
    numeric: bool,
}

impl SortScanner<'_> {
    /// Ordinal/raw value of the next stored value, consuming its delta slot.
    fn take_value(&mut self) -> u64 {
        let raw = seq_get(
            self.view.data,
            &self.view.layout.values,
            u32::try_from(self.at).unwrap_or(u32::MAX),
        );
        let Some(raw) = raw else {
            self.at = self.at.saturating_add(1);
            return self.anchor_ord;
        };
        if !self.numeric && self.at == self.anchor_flat {
            // dummy slot: the value is the block anchor's ordinal
        } else if self.numeric {
            // raw is the value itself
        } else {
            self.ord = self.ord.wrapping_add(unzigzag(raw));
        }
        self.at = self.at.saturating_add(1);
        if self.numeric {
            raw
        } else {
            u64::from(u32::try_from(self.ord).unwrap_or(u32::MAX))
        }
    }

    /// Rolls the cursor forward through empty documents up to `doc`'s row.
    fn advance_to(&mut self, doc: u32) {
        while self.cur < doc {
            let count = self.view.count(self.cur);
            for _ in 0..count {
                let _ = self.take_value();
            }
            self.cur = self.cur.saturating_add(1);
        }
    }

    /// Loads the anchor of the block that `doc` belongs to. Single-valued numeric columns
    /// have no anchor array at all; their values sit at flat index `doc`.
    fn enter_block(&mut self, doc: u32) {
        self.block_start = doc - doc % BLOCK;
        if self.view.layout.anchors.is_empty() {
            return;
        }
        if let Some((flat, ord)) = self.view.anchor(doc) {
            self.anchor_flat = flat;
            self.anchor_ord = ord;
            self.at = flat;
            self.ord = i64::try_from(ord).unwrap_or(0);
        }
    }

    /// The selector key of `doc`, advancing the cursor (documents arrive in order).
    /// The owned selector value of `doc` (for materializing heap winners).
    pub fn selector_value(&self, doc: u32, want_max: bool) -> Option<SortValue> {
        self.view.selector_value(doc, want_max)
    }

    /// Dictionary ordinal of `bytes` (for boundary keys built from term values).
    pub fn ord_of(&self, bytes: &[u8]) -> Option<u32> {
        self.view.ord_of(bytes)
    }

    /// The selector key of `doc`, advancing the cursor (documents arrive in order).
    ///
    /// Returns a 128-bit walk key. Bits 64-65 order the two bands: missing documents
    /// before (`First`) or after (`Last`) every real document, independent of direction;
    /// the low 64 bits hold the order-preserving value key (numeric sortable bits or
    /// dictionary ordinal), inverted for descending sorts. The band split keeps a missing
    /// `search_after` boundary from re-admitting real documents (their keys would collide
    /// with the boundary's low bits otherwise).
    pub fn walk_key(&mut self, doc: u32, want_max: bool, missing: Missing, invert: bool) -> u128 {
        let (missing_group, real_group): (u128, u128) = if missing == Missing::First {
            (0, 1 << 64)
        } else {
            (1 << 64, 0)
        };
        // Sort walks visit documents in ascending order; re-anchor only on a block change
        // or a jump backwards.
        if doc < self.cur || !(self.block_start..self.block_start + BLOCK).contains(&doc) {
            self.enter_block(doc);
            self.cur = self.block_start;
        }
        self.advance_to(doc);
        self.cur = doc.saturating_add(1);
        let count = self.view.count(doc);
        if count == 0 {
            return missing_group;
        }
        let mut first = 0u64;
        let mut last = 0u64;
        for k in 0..count {
            let v = self.take_value();
            if k == 0 {
                first = v;
            }
            last = v;
        }
        let raw = if want_max { last } else { first };
        // numeric raw is the value bits; make it order-preserving
        let low = if self.numeric {
            match self.view.layout.kind {
                DocValuesType::I64 => sortable_i64(raw as i64),
                _ => sortable_f64_bits(raw),
            }
        } else {
            raw
        };
        let low = if invert { !low } else { low };
        real_group | u128::from(low)
    }
}

fn read_u32(data: &[u8], pos: usize) -> Option<u32> {
    let bytes = data.get(pos..pos.saturating_add(4))?;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

fn read_u64(data: &[u8], pos: usize) -> Option<u64> {
    let bytes = data.get(pos..pos.saturating_add(8))?;
    Some(u64::from_le_bytes(bytes.try_into().ok()?))
}

// ---------------------------------------------------------------------------
// Legacy v1/v2 columns (single-valued, tag per document)
// ---------------------------------------------------------------------------

fn take<const N: usize>(input: &mut Cursor<&[u8]>) -> Result<[u8; N]> {
    let mut b = [0; N];
    input
        .read_exact(&mut b)
        .map_err(|_| corrupt("truncated doc values"))?;
    Ok(b)
}

/// Decodes a v1/v2 column file into per-document value lists (0 or 1 entries each).
pub(crate) fn decode_legacy(data: &[u8], max_doc: u32, fields: &FieldInfos) -> Result<Columns> {
    verify_checksum(data, ".dvm")?;
    let start = check_header(data, CODEC, 1, ".dvm")?;
    let body = data
        .get(start..data.len().saturating_sub(FOOTER_LEN))
        .ok_or_else(|| corrupt("truncated doc values"))?;
    let mut input = Cursor::new(body);
    let count = u32::from_le_bytes(take(&mut input)?);
    if usize_from(count) > fields.len() || u32::from_le_bytes(take(&mut input)?) != max_doc {
        return Err(corrupt("invalid doc values counts"));
    }
    let mut columns = Columns::new();
    for _ in 0..count {
        let number = u32::from_le_bytes(take(&mut input)?);
        let kind = fields
            .by_number(number)
            .and_then(|f| f.doc_values)
            .ok_or_else(|| corrupt("unknown doc values field"))?;
        let mut values = Vec::new();
        for _ in 0..max_doc {
            let [tag] = take(&mut input)?;
            let value = match (tag, kind) {
                (0, _) => None,
                (1, DocValuesType::I64) => {
                    Some(SortValue::I64(i64::from_le_bytes(take(&mut input)?)))
                }
                (2, DocValuesType::F64) => {
                    let value = f64::from_le_bytes(take(&mut input)?);
                    if !value.is_finite() {
                        return Err(corrupt("nonfinite doc value"));
                    }
                    Some(SortValue::F64(value))
                }
                (3, DocValuesType::Keyword) => {
                    let len = usize_from(u32::from_le_bytes(take(&mut input)?));
                    let pos =
                        usize::try_from(input.position()).map_err(|_| corrupt("invalid offset"))?;
                    let bytes = body
                        .get(pos..pos.saturating_add(len))
                        .ok_or_else(|| corrupt("truncated keyword"))?;
                    input.set_position(
                        u64::try_from(pos.saturating_add(len))
                            .map_err(|_| corrupt("invalid offset"))?,
                    );
                    Some(SortValue::Keyword(
                        String::from_utf8(bytes.to_vec())
                            .map_err(|_| corrupt("invalid keyword"))?,
                    ))
                }
                _ => return Err(corrupt("invalid doc value type")),
            };
            values.push(value.map(|v| vec![v]).unwrap_or_default());
        }
        if columns.insert(number, values).is_some() {
            return Err(corrupt("duplicate doc value column"));
        }
    }
    if usize::try_from(input.position()).ok() != Some(body.len()) {
        return Err(corrupt("trailing doc values"));
    }
    Ok(columns)
}

// ---------------------------------------------------------------------------
// Numeric range index
// ---------------------------------------------------------------------------

pub(crate) struct NumericIndex(Vec<(SortValue, u32)>);

impl NumericIndex {
    /// Builds the sorted (value, doc) index; `pairs` may repeat docs (multi-valued).
    pub(crate) fn new(mut pairs: Vec<(SortValue, u32)>) -> Self {
        pairs.sort_unstable_by(|a, b| a.0.compare(&b.0));
        Self(pairs)
    }

    /// Document IDs with any value inside the bounds, ascending, deduplicated.
    pub(crate) fn range(&self, lower: &Bound<SortValue>, upper: &Bound<SortValue>) -> Vec<u32> {
        let start = self.0.partition_point(|(v, _)| match lower {
            Bound::Unbounded => false,
            Bound::Included(x) => v.compare(x).is_lt(),
            Bound::Excluded(x) => !v.compare(x).is_gt(),
        });
        let end = self.0.partition_point(|(v, _)| match upper {
            Bound::Unbounded => true,
            Bound::Included(x) => !v.compare(x).is_gt(),
            Bound::Excluded(x) => v.compare(x).is_lt(),
        });
        let mut docs: Vec<u32> = self
            .0
            .get(start..end)
            .unwrap_or_default()
            .iter()
            .map(|(_, d)| *d)
            .collect();
        docs.sort_unstable();
        docs.dedup();
        docs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field_info(kind: DocValuesType) -> FieldInfos {
        let mut fields = FieldInfos::default();
        fields
            .insert(crate::index::field_infos::FieldInfo {
                doc_values: Some(kind),
                name: "f".into(),
                number: 0,
                index_options: crate::IndexOptions::None,
                has_norms: false,
                point_kind: None,
                vector: None,
                dv_multi: false,
            })
            .expect("insert");
        fields
    }

    fn i64s(docs: &[Vec<i64>]) -> Vec<Vec<SortValue>> {
        docs.iter()
            .map(|d| d.iter().map(|v| SortValue::I64(*v)).collect())
            .collect()
    }

    #[test]
    fn multi_valued_and_missing_roundtrip() {
        let docs = vec![
            vec![3_i64, 1, 2],
            vec![],
            vec![-9],
            vec![100, 100],
            vec![5, 4, 6, 0],
        ];
        let values = i64s(&docs);
        let mut columns = Columns::new();
        columns.insert(0, values);
        let bytes = encode(&columns, 5).expect("encode");
        let parsed = parse_columns(&bytes, 5, &field_info(DocValuesType::I64)).expect("parse");
        let view = ColumnView::new(parsed.columns.get(&0).expect("column"), &bytes);
        for (doc, want) in docs.iter().enumerate() {
            let doc = doc as u32;
            let mut sorted: Vec<SortValue> = want.iter().map(|v| SortValue::I64(*v)).collect();
            sorted.sort_unstable_by(SortValue::compare);
            assert_eq!(view.all_values(doc), sorted, "doc {doc}");
            assert_eq!(view.count(doc) as usize, want.len());
        }
        assert_eq!(view.count(5), 0);
        assert_eq!(view.docs_with_values(), vec![0, 2, 3, 4]);
    }

    #[test]
    fn keyword_dictionary_roundtrip() {
        let docs = [vec!["b", "a"], vec![], vec!["a"], vec!["z", "a", "m"]];
        let values: Vec<Vec<SortValue>> = docs
            .iter()
            .map(|d| d.iter().map(|s| SortValue::Keyword((*s).into())).collect())
            .collect();
        let mut columns = Columns::new();
        columns.insert(0, values);
        let bytes = encode(&columns, 4).expect("encode");
        let parsed = parse_columns(&bytes, 4, &field_info(DocValuesType::Keyword)).expect("parse");
        let view = ColumnView::new(parsed.columns.get(&0).expect("column"), &bytes);
        let got: Vec<Vec<&[u8]>> = (0..4)
            .map(|doc| {
                let c = view.count(doc);
                (0..c).filter_map(|i| view.term_at(doc, i)).collect()
            })
            .collect();
        assert_eq!(
            got,
            vec![
                vec![b"a".as_ref(), b"b".as_ref()],
                vec![],
                vec![b"a".as_ref()],
                vec![b"a".as_ref(), b"m".as_ref(), b"z".as_ref()]
            ]
        );
        assert_eq!(
            view.selector_key(3, false)
                .map(|k| k.compare(&DvKey::Bytes(b"a"))),
            Some(Ordering::Equal)
        );
    }

    #[test]
    fn binary_and_f64_roundtrip() {
        let docs = [vec![1.5, -2.0], vec![], vec![0.0]];
        let values: Vec<Vec<SortValue>> = docs
            .iter()
            .map(|d| d.iter().map(|v| SortValue::F64(*v)).collect())
            .collect();
        let mut columns = Columns::new();
        columns.insert(0, values);
        let bytes = encode(&columns, 3).expect("encode");
        let parsed = parse_columns(&bytes, 3, &field_info(DocValuesType::F64)).expect("parse");
        let view = ColumnView::new(parsed.columns.get(&0).expect("column"), &bytes);
        assert_eq!(view.numeric_at(0, 0), Some(SortValue::F64(-2.0)));
        assert_eq!(view.numeric_at(0, 1), Some(SortValue::F64(1.5)));
        assert_eq!(
            view.selector_key(2, true)
                .map(|k| k.compare(&DvKey::F64(0.0))),
            Some(Ordering::Equal)
        );

        let bins: Vec<Vec<SortValue>> = vec![
            vec![SortValue::Binary(vec![3, 1])],
            vec![SortValue::Binary(vec![1, 9, 9])],
            vec![],
        ];
        let mut columns = Columns::new();
        columns.insert(0, bins);
        let bytes = encode(&columns, 3).expect("encode");
        let parsed = parse_columns(&bytes, 3, &field_info(DocValuesType::Binary)).expect("parse");
        let view = ColumnView::new(parsed.columns.get(&0).expect("column"), &bytes);
        assert_eq!(view.term_at(1, 0), Some(b"\x01\x09\x09".as_ref()));
        assert_eq!(view.term_at(2, 0), None);
    }

    /// Three columns of mixed kinds in one file over 97 documents (seven blocks), the
    /// shape that caught anchor-alignment and dedup-count bugs.
    #[test]
    fn multi_column_mixed_kinds_roundtrip() {
        let max_doc = 97u32;
        let kw_docs: Vec<Vec<&str>> = (0..97)
            .map(|d| match d % 7 {
                0 => vec!["k4"],
                1 => vec!["k1"],
                2 => vec!["k0", "k2"],
                3 => vec![],
                4 => vec!["k0"],
                5 => vec!["k3", "k4"],
                _ => vec!["k2", "k4", "k1"],
            })
            .collect();
        let kw: Vec<Vec<SortValue>> = kw_docs
            .iter()
            .map(|d| d.iter().map(|s| SortValue::Keyword((*s).into())).collect())
            .collect();
        let n: Vec<Vec<SortValue>> = (0..97)
            .map(|d| {
                (0..d % 3)
                    .map(|k| SortValue::I64(i64::from(d) + i64::from(k) * 7))
                    .collect()
            })
            .collect();
        let bin: Vec<Vec<SortValue>> = (0..97)
            .map(|d| {
                if d % 3 == 0 {
                    vec![SortValue::Binary(vec![d as u8, 9])]
                } else {
                    vec![]
                }
            })
            .collect();
        let mut columns = Columns::new();
        columns.insert(3, bin);
        columns.insert(4, n);
        columns.insert(5, kw);
        let bytes = encode(&columns, max_doc).expect("encode");
        let mut fields = FieldInfos::default();
        for (num, kind) in [
            (3u32, DocValuesType::Binary),
            (4, DocValuesType::I64),
            (5, DocValuesType::Keyword),
        ] {
            fields
                .insert(crate::index::field_infos::FieldInfo {
                    doc_values: Some(kind),
                    name: format!("f{num}"),
                    number: num,
                    index_options: crate::IndexOptions::None,
                    has_norms: false,
                    point_kind: None,
                    vector: None,
                    dv_multi: false,
                })
                .unwrap();
        }
        let parsed = parse_columns(&bytes, max_doc, &fields).expect("parse");
        let view = ColumnView::new(parsed.columns.get(&5).expect("kw column"), &bytes);
        for (d, want_terms) in kw_docs.iter().enumerate() {
            let mut want: Vec<&[u8]> = want_terms.iter().map(|s| s.as_bytes()).collect();
            want.sort_unstable();
            want.dedup();
            let got: Vec<&[u8]> = (0..view.count(d as u32))
                .filter_map(|i| view.term_at(d as u32, i))
                .collect();
            assert_eq!(got, want, "doc {d}");
        }
        let n_view = ColumnView::new(parsed.columns.get(&4).expect("n column"), &bytes);
        for d in 0..97u32 {
            let mut want: Vec<i64> = (0..d % 3)
                .map(|k| i64::from(d) + i64::from(k) * 7)
                .collect();
            want.sort_unstable();
            let got: Vec<i64> = (0..n_view.count(d))
                .filter_map(|i| match n_view.numeric_at(d, i) {
                    Some(SortValue::I64(v)) => Some(v),
                    _ => None,
                })
                .collect();
            assert_eq!(got, want, "doc {d}");
        }
    }

    #[test]
    fn table_and_block_encodings_both_exercise() {
        // Fewer than 16 distinct values takes the table path; the all-i64::MAX sequence
        // below takes blocks with bpv 0. Both must roundtrip through random access.
        let mut docs: Vec<Vec<i64>> = (0..40)
            .map(|d| vec![i64::from(d % 10), i64::from(d)])
            .collect();
        docs.push(vec![i64::MAX; 3]);
        let values = i64s(&docs);
        let mut columns = Columns::new();
        columns.insert(0, values);
        let bytes = encode(&columns, u32::try_from(docs.len()).unwrap()).expect("encode");
        let parsed = parse_columns(
            &bytes,
            u32::try_from(docs.len()).unwrap(),
            &field_info(DocValuesType::I64),
        )
        .expect("parse");
        let view = ColumnView::new(parsed.columns.get(&0).expect("column"), &bytes);
        for (d, want) in docs.iter().enumerate() {
            let mut sorted = want.clone();
            sorted.sort_unstable();
            for (i, v) in sorted.iter().enumerate() {
                assert_eq!(
                    view.numeric_at(d as u32, i as u32),
                    Some(SortValue::I64(*v))
                );
            }
        }
    }
}
