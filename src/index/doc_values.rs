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
        }
    }
}
