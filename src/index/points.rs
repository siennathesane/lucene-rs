//! Indexed numeric points (Lucene's BKD points, 1-dimensional): the value types the
//! buffer collects and merges carry; the segment writer encodes them.

use crate::document::{DocValuesType, FieldValue};
use crate::index::doc_values::{sortable_f64_bits, sortable_i64};
use std::collections::BTreeMap;

/// One point to index: order-preserving value bits and the document.
#[derive(Clone, Debug)]
pub struct Point {
    pub value: u64,
    pub doc: u32,
}

/// Writer-side accumulation per field number.
pub type PointFields = BTreeMap<u32, Vec<Point>>;

/// One N-dimensional point to index: packed sortable bytes (dims × 8,
/// big-endian) and the document.
#[derive(Clone, Debug)]
pub struct NdPoint {
    pub packed: Vec<u8>,
    pub doc: u32,
}

/// Writer-side accumulation per field number for N-dimensional fields.
pub type NdPointFields = BTreeMap<u32, Vec<NdPoint>>;

/// Dimension count of an N-dim i64 point field value (packed sortable bytes,
/// big-endian): `None` unless the value is raw bytes whose length is a
/// non-zero multiple of 8.
#[must_use]
pub const fn nd_point_dims(v: &FieldValue) -> Option<usize> {
    match v {
        FieldValue::Bytes(bytes) if !bytes.is_empty() && bytes.len() % 8 == 0 => {
            Some(bytes.len() / 8)
        }
        _ => None,
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_bits_sorts_integers_and_rejects_bad_values() {
        // sortable_i64 keeps ascending order across the sign boundary
        let neg = point_bits(DocValuesType::I64, &FieldValue::I64(-1)).unwrap();
        let pos = point_bits(DocValuesType::I64, &FieldValue::I64(1)).unwrap();
        assert!(neg < pos);
        assert!(point_bits(DocValuesType::I64, &FieldValue::F64(1.0)).is_none());
        assert!(point_bits(DocValuesType::I64, &FieldValue::Bytes(vec![])).is_none());
        // finite doubles encode; NaN/inf doubles are rejected
        let f = point_bits(DocValuesType::F64, &FieldValue::F64(1.5)).unwrap();
        assert!(f > 0);
        assert!(point_bits(DocValuesType::F64, &FieldValue::F64(f64::NAN)).is_none());
        assert!(point_bits(DocValuesType::F64, &FieldValue::F64(f64::INFINITY)).is_none());
        assert!(point_bits(DocValuesType::F64, &FieldValue::I64(1)).is_none());
    }
}
