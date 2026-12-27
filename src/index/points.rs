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

/// Dimension count of an N-dim point field value (packed sortable bytes,
/// big-endian) at `num_bytes` per dimension: `None` unless the value is raw
/// bytes whose length divides evenly into non-zero dimensions.
#[must_use]
#[allow(clippy::arithmetic_side_effects)] // num_bytes > 0 is checked first
pub const fn nd_point_dims(v: &FieldValue, num_bytes: usize) -> Option<usize> {
    match v {
        FieldValue::Bytes(bytes)
            if !bytes.is_empty() && num_bytes > 0 && bytes.len() % num_bytes == 0 =>
        {
            Some(bytes.len() / num_bytes)
        }
        _ => None,
    }
}

/// `NumericUtils.intToSortableBytes`: the sortable 4-byte form of a quantized
/// geo dimension (sign-bit flipped, big-endian).
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_sign_loss // the sign flip IS the sortable transform
)]
pub const fn sortable_i32_bytes(v: i32) -> [u8; 4] {
    ((v as u32) ^ 0x8000_0000).to_be_bytes()
}

/// `GeoEncodingUtils.encodeLatitude`: the 4-byte quantized latitude (lat = 90
/// steps down first — the exact pole is unrepresentable). Used by the `LatLon`
/// work in the final `#29` slice.
#[must_use]
#[allow(
    dead_code,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::float_cmp
)]
pub fn encode_latitude(latitude: f64) -> i32 {
    let latitude = if latitude == 90.0 {
        f64::next_down(latitude)
    } else {
        latitude
    };
    let lat_decode = 1.0 / LAT_SCALE;
    (latitude / lat_decode).floor() as i32
}

/// `GeoEncodingUtils.encodeLatitudeCeil`. Used by the `LatLon` work in the
/// final `#29` slice.
#[must_use]
#[allow(
    dead_code,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::float_cmp
)]
pub fn encode_latitude_ceil(latitude: f64) -> i32 {
    let latitude = if latitude == 90.0 {
        f64::next_down(latitude)
    } else {
        latitude
    };
    let lat_decode = 1.0 / LAT_SCALE;
    (latitude / lat_decode).ceil() as i32
}

/// `GeoEncodingUtils.encodeLongitude` (lon = 180 steps down first).
/// Wired into the `LatLon` field and its queries in the final `#29` slice.
#[must_use]
#[allow(
    dead_code,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::float_cmp
)]
pub fn encode_longitude(longitude: f64) -> i32 {
    let longitude = if longitude == 180.0 {
        f64::next_down(longitude)
    } else {
        longitude
    };
    let lon_decode = 1.0 / LON_SCALE;
    (longitude / lon_decode).floor() as i32
}

/// `GeoEncodingUtils.encodeLongitudeCeil`. Used by the `LatLon` work in the
/// final `#29` slice.
#[must_use]
#[allow(
    dead_code,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::float_cmp
)]
pub fn encode_longitude_ceil(longitude: f64) -> i32 {
    let longitude = if longitude == 180.0 {
        f64::next_down(longitude)
    } else {
        longitude
    };
    let lon_decode = 1.0 / LON_SCALE;
    (longitude / lon_decode).ceil() as i32
}

// (0x1L << 32) as double, over 180/360 (Java's GeoEncodingUtils)
#[allow(dead_code)] // wired into the LatLon field in the final #29 slice
const LAT_SCALE: f64 = 4_294_967_296.0 / 180.0;
#[allow(dead_code)] // wired into the LatLon field in the final #29 slice
const LON_SCALE: f64 = 4_294_967_296.0 / 360.0;

#[cfg(test)]
mod geo_encode_tests {
    #![allow(clippy::as_conversions)] // the tests pin the exact Java cast semantics
    use super::{encode_latitude, encode_latitude_ceil, encode_longitude, encode_longitude_ceil};

    /// `GeoEncodingUtils` ground rules: zero encodes to zero, the poles/date
    /// line clamp through nextDown, ceil >= floor with equality off the cell
    /// grid, and both axes stay monotonic.
    #[allow(clippy::too_many_lines)] // one assertion battery
    #[test]
    fn geo_encoding_follows_lucene_rules() {
        #[allow(clippy::float_cmp)]
        {
            assert_eq!(encode_latitude(0.0), 0);
            assert_eq!(encode_longitude(0.0), 0);
        }
        // the exact pole/date line step down before encoding
        assert_eq!(
            encode_latitude(90.0),
            encode_latitude(89.999_999_999_999_99)
        );
        assert_eq!(
            encode_longitude(180.0),
            encode_longitude(179.999_999_999_999_97)
        );
        // monotonic per axis
        assert!(encode_latitude(-90.0) < encode_latitude(0.0));
        assert!(encode_latitude(0.0) < encode_latitude(89.5));
        assert!(encode_longitude(-180.0) < encode_longitude(0.0));
        assert!(encode_longitude(0.0) < encode_longitude(179.5));
        // ceil is at least floor on the same coordinate
        for v in [-77.0369, 0.0, 41.8919, 89.999_999_9] {
            assert!(encode_latitude_ceil(v) >= encode_latitude(v));
            assert!(encode_longitude_ceil(v * 2.0) >= encode_longitude(v * 2.0));
        }
        // the box convention: [ceil(min), floor(max)] never inverts
        let (min_lat, max_lat) = (10.0, 20.0);
        assert!(encode_latitude_ceil(min_lat) <= encode_latitude(max_lat));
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
