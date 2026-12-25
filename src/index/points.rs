//! Indexed numeric points (Lucene's BKD points, 1-dimensional): the value types the
//! buffer collects and merges carry; the segment writer encodes them. The geo
//! section ports Lucene's encoding and distance math 1:1 (arithmetic shape and
//! raw-bit searches mirror Java, so the numeric lints are relaxed here).
#![allow(
    clippy::arithmetic_side_effects,
    clippy::suboptimal_flops,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    // a corrupt 4-byte slice panics; it never reads out of bounds
    clippy::indexing_slicing,
    // the exact float comparisons are Lucene's (same double, not nearly)
    clippy::float_cmp
)]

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

// ---- distance math (SloppyMath / GeoUtils, mirrored 1:1) ----

/// `SloppyMath.TO_METERS`: the equatorial radius used for haversine meters.
const TO_METERS: f64 = 6_371_008.771_4;

/// `SloppyMath.haversinSortKey`: the squared-chord distance with the low bits
/// clobbered so subsequent rounding cannot create ties.
#[must_use]
#[allow(clippy::suboptimal_flops)] // mul+add chains keep Lucene's expression shape
pub fn haversin_sort_key(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let x1 = lat1.to_radians();
    let x2 = lat2.to_radians();
    let h1 = 1.0 - (x1 - x2).cos();
    let h2 = 1.0 - (lon1 - lon2).to_radians().cos();
    let h = h1 + x1.cos() * x2.cos() * h2;
    f64::from_bits(h.to_bits() & 0xFFFF_FFFF_FFFF_FFF8)
}

/// `SloppyMath.haversinMeters(sortKey)`.
#[must_use]
#[allow(clippy::suboptimal_flops)]
pub fn haversin_meters(sort_key: f64) -> f64 {
    TO_METERS * 2.0 * f64::min(1.0, (sort_key * 0.5).sqrt()).asin()
}

/// `GeoUtils.distanceQuerySortKey(radius)`: the smallest sort key whose
/// haversine distance reaches `radius` (bit-wise binary search, then the
/// ceiling — an arbitrary radius is rarely hit exactly).
#[must_use]
#[allow(clippy::as_conversions)] // raw-bits search mirrors the Java loop
pub fn distance_query_sort_key(radius: f64) -> f64 {
    let max_key = haversin_meters(f64::MAX);
    if radius >= max_key {
        return max_key;
    }
    let mut lo = 0u64;
    let mut hi = f64::MAX.to_bits();
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let key = f64::from_bits(mid);
        let mid_radius = haversin_meters(key);
        if mid_radius == radius {
            return key;
        } else if mid_radius > radius {
            hi = mid.saturating_sub(1);
        } else {
            lo = mid + 1;
        }
    }
    f64::from_bits(lo)
}

/// `GeoEncodingUtils.decodeLatitude(encoded)`.
#[must_use]
pub fn decode_latitude_encoded(encoded: i32) -> f64 {
    f64::from(encoded) / LAT_SCALE
}

/// `GeoEncodingUtils.decodeLongitude(encoded)`.
#[must_use]
pub fn decode_longitude_encoded(encoded: i32) -> f64 {
    f64::from(encoded) / LON_SCALE
}

/// The raw (non-sortable) quantized int stored in a 4-byte geo dimension.
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
pub const fn sortable_bytes_to_i32(bytes: &[u8]) -> i32 {
    let sortable = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    (sortable ^ 0x8000_0000) as i32
}

/// The point-in-distance predicate over packed geo bytes: the quantized
/// coordinates decode, then the clobbered haversin sort key compares against
/// `GeoUtils.distanceQuerySortKey(radius)` — Lucene's final acceptance check
/// (the Grid cell cache is a performance layer around this).
#[must_use]
#[allow(clippy::cast_sign_loss)]
pub fn geo_distance_matches(packed: &[u8], query_lat: f64, query_lon: f64, sort_key: f64) -> bool {
    let lat = sortable_bytes_to_i32(&packed[..4]);
    let lon = sortable_bytes_to_i32(&packed[4..8]);
    let dlat = decode_latitude_encoded(lat);
    let dlon = decode_longitude_encoded(lon);
    haversin_sort_key(dlat, dlon, query_lat, query_lon) <= sort_key
}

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
