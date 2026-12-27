//! `ndgate <index-dir> <dump-dir>` — the lucene-rs twin of `bench/java/NdPointsGate.java`
//! (#29, part 1): write the shared 2-D point corpus and dump the masked `.kdd`/`.kdm`/
//! `.kdi` bytes that must be byte-identical to Lucene's (the 16-byte segment id in each
//! header and the 8-byte CRC in each footer are zeroed on both sides).

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::indexing_slicing,
    // the corpus mirrors NdPointsGate.java's arithmetic shape literally
    clippy::manual_is_multiple_of,
    clippy::const_is_empty
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::{Document, Field, IndexWriter, IndexWriterConfig};
use std::path::Path;

const fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// every third document draws from a 64-value cluster (low-cardinality leaves,
/// full-value duplicates); the rest span 2^20 values (high-cardinality leaves)
const fn mask(i: u64) -> u64 {
    if i % 3 == 0 { 0x3F } else { 0xF_FFFF }
}

const fn x_of(i: u64) -> i64 {
    (splitmix64(i.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1)) & mask(i)) as i64
}

const fn y_of(i: u64) -> i64 {
    (splitmix64(i ^ 0xA5A5_A5A5_A5A5_A5A5) & mask(i)) as i64
}

const fn num_docs() -> u64 {
    3000
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // `ndgate latlon <index-dir> <dump-dir>` writes the geo corpus instead;
    // `ndgate latlon-read <index-dir>` dumps our distance/box result sets
    let (mode, rest): (&str, &[String]) = match args.first().map(String::as_str) {
        Some("latlon") => ("latlon", &args[1..]),
        Some("latlon-read") => ("latlon-read", &args[1..]),
        _ => ("nd", &args[..]),
    };
    if mode == "latlon-read" {
        let [index_dir] = rest else {
            return Err("usage: ndgate latlon-read <index-dir>".to_string());
        };
        return read_geo_sets(Path::new(index_dir));
    }
    let [index_dir, dump_dir] = rest else {
        return Err("usage: ndgate [latlon|latlon-read] <index-dir> [dump-dir]".to_string());
    };
    if mode == "latlon" {
        write_geo_index(Path::new(index_dir))?;
    } else {
        write_index(Path::new(index_dir))?;
    }
    dump_points_files(Path::new(index_dir), Path::new(dump_dir))?;
    println!("dumped masked points files to {dump_dir}");
    Ok(())
}

// ---- the LatLon corpus (mirrors LatLonGate.java) ----

const GEO_DOCS: u64 = 200;

const fn splitmix64_geo(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// (wired into the geo gate; the float shape mirrors LatLonGate.java literally)
#[must_use]
#[allow(
    clippy::const_is_empty,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::suboptimal_flops
)]
pub const fn geo_lat(i: u64) -> f64 {
    if i == 7 {
        return 89.0;
    }
    if i == 13 {
        return -89.0;
    }
    ((splitmix64_geo(i * 2 + 1) & 0x1F_FFFF) as f64 / 2_097_151.0) * 160.0 - 80.0
}

#[must_use]
#[allow(
    clippy::const_is_empty,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::suboptimal_flops
)]
pub const fn geo_lon(i: u64) -> f64 {
    if i == 9 {
        return 179.999_999_9;
    }
    if i == 11 {
        return -179.999_999_9;
    }
    ((splitmix64_geo(i * 2) & 0x3F_FFFF) as f64 / 4_194_303.0) * 360.0 - 180.0
}

const GEO_CIRCLES: [(f64, f64, f64); 5] = [
    (41.8919, 12.5113, 1_000_000.0),
    (41.8919, 12.5113, 8_000_000.0),
    (0.0, 0.0, 1_000_000.0),
    (35.6762, 139.6503, 12_000_000.0),
    (0.0, 0.0, 20_016_000.0),
];

/// Dumps "index\tdocIds" per circle from OUR engine for cross-engine diffing.
fn read_geo_sets(dir: &Path) -> Result<(), String> {
    let r = lucene_rs::DirectoryReader::open(dir).map_err(|e| e.to_string())?;
    let s = lucene_rs::IndexSearcher::new(r);
    for (c, (lat, lon, radius)) in GEO_CIRCLES.iter().enumerate() {
        let hits = s
            .search(
                &lucene_rs::Query::lat_lon_distance("loc", *lat, *lon, *radius),
                1_000_000,
            )
            .map_err(|e| e.to_string())?;
        let mut docs: Vec<u64> = hits.score_docs.iter().map(|h| u64::from(h.doc)).collect();
        docs.sort_unstable();
        println!("{c}\t{docs:?}");
    }
    Ok(())
}

fn write_geo_index(dir: &Path) -> Result<(), String> {
    let w = IndexWriter::open(
        dir,
        IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
    )
    .map_err(|e| e.to_string())?;
    for i in 0..GEO_DOCS {
        let doc = Document::new().with(Field::lat_lon("loc", geo_lat(i), geo_lon(i)));
        w.add_document(&doc).map_err(|e| e.to_string())?;
    }
    w.commit().map_err(|e| e.to_string())?;
    w.close().map_err(|e| e.to_string())?;
    Ok(())
}

fn write_index(dir: &Path) -> Result<(), String> {
    let w = IndexWriter::open(
        dir,
        IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
    )
    .map_err(|e| e.to_string())?;
    for i in 0..num_docs() {
        let mut doc = Document::new().with(point_field(x_of(i), y_of(i)));
        if i % 10 == 0 {
            // multi-valued: every tenth document carries the swapped pair too
            doc = doc.with(point_field(y_of(i), x_of(i)));
        }
        w.add_document(&doc).map_err(|e| e.to_string())?;
    }
    w.commit().map_err(|e| e.to_string())?;
    w.close().map_err(|e| e.to_string())?;
    Ok(())
}

fn point_field(x: i64, y: i64) -> Field {
    Field::point_i64_nd("pt", &[x, y])
}

/// Copies the segment's `.kdd`/`.kdm`/`.kdi` to `out_dir` with the header id and
/// footer CRC zeroed. Header id offset = 4 (magic) + 1 (vint codec length) +
/// codecLen + 4 (BE version); the footer's last 8 bytes are the CRC.
fn dump_points_files(index_dir: &Path, out_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    for ext in [".kdd", ".kdm", ".kdi"] {
        let mut data =
            std::fs::read(index_dir.join(format!("_0{ext}"))).map_err(|e| e.to_string())?;
        let codec_len = usize::from(data[4]);
        let id_at = 4 + 1 + codec_len + 4;
        data[id_at..id_at + 16].fill(0);
        let len = data.len();
        data[len - 8..].fill(0);
        std::fs::write(out_dir.join(format!("_0{ext}")), data).map_err(|e| e.to_string())?;
    }
    Ok(())
}
