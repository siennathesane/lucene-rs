//! `qgate <index-dir> <dump-dir>` — the lucene-rs twin of
//! `bench/java/QuantVectorsGate.java` (#28): write the shared quantized-vector
//! corpus (Lucene104 scalar-quantized family) and dump the masked
//! `.veq`/`.vemq`/`.vec`/`.vemf` files that must be byte-identical to Lucene's.
//! The dequantized-equality readback runs in the Java gate's `read` mode.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::indexing_slicing,
    // the corpus mirrors QuantVectorsGate.java's arithmetic shape literally
    clippy::manual_is_multiple_of
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::document::FieldValue;
use lucene_rs::index::OpenMode;
use lucene_rs::{Document, Field, FieldType, IndexWriter, IndexWriterConfig, VectorSim};
use std::path::Path;

const fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const DIM: usize = 8;
const NUM_DOCS: u64 = 128;
const FIELD: &str = "qv";
const SUFFIX: &str = "_0_Lucene104ScalarQuantizedVectorsFormat_0";

#[must_use]
fn vector_of(i: u64) -> Vec<f32> {
    (0..DIM as u64)
        .map(|c| ((splitmix64(i * 32 + c) & 0xFFFF) as f32 / 32768.0) - 1.0)
        .collect()
}

/// every fifth document reuses the previous vector (duplicate rows)
#[must_use]
fn vector_for_doc(i: u64) -> Vec<f32> {
    if i % 5 == 0 && i > 0 {
        vector_of(i - 1)
    } else {
        vector_of(i)
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [index_dir, dump_dir] = args.as_slice() else {
        return Err("usage: qgate <index-dir> <dump-dir>".to_string());
    };
    write_index(Path::new(index_dir))?;
    dump_files(Path::new(index_dir), Path::new(dump_dir))?;
    println!("dumped masked quantized family files to {dump_dir}");
    Ok(())
}

fn write_index(dir: &Path) -> Result<(), String> {
    let w = IndexWriter::open(
        dir,
        IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
    )
    .map_err(|e| e.to_string())?;
    for i in 0..NUM_DOCS {
        let mut bytes = Vec::with_capacity(DIM * 4);
        for v in &vector_for_doc(i) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut ft = FieldType::STORED_ONLY.stored(false);
        ft.vector = Some((DIM as u32, VectorSim::DotProduct));
        ft.vector_quantized = true;
        let f = Field::new(FIELD, FieldValue::Bytes(bytes), ft);
        w.add_document(&Document::new().with(f))
            .map_err(|e| e.to_string())?;
    }
    w.commit().map_err(|e| e.to_string())?;
    w.close().map_err(|e| e.to_string())?;
    Ok(())
}

/// Copies the quantized family (same suffix, four files) with the header id and
/// footer CRC zeroed. Header id offset = 4 (magic) + 1 (vint codec length) +
/// codecLen + 4 (BE version); the footer's last 8 bytes are the CRC.
fn dump_files(index_dir: &Path, out_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    for ext in [".veq", ".vemq", ".vec", ".vemf"] {
        let mut data =
            std::fs::read(index_dir.join(format!("{SUFFIX}{ext}"))).map_err(|e| e.to_string())?;
        let codec_len = usize::from(data[4]);
        let id_at = 4 + 1 + codec_len + 4;
        data[id_at..id_at + 16].fill(0);
        let len = data.len();
        data[len - 8..].fill(0);
        std::fs::write(out_dir.join(format!("{SUFFIX}{ext}")), data).map_err(|e| e.to_string())?;
    }
    Ok(())
}
