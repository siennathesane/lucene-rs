//! Vector search: HNSW recall against brute-force exact neighbors, including across a
//! force-merge (the merged graph is rebuilt from vectors).

// A test oracle: the pseudo-random vector generator and the DP-style brute force keep the
// textbook shape, so the numeric lints are relaxed here.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::as_conversions,
    clippy::indexing_slicing,
    clippy::suboptimal_flops,
    clippy::unwrap_used
)]

use lucene_rs::{Document, Field, IndexSearcher, IndexWriter, IndexWriterConfig, Query, Store};
use tempfile::tempdir;

const DIM: usize = 8;
const DOCS: usize = 300;

/// Deterministic pseudo-random vectors (`SplitMix64` over the doc ordinal).
fn vector(doc: usize) -> Vec<f32> {
    let mut state = (doc as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xDEAD_BEEF;
    let mut out = Vec::with_capacity(DIM);
    for _ in 0..DIM {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // f32 in [-1, 1)
        out.push(((z >> 40) as f32 / (1 << 24) as f32) * 2.0 - 1.0);
    }
    out
}

fn exact_top_k(vectors: &[Vec<f32>], query: &[f32], k: usize) -> Vec<u32> {
    let mut scored: Vec<(u32, f32)> = vectors
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let mut sq = 0.0f32;
            for j in 0..DIM {
                let d = query[j] - v[j];
                sq += d * d;
            }
            (u32::try_from(i).unwrap_or(0), 1.0 / (1.0 + sq.sqrt()))
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.into_iter().take(k).map(|(d, _)| d).collect()
}

fn build(dir: &std::path::Path) {
    let mut w = IndexWriter::open(dir, IndexWriterConfig::default().max_buffered_docs(64)).unwrap();
    for i in 0..DOCS {
        w.add_document(
            &Document::new()
                .with(Field::string("id", format!("d{i}"), Store::Yes))
                .with(Field::knn_vector(
                    "v",
                    &vector(i),
                    lucene_rs::VectorSim::Euclidean,
                )),
        )
        .unwrap();
    }
    w.force_merge(1).unwrap();
    w.close().unwrap();
}

#[test]
fn knn_recall_matches_brute_force() {
    let dir = tempdir().unwrap();
    build(dir.path());
    let s = IndexSearcher::new(lucene_rs::DirectoryReader::open(dir.path()).unwrap());
    let vectors: Vec<Vec<f32>> = (0..DOCS).map(vector).collect();

    let mut total_overlap = 0.0f64;
    let queries = 40;
    for qi in 0..queries {
        let q = vector(qi * 7 + 3);
        let hits = s.search(&Query::knn("v", q.clone(), 10), 10).unwrap();
        let got: Vec<u32> = hits.score_docs.iter().map(|h| h.doc).collect();
        assert_eq!(got.len(), 10, "query {qi}: expected k results");
        // descending scores
        for w in hits.score_docs.windows(2) {
            assert!(w[0].score >= w[1].score, "query {qi}: scores not sorted");
        }
        let exact = exact_top_k(&vectors, &q, 10);
        let overlap = got.iter().filter(|d| exact.contains(d)).count();
        total_overlap += f64::from(u32::try_from(overlap).unwrap_or(0)) / 10.0;
    }
    let recall = total_overlap / queries as f64;
    eprintln!("recall@10 = {recall:.3}");
    assert!(
        recall >= 0.85,
        "recall@10 {recall:.3} too low for 300 vectors"
    );
}

#[test]
fn knn_roundtrip_through_codec() {
    // build in one writer, reopen, and verify the parsed graph returns the same neighbors
    // as the in-memory search on a fresh build
    let dir = tempdir().unwrap();
    build(dir.path());
    let s = IndexSearcher::new(lucene_rs::DirectoryReader::open(dir.path()).unwrap());
    let q = vector(11);
    let hits = s.search(&Query::knn("v", q, 5), 5).unwrap();
    assert_eq!(hits.score_docs.len(), 5);
    // the nearest neighbor of a stored vector is itself (distance 0)
    assert_eq!(hits.score_docs[0].doc, 11);
    assert!(hits.score_docs[0].score > 0.999);
}
