//! `knnbench <idx> dump <out>` / `knnbench <idx> bench <warmup> <timed>`: the knn gate
//! against `bench/java/Bench.java`'s knn modes. 100 query vectors derived deterministically
//! from document ordinals (`lucene_rs_bench::doc_vector`); k = 10, Euclidean, dim 32 (the
//! indexers' `--vectors 32`). The dump compares the HNSW top-10 against brute force exact
//! top-10 (recall@10), the bench times graph searches.

// A measurement tool, not library code: timing math and conversions are fine here.
#![allow(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::arithmetic_side_effects,
    clippy::format_push_string,
    clippy::indexing_slicing,
    clippy::needless_range_loop
)]

use lucene_rs::{DirectoryReader, IndexSearcher, Query, VectorSim};
use std::time::Instant;

const FIELD: &str = "vec";
const DIM: usize = 32;
const K: usize = 10;
const QUERIES: usize = 100;

fn query_vectors(n_docs: usize) -> Vec<Vec<f32>> {
    (0..QUERIES)
        .map(|i| lucene_rs_bench::doc_vector(u64::try_from((i * 9_973) % n_docs).unwrap_or(0), DIM))
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(idx), Some(mode)) = (args.get(1), args.get(2)) else {
        return Err("usage: knnbench <idx> dump <out> | bench <warmup> <timed>".into());
    };
    let reader = DirectoryReader::open(idx)?;
    let searcher = IndexSearcher::new(reader);
    let field = searcher
        .vector_field(FIELD)
        .ok_or("index has no vector field \"vec\"")?;
    let n = field.len();
    let queries = query_vectors(n);

    if mode == "dump" {
        let Some(out_path) = args.get(3) else {
            return Err("dump needs an output path".into());
        };
        let mut out = String::new();
        for (i, q) in queries.iter().enumerate() {
            // exact brute force over every stored vector
            let mut exact: Vec<(u32, f32)> = (0..n)
                .map(|d| {
                    (
                        u32::try_from(d).unwrap_or(u32::MAX),
                        VectorSim::Euclidean.score(q, field.vector(d)),
                    )
                })
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            exact.truncate(K);
            let approx = searcher.search(
                &Query::knn(FIELD, q.clone(), u32::try_from(K).unwrap_or(1)),
                K,
            )?;
            let ids = |docs: &[lucene_rs::ScoreDoc]| -> String {
                docs.iter()
                    .map(|h| h.doc.to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let exact_ids = exact
                .iter()
                .map(|(d, _)| d.to_string())
                .collect::<Vec<_>>()
                .join(" ");
            out.push_str(&format!(
                "Q{i}\t{}\t{}\n",
                ids(&approx.score_docs),
                exact_ids
            ));
        }
        std::fs::write(out_path, out)?;
        return Ok(());
    }

    let warmup: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(3);
    let timed: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(20);
    let query = |i: usize| Query::knn(FIELD, queries[i].clone(), u32::try_from(K).unwrap_or(1));
    for i in 0..QUERIES {
        let _ = searcher.search(&query(i), K)?;
    }
    for _ in 0..warmup {
        for i in 0..QUERIES {
            let _ = searcher.search(&query(i), K)?;
        }
    }
    let mut means = vec![0.0f64; QUERIES];
    let mut sink = 0u64;
    for i in 0..QUERIES {
        let mut total = 0.0f64;
        for _ in 0..timed {
            let t = Instant::now();
            let hits = searcher.search(&query(i), K)?;
            total = t.elapsed().as_secs_f64().mul_add(1e6, total);
            sink = sink.saturating_add(u64::try_from(hits.score_docs.len()).unwrap_or(0));
        }
        means[i] = total / timed as f64;
    }
    let mut json = String::from("{\"engine\":\"rust\",\"per_query_us\":{");
    for (i, m) in means.iter().enumerate() {
        let _ = std::fmt::Write::write_fmt(&mut json, format_args!("\"Q{i}\":{m:.2},"));
    }
    json.pop();
    let _ = std::fmt::Write::write_fmt(&mut json, format_args!("}},\"sink\":{sink}}}"));
    println!("{json}");
    Ok(())
}
