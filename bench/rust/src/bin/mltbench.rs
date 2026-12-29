//! `mltbench <idx> bench <warmup> <timed>`: the more-like-this gate against
//! `bench/java/Bench.java`'s mltbench mode — a fixed like-text over the body
//! field; the query is built once, then only the search is timed.

// A measurement tool, not library code: timing math, conversions and the
// accumulation arithmetic are fine here.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::suboptimal_flops
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::search::mlt::MoreLikeThisQuery;
use lucene_rs::{DirectoryReader, IndexSearcher};
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(idx), Some(mode)) = (args.get(1), args.get(2)) else {
        return Err("usage: mltbench <idx> bench <warmup> <timed>".into());
    };
    if mode != "bench" {
        return Err("mode must be bench".into());
    }
    let reader = DirectoryReader::open(idx)?;
    let searcher = IndexSearcher::new(reader);
    let mlt = MoreLikeThisQuery::new(
        ["body"],
        "rust search engine language compiler",
        Arc::new(WhitespaceAnalyzer),
    )
    .min_term_freq(1)
    .min_doc_freq(1)
    .max_query_terms(5);
    let query = searcher.more_like_this_query(&mlt)?;
    let warmup: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(5);
    let timed: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(30);
    let mut sink = 0u64;
    sink += searcher.search(&query, 10)?.total_hits.value;
    for _ in 0..warmup {
        sink += searcher.search(&query, 10)?.total_hits.value;
    }
    let mut total = 0.0f64;
    for _ in 0..timed {
        let t = Instant::now();
        let hits = searcher.search(&query, 10)?;
        total += t.elapsed().as_secs_f64() * 1e6;
        sink += hits.total_hits.value;
    }
    println!(
        "{{\"engine\":\"rust\",\"per_query_us\":{{\"MLT\":{:.2}}},\"sink\":{sink}}}",
        total / timed as f64
    );
    Ok(())
}
