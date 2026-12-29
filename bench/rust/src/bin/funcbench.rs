//! `funcbench <idx> bench <warmup> <timed>`: the function-score/range gate
//! against `bench/java/Bench.java`'s funcbench mode. Match-all scored by the
//! "n" doc values (REPLACE), plus a function-range over the same values.

// A measurement tool, not library code: timing math and conversions are fine here.
#![allow(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::arithmetic_side_effects,
    clippy::format_push_string
)]

use lucene_rs::{
    DirectoryReader, DoubleValuesSource, FunctionRangeQuery, FunctionScoreQuery, IndexSearcher,
    Query,
};
use std::time::Instant;

struct FuncQuery {
    name: &'static str,
    query: Query,
}

fn queries() -> [FuncQuery; 2] {
    [
        FuncQuery {
            name: "FUNC_SCORE_ALL",
            query: Query::FunctionScore(Box::new(
                lucene_rs::search::function::FunctionScoreQuery::new(
                    Query::MatchAll,
                    DoubleValuesSource::field("n"),
                ),
            )),
        },
        FuncQuery {
            name: "FUNC_RANGE_MID",
            query: Query::FunctionRange(Box::new(
                lucene_rs::search::function::FunctionRangeQuery::new(
                    DoubleValuesSource::field("n"),
                    std::ops::Bound::Included(100_000.0),
                    std::ops::Bound::Included(200_000.0),
                ),
            )),
        },
    ]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(idx), Some(mode)) = (args.get(1), args.get(2)) else {
        return Err("usage: funcbench <idx> bench <warmup> <timed>".into());
    };
    let reader = DirectoryReader::open(idx)?;
    let searcher = IndexSearcher::new(reader);
    let set = queries();
    if mode == "funcdump" {
        for q in &set {
            let hits = searcher.search(&q.query, 10)?;
            let docs: Vec<String> = hits.score_docs.iter().map(|h| h.doc.to_string()).collect();
            println!("{}\t{}\t{}", q.name, hits.total_hits.value, docs.join(" "));
        }
        return Ok(());
    }
    let warmup: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(5);
    let timed: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(30);
    let mut sink = 0u64;
    for q in &set {
        sink += searcher.count(&q.query)?;
    }
    for _ in 0..warmup {
        for q in &set {
            sink += searcher.count(&q.query)?;
        }
    }
    let mut means = Vec::with_capacity(set.len());
    for q in &set {
        let mut total = 0.0f64;
        for _ in 0..timed {
            let t = Instant::now();
            let n = searcher.count(&q.query)?;
            total = t.elapsed().as_secs_f64().mul_add(1e6, total);
            sink += n;
        }
        means.push(total / timed as f64);
    }
    let mut json = String::from("{\"engine\":\"rust\",\"per_query_us\":{");
    for (i, (q, m)) in set.iter().zip(&means).enumerate() {
        let _ = std::fmt::Write::write_fmt(&mut json, format_args!("\"{}\":{m:.2}", q.name));
        if i + 1 < set.len() {
            json.push(',');
        }
    }
    json.push_str("},\"sink\":");
    let _ = std::fmt::Write::write_fmt(&mut json, format_args!("{sink}}}"));
    println!("{json}");
    Ok(())
}
