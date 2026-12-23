//! `rangebench <idx> dump <out>` / `rangebench <idx> bench <warmup> <timed>`: the point-range
//! gate against `bench/java/Bench.java`'s range modes. Five fixed I64 range queries over the
//! point column `n` built by `index --points`, from match-all-wide to highly selective, plus
//! a term-conjunctive range.

// A measurement tool, not library code: timing math and conversions are fine here.
#![allow(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::arithmetic_side_effects,
    clippy::format_push_string
)]

use lucene_rs::{BooleanQuery, DirectoryReader, IndexSearcher, Query};
use std::time::Instant;

struct RangeQuery {
    name: &'static str,
    filter: Option<&'static str>,
    lo: i64,
    hi: i64,
}

const fn queries() -> [RangeQuery; 5] {
    [
        RangeQuery {
            name: "ALL_WIDE",
            filter: None,
            lo: 0,
            hi: 468_866,
        },
        RangeQuery {
            name: "ALL_MID",
            filter: None,
            lo: 100_000,
            hi: 200_000,
        },
        RangeQuery {
            name: "ALL_NARROW",
            filter: None,
            lo: 5_000,
            hi: 5_100,
        },
        RangeQuery {
            name: "TERM_NARROW",
            filter: Some("the"),
            lo: 0,
            hi: 100_000,
        },
        RangeQuery {
            name: "TERM_TINY",
            filter: Some("wikipedia"),
            lo: 250_000,
            hi: 250_010,
        },
    ]
}

fn query_of(q: &RangeQuery) -> Query {
    let range = Query::I64Range {
        field: "n".into(),
        lower: std::ops::Bound::Included(q.lo),
        upper: std::ops::Bound::Included(q.hi),
    };
    match q.filter {
        Some(term) => BooleanQuery::new()
            .filter(Query::term(lucene_rs_bench::FIELD, term))
            .filter(range)
            .build(),
        None => range,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(idx), Some(mode)) = (args.get(1), args.get(2)) else {
        return Err("usage: rangebench <idx> dump <out> | bench <warmup> <timed>".into());
    };
    let reader = DirectoryReader::open(idx)?;
    let searcher = IndexSearcher::new(reader);
    let set = queries();
    if mode == "dump" {
        let Some(out_path) = args.get(3) else {
            return Err("dump needs an output path".into());
        };
        let mut out = String::new();
        for q in &set {
            let query = query_of(q);
            let hits = searcher.search(&query, 10)?;
            let mut docs = String::new();
            for (i, h) in hits.score_docs.iter().enumerate() {
                if i > 0 {
                    docs.push(' ');
                }
                docs.push_str(&h.doc.to_string());
            }
            let relation =
                if hits.total_hits.relation == lucene_rs::search::TotalHitsRelation::EqualTo {
                    "eq"
                } else {
                    "gte"
                };
            out.push_str(&format!(
                "{}\t{}\t{}\t{relation}\t{}\t{docs}\n",
                q.name, q.lo, q.hi, hits.total_hits.value
            ));
        }
        std::fs::write(out_path, out)?;
        return Ok(());
    }
    let warmup: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(5);
    let timed: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(30);
    for q in &set {
        let _ = searcher.count(&query_of(q))?;
    }
    for _ in 0..warmup {
        for q in &set {
            let _ = searcher.count(&query_of(q))?;
        }
    }
    let mut means = Vec::with_capacity(set.len());
    let mut sink = 0u64;
    for q in &set {
        let query = query_of(q);
        let mut total = 0.0f64;
        for _ in 0..timed {
            let t = Instant::now();
            let n = searcher.count(&query)?;
            total = t.elapsed().as_secs_f64().mul_add(1e6, total);
            sink = sink.saturating_add(n);
        }
        means.push(total / timed as f64);
    }
    let mut json = String::from("{\"engine\":\"rust\",\"per_query_us\":{");
    let write = |json: &mut String, name: &str, m: f64| {
        let _ = std::fmt::Write::write_fmt(json, format_args!("\"{name}\":{m:.2},"));
    };
    for (q, m) in set.iter().zip(&means) {
        write(&mut json, q.name, *m);
    }
    json.pop();
    let _ = std::fmt::Write::write_fmt(&mut json, format_args!("}},\"sink\":{sink}}}"));
    println!("{json}");
    Ok(())
}
