//! `fuzzbench <idx> <queries> dump <out>` / `fuzzbench <idx> <queries> bench <warmup> <timed>`:
//! the multi-term-query gate against `bench/java/Bench.java`'s fuzz modes. For every term in
//! the query file (deterministic derivation, mirrored by the Java harness): a prefix query
//! on the first two bytes, a wildcard `<first-char>*`, and a fuzzy query at edit distance 1.

// A measurement tool, not library code: timing math, ASCII term slicing and conversions
// are fine here (corpus tokens are ASCII by construction).
#![allow(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::arithmetic_side_effects,
    clippy::string_slice,
    clippy::indexing_slicing,
    clippy::unnecessary_lazy_evaluations,
    clippy::format_push_string
)]
// A measurement tool, not library code: timing math and conversions are fine here.
use lucene_rs::{DirectoryReader, IndexSearcher, Query};
use lucene_rs_bench::FIELD;
use std::time::Instant;

struct FuzzQuery {
    name: String,
    query: Query,
}

fn queries(path: &str) -> Vec<FuzzQuery> {
    let mut out = Vec::new();
    for line in std::fs::read_to_string(path).unwrap_or_default().lines() {
        let Some((_, terms)) = line.split_once('\t') else {
            continue;
        };
        for term in terms.split(' ') {
            if term.len() < 2 {
                continue;
            }
            let prefix = &term[..2];
            out.push(FuzzQuery {
                name: format!("PREFIX_{term}"),
                query: Query::prefix(FIELD, prefix),
            });
            let first = &term[..1];
            out.push(FuzzQuery {
                name: format!("WILD_{term}"),
                query: Query::wildcard(FIELD, format!("{first}*")),
            });
            out.push(FuzzQuery {
                name: format!("FUZZY_{term}"),
                query: Query::fuzzy(FIELD, term, 1).unwrap_or_else(|_| Query::MatchNone),
            });
        }
        if out.len() >= 60 {
            break;
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(idx), Some(queries_path), Some(mode)) = (args.get(1), args.get(2), args.get(3))
    else {
        return Err("usage: fuzzbench <idx> <queries> dump <out> | bench <warmup> <timed>".into());
    };
    let reader = DirectoryReader::open(idx)?;
    let searcher = IndexSearcher::new(reader);
    let set = queries(queries_path);
    if mode == "dump" {
        let Some(out_path) = args.get(4) else {
            return Err("dump needs an output path".into());
        };
        let mut out = String::new();
        for q in &set {
            // exact match-set comparison: Lucene's fuzzy count() is approximate
            let hits = searcher.search(&q.query, 3_000_000)?;
            let mut docs: Vec<u64> = hits.score_docs.iter().map(|h| u64::from(h.doc)).collect();
            docs.sort_unstable();
            let mut line = String::new();
            for (i, d) in docs.iter().enumerate() {
                if i > 0 {
                    line.push(' ');
                }
                line.push_str(&d.to_string());
            }
            out.push_str(&format!("{}\t{line}\n", q.name));
        }
        std::fs::write(out_path, out)?;
        return Ok(());
    }
    let warmup: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(3);
    let timed: usize = args.get(5).and_then(|v| v.parse().ok()).unwrap_or(20);
    for q in &set {
        let _ = searcher.count(&q.query)?;
    }
    for _ in 0..warmup {
        for q in &set {
            let _ = searcher.count(&q.query)?;
        }
    }
    let mut means = Vec::with_capacity(set.len());
    let mut sink = 0u64;
    for q in &set {
        let mut total = 0.0f64;
        for _ in 0..timed {
            let t = Instant::now();
            let n = searcher.count(&q.query)?;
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
        write(&mut json, &q.name, *m);
    }
    json.pop();
    let _ = std::fmt::Write::write_fmt(&mut json, format_args!("}},\"sink\":{sink}}}"));
    println!("{json}");
    Ok(())
}
