//! `sortbench <idx> dump <out>` / `sortbench <idx> bench <warmup> <timed>`: the sorted-query
//! gate against `bench/java/Bench.java`'s sort modes. Six fixed queries over the doc-value
//! index built by `index --doc-values`: match-all and a common-term filter, each sorted by
//! the numeric column `n` and the keyword column `tag`, ascending and descending.

// A measurement tool, not library code: timing math and conversions are fine here.
#![allow(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::arithmetic_side_effects
)]

use lucene_rs::{
    DirectoryReader, FieldDoc, IndexSearcher, MissingValue, Query, Selector, Sort, SortField,
    SortOrder,
};
use std::time::Instant;

struct SortQuery {
    name: &'static str,
    filter: Option<&'static str>,
    field: &'static str,
    order: SortOrder,
    selector: Selector,
}

const fn queries() -> [SortQuery; 6] {
    [
        SortQuery {
            name: "ALL_N_ASC",
            filter: None,
            field: "n",
            order: SortOrder::Asc,
            selector: Selector::Min,
        },
        SortQuery {
            name: "ALL_N_DESC",
            filter: None,
            field: "n",
            order: SortOrder::Desc,
            selector: Selector::Max,
        },
        SortQuery {
            name: "ALL_TAG_ASC",
            filter: None,
            field: "tag",
            order: SortOrder::Asc,
            selector: Selector::Min,
        },
        SortQuery {
            name: "ALL_TAG_DESC",
            filter: None,
            field: "tag",
            order: SortOrder::Desc,
            selector: Selector::Max,
        },
        SortQuery {
            name: "TERM_N_ASC",
            filter: Some("the"),
            field: "n",
            order: SortOrder::Asc,
            selector: Selector::Min,
        },
        SortQuery {
            name: "TERM_TAG_DESC",
            filter: Some("the"),
            field: "tag",
            order: SortOrder::Desc,
            selector: Selector::Max,
        },
    ]
}

fn sort_of(q: &SortQuery) -> Sort {
    Sort::Fields(vec![
        SortField::new(q.field, q.order, MissingValue::Last).selector(q.selector),
    ])
}

fn query_of(q: &SortQuery) -> Query {
    q.filter.map_or_else(
        || Query::MatchAll,
        |term| Query::term(lucene_rs_bench::FIELD, term),
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(idx), Some(mode)) = (args.get(1), args.get(2)) else {
        return Err("usage: sortbench <idx> dump <out> | bench <warmup> <timed>".into());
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
            let hits = searcher.search_after(&query_of(q), &sort_of(q), 10, None)?;
            out.push_str(q.name);
            out.push('\t');
            for (i, h) in hits.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                out.push_str(&h.doc.to_string());
                for v in &h.sort_values {
                    out.push(':');
                    match v {
                        Some(lucene_rs::SortValue::I64(n)) => out.push_str(&n.to_string()),
                        Some(lucene_rs::SortValue::Keyword(s)) => out.push_str(s),
                        _ => out.push('?'),
                    }
                }
            }
            out.push('\n');
        }
        std::fs::write(out_path, out)?;
        return Ok(());
    }
    let warmup: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(5);
    let timed: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(30);
    // one pass over everything first, like Bench.java's cold pass
    for q in &set {
        let _ = searcher.search_after(&query_of(q), &sort_of(q), 10, None)?;
    }
    for _ in 0..warmup {
        for q in &set {
            let _ = searcher.search_after(&query_of(q), &sort_of(q), 10, None)?;
        }
    }
    let mut means = Vec::with_capacity(set.len());
    let mut sink = 0u64;
    #[allow(clippy::arithmetic_side_effects)]
    let mut add_sink = |v: u64| sink = sink.saturating_add(v);
    for q in &set {
        let mut total = 0.0f64;
        for _ in 0..timed {
            let t = Instant::now();
            let hits = searcher.search_after(&query_of(q), &sort_of(q), 10, None)?;
            add_sink(hits.last().map_or(0, |h: &FieldDoc| u64::from(h.doc)));
            total = t.elapsed().as_secs_f64().mul_add(1e6, total);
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
