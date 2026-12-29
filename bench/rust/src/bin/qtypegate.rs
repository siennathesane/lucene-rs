//! `qtypegate <idx> <queries.tsv> dump` / `qtypegate <idx> <queries.tsv> bench <warmup> <timed>`:
//! the new stable term-query-family gate against `bench/java/Bench.java`'s qtype modes.
//! For every query line's first four words: a term range over the first word's two-byte
//! prefix, a term-in-set of {w1, w2, prefix+"e"}, a synonym pair, a disjunction-max pair
//! with tie 0.3, a multi-phrase over slot unions {w1,w2}@0 {w3}@1 (and its sloppy twin at
//! slop 1), and an n-gram phrase over the first four words.

// A measurement tool, not library code: timing math, ASCII term slicing and conversions
// are fine here (corpus tokens are ASCII by construction).
#![allow(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::arithmetic_side_effects,
    clippy::string_slice,
    clippy::indexing_slicing
)]

use lucene_rs::{
    DirectoryReader, IndexSearcher, MultiPhraseQuery, PhraseQuery, Query, SynonymQuery,
};
use lucene_rs_bench::FIELD;
use std::time::Instant;

struct Q {
    name: String,
    query: Query,
}

/// The first `n` words of the line (deduplicated, non-empty).
fn words(line: &str, n: usize) -> Vec<String> {
    let mut out = Vec::new();
    for w in line.split(' ') {
        if !w.is_empty() && !out.contains(&w.to_string()) {
            out.push(w.to_string());
        }
        if out.len() == n {
            break;
        }
    }
    out
}

fn prefix_upper(w: &str) -> String {
    // the exclusive upper end of the two-byte prefix: second byte bumped once
    let b = w.as_bytes();
    if b.len() < 2 || b[1] == u8::MAX {
        let first = b.first().copied().unwrap_or(b'a');
        return String::from_utf8_lossy(&[first, b'z']).into_owned();
    }
    let bumped = [b[0], b[1] + 1];
    String::from_utf8_lossy(&bumped).into_owned()
}

fn queries(path: &str) -> Vec<Q> {
    let mut out = Vec::new();
    for line in std::fs::read_to_string(path).unwrap_or_default().lines() {
        let Some((_, text)) = line.split_once('\t') else {
            continue;
        };
        let ws = words(text, 4);
        if ws.len() < 2 {
            continue;
        }
        let w1 = &ws[0];
        let w2 = &ws[1];
        let w3 = ws.get(2).map_or(w1.as_str(), String::as_str);
        out.push(Q {
            name: format!("RANGE_{w1}"),
            query: Query::term_range(
                FIELD,
                Some(w1.as_bytes()),
                Some(prefix_upper(w1).as_bytes()),
                true,
                false,
            ),
        });
        let w1e = format!("{w1}e");
        let set = [w1.as_bytes(), w2.as_bytes(), w1e.as_bytes()];
        out.push(Q {
            name: format!("IN_SET_{w1}_{w2}"),
            query: Query::term_in_set(FIELD, &set),
        });
        out.push(Q {
            name: format!("SYNONYM_{w1}_{w2}"),
            query: SynonymQuery::new(FIELD).add_term(w1).add_term(w2).build(),
        });
        out.push(Q {
            name: format!("DISMAX_{w1}_{w2}"),
            query: Query::disjunction_max(
                vec![Query::term(FIELD, w1), Query::term(FIELD, w2)],
                0.3,
            )
            .unwrap_or(Query::MatchNone),
        });
        out.push(Q {
            name: format!("MPHRASE_{w1}_{w2}_{w3}"),
            query: MultiPhraseQuery::new(FIELD)
                .terms_at([w1.as_str(), w2.as_str()], 0)
                .term_at(w3, 1)
                .build(),
        });
        out.push(Q {
            name: format!("MPHRASE_SLOPPY_{w1}_{w2}_{w3}"),
            query: MultiPhraseQuery::new(FIELD)
                .terms_at([w1.as_str(), w2.as_str()], 0)
                .term_at(w3, 1)
                .slop(1)
                .build(),
        });
        if ws.len() >= 4 {
            let phrase = ws
                .iter()
                .take(4)
                .enumerate()
                .fold(PhraseQuery::new(FIELD), |p, (i, w)| p.term_at(w, i as u32));
            out.push(Q {
                name: format!("NGRAM_{w1}"),
                query: Query::ngram_phrase(2, phrase),
            });
        }
        if out.len() >= 42 {
            break;
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(idx), Some(queries_path), Some(mode)) = (args.get(1), args.get(2), args.get(3))
    else {
        return Err("usage: qtypegate <idx> <queries> dump | bench <warmup> <timed>".into());
    };
    let reader = DirectoryReader::open(idx)?;
    let searcher = IndexSearcher::new(reader);
    // optional 7th arg: a name substring to keep (profiling one query type)
    let filter = args.get(6).map(String::as_str);
    let set: Vec<Q> = queries(queries_path)
        .into_iter()
        .filter(|q| filter.is_none_or(|f| q.name.contains(f)))
        .collect();
    if mode == "dump" {
        // totals from a full walk: exact distinct docs on both engines
        for q in &set {
            let hits = searcher.search(&q.query, 3_000_000)?;
            let total = hits.total_hits.value;
            let docs: Vec<String> = hits
                .score_docs
                .iter()
                .take(10)
                .map(|h| format!("{}:{:.4}", h.doc, h.score))
                .collect();
            println!("{}\t{}\t{}", q.name, total, docs.join(" "));
        }
        return Ok(());
    }
    let warmup: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(3);
    let timed: usize = args.get(5).and_then(|v| v.parse().ok()).unwrap_or(20);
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
