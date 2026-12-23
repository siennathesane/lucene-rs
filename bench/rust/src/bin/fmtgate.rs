//! `fmtgate <idx> <corpus>`: functional interop gate — open an index written by ANY
//! implementation of FORMAT.md (the M7 gate points it at the Java reference writer's
//! output), then verify the document count, every stored body against the corpus, and
//! term-search counts against corpus-side expectations. The read-side twin of
//! `bench/java/FormatReader.java`, which verifies the Rust writer's output the same way.

// A verification tool: line splitting and modulo on corpus data are fine here.
#![allow(clippy::arithmetic_side_effects, clippy::indexing_slicing)]

use lucene_rs::{DirectoryReader, IndexSearcher, Query};
use lucene_rs_bench::FIELD;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (Some(idx), Some(corpus)) = (std::env::args().nth(1), std::env::args().nth(2)) else {
        return Err("usage: fmtgate <idx> <corpus>".into());
    };
    let corpus_text = std::fs::read_to_string(corpus)?;
    let lines: Vec<&str> = corpus_text.lines().collect();

    let searcher = IndexSearcher::new(DirectoryReader::open(idx)?);
    let n = usize::try_from(searcher.reader().num_docs())?;
    if n != lines.len() {
        return Err(format!("doc count {n} != corpus {}", lines.len()).into());
    }

    // every stored body must round-trip exactly
    for (i, line) in lines.iter().enumerate() {
        let doc = searcher.doc(u32::try_from(i)?)?;
        let Some(body) = doc.get_str(FIELD) else {
            return Err(format!("doc {i}: missing {FIELD}").into());
        };
        if body != *line {
            return Err(format!("doc {i}: stored body mismatch").into());
        }
    }

    // term searches must agree with corpus-side counts
    let mut checks = 0usize;
    for line in lines.iter().step_by(10) {
        let Some(token) = line.split_whitespace().next() else {
            continue;
        };
        let expected = lines
            .iter()
            .filter(|l| l.split_whitespace().any(|t| t == token))
            .count();
        let q = Query::term(FIELD, token);
        let got = usize::try_from(searcher.count(&q)?)?;
        if got != expected {
            return Err(format!("term {token:?}: count {got} != {expected}").into());
        }
        checks += 1;
    }
    // a term no document contains
    let absent = searcher.count(&Query::term(FIELD, "\u{0}fmtgate-absent"))?;
    if absent != 0 {
        return Err(format!("absent term matched {absent}").into());
    }

    println!(
        "{{\"engine\":\"rust-fmtgate\",\"docs\":{n},\"stored_ok\":true,\"term_checks\":{checks}}}"
    );
    Ok(())
}
