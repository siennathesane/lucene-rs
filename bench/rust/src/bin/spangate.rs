//! `spangate <index-dir> <corpus.txt> <queries.txt> <out.txt>` — the lucene-rs twin of
//! `bench/java/SpanGate.java` (#34): index the shared corpus when the directory is
//! missing, run the shared span query battery, and dump per-query
//! "querySpec<TAB>count<TAB>docIds<TAB>firstScoreHex" lines that must be byte-identical
//! across the two engines. Query specs: `NEAR<slop>O|U<TAB>terms...`, `OR<TAB>terms...`,
//! `FIRST<end><TAB>term`; field is `body`.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::indexing_slicing,
    clippy::panic_in_result_fn
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::search::span::SpanQuery;
use lucene_rs::{
    DirectoryReader, Document, Field, IndexSearcher, IndexWriter, IndexWriterConfig, Query, Store,
};
use std::fmt::Write;
use std::path::Path;

fn parse_query(spec: &str) -> Result<SpanQuery, String> {
    let Some((head, terms)) = spec.split_once('\t') else {
        return Err(format!("bad query spec {spec:?}"));
    };
    let terms: Vec<&str> = terms.split(' ').collect();
    let leaf = |s: &str| SpanQuery::term(s);
    if let Some(rest) = head.strip_prefix("NEAR") {
        let (slop, order) = rest.split_at(rest.len().saturating_sub(1));
        let slop: u32 = slop
            .parse()
            .map_err(|e| format!("bad slop in {spec:?}: {e}"))?;
        Ok(SpanQuery::near(
            terms.iter().map(|s| leaf(s)).collect::<Vec<_>>(),
            slop,
            order == "O",
        ))
    } else if head == "OR" {
        Ok(SpanQuery::or(
            terms.iter().map(|s| leaf(s)).collect::<Vec<_>>(),
        ))
    } else if let Some(end) = head.strip_prefix("FIRST") {
        let end: u32 = end
            .parse()
            .map_err(|e| format!("bad end in {spec:?}: {e}"))?;
        Ok(SpanQuery::first(leaf(terms[0]), end))
    } else {
        Err(format!("unknown query spec {head:?}"))
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: spangate <index-dir> <corpus.txt> <queries.txt> <out.txt>";
    let mut args = std::env::args().skip(1);
    let idx_arg = args.next().ok_or(usage)?;
    let idx = Path::new(&idx_arg);
    let corpus_path = args.next().ok_or(usage)?;
    let queries_path = args.next().ok_or(usage)?;
    let out_path = args.next().ok_or(usage)?;
    let corpus: Vec<String> = std::fs::read_to_string(&corpus_path)?
        .lines()
        .map(str::to_string)
        .collect();

    if !idx.exists() {
        let w = IndexWriter::open(
            idx,
            IndexWriterConfig::new(WhitespaceAnalyzer)
                .ram_buffer_size_mb(8)
                .open_mode(OpenMode::Create),
        )?;
        for line in &corpus {
            w.add_document(&Document::new().with(Field::text("body", line.as_str(), Store::No)))?;
        }
        w.commit()?;
        w.close()?;
    }

    let reader = DirectoryReader::open(idx)?;
    let n = usize::try_from(reader.num_docs()).unwrap_or(1);
    assert_eq!(
        reader.num_docs() as usize,
        corpus.len(),
        "num_docs != corpus"
    );
    let s = IndexSearcher::new(reader);

    let queries: Vec<String> = std::fs::read_to_string(&queries_path)?
        .lines()
        .map(str::to_string)
        .collect();
    let mut out = String::new();
    for spec in &queries {
        if spec.is_empty() {
            continue;
        }
        let q: Query = parse_query(spec)?.build("body");
        let top = s.search(&q, n)?;
        let ids: Vec<String> = top.score_docs.iter().map(|h| h.doc.to_string()).collect();
        let first = top.score_docs.first().map_or(0.0f32, |h| h.score);
        out.push_str(spec);
        out.push('\t');
        out.push_str(&top.total_hits.value.to_string());
        out.push('\t');
        out.push_str(&ids.join(","));
        out.push('\t');
        let _ = write!(out, "{:08x}", first.to_bits());
        out.push('\n');
    }
    std::fs::write(out_path, out)?;
    println!("spangate OK {} queries", queries.len());
    Ok(())
}
