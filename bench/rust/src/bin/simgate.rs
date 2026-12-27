//! `simgate <index-dir> <corpus.txt> <out.txt> [write]` — the lucene-rs twin of
//! `bench/java/SimGate.java` (#26): index the two-field corpus when `write` is passed
//! and the directory is missing, then search with per-field similarities (body =
//! `LMDirichlet`, title = BM25) and dump the top-10 per query for byte comparison.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::indexing_slicing,
    clippy::panic_in_result_fn,
    clippy::too_many_lines
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::search::SimilarityConfig;
use lucene_rs::search::query::{BooleanQuery, Occur};
use lucene_rs::{
    DirectoryReader, Document, Field, IndexSearcher, IndexWriter, IndexWriterConfig, Query,
};
use std::fmt::Write;
use std::path::Path;

fn term_q(field: &str, word: &str) -> Query {
    Query::term(field, word)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let idx_arg = args
        .next()
        .ok_or("usage: simgate <idx> <corpus> <out> [write]")?;
    let idx = Path::new(&idx_arg);
    let corpus_path = args
        .next()
        .ok_or("usage: simgate <idx> <corpus> <out> [write]")?;
    let out_path = args
        .next()
        .ok_or("usage: simgate <idx> <corpus> <out> [write]")?;
    let write = args.next().as_deref() == Some("write");
    let corpus: Vec<String> = std::fs::read_to_string(&corpus_path)?
        .lines()
        .map(str::to_string)
        .collect();

    if write && !idx.exists() {
        let w = IndexWriter::open(
            idx,
            IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
        )?;
        for line in &corpus {
            if line.is_empty() {
                continue;
            }
            let (title, body) = line.split_once('|').unwrap_or((line.as_str(), ""));
            w.add_document(
                &Document::new()
                    .with(Field::text("title", title, lucene_rs::Store::No))
                    .with(Field::text("body", body, lucene_rs::Store::No)),
            )?;
        }
        w.commit()?;
        w.close()?;
    }

    let reader = DirectoryReader::open(idx)?;
    let s = IndexSearcher::new(reader)
        .field_similarity("body", SimilarityConfig::LmDirichlet { mu: 2000.0 });
    let queries: Vec<(&str, Query)> = vec![
        ("body:quick", term_q("body", "quick")),
        ("body:fox", term_q("body", "fox")),
        ("title:quick", term_q("title", "quick")),
        ("title:dog", term_q("title", "dog")),
        (
            "body:quick title:quick",
            BooleanQuery::new()
                .clause(term_q("body", "quick"), Occur::Should)
                .clause(term_q("title", "quick"), Occur::Should)
                .build(),
        ),
        (
            "body:fox title:dog",
            BooleanQuery::new()
                .clause(term_q("body", "fox"), Occur::Should)
                .clause(term_q("title", "dog"), Occur::Should)
                .build(),
        ),
    ];
    let mut out = String::new();
    for (label, q) in &queries {
        let top = s.search(q, 10)?;
        let mut ids = String::new();
        let mut scores = String::new();
        for h in &top.score_docs {
            if !ids.is_empty() {
                ids.push(',');
                scores.push(',');
            }
            ids.push_str(&h.doc.to_string());
            let _ = write!(scores, "{:08x}", h.score.to_bits());
        }
        out.push_str(label);
        out.push('\t');
        out.push_str(&ids);
        out.push('\t');
        out.push_str(&scores);
        out.push('\n');
    }
    std::fs::write(out_path, out)?;
    println!("simgate OK {} queries", queries.len());
    Ok(())
}
