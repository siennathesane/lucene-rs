//! `slopdiff <docs-file> <queries-file>`: the differential oracle for
//! sloppy phrase matching. Rebuilds the same index from the doc lines, runs the same
//! phrase queries at the same slops, and compares full doc-id sets against the Java
//! `SlopDiff` output.

// A measurement tool, not library code.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::indexing_slicing
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::{Document, Field, FieldType, IndexOptions, IndexWriter, IndexWriterConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (Some(docs_path), Some(queries_path)) = (std::env::args().nth(1), std::env::args().nth(2))
    else {
        return Err("usage: slopdiff <docs> <queries>".into());
    };
    let dir = std::env::temp_dir().join(format!("slopdiff-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let config = IndexWriterConfig::new(WhitespaceAnalyzer)
        .ram_buffer_size_mb(64)
        .open_mode(OpenMode::Create);
    let mut w = IndexWriter::open(&dir, config)?;
    for line in std::fs::read_to_string(&docs_path)?.lines() {
        let ft = FieldType::TEXT.with_index_options(IndexOptions::DocsAndFreqsAndPositions);
        w.add_document(&Document::new().with(Field::new("body", line, ft)))?;
    }
    w.force_merge(1)?;
    w.close()?;
    let s = lucene_rs::IndexSearcher::new(lucene_rs::DirectoryReader::open(&dir)?);

    let mut mismatches = 0u32;
    let mut checked = 0u32;
    for line in std::fs::read_to_string(&queries_path)?.lines() {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() < 4 {
            continue;
        }
        let name = parts[0];
        let slop: u32 = parts[1].parse()?;
        let terms: Vec<&str> = parts[2].split_whitespace().collect();
        let mut builder = lucene_rs::PhraseQuery::new("body").slop(slop);
        for t in &terms {
            builder = builder.term(*t);
        }
        let hits = s.search(&builder.build(), 100_000)?;
        let mut got: Vec<u32> = hits.score_docs.iter().map(|h| h.doc).collect();
        got.sort_unstable();
        let want: Vec<u32> = parts[3]
            .split_whitespace()
            .filter_map(|x| x.parse().ok())
            .collect();
        checked += 1;
        if got != want {
            mismatches += 1;
            if mismatches <= 300 {
                eprintln!(
                    "MISMATCH {name} slop {slop} got {} want {}",
                    got.len(),
                    want.len()
                );
            }
        }
    }
    println!("{checked} queries, {mismatches} mismatches");
    if mismatches > 0 {
        std::process::exit(1);
    }
    Ok(())
}
