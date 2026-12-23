//! Sloppy phrase semantics (Lucene's `SloppyPhraseMatcher`): a match needs positions for
//! every term whose adjusted spread (`max - min` of position - query offset) is <= slop;
//! repeated terms may not reuse one document position. The cases below were verified
//! against Lucene 10.6.1 by the bench/java/SlopDiff.java + slopdiff differential harness
//! (400 docs, 300 random phrases, slops 0-4, exact doc-set equality).
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::{Document, Field, FieldType, IndexSearcher, IndexWriter, IndexWriterConfig};

fn hits(dir: &std::path::Path, slop: u32, terms: &[&str]) -> Vec<u32> {
    let s = IndexSearcher::new(lucene_rs::DirectoryReader::open(dir).unwrap());
    let mut pq = lucene_rs::PhraseQuery::new("body").slop(slop);
    for t in terms {
        pq = pq.term(*t);
    }
    assert_eq!(pq.slop, slop);
    let q = pq.build();
    let mut got: Vec<u32> = s
        .search(&q, 100)
        .unwrap()
        .score_docs
        .iter()
        .map(|h| h.doc)
        .collect();
    got.sort_unstable();
    got
}

#[test]
fn sloppy_phrase_semantics() {
    let dir = std::env::temp_dir().join(format!("sloppy-phrases-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ft = FieldType::TEXT;
    let mut w = IndexWriter::open(
        &dir,
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .ram_buffer_size_mb(8)
            .open_mode(OpenMode::Create),
    )
    .unwrap();
    // doc 0: "d a" reversed (spread 2), doc 1: three-gap (spread 3), doc 2: exact
    for body in ["b g a d g h a f", "d x x x a", "d a"] {
        w.add_document(&Document::new().with(Field::new("body", body, ft)))
            .unwrap();
    }
    w.force_merge(1).unwrap();
    w.close().unwrap();

    assert_eq!(hits(&dir, 0, &["d", "a"]), [2]);
    // a transposed pair costs 2
    assert_eq!(hits(&dir, 1, &["d", "a"]), [2]);
    assert_eq!(hits(&dir, 2, &["d", "a"]), [0, 2]);
    // three inserted positions cost 3
    assert_eq!(hits(&dir, 3, &["d", "a"]), [0, 1, 2]);
    std::fs::remove_dir_all(&dir).ok();
}
