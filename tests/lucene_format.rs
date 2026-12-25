//! The Lucene-format round trip: a Rust-written Lucene104 index read back by the
//! Lucene-format reader tiers (container `.si`/`.fnm`/`segments_N`, Lucene90 stored
//! fields, Lucene90 live docs). The reader dispatches per segment on the codec in
//! `.si`, so the same `DirectoryReader` opens either format.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::index::lucene::WriteFormat;
use lucene_rs::*;
use std::path::Path;

fn config(dir: &Path, mode: OpenMode) -> IndexWriter {
    IndexWriter::open(
        dir,
        IndexWriterConfig::new(WhitespaceAnalyzer).write_format(WriteFormat::Lucene104),
    )
    .unwrap_or_else(|_| {
        // Create on a non-empty directory would fail; CreateOrAppend appends.
        let _ = mode;
        IndexWriter::open(
            dir,
            IndexWriterConfig::new(WhitespaceAnalyzer).write_format(WriteFormat::Lucene104),
        )
        .unwrap()
    })
}

#[test]
fn stored_fields_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    {
        let w = config(dir.path(), OpenMode::Create);
        for i in 0..50 {
            let mut d = Document::new();
            d.add(Field::string("id", format!("id{i:02}"), Store::Yes));
            d.add(Field::text("body", format!("body number {i}"), Store::Yes));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
    }
    let reader = DirectoryReader::open(dir.path()).unwrap();
    assert_eq!(reader.num_docs(), 50);
    for i in 0..50u32 {
        let d = reader.document(i).unwrap();
        assert_eq!(d.get_str("id").unwrap(), format!("id{i:02}"), "doc {i}");
        assert_eq!(d.get_str("body").unwrap(), format!("body number {i}"));
    }
}

// Deletes over Lucene-format segments resolve documents through the postings
// reader, which lands with the #43 card; the deletes round trip moves there.

#[test]
fn reopen_sees_new_commit() {
    let dir = tempfile::tempdir().unwrap();
    {
        let w = config(dir.path(), OpenMode::Create);
        let mut d = Document::new();
        d.add(Field::string("id", "a", Store::Yes));
        w.add_document(&d).unwrap();
        w.commit().unwrap();
    }
    let reader = DirectoryReader::open(dir.path()).unwrap();
    assert_eq!(reader.num_docs(), 1);
    {
        let w = config(dir.path(), OpenMode::CreateOrAppend);
        let mut d = Document::new();
        d.add(Field::string("id", "b", Store::Yes));
        w.add_document(&d).unwrap();
        w.commit().unwrap();
    }
    let reopened = reader.reopen().unwrap().unwrap();
    assert_eq!(reopened.num_docs(), 2);
}

#[test]
fn term_search_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    {
        let w = config(dir.path(), OpenMode::Create);
        for i in 0..60u32 {
            let mut d = Document::new();
            d.add(Field::string("id", format!("id{i:02}"), Store::Yes));
            d.add(Field::text(
                "body",
                if i % 3 == 0 {
                    format!("alpha beta number {i}")
                } else if i % 3 == 1 {
                    format!("beta gamma number {i}")
                } else {
                    format!("alpha gamma number {i}")
                },
                Store::No,
            ));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
    }
    let reader = DirectoryReader::open(dir.path()).unwrap();
    let searcher = IndexSearcher::new(reader);
    // alpha: i % 3 in {0, 2}; beta: {0, 1}; gamma: {1, 2} — 40 docs each
    for (term, want) in [("alpha", 40u64), ("beta", 40), ("gamma", 40), ("absent", 0)] {
        let total = searcher
            .count(&Query::Term(Term::new("body", term)))
            .unwrap();
        assert_eq!(total, want, "term '{term}'");
    }
    // a wildcard over all the terms matches every document (count() over a
    // multi-term query is the approximate df sum; search for the exact set)
    let hits = searcher.search(&Query::wildcard("body", "*"), 100).unwrap();
    assert_eq!(hits.total_hits.value, 60, "wildcard doc set");
    // phrase: "alpha beta" hits the i % 3 == 0 docs
    let phrase = searcher
        .count(&PhraseQuery::new("body").term("alpha").term("beta").build())
        .unwrap();
    assert_eq!(phrase, 20, "phrase alpha beta");
}
