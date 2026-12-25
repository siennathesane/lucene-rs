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
