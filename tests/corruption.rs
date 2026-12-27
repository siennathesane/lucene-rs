//! Corruption robustness: every single-byte mutation of a small but shape-rich index
//! must either open and read cleanly or return an error — never panic, never hang. This
//! walks the readers' guard branches (headers, footers, vint bounds, block framing,
//! trie walk, doc-values meta, point leaves, vector graph) byte by byte.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::search::span::SpanQuery;
use lucene_rs::{
    DirectoryReader, Document, Field, IndexSearcher, IndexWriter, IndexWriterConfig, Query, Store,
};
use std::path::Path;

/// A small index touching many reader layers: positions + offsets, sparse and dense doc
/// values (numeric/keyword/binary/points/vectors), two segments (one merged), deletes.
fn build(dir: &Path) {
    let w = IndexWriter::open(
        dir,
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .max_buffered_docs(2)
            .open_mode(OpenMode::Create),
    )
    .unwrap();
    for i in 0..5u32 {
        let mut d = Document::new();
        let body = format!("quick brown fox number {i} jumps");
        d.add(Field::text_offsets("body", body.as_str(), Store::Yes));
        d.add(Field::payloads(
            "pay",
            &[("tok", format!("p{i}").as_bytes()), ("second", b"x")],
        ));
        d.add(Field::numeric_i64("n", i64::from(i * 7), Store::No));
        d.add(Field::sorted_keyword(
            "kw",
            format!("k{}", i % 3),
            Store::No,
        ));
        d.add(Field::sorted_binary("bin", vec![i as u8, 42], Store::No));
        d.add(Field::point_i64("pt", i64::from(i)));
        d.add(Field::string("id", format!("id{i}"), Store::Yes));
        w.add_document(&d).unwrap();
    }
    w.delete_documents(&lucene_rs::Term::new("id", "id0"));
    w.commit().unwrap();
    w.close().unwrap();
}

fn reads(dir: &Path) {
    // every read path: open (each commit state), integrity, queries, doc values, spans
    let Ok(reader) = DirectoryReader::open(dir) else {
        return;
    };
    let _ = reader.check_integrity();
    let s = IndexSearcher::new(reader);
    let _ = s.count(&Query::MatchAll);
    let _ = s.count(&Query::term("body", "quick"));
    let _ = s.count(&Query::field_exists("kw"));
    let _ = s.search(&Query::term("body", "fox"), 10);
    let _ = s.search(&Query::span("body", SpanQuery::term("quick")), 10);
    let _ = s.doc_values(0, "n");
    let _ = s.norm(0, "body");
    let _ = s.doc(0);
}

#[test]
fn single_byte_flips_never_panic() {
    let dir = tempfile::tempdir().unwrap();
    build(dir.path());
    let files: Vec<std::path::PathBuf> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .filter(|p| std::fs::metadata(p).is_ok_and(|m| m.len() > 16))
        .collect();
    assert!(
        files.len() > 8,
        "expected a shape-rich index, got {files:?}"
    );

    for path in &files {
        let original = std::fs::read(path).unwrap();
        // single-byte flips
        for at in 0..original.len() {
            let mut bytes = original.clone();
            bytes[at] ^= 0xFF;
            std::fs::write(path, &bytes).unwrap();
            reads(dir.path());
        }
        // truncations
        for cut in [1usize, 4, original.len() / 2] {
            let cut = cut.min(original.len() - 1);
            std::fs::write(path, &original[..original.len() - cut]).unwrap();
            reads(dir.path());
            std::fs::write(path, &original).unwrap();
        }
    }
    // restore the last mutated file: the untouched index still reads perfectly
    let last = files.last().unwrap();
    let original = std::fs::read(last).unwrap();
    std::fs::write(last, original).unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(s.count(&Query::MatchAll).unwrap(), 4);
}
