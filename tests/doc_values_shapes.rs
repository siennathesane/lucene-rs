//! Doc-values reader shapes (#44/#50 follow-up coverage): multi-valued keyword and
//! numeric columns (`SORTED_SET` / `SORTED_NUMERIC`), binary columns, sparse docs (missing
//! values between present ones) and long values that span the terms-dict LZ4 blocks —
//! every value read back exactly after reopen and force-merge.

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
use lucene_rs::{DirectoryReader, Document, Field, IndexWriter, IndexWriterConfig, SortValue};

fn expected_kw(doc: u32) -> Vec<String> {
    match doc % 4 {
        0 => vec![format!("k{doc}"), "shared".into()],
        1 => vec!["shared".into()],
        2 => vec![
            "shared".into(),
            format!("long-value-{doc}-with-a-lot-of-text-to-push-past-the-lz4-block-boundary"),
        ],
        _ => Vec::new(), // sparse: no values at all
    }
}

fn expected_bin(doc: u32) -> Option<Vec<u8>> {
    (doc % 3 != 2).then(|| vec![doc as u8, 0xAB, (doc % 251) as u8])
}

fn expected_n(doc: u32) -> Vec<i64> {
    match doc % 3 {
        0 => vec![i64::from(doc), i64::from(doc) * 7, -i64::from(doc)],
        1 => vec![-42],
        _ => Vec::new(),
    }
}

fn build(dir: &std::path::Path, n: u32) {
    let w = IndexWriter::open(
        dir,
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .ram_buffer_size_mb(8)
            .open_mode(OpenMode::Create),
    )
    .unwrap();
    for doc in 0..n {
        let mut d = Document::new().with(Field::text("body", "indexed text", lucene_rs::Store::No));
        for k in expected_kw(doc) {
            d.add(Field::sorted_keyword("kw", k, lucene_rs::Store::No));
        }
        if let Some(b) = expected_bin(doc) {
            d.add(Field::sorted_binary("bin", b, lucene_rs::Store::No));
        }
        for v in expected_n(doc) {
            d.add(Field::numeric_i64("n", v, lucene_rs::Store::No));
        }
        w.add_document(&d).unwrap();
        if doc % 7 == 6 {
            w.commit().unwrap();
        }
    }
    w.commit().unwrap();
    w.close().unwrap();
}

fn check(dir: &std::path::Path, n: u32) {
    let s = lucene_rs::IndexSearcher::new(DirectoryReader::open(dir).unwrap());
    for doc in 0..n {
        let want_kw = expected_kw(doc);
        let got_kw: Vec<String> = s
            .doc_values(doc, "kw")
            .iter()
            .filter_map(|v| match v {
                SortValue::Keyword(k) => Some(k.clone()),
                _ => None,
            })
            .collect();
        // sorted keyword columns read in dictionary order
        let mut want_kw = want_kw;
        want_kw.sort();
        assert_eq!(got_kw, want_kw, "doc {doc} kw");

        let want_bin = expected_bin(doc);
        let got_bin = s
            .doc_values(doc, "bin")
            .iter()
            .filter_map(|v| match v {
                SortValue::Binary(b) => Some(b.clone()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(got_bin.as_slice(), want_bin.as_slice(), "doc {doc} bin");

        let mut want_n = expected_n(doc);
        let got_n: Vec<i64> = s
            .doc_values(doc, "n")
            .iter()
            .filter_map(|v| match v {
                SortValue::I64(x) => Some(*x),
                _ => None,
            })
            .collect();
        // sorted numeric columns read in ascending value order
        want_n.sort_unstable();
        assert_eq!(got_n, want_n, "doc {doc} n");
    }
}

#[test]
fn doc_value_shapes_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    build(dir.path(), 60);
    check(dir.path(), 60);
    // reopen path (fresh reader on the committed state) is covered by check above;
    // the merged path rewrites every column through the merge machinery
    let w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::CreateOrAppend),
    )
    .unwrap();
    w.force_merge(1).unwrap();
    w.commit().unwrap();
    w.close().unwrap();
    check(dir.path(), 60);
}

#[test]
fn doc_value_shapes_survive_reopen_and_append() {
    let dir = tempfile::tempdir().unwrap();
    build(dir.path(), 30);
    // append more docs in a second segment: cross-segment columns merge at reopen
    let w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::CreateOrAppend),
    )
    .unwrap();
    for doc in 30..45 {
        let mut d = Document::new().with(Field::text("body", "indexed text", lucene_rs::Store::No));
        for k in expected_kw(doc) {
            d.add(Field::sorted_keyword("kw", k, lucene_rs::Store::No));
        }
        if let Some(b) = expected_bin(doc) {
            d.add(Field::sorted_binary("bin", b, lucene_rs::Store::No));
        }
        for v in expected_n(doc) {
            d.add(Field::numeric_i64("n", v, lucene_rs::Store::No));
        }
        w.add_document(&d).unwrap();
    }
    w.commit().unwrap();
    w.close().unwrap();

    let s = lucene_rs::IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    for doc in 30..45 {
        let want_kw = expected_kw(doc);
        let got_kw: Vec<String> = s
            .doc_values(doc, "kw")
            .iter()
            .filter_map(|v| match v {
                SortValue::Keyword(k) => Some(k.clone()),
                _ => None,
            })
            .collect();
        let mut want_kw = want_kw;
        want_kw.sort();
        assert_eq!(got_kw, want_kw, "appended doc {doc} kw");
    }
}
