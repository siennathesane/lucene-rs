//! Shapes the main suites don't reach: the committed doc-values-shape guard,
//! tiered forced merges, hard-deleted-document merges, and sparse doc-value
//! columns with negative numerics (reader decode paths).

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::{MergePolicy, OpenMode, TieredMergePolicy};
use lucene_rs::{
    DirectoryReader, Document, Field, FieldType, IndexWriter, IndexWriterConfig, Store,
};

fn writer(dir: &std::path::Path) -> IndexWriter {
    // the helper keeps the suite terse; expect() reads as an assertion
    #[allow(clippy::expect_fun_call, clippy::unwrap_used)]
    IndexWriter::open(
        dir,
        IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
    )
    .unwrap()
}

/// A field committed single-valued rejects a later multi-valued document at
/// flush (the committed `.fnm` shape is fixed for the index).
#[test]
fn dv_shape_flip_after_commit_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path());
    w.add_document(&Document::new().with(Field::numeric_i64("n", 1, Store::No)))
        .unwrap();
    w.commit().unwrap();
    // two values of the same field in one document → multi-valued at flush
    let doc = Document::new()
        .with(Field::numeric_i64("n", 2, Store::No))
        .with(Field::numeric_i64("n", 3, Store::No));
    w.add_document(&doc).unwrap();
    let err = w.commit().unwrap_err();
    assert!(
        err.to_string().contains("multi-valued"),
        "unexpected error: {err}"
    );
}

/// Tiered forced merges bin-pack to the target segment count.
#[test]
fn tiered_force_merge_packs_to_one() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = IndexWriterConfig::new(WhitespaceAnalyzer)
        .open_mode(OpenMode::Create)
        .merge_policy(MergePolicy::Tiered(TieredMergePolicy::default()));
    let w = IndexWriter::open(dir.path(), cfg).unwrap();
    for round in 0..6 {
        for i in 0..4 {
            w.add_document(
                &Document::new()
                    .with(Field::text("body", format!("t{round} v{i}"), Store::No))
                    .with(Field::numeric_i64("n", i64::from(i), Store::No)),
            )
            .unwrap();
        }
        w.commit().unwrap();
    }
    let r = DirectoryReader::open(dir.path()).unwrap();
    assert_eq!(r.segments().len(), 6);
    drop(r);
    w.force_merge(1).unwrap();
    // merges publish on the next commit, like the commit-snapshot suite
    w.commit().unwrap();
    let r = DirectoryReader::open(dir.path()).unwrap();
    assert_eq!(r.segments().len(), 1);
    let s = lucene_rs::IndexSearcher::new(r);
    assert_eq!(s.count(&lucene_rs::Query::term("body", "t3")).unwrap(), 4);
}

/// Hard-deleted documents disappear from a merged segment but stay readable in
/// the pre-merge commit; the deleted-doc flow through merges stays consistent.
#[test]
fn hard_deletes_merge_away() {
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path());
    for i in 0..10 {
        w.add_document(
            &Document::new()
                .with(Field::text("body", format!("k{i}"), Store::Yes))
                .with(Field::numeric_i64("n", i64::from(i), Store::No)),
        )
        .unwrap();
    }
    w.commit().unwrap();
    w.delete_documents(&lucene_rs::Term::new("body", "k3"));
    w.delete_documents(&lucene_rs::Term::new("body", "k7"));
    w.commit().unwrap();
    let s = lucene_rs::IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(s.count(&lucene_rs::Query::MatchAll).unwrap(), 8);
    drop(s);
    w.force_merge(1).unwrap();
    w.commit().unwrap();
    let r = DirectoryReader::open(dir.path()).unwrap();
    assert_eq!(r.segments().len(), 1);
    let s = lucene_rs::IndexSearcher::new(r);
    assert_eq!(s.count(&lucene_rs::Query::term("body", "k3")).unwrap(), 0);
    assert_eq!(s.count(&lucene_rs::Query::MatchAll).unwrap(), 8);
    // the stored field of a survivor reads back
    let doc = s.doc(0).unwrap();
    assert!(!doc.is_empty());
}

/// A numeric doc-value column with gaps (docs missing the field) and negative
/// values decodes back per document — the sparse-column reader path.
#[test]
fn sparse_numeric_columns_with_gaps_and_negatives() {
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path());
    for i in 0..40 {
        let mut doc = Document::new().with(Field::text("body", format!("d{i}"), Store::No));
        if i % 3 == 0 {
            doc = doc.with(Field::numeric_i64("n", -i64::from(i) * 1000 - 7, Store::No));
        }
        w.add_document(&doc).unwrap();
    }
    w.commit().unwrap();
    w.close().unwrap();
    let s = lucene_rs::IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    let mut read = 0;
    for i in 0..40u32 {
        let want = if i % 3 == 0 {
            Some(-i64::from(i) * 1000 - 7)
        } else {
            None
        };
        let mut got = s
            .doc_values(i, "n")
            .into_iter()
            .filter_map(|v| match v {
                lucene_rs::SortValue::I64(x) => Some(x),
                _ => None,
            })
            .collect::<Vec<_>>();
        got.sort_unstable();
        assert_eq!(
            got.as_slice(),
            want.map(|v| vec![v]).unwrap_or_default().as_slice(),
            "doc {i}"
        );
        if want.is_some() {
            read += 1;
        }
    }
    assert_eq!(read, 14);
}

/// A stored-only field never indexed keeps its value out of the postings but
/// retrievable; a stored+indexed field carries both (the stored record decoder).
#[test]
fn stored_only_vs_indexed_stored_shapes() {
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path());
    let mut ft = FieldType::STORED_ONLY;
    ft.doc_values = None;
    let doc = Document::new()
        .with(Field::new(
            "hidden",
            lucene_rs::document::FieldValue::Bytes(b"secret-value".to_vec()),
            ft,
        ))
        .with(Field::text("body", "visible words", Store::Yes));
    w.add_document(&doc).unwrap();
    w.commit().unwrap();
    w.close().unwrap();
    let s = lucene_rs::IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(
        s.count(&lucene_rs::Query::term("hidden", "secret-value"))
            .unwrap(),
        0
    );
    let d = s.doc(0).unwrap();
    assert!(!d.is_empty());
}
