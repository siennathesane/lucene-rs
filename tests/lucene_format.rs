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

#[test]
fn doc_values_and_norms_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    {
        let w = config(dir.path(), OpenMode::Create);
        for i in 0..90u32 {
            let mut d = Document::new();
            d.add(Field::string("id", format!("id{i:02}"), Store::No));
            d.add(Field::text("body", format!("body number {i}"), Store::No));
            d.add(Field::numeric_i64("n", i64::from(i), Store::No));
            d.add(Field::sorted_keyword(
                "tag",
                format!("t{:03}", i % 30),
                Store::No,
            ));
            d.add(Field::stored("price", FieldValue::I64(i64::from(i) * 7)));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
    }
    let reader = DirectoryReader::open(dir.path()).unwrap();
    let searcher = IndexSearcher::new(reader);
    // a dv range: n in [10, 19)
    let range = searcher
        .count(&Query::I64Range {
            field: "n".into(),
            lower: std::ops::Bound::Included(10),
            upper: std::ops::Bound::Excluded(20),
        })
        .unwrap();
    assert_eq!(range, 10, "dv range count");
    // doc values sort: by n descending through search_after
    let sort = Sort::Fields(vec![SortField::new(
        "n",
        SortOrder::Desc,
        MissingValue::Last,
    )]);
    let sorted = searcher
        .search_after(&Query::MatchAll, &sort, 90, None)
        .unwrap();
    assert_eq!(sorted.len(), 90);
    let first_n = sorted[0].sort_values[0].clone();
    let last_n = sorted[89].sort_values[0].clone();
    // the reader materializes n as I64 columns
    assert_eq!(first_n, Some(SortValue::I64(89)), "highest n first");
    assert_eq!(last_n, Some(SortValue::I64(0)), "lowest n last");

    // sorted dv fields are doc-values only (no postings): read the decoded
    // keyword column directly for three documents
    for doc in [0u32, 45, 89] {
        let values = searcher.doc_values(doc, "tag");
        assert_eq!(
            values,
            vec![SortValue::Keyword(format!("t{:03}", doc % 30))],
            "tag of doc {doc}"
        );
    }
    // norms: BM25 on a normed field still scores (body is indexed+analyzed)
    let scored = searcher
        .search(&Query::Term(Term::new("body", "number")), 90)
        .unwrap();
    assert_eq!(scored.total_hits.value, 90);
    assert!(scored.score_docs[0].score > 0.0);
}

#[test]
fn points_vectors_and_merge_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    {
        let w = config(dir.path(), OpenMode::Create);
        // two flushes: two segments, then a force-merge walks the Lucene readers
        for batch in 0..2u32 {
            for k in 0..30u32 {
                let i = batch * 30 + k;
                let mut d = Document::new();
                d.add(Field::string("id", format!("id{i:02}"), Store::Yes));
                d.add(Field::text("body", format!("body number {i}"), Store::No));
                // points: sortable-encoded value (i * 10), doc values as well
                d.add(Field::point_i64("pt", i64::from(i * 10)));
                d.add(Field::numeric_i64("n", i64::from(i * 10), Store::No));
                let x = f32::from(u16::try_from(i).unwrap_or(u16::MAX)) * 0.25;
                d.add(Field::knn_vector(
                    "vec",
                    &[x, -x, x.mul_add(0.5, 1.0)],
                    VectorSim::Euclidean,
                ));
                w.add_document(&d).unwrap();
            }
            w.commit().unwrap();
        }
        w.force_merge(1).unwrap();
        w.commit().unwrap();
    }
    let reader = DirectoryReader::open(dir.path()).unwrap();
    let searcher = IndexSearcher::new(reader);
    // the merged segment keeps every indexed term: term search still sees all
    let total = searcher
        .count(&Query::Term(Term::new("body", "number")))
        .unwrap();
    assert_eq!(total, 60, "terms survive the merge of Lucene segments");
    // point range: pt in [100, 250) = docs 10..25, across the merged leaves
    let range = searcher
        .count(&Query::I64Range {
            field: "pt".into(),
            lower: std::ops::Bound::Included(100),
            upper: std::ops::Bound::Excluded(250),
        })
        .unwrap();
    assert_eq!(range, 15, "point range after merge");
    // doc-values range over the same numbers agrees with the points
    let dv_range = searcher
        .count(&Query::I64Range {
            field: "n".into(),
            lower: std::ops::Bound::Included(100),
            upper: std::ops::Bound::Excluded(250),
        })
        .unwrap();
    assert_eq!(dv_range, 15, "dv range agrees with points");
    // every stored vector decodes bit-exact; the nearest neighbour of a stored
    // vector is itself
    let mut query = Vec::new();
    let x = 12f32 * 0.25;
    query.extend_from_slice(&[x, -x, x.mul_add(0.5, 1.0)]);
    let hits = searcher
        .search(
            &Query::Knn {
                field: "vec".into(),
                vector: query.clone(),
                k: 3,
            },
            3,
        )
        .unwrap();
    assert!(!hits.score_docs.is_empty(), "knn returns hits");
    let first = hits.score_docs.first().unwrap();
    let doc = searcher.doc(first.doc).unwrap();
    assert_eq!(doc.get_str("id"), Some("id12"), "nearest of v12 is v12");
}

#[test]
fn merge_purges_deletes() {
    let dir = tempfile::tempdir().unwrap();
    {
        let w = config(dir.path(), OpenMode::Create);
        for i in 0..100u32 {
            let mut d = Document::new();
            d.add(Field::string("id", format!("id{i:03}"), Store::Yes));
            d.add(Field::text(
                "body",
                format!("body number {i} unique"),
                Store::Yes,
            ));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
        w.delete_documents(&Term::new("id", "id003"));
        w.delete_documents(&Term::new("id", "id006"));
        w.commit().unwrap();
        // the merge applies the deletions physically and keeps every field: the
        // merged segment carries terms, norms and stored fields, no live docs
        w.force_merge(1).unwrap();
        w.commit().unwrap();
    }
    let reader = DirectoryReader::open(dir.path()).unwrap();
    assert_eq!(reader.num_docs(), 98, "deleted docs purged by the merge");
    assert_eq!(reader.segments().len(), 1, "force-merged to one segment");
    let searcher = IndexSearcher::new(reader);
    assert_eq!(
        searcher
            .count(&Query::Term(Term::new("id", "id003")))
            .unwrap(),
        0,
        "deleted id gone"
    );
    assert_eq!(
        searcher
            .count(&Query::Term(Term::new("id", "id007")))
            .unwrap(),
        1,
        "survivor present"
    );
}

#[test]
fn norms_without_doc_values() {
    let dir = tempfile::tempdir().unwrap();
    {
        let w = config(dir.path(), OpenMode::Create);
        for i in 0..20u32 {
            let mut d = Document::new();
            d.add(Field::string("id", format!("id{i:02}"), Store::Yes));
            // three tokens each: the stored norm is intToByte4(3) — no doc
            // values in this index at all, so no .dvd/.dvm exists
            d.add(Field::text("body", format!("body number {i}"), Store::No));
            w.add_document(&d).unwrap();
        }
        w.commit().unwrap();
    }
    let reader = DirectoryReader::open(dir.path()).unwrap();
    let searcher = IndexSearcher::new(reader);
    let want = lucene_rs::sim::int_to_byte4(3);
    for i in 0..20u32 {
        assert_eq!(
            searcher.norm(i, "body"),
            Some(want),
            "norm of doc {i} without dv files"
        );
    }
    let scored = searcher
        .search(&Query::Term(Term::new("body", "number")), 20)
        .unwrap();
    assert_eq!(scored.total_hits.value, 20);
    assert!(scored.score_docs[0].score > 0.0, "BM25 uses the norms");
}
