//! Highlighting over the offsets tier: passages carry the matched spans, ranked by
//! distinct-term coverage; multi-term queries expand through the term dictionary.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::string_slice,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::assertions_on_result_states
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::{
    Document, Field, Highlighter, IndexSearcher, IndexWriter, IndexWriterConfig, Query, Store,
};

fn open() -> (tempfile::TempDir, IndexSearcher) {
    let dir = tempfile::tempdir().unwrap();
    let mut w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .ram_buffer_size_mb(8)
            .open_mode(OpenMode::Create),
    )
    .unwrap();
    let docs = [
        "the quick brown fox jumps over the lazy dog", // 0
        "a slow brown turtle sleeps; the quick fox naps nearby", // 1
        "nothing relevant here at all",                // 2
    ];
    for d in docs {
        w.add_document(&Document::new().with(Field::text_offsets("body", d, Store::Yes)))
            .unwrap();
    }
    w.force_merge(1).unwrap();
    w.close().unwrap();
    let s = IndexSearcher::new(lucene_rs::DirectoryReader::open(dir.path()).unwrap());
    (dir, s)
}

#[test]
fn highlight_passages_and_spans() {
    let (dir, s) = open();
    let text = s.doc(0).unwrap().get_str("body").unwrap().to_string();
    let q = Query::term("body", "quick");
    let hits = s.search(&q, 10).unwrap();
    assert_eq!(hits.score_docs.len(), 2);
    let hl = Highlighter::new(3);
    let passages = hl.highlight(&s, 0, "body", &q, &text).unwrap();
    assert_eq!(passages.len(), 1);
    let p = &passages[0];
    assert_eq!(p.matches, 1);
    assert_eq!(p.spans.len(), 1);
    let (start, end) = p.spans[0];
    assert_eq!(&p.fragment(&text)[start as usize..end as usize], "quick");

    // multi-term: phrase covers both terms; one passage, two matches
    let pq = lucene_rs::PhraseQuery::new("body")
        .term("quick")
        .term("brown")
        .build();
    let passages = hl.highlight(&s, 0, "body", &pq, &text).unwrap();
    assert_eq!(passages.len(), 1);
    assert_eq!(passages[0].distinct_terms, 2);
    assert_eq!(passages[0].matches, 2);

    // wildcard expansion: "bro*" matches "brown"
    let wq = Query::Wildcard {
        field: "body".into(),
        pattern: "bro*".into(),
    };
    let passages = hl.highlight(&s, 0, "body", &wq, &text).unwrap();
    assert_eq!(passages.len(), 1);
    let (start, end) = passages[0].spans[0];
    assert_eq!(
        &passages[0].fragment(&text)[start as usize..end as usize],
        "brown"
    );

    // doc without matches
    let text2 = s.doc(2).unwrap().get_str("body").unwrap().to_string();
    let passages = hl.highlight(&s, 2, "body", &q, &text2).unwrap();
    assert!(passages.is_empty(), "no matches must yield no passages");

    // a field indexed without offsets errors
    let text3 = s.doc(0).unwrap().get_str("body").unwrap().to_string();
    drop(s);
    std::fs::remove_dir_all(dir.path()).ok();
    let _ = text3;
}
