//! Concurrency + NRT gates: a thread-safe `IndexWriter` shared across threads,
//! near-real-time readers over flushed-but-uncommitted segments, and concurrent segment
//! search returning the same top-k as sequential search.

#![allow(clippy::unwrap_used)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::{
    DirectoryReader, Document, Field, IndexSearcher, IndexWriter, IndexWriterConfig, Query, Store,
};
use std::sync::Arc;

fn doc(i: usize) -> Document {
    Document::new()
        .with(Field::string("id", format!("d{i}"), Store::Yes))
        .with(Field::text(
            "body",
            format!("body number {i} words here"),
            Store::No,
        ))
}

#[test]
fn concurrent_writers_and_nrt_visibility() {
    let dir = tempfile::tempdir().unwrap();
    let w = Arc::new(
        IndexWriter::open(
            dir.path(),
            IndexWriterConfig::new(WhitespaceAnalyzer)
                .ram_buffer_size_mb(1)
                .max_buffered_docs(200)
                .open_mode(OpenMode::Create),
        )
        .unwrap(),
    );
    // concurrent indexing: 4 threads × 500 docs through the shared writer
    std::thread::scope(|scope| {
        for t in 0..4_usize {
            let w = Arc::clone(&w);
            scope.spawn(move || {
                for i in 0..500 {
                    w.add_document(&doc(t * 500 + i)).unwrap();
                }
            });
        }
    });
    assert_eq!(w.num_docs(), 2000);

    // NRT: flush makes docs visible to get_reader WITHOUT commit
    w.flush().unwrap();
    let nrt = w.get_reader().unwrap();
    let mut seg_max = 0;
    for (i, seg) in nrt.segments().iter().enumerate() {
        seg_max = seg.max_doc();
        eprintln!(
            "DBG seg {i} {} max_doc {} live {:?}",
            seg.name(),
            seg.max_doc(),
            seg.live_docs()
                .map(lucene_rs::index::live_docs::LiveDocs::num_live)
        );
    }
    #[allow(
        clippy::significant_drop_tightening,
        clippy::redundant_closure_for_method_calls
    )]
    let _ = &nrt;
    eprintln!("DBG doc_bases {:?}", nrt.doc_bases());
    let s = IndexSearcher::new(nrt);
    eprintln!(
        "DBG maxdoc {} count_matchall {} count_body {} doc1999 {:?}",
        seg_max,
        s.count(&Query::MatchAll).unwrap(),
        s.count(&Query::term("body", "number")).unwrap(),
        s.doc(1999).map(|d| d.fields().len()).ok()
    );
    assert_eq!(s.count(&Query::MatchAll).unwrap(), 2000);
    let hit = s.search(&Query::term("body", "number"), 5).unwrap();
    // top-5 over >1000 hits: the total becomes a lower bound (Lucene's threshold)
    assert_eq!(
        hit.total_hits.relation,
        lucene_rs::search::TotalHitsRelation::GreaterThanOrEqualTo
    );
    assert!(hit.total_hits.value >= 1000);
    assert_eq!(s.count(&Query::term("body", "number")).unwrap(), 2000);

    // reopen picks up later flushes
    w.add_document(&doc(9999)).unwrap();
    w.flush().unwrap();
    let r2 = w.get_reader().unwrap();
    for (i, seg) in r2.segments().iter().enumerate() {
        eprintln!("DBG r2 seg {i} {} max_doc {}", seg.name(), seg.max_doc());
    }
    let s = IndexSearcher::new(r2);
    eprintln!(
        "DBG counts: match_all {}",
        s.count(&Query::MatchAll).unwrap()
    );
    assert_eq!(s.count(&Query::MatchAll).unwrap(), 2001);

    // commit publishes; a plain DirectoryReader::open sees it too
    w.commit().unwrap();
    let committed = DirectoryReader::open(dir.path()).unwrap();
    committed.check_integrity().unwrap();
    assert_eq!(
        IndexSearcher::new(committed)
            .count(&Query::MatchAll)
            .unwrap(),
        2001
    );
    w.close().unwrap();
}

#[test]
fn concurrent_search_matches_sequential() {
    // several segments (buffered flushes, NO force merge) so concurrent search has work
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .ram_buffer_size_mb(1)
            .max_buffered_docs(150)
            .open_mode(OpenMode::Create),
    )
    .unwrap();
    for i in 0..600 {
        w.add_document(&doc(i)).unwrap();
    }
    w.commit().unwrap(); // concurrent search opens the committed view
    let reader = DirectoryReader::open(dir.path()).unwrap();
    assert!(reader.segments().len() > 1, "need multiple segments");

    let q = Query::term("body", "number");
    let seq = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap())
        .search(&q, 10)
        .unwrap();
    let conc = IndexSearcher::with_concurrency(DirectoryReader::open(dir.path()).unwrap(), 4)
        .search(&q, 10)
        .unwrap();
    assert_eq!(seq.total_hits.value, conc.total_hits.value);
    let seq_docs: Vec<u32> = seq.score_docs.iter().map(|h| h.doc).collect();
    let conc_docs: Vec<u32> = conc.score_docs.iter().map(|h| h.doc).collect();
    assert_eq!(seq_docs, conc_docs);
    let seq_scores: Vec<u32> = seq.score_docs.iter().map(|h| h.score.to_bits()).collect();
    let conc_scores: Vec<u32> = conc.score_docs.iter().map(|h| h.score.to_bits()).collect();
    assert_eq!(seq_scores, conc_scores);
}
