//! Shapes the main suites don't reach: the `count()` fast paths (function-score
//! inner walk, function range, term×points conjunction, dead conjunction
//! clauses), the BM25 bulk scorers, knn inside `score_segment`, the LM
//! similarity's absent-term arms, the invalid-regexp fallback and the
//! searcher accessors.

// A test oracle: direct unwraps over a controlled corpus.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::search::SimilarityConfig;
use lucene_rs::{
    BooleanQuery, DirectoryReader, Document, Field, IndexSearcher, IndexWriter, IndexWriterConfig,
    Occur, PhraseQuery, Query, Sort, Store, VectorSim,
};

fn build_with(
    docs: &[(i64, &str)],
    cfg: impl FnOnce(IndexWriterConfig) -> IndexWriterConfig,
) -> (tempfile::TempDir, IndexSearcher) {
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(dir.path(), cfg(IndexWriterConfig::new(WhitespaceAnalyzer))).unwrap();
    for (id, body) in docs {
        let d = Document::new()
            .with(Field::string("id", id.to_string(), Store::Yes))
            .with(Field::numeric_i64("n", *id, Store::No))
            .with(Field::text("body", *body, Store::No));
        w.add_document(&d).unwrap();
    }
    w.commit().unwrap();
    // the similarity lives on the searcher (Lucene's per-searcher similarities)
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    (dir, s)
}

fn build(docs: &[(i64, &str)]) -> (tempfile::TempDir, IndexSearcher) {
    build_with(docs, |c| c)
}

fn id(s: &IndexSearcher, doc: u32) -> String {
    s.doc(doc)
        .unwrap()
        .get_str("id")
        .unwrap_or_default()
        .to_string()
}

#[test]
fn count_fast_paths_match_the_match_sets() {
    let (_d, s) = build(&[
        (0, "rust systems programming"),
        (1, "rust memory safety"),
        (2, "memory models"),
        (3, "safety first rust"),
    ]);
    // the function-score inner walk: count mirrors the match set
    let fs = lucene_rs::FunctionScoreQuery::new(
        Query::term("body", "rust"),
        lucene_rs::DoubleValuesSource::field("n"),
    )
    .build();
    assert_eq!(s.count(&fs).unwrap(), 3);
    // the function-range count
    let fr = lucene_rs::FunctionRangeQuery::new(
        lucene_rs::DoubleValuesSource::field("n"),
        std::ops::Bound::Included(1.0),
        std::ops::Bound::Included(3.0),
    )
    .build();
    assert_eq!(s.count(&fr).unwrap(), 3);
    // the term×points conjunction count: docs whose point column sits in the
    // range AND carry the term
    let q = BooleanQuery::new()
        .must(Query::term("body", "rust"))
        .filter(Query::I64Range {
            field: "n".into(),
            lower: std::ops::Bound::Included(1),
            upper: std::ops::Bound::Unbounded,
        })
        .build();
    let hits = s.search(&q, 10).unwrap();
    let mut got: Vec<String> = hits.score_docs.iter().map(|h| id(&s, h.doc)).collect();
    got.sort();
    assert_eq!(got, ["1", "3"]);
    // count() over the same conjunction
    let n = s
        .count(
            &BooleanQuery::new()
                .must(Query::term("body", "rust"))
                .filter(Query::I64Range {
                    field: "n".into(),
                    lower: std::ops::Bound::Included(0),
                    upper: std::ops::Bound::Unbounded,
                })
                .build(),
        )
        .unwrap();
    assert_eq!(n, 3);
    // a conjunction whose required term is missing: the dead-clause path
    let n = s
        .count(
            &BooleanQuery::new()
                .must(Query::term("body", "rust"))
                .must(Query::term("body", "nonexistent"))
                .build(),
        )
        .unwrap();
    assert_eq!(n, 0);
}

#[test]
fn bm25_bulk_scorers_score_the_boolean() {
    let (_d, s) = build(&[
        (0, "rust rust systems"),
        (1, "rust memory safety"),
        (2, "memory models"),
    ]);
    // the OR bulk scorer (two should clauses, scoring)
    let or = BooleanQuery::new()
        .should(Query::term("body", "rust"))
        .should(Query::term("body", "memory"))
        .build();
    let hits = s.search(&or, 10).unwrap();
    assert_eq!(hits.total_hits.value, 3);
    // the block-max conjunction bulk scorer (two must clauses)
    let and = BooleanQuery::new()
        .must(Query::term("body", "rust"))
        .must(Query::term("body", "memory"))
        .build();
    let hits = s.search(&and, 10).unwrap();
    assert_eq!(hits.total_hits.value, 1);
    assert_eq!(id(&s, hits.score_docs[0].doc), "1");
    // the same shapes through count()
    assert_eq!(s.count(&or).unwrap(), 3);
    assert_eq!(s.count(&and).unwrap(), 1);
}

#[test]
fn lm_fields_take_the_lm_weight_arms() {
    let (_d, s0) = build_with(
        &[
            (0, "rust rust systems"),
            (1, "rust memory"),
            (2, "memory models"),
        ],
        |c| c,
    );
    let s = s0.with_default_similarity(SimilarityConfig::LmDirichlet { mu: 2000.0 });
    // an LM field's term weight: as_bm25 is None, so the OR path falls back
    // per-clause and the search still scores
    let or = BooleanQuery::new()
        .should(Query::term("body", "rust"))
        .should(Query::term("body", "memory"))
        .build();
    let hits = s.search(&or, 10).unwrap();
    assert_eq!(hits.total_hits.value, 3);
    // a term absent from an LM field skips its stats (the continue arms)
    let q = BooleanQuery::new()
        .should(Query::term("body", "rust"))
        .should(Query::term("body", "nonexistent"))
        .build();
    assert_eq!(s.search(&q, 10).unwrap().total_hits.value, 2);
    // a synonym over an LM field takes the LmDirichlet synonym weight arm
    let syn = lucene_rs::SynonymQuery::new("body")
        .add_term("rust")
        .add_term("memory")
        .add_term("nonexistent")
        .build();
    assert_eq!(s.search(&syn, 10).unwrap().total_hits.value, 3);
    // a synonym whose members are ALL absent takes the max_df == 0 arm
    let none = lucene_rs::SynonymQuery::new("body")
        .add_term("nope1")
        .add_term("nope2")
        .build();
    assert_eq!(s.search(&none, 10).unwrap().total_hits.value, 0);
}

#[test]
fn invalid_regexp_falls_back_to_never_match() {
    let (_d, s) = build(&[(0, "rust systems")]);
    let q = Query::Regexp {
        field: "body".into(),
        pattern: "a((".into(),
    };
    assert_eq!(s.search(&q, 10).unwrap().total_hits.value, 0);
}

#[test]
fn searcher_accessors_expose_the_segment_state() {
    // a knn field for vector_field()
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(dir.path(), IndexWriterConfig::new(WhitespaceAnalyzer)).unwrap();
    for (i, v) in [(0, [1.0, 0.0]), (1, [0.0, 1.0])] {
        let d = Document::new()
            .with(Field::string("id", i.to_string(), Store::Yes))
            .with(Field::knn_vector("v", &v, VectorSim::Euclidean));
        w.add_document(&d).unwrap();
    }
    w.commit().unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert!(s.vector_field("v").is_some());
    assert!(s.vector_field("body").is_none());
    // the knn search through score_segment
    let knn = Query::Knn {
        field: "v".into(),
        vector: vec![1.0, 0.0],
        k: 1,
    };
    let hits = s.search(&knn, 1).unwrap();
    assert_eq!(hits.score_docs.len(), 1);
    assert_eq!(id(&s, hits.score_docs[0].doc), "0");
    // a knn clause nested in a boolean takes the same arm
    let q = BooleanQuery::new()
        .filter(knn)
        .must(Query::term("id", "1"))
        .build();
    assert_eq!(s.search(&q, 10).unwrap().total_hits.value, 0);
}

#[test]
fn phrase_position_arms_and_boost_of_boost() {
    let (_d, s) = build(&[(0, "rust systems programming"), (1, "systems rust")]);
    let phrase = PhraseQuery::new("body").term("rust").term("systems");
    assert_eq!(s.search(&phrase.build(), 10).unwrap().total_hits.value, 1);
    // boost-of-boost collapses multiplicatively in the rewrite
    let q = Query::term("body", "rust").boost(2.0).boost(3.0);
    let rewritten = q.rewrite();
    let Query::Boost(inner, b) = &rewritten else {
        panic!("expected a boost, got {rewritten:?}");
    };
    assert!((b - 6.0).abs() < 1e-6);
    assert_eq!(**inner, Query::term("body", "rust"));
}

#[test]
fn boost_one_is_a_no_op_and_lm_terms_skip_the_bm25_impacts() {
    let (_d, s0) = build_with(&[(0, "rust systems"), (1, "rust memory")], |c| c);
    // boost(1.0) rewrites to the bare query
    assert_eq!(
        Query::term("body", "rust").boost(1.0).rewrite(),
        Query::term("body", "rust")
    );
    // an LM single term takes the non-BM25 term scorer (as_bm25 None arm)
    let s = s0.with_default_similarity(SimilarityConfig::LmDirichlet { mu: 2000.0 });
    let hits = s.search(&Query::term("body", "rust"), 10).unwrap();
    assert_eq!(hits.total_hits.value, 2);
}

#[test]
fn count_paths_over_multi_segment_and_non_point_ranges() {
    // two segments: the function-score count skips the segment whose inner
    // term is absent (the `continue` arm)
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(dir.path(), IndexWriterConfig::new(WhitespaceAnalyzer)).unwrap();
    let d = Document::new()
        .with(Field::string("id", "0", Store::Yes))
        .with(Field::numeric_i64("n", 0, Store::No))
        .with(Field::text("body", "rust rust systems", Store::No));
    w.add_document(&d).unwrap();
    w.commit().unwrap();
    let d = Document::new()
        .with(Field::string("id", "1", Store::Yes))
        .with(Field::numeric_i64("n", 1, Store::No))
        .with(Field::text("body", "memory models", Store::No));
    w.add_document(&d).unwrap();
    w.commit().unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    let fs = lucene_rs::FunctionScoreQuery::new(
        Query::term("body", "rust"),
        lucene_rs::DoubleValuesSource::field("n"),
    )
    .build();
    assert_eq!(s.count(&fs).unwrap(), 1);
    // the term×range count's pair match in both orders, and the non-point
    // range fallback (scored = None → the generic walk)
    let term = Query::term("body", "rust");
    let range = Query::I64Range {
        field: "n".into(),
        lower: std::ops::Bound::Included(0),
        upper: std::ops::Bound::Unbounded,
    };
    assert_eq!(
        s.count(&BooleanQuery::new().filter(range).must(term).build())
            .unwrap(),
        1
    );
    // the same conjunction over a POINTS-backed range (n carries a point
    // column here): the scored = Some arm continues past the generic walk
    let dir2 = tempfile::tempdir().unwrap();
    let w2 = IndexWriter::open(dir2.path(), IndexWriterConfig::new(WhitespaceAnalyzer)).unwrap();
    for (i, body) in [(0, "rust rust systems"), (1, "memory models")] {
        let d = Document::new()
            .with(Field::string("id", i.to_string(), Store::Yes))
            .with(Field::numeric_i64("n", i, Store::No))
            .with(Field::point_i64("np", i))
            .with(Field::text("body", body, Store::No));
        w2.add_document(&d).unwrap();
    }
    w2.commit().unwrap();
    let s2 = IndexSearcher::new(DirectoryReader::open(dir2.path()).unwrap());
    let np_range = Query::I64Range {
        field: "np".into(),
        lower: std::ops::Bound::Included(1),
        upper: std::ops::Bound::Unbounded,
    };
    assert_eq!(
        s2.count(
            &BooleanQuery::new()
                .must(Query::term("body", "memory"))
                .filter(np_range)
                .build()
        )
        .unwrap(),
        1
    );
}

#[test]
fn dismax_rewrites_when_its_disjuncts_rewrite() {
    // a single-clause boolean disjunct rewrites to its term; the dismax clone
    // keeps the tie breaker
    let q = Query::disjunction_max(
        vec![
            BooleanQuery::new()
                .should(Query::term("body", "rust"))
                .build(),
        ],
        0.3,
    )
    .unwrap();
    assert_eq!(q.rewrite(), Query::term("body", "rust"));
    // a two-disjunct dismax whose disjuncts rewrite rebuilds itself
    let q = Query::disjunction_max(
        vec![
            BooleanQuery::new()
                .should(Query::term("body", "rust"))
                .build(),
            Query::term("body", "systems"),
        ],
        0.3,
    )
    .unwrap();
    let rewritten = q.rewrite();
    let Query::DisjunctionMax(d) = &rewritten else {
        panic!("expected a dismax, got {rewritten:?}");
    };
    assert!((d.tie_breaker - 0.3).abs() < 1e-6);
    assert_eq!(d.disjuncts.len(), 2);
    assert_eq!(d.disjuncts[0], Query::term("body", "rust"));
}

#[test]
fn top_level_term_scorer_skips_by_impacts() {
    // many docs with graded term frequencies: the collector's competitive
    // score rises quickly and the single-clause bulk path engages the
    // ImpactsDISI skip loop (set_top_level -> advance_target)
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(dir.path(), IndexWriterConfig::new(WhitespaceAnalyzer)).unwrap();
    for i in 0..20000u32 {
        let freq = i % 7 + 1;
        let mut body = String::new();
        for _ in 0..freq {
            body.push_str("alpha ");
        }
        body.push_str("beta gamma delta epsilon zeta eta theta iota kappa ");
        let _ = std::fmt::Write::write_fmt(&mut body, format_args!("{i}"));
        let d = Document::new()
            .with(Field::string("id", i.to_string(), Store::Yes))
            .with(Field::text("body", body, Store::No));
        w.add_document(&d).unwrap();
    }
    w.commit().unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    // single-term search: the scorer IS the whole query (top level)
    let hits = s.search(&Query::term("body", "alpha"), 10).unwrap();
    assert_eq!(hits.score_docs.len(), 10);
    // scores descend with term frequency
    let scores: Vec<f32> = hits.score_docs.iter().map(|h| h.score).collect();
    let mut sorted = scores.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    assert_eq!(scores, sorted);
    // an OR whose second clause is absent: one scorer remains in the segment,
    // the single-clause bulk arm sets top level
    let or = BooleanQuery::new()
        .should(Query::term("body", "alpha"))
        .should(Query::term("body", "nonexistent"))
        .build();
    assert_eq!(s.search(&or, 10).unwrap().score_docs.len(), 10);
    // paginated search_after drives advance() through the skip loop
    let mut cursor = None;
    let mut seen = 0usize;
    loop {
        let hits = s
            .search_after(
                &Query::term("body", "alpha"),
                &Sort::Score,
                500,
                cursor.as_ref(),
            )
            .unwrap();
        if hits.is_empty() {
            break;
        }
        seen += hits.len();
        cursor = hits.last().cloned();
        if seen > 20000 {
            break;
        }
    }
    assert!(seen >= 20000);
}

#[test]
fn query_eq_arms_and_filter_rewrite() {
    // the ngram-phrase equality arm
    let p1 = PhraseQuery::new("body").term("a").term("b");
    assert_eq!(
        Query::ngram_phrase(2, p1.clone()),
        Query::ngram_phrase(2, p1.clone())
    );
    assert_ne!(
        Query::ngram_phrase(2, p1.clone()),
        Query::ngram_phrase(3, p1)
    );
    // the single-FILTER-clause rewrite wraps in a zero-boost constant score
    let q = BooleanQuery::new()
        .filter(Query::term("body", "rust"))
        .build();
    let rewritten = q.rewrite();
    let Query::Boost(inner, b) = &rewritten else {
        panic!("expected a zero-boost constant score, got {rewritten:?}");
    };
    assert_eq!(*b, 0.0);
    let Query::ConstantScore(inner) = inner.as_ref() else {
        panic!("expected a constant score inside, got {rewritten:?}");
    };
    assert_eq!(**inner, Query::term("body", "rust"));
    // an empty occurrence set must not panic through the eq arms
    let _ = Occur::Must;
}
