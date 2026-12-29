// A test oracle: direct unwraps over a controlled corpus, and the byte-range
// comparators read single-byte slices.
#![allow(
    clippy::suboptimal_flops,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names
)]

//! The stable term-query family: `TermRangeQuery`, `TermInSetQuery`,
//! `NGramPhraseQuery`, `MatchNoDocsQuery` — match sets, counts and rewrites.

use lucene_rs::{
    DirectoryReader, Document, Field, IndexSearcher, IndexWriter, IndexWriterConfig, Query, Store,
};

fn build(bodies: &[&str]) -> (tempfile::TempDir, IndexSearcher) {
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
    for (i, body) in bodies.iter().enumerate() {
        let mut d = Document::new().with(Field::string("id", i.to_string(), Store::Yes));
        for t in body.split(' ') {
            d.add(Field::text("body", t, Store::No));
        }
        w.add_document(&d).unwrap();
    }
    w.commit().unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    (dir, s)
}

fn ids(s: &IndexSearcher, q: &Query) -> Vec<String> {
    s.search(q, 100)
        .unwrap()
        .score_docs
        .iter()
        .map(|h| {
            s.doc(h.doc)
                .unwrap()
                .get_str("id")
                .unwrap_or_default()
                .to_string()
        })
        .collect()
}

fn sort(mut ids: Vec<String>) -> Vec<String> {
    ids.sort();
    ids
}

#[test]
fn term_range_selects_the_dictionary_slice() {
    let (_d, s) = build(&[
        "apple",
        "banana",
        "cherry",
        "date",
        "elderberry",
        "fig",
        "grape",
    ]);
    let hits = ids(
        &s,
        &Query::term_range("body", Some(b"banana"), Some(b"date"), true, true),
    );
    assert_eq!(hits.len(), 3, "[banana, cherry, date] — got {hits:?}");
    let hits = ids(
        &s,
        &Query::term_range("body", Some(b"banana"), Some(b"date"), false, false),
    );
    assert_eq!(hits, ["2".to_string()]);
    // open bounds
    let hits = ids(
        &s,
        &Query::term_range("body", Some(b"fig"), None, false, false),
    );
    assert_eq!(hits.len(), 1, "grape only — got {hits:?}");
    let hits = ids(
        &s,
        &Query::term_range("body", None, Some(b"cherry"), true, false),
    );
    assert_eq!(
        sort(hits),
        ["0", "1"].map(String::from).to_vec(),
        "apple, banana (date > cherry is out)"
    );
    // a range that matches nothing
    let hits = ids(
        &s,
        &Query::term_range("body", Some(b"x"), Some(b"a"), true, true),
    );
    assert!(hits.is_empty(), "[x, a] matches nothing");
    // counts mirror the match set
    let n = s
        .count(&Query::term_range(
            "body",
            Some(b"banana"),
            Some(b"date"),
            true,
            true,
        ))
        .unwrap();
    assert_eq!(n, 3);
}

#[test]
fn term_in_set_matches_only_set_members() {
    let (_d, s) = build(&["apple", "banana", "cherry", "date"]);
    let hits = ids(
        &s,
        &Query::term_in_set(
            "body",
            &[b"banana".as_slice(), b"date".as_slice(), b"zzz".as_slice()],
        ),
    );
    assert_eq!(sort(hits), ["1", "3"].map(String::from).to_vec());
    let n = s
        .count(&Query::term_in_set(
            "body",
            &[b"banana".as_slice(), b"date".as_slice()],
        ))
        .unwrap();
    assert_eq!(n, 2);
    // the engine sorts the set: a different input order gives the same query
    let q1 = Query::term_in_set("body", &[b"b".as_slice(), b"a".as_slice()]);
    let q2 = Query::term_in_set("body", &[b"a".as_slice(), b"b".as_slice()]);
    assert_eq!(q1.rewrite(), q2.rewrite());
}

#[test]
fn ngram_phrase_rewrites_to_the_sparse_phrase() {
    // docs: consecutive-position n-grams built with term_at
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
    let mut d = Document::new().with(Field::string("id", "0", Store::Yes));
    d.add(Field::text("body", "one", Store::No));
    d.add(Field::text("body", "two", Store::No));
    d.add(Field::text("body", "three", Store::No));
    d.add(Field::text("body", "four", Store::No));
    w.add_document(&d).unwrap();
    let mut d = Document::new().with(Field::string("id", "1", Store::Yes));
    d.add(Field::text("body", "one", Store::No));
    d.add(Field::text("body", "gap", Store::No));
    d.add(Field::text("body", "two", Store::No));
    d.add(Field::text("body", "three", Store::No));
    d.add(Field::text("body", "four", Store::No));
    w.add_document(&d).unwrap();
    w.commit().unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());

    let phrase = lucene_rs::PhraseQuery::new("body")
        .term("one")
        .term("two")
        .term("three")
        .term("four");
    let ngram = Query::ngram_phrase(2, phrase.clone());
    // the rewrite keeps terms 0, 2 and the last at their original positions
    let rewritten = ngram.rewrite();
    let Query::Phrase(p) = &rewritten else {
        panic!("expected a phrase after the rewrite, got {rewritten:?}");
    };
    assert_eq!(
        p.terms,
        [
            (b"one".to_vec(), 0),
            (b"three".to_vec(), 2),
            (b"four".to_vec(), 3)
        ]
    );
    // same match set as the plain phrase
    assert_eq!(ids(&s, &rewritten), ["0".to_string()]);
    assert_eq!(ids(&s, &Query::Phrase(phrase)), ["0".to_string()]);
    // non-optimizable: slop > 0 falls back to the phrase's own rewrite
    let q = Query::ngram_phrase(2, lucene_rs::PhraseQuery::new("body").slop(1).term("one"));
    assert_eq!(q.rewrite(), Query::term("body", "one"));
}

#[test]
fn synonym_matches_the_union_and_scores_the_pseudo_term() {
    let (_d, s) = build(&["quick fast dog", "quick dog", "lazy dog", "fast car"]);
    let q = lucene_rs::SynonymQuery::new("body")
        .add_term("quick")
        .add_term("fast")
        .build();
    // the union of the terms' docs
    assert_eq!(
        sort(ids(&s, &q)),
        ["0", "1", "3"].map(String::from).to_vec()
    );
    // count is the exact doc count (Lucene walks the scorer, not a df sum)
    assert_eq!(s.count(&q).unwrap(), 3);
    // the score formula: freq = sum of the per-term frequencies, idf from the
    // MAX of the terms' dfs
    let hits = s.search(&q, 10).unwrap().score_docs;
    let c = s.reader().collection_stats("body").unwrap();
    let sim = lucene_rs::sim::Bm25::new(
        1.0,
        lucene_rs::sim::idf(2, c.doc_count), // df(quick) = 2, df(fast) = 2 -> max 2
        lucene_rs::sim::avg_field_length(c.sum_total_term_freq, c.doc_count),
    );
    // doc 0 has quick+fast (freq 2), doc 1 quick only, doc 3 fast only
    let freq0: f32 = ["quick", "fast", "dog"]
        .iter()
        .filter(|t| **t == "quick" || **t == "fast")
        .count() as f32;
    let expected0 = sim.score(freq0, lucene_rs::sim::int_to_byte4(3));
    let hit0 = hits
        .iter()
        .find(|h| s.doc(h.doc).unwrap().get_str("id") == Some("0"))
        .expect("doc 0 in the union");
    assert_eq!(hit0.score, expected0, "doc 0 scores the summed freq");
}

#[test]
fn synonym_boost_scales_the_frequency() {
    let (_d, s) = build(&["quick fast dog", "quick dog"]);
    let q = lucene_rs::SynonymQuery::new("body")
        .add_term("quick")
        .add_term_boosted("fast", 0.5)
        .unwrap()
        .build();
    // doc 0: quick(1) + 0.5*fast(1) = freq 1.5; doc 1: quick(1) = freq 1
    let hits = s.search(&q, 10).unwrap().score_docs;
    assert_eq!(hits.len(), 2);
    // rewrite: a single unboosted term collapses to a term query
    let single = lucene_rs::SynonymQuery::new("body")
        .add_term("quick")
        .build();
    assert_eq!(single.rewrite(), Query::term("body", "quick"));
    // an empty synonym set matches nothing
    assert_eq!(
        lucene_rs::SynonymQuery::new("body").build().rewrite(),
        Query::MatchNone
    );
    // the boost validation matches Lucene's
    assert!(
        lucene_rs::SynonymQuery::new("body")
            .add_term_boosted("x", 0.0)
            .is_err()
    );
    assert!(
        lucene_rs::SynonymQuery::new("body")
            .add_term_boosted("x", 1.5)
            .is_err()
    );
    assert!(
        lucene_rs::SynonymQuery::new("body")
            .add_term_boosted("x", f32::NAN)
            .is_err()
    );
}

#[test]
fn disjunction_max_scores_max_plus_tie_breaker() {
    let (_d, s) = build(&["quick fast dog", "quick dog", "lazy dog"]);
    // doc 0 matches both clauses; docs 1/2 match one
    let q = Query::disjunction_max(
        vec![Query::term("body", "quick"), Query::term("body", "fast")],
        0.0,
    )
    .unwrap();
    let hits = s.search(&q, 10).unwrap().score_docs;
    assert_eq!(hits.len(), 2, "docs 0 and 1 (lazy dog matches neither)");
    // with tie 0 the score is the max clause score
    let term_score = |term: &str| {
        s.search(&Query::term("body", term), 10)
            .unwrap()
            .score_docs
            .iter()
            .find(|h| s.doc(h.doc).unwrap().get_str("id") == Some("0"))
            .map(|h| h.score)
            .unwrap()
    };
    let t0_score = term_score("quick").max(term_score("fast"));
    let hit0 = hits
        .iter()
        .find(|h| s.doc(h.doc).unwrap().get_str("id") == Some("0"))
        .unwrap();
    assert_eq!(hit0.score, t0_score, "tie 0 keeps only the max");
    // tie 0.5 adds half of the lower clause's score
    let q = Query::disjunction_max(
        vec![Query::term("body", "quick"), Query::term("body", "fast")],
        0.5,
    )
    .unwrap();
    let hits = s.search(&q, 10).unwrap().score_docs;
    // the lower clause is the one that is not the maximum
    let lower = term_score("quick").min(term_score("fast"));
    let expected = f64::from(t0_score) + 0.5 * f64::from(lower);
    let hit0 = hits
        .iter()
        .find(|h| s.doc(h.doc).unwrap().get_str("id") == Some("0"))
        .unwrap();
    assert!(
        (f64::from(hit0.score) - expected).abs() < 1e-5,
        "max + 0.5*lower"
    );
    // a lone disjunct collapses to it; the tie validation matches Lucene's
    let single = vec![Query::term("body", "quick")];
    assert_eq!(
        Query::disjunction_max(single.clone(), 0.0)
            .unwrap()
            .rewrite(),
        Query::term("body", "quick")
    );
    assert!(Query::disjunction_max(single, 1.5).is_err());
}

#[test]
fn multi_phrase_matches_slot_alternatives() {
    // doc 0: "one two three", doc 1: "one X two three", doc 2: "two three"
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
    for (id, toks) in [
        ("0", vec!["one", "two", "three"]),
        ("1", vec!["one", "x", "two", "three"]),
        ("2", vec!["two", "three"]),
    ] {
        let mut d = Document::new().with(Field::string("id", id, Store::Yes));
        for t in toks {
            d.add(Field::text("body", t, Store::No));
        }
        w.add_document(&d).unwrap();
    }
    w.commit().unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());

    // slot 0 accepts one|two, slot 1 accepts three: doc 0 (one@0 three@2),
    // doc 1 (three@3), doc 2 (two@0 three@1)
    let q = lucene_rs::MultiPhraseQuery::new("body")
        .terms_at(["one", "two"], 0)
        .term_at("three", 1)
        .build();
    assert_eq!(
        sort(ids(&s, &q)),
        ["0", "1", "2"].map(String::from).to_vec()
    );
    assert_eq!(s.count(&q).unwrap(), 3);
    // exact phrase over single alternatives: one three (positions 0,1) matches
    // nothing here — the rewrite of a one-slot query is the term union
    let single = lucene_rs::MultiPhraseQuery::new("body")
        .terms_at(["one", "two"], 0)
        .build();
    let rewritten = single.rewrite();
    let Query::Boolean(b) = &rewritten else {
        panic!("one slot rewrites to a union, got {rewritten:?}");
    };
    assert_eq!(b.clauses.len(), 2);
    // empty slots match nothing
    assert_eq!(
        lucene_rs::MultiPhraseQuery::new("body").build().rewrite(),
        Query::MatchNoDocs
    );
    // slop: the alternatives move within one position of each other
    let sloppy = lucene_rs::MultiPhraseQuery::new("body")
        .term_at("one", 0)
        .term_at("three", 1)
        .slop(1)
        .build();
    // doc 0: one@0 three@2 (gap 2 > slop+1? matchLength = 2-0-1 = 1 <= 1 -> match)
    assert_eq!(sort(ids(&s, &sloppy)), ["0"].map(String::from).to_vec());
}

#[test]
fn match_no_docs_matches_nothing() {
    let (_d, s) = build(&["apple"]);
    assert_eq!(ids(&s, &Query::MatchNoDocs).len(), 0);
    assert_eq!(s.count(&Query::MatchNoDocs).unwrap(), 0);
    assert_eq!(Query::MatchNoDocs, Query::MatchNoDocs);
}

#[test]
fn dismax_union_walk_matches_the_or() {
    // reproduce the big-corpus walk: many docs, two members with skewed dfs
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(dir.path(), IndexWriterConfig::default()).unwrap();
    // 300 docs: 200 with griffith, 150 with observatory, 100 with both
    for i in 0..300u32 {
        let mut d = Document::new().with(Field::string("id", i.to_string(), Store::Yes));
        if i < 200 {
            d.add(Field::text("body", "griffith", Store::No));
        }
        if (50..200).contains(&i) {
            d.add(Field::text("body", "observatory", Store::No));
        }
        d.add(Field::text("body", format!("pad {}", i % 17), Store::No));
        w.add_document(&d).unwrap();
    }
    w.commit().unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    let or = lucene_rs::BooleanQuery::new()
        .should(Query::term("body", "griffith"))
        .should(Query::term("body", "observatory"))
        .build();
    let dismax = Query::disjunction_max(
        vec![
            Query::term("body", "griffith"),
            Query::term("body", "observatory"),
        ],
        0.3,
    )
    .unwrap();
    let or_n = s.search(&or, 1000).unwrap().total_hits.value;
    let dm_n = s.search(&dismax, 1000).unwrap().total_hits.value;
    assert_eq!(or_n, dm_n, "union walk must match the OR");
    // the count path walks the same union: exact against the OR's total
    assert_eq!(s.count(&dismax).unwrap(), or_n, "dismax count == OR total");
    assert_eq!(s.count(&or).unwrap(), or_n);
}
