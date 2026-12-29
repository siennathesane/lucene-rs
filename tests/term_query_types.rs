// A test oracle: direct unwraps over a controlled corpus, and the byte-range
// comparators read single-byte slices.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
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
fn match_no_docs_matches_nothing() {
    let (_d, s) = build(&["apple"]);
    assert_eq!(ids(&s, &Query::MatchNoDocs).len(), 0);
    assert_eq!(s.count(&Query::MatchNoDocs).unwrap(), 0);
    assert_eq!(Query::MatchNoDocs, Query::MatchNoDocs);
}
