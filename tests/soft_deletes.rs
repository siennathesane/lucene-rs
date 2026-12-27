//! Soft deletes (issue: gap card "Soft deletes"): with
//! `IndexWriterConfig::soft_deletes`, deletes mark documents instead of removing them
//! from live docs. Search hides them; a recovery reader
//! (`DirectoryReader::open_include_soft`) with `Query::SoftDeleted` sees exactly the
//! marked documents; the merge policy decides what happens to them physically.

#![allow(
    clippy::unwrap_used,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::{OpenMode, SoftDeletesPolicy};
use lucene_rs::{
    DirectoryReader, Document, Field, IndexSearcher, IndexWriter, IndexWriterConfig, Query, Store,
    Term,
};

fn doc(id: &str, body: &str) -> Document {
    Document::new()
        .with(Field::string("id", id, Store::Yes))
        .with(Field::text("body", body, Store::Yes))
}

fn writer(dir: &std::path::Path, retention: SoftDeletesPolicy) -> IndexWriter {
    IndexWriter::open(
        dir,
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .open_mode(OpenMode::Create)
            .soft_deletes(true)
            .soft_retention(retention),
    )
    .unwrap()
}

fn ids(searcher: &IndexSearcher, q: &Query) -> Vec<String> {
    let mut out: Vec<(u32, String)> = searcher
        .search(q, 100)
        .unwrap()
        .score_docs
        .iter()
        .map(|h| {
            (
                h.doc,
                searcher
                    .doc(h.doc)
                    .unwrap()
                    .get_str("id")
                    .unwrap()
                    .to_string(),
            )
        })
        .collect();
    out.sort_by_key(|(d, _)| *d);
    out.into_iter().map(|(_, id)| id).collect()
}

fn counts(dir: &std::path::Path) -> (u64, u64, u64) {
    // (num_docs, count(all), count(SoftDeleted)) on the default reader
    let s = IndexSearcher::new(DirectoryReader::open(dir).unwrap());
    let num = u64::from(s.reader().num_docs());
    let all = s.count(&Query::MatchAll).unwrap();
    let soft = s.count(&Query::SoftDeleted).unwrap();
    (num, all, soft)
}

#[test]
fn soft_deleted_docs_are_invisible_but_recoverable() {
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path(), SoftDeletesPolicy::Retain);
    for id in ["a", "b", "c", "d"] {
        w.add_document(&doc(id, "w共同 common text")).unwrap();
    }
    w.commit().unwrap();
    w.delete_documents(&Term::new("id", "a"));
    w.delete_documents(&Term::new("id", "c"));
    w.commit().unwrap();

    // default reader: soft-deleted docs are gone from search and counts
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(s.count(&Query::term("id", "a")).unwrap(), 0);
    assert_eq!(s.count(&Query::term("id", "c")).unwrap(), 0);
    assert_eq!(s.count(&Query::MatchAll).unwrap(), 2);
    assert_eq!(s.reader().num_docs(), 2);
    assert_eq!(s.count(&Query::SoftDeleted).unwrap(), 0);
    assert_eq!(ids(&s, &Query::term("body", "common")), ["b", "d"]);

    // recovery reader: exactly the marked documents, bodies still readable
    let r = IndexSearcher::new(DirectoryReader::open_include_soft(dir.path()).unwrap());
    assert_eq!(r.count(&Query::SoftDeleted).unwrap(), 2);
    let td = r.search(&Query::SoftDeleted, 100).unwrap();
    assert_eq!(td.total_hits.value, 2);
    assert_eq!(ids(&r, &Query::SoftDeleted), ["a", "c"]);
    assert_eq!(r.count(&Query::term("id", "a")).unwrap(), 1);
    let d = r
        .doc(r.search(&Query::term("id", "a"), 10).unwrap().score_docs[0].doc)
        .unwrap();
    assert_eq!(d.get_str("id"), Some("a"));
}

#[test]
fn soft_deletes_persist_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    {
        let w = writer(dir.path(), SoftDeletesPolicy::Retain);
        for id in ["a", "b", "c"] {
            w.add_document(&doc(id, "persist text")).unwrap();
        }
        w.commit().unwrap();
        w.delete_documents(&Term::new("id", "b"));
        w.commit().unwrap();
    }
    // fresh readers (fresh .si/segments parse + .sdel load)
    let (num, all, soft) = counts(dir.path());
    assert_eq!((num, all, soft), (2, 2, 0));
    let r = IndexSearcher::new(DirectoryReader::open_include_soft(dir.path()).unwrap());
    assert_eq!(r.count(&Query::SoftDeleted).unwrap(), 1);
    assert_eq!(ids(&r, &Query::SoftDeleted), ["b"]);
}

#[test]
fn retained_soft_deletes_survive_a_merge() {
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path(), SoftDeletesPolicy::Retain);
    for id in ["a", "b", "c", "d", "e"] {
        w.add_document(&doc(id, "retain merge text")).unwrap();
    }
    w.commit().unwrap();
    w.delete_documents(&Term::new("id", "a"));
    w.delete_documents(&Term::new("id", "e"));
    w.commit().unwrap();
    w.force_merge(1).unwrap();
    w.commit().unwrap();

    // still invisible on the default reader; marks carried into the merged segment
    let (num, all, soft) = counts(dir.path());
    assert_eq!((num, all, soft), (3, 3, 0));
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(s.reader().segments().len(), 1);
    assert_eq!(ids(&s, &Query::term("body", "retain")), ["b", "c", "d"]);

    let r = IndexSearcher::new(DirectoryReader::open_include_soft(dir.path()).unwrap());
    assert_eq!(r.count(&Query::SoftDeleted).unwrap(), 2);
    assert_eq!(ids(&r, &Query::SoftDeleted), ["a", "e"]);
    // stored fields survived the merge for soft-deleted docs
    let hits = r.search(&Query::SoftDeleted, 10).unwrap().score_docs;
    for h in &hits {
        assert!(r.doc(h.doc).unwrap().get_str("id").is_some());
    }
}

#[test]
fn drop_policy_purges_soft_deletes_at_merge() {
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path(), SoftDeletesPolicy::Drop);
    for id in ["a", "b", "c", "d", "e"] {
        w.add_document(&doc(id, "drop merge text")).unwrap();
    }
    w.commit().unwrap();
    w.delete_documents(&Term::new("id", "a"));
    w.commit().unwrap();
    w.force_merge(1).unwrap();
    w.commit().unwrap();

    // physically gone: nothing marked, nothing recoverable, one clean segment
    let r = IndexSearcher::new(DirectoryReader::open_include_soft(dir.path()).unwrap());
    assert_eq!(r.count(&Query::SoftDeleted).unwrap(), 0);
    assert_eq!(r.count(&Query::term("id", "a")).unwrap(), 0);
    assert_eq!(r.count(&Query::MatchAll).unwrap(), 4);
    assert_eq!(r.reader().segments().len(), 1);
}

#[test]
fn update_document_marks_the_old_doc_soft() {
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path(), SoftDeletesPolicy::Retain);
    w.add_document(&doc("a", "old body")).unwrap();
    w.commit().unwrap();
    w.update_document(&Term::new("id", "a"), &doc("a", "new body"))
        .unwrap();
    w.commit().unwrap();

    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    let hits = s.search(&Query::term("id", "a"), 10).unwrap();
    assert_eq!(hits.score_docs.len(), 1);
    assert_eq!(
        s.doc(hits.score_docs[0].doc).unwrap().get_str("body"),
        Some("new body")
    );

    let r = IndexSearcher::new(DirectoryReader::open_include_soft(dir.path()).unwrap());
    assert_eq!(r.count(&Query::SoftDeleted).unwrap(), 1);
    assert_eq!(
        ids(&r, &Query::SoftDeleted),
        ["a"],
        "the soft-deleted old version is recoverable"
    );
}

#[test]
fn tiered_natural_merging_terminates_with_retained_marks() {
    // a soft-heavy index under the tiered policy: the retained marks re-materialize as
    // published deletions in every merged segment, so the deleted-percentage budget
    // stays violated — natural merging must stop instead of re-selecting the same
    // singleton merge forever
    let dir = tempfile::tempdir().unwrap();
    let config = IndexWriterConfig::new(WhitespaceAnalyzer)
        .soft_deletes(true)
        .max_buffered_docs(2)
        .open_mode(OpenMode::Create);
    let w = IndexWriter::open(dir.path(), config).unwrap();
    for i in 0..20 {
        w.add_document(&doc(&i.to_string(), "body text")).unwrap();
        if i % 5 == 0 {
            w.commit().unwrap();
        }
    }
    // soft-delete most of the corpus
    for i in 0..16 {
        let id = i.to_string();
        w.delete_documents(&Term::new("id", &id));
    }
    w.commit().unwrap();
    w.close().unwrap();

    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(s.count(&Query::MatchAll).unwrap(), 4);
    let r = IndexSearcher::new(DirectoryReader::open_include_soft(dir.path()).unwrap());
    assert_eq!(r.count(&Query::SoftDeleted).unwrap(), 16);
}
