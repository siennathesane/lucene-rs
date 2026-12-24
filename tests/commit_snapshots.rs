//! Commit snapshots and the deletion-policy API (issue: gap card "Commit snapshots"):
//! [`SnapshotDeletionPolicy`] pins commits against cleanup (refcounted), the persistent
//! variant survives writer reopen, commits carry user data, and readers can open any
//! specific commit (`DirectoryReader::open_commit` / `open_at`).

#![allow(
    clippy::unwrap_used,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::{
    DirectoryReader, Document, Field, IndexDeletionPolicy, IndexSearcher, IndexWriter,
    IndexWriterConfig, KeepOnlyLastCommitDeletionPolicy, OpenMode,
    PersistentSnapshotDeletionPolicy, Query, SnapshotDeletionPolicy, Store,
};
use std::collections::BTreeMap;
use std::sync::Arc;

fn doc(id: &str) -> Document {
    Document::new()
        .with(Field::string("id", id, Store::Yes))
        .with(Field::text("body", "snapshot body text", Store::Yes))
}

fn writer(dir: &std::path::Path, policy: Arc<dyn IndexDeletionPolicy>) -> IndexWriter {
    IndexWriter::open(
        dir,
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .open_mode(OpenMode::CreateOrAppend)
            .index_deletion_policy(policy),
    )
    .unwrap()
}

fn ids(searcher: &IndexSearcher) -> Vec<String> {
    let mut out: Vec<(u32, String)> = searcher
        .search(&Query::MatchAll, 100)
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

fn on_disk(dir: &std::path::Path, file: &str) -> bool {
    dir.join(file).exists()
}

fn snapshot_policy() -> Arc<SnapshotDeletionPolicy> {
    Arc::new(SnapshotDeletionPolicy::new(Arc::new(
        KeepOnlyLastCommitDeletionPolicy,
    )))
}

#[test]
fn snapshot_pins_its_commit_across_later_commits() {
    let dir = tempfile::tempdir().unwrap();
    let policy = snapshot_policy();
    let w = writer(dir.path(), policy.clone());
    w.add_document(&doc("a")).unwrap();
    w.add_document(&doc("b")).unwrap();
    w.commit().unwrap(); // gen 1: _0
    let snap = policy.snapshot().unwrap();
    assert_eq!(snap.generation(), 1);
    assert_eq!(snap.segment_count(), 1);
    assert_eq!(snap.segments_file_name(), "segments_1");
    assert!(snap.file_names().contains(&"segments_1".to_string()));

    // more documents, a second commit: the pinned view is unchanged
    w.add_document(&doc("c")).unwrap();
    w.add_document(&doc("d")).unwrap();
    w.commit().unwrap(); // gen 2

    let pinned = IndexSearcher::new(DirectoryReader::open_commit(&snap).unwrap());
    assert_eq!(pinned.reader().num_docs(), 2);
    assert_eq!(ids(&pinned), ["a", "b"]);
    let latest = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(latest.reader().num_docs(), 4);

    // open_at reaches the same commit without holding an IndexCommit
    let at = IndexSearcher::new(DirectoryReader::open_at(dir.path(), 1).unwrap());
    assert_eq!(ids(&at), ["a", "b"]);
    // a reader exposes its own commit point
    assert_eq!(latest.reader().index_commit().generation(), 2);
    assert_eq!(at.reader().index_commit().generation(), 1);
}

#[test]
fn cleanup_honors_snapshots_across_merges() {
    let dir = tempfile::tempdir().unwrap();
    let policy = snapshot_policy();
    let w = writer(dir.path(), policy.clone());
    w.add_document(&doc("a")).unwrap();
    w.add_document(&doc("b")).unwrap();
    w.commit().unwrap(); // gen 1: _0
    let snap = policy.snapshot().unwrap();

    w.add_document(&doc("c")).unwrap();
    w.commit().unwrap(); // gen 2: _0, _1
    w.force_merge(1).unwrap();
    w.commit().unwrap(); // gen 3: merged segment replaces _0 and _1

    // the pinned commit's files survive the merge cleanup; the unpinned ones go
    assert!(on_disk(dir.path(), "segments_1"), "pinned commit file kept");
    assert!(on_disk(dir.path(), "_0.si"), "pinned segment kept");
    assert!(!on_disk(dir.path(), "_1.si"), "unpinned segment cleaned");
    assert!(
        !on_disk(dir.path(), "segments_2"),
        "unpinned commit cleaned"
    );

    let pinned = IndexSearcher::new(DirectoryReader::open_commit(&snap).unwrap());
    assert_eq!(ids(&pinned), ["a", "b"]);
    let latest = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(latest.reader().num_docs(), 3);
    assert_eq!(latest.reader().segments().len(), 1);
}

#[test]
fn release_snapshot_lets_cleanup_delete() {
    let dir = tempfile::tempdir().unwrap();
    let policy = snapshot_policy();
    let w = writer(dir.path(), policy.clone());
    w.add_document(&doc("a")).unwrap();
    w.add_document(&doc("b")).unwrap();
    w.commit().unwrap(); // gen 1: _0
    let snap = policy.snapshot().unwrap();
    w.add_document(&doc("c")).unwrap();
    w.commit().unwrap(); // gen 2
    w.force_merge(1).unwrap();
    w.commit().unwrap(); // gen 3: _0 unreferenced-but-snapshotted, kept
    assert!(on_disk(dir.path(), "_0.si"));

    policy.release(&snap).unwrap();
    // releasing alone does not delete: the policy is re-consulted at the next commit
    // (Lucene's IndexFileDeleter); a cleanup before that still sees the old flags
    w.delete_unused_files().unwrap();
    assert!(on_disk(dir.path(), "_0.si"));
    w.add_document(&doc("d")).unwrap();
    w.commit().unwrap();
    assert!(!on_disk(dir.path(), "_0.si"));
    assert!(DirectoryReader::open_commit(&snap).is_err());

    // double release: the snapshot is no longer held
    assert!(policy.release(&snap).is_err());
}

#[test]
fn snapshots_are_refcounted() {
    let dir = tempfile::tempdir().unwrap();
    let policy = snapshot_policy();
    let w = writer(dir.path(), policy.clone());
    w.add_document(&doc("a")).unwrap();
    w.commit().unwrap(); // gen 1
    let s1 = policy.snapshot().unwrap();
    let s2 = policy.snapshot().unwrap();
    assert_eq!(s1.generation(), s2.generation());
    assert_eq!(policy.get_snapshot_count(), 2);
    assert_eq!(policy.get_snapshots().len(), 1);
    assert!(policy.index_commit(1).is_some());
    assert!(policy.index_commit(99).is_none());

    w.add_document(&doc("b")).unwrap();
    w.commit().unwrap();
    w.force_merge(1).unwrap();
    w.commit().unwrap();
    // one hold released: still pinned
    policy.release(&s1).unwrap();
    assert_eq!(policy.get_snapshot_count(), 1);
    w.add_document(&doc("c")).unwrap();
    w.commit().unwrap();
    assert!(on_disk(dir.path(), "_0.si"));

    // last hold released: the policy drops it at the next commit
    policy.release(&s2).unwrap();
    w.add_document(&doc("d")).unwrap();
    w.commit().unwrap();
    assert!(!on_disk(dir.path(), "_0.si"));
}

#[test]
fn snapshot_before_a_writer_uses_it_is_an_error() {
    let policy = snapshot_policy();
    assert!(policy.snapshot().is_err());
    assert!(policy.release_generation(1).is_err());

    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path(), policy.clone());
    assert!(policy.snapshot().is_err(), "no commit yet");
    w.add_document(&doc("a")).unwrap();
    w.commit().unwrap();
    assert!(policy.snapshot().is_ok());
}

#[test]
fn user_data_round_trips() {
    let dir = tempfile::tempdir().unwrap();
    let mut data = BTreeMap::new();
    data.insert("tag".to_string(), "nightly".to_string());
    let w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .open_mode(OpenMode::Create)
            .commit_user_data(data.clone()),
    )
    .unwrap();
    w.add_document(&doc("a")).unwrap();
    w.commit().unwrap();
    let gen1 = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap())
        .reader()
        .index_commit();
    // live data was consumed by the commit; set new data for the next one
    assert!(w.commit_user_data().unwrap().is_empty());
    let mut next = BTreeMap::new();
    next.insert("tag".to_string(), "release".to_string());
    w.set_commit_user_data(next);
    w.add_document(&doc("b")).unwrap();
    w.commit().unwrap();

    // gen 1's segments_N is gone under the default policy — but its held commit object
    // still carries the user data it was written with
    assert!(!on_disk(dir.path(), "segments_1"));
    assert_eq!(
        gen1.user_data().get("tag").map(String::as_str),
        Some("nightly")
    );
    let r = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    let commit = r.reader().index_commit();
    assert_eq!(commit.generation(), 2);
    assert_eq!(
        commit.user_data().get("tag").map(String::as_str),
        Some("release")
    );
}

#[test]
fn persistent_snapshots_survive_writer_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let make_policy = || {
        Arc::new(
            PersistentSnapshotDeletionPolicy::new(
                Arc::new(KeepOnlyLastCommitDeletionPolicy),
                dir.path(),
            )
            .unwrap(),
        )
    };
    {
        let policy = make_policy();
        let w = writer(dir.path(), policy.clone());
        w.add_document(&doc("a")).unwrap();
        w.add_document(&doc("b")).unwrap();
        w.commit().unwrap(); // gen 1
        policy.snapshot().unwrap();
        w.add_document(&doc("c")).unwrap();
        w.commit().unwrap(); // gen 2
        // writer dropped; an in-memory snapshot would die here — the saved one lives
    }
    {
        let policy = make_policy();
        let w = writer(dir.path(), policy.clone());
        assert_eq!(
            policy.get_snapshot_count(),
            1,
            "reloaded from the save file"
        );
        w.force_merge(1).unwrap();
        w.commit().unwrap(); // gen 3: _0 replaced, but pinned
        assert!(on_disk(dir.path(), "_0.si"), "persistent snapshot kept it");
        let gen1 = DirectoryReader::open_at(dir.path(), 1).unwrap();
        assert_eq!(gen1.num_docs(), 2);
    }
}

#[test]
fn rollback_discards_uncommitted_changes() {
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path(), Arc::new(KeepOnlyLastCommitDeletionPolicy));
    w.add_document(&doc("a")).unwrap();
    w.commit().unwrap();
    w.add_document(&doc("b")).unwrap();
    w.force_merge(1).unwrap(); // creates an uncommitted merged segment
    assert!(w.rollback().is_ok());

    // the writer is closed: the lock is free, and the index is at the last commit
    let r = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(r.reader().num_docs(), 1);
    assert_eq!(ids(&r), ["a"]);
    let w2 = writer(dir.path(), Arc::new(KeepOnlyLastCommitDeletionPolicy));
    w2.add_document(&doc("c")).unwrap();
    w2.commit().unwrap();
    let r = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(ids(&r), ["a", "c"]);
}

#[test]
fn open_writer_from_a_specific_commit() {
    let dir = tempfile::tempdir().unwrap();
    // keep gen 1 alive across the writer drop: the persistent policy reloads its
    // refcounts (the documented pairing with Lucene's setIndexCommit)
    let make_policy = || {
        Arc::new(
            PersistentSnapshotDeletionPolicy::new(
                Arc::new(KeepOnlyLastCommitDeletionPolicy),
                dir.path(),
            )
            .unwrap(),
        )
    };
    let gen1 = {
        let policy = make_policy();
        let w = writer(dir.path(), policy.clone());
        w.add_document(&doc("a")).unwrap();
        w.add_document(&doc("b")).unwrap();
        w.commit().unwrap(); // gen 1
        let commit = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap())
            .reader()
            .index_commit();
        policy.snapshot().unwrap();
        w.add_document(&doc("c")).unwrap();
        w.commit().unwrap(); // gen 2
        commit
    };
    // branch off gen 1: gen 2's changes are not part of this writer's history
    let policy = make_policy();
    let w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .open_mode(OpenMode::CreateOrAppend)
            .index_deletion_policy(policy)
            .index_commit(gen1),
    )
    .unwrap();
    assert_eq!(w.num_docs(), 2);
    w.add_document(&doc("d")).unwrap();
    w.commit().unwrap();
    drop(w);

    let r = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(ids(&r), ["a", "b", "d"], "gen 2's doc was superseded");
    // the pinned gen 1 is still openable
    assert_eq!(
        DirectoryReader::open_at(dir.path(), 1).unwrap().num_docs(),
        2
    );
}
