//! Index-time sorting (issue: gap card "Index-time sorting"): a writer configured with an
//! index sort stores every segment's documents in sort order — at flush and across merges —
//! and sorted search terminates a segment early once its hits cannot improve.

#![allow(
    clippy::unwrap_used,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::search::{MissingValue, Sort, SortField, SortOrder};
use lucene_rs::{
    DirectoryReader, Document, Field, IndexSearcher, IndexWriter, IndexWriterConfig, OpenMode,
    Query, Store, Term,
};

fn doc(id: &str, rank: i64) -> Document {
    Document::new()
        .with(Field::string("id", id, Store::Yes))
        .with(Field::numeric_i64("rank", rank, Store::Yes))
        .with(Field::text("body", "common sort text", Store::Yes))
}

fn doc_without_rank(id: &str) -> Document {
    Document::new()
        .with(Field::string("id", id, Store::Yes))
        .with(Field::text("body", "common sort text", Store::Yes))
}

fn writer(dir: &std::path::Path, sort: Vec<SortField>, buffered: u32) -> IndexWriter {
    let config = IndexWriterConfig::new(WhitespaceAnalyzer)
        .open_mode(OpenMode::Create)
        .max_buffered_docs(buffered);
    IndexWriter::open(dir, config.index_sort(sort).unwrap()).unwrap()
}

fn plain_writer(dir: &std::path::Path, buffered: u32) -> IndexWriter {
    IndexWriter::open(
        dir,
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .open_mode(OpenMode::Create)
            .max_buffered_docs(buffered),
    )
    .unwrap()
}

/// Physical document order: `MatchAll` scores are all equal, so hits come back in global
/// document ID order — one segment's stored order (assertions that span segments must
/// merge or read per segment).
fn physical_ids(searcher: &IndexSearcher) -> Vec<String> {
    searcher
        .search(&Query::MatchAll, 1000)
        .unwrap()
        .score_docs
        .iter()
        .map(|h| {
            searcher
                .doc(h.doc)
                .unwrap()
                .get_str("id")
                .unwrap()
                .to_string()
        })
        .collect()
}

fn rank_sort(desc: bool) -> Vec<SortField> {
    vec![SortField::new(
        "rank",
        if desc {
            SortOrder::Desc
        } else {
            SortOrder::Asc
        },
        MissingValue::First,
    )]
}

#[test]
fn sorted_flush_orders_documents() {
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path(), rank_sort(false), 100);
    for (id, rank) in [("a", 5), ("b", 1), ("c", 4), ("d", 2), ("e", 3)] {
        w.add_document(&doc(id, rank)).unwrap();
    }
    w.commit().unwrap();

    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(physical_ids(&s), ["b", "d", "e", "c", "a"]);
    // the sort is recorded in the segment and survives reopen
    let segs = s.reader().segments();
    assert_eq!(segs.len(), 1);
    assert_eq!(segs[0].index_sort(), Some(rank_sort(false).as_slice()));
}

#[test]
fn unsorted_default_keeps_insertion_order() {
    let dir = tempfile::tempdir().unwrap();
    let w = plain_writer(dir.path(), 100);
    for (id, rank) in [("a", 5), ("b", 1), ("c", 4), ("d", 2), ("e", 3)] {
        w.add_document(&doc(id, rank)).unwrap();
    }
    w.commit().unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(physical_ids(&s), ["a", "b", "c", "d", "e"]);
    assert_eq!(s.reader().segments()[0].index_sort(), None);
}

#[test]
fn sorted_merge_interleaves_by_key() {
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path(), rank_sort(false), 3);
    // several flushes, keys interleaved across them
    for (id, rank) in [
        ("a", 9),
        ("b", 2),
        ("c", 7),
        ("d", 1),
        ("e", 5),
        ("f", 3),
        ("g", 8),
    ] {
        w.add_document(&doc(id, rank)).unwrap();
    }
    w.commit().unwrap();
    assert!(s_row_count(&w) > 1, "test wants multiple segments");
    w.force_merge(1).unwrap();
    w.commit().unwrap();

    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(s.reader().segments().len(), 1);
    assert_eq!(physical_ids(&s), ["d", "b", "f", "e", "c", "g", "a"]);
    assert_eq!(
        s.reader().segments()[0].index_sort(),
        Some(rank_sort(false).as_slice())
    );
}

fn s_row_count(w: &IndexWriter) -> usize {
    w.get_reader().unwrap().segments().len()
}

#[test]
fn missing_sort_keys_sort_first() {
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path(), rank_sort(false), 100);
    w.add_document(&doc("a", 5)).unwrap();
    w.add_document(&doc_without_rank("m1")).unwrap();
    w.add_document(&doc("b", 1)).unwrap();
    w.add_document(&doc_without_rank("m2")).unwrap();
    w.commit().unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    // MissingValue::First: unranked docs precede ranked ones whatever the direction
    assert_eq!(physical_ids(&s), ["m1", "m2", "b", "a"]);

    let dir2 = tempfile::tempdir().unwrap();
    let w = writer(dir2.path(), rank_sort(true), 100);
    w.add_document(&doc("a", 5)).unwrap();
    w.add_document(&doc_without_rank("m1")).unwrap();
    w.add_document(&doc("b", 1)).unwrap();
    w.add_document(&doc_without_rank("m2")).unwrap();
    w.commit().unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir2.path()).unwrap());
    assert_eq!(physical_ids(&s), ["m1", "m2", "a", "b"]);
}

#[test]
fn keyword_sort_and_multi_field() {
    let dir = tempfile::tempdir().unwrap();
    let sort = vec![
        SortField::new("tag", SortOrder::Asc, MissingValue::First),
        SortField::new("rank", SortOrder::Desc, MissingValue::Last),
    ];
    let w = writer(dir.path(), sort, 100);
    let mk = |id: &str, tag: &str, rank: i64| -> Document {
        Document::new()
            .with(Field::string("id", id, Store::Yes))
            .with(Field::sorted_keyword("tag", tag, Store::Yes))
            .with(Field::numeric_i64("rank", rank, Store::Yes))
    };
    for (id, tag, rank) in [
        ("a", "z", 1),
        ("b", "y", 9),
        ("c", "y", 2),
        ("d", "x", 5),
        ("e", "y", 9),
    ] {
        w.add_document(&mk(id, tag, rank)).unwrap();
    }
    w.commit().unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    // tag asc, rank desc, insertion order on full ties ("b" before "e")
    assert_eq!(physical_ids(&s), ["d", "b", "e", "c", "a"]);
}

/// Early termination must not change results: the same documents on an unsorted twin
/// index give the same top-k for every size (ranks are unique, so ties never mask a
/// difference in ordering).
#[test]
fn early_termination_matches_full_scan() {
    let docs: Vec<(String, i64)> = (0..40)
        .map(|i| (format!("d{i}"), ((i * 17) + 3) % 41))
        .collect();
    let sorted_dir = tempfile::tempdir().unwrap();
    let w = writer(sorted_dir.path(), rank_sort(false), 3);
    for (id, rank) in &docs {
        w.add_document(&doc(id, *rank)).unwrap();
    }
    w.commit().unwrap();

    let twin_dir = tempfile::tempdir().unwrap();
    let w = plain_writer(twin_dir.path(), 3);
    for (id, rank) in &docs {
        w.add_document(&doc(id, *rank)).unwrap();
    }
    w.commit().unwrap();

    let sorted = IndexSearcher::new(DirectoryReader::open(sorted_dir.path()).unwrap());
    let twin = IndexSearcher::new(DirectoryReader::open(twin_dir.path()).unwrap());
    let sort = Sort::Fields(rank_sort(false));
    for size in [1, 2, 3, 7, 40] {
        let a = sorted
            .search_after(&Query::MatchAll, &sort, size, None)
            .unwrap();
        let b = twin
            .search_after(&Query::MatchAll, &sort, size, None)
            .unwrap();
        let a_ids: Vec<String> = a
            .iter()
            .map(|h| {
                sorted
                    .doc(h.doc)
                    .unwrap()
                    .get_str("id")
                    .unwrap()
                    .to_string()
            })
            .collect();
        let b_ids: Vec<String> = b
            .iter()
            .map(|h| twin.doc(h.doc).unwrap().get_str("id").unwrap().to_string())
            .collect();
        assert_eq!(a_ids, b_ids, "size {size}");
        // the top-k of the sorted index is the global key order prefix
        let mut want: Vec<i64> = docs.iter().map(|(_, r)| *r).collect();
        want.sort_unstable();
        let got: Vec<i64> = a_ids
            .iter()
            .map(|id| docs.iter().find(|(d, _)| d == id).map(|(_, r)| *r).unwrap())
            .collect();
        assert_eq!(got, want[..got.len()], "size {size}");
    }
}

/// Randomized: unique ranks added in random order, many flushes, deletes, one merged
/// segment; the stored order equals the rank order and the sort survives.
#[test]
fn randomized_sort_across_flushes_merges_and_deletes() {
    let mut rng: u64 = 0x5EED_1A2B_3C4D_5E6F;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    // unique ranks, inserted in shuffled order
    let mut ranks: Vec<i64> = (0..200).collect();
    for i in (1..ranks.len()).rev() {
        ranks.swap(i, (next() as usize) % (i + 1));
    }
    let dir = tempfile::tempdir().unwrap();
    let w = writer(dir.path(), rank_sort(false), 3);
    let mut live: Vec<(String, i64)> = Vec::new();
    for (i, rank) in ranks.iter().enumerate() {
        let id = format!("d{i}");
        w.add_document(&doc(&id, *rank)).unwrap();
        live.push((id, *rank));
    }
    w.commit().unwrap();
    // delete a deterministic subset (hard deletes: gone from the order)
    for (id, _) in live.iter().filter(|(id, _)| id.ends_with('3')) {
        w.delete_documents(&Term::new("id", id));
    }
    live.retain(|(id, _)| !id.ends_with('3'));
    w.force_merge(1).unwrap();
    w.commit().unwrap();

    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(s.reader().segments().len(), 1);
    let mut want: Vec<(String, i64)> = live.clone();
    want.sort_by_key(|(_, rank)| *rank);
    assert_eq!(
        physical_ids(&s),
        want.iter().map(|(id, _)| id.clone()).collect::<Vec<_>>()
    );
    assert_eq!(
        s.reader().segments()[0].index_sort(),
        Some(rank_sort(false).as_slice())
    );
}
