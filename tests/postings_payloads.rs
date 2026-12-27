//! Postings payloads (#25): per-position payload bytes written into the Lucene104
//! `.pay`/`.pos` streams, read back per position, and preserved across merges/reopens.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::codec::postings_reader::NO_MORE_DOCS;
use lucene_rs::index::OpenMode;
use lucene_rs::{
    DirectoryReader, Document, Field, FieldType, IndexSearcher, IndexWriter, IndexWriterConfig,
    Store,
};

fn joined(toks: &[(&str, &[u8])]) -> String {
    toks.iter().map(|(t, _)| *t).collect::<Vec<_>>().join(" ")
}

/// Indexes `docs` (one payload field per doc) and returns the opened reader dir.
fn open(dir: &std::path::Path, docs: &[Vec<(&str, &[u8])>], offsets: bool) {
    let w = IndexWriter::open(
        dir,
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .ram_buffer_size_mb(8)
            .open_mode(OpenMode::Create),
    )
    .unwrap();
    for toks in docs {
        let mut ft = FieldType::TEXT.with_payloads(true);
        if offsets {
            ft = ft.with_index_options(lucene_rs::IndexOptions::DocsAndFreqsAndPositionsAndOffsets);
        }
        let f = Field::new("body", joined(toks), ft)
            .with_token_payloads(toks.iter().map(|(_, p)| p.to_vec()).collect());
        w.add_document(&Document::new().with(f)).unwrap();
    }
    w.commit().unwrap();
    w.close().unwrap();
}

/// Collects (doc, position) -> payload for one term across the whole reader.
fn payloads_of(reader: &DirectoryReader, term: &str) -> Vec<(u32, u32, Vec<u8>)> {
    let mut out = Vec::new();
    for (base, seg) in reader.segments().iter().enumerate() {
        let Some(info) = seg.field_infos().get("body") else {
            continue;
        };
        let Some((_fi, meta)) = seg.term_meta("body", term.as_bytes()) else {
            continue;
        };
        let offsets = info.index_options.has_offsets();
        let mut pe = seg.postings(info, &meta, true, offsets);
        loop {
            let d = pe.next_doc();
            if d == NO_MORE_DOCS {
                break;
            }
            let freq = pe.freq();
            for _ in 0..freq {
                let pos = pe.next_position();
                out.push((
                    (u32::try_from(base).unwrap_or(0) << 16) + u32::try_from(d).unwrap_or(0),
                    pos,
                    Vec::from(pe.payload()),
                ));
            }
        }
    }
    out
}

#[test]
fn payloads_round_trip_per_position() {
    let dir = tempfile::tempdir().unwrap();
    let docs: Vec<Vec<(&str, &[u8])>> = vec![
        vec![("quick", b"P1"), ("brown", b""), ("fox", b"XX")],
        vec![("lazy", b"dog-payload"), ("quick", b"Q2"), ("dog", &[])],
        vec![("quick", b"again-a-longer-payload"), ("fox", b"F")],
    ];
    open(dir.path(), &docs, false);
    let r = DirectoryReader::open(dir.path()).unwrap();

    let mut quick = payloads_of(&r, "quick");
    quick.sort_by_key(|(d, p, _)| (*d, *p));
    assert_eq!(
        quick,
        vec![
            (0, 0, b"P1".to_vec()),
            (1, 1, b"Q2".to_vec()),
            (2, 0, b"again-a-longer-payload".to_vec()),
        ]
    );
    // empty payloads read back empty
    let fox = payloads_of(&r, "fox");
    assert_eq!(fox.len(), 2);
    assert_eq!(fox[0].2, b"XX".to_vec());
    assert_eq!(fox[1].2, b"F".to_vec());
    // a term with an all-empty payload still reads its position
    let dog = payloads_of(&r, "dog");
    assert_eq!(dog.len(), 1);
    assert!(dog.iter().all(|(_, _, p)| p.is_empty()));
}

#[test]
fn payloads_survive_merges_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let payloads: Vec<String> = (0..30).map(|i| format!("p{i:02}")).collect();
    let docs: Vec<Vec<(&str, &[u8])>> = payloads
        .iter()
        .map(|p| {
            vec![
                ("common", p.as_bytes()),
                ("common", &b"second"[..]),
                ("unique", b"u"),
            ]
        })
        .collect();
    open(dir.path(), &docs, false);
    // reopen with a writer and force-merge everything into one segment
    let w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::CreateOrAppend),
    )
    .unwrap();
    w.force_merge(1).unwrap();
    w.commit().unwrap();
    w.close().unwrap();

    let r = DirectoryReader::open(dir.path()).unwrap();
    assert_eq!(r.segments().len(), 1);
    let mut common = payloads_of(&r, "common");
    common.sort_by_key(|(d, p, _)| (*d, *p));
    assert_eq!(common.len(), 60);
    // the per-doc payloads are intact after the merge rewrote every position
    for i in 0..30u32 {
        let want = format!("p{i:02}");
        assert!(
            common
                .iter()
                .any(|(_d, p, payload)| *p == 0 && payload == want.as_bytes()),
            "payload of doc {i} lost in merge"
        );
    }
}

#[test]
fn payloads_and_offsets_coexist() {
    let dir = tempfile::tempdir().unwrap();
    let docs: Vec<Vec<(&str, &[u8])>> = vec![
        vec![("alpha", b"A1"), ("beta", b"B1"), ("alpha", b"A2")],
        vec![("gamma", b"G"), ("alpha", b"")],
    ];
    open(dir.path(), &docs, true);
    let r = DirectoryReader::open(dir.path()).unwrap();
    let mut alpha = payloads_of(&r, "alpha");
    alpha.sort_by_key(|(d, p, _)| (*d, *p));
    assert_eq!(
        alpha,
        vec![
            (0, 0, b"A1".to_vec()),
            (0, 2, b"A2".to_vec()),
            (1, 1, Vec::new())
        ]
    );
    // the offsets tier still decodes alongside the payload bytes
    let seg = &r.segments()[0];
    let (info, meta) = seg.term_meta("body", b"alpha").unwrap();
    let mut pe = seg.postings(&info, &meta, true, true);
    assert_eq!(pe.next_doc(), 0);
    assert_eq!(pe.next_position(), 0);
    assert_eq!(pe.start_offset(), 0);
    assert_eq!(pe.end_offset(), 5);
    assert_eq!(pe.payload(), b"A1");
    assert_eq!(pe.next_position(), 2);
    assert_eq!(pe.payload(), b"A2");
}

#[test]
fn payload_count_mismatch_errors() {
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
    )
    .unwrap();
    // two payloads for three tokens
    let f = Field::new("body", "one two three", FieldType::TEXT.with_payloads(true))
        .with_token_payloads(vec![b"1".to_vec(), b"2".to_vec()]);
    assert!(w.add_document(&Document::new().with(f)).is_err());
    w.close().unwrap();
}

#[test]
fn plain_fields_stay_unaffected() {
    // a normal text field (no payloads) still round trips; its postings decode
    // without touching the payload path
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
    )
    .unwrap();
    w.add_document(&Document::new().with(Field::text("body", "hello world", Store::No)))
        .unwrap();
    w.commit().unwrap();
    w.close().unwrap();
    let s = IndexSearcher::new(DirectoryReader::open(dir.path()).unwrap());
    assert_eq!(
        s.count(&lucene_rs::Query::term("body", "hello")).unwrap(),
        1
    );
}
