//! Similarities beyond BM25 (#26): per-field similarity configuration; the gated
//! non-BM25 similarity (LMDirichlet) scores per its Lucene formula, each field keeps
//! its own similarity across a boolean, and LM scoring agrees with a hand-rolled
//! reference (bit-exactness vs Lucene is the SimGate differential).

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::doc_markdown
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::search::SimilarityConfig;
use lucene_rs::sim::{LmDirichlet, byte4_to_int};
use lucene_rs::{DirectoryReader, Document, Field, IndexSearcher, IndexWriter, IndexWriterConfig};

const DOCS_BODY: [&str; 6] = [
    "quick brown fox jumps over the lazy dog",
    "quick quick dog runs fast",
    "the fox is quick today",
    "something entirely different here",
    "quick brown bear walks quickly",
    "dogs and quick foxes play",
];
const DOCS_TITLE: [&str; 6] = [
    "quick report",
    "delayed quick note",
    "fox news",
    "quiet room",
    "quick brown title",
    "quick",
];

fn open() -> (std::path::PathBuf, IndexSearcher) {
    let dir = tempfile::tempdir().unwrap();
    let w = IndexWriter::open(
        dir.path(),
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .open_mode(OpenMode::Create)
            .ram_buffer_size_mb(8),
    )
    .unwrap();
    for i in 0..DOCS_BODY.len() {
        w.add_document(
            &Document::new()
                .with(Field::text("body", DOCS_BODY[i], Store::No))
                .with(Field::text("title", DOCS_TITLE[i], Store::No)),
        )
        .unwrap();
    }
    w.commit().unwrap();
    w.close().unwrap();
    let path = dir.path().to_path_buf();
    std::mem::forget(dir); // the searchers hold no dir handle; keep the files
    let s = IndexSearcher::new(DirectoryReader::open(&path).unwrap());
    (path, s)
}

const fn mu() -> f32 {
    2000.0
}

#[test]
fn lm_scores_match_the_formula() {
    let (_p, s) = open();
    let s = s.with_default_similarity(SimilarityConfig::LmDirichlet { mu: mu() });
    let hits = s
        .search(&lucene_rs::Query::term("body", "quick"), 10)
        .unwrap();
    assert_eq!(hits.score_docs.len(), 5);

    // hand-computed reference from the raw statistics
    let c = s.reader().collection_stats("body").unwrap();
    let t = s.reader().term_stats("body", b"quick").unwrap();
    let p = (t.total_term_freq as f64 + 1.0) / (c.sum_total_term_freq as f64 + 1.0);
    for h in &hits.score_docs {
        let dl = byte4_to_int(s.norm(h.doc, "body").unwrap()) as f64;
        let freq = {
            // the term frequency of this doc: reconstruct via term_meta postings
            let seg = &s.reader().segments()[0];
            let (info, meta) = seg.term_meta("body", b"quick").unwrap();
            let mut pe = seg.postings(&info, &meta, false, false);
            let mut f = 0f32;
            loop {
                if pe.next_doc() == lucene_rs::codec::postings_reader::NO_MORE_DOCS {
                    break;
                }
                if pe.doc_id() == h.doc as i32 {
                    f = pe.freq() as f32;
                    break;
                }
            }
            f
        };
        // mirrors Lucene's Math.log(1 + x) rounding on purpose
        #[allow(clippy::imprecise_flops)]
        let score = ((1.0 + f64::from(freq) / (f64::from(mu()) * p)).ln()
            + (f64::from(mu()) / (dl + f64::from(mu()))).ln())
        .max(0.0);
        assert_eq!(
            (score as f32).to_bits(),
            h.score.to_bits(),
            "doc {} freq {freq} dl {dl}",
            h.doc
        );
    }
    // the scorer object agrees with the engine too (same freq/norm inputs)
    let scorer = LmDirichlet::for_term(1.0, mu(), t.total_term_freq, c.sum_total_term_freq);
    let first = &hits.score_docs[0];
    let dl0 = byte4_to_int(s.norm(first.doc, "body").unwrap());
    let seg = &s.reader().segments()[0];
    let (info, meta) = seg.term_meta("body", b"quick").unwrap();
    let mut pe = seg.postings(&info, &meta, false, false);
    let mut first_freq = 0f32;
    loop {
        if pe.next_doc() == lucene_rs::codec::postings_reader::NO_MORE_DOCS {
            break;
        }
        if pe.doc_id() == first.doc as i32 {
            first_freq = pe.freq() as f32;
            break;
        }
    }
    assert_eq!(
        scorer
            .score(first_freq, u8::try_from(dl0).unwrap())
            .to_bits(),
        first.score.to_bits(),
        "scorer vs engine on doc {}",
        first.doc
    );
    // non-positive scores clamp to zero
    let tiny = LmDirichlet::for_term(1.0, 0.0, t.total_term_freq, c.sum_total_term_freq);
    assert_eq!(tiny.score(0.0, 8), 0.0);
}

#[test]
fn per_field_similarities_across_a_boolean() {
    // body scores with LMDirichlet, title with BM25: the boolean sums each field's own
    // similarity — flipping the assignment must change the doc order
    let build = |flip: bool| {
        let (_p, s) = open();
        let s = s
            .field_similarity(
                "body",
                if flip {
                    SimilarityConfig::Bm25
                } else {
                    SimilarityConfig::LmDirichlet { mu: mu() }
                },
            )
            .field_similarity(
                "title",
                if flip {
                    SimilarityConfig::LmDirichlet { mu: mu() }
                } else {
                    SimilarityConfig::Bm25
                },
            );
        let q = lucene_rs::search::BooleanQuery::new()
            .should(lucene_rs::Query::term("body", "quick"))
            .should(lucene_rs::Query::term("title", "quick"))
            .build();
        let hits = s.search(&q, 10).unwrap();
        hits.score_docs
            .iter()
            .map(|h| (h.doc, h.score.to_bits()))
            .collect::<Vec<_>>()
    };
    let ab = build(false);
    let ba = build(true);
    assert_eq!(ab.len(), ba.len());
    assert_ne!(
        ab, ba,
        "flipping the per-field assignment must reorder scores"
    );
}

#[test]
fn lm_boost_applies() {
    let (_p, s) = open();
    let s = s.field_similarity("body", SimilarityConfig::LmDirichlet { mu: mu() });
    let one = s
        .search(&lucene_rs::Query::term("body", "quick"), 10)
        .unwrap();
    let boosted = s
        .search(&lucene_rs::Query::term("body", "quick").boost(2.0), 10)
        .unwrap();
    for (a, b) in one.score_docs.iter().zip(&boosted.score_docs) {
        assert_eq!(a.doc, b.doc);
        // the boost multiplies inside the f64 score, then casts: bit-stable here
        let expect = (f64::from(a.score) * 2.0) as f32;
        assert!(
            (b.score - expect).abs() < 1e-6,
            "boosted {} vs doubled {}",
            b.score,
            expect
        );
    }
}

#[test]
fn default_stays_bm25_when_unset() {
    let (_p, s) = open();
    let q = lucene_rs::Query::term("body", "quick");
    let hits = s.search(&q, 10).unwrap();
    // the default must match the explicitly-configured BM25 output
    let (_p2, explicit) = open();
    let explicit = explicit
        .field_similarity("body", SimilarityConfig::Bm25)
        .search(&q, 10)
        .unwrap();
    assert_eq!(
        hits.score_docs
            .iter()
            .map(|h| (h.doc, h.score.to_bits()))
            .collect::<Vec<_>>(),
        explicit
            .score_docs
            .iter()
            .map(|h| (h.doc, h.score.to_bits()))
            .collect::<Vec<_>>()
    );
}

use lucene_rs::Store;
