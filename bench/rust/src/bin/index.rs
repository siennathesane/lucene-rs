//! `index <corpus.txt> <index-dir> [--positions] [--doc-values] [--points[ dense|sparse|dup|wide]] [--vectors dim]`:
//! one document per line in field `body`, whitespace-tokenized, single segment. With
//! `--doc-values` each document also carries a numeric doc value `n` (its index) and a
//! keyword doc value `tag` (`t000`..`t999`); `--vectors dim` adds a knn vector field `vec`,
//! matching `bench/java/Indexer.java`.
//!
//! Lucene-format gates (`FieldsGate.java`) additionally use `--title` (a second indexed,
//! stored text field), `--dv-sparse` (`n`/`tag` on every third document only),
//! `--dv-multi` (multi-valued `nums`/`tags`), `--dv-large` (3000-term keyword `cat`),
//! `--stored-numeric` (stored long,
//! double and bytes); all shapes mirror `bench/rust/src/lib.rs`.

// A measurement tool: casts and unchecked arithmetic on the hot indexing loop are fine here.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::{Document, Field, FieldType, IndexOptions, IndexWriter, IndexWriterConfig, Store};
use lucene_rs_bench::FIELD;
use std::io::BufRead;
use std::time::Instant;

// the flags + doc construction read linearly; splitting them hurts the copy-paste
// symmetry with bench/java/Indexer.java
#[allow(clippy::too_many_lines)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(corpus), Some(dir)) = (args.get(1), args.get(2)) else {
        return Err(
            "usage: index <corpus.txt> <index-dir> [--positions] [--doc-values] [--flush-every N] [--force-merge]".into(),
        );
    };
    let positions = args.iter().any(|a| a == "--positions");
    let offsets = args.iter().any(|a| a == "--offsets");
    let doc_values = args.iter().any(|a| a == "--doc-values");
    let binary_dv = args.iter().any(|a| a == "--binary-dv");
    let points_mode = args
        .iter()
        .position(|a| a.starts_with("--points"))
        .map(|p| {
            args.get(p + 1)
                .filter(|v| !v.starts_with("--"))
                .map_or("dense", String::as_str)
        });
    let stored_body = args.iter().any(|a| a == "--stored-body");
    let docs_only = args.iter().any(|a| a == "--docs-only");
    let omit_norms = args.iter().any(|a| a == "--omit-norms");
    let sort_key = args.iter().any(|a| a == "--sort-key");
    let title = args.iter().any(|a| a == "--title");
    let dv_sparse = args.iter().any(|a| a == "--dv-sparse");
    let dv_multi = args.iter().any(|a| a == "--dv-multi");
    let stored_numeric = args.iter().any(|a| a == "--stored-numeric");
    let dv_large = args.iter().any(|a| a == "--dv-large");
    let delete_term = args
        .iter()
        .position(|a| a == "--delete-term")
        .and_then(|p| args.get(p + 1));
    // commit every N documents: a multi-segment index for the container gates
    let flush_every = args
        .iter()
        .position(|a| a == "--flush-every")
        .and_then(|p| args.get(p + 1))
        .and_then(|v| v.parse::<u64>().ok());
    let force_merge = args.iter().any(|a| a == "--force-merge");
    let vectors_dim: Option<usize> = args
        .iter()
        .position(|a| a == "--vectors")
        .and_then(|p| args.get(p + 1))
        .and_then(|v| v.parse().ok());
    let options = if offsets {
        IndexOptions::DocsAndFreqsAndPositionsAndOffsets
    } else if positions {
        IndexOptions::DocsAndFreqsAndPositions
    } else {
        IndexOptions::DocsAndFreqs
    };
    let options = if docs_only {
        IndexOptions::Docs
    } else {
        options
    };
    let field_type = FieldType::TEXT
        .with_index_options(options)
        .with_omit_norms(omit_norms)
        .stored(stored_body);
    let lucene_mode = args.iter().any(|a| a == "--lucene-format");
    let config = IndexWriterConfig::new(WhitespaceAnalyzer)
        .ram_buffer_size_mb(4096)
        .open_mode(OpenMode::Create);
    let config = if lucene_mode {
        config.write_format(lucene_rs::index::lucene::WriteFormat::Lucene104)
    } else {
        config
    };
    let config = if sort_key {
        config
            .index_sort(vec![lucene_rs::SortField::new(
                "key",
                lucene_rs::SortOrder::Asc,
                lucene_rs::MissingValue::First,
            )])
            .map_err(|e| format!("{e}"))?
    } else {
        config
    };
    let t = Instant::now();
    let w = IndexWriter::open(dir, config)?;
    let mut docs = 0u64;
    for line in std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(corpus)?).lines() {
        let line = line?;
        let mut doc = Document::new().with(Field::new(FIELD, line.clone(), field_type));
        if title {
            doc.add(Field::text(
                "title",
                lucene_rs_bench::title_of(&line),
                Store::Yes,
            ));
        }
        if stored_numeric {
            let (num, price, blob) = lucene_rs_bench::stored_numeric(docs);
            doc.add(Field::stored("num", lucene_rs::FieldValue::I64(num)));
            doc.add(Field::stored("price", lucene_rs::FieldValue::F64(price)));
            doc.add(Field::stored("blob", lucene_rs::FieldValue::Bytes(blob)));
            doc.add(Field::stored(
                "ratio",
                lucene_rs::FieldValue::F64(lucene_rs_bench::stored_ratio(docs)),
            ));
            doc.add(Field::stored(
                "stamp",
                lucene_rs::FieldValue::I64(lucene_rs_bench::stored_stamp(docs)),
            ));
        }
        if dv_large {
            doc.add(Field::sorted_keyword(
                "cat",
                lucene_rs_bench::large_category(docs),
                Store::No,
            ));
        }
        if dv_multi {
            for v in lucene_rs_bench::multi_numeric(docs) {
                doc.add(Field::numeric_i64("nums", v, Store::No));
            }
            for t in lucene_rs_bench::multi_tags(docs) {
                doc.add(Field::sorted_keyword("tags", t, Store::No));
            }
        }
        if sort_key {
            // deterministic key scatter (both reference writers compute the same value);
            // wrapping arithmetic keeps the hash identical on both sides
            let key = docs
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407)
                >> 33;
            doc.add(Field::numeric_i64(
                "key",
                i64::try_from(key % 1_000_003)?,
                Store::No,
            ));
        }
        if doc_values && (!dv_sparse || lucene_rs_bench::has_sparse_dv(docs)) {
            doc.add(Field::numeric_i64("n", i64::try_from(docs)?, Store::No));
            doc.add(Field::sorted_keyword(
                "tag",
                format!("t{:03}", docs % 1000),
                Store::No,
            ));
        }
        if binary_dv {
            doc.add(Field::sorted_binary(
                "bin",
                format!("b{:04}", docs % 10000).into_bytes(),
                Store::No,
            ));
        }
        if let Some(mode) = points_mode
            && let Some(v) = lucene_rs_bench::point_value(mode, docs)
        {
            doc.add(Field::point_i64("n", v));
        }
        if let Some(dim) = vectors_dim {
            doc.add(Field::knn_vector(
                "vec",
                &lucene_rs_bench::doc_vector(docs, dim),
                lucene_rs::VectorSim::Euclidean,
            ));
        }
        w.add_document(&doc)?;
        docs = docs.saturating_add(1);
        if flush_every.is_some_and(|n| docs.is_multiple_of(n)) {
            w.commit()?;
        }
    }
    let added = t.elapsed().as_secs_f64();
    if !lucene_mode || force_merge {
        w.force_merge(1)?;
    }
    if let Some(term) = delete_term {
        // persist a deletions generation (Lucene90 .liv for --lucene-format)
        w.delete_documents(&lucene_rs::Term::new("body", term.as_str()));
        w.commit()?;
    }
    w.close()?;
    println!(
        "{{\"engine\":\"rust\",\"docs\":{docs},\"positions\":{positions},\"index_secs\":{added:.2},\"total_secs\":{:.2}}}",
        t.elapsed().as_secs_f64()
    );
    Ok(())
}
