//! `lucgate <index-dir> <corpus.txt> [expected-num-docs] [--sorted] [--dv] [--points] [--vectors=DIM]` —
//! the Rust reader gate for #42/#44/#45 (pass the expected count when the index carries
//! deletions, and `--sorted` for indexes written with `--sort-key`): opens an index
//! WRITTEN BY APACHE LUCENE (`java Indexer <corpus> <dir> --stored-body`) with the
//! Lucene-format reader tiers and verifies every document's stored fields against the
//! corpus. `--dv` also verifies doc values and norms against the corpus-derived
//! expectations that `LuceneGate` checks on the Java side (numeric `n` = corpus index,
//! sorted `tag` = `t%03d(n % 1000)`, norm = `SmallFloat.intToByte4(token count)`);
//! `--points` checks point ranges over `n`; `--vectors=DIM` runs knn over the bench's
//! deterministic vectors. Also runs on lucene-rs's own Lucene-format output: one
//! reader, either writer.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::indexing_slicing
)]

use lucene_rs::{DirectoryReader, IndexSearcher, Query, Sort, SortField, SortOrder, SortValue};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: lucgate <index-dir> <corpus.txt> [flags]")?;
    let corpus = args
        .next()
        .ok_or("usage: lucgate <index-dir> <corpus.txt>")?;
    let mut expected = None;
    let mut sorted = false;
    let mut dv = false;
    let mut points = false;
    let mut vectors_dim = None;
    let mut battery = None;
    for a in args {
        match a.as_str() {
            "--sorted" => sorted = true,
            "--dv" => dv = true,
            "--points" => points = true,
            v if v.starts_with("--vectors") => {
                vectors_dim = v.split('=').nth(1).and_then(|d| d.parse::<usize>().ok());
            }
            v if v.starts_with("--battery=") => {
                battery = Some(v.trim_start_matches("--battery=").to_string());
            }
            v => expected = Some(v.parse::<u32>()?),
        }
    }
    let mut lines: Vec<String> = std::fs::read_to_string(&corpus)?
        .lines()
        .map(String::from)
        .collect();
    // the sort reorders documents by (sort key, corpus index) — mirror the bench
    // `index --sort-key` key derivation; orig[i] = the corpus index document i
    // was written from (doc values carry the pre-sort corpus index)
    let mut order: Vec<usize> = (0..lines.len()).collect();
    let key = |i: usize| -> u64 {
        let mixed = (i as u64)
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407)
            >> 33;
        mixed % 1_000_003
    };
    if sorted {
        order.sort_by_key(|&i| (key(i), i));
        lines = order.iter().map(|&i| lines[i].clone()).collect();
    }
    let orig = order;

    let reader = DirectoryReader::open(&dir)?;
    let searcher = IndexSearcher::new(reader);
    let reader = searcher.reader();
    println!(
        "segments={} maxDoc={} numDocs={}",
        reader.segments().len(),
        reader.max_doc(),
        reader.num_docs()
    );
    let corpus_len = u32::try_from(lines.len()).map_err(|_| "corpus too large")?;
    let want = expected.unwrap_or(corpus_len);
    if reader.num_docs() != want {
        return Err(format!("num_docs {} != expected {want}", reader.num_docs()).into());
    }
    // every stored body must equal its corpus line, document order = corpus order
    for i in 0..want {
        let d = reader.document(i).map_err(|e| format!("doc {i}: {e:?}"))?;
        let body = d.get_str("body").ok_or("doc has no stored body")?;
        if body != lines[i as usize] {
            return Err(format!("doc {i}: stored body mismatch").into());
        }
    }
    println!("stored bodies verified ({want})");
    if dv {
        verify_doc_values(&searcher, &lines, &orig, want)?;
        println!("dv + norms verified ({want})");
    }
    if points {
        verify_points(&searcher, want)?;
        println!("points verified ({want})");
    }
    if let Some(dim) = vectors_dim {
        verify_vectors(&searcher, want, dim)?;
        println!("vectors verified (dim {dim})");
    }
    if let Some(battery_path) = battery {
        run_battery(&searcher, &battery_path)?;
        println!("battery matched");
    }
    reader.check_integrity()?;
    println!("lucgate OK ({want})");
    Ok(())
}

/// Doc values and norms ride with the document: their values derive from the
/// corpus index the document was written from.
fn verify_doc_values(
    searcher: &IndexSearcher,
    lines: &[String],
    orig: &[usize],
    want: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    for i in 0..want {
        let iu = usize::try_from(i).map_err(|_| "corpus too large")?;
        let src = orig.get(iu).copied().ok_or("corpus index out of range")?;
        let n = match searcher.doc_values(i, "n").first() {
            Some(SortValue::I64(v)) => *v,
            Some(other) => return Err(format!("doc {i}: dv n is {other:?}, want i64").into()),
            None => return Err(format!("doc {i}: missing dv n").into()),
        };
        if n != i64::try_from(src).map_err(|_| "corpus too large")? {
            return Err(format!("doc {i}: dv n {n} != corpus index").into());
        }
        let tag = match searcher.doc_values(i, "tag").first() {
            Some(SortValue::Keyword(v)) => v.clone(),
            Some(other) => return Err(format!("doc {i}: dv tag is {other:?}, want keyword").into()),
            None => return Err(format!("doc {i}: missing dv tag").into()),
        };
        if tag != format!("t{:03}", src % 1000) {
            return Err(format!("doc {i}: dv tag {tag} unexpected").into());
        }
        // norms: the quantized whitespace token count of the corpus line
        let tokens = if lines[iu].trim().is_empty() {
            0
        } else {
            lines[iu].split_whitespace().count()
        };
        let want_norm = u32::try_from(tokens).map(lucene_rs::sim::int_to_byte4)?;
        match searcher.norm(i, "body") {
            Some(got) if got == want_norm => {}
            Some(got) => {
                return Err(format!("doc {i}: norm {got} != {want_norm} ({tokens} tokens)").into());
            }
            None => return Err("body has no norms".into()),
        }
    }
    Ok(())
}

/// Point ranges over `n`: the values are exactly the corpus indices.
fn verify_points(searcher: &IndexSearcher, want: u32) -> Result<(), Box<dyn std::error::Error>> {
    let range = |lo: i64, hi: i64| -> Result<u64, lucene_rs::Error> {
        searcher.count(&Query::I64Range {
            field: "n".into(),
            lower: std::ops::Bound::Included(lo),
            upper: std::ops::Bound::Excluded(hi),
        })
    };
    let total = range(0, i64::from(want))?;
    if total != u64::from(want) {
        return Err(format!("points [0,{want}) hit {total}").into());
    }
    let half = range(0, i64::from(want) / 2)?;
    if half != u64::from(want) / 2 {
        return Err(format!("points [0,{}) hit {half}", want / 2).into());
    }
    Ok(())
}

/// knn over the bench's deterministic vectors: the exact vector is in the index,
/// so the top hit must be its own document.
fn verify_vectors(
    searcher: &IndexSearcher,
    want: u32,
    dim: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    // the exact vector is in the index, so each query's top hit must be its own
    // document: the corpus index rides the numeric doc values (`id` in
    // Lucene-written indexes, `n` in this crate's)
    let corpus_index = |d: u32| -> Option<i64> {
        for f in ["id", "n"] {
            if let Some(SortValue::I64(v)) = searcher.doc_values(d, f).first() {
                return Some(*v);
            }
        }
        None
    };
    // the Java bench derives vector j of doc d from FNV-1a of "v:d:j"
    let doc_vector = |doc: u64| -> Vec<f32> {
        (0..dim)
            .map(|j| {
                let mut hash: u32 = 2_166_136_261;
                for b in format!("v:{doc}:{j}").bytes() {
                    hash ^= u32::from(b);
                    hash = hash.wrapping_mul(16_777_619);
                }
                ((hash & 0xF_FFFF) as f32) / 1_048_576.0 - 0.5
            })
            .collect()
    };
    for doc in [0u64, u64::from(want) / 2, u64::from(want) - 1] {
        let hits = searcher
            .search(
                &Query::Knn {
                    field: "vec".into(),
                    vector: doc_vector(doc),
                    k: 5,
                },
                5,
            )
            .map_err(|e| format!("knn query: {e:?}"))?;
        let top = hits.score_docs.first().ok_or("knn returned no hits")?;
        match corpus_index(top.doc) {
            Some(v) if v == i64::try_from(doc).unwrap_or(-1) => {}
            other => {
                return Err(format!(
                    "knn of vector {doc}: top hit is doc {} (index {other:?})",
                    top.doc
                )
                .into());
            }
        }
    }
    Ok(())
}

/// The cross-engine query battery: compares this engine's answers against the
/// file Apache Lucene wrote for the same queries on the same bytes (see
/// `LuceneGate`'s battery writer): per-term count + first-40 doc ids in score
/// order, `MatchAll40`, the dv-sorted top 10, and a range count.
fn run_battery(
    searcher: &IndexSearcher,
    battery_path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let want = std::fs::read_to_string(battery_path)?;
    let num_docs = searcher.reader().num_docs() as usize;
    let mut got = String::new();
    for line in want.lines() {
        if let Some(term) = line.strip_prefix("T:") {
            let term = term.split('\t').next().unwrap_or(term);
            let hits = searcher
                .search(&Query::term("body", term), num_docs)
                .map_err(|e| format!("battery term {term}: {e:?}"))?;
            let mut sb = format!("T:{term}\t{}\t", hits.total_hits.value);
            for (i, h) in hits.score_docs.iter().take(40).enumerate() {
                sb.push_str(&h.doc.to_string());
                if i + 1 < hits.score_docs.len().min(40) {
                    sb.push(',');
                }
            }
            got.push_str(&sb);
            got.push('\n');
        } else if let Some(rest) = line.strip_prefix("MATCHALL40\t") {
            let _ = rest;
            let hits = searcher
                .search(&Query::MatchAll, 40)
                .map_err(|e| format!("battery matchall: {e:?}"))?;
            let mut sb = format!("MATCHALL40\t{}\t", hits.score_docs.len());
            for (i, h) in hits.score_docs.iter().enumerate() {
                sb.push_str(&h.doc.to_string());
                if i + 1 < hits.score_docs.len() {
                    sb.push(',');
                }
            }
            got.push_str(&sb);
            got.push('\n');
        } else if line.starts_with("SORTN\t") {
            let sort = Sort::Fields(vec![SortField::new(
                "n",
                SortOrder::Desc,
                lucene_rs::MissingValue::Last,
            )]);
            let hits = searcher
                .search_after(&Query::MatchAll, &sort, 10, None)
                .map_err(|e| format!("battery sortn: {e:?}"))?;
            let mut sb = format!("SORTN\t{}\t", hits.len());
            for (i, h) in hits.iter().enumerate() {
                sb.push_str(&h.doc.to_string());
                if i + 1 < hits.len() {
                    sb.push(',');
                }
            }
            got.push_str(&sb);
            got.push('\n');
        } else if line.starts_with("RANGE100_199\t") {
            let count = searcher.count(&Query::I64Range {
                field: "n".into(),
                lower: std::ops::Bound::Included(100),
                upper: std::ops::Bound::Included(199),
            })?;
            got.push_str("RANGE100_199\t");
            got.push_str(&count.to_string());
            got.push('\n');
        }
    }
    if got != want {
        // first differing line for the report
        for (wn, gn) in want.lines().zip(got.lines()) {
            if wn != gn {
                return Err(format!("battery mismatch:\n want: {wn}\n  got: {gn}").into());
            }
        }
        return Err("battery mismatch (line count)".into());
    }
    Ok(())
}
