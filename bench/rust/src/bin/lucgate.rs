//! `lucgate <index-dir> <corpus.txt> [expected-num-docs] [--sorted] [--dv]` — the Rust
//! reader gate for #42/#44 (pass the expected count when the index carries deletions,
//! and `--sorted` for indexes written with `--sort-key`): opens an index WRITTEN BY
//! APACHE LUCENE (`java Indexer <corpus> <dir> --stored-body`) with the Lucene-format
//! reader tiers and verifies every document's stored fields against the corpus. `--dv`
//! also verifies doc values and norms against the corpus-derived expectations that
//! `LuceneGate` checks on the Java side (numeric `n` = corpus index, sorted `tag` =
//! `t%03d(n % 1000)`, norm = `SmallFloat.intToByte4(token count)`). Also runs on
//! lucene-rs's own Lucene-format output (`index --lucene-format --stored-body`): one
//! reader, either writer.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::indexing_slicing
)]

use lucene_rs::{DirectoryReader, IndexSearcher, SortValue};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: lucgate <index-dir> <corpus.txt> [expected-num-docs] [--sorted] [--dv]")?;
    let corpus = args
        .next()
        .ok_or("usage: lucgate <index-dir> <corpus.txt>")?;
    let mut expected = None;
    let mut sorted = false;
    let mut dv = false;
    for a in args {
        match a.as_str() {
            "--sorted" => sorted = true,
            "--dv" => dv = true,
            v => expected = Some(v.parse::<u32>()?),
        }
    }
    let mut lines: Vec<String> = std::fs::read_to_string(&corpus)?
        .lines()
        .map(String::from)
        .collect();
    // orig[i] = the corpus index document i was written from (the sort permutes
    // documents; their doc values carry the pre-sort corpus index)
    let mut orig: Vec<usize> = (0..lines.len()).collect();
    if sorted {
        // the index sort reorders documents by (sort key, corpus index) — mirror
        // the bench `index --sort-key` key derivation
        let mut order: Vec<usize> = (0..lines.len()).collect();
        let key = |i: usize| -> u64 {
            let mixed = (i as u64)
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407)
                >> 33;
            mixed % 1_000_003
        };
        order.sort_by_key(|&i| (key(i), i));
        lines = order.iter().map(|&i| lines[i].clone()).collect();
        orig = order;
    }

    let reader = DirectoryReader::open(&dir)?;
    let searcher = IndexSearcher::new(reader);
    let reader = searcher.reader();
    println!(
        "segments={} maxDoc={} numDocs={}",
        reader.segments().len(),
        reader.max_doc(),
        reader.num_docs()
    );
    let want = expected.unwrap_or_else(|| u32::try_from(lines.len()).expect("corpus too large"));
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
        for i in 0..want {
            let iu = usize::try_from(i).expect("corpus too large");
            let src = orig[iu];
            // the numeric and sorted doc values ride with the document: their
            // value is the corpus index the document was written from
            let n = match searcher.doc_values(i, "n").first() {
                Some(SortValue::I64(v)) => *v,
                Some(other) => return Err(format!("doc {i}: dv n is {other:?}, want i64").into()),
                None => return Err(format!("doc {i}: missing dv n").into()),
            };
            if n != i64::try_from(src).expect("corpus too large") {
                return Err(format!("doc {i}: dv n {n} != corpus index").into());
            }
            let tag = match searcher.doc_values(i, "tag").first() {
                Some(SortValue::Keyword(v)) => v.clone(),
                Some(other) => {
                    return Err(format!("doc {i}: dv tag is {other:?}, want keyword").into());
                }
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
                    return Err(
                        format!("doc {i}: norm {got} != {want_norm} ({tokens} tokens)").into(),
                    );
                }
                None => return Err("body has no norms".into()),
            }
        }
        println!("dv + norms verified ({want})");
    }
    reader.check_integrity()?;
    println!("lucgate OK ({want})");
    Ok(())
}
