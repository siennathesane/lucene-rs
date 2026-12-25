//! `lucgate <index-dir> <corpus.txt> [expected-num-docs] [--sorted]` — the Rust
//! reader gate for #42 (pass the expected count when the index carries deletions,
//! and `--sorted` for indexes written with `--sort-key`): opens an
//! index WRITTEN BY APACHE LUCENE (`java Indexer <corpus> <dir> --stored-body`) with
//! the Lucene-format reader tiers and verifies every document's stored fields against
//! the corpus. Also runs on lucene-rs's own Lucene-format output (`index
//! --lucene-format --stored-body`): one reader, either writer.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::indexing_slicing
)]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: lucgate <index-dir> <corpus.txt> [expected-num-docs]")?;
    let corpus = args
        .next()
        .ok_or("usage: lucgate <index-dir> <corpus.txt> [expected-num-docs]")?;
    let mut expected = args.next().and_then(|v| v.parse::<u32>().ok());
    let sorted = args.next().is_some();
    let mut lines: Vec<String> = std::fs::read_to_string(&corpus)?
        .lines()
        .map(String::from)
        .collect();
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
        lines = order.into_iter().map(|i| lines[i].clone()).collect();
    }
    let _ = &mut expected;

    let reader = lucene_rs::DirectoryReader::open(&dir)?;
    println!(
        "segments={} maxDoc={} numDocs={}",
        reader.segments().len(),
        reader.max_doc(),
        reader.num_docs()
    );
    let want = expected.unwrap_or(lines.len() as u32);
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
    reader.check_integrity()?;
    println!("lucgate OK ({want}) stored bodies verified");
    Ok(())
}
