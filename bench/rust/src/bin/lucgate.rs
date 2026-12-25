//! `lucgate <index-dir> <corpus.txt>` — the Rust reader gate for #42: opens an index
//! WRITTEN BY APACHE LUCENE (`java Indexer <corpus> <dir> --stored-body`) with the
//! Lucene-format reader tiers and verifies every document's stored fields against the
//! corpus. Also runs on lucene-rs's own Lucene-format output (`index --lucene-format
//! --stored-body`): one reader, either writer.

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
        .ok_or("usage: lucgate <index-dir> <corpus.txt>")?;
    let corpus = args
        .next()
        .ok_or("usage: lucgate <index-dir> <corpus.txt>")?;
    let lines: Vec<String> = std::fs::read_to_string(&corpus)?
        .lines()
        .map(String::from)
        .collect();

    let reader = lucene_rs::DirectoryReader::open(&dir)?;
    println!(
        "segments={} maxDoc={} numDocs={}",
        reader.segments().len(),
        reader.max_doc(),
        reader.num_docs()
    );
    if reader.num_docs() != lines.len() as u32 {
        return Err(format!("num_docs {} != corpus {}", reader.num_docs(), lines.len()).into());
    }
    // every stored body must equal its corpus line, document order = corpus order
    for i in 0..lines.len() as u32 {
        let d = reader.document(i).map_err(|e| format!("doc {i}: {e:?}"))?;
        let body = d.get_str("body").ok_or("doc has no stored body")?;
        if body != lines[i as usize] {
            return Err(format!("doc {i}: stored body mismatch").into());
        }
    }
    reader.check_integrity()?;
    println!("lucgate OK ({}) stored bodies verified", lines.len());
    Ok(())
}
