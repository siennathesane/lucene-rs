//! `offdiff <docs-file> <queries-file>`: the differential oracle for the offsets tier.
//! Rebuilds the same index, reads each query term's per-document offset spans through the
//! postings reader, and compares against the Java `OffDiff` output. ASCII corpus, so
//! byte offsets equal Lucene's char offsets.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::unwrap_used,
    clippy::format_push_string,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::{
    Document, Field, FieldType, IndexWriter, IndexWriterConfig,
    codec::postings_reader::NO_MORE_DOCS,
};
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (Some(docs_path), Some(queries_path)) = (std::env::args().nth(1), std::env::args().nth(2))
    else {
        return Err("usage: offdiff <docs> <queries>".into());
    };
    let dir = std::env::temp_dir().join(format!("offdiff-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let ft = FieldType::TEXT
        .with_index_options(lucene_rs::IndexOptions::DocsAndFreqsAndPositionsAndOffsets);
    let mut w = IndexWriter::open(
        &dir,
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .ram_buffer_size_mb(16)
            .open_mode(OpenMode::Create),
    )?;
    for line in std::fs::read_to_string(&docs_path)?.lines() {
        w.add_document(&Document::new().with(Field::new("body", line, ft)))?;
    }
    w.force_merge(1)?;
    w.close()?;
    let s = lucene_rs::IndexSearcher::new(lucene_rs::DirectoryReader::open(&dir)?);

    let mut mismatches = 0u32;
    let mut checked = 0u32;
    for line in std::fs::read_to_string(&queries_path)?.lines() {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() < 3 || !parts[0].starts_with("T:") {
            continue;
        }
        #[allow(clippy::string_slice)] // the "T:" prefix is ASCII
        let term = &parts[0][2..];
        let want_count: u32 = parts[1].parse()?;
        let want = parts[2].to_string();
        // read our postings with offsets for this term
        let seg = s.reader().segments().first().unwrap().clone();
        let mut sb = String::new();
        let mut count = 0u32;
        if let Some((field, meta)) = seg.term_meta("body", term.as_bytes()) {
            let mut pe = seg.postings(&field, &meta, true, true);
            loop {
                let d = pe.next_doc();
                if d == NO_MORE_DOCS {
                    break;
                }
                let freq = pe.freq();
                sb.push_str(&format!("{d}:"));
                for _ in 0..freq {
                    pe.next_position();
                    sb.push_str(&format!("{}-{},", pe.start_offset(), pe.end_offset()));
                }
                sb.push(' ');
                count += 1;
            }
        }
        checked += 1;
        if count != want_count || sb != want {
            mismatches += 1;
            if mismatches <= 10 {
                eprintln!(
                    "MISMATCH term {term}: got {count} spans {sb:?} want {want_count} {want:?}"
                );
            }
        }
    }
    let _ = std::io::stdout().flush();
    println!("{checked} terms, {mismatches} mismatches");
    if mismatches > 0 {
        std::process::exit(1);
    }
    Ok(())
}
