//! `payloadgate <index-dir> <corpus.txt> <out.txt> [write]` — the lucene-rs twin of
//! `bench/java/PayloadGate.java` (#25): index the "token|payload" delimited corpus when
//! `write` is passed and the directory is missing, then dump every term's per-doc
//! per-position payload bytes for byte comparison with Lucene's dump — each engine
//! reading BOTH indexes.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::indexing_slicing,
    clippy::panic_in_result_fn,
    clippy::too_many_lines
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::codec::postings_reader::NO_MORE_DOCS;
use lucene_rs::index::OpenMode;
use lucene_rs::{DirectoryReader, Document, Field, FieldType, IndexWriter, IndexWriterConfig};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let idx_arg = args
        .next()
        .ok_or("usage: payloadgate <idx> <corpus> <out> [write]")?;
    let idx = Path::new(&idx_arg);
    let corpus_path = args
        .next()
        .ok_or("usage: payloadgate <idx> <corpus> <out> [write]")?;
    let out_path = args
        .next()
        .ok_or("usage: payloadgate <idx> <corpus> <out> [write]")?;
    let write = args.next().as_deref() == Some("write");
    let corpus: Vec<String> = std::fs::read_to_string(&corpus_path)?
        .lines()
        .map(str::to_string)
        .collect();

    if write && !idx.exists() {
        let w = IndexWriter::open(
            idx,
            IndexWriterConfig::new(WhitespaceAnalyzer).open_mode(OpenMode::Create),
        )?;
        for line in &corpus {
            if line.is_empty() {
                continue;
            }
            // split "word|payload" tokens; payload-less tokens carry none
            let toks: Vec<(&str, &[u8])> = line
                .split(' ')
                .map(|t| match t.split_once('|') {
                    Some((word, payload)) => (word, payload.as_bytes()),
                    None => (t, &b""[..]),
                })
                .collect();
            let value = toks.iter().map(|(t, _)| *t).collect::<Vec<_>>().join(" ");
            let payloads: Vec<Vec<u8>> = toks
                .iter()
                .map(|(_, p)| if p.is_empty() { Vec::new() } else { p.to_vec() })
                .collect();
            let f = Field::new("body", value, FieldType::TEXT.with_payloads(true))
                .with_token_payloads(payloads);
            w.add_document(&Document::new().with(f))?;
        }
        w.commit()?;
        w.close()?;
    }

    let reader = DirectoryReader::open(idx)?;
    let mut rows: BTreeMap<String, String> = BTreeMap::new();
    let mut base = 0u32;
    for seg in reader.segments() {
        let Some(info) = seg.field_infos().get("body") else {
            continue;
        };
        let offsets = info.index_options.has_offsets();
        for (term, meta) in seg.terms_iter(info.number).into_iter().flat_map(|mut it| {
            let mut out = Vec::new();
            while let Some((t, m)) = it.next() {
                out.push((t.to_vec(), m));
            }
            out
        }) {
            let mut pe = seg.postings(info, &meta, true, offsets);
            let entry = rows.entry(String::from_utf8_lossy(&term).to_string());
            let sb = entry.or_default();
            if sb.is_empty() {
                sb.push('\0');
            }
            loop {
                let d = pe.next_doc();
                if d == NO_MORE_DOCS {
                    break;
                }
                let doc = base + u32::try_from(d).unwrap_or(0);
                for _ in 0..pe.freq() {
                    let pos = pe.next_position();
                    let payload = pe.payload();
                    if sb.len() > 1 {
                        sb.push(',');
                    }
                    sb.push_str(&doc.to_string());
                    sb.push(':');
                    sb.push_str(&pos.to_string());
                    sb.push(':');
                    for b in payload {
                        let _ = write!(sb, "{b:02x}");
                    }
                }
            }
        }
        base += seg.max_doc();
    }
    let mut out = String::new();
    for (term, mut sb) in rows {
        if sb.starts_with('\0') {
            sb.remove(0);
        }
        out.push_str(&term);
        out.push('\t');
        out.push_str(&sb);
        out.push('\n');
    }
    std::fs::write(out_path, out)?;
    println!("payloadgate OK");
    Ok(())
}
