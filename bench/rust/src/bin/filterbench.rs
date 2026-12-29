//! `filterbench <corpus.txt> bench <warmup> <timed>`: the analysis-throughput
//! gate against `bench/java/Bench.java`'s filterbench mode: `HtmlStripCharFilter`
//! plus `StandardAnalyzer` (UAX#29, lowercased) plus `EnglishPossessiveFilter`
//! over the first 1000 lines of the corpus.

// A measurement tool, not library code: timing math and conversions are fine here.
#![allow(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::arithmetic_side_effects
)]

use lucene_rs::analysis::filters::{
    EnglishPossessiveFilter, FilteredAnalyzer, HtmlStripCharFilter,
};
use lucene_rs::analysis::{StandardAnalyzer, tokenize};
use std::io::BufRead;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(corpus_path), Some(mode)) = (args.get(1), args.get(2)) else {
        return Err("usage: filterbench <corpus.txt> bench <warmup> <timed>".into());
    };
    let file = std::fs::File::open(corpus_path)?;
    let mut text = String::new();
    {
        let mut r = std::io::BufReader::new(file);
        let mut line = String::new();
        let mut n = 0usize;
        while n < 1000 && r.read_line(&mut line)? > 0 {
            // java `readLine` strips \r\n and the harness re-appends \n
            let trimmed = line.trim_end_matches(['\r', '\n']);
            text.push_str(trimmed);
            text.push('\n');
            line.clear();
            n += 1;
        }
    }
    // the java gate reports UTF-16 code units; count the same thing
    let chars: usize = text
        .chars()
        .map(|c| usize::from(u32::from(c) > 0xFFFF) + 1)
        .sum();
    let analyzer = FilteredAnalyzer::new(Box::new(StandardAnalyzer::new()))
        .char_filter(Box::new(HtmlStripCharFilter))
        .token_filter(Box::new(EnglishPossessiveFilter));
    if mode == "filterdump" {
        let tokens = tokenize(&analyzer, "body", &text);
        println!(
            "tokens\t{}\tterms\t{}",
            tokens.len(),
            tokens.iter().map(|(t, _)| t.len()).sum::<usize>()
        );
        return Ok(());
    }
    let warmup: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(3);
    let timed: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(10);
    let mut sink = 0u64;
    for _ in 0..warmup {
        sink += tokenize(&analyzer, "body", &text).len() as u64;
    }
    let mut total = 0.0f64;
    for _ in 0..timed {
        let t = Instant::now();
        let n = tokenize(&analyzer, "body", &text).len();
        total = t.elapsed().as_secs_f64().mul_add(1e6, total);
        sink += n as u64;
    }
    let ms = total / (timed as f64 * 1e3);
    println!(
        "{{\"engine\":\"rust\",\"filter_ms\":{ms:.2},\"chars\":{chars},\"mchars_per_s\":{:.2},\"sink\":{sink}}}",
        chars as f64 / ms / 1000.0
    );
    Ok(())
}
