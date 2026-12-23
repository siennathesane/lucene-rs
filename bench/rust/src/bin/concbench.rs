//! `concbench <corpus> <idx> [threads]`: the concurrency gate — concurrent indexing
//! throughput, NRT refresh visibility, concurrent search QPS. Mirrors
//! `bench/java/ConcBench.java` (4 threads by default, 100k docs).

// A measurement tool: timing math and casts are fine here.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::format_push_string,
    clippy::indexing_slicing,
    clippy::too_many_lines
)]

use lucene_rs::analysis::WhitespaceAnalyzer;
use lucene_rs::index::OpenMode;
use lucene_rs::{
    Document, Field, FieldType, IndexOptions, IndexSearcher, IndexWriter, IndexWriterConfig, Query,
    Store, Term,
};
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (Some(corpus), Some(idx)) = (std::env::args().nth(1), std::env::args().nth(2)) else {
        return Err("usage: concbench <corpus> <idx> [threads]".into());
    };
    let threads: usize = std::env::args()
        .nth(3)
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let ft = FieldType::TEXT.with_index_options(IndexOptions::DocsAndFreqs);

    let mut lines: Vec<String> = Vec::new();
    for line in std::fs::read_to_string(corpus)?.lines() {
        if lines.len() >= 100_000 {
            break;
        }
        lines.push(line.to_string());
    }
    if std::env::var_os("CONCBENCH_SKIP_OPEN").is_none() {
        let _ = std::fs::remove_dir_all(&idx);
    }
    let w = Arc::new(IndexWriter::open(
        &idx,
        IndexWriterConfig::new(WhitespaceAnalyzer)
            .ram_buffer_size_mb(16)
            .open_mode(OpenMode::Create),
    )?);

    // ---- phase 1: concurrent indexing ----
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        let per = lines.len() / threads;
        for t in 0..threads {
            let w = Arc::clone(&w);
            let lines = &lines;
            scope.spawn(move || {
                let lo = t * per;
                let hi = if t == threads - 1 {
                    lines.len()
                } else {
                    lo + per
                };
                for (i, line) in lines[lo..hi].iter().enumerate() {
                    let d = Document::new()
                        .with(Field::new("body", line.clone(), ft))
                        .with(Field::string("id", format!("d{}", lo + i), Store::Yes));
                    w.add_document(&d)?;
                }
                Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
            });
        }
    });
    let index_ms = t0.elapsed().as_millis();
    w.commit()?;

    // ---- phase 2: NRT refresh visibility ----
    let d = Document::new()
        .with(Field::new("body", "nrt marker term unique".to_string(), ft))
        .with(Field::string("id", "d-nrt", Store::Yes));
    let add_t = Instant::now();
    w.add_document(&d)?;
    let add_us = add_t.elapsed().as_micros();
    let r0 = Instant::now();
    w.flush()?;
    // mirror ConcBench.java's maybeRefreshBlocking(): flush of the pending doc + reader
    // open (with segment reuse) are one refresh
    let nrt = w.get_reader()?;
    let refresh_us = r0.elapsed().as_micros();
    let nrt_searcher = IndexSearcher::new(nrt);
    let seen = nrt_searcher
        .count(&Query::Term(Term::new("id", "d-nrt")))?
        .try_into()
        .unwrap_or(0);
    if seen != 1 {
        return Err(format!("NRT visibility lost: {seen}").into());
    }

    // steady-state refresh: two more add+refresh rounds, report the min (the first
    // refresh above pays one-time reader construction; steady state opens only the
    // new segment)
    let mut steady_us = u64::MAX;
    for i in 0..2 {
        let d2 = Document::new()
            .with(Field::new("body", "nrt marker term unique".to_string(), ft))
            .with(Field::string("id", format!("d-nrt-{i}"), Store::Yes));
        w.add_document(&d2)?;
        let r1 = Instant::now();
        w.flush()?;
        let nrt2 = w.get_reader()?;
        let seen2 =
            IndexSearcher::new(nrt2).count(&Query::Term(Term::new("id", format!("d-nrt-{i}"))))?;
        if seen2 != 1 {
            return Err(format!("NRT visibility lost round {i}: {seen2}").into());
        }
        steady_us = steady_us.min(r1.elapsed().as_micros() as u64);
    }

    // ---- phase 3: concurrent search QPS ----
    let reader = lucene_rs::DirectoryReader::open(&idx)?;
    let queries: Vec<Query> = [
        "the",
        "of",
        "wikipedia",
        "and",
        "history",
        "university",
        "league",
        "album",
    ]
    .iter()
    .map(|t| Query::Term(Term::new("body", *t)))
    .collect();
    let searcher = Arc::new(IndexSearcher::with_concurrency(reader, threads));
    let sink = Arc::new(std::sync::atomic::AtomicU64::new(0));
    for _ in 0..3 {
        for q in &queries {
            sink.fetch_add(
                u64::try_from(searcher.search(q, 10)?.score_docs.len()).unwrap_or(0),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }
    let iters = 60;
    let q0 = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let searcher = Arc::clone(&searcher);
            let sink = Arc::clone(&sink);
            let queries = &queries;
            scope.spawn(move || {
                for _ in 0..iters / threads {
                    for q in queries {
                        let hits = searcher.search(q, 10)?.score_docs.len();
                        sink.fetch_add(
                            u64::try_from(hits).unwrap_or(0),
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                }
                Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
            });
        }
    });
    let search_s = q0.elapsed().as_secs_f64();
    let segments = searcher.reader().segments().len();

    println!(
        concat!(
            "{{\"engine\":\"rust\",\"docs\":{DOCS},\"threads\":{THREADS},\"index_ms\":{MS},",
            "\"add_us\":{ADD},\"refresh_us\":{REF},\"steady_refresh_us\":{STEADY},",
            "\"nrt_seen\":{SEEN},\"segments\":{SEGS},\"search_qps\":{QPS:.0},\"sink\":{SINK}}}"
        ),
        DOCS = lines.len(),
        THREADS = threads,
        MS = index_ms,
        ADD = add_us,
        REF = refresh_us,
        STEADY = steady_us,
        SEEN = seen,
        SEGS = segments,
        QPS = f64::from(u32::try_from(iters).unwrap_or(1)) * queries.len() as f64 / search_s,
        SINK = sink.load(std::sync::atomic::Ordering::Relaxed),
    );
    Ok(())
}
