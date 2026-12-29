//! `reorderbench <idx> bench`: the BPIndexReorderer gate against
//! `bench/java/Bench.java`'s reorderbench mode — `BpReorderer` over the index's
//! first segment (single-threaded, Lucene's defaults), timed per run, with a
//! permutation sanity check on the mapping.

// A measurement tool, not library code: timing math and conversions are fine here.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_precision_loss
)]

use lucene_rs::{BpReorderer, DirectoryReader};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(idx), Some(mode)) = (args.get(1), args.get(2)) else {
        return Err("usage: reorderbench <idx> bench".into());
    };
    let reader = DirectoryReader::open(idx)?;
    let warmup: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(2);
    let timed: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(5);
    let bp = lucene_rs::BpReorderer::new();
    let fields = Some(vec!["body".to_string()]);
    // permutation sanity on the mapping
    let map = bp.reorder(&reader, fields.as_deref())?;
    let mut seen = vec![false; map.len()];
    for old in &map {
        let old = usize::try_from(*old)?;
        if old >= map.len() || seen[old] {
            return Err("doc map is not a permutation".into());
        }
        seen[old] = true;
    }
    if seen.iter().any(|b| !*b) {
        return Err("doc map is not a permutation".into());
    }
    let docs = map.len();
    let mut sink = 0u64;
    for _ in 0..warmup {
        sink += u64::try_from(bp.reorder(&reader, fields.as_deref())?.len())?;
    }
    let mut total = 0.0f64;
    for _ in 0..timed {
        let t = Instant::now();
        let n = bp.reorder(&reader, fields.as_deref())?.len();
        total = t.elapsed().as_secs_f64().mul_add(1e3, total);
        sink += u64::try_from(n)?;
    }
    println!(
        "{{\"engine\":\"rust\",\"reorder_ms\":{:.2},\"docs\":{docs},\"sink\":{sink}}}",
        total / f64::from(u32::try_from(timed)?)
    );
    Ok(())
}
