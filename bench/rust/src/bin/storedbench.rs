//! `storedbench <idx> <warmup> <timed>`: random whole-document stored-field fetches (the
//! compression gate's latency half; the size half is the `.doc`/`.fdt` file sizes). Mirrors
//! `bench/java/StoreBench.java`.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::suboptimal_flops
)]

use lucene_rs::DirectoryReader;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let idx = std::env::args()
        .nth(1)
        .ok_or("usage: storedbench <idx> <warmup> <timed>")?;
    let warmup: usize = std::env::args()
        .nth(2)
        .and_then(|v| v.parse().ok())
        .unwrap_or(200);
    let timed: usize = std::env::args()
        .nth(3)
        .and_then(|v| v.parse().ok())
        .unwrap_or(2000);
    let reader = DirectoryReader::open(idx)?;
    let n = reader.num_docs();
    // deterministic pseudo-random doc order (splitmix-ish)
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_doc = move || {
        state = state.wrapping_add(0xA076_1D64_78BD_642F);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 31;
        (z % u64::from(n)) as u32
    };
    let mut sink = 0usize;
    for _ in 0..warmup {
        sink += reader.document(next_doc())?.len();
    }
    let mut total = 0.0f64;
    for _ in 0..timed {
        let t = Instant::now();
        sink += reader.document(next_doc())?.len();
        total += t.elapsed().as_secs_f64() * 1e6;
    }
    println!(
        "{{\"engine\":\"rust\",\"docs\":{n},\"us_per_fetch\":{:.2},\"sink\":{sink}}}",
        total / timed as f64
    );
    Ok(())
}
