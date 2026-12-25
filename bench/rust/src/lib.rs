//! Shared helpers for the benchmark binaries: the query file format and query construction.

// A measurement tool, not library code: numeric conversions on timings and counts are fine here.
#![allow(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use lucene_rs::{BooleanQuery, PhraseQuery, Query};

pub const FIELD: &str = "body";

/// The point value of document `i` under an `index --points-mode` (mirrored by
/// `PointsGate.java`): `dense` (the doc id), `sparse` (every third doc), `dup`
/// (100 distinct values), `wide` (hash-scattered over the whole i64 range).
#[must_use]
pub fn point_value(mode: &str, i: u64) -> Option<i64> {
    match mode {
        "sparse" => (i % 3 == 0).then_some(i64::try_from(i).unwrap_or(i64::MAX)),
        "dup" => Some(i64::try_from(i % 100).unwrap_or(0)),
        "wide" => Some(splitmix64(i)),
        _ => Some(i64::try_from(i).unwrap_or(i64::MAX)),
    }
}

fn splitmix64(x: u64) -> i64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    i64::from_le_bytes((z ^ (z >> 31)).to_le_bytes())
}

/// One line of a query file: `KIND<TAB>space separated terms`, KIND in TERM, AND, OR, PHRASE.
pub struct BenchQuery {
    pub kind: String,
    pub line: String,
    pub query: Query,
}

/// Parses a query file.
///
/// # Errors
/// I/O errors, or `InvalidData` for a malformed line.
pub fn load_queries(path: &str) -> std::io::Result<Vec<BenchQuery>> {
    let bad = |l: &str| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("bad query line: {l}"),
        )
    };
    std::fs::read_to_string(path)?
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            let (kind, text) = l.split_once('\t').ok_or_else(|| bad(l))?;
            let terms = text.split(' ');
            let query = match kind {
                "TERM" => Query::term(FIELD, text),
                "AND" => terms
                    .fold(BooleanQuery::new(), |b, t| b.must(Query::term(FIELD, t)))
                    .build(),
                "OR" => terms
                    .fold(BooleanQuery::new(), |b, t| b.should(Query::term(FIELD, t)))
                    .build(),
                "PHRASE" => terms
                    .fold(PhraseQuery::new(FIELD), PhraseQuery::term)
                    .build(),
                _ => return Err(bad(l)),
            };
            Ok(BenchQuery {
                kind: kind.to_string(),
                line: l.to_string(),
                query,
            })
        })
        .collect()
}

/// Mean and percentiles of per-query latencies, as a JSON object.
#[must_use]
pub fn summary(times_us: &mut [f64]) -> String {
    times_us.sort_by(f64::total_cmp);
    let n = times_us.len();
    let pct = |p: f64| {
        times_us
            .get(((n.saturating_sub(1)) as f64 * p).round() as usize)
            .copied()
            .unwrap_or(0.0)
    };
    let mean = if n == 0 {
        0.0
    } else {
        times_us.iter().sum::<f64>() / n as f64
    };
    format!(
        "{{\"n\":{n},\"mean_us\":{mean:.2},\"p50_us\":{:.2},\"p90_us\":{:.2},\"p99_us\":{:.2}}}",
        pct(0.5),
        pct(0.9),
        pct(0.99)
    )
}

/// The knn gate's deterministic per-document vector: `dim` floats derived from
/// `fnv1a32("v:{doc}:{j}")`, each in [-0.5, 0.5). Mirrored exactly by
/// `bench/java/Indexer.java` and `bench/java/Bench.java`.
#[must_use]
pub fn doc_vector(doc: u64, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|j| {
            let mut hash: u32 = 2_166_136_261;
            for b in format!("v:{doc}:{j}").bytes() {
                hash ^= u32::from(b);
                hash = hash.wrapping_mul(16_777_619);
            }
            (hash & 0xFFFFF) as f32 / 1_048_576.0 - 0.5
        })
        .collect()
}
