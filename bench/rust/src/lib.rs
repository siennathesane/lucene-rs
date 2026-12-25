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

/// The point value of document `i` under `index --points-mode` (mirrored by
/// `PointsGate.java`).
///
/// `dense` (the doc id), `sparse` (every third doc), `dup` (100 distinct values),
/// `wide` (hash-scattered over the whole i64 range).
#[must_use]
pub fn point_value(mode: &str, i: u64) -> Option<i64> {
    match mode {
        "sparse" => i
            .is_multiple_of(3)
            .then_some(i64::try_from(i).unwrap_or(i64::MAX)),
        "dup" => Some(i64::try_from(i % 100).unwrap_or(0)),
        "wide" => Some(splitmix64(i)),
        _ => Some(i64::try_from(i).unwrap_or(i64::MAX)),
    }
}

/// The `title` of corpus line `i` under `index --title` (mirrored by
/// `FieldsGate.java`): the line's first three whitespace tokens joined by spaces.
#[must_use]
pub fn title_of(line: &str) -> String {
    line.split_whitespace()
        .take(3)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether document `i` carries the sparse doc values of `index --dv-sparse`.
#[must_use]
pub const fn has_sparse_dv(i: u64) -> bool {
    i.is_multiple_of(3)
}

/// The multi-valued numeric doc values of document `i` under `index --dv-multi`.
#[must_use]
pub fn multi_numeric(i: u64) -> Vec<i64> {
    let v = i64::try_from(i).unwrap_or(i64::MAX);
    if i.is_multiple_of(2) {
        vec![v, v.saturating_add(7)]
    } else {
        vec![v]
    }
}

/// The multi-valued keyword doc values of document `i` under `index --dv-multi`
/// (ascending term order).
#[must_use]
pub fn multi_tags(i: u64) -> Vec<String> {
    let mut tags = vec![format!("t{:02}", i % 10)];
    if i.is_multiple_of(3) {
        tags.push(format!("s{:02}", i % 7));
    }
    tags
}

/// The stored numeric/bytes values of document `i` under `index --stored-numeric`:
/// (long, double, bytes).
#[must_use]
pub fn stored_numeric(i: u64) -> (i64, f64, Vec<u8>) {
    let v = i64::try_from(i).unwrap_or(i64::MAX);
    (
        v.wrapping_mul(1_000_000_007),
        i as f64 / 8.0 - 125.5,
        format!("blob-{i}").into_bytes(),
    )
}

/// The stored double `ratio` of document `i` under `index --stored-numeric`.
///
/// It hits every branch of Lucene's `writeZDouble`: small integers, negative zero,
/// float-exact and full-precision positive and negative doubles.
#[must_use]
#[allow(clippy::suboptimal_flops)] // the operation order is the point: FieldsGate mirrors it
pub fn stored_ratio(i: u64) -> f64 {
    let v = (i % 3) as f64 * 0.1 + (i % 7) as f64 - 1.0;
    if i.is_multiple_of(5) { -v } else { v }
}

/// The stored long `stamp` of document `i`: second, hour and day precision, the
/// three compressed layouts of Lucene's `writeTLong`.
#[must_use]
pub fn stored_stamp(i: u64) -> i64 {
    let i = i64::try_from(i).unwrap_or(i64::MAX);
    i.saturating_mul(3_600_000)
        .saturating_add((i % 2).saturating_mul(1000))
}

/// The keyword doc value of document `i` under `index --dv-large` (3000 distinct
/// terms: several reverse-index groups and term-dict blocks).
#[must_use]
pub fn large_category(i: u64) -> String {
    format!("c{:04}", i % 3000)
}

const fn splitmix64(x: u64) -> i64 {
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
