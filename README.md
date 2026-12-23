# lucene-rs

[![CI](https://github.com/pc-style/lucene-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/pc-style/lucene-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/lucene-rs.svg)](https://crates.io/crates/lucene-rs)
[![docs.rs](https://img.shields.io/docsrs/lucene-rs)](https://docs.rs/lucene-rs)

**Lucene's search core. Native Rust.**

A Rust port of the core of [Apache Lucene](https://lucene.apache.org/) 10.5: the Lucene104
postings format, BM25 scoring, Lucene's block-max top-k algorithms, segment-based indexing
with deletes and merges, analyzers and the classic query parser.

It started as an answer to "is the JVM Lucene's bottleneck?". Port the code a Lucene query
actually runs, check the answers are identical, then time both.

- **Same answers.** Across 1,201 benchmark queries on 469k Wikipedia articles, lucene-rs
  returns the same top-10 documents as Lucene 10.5.2 in the same order, with bit-identical
  float scores and identical hit counts.
- **Faster.** 1.6x faster per query on term, AND and OR queries, 2x on phrase queries, and
  over 150x faster to open an index (no JVM warm-up).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pc-style/lucene-rs/main/docs/assets/bench-dark.svg">
  <img alt="Recorded benchmark: lucene-rs is 1.50–1.98x faster on warm queries than Lucene 10.5.2. Full latency table below." src="https://raw.githubusercontent.com/pc-style/lucene-rs/main/docs/assets/bench-light.svg" width="860">
</picture>

[Get started](#quick-start) · [Benchmarks](#performance) · [API docs](https://docs.rs/lucene-rs) · [Scope](#what-is-ported)

## New in 0.2.0

Typed numeric ranges with whole-leaf point counting, single-value and multi-valued doc
values, field sorting, stateless `search_after` collection, wildcard/fuzzy/regexp/prefix
queries over an automaton-guided term dictionary, HNSW vector search, sloppy phrases,
LZ4-compressed stored fields, highlighting with offsets, per-thread concurrent indexing
with NRT readers, and concurrent segment search. [Strata](https://github.com/pc-style/strata),
a separate search-server repository, consumes the published crate; no HTTP server or web
framework is included in this workspace.

The charts and text-search parity counts here describe the recorded **0.1 text-search
benchmark** on the original benchmark machine; the newer gates (below) were recorded on an
Apple Silicon machine and are not directly comparable to those numbers.

## Quick start

```toml
[dependencies]
lucene-rs = "0.2"
```

```rust
use lucene_rs::{
    DirectoryReader, Document, Field, IndexSearcher, IndexWriter, IndexWriterConfig, QueryParser,
    StandardAnalyzer, Store, Term,
};

fn main() -> lucene_rs::Result<()> {
    let mut writer = IndexWriter::open("my-index", IndexWriterConfig::default())?;
    writer.add_document(
        &Document::new()
            .with(Field::string("id", "1", Store::Yes))
            .with(Field::text("title", "Rust in Action", Store::Yes))
            .with(Field::text("body", "systems programming in rust", Store::No)),
    )?;
    writer.update_document(&Term::new("id", "1"), &Document::new() /* ... */)?;
    writer.commit()?;

    let searcher = IndexSearcher::new(DirectoryReader::open("my-index")?);
    let query = QueryParser::new("body", StandardAnalyzer::new())
        .parse("\"systems programming\" +title:rust -draft")?;
    for hit in searcher.search(&query, 10)?.score_docs {
        println!("{:.3} {:?}", hit.score, searcher.doc(hit.doc)?.get_str("title"));
    }
    Ok(())
}
```

Queries can also be built directly — including the multi-term, point-range, vector and
fuzzy shapes:

```rust
use lucene_rs::{BooleanQuery, PhraseQuery, Query};

let q = BooleanQuery::new()
    .must(PhraseQuery::new("body").term("new").term("york").build())
    .should(Query::term("title", "guide").boost(2.0))
    .must_not(Query::term("tags", "draft"))
    .build();

let fuzzy = Query::fuzzy("body", "lukcene", 2)?;             // Damerau-Levenshtein, transpositions
let wildcard = Query::wildcard("title", "rust*");           // also: prefix, regexp
let range = Query::I64Range {                                // BKD-style 1-D points
    field: "year".into(),
    lower: std::ops::Bound::Included(2020),
    upper: std::ops::Bound::Unbounded,
};
let knn = Query::knn("embedding", &query_vector, 10);        // HNSW graph search
```

See [`examples/basic.rs`](examples/basic.rs) for a complete program.

## Command-line tool

```sh
cargo install lucene-rs --features cli

lucene-rs index  ./idx docs.jsonl --keyword id --keyword tags   # one JSON object per line
lucene-rs search ./idx '"full text" +title:search -draft' -n 5  # JSON Lines results
lucene-rs delete ./idx id 42
lucene-rs merge  ./idx --max-segments 1
lucene-rs stats  ./idx
lucene-rs check  ./idx                                          # verify every checksum
```

## What is ported

| lucene-rs | Lucene 10.6.1 |
|---|---|
| `codec::forutil` (+ generated `forutil_gen`) | `ForUtil`, `PForUtil`: 256-value FOR/PFOR blocks in Lucene's 8/16/32-bit lane layout |
| `codec::postings_writer`, `codec::postings_reader` | `Lucene104PostingsWriter`/`Reader`: FOR or bitset doc blocks, PFOR freqs and positions, two-level skip data with impacts, lazy freq decoding, offset blocks |
| `codec::lz4` + `index::stored` | LZ4 block compression for stored fields (Lucene90 chunked layout: 128 docs / 16 KB) |
| `sim` | `SmallFloat` norms, `BM25Similarity` (same float operations) |
| `search::term_scorer` | `TermScorer`, `MaxScoreCache`, `ImpactsDISI` |
| `search::bulk` | `BatchScoreBulkScorer`, `MaxScoreBulkScorer`, `BlockMaxConjunctionBulkScorer`, `ScorerUtil` |
| `search::collector` | `TopScoreDocCollector` (exact hit counts up to 1,000, then dynamic pruning), sort and `search_after` collectors |
| `search::scorer` | `ConjunctionScorer`, `DisjunctionSumScorer`, `ReqExclScorer`, `ReqOptSumScorer`, exact `PhraseScorer` |
| `search::query` | `TermQuery`, `BooleanQuery`, `PhraseQuery` (+ slop), `BoostQuery`, `ConstantScoreQuery`, `MatchAllDocsQuery`, rewrite rules |
| `automaton` | `LevenshteinAutomata` (transpositions), wildcard/regexp compilation; `FieldTerms::intersect` replaces the BlockTree/FST walk with an automaton-guided seek over a block index |
| `index::points` | BKD-style 1-D numeric points: sorted leaves with whole-leaf counting (`count` never decodes matching docs) |
| `index::vector` | `HNSW` graph build and search with Lucene's diversity heuristic (levels from a seeded RNG, `VectorSimilarity::Euclidean/Dot/Cosine`) |
| `search::highlight` | passage scoring over matched offset spans, multi-term query expansion |
| `index` | `IndexWriter` (thread-safe, per-thread segment builders like `DocumentsWriterPerThread`), NRT `get_reader`, `DirectoryReader` reopen, `LogDocMergePolicy`, live docs, `CodecUtil` checksums, concurrent segment search |
| `index::doc_values` | doc values in the spirit of `Lucene90DocValuesFormat`: multi-valued columns (numeric, keyword, binary) with deduplicated dictionaries, table/blocked forward encoding, and mmap-backed reads |
| `analysis` | `StandardAnalyzer` (UAX#29), `WhitespaceAnalyzer`, `SimpleAnalyzer`, `KeywordAnalyzer`, `PerFieldAnalyzerWrapper` |
| `queryparser` | classic `QueryParser` |

### Not byte-compatible with Lucene — byte-stable across lucene-rs implementations

The file formats follow Lucene104's postings *layout* but are not file-compatible with
Lucene; the term dictionary is a block index instead of BlockTree/FST. What the project
guarantees instead is **cross-implementation byte stability** of its own formats:
[`FORMAT.md`](FORMAT.md) specifies every file byte-for-byte (headers, vint variants,
footers, per-file layouts), encoders are deterministic, and a Java reference codec in
`bench/` writes a segment byte-identical to the Rust writer. The gate
(`bench/scripts/tests/test_byte_parity.py`) byte-compares every file on each run and
cross-verifies: the Java reader walks the Rust-written index and the Rust reader
(`fmtgate`) walks the Java-written one. A format change bumps the file's version and
updates the spec and both codecs in the same commit.

### Not yet

An FST-style term dictionary (Lucene prunes fuzzy/wildcard *count* at arc granularity;
lucene-rs decodes candidate blocks — count on scattered fuzzy matches is a few times
slower, while search sets are exact and wildcard/prefix counts are faster), additional
similarities beyond BM25, and reading Lucene's own index files. Doc values are native:
multi-valued numeric, keyword and binary columns with a shared dictionary and packed
table/blocked encoding, read from the mapped segment without loading into RAM.
`search_after` collects hits after a score/sort-value and document-ID boundary, without
cursor state or a total count — call `count` separately when needed.

Segments written by a newer format version cannot be read by older crate versions; the
reader accepts the versions listed in [`FORMAT.md`](FORMAT.md). Back up before upgrading.

## Correctness

- **Against Lucene.** `bench/` indexes the same corpus with both engines and diffs the
  top-10 of every query — the text suite is 1,201/1,201 identical (docs, order,
  bit-identical scores, hit counts). Gated milestone suites add: prefix/wildcard/fuzzy
  match sets exactly equal on 60 derived queries (twice-checked after two harness bugs —
  an approximate fuzzy rewrite and an unflushed Java dump buffer — were found and fixed
  in the *harness*, not the engine), sloppy-phrase doc sets 300/300 exact, offset spans
  60/60 exact, and point-range results equal. See [`bench/README.md`](bench/README.md).
- **Against a brute-force model.** `tests/random_vs_reference.rs` indexes random documents
  across many segments (flushes and merges) and checks 1,500 random queries of every shape
  against BM25 computed directly from the raw tokens. Planting bugs in the pruning or matching
  logic makes it fail.
- **Byte equality.** `bench/scripts/tests/test_byte_parity.py` (M7 gate, above).
- **Lifecycle.** `tests/index_lifecycle.rs` covers updates and deletes across flushes and
  merges, commit visibility, reopen, locking, rollback, corruption detection and the parser;
  `tests/concurrent_nrt.rs` covers concurrent indexing and near-real-time visibility.

## Performance

Recorded single-threaded mean latency per query (per-query median across three rounds;
30 timed passes for term/AND/OR, 20 for phrases, after warm-up),
469k English Wikipedia articles, 8-vCPU Xeon @ 2.6 GHz. Lucene 10.5.2 on JDK 21 with the
Panama vector module enabled.

<!-- bench:summary:start -->
| queries | lucene-rs | Lucene | speedup |
|---|---:|---:|---:|
| single term (300) | 27.7 µs | 54.9 µs | 1.98x |
| AND of 2–4 terms (300) | 109.8 µs | 165.0 µs | 1.50x |
| OR of 2–4 terms (301) | 122.7 µs | 203.5 µs | 1.66x |
| exact phrase (300) | 369.9 µs | 728.3 µs | 1.97x |
| open index | 2.2 ms | 378 ms | 169x |
| first pass over 901 queries (cold) | 106 ms | 672 ms | 6.4x |
<!-- bench:summary:end -->

Gated milestone results against Lucene 10.6.1 on the Apple Silicon bench machine (JDK 27,
`target-cpu=native`; not comparable to the Xeon table above — see
[`bench/README.md`](bench/README.md) for methodology): text suite 1.32x mean with
bit-identical results · doc-value sort 1.53x · point ranges 1.4–13x · wildcard **18x** and
prefix **7.4x** faster counts (fuzzy count 4.7x slower — the FST gap) · HNSW top-10 search
4.1x faster at equal recall · stored-field fetch 1.9x · concurrent search 2.6–3.1x QPS ·
concurrent indexing 1.5x · NRT refresh at parity.

Methodology, percentiles and the JVM experiments (GC choice, JDK 25, vector API on and off)
are in [`bench/README.md`](bench/README.md).

For best performance build with `RUSTFLAGS="-C target-cpu=native"`: the block decoders and
doc-ID scans then use AVX2/AVX-512 (a portable build measured 1–6% slower).

## Safety and lints

The crate builds with the strict clippy configuration from
[xearch](https://github.com/pc-style/xearch) (`pedantic` and `nursery` denied, plus
`unwrap_used`, `panic`, `indexing_slicing`, `arithmetic_side_effects`, `as_conversions`, ...).
Numeric lints are relaxed only inside the bit-level kernels ported from Lucene, and there are
two audited `unsafe` blocks: memory-mapping index files and an AVX2 prefix sum. Slice indexing
is bounds-checked everywhere, so a corrupt index can make a search panic but cannot cause an
out-of-bounds read; `check_integrity` verifies the CRC32 footer of every file. Details:
[`docs/lints.md`](docs/lints.md).

## Development

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
bench/scripts/run-all.sh   # full Lucene comparison (downloads ~1 GB, needs JDK 21+)
```

`src/codec/forutil_gen.rs` is generated: `python3 scripts/gen_forutil.py > src/codec/forutil_gen.rs`.

Benchmark charts and tables are generated from the recorded [summary](bench/results/summary.json):
`python3 bench/scripts/render.py`. CI checks that they stay in sync. See
[release instructions](docs/releases.md) for the manual-only publishing workflow.

## License

Apache License 2.0, like Lucene. lucene-rs contains code ported from Apache Lucene; see
[`NOTICE`](NOTICE). "Apache Lucene" and "Lucene" are trademarks of The Apache Software
Foundation. This project is independent and not affiliated with or endorsed by the ASF.
