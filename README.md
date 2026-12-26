# lucene-rs

A Rust implementation of the core of [Apache Lucene](https://lucene.apache.org/) 10.6.1:
the Lucene104 postings format, BM25 scoring, block-max top-k, segment-based indexing with
deletes and merges, analyzers, and the classic query parser.

The on-disk format is Apache Lucene 10.6.1's own: indexes written here open in Apache
Lucene and pass `CheckIndex`, and indexes written by Apache Lucene open here.

## The API

The quick-start program:

```toml
[dependencies]
lucene-rs = "10.6.1"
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

The same queries as typed values, without the parser:

```rust
use std::ops::Bound;
use lucene_rs::{BooleanQuery, PhraseQuery, Query};

let q = BooleanQuery::new()
    .must(PhraseQuery::new("body").term("new").term("york").build())
    .should(Query::term("title", "guide").boost(2.0))
    .must_not(Query::term("tags", "draft"))
    .build();

let fuzzy = Query::fuzzy("body", "lucena", 1)?;     // also: prefix, wildcard, regexp
let recent = Query::I64Range {                      // BKD-style point range
    field: "year".into(),
    lower: Bound::Included(2020),
    upper: Bound::Unbounded,
};
let near = Query::lat_lon_distance("loc", 41.9, 12.5, 100_000.0);  // geo distance
```

Sorted results and stateless `search_after` pagination (values only — no cursor state,
no total count; call `count` separately):

```rust
use lucene_rs::{MissingValue, Selector, Sort, SortField, SortOrder};

let sort = Sort::Fields(vec![
    SortField::new("price", SortOrder::Asc, MissingValue::Last).selector(Selector::Min),
]);
let page = searcher.search_after(&query, &sort, 10, None)?;
let next = searcher.search_after(&query, &sort, 10, page.last())?;
```

Vector search over HNSW graphs, geo points and highlighting:

```rust
use lucene_rs::{Field, Query};

let hits = searcher.search(&Query::knn("vec", vec![0.1, 0.7, 0.2], 10), 10)?;
let box_q = Query::lat_lon_box("loc", 40.0, 50.0, 5.0, 15.0);
let dist_q = Query::lat_lon_distance("loc", 41.9, 12.5, 100_000.0);

for passage in lucene_rs::Highlighter::new(3)
    .highlight(&searcher, hit.doc, "body", &query, body_text)?
{
    println!("{}..{} ({} terms)", passage.start, passage.end, passage.distinct_terms);
}
```

Point fields (`Field::point_i64`, `Field::point_i64_nd` for N dimensions,
`Field::lat_lon`), knn vectors (`Field::knn_vector`), doc values
(`Field::numeric_i64`, `Field::sorted_keyword`, `Field::sorted_binary`) and per-position
payloads round out the per-document surface. See
[`examples/basic.rs`](examples/basic.rs) for a complete program.

The class-level mapping, for readers coming from Lucene:

| Apache Lucene | lucene-rs |
|---|---|
| `IndexWriter`, `IndexWriterConfig`, `Directory` | `IndexWriter::open(path, IndexWriterConfig)` |
| `Document`, `Field`, `FieldType` | `Document::new().with(Field::...)`, `FieldType` |
| `IndexSearcher`, `DirectoryReader` | `IndexSearcher::new(DirectoryReader::open(path))` |
| `QueryParser` | `QueryParser::new(field, analyzer).parse(...)` |
| `TermQuery`, `BooleanQuery`, `PhraseQuery` | `Query::term`, `BooleanQuery::new()...build()`, `PhraseQuery::new(...)...build()` |
| `LongPoint.newRangeQuery`, `DoublePoint` | `Query::I64Range`, `Query::F64Range` |
| `LatLonPoint.newBoxQuery` / `newDistanceQuery` | `Query::lat_lon_box` / `Query::lat_lon_distance` |
| `FuzzyQuery`, `WildcardQuery`, `RegexpQuery`, `PrefixQuery` | `Query::fuzzy` / `wildcard` / `regexp` / `prefix` |
| `KnnFloatVectorQuery` | `Query::knn` |
| `Sort`, `TopFieldCollector`, `SearchAfter` | `Sort::Fields`, `searcher.search_after` |
| `SpanNearQuery`, `SpanOrQuery`, `SpanFirstQuery` | `Query::span(SpanQuery::near/or/first)` |
| `Highlighter` | `search::Highlighter` |
| `StandardAnalyzer`, `WhitespaceAnalyzer`, ... | `analysis::{StandardAnalyzer, WhitespaceAnalyzer, ...}` |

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

## Interchangeable with Apache Lucene

Every segment file this crate writes uses Apache Lucene 10.6.1's own format and codec
names, and every reader opens Lucene-written files:

| files | format |
|---|---|
| `.doc` `.pos` `.pay` `.psm` | Lucene104 postings (FOR/bitset doc blocks, PFOR positions, impacts + skip data) |
| `.tim` `.tip` `.tmd` | Lucene103 block-tree terms (prefix-coded blocks, `.tip` index) |
| `.dvd` `.dvm` | Lucene90 doc values (numeric, sorted, sorted-set, sorted-binary; LZ4 term dictionary) |
| `.fdt` `.fdx` `.fdm` | Lucene90 stored fields (chunked LZ4, block index) |
| `.kdd` `.kdm` `.kdi` | Lucene90 BKD points (1-D and N-dimensional, recursive split-dimension tree) |
| `.vec` `.vemf` `.vex` `.vem` | Lucene99 HNSW vectors (graph + flat f32 store) |
| `.veq` `.vemq` | Lucene104 scalar quantized vectors (per field: quantized store + raw float delegate) |
| `.nvm` `.nvd` | Lucene90 norms (SmallFloat int4) |
| `.fnm` `.si` `.cfe` `.cfs` `segments_N` `.liv` | Lucene94 field infos, Lucene90 segment info, Lucene90 compound files, Lucene93 segments layout, Lucene90 live docs |

Both directions are gated in CI:

- **Rust → Lucene.** `bench/java/LuceneGate.java` opens a Rust-written index with Apache
  Lucene 10.6.1 and diffs query results; `org.apache.lucene.index.CheckIndex -level 3`
  validates every file of every segment; per-file-family gates compare bytes — postings,
  terms, doc values, stored fields, points, vectors, quantized vectors — against the
  pinned Lucene jars, and must be byte-identical.
- **Lucene → Rust.** `lucgate` and the suite gates open Lucene-written indexes and diff
  the same queries.
- **Per-field codec dispatch** mirrors Lucene's: a field is written with
  `Lucene99HnswVectorsFormat` or `Lucene104ScalarQuantizedVectorsFormat` per its
  declaration, each in its own group with Lucene's per-format file suffixes, and the
  `.fnm` attributes route readers to the right group on open.

## What is ported

| lucene-rs | Lucene 10.6.1 |
|---|---|
| `codec::forutil` (+ generated `forutil_gen`) | `ForUtil`, `PForUtil`: 256-value FOR/PFOR blocks in Lucene's 8/16/32-bit lane layout |
| `codec::postings_writer`, `codec::postings_reader` | `Lucene104PostingsWriter`/`Reader`: FOR or bitset doc blocks, PFOR freqs and positions, two-level skip data with impacts, lazy freq decoding, offset blocks, payloads |
| `codec::lz4` + `index::stored` | LZ4-compressed stored fields (Lucene90 chunked layout) |
| `sim` | `SmallFloat` norms, `BM25Similarity`, `LMDirichletSimilarity` (same float operations) |
| `search::term_scorer` | `TermScorer`, `MaxScoreCache`, `ImpactsDISI` |
| `search::bulk` | `BatchScoreBulkScorer`, `MaxScoreBulkScorer`, `BlockMaxConjunctionBulkScorer`, `ScorerUtil` |
| `search::collector` | `TopScoreDocCollector` (exact hit counts up to 1,000, then dynamic pruning), sort and `search_after` collectors |
| `search::scorer` | `ConjunctionScorer`, `DisjunctionSumScorer`, `ReqExclScorer`, `ReqOptSumScorer`, exact `PhraseScorer` |
| `search::query` | `TermQuery`, `BooleanQuery`, `PhraseQuery` (+ slop), `SpanQuery` (near/or/first), `BoostQuery`, `ConstantScoreQuery`, `MatchAllDocsQuery`, `FieldExistsQuery`, rewrite rules |
| `automaton` | `LevenshteinAutomata` (with transpositions), wildcard/regexp compilation; `FieldTerms::intersect` seeks the block index by automaton, and multi-term counts prune at prefix granularity |
| `index::points`, `index::lucene::points_nd` | Lucene90 BKD points, 1-D and N-dimensional: recursive split-dimension flush, N-dim leaf decode, point-range and box counting |
| `index::lucene::quantized`, `index::lucene::quantizer` | `Lucene104ScalarQuantizedVectorsFormat`: scalar quantizer, `.veq`/`.vemq` + raw float delegate, per-field dispatch and search |
| `index::vector` | HNSW graph search (Lucene's diversity heuristic), flat vector scan |
| `search::highlight` | passage highlighting over matched offset spans |
| `index` | thread-safe `IndexWriter` (per-thread segment builders), NRT `get_reader`, `DirectoryReader` reopen, `LogDocMergePolicy` and `TieredMergePolicy`, live docs, soft deletes with a recovery reader, index-time sorting with early-terminating sorted search, `IndexCommit` + deletion policies (snapshot, persistent snapshot, rollback), concurrent segment search |
| `index::doc_values` | doc values in the spirit of `Lucene90DocValuesFormat`: multi-valued columns (numeric, keyword, binary) with deduplicated dictionaries, table/blocked forward encoding, and mmap-backed reads |
| `analysis` | `StandardAnalyzer` (UAX#29), `WhitespaceAnalyzer`, `SimpleAnalyzer`, `KeywordAnalyzer`, `PerFieldAnalyzerWrapper` |
| `queryparser` | classic `QueryParser` |

### Lucene compatibility

The written index format is Apache Lucene 10.6.1's own (Lucene104 postings, Lucene103
BlockTree terms, Lucene90 doc values, Lucene90 stored fields, Lucene90 BKD points,
Lucene99 HNSW vectors, Lucene99 norms). Indexes written here open in Apache Lucene
(`bench/java/LuceneGate.java` + `CheckIndex -level 3` gate every file), and the reader
tiers open Lucene-written indexes.

### Not yet

An FST-style term dictionary — Lucene prunes fuzzy count at arc granularity, so scattered
fuzzy counts run a few times slower here (match sets are exact, and wildcard/prefix counts
are faster) — similarities beyond BM25, and multi-block BKD point ranges at Lucene's exact
leaf-visit granularity.

`search_after` collects hits after a score/sort-value and document-ID boundary, without
cursor state or a total count. Call `count` separately when needed.

before upgrading; downgrade requires restoring the backup.

## Correctness

- **Against Lucene.** `bench/` indexes the same corpus with both engines and diffs the top-10
  of every query. The text suite is 1,201/1,201 identical (docs, order, bit-identical scores,
  hit counts); the newer gates add prefix/wildcard/fuzzy match sets exactly equal on 60
  derived queries, sloppy phrases 300/300, offset spans 60/60, and point ranges equal.
  See [`bench/README.md`](bench/README.md).
- **Against a brute-force model.** `tests/random_vs_reference.rs` indexes random documents
  across many segments (flushes and merges) and checks 1,500 random queries of every shape
  against BM25 computed directly from the raw tokens. Planting bugs in the pruning or matching
  logic makes it fail.
- **Lucene compatibility.** `bench/java/LuceneGate.java` reads Rust-written indexes and
  `lucgate` reads Lucene-written ones; `org.apache.lucene.index.CheckIndex -level 3`
  validates every written file.
- **Lifecycle.** `tests/index_lifecycle.rs` covers updates and deletes across flushes and
  merges, commit visibility, reopen, locking, rollback, corruption detection and the parser;
  `tests/concurrent_nrt.rs` covers concurrent indexing and near-real-time visibility;
  `tests/soft_deletes.rs` covers soft-deleted documents: invisibility, recovery reads,
  reopen, and merge retention; `tests/index_sort.rs` covers index-time sorting: flush and
  merge order, missing keys, recorded sort, and early-terminating sorted search;
  `tests/commit_snapshots.rs` covers the commit surface: snapshot policies (refcounting,
  cleanup across merges, release, persistence across reopen), commit user data, rollback,
  and opening writers or readers from a specific commit.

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

Newer gates against Lucene 10.6.1 (same corpus, Apple Silicon bench machine, JDK 27,
`target-cpu=native`; Lucene on JDK 27 with the vector module enabled; results are
same-machine ratios, not comparable to the Xeon table above — methodology in
[`bench/README.md`](bench/README.md)):

- text suite 1.32x mean, results bit-identical; term 1.40x, AND 1.22x, OR 1.38x, phrase
  1.20x, fuzzy counts 1.3x on the current heads
- point ranges: whole-field spans 70x, narrow spans 69x, mid spans 0.5x (the one
  range shape still slower; root causes recorded)
- term + narrow-range conjunction 0.39x, keyword sorts 0.71x (both below parity; the
  postings decode path and keyword key fetch are the recorded walls)
- knn 3.6x, stored-field fetch 1.2x
- single-threaded indexing 1.9x faster; concurrent indexing 1.25x, search QPS 2.76x,
  NRT refresh 33x

Methodology, percentiles and the JVM experiments (GC choice, JDK 25, vector API on and off)
are in [`bench/README.md`](bench/README.md).

For best performance build with `RUSTFLAGS="-C target-cpu=native"`: the block decoders and
doc-ID scans then use AVX2/AVX-512 (a portable build measured 1–6% slower).

## Correctness

- **Against Lucene.** `bench/` indexes the same corpus with both engines and diffs the top-10
  of every query. The text suite is 1,201/1,201 identical (docs, order, bit-identical scores,
  hit counts); the newer gates add prefix/wildcard/fuzzy match sets exactly equal on 60
  derived queries, sloppy phrases 300/300, offset spans 60/60, point ranges equal, geo
  boxes and distances equal, and quantized vectors byte-identical with dequantized values
  equal per document. See [`bench/README.md`](bench/README.md).
- **Against a brute-force model.** `tests/random_vs_reference.rs` indexes random documents
  across many segments (flushes and merges) and checks 1,500 random queries of every shape
  against BM25 computed directly from the raw tokens. Planting bugs in the pruning or matching
  logic makes it fail.
- **Lucene compatibility.** `bench/java/LuceneGate.java` reads Rust-written indexes and
  `lucgate` reads Lucene-written ones; `org.apache.lucene.index.CheckIndex -level 3`
  validates every written file.
- **Lifecycle.** `tests/index_lifecycle.rs` covers updates and deletes across flushes and
  merges, commit visibility, reopen, locking, rollback, corruption detection and the parser;
  `tests/concurrent_nrt.rs` covers concurrent indexing and near-real-time visibility;
  `tests/soft_deletes.rs` covers soft-deleted documents: invisibility, recovery reads,
  reopen, and merge retention; `tests/index_sort.rs` covers index-time sorting: flush and
  merge order, missing keys, recorded sort, and early-terminating sorted search;
  `tests/commit_snapshots.rs` covers the commit surface: snapshot policies (refcounting,
  cleanup across merges, release, persistence across reopen), commit user data, rollback,
  and opening writers or readers from a specific commit; `tests/quantized_knn.rs` covers
  vector search over quantized fields.

## Differences from Apache Lucene

The index format is Apache Lucene's own; the implementations are ports of Lucene's
algorithms, verified against them. What differs:

- **No JVM.** No warm-up, ~2 ms to open an index. Float arithmetic matches Lucene's, so
  scores are bit-identical.
- **Quantized vector search.** `Lucene104ScalarQuantizedVectorsFormat` fields are written
  and read byte-identically and are searchable: `Query::knn` scans the raw float delegate
  exhaustively, so results are exact nearest neighbors. Lucene's approximate scoring over
  the quantized bytes (`ScalarQuantizedVectorSimilarity`: corrected dot products plus
  rescoring against the raw floats) and the HNSW-over-quantized format
  (`Lucene104HnswScalarQuantizedVectorsFormat`, graph traversal over quantized bytes) are
  not ported yet — both sit on top of the quantizer and correction math that this crate
  already carries, and are the next vector-search work item.
- **In-place doc-values updates** in Lucene-written segments are applied for soft deletes
  only; other fields keep their base values.
- **Sparse vectors** are not implemented. Lucene 10.6.1's core has no sparse vector format
  either — its documentation routes sparse-vector workloads to `FeatureField`, which is
  also out of scope here.
- **Lucene modules beyond core** (facets, expressions, join, more analyzers) are out of
  scope, as is Lucene's `SearcherManager` (a plain reopened `DirectoryReader` covers it).
- **Query-level performance differences** remain on two shapes: term + narrow-range
  conjunction counts and keyword-field sorts run below parity (0.39x and 0.71x on the
  bench corpus; root causes and walls recorded in the bench notes). Every other measured
  shape is at or ahead of Lucene — see [Performance](#performance).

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
