# lucene-rs

A Rust port of [Apache Lucene](https://lucene.apache.org/) 10.6.

## Project Compatibility, Support, and AI

This project is designed to be byte-compatible with Apache Lucene 10.6, with as many matching stable APIs as possible. This project is not intended to supersede, replace, or compete with Apache Lucene - all existing copyrights & trademarks belong to their respective owners. It is a separate implementation of the same concepts and algorithms, with as much overlap in the API design to ensure easy integration and migrations. 

This project will receive Long Term Support until 2030. Please see my [Long Term Support](https://github.com/siennathesane/#code-support-policy) policy & definitions for more information. All AI contributions must follow my [AI policy](https://github.com/siennathesane/#ai-policy).

It is going into production for @sunbeamlabsdoteu in early 2027.

## Quick start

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

Queries can also be built directly:

```rust
use lucene_rs::{BooleanQuery, PhraseQuery, Query};

let q = BooleanQuery::new()
    .must(PhraseQuery::new("body").term("new").term("york").build())
    .should(Query::term("title", "guide").boost(2.0))
    .must_not(Query::term("tags", "draft"))
    .build();

let fuzzy = Query::fuzzy("body", "lucena", 1)?;     // also: prefix, wildcard, regexp
let recent = Query::I64Range {                      // BKD-style point range
    field: "year".into(),
    lower: std::ops::Bound::Included(2020),
    upper: std::ops::Bound::Unbounded,
};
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
| `index::lucene` | the segment writer and reader for Lucene's own files: `Lucene104PostingsWriter`/`Reader`, `Lucene103` block-tree terms, `Lucene90` doc values, stored fields and BKD points (1-D and N-dimensional), `Lucene99` HNSW and scalar-quantized vectors, `Lucene99` norms |
| `codec::forutil` (+ generated `forutil_gen`) | `ForUtil`, `PForUtil`: 256-value FOR/PFOR blocks in Lucene's 8/16/32-bit lane layout |
| `codec::postings_reader` | `Lucene104PostingsReader`: FOR or bitset doc blocks, PFOR freqs and positions, two-level skip data with impacts, lazy freq decoding, offset blocks |
| `codec::lz4` + `index::stored` | LZ4-compressed stored fields (Lucene90 chunked layout) |
| `sim` | `SmallFloat` norms, `BM25Similarity` and `LMDirichletSimilarity` (same float operations), per-field similarity selection |
| `search::term_scorer` | `TermScorer`, `MaxScoreCache`, `ImpactsDISI` |
| `search::bulk` | `BatchScoreBulkScorer`, `MaxScoreBulkScorer`, `BlockMaxConjunctionBulkScorer`, `ScorerUtil` |
| `search::collector` | `TopScoreDocCollector` (exact hit counts up to 1,000, then dynamic pruning), sort and `search_after` collectors |
| `search::scorer` | `ConjunctionScorer`, `DisjunctionSumScorer`, `ReqExclScorer`, `ReqOptSumScorer`, exact `PhraseScorer` |
| `search::query` | `TermQuery`, `BooleanQuery`, `PhraseQuery` (+ slop), `SpanQuery` (near/or/first), `BoostQuery`, `ConstantScoreQuery`, `MatchAllDocsQuery`, `FieldExistsQuery`, rewrite rules |
| `search::query` (term family) | `TermRangeQuery` (interval automaton), `TermInSetQuery` (dictionary merge-join), `SynonymQuery` (pseudo-term scoring), `DisjunctionMaxQuery`, `MultiPhraseQuery` (slot unions), `NGramPhraseQuery`, `MatchNoDocsQuery` |
| `search::intervals` | `IntervalsSource`: term, phrase, ordered, unordered (+no-overlaps), containing, contained-by, not-containing, not-contained-by, overlapping, non-overlapping, maxgaps, maxwidth |
| `search::function` | `DoubleValuesSource` (field, const, sum/product/min/max, div, pow, linear, reciprocal, scale), `FunctionScoreQuery`, `FunctionRangeQuery` |
| `search::mlt` | `MoreLikeThisQuery`: term ranking by tf·docFreq/maxDoc, min term/doc frequency, max query terms |
| `search::highlight` | passage highlighting over matched offset spans |
| `automaton` | `LevenshteinAutomata` (with transpositions), wildcard/regexp compilation; the sorted-dictionary walk prunes at transition (arc) granularity and bulk-sums universal subtrees |
| `index::points` | BKD-style numeric points: the 1-D value model with whole-leaf range counting, plus the lat/lon encoding and distance math behind the geo queries |
| `index::vector` | HNSW graph search (Lucene's diversity heuristic), scalar-quantized reads |
| `index` | thread-safe `IndexWriter` (per-thread segment builders), NRT `get_reader`, `DirectoryReader` reopen, `LogDocMergePolicy` and `TieredMergePolicy`, live docs, soft deletes with a recovery reader, index-time sorting with early-terminating sorted search, `IndexCommit` + deletion policies (snapshot, persistent snapshot, rollback), concurrent segment search |
| `index::doc_values` | the column model and sort-key machinery behind search sorting and the `Lucene90DocValuesFormat` reader/writer: multi-valued columns (numeric, keyword, binary) with deduplicated dictionaries, mmap-backed reads |
| `analysis` | `StandardAnalyzer` (UAX#29), `WhitespaceAnalyzer`, `SimpleAnalyzer`, `KeywordAnalyzer`, `PerFieldAnalyzerWrapper` |
| `analysis::filters` | `MappingCharFilter`, `HTMLStripCharFilter`, `ASCIIFoldingFilter`, `EnglishPossessiveFilter`, `WordDelimiterFilter`, `NGram`/`EdgeNGram`, `ShingleFilter`, `PatternReplaceFilter`, `MinHashFilter`, the `FilteredAnalyzer` pipeline, `ExternalTokenizerAnalyzer` for foreign tokenizers |
| `ml` | doc-value statistics, high-frequency terms, primary-key and multi-pass index splitters, value-count facets |
| `reorder` | `BpReorderer` (`BPIndexReorderer`): recursive bipartite partitioning of doc IDs for locality |
| `queryparser` | classic `QueryParser` |

### Lucene compatibility

The written index format is Apache Lucene 10.6.1's own (Lucene104 postings, Lucene103
BlockTree terms, Lucene90 doc values, Lucene90 stored fields, Lucene90 BKD points,
Lucene99 HNSW vectors and scalar-quantized vectors, Lucene99 norms). Indexes written here
open in Apache Lucene (`bench/java/LuceneGate.java` + `CheckIndex -level 3` gate every
file), and the reader opens Lucene-written indexes.

### Not yet

Similarities beyond BM25 and LMDirichlet (`TFIDFSimilarity`/`ClassicSimilarity`,
`BooleanSimilarity`, `LMJelinekMercerSimilarity`, and the DFR/IB/Axiomatic families), sparse
vectors, term vectors, replication, and built-in tokenizers for languages that need
dictionary-based segmentation (Japanese, Korean, Thai) — bring your own through
`ExternalTokenizerAnalyzer`.

`search_after` collects hits after a score/sort-value and document-ID boundary, without
cursor state or a total count. Call `count` separately when needed.

## Correctness

- **Against Lucene.** `bench/` indexes the same corpus with both engines and diffs the top-10
  of every query. The text suite is 1,201/1,201 identical (docs, order, bit-identical scores,
  hit counts); the newer gates add prefix/wildcard/fuzzy match sets exactly equal on 60
  derived queries, the term-query family 42/42 (counts and top-10 scores vs Lucene), sloppy phrases 300/300,
  offset spans 60/60, point ranges equal, function and MoreLikeThis dumps identical, and
  the analysis filter chain token-identical.
  See [`bench/README.md`](bench/README.md).
- **Against a brute-force model.** `tests/random_vs_reference.rs` indexes random documents
  across many segments (flushes and merges) and checks 1,500 random queries of every shape
  against BM25 computed directly from the raw tokens. Planting bugs in the pruning or matching
  logic makes it fail.
- **Lucene compatibility.** `bench/java/LuceneGate.java` reads Rust-written indexes and
  `lucgate` reads Lucene-written ones; `org.apache.lucene.index.CheckIndex -level 3`
  validates every written file. `tests/similarities.rs` checks the LMDirichlet formulas, and
  the SimGate pair diffs every score against Lucene's bit for bit.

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

- text suite 1.32x mean, results bit-identical
- multi-term count suite median-of-medians over three sweeps: wildcard counts 215–293x
  faster, prefix 140–327x, fuzzy 0.93–331x (median-of-medians 2.047x, match sets exact; the
  slowest row sits inside the Java-side run-to-run band)
- the term-query family gate 42/42 dumps identical (full-walk totals and top-10 scores):
  term ranges 140–851x faster, term-in-set 70–163x, multi-phrase 1.4–2.6x on the big-df
  rows; synonym and disjunction-max scoring walk every match (0.2–0.7x on the big-df rows —
  Lucene prunes those unions block-max; named follow-up)
- BP index reordering 1.015x of Lucene's computeDocMap (50.0 s vs 50.8 s per 469k-doc
  partitioning at Lucene's defaults)
- point-range and term×range counts at or ahead on every recorded query; the doc-value sort
  suite is at or ahead on all six recorded queries
- function-score queries 7.6x, function-range 9.7x, MoreLikeThis 5.3x (dumps identical)
- the analysis filter chain at parity: 59.0 vs 58.9 Mchars/s, token-identical output
- HNSW top-10 search 4.1x faster at equal recall
- stored-field fetch 1.9x
- concurrent search 2.6–3.1x QPS, indexing 1.25x with 4 threads and 1.5x single-threaded,
  NRT refresh at parity

Methodology, percentiles and the JVM experiments (GC choice, JDK 25, vector API on and off)
are in [`bench/README.md`](bench/README.md).

For best performance build with `RUSTFLAGS="-C target-cpu=native"`: the block decoders and
doc-ID scans then use AVX2/AVX-512 (a portable build measured 1–6% slower).

## Safety and lints

The crate builds with the strict clippy configuration from
[xearch](https://github.com/pc-style/xearch) (`pedantic` and `nursery` denied, plus
`unwrap_used`, `panic`, `indexing_slicing`, `arithmetic_side_effects`, `as_conversions`, ...).
Numeric lints are relaxed only inside the bit-level kernels and the tokenizer loops ported
from Lucene, and there are two audited `unsafe` blocks: memory-mapping index files and an
AVX2 prefix sum. Slice indexing is bounds-checked everywhere, so a corrupt index can make a
search panic but cannot cause an out-of-bounds read; `check_integrity` verifies the CRC32
footer of every file. Details: [`docs/lints.md`](docs/lints.md).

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
