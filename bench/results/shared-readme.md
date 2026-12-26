# Shared-bytes round trip (issue #54)

The 20k-document corpus (`big-corpus.txt`) indexed once per engine in Lucene format:
- `/tmp/lucgate/shared-java` — Apache Lucene 10.6.1 (`Indexer --stored-body --doc-values --points`)
- `/tmp/lucgate/shared-rust` — lucene-rs (`index --lucene-format --stored-body --doc-values --points`)

Both engines open BOTH indexes:
- **Rust reads Lucene**: `lucgate <idx> <corpus> --dv --points --battery=...` — 20k stored bodies, doc values, point ranges, knn, and the query battery match.
- **Lucene reads Rust**: `LuceneGate <idx> <corpus> body big-expects.txt /dev/null <battery-out>` — stored/norms/numericDv/sortedDv/points/terms green, CheckIndex -ea -level 3 clean.
- **Battery files identical**: Lucene's batteries on the Java-written and Rust-written indexes are byte-identical (`diff` clean), and lucgate's battery matches Lucene's file on both indexes.

Recorded runs (this directory):
- `shared-lucene-read.json` — Lucene reads the Java-written index
- `shared-lucene-read-rustidx.json` — Lucene reads the Rust-written index
- `shared-rust-read.json` — lucene-rs reads the Java-written index
- `shared-rust-read-rustidx.json` — lucene-rs reads the Rust-written index
- `shared-write-lucene.json` / `shared-write-rust.json` — the write pass (20k docs, positions, doc values, points)
