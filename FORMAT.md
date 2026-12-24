# lucene-rs index format specification

Byte-level contract for every file lucene-rs writes. Any implementation (Rust, Java,
future languages) that follows this document reads files written by any other and, for
the same document stream and options, produces identical bytes.

**Versioning**: every file carries `{magic, codec name, version, …}` and a checksummed
footer. A layout change bumps the file's `format_version` (or file version) and updates
this document plus the Rust and Java reference codecs in the same commit. Readers accept
the versions listed here.

## Primitive encodings

| Primitive | Layout |
|---|---|
| `byte`, `short`, `int` (u32), `long` (u64) | fixed-width **little-endian** |
| `vint` | unsigned varint: 7 data bits per byte, **little-endian groups**, high bit = continuation (`while v & !0x7F != 0 { emit (v & 0x7F) | 0x80; v >>= 7 }` then emit `v`) |
| `vlong` | same, 64-bit |
| `vint15` / `vlong15` | a signed `i16`/`i16`-pair head: value ≥ 0 → the short; else low 15 bits + a `vint`/`vlong` continuation |
| `zlong` | zigzag (`(v << 1) ^ (v >> 63)`) written as `vlong` |
| string | `vint` byte length + UTF-8 bytes |
| f32 / f64 | IEEE-754 bit pattern, little-endian (`int`/`long`) |

## Header / footer (every file)

```
header:  int32be 0x3FD76C17          -- CODEC_MAGIC
         string codec name           -- see table below
         int32 LE version
footer:  int32be !0x3FD76C17         -- FOOTER_MAGIC
         int32be 0                   -- algorithm id (CRC32)
         int32be CRC32 of the file up to (not including) the checksum
```

The header is 4 + string + 4 bytes; the footer is 16 bytes. All file offsets stored in
other files are absolute (header included).

## `segments_N` (codec `LuceneRsSegments`, version 3)

`N` is the commit generation in decimal. Atomic replace: written as `pending_segments_N`,
fsynced, renamed.

```
header
vlong  generation
vlong  counter                 -- next segment-number source
vlong  next_del_gen            -- next .liv generation source
vint   segment count
per segment:
  string name
  vint  max_doc
  vlong del_gen                -- 0 = no deletions, else _{name}_{del_gen}.liv
  vint  del_count
  vlong soft_del_gen           -- 0 = no soft deletions, else _{name}_soft{gen}.sdel   [v2+]
  vint  soft_del_count         -- documents marked soft-deleted in that .sdel             [v2+]
vint   user data count                                                                 [v3+]
per entry: string key, string value                                            [v3+]
footer
```

The user data is the commit's key/value map (Lucene's `SegmentInfos.userData`), written
from `IndexWriterConfig::commit_user_data` / `IndexWriter::set_commit_user_data` and read
back from `IndexCommit::user_data`. v1 files read with the soft-delete fields zeroed, v2
with empty user data; readers accept 1, 2 and 3.

## `{name}_soft{gen}.sdel` (codec `LuceneRsSoftDeletes`, version 1)

Soft-delete marks (Lucene's `_soft_deletes`): written by writers configured with
`IndexWriterConfig::soft_deletes`, one generation per mark pass. Byte layout identical to
`.liv`, under its own codec; a **set bit means the document is soft-deleted**. Search
excludes these documents (effective live docs = `.liv` minus `.sdel`); recovery readers
(`DirectoryReader::open_include_soft`) include them again, where
`Query::SoftDeleted` matches exactly the marked documents. Merges retain or drop them per
the writer's `SoftDeletesPolicy`.

## `{name}.si` (codec `LuceneRsSegmentInfo`, version 6)

```
header
string segment name
vint   max_doc
vint   field count
per field:
  string   name
  vint     field number
  byte     index options   (0 none, 1 docs, 2 docs+freqs, 3 docs+freqs+positions,
                            4 docs+freqs+positions+offsets)
  byte     has norms       (0/1)
  byte     doc values type (0 none, 1 i64, 2 f64, 3 keyword, 4 binary)      [v2+]
  byte     point value type (0 none, else the doc-values code)              [v4+]
  vector:  byte 0 = none                                                     [v5+]
           byte 1, vint dimension, byte similarity (0 euclidean, 1 dot, 2 cosine)
  byte     1 = stats follow, 0 = no stats
  stats (when present):
    vlong doc_count, vlong sum_total_term_freq, vlong sum_doc_freq,
    vlong num_terms, vlong terms_index_fp,
    vlong norms_offset + 1 (0 = none)
index sort [v6+]:
  vint  field count (0 = insertion order)
  per field:
    string field name
    byte   order    (0 asc, 1 desc)
    byte   missing  (0 first, 1 last)
    byte   selector (0 min, 1 max)
footer
```

The index sort is the order the segment stores its documents in (Lucene's
`IndexSortConfig`): a writer configured with a sort permutes postings, stored fields, doc
values, points, vectors and norms into that order at flush, and merges interleave their
sources by it (equal keys keep source order, then doc ID). Readers accept versions 1–6.

## `{name}.liv` (codec `LuceneRsLiveDocs`, version 1)

```
header
vint  max_doc
long × ceil(max_doc / 64)      -- little-endian live-docs bit set (bit i = doc i live)
footer
```

## `{name}.doc` (codec `LuceneRsPostingsDoc`, version 1) and `{name}.pos`
(codec `LuceneRsPostingsPos`, versions 1–3)

A port of Lucene104's block postings with project layout choices. **`BLOCK_SIZE` is 256**
(Lucene uses 128) — doc blocks, position blocks and the `last_pos_block_offset` threshold
(`total_term_freq > 256`) all use it. Doc blocks are 256-doc blocks, PFOR residuals,
two-level skip data:

- `.doc` holds doc deltas, frequencies and impact skip data exactly like
  `Lucene104PostingsWriter` (doc delta `<<1 | freq==1` tail blocks, packed blocks or
  bit-set unary blocks, level-0/level-1 skip records with impact lists).
- `.pos` holds position deltas as PFOR blocks per 256 positions with vInt tails; the
  level-0/1 skip records carry `(pos-file delta, count)` pairs and
  `last_pos_block_offset` in the term metadata points at the tail block when
  `total_term_freq > 256`. `.pos` **v3** appends, per position block and per tail, the
  start-offset deltas then end-offset deltas (`end − start`) when the field is indexed
  with offsets — same blocking (PFOR/vInt) as positions. v1/v2 files carry no offsets.
- Per term (`.tim` entry, below): `doc_start_fp` (`.doc`), `pos_start_fp` (`.pos`),
  `last_pos_block_offset` (−1 when the term has ≤256 positions or no positions), and
  `singleton_doc_id` for `doc_freq == 1` (with `doc_start_fp = 0`).

## `{name}.tim` (codec `LuceneRsTerms`, versions 1–2)

```
per field (concatenated; the field stats carry each field's index offset):
  per block of up to 32 terms:
    vint  term count
    per term (prefix-compressed against the previous term in the block):
      vint shared-prefix length
      vint suffix length + suffix bytes
      vint doc_freq
      [vlong total_term_freq − doc_freq]         -- when the field has freqs
      [vint  singleton doc id]                   -- when doc_freq == 1
      | [vlong doc_start_fp]                     -- otherwise
      [vlong pos_start_fp                        -- when the field has positions
       [vlong last_pos_block_offset]]            -- when total_term_freq > 256
  after all blocks:
    vint  block-index entry count                -- the field's index section
    per entry:
      vint  first-term length + first-term bytes
      vlong block file pointer
      [vlong block doc_freq sum]                 -- v2 only
```

The block index is what `FieldTerms::open` reads at `terms_index_fp` (from `.si` stats):
one binary-searchable first-term per block. The v2 docFreq sum lets an automaton that
covers a block's whole key range (every byte string in `[first_term, next_first_term)`
accepted — checked on the interval trie against the DFA) count the block from the
aggregate without decoding it; writers always emit v2, readers accept 1 and 2.

## `{name}.nrm` (codec `LuceneRsNorms`, version 1)

One byte per document per norms field (length norm, Lucene's `SmallFloat`-style
`int_to_byte4` encoding), fields concatenated; each field's range comes from
`.si` stats `norms_offset`.

## `{name}.fdt` (codec `LuceneRsStoredFieldsData`, version 2) and `{name}.fdx`
(codec `LuceneRsStoredFieldsIndex`, version 2)

Stored documents are chunked (Lucene90 layout): up to **128 documents** or **16 KB
uncompressed** per chunk, LZ4-block compressed (the LZ4 specification block format; see
`src/codec/lz4.rs`).

`.fdt`:
```
header
per chunk:
  vlong compressed length
  vint  uncompressed length
  vint  doc count
  LZ4 block bytes
footer
```

A stored record (uncompressed form): `vint` field count, then per field
`vint` field number, `byte` type (0 text, 1 bytes, 2 i64 zigzag, 3 f64), value.

`.fdx`:
```
header
vint  doc count
vint  chunk count
per chunk:
  vlong file-offset delta from the previous chunk (first = absolute)
  vint  uncompressed length
per document:
  vint  chunk-index delta from the previous document's chunk
  vint  offset of the document's record within its (uncompressed) chunk
footer
```

## `{name}.dvm` (codec `LuceneRsDocValues`, version 3)

Doc-values columns: `vint` field count; per field `vint` number, `byte` kind
(1 i64, 2 f64, 3 keyword, 4 binary), then the column body — a sequence layout
(`encode_seq`): `vint` value count, optional packed table of ≤16 distinct values
(4-bit ordinals) or per-16-block forward encoding, dedup dictionary with per-doc-block
anchored zigzag ordinal chains for keyword/binary. Multi-valued columns store per-doc
counts; the in-memory accessors (`ColumnView`, `ColumnKeys`, `SortScanner`) are the
decode contract. Multi-valued doc-value fields and repeated points share the doc
stream; the doc-values body of each doc holds all its values.

## `{name}.pts` (codec `LuceneRsPoints`, version 1)

```
header
int32 point-field count
int32 max_doc
per field:
  int32 field number
  int32 point count
  int32 leaf count          (ceil(point count / 512))
  byte  single-valued flag  (1 = one point per doc → whole-leaf counting valid)
  points sorted by (value u64 ascending, doc ascending):
    int32 first-leaf sortable value  × leaf count   (little-endian u64 each)
    int32 first-leaf doc             × leaf count
    per point: long value + int doc
footer
```

Leaf blocks are 512 points; the two leaf-table arrays allow binary search + whole-leaf
skipping (`count_range`).

## `{name}.vec` (codec-less container, format 1)

```
vint field count? — no: per field back to back:
  vint  field number
  vint  format version (1)
  vint  vector count
  vint  dimension
  byte  similarity (0 euclidean, 1 dot product, 2 cosine)
  vint  level count
  vint  entry node ordinal
  f32 × count × dimension     -- row-major vectors
  per level:
    vint node count
    per node ordinal ascending:
      vint ordinal, vint degree, vint × degree neighbor ordinals
```

Neighbor **scores** exist only at build time and are not serialized (parsed graphs carry
NaN; merges rebuild the graph from vectors).

## Determinism contract

Given the same document stream and options, encoders are deterministic: fields iterate
in field-number order, terms in byte order, points by `(value, doc)`, HNSW levels from a
seeded SplitMix64 stream (seed 42, Lucene's `DEFAULT_RAND_SEED`), doc values in doc
order. Nothing hashed, nothing time-based. The byte-equality round-trip gates
(`bench/scripts/tests/`, M7) enforce this.

## Reference codecs

- Rust: `src/codec/`, `src/index/*.rs` (`encode`/`parse` per file).
- Java: `bench/java/FormatReader.java` reads every format for round-trip verification;
  `bench/java/FormatWriter.java` writes a docs-only segment byte-identical to the Rust
  writer for the same corpus and options.
- Soft deletes: `_0_soft1.sdel` is accepted in `DirectoryReader::open_include_soft`
  recovery readers; merges retain or drop per `SoftDeletesPolicy`.
- Gates: `bench/scripts/tests/test_byte_parity.py` byte-compares the two writers'
  outputs, runs FormatReader over the Rust index, and `bench/rust/src/bin/fmtgate.rs`
  over the Java index — both directions, on every change to any encoder.
