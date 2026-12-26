//! Lucene90 doc values (`.dvd`/`.dvm`): numeric, sorted, sorted-set, sorted-numeric
//! and binary columns, dense or sparse.

#![allow(dead_code)]
#![allow(clippy::wildcard_imports)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::indexing_slicing
)]

use super::*;

pub const DV_VERSION: u32 = 0;
pub const DV_DATA_CODEC: &str = "Lucene90DocValuesData";
pub const DV_META_CODEC: &str = "Lucene90DocValuesMetadata";
pub const DV_DIRECT_MONOTONIC_BLOCK_SHIFT: u32 = 16;
pub const DV_TERMS_DICT_BLOCK_SHIFT: u32 = 6;
pub const DV_TERMS_DICT_BLOCK_SIZE: usize = 1 << DV_TERMS_DICT_BLOCK_SHIFT;
pub const DV_REVERSE_INDEX_SHIFT: u32 = 10;
pub const DV_NUMERIC_TYPE: u8 = 0;
pub const DV_BINARY_TYPE: u8 = 1;
pub const DV_SORTED_TYPE: u8 = 2;
pub const DV_SORTED_SET_TYPE: u8 = 3;
pub const DV_SORTED_NUMERIC_TYPE: u8 = 4;
/// `IndexedDISI.DEFAULT_DENSE_RANK_POWER`: one rank entry per 512 doc ids.
const DISI_DENSE_RANK_POWER: u8 = 9;
const DISI_BLOCK_SIZE: usize = 65536;
const DISI_DENSE_BLOCK_LONGS: usize = DISI_BLOCK_SIZE / 64;
const DISI_MAX_ARRAY_LENGTH: usize = (1 << 12) - 1;

/// A doc-values column: `(doc id, the document's values in ascending order)`, by
/// ascending doc id, listing only documents that carry the field.
pub type DvRows<T> = [(u32, Vec<T>)];

/// Lucene90 doc values (`.dvd`/`.dvm`, format version 0 — the sparse-presence
/// structure stays inline in `.dvd`, so no `.dvp`/`.dvs` files are written).
///
/// Encoding choices are ours as long as Lucene's reader decodes them: numbers use a
/// single `DirectWriter` block over `(v - min) / gcd` (or a table of up to 256
/// uniques when narrower), never the multi-block layout; sorted fields append the
/// LZ4 term dictionary and the reverse index per `Lucene90DocValuesConsumer`.
pub struct LuceneDocValuesWriter {
    pub dvd: LuceneOut,
    pub dvm: LuceneOut,
}

impl LuceneDocValuesWriter {
    pub fn new(id: &[u8; 16], suffix: &str) -> Self {
        let mut dvd = LuceneOut::new();
        index_header(&mut dvd, DV_DATA_CODEC, DV_VERSION, id, suffix);
        let mut dvm = LuceneOut::new();
        index_header(&mut dvm, DV_META_CODEC, DV_VERSION, id, suffix);
        Self { dvd, dvm }
    }

    /// `addNumericField`: exactly one value per listed document.
    pub fn numeric(&mut self, field_number: u32, rows: &DvRows<i64>, max_doc: u32) {
        self.dvm.write_int(field_number);
        self.dvm.write_byte(DV_NUMERIC_TYPE);
        self.write_values(rows, false, max_doc);
    }

    /// `addSortedNumericField`: any number of sorted values per document, with a
    /// per-document address table when some documents carry more than one.
    pub fn sorted_numeric(&mut self, field_number: u32, rows: &DvRows<i64>, max_doc: u32) {
        self.dvm.write_int(field_number);
        self.dvm.write_byte(DV_SORTED_NUMERIC_TYPE);
        self.write_sorted_numeric_entry(rows, false, max_doc);
    }

    /// `doAddSortedNumericField`; `ords` says the values are dictionary ords (no
    /// table encoding).
    fn write_sorted_numeric_entry(&mut self, rows: &DvRows<i64>, ords: bool, max_doc: u32) {
        let (num_docs_with_field, num_values) = self.write_values(rows, ords, max_doc);
        self.dvm.write_int(num_docs_with_field);
        if num_values > u64::from(num_docs_with_field) {
            let start = self.dvd.buf().len() as u64;
            self.dvm.write_long(start);
            self.dvm.write_vint(DV_DIRECT_MONOTONIC_BLOCK_SHIFT);
            self.write_addresses(rows.iter().map(|(_, values)| values.len() as u64));
            self.dvm.write_long(self.dvd.buf().len() as u64 - start);
        }
    }

    /// `addSortedField`: one term per listed document (ords + term dictionary).
    pub fn sorted(&mut self, field_number: u32, rows: &[(u32, Vec<u8>)], max_doc: u32) {
        self.dvm.write_int(field_number);
        self.dvm.write_byte(DV_SORTED_TYPE);
        let (terms, ords) = Self::dictionary(
            &rows
                .iter()
                .map(|(doc, v)| (*doc, vec![v.clone()]))
                .collect::<Vec<_>>(),
        );
        let ord_rows: Vec<(u32, Vec<i64>)> = rows
            .iter()
            .zip(&ords)
            .map(|((doc, _), o)| (*doc, vec![i64::from(o[0])]))
            .collect();
        self.write_values(&ord_rows, true, max_doc);
        self.add_terms_dict(&terms);
    }

    /// `addSortedSetField`: any number of sorted terms per document. When every
    /// listed document carries at most one term the single-valued layout is used.
    pub fn sorted_set(&mut self, field_number: u32, rows: &DvRows<Vec<u8>>, max_doc: u32) {
        // sorted-set columns hold DISTINCT values per document: dedupe like
        // Lucene's SortedSetDocValuesWriter before choosing the layout
        let deduped: Vec<(u32, Vec<Vec<u8>>)> = rows
            .iter()
            .map(|(doc, values)| {
                let mut values = values.clone();
                values.sort();
                values.dedup();
                (*doc, values)
            })
            .collect();
        self.dvm.write_int(field_number);
        self.dvm.write_byte(DV_SORTED_SET_TYPE);
        let (terms, ords) = Self::dictionary(&deduped);
        let ord_rows = Self::ord_rows(&deduped, &ords);
        if deduped.iter().all(|(_, values)| values.len() <= 1) {
            self.dvm.write_byte(0); // multiValued: single-valued
            self.write_values(&ord_rows, true, max_doc);
        } else {
            self.dvm.write_byte(1); // multiValued
            self.write_sorted_numeric_entry(&ord_rows, true, max_doc);
        }
        self.add_terms_dict(&terms);
    }

    /// The sorted unique terms of `rows` and, per document, the ord of each of its
    /// values (in the document's value order).
    fn dictionary(rows: &DvRows<Vec<u8>>) -> (Vec<Vec<u8>>, Vec<Vec<u32>>) {
        let mut terms: Vec<Vec<u8>> = Vec::new();
        for (_, values) in rows {
            for v in values {
                if let Err(at) = terms.binary_search_by(|t| t.as_slice().cmp(v.as_slice())) {
                    terms.insert(at, v.clone());
                }
            }
        }
        let ord_of = |v: &[u8]| -> u32 {
            u32::try_from(terms.binary_search_by(|t| t.as_slice().cmp(v)).unwrap_or(0))
                .unwrap_or(u32::MAX)
        };
        // ords must ascend and stay distinct within a document, whatever order
        // the values arrived in
        let ords = rows
            .iter()
            .map(|(_, values)| {
                let mut list: Vec<u32> = values.iter().map(|v| ord_of(v)).collect();
                list.sort_unstable();
                list.dedup();
                list
            })
            .collect();
        (terms, ords)
    }

    fn ord_rows(rows: &DvRows<Vec<u8>>, ords: &[Vec<u32>]) -> Vec<(u32, Vec<i64>)> {
        rows.iter()
            .zip(ords)
            .map(|((doc, _), o)| (*doc, o.iter().map(|&ord| i64::from(ord)).collect()))
            .collect()
    }

    /// `addBinaryField`: raw bytes per listed document (one value each),
    /// addressed through a `DirectMonotonic` table when lengths vary.
    pub fn binary(&mut self, field_number: u32, rows: &[(u32, Vec<u8>)], max_doc: u32) {
        self.dvm.write_int(field_number);
        self.dvm.write_byte(DV_BINARY_TYPE);
        let start = self.dvd.buf().len() as u64;
        self.dvm.write_long(start);
        let mut min_length = usize::MAX;
        let mut max_length = 0usize;
        for (_, v) in rows {
            self.dvd.write_bytes(v);
            min_length = min_length.min(v.len());
            max_length = max_length.max(v.len());
        }
        self.dvm.write_long(self.dvd.buf().len() as u64 - start);
        let num_docs_with_field = u32::try_from(rows.len()).unwrap_or(u32::MAX);
        self.write_docs_with_field(
            rows.iter().map(|(doc, _)| *doc),
            num_docs_with_field,
            max_doc,
        );
        self.dvm.write_int(num_docs_with_field);
        self.dvm
            .write_int(u32::try_from(min_length).unwrap_or(u32::MAX));
        self.dvm
            .write_int(u32::try_from(max_length).unwrap_or(u32::MAX));
        if max_length > min_length {
            let addr_start = self.dvd.buf().len() as u64;
            self.dvm.write_long(addr_start);
            self.dvm.write_vint(DV_DIRECT_MONOTONIC_BLOCK_SHIFT);
            self.write_addresses(rows.iter().map(|(_, v)| v.len() as u64));
            self.dvm
                .write_long(self.dvd.buf().len() as u64 - addr_start);
        }
    }

    /// The cumulative `lengths` (with a leading 0) as a `DirectMonotonic` table:
    /// block metas into `.dvm`, packed data into `.dvd`.
    fn write_addresses(&mut self, lengths: impl ExactSizeIterator<Item = u64>) {
        let mut address_meta = LuceneOut::new();
        let mut address_buffer = LuceneOut::new();
        {
            let mut dmw = DmwBytes::new(
                &mut address_meta,
                &mut address_buffer,
                lengths.len() as u64 + 1,
                DV_DIRECT_MONOTONIC_BLOCK_SHIFT,
            );
            dmw.add(0);
            let mut addr = 0u64;
            for len in lengths {
                addr += len;
                dmw.add(addr);
            }
            dmw.finish();
        }
        self.dvm.append_from(&address_meta);
        self.dvd.append_from(&address_buffer);
    }

    /// The `docsWithField` quad: -2 for no documents, -1 when every document has a
    /// value, else an `IndexedDISI` written inline into `.dvd`.
    fn write_docs_with_field(
        &mut self,
        docs: impl Iterator<Item = u32>,
        num_docs_with_field: u32,
        max_doc: u32,
    ) {
        if num_docs_with_field == 0 {
            self.dvm.write_long(-2i64 as u64);
            self.dvm.write_long(0);
            self.dvm.write_short(u16::MAX);
            self.dvm.write_byte(u8::MAX);
        } else if num_docs_with_field == max_doc {
            self.dvm.write_long(-1i64 as u64);
            self.dvm.write_long(0);
            self.dvm.write_short(u16::MAX);
            self.dvm.write_byte(u8::MAX);
        } else {
            let offset = self.dvd.buf().len() as u64;
            let jump_table_entry_count = write_indexed_disi(docs, &mut self.dvd);
            self.dvm.write_long(offset);
            self.dvm.write_long(self.dvd.buf().len() as u64 - offset);
            self.dvm.write_short(jump_table_entry_count);
            self.dvm.write_byte(DISI_DENSE_RANK_POWER);
        }
    }

    /// `writeValues`: the numeric entry every column kind shares (values, doc
    /// presence, encoding choice, one packed block). Returns
    /// `(numDocsWithField, numValues)`.
    fn write_values(&mut self, rows: &DvRows<i64>, ords: bool, max_doc: u32) -> (u32, u64) {
        let first_value = rows
            .first()
            .and_then(|(_, values)| values.first())
            .copied()
            .unwrap_or(0);
        let mut min = i64::MAX;
        let mut max = i64::MIN;
        let mut num_values = 0u64;
        let mut gcd: u64 = 0;
        // the up-to-256 uniques that make a table worthwhile (never for ords)
        let mut unique: Vec<i64> = Vec::new();
        let mut table_possible = !ords;
        for (_, values) in rows {
            for &v in values {
                if gcd != 1 {
                    let diff = v.wrapping_sub(first_value);
                    if diff.unsigned_abs() > u64::try_from(i64::MAX).unwrap_or(u64::MAX) / 2 {
                        gcd = 1;
                    } else {
                        gcd = gcd_of(gcd, diff.unsigned_abs());
                    }
                }
                min = min.min(v);
                max = max.max(v);
                num_values += 1;
                if table_possible && let Err(at) = unique.binary_search(&v) {
                    unique.insert(at, v);
                    if unique.len() > 256 {
                        table_possible = false;
                        unique.clear();
                    }
                }
            }
        }
        let gcd = gcd.max(1);
        let num_docs_with_field = u32::try_from(rows.len()).unwrap_or(u32::MAX);
        self.write_docs_with_field(
            rows.iter().map(|(doc, _)| *doc),
            num_docs_with_field,
            max_doc,
        );
        self.dvm.write_long(num_values);
        let mut min_value = min;
        let mut gcd_value = gcd;
        let mut bits = 0u32;
        let mut table: Option<Vec<i64>> = None;
        if min >= max {
            self.dvm.write_int(u32::MAX); // tableSize -1
        } else if table_possible
            && unique.len() > 1
            && direct_bits_required(unique.len() as u64 - 1)
                < direct_bits_required((max.wrapping_sub(min) as u64) / gcd)
        {
            bits = direct_bits_required(unique.len() as u64 - 1);
            self.dvm
                .write_int(u32::try_from(unique.len()).unwrap_or(u32::MAX));
            for v in &unique {
                self.dvm.write_long(*v as u64);
            }
            min_value = 0;
            gcd_value = 1;
            table = Some(unique);
        } else {
            bits = direct_bits_required((max.wrapping_sub(min) as u64) / gcd);
            if gcd == 1 && min > 0 && direct_bits_required(max as u64) == bits {
                min_value = 0;
            }
            self.dvm.write_int(u32::MAX); // tableSize -1
        }
        self.dvm.write_byte(bits as u8);
        self.dvm.write_long(min_value as u64);
        self.dvm.write_long(gcd_value);
        let start = self.dvd.buf().len() as u64;
        self.dvm.write_long(start);
        if bits > 0 {
            let total_bits = num_values as usize * bits as usize;
            let mut data = vec![0u8; total_bits.div_ceil(8)];
            let mut at = 0usize;
            for (_, values) in rows {
                for &v in values {
                    let packed = table.as_ref().map_or_else(
                        || (v.wrapping_sub(min_value) as u64) / gcd_value,
                        |set| u64::try_from(set.binary_search(&v).unwrap_or(0)).unwrap_or(0),
                    );
                    write_direct_bits(&mut data, at, bits, packed);
                    at += 1;
                }
            }
            self.dvd.write_bytes(&data);
            for _ in 0..direct_padding(bits) {
                self.dvd.write_byte(0);
            }
        }
        self.dvm.write_long(self.dvd.buf().len() as u64 - start);
        self.dvm.write_long(-1i64 as u64); // jumpTableOffset
        (num_docs_with_field, num_values)
    }

    /// `addTermsDict`: the first term of each 64-term block stays uncompressed (and
    /// is the LZ4 dictionary of the block's remaining suffixes), block addresses
    /// ride a `DirectMonotonic` table, then comes the reverse index (groups of 1024).
    fn add_terms_dict(&mut self, terms: &[Vec<u8>]) {
        let size = terms.len();
        self.dvm.write_vlong(size as u64);
        self.dvm.write_int(DV_DIRECT_MONOTONIC_BLOCK_SHIFT);
        let start = self.dvd.buf().len() as u64;
        let mut address_meta = LuceneOut::new();
        let mut address_buffer = LuceneOut::new();
        let max_block_length;
        {
            let mut dmw = DmwBytes::new(
                &mut address_meta,
                &mut address_buffer,
                size.div_ceil(DV_TERMS_DICT_BLOCK_SIZE) as u64,
                DV_DIRECT_MONOTONIC_BLOCK_SHIFT,
            );
            let mut block_body: Vec<u8> = Vec::new();
            let mut dict_len = 0usize;
            let mut max_block = 0usize;
            for (ord, term) in terms.iter().enumerate() {
                if ord % DV_TERMS_DICT_BLOCK_SIZE == 0 {
                    // flush the previous block when it holds suffix bytes beyond
                    // its dictionary term (`bufferedOutput.getPosition() >
                    // dictLength`): a lone first term — including the empty
                    // keyword — carries no marker
                    if block_body.len() > dict_len {
                        max_block = max_block.max(self.write_term_block(&block_body, dict_len));
                    }
                    dmw.add(self.dvd.buf().len() as u64 - start);
                    self.dvd
                        .write_vint(u32::try_from(term.len()).unwrap_or(u32::MAX));
                    self.dvd.write_bytes(term);
                    block_body.clear();
                    block_body.extend_from_slice(term);
                    dict_len = term.len();
                } else {
                    let prefix = prefix_len(&terms[ord - 1], term);
                    let suffix = term.len() - prefix;
                    block_body.push(
                        u8::try_from(prefix.min(15)).unwrap_or(15)
                            | u8::try_from(suffix.saturating_sub(1).min(15)).unwrap_or(15) << 4,
                    );
                    if prefix >= 15 {
                        block_body.extend_from_slice(&vint_bytes_u64((prefix - 15) as u64));
                    }
                    if suffix >= 16 {
                        block_body.extend_from_slice(&vint_bytes_u64((suffix - 16) as u64));
                    }
                    block_body.extend_from_slice(&term[prefix..]);
                }
            }
            if block_body.len() > dict_len {
                max_block = max_block.max(self.write_term_block(&block_body, dict_len));
            }
            dmw.finish();
            max_block_length = max_block;
        }
        self.dvm.append_from(&address_meta);
        let max_length = terms.iter().map(Vec::len).max().unwrap_or(0);
        self.dvm
            .write_int(u32::try_from(max_length).unwrap_or(u32::MAX));
        self.dvm
            .write_int(u32::try_from(max_block_length).unwrap_or(u32::MAX));
        self.dvm.write_long(start);
        self.dvm.write_long(self.dvd.buf().len() as u64 - start);
        let addr_start = self.dvd.buf().len() as u64;
        self.dvd.append_from(&address_buffer);
        self.dvm.write_long(addr_start);
        self.dvm
            .write_long(self.dvd.buf().len() as u64 - addr_start);
        self.write_reverse_index(terms);
    }

    /// `compressAndGetTermsDictBlockLength`: the block's suffix bytes after its
    /// dictionary term, `vInt` length + LZ4; returns the uncompressed length.
    fn write_term_block(&mut self, body: &[u8], dict_len: usize) -> usize {
        let uncompressed = body.len() - dict_len;
        self.dvd
            .write_vint(u32::try_from(uncompressed).unwrap_or(u32::MAX));
        self.dvd
            .write_bytes(&compress_stored_block(&body[dict_len..]));
        uncompressed
    }

    /// `writeTermsIndex`: every 1024th term contributes its SORT KEY — the bytes it
    /// shares with the previous term plus the first differing one
    /// (`StringHelper.sortKeyLength` = common prefix + 1), which orders against any
    /// later term; offsets ride a `DirectMonotonic` table.
    fn write_reverse_index(&mut self, terms: &[Vec<u8>]) {
        self.dvm.write_int(DV_REVERSE_INDEX_SHIFT);
        let start = self.dvd.buf().len() as u64;
        let group_size = 1usize << DV_REVERSE_INDEX_SHIFT;
        let mut address_meta = LuceneOut::new();
        let mut address_buffer = LuceneOut::new();
        {
            let mut dmw = DmwBytes::new(
                &mut address_meta,
                &mut address_buffer,
                (1 + terms.len().div_ceil(group_size)) as u64,
                DV_DIRECT_MONOTONIC_BLOCK_SHIFT,
            );
            let mut offset = 0usize;
            for (ord, term) in terms.iter().enumerate() {
                if ord % group_size == 0 {
                    dmw.add(offset as u64);
                    let sort_key_len = if ord == 0 {
                        0
                    } else {
                        // the terms are distinct, so the key never exceeds the term
                        (prefix_len(&terms[ord - 1], term) + 1).min(term.len())
                    };
                    offset += sort_key_len;
                    self.dvd.write_bytes(&term[..sort_key_len]);
                }
            }
            dmw.add(offset as u64);
            dmw.finish();
        }
        self.dvm.append_from(&address_meta);
        self.dvm.write_long(start);
        self.dvm.write_long(self.dvd.buf().len() as u64 - start);
        let addr_start = self.dvd.buf().len() as u64;
        self.dvd.append_from(&address_buffer);
        self.dvm.write_long(addr_start);
        self.dvm
            .write_long(self.dvd.buf().len() as u64 - addr_start);
    }

    /// `.dvm` EOF marker + footers; the `(extension, bytes)` file images
    /// (extensions without the per-field suffix, which the caller appends).
    pub fn finish(mut self) -> Vec<SegmentFile> {
        self.dvm.write_int(u32::MAX); // writeInt(-1): EOF marker
        footer(&mut self.dvm);
        footer(&mut self.dvd);
        vec![
            (".dvd".to_string(), self.dvd.buf().to_vec()),
            (".dvm".to_string(), self.dvm.buf().to_vec()),
        ]
    }
}

/// A sparse column's doc presence, `IndexedDISI.writeBitSet`: 65536-doc blocks, each
/// `u16 block` + `u16 cardinality - 1` then either the set doc ids (sparse), a rank
/// table + bitmap (dense), or nothing (full); a final `NO_MORE_DOCS` block; then a
/// jump table of `(index, offset)` int pairs. Returns the jump-table entry count
/// (0 = no jump table). `docs` must be ascending and distinct.
pub fn write_indexed_disi(docs: impl Iterator<Item = u32>, out: &mut LuceneOut) -> u16 {
    let origo = out.buf().len();
    let mut jumps: Vec<(usize, usize)> = Vec::new();
    let mut total_cardinality = 0usize;
    let mut last_block = 0usize;
    let mut docs = docs.peekable();
    while let Some(&doc) = docs.peek() {
        let doc = usize::try_from(doc).unwrap_or(usize::MAX);
        let block = doc >> 16;
        let up_to = (doc | 0xFFFF) + 1;
        let mut buffer = [0u64; DISI_DENSE_BLOCK_LONGS];
        let mut block_cardinality = 0usize;
        while let Some(&d) = docs.peek() {
            let d = usize::try_from(d).unwrap_or(usize::MAX);
            if d >= up_to {
                break;
            }
            buffer[(d & 0xFFFF) >> 6] |= 1u64 << (d & 63);
            block_cardinality += 1;
            docs.next();
        }
        let offset = out.buf().len() - origo;
        add_jumps(&mut jumps, offset, total_cardinality, last_block, block + 1);
        last_block = block + 1;
        flush_disi_block(
            block,
            &buffer,
            block_cardinality,
            DISI_DENSE_RANK_POWER,
            out,
        );
        total_cardinality += block_cardinality;
    }
    let offset = out.buf().len() - origo;
    add_jumps(
        &mut jumps,
        offset,
        total_cardinality,
        last_block,
        last_block + 1,
    );
    // the sentinel block holds the single entry NO_MORE_DOCS & 0xFFFF
    let mut sentinel = [0u64; DISI_DENSE_BLOCK_LONGS];
    sentinel[DISI_DENSE_BLOCK_LONGS - 1] = 1u64 << 63;
    flush_disi_block(
        (i32::MAX as usize) >> 16,
        &sentinel,
        1,
        DISI_DENSE_RANK_POWER,
        out,
    );
    // a single real entry + NO_MORE_DOCS needs no jump table
    let block_count = if last_block + 1 == 2 {
        0
    } else {
        last_block + 1
    };
    for &(index, offset) in jumps.iter().take(block_count) {
        out.write_int(u32::try_from(index).unwrap_or(u32::MAX));
        out.write_int(u32::try_from(offset).unwrap_or(u32::MAX));
    }
    u16::try_from(block_count).unwrap_or(u16::MAX)
}

/// `IndexedDISI.addJumps`: blocks `[startBlock, endBlock)` all point at the block
/// stored at `offset` whose first index is `index`.
fn add_jumps(
    jumps: &mut Vec<(usize, usize)>,
    offset: usize,
    index: usize,
    start_block: usize,
    end_block: usize,
) {
    if jumps.len() < end_block {
        jumps.resize(end_block, (0, 0));
    }
    for entry in &mut jumps[start_block..end_block] {
        *entry = (index, offset);
    }
}

/// `IndexedDISI.flush`: one block's header and body.
fn flush_disi_block(
    block: usize,
    buffer: &[u64; DISI_DENSE_BLOCK_LONGS],
    cardinality: usize,
    dense_rank_power: u8,
    out: &mut LuceneOut,
) {
    out.write_short(u16::try_from(block).unwrap_or(u16::MAX));
    out.write_short(u16::try_from(cardinality - 1).unwrap_or(u16::MAX));
    if cardinality > DISI_MAX_ARRAY_LENGTH {
        if cardinality != DISI_BLOCK_SIZE {
            out.write_bytes(&create_rank(buffer, dense_rank_power));
        }
        for &word in buffer {
            out.write_long(word);
        }
    } else {
        for (word_index, &word) in buffer.iter().enumerate() {
            let mut rest = word;
            while rest != 0 {
                let bit = rest.trailing_zeros();
                out.write_short(u16::try_from(word_index * 64 + bit as usize).unwrap_or(u16::MAX));
                rest &= rest - 1;
            }
        }
    }
}

/// `IndexedDISI.createRank`: the number of set bits before every 2^power doc ids,
/// two bytes each (high byte first).
fn create_rank(buffer: &[u64; DISI_DENSE_BLOCK_LONGS], dense_rank_power: u8) -> Vec<u8> {
    let longs_per_rank = 1usize << (dense_rank_power - 6);
    let rank_mark = longs_per_rank - 1;
    let rank_index_shift = usize::from(dense_rank_power - 7);
    let mut rank = vec![0u8; DISI_DENSE_BLOCK_LONGS >> rank_index_shift];
    let mut bit_count = 0usize;
    for (word_index, &word) in buffer.iter().enumerate() {
        if word_index & rank_mark == 0 {
            let at = word_index >> rank_index_shift;
            rank[at] = (bit_count >> 8) as u8;
            rank[at + 1] = (bit_count & 0xFF) as u8;
        }
        bit_count += word.count_ones() as usize;
    }
    rank
}

/// Byte-wise common prefix length (`StringHelper.bytesDifference` for UTF-8 term
/// order).
pub fn prefix_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

pub const fn gcd_of(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `DirectWriter` bit writing into a fully sized buffer (LSB-first, Lucene order).
pub fn write_direct_bits(buf: &mut [u8], index: usize, bits: u32, value: u64) {
    let mut bitpos = index * bits as usize;
    let mut rest = value;
    let mut left = bits;
    while left > 0 {
        let at = bitpos / 8;
        let off = (bitpos % 8) as u32;
        let take = left.min(8 - off);
        let chunk = (rest & ((1u64 << take) - 1)) as u8;
        if let Some(slot) = buf.get_mut(at) {
            *slot |= chunk << off;
        }
        rest >>= take;
        bitpos += take as usize;
        left -= take;
    }
}

/// `DirectWriter.unsignedBitsRequired`: bits required rounded up to the widths
/// `DirectWriter` (and thus the dv readers) support.
pub fn direct_bits_required(values_span: u64) -> u32 {
    const SUPPORTED: [u32; 14] = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64];
    let raw = 64u32 - (values_span | 1).leading_zeros();
    SUPPORTED.iter().copied().find(|&b| b >= raw).unwrap_or(64)
}

/// `DirectWriter.paddingBytesNeeded`: reader alignment padding after the data.
pub const fn direct_padding(bits: u32) -> u32 {
    if bits > 32 {
        64 - bits
    } else if bits > 16 {
        32 - bits
    } else if bits > 8 {
        16 - bits
    } else {
        0
    }
}

/// `vint` bytes (our native convention, same as Lucene's writeVInt).
pub fn vint_bytes_u64(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while v & !0x7F != 0 {
        out.push(((v & 0x7F) | 0x80) as u8);
        v >>= 7;
    }
    out.push(v as u8);
    out
}

/// A `DirectMonotonicWriter` over raw byte buffers (meta stream + data stream).
pub struct DmwBytes<'a> {
    pub meta: &'a mut LuceneOut,
    pub data: &'a mut LuceneOut,
    pub values: Vec<i64>,
    pub block_shift: u32,
}

impl<'a> DmwBytes<'a> {
    fn new(
        meta: &'a mut LuceneOut,
        data: &'a mut LuceneOut,
        num_values: u64,
        block_shift: u32,
    ) -> Self {
        Self {
            meta,
            data,
            values: Vec::with_capacity(usize::try_from(num_values).unwrap_or(0)),
            block_shift,
        }
    }

    fn add(&mut self, v: u64) {
        self.values.push(v as i64);
    }

    fn finish(&mut self) {
        DirectMonotonic {
            values: std::mem::take(&mut self.values),
            block_shift: self.block_shift,
        }
        .write(self.meta, self.data);
    }
}
