//! Lucene90 stored fields (`.fdt`/`.fdx`/`.fdm`), norms (`.nvd`/`.nvm`) and
//! segment-info attributes.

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


/// `write_si` with a segment attributes map (the stored-format mode attribute is
/// required by Lucene's `Lucene90StoredFieldsFormat.fieldsReader`).
pub fn write_si_with_attributes(
dir: &Path,
name: &str,
id: &[u8; 16],
max_doc: u32,
files: &[String],
attributes: &[(String, String)],
) -> Result<()> {
    let mut out = LuceneOut::new();
    index_header(&mut out, "Lucene90SegmentInfo", 0, id, "");
    let (major, minor, bugfix) = LUCENE_VERSION;
    out.write_int(major);
    out.write_int(minor);
    out.write_int(bugfix);
    out.write_byte(1); // hasMinVersion
    out.write_int(major);
    out.write_int(minor);
    out.write_int(bugfix);
    out.write_int(max_doc);
    out.write_byte(0); // not a compound file
    out.write_byte(0); // hasBlocks: no
    write_map_of_strings(&mut out, &[]); // diagnostics: empty
    write_set_of_strings(&mut out, files);
    write_map_of_strings(&mut out, attributes);
    out.write_vint(0); // index sort: none
    out.footer();
    write_synced_lucene(&dir.join(format!("{name}.si")), out.buf())
}

/// The `.tmd` trailer: footer(.tip) + BE .tip length + footer(.tim) + BE .tim
/// length + footer(.tmd) — the blocktree writer's close sequence.
pub fn finish_terms_close(index_out: &mut LuceneOut, meta_out: &mut LuceneOut, tim: &[u8]) {
    index_out.footer();
    meta_out.write_long(u64::try_from(index_out.buf().len()).unwrap_or(u64::MAX));
    meta_out.write_long(u64::try_from(tim.len()).unwrap_or(u64::MAX));
    meta_out.footer();
}

/// The per-field postings group suffix the default codec derives for the first
/// `Lucene104` fields group (`PerFieldPostingsFormat.getSuffix`). Every segment's
/// fieldsConsumer starts its own group counter, so a single-format segment is
/// always group 0.
pub fn postings_suffix(group: u32) -> String {
    format!("Lucene104_{group}")
}

/// The per-field doc values group suffix (first `Lucene90` group).
pub fn dv_suffix(group: u32) -> String {
    format!("Lucene90_{group}")
}

/// Persists the terms-dictionary trio: `.tim` (block data), `.tip` (trie index),
/// `.tmd` (field metadata). All three carry the per-field postings suffix.
pub fn write_terms_files(
dir: &Path,
base: &str,
tim: &[u8],
index_out: &LuceneOut,
meta_out: &LuceneOut,
) -> Result<()> {
    write_synced_lucene(&dir.join(format!("{base}.tim")), tim)?;
    write_synced_lucene(&dir.join(format!("{base}.tip")), index_out.buf())?;
    write_synced_lucene(&dir.join(format!("{base}.tmd")), meta_out.buf())
}

/// Lucene90 norms: one quantized norm long per doc per field. Dense fields (every
/// doc carries a norm — the only shape this port writes) use the direct layout.
pub struct LuceneNormsWriter {
    pub nvd: LuceneOut,
    pub nvm: LuceneOut,
}

impl LuceneNormsWriter {
    pub fn new(id: &[u8; 16]) -> Self {
        let mut nvd = LuceneOut::new();
        index_header(&mut nvd, "Lucene90NormsData", NORMS_VERSION, id, "");
        let mut nvm = LuceneOut::new();
        index_header(&mut nvm, "Lucene90NormsMetadata", NORMS_VERSION, id, "");
        Self { nvd, nvm }
    }

    /// `addNormsField` (dense: numDocsWithValue == maxDoc). `norms` holds the
    /// `SmallFloat.intToByte4`-quantized byte per doc, in doc order.
    pub fn add_field(&mut self, field_number: u32, max_doc: u32, norms: &[u8]) {
        let values: Vec<i64> = norms.iter().map(|&b| i64::from(b)).collect();
        let min = values.iter().copied().min().unwrap_or(0);
        let max = values.iter().copied().max().unwrap_or(0);
        self.nvm.write_int(field_number);
        self.nvm.write_long(-1i64 as u64); // docsWithFieldOffset: dense
        self.nvm.write_long(0); // docsWithFieldLength
        self.nvm.write_short(u16::MAX - 1); // jumpTableEntryCount: -1 short
        self.nvm.write_byte(u8::MAX); // denseRankPower: -1 byte
        self.nvm.write_int(max_doc);
        let num_bytes = num_bytes_per_value(min, max);
        self.nvm.write_byte(num_bytes);
        if num_bytes == 0 {
            self.nvm.write_long(min as u64);
        } else {
            self.nvm
                .write_long(u64::try_from(self.nvd.buf().len()).unwrap_or(u64::MAX));
            for v in &values {
                match num_bytes {
                    1 => self.nvd.write_byte(*v as u8),
                    2 => self.nvd.write_short(*v as u16),
                    4 => self.nvd.write_int(*v as u32),
                    _ => self.nvd.write_long(*v as u64),
                }
            }
        }
    }

    pub fn close(mut self, dir: &Path, name: &str) -> Result<()> {
        self.nvm.write_int(u32::MAX); // writeInt(-1): EOF marker
        footer(&mut self.nvm);
        footer(&mut self.nvd);
        // norms are segment-level (not per-field dispatched): unsuffixed names
        write_synced_lucene(&dir.join(format!("{name}.nvd")), self.nvd.buf())?;
        write_synced_lucene(&dir.join(format!("{name}.nvm")), self.nvm.buf())?;
        Ok(())
    }
}

/// LZ4 for one stored-fields sub block: strips the trailing no-op literal token
/// (lit 0, no match part) our encoder emits when a match ends at the boundary —
/// Lucene's encoder never emits it and its reader decodes by production size,
/// so a kept token would start the next sub block one byte early.
pub fn compress_stored_block(input: &[u8]) -> Vec<u8> {
    let mut out = crate::codec::lz4::compress(input);
    // at most one trailing no-op token is ever emitted
    if out.len() > 1
        && out[out.len() - 1] == 0
        && crate::codec::lz4::decompress(&out[..out.len() - 1], input.len())
            .is_ok_and(|decoded| decoded == input)
    {
        out.pop();
    }
    out
}

/// `Lucene90NormsConsumer.numBytesPerValue`: width class of the value range.
pub fn num_bytes_per_value(min: i64, max: i64) -> u8 {
    if min >= max {
        0
    } else if min >= i64::from(i8::MIN) && max <= i64::from(i8::MAX) {
        1
    } else if min >= i64::from(i16::MIN) && max <= i64::from(i16::MAX) {
        2
    } else if min >= i64::from(i32::MIN) && max <= i64::from(i32::MAX) {
        4
    } else {
        8
    }
}

/// The on-disk files a docs-only Lucene104 segment references (incl. `.si`).
/// Postings/terms files carry the per-field suffix; stored/container files do not.
/// Which optional per-tier files a segment's file list carries.
#[allow(clippy::struct_excessive_bools)] // one flag per optional tier
#[derive(Clone, Copy, Default)]
pub struct SegmentFileFlags {
    pub positions: bool,
    pub offsets: bool,
    pub norms: bool,
    pub doc_values: bool,
    pub points: bool,
}

pub fn lucene_segment_files(
name: &str,
postings_suffix: &str,
flags: SegmentFileFlags,
) -> Vec<String> {
    let mut files: Vec<String> = [".si", ".fnm", ".fdt", ".fdx", ".fdm"]
        .iter()
        .map(|ext| format!("{name}{ext}"))
        .collect();
    let mut postings_exts = vec![".doc", ".psm", ".tim", ".tmd", ".tip"];
    if flags.positions {
        postings_exts.push(".pos");
        if flags.offsets {
            postings_exts.push(".pay");
        }
    }
    if flags.norms {
        // segment-level files: no postings suffix
        files.push(format!("{name}.nvd"));
        files.push(format!("{name}.nvm"));
    }
    if flags.doc_values {
        files.push(format!("{name}_{}.dvd", dv_suffix(0)));
        files.push(format!("{name}_{}.dvm", dv_suffix(0)));
    }
    if flags.points {
        // segment-level files: no postings suffix
        files.push(format!("{name}.kdd"));
        files.push(format!("{name}.kdm"));
        files.push(format!("{name}.kdi"));
    }
    for ext in postings_exts {
        files.push(format!("{name}_{postings_suffix}{ext}"));
    }
    files
}

/// `Lucene90StoredFieldsFormat.mode = BEST_SPEED` parameters (checked against the
/// sources): data codec `Lucene90StoredFieldsFastData` v1, LZ4, 81920-byte chunks,
/// at most 10 docs per chunk, fields-index block shift 10.
pub const STORED_DATA_CODEC: &str = "Lucene90StoredFieldsFastData";
pub const STORED_INDEX_CODEC: &str = "Lucene90FieldsIndex";
pub const STORED_META_VERSION: u32 = 1;
pub const STORED_INDEX_VERSION: u32 = 0;
pub const STORED_CHUNK_SIZE: u32 = 10 * 8 * 1024;
pub const STORED_MAX_DOCS_PER_CHUNK: u32 = 10;
pub const STORED_BLOCK_SHIFT: u32 = 10;
pub const NUM_SUB_BLOCKS: usize = 10;
pub const DICT_SIZE_FACTOR: usize = 2;
pub const LZ4_MAX_DISTANCE: usize = 1 << 16;

/// `StoredFieldsInts.writeInts` — the only shape this tier writes is all-equal
/// (empty docs), but the general body is implemented for #49's content tier.
pub fn write_stored_ints(values: &[i32], out: &mut LuceneOut) {
    let all_equal = values.iter().all(|v| *v == values[0]);
    if all_equal {
        out.write_byte(0);
        out.write_vint(u32::try_from(values[0]).unwrap_or(u32::MAX));
        return;
    }
    let mut max = 0u32;
    for v in values {
        max |= *v as u32;
    }
    // Full blocks interleave 8/16/32-bit lanes through BE longs (8/32/64 values
    // per long); the tail emits plain BE shorts/ints. Only widths 8/16/32 exist.
    let (width, lane_longs, lanes) = if max <= 0xFF {
        (8usize, 16usize, 8usize)
    } else if max <= 0xFFFF {
        (16usize, 32usize, 4usize)
    } else {
        (32usize, 64usize, 2usize)
    };
    out.write_byte(width as u8);
    let mut k = 0usize;
    while values.len() - k >= 128 {
        for i in 0..lane_longs {
            // lane j sits at bit offset 64 - (j+1)*width inside the BE long
            let mut l = 0u64;
            for j in 0..lanes {
                l |= (values[k + i + j * lane_longs] as u64) << (64 - (j + 1) * width);
            }
            out.write_long(l);
        }
        k += 128;
    }
    for v in &values[k..] {
        match width {
            8 => out.write_byte(*v as u8),
            16 => out.write_short(*v as u16),
            _ => out.write_int(*v as u32),
        }
    }
}

/// A `DirectMonotonicWriter` block set: monotonic values split into
/// `1 << block_shift` blocks, metas into one stream, packed data into another.
pub struct DirectMonotonic {
    pub values: Vec<i64>,
    pub block_shift: u32,
}

impl DirectMonotonic {
    // the float casts reproduce Java's (long)(avgInc * (long) i) semantics exactly
    #[allow(clippy::cast_precision_loss)]
    pub fn write(&self, meta: &mut LuceneOut, data: &mut LuceneOut) {
        if self.values.is_empty() {
            return;
        }
        // block data offsets are relative to the table's data base (the reader
        // slices the data stream at the pointer recorded in the .fdm)
        let base = data.buf().len();
        let block_size = 1usize << self.block_shift;
        for chunk in self.values.chunks(block_size) {
            let first = chunk[0];
            let last = chunk[chunk.len() - 1];
            let avg_inc = ((last - first) as f64 / usize::max(1, chunk.len() - 1) as f64) as f32;
            let mut adjusted: Vec<i64> = Vec::with_capacity(chunk.len());
            for (i, v) in chunk.iter().enumerate() {
                let expected = (avg_inc * (i as f32)) as i64;
                adjusted.push(v - expected);
            }
            let min = *adjusted.iter().min().unwrap_or(&0);
            let mut max_delta = 0i64;
            for a in &mut adjusted {
                *a -= min;
                max_delta |= *a;
            }
            meta.write_long(min as u64);
            meta.write_int(avg_inc.to_bits());
            meta.write_long(u64::try_from(data.buf().len() - base).unwrap_or(u64::MAX));
            if max_delta == 0 {
                meta.write_byte(0);
            } else {
                // DirectWriter only supports these widths; round up to the next
                const SUPPORTED: [u32; 14] = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64];
                let raw = 64u32 - (max_delta as u64 | 1).leading_zeros();
                let bits = SUPPORTED.iter().copied().find(|&b| b >= raw).unwrap_or(64);
                pack_direct(&adjusted, bits, data);
                meta.write_byte(bits as u8);
            }
        }
    }
}

/// `DirectWriter` packing: values LSB-first, `ceil(n * bits / 8)` data bytes plus
/// the reader's alignment padding (16/32/64-bit lanes).
pub fn pack_direct(values: &[i64], bits: u32, out: &mut LuceneOut) {
    if bits == 0 {
        return;
    }
    let total_bits = values.len() * bits as usize;
    let mut buf = vec![0u8; total_bits.div_ceil(8)];
    for (i, v) in values.iter().enumerate() {
        let mut uv = *v as u64;
        let mut bitpos = i * bits as usize;
        let mut left = bits;
        while left > 0 {
            let at = bitpos / 8;
            let off = (bitpos % 8) as u32;
            let take = left.min(8 - off);
            let chunk = (uv & ((1u64 << take) - 1)) as u8;
            buf[at] |= chunk << off;
            uv >>= take;
            bitpos += take as usize;
            left -= take;
        }
    }
    out.write_bytes(&buf);
    let padding = if bits > 32 {
        64 - bits
    } else if bits > 16 {
        32 - bits
    } else if bits > 8 {
        16 - bits
    } else {
        0
    };
    for _ in 0..padding {
        out.write_byte(0);
    }
}

/// Lucene90 stored fields for docs-only segments: empty `.fdt` chunks, the
/// three-stream `.fdx` index (chunk doc bases + chunk start pointers as
/// `DirectMonotonic` tables), and the `.fdm` meta stream that binds them.
///
/// Mirrors `Lucene90CompressingStoredFieldsWriter` + `FieldsIndexWriter`. The
/// temp `doc_ids`/`file_pointers` streams Lucene copies through are kept in
/// memory here (same values, no temp files).
pub struct LuceneStoredFieldsWriter {
    pub id: [u8; 16],
    pub fdt: LuceneOut,
    pub fdm: LuceneOut,
    /// (start pointer in .fdt, docs) per flushed chunk, in flush order.
    pub chunks: Vec<(u64, u32)>,
    pub buffered_docs: u32,
    pub doc_base: u32,
    pub num_chunks: u64,
    pub num_dirty_chunks: u64,
    pub num_dirty_docs: u64,
    /// The buffered chunk body (documents concatenated) and per-doc counters.
    pub buffered_body: Vec<u8>,
    pub num_stored_fields: Vec<i32>,
    pub end_offsets: Vec<i32>,
}

impl LuceneStoredFieldsWriter {
    pub fn new(name: &str, id: &[u8; 16]) -> Self {
        let _ = name;
        let mut fdt = LuceneOut::new();
        index_header(&mut fdt, STORED_DATA_CODEC, STORED_META_VERSION, id, "");
        let mut fdm = LuceneOut::new();
        index_header(
            &mut fdm,
            &format!("{STORED_INDEX_CODEC}Meta"),
            STORED_META_VERSION,
            id,
            "",
        );
        fdm.write_vint(STORED_CHUNK_SIZE);
        Self {
            id: *id,
            fdt,
            fdm,
            chunks: Vec::new(),
            buffered_docs: 0,
            doc_base: 0,
            num_chunks: 0,
            num_dirty_chunks: 0,
            num_dirty_docs: 0,
            buffered_body: Vec::new(),
            num_stored_fields: Vec::new(),
            end_offsets: Vec::new(),
        }
    }

    /// `startDocument` for a doc with no stored fields.
    pub fn start_empty_document(&mut self) {
        self.start_document();
        self.finish_document();
    }

    /// `startDocument`: begins buffering one stored document.
    pub fn start_document(&mut self) {
        self.num_stored_fields.push(0);
    }

    /// `writeField` for a raw value blob (already type-tagged by the caller).
    pub fn write_field(&mut self, bytes: &[u8]) {
        *self.num_stored_fields.last_mut().unwrap_or(&mut 0) += 1;
        self.buffered_body.extend_from_slice(bytes);
    }

    /// `finishDocument`: closes the buffered doc; flushes at chunk boundaries.
    pub fn finish_document(&mut self) {
        let doc_bytes = self.buffered_body.len();
        self.end_offsets
            .push(i32::try_from(doc_bytes).unwrap_or(i32::MAX));
        self.buffered_docs += 1;
        if self.buffered_docs >= STORED_MAX_DOCS_PER_CHUNK {
            self.flush(false);
        }
    }

    /// `flush(force)`: chunk header + stored-fields counts + lengths + LZ4 body.
    /// The sliced path (bodies ≥ 2× chunk size) is never produced by this port.
    fn flush(&mut self, force: bool) {
        self.num_chunks += 1;
        if force {
            self.num_dirty_chunks += 1;
            self.num_dirty_docs += u64::from(self.buffered_docs);
        }
        self.chunks.push((
            u64::try_from(self.fdt.buf().len()).unwrap_or(u64::MAX),
            self.buffered_docs,
        ));
        let dirty_bit = u32::from(force) << 1;
        self.fdt.write_vint(self.doc_base);
        self.fdt.write_vint(self.buffered_docs << 2 | dirty_bit);
        let lengths: Vec<i32> = self
            .end_offsets
            .iter()
            .scan(0i32, |prev, &end| {
                let delta = end - *prev;
                *prev = end;
                Some(delta)
            })
            .collect();
        write_stored_ints(&self.num_stored_fields, &mut self.fdt);
        write_stored_ints(&lengths, &mut self.fdt);
        // LZ4WithPresetDictCompressionMode framing: [vint dictLen][vint blockLen]
        // [vint compressedLen per sub block][LZ4 streams]. Sub blocks compress
        // standalone (their match offsets stay inside the block), which decodes
        // identically to Lucene's dictionary-seeded variant.
        let len = self.buffered_body.len();
        let dict_len = usize::min(LZ4_MAX_DISTANCE, len / (NUM_SUB_BLOCKS * DICT_SIZE_FACTOR));
        let block_len = (len - dict_len).div_ceil(NUM_SUB_BLOCKS);
        self.fdt
            .write_vint(u32::try_from(dict_len).unwrap_or(u32::MAX));
        self.fdt
            .write_vint(u32::try_from(block_len).unwrap_or(u32::MAX));
        let mut streams = compress_stored_block(&self.buffered_body[..dict_len]);
        self.fdt
            .write_vint(u32::try_from(streams.len()).unwrap_or(u32::MAX));
        let mut at = dict_len;
        while at < len {
            let l = usize::min(block_len, len - at);
            let sub = compress_stored_block(&self.buffered_body[at..at + l]);
            self.fdt
                .write_vint(u32::try_from(sub.len()).unwrap_or(u32::MAX));
            streams.extend_from_slice(&sub);
            at += l;
        }
        self.fdt.write_bytes(&streams);
        self.doc_base += self.buffered_docs;
        self.buffered_docs = 0;
        self.buffered_body.clear();
        self.num_stored_fields.clear();
        self.end_offsets.clear();
    }

    /// `finish` + both closes: builds `.fdx`, finishes `.fdm`, footers, writes all
    /// three files.
    pub fn close(mut self, dir: &Path, name: &str) -> Result<()> {
        if self.buffered_docs > 0 {
            self.flush(true);
        }
        let num_docs = self.doc_base;
        let max_pointer = u64::try_from(self.fdt.buf().len()).unwrap_or(u64::MAX);

        // FieldsIndexWriter.finish: .fdx header, then the two monotonic tables.
        let mut fdx = LuceneOut::new();
        index_header(
            &mut fdx,
            &format!("{STORED_INDEX_CODEC}Idx"),
            STORED_INDEX_VERSION,
            &self.id,
            "",
        );
        self.fdm.write_int(num_docs);
        self.fdm.write_int(STORED_BLOCK_SHIFT);
        self.fdm
            .write_int(u32::try_from(self.chunks.len() + 1).unwrap_or(u32::MAX));
        self.fdm
            .write_long(u64::try_from(fdx.buf().len()).unwrap_or(u64::MAX));
        let mut docs_values = Vec::with_capacity(self.chunks.len() + 1);
        let mut doc = 0i64;
        docs_values.push(doc);
        for (_, chunk_docs) in &self.chunks {
            doc += i64::from(*chunk_docs);
            docs_values.push(doc);
        }
        DirectMonotonic {
            values: docs_values,
            block_shift: STORED_BLOCK_SHIFT,
        }
        .write(&mut self.fdm, &mut fdx);
        self.fdm
            .write_long(u64::try_from(fdx.buf().len()).unwrap_or(u64::MAX));
        let mut fp_values: Vec<i64> = self
            .chunks
            .iter()
            .map(|(fp, _)| i64::try_from(*fp).unwrap_or(i64::MAX))
            .collect();
        fp_values.push(i64::try_from(max_pointer).unwrap_or(i64::MAX));
        DirectMonotonic {
            values: fp_values,
            block_shift: STORED_BLOCK_SHIFT,
        }
        .write(&mut self.fdm, &mut fdx);
        self.fdm
            .write_long(u64::try_from(fdx.buf().len()).unwrap_or(u64::MAX));
        self.fdm.write_long(max_pointer);
        fdx.footer();

        // back in Lucene90CompressingStoredFieldsWriter.finish
        self.fdm.write_vlong(self.num_chunks);
        self.fdm.write_vlong(self.num_dirty_chunks);
        self.fdm.write_vlong(self.num_dirty_docs);
        self.fdm.footer();
        self.fdt.footer();

        write_synced_lucene(&dir.join(format!("{name}.fdx")), fdx.buf())?;
        write_synced_lucene(&dir.join(format!("{name}.fdm")), self.fdm.buf())?;
        write_synced_lucene(&dir.join(format!("{name}.fdt")), self.fdt.buf())?;
        Ok(())
    }
}

