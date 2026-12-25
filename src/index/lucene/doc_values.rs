//! Lucene90 doc values (`.dvd`/`.dvm`): numeric, sorted, binary columns.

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
pub const DV_SORTED_TYPE: u8 = 2;
pub const DV_BINARY_TYPE: u8 = 1;

/// Lucene90 doc values for the dense single-valued fields this port writes.
/// Numeric values use the DELTA single-block strategy (always valid; blocks are
/// only a space optimization); sorted fields append the LZ4-compressed terms
/// dict and the reverse index per `Lucene90DocValuesConsumer`.
pub struct LuceneDocValuesWriter {
    pub dvd: LuceneOut,
    pub dvm: LuceneOut,
}

impl LuceneDocValuesWriter {
    pub fn new(id: &[u8; 16]) -> Self {
        let suffix = &dv_suffix(0);
        let mut dvd = LuceneOut::new();
        index_header(&mut dvd, DV_DATA_CODEC, DV_VERSION, id, suffix);
        let mut dvm = LuceneOut::new();
        index_header(&mut dvm, DV_META_CODEC, DV_VERSION, id, suffix);
        Self { dvd, dvm }
    }

    /// `writeValues` (numeric path): dense marker, DELTA single-block over
    /// `(v - min) / gcd` packed with `DirectWriter`. `values` covers every doc.
    pub fn numeric(&mut self, field_number: u32, values: &[i64]) {
        let min = *values.iter().min().unwrap_or(&0);
        let max = *values.iter().max().unwrap_or(&0);
        let first = values.first().copied().unwrap_or(0);
        let mut gcd: u64 = 0;
        for v in values {
            if gcd == 1 {
                break;
            }
            let diff = v.wrapping_sub(first);
            if diff.unsigned_abs() > u64::try_from(i64::MAX).unwrap_or(u64::MAX) / 2 {
                gcd = 1;
            } else {
                gcd = gcd_of(gcd, diff.unsigned_abs());
            }
        }
        let gcd = gcd.max(1);
        let span = (max.wrapping_sub(min) as u64) / gcd;
        let bits = direct_bits_required(span);
        self.dvm.write_int(field_number);
        self.dvm.write_byte(DV_NUMERIC_TYPE);
        // dense: every doc has a value
        self.dvm.write_long(-1i64 as u64);
        self.dvm.write_long(0);
        self.dvm.write_short(u16::MAX - 1); // -1
        self.dvm.write_byte(u8::MAX); // -1
        self.dvm.write_long(values.len() as u64);
        self.dvm.write_int(u32::MAX); // tableSize: -1 (no table)
        self.dvm.write_byte(bits as u8);
        self.dvm.write_long(min as u64);
        self.dvm.write_long(gcd);
        let start_offset = self.dvd.buf().len() as u64;
        self.dvm.write_long(start_offset);
        // single-block DELTA data
        let total_bits = values.len() * bits as usize;
        let mut data = vec![0u8; total_bits.div_ceil(8)];
        for (i, v) in values.iter().enumerate() {
            let packed = (v.wrapping_sub(min) as u64) / gcd;
            write_direct_bits(&mut data, i, bits, packed);
        }
        self.dvd.write_bytes(&data);
        let padding = direct_padding(bits);
        for _ in 0..padding {
            self.dvd.write_byte(0);
        }
        self.dvm
            .write_long(self.dvd.buf().len() as u64 - start_offset);
        self.dvm.write_long(-1i64 as u64); // jumpTableOffset
    }

    /// `doAddSortedField` + `addTermsDict` + `writeTermsIndex`: DELTA ords,
    /// LZ4-compressed 64-term blocks with prefix-coded suffixes, reverse index.
    pub fn sorted(&mut self, field_number: u32, ords: &[u32], terms: &[Vec<u8>]) {
        // numeric ords entry
        let min_ord = *ords.iter().min().unwrap_or(&0);
        let max_ord = *ords.iter().max().unwrap_or(&0);
        let bits = direct_bits_required(u64::from(max_ord - min_ord));
        self.dvm.write_int(field_number);
        self.dvm.write_byte(DV_SORTED_TYPE);
        self.dvm.write_long(-1i64 as u64);
        self.dvm.write_long(0);
        self.dvm.write_short(u16::MAX - 1);
        self.dvm.write_byte(u8::MAX);
        self.dvm.write_long(ords.len() as u64);
        self.dvm.write_int(u32::MAX);
        self.dvm.write_byte(bits as u8);
        self.dvm.write_long(u64::from(min_ord));
        self.dvm.write_long(1);
        let start_offset = self.dvd.buf().len() as u64;
        self.dvm.write_long(start_offset);
        let total_bits = ords.len() * bits as usize;
        let mut data = vec![0u8; total_bits.div_ceil(8)];
        for (i, ord) in ords.iter().enumerate() {
            write_direct_bits(&mut data, i, bits, u64::from(ord - min_ord));
        }
        self.dvd.write_bytes(&data);
        let padding = direct_padding(bits);
        for _ in 0..padding {
            self.dvd.write_byte(0);
        }
        self.dvm
            .write_long(self.dvd.buf().len() as u64 - start_offset);
        self.dvm.write_long(-1i64 as u64);

        self.add_terms_dict(terms);
    }

    /// `addTermsDict`: LZ4-with-dictionary compressed 64-term blocks, block
    /// addresses via `DirectMonotonic`, then the reverse index (groups of 1024).
    fn add_terms_dict(&mut self, terms: &[Vec<u8>]) {
        let size = terms.len();
        self.dvm.write_vlong(size as u64);
        self.dvm.write_int(DV_DIRECT_MONOTONIC_BLOCK_SHIFT);

        // term blocks into .dvd, block addresses buffered then appended
        let start = self.dvd.buf().len() as u64;
        let mut address_buffer = LuceneOut::new();
        let num_blocks = size.div_ceil(DV_TERMS_DICT_BLOCK_SIZE);
        let mut address_meta = LuceneOut::new();
        {
            let mut dmw = DmwBytes::new(
                &mut address_meta,
                &mut address_buffer,
                num_blocks as u64,
                DV_DIRECT_MONOTONIC_BLOCK_SHIFT,
            );
            let mut previous: &[u8] = &[];
            let mut block_open = false;
            let mut block_body: Vec<u8> = Vec::new();
            let mut block_first_len = 0usize;
            for (ord, term) in terms.iter().enumerate() {
                if ord % DV_TERMS_DICT_BLOCK_SIZE == 0 {
                    if block_open {
                        // flush the closed block: [vint suffixLen][LZ4 of the
                        // suffixes]; the dict term is already in the stream and
                        // not counted
                        let suffix_len = block_body.len() - block_first_len;
                        if suffix_len > 0 {
                            let compressed = compress_stored_block(&block_body[block_first_len..]);
                            self.dvd
                                .write_vint(u32::try_from(suffix_len).unwrap_or(u32::MAX));
                            self.dvd.write_bytes(&compressed);
                        }
                        block_body = Vec::new();
                    }
                    dmw.add(self.dvd.buf().len() as u64 - start);
                    self.dvd
                        .write_vint(u32::try_from(term.len()).unwrap_or(u32::MAX));
                    self.dvd.write_bytes(term);
                    block_first_len = term.len();
                    block_body.extend_from_slice(term);
                    block_open = true;
                } else {
                    let prefix = prefix_len(previous, term);
                    let suffix = term.len() - prefix;
                    block_body.push(
                        u8::try_from(prefix.min(15)).unwrap_or(15)
                            | u8::try_from(suffix.saturating_sub(1).min(15)).unwrap_or(15) << 4,
                    );
                    if prefix >= 15 {
                        block_body.extend_from_slice(&vint_bytes_u64(
                            u64::try_from(prefix - 15).unwrap_or(0),
                        ));
                    }
                    if suffix >= 16 {
                        block_body.extend_from_slice(&vint_bytes_u64(
                            u64::try_from(suffix - 16).unwrap_or(0),
                        ));
                    }
                    block_body.extend_from_slice(&term[prefix..]);
                }
                previous = term;
            }
            if block_open && block_body.len() > block_first_len {
                let suffix_len = block_body.len() - block_first_len;
                let compressed = compress_stored_block(&block_body[block_first_len..]);
                self.dvd
                    .write_vint(u32::try_from(suffix_len).unwrap_or(u32::MAX));
                self.dvd.write_bytes(&compressed);
            }
            dmw.finish();
        }
        // the DMW metas belong in the .dvm before maxLength (written during add/finish)
        self.dvm.append_from(&address_meta);
        let max_length = terms.iter().map(Vec::len).max().unwrap_or(0);
        let max_block_length = terms
            .chunks(DV_TERMS_DICT_BLOCK_SIZE)
            .map(|c| c.iter().map(Vec::len).sum::<usize>())
            .max()
            .unwrap_or(0);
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

    /// `writeTermsIndex`: groups of 1024 terms, each group carrying the sort-key
    /// prefix bytes of its first term, addressed by `DirectMonotonic`.
    fn write_reverse_index(&mut self, terms: &[Vec<u8>]) {
        self.dvm.write_int(DV_REVERSE_INDEX_SHIFT);
        let start = self.dvd.buf().len() as u64;
        let group_size = 1usize << DV_REVERSE_INDEX_SHIFT;
        let num_blocks = 1 + terms.len().div_ceil(group_size);
        let mut address_meta = LuceneOut::new();
        let mut address_buffer = LuceneOut::new();
        {
            let mut dmw = DmwBytes::new(
                &mut address_meta,
                &mut address_buffer,
                num_blocks as u64,
                DV_DIRECT_MONOTONIC_BLOCK_SHIFT,
            );
            let mut offset = 0usize;
            let mut previous: &[u8] = &[];
            for (ord, term) in terms.iter().enumerate() {
                if ord % group_size == 0 {
                    dmw.add(offset as u64);
                    let sort_key_len = if ord == 0 {
                        0
                    } else {
                        prefix_len(previous, term)
                    };
                    offset += sort_key_len;
                    self.dvd.write_bytes(&term[..sort_key_len]);
                }
                if ord % group_size == group_size - 1 {
                    previous = term;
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
        let _ = &mut address_meta;
    }

    /// `addBinaryField` (dense single-valued): raw concatenation + per-doc
    /// addresses via `DirectMonotonic` when lengths vary.
    pub fn binary(&mut self, field_number: u32, values: &[Vec<u8>]) {
        self.dvm.write_int(field_number);
        self.dvm.write_byte(DV_BINARY_TYPE);
        let start = self.dvd.buf().len() as u64;
        self.dvm.write_long(start);
        for v in values {
            self.dvd.write_bytes(v);
        }
        self.dvm.write_long(self.dvd.buf().len() as u64 - start);
        // dense quad
        self.dvm.write_long(-1i64 as u64);
        self.dvm.write_long(0);
        self.dvm.write_short(u16::MAX - 1);
        self.dvm.write_byte(u8::MAX);
        self.dvm
            .write_int(u32::try_from(values.len()).unwrap_or(u32::MAX));
        let min_len = values.iter().map(Vec::len).min().unwrap_or(0);
        let max_len = values.iter().map(Vec::len).max().unwrap_or(0);
        self.dvm
            .write_int(u32::try_from(min_len).unwrap_or(u32::MAX));
        self.dvm
            .write_int(u32::try_from(max_len).unwrap_or(u32::MAX));
        if max_len > min_len {
            let addr_start = self.dvd.buf().len() as u64;
            self.dvm.write_long(addr_start);
            self.dvm.write_vint(DV_DIRECT_MONOTONIC_BLOCK_SHIFT);
            let mut address_meta = LuceneOut::new();
            let mut address_buffer = LuceneOut::new();
            {
                let mut dmw = DmwBytes::new(
                    &mut address_meta,
                    &mut address_buffer,
                    u64::try_from(values.len() + 1).unwrap_or(u64::MAX),
                    DV_DIRECT_MONOTONIC_BLOCK_SHIFT,
                );
                let mut addr = 0u64;
                dmw.add(addr);
                for v in values {
                    addr += v.len() as u64;
                    dmw.add(addr);
                }
                dmw.finish();
            }
            self.dvm.append_from(&address_meta);
            self.dvm
                .write_long(self.dvd.buf().len() as u64 - addr_start);
            let data_start = self.dvd.buf().len() as u64;
            self.dvd.append_from(&address_buffer);
            self.dvm.write_long(data_start);
            self.dvm
                .write_long(self.dvd.buf().len() as u64 - data_start);
        }
    }

    /// `.dvm` EOF marker + footer, `.dvd` footer; writes both files.
    pub fn close(mut self, dir: &Path, name: &str, suffix: &str) -> Result<()> {
        self.dvm.write_int(u32::MAX); // writeInt(-1): EOF marker
        footer(&mut self.dvm);
        footer(&mut self.dvd);
        write_synced_lucene(&dir.join(format!("{name}_{suffix}.dvd")), self.dvd.buf())?;
        write_synced_lucene(&dir.join(format!("{name}_{suffix}.dvm")), self.dvm.buf())?;
        Ok(())
    }
}

/// Byte-wise common prefix length (the ASCII-safe stand-in for
/// `StringHelper::sortKeyLength`; differs only for non-UTF8-order byte sequences).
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
        buf[at] |= chunk << off;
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

