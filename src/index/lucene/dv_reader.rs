//! Lucene90 doc values reader (`.dvd` data + `.dvm` meta; the `IndexedDISI` presence
//! regions come from `.dvp` when present, else inline in `.dvd`) and Lucene90 norms
//! (`.nvd`/`.nvm`).
//!
//! Everything materializes into per-document [`SortValue`] columns at open: numeric
//! values (single packed block, table, or per-16 delta blocks behind the jump
//! table), binary (fixed-length or DirectMonotonic-addressed), and the sorted kinds
//! (LZ4 term-dict blocks + ord/addresses tables), so the search stack's column API
//! works unchanged over either format.

#![allow(unsafe_code)]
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
use crate::codec::lz4;
use crate::codec::store::In;
use crate::document::DocValuesType;
use crate::error::{Result, corrupt};
use crate::index::doc_values::{Columns, SortValue};
use memmap2::Mmap;
use std::collections::HashMap;

fn read_int_le(i: &mut In<'_>) -> i32 {
    let b = i.data.get(i.pos..i.pos + 4).unwrap_or(&[]);
    i.pos += 4;
    i32::from_le_bytes(<[u8; 4]>::try_from(b).unwrap_or([0; 4]))
}

fn read_long_le(i: &mut In<'_>) -> u64 {
    let b = i.data.get(i.pos..i.pos + 8).unwrap_or(&[]);
    i.pos += 8;
    u64::from_le_bytes(<[u8; 8]>::try_from(b).unwrap_or([0; 8]))
}

fn read_short_le(i: &mut In<'_>) -> u16 {
    let b = i.data.get(i.pos..i.pos + 2).unwrap_or(&[]);
    i.pos += 2;
    u16::from_le_bytes(<[u8; 2]>::try_from(b).unwrap_or([0; 2]))
}

const DISI_BLOCK_SIZE: usize = 65536;
const DISI_MAX_ARRAY_LENGTH: usize = (1 << 12) - 1;
const DISI_SENTINEL_BLOCK: usize = (i32::MAX as usize) >> 16;
const DISI_DENSE_RANK_POWER: u8 = 9;
const NUMERIC_BLOCK_SIZE: usize = 16;
const TERMS_DICT_BLOCK_SIZE: usize = 64;
const DIRECT_MONOTONIC_BLOCK_SHIFT: u32 = 16;
const REVERSE_INDEX_SHIFT: u32 = 10;
/// Per-block `DirectMonotonic` meta record: long min, int avg bits, long offset,
/// byte bits.
const DM_META_BYTES: usize = 21;

/// LSB-first `DirectWriter` bit reads.
pub fn read_direct_bits(data: &[u8], start: usize, index: usize, bits: u32) -> Result<u64> {
    let mut value = 0u64;
    let mut bitpos = start * 8 + index * bits as usize;
    let mut left = bits;
    let mut shift = 0u32;
    while left > 0 {
        let byte = *data
            .get(bitpos / 8)
            .ok_or_else(|| corrupt(".dvd: truncated packed data"))?;
        let off = (bitpos % 8) as u32;
        let take = left.min(8 - off);
        value |= u64::from((byte >> off) & ((1u16 << take) - 1) as u8) << shift;
        shift += take;
        bitpos += take as usize;
        left -= take;
    }
    Ok(value)
}

/// The doc ids of an `IndexedDISI` region (`.dvp` when present, else `.dvd` inline).
///
/// # Errors
/// On malformed regions.
fn disi_docs(region: &[u8], offset: usize, length: usize) -> Result<Vec<u32>> {
    let mut at = offset;
    let end = at.saturating_add(length);
    let mut docs: Vec<u32> = Vec::new();
    loop {
        if at + 4 > end {
            return Err(corrupt(".dvm: disi region exhausted"));
        }
        let block = u16::from_le_bytes([region[at], region[at + 1]]) as usize;
        let cardinality = u16::from_le_bytes([region[at + 2], region[at + 3]]) as usize + 1;
        at += 4;
        if block == DISI_SENTINEL_BLOCK && cardinality == 1 {
            break; // NO_MORE_DOCS sentinel
        }
        if cardinality == DISI_BLOCK_SIZE {
            docs.extend(((block << 16)..(block << 16) + DISI_BLOCK_SIZE).map(|d| d as u32));
        } else if cardinality <= DISI_MAX_ARRAY_LENGTH {
            for _ in 0..cardinality {
                let id = u16::from_le_bytes(
                    <[u8; 2]>::try_from(
                        region
                            .get(at..at + 2)
                            .ok_or_else(|| corrupt(".dvm: truncated disi"))?,
                    )
                    .map_err(|_| corrupt(".dvm: truncated disi"))?,
                ) as usize;
                at += 2;
                docs.push(((block << 16) + id) as u32);
            }
        } else {
            // dense: rank table (power 9) then 1024 little-endian longs
            let rank_len = (DISI_BLOCK_SIZE / 64) >> (u32::from(DISI_DENSE_RANK_POWER) - 7);
            at += rank_len;
            for w in 0..DISI_BLOCK_SIZE / 64 {
                let word = u64::from_le_bytes(
                    <[u8; 8]>::try_from(
                        region
                            .get(at..at + 8)
                            .ok_or_else(|| corrupt(".dvm: disi"))?,
                    )
                    .map_err(|_| corrupt(".dvm: disi"))?,
                );
                at += 8;
                let mut rest = word;
                while rest != 0 {
                    let bit = rest.trailing_zeros();
                    docs.push(((block << 16) + (w * 64 + bit as usize)) as u32);
                    rest &= rest - 1;
                }
            }
        }
    }
    Ok(docs)
}

/// `DirectMonotonic` decode: `count` values over `shift`-sized blocks, the packed
/// data at `base` in `data` (meta offsets are relative to that base).
struct MonoReader {
    mins: Vec<i64>,
    avgs: Vec<f32>,
    offsets: Vec<u64>,
    bits: Vec<u8>,
    shift: u32,
}

impl MonoReader {
    /// Parses `count` values' metas from the meta stream.
    ///
    /// # Errors
    /// On truncated metas.
    fn parse(meta: &mut In<'_>, count: usize, shift: u32) -> Result<Self> {
        let blocks = count.div_ceil(1usize << shift);
        let mut me = Self {
            mins: Vec::with_capacity(blocks),
            avgs: Vec::with_capacity(blocks),
            offsets: Vec::with_capacity(blocks),
            bits: Vec::with_capacity(blocks),
            shift,
        };
        for _ in 0..blocks {
            me.mins.push(i64::from_le_bytes(
                <[u8; 8]>::try_from(take_bytes(meta, 8)?).map_err(|_| corrupt(".dvm: meta"))?,
            ));
            me.avgs.push(f32::from_bits(u32::from_le_bytes(
                <[u8; 4]>::try_from(take_bytes(meta, 4)?).map_err(|_| corrupt(".dvm: meta"))?,
            )));
            me.offsets.push(u64::from_le_bytes(
                <[u8; 8]>::try_from(take_bytes(meta, 8)?).map_err(|_| corrupt(".dvm: meta"))?,
            ));
            me.bits.push(meta.read_byte());
        }
        Ok(me)
    }

    /// The value at `index`.
    ///
    /// # Errors
    /// On truncated packed data.
    fn get(&self, index: usize, data: &[u8], base: usize) -> Result<i64> {
        let block = index >> self.shift;
        let in_block = index & ((1usize << self.shift) - 1);
        let bits = u32::from(self.bits[block]);
        // Java evaluates (long) (avgs[block] * blockIndex) in f32
        #[allow(clippy::cast_precision_loss)]
        let expected = self.mins[block] + (self.avgs[block] * in_block as f32) as i64;
        if bits == 0 {
            return Ok(expected);
        }
        let start = base + usize::try_from(self.offsets[block]).unwrap_or(0);
        Ok(expected + read_direct_bits(data, start, in_block, bits)? as i64)
    }
}

/// The decoded doc values and norms of one segment.
pub struct LuceneDvReader {
    pub columns: Columns,
    pub norms: HashMap<u32, Vec<u8>>,
}

impl LuceneDvReader {
    /// Opens `.dvm`/`.dvd` (+ `.dvp`) and `.nvd`/`.nvm`, materializing every column.
    ///
    /// # Errors
    /// On malformed files.
    pub fn open(
        files: &super::reader::SegmentFiles,
        id: &[u8; 16],
        suffix: &str,
        fields: &crate::index::field_infos::FieldInfos,
        max_doc: u32,
    ) -> Result<Self> {
        // norms live beside the doc values (.nvm/.nvd) but exist without them
        let norms = Self::read_norms(files, id, max_doc)?;
        let Some(dvm_bytes) = files.read_opt(&format!("_{suffix}.dvm"))? else {
            // segments without doc values carry no dv files at all; fields that
            // DECLARE doc values without them are corruption
            if fields.iter().any(|f| f.doc_values.is_some()) {
                return Err(corrupt(
                    ".dvm: fields declare doc values but the file is missing",
                ));
            }
            return Ok(Self {
                columns: Columns::new(),
                norms,
            });
        };
        let dvd = files.mmap(&format!("_{suffix}.dvd"))?;
        let dvp = files.mmap_opt(&format!("_{suffix}.dvp"))?;
        verify_lucene_footer(&dvm_bytes, ".dvm")?;
        verify_lucene_footer(&dvd, ".dvd")?;
        let (codec, _, header_id, _, start) = parse_index_header(&dvm_bytes, ".dvm")?;
        if codec != DV_META_CODEC {
            return Err(corrupt(format!(".dvm: unsupported {codec}")));
        }
        if &header_id != id {
            return Err(corrupt(".dvm: segment id mismatch"));
        }
        let mut meta = In::new(&dvm_bytes, start);
        let dvd_view: &[u8] = &dvd;
        let disi_data: Option<&Mmap> = dvp.as_ref();
        let mut columns = Columns::new();
        loop {
            let number = read_int_le(&mut meta) as u32;
            if number == u32::MAX {
                break; // EOF marker
            }
            let kind_byte = meta.read_byte();
            let info = fields
                .by_number(number)
                .ok_or_else(|| corrupt(".dvm: unknown field number"))?;
            let max = max_doc as usize;
            let column = match kind_byte {
                0 => Self::column_i64(
                    Self::numeric_entry(&mut meta, dvd_view, disi_data, max_doc, false)?,
                    info,
                    max,
                ),
                1 => Self::binary_entry(&mut meta, dvd_view, disi_data, max_doc, max)?,
                2 | 3 => {
                    let multi = kind_byte == 3 && meta.read_byte() == 1;
                    let ords = Self::numeric_entry(&mut meta, dvd_view, disi_data, max_doc, multi)?;
                    let terms = Self::terms_dict(&mut meta, dvd_view)?;
                    let keyword = info.doc_values == Some(DocValuesType::Keyword);
                    let mut column = vec![Vec::new(); max];
                    for (doc, ords) in ords {
                        let at = usize::try_from(doc).unwrap_or(usize::MAX);
                        if at >= max {
                            continue;
                        }
                        column[at] = ords
                            .iter()
                            .map(|&ord| {
                                let term = terms
                                    .get(usize::try_from(ord).unwrap_or(usize::MAX))
                                    .cloned()
                                    .unwrap_or_default();
                                if keyword {
                                    SortValue::Keyword(String::from_utf8_lossy(&term).into_owned())
                                } else {
                                    SortValue::Binary(term)
                                }
                            })
                            .collect();
                    }
                    column
                }
                // SORTED_NUMERIC — the f64 attribute applies to multi-valued
                // columns exactly as it does to single-valued ones
                4 => Self::column_i64(
                    Self::numeric_entry(&mut meta, dvd_view, disi_data, max_doc, true)?,
                    info,
                    max,
                ),
                v => return Err(corrupt(format!(".dvm: bad entry type {v}"))),
            };
            columns.insert(number, column);
        }
        Ok(Self { columns, norms })
    }

    /// The field's norms: one quantized byte per document.
    #[must_use]
    pub fn norms(&self, number: u32) -> Option<&[u8]> {
        self.norms.get(&number).map(Vec::as_slice)
    }

    /// The shared numeric entry: presence quad, numValues, table/bits/min/gcd, and
    /// the packed values — one per document, or per-document counts from an
    /// addresses table when `multi` and the value count exceeds the doc count.
    /// Values decode as `min + packed * gcd`, table lookups when tabulated.
    ///
    /// # Errors
    /// On malformed files.
    fn numeric_entry(
        meta: &mut In<'_>,
        data: &[u8],
        disi: Option<&Mmap>,
        max_doc: u32,
        multi: bool,
    ) -> Result<Vec<(u32, Vec<i64>)>> {
        let docs = Self::docs_of(meta, disi, data, max_doc)?;
        let num_values = meta.read_long();
        let table_size = i64::from(read_int_le(meta));
        let table = if table_size > 0 && table_size <= 256 {
            let mut t = Vec::with_capacity(table_size as usize);
            for _ in 0..table_size {
                t.push(i64::from_le_bytes(
                    <[u8; 8]>::try_from(take_bytes(meta, 8)?)
                        .map_err(|_| corrupt(".dvm: table"))?,
                ));
            }
            Some(t)
        } else {
            None
        };
        let bits = u32::from(meta.read_byte());
        let min = meta.read_long() as i64;
        let gcd = meta.read_long();
        let values_offset = meta.read_long() as usize;
        let values_length = meta.read_long() as usize;
        let jump_table_offset = meta.read_long() as i64;
        let _ = values_length;
        // the multi layout always carries numDocsWithField after the value
        // entry; the address table follows only when documents have >1 value
        let addresses = if multi {
            let num_docs_with_field = read_int_le(meta) as usize;
            if num_values > num_docs_with_field as u64 {
                let addr_start = meta.read_long() as usize;
                let shift = meta.read_vint();
                let table = MonoReader::parse(meta, num_docs_with_field + 1, shift)?;
                let _addresses_length = meta.read_long();
                Some((table, addr_start))
            } else {
                None
            }
        } else {
            None
        };

        let packed_at = |i: usize| -> Result<u64> {
            if bits == 0 {
                Ok(0)
            } else if jump_table_offset >= 0 {
                // per-16 delta blocks: the jump table lists each block's start
                let jump_at = usize::try_from(jump_table_offset).unwrap_or(0);
                let block = i / NUMERIC_BLOCK_SIZE;
                let at = jump_at + block * 8;
                let block_start = usize::try_from(u64::from_le_bytes(
                    <[u8; 8]>::try_from(
                        data.get(at..at + 8)
                            .ok_or_else(|| corrupt(".dvd: jump table"))?,
                    )
                    .map_err(|_| corrupt(".dvd: jump table"))?,
                ))
                .map_err(|_| corrupt(".dvd: jump table"))?;
                let in_block = i % NUMERIC_BLOCK_SIZE;
                let mut at = block_start;
                let block_bits = u32::from(*data.get(at).ok_or_else(|| corrupt(".dvd: block"))?);
                at += 1;
                let block_min = i64::from_le_bytes(
                    <[u8; 8]>::try_from(
                        data.get(at..at + 8).ok_or_else(|| corrupt(".dvd: block"))?,
                    )
                    .map_err(|_| corrupt(".dvd: block"))?,
                );
                at += 8;
                let packed = if block_bits == 0 {
                    0
                } else {
                    read_direct_bits(data, at + 4, in_block, block_bits)?
                };
                Ok(((block_min.wrapping_sub(min)) as u64) / gcd + packed)
            } else {
                read_direct_bits(data, values_offset, i, bits)
            }
        };

        let mut rows = Vec::with_capacity(docs.len());
        let mut value_at = 0usize;
        for (i, doc) in docs.iter().enumerate() {
            let count = addresses.as_ref().map_or(1, |(table, base)| {
                usize::try_from(
                    table.get(i + 1, data, *base).unwrap_or(0)
                        - table.get(i, data, *base).unwrap_or(0),
                )
                .unwrap_or(0)
            });
            let mut values = Vec::with_capacity(count);
            for _ in 0..count {
                let packed = packed_at(value_at)?;
                value_at += 1;
                let raw = table.as_ref().map_or_else(
                    || (min).wrapping_add((packed as i64).wrapping_mul(gcd as i64)),
                    |t| t.get(packed as usize).copied().unwrap_or(0),
                );
                values.push(raw);
            }
            rows.push((*doc, values));
        }
        Ok(rows)
    }

    /// BINARY entry: raw bytes per doc, fixed-length or addressed.
    ///
    /// # Errors
    /// On malformed files.
    fn binary_entry(
        meta: &mut In<'_>,
        data: &[u8],
        disi: Option<&Mmap>,
        max_doc: u32,
        max: usize,
    ) -> Result<Vec<Vec<SortValue>>> {
        let data_offset = meta.read_long() as usize;
        let _data_length = meta.read_long() as usize;
        let docs = Self::docs_of(meta, disi, data, max_doc)?;
        let num_docs = read_int_le(meta) as usize;
        let min_length = read_int_le(meta) as usize;
        let max_length = read_int_le(meta) as usize;
        let addresses = if max_length > min_length {
            let addr_start = meta.read_long() as usize;
            let shift = meta.read_vint();
            let table = MonoReader::parse(meta, num_docs + 1, shift)?;
            let _addresses_length = meta.read_long();
            Some((table, addr_start))
        } else {
            None
        };
        let mut column = vec![Vec::new(); max];
        let mut at = 0usize;
        for (ord, doc) in docs.into_iter().enumerate() {
            // the address table is indexed by doc-with-value ordinal and holds
            // cumulative byte offsets — track the two separately
            let len = addresses.as_ref().map_or(min_length, |(table, base)| {
                usize::try_from(
                    table.get(ord + 1, data, *base).unwrap_or(0)
                        - table.get(ord, data, *base).unwrap_or(0),
                )
                .unwrap_or(0)
            });
            let bytes = data
                .get(data_offset + at..data_offset + at + len)
                .ok_or_else(|| corrupt(".dvd: truncated binary"))?
                .to_vec();
            at += len;
            let slot = usize::try_from(doc).unwrap_or(usize::MAX);
            if slot < max {
                column[slot] = vec![SortValue::Binary(bytes)];
            }
        }
        Ok(column)
    }

    /// The term dictionary after the numeric entry: vLong size, shift int, the
    /// address table's metas, block lengths and bounds, then the reverse index
    /// (skipped: everything materializes here). Returns the terms in ord order.
    ///
    /// # Errors
    /// On malformed files.
    fn terms_dict(meta: &mut In<'_>, data: &[u8]) -> Result<Vec<Vec<u8>>> {
        let size = meta.read_vlong() as usize;
        let shift = read_int_le(meta) as u32;
        let num_blocks = size.div_ceil(TERMS_DICT_BLOCK_SIZE);
        let table = MonoReader::parse(meta, num_blocks, shift)?;
        let _max_length = read_int_le(meta);
        let _max_block_length = read_int_le(meta);
        let terms_start = meta.read_long() as usize;
        let terms_len = meta.read_long();
        let addr_start = meta.read_long() as usize;
        let _addr_len = meta.read_long();
        let mut terms = Vec::with_capacity(size);
        let mut decompressed;
        for block in 0..num_blocks {
            // block addresses are relative to the terms data; their packed bits
            // live in the address region (the DM offsets are relative to it)
            let at =
                usize::try_from(table.get(block, data, addr_start)?).unwrap_or(0) + terms_start;
            let mut input = In::new(data, at);
            let first_len = input.read_vint() as usize;
            let first = take_bytes(&mut input, first_len)?.to_vec();
            // Lucene's decompressBlock: the length marker rides only when bytes
            // remain past the first term (`offset < termsDataLength - 1`) — a
            // block holding just its dictionary term (e.g. the lone empty
            // keyword) carries none
            let in_region = (input.pos - terms_start) as u64;
            let compressed: &[u8] = if terms_len.checked_sub(1).is_some_and(|t| in_region < t) {
                let uncompressed = input.read_vint() as usize;
                // the first term rides uncompressed ahead of the compressed suffix
                // stream and seeds its LZ4 window as the preset dictionary
                decompressed =
                    lz4::decompress_with_dict(&input.data[input.pos..], uncompressed, &first)
                        .map_err(|e| corrupt(format!(".dvd: terms LZ4: {e:?}")))?;
                &decompressed
            } else {
                &[]
            };
            terms.push(first.clone());
            let mut previous = first;
            let mut at = 0usize;
            while terms.len() < num_blocks * TERMS_DICT_BLOCK_SIZE && at < compressed.len() {
                let token = compressed[at];
                at += 1;
                let mut prefix = usize::from(token & 0x0F);
                let mut suffix = usize::from(token >> 4) + 1;
                if prefix == 15 {
                    loop {
                        let b = *compressed
                            .get(at)
                            .ok_or_else(|| corrupt(".dvd: terms prefix"))?;
                        at += 1;
                        prefix += usize::from(b);
                        if b < 0x80 {
                            break;
                        }
                    }
                }
                if suffix == 16 {
                    loop {
                        let b = *compressed
                            .get(at)
                            .ok_or_else(|| corrupt(".dvd: terms suffix"))?;
                        at += 1;
                        suffix += usize::from(b);
                        if b < 0x80 {
                            break;
                        }
                    }
                }
                let mut term = previous[..prefix.min(previous.len())].to_vec();
                term.extend_from_slice(
                    compressed
                        .get(at..at + suffix)
                        .ok_or_else(|| corrupt(".dvd: terms suffix"))?,
                );
                at += suffix;
                terms.push(term.clone());
                previous = term;
            }
        }
        Self::skip_reverse_index(meta, size)?;
        Ok(terms)
    }

    /// Consumes the reverse-index section: shift int, `1 + ceil(size/1024)` DM
    /// metas, the sort-key bytes' bounds and addresses.
    ///
    /// # Errors
    /// Never fails today; shaped for future validation.
    fn skip_reverse_index(meta: &mut In<'_>, size: usize) -> Result<()> {
        let shift = read_int_le(meta) as u32;
        let count = 1 + size.div_ceil(1usize << REVERSE_INDEX_SHIFT);
        let _metas = MonoReader::parse(meta, count, shift)?;
        let _start = meta.read_long();
        let _len = meta.read_long();
        let _addr_start = meta.read_long();
        let _addr_len = meta.read_long();
        Ok(())
    }

    /// The doc list of a docsWithField quad: -2 empty, -1 all documents, else the
    /// `IndexedDISI` region (resolved against `.dvp` when present, else `.dvd`).
    ///
    /// # Errors
    /// On malformed regions.
    fn docs_of(
        meta: &mut In<'_>,
        disi: Option<&Mmap>,
        data: &[u8],
        max_doc: u32,
    ) -> Result<Vec<u32>> {
        let offset = meta.read_long() as i64;
        let length = meta.read_long() as usize;
        let _jumps = meta.read_short();
        let _rank = meta.read_byte();
        if offset == -1 {
            return Ok((0..max_doc).collect());
        }
        if offset == -2 {
            return Ok(Vec::new());
        }
        let at = usize::try_from(offset).map_err(|_| corrupt(".dvm: bad disi offset"))?;
        let region: &[u8] = disi.map_or(data, |m| &m[..]);
        disi_docs(region, at, length)
    }

    /// Numeric rows into the column shape (doubles arrive as sortable-transformed
    /// bits; the transform is its own inverse).
    fn column_i64(
        rows: Vec<(u32, Vec<i64>)>,
        info: &crate::index::field_infos::FieldInfo,
        max: usize,
    ) -> Vec<Vec<SortValue>> {
        let mut column = vec![Vec::new(); max];
        for (doc, values) in rows {
            let at = usize::try_from(doc).unwrap_or(usize::MAX);
            if at >= max {
                continue;
            }
            column[at] = values
                .into_iter()
                .map(|raw| match info.doc_values {
                    Some(DocValuesType::F64) => SortValue::F64(f64::from_bits(
                        crate::index::doc_values::unsortable_f64_bits(raw as u64),
                    )),
                    _ => SortValue::I64(raw),
                })
                .collect();
        }
        column
    }

    /// `.nvm`/`.nvd`: per field a docsWithField quad, doc count, width byte, then
    /// width-class values in `.nvd` expanded to one byte per document.
    ///
    /// # Errors
    /// On malformed files.
    fn read_norms(
        files: &super::reader::SegmentFiles,
        id: &[u8; 16],
        max_doc: u32,
    ) -> Result<HashMap<u32, Vec<u8>>> {
        let Some(nvm_bytes) = files.read_opt(".nvm")? else {
            return Ok(HashMap::new());
        };
        let nvd = files.mmap(".nvd")?;
        verify_lucene_footer(&nvm_bytes, ".nvm")?;
        verify_lucene_footer(&nvd, ".nvd")?;
        let (codec, _, header_id, _, start) = parse_index_header(&nvm_bytes, ".nvm")?;
        if codec != "Lucene90NormsMetadata" {
            return Err(corrupt(format!(".nvm: unsupported {codec}")));
        }
        if &header_id != id {
            return Err(corrupt(".nvm: segment id mismatch"));
        }
        let mut meta = In::new(&nvm_bytes, start);
        let nvd_view: &[u8] = &nvd;
        let mut norms = HashMap::new();
        loop {
            let number = read_int_le(&mut meta);
            if number == -1 {
                break; // EOF
            }
            // docsWithField quad: dense (-1) in everything we produce
            let off = meta.read_long() as i64;
            let _len = meta.read_long();
            let _jumps = meta.read_short();
            let _rank = meta.read_byte();
            if off != -1 {
                return Err(corrupt(".nvm: sparse norms are not supported"));
            }
            let num_docs = read_int_le(&mut meta);
            if num_docs != i32::try_from(max_doc).unwrap_or(-1) {
                return Err(corrupt(".nvm: doc count mismatch"));
            }
            let width = meta.read_byte();
            let count = usize::try_from(max_doc).unwrap_or(0);
            let mut values = Vec::with_capacity(count);
            if width == 0 {
                // every norm equals the constant stored in place of an offset
                let constant = meta.read_long() as u8;
                values.resize(count, constant);
            } else {
                let offset = meta.read_long() as usize;
                for i in 0..count {
                    // little-endian values; the quantized norm is the low byte
                    values.push(*nvd_view.get(offset + i * width as usize).unwrap_or(&0));
                }
            }
            norms.insert(number as u32, values);
        }
        Ok(norms)
    }
}
