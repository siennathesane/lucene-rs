//! Doc values columns (Lucene's doc values codecs): per-document values in a compact,
//! mmap-friendly layout with multi-valued support.
//!
//! Format v3 (segment `format_version >= 3`): one `.dvm` file holds one column per field.
//! Numeric columns (I64/F64) store a flat value array; keyword and binary columns store a
//! deduplicated dictionary plus per-document ordinals. Documents with zero or several values
//! are handled by a per-document count array that is omitted entirely when every document has
//! exactly one value (the single-valued case). Sequences are compressed one of two ways:
//! a table of at most 16 distinct values with 4-bit ordinals, or blocks of 16 values
//! compressed against their block minimum (Lucene90-style forward encoding, our own bit
//! layout). Dictionary ordinals are zigzag-delta encoded against the previous ordinal, so
//! runs of nearby terms stay narrow; per-block anchors (`starts`/`bases`, or numeric
//! `flat_starts`) make any document reachable in O(count of its block). Everything is
//! byte-aligned, so readers slice the mapped file directly and never copy the column into
//! RAM; only numeric ranges keep a small sorted in-memory index.
//!
//! v1/v2 segments (single-valued tag-per-doc columns) are still read through the
//! legacy decoder into RAM at open.
//!
//! The bit-level kernels follow Lucene's `PackedInts` and sit on hot sort paths, so the
//! numeric lints are relaxed here (as in `buffer.rs`). Writers index trusted in-memory data
//! directly; reader-side parsing bounds-checks through `get` and reports errors.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless
)]

use crate::codec::store::Out;
use crate::document::{DocValuesType, FieldValue};
use crate::error::{Error, Result, corrupt};
use crate::index::codec_util::{
    FOOTER_LEN, check_header, verify_checksum, write_footer, write_header,
};
use crate::index::field_infos::FieldInfos;
use crate::num::{u32_from, usize_from};
use crate::search::{MissingValue, SortField, SortOrder};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::io::{Cursor, Read};
use std::ops::{Bound, Range};

const CODEC: &str = "LuceneRsDocValues";
/// Values per compressed block (Lucene90 doc values use 16 as well).
const BLOCK: u32 = 16;

#[derive(Clone, Debug, PartialEq)]
pub enum SortValue {
    I64(i64),
    F64(f64),
    Keyword(String),
    Binary(Vec<u8>),
}

impl SortValue {
    pub(crate) fn from_field(value: &FieldValue, kind: DocValuesType) -> Result<Self> {
        match (value, kind) {
            (FieldValue::I64(v), DocValuesType::I64) => Ok(Self::I64(*v)),
            (FieldValue::F64(v), DocValuesType::F64) if v.is_finite() => Ok(Self::F64(*v)),
            (FieldValue::Text(v), DocValuesType::Keyword) => Ok(Self::Keyword(v.clone())),
            (FieldValue::Bytes(v), DocValuesType::Binary) => Ok(Self::Binary(v.clone())),
            _ => Err(Error::IllegalArgument(
                "doc value has wrong type or is not finite".into(),
            )),
        }
    }

    /// Total order over values of one column kind (keyword order is byte order, which
    /// matches UTF-8 code-point order). Cross-kind values order by kind.
    #[must_use]
    pub fn compare(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::I64(a), Self::I64(b)) => a.cmp(b),
            (Self::F64(a), Self::F64(b)) => a.total_cmp(b),
            (Self::Keyword(a), Self::Keyword(b)) => a.as_bytes().cmp(b.as_bytes()),
            (Self::Binary(a), Self::Binary(b)) => a.cmp(b),
            _ => self.kind().cmp(&other.kind()),
        }
    }

    const fn kind(&self) -> u8 {
        match self {
            Self::I64(_) => 1,
            Self::F64(_) => 2,
            Self::Keyword(_) => 3,
            Self::Binary(_) => 4,
        }
    }
}

/// A borrowed sort key: the same ordering as [`SortValue`] without materializing
/// dictionary terms (keyword sorts compare mapped bytes in place).
#[derive(Clone, Copy, Debug)]
pub(crate) enum DvKey<'a> {
    I64(i64),
    F64(f64),
    Bytes(&'a [u8]),
}

impl DvKey<'_> {
    pub(crate) fn compare(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::I64(a), Self::I64(b)) => a.cmp(b),
            (Self::F64(a), Self::F64(b)) => a.total_cmp(b),
            (Self::Bytes(a), Self::Bytes(b)) => a.cmp(b),
            _ => self.rank().cmp(&other.rank()),
        }
    }

    const fn rank(&self) -> u8 {
        match self {
            Self::I64(_) => 1,
            Self::F64(_) => 2,
            Self::Bytes(_) => 3,
        }
    }
}

impl<'a> From<&'a SortValue> for DvKey<'a> {
    fn from(value: &'a SortValue) -> Self {
        match value {
            SortValue::I64(v) => Self::I64(*v),
            SortValue::F64(v) => Self::F64(*v),
            SortValue::Keyword(s) => Self::Bytes(s.as_bytes()),
            SortValue::Binary(b) => Self::Bytes(b),
        }
    }
}

/// The field-sort ordering of two documents' keys (Lucene's `IndexSorter` comparators):
/// per field, direction-aware value compare with missing-value placement
/// (`MissingValue::First` sorts missing before present values whatever the direction).
/// Equal keys keep the caller's tie-break (stable sorts preserve document order).
pub(crate) fn compare_keys(
    a: &[Option<DvKey<'_>>],
    b: &[Option<DvKey<'_>>],
    fields: &[SortField],
) -> Ordering {
    for (f, (x, y)) in fields.iter().zip(a.iter().zip(b.iter())) {
        let ord = match (x, y) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => {
                if f.missing == MissingValue::First {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            }
            (Some(_), None) => {
                if f.missing == MissingValue::First {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            (Some(x), Some(y)) => {
                if f.order == SortOrder::Asc {
                    x.compare(y)
                } else {
                    y.compare(x)
                }
            }
        };
        if !ord.is_eq() {
            return ord;
        }
    }
    Ordering::Equal
}

/// Writer-side accumulation: per field number, the values of each document in field order.
pub(crate) type Columns = BTreeMap<u32, Vec<Vec<SortValue>>>;

// ---------------------------------------------------------------------------
// Bit packing: sequences of u64 in blocks of 16.
// ---------------------------------------------------------------------------

/// Table encoding marker: at most 16 distinct values with 4-bit ordinals.
const ENC_TABLE: u8 = 0;
/// Block encoding marker: per-block minimum plus forward-encoded deltas.
const ENC_BLOCKS: u8 = 1;

#[derive(Clone, Debug)]
pub(crate) struct SeqLayout {
    enc: u8,
    /// Number of logical values.
    pub(crate) n: u32,
    /// Table values (`ENC_TABLE`): length byte plus u64 entries.
    pub(crate) table: Range<usize>,
    /// Per-block payload starts (`ENC_BLOCKS`): u32 offsets into the file.
    pub(crate) starts: Range<usize>,
    /// Packed payload bytes.
    pub(crate) data: Range<usize>,
}

const fn mask(bpv: u8) -> u64 {
    if bpv >= u64::BITS as u8 {
        u64::MAX
    } else {
        (1u64 << bpv) - 1
    }
}

/// Packs `values` (each strictly below `1 << bpv`) into `out`, LSB-first, byte-aligned.
fn pack_bits(out: &mut Out, values: &[u64], bpv: u8) {
    if bpv == 0 {
        return;
    }
    let mut acc: u128 = 0;
    let mut bits: u32 = 0;
    for &v in values {
        acc |= u128::from(v & mask(bpv)) << bits;
        bits += u32::from(bpv);
        while bits >= 8 {
            out.buf.push(acc as u8);
            acc >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.buf.push(acc as u8);
    }
}

/// Reads the `bpv`-bit value at bit offset `bit`, or `None` when it runs past `data`.
fn read_bits(data: &[u8], bit: usize, bpv: u8) -> Option<u64> {
    if bpv == 0 {
        return Some(0);
    }
    let first = bit / 8;
    let last = first + usize_from((u32::from(bpv) + 7 + (bit % 8) as u32) / 8);
    let bytes = data.get(first..last)?;
    let mut acc: u128 = 0;
    for (i, b) in bytes.iter().enumerate() {
        acc |= u128::from(*b) << (8 * i);
    }
    Some(((acc >> (bit % 8)) & ((1u128 << bpv.min(127)) - 1)) as u64)
}

fn bits_for(max: u64) -> u8 {
    (u64::BITS - max.leading_zeros().min(u64::BITS - 1)) as u8
}

const fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// Appends one packed sequence (header, optional table, optional starts array, payload).
pub(crate) fn encode_seq(out: &mut Out, values: &[u64]) -> Result<()> {
    let n = u32_from(values.len(), "doc values")?;
    let mut distinct: Vec<u64> = values.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() <= 16 {
        out.buf.push(ENC_TABLE);
        out.write_bytes(&n.to_le_bytes());
        out.buf.push(distinct.len() as u8);
        for v in &distinct {
            out.write_bytes(&v.to_le_bytes());
        }
        // Pack 4-bit ordinals into the table, not the raw values.
        let ords: Vec<u64> = values
            .iter()
            // unreachable Err: distinct is exactly the distinct values
            .map(|v| distinct.binary_search(v).map_or(0, |i| i as u64))
            .collect();
        pack_bits(out, &ords, 4);
    } else {
        out.buf.push(ENC_BLOCKS);
        out.write_bytes(&n.to_le_bytes());
        let blocks = ceil_div(values.len(), BLOCK as usize);
        let starts_pos = out.buf.len();
        out.buf.resize(out.buf.len() + 4 * blocks, 0);
        for (b, chunk) in values.chunks(BLOCK as usize).enumerate() {
            let min = chunk.iter().copied().min().unwrap_or(0);
            let max_delta = chunk.iter().map(|v| *v - min).max().unwrap_or(0);
            let bpv = bits_for(max_delta);
            let start =
                u32::try_from(out.buf.len()).map_err(|_| corrupt("doc values column too large"))?;
            out.buf[starts_pos + 4 * b..starts_pos + 4 * b + 4]
                .copy_from_slice(&start.to_le_bytes());
            out.write_bytes(&min.to_le_bytes());
            out.buf.push(bpv);
            let deltas: Vec<u64> = chunk.iter().map(|v| v - min).collect();
            pack_bits(out, &deltas, bpv);
        }
    }
    Ok(())
}

/// Reads one value of a parsed sequence, or `None` when the data is damaged.
pub(crate) fn seq_get(data: &[u8], seq: &SeqLayout, i: u32) -> Option<u64> {
    if i >= seq.n {
        return None;
    }
    if seq.enc == ENC_TABLE {
        let bit = usize_from(i) * 4;
        let ord = read_bits(&data[seq.data.clone()], bit, 4)?;
        let pos = seq.table.start + 1 + 8 * usize::try_from(ord).ok()?;
        let bytes = data.get(pos..pos.saturating_add(8))?;
        Some(u64::from_le_bytes(bytes.try_into().ok()?))
    } else {
        let block = usize_from(i / BLOCK);
        let idx = usize_from(i % BLOCK);
        let start = read_u32(data, seq.starts.start + 4 * block)?;
        let start = usize::try_from(start).ok()?;
        let header = data.get(start..start.saturating_add(9))?;
        let min = u64::from_le_bytes(header[0..8].try_into().ok()?);
        let bpv = header[8];
        if bpv > 64 {
            return None;
        }
        let value = read_bits(&data[start + 9..], idx * usize::from(bpv), bpv)?;
        Some(min + value)
    }
}

/// Parses a sequence written by [`encode_seq`] at `*pos`, validating every byte range.
pub(crate) fn parse_seq(data: &[u8], pos: &mut usize, end: usize) -> Result<SeqLayout> {
    let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
        let bytes = data
            .get(*pos..pos.saturating_add(n))
            .ok_or_else(|| corrupt("truncated doc values"))?;
        *pos += n;
        Ok(bytes)
    };
    let enc = take(pos, 1)?[0];
    if enc != ENC_TABLE && enc != ENC_BLOCKS {
        return Err(corrupt("invalid doc values sequence encoding"));
    }
    let n = u32::from_le_bytes(
        take(pos, 4)?
            .try_into()
            .map_err(|_| corrupt("truncated doc values"))?,
    );
    if enc == ENC_TABLE {
        let len = usize_from(u32::from(take(pos, 1)?[0]));
        if len == 0 || len > 16 {
            return Err(corrupt("invalid doc values table length"));
        }
        let table = *pos - 1..*pos + 8 * len;
        take(pos, 8 * len)?;
        let data_len = ceil_div(usize_from(n), 2);
        let data = *pos..*pos + data_len;
        take(pos, data_len)?;
        Ok(SeqLayout {
            enc,
            n,
            table,
            starts: 0..0,
            data,
        })
    } else {
        let blocks = ceil_div(usize_from(n), BLOCK as usize);
        let starts = *pos..*pos + 4 * blocks;
        take(pos, 4 * blocks)?;
        // Walk the blocks so that every byte range is validated now, not at query time;
        // the payload ends where the last block ends (other structures may follow).
        let mut at = *pos;
        for b in 0..blocks {
            let start = read_u32(data, starts.start + 4 * b)
                .and_then(|s| usize::try_from(s).ok())
                .ok_or_else(|| corrupt("doc values block offset out of range"))?;
            if start != at {
                return Err(corrupt("doc values blocks are not contiguous"));
            }
            let header = data
                .get(at..at.saturating_add(9))
                .ok_or_else(|| corrupt("truncated doc values block"))?;
            let bpv = header[8];
            if bpv > 64 {
                return Err(corrupt("invalid doc values bits per value"));
            }
            let count = usize::min(usize_from(n) - 16 * b, usize_from(BLOCK));
            at = at + 9 + ceil_div(count * usize::from(bpv), 8);
        }
        if at > end {
            return Err(corrupt("truncated doc values sequence"));
        }
        let payload = *pos..at;
        *pos = at;
        Ok(SeqLayout {
            enc,
            n,
            table: 0..0,
            starts,
            data: payload,
        })
    }
}

// ---------------------------------------------------------------------------
// Column encoding (v3)
// ---------------------------------------------------------------------------

const STYLE_NUMERIC: u8 = 0;
const STYLE_DICT: u8 = 1;
const COUNTS_ALL_SINGLE: u8 = 0;
const COUNTS_SEQ: u8 = 1;

/// One column to encode: its kind and each document's values.
struct ColumnPlan<'a> {
    kind: DocValuesType,
    values: &'a [Vec<SortValue>],
}

/// Order-preserving transform of an `i64` into a sortable `u64` (Lucene's sortable
/// numeric bits): plain `u64` order of the result matches signed order.
#[must_use]
pub(crate) const fn sortable_i64(v: i64) -> u64 {
    (v ^ i64::MIN) as u64
}

/// Order-preserving transform of `f64` bits into a sortable `u64` (total order for
/// non-NaN floats; NaN is rejected at index time).
#[must_use]
pub(crate) const fn sortable_f64_bits(bits: u64) -> u64 {
    if bits & 0x8000_0000_0000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000_0000_0000
    }
}

/// The inverse of [`sortable_f64_bits`]: the transform is branch-asymmetric, so
/// decoding a stored value is not the same call as encoding it.
pub(crate) const fn unsortable_f64_bits(sortable: u64) -> u64 {
    if sortable & 0x8000_0000_0000_0000 != 0 {
        sortable ^ 0x8000_0000_0000_0000
    } else {
        !sortable
    }
}

/// Zigzags a signed delta into an unsigned value.
const fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

/// Inverse of [`zigzag`].
const fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

/// Flat values of a numeric column as u64 (`i64` cast or `f64` bits).
const fn numeric_bits(kind: DocValuesType, v: &SortValue) -> u64 {
    match (kind, v) {
        (DocValuesType::I64, SortValue::I64(x)) => *x as u64,
        (DocValuesType::F64, SortValue::F64(x)) => x.to_bits(),
        _ => 0,
    }
}

fn encode_column(out: &mut Out, plan: &ColumnPlan, max_doc: u32) -> Result<()> {
    if u32_from(plan.values.len(), "doc values")? != max_doc {
        return Err(corrupt("doc values column does not cover the segment"));
    }
    let style = match plan.kind {
        DocValuesType::I64 | DocValuesType::F64 => STYLE_NUMERIC,
        DocValuesType::Keyword | DocValuesType::Binary => STYLE_DICT,
    };
    // Dictionary rows collapse duplicate terms into distinct ascending ordinals (Lucene
    // SortedSet semantics), so counts describe the deduplicated rows.
    let dict: Vec<&[u8]> = if style == STYLE_DICT {
        let mut dict: Vec<&[u8]> = Vec::new();
        for v in plan.values.iter().flatten() {
            let bytes: &[u8] = match v {
                SortValue::Keyword(s) => s.as_bytes(),
                SortValue::Binary(b) => b,
                _ => continue,
            };
            if let Err(pos) = dict.binary_search(&bytes) {
                dict.insert(pos, bytes);
            }
        }
        dict
    } else {
        Vec::new()
    };
    let ords: Vec<Vec<u32>> = if style == STYLE_DICT {
        plan.values
            .iter()
            .map(|v| {
                let mut ords: Vec<u32> = Vec::with_capacity(v.len());
                for term in v {
                    let bytes: &[u8] = match term {
                        SortValue::Keyword(s) => s.as_bytes(),
                        SortValue::Binary(b) => b,
                        _ => continue,
                    };
                    if let Ok(i) = dict.binary_search(&bytes) {
                        // dict.len() is bounded by the value count, which fits u32
                        ords.push(i as u32);
                    }
                }
                ords.sort_unstable();
                ords.dedup();
                ords
            })
            .collect()
    } else {
        Vec::new()
    };
    let row_len = |doc: usize| -> usize {
        if style == STYLE_DICT {
            ords[doc].len()
        } else {
            plan.values[doc].len()
        }
    };
    let total = (0..plan.values.len()).map(row_len).sum::<usize>();
    let all_single = (0..plan.values.len()).all(|doc| row_len(doc) == 1);
    out.write_byte(plan.kind.to_byte());
    out.write_byte(style);
    out.write_byte(if all_single {
        COUNTS_ALL_SINGLE
    } else {
        COUNTS_SEQ
    });
    out.write_bytes(
        &u32::try_from(total)
            .map_err(|_| corrupt("doc values column too large"))?
            .to_le_bytes(),
    );
    if !all_single {
        let counts: Vec<u64> = (0..plan.values.len())
            .map(|doc| row_len(doc) as u64)
            .collect();
        encode_seq(out, &counts)?;
    }
    if style == STYLE_NUMERIC {
        encode_numeric_column(out, plan, total, all_single)?;
    } else {
        encode_dict_column(out, &dict, &ords, total, max_doc)?;
    }
    Ok(())
}

/// Numeric column body: per-block flat anchors, then the sorted flat values.
fn encode_numeric_column(
    out: &mut Out,
    plan: &ColumnPlan,
    total: usize,
    all_single: bool,
) -> Result<()> {
    if !all_single {
        // Flat index of each block's first value, so docs seek without a scan.
        // Written as (flat, 0) u32 pairs so anchors read uniformly for both styles.
        let mut sum: u32 = 0;
        for chunk in plan.values.chunks(BLOCK as usize) {
            out.write_bytes(&sum.to_le_bytes());
            out.write_bytes(&0u32.to_le_bytes());
            sum += u32::try_from(chunk.iter().map(Vec::len).sum::<usize>())
                .map_err(|_| corrupt("doc values column too large"))?;
        }
    }
    // Values are stored ascending per document (Lucene SortedNumeric semantics);
    // sort semantically before the bit cast, which is not order-preserving.
    let mut flat: Vec<u64> = Vec::with_capacity(total);
    for doc_values in plan.values {
        let mut vs: Vec<&SortValue> = doc_values.iter().collect();
        vs.sort_unstable_by(|a, b| a.compare(b));
        flat.extend(vs.iter().map(|v| numeric_bits(plan.kind, v)));
    }
    encode_seq(out, &flat)
}

/// Dictionary column body: term dictionary, then per-doc-block anchored ordinal deltas.
fn encode_dict_column(
    out: &mut Out,
    dict: &[&[u8]],
    ords: &[Vec<u32>],
    total: usize,
    max_doc: u32,
) -> Result<()> {
    out.write_bytes(
        &u32::try_from(dict.len())
            .map_err(|_| corrupt("doc values dictionary too large"))?
            .to_le_bytes(),
    );
    let offsets_pos = out.len();
    out.buf.resize(out.buf.len() + 8 * (dict.len() + 1), 0);
    let data_pos = out.len();
    for (i, term) in dict.iter().enumerate() {
        let at = u64::try_from(out.len() - data_pos)
            .map_err(|_| corrupt("doc values dictionary too large"))?;
        out.buf[offsets_pos + 8 * i..offsets_pos + 8 * i + 8].copy_from_slice(&at.to_le_bytes());
        out.write_bytes(term);
    }
    let end = u64::try_from(out.len() - data_pos)
        .map_err(|_| corrupt("doc values dictionary too large"))?;
    out.buf[offsets_pos + 8 * dict.len()..offsets_pos + 8 * dict.len() + 8]
        .copy_from_slice(&end.to_le_bytes());
    // Ordinal deltas within doc blocks anchored at the block's first ordinal.
    // Anchors are per document block (BLOCK documents), not per value — the
    // decoder resolves docs by doc ID. deltas[anchor] is a dummy slot.
    let blocks = ceil_div(max_doc as usize, BLOCK as usize);
    let starts_pos = out.len();
    out.buf.resize(out.buf.len() + 8 * blocks, 0);
    let mut deltas: Vec<u64> = Vec::with_capacity(total);
    for (b, doc_chunk) in ords.chunks(BLOCK as usize).enumerate() {
        let at = u32::try_from(deltas.len()).map_err(|_| corrupt("doc values too large"))?;
        let (anchor_at, mut anchor_ord) = (at, 0u32);
        let mut anchored = false;
        let mut prev: i64 = 0;
        for row in doc_chunk {
            for &ord in row {
                if anchored {
                    deltas.push(zigzag(i64::from(ord) - prev));
                } else {
                    // the block's first stored value anchors the block: its slot
                    // is a dummy and its ordinal lives in the anchor
                    anchor_ord = ord;
                    anchored = true;
                    deltas.push(0);
                }
                prev = i64::from(ord);
            }
        }
        out.buf[starts_pos + 8 * b..starts_pos + 8 * b + 4]
            .copy_from_slice(&anchor_at.to_le_bytes());
        out.buf[starts_pos + 8 * b + 4..starts_pos + 8 * b + 8]
            .copy_from_slice(&anchor_ord.to_le_bytes());
    }
    encode_seq(out, &deltas)
}

/// Encodes all columns as format v3 (the caller writes the file footer).
pub(crate) fn encode(columns: &Columns, max_doc: u32) -> Result<Vec<u8>> {
    let mut out = Out::new();
    write_header(&mut out, CODEC, 3);
    out.write_int(u32_from(columns.len(), "doc value columns")?);
    out.write_int(max_doc);
    for (&number, values) in columns {
        let Some(kind) = values.iter().flatten().next().map(SortValue::kind) else {
            continue; // a column of wholly missing values carries no data
        };
        let kind = DocValuesType::from_byte(kind).ok_or_else(|| corrupt("invalid doc value"))?;
        // Documents after the last write of a field leave no row behind; pad so every
        // document has an (empty) entry, as the layout requires.
        let mut rows: Vec<Vec<SortValue>> = Vec::with_capacity(max_doc as usize);
        rows.extend(values.iter().cloned());
        rows.resize(max_doc as usize, Vec::new());
        out.write_int(number);
        encode_column(
            &mut out,
            &ColumnPlan {
                kind,
                values: &rows,
            },
            max_doc,
        )?;
    }
    write_footer(&mut out);
    Ok(out.buf)
}

// ---------------------------------------------------------------------------
// Column parsing and views (v3)
// ---------------------------------------------------------------------------

/// One parsed column: byte ranges into the mapped `.dvm`, validated at open.
#[derive(Clone, Debug)]
pub(crate) struct ColumnLayout {
    kind: DocValuesType,
    max_doc: u32,
    counts_all_single: bool,
    counts: SeqLayout,
    /// Per-block anchors: (flat index of first value, first ordinal) as u32 pairs.
    anchors: Range<usize>,
    /// Flat values (numeric) or zigzag ordinal deltas (dict).
    values: SeqLayout,
    /// Dictionary offsets (dict style): (len + 1) u64 entries into `dict_data`.
    dict_offsets: Range<usize>,
    dict_data: Range<usize>,
}

impl ColumnLayout {
    pub(crate) const fn kind(&self) -> DocValuesType {
        self.kind
    }
}

/// All parsed columns of one segment.
pub(crate) struct Parsed {
    pub(crate) columns: BTreeMap<u32, ColumnLayout>,
}

/// Parses the column table of a v3 `.dvm`, validating all byte ranges against `data`.
/// Every stored range is file-absolute so views can slice the whole mapped file.
pub(crate) fn parse_columns(data: &[u8], max_doc: u32, fields: &FieldInfos) -> Result<Parsed> {
    verify_checksum(data, ".dvm")?;
    let start = check_header(data, CODEC, 3, ".dvm")?;
    let end = data.len().saturating_sub(FOOTER_LEN);
    if start > end {
        return Err(corrupt("truncated doc values"));
    }
    let mut pos = start;
    let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
        let bytes = data
            .get(*pos..pos.saturating_add(n))
            .ok_or_else(|| corrupt("truncated doc values"))?;
        *pos += n;
        Ok(bytes)
    };
    let u32_at = |bytes: &[u8]| -> Result<u32> {
        Ok(u32::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| corrupt("truncated doc values"))?,
        ))
    };
    let count = u32_at(take(&mut pos, 4)?)?;
    if usize_from(count) > fields.len() {
        return Err(corrupt("invalid doc values counts"));
    }
    if u32_at(take(&mut pos, 4)?)? != max_doc {
        return Err(corrupt("doc values max_doc mismatch"));
    }
    let mut columns = BTreeMap::new();
    for _ in 0..count {
        let (number, layout) =
            parse_one_column(data, &mut pos, end, fields, max_doc, &take, &u32_at)?;
        if columns.insert(number, layout).is_some() {
            return Err(corrupt("duplicate doc value column"));
        }
    }
    if pos != end {
        return Err(corrupt("trailing doc values"));
    }
    Ok(Parsed { columns })
}

/// Parses one column entry (everything after the field number) at `*pos`.
#[allow(clippy::type_complexity)]
fn parse_one_column<'a>(
    data: &[u8],
    pos: &mut usize,
    end: usize,
    fields: &'a FieldInfos,
    max_doc: u32,
    take: &impl Fn(&mut usize, usize) -> Result<&'a [u8]>,
    u32_at: &impl Fn(&[u8]) -> Result<u32>,
) -> Result<(u32, ColumnLayout)> {
    {
        let number = u32_at(take(pos, 4)?)?;
        let kind = DocValuesType::from_byte(take(pos, 1)?[0])
            .ok_or_else(|| corrupt("invalid doc values kind"))?;
        let style = take(pos, 1)?[0];
        let counts_mode = take(pos, 1)?[0];
        let n_values = u32_at(take(pos, 4)?)?;
        if style > STYLE_DICT || counts_mode > COUNTS_SEQ {
            return Err(corrupt("invalid doc values layout"));
        }
        let field_kind = fields
            .by_number(number)
            .and_then(|f| f.doc_values)
            .ok_or_else(|| corrupt("unknown doc values field"))?;
        if field_kind != kind {
            return Err(corrupt("doc values kind does not match field metadata"));
        }
        let counts = if counts_mode == COUNTS_SEQ {
            parse_seq(data, pos, end)?
        } else {
            empty_seq()
        };
        let (anchors, values, dict_offsets, dict_data) = if style == STYLE_NUMERIC {
            if !kind.is_numeric() {
                return Err(corrupt("numeric layout for a non-numeric field"));
            }
            let anchors = if counts_mode == COUNTS_SEQ {
                let blocks = ceil_div(usize_from(max_doc), BLOCK as usize);
                let range = *pos..*pos + 8 * blocks;
                take(pos, 8 * blocks)?;
                range
            } else {
                0..0
            };
            let values = parse_seq(data, pos, end)?;
            if values.n != n_values {
                return Err(corrupt(format!(
                    "doc values length mismatch (numeric): seq {} != header {n_values}",
                    values.n
                )));
            }
            (anchors, values, 0..0, 0..0)
        } else {
            if kind.is_numeric() {
                return Err(corrupt("dict layout for a numeric field"));
            }
            let dict_len = usize_from(u32_at(take(pos, 4)?)?);
            let dict_offsets = *pos..*pos + 8 * (dict_len + 1);
            let offsets = take(pos, 8 * (dict_len + 1))?;
            let mut last = 0u64;
            let mut data_len = None;
            for (i, slot) in offsets.as_chunks::<8>().0.iter().enumerate() {
                let at = u64::from_le_bytes(*slot);
                if i == dict_len {
                    data_len = Some(at);
                } else if at < last {
                    return Err(corrupt("doc values dictionary offsets not ascending"));
                } else {
                    last = at;
                }
            }
            let data_len = usize::try_from(
                data_len.ok_or_else(|| corrupt("doc values dictionary missing length"))?,
            )
            .map_err(|_| corrupt("doc values dictionary too large"))?;
            let dict_data = *pos..*pos + data_len;
            take(pos, data_len)?;
            let blocks = ceil_div(usize_from(max_doc), BLOCK as usize);
            let anchors = *pos..*pos + 8 * blocks;
            take(pos, 8 * blocks)?;
            let values = parse_seq(data, pos, end)?;
            if values.n != n_values {
                return Err(corrupt(format!(
                    "doc values length mismatch (dict): seq {} != header {n_values}",
                    values.n
                )));
            }
            (anchors, values, dict_offsets, dict_data)
        };
        Ok((
            number,
            ColumnLayout {
                kind,
                max_doc,
                counts_all_single: counts_mode == COUNTS_ALL_SINGLE,
                counts,
                anchors,
                values,
                dict_offsets,
                dict_data,
            },
        ))
    }
}

const fn empty_seq() -> SeqLayout {
    SeqLayout {
        enc: ENC_BLOCKS,
        n: 0,
        table: 0..0,
        starts: 0..0,
        data: 0..0,
    }
}

/// A parsed column plus the mapped bytes it points into.
pub(crate) struct ColumnView<'a> {
    layout: &'a ColumnLayout,
    data: &'a [u8],
}

impl<'a> ColumnView<'a> {
    pub(crate) const fn new(layout: &'a ColumnLayout, data: &'a [u8]) -> Self {
        Self { layout, data }
    }

    /// Number of stored values of `doc`.
    #[must_use]
    pub fn count(&self, doc: u32) -> u32 {
        if doc >= self.layout.max_doc {
            return 0;
        }
        if self.layout.counts_all_single {
            return 1;
        }
        seq_get(self.data, &self.layout.counts, doc).unwrap_or(0) as u32
    }

    /// Anchors of doc's block: flat index of the block's first value and its first ordinal
    /// (ordinal is 0 for numeric columns, which need only the flat index).
    fn anchor(&self, doc: u32) -> Option<(usize, u64)> {
        let block = usize_from(doc / BLOCK);
        let at = self.layout.anchors.start + 8 * block;
        let flat = usize::try_from(read_u32(self.data, at)?).ok()?;
        let ord = u64::from(read_u32(self.data, at + 4)?);
        Some((flat, ord))
    }

    /// Flat index of doc's first value and the running ordinal at that point (0 for
    /// numeric columns, whose values are not chained).
    fn resolve(&self, doc: u32) -> Option<(usize, u64)> {
        if self.layout.kind.is_numeric() && self.layout.counts_all_single {
            // Numeric single-valued: flat index is the doc ID itself.
            return Some((usize_from(doc), 0));
        }
        let (flat, prev) = self.anchor(doc)?;
        let target = if self.layout.counts_all_single {
            flat + usize_from(doc % BLOCK)
        } else {
            let mut sum = flat;
            let first = doc - doc % BLOCK;
            for d in first..doc {
                sum = sum.saturating_add(usize::try_from(self.count(d)).ok()?);
            }
            sum
        };
        let mut ord = i64::try_from(prev).ok()?;
        if !self.layout.kind.is_numeric() {
            // Chain deltas from the block's anchor up to doc's first value; the anchor's
            // own delta slot is a dummy (the anchor holds the first ordinal).
            for k in flat + 1..=target {
                ord = ord.wrapping_add(unzigzag(seq_get(
                    self.data,
                    &self.layout.values,
                    u32::try_from(k).ok()?,
                )?));
            }
        }
        Some((target, ord as u64))
    }

    /// The `i`-th stored value of `doc`: raw bits for numerics, absolute ordinal for dicts.
    pub fn raw_at(&self, doc: u32, i: u32) -> Option<u64> {
        if i >= self.count(doc) {
            return None;
        }
        let (flat, prev) = self.resolve(doc)?;
        let dict = !self.layout.kind.is_numeric();
        let mut flat = flat;
        let mut ord = i64::try_from(prev).ok()?;
        for _ in 0..i {
            flat += 1;
            if dict {
                ord = ord.wrapping_add(unzigzag(seq_get(
                    self.data,
                    &self.layout.values,
                    u32::try_from(flat).ok()?,
                )?));
            }
        }
        if dict {
            Some(ord as u64)
        } else {
            seq_get(self.data, &self.layout.values, u32::try_from(flat).ok()?)
        }
    }

    /// The `i`-th numeric value of `doc`.
    pub fn numeric_at(&self, doc: u32, i: u32) -> Option<SortValue> {
        let raw = self.raw_at(doc, i)?;
        Some(match self.layout.kind {
            DocValuesType::I64 => SortValue::I64(raw as i64),
            DocValuesType::F64 => SortValue::F64(f64::from_bits(raw)),
            _ => return None,
        })
    }

    /// Ordinal of `bytes` in the dictionary, or `None` when absent or when the column is
    /// not dictionary-backed. Used to rebuild numeric sort keys for `search_after`
    /// boundaries from their term bytes.
    pub fn ord_of(&self, bytes: &[u8]) -> Option<u32> {
        if self.layout.kind.is_numeric() {
            return None;
        }
        let mut lo = 0usize;
        let mut hi = self.dict_len()?;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let term = self.term_by_ord(mid)?;
            match term.cmp(bytes) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return u32::try_from(mid).ok(),
            }
        }
        None
    }

    fn dict_len(&self) -> Option<usize> {
        // the offsets table holds (dict_len + 1) u64 entries
        (self.layout.dict_offsets.len() / 8).checked_sub(1)
    }

    fn term_by_ord(&self, ord: usize) -> Option<&'a [u8]> {
        let pos = self.layout.dict_offsets.start + 8 * ord;
        let at = usize::try_from(read_u64(self.data, pos)?).ok()?;
        let next = usize::try_from(read_u64(self.data, pos + 8)?).ok()?;
        self.data
            .get(self.layout.dict_data.start + at..self.layout.dict_data.start + next)
    }

    /// The `i`-th dictionary term of `doc`.
    pub fn term_at(&self, doc: u32, i: u32) -> Option<&'a [u8]> {
        if self.layout.kind.is_numeric() {
            return None;
        }
        let ord = self.raw_at(doc, i)?;
        self.term_by_ord(usize::try_from(ord).ok()?)
    }

    /// Smallest (or largest) value of `doc` as a borrowed key, for sort comparison.
    pub fn selector_key(&self, doc: u32, want_max: bool) -> Option<DvKey<'a>> {
        let count = self.count(doc);
        if count == 0 {
            return None;
        }
        let idx = if want_max { count - 1 } else { 0 };
        Some(match self.layout.kind {
            DocValuesType::I64 => match self.numeric_at(doc, idx)? {
                SortValue::I64(v) => DvKey::I64(v),
                _ => return None,
            },
            DocValuesType::F64 => match self.numeric_at(doc, idx)? {
                SortValue::F64(v) => DvKey::F64(v),
                _ => return None,
            },
            DocValuesType::Keyword | DocValuesType::Binary => DvKey::Bytes(self.term_at(doc, idx)?),
        })
    }

    /// All values of `doc` as owned [`SortValue`]s.
    pub fn all_values(&self, doc: u32) -> Vec<SortValue> {
        let count = self.count(doc);
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            match self.layout.kind {
                DocValuesType::I64 | DocValuesType::F64 => {
                    if let Some(v) = self.numeric_at(doc, i) {
                        out.push(v);
                    }
                }
                DocValuesType::Keyword | DocValuesType::Binary => {
                    if let Some(bytes) = self.term_at(doc, i) {
                        out.push(match self.layout.kind {
                            DocValuesType::Keyword => {
                                SortValue::Keyword(String::from_utf8_lossy(bytes).into_owned())
                            }
                            _ => SortValue::Binary(bytes.to_vec()),
                        });
                    }
                }
            }
        }
        out
    }

    /// Segment-local IDs of documents with at least one value, ascending.
    pub fn docs_with_values(&self) -> Vec<u32> {
        if self.layout.counts_all_single {
            return (0..self.layout.max_doc).collect();
        }
        let mut docs = Vec::new();
        for doc in 0..self.layout.max_doc {
            if self.count(doc) > 0 {
                docs.push(doc);
            }
        }
        docs
    }

    /// All stored values of a numeric column as (value, doc) pairs, for the range index.
    pub fn numeric_pairs(&self) -> Vec<(SortValue, u32)> {
        let mut out = Vec::new();
        for doc in 0..self.layout.max_doc {
            for i in 0..self.count(doc) {
                if let Some(v) = self.numeric_at(doc, i) {
                    out.push((v, doc));
                }
            }
        }
        out
    }

    /// Smallest (or largest) value of `doc` as an owned [`SortValue`].
    pub fn selector_value(&self, doc: u32, want_max: bool) -> Option<SortValue> {
        let count = self.count(doc);
        if count == 0 {
            return None;
        }
        let idx = if want_max { count - 1 } else { 0 };
        match self.layout.kind {
            DocValuesType::I64 | DocValuesType::F64 => self.numeric_at(doc, idx),
            DocValuesType::Keyword => Some(SortValue::Keyword(
                String::from_utf8_lossy(self.term_at(doc, idx)?).into_owned(),
            )),
            DocValuesType::Binary => Some(SortValue::Binary(self.term_at(doc, idx)?.to_vec())),
        }
    }
}

/// Per-document key access over one column, for either storage generation.
pub(crate) enum ColumnKeys<'a> {
    /// v1/v2: the column decoded to RAM (at most one value per document).
    Ram(&'a [Vec<SortValue>]),
    /// v3: a view over the mapped file.
    View(ColumnView<'a>),
}

impl<'a> ColumnKeys<'a> {
    pub(crate) fn selector_key(&self, doc: u32, want_max: bool) -> Option<DvKey<'a>> {
        match self {
            Self::Ram(column) => {
                let values = column.get(usize_from(doc))?;
                let v = if want_max {
                    values.last()?
                } else {
                    values.first()?
                };
                Some(DvKey::from(v))
            }
            Self::View(view) => view.selector_key(doc, want_max),
        }
    }

    pub(crate) fn selector_value(&self, doc: u32, want_max: bool) -> Option<SortValue> {
        match self {
            Self::Ram(column) => {
                let values = column.get(usize_from(doc))?;
                let v = if want_max {
                    values.last()?
                } else {
                    values.first()?
                };
                Some(v.clone())
            }
            Self::View(view) => view.selector_value(doc, want_max),
        }
    }

    /// A sequential selector scanner, for sort walks that visit documents in order.
    /// Available for mmap views only; RAM columns use the per-document key path.
    pub(crate) fn scanner(&self) -> Option<SortScanner<'_>> {
        match self {
            Self::View(view) => {
                let mut scanner = SortScanner {
                    view: ColumnView::new(view.layout, view.data),
                    cur: 0,
                    at: 0,
                    ord: 0,
                    anchor_flat: usize::MAX,
                    anchor_ord: 0,
                    block_start: 0,
                    numeric: view.layout.kind.is_numeric(),
                };
                scanner.enter_block(0);
                Some(scanner)
            }
            Self::Ram(_) => None,
        }
    }
}

/// Missing-value placement for walk keys (direction-independent, like `MissingValue`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Missing {
    First,
    Last,
}

/// Sequential selector scanner for the sort fast path. Sort walks visit documents in
/// ascending order, so the delta stream is consumed once instead of re-anchoring at every
/// document: O(values of the documents visited) total, not per document.
pub(crate) struct SortScanner<'a> {
    view: ColumnView<'a>,
    /// Next document to serve.
    cur: u32,
    /// Index of the next delta/value slot in the flat sequence.
    at: usize,
    /// Running ordinal for dictionary columns (undefined for numeric).
    ord: i64,
    /// `flat` of the current block's dummy slot (first value of the block).
    anchor_flat: usize,
    /// First ordinal of the current block.
    anchor_ord: u64,
    /// First document of the current block.
    block_start: u32,
    numeric: bool,
}

impl SortScanner<'_> {
    /// Ordinal/raw value of the next stored value, consuming its delta slot.
    fn take_value(&mut self) -> u64 {
        let raw = seq_get(
            self.view.data,
            &self.view.layout.values,
            u32::try_from(self.at).unwrap_or(u32::MAX),
        );
        let Some(raw) = raw else {
            self.at = self.at.saturating_add(1);
            return self.anchor_ord;
        };
        if !self.numeric && self.at == self.anchor_flat {
            // dummy slot: the value is the block anchor's ordinal
        } else if self.numeric {
            // raw is the value itself
        } else {
            self.ord = self.ord.wrapping_add(unzigzag(raw));
        }
        self.at = self.at.saturating_add(1);
        if self.numeric {
            raw
        } else {
            u64::from(u32::try_from(self.ord).unwrap_or(u32::MAX))
        }
    }

    /// Rolls the cursor forward through empty documents up to `doc`'s row.
    fn advance_to(&mut self, doc: u32) {
        while self.cur < doc {
            let count = self.view.count(self.cur);
            for _ in 0..count {
                let _ = self.take_value();
            }
            self.cur = self.cur.saturating_add(1);
        }
    }

    /// Loads the anchor of the block that `doc` belongs to. Single-valued numeric columns
    /// have no anchor array at all; their values sit at flat index `doc`.
    fn enter_block(&mut self, doc: u32) {
        self.block_start = doc - doc % BLOCK;
        if self.view.layout.anchors.is_empty() {
            return;
        }
        if let Some((flat, ord)) = self.view.anchor(doc) {
            self.anchor_flat = flat;
            self.anchor_ord = ord;
            self.at = flat;
            self.ord = i64::try_from(ord).unwrap_or(0);
        }
    }

    /// The selector key of `doc`, advancing the cursor (documents arrive in order).
    /// The owned selector value of `doc` (for materializing heap winners).
    pub fn selector_value(&self, doc: u32, want_max: bool) -> Option<SortValue> {
        self.view.selector_value(doc, want_max)
    }

    /// Dictionary ordinal of `bytes` (for boundary keys built from term values).
    pub fn ord_of(&self, bytes: &[u8]) -> Option<u32> {
        self.view.ord_of(bytes)
    }

    /// The selector key of `doc`, advancing the cursor (documents arrive in order).
    ///
    /// Returns a 128-bit walk key. Bits 64-65 order the two bands: missing documents
    /// before (`First`) or after (`Last`) every real document, independent of direction;
    /// the low 64 bits hold the order-preserving value key (numeric sortable bits or
    /// dictionary ordinal), inverted for descending sorts. The band split keeps a missing
    /// `search_after` boundary from re-admitting real documents (their keys would collide
    /// with the boundary's low bits otherwise).
    pub fn walk_key(&mut self, doc: u32, want_max: bool, missing: Missing, invert: bool) -> u128 {
        let (missing_group, real_group): (u128, u128) = if missing == Missing::First {
            (0, 1 << 64)
        } else {
            (1 << 64, 0)
        };
        // Sort walks visit documents in ascending order; re-anchor only on a block change
        // or a jump backwards.
        if doc < self.cur || !(self.block_start..self.block_start + BLOCK).contains(&doc) {
            self.enter_block(doc);
            self.cur = self.block_start;
        }
        self.advance_to(doc);
        self.cur = doc.saturating_add(1);
        let count = self.view.count(doc);
        if count == 0 {
            return missing_group;
        }
        let mut first = 0u64;
        let mut last = 0u64;
        for k in 0..count {
            let v = self.take_value();
            if k == 0 {
                first = v;
            }
            last = v;
        }
        let raw = if want_max { last } else { first };
        // numeric raw is the value bits; make it order-preserving
        let low = if self.numeric {
            match self.view.layout.kind {
                DocValuesType::I64 => sortable_i64(raw as i64),
                _ => sortable_f64_bits(raw),
            }
        } else {
            raw
        };
        let low = if invert { !low } else { low };
        real_group | u128::from(low)
    }
}

fn read_u32(data: &[u8], pos: usize) -> Option<u32> {
    let bytes = data.get(pos..pos.saturating_add(4))?;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

fn read_u64(data: &[u8], pos: usize) -> Option<u64> {
    let bytes = data.get(pos..pos.saturating_add(8))?;
    Some(u64::from_le_bytes(bytes.try_into().ok()?))
}

// ---------------------------------------------------------------------------
// Legacy v1/v2 columns (single-valued, tag per document)
// ---------------------------------------------------------------------------

fn take<const N: usize>(input: &mut Cursor<&[u8]>) -> Result<[u8; N]> {
    let mut b = [0; N];
    input
        .read_exact(&mut b)
        .map_err(|_| corrupt("truncated doc values"))?;
    Ok(b)
}

/// Decodes a v1/v2 column file into per-document value lists (0 or 1 entries each).
pub(crate) fn decode_legacy(data: &[u8], max_doc: u32, fields: &FieldInfos) -> Result<Columns> {
    verify_checksum(data, ".dvm")?;
    let start = check_header(data, CODEC, 1, ".dvm")?;
    let body = data
        .get(start..data.len().saturating_sub(FOOTER_LEN))
        .ok_or_else(|| corrupt("truncated doc values"))?;
    let mut input = Cursor::new(body);
    let count = u32::from_le_bytes(take(&mut input)?);
    if usize_from(count) > fields.len() || u32::from_le_bytes(take(&mut input)?) != max_doc {
        return Err(corrupt("invalid doc values counts"));
    }
    let mut columns = Columns::new();
    for _ in 0..count {
        let number = u32::from_le_bytes(take(&mut input)?);
        let kind = fields
            .by_number(number)
            .and_then(|f| f.doc_values)
            .ok_or_else(|| corrupt("unknown doc values field"))?;
        let mut values = Vec::new();
        for _ in 0..max_doc {
            let [tag] = take(&mut input)?;
            let value = match (tag, kind) {
                (0, _) => None,
                (1, DocValuesType::I64) => {
                    Some(SortValue::I64(i64::from_le_bytes(take(&mut input)?)))
                }
                (2, DocValuesType::F64) => {
                    let value = f64::from_le_bytes(take(&mut input)?);
                    if !value.is_finite() {
                        return Err(corrupt("nonfinite doc value"));
                    }
                    Some(SortValue::F64(value))
                }
                (3, DocValuesType::Keyword) => {
                    let len = usize_from(u32::from_le_bytes(take(&mut input)?));
                    let pos =
                        usize::try_from(input.position()).map_err(|_| corrupt("invalid offset"))?;
                    let bytes = body
                        .get(pos..pos.saturating_add(len))
                        .ok_or_else(|| corrupt("truncated keyword"))?;
                    input.set_position(
                        u64::try_from(pos.saturating_add(len))
                            .map_err(|_| corrupt("invalid offset"))?,
                    );
                    Some(SortValue::Keyword(
                        String::from_utf8(bytes.to_vec())
                            .map_err(|_| corrupt("invalid keyword"))?,
                    ))
                }
                _ => return Err(corrupt("invalid doc value type")),
            };
            values.push(value.map(|v| vec![v]).unwrap_or_default());
        }
        if columns.insert(number, values).is_some() {
            return Err(corrupt("duplicate doc value column"));
        }
    }
    if usize::try_from(input.position()).ok() != Some(body.len()) {
        return Err(corrupt("trailing doc values"));
    }
    Ok(columns)
}

// ---------------------------------------------------------------------------
// Numeric range index
// ---------------------------------------------------------------------------

pub(crate) struct NumericIndex(Vec<(SortValue, u32)>);

impl NumericIndex {
    /// Builds the sorted (value, doc) index; `pairs` may repeat docs (multi-valued).
    pub(crate) fn new(mut pairs: Vec<(SortValue, u32)>) -> Self {
        pairs.sort_unstable_by(|a, b| a.0.compare(&b.0));
        Self(pairs)
    }

    /// Document IDs with any value inside the bounds, ascending, deduplicated.
    pub(crate) fn range(&self, lower: &Bound<SortValue>, upper: &Bound<SortValue>) -> Vec<u32> {
        let start = self.0.partition_point(|(v, _)| match lower {
            Bound::Unbounded => false,
            Bound::Included(x) => v.compare(x).is_lt(),
            Bound::Excluded(x) => !v.compare(x).is_gt(),
        });
        let end = self.0.partition_point(|(v, _)| match upper {
            Bound::Unbounded => true,
            Bound::Included(x) => !v.compare(x).is_gt(),
            Bound::Excluded(x) => v.compare(x).is_lt(),
        });
        let mut docs: Vec<u32> = self
            .0
            .get(start..end)
            .unwrap_or_default()
            .iter()
            .map(|(_, d)| *d)
            .collect();
        docs.sort_unstable();
        docs.dedup();
        docs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field_info(kind: DocValuesType) -> FieldInfos {
        let mut fields = FieldInfos::default();
        fields
            .insert(crate::index::field_infos::FieldInfo {
                doc_values: Some(kind),
                name: "f".into(),
                number: 0,
                index_options: crate::IndexOptions::None,
                has_norms: false,
                point_kind: None,
                vector: None,
                dv_multi: false,
            })
            .expect("insert");
        fields
    }

    fn i64s(docs: &[Vec<i64>]) -> Vec<Vec<SortValue>> {
        docs.iter()
            .map(|d| d.iter().map(|v| SortValue::I64(*v)).collect())
            .collect()
    }

    #[test]
    fn multi_valued_and_missing_roundtrip() {
        let docs = vec![
            vec![3_i64, 1, 2],
            vec![],
            vec![-9],
            vec![100, 100],
            vec![5, 4, 6, 0],
        ];
        let values = i64s(&docs);
        let mut columns = Columns::new();
        columns.insert(0, values);
        let bytes = encode(&columns, 5).expect("encode");
        let parsed = parse_columns(&bytes, 5, &field_info(DocValuesType::I64)).expect("parse");
        let view = ColumnView::new(parsed.columns.get(&0).expect("column"), &bytes);
        for (doc, want) in docs.iter().enumerate() {
            let doc = doc as u32;
            let mut sorted: Vec<SortValue> = want.iter().map(|v| SortValue::I64(*v)).collect();
            sorted.sort_unstable_by(SortValue::compare);
            assert_eq!(view.all_values(doc), sorted, "doc {doc}");
            assert_eq!(view.count(doc) as usize, want.len());
        }
        assert_eq!(view.count(5), 0);
        assert_eq!(view.docs_with_values(), vec![0, 2, 3, 4]);
    }

    #[test]
    fn keyword_dictionary_roundtrip() {
        let docs = [vec!["b", "a"], vec![], vec!["a"], vec!["z", "a", "m"]];
        let values: Vec<Vec<SortValue>> = docs
            .iter()
            .map(|d| d.iter().map(|s| SortValue::Keyword((*s).into())).collect())
            .collect();
        let mut columns = Columns::new();
        columns.insert(0, values);
        let bytes = encode(&columns, 4).expect("encode");
        let parsed = parse_columns(&bytes, 4, &field_info(DocValuesType::Keyword)).expect("parse");
        let view = ColumnView::new(parsed.columns.get(&0).expect("column"), &bytes);
        let got: Vec<Vec<&[u8]>> = (0..4)
            .map(|doc| {
                let c = view.count(doc);
                (0..c).filter_map(|i| view.term_at(doc, i)).collect()
            })
            .collect();
        assert_eq!(
            got,
            vec![
                vec![b"a".as_ref(), b"b".as_ref()],
                vec![],
                vec![b"a".as_ref()],
                vec![b"a".as_ref(), b"m".as_ref(), b"z".as_ref()]
            ]
        );
        assert_eq!(
            view.selector_key(3, false)
                .map(|k| k.compare(&DvKey::Bytes(b"a"))),
            Some(Ordering::Equal)
        );
    }

    #[test]
    fn binary_and_f64_roundtrip() {
        let docs = [vec![1.5, -2.0], vec![], vec![0.0]];
        let values: Vec<Vec<SortValue>> = docs
            .iter()
            .map(|d| d.iter().map(|v| SortValue::F64(*v)).collect())
            .collect();
        let mut columns = Columns::new();
        columns.insert(0, values);
        let bytes = encode(&columns, 3).expect("encode");
        let parsed = parse_columns(&bytes, 3, &field_info(DocValuesType::F64)).expect("parse");
        let view = ColumnView::new(parsed.columns.get(&0).expect("column"), &bytes);
        assert_eq!(view.numeric_at(0, 0), Some(SortValue::F64(-2.0)));
        assert_eq!(view.numeric_at(0, 1), Some(SortValue::F64(1.5)));
        assert_eq!(
            view.selector_key(2, true)
                .map(|k| k.compare(&DvKey::F64(0.0))),
            Some(Ordering::Equal)
        );

        let bins: Vec<Vec<SortValue>> = vec![
            vec![SortValue::Binary(vec![3, 1])],
            vec![SortValue::Binary(vec![1, 9, 9])],
            vec![],
        ];
        let mut columns = Columns::new();
        columns.insert(0, bins);
        let bytes = encode(&columns, 3).expect("encode");
        let parsed = parse_columns(&bytes, 3, &field_info(DocValuesType::Binary)).expect("parse");
        let view = ColumnView::new(parsed.columns.get(&0).expect("column"), &bytes);
        assert_eq!(view.term_at(1, 0), Some(b"\x01\x09\x09".as_ref()));
        assert_eq!(view.term_at(2, 0), None);
    }

    /// Three columns of mixed kinds in one file over 97 documents (seven blocks), the
    /// shape that caught anchor-alignment and dedup-count bugs.
    #[test]
    fn multi_column_mixed_kinds_roundtrip() {
        let max_doc = 97u32;
        let kw_docs: Vec<Vec<&str>> = (0..97)
            .map(|d| match d % 7 {
                0 => vec!["k4"],
                1 => vec!["k1"],
                2 => vec!["k0", "k2"],
                3 => vec![],
                4 => vec!["k0"],
                5 => vec!["k3", "k4"],
                _ => vec!["k2", "k4", "k1"],
            })
            .collect();
        let kw: Vec<Vec<SortValue>> = kw_docs
            .iter()
            .map(|d| d.iter().map(|s| SortValue::Keyword((*s).into())).collect())
            .collect();
        let n: Vec<Vec<SortValue>> = (0..97)
            .map(|d| {
                (0..d % 3)
                    .map(|k| SortValue::I64(i64::from(d) + i64::from(k) * 7))
                    .collect()
            })
            .collect();
        let bin: Vec<Vec<SortValue>> = (0..97)
            .map(|d| {
                if d % 3 == 0 {
                    vec![SortValue::Binary(vec![d as u8, 9])]
                } else {
                    vec![]
                }
            })
            .collect();
        let mut columns = Columns::new();
        columns.insert(3, bin);
        columns.insert(4, n);
        columns.insert(5, kw);
        let bytes = encode(&columns, max_doc).expect("encode");
        let mut fields = FieldInfos::default();
        for (num, kind) in [
            (3u32, DocValuesType::Binary),
            (4, DocValuesType::I64),
            (5, DocValuesType::Keyword),
        ] {
            fields
                .insert(crate::index::field_infos::FieldInfo {
                    doc_values: Some(kind),
                    name: format!("f{num}"),
                    number: num,
                    index_options: crate::IndexOptions::None,
                    has_norms: false,
                    point_kind: None,
                    vector: None,
                    dv_multi: false,
                })
                .unwrap();
        }
        let parsed = parse_columns(&bytes, max_doc, &fields).expect("parse");
        let view = ColumnView::new(parsed.columns.get(&5).expect("kw column"), &bytes);
        for (d, want_terms) in kw_docs.iter().enumerate() {
            let mut want: Vec<&[u8]> = want_terms.iter().map(|s| s.as_bytes()).collect();
            want.sort_unstable();
            want.dedup();
            let got: Vec<&[u8]> = (0..view.count(d as u32))
                .filter_map(|i| view.term_at(d as u32, i))
                .collect();
            assert_eq!(got, want, "doc {d}");
        }
        let n_view = ColumnView::new(parsed.columns.get(&4).expect("n column"), &bytes);
        for d in 0..97u32 {
            let mut want: Vec<i64> = (0..d % 3)
                .map(|k| i64::from(d) + i64::from(k) * 7)
                .collect();
            want.sort_unstable();
            let got: Vec<i64> = (0..n_view.count(d))
                .filter_map(|i| match n_view.numeric_at(d, i) {
                    Some(SortValue::I64(v)) => Some(v),
                    _ => None,
                })
                .collect();
            assert_eq!(got, want, "doc {d}");
        }
    }

    #[test]
    fn table_and_block_encodings_both_exercise() {
        // Fewer than 16 distinct values takes the table path; the all-i64::MAX sequence
        // below takes blocks with bpv 0. Both must roundtrip through random access.
        let mut docs: Vec<Vec<i64>> = (0..40)
            .map(|d| vec![i64::from(d % 10), i64::from(d)])
            .collect();
        docs.push(vec![i64::MAX; 3]);
        let values = i64s(&docs);
        let mut columns = Columns::new();
        columns.insert(0, values);
        let bytes = encode(&columns, u32::try_from(docs.len()).unwrap()).expect("encode");
        let parsed = parse_columns(
            &bytes,
            u32::try_from(docs.len()).unwrap(),
            &field_info(DocValuesType::I64),
        )
        .expect("parse");
        let view = ColumnView::new(parsed.columns.get(&0).expect("column"), &bytes);
        for (d, want) in docs.iter().enumerate() {
            let mut sorted = want.clone();
            sorted.sort_unstable();
            for (i, v) in sorted.iter().enumerate() {
                assert_eq!(
                    view.numeric_at(d as u32, i as u32),
                    Some(SortValue::I64(*v))
                );
            }
        }
    }
}
