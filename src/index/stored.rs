//! Stored fields: per document, the stored values as (field number, typed value) records.
//! Documents are grouped into chunks of up to 128 docs / 16 KB uncompressed (Lucene's
//! `Lucene90StoredFieldsFormat` layout), LZ4-compressed (see [`crate::codec::lz4`]), and
//! written to `.fdt`; `.fdx` carries per-chunk file offsets plus each document's chunk and
//! in-chunk offset.
//!
//! `.fdt`/`.fdx` format version 2 (version 1 was uncompressed and is no longer written).

// Codec file ported to Lucene's chunked layout: offsets and integer casts sit on hot
// paths, so the numeric lints are relaxed here (slice indexing stays bounds-checked).
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::indexing_slicing,
    clippy::unwrap_used
)]

use crate::codec::store::{In, Out};
use crate::document::FieldValue;
use crate::error::{Result, corrupt};
use crate::index::codec_util::write_header;
use crate::num::{u32_from, usize_from};

const FDT_CODEC: &str = "LuceneRsStoredFieldsData";
const VERSION: u32 = 2;

/// Lucene's `DEFAULT_DOCS_PER_CHUNK`.
const DOCS_PER_CHUNK: usize = 128;
/// Lucene's `DEFAULT_CHUNK_SIZE`.
const CHUNK_SIZE: usize = 1 << 14;

pub const T_TEXT: u8 = 0;
pub const T_BYTES: u8 = 1;
pub const T_I64: u8 = 2;
pub const T_F64: u8 = 3;

struct ChunkIndexEntry {
    file_offset: u64,
    uncompressed_len: u32,
}

pub struct StoredFieldsWriter {
    /// Encoded record per document (leading field-count vInt included), in document
    /// order. Chunks are only cut in `finish`, so `set_order` can permute documents
    /// before anything is laid out.
    records: Vec<Vec<u8>>,
    /// Cached sum of the records' heap capacities — the per-document ram check
    /// reads this; recomputing the sum per call was O(documents²) per flush cycle.
    records_ram: usize,
    data: Out,
    /// Uncompressed bytes of the chunk being accumulated.
    current: Out,
    /// (chunk index, offset within the chunk) per document.
    locations: Vec<(u32, u32)>,
}

impl StoredFieldsWriter {
    pub fn new() -> Self {
        let mut data = Out::new();
        write_header(&mut data, FDT_CODEC, VERSION);
        Self {
            records: Vec::new(),
            records_ram: 0,
            data,
            current: Out::new(),
            locations: Vec::new(),
        }
    }

    #[allow(clippy::missing_const_for_fn)] // the cached sum reads runtime-mutated state
    pub fn ram_bytes(&self) -> usize {
        self.data
            .buf
            .capacity()
            .saturating_add(self.current.buf.capacity())
            .saturating_add(self.records_ram)
            .saturating_add(self.locations.capacity().saturating_mul(8))
    }

    pub fn add_document<'a>(
        &mut self,
        fields: impl IntoIterator<Item = (u32, &'a FieldValue)>,
    ) -> Result<()> {
        let mut record = Out::new();
        let mut count = 0u32;
        for (number, value) in fields {
            count = count.saturating_add(1);
            record.write_vint(number);
            match value {
                FieldValue::Text(s) => {
                    record.write_byte(T_TEXT);
                    record.write_vint(u32_from(s.len(), "bytes in a stored value")?);
                    record.write_bytes(s.as_bytes());
                }
                FieldValue::Bytes(b) => {
                    record.write_byte(T_BYTES);
                    record.write_vint(u32_from(b.len(), "bytes in a stored value")?);
                    record.write_bytes(b);
                }
                FieldValue::I64(v) => {
                    record.write_byte(T_I64);
                    record.write_zlong(*v);
                }
                FieldValue::F64(v) => {
                    record.write_byte(T_F64);
                    record.write_long(v.to_bits());
                }
            }
        }
        let mut full = Out::new();
        full.write_vint(count);
        full.write_bytes(&record.buf);
        self.records_ram += full.buf.capacity();
        self.records.push(full.buf);
        Ok(())
    }

    /// The per-document raw records (each leading with its field-count vInt), in
    /// document order; the Lucene-format flush decodes them.
    pub fn records(&self) -> &[Vec<u8>] {
        &self.records
    }

    /// Appends an already-encoded record (used by merges); the record carries its
    /// leading field-count vInt.
    pub fn add_raw(&mut self, record: &[u8]) {
        self.records_ram += record.len();
        self.records.push(record.to_vec());
    }

    /// Reorders documents (`order` maps new document ID -> old document ID). Used by the
    /// index sort at flush time, before any chunk is cut.
    pub fn set_order(&mut self, order: &[u32]) {
        let old = std::mem::take(&mut self.records);
        self.records = order
            .iter()
            .map(|&o| old[usize::try_from(o).unwrap_or(usize::MAX)].clone())
            .collect();
        // once per flush cycle: re-sum the reordered records' capacities
        self.records_ram = self.records.iter().map(Vec::capacity).sum();
    }
}

/// Decodes one native stored record into (field number, value) pairs.
pub fn decode_record(rec: &[u8]) -> Result<Vec<(u32, FieldValue)>> {
    let mut i = In::new(rec, 0);
    let take = |i: &mut In<'_>| -> Result<Vec<u8>> {
        let len = usize_from(i.read_vint());
        let end = i.pos.saturating_add(len);
        let b = rec
            .get(i.pos..end)
            .ok_or_else(|| corrupt("stored fields: truncated value"))?
            .to_vec();
        i.pos = end;
        Ok(b)
    };
    let n = i.read_vint();
    let mut out = Vec::new();
    for _ in 0..n {
        let number = i.read_vint();
        let v = match i.read_byte() {
            T_TEXT => FieldValue::Text(
                String::from_utf8(take(&mut i)?)
                    .map_err(|_| corrupt("stored fields: bad UTF-8"))?,
            ),
            T_BYTES => FieldValue::Bytes(take(&mut i)?),
            T_I64 => FieldValue::I64(i.read_zlong()),
            T_F64 => FieldValue::F64(f64::from_bits(i.read_long())),
            t => return Err(corrupt(format!("stored fields: unknown type {t}"))),
        };
        let start =
            usize::try_from(off).map_err(|_| corrupt("stored fields: offset out of range"))?;
        data.1
            .get(start..end.max(start))
            .map(<[u8]>::to_vec)
            .ok_or_else(|| corrupt("stored fields: truncated record"))
    }

    pub fn document(&self, doc: u32) -> Result<Vec<(u32, FieldValue)>> {
        decode_record(&self.raw(doc)?)
    }
}

/// Decodes one native stored record into (field number, value) pairs.
pub fn decode_record(rec: &[u8]) -> Result<Vec<(u32, FieldValue)>> {
    let mut i = In::new(rec, 0);
    let take = |i: &mut In<'_>| -> Result<Vec<u8>> {
        let len = usize_from(i.read_vint());
        let end = i.pos.saturating_add(len);
        let b = rec
            .get(i.pos..end)
            .ok_or_else(|| corrupt("stored fields: truncated value"))?
            .to_vec();
        i.pos = end;
        Ok(b)
    };
    let n = i.read_vint();
    let mut out = Vec::new();
    for _ in 0..n {
        let number = i.read_vint();
        let v = match i.read_byte() {
            T_TEXT => FieldValue::Text(
                String::from_utf8(take(&mut i)?)
                    .map_err(|_| corrupt("stored fields: bad UTF-8"))?,
            ),
            T_BYTES => FieldValue::Bytes(take(&mut i)?),
            T_I64 => FieldValue::I64(i.read_zlong()),
            T_F64 => FieldValue::F64(f64::from_bits(i.read_long())),
            t => return Err(corrupt(format!("stored fields: unknown type {t}"))),
        };
        out.push((number, v));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::document::Field;

    #[test]
    fn stored_v2_roundtrip_single_chunk() {
        let mut w = StoredFieldsWriter::new();
        let doc = crate::document::Document::new()
            .with(Field::text(
                "title",
                "Hello Wörld",
                crate::document::Store::Yes,
            ))
            .with(Field::stored("n", -42i64));
        w.add_document(doc.fields().iter().map(|f| {
            let num = match f.name.as_str() {
                "title" => 1,
                _ => 2,
            };
            (num, &f.value)
        }))
        .unwrap();
        let (fdt, fdx) = w.finish().unwrap();
        let index = StoredIndex::parse(&fdx, 1).unwrap();
        let cache = std::sync::Mutex::new((u32::MAX, Vec::new()));
        let r = StoredFieldsReader::open(&fdt, &index, &cache).unwrap();
        let got = r.document(0).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].0, 1);
        assert_eq!(got[0].1.as_str(), Some("Hello Wörld"));
        assert_eq!(got[1].1.as_i64(), Some(-42));
    }
    Ok(out)
}
