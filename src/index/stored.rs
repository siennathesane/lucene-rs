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

use crate::codec::lz4;
use crate::codec::store::{In, Out};
use crate::document::FieldValue;
use crate::error::{Result, corrupt};
use crate::index::codec_util::{FOOTER_LEN, check_header, write_footer, write_header};
use crate::num::{u32_from, usize_from};

const FDT_CODEC: &str = "LuceneRsStoredFieldsData";
const FDX_CODEC: &str = "LuceneRsStoredFieldsIndex";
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
    data: Out,
    /// Uncompressed bytes of the chunk being accumulated.
    current: Out,
    docs_in_chunk: usize,
    chunk_index: Vec<ChunkIndexEntry>,
    /// (chunk index, offset within the chunk) per document.
    locations: Vec<(u32, u32)>,
}

impl StoredFieldsWriter {
    pub fn new() -> Self {
        let mut data = Out::new();
        write_header(&mut data, FDT_CODEC, VERSION);
        Self {
            records: Vec::new(),
            data,
            current: Out::new(),
            docs_in_chunk: 0,
            chunk_index: Vec::new(),
            locations: Vec::new(),
        }
    }

    pub fn ram_bytes(&self) -> usize {
        self.data
            .buf
            .capacity()
            .saturating_add(self.current.buf.capacity())
            .saturating_add(
                self.records
                    .iter()
                    .map(Vec::capacity)
                    .sum::<usize>()
                    .saturating_add(self.locations.capacity().saturating_mul(8)),
            )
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
    }

    fn push_record(&mut self, record: &[u8]) {
        self.locations.push((
            u32::try_from(self.chunk_index.len()).unwrap_or(u32::MAX),
            u32::try_from(self.current.len()).unwrap_or(u32::MAX),
        ));
        self.current.write_bytes(record);
        self.docs_in_chunk = self.docs_in_chunk.saturating_add(1);
        if self.docs_in_chunk >= DOCS_PER_CHUNK || self.current.len() >= CHUNK_SIZE {
            self.flush_chunk();
        }
    }

    fn flush_chunk(&mut self) {
        if self.docs_in_chunk == 0 {
            return;
        }
        let compressed = lz4::compress(&self.current.buf);
        self.chunk_index.push(ChunkIndexEntry {
            file_offset: u64::try_from(self.data.len()).unwrap_or(u64::MAX),
            uncompressed_len: u32::try_from(self.current.len()).unwrap_or(u32::MAX),
        });
        self.data
            .write_vlong(u64::try_from(compressed.len()).unwrap_or(u64::MAX));
        self.data
            .write_vint(u32::try_from(self.current.len()).unwrap_or(u32::MAX));
        self.data
            .write_vint(u32::try_from(self.docs_in_chunk).unwrap_or(u32::MAX));
        self.data.write_bytes(&compressed);
        self.current.clear();
        self.docs_in_chunk = 0;
    }

    /// Returns the `.fdt` and `.fdx` file contents.
    pub fn finish(mut self) -> Result<(Vec<u8>, Vec<u8>)> {
        let records = std::mem::take(&mut self.records);
        for record in &records {
            self.push_record(record);
        }
        self.flush_chunk();
        let docs = u32_from(self.locations.len(), "documents")?;
        write_footer(&mut self.data);
        let mut fdx = Out::new();
        write_header(&mut fdx, FDX_CODEC, VERSION);
        fdx.write_vint(docs);
        fdx.write_vint(u32_from(self.chunk_index.len(), "stored fields chunks")?);
        let mut prev = 0u64;
        for entry in &self.chunk_index {
            fdx.write_vlong(entry.file_offset.saturating_sub(prev));
            fdx.write_vint(entry.uncompressed_len);
            prev = entry.file_offset;
        }
        let mut prev_chunk = 0u32;
        for &(chunk, off) in &self.locations {
            fdx.write_vint(chunk.saturating_sub(prev_chunk));
            fdx.write_vint(off);
            prev_chunk = chunk;
        }
        write_footer(&mut fdx);
        Ok((self.data.buf, fdx.buf))
    }
}

/// The parsed `.fdx`: chunk file offsets plus each document's chunk and in-chunk offset.
/// Parsed once at segment open; [`StoredFieldsReader`] borrows it.
pub struct StoredIndex {
    chunk_offsets: Vec<u64>,
    /// (chunk, offset in chunk) per document.
    locations: Vec<(u32, u32)>,
}

impl StoredIndex {
    /// Parses `.fdx` once per segment open.
    pub(crate) fn parse(fdx: &[u8], max_doc: u32) -> Result<Self> {
        let start = check_header(fdx, FDX_CODEC, VERSION, ".fdx")?;
        let mut i = In::new(fdx, start);
        if i.read_vint() != max_doc {
            return Err(corrupt(".fdx: wrong document count"));
        }
        let n_chunks = usize::try_from(i.read_vint()).unwrap_or(0);
        let mut chunk_offsets = Vec::with_capacity(n_chunks);
        let mut prev = 0u64;
        for _ in 0..n_chunks {
            prev += i.read_vlong();
            chunk_offsets.push(prev);
            let _uncompressed_len = i.read_vint();
        }
        let mut locations = Vec::with_capacity(usize_from(max_doc));
        let mut prev_chunk = 0u32;
        for _ in 0..max_doc {
            let chunk = prev_chunk.saturating_add(i.read_vint());
            locations.push((chunk, i.read_vint()));
            prev_chunk = chunk;
        }
        if fdx.len().saturating_sub(i.pos) < FOOTER_LEN {
            return Err(corrupt(".fdx: truncated"));
        }
        Ok(Self {
            chunk_offsets,
            locations,
        })
    }
}

/// Per-call view over the mapped `.fdt`, the shared [`StoredIndex`], and the reader's
/// chunk cache (which persists across fetches, mutex-guarded in the `SegmentReader`).
pub struct StoredFieldsReader<'a> {
    fdt: &'a [u8],
    index: &'a StoredIndex,
    cache: &'a std::sync::Mutex<(u32, Vec<u8>)>,
}

/// Validates the mapped `.fdt` header at segment open.
pub fn check_fdt(fdt: &[u8]) -> Result<()> {
    check_header(fdt, FDT_CODEC, VERSION, ".fdt")?;
    Ok(())
}

impl<'a> StoredFieldsReader<'a> {
    #![allow(clippy::significant_drop_tightening)] // the chunk guard spans the accessor

    pub(crate) fn open(
        fdt: &'a [u8],
        index: &'a StoredIndex,
        cache: &'a std::sync::Mutex<(u32, Vec<u8>)>,
    ) -> Result<Self> {
        check_header(fdt, FDT_CODEC, VERSION, ".fdt")?;
        Ok(Self { fdt, index, cache })
    }

    /// The decompressed chunk holding `doc` (cached). The guard borrows the mutex for the
    /// lifetime of the chunk access.
    fn chunk(&self, chunk: u32) -> Result<std::sync::MutexGuard<'_, (u32, Vec<u8>)>> {
        let mut guard = self
            .cache
            .lock()
            .map_err(|_| corrupt("stored cache poisoned"))?;
        if guard.0 != chunk {
            let at = usize::try_from(chunk)
                .ok()
                .filter(|i| *i < self.index.chunk_offsets.len())
                .ok_or_else(|| {
                    corrupt(format!(
                        "stored fields: chunk {chunk} out of range {}",
                        self.index.chunk_offsets.len()
                    ))
                })?;
            let start = usize::try_from(self.index.chunk_offsets[at])
                .map_err(|_| corrupt(".fdt offset"))?;
            let mut i = In::new(self.fdt, start);
            let compressed_len = i.read_vlong() as usize;
            let uncompressed_len = i.read_vint() as usize;
            let doc_count = i.read_vint();
            let payload = self
                .fdt
                .get(i.pos..i.pos.saturating_add(compressed_len))
                .ok_or_else(|| corrupt(".fdt: truncated chunk"))?;
            let decompressed = lz4::decompress(payload, uncompressed_len)?;
            if decompressed.len() != uncompressed_len {
                return Err(corrupt(".fdt: chunk length mismatch"));
            }
            let _ = doc_count;
            guard.0 = chunk;
            guard.1 = decompressed;
        }
        Ok(guard)
    }

    /// The encoded record of `doc` (a slice of the cached chunk).
    pub fn raw(&self, doc: u32) -> Result<Vec<u8>> {
        let (chunk, off) = self
            .index
            .locations
            .get(usize::try_from(doc).map_err(|_| corrupt("stored fields: doc out of range"))?)
            .copied()
            .ok_or_else(|| corrupt("stored fields: doc out of range"))?;
        let guard = self.chunk(chunk)?;
        let data = &*guard;
        let at = usize::try_from(doc).unwrap_or(0);
        let end = if at + 1 < self.index.locations.len()
            && self
                .index
                .locations
                .get(at + 1)
                .is_some_and(|next| next.0 == chunk)
        {
            usize::try_from(self.index.locations[at + 1].1)
                .map_err(|_| corrupt("stored fields: offset out of range"))?
        } else {
            data.1.len()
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
}
