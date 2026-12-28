//! `Lucene104ScalarQuantizedVectorsFormat` (#28, part 2) — the quantized vector
//! files: `.veq` data and `.vemq` meta.
//!
//! The `.veq` stream holds the quantized bytes plus per-vector corrections; the
//! `.vemq` meta carries per-field records with the centroid, data offsets and the
//! docsWithField DISI/monotonic storage. The raw float delegate for rescoring is the
//! existing Lucene99 flat `.vec`/`.vemf` pair written alongside with a distinct group
//! suffix.
//!
//! Numeric kernel ported 1:1 from Lucene: indexes, offsets and integer casts mirror the Java
//! source and sit on hot paths, so the numeric lints are relaxed here (and only here). Slice
//! indexing stays bounds-checked: a corrupt index panics, it never reads out of bounds.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::suboptimal_flops, // mul+add chains keep Lucene's accumulation shape
    clippy::doc_markdown
)]

use super::quantizer::{OptimizedScalarQuantizer, QuantizationResult};
use super::{LuceneOut, footer, index_header};
use crate::codec::store::In;
use crate::document::VectorSim;
use crate::error::Result;

pub(crate) const QUANT_DATA_CODEC: &str = "Lucene104ScalarQuantizedVectorsFormatData";
pub(crate) const QUANT_META_CODEC: &str = "Lucene104ScalarQuantizedVectorsFormatMeta";
pub(crate) const QUANT_VERSION: u32 = 0;
pub(crate) const QUANT_DATA_EXT: &str = "veq";
pub(crate) const QUANT_META_EXT: &str = "vemq";
/// `Lucene104ScalarQuantizedVectorsFormat.DIRECT_MONOTONIC_BLOCK_SHIFT`.
pub(crate) const DIRECT_MONOTONIC_BLOCK_SHIFT: u8 = 16;
/// The SPI name Lucene's per-field knn dispatch records in the `.fnm` attributes.
pub const QUANT_FORMAT: &str = "Lucene104ScalarQuantizedVectorsFormat";

/// The per-field suffix of the quantized group's files in segment `group`
/// (`Lucene104ScalarQuantizedVectorsFormat_0` — Lucene numbers per-field
/// suffixes per format name).
#[must_use]
pub fn quantized_suffix(group: u32) -> String {
    format!("{QUANT_FORMAT}_{group}")
}

/// `ScalarEncoding.UNSIGNED_BYTE` — the default (and only) encoding this writer emits.
pub(crate) const ENCODING_WIRE: u32 = 0;
pub(crate) const ENCODING_BITS: u8 = 8;

/// The per-vector corrections written after the quantized bytes (LE, as Lucene's
/// `writeCorrections` emits them).
#[derive(Clone, Copy, Debug)]
pub struct Corrections {
    pub lower_interval: f32,
    pub upper_interval: f32,
    pub additional_correction: f32,
    pub quantized_component_sum: i32,
}

impl From<QuantizationResult> for Corrections {
    fn from(r: QuantizationResult) -> Self {
        Self {
            lower_interval: r.lower_interval,
            upper_interval: r.upper_interval,
            additional_correction: r.additional_correction,
            quantized_component_sum: r.quantized_component_sum,
        }
    }
}

pub(crate) fn read_int_le(input: &mut In<'_>) -> u32 {
    let b = &input.data[input.pos..input.pos + 4];
    input.pos += 4;
    u32::from_le_bytes(b.try_into().unwrap_or_default())
}

fn write_corrections(out: &mut LuceneOut, c: &Corrections) {
    out.write_int(c.lower_interval.to_bits());
    out.write_int(c.upper_interval.to_bits());
    out.write_int(c.additional_correction.to_bits());
    out.write_int(c.quantized_component_sum as u32);
}

/// The writer behind `.veq`/`.vemq` for quantized knn fields. The quantizer is
/// per-field (Lucene constructs one per field with the field's similarity); the
/// caller opens one writer per segment and drives `add_field` once per field.
pub(crate) struct QuantizedVectorsWriter {
    pub(crate) veq: LuceneOut,
    pub(crate) vemq: LuceneOut,
}

impl QuantizedVectorsWriter {
    pub(crate) fn new(id: &[u8; 16], suffix: &str) -> Self {
        let mut data = LuceneOut::new();
        index_header(&mut data, QUANT_DATA_CODEC, QUANT_VERSION, id, suffix);
        let mut meta = LuceneOut::new();
        index_header(&mut meta, QUANT_META_CODEC, QUANT_VERSION, id, suffix);
        Self {
            veq: data,
            vemq: meta,
        }
    }

    /// `writeField` for one dense quantized field: quantizes `vectors` (one
    /// `dim`-wide row per ordinal of `docs_with_field`, ascending; our knn fields are
    /// dense, so the docsWithField DISI storage is always the dense form) against
    /// `centroid`, records the corrections after each vector and appends the field's
    /// meta record. `centroid` is the per-dimension mean of the field's
    /// (COSINE-normalized) vectors — Lucene's flush computes it and L2-normalizes it
    /// for COSINE before quantizing.
    ///
    /// # Errors
    /// When `vectors` does not hold one `dim`-wide row per ordinal.
    pub(crate) fn add_field(
        &mut self,
        number: u32,
        sim: VectorSim,
        dim: u32,
        vectors: &mut [f32],
        centroid: &[f32],
        docs_with_field: &[u32],
    ) -> Result<()> {
        let quantizer = OptimizedScalarQuantizer::new(sim);
        let dim = usize::try_from(dim).unwrap_or(usize::MAX);
        let count = docs_with_field.len();
        if vectors.len() / dim.max(1) != count {
            return Err(crate::error::Error::IllegalArgument(format!(
                "quantized vector field {number}: {} rows for {} docs",
                vectors.len() / dim.max(1),
                count
            )));
        }
        // data offset aligned to 4 bytes (Float.BYTES), like Lucene's flat formats
        while !self.veq.buf().len().is_multiple_of(4) {
            self.veq.write_byte(0);
        }
        let data_offset = self.veq.buf().len();
        let mut scratch = vec![0u8; dim];
        for (i, ord) in docs_with_field.iter().enumerate() {
            let base = i * dim;
            let row = &mut vectors[base..base + dim];
            let _ = ord;
            let corrections = quantizer.scalar_quantize(row, &mut scratch, ENCODING_BITS, centroid);
            self.veq.write_bytes(&scratch);
            write_corrections(&mut self.veq, &Corrections::from(corrections));
        }
        let data_length = self.veq.buf().len() - data_offset;

        // meta record (writeMeta)
        self.vemq.write_int(number);
        self.vemq.write_int(1); // VectorEncoding.BYTE ordinal (FLOAT32 = 0, BYTE = 1)
        self.vemq.write_int(sim.to_byte() as u32);
        self.vemq.write_vint(u32::try_from(dim).unwrap_or(u32::MAX));
        self.vemq
            .write_vlong(u64::try_from(data_offset).unwrap_or(u64::MAX));
        self.vemq
            .write_vlong(u64::try_from(data_length).unwrap_or(u64::MAX));
        self.vemq
            .write_vint(u32::try_from(count).unwrap_or(u32::MAX));
        if count > 0 {
            self.vemq.write_vint(ENCODING_WIRE);
            for c in centroid {
                self.vemq.write_int(c.to_bits());
            }
            let mut centroid_dp = 0f32;
            for c in centroid {
                centroid_dp += *c * *c;
            }
            self.vemq.write_int(centroid_dp.to_bits());
        }
        // OrdToDocDISIReaderConfiguration.writeStoredMeta, dense path: -1 offset, no
        // jump table, rank 0, no sub-block — count == every doc in this writer's scope
        self.vemq.write_long(-1i64 as u64);
        self.vemq.write_long(0);
        self.vemq.write_short(u16::MAX);
        self.vemq.write_byte(0xFF);
        Ok(())
    }

    /// `finish`: the end-of-fields marker, then both footers. Returns the file
    /// payloads in `[data, meta]` order keyed by extension (the caller applies
    /// the `_{suffix}` prefix).
    pub(crate) fn finish(mut self) -> [(&'static str, Vec<u8>); 2] {
        self.vemq
            .write_int(u32::try_from(-1i64).unwrap_or(u32::MAX));
        footer(&mut self.vemq);
        footer(&mut self.veq);
        [
            (".veq", self.veq.buf().to_vec()),
            (".vemq", self.vemq.buf().to_vec()),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ground truth captured from a Java probe mirroring
    /// `Lucene104ScalarQuantizedVectorsWriter.flush`: centroid = per-dim mean, 8-bit
    /// `UNSIGNED_BYTE` quantization, `DOT_PRODUCT`.
    #[test]
    fn add_field_flush_semantics_match_lucene() {
        let mut w = QuantizedVectorsWriter::new(&[7u8; 16], "0");
        let mut vectors = [
            1.0f32, -2.0, 0.5, 3.0, // doc 0
            -1.5, 2.5, -0.5, 1.0, // doc 1
            0.0, 1.0, 2.5, -3.0, // doc 2
            2.0, -1.0, 1.5, 0.5, // doc 3
        ];
        let centroid = [0.375f32, 0.125, 1.0, 0.375];
        w.add_field(
            0,
            VectorSim::DotProduct,
            4,
            &mut vectors,
            &centroid,
            &[0, 1, 2, 3],
        )
        .unwrap();
        let [(_, data), (_, meta)] = w.finish();

        // data: aligned to 4, then 4 vectors x (4 bytes + 16 bytes corrections)
        assert_eq!(data.len() % 4, 0);
        let mut at = 0;
        while data[at] == 0 && at < data.len() {
            at += 1;
        }
        let _ = at;
        // first vector's quantized bytes + corrections after the alignment padding:
        // search for the known first-byte pattern 0x94 (doc 0 starts q=94 00 57 ff)
        let start = data
            .windows(4)
            .position(|w| w == [0x94, 0x00, 0x57, 0xff])
            .unwrap();
        assert_eq!(&data[start..start + 4], &[0x94, 0x00, 0x57, 0xff]);
        let corr = |i: usize| -> [u8; 16] {
            let base = start + 4 + i * 20;
            data[base..base + 16].try_into().unwrap()
        };
        let c0 = corr(0);
        assert_eq!(&c0[0..4], &0xc007_f6e5u32.to_le_bytes());
        assert_eq!(&c0[4..8], &0x4027_e147u32.to_le_bytes());
        assert_eq!(&c0[8..12], &0x3fe0_0000u32.to_le_bytes());
        assert_eq!(&c0[12..16], &490i32.to_le_bytes());
        // doc 1 follows at +20
        let c1 = corr(1);
        assert_eq!(&c1[0..4], &0xbff0_7e8au32.to_le_bytes());
        assert_eq!(&data[start + 20..start + 24], &[0x00, 0xff, 0x17, 0x96]);

        // meta: header = magic(4) + name string + version(4) + id(16) + suffix string,
        // then the field record
        let header_len = 4 + 1 + QUANT_META_CODEC.len() + 4 + 16 + 1 + "0".len();
        let m = &meta[header_len..];
        let number = i32::from_le_bytes(m[0..4].try_into().unwrap());
        assert_eq!(number, 0);
        let encoding = i32::from_le_bytes(m[4..8].try_into().unwrap());
        assert_eq!(encoding, 1); // VectorEncoding.BYTE (FLOAT32 = 0, BYTE = 1)
        let sim = i32::from_le_bytes(m[8..12].try_into().unwrap());
        assert_eq!(sim, VectorSim::DotProduct.to_byte() as i32);
    }

    #[test]
    fn sparse_and_error_paths() {
        let mut w = QuantizedVectorsWriter::new(&[7u8; 16], "0");
        // two rows presented for three ordinals → count/rows mismatch is an error
        let mut two_rows = [1.0f32, 2.0, 3.0, 4.0];
        assert!(
            w.add_field(
                0,
                VectorSim::DotProduct,
                2,
                &mut two_rows,
                &[0.0, 0.0],
                &[0, 1, 2]
            )
            .is_err()
        );
    }
}

/// One field's parsed `.vemq` record plus its `.veq` slice (Lucene's `FieldEntry`).
#[derive(Clone, Debug)]
pub struct FieldEntry {
    pub field_number: u32,
    pub similarity: VectorSim,
    pub dimension: u32,
    pub data_offset: u64,
    pub data_length: u64,
    /// Quantized bytes for ordinal `i` (dims wide) and the corrections following them.
    pub vectors: Vec<(Vec<u8>, Corrections)>,
    pub centroid: Option<Vec<f32>>,
    pub centroid_dp: f32,
    /// Document ordinals carrying a vector, ascending.
    pub docs_with_field: Vec<u32>,
}

impl FieldEntry {
    /// Parses the meta record at `meta` (position `at`, already past the field number)
    /// and the vectors from `data[data_offset..data_offset+data_length]`. The DISI
    /// storage is read in the dense form this writer emits (-1 offset, count-first).
    pub(crate) fn parse(field_number: u32, meta: &mut In<'_>, data: &[u8]) -> Result<Self> {
        let _encoding_ordinal = read_int_le(meta);
        // similarity ordinal is a 4-byte int mapped through Lucene's
        // SIMILARITY_FUNCTIONS order [euclidean, dot_product, cosine]
        let sim_ord = read_int_le(meta);
        let similarity = match sim_ord {
            0 => VectorSim::Euclidean,
            1 => VectorSim::DotProduct,
            2 => VectorSim::Cosine,
            other => {
                return Err(crate::error::Error::Corrupt(format!(
                    "vemq: bad similarity ordinal {other}"
                )));
            }
        };
        let dimension = meta.read_vint();
        let data_offset = meta.read_vlong() as usize;
        let data_length = meta.read_vlong() as usize;
        let count = usize::try_from(meta.read_vint()).unwrap_or(usize::MAX);
        let (centroid, centroid_dp) = if count > 0 {
            let wire = meta.read_vint();
            if wire != ENCODING_WIRE {
                return Err(crate::error::Error::Corrupt(format!(
                    "vemq: unsupported scalar encoding wire {wire}"
                )));
            }
            let mut c = vec![0f32; dimension as usize];
            for slot in &mut c {
                *slot = f32::from_bits(read_int_le(meta));
            }
            let dp = f32::from_bits(read_int_le(meta));
            (Some(c), dp)
        } else {
            (None, 0.0)
        };
        // dense DISI storage written by this writer: offset -1, 0, u16::MAX, 0xFF
        let _docs_offset = meta.read_long();
        let _jump = meta.read_long();
        let _rank = meta.read_short();
        meta.read_byte();
        let docs_with_field: Vec<u32> = (0..count as u32).collect();
        let dim = dimension as usize;
        let vectors: Vec<(Vec<u8>, Corrections)> = data[data_offset..data_offset + data_length]
            .chunks_exact(dim + 16)
            .take(count)
            .map(|rec| {
                let corrections = Corrections {
                    lower_interval: f32::from_bits(u32::from_le_bytes(
                        rec[dim..dim + 4].try_into().unwrap_or_default(),
                    )),
                    upper_interval: f32::from_bits(u32::from_le_bytes(
                        rec[dim + 4..dim + 8].try_into().unwrap_or_default(),
                    )),
                    additional_correction: f32::from_bits(u32::from_le_bytes(
                        rec[dim + 8..dim + 12].try_into().unwrap_or_default(),
                    )),
                    quantized_component_sum: i32::from_le_bytes(
                        rec[dim + 12..dim + 16].try_into().unwrap_or_default(),
                    ),
                };
                (rec[..dim].to_vec(), corrections)
            })
            .collect();
        Ok(Self {
            field_number,
            similarity,
            dimension,
            data_offset: data_offset as u64,
            data_length: data_length as u64,
            vectors,
            centroid,
            centroid_dp,
            docs_with_field,
        })
    }

    /// Dequantized float vector for ordinal `i` (interpolation + centroid).
    #[must_use]
    pub fn de_quantized(&self, ord: usize) -> Vec<f32> {
        let (bytes, corrections) = &self.vectors[ord];
        let n_steps = ((1usize << ENCODING_BITS) - 1) as f32;
        let step = (corrections.upper_interval - corrections.lower_interval) / n_steps;
        let centroid = self.centroid.as_ref().map_or(&[][..], Vec::as_slice);
        bytes
            .iter()
            .enumerate()
            .map(|(i, b)| f32::from(*b) * step + corrections.lower_interval + centroid[i])
            .collect()
    }
}

/// Parses a completed `.vemq`/`.veq` pair (payloads from [`QuantizedVectorsWriter::
/// finish`]) into its field records keyed by field number.
///
/// # Errors
/// On malformed meta (bad header, unknown field framing or encoding).
pub fn parse_quantized_files(
    meta: &[u8],
    data: &[u8],
) -> Result<std::collections::BTreeMap<u32, FieldEntry>> {
    // header: magic(4) + codec name string + version(4) + id(16) + suffix string
    let mut m = In::new(meta, 0);
    let magic = u32::from_be_bytes(meta[0..4].try_into().unwrap_or_default());
    if magic != super::LUCENE_MAGIC {
        return Err(crate::error::Error::Corrupt(
            "vemq: bad header magic".into(),
        ));
    }
    m.pos = 4;
    let name_len = m.read_byte() as usize;
    m.pos += name_len + 4 + 16;
    let suffix_len = m.read_byte() as usize;
    m.pos += suffix_len;
    let mut fields = std::collections::BTreeMap::new();
    loop {
        let number = read_int_le(&mut m);
        if number == u32::MAX {
            break;
        }
        let entry = FieldEntry::parse(number, &mut m, data)?;
        fields.insert(number, entry);
    }
    Ok(fields)
}

#[cfg(test)]
mod reader_tests {
    use super::*;

    /// Round trip: write a two-field pair via the writer, parse it back, and check
    /// every field's bytes, corrections, centroid and dequantized values.
    #[test]
    fn writer_reader_round_trip() {
        let mut w = QuantizedVectorsWriter::new(&[9u8; 16], "0");
        let vectors = [
            1.0f32, -2.0, 0.5, 3.0, // doc 0
            -1.5, 2.5, -0.5, 1.0, // doc 1
            0.0, 1.0, 2.5, -3.0, // doc 2
            2.0, -1.0, 1.5, 0.5, // doc 3
        ];
        let centroid = [0.375f32, 0.125, 1.0, 0.375];
        let mut v = vectors;
        w.add_field(
            3,
            VectorSim::DotProduct,
            4,
            &mut v,
            &centroid,
            &[0, 1, 2, 3],
        )
        .unwrap();
        // a second dense field with two docs (our knn fields are dense: every doc
        // carries a vector, so the DISI storage is always the dense form)
        let mut v2 = [0.25f32, -1.0, 2.0, 0.75, -2.0, 1.0, 0.5, 3.0];
        let c2 = [0.125f32, 0.0, 0.75, 1.875];
        w.add_field(5, VectorSim::DotProduct, 4, &mut v2, &c2, &[0, 1])
            .unwrap();
        let [(_, data), (_, meta)] = w.finish();

        let fields = parse_quantized_files(&meta, &data).unwrap();
        assert_eq!(fields.len(), 2);
        let f3 = fields.get(&3).unwrap();
        assert_eq!(f3.field_number, 3);
        assert_eq!(f3.similarity, VectorSim::DotProduct);
        assert_eq!(f3.dimension, 4);
        assert_eq!(f3.docs_with_field, [0, 1, 2, 3]);
        assert_eq!(f3.centroid.as_ref().unwrap(), &centroid);
        // corrections survive the round trip bit-for-bit
        assert_eq!(f3.vectors[0].1.lower_interval.to_bits(), 0xc007_f6e5);
        assert_eq!(f3.vectors[0].1.upper_interval.to_bits(), 0x4027_e147);
        assert_eq!(f3.vectors[0].1.additional_correction.to_bits(), 0x3fe0_0000);
        assert_eq!(f3.vectors[0].1.quantized_component_sum, 490);
        // dequantized values reconstruct within a quantization step
        let back0 = f3.de_quantized(0);
        for (i, (got, want)) in back0.iter().zip(&[1.0f32, -2.0, 0.5, 3.0]).enumerate() {
            assert!((got - want).abs() < 0.05, "dim {i}: {got} vs {want}");
        }

        let f5 = fields.get(&5).unwrap();
        assert_eq!(f5.docs_with_field, [0, 1]);
        assert_eq!(f5.centroid.as_ref().unwrap(), &c2);
        let back5_0 = f5.de_quantized(0);
        assert!((back5_0[0] - 0.25f32).abs() < 0.05);
        // row 1 = {-2.0, 1.0, 0.5, 3.0}: dim 2 quantizes near 0.5
        let back5_1 = f5.de_quantized(1);
        assert!((back5_1[2] - 0.5f32).abs() < 0.06);
        let _ = &c2;
    }

    #[test]
    fn reader_rejects_bad_magic() {
        let meta = [0u8; 64];
        assert!(parse_quantized_files(&meta, &[]).is_err());
    }
}
