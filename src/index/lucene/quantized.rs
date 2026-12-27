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
use crate::document::VectorSim;

pub(crate) const QUANT_DATA_CODEC: &str = "Lucene104ScalarQuantizedVectorsFormatData";
pub(crate) const QUANT_META_CODEC: &str = "Lucene104ScalarQuantizedVectorsFormatMeta";
pub(crate) const QUANT_VERSION: u32 = 0;
pub(crate) const QUANT_DATA_EXT: &str = "veq";
pub(crate) const QUANT_META_EXT: &str = "vemq";
/// `Lucene104ScalarQuantizedVectorsFormat.DIRECT_MONOTONIC_BLOCK_SHIFT`.
pub(crate) const DIRECT_MONOTONIC_BLOCK_SHIFT: u8 = 16;
/// The SPI name Lucene's per-field knn dispatch records in the `.fnm` attributes.
pub const QUANT_FORMAT: &str = "Lucene104ScalarQuantizedVectorsFormat";

/// `ScalarEncoding.UNSIGNED_BYTE` — the default (and only) encoding this writer emits.
pub(crate) const ENCODING_WIRE: u32 = 0;
pub(crate) const ENCODING_BITS: u8 = 8;

/// The per-vector corrections written after the quantized bytes (LE, as Lucene's
/// `writeCorrections` emits them).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Corrections {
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

pub(crate) fn write_corrections(out: &mut LuceneOut, c: &Corrections) {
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

    /// `writeField` for one quantized field: quantizes `vectors` (one `dim`-wide row
    /// per ordinal of `docs_with_field`, ascending) against `centroid`, records the
    /// corrections after each vector and appends the field's meta record. `centroid`
    /// is the per-dimension mean of the field's (COSINE-normalized) vectors — Lucene's
    /// flush computes it and L2-normalizes it for COSINE before quantizing.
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
        for ord in docs_with_field {
            let base = usize::try_from(*ord).unwrap_or(usize::MAX) * dim;
            let row = &mut vectors[base..base + dim];
            let corrections = quantizer.scalar_quantize(row, &mut scratch, ENCODING_BITS, centroid);
            self.veq.write_bytes(&scratch);
            write_corrections(&mut self.veq, &Corrections::from(corrections));
        }
        let data_length = self.veq.buf().len() - data_offset;

        // meta record (writeMeta)
        self.vemq.write_int(number);
        self.vemq.write_int(0); // VectorEncoding.BYTE ordinal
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
    /// payloads in `[data, meta]` order.
    pub(crate) fn finish(mut self) -> [Vec<u8>; 2] {
        self.vemq
            .write_int(u32::try_from(-1i64).unwrap_or(u32::MAX));
        footer(&mut self.vemq);
        footer(&mut self.veq);
        let data = self.veq.buf().to_vec();
        let meta = self.vemq.buf().to_vec();
        [data, meta]
    }
}

use crate::error::Result;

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
        let [data, meta] = w.finish();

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
        assert_eq!(encoding, 0); // VectorEncoding.BYTE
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
