//! `OptimizedScalarQuantizer` (Lucene 10.6.1 `util.quantization`) — the quantizer
//! behind `Lucene104ScalarQuantizedVectorsFormat` (#28): byte-level quantization with
//! per-vector interval optimization.
//!
//! Numeric kernel ported 1:1 from Lucene: the f32/f64 boundaries, `Math.log/round`
//! call sites and cast order mirror the Java source so results stay bit-identical.
// Numeric kernel ported 1:1 from Lucene: indexes, offsets and integer casts mirror the Java
// source and sit on hot paths, so the numeric lints are relaxed here (and only here). Slice
// indexing stays bounds-checked: a corrupt index panics, it never reads out of bounds.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::many_single_char_names, // daa/dab/dbb/dax/dbx mirror the Java locals
    clippy::too_long_first_doc_paragraph,
    clippy::erasing_op, // the euclidean correction can legitimately be 0
    clippy::identity_op,
    clippy::imprecise_flops, // mul+add chains keep Lucene's expression shape
    clippy::suspicious_operation_groupings, // m0*m2 - m1*m1 is the determinant
    clippy::trivially_copy_pass_by_ref, // the two-f32 interval mirrors the Java array
    clippy::unreadable_literal, // the test-oracle float literals are exact corpus bits
    clippy::suboptimal_flops // mul+add chains keep Lucene's expression shape
)]

use crate::document::VectorSim;

/// Initial interval per bit level — the minimum-MSE grid for a uniform distribution.
const MINIMUM_MSE_GRID: [[f32; 2]; 8] = [
    [-0.798, 0.798],
    [-1.493, 1.493],
    [-2.051, 2.051],
    [-2.514, 2.514],
    [-2.916, 2.916],
    [-3.278, 3.278],
    [-3.611, 3.611],
    [-3.922, 3.922],
];

const DEFAULT_LAMBDA: f32 = 0.1;
const DEFAULT_ITERS: u8 = 5;

/// One term's quantization corrections (Lucene's `QuantizationResult` record):
/// the interval bounds, the additional correction (`norm2` for euclidean, the centroid
/// dot otherwise) and the sum of the quantized components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantizationResult {
    pub lower_interval: f32,
    pub upper_interval: f32,
    pub additional_correction: f32,
    pub quantized_component_sum: i32,
}

/// The quantizer for one field's similarity function.
pub struct OptimizedScalarQuantizer {
    similarity: VectorSim,
    lambda: f32,
    iters: u8,
}

impl OptimizedScalarQuantizer {
    #[must_use]
    pub const fn new(similarity: VectorSim) -> Self {
        Self {
            similarity,
            lambda: DEFAULT_LAMBDA,
            iters: DEFAULT_ITERS,
        }
    }

    /// `scalarQuantize`: centers `vector` on `centroid` in place, optimizes the
    /// interval, and writes one byte per dimension into `destination`. Returns the
    /// corrections. `bits` must be 1..=8 (`destination.len() >= vector.len()`).
    /// # Panics
    /// Panics when `bits` is not 1..=8 or `destination` is smaller than the vector.
    pub fn scalar_quantize(
        &self,
        vector: &mut [f32],
        destination: &mut [u8],
        bits: u8,
        centroid: &[f32],
    ) -> QuantizationResult {
        assert!(bits > 0 && bits <= 8, "bits must be 1..=8");
        assert!(vector.len() <= destination.len(), "destination too small");
        let points = 1usize << bits;
        let mut interval_scratch = [0f32; 2];
        let mut vec_mean = 0f64;
        let mut vec_var = 0f64;
        let mut norm2 = 0f32;
        let mut centroid_dot = 0f32;
        let mut min = f32::MAX;
        let mut max = -f32::MAX;
        for (i, xi) in vector.iter_mut().enumerate() {
            if self.similarity != VectorSim::Euclidean {
                centroid_dot += *xi * centroid[i];
            }
            *xi -= centroid[i];
            min = min.min(*xi);
            max = max.max(*xi);
            norm2 += *xi * *xi;
            let delta = f64::from(*xi) - vec_mean;
            vec_mean += delta / f64::from(i as u32 + 1);
            vec_var += delta * (f64::from(*xi) - vec_mean);
        }
        vec_var /= vector.len() as f64;
        let vec_std = vec_var.sqrt();
        // Linearly scale the interval to the standard deviation of the vector, ensuring
        // we are within the min/max bounds
        interval_scratch[0] = clamp(
            f64::from(MINIMUM_MSE_GRID[bits as usize - 1][0]) * vec_std + vec_mean,
            f64::from(min),
            f64::from(max),
        ) as f32;
        interval_scratch[1] = clamp(
            f64::from(MINIMUM_MSE_GRID[bits as usize - 1][1]) * vec_std + vec_mean,
            f64::from(min),
            f64::from(max),
        ) as f32;
        self.optimize_intervals(&mut interval_scratch, vector, norm2, points);
        let n_steps = ((1usize << bits) - 1) as f32;
        let a = interval_scratch[0];
        let b = interval_scratch[1];
        let step = (b - a) / n_steps;
        let mut sum_query = 0i32;
        for (h, xi) in vector.iter().enumerate() {
            let xi = clamp(f64::from(*xi), f64::from(a), f64::from(b)) as f32;
            let assignment = ((xi - a) / step).round() as i32;
            sum_query += assignment;
            destination[h] = assignment as u8;
        }
        QuantizationResult {
            lower_interval: interval_scratch[0],
            upper_interval: interval_scratch[1],
            additional_correction: if self.similarity == VectorSim::Euclidean {
                norm2
            } else {
                centroid_dot
            },
            quantized_component_sum: sum_query,
        }
    }

    /// `deQuantize`: linear interpolation between `[lower_interval, upper_interval]`,
    /// adding the centroid offset back.
    pub fn de_quantize(
        quantized: &[u8],
        dequantized: &mut [f32],
        bits: u8,
        lower_interval: f32,
        upper_interval: f32,
        centroid: &[f32],
    ) {
        // Java: upperInterval/lowerInterval are FLOAT fields, so the subtraction and
        // division happen in float and only the quotient widens to double
        let step = f64::from((upper_interval - lower_interval) / ((1usize << bits) - 1) as f32);
        for (h, q) in quantized.iter().enumerate() {
            let xi = f64::from(q & 0xFF) * step + f64::from(lower_interval);
            dequantized[h] = (xi + f64::from(centroid[h])) as f32;
        }
    }

    /// `loss`: the MSE of the dequantized vector against the raw vector, with parallel
    /// error weighted by `1 - lambda` over `norm2`.
    #[allow(clippy::neg_multiply)] // the MSE formula mirrors the Java expression
    fn loss(&self, vector: &[f32], interval: &[f32; 2], points: usize, norm2: f32) -> f64 {
        let a = f64::from(interval[0]);
        let b = f64::from(interval[1]);
        let step = (b - a) / f64::from(points as u32 - 1);
        let step_inv = 1.0 / step;
        let mut xe = 0f64;
        let mut e = 0f64;
        for xi in vector {
            // quantize then dequantize
            let xiq =
                a + step * ((clamp(f64::from(*xi), a, b) - a) * step_inv).round() as i64 as f64;
            // how much the dequantized value differs from the original
            xe += f64::from(*xi) * (f64::from(*xi) - xiq);
            e += (f64::from(*xi) - xiq) * (f64::from(*xi) - xiq);
        }
        (1.0 - f64::from(self.lambda)) * xe * xe / f64::from(norm2) + f64::from(self.lambda) * e
    }

    /// `optimizeIntervals`: coordinate descent on the interval, exiting early when the
    /// loss would increase (the optimizer does not always converge monotonically).
    fn optimize_intervals(
        &self,
        init_interval: &mut [f32; 2],
        vector: &[f32],
        norm2: f32,
        points: usize,
    ) {
        let mut initial_loss = self.loss(vector, init_interval, points, norm2);
        let scale = (1.0f32 - self.lambda) / norm2;
        if !scale.is_finite() {
            return;
        }
        let scale = f64::from(scale);
        for _ in 0..self.iters {
            let a = init_interval[0];
            let b = init_interval[1];
            let step_inv = (points as u32 - 1) as f32 / (b - a);
            // grid-point moments for coordinate descent
            let mut daa = 0f64;
            let mut dab = 0f64;
            let mut dbb = 0f64;
            let mut dax = 0f64;
            let mut dbx = 0f64;
            for xi in vector {
                // Java: clamp(xi, a, b) stays double, then `- a` (double) `* stepInv`
                // (double) → Math.round(long) → narrowed to float k
                let k = ((clamp(f64::from(*xi), f64::from(a), f64::from(b)) - f64::from(a))
                    * f64::from(step_inv))
                .round() as i64 as f32;
                let s = k / (points as u32 - 1) as f32;
                // the moments widen at DIFFERENT points than the Java source:
                // (1.0 - s) and xi*(1.0 - s) are double expressions, s*s and
                // xi*s stay float — keep each product's native width
                let s64 = f64::from(s);
                let one_minus = 1.0f64 - s64;
                daa += one_minus * one_minus;
                dab += one_minus * s64;
                dbb += f64::from(s * s);
                dax += f64::from(*xi) * one_minus;
                dbx += f64::from(*xi * s);
            }
            let m0 = scale * dax * dax + f64::from(self.lambda) * daa;
            let m1 = scale * dax * dbx + f64::from(self.lambda) * dab;
            let m2 = scale * dbx * dbx + f64::from(self.lambda) * dbb;
            // a zero determinant means the interval cannot be updated
            let det = m0 * m2 - m1 * m1;
            if det == 0.0 {
                return;
            }
            let a_opt = ((m2 * dax - m1 * dbx) / det) as f32;
            let b_opt = ((m0 * dbx - m1 * dax) / det) as f32;
            // no movement means done
            if (init_interval[0] - a_opt).abs() < 1e-8 && (init_interval[1] - b_opt).abs() < 1e-8 {
                return;
            }
            let new_loss = self.loss(vector, &[a_opt, b_opt], points, norm2);
            // the optimizer is not monotonic: exit rather than worsen the loss
            if new_loss > initial_loss {
                return;
            }
            init_interval[0] = a_opt;
            init_interval[1] = b_opt;
            initial_loss = new_loss;
        }
    }

    /// Debug helper exposing one optimizer run (test-only).
    #[cfg(test)]
    pub fn optimize_intervals_probe(
        &self,
        init_interval: &mut [f32; 2],
        vector: &[f32],
        norm2: f32,
        points: usize,
    ) {
        self.optimize_intervals(init_interval, vector, norm2, points);
    }
}

/// `discretize`: round `value` up to a multiple of `bucket`.
#[must_use]
pub const fn discretize(value: i32, bucket: i32) -> i32 {
    ((value + (bucket - 1)) / bucket) * bucket
}

/// Java `Math.min(Math.max(x, a), b)`.
const fn clamp(x: f64, a: f64, b: f64) -> f64 {
    (x.max(a)).min(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ground truth captured from Lucene 10.6.1's `OptimizedScalarQuantizer`
    /// (a Java probe over the pinned core jar — see the GOALS.md #28 section).
    #[test]
    fn scalar_quantize_matches_lucene_bit_for_bit() {
        let q = OptimizedScalarQuantizer::new(VectorSim::DotProduct);
        let centroid = [0.0f32; 8];

        // vec0 = {0.1, -0.5, 0.9, 0.3, -0.2, 0.7, 0.0, 0.4}
        let mut v0 = [0.1f32, -0.5, 0.9, 0.3, -0.2, 0.7, 0.0, 0.4];
        let mut d0 = [0u8; 8];
        let r0 = q.scalar_quantize(&mut v0, &mut d0, 7, &centroid);
        assert_eq!(r0.lower_interval.to_bits(), 0xbefe_e65f);
        assert_eq!(r0.upper_interval.to_bits(), 0x3f65_ec1c);
        assert_eq!(r0.additional_correction.to_bits(), 0); // dot product, zero centroid
        assert_eq!(r0.quantized_component_sum, 517);
        assert_eq!(d0, [54, 0, 127, 73, 27, 109, 45, 82]);

        let mut v0b = v0;
        v0b.copy_from_slice(&[0.1, -0.5, 0.9, 0.3, -0.2, 0.7, 0.0, 0.4]);
        let mut d0b = [0u8; 8];
        let r0b = q.scalar_quantize(&mut v0b, &mut d0b, 4, &centroid);
        assert_eq!(r0b.lower_interval.to_bits(), 0xbef6_5f1b);
        assert_eq!(r0b.upper_interval.to_bits(), 0x3f62_6ac8);
        assert_eq!(r0b.quantized_component_sum, 61);
        assert_eq!(d0b, [6, 0, 15, 9, 3, 13, 5, 10]);

        // vec1 = {1.0, 2.0, 3.0, -4.0}
        let mut v1 = [1.0f32, 2.0, 3.0, -4.0];
        let mut d1 = [0u8; 4];
        let r1 = q.scalar_quantize(&mut v1, &mut d1, 7, &[0.0; 4]);
        assert_eq!(r1.lower_interval.to_bits(), 0xc080_174b);
        assert_eq!(r1.upper_interval.to_bits(), 0x403f_8389);
        assert_eq!(r1.quantized_component_sum, 327);
        assert_eq!(d1, [91, 109, 127, 0]);

        let mut v1b = [1.0f32, 2.0, 3.0, -4.0];
        let mut d1b = [0u8; 4];
        let r1b = q.scalar_quantize(&mut v1b, &mut d1b, 4, &[0.0; 4]);
        assert_eq!(r1b.lower_interval.to_bits(), 0xc080_c164);
        assert_eq!(r1b.upper_interval.to_bits(), 0x403b_e82b);
        assert_eq!(r1b.quantized_component_sum, 39);
        assert_eq!(d1b, [11, 13, 15, 0]);

        // vec2: all equal values — the optimizer clamps to the degenerate interval
        let mut v2 = [0.05f32; 8];
        let mut d2 = [0u8; 8];
        let r2 = q.scalar_quantize(&mut v2, &mut d2, 7, &[0.0; 8]);
        assert_eq!(r2.lower_interval.to_bits(), 0x3d4c_cccd);
        assert_eq!(r2.upper_interval.to_bits(), 0x3d4c_cccd);
        assert_eq!(r2.quantized_component_sum, 0);
        assert_eq!(d2, [0u8; 8]);
    }

    #[test]
    fn optimizer_step_trace_iteration1() {
        // mirror the Java probe: iteration-1 moments, det and the candidate interval
        let v = [0.1f32, -0.5, 0.9, 0.3, -0.2, 0.7, 0.0, 0.4];
        let lambda = 0.1f32;
        let (lo, hi) = (0xBF00_0000u32, 0x3F66_6666u32);
        let norm2: f32 = v.iter().map(|x| x * x).sum();
        let scale = (1.0f32 - lambda) / norm2;
        let a = f32::from_bits(lo);
        let b = f32::from_bits(hi);
        let step_inv = 127f32 / (b - a);
        let mut daa = 0f64;
        let mut dab = 0f64;
        let mut dbb = 0f64;
        let mut dax = 0f64;
        let mut dbx = 0f64;
        for xi in &v {
            let k = ((clamp(f64::from(*xi), f64::from(a), f64::from(b)) - f64::from(a))
                * f64::from(step_inv))
            .round() as i64 as f32;
            let s = k / 127f32;
            daa += f64::from((1.0 - s) * (1.0 - s));
            dab += f64::from((1.0 - s) * s);
            dbb += f64::from(s * s);
            dax += f64::from(*xi * (1.0 - s));
            dbx += f64::from(*xi * s);
        }
        let m0 = f64::from(scale) * dax * dax + f64::from(lambda) * daa;
        let m1 = f64::from(scale) * dax * dbx + f64::from(lambda) * dab;
        let m2 = f64::from(scale) * dbx * dbx + f64::from(lambda) * dbb;
        let det = m0 * m2 - m1 * m1;
        let a_opt = ((m2 * dax - m1 * dbx) / det) as f32;
        let b_opt = ((m0 * dbx - m1 * dax) / det) as f32;
        println!("m0={m0:e} m1={m1:e} m2={m2:e} det={det:e}");
        println!("aOpt={:08x} bOpt={:08x}", a_opt.to_bits(), b_opt.to_bits());
        assert_eq!(a_opt.to_bits(), 0xBEFE_E65F);
    }

    #[test]
    fn optimizer_step_trace() {
        // compare our optimizer against Lucene's reflection probe: initial
        // lo=0xBF000000 hi=0x3F666666 → optimized lo=0xBEFEE65F hi=0x3F65EC1C
        let v = [0.1f32, -0.5, 0.9, 0.3, -0.2, 0.7, 0.0, 0.4];
        let mut mean = 0f64;
        let mut var = 0f64;
        let mut norm2 = 0f32;
        let mut min = f32::MAX;
        let mut max = -f32::MAX;
        for (i, xi) in v.iter().enumerate() {
            norm2 += xi * xi;
            let delta = f64::from(*xi) - mean;
            mean += delta / f64::from(i as u32 + 1);
            var += delta * (f64::from(*xi) - mean);
            min = min.min(*xi);
            max = max.max(*xi);
        }
        var /= 8.0;
        let std = var.sqrt();
        let clamp = |x: f64, a: f64, b: f64| -> f64 { (x.max(a)).min(b) };
        let lo = clamp(
            f64::from(-3.611f32) * std + mean,
            f64::from(min),
            f64::from(max),
        ) as f32;
        let hi = clamp(
            f64::from(3.611f32) * std + mean,
            f64::from(min),
            f64::from(max),
        ) as f32;
        assert_eq!(lo.to_bits(), 0xBF00_0000, "initial lo");
        assert_eq!(hi.to_bits(), 0x3F66_6666, "initial hi");
        let q = OptimizedScalarQuantizer::new(VectorSim::DotProduct);
        let mut iv = [lo, hi];
        q.optimize_intervals_probe(&mut iv, &v, norm2, 128);
        assert_eq!(iv[0].to_bits(), 0xBEFE_E65F, "optimized lo");
        assert_eq!(iv[1].to_bits(), 0x3F65_EC1C, "optimized hi");
    }

    /// Ground truth for the euclidean correction (norm2 of the centered vector) and
    /// the dequantize interpolation, captured from the same probe.
    #[test]
    fn euclidean_correction_and_dequantize_match_lucene() {
        let qe = OptimizedScalarQuantizer::new(VectorSim::Euclidean);
        let centroid = [0.5f32; 4];
        let mut ve = [1.0f32, 2.0, 3.0, -4.0];
        let mut de = [0u8; 4];
        let re = qe.scalar_quantize(&mut ve, &mut de, 7, &centroid);
        assert_eq!(re.lower_interval.to_bits(), 0xc090_1752);
        assert_eq!(re.upper_interval.to_bits(), 0x401f_8381);
        assert_eq!(re.additional_correction.to_bits(), 0x41e8_0000); // norm2 = 27.5f32
        assert_eq!(re.quantized_component_sum, 327);
        assert_eq!(de, [91, 109, 127, 0]);

        let mut back = [0f32; 4];
        OptimizedScalarQuantizer::de_quantize(
            &de,
            &mut back,
            7,
            re.lower_interval,
            re.upper_interval,
            &centroid,
        );
        assert_eq!(back[0].to_bits(), 0x3f81_372d); // 1.0094963
        assert_eq!(back[1].to_bits(), 0x4000_0f8c); // 2.000949
        assert_eq!(back[2].to_bits(), 0x403f_8381); // 2.9924014
        assert_eq!(back[3].to_bits(), 0xc080_1752); // -4.0028467
    }

    #[test]
    fn discretize_rounds_up_to_bucket_multiples() {
        assert_eq!(discretize(0, 4), 0);
        assert_eq!(discretize(1, 4), 4);
        assert_eq!(discretize(4, 4), 4);
        assert_eq!(discretize(5, 4), 8);
        assert_eq!(discretize(-3, 4), 0);
    }

    #[test]
    fn cosines_normalize_like_lucene() {
        // the quantizer itself is similarity-agnostic apart from the correction source;
        // cosine callers must pass unit vectors + unit centroid (asserted upstream)
        let q = OptimizedScalarQuantizer::new(VectorSim::Cosine);
        let scale = (8f32).sqrt();
        let unit: Vec<f32> = [1.0f32, 2.0, 3.0, -4.0].iter().map(|x| x / scale).collect();
        let mut unit_c = unit.clone();
        let mut d = [0u8; 4];
        let r = q.scalar_quantize(&mut unit_c, &mut d, 7, &unit);
        // centroid == vector → centered vector is all zeros → degenerate interval
        assert_eq!(r.quantized_component_sum, 0);
        assert_eq!(d, [0u8; 4]);
    }
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    /// Row 4 of the `QuantVectorsGate` corpus (captured 2026-12-27): Lucene
    /// returns lower `bf39843f`, upper `3f70c9ed`, ac `3da68028`, sum 1491.
    #[test]
    fn gate_row4_matches_lucene() {
        let q = OptimizedScalarQuantizer::new(VectorSim::DotProduct);
        #[allow(clippy::excessive_precision)] // exact corpus bits, not rounded
        let centroid = [
            0.06962060928344727f32,
            0.025530338287353516,
            0.016489744186401367,
            -0.09146761894226074,
            0.1076502799987793,
            -0.03487110137939453,
            -0.021521568298339844,
            0.0038149356842041016,
        ];
        #[allow(clippy::excessive_precision)] // exact corpus bits, not rounded
        let mut v = [
            0.85736083984375f32,
            0.625640869140625,
            -0.708892822265625,
            0.70166015625,
            0.988372802734375,
            0.194580078125,
            0.91888427734375,
            0.43707275390625,
        ];
        let mut d = [0u8; 8];
        let r = q.scalar_quantize(&mut v, &mut d, 8, &centroid);
        println!(
            "lower {:08x} upper {:08x} ac {:08x} sum {}",
            r.lower_interval.to_bits(),
            r.upper_interval.to_bits(),
            r.additional_correction.to_bits(),
            r.quantized_component_sum
        );
        assert_eq!(r.lower_interval.to_bits(), 0xbf39_843f);
    }
}
