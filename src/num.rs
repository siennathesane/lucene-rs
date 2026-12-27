//! Lossless integer conversions that the standard library does not offer as `From` impls.

use crate::error::{Error, Result};

const _: () = assert!(
    usize::BITS >= 32,
    "lucene-rs requires a usize of at least 32 bits"
);

/// `u32` to `usize` (lossless: `usize` is at least 32 bits, checked above).
#[allow(clippy::as_conversions)]
#[inline]
pub const fn usize_from(v: u32) -> usize {
    v as usize
}

/// `usize` to `u64` (lossless on every supported target).
#[allow(clippy::as_conversions)]
#[inline]
#[allow(dead_code)]
pub const fn u64_from(v: usize) -> u64 {
    v as u64
}

/// `usize` to `u32`, failing with `IllegalArgument` past `u32::MAX`.
pub fn u32_from(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::IllegalArgument(format!("too many {what}: {v}")))
}

/// `(float) x` for a double, as Lucene does when narrowing summed boosts.
#[allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#[inline]
pub const fn f32_from_f64(v: f64) -> f32 {
    v as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_and_narrowing() {
        assert_eq!(usize_from(u32::MAX), usize::try_from(u32::MAX).unwrap());
        assert_eq!(u64_from(usize::MAX), u64::MAX);
        assert_eq!(u32_from(5, "fields").unwrap(), 5);
        assert!(matches!(
            u32_from(usize::MAX, "fields"),
            Err(Error::IllegalArgument(_))
        ));
        assert_eq!(f32_from_f64(1.0f64 + 1e-40), 1.0f32); // sub-f32 tail truncates
        assert_eq!(f32_from_f64(-2.5f64), -2.5f32);
    }
}
