//! `lite-core-rs` — Universal Rust runtime contract for Tiers 1 & 2.
//!
//! Phase 0 scaffolding: defines error types, core trait contracts from `ARCHITECTURE.md`,
//! and zero-allocation mathematical primitives from `DEFINITIONS.md`.
//! Inference engines (`ort` / `candle`), tokenizers, and CLI are implemented in Phase 3.

use std::fmt;

/// Default numerical stability epsilon for L2 normalization (`DEFINITIONS.md`).
pub const L2_NORM_EPS: f32 = 1e-12;

/// Explicit error type for `lite-core-rs` library operations (zero `.unwrap()` policy).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    /// Requested embedding dimension is zero or exceeds model capability.
    InvalidDimension {
        requested: usize,
        max_supported: usize,
    },
    /// Input slice length mismatch between two vectors.
    LengthMismatch { left: usize, right: usize },
    /// Feature belongs to a future roadmap phase.
    NotImplemented(&'static str),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension {
                requested,
                max_supported,
            } => write!(
                f,
                "invalid embedding dimension {requested} (max supported: {max_supported})"
            ),
            Self::LengthMismatch { left, right } => {
                write!(f, "vector length mismatch: left={left}, right={right}")
            }
            Self::NotImplemented(feature) => write!(f, "not implemented yet: {feature}"),
        }
    }
}

impl std::error::Error for CoreError {}

/// Universal runtime interface defined in `ARCHITECTURE.md` Section 5.2.
pub trait EmbeddingRuntime {
    /// Encode input texts into L2-normalized FP32 vectors truncated to `dim` via MRL.
    fn encode_f32(&self, texts: &[&str], dim: usize) -> Result<Vec<Vec<f32>>, CoreError>;

    /// Encode input texts into scaled INT8 vectors for compact storage.
    fn encode_i8(&self, texts: &[&str], dim: usize) -> Result<Vec<Vec<i8>>, CoreError>;

    /// Encode input texts into 1-bit sign-binarized vectors packed into `u64` words.
    fn encode_bitpacked(&self, texts: &[&str], dim: usize) -> Result<Vec<Vec<u64>>, CoreError>;
}

/// In-place L2 normalization with division-by-zero protection (`max(||v||_2, eps)`).
pub fn l2_normalize_in_place(vec: &mut [f32], eps: f32) {
    let norm_sq: f64 = vec.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let denom = norm_sq.sqrt().max(f64::from(eps));
    if denom == 0.0 || !denom.is_finite() {
        return;
    }
    let inv = 1.0 / denom;
    for v in vec.iter_mut() {
        *v = (f64::from(*v) * inv) as f32;
    }
}

/// Exact Hamming distance over bitpacked `u64` words via `XOR + count_ones (POPCNT)`.
pub fn hamming_distance(a: &[u64], b: &[u64]) -> Result<u32, CoreError> {
    if a.len() != b.len() {
        return Err(CoreError::LengthMismatch {
            left: a.len(),
            right: b.len(),
        });
    }
    let dist = a
        .iter()
        .zip(b.iter())
        .map(|(&lhs, &rhs)| (lhs ^ rhs).count_ones())
        .sum();
    Ok(dist)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_normalize_unit_vector_and_zero_safety() {
        let mut v = [3.0_f32, 4.0_f32];
        l2_normalize_in_place(&mut v, L2_NORM_EPS);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);

        let mut zero = [0.0_f32, 0.0_f32, 0.0_f32];
        l2_normalize_in_place(&mut zero, L2_NORM_EPS);
        assert!(zero.iter().all(|x| x.is_finite() && *x == 0.0));
    }

    #[test]
    fn hamming_distance_matches_popcnt_and_checks_lengths() -> Result<(), CoreError> {
        let a = [0b1010_1100_u64, 0xFFFF_0000_u64];
        let b = [0b1001_1100_u64, 0x0000_FFFF_u64];
        assert_eq!(hamming_distance(&a, &b)?, 2 + 32);

        let err = hamming_distance(&a, &[0_u64]);
        assert_eq!(err, Err(CoreError::LengthMismatch { left: 2, right: 1 }));
        Ok(())
    }
}
