//! `lite-core-rs` — Universal low-memory semantic embedding runtime (Tiers 1 & 2).
//!
//! Zero Python dependencies, zero `.unwrap()`/`.expect()`/`.panic` in library code,
//! `#![forbid(unsafe_code)]`, and exact numerical/bitpacking parity with `lite-lab`.

pub mod cli;
pub mod engine;
pub mod hub;
pub mod index;
pub mod manifest;
pub mod server;
pub mod tokenizer;

use std::path::PathBuf;

use thiserror::Error;

pub use engine::{EngineConfig, EngineOptLevel, LoadTiming, OnnxEngine};
pub use index::{FlatIndex, IndexEntry, IndexMode, SearchHit};
pub use manifest::{ModelBundle, ModelManifest};
pub use tokenizer::{NativeTokenizer, TokenizedBatch};

/// Default numerical stability epsilon for L2 normalization (`DEFINITIONS.md`).
pub const L2_NORM_EPS: f32 = 1e-12;

/// Explicit error type for `lite-core-rs` library operations (zero `.unwrap()` policy).
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid embedding dimension {requested} (max supported: {max_supported})")]
    InvalidDimension {
        requested: usize,
        max_supported: usize,
    },

    #[error("bitpacking requires dimension > 0 divisible by 64, got {dim}")]
    InvalidBitpackDimension { dim: usize },

    #[error("vector length mismatch: left={left}, right={right}")]
    LengthMismatch { left: usize, right: usize },

    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to parse JSON at {path}: {source}")]
    ManifestParse {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("invalid manifest: {0}")]
    InvalidManifest(String),

    #[error("required model artifact missing: {0}")]
    MissingArtifact(PathBuf),

    #[error("ONNX Runtime shared library not found: {0}")]
    OrtLibraryNotFound(String),

    #[error("model '{name}' not found locally; run `lite-embed pull {name}` or pass --model-dir")]
    ModelNotCached { name: String },

    #[error("HTTP download failed for {url}: {reason}")]
    Http { url: String, reason: String },

    #[error("SHA-256 mismatch for {file}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        file: String,
        expected: String,
        actual: String,
    },

    #[error("archive extraction error: {0}")]
    Archive(String),

    #[error("HTTP server error: {0}")]
    Server(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("ONNX inference error: {0}")]
    Inference(String),

    #[error("non-finite (NaN/Inf) value encountered in embedding output")]
    NonFiniteOutput,

    #[error("internal inference session mutex poisoned")]
    LockPoisoned,

    #[error("not implemented yet: {0}")]
    NotImplemented(&'static str),
}

/// Universal runtime interface defined in `ARCHITECTURE.md` Section 5.2.
pub trait EmbeddingRuntime {
    /// Encode input texts into L2-normalized FP32 vectors truncated to `dim` via MRL.
    fn encode_f32(&self, texts: &[&str], dim: usize) -> Result<Vec<Vec<f32>>, CoreError>;

    /// Encode input texts into symmetric scaled INT8 vectors for compact storage.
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

/// Exact dot product over two equal-length FP32 vectors (cosine similarity when L2-normalized).
pub fn dot_f32(a: &[f32], b: &[f32]) -> Result<f32, CoreError> {
    if a.len() != b.len() {
        return Err(CoreError::LengthMismatch {
            left: a.len(),
            right: b.len(),
        });
    }
    let acc: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&lhs, &rhs)| f64::from(lhs) * f64::from(rhs))
        .sum();
    Ok(acc as f32)
}

/// Per-vector symmetric INT8 quantization into `[-127, 127]` matching `lite_lab.compression.binary`.
pub fn quantize_f32_to_i8(vec: &[f32], eps: f32) -> (Vec<i8>, f32) {
    let max_abs = vec.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));
    let scale = (max_abs / 127.0_f32).max(eps);
    let inv_scale = 1.0_f32 / scale;
    let out = vec
        .iter()
        .map(|&x| {
            let scaled = (x * inv_scale).round_ties_even().clamp(-127.0, 127.0);
            scaled as i8
        })
        .collect();
    (out, scale)
}

/// Cosine similarity between two equal-length symmetric INT8 vectors using integer accumulation.
pub fn cosine_i8(a: &[i8], b: &[i8], eps: f32) -> Result<f32, CoreError> {
    if a.len() != b.len() {
        return Err(CoreError::LengthMismatch {
            left: a.len(),
            right: b.len(),
        });
    }
    let mut dot: i64 = 0;
    let mut norm_a_sq: i64 = 0;
    let mut norm_b_sq: i64 = 0;
    for (&lhs, &rhs) in a.iter().zip(b.iter()) {
        let li = i64::from(lhs);
        let ri = i64::from(rhs);
        dot += li * ri;
        norm_a_sq += li * li;
        norm_b_sq += ri * ri;
    }
    let na = (norm_a_sq as f64).sqrt().max(f64::from(eps));
    let nb = (norm_b_sq as f64).sqrt().max(f64::from(eps));
    Ok(((dot as f64) / (na * nb)) as f32)
}

/// Binarize at zero threshold (`v > 0.0 -> 1 else 0`) and pack into `u64` words (little-endian bit order).
///
/// Bit `i` is placed at word `i / 64`, bit position `i % 64`, matching Python `binarize_and_bitpack`.
pub fn bitpack_f32_to_u64(vec: &[f32]) -> Result<Vec<u64>, CoreError> {
    let dim = vec.len();
    if dim == 0 || !dim.is_multiple_of(64) {
        return Err(CoreError::InvalidBitpackDimension { dim });
    }
    let num_words = dim / 64;
    let mut packed = vec![0_u64; num_words];
    let (chunks, _) = vec.as_chunks::<64>();
    for (word_idx, chunk) in chunks.iter().enumerate() {
        let mut word = 0_u64;
        for (bit_idx, &val) in chunk.iter().enumerate() {
            if val > 0.0 {
                word |= 1_u64 << bit_idx;
            }
        }
        packed[word_idx] = word;
    }
    Ok(packed)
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
        assert!(matches!(
            err,
            Err(CoreError::LengthMismatch { left: 2, right: 1 })
        ));
        Ok(())
    }

    #[test]
    fn int8_quantization_preserves_cosine_and_handles_zero_vector() -> Result<(), CoreError> {
        let v1 = [0.6_f32, 0.8_f32, -0.2_f32, 0.0_f32];
        let v2 = [0.6_f32, 0.8_f32, -0.2_f32, 0.0_f32];
        let (q1, _) = quantize_f32_to_i8(&v1, L2_NORM_EPS);
        let (q2, _) = quantize_f32_to_i8(&v2, L2_NORM_EPS);
        let cos = cosine_i8(&q1, &q2, L2_NORM_EPS)?;
        assert!((cos - 1.0).abs() < 1e-5);

        let (qz, _) = quantize_f32_to_i8(&[0.0, 0.0, 0.0, 0.0], L2_NORM_EPS);
        assert!(qz.iter().all(|&x| x == 0));
        let cos_zero = cosine_i8(&qz, &q1, L2_NORM_EPS)?;
        assert!(cos_zero.is_finite() && cos_zero == 0.0);
        Ok(())
    }

    #[test]
    fn bitpack_little_endian_order_and_invalid_dim() -> Result<(), CoreError> {
        let mut v = vec![-1.0_f32; 128];
        v[0] = 0.5;
        v[2] = 0.1;
        v[64] = 0.2;
        v[127] = 0.9;
        let packed = bitpack_f32_to_u64(&v)?;
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0], (1_u64 << 0) | (1_u64 << 2));
        assert_eq!(packed[1], (1_u64 << 0) | (1_u64 << 63));

        assert!(matches!(
            bitpack_f32_to_u64(&[1.0; 100]),
            Err(CoreError::InvalidBitpackDimension { dim: 100 })
        ));
        Ok(())
    }

    #[test]
    fn flat_index_hybrid_and_int8_search_ranks_exact_match_first() -> Result<(), CoreError> {
        for mode in [
            IndexMode::Fp32,
            IndexMode::Int8,
            IndexMode::Binary1Bit,
            IndexMode::Hybrid1BitInt8,
        ] {
            let mut idx = FlatIndex::new("test-model", 64, mode)?;
            let mut doc_a = vec![-0.1_f32; 64];
            doc_a[0..32].fill(0.5);
            l2_normalize_in_place(&mut doc_a, L2_NORM_EPS);

            let mut doc_b = vec![0.1_f32; 64];
            doc_b[0..32].fill(-0.5);
            l2_normalize_in_place(&mut doc_b, L2_NORM_EPS);

            idx.add(
                IndexEntry {
                    id: "doc_a".to_owned(),
                    text: "apagar luzes do escritório".to_owned(),
                    category: Some("iot".to_owned()),
                },
                &doc_a,
            )?;
            idx.add(
                IndexEntry {
                    id: "doc_b".to_owned(),
                    text: "verificar disco".to_owned(),
                    category: Some("cli".to_owned()),
                },
                &doc_b,
            )?;

            let hits = idx.search_topk(&doc_a, 2, 2)?;
            assert_eq!(hits.len(), 2);
            assert_eq!(hits[0].id, "doc_a");
            assert!(hits[0].score > hits[1].score);
        }
        Ok(())
    }
}
