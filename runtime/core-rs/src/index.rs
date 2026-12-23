//! Lightweight flat local vector index supporting FP32, INT8, Binary 1-bit, and Hybrid search.

use std::cmp::Ordering;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    bitpack_f32_to_u64, cosine_i8, dot_f32, hamming_distance, quantize_f32_to_i8, CoreError,
    L2_NORM_EPS,
};

/// Storage and search precision mode for [`FlatIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexMode {
    Fp32,
    Int8,
    Binary1Bit,
    Hybrid1BitInt8,
}

/// Single document entry stored in the flat index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexEntry {
    pub id: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
}

/// Single ranked search hit returned by [`FlatIndex::search_topk`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub id: String,
    pub score: f32,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
}

/// Compact flat vector index aligned for cache-friendly linear scans and auto-vectorization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlatIndex {
    pub version: u32,
    pub model_id: String,
    pub dim: usize,
    pub mode: IndexMode,
    pub entries: Vec<IndexEntry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vectors_f32: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vectors_i8: Vec<i8>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vectors_bits: Vec<u64>,
}

impl FlatIndex {
    /// Create an empty index configured for `model_id`, `dim`, and `mode`.
    pub fn new(
        model_id: impl Into<String>,
        dim: usize,
        mode: IndexMode,
    ) -> Result<Self, CoreError> {
        if dim == 0 {
            return Err(CoreError::InvalidDimension {
                requested: dim,
                max_supported: 0,
            });
        }
        if matches!(mode, IndexMode::Binary1Bit | IndexMode::Hybrid1BitInt8)
            && !dim.is_multiple_of(64)
        {
            return Err(CoreError::InvalidBitpackDimension { dim });
        }
        Ok(Self {
            version: 1,
            model_id: model_id.into(),
            dim,
            mode,
            entries: Vec::new(),
            vectors_f32: Vec::new(),
            vectors_i8: Vec::new(),
            vectors_bits: Vec::new(),
        })
    }

    /// Number of indexed documents.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if the index has no documents.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Add one document with its already-L2-normalized FP32 embedding of length `self.dim`.
    pub fn add(&mut self, entry: IndexEntry, vector_f32: &[f32]) -> Result<(), CoreError> {
        if vector_f32.len() != self.dim {
            return Err(CoreError::LengthMismatch {
                left: vector_f32.len(),
                right: self.dim,
            });
        }
        match self.mode {
            IndexMode::Fp32 => {
                self.vectors_f32.extend_from_slice(vector_f32);
            }
            IndexMode::Int8 => {
                let (q, _) = quantize_f32_to_i8(vector_f32, L2_NORM_EPS);
                self.vectors_i8.extend_from_slice(&q);
            }
            IndexMode::Binary1Bit => {
                let bits = bitpack_f32_to_u64(vector_f32)?;
                self.vectors_bits.extend_from_slice(&bits);
            }
            IndexMode::Hybrid1BitInt8 => {
                let bits = bitpack_f32_to_u64(vector_f32)?;
                let (q, _) = quantize_f32_to_i8(vector_f32, L2_NORM_EPS);
                self.vectors_bits.extend_from_slice(&bits);
                self.vectors_i8.extend_from_slice(&q);
            }
        }
        self.entries.push(entry);
        Ok(())
    }

    /// Search for the top-`k` most similar entries to `query_f32` (L2-normalized, length `self.dim`).
    ///
    /// For [`IndexMode::Hybrid1BitInt8`], stage 1 filters `rerank_top_k` candidates using 1-bit
    /// Hamming distance (`XOR + POPCNT`) and stage 2 rescores those candidates in `INT8`.
    pub fn search_topk(
        &self,
        query_f32: &[f32],
        top_k: usize,
        rerank_top_k: usize,
    ) -> Result<Vec<SearchHit>, CoreError> {
        if query_f32.len() != self.dim {
            return Err(CoreError::LengthMismatch {
                left: query_f32.len(),
                right: self.dim,
            });
        }
        if self.entries.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }

        let n = self.entries.len();
        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(n);

        match self.mode {
            IndexMode::Fp32 => {
                for idx in 0..n {
                    let start = idx * self.dim;
                    let score = dot_f32(query_f32, &self.vectors_f32[start..start + self.dim])?;
                    scored.push((idx, score));
                }
            }
            IndexMode::Int8 => {
                let (q_i8, _) = quantize_f32_to_i8(query_f32, L2_NORM_EPS);
                for idx in 0..n {
                    let start = idx * self.dim;
                    let score = cosine_i8(
                        &q_i8,
                        &self.vectors_i8[start..start + self.dim],
                        L2_NORM_EPS,
                    )?;
                    scored.push((idx, score));
                }
            }
            IndexMode::Binary1Bit => {
                let q_bits = bitpack_f32_to_u64(query_f32)?;
                let words = self.dim / 64;
                for idx in 0..n {
                    let start = idx * words;
                    let dist = hamming_distance(&q_bits, &self.vectors_bits[start..start + words])?;
                    let score = 1.0 - (2.0 * (dist as f32) / (self.dim as f32));
                    scored.push((idx, score));
                }
            }
            IndexMode::Hybrid1BitInt8 => {
                let q_bits = bitpack_f32_to_u64(query_f32)?;
                let (q_i8, _) = quantize_f32_to_i8(query_f32, L2_NORM_EPS);
                let words = self.dim / 64;

                let mut stage1: Vec<(usize, u32)> = Vec::with_capacity(n);
                for idx in 0..n {
                    let start = idx * words;
                    let dist = hamming_distance(&q_bits, &self.vectors_bits[start..start + words])?;
                    stage1.push((idx, dist));
                }
                // Deterministic ascending sort by Hamming distance, tie-break by doc index
                stage1.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

                let stage1_k = rerank_top_k.max(top_k).min(n);
                for &(idx, _) in stage1.iter().take(stage1_k) {
                    let start = idx * self.dim;
                    let score = cosine_i8(
                        &q_i8,
                        &self.vectors_i8[start..start + self.dim],
                        L2_NORM_EPS,
                    )?;
                    scored.push((idx, score));
                }
            }
        }

        // Deterministic descending sort by score, tie-break by doc index
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let limit = top_k.min(scored.len());
        let hits = scored
            .into_iter()
            .take(limit)
            .map(|(idx, score)| {
                let entry = &self.entries[idx];
                SearchHit {
                    id: entry.id.clone(),
                    score,
                    text: entry.text.clone(),
                    category: entry.category.clone(),
                }
            })
            .collect();
        Ok(hits)
    }

    /// Persist the index to disk in JSON format.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), CoreError> {
        let p = path.as_ref();
        let data = serde_json::to_vec(self).map_err(|source| CoreError::ManifestParse {
            path: p.to_path_buf(),
            source,
        })?;
        fs::write(p, data).map_err(|source| CoreError::Io {
            path: p.to_path_buf(),
            source,
        })
    }

    /// Load a previously saved index from disk.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let p = path.as_ref();
        let bytes = fs::read(p).map_err(|source| CoreError::Io {
            path: p.to_path_buf(),
            source,
        })?;
        serde_json::from_slice(&bytes).map_err(|source| CoreError::ManifestParse {
            path: p.to_path_buf(),
            source,
        })
    }
}
