//! Model manifest (`model_manifest.json`) and prompt configuration loader.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::CoreError;

/// Default filename for the exported model manifest (`ARCHITECTURE.md` Section 5.1).
pub const DEFAULT_MANIFEST_FILENAME: &str = "model_manifest.json";

/// Immutable metadata contract written by `lite-lab` and consumed by `lite-runtime`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub model_id: String,
    pub tier: u8,
    pub base_model: String,
    pub license: String,
    pub format: String,
    #[serde(default = "default_model_file")]
    pub model_file: String,
    pub quantization: String,
    pub max_seq_length: usize,
    pub embedding_dim: usize,
    #[serde(default)]
    pub supports_mrl_dims: Vec<usize>,
    pub normalization: String,
    #[serde(default = "default_l2_eps")]
    pub l2_eps: f32,
    #[serde(default)]
    pub binary_packing_supported: bool,
    pub sha256: String,
    #[serde(default)]
    pub benchmark_ref: Option<String>,
}

fn default_model_file() -> String {
    "model.onnx".to_owned()
}

fn default_l2_eps() -> f32 {
    crate::L2_NORM_EPS
}

#[derive(Debug, Deserialize)]
struct SentenceTransformersConfig {
    #[serde(default)]
    prompts: HashMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct TokenizerConfigFile {
    #[serde(default)]
    pad_token: Option<String>,
}

/// Resolved filesystem bundle for an exported ONNX model directory.
#[derive(Debug, Clone)]
pub struct ModelBundle {
    pub dir: PathBuf,
    pub manifest: ModelManifest,
    pub onnx_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub pad_token: String,
    pub prompts: HashMap<String, String>,
}

impl ModelBundle {
    /// Load and validate `model_manifest.json`, prompts, and tokenizer paths from `model_dir`.
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self, CoreError> {
        let dir = model_dir.as_ref().to_path_buf();
        let manifest_path = dir.join(DEFAULT_MANIFEST_FILENAME);
        let manifest_text = fs::read_to_string(&manifest_path).map_err(|source| CoreError::Io {
            path: manifest_path.clone(),
            source,
        })?;
        let manifest: ModelManifest =
            serde_json::from_str(&manifest_text).map_err(|source| CoreError::ManifestParse {
                path: manifest_path,
                source,
            })?;

        if manifest.embedding_dim == 0 {
            return Err(CoreError::InvalidManifest(
                "embedding_dim must be greater than zero".to_owned(),
            ));
        }
        if manifest.max_seq_length == 0 {
            return Err(CoreError::InvalidManifest(
                "max_seq_length must be greater than zero".to_owned(),
            ));
        }

        let onnx_path = dir.join(&manifest.model_file);
        if !onnx_path.is_file() {
            return Err(CoreError::MissingArtifact(onnx_path));
        }
        let tokenizer_path = dir.join("tokenizer.json");
        if !tokenizer_path.is_file() {
            return Err(CoreError::MissingArtifact(tokenizer_path));
        }

        let prompts_path = dir.join("config_sentence_transformers.json");
        let prompts = if prompts_path.is_file() {
            let txt = fs::read_to_string(&prompts_path).map_err(|source| CoreError::Io {
                path: prompts_path.clone(),
                source,
            })?;
            let parsed: SentenceTransformersConfig =
                serde_json::from_str(&txt).map_err(|source| CoreError::ManifestParse {
                    path: prompts_path,
                    source,
                })?;
            parsed.prompts
        } else {
            HashMap::new()
        };

        let tok_cfg_path = dir.join("tokenizer_config.json");
        let pad_token = if tok_cfg_path.is_file() {
            let txt = fs::read_to_string(&tok_cfg_path).map_err(|source| CoreError::Io {
                path: tok_cfg_path.clone(),
                source,
            })?;
            let parsed: TokenizerConfigFile =
                serde_json::from_str(&txt).map_err(|source| CoreError::ManifestParse {
                    path: tok_cfg_path,
                    source,
                })?;
            parsed.pad_token.unwrap_or_else(|| "<pad>".to_owned())
        } else {
            "<pad>".to_owned()
        };

        Ok(Self {
            dir,
            manifest,
            onnx_path,
            tokenizer_path,
            pad_token,
            prompts,
        })
    }

    /// Resolve an optional prompt name (case-insensitive fallback) to its prefix string.
    pub fn resolve_prompt_prefix(&self, prompt_name: Option<&str>) -> Option<&str> {
        let name = prompt_name?;
        if let Some(val) = self.prompts.get(name) {
            return Some(val.as_str());
        }
        let lower = name.to_ascii_lowercase();
        self.prompts
            .iter()
            .find(|(k, _)| k.to_ascii_lowercase() == lower)
            .map(|(_, v)| v.as_str())
    }
}
