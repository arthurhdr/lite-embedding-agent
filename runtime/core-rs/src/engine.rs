//! ONNX Runtime (`ort`, `load-dynamic`) CPU inference engine for Tiers 1 and 2.

use std::env;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

use crate::manifest::ModelBundle;
use crate::tokenizer::NativeTokenizer;
use crate::{
    bitpack_f32_to_u64, l2_normalize_in_place, quantize_f32_to_i8, CoreError, EmbeddingRuntime,
};

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

/// ONNX Runtime graph optimization level exposed cleanly to callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineOptLevel {
    Disable,
    Basic,
    All,
}

impl EngineOptLevel {
    fn to_ort(self) -> GraphOptimizationLevel {
        match self {
            Self::Disable => GraphOptimizationLevel::Disable,
            Self::Basic => GraphOptimizationLevel::Level1,
            Self::All => GraphOptimizationLevel::All,
        }
    }
}

/// Fine-grained startup timing breakdown for cold-start diagnostics.
#[derive(Debug, Clone, Copy)]
pub struct LoadTiming {
    pub tokenizer_ms: f64,
    pub ort_session_ms: f64,
}

/// Configuration options for [`OnnxEngine`].
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Directory containing `model_manifest.json`, `model.onnx`, and `tokenizer.json`.
    pub model_dir: PathBuf,
    /// Intra-op CPU thread count (`1` recommended for `PROF-T1-CONSTRAINED` and CLI).
    pub num_threads: usize,
    /// Optional prompt key from `config_sentence_transformers.json` (e.g., `"query"`, `"document"`, `"STS"`).
    pub default_prompt: Option<String>,
    /// Optional explicit path to `libonnxruntime.so` (falls back to `ORT_DYLIB_PATH` and auto-discovery).
    pub ort_dylib_path: Option<PathBuf>,
    /// Default batch size used when encoding slices of texts.
    pub batch_size: usize,
    /// ONNX Runtime graph optimization level (`Basic` minimizes cold-start overhead with identical warm speed).
    pub opt_level: EngineOptLevel,
}

impl EngineConfig {
    /// Construct a sensible default single-thread configuration for `model_dir`.
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            num_threads: 1,
            default_prompt: Some("query".to_owned()),
            ort_dylib_path: None,
            batch_size: 1,
            opt_level: EngineOptLevel::Basic,
        }
    }
}

/// Discover `libonnxruntime` shared library path cleanly without hidden panics.
///
/// Search priority:
/// 1. Explicit `--ort-lib <path>`
/// 2. `ORT_DYLIB_PATH` environment variable
/// 3. Managed cache `<cache_root>/lib/` (installed via `lite-embed pull --with-ort`)
/// 4. Next to the current executable (portable release bundle layout)
/// 5. Active Python virtualenv / Conda (`VIRTUAL_ENV` / `CONDA_PREFIX`)
/// 6. Standard OS library directories (`/usr/lib`, `/usr/local/lib`, `/opt/homebrew/lib`)
pub fn resolve_ort_dylib_path(explicit: Option<&Path>) -> Result<PathBuf, CoreError> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(path.to_path_buf());
        }
        return Err(CoreError::OrtLibraryNotFound(format!(
            "explicit --ort-lib path does not exist: {}",
            path.display()
        )));
    }

    if let Ok(env_val) = env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_val.trim());
        if p.is_file() {
            return Ok(p);
        }
        return Err(CoreError::OrtLibraryNotFound(format!(
            "ORT_DYLIB_PATH does not point to a file: {}",
            p.display()
        )));
    }

    let dylib_names = [
        "libonnxruntime.so",
        "libonnxruntime.dylib",
        "onnxruntime.dll",
    ];

    // 3. Managed cache directory (`lite-embed pull --with-ort`)
    let managed_lib = crate::hub::managed_ort_lib_dir(None);
    if let Some(found) = find_ort_in_dir(&managed_lib, &dylib_names) {
        return Ok(found);
    }

    // 4. Next to current executable (portable release bundle layout)
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            if let Some(found) = find_ort_in_dir(parent, &dylib_names) {
                return Ok(found);
            }
        }
    }

    // 5. Active Python virtual environment / Conda prefix (convenience for local devs)
    for env_key in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Ok(prefix) = env::var(env_key) {
            if let Some(found) = find_ort_in_python_env(Path::new(prefix.trim()), &dylib_names) {
                return Ok(found);
            }
        }
    }

    // 6. Standard OS system library directories
    for sys_dir in [
        "/usr/lib",
        "/usr/local/lib",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/opt/homebrew/lib",
    ] {
        if let Some(found) = find_ort_in_dir(Path::new(sys_dir), &dylib_names) {
            return Ok(found);
        }
    }

    Err(CoreError::OrtLibraryNotFound(
        "could not locate libonnxruntime shared library; run `lite-embed pull --with-ort`, \
         set ORT_DYLIB_PATH, or pass --ort-lib"
            .to_owned(),
    ))
}

fn find_ort_in_dir(dir: &Path, names: &[&str]) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    for name in names {
        let exact = dir.join(name);
        if exact.is_file() {
            return Some(exact);
        }
    }
    // Fallback for versioned shared libs (e.g. `libonnxruntime.so.1.32.0` or `libonnxruntime.1.32.0.dylib`)
    let entries = std::fs::read_dir(dir).ok()?;
    let mut versioned: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .map(|f| {
                        f.starts_with("libonnxruntime.so.")
                            || (f.starts_with("libonnxruntime.") && f.ends_with(".dylib"))
                    })
                    .unwrap_or(false)
        })
        .collect();
    versioned.sort();
    versioned.pop()
}

fn find_ort_in_python_env(prefix: &Path, names: &[&str]) -> Option<PathBuf> {
    // Windows layout: <venv>/Lib/site-packages/onnxruntime/capi
    let win_capi = prefix
        .join("Lib")
        .join("site-packages")
        .join("onnxruntime")
        .join("capi");
    if let Some(found) = find_ort_in_dir(&win_capi, names) {
        return Some(found);
    }
    // POSIX layout: <venv>/lib/python3.*/site-packages/onnxruntime/capi
    let lib_dir = prefix.join("lib");
    let entries = std::fs::read_dir(lib_dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir()
            && p.file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.starts_with("python"))
                .unwrap_or(false)
        {
            let capi = p.join("site-packages").join("onnxruntime").join("capi");
            if let Some(found) = find_ort_in_dir(&capi, names) {
                return Some(found);
            }
        }
    }
    None
}

fn get_or_init_ort_env(dylib_path: &Path) -> Result<&'static Environment, CoreError> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let created = ort::init_from(dylib_path)
        .map_err(|err| CoreError::Inference(format!("failed to load ORT dylib: {err}")))?
        .with_name("lite-core-rs")
        .build()
        .map_err(|err| CoreError::Inference(format!("failed to build ORT environment: {err}")))?;
    let _ = ORT_ENV.set(created);
    ORT_ENV
        .get()
        .ok_or_else(|| CoreError::Inference("ORT environment initialization race".to_owned()))
}

/// Thread-safe ONNX Runtime CPU embedding engine implementing [`EmbeddingRuntime`].
pub struct OnnxEngine {
    bundle: ModelBundle,
    tokenizer: NativeTokenizer,
    session: Mutex<Session>,
    default_prompt: Option<String>,
    batch_size: usize,
    load_timing: LoadTiming,
}

impl OnnxEngine {
    /// Load manifest, native tokenizer, and ONNX session with explicit thread controls.
    pub fn load(config: EngineConfig) -> Result<Self, CoreError> {
        let bundle = ModelBundle::load(&config.model_dir)?;

        let t_tok = Instant::now();
        let tokenizer = NativeTokenizer::from_file(
            &bundle.tokenizer_path,
            bundle.manifest.max_seq_length,
            &bundle.pad_token,
        )?;
        let tokenizer_ms = t_tok.elapsed().as_secs_f64() * 1000.0;

        let t_ort = Instant::now();
        let dylib = resolve_ort_dylib_path(config.ort_dylib_path.as_deref())?;
        let env = get_or_init_ort_env(&dylib)?;

        let threads = config.num_threads.max(1);
        let session = Session::builder(env)
            .map_err(|err| CoreError::Inference(err.to_string()))?
            .with_intra_threads(threads)
            .map_err(|err| CoreError::Inference(err.to_string()))?
            .with_inter_threads(1)
            .map_err(|err| CoreError::Inference(err.to_string()))?
            .with_parallel_execution(false)
            .map_err(|err| CoreError::Inference(err.to_string()))?
            .with_optimization_level(config.opt_level.to_ort())
            .map_err(|err| CoreError::Inference(err.to_string()))?
            .commit_from_file(&bundle.onnx_path)
            .map_err(|err| CoreError::Inference(err.to_string()))?;
        let ort_session_ms = t_ort.elapsed().as_secs_f64() * 1000.0;

        Ok(Self {
            bundle,
            tokenizer,
            session: Mutex::new(session),
            default_prompt: config.default_prompt,
            batch_size: config.batch_size.max(1),
            load_timing: LoadTiming {
                tokenizer_ms,
                ort_session_ms,
            },
        })
    }

    /// Access the loaded model bundle and manifest metadata.
    pub fn bundle(&self) -> &ModelBundle {
        &self.bundle
    }

    /// Startup timing breakdown recorded during [`OnnxEngine::load`].
    pub fn load_timing(&self) -> LoadTiming {
        self.load_timing
    }

    /// Native full embedding dimension reported by `model_manifest.json`.
    pub fn embedding_dim(&self) -> usize {
        self.bundle.manifest.embedding_dim
    }

    /// Encode texts with an explicit prompt key, MRL target dimension, and batch size.
    pub fn encode_f32_with_options(
        &self,
        texts: &[&str],
        dim: usize,
        prompt_name: Option<&str>,
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, CoreError> {
        let (vectors, _) = self.encode_f32_with_usage(texts, dim, prompt_name, batch_size)?;
        Ok(vectors)
    }

    /// Encode texts and also return exact non-padding prompt token count for OpenAI `usage`.
    pub fn encode_f32_with_usage(
        &self,
        texts: &[&str],
        dim: usize,
        prompt_name: Option<&str>,
        batch_size: usize,
    ) -> Result<(Vec<Vec<f32>>, usize), CoreError> {
        let full_dim = self.bundle.manifest.embedding_dim;
        if dim == 0 || dim > full_dim {
            return Err(CoreError::InvalidDimension {
                requested: dim,
                max_supported: full_dim,
            });
        }
        if texts.is_empty() {
            return Ok((Vec::new(), 0));
        }

        let effective_bs = batch_size.max(1);
        let prefix = self.bundle.resolve_prompt_prefix(prompt_name);
        let eps = self.bundle.manifest.l2_eps;

        let mut all_vectors: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
        let mut total_tokens: usize = 0;
        let mut guard = self.session.lock().map_err(|_| CoreError::LockPoisoned)?;

        for chunk in texts.chunks(effective_bs) {
            let batch = self.tokenizer.encode_batch(chunk, prefix)?;
            let shape = [batch.batch_size, batch.seq_len];
            let chunk_tokens = batch.attention_mask.iter().filter(|&&m| m > 0).count();
            total_tokens = total_tokens.saturating_add(chunk_tokens);

            let ids_tensor = Tensor::from_array((shape, batch.input_ids))
                .map_err(|err| CoreError::Inference(err.to_string()))?;
            let mask_tensor = Tensor::from_array((shape, batch.attention_mask))
                .map_err(|err| CoreError::Inference(err.to_string()))?;

            let outputs = guard
                .run(ort::inputs![
                    "input_ids" => ids_tensor,
                    "attention_mask" => mask_tensor,
                ])
                .map_err(|err| CoreError::Inference(err.to_string()))?;

            let out_val = outputs.get("sentence_embedding").ok_or_else(|| {
                CoreError::Inference(
                    "ONNX model did not return 'sentence_embedding' output".to_owned(),
                )
            })?;
            let (out_shape, raw_slice) = out_val
                .try_extract_tensor::<f32>()
                .map_err(|err| CoreError::Inference(err.to_string()))?;

            if out_shape.len() != 2 {
                return Err(CoreError::Inference(format!(
                    "expected 2D output tensor [B, D], got rank {}",
                    out_shape.len()
                )));
            }
            let out_rows = usize::try_from(out_shape[0]).map_err(|_| {
                CoreError::Inference(format!("negative output batch dimension: {}", out_shape[0]))
            })?;
            let out_cols = usize::try_from(out_shape[1]).map_err(|_| {
                CoreError::Inference(format!("negative output dim: {}", out_shape[1]))
            })?;
            if out_rows != chunk.len() || out_cols < dim {
                return Err(CoreError::Inference(format!(
                    "unexpected output shape [{out_rows}, {out_cols}] for batch={} dim={dim}",
                    chunk.len()
                )));
            }

            for row_idx in 0..out_rows {
                let row_start = row_idx * out_cols;
                let mut vec = raw_slice[row_start..row_start + dim].to_vec();
                l2_normalize_in_place(&mut vec, eps);
                if vec.iter().any(|v| !v.is_finite()) {
                    return Err(CoreError::NonFiniteOutput);
                }
                all_vectors.push(vec);
            }
        }

        Ok((all_vectors, total_tokens))
    }

    /// Encode texts into symmetric INT8 vectors using explicit prompt & batch options.
    pub fn encode_i8_with_options(
        &self,
        texts: &[&str],
        dim: usize,
        prompt_name: Option<&str>,
        batch_size: usize,
    ) -> Result<Vec<Vec<i8>>, CoreError> {
        let f32_vecs = self.encode_f32_with_options(texts, dim, prompt_name, batch_size)?;
        let eps = self.bundle.manifest.l2_eps;
        Ok(f32_vecs
            .iter()
            .map(|v| quantize_f32_to_i8(v, eps).0)
            .collect())
    }

    /// Encode texts into 1-bit sign-binarized `u64` words using explicit prompt & batch options.
    pub fn encode_bitpacked_with_options(
        &self,
        texts: &[&str],
        dim: usize,
        prompt_name: Option<&str>,
        batch_size: usize,
    ) -> Result<Vec<Vec<u64>>, CoreError> {
        let f32_vecs = self.encode_f32_with_options(texts, dim, prompt_name, batch_size)?;
        f32_vecs.iter().map(|v| bitpack_f32_to_u64(v)).collect()
    }
}

impl EmbeddingRuntime for OnnxEngine {
    fn encode_f32(&self, texts: &[&str], dim: usize) -> Result<Vec<Vec<f32>>, CoreError> {
        self.encode_f32_with_options(texts, dim, self.default_prompt.as_deref(), self.batch_size)
    }

    fn encode_i8(&self, texts: &[&str], dim: usize) -> Result<Vec<Vec<i8>>, CoreError> {
        self.encode_i8_with_options(texts, dim, self.default_prompt.as_deref(), self.batch_size)
    }

    fn encode_bitpacked(&self, texts: &[&str], dim: usize) -> Result<Vec<Vec<u64>>, CoreError> {
        self.encode_bitpacked_with_options(
            texts,
            dim,
            self.default_prompt.as_deref(),
            self.batch_size,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn finds_versioned_and_python_venv_ort_dylib() -> Result<(), CoreError> {
        let tmp = env::temp_dir().join(format!("lite_embed_ort_disc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let capi = tmp
            .join("lib")
            .join("python3.12")
            .join("site-packages")
            .join("onnxruntime")
            .join("capi");
        fs::create_dir_all(&capi).map_err(|source| CoreError::Io {
            path: capi.clone(),
            source,
        })?;
        let dylib = capi.join("libonnxruntime.so.1.32.0");
        fs::write(&dylib, b"ELF").map_err(|source| CoreError::Io {
            path: dylib.clone(),
            source,
        })?;

        let names = [
            "libonnxruntime.so",
            "libonnxruntime.dylib",
            "onnxruntime.dll",
        ];
        let found = find_ort_in_python_env(&tmp, &names);
        assert_eq!(found, Some(dylib));

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }
}
