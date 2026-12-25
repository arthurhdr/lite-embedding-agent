//! Native PyO3 (`abi3-py39`) Python bindings wrapping `lite-core-rs`.
//!
//! Zero PyTorch, zero Transformers, zero Python runtime dependencies.
//! Releases the Python GIL (`py.allow_threads`) during ONNX inference and HTTPS downloads.

use std::path::PathBuf;

use lite_core_rs::engine::resolve_ort_dylib_path;
use lite_core_rs::hub::{
    list_models as core_list_models, pull_model as core_pull_model,
    pull_ort_runtime as core_pull_ort, resolve_cache_root, resolve_model_dir, PullOptions,
};
use lite_core_rs::{
    dot_f32, CoreError, EngineConfig, EngineOptLevel, FlatIndex, IndexEntry, IndexMode, OnnxEngine,
};
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn map_core_err(err: CoreError) -> PyErr {
    match err {
        CoreError::InvalidDimension { .. }
        | CoreError::InvalidBitpackDimension { .. }
        | CoreError::LengthMismatch { .. }
        | CoreError::InvalidManifest(_) => PyValueError::new_err(err.to_string()),
        CoreError::MissingArtifact(_)
        | CoreError::ModelNotCached { .. }
        | CoreError::OrtLibraryNotFound(_) => PyFileNotFoundError::new_err(err.to_string()),
        _ => PyRuntimeError::new_err(err.to_string()),
    }
}

fn parse_opt_level(level: &str) -> PyResult<EngineOptLevel> {
    match level.to_ascii_lowercase().as_str() {
        "disable" | "none" => Ok(EngineOptLevel::Disable),
        "basic" => Ok(EngineOptLevel::Basic),
        "all" => Ok(EngineOptLevel::All),
        other => Err(PyValueError::new_err(format!(
            "invalid opt_level '{other}'; expected 'disable', 'basic', or 'all'"
        ))),
    }
}

fn normalize_prompt_arg(prompt: Option<&str>) -> Option<String> {
    prompt.and_then(|p| {
        if p.eq_ignore_ascii_case("none") || p.is_empty() {
            None
        } else {
            Some(p.to_owned())
        }
    })
}

/// Native Rust ONNX embedding engine exposed to Python (zero PyTorch required).
#[pyclass(name = "_NativeEmbedder")]
struct NativeEmbedder {
    engine: OnnxEngine,
    default_dim: usize,
    default_prompt: Option<String>,
    batch_size: usize,
}

#[pymethods]
impl NativeEmbedder {
    #[new]
    #[pyo3(signature = (model_dir, *, threads=1, default_dim=None, default_prompt="query", batch_size=16, ort_lib=None, opt_level="basic"))]
    fn new(
        model_dir: &str,
        threads: usize,
        default_dim: Option<usize>,
        default_prompt: Option<&str>,
        batch_size: usize,
        ort_lib: Option<&str>,
        opt_level: &str,
    ) -> PyResult<Self> {
        let mut cfg = EngineConfig::new(PathBuf::from(model_dir));
        cfg.num_threads = threads.max(1);
        cfg.default_prompt = normalize_prompt_arg(default_prompt);
        cfg.batch_size = batch_size.max(1);
        cfg.ort_dylib_path = ort_lib.map(PathBuf::from);
        cfg.opt_level = parse_opt_level(opt_level)?;

        let engine = OnnxEngine::load(cfg).map_err(map_core_err)?;
        let max_dim = engine.embedding_dim();
        let eff_dim = default_dim.unwrap_or(max_dim);
        if eff_dim == 0 || eff_dim > max_dim {
            return Err(PyValueError::new_err(format!(
                "invalid default_dim={eff_dim}; model supports 1..={max_dim}"
            )));
        }

        Ok(Self {
            engine,
            default_dim: eff_dim,
            default_prompt: normalize_prompt_arg(default_prompt),
            batch_size: batch_size.max(1),
        })
    }

    #[getter]
    fn model_id(&self) -> String {
        self.engine.bundle().manifest.model_id.clone()
    }

    #[getter]
    fn tier(&self) -> u8 {
        self.engine.bundle().manifest.tier
    }

    #[getter]
    fn embedding_dim(&self) -> usize {
        self.engine.embedding_dim()
    }

    #[getter]
    fn default_dim(&self) -> usize {
        self.default_dim
    }

    #[getter]
    fn quantization(&self) -> String {
        self.engine.bundle().manifest.quantization.clone()
    }

    #[getter]
    fn supports_mrl_dims(&self) -> Vec<usize> {
        self.engine.bundle().manifest.supports_mrl_dims.clone()
    }

    #[getter]
    fn tokenizer_load_ms(&self) -> f64 {
        self.engine.load_timing().tokenizer_ms
    }

    #[getter]
    fn ort_session_load_ms(&self) -> f64 {
        self.engine.load_timing().ort_session_ms
    }

    #[pyo3(signature = (texts, *, dim=None, prompt=None, batch_size=None))]
    fn encode_f32(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        dim: Option<usize>,
        prompt: Option<&str>,
        batch_size: Option<usize>,
    ) -> PyResult<Vec<Vec<f32>>> {
        let target_dim = dim.unwrap_or(self.default_dim);
        let eff_prompt = match prompt {
            Some(p) => normalize_prompt_arg(Some(p)),
            None => self.default_prompt.clone(),
        };
        let bs = batch_size.unwrap_or(self.batch_size).max(1);

        py.allow_threads(|| {
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            self.engine
                .encode_f32_with_options(&refs, target_dim, eff_prompt.as_deref(), bs)
        })
        .map_err(map_core_err)
    }

    #[pyo3(signature = (texts, *, dim=None, prompt=None, batch_size=None))]
    fn encode_i8(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        dim: Option<usize>,
        prompt: Option<&str>,
        batch_size: Option<usize>,
    ) -> PyResult<Vec<Vec<i8>>> {
        let target_dim = dim.unwrap_or(self.default_dim);
        let eff_prompt = match prompt {
            Some(p) => normalize_prompt_arg(Some(p)),
            None => self.default_prompt.clone(),
        };
        let bs = batch_size.unwrap_or(self.batch_size).max(1);

        py.allow_threads(|| {
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            self.engine
                .encode_i8_with_options(&refs, target_dim, eff_prompt.as_deref(), bs)
        })
        .map_err(map_core_err)
    }

    #[pyo3(signature = (texts, *, dim=None, prompt=None, batch_size=None))]
    fn encode_bits(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        dim: Option<usize>,
        prompt: Option<&str>,
        batch_size: Option<usize>,
    ) -> PyResult<Vec<Vec<u64>>> {
        let target_dim = dim.unwrap_or(self.default_dim);
        let eff_prompt = match prompt {
            Some(p) => normalize_prompt_arg(Some(p)),
            None => self.default_prompt.clone(),
        };
        let bs = batch_size.unwrap_or(self.batch_size).max(1);

        py.allow_threads(|| {
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            self.engine
                .encode_bitpacked_with_options(&refs, target_dim, eff_prompt.as_deref(), bs)
        })
        .map_err(map_core_err)
    }

    #[pyo3(signature = (text_a, text_b, *, dim=None, prompt_a="query", prompt_b="document"))]
    fn similarity(
        &self,
        py: Python<'_>,
        text_a: &str,
        text_b: &str,
        dim: Option<usize>,
        prompt_a: Option<&str>,
        prompt_b: Option<&str>,
    ) -> PyResult<f32> {
        let target_dim = dim.unwrap_or(self.default_dim);
        let pa = normalize_prompt_arg(prompt_a);
        let pb = normalize_prompt_arg(prompt_b);
        let a_owned = text_a.to_owned();
        let b_owned = text_b.to_owned();

        py.allow_threads(|| {
            let va = self.engine.encode_f32_with_options(
                &[a_owned.as_str()],
                target_dim,
                pa.as_deref(),
                1,
            )?;
            let vb = self.engine.encode_f32_with_options(
                &[b_owned.as_str()],
                target_dim,
                pb.as_deref(),
                1,
            )?;
            let (Some(left), Some(right)) = (va.first(), vb.first()) else {
                return Err(CoreError::Inference("empty similarity vector".to_owned()));
            };
            dot_f32(left, right)
        })
        .map_err(map_core_err)
    }

    #[pyo3(signature = (query, intent_ids, intent_texts, *, top_k=3, dim=None))]
    fn route_raw(
        &self,
        py: Python<'_>,
        query: &str,
        intent_ids: Vec<String>,
        intent_texts: Vec<String>,
        top_k: usize,
        dim: Option<usize>,
    ) -> PyResult<Vec<(String, String, f32)>> {
        if intent_ids.len() != intent_texts.len() {
            return Err(PyValueError::new_err(
                "intent_ids and intent_texts must have equal length",
            ));
        }
        if intent_ids.is_empty() {
            return Err(PyValueError::new_err("intents must not be empty"));
        }
        let target_dim = dim.unwrap_or(self.default_dim);
        let q_owned = query.to_owned();
        let bs = self.batch_size;

        py.allow_threads(|| {
            let mut idx = FlatIndex::new(
                self.engine.bundle().manifest.model_id.clone(),
                target_dim,
                IndexMode::Fp32,
            )?;
            let doc_refs: Vec<&str> = intent_texts.iter().map(String::as_str).collect();
            let doc_vecs =
                self.engine
                    .encode_f32_with_options(&doc_refs, target_dim, Some("document"), bs)?;
            for ((id, text), vec) in intent_ids
                .into_iter()
                .zip(intent_texts)
                .zip(doc_vecs.iter())
            {
                idx.add(
                    IndexEntry {
                        id,
                        text,
                        category: None,
                    },
                    vec,
                )?;
            }
            let q_vecs = self.engine.encode_f32_with_options(
                &[q_owned.as_str()],
                target_dim,
                Some("query"),
                1,
            )?;
            let q_vec = q_vecs
                .first()
                .ok_or_else(|| CoreError::Inference("empty query vector".to_owned()))?;
            let hits = idx.search_topk(q_vec, top_k.max(1), top_k.max(1))?;
            Ok(hits
                .into_iter()
                .map(|h| (h.id, h.text, h.score))
                .collect::<Vec<_>>())
        })
        .map_err(map_core_err)
    }
}

#[pyfunction]
#[pyo3(signature = (target, *, revision="main", force=false, with_ort=false, cache_root=None))]
fn pull_model_json(
    py: Python<'_>,
    target: &str,
    revision: &str,
    force: bool,
    with_ort: bool,
    cache_root: Option<&str>,
) -> PyResult<String> {
    let target_owned = target.to_owned();
    let rev_owned = revision.to_owned();
    let root_pb = cache_root.map(PathBuf::from);

    py.allow_threads(|| {
        let opts = PullOptions {
            revision: rev_owned,
            force,
            cache_root: root_pb.clone(),
            ..PullOptions::default()
        };
        let model_report = core_pull_model(&target_owned, &opts)?;
        let ort_report = if with_ort {
            Some(core_pull_ort(root_pb.as_deref(), force, None)?)
        } else {
            None
        };
        let payload = serde_json::json!({
            "model": model_report,
            "ort_runtime": ort_report,
        });
        serde_json::to_string(&payload).map_err(|e| CoreError::Inference(e.to_string()))
    })
    .map_err(map_core_err)
}

#[pyfunction]
#[pyo3(signature = (*, force=false, cache_root=None))]
fn pull_ort_json(py: Python<'_>, force: bool, cache_root: Option<&str>) -> PyResult<String> {
    let root_pb = cache_root.map(PathBuf::from);
    py.allow_threads(|| {
        let report = core_pull_ort(root_pb.as_deref(), force, None)?;
        serde_json::to_string(&report).map_err(|e| CoreError::Inference(e.to_string()))
    })
    .map_err(map_core_err)
}

#[pyfunction]
#[pyo3(signature = (*, cache_root=None))]
fn list_models_json(cache_root: Option<&str>) -> PyResult<String> {
    let root_pb = cache_root.map(PathBuf::from);
    let root = resolve_cache_root(root_pb.as_deref());
    let ort_detected = resolve_ort_dylib_path(None)
        .ok()
        .map(|p| p.display().to_string());
    let models = core_list_models(root_pb.as_deref());
    let payload = serde_json::json!({
        "cache_root": root.display().to_string(),
        "ort_dylib_detected": ort_detected,
        "models": models,
    });
    serde_json::to_string(&payload).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (model_ref, *, cache_root=None))]
fn resolve_model_path(model_ref: &str, cache_root: Option<&str>) -> PyResult<String> {
    let root_pb = cache_root.map(PathBuf::from);
    let resolved = resolve_model_dir(model_ref, root_pb.as_deref()).map_err(map_core_err)?;
    Ok(resolved.display().to_string())
}

#[pyfunction]
fn cosine_similarity(a: Vec<f32>, b: Vec<f32>) -> PyResult<f32> {
    dot_f32(&a, &b).map_err(map_core_err)
}

#[pymodule]
fn _lite_embed(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<NativeEmbedder>()?;
    m.add_function(wrap_pyfunction!(pull_model_json, m)?)?;
    m.add_function(wrap_pyfunction!(pull_ort_json, m)?)?;
    m.add_function(wrap_pyfunction!(list_models_json, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_model_path, m)?)?;
    m.add_function(wrap_pyfunction!(cosine_similarity, m)?)?;
    Ok(())
}
