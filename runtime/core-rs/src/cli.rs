//! CLI implementation for `lite-embed` (`encode`, `index`, `query`, `route`, `bench`).
//!
//! Strict Unix pipe contract (`GEMINI.md` Section 4):
//! - `stdout`: strictly machine-readable JSON only.
//! - `stderr`: all diagnostics, timings, warnings, and errors.

use std::cmp::Ordering;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};

use crate::engine::resolve_ort_dylib_path;
use crate::hub::{
    list_models, pull_model, pull_ort_runtime, resolve_cache_root, resolve_model_dir,
    ModelStatusEntry, OrtPullReport, PullOptions, PullReport,
};
use crate::server::{serve_until, OnnxServerBackend, ServerConfig};
use crate::{
    EngineConfig, EngineOptLevel, FlatIndex, IndexEntry, IndexMode, OnnxEngine, SearchHit,
};

#[derive(Debug, Parser)]
#[command(
    name = "lite-embed",
    version,
    about = "Ultra-light offline semantic embedding CLI (zero Python, stdout=JSON)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OutputFormat {
    F32,
    I8,
    Bits,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliIndexMode {
    Fp32,
    Int8,
    Binary,
    Hybrid,
}

impl From<CliIndexMode> for IndexMode {
    fn from(value: CliIndexMode) -> Self {
        match value {
            CliIndexMode::Fp32 => Self::Fp32,
            CliIndexMode::Int8 => Self::Int8,
            CliIndexMode::Binary => Self::Binary1Bit,
            CliIndexMode::Hybrid => Self::Hybrid1BitInt8,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliOptLevel {
    Disable,
    Basic,
    All,
}

impl From<CliOptLevel> for EngineOptLevel {
    fn from(value: CliOptLevel) -> Self {
        match value {
            CliOptLevel::Disable => Self::Disable,
            CliOptLevel::Basic => Self::Basic,
            CliOptLevel::All => Self::All,
        }
    }
}

#[derive(Debug, Args)]
struct ModelArgs {
    /// Cached model alias (e.g. `edge-int4`, `core-int4`) or local directory path.
    #[arg(long, conflicts_with = "model_dir")]
    model: Option<String>,

    /// Path to exported ONNX model directory containing model_manifest.json.
    #[arg(long)]
    model_dir: Option<PathBuf>,

    /// Optional explicit path to libonnxruntime.so (overrides ORT_DYLIB_PATH).
    #[arg(long)]
    ort_lib: Option<PathBuf>,

    /// Number of CPU intra-op threads.
    #[arg(long, default_value_t = 1)]
    threads: usize,

    /// ONNX Runtime graph optimization level.
    #[arg(long, value_enum, default_value_t = CliOptLevel::Basic)]
    opt_level: CliOptLevel,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Download a model from Hugging Face Hub into local cache with SHA-256 verification.
    Pull {
        /// Built-in alias (`edge-int4`, `edge-int8`, `core-int4`, `core-int8`) or `<owner>/<repo>[:<subdir>]`.
        target: Option<String>,

        /// Hugging Face revision (branch, tag, or commit SHA).
        #[arg(long, default_value = "main")]
        revision: String,

        /// Re-download even if already cached locally.
        #[arg(long, default_value_t = false)]
        force: bool,

        /// Also download and install official Microsoft ONNX Runtime shared library into cache.
        #[arg(long, default_value_t = false)]
        with_ort: bool,

        /// Download only the ONNX Runtime shared library without pulling a model.
        #[arg(long, default_value_t = false)]
        ort_only: bool,
    },

    /// List built-in aliases, locally cached models, and detected ONNX Runtime library path.
    Models,

    /// Encode input texts into L2-normalized FP32, INT8, or 1-bit vectors.
    Encode {
        #[command(flatten)]
        model: ModelArgs,

        /// Target MRL embedding dimension (defaults to full model dimension).
        #[arg(long)]
        dim: Option<usize>,

        /// Output vector representation format.
        #[arg(long, value_enum, default_value_t = OutputFormat::F32)]
        format: OutputFormat,

        /// Prompt key (query, document, STS; "none" to disable).
        #[arg(long, default_value = "query")]
        prompt: String,

        /// Inference batch size.
        #[arg(long, default_value_t = 1)]
        batch_size: usize,

        /// Read a JSON array of strings from stdin (preserves newlines/empty strings losslessly).
        #[arg(long, default_value_t = false)]
        stdin_json: bool,

        /// Input texts (if omitted, reads lines from stdin).
        texts: Vec<String>,
    },

    /// Index a JSONL corpus (or plain lines from stdin) into a compact local vector index file.
    Index {
        #[command(flatten)]
        model: ModelArgs,

        /// Optional JSONL corpus path (`{"id", "text", "category"?}`). Reads stdin lines if omitted.
        #[arg(long)]
        input: Option<PathBuf>,

        /// Output path for the persisted flat vector index.
        #[arg(long)]
        output: PathBuf,

        /// Target MRL dimension (defaults to 256).
        #[arg(long, default_value_t = 256)]
        dim: usize,

        /// Storage and search precision mode.
        #[arg(long, value_enum, default_value_t = CliIndexMode::Hybrid)]
        mode: CliIndexMode,

        /// Prompt key used for document embeddings.
        #[arg(long, default_value = "document")]
        prompt: String,

        /// Batch size for indexing.
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
    },

    /// Query a persisted local vector index and return ranked Top-K hits as JSON.
    Query {
        #[command(flatten)]
        model: ModelArgs,

        /// Path to a saved index created by `lite-embed index`.
        #[arg(long)]
        index: PathBuf,

        /// Number of top results to return.
        #[arg(long, default_value_t = 5)]
        top_k: usize,

        /// Stage-1 Hamming candidate pool size for hybrid mode.
        #[arg(long, default_value_t = 10)]
        rerank_top_k: usize,

        /// Prompt key used for query embeddings.
        #[arg(long, default_value = "query")]
        prompt: String,

        /// Query text (if omitted, reads queries line-by-line from stdin).
        query: Option<String>,
    },

    /// Semantic intent router and Unix pipe log/line matcher.
    Route {
        #[command(flatten)]
        model: ModelArgs,

        /// JSONL file of canonical intents (`{"id", "text", "category"?}`).
        #[arg(long, conflicts_with = "match_query")]
        intents: Option<PathBuf>,

        /// Pre-built index file for zero-indexing-cost intent routing.
        #[arg(long, conflicts_with_all = ["intents", "match_query"])]
        index: Option<PathBuf>,

        /// Pipe filter mode: rank stdin lines against this natural-language query.
        #[arg(long = "match")]
        match_query: Option<String>,

        /// Target MRL dimension when building ephemeral index (default 256).
        #[arg(long, default_value_t = 256)]
        dim: usize,

        /// Ephemeral index precision mode (default hybrid).
        #[arg(long, value_enum, default_value_t = CliIndexMode::Hybrid)]
        mode: CliIndexMode,

        /// Number of top results to return.
        #[arg(long, default_value_t = 3)]
        top_k: usize,

        /// Stage-1 Hamming candidate pool size for hybrid mode.
        #[arg(long, default_value_t = 10)]
        rerank_top_k: usize,

        /// Minimum Top-1 vs Top-2 confidence margin to mark a route as confident.
        #[arg(long, default_value_t = 0.05)]
        min_margin: f32,

        /// Minimum Top-1 similarity score to mark a route as confident.
        #[arg(long, default_value_t = 0.35)]
        min_score: f32,

        /// Query text for intent routing (if omitted, reads lines from stdin).
        query: Option<String>,
    },

    /// Start an ultra-light OpenAI-compatible HTTP server (`/v1/embeddings`, `/v1/models`, `/health`).
    Serve {
        #[command(flatten)]
        model: ModelArgs,

        /// Interface host to bind (defaults to localhost `127.0.0.1`).
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// TCP port to listen on.
        #[arg(long, default_value_t = 8080)]
        port: u16,

        /// Default MRL embedding dimension when client omits `dimensions`.
        #[arg(long)]
        dim: Option<usize>,

        /// Default prompt key (`query`, `document`, `STS`, or `none`).
        #[arg(long, default_value = "query")]
        prompt: String,

        /// Internal inference chunk batch size.
        #[arg(long, default_value_t = 16)]
        batch_size: usize,

        /// Maximum texts allowed in a single `/v1/embeddings` request.
        #[arg(long, default_value_t = 256)]
        max_batch_size: usize,

        /// Maximum HTTP request body size in bytes (default 2 MiB).
        #[arg(long, default_value_t = 2_097_152)]
        max_body_bytes: usize,

        /// Optional Bearer API key for `/v1/*` endpoints (falls back to `LITE_EMBED_API_KEY`).
        #[arg(long)]
        api_key: Option<String>,

        /// Enable permissive CORS headers (`Access-Control-Allow-Origin: *`).
        #[arg(long, default_value_t = false)]
        cors: bool,
    },

    /// Measure native Rust Cold-Start, Warm BS=1 latency, and OS Peak RSS / cgroup peak.
    Bench {
        #[command(flatten)]
        model: ModelArgs,

        /// Target MRL dimension (defaults to 256).
        #[arg(long, default_value_t = 256)]
        dim: usize,

        /// Discarded warm-up iterations before measuring warm latency.
        #[arg(long, default_value_t = 10)]
        warmup: usize,

        /// Measured BS=1 warm iterations.
        #[arg(long, default_value_t = 30)]
        runs: usize,
    },
}

#[derive(Debug, Deserialize)]
struct JsonlDocRow {
    id: String,
    text: String,
    #[serde(default)]
    category: Option<String>,
}

#[derive(Serialize)]
struct EncodeResponseF32 {
    model_id: String,
    dim: usize,
    format: &'static str,
    vectors: Vec<Vec<f32>>,
}

#[derive(Serialize)]
struct EncodeResponseI8 {
    model_id: String,
    dim: usize,
    format: &'static str,
    vectors: Vec<Vec<i8>>,
}

#[derive(Serialize)]
struct EncodeResponseBits {
    model_id: String,
    dim: usize,
    format: &'static str,
    vectors: Vec<Vec<u64>>,
}

#[derive(Serialize)]
struct IndexSummary {
    index_path: String,
    model_id: String,
    dim: usize,
    mode: IndexMode,
    count: usize,
    index_bytes: u64,
}

#[derive(Serialize)]
struct QueryResponse {
    query: String,
    top1_top2_margin: f32,
    hits: Vec<SearchHit>,
}

#[derive(Serialize)]
struct RouteDecision {
    query: String,
    matched_id: Option<String>,
    score: f32,
    margin: f32,
    confident: bool,
    hits: Vec<SearchHit>,
}

#[derive(Serialize)]
struct PullCommandResponse {
    model: Option<PullReport>,
    ort_runtime: Option<OrtPullReport>,
}

#[derive(Serialize)]
struct ModelsCommandResponse {
    cache_root: String,
    ort_dylib_detected: Option<String>,
    models: Vec<ModelStatusEntry>,
}

#[derive(Serialize)]
struct BenchReport {
    model_id: String,
    quantization: String,
    dim: usize,
    threads: usize,
    tokenizer_load_ms: f64,
    ort_session_load_ms: f64,
    first_infer_ms: f64,
    cold_start_ms: f64,
    warm_p50_ms: f64,
    warm_p95_ms: f64,
    warm_mean_ms: f64,
    peak_rss_vmhwm_mb: f64,
    cgroup_memory_peak_mb: Option<f64>,
}

fn normalize_prompt(prompt: String) -> Option<String> {
    if prompt.eq_ignore_ascii_case("none") {
        None
    } else {
        Some(prompt)
    }
}

fn build_engine(
    args: &ModelArgs,
    default_prompt: Option<String>,
    batch_size: usize,
) -> Result<OnnxEngine, String> {
    let model_dir = match (&args.model_dir, &args.model) {
        (Some(dir), _) => dir.clone(),
        (None, Some(alias_or_path)) => {
            resolve_model_dir(alias_or_path, None).map_err(|err| err.to_string())?
        }
        (None, None) => {
            return Err(
                "missing model: pass `--model <alias>` (e.g. `edge-int4`) or `--model-dir <path>`"
                    .to_owned(),
            );
        }
    };
    let mut cfg = EngineConfig::new(model_dir);
    cfg.num_threads = args.threads;
    cfg.ort_dylib_path = args.ort_lib.clone();
    cfg.default_prompt = default_prompt;
    cfg.batch_size = batch_size;
    cfg.opt_level = args.opt_level.into();
    OnnxEngine::load(cfg).map_err(|err| err.to_string())
}

fn read_input_texts(texts: Vec<String>, stdin_json: bool) -> Result<Vec<String>, String> {
    if !texts.is_empty() {
        return Ok(texts);
    }
    let stdin = io::stdin();
    if stdin_json {
        let parsed: Vec<String> = serde_json::from_reader(stdin.lock())
            .map_err(|err| format!("failed to parse JSON string array from stdin: {err}"))?;
        return Ok(parsed);
    }
    let mut lines = Vec::new();
    for line in stdin.lock().lines() {
        let text = line.map_err(|err| format!("failed reading stdin: {err}"))?;
        lines.push(text);
    }
    Ok(lines)
}

fn load_entries_from_jsonl(path: &Path) -> Result<Vec<IndexEntry>, String> {
    let content = fs::read_to_string(path)
        .map_err(|err| format!("failed reading corpus {}: {err}", path.display()))?;
    let mut entries = Vec::new();
    for (line_idx, raw) in content.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: JsonlDocRow = serde_json::from_str(trimmed).map_err(|err| {
            format!(
                "invalid JSONL at {}:{}: {err}",
                path.display(),
                line_idx + 1
            )
        })?;
        entries.push(IndexEntry {
            id: row.id,
            text: row.text,
            category: row.category,
        });
    }
    Ok(entries)
}

fn load_entries_from_stdin() -> Result<Vec<IndexEntry>, String> {
    let stdin = io::stdin();
    let mut entries = Vec::new();
    for (idx, line) in stdin.lock().lines().enumerate() {
        let text = line.map_err(|err| format!("failed reading stdin: {err}"))?;
        if text.trim().is_empty() {
            continue;
        }
        entries.push(IndexEntry {
            id: format!("line_{}", idx + 1),
            text,
            category: None,
        });
    }
    Ok(entries)
}

fn build_flat_index(
    engine: &OnnxEngine,
    entries: Vec<IndexEntry>,
    dim: usize,
    mode: IndexMode,
    prompt: Option<&str>,
    batch_size: usize,
) -> Result<FlatIndex, String> {
    let mut index = FlatIndex::new(engine.bundle().manifest.model_id.clone(), dim, mode)
        .map_err(|err| err.to_string())?;
    let text_refs: Vec<&str> = entries.iter().map(|e| e.text.as_str()).collect();
    let vectors = engine
        .encode_f32_with_options(&text_refs, dim, prompt, batch_size)
        .map_err(|err| err.to_string())?;
    for (entry, vec) in entries.into_iter().zip(vectors.iter()) {
        index.add(entry, vec).map_err(|err| err.to_string())?;
    }
    Ok(index)
}

fn compute_margin(hits: &[SearchHit]) -> f32 {
    if hits.len() >= 2 {
        hits[0].score - hits[1].score
    } else if hits.len() == 1 {
        hits[0].score
    } else {
        0.0
    }
}

fn write_json_line<T: Serialize>(value: &T) -> Result<(), String> {
    let mut stdout = io::stdout().lock();
    serde_json::to_writer(&mut stdout, value)
        .map_err(|err| format!("failed writing JSON to stdout: {err}"))?;
    writeln!(stdout).map_err(|err| format!("failed flushing stdout: {err}"))
}

fn read_vmhwm_mb() -> f64 {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

fn read_cgroup_peak_mb() -> Option<f64> {
    for path in [
        "/sys/fs/cgroup/memory.peak",
        "/sys/fs/cgroup/memory.current",
    ] {
        if let Ok(txt) = fs::read_to_string(path) {
            if let Ok(bytes) = txt.trim().parse::<f64>() {
                return Some(bytes / (1024.0 * 1024.0));
            }
        }
    }
    None
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx_f = (p / 100.0) * ((sorted.len() - 1) as f64);
    let lo = idx_f.floor() as usize;
    let hi = idx_f.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx_f - (lo as f64);
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

/// Entry point invoked by the `lite-embed` binary.
pub fn run() -> Result<(), String> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Pull {
            target,
            revision,
            force,
            with_ort,
            ort_only,
        } => {
            if ort_only {
                let ort_report =
                    pull_ort_runtime(None, force, None).map_err(|err| err.to_string())?;
                write_json_line(&PullCommandResponse {
                    model: None,
                    ort_runtime: Some(ort_report),
                })?;
                return Ok(());
            }

            let target_name = target.ok_or_else(|| {
                "missing model target: specify an alias (e.g. `edge-int4`, `core-int4`), \
                 `<owner>/<repo>[:<subdir>]`, or `--ort-only`"
                    .to_owned()
            })?;

            let opts = PullOptions {
                revision,
                force,
                ..PullOptions::default()
            };
            let model_report = pull_model(&target_name, &opts).map_err(|err| err.to_string())?;
            let ort_report = if with_ort {
                Some(pull_ort_runtime(None, force, None).map_err(|err| err.to_string())?)
            } else {
                None
            };
            write_json_line(&PullCommandResponse {
                model: Some(model_report),
                ort_runtime: ort_report,
            })?;
            Ok(())
        }

        Commands::Models => {
            let cache_root = resolve_cache_root(None);
            let ort_detected = resolve_ort_dylib_path(None)
                .ok()
                .map(|p| p.display().to_string());
            let models = list_models(None);
            write_json_line(&ModelsCommandResponse {
                cache_root: cache_root.display().to_string(),
                ort_dylib_detected: ort_detected,
                models,
            })?;
            Ok(())
        }

        Commands::Encode {
            model,
            dim,
            format,
            prompt,
            batch_size,
            stdin_json,
            texts,
        } => {
            let input_texts = read_input_texts(texts, stdin_json)?;
            let prompt_opt = normalize_prompt(prompt);
            let engine = build_engine(&model, prompt_opt.clone(), batch_size)?;
            let target_dim = dim.unwrap_or_else(|| engine.embedding_dim());
            let refs: Vec<&str> = input_texts.iter().map(String::as_str).collect();

            let t_inf = Instant::now();
            match format {
                OutputFormat::F32 => {
                    let vectors = engine
                        .encode_f32_with_options(
                            &refs,
                            target_dim,
                            prompt_opt.as_deref(),
                            batch_size,
                        )
                        .map_err(|err| err.to_string())?;
                    write_json_line(&EncodeResponseF32 {
                        model_id: engine.bundle().manifest.model_id.clone(),
                        dim: target_dim,
                        format: "f32",
                        vectors,
                    })?;
                }
                OutputFormat::I8 => {
                    let vectors = engine
                        .encode_i8_with_options(
                            &refs,
                            target_dim,
                            prompt_opt.as_deref(),
                            batch_size,
                        )
                        .map_err(|err| err.to_string())?;
                    write_json_line(&EncodeResponseI8 {
                        model_id: engine.bundle().manifest.model_id.clone(),
                        dim: target_dim,
                        format: "i8",
                        vectors,
                    })?;
                }
                OutputFormat::Bits => {
                    let vectors = engine
                        .encode_bitpacked_with_options(
                            &refs,
                            target_dim,
                            prompt_opt.as_deref(),
                            batch_size,
                        )
                        .map_err(|err| err.to_string())?;
                    write_json_line(&EncodeResponseBits {
                        model_id: engine.bundle().manifest.model_id.clone(),
                        dim: target_dim,
                        format: "bits",
                        vectors,
                    })?;
                }
            }
            let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
            let lt = engine.load_timing();
            eprintln!(
                "[lite-embed] encode model={} texts={} dim={} tok_ms={:.2} ort_ms={:.2} infer_ms={:.2}",
                engine.bundle().manifest.model_id,
                refs.len(),
                target_dim,
                lt.tokenizer_ms,
                lt.ort_session_ms,
                inf_ms
            );
            Ok(())
        }

        Commands::Index {
            model,
            input,
            output,
            dim,
            mode,
            prompt,
            batch_size,
        } => {
            let prompt_opt = normalize_prompt(prompt);
            let entries = match input {
                Some(path) => load_entries_from_jsonl(&path)?,
                None => load_entries_from_stdin()?,
            };
            let engine = build_engine(&model, prompt_opt.clone(), batch_size)?;
            let t_idx = Instant::now();
            let index = build_flat_index(
                &engine,
                entries,
                dim,
                mode.into(),
                prompt_opt.as_deref(),
                batch_size,
            )?;
            index.save(&output).map_err(|err| err.to_string())?;
            let index_bytes = fs::metadata(&output).map(|m| m.len()).unwrap_or(0);
            let elapsed_ms = t_idx.elapsed().as_secs_f64() * 1000.0;

            let count = index.len();
            write_json_line(&IndexSummary {
                index_path: output.display().to_string(),
                model_id: index.model_id,
                dim: index.dim,
                mode: index.mode,
                count,
                index_bytes,
            })?;
            eprintln!(
                "[lite-embed] indexed {} entries in {:.2} ms ({} bytes)",
                count, elapsed_ms, index_bytes
            );
            Ok(())
        }

        Commands::Query {
            model,
            index,
            top_k,
            rerank_top_k,
            prompt,
            query,
        } => {
            let prompt_opt = normalize_prompt(prompt);
            let flat = FlatIndex::load(&index).map_err(|err| err.to_string())?;
            let engine = build_engine(&model, prompt_opt.clone(), 1)?;

            let queries = match query {
                Some(q) => vec![q],
                None => read_input_texts(Vec::new(), false)?,
            };

            for q_text in queries {
                let vecs = engine
                    .encode_f32_with_options(&[q_text.as_str()], flat.dim, prompt_opt.as_deref(), 1)
                    .map_err(|err| err.to_string())?;
                if let Some(q_vec) = vecs.first() {
                    let hits = flat
                        .search_topk(q_vec, top_k, rerank_top_k)
                        .map_err(|err| err.to_string())?;
                    let margin = compute_margin(&hits);
                    write_json_line(&QueryResponse {
                        query: q_text,
                        top1_top2_margin: margin,
                        hits,
                    })?;
                }
            }
            Ok(())
        }

        Commands::Route {
            model,
            intents,
            index,
            match_query,
            dim,
            mode,
            top_k,
            rerank_top_k,
            min_margin,
            min_score,
            query,
        } => {
            let engine = build_engine(&model, Some("query".to_owned()), 16)?;

            if let Some(target_query) = match_query {
                // Unix pipe filter mode: embed stdin lines and return Top-K matching lines
                let entries = load_entries_from_stdin()?;
                let flat =
                    build_flat_index(&engine, entries, dim, mode.into(), Some("document"), 16)?;
                let q_vecs = engine
                    .encode_f32_with_options(&[target_query.as_str()], dim, Some("query"), 1)
                    .map_err(|err| err.to_string())?;
                let hits = if let Some(q_vec) = q_vecs.first() {
                    flat.search_topk(q_vec, top_k, rerank_top_k)
                        .map_err(|err| err.to_string())?
                } else {
                    Vec::new()
                };
                let margin = compute_margin(&hits);
                write_json_line(&QueryResponse {
                    query: target_query,
                    top1_top2_margin: margin,
                    hits,
                })?;
                return Ok(());
            }

            let flat = if let Some(idx_path) = index {
                FlatIndex::load(&idx_path).map_err(|err| err.to_string())?
            } else if let Some(intents_path) = intents {
                let entries = load_entries_from_jsonl(&intents_path)?;
                build_flat_index(&engine, entries, dim, mode.into(), Some("document"), 16)?
            } else {
                return Err(
                    "route requires one of --intents <jsonl>, --index <file>, or --match <query>"
                        .to_owned(),
                );
            };

            let queries = match query {
                Some(q) => vec![q],
                None => read_input_texts(Vec::new(), false)?,
            };

            for q_text in queries {
                if q_text.trim().is_empty() {
                    continue;
                }
                let q_vecs = engine
                    .encode_f32_with_options(&[q_text.as_str()], flat.dim, Some("query"), 1)
                    .map_err(|err| err.to_string())?;
                if let Some(q_vec) = q_vecs.first() {
                    let hits = flat
                        .search_topk(q_vec, top_k, rerank_top_k)
                        .map_err(|err| err.to_string())?;
                    let margin = compute_margin(&hits);
                    let (matched_id, top_score) = hits
                        .first()
                        .map_or((None, 0.0), |h| (Some(h.id.clone()), h.score));
                    let confident =
                        matched_id.is_some() && top_score >= min_score && margin >= min_margin;
                    write_json_line(&RouteDecision {
                        query: q_text,
                        matched_id,
                        score: top_score,
                        margin,
                        confident,
                        hits,
                    })?;
                }
            }
            Ok(())
        }

        Commands::Serve {
            model,
            host,
            port,
            dim,
            prompt,
            batch_size,
            max_batch_size,
            max_body_bytes,
            api_key,
            cors,
        } => {
            let prompt_opt = normalize_prompt(prompt);
            let engine = build_engine(&model, prompt_opt.clone(), batch_size.max(1))?;
            let default_dim = dim.unwrap_or_else(|| engine.embedding_dim());
            let resolved_api_key = api_key
                .or_else(|| std::env::var("LITE_EMBED_API_KEY").ok())
                .filter(|s| !s.trim().is_empty());

            let cfg = ServerConfig {
                bind_addr: format!("{host}:{port}"),
                default_dim,
                default_prompt: prompt_opt,
                batch_size: batch_size.max(1),
                max_batch_size: max_batch_size.max(1),
                max_body_bytes: max_body_bytes.max(1024),
                api_key: resolved_api_key,
                enable_cors: cors,
            };
            let backend = OnnxServerBackend::new(engine, model.threads.max(1));
            serve_until(&backend, &cfg, None, |ready| {
                let _ = write_json_line(ready);
            })
            .map_err(|err| err.to_string())?;
            Ok(())
        }

        Commands::Bench {
            model,
            dim,
            warmup,
            runs,
        } => {
            let t_total = Instant::now();
            let engine = build_engine(&model, Some("query".to_owned()), 1)?;
            let lt = engine.load_timing();

            let samples = [
                "apagar as luzes do escritório",
                "verificar consumo anormal de energia na cozinha",
                "find the twenty largest subdirectories inside /var",
                "filtrar logs recentes do systemd com erro de permissão",
                "por que re-normalizar em L2 após truncamento Matryoshka?",
            ];

            let t_first = Instant::now();
            let _ = engine
                .encode_f32_with_options(&[samples[0]], dim, Some("query"), 1)
                .map_err(|err| err.to_string())?;
            let first_infer_ms = t_first.elapsed().as_secs_f64() * 1000.0;
            let cold_start_ms = t_total.elapsed().as_secs_f64() * 1000.0;

            for i in 0..warmup {
                let text = samples[i % samples.len()];
                let _ = engine
                    .encode_f32_with_options(&[text], dim, Some("query"), 1)
                    .map_err(|err| err.to_string())?;
            }

            let mut lat_ms = Vec::with_capacity(runs);
            for i in 0..runs {
                let text = samples[i % samples.len()];
                let t0 = Instant::now();
                let _ = engine
                    .encode_f32_with_options(&[text], dim, Some("query"), 1)
                    .map_err(|err| err.to_string())?;
                lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }

            lat_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            let mean_ms = if lat_ms.is_empty() {
                0.0
            } else {
                lat_ms.iter().sum::<f64>() / (lat_ms.len() as f64)
            };

            let report = BenchReport {
                model_id: engine.bundle().manifest.model_id.clone(),
                quantization: engine.bundle().manifest.quantization.clone(),
                dim,
                threads: model.threads.max(1),
                tokenizer_load_ms: round2(lt.tokenizer_ms),
                ort_session_load_ms: round2(lt.ort_session_ms),
                first_infer_ms: round2(first_infer_ms),
                cold_start_ms: round2(cold_start_ms),
                warm_p50_ms: round2(percentile_sorted(&lat_ms, 50.0)),
                warm_p95_ms: round2(percentile_sorted(&lat_ms, 95.0)),
                warm_mean_ms: round2(mean_ms),
                peak_rss_vmhwm_mb: round2(read_vmhwm_mb()),
                cgroup_memory_peak_mb: read_cgroup_peak_mb().map(round2),
            };
            write_json_line(&report)?;
            Ok(())
        }
    }
}
