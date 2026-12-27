//! Model registry, Hugging Face Hub puller, local XDG cache, SHA-256 verification,
//! and managed ONNX Runtime (`libonnxruntime`) bootstrapper.
//!
//! Pure Rust (`ureq` + `rustls` + `sha2`), zero async/Tokio bloat, zero `.unwrap()`/`panic!`.

use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::manifest::{ModelManifest, DEFAULT_MANIFEST_FILENAME};
use crate::CoreError;

/// Default Hugging Face Hub base URL.
pub const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";

/// Default GitHub Releases base URL for official Microsoft ONNX Runtime binaries.
pub const DEFAULT_ORT_BASE_URL: &str = "https://github.com/microsoft/onnxruntime/releases/download";

/// Official built-in model alias definition.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct ModelAlias {
    pub alias: &'static str,
    pub repo_id: &'static str,
    pub subdir: &'static str,
    pub tier: u8,
    pub default_dim: usize,
    pub approx_disk_mb: f32,
    pub description: &'static str,
}

/// Official `lite-embedding-agent` model aliases hosted on Hugging Face Hub.
pub const BUILTIN_ALIASES: &[ModelAlias] = &[
    ModelAlias {
        alias: "edge-int4",
        repo_id: "arthurhdr/lite-embed-edge-v2",
        subdir: "int4",
        tier: 2,
        default_dim: 384,
        approx_disk_mb: 18.6,
        description:
            "Recommended Tier 2 Edge v2 (Apache-2.0, 18.6 MiB, QAT INT4, 384d/256d/128d/64d MRL)",
    },
    ModelAlias {
        alias: "edge-v2-int4",
        repo_id: "arthurhdr/lite-embed-edge-v2",
        subdir: "int4",
        tier: 2,
        default_dim: 384,
        approx_disk_mb: 18.6,
        description: "Tier 2 Edge v2 INT4 explicit pin (Apache-2.0, 18.6 MiB, 384d MRL)",
    },
    ModelAlias {
        alias: "edge-int8",
        repo_id: "arthurhdr/lite-embed-edge-v2",
        subdir: "int8",
        tier: 2,
        default_dim: 384,
        approx_disk_mb: 28.6,
        description: "Tier 2 Edge v2 Speed (Apache-2.0, 28.6 MiB, sub-10ms p50, 384d MRL)",
    },
    ModelAlias {
        alias: "edge-v2-int8",
        repo_id: "arthurhdr/lite-embed-edge-v2",
        subdir: "int8",
        tier: 2,
        default_dim: 384,
        approx_disk_mb: 28.6,
        description: "Tier 2 Edge v2 INT8 explicit pin (Apache-2.0, 28.6 MiB, 384d MRL)",
    },
    ModelAlias {
        alias: "edge-fp32",
        repo_id: "arthurhdr/lite-embed-edge-v2",
        subdir: "fp32",
        tier: 2,
        default_dim: 384,
        approx_disk_mb: 108.0,
        description: "Tier 2 Edge v2 FP32 reference (Apache-2.0, 108.0 MiB, 384d)",
    },
    ModelAlias {
        alias: "edge-v1-int4",
        repo_id: "arthurhdr/lite-embed-edge-v1",
        subdir: "int4",
        tier: 2,
        default_dim: 128,
        approx_disk_mb: 17.2,
        description: "Legacy Tier 2 Edge v1 INT4 (17.2 MiB, 34.7 MiB RAM, 128d/64d)",
    },
    ModelAlias {
        alias: "edge-v1-int8",
        repo_id: "arthurhdr/lite-embed-edge-v1",
        subdir: "int8",
        tier: 2,
        default_dim: 128,
        approx_disk_mb: 26.2,
        description: "Legacy Tier 2 Edge v1 INT8 (26.2 MiB, 8.1 ms p50, 128d)",
    },
    ModelAlias {
        alias: "core-int4",
        repo_id: "arthurhdr/lite-embed-core-v1",
        subdir: "int4",
        tier: 1,
        default_dim: 256,
        approx_disk_mb: 240.4,
        description: "Tier 1 Core INT4 (240.4 MiB, 256d/768d, 98.0% MTEB retention)",
    },
    ModelAlias {
        alias: "core-int8",
        repo_id: "arthurhdr/lite-embed-core-v1",
        subdir: "int8",
        tier: 1,
        default_dim: 256,
        approx_disk_mb: 335.2,
        description: "Tier 1 Core INT8 (335.2 MiB, 59.6 ms p50, 256d/768d)",
    },
];

/// Parsed model pull target (either a built-in alias or `<owner>/<repo>[:<subdir>]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    pub cache_key: String,
    pub repo_id: String,
    pub subdir: Option<String>,
    pub alias: Option<String>,
}

/// Options controlling `pull_model`.
#[derive(Debug, Clone)]
pub struct PullOptions {
    pub revision: String,
    pub force: bool,
    pub hf_base_url: String,
    pub hf_token: Option<String>,
    pub cache_root: Option<PathBuf>,
}

impl Default for PullOptions {
    fn default() -> Self {
        Self {
            revision: "main".to_owned(),
            force: false,
            hf_base_url: DEFAULT_HF_BASE_URL.to_owned(),
            hf_token: env::var("HF_TOKEN").ok().filter(|s| !s.trim().is_empty()),
            cache_root: None,
        }
    }
}

/// Result returned by [`pull_model`] for machine-readable JSON reporting.
#[derive(Debug, Clone, Serialize)]
pub struct PullReport {
    pub target: String,
    pub cache_key: String,
    pub repo_id: String,
    pub subdir: Option<String>,
    pub revision: String,
    pub model_dir: String,
    pub files: Vec<String>,
    pub total_bytes: u64,
    pub sha256_verified: bool,
    pub model_sha256: String,
    pub from_cache: bool,
}

/// Result returned by [`pull_ort_runtime`].
#[derive(Debug, Clone, Serialize)]
pub struct OrtPullReport {
    pub version: String,
    pub platform: String,
    pub dylib_path: String,
    pub sha256_verified: bool,
    pub from_cache: bool,
}

/// Status entry returned by [`list_models`].
#[derive(Debug, Clone, Serialize)]
pub struct ModelStatusEntry {
    pub name: String,
    pub builtin: bool,
    pub repo_id: Option<String>,
    pub subdir: Option<String>,
    pub cached: bool,
    pub model_dir: String,
    pub disk_bytes: u64,
    pub tier: Option<u8>,
    pub embedding_dim: Option<usize>,
    pub quantization: Option<String>,
    pub description: Option<String>,
}

/// Resolve the local cache root (`LITE_EMBED_CACHE_DIR` -> `XDG_CACHE_HOME/lite-embed` -> `~/.cache/lite-embed`).
pub fn resolve_cache_root(override_root: Option<&Path>) -> PathBuf {
    if let Some(root) = override_root {
        return root.to_path_buf();
    }
    if let Ok(custom) = env::var("LITE_EMBED_CACHE_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("lite-embed");
        }
    }
    if let Ok(home) = env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join(".cache").join("lite-embed");
        }
    }
    if let Ok(local_app) = env::var("LOCALAPPDATA") {
        let trimmed = local_app.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("lite-embed");
        }
    }
    PathBuf::from(".lite-embed-cache")
}

/// Managed directory for cached ONNX Runtime shared libraries (`<cache_root>/lib`).
pub fn managed_ort_lib_dir(override_root: Option<&Path>) -> PathBuf {
    resolve_cache_root(override_root).join("lib")
}

/// Managed directory for cached model bundles (`<cache_root>/models`).
pub fn managed_models_dir(override_root: Option<&Path>) -> PathBuf {
    resolve_cache_root(override_root).join("models")
}

/// Look up a built-in alias definition by name (case-insensitive).
pub fn find_builtin_alias(name: &str) -> Option<&'static ModelAlias> {
    let lower = name.trim().to_ascii_lowercase();
    BUILTIN_ALIASES.iter().find(|a| a.alias == lower)
}

/// Parse an alias or `<owner>/<repo>[:<subdir>]` string into a normalized [`ModelSpec`].
pub fn parse_model_spec(target: &str) -> Result<ModelSpec, CoreError> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err(CoreError::InvalidManifest(
            "model target must not be empty".to_owned(),
        ));
    }
    if let Some(a) = find_builtin_alias(trimmed) {
        return Ok(ModelSpec {
            cache_key: a.alias.to_owned(),
            repo_id: a.repo_id.to_owned(),
            subdir: Some(a.subdir.to_owned()),
            alias: Some(a.alias.to_owned()),
        });
    }

    let (repo_part, subdir_part) = match trimmed.split_once(':') {
        Some((r, s)) => (r.trim(), Some(s.trim().trim_matches('/').to_owned())),
        None => (trimmed, None),
    };

    let parts: Vec<&str> = repo_part.split('/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        return Err(CoreError::InvalidManifest(format!(
            "invalid model target '{target}': expected a built-in alias (edge-int4, edge-int8, \
             core-int4, core-int8) or '<owner>/<repo>[:<subdir>]'"
        )));
    }

    let subdir = subdir_part.filter(|s| !s.is_empty());
    let mut safe_key = format!("{}--{}", parts[0], parts[1]);
    if let Some(ref sd) = subdir {
        safe_key.push_str("--");
        safe_key.push_str(&sd.replace('/', "--"));
    }
    Ok(ModelSpec {
        cache_key: safe_key,
        repo_id: repo_part.to_owned(),
        subdir,
        alias: None,
    })
}

/// Resolve a `--model` argument (either an existing filesystem directory or a cached alias/repo).
pub fn resolve_model_dir(model_ref: &str, cache_root: Option<&Path>) -> Result<PathBuf, CoreError> {
    let as_path = Path::new(model_ref);
    if as_path.is_dir() && as_path.join(DEFAULT_MANIFEST_FILENAME).is_file() {
        return Ok(as_path.to_path_buf());
    }

    let models_dir = managed_models_dir(cache_root);
    // Check direct cache key match first
    let direct = models_dir.join(model_ref.trim());
    if direct.is_dir() && direct.join(DEFAULT_MANIFEST_FILENAME).is_file() {
        return Ok(direct);
    }

    if let Ok(spec) = parse_model_spec(model_ref) {
        let candidate = models_dir.join(&spec.cache_key);
        if candidate.is_dir() && candidate.join(DEFAULT_MANIFEST_FILENAME).is_file() {
            return Ok(candidate);
        }
    }

    Err(CoreError::ModelNotCached {
        name: model_ref.to_owned(),
    })
}

/// Compute lowercase hex SHA-256 digest of a file using streaming 64 KiB chunks.
pub fn compute_file_sha256(path: &Path) -> Result<String, CoreError> {
    let mut file = File::open(path).map_err(|source| CoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 65_536];
    loop {
        let n = file.read(&mut buf).map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(bytes_to_hex(&digest))
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn build_http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(120))
        .user_agent(concat!("lite-embed/", env!("CARGO_PKG_VERSION")))
        .build()
}

/// Download `url` atomically to `dest` via a `.part` temp file. Returns `Ok(Some(bytes))` on 200,
/// `Ok(None)` if `allow_not_found` is true and server returns 404.
fn download_file_atomic(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    bearer_token: Option<&str>,
    allow_not_found: bool,
) -> Result<Option<u64>, CoreError> {
    let mut req = agent.get(url);
    if let Some(tok) = bearer_token {
        req = req.set("Authorization", &format!("Bearer {tok}"));
    }

    let resp = match req.call() {
        Ok(r) => r,
        Err(ureq::Error::Status(404, _)) if allow_not_found => return Ok(None),
        Err(err) => {
            return Err(CoreError::Http {
                url: url.to_owned(),
                reason: err.to_string(),
            });
        }
    };

    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|source| CoreError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let tmp_path = dest.with_extension("part");
    let mut out = File::create(&tmp_path).map_err(|source| CoreError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    let mut reader = resp.into_reader();
    let written = io::copy(&mut reader, &mut out).map_err(|source| CoreError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    out.flush().map_err(|source| CoreError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    drop(out);

    fs::rename(&tmp_path, dest).map_err(|source| CoreError::Io {
        path: dest.to_path_buf(),
        source,
    })?;

    Ok(Some(written))
}

fn dir_total_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0_u64;
    for entry in entries.flatten() {
        if let Ok(meta) = entry.metadata() {
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn hf_file_url(
    base_url: &str,
    repo_id: &str,
    revision: &str,
    subdir: Option<&str>,
    fname: &str,
) -> String {
    let base = base_url.trim_end_matches('/');
    match subdir {
        Some(sd) if !sd.is_empty() => format!("{base}/{repo_id}/resolve/{revision}/{sd}/{fname}"),
        _ => format!("{base}/{repo_id}/resolve/{revision}/{fname}"),
    }
}

/// Download a model bundle from Hugging Face Hub into local cache and verify `model_manifest.json` SHA-256.
pub fn pull_model(target: &str, options: &PullOptions) -> Result<PullReport, CoreError> {
    let spec = parse_model_spec(target)?;
    let model_dir = managed_models_dir(options.cache_root.as_deref()).join(&spec.cache_key);
    let manifest_path = model_dir.join(DEFAULT_MANIFEST_FILENAME);

    // Fast offline cache hit if manifest + model_file + tokenizer already exist and SHA-256 passes
    if !options.force && manifest_path.is_file() {
        if let Ok(txt) = fs::read_to_string(&manifest_path) {
            if let Ok(manifest) = serde_json::from_str::<ModelManifest>(&txt) {
                let model_path = model_dir.join(&manifest.model_file);
                let tok_path = model_dir.join("tokenizer.json");
                if model_path.is_file() && tok_path.is_file() {
                    let actual = compute_file_sha256(&model_path)?;
                    if actual.eq_ignore_ascii_case(manifest.sha256.trim()) {
                        let files = list_regular_filenames(&model_dir);
                        return Ok(PullReport {
                            target: target.to_owned(),
                            cache_key: spec.cache_key,
                            repo_id: spec.repo_id,
                            subdir: spec.subdir,
                            revision: options.revision.clone(),
                            model_dir: model_dir.display().to_string(),
                            files,
                            total_bytes: dir_total_bytes(&model_dir),
                            sha256_verified: true,
                            model_sha256: actual,
                            from_cache: true,
                        });
                    }
                }
            }
        }
    }

    fs::create_dir_all(&model_dir).map_err(|source| CoreError::Io {
        path: model_dir.clone(),
        source,
    })?;

    let agent = build_http_agent();
    let tok = options.hf_token.as_deref();
    let sd = spec.subdir.as_deref();

    // 1. Download and parse model_manifest.json first
    let manifest_url = hf_file_url(
        &options.hf_base_url,
        &spec.repo_id,
        &options.revision,
        sd,
        DEFAULT_MANIFEST_FILENAME,
    );
    eprintln!("[lite-embed] pulling {DEFAULT_MANIFEST_FILENAME} from {manifest_url}...");
    download_file_atomic(&agent, &manifest_url, &manifest_path, tok, false)?;

    let manifest_text = fs::read_to_string(&manifest_path).map_err(|source| CoreError::Io {
        path: manifest_path.clone(),
        source,
    })?;
    let manifest: ModelManifest =
        serde_json::from_str(&manifest_text).map_err(|source| CoreError::ManifestParse {
            path: manifest_path.clone(),
            source,
        })?;

    let mut downloaded_files = vec![DEFAULT_MANIFEST_FILENAME.to_owned()];

    // 2. Download required files: model_file + tokenizer.json
    let required_files = [manifest.model_file.as_str(), "tokenizer.json"];
    for fname in required_files {
        let url = hf_file_url(
            &options.hf_base_url,
            &spec.repo_id,
            &options.revision,
            sd,
            fname,
        );
        eprintln!("[lite-embed] pulling {fname}...");
        download_file_atomic(&agent, &url, &model_dir.join(fname), tok, false)?;
        downloaded_files.push(fname.to_owned());
    }

    // 3. Download optional companion files (external ONNX data blob, prompts, tokenizer_config)
    let data_file = format!("{}.data", manifest.model_file);
    let optional_files = [
        data_file.as_str(),
        "config_sentence_transformers.json",
        "tokenizer_config.json",
    ];
    for fname in optional_files {
        let url = hf_file_url(
            &options.hf_base_url,
            &spec.repo_id,
            &options.revision,
            sd,
            fname,
        );
        if download_file_atomic(&agent, &url, &model_dir.join(fname), tok, true)?.is_some() {
            eprintln!("[lite-embed] pulled optional {fname}");
            downloaded_files.push(fname.to_owned());
        }
    }

    // 4. Mandatory SHA-256 verification of the ONNX graph/model file
    let model_path = model_dir.join(&manifest.model_file);
    let actual_sha = compute_file_sha256(&model_path)?;
    let expected_sha = manifest.sha256.trim();
    if !expected_sha.is_empty() && !actual_sha.eq_ignore_ascii_case(expected_sha) {
        let _ = fs::remove_file(&model_path);
        return Err(CoreError::ChecksumMismatch {
            file: manifest.model_file,
            expected: expected_sha.to_owned(),
            actual: actual_sha,
        });
    }

    Ok(PullReport {
        target: target.to_owned(),
        cache_key: spec.cache_key,
        repo_id: spec.repo_id,
        subdir: spec.subdir,
        revision: options.revision.clone(),
        model_dir: model_dir.display().to_string(),
        files: downloaded_files,
        total_bytes: dir_total_bytes(&model_dir),
        sha256_verified: !expected_sha.is_empty(),
        model_sha256: actual_sha,
        from_cache: false,
    })
}

fn list_regular_filenames(dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|e| e.metadata().map(|m| m.is_file()).unwrap_or(false))
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}

/// List all built-in aliases + any extra locally cached models.
pub fn list_models(cache_root: Option<&Path>) -> Vec<ModelStatusEntry> {
    let models_dir = managed_models_dir(cache_root);
    let mut entries = Vec::new();
    let mut seen_keys = std::collections::HashSet::new();

    for alias in BUILTIN_ALIASES {
        seen_keys.insert(alias.alias.to_owned());
        let dir = models_dir.join(alias.alias);
        let manifest_path = dir.join(DEFAULT_MANIFEST_FILENAME);
        let parsed = fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|s| serde_json::from_str::<ModelManifest>(&s).ok());
        let cached = parsed.is_some();
        entries.push(ModelStatusEntry {
            name: alias.alias.to_owned(),
            builtin: true,
            repo_id: Some(alias.repo_id.to_owned()),
            subdir: Some(alias.subdir.to_owned()),
            cached,
            model_dir: dir.display().to_string(),
            disk_bytes: if cached { dir_total_bytes(&dir) } else { 0 },
            tier: parsed.as_ref().map(|m| m.tier).or(Some(alias.tier)),
            embedding_dim: parsed
                .as_ref()
                .map(|m| m.embedding_dim)
                .or(Some(alias.default_dim)),
            quantization: parsed.as_ref().map(|m| m.quantization.clone()),
            description: Some(alias.description.to_owned()),
        });
    }

    if let Ok(rd) = fs::read_dir(&models_dir) {
        let mut extras: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        extras.sort();
        for dir in extras {
            let Some(name) = dir.file_name().and_then(|s| s.to_str()).map(str::to_owned) else {
                continue;
            };
            if seen_keys.contains(&name) {
                continue;
            }
            let manifest_path = dir.join(DEFAULT_MANIFEST_FILENAME);
            let parsed = fs::read_to_string(&manifest_path)
                .ok()
                .and_then(|s| serde_json::from_str::<ModelManifest>(&s).ok());
            if let Some(m) = parsed {
                entries.push(ModelStatusEntry {
                    name,
                    builtin: false,
                    repo_id: None,
                    subdir: None,
                    cached: true,
                    model_dir: dir.display().to_string(),
                    disk_bytes: dir_total_bytes(&dir),
                    tier: Some(m.tier),
                    embedding_dim: Some(m.embedding_dim),
                    quantization: Some(m.quantization),
                    description: Some(m.model_id),
                });
            }
        }
    }

    entries
}

/// Platform-specific official Microsoft ONNX Runtime release asset descriptor.
#[derive(Debug, Clone, Copy)]
pub struct OrtReleaseAsset {
    pub version: &'static str,
    pub platform: &'static str,
    pub archive_name: &'static str,
    pub sha256: Option<&'static str>,
    pub dylib_name: &'static str,
    pub is_zip: bool,
}

/// Return the official Microsoft ONNX Runtime release descriptor for the compiled host target.
pub fn current_ort_release_asset() -> Result<OrtReleaseAsset, CoreError> {
    match (env::consts::OS, env::consts::ARCH) {
        ("linux", "x86_64") => Ok(OrtReleaseAsset {
            version: "1.32.0",
            platform: "linux-x64",
            archive_name: "onnxruntime-linux-x64-1.32.0.tgz",
            sha256: Some("bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503"),
            dylib_name: "libonnxruntime.so",
            is_zip: false,
        }),
        ("linux", "aarch64") => Ok(OrtReleaseAsset {
            version: "1.32.0",
            platform: "linux-aarch64",
            archive_name: "onnxruntime-linux-aarch64-1.32.0.tgz",
            sha256: Some("81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939"),
            dylib_name: "libonnxruntime.so",
            is_zip: false,
        }),
        ("macos", "aarch64") => Ok(OrtReleaseAsset {
            version: "1.32.0",
            platform: "osx-arm64",
            archive_name: "onnxruntime-osx-arm64-1.32.0.tgz",
            sha256: Some("8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043"),
            dylib_name: "libonnxruntime.dylib",
            is_zip: false,
        }),
        ("macos", "x86_64") => Ok(OrtReleaseAsset {
            version: "1.22.0",
            platform: "osx-x86_64",
            archive_name: "onnxruntime-osx-x86_64-1.22.0.tgz",
            sha256: None,
            dylib_name: "libonnxruntime.dylib",
            is_zip: false,
        }),
        ("windows", "x86_64") => Ok(OrtReleaseAsset {
            version: "1.32.0",
            platform: "win-x64",
            archive_name: "onnxruntime-win-x64-1.32.0.zip",
            sha256: Some("aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127"),
            dylib_name: "onnxruntime.dll",
            is_zip: true,
        }),
        (os, arch) => Err(CoreError::OrtLibraryNotFound(format!(
            "automatic ORT download not supported for target {os}/{arch}; set ORT_DYLIB_PATH manually"
        ))),
    }
}

/// Download and extract the official Microsoft ONNX Runtime shared library into `<cache_root>/lib/`.
pub fn pull_ort_runtime(
    cache_root: Option<&Path>,
    force: bool,
    ort_base_url: Option<&str>,
) -> Result<OrtPullReport, CoreError> {
    let asset = current_ort_release_asset()?;
    let lib_dir = managed_ort_lib_dir(cache_root);
    let dest_dylib = lib_dir.join(asset.dylib_name);

    if !force && dest_dylib.is_file() {
        return Ok(OrtPullReport {
            version: asset.version.to_owned(),
            platform: asset.platform.to_owned(),
            dylib_path: dest_dylib.display().to_string(),
            sha256_verified: true,
            from_cache: true,
        });
    }

    fs::create_dir_all(&lib_dir).map_err(|source| CoreError::Io {
        path: lib_dir.clone(),
        source,
    })?;

    let base = ort_base_url
        .unwrap_or(DEFAULT_ORT_BASE_URL)
        .trim_end_matches('/');
    let url = format!("{base}/v{}/{}", asset.version, asset.archive_name);
    let archive_path = lib_dir.join(asset.archive_name);

    eprintln!(
        "[lite-embed] pulling ONNX Runtime v{} ({}) from {url}...",
        asset.version, asset.platform
    );
    let agent = build_http_agent();
    download_file_atomic(&agent, &url, &archive_path, None, false)?;

    let mut verified = false;
    if let Some(expected) = asset.sha256 {
        let actual = compute_file_sha256(&archive_path)?;
        if !actual.eq_ignore_ascii_case(expected) {
            let _ = fs::remove_file(&archive_path);
            return Err(CoreError::ChecksumMismatch {
                file: asset.archive_name.to_owned(),
                expected: expected.to_owned(),
                actual,
            });
        }
        verified = true;
    }

    if asset.is_zip {
        extract_ort_from_zip(&archive_path, &lib_dir, asset.dylib_name)?;
    } else {
        extract_ort_from_tgz(&archive_path, &lib_dir, asset.dylib_name)?;
    }
    let _ = fs::remove_file(&archive_path);

    if !dest_dylib.is_file() {
        return Err(CoreError::Archive(format!(
            "extracted ONNX Runtime archive did not contain {}",
            asset.dylib_name
        )));
    }

    Ok(OrtPullReport {
        version: asset.version.to_owned(),
        platform: asset.platform.to_owned(),
        dylib_path: dest_dylib.display().to_string(),
        sha256_verified: verified,
        from_cache: false,
    })
}

fn extract_ort_from_tgz(
    archive_path: &Path,
    lib_dir: &Path,
    target_dylib_name: &str,
) -> Result<(), CoreError> {
    let file = File::open(archive_path).map_err(|source| CoreError::Io {
        path: archive_path.to_path_buf(),
        source,
    })?;
    let gz = flate2::read::GzDecoder::new(file);
    let mut tar = tar::Archive::new(gz);
    let entries = tar
        .entries()
        .map_err(|e| CoreError::Archive(format!("failed to read tar entries: {e}")))?;

    let mut extracted_primary: Option<PathBuf> = None;
    for item in entries {
        let mut entry = item.map_err(|e| CoreError::Archive(format!("corrupt tar entry: {e}")))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let fname = {
            let path = entry
                .path()
                .map_err(|e| CoreError::Archive(format!("invalid tar path: {e}")))?;
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            name.to_owned()
        };
        let is_ort_lib = fname == target_dylib_name
            || fname.starts_with(&format!("{target_dylib_name}."))
            || (fname.starts_with("libonnxruntime.") && fname.ends_with(".dylib"));
        if !is_ort_lib {
            continue;
        }
        let out_path = lib_dir.join(&fname);
        let mut out_file = File::create(&out_path).map_err(|source| CoreError::Io {
            path: out_path.clone(),
            source,
        })?;
        io::copy(&mut entry, &mut out_file).map_err(|source| CoreError::Io {
            path: out_path.clone(),
            source,
        })?;
        if extracted_primary.is_none() || fname == target_dylib_name {
            extracted_primary = Some(out_path);
        }
    }

    let target_path = lib_dir.join(target_dylib_name);
    if !target_path.is_file() {
        if let Some(src) = extracted_primary {
            fs::copy(&src, &target_path).map_err(|source| CoreError::Io {
                path: target_path,
                source,
            })?;
        }
    }
    Ok(())
}

fn extract_ort_from_zip(
    archive_path: &Path,
    lib_dir: &Path,
    target_dylib_name: &str,
) -> Result<(), CoreError> {
    let file = File::open(archive_path).map_err(|source| CoreError::Io {
        path: archive_path.to_path_buf(),
        source,
    })?;
    let mut zip = zip::ZipArchive::new(file)
        .map_err(|e| CoreError::Archive(format!("failed to open zip archive: {e}")))?;

    for idx in 0..zip.len() {
        let mut entry = zip
            .by_index(idx)
            .map_err(|e| CoreError::Archive(format!("corrupt zip entry: {e}")))?;
        if entry.is_dir() {
            continue;
        }
        let Some(fname) = Path::new(entry.name()).file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.eq_ignore_ascii_case(target_dylib_name)
            || fname.eq_ignore_ascii_case("onnxruntime_providers_shared.dll")
        {
            let out_path = lib_dir.join(fname);
            let mut out_file = File::create(&out_path).map_err(|source| CoreError::Io {
                path: out_path.clone(),
                source,
            })?;
            io::copy(&mut entry, &mut out_file).map_err(|source| CoreError::Io {
                path: out_path,
                source,
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::thread;

    fn test_err(msg: impl Into<String>) -> CoreError {
        CoreError::InvalidManifest(msg.into())
    }

    fn spawn_mock_http_server(
        routes: HashMap<String, Vec<u8>>,
        expected_requests: usize,
    ) -> Result<(String, thread::JoinHandle<()>), CoreError> {
        let listener =
            TcpListener::bind("127.0.0.1:0").map_err(|e| test_err(format!("bind: {e}")))?;
        let addr = listener
            .local_addr()
            .map_err(|e| test_err(format!("local_addr: {e}")))?;
        let routes = Arc::new(routes);
        let handle = thread::spawn(move || {
            for _ in 0..expected_requests {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut reader = BufReader::new(&stream);
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).is_err() {
                    continue;
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("/");
                let mut hdr = String::new();
                while reader.read_line(&mut hdr).unwrap_or(0) > 2 {
                    hdr.clear();
                }
                if let Some(body) = routes.get(path) {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(body);
                } else {
                    let resp =
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
        });
        Ok((format!("http://{addr}"), handle))
    }

    #[test]
    fn parses_builtin_and_custom_specs() -> Result<(), CoreError> {
        let edge = parse_model_spec("edge-int4")?;
        assert_eq!(edge.repo_id, "arthurhdr/lite-embed-edge-v2");
        assert_eq!(edge.subdir.as_deref(), Some("int4"));
        assert_eq!(edge.cache_key, "edge-int4");

        let edge_v1 = parse_model_spec("edge-v1-int4")?;
        assert_eq!(edge_v1.repo_id, "arthurhdr/lite-embed-edge-v1");
        assert_eq!(edge_v1.subdir.as_deref(), Some("int4"));
        assert_eq!(edge_v1.cache_key, "edge-v1-int4");

        let custom = parse_model_spec("org/my-model:onnx/int4")?;
        assert_eq!(custom.repo_id, "org/my-model");
        assert_eq!(custom.subdir.as_deref(), Some("onnx/int4"));
        assert_eq!(custom.cache_key, "org--my-model--onnx--int4");

        assert!(parse_model_spec("invalid_single_token").is_err());
        Ok(())
    }

    #[test]
    fn pull_model_verifies_sha256_and_serves_from_cache() -> Result<(), CoreError> {
        let tmp = env::temp_dir().join(format!("lite_embed_hub_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let fake_onnx = b"FAKE_ONNX_MODEL_PAYLOAD_V1".to_vec();
        let expected_sha = {
            let mut h = Sha256::new();
            h.update(&fake_onnx);
            bytes_to_hex(&h.finalize())
        };
        let manifest_json = serde_json::json!({
            "model_id": "test-edge",
            "tier": 2,
            "base_model": "test",
            "license": "Apache-2.0",
            "format": "onnx",
            "model_file": "model.onnx",
            "quantization": "int4",
            "max_seq_length": 128,
            "embedding_dim": 128,
            "normalization": "l2",
            "sha256": expected_sha
        })
        .to_string()
        .into_bytes();

        let mut routes = HashMap::new();
        routes.insert(
            "/arthurhdr/lite-embed-edge-v2/resolve/main/int4/model_manifest.json".to_owned(),
            manifest_json,
        );
        routes.insert(
            "/arthurhdr/lite-embed-edge-v2/resolve/main/int4/model.onnx".to_owned(),
            fake_onnx,
        );
        routes.insert(
            "/arthurhdr/lite-embed-edge-v2/resolve/main/int4/tokenizer.json".to_owned(),
            b"{}".to_vec(),
        );
        routes.insert(
            "/arthurhdr/lite-embed-edge-v2/resolve/main/int4/model.onnx.data".to_owned(),
            b"EXTERNAL_WEIGHTS".to_vec(),
        );

        let (base_url, server) = spawn_mock_http_server(routes, 6)?;
        let opts = PullOptions {
            revision: "main".to_owned(),
            force: false,
            hf_base_url: base_url,
            hf_token: None,
            cache_root: Some(tmp.clone()),
        };

        let first = pull_model("edge-int4", &opts)?;
        assert!(!first.from_cache);
        assert!(first.sha256_verified);
        assert_eq!(first.model_sha256, expected_sha);
        assert!(first.files.contains(&"model.onnx.data".to_owned()));
        let _ = server.join();

        let offline_opts = PullOptions {
            hf_base_url: "http://127.0.0.1:1".to_owned(),
            ..opts
        };
        let second = pull_model("edge-int4", &offline_opts)?;
        assert!(second.from_cache);
        assert!(second.sha256_verified);

        let resolved = resolve_model_dir("edge-int4", Some(&tmp))?;
        assert_eq!(resolved, PathBuf::from(&first.model_dir));

        let listed = list_models(Some(&tmp));
        let edge_entry = listed
            .iter()
            .find(|e| e.name == "edge-int4")
            .ok_or_else(|| test_err("edge-int4 missing from list_models"))?;
        assert!(edge_entry.cached);
        assert!(edge_entry.disk_bytes > 0);

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[test]
    fn pull_model_rejects_corrupted_sha256() -> Result<(), CoreError> {
        let tmp = env::temp_dir().join(format!("lite_embed_hub_corrupt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let manifest_json = serde_json::json!({
            "model_id": "corrupt-test",
            "tier": 2,
            "base_model": "test",
            "license": "Apache-2.0",
            "format": "onnx",
            "model_file": "model.onnx",
            "quantization": "int4",
            "max_seq_length": 128,
            "embedding_dim": 128,
            "normalization": "l2",
            "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
        })
        .to_string()
        .into_bytes();

        let mut routes = HashMap::new();
        routes.insert(
            "/org/bad/resolve/main/model_manifest.json".to_owned(),
            manifest_json,
        );
        routes.insert(
            "/org/bad/resolve/main/model.onnx".to_owned(),
            b"TAMPERED_BYTES".to_vec(),
        );
        routes.insert(
            "/org/bad/resolve/main/tokenizer.json".to_owned(),
            b"{}".to_vec(),
        );

        let (base_url, server) = spawn_mock_http_server(routes, 6)?;
        let opts = PullOptions {
            revision: "main".to_owned(),
            force: true,
            hf_base_url: base_url,
            hf_token: None,
            cache_root: Some(tmp.clone()),
        };

        let res = pull_model("org/bad", &opts);
        assert!(matches!(res, Err(CoreError::ChecksumMismatch { .. })));
        let _ = server.join();
        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[test]
    fn extracts_ort_dylib_from_tgz_archive() -> Result<(), CoreError> {
        let tmp = env::temp_dir().join(format!("lite_embed_ort_tgz_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).map_err(|source| CoreError::Io {
            path: tmp.clone(),
            source,
        })?;

        let tgz_path = tmp.join("fake_ort.tgz");
        {
            let file = File::create(&tgz_path).map_err(|source| CoreError::Io {
                path: tgz_path.clone(),
                source,
            })?;
            let enc = flate2::write::GzEncoder::new(file, flate2::Compression::fast());
            let mut builder = tar::Builder::new(enc);
            let payload = b"FAKE_ELF_SHARED_LIB_PAYLOAD";
            let mut header = tar::Header::new_gnu();
            header.set_size(payload.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            builder
                .append_data(
                    &mut header,
                    "onnxruntime-linux-x64-1.32.0/lib/libonnxruntime.so.1.32.0",
                    &payload[..],
                )
                .map_err(|e| test_err(format!("tar append: {e}")))?;
            builder
                .finish()
                .map_err(|e| test_err(format!("tar finish: {e}")))?;
        }

        let lib_dir = tmp.join("lib");
        fs::create_dir_all(&lib_dir).map_err(|source| CoreError::Io {
            path: lib_dir.clone(),
            source,
        })?;
        extract_ort_from_tgz(&tgz_path, &lib_dir, "libonnxruntime.so")?;

        let primary = lib_dir.join("libonnxruntime.so");
        assert!(primary.is_file());
        let bytes = fs::read(&primary).map_err(|source| CoreError::Io {
            path: primary,
            source,
        })?;
        assert_eq!(bytes, b"FAKE_ELF_SHARED_LIB_PAYLOAD");

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }
}
