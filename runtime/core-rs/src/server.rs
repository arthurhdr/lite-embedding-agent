//! Ultra-light OpenAI-compatible HTTP embedding server (`/v1/embeddings`, `/v1/models`, `/health`).
//!
//! Built on synchronous `tiny_http` (zero Tokio/Hyper bloat) to serve `lite-embed-edge-v1`
//! comfortably inside a `64 MB` zero-swap container with full OpenAI SDK / LangChain / LlamaIndex
//! / OpenWebUI compatibility.

use std::fs;
use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::{CoreError, OnnxEngine};

/// Static metadata reported by a [`ServerBackend`] for `/health` and `/v1/models`.
#[derive(Debug, Clone)]
pub struct BackendMetadata {
    pub model_id: String,
    pub tier: u8,
    pub embedding_dim: usize,
    pub supports_mrl_dims: Vec<usize>,
    pub quantization: String,
    pub threads: usize,
}

/// Abstract inference backend so the HTTP server is cleanly unit-testable without loading ONNX.
pub trait ServerBackend: Send + Sync {
    fn metadata(&self) -> BackendMetadata;
    fn encode_with_usage(
        &self,
        texts: &[&str],
        dim: usize,
        prompt_name: Option<&str>,
        batch_size: usize,
    ) -> Result<(Vec<Vec<f32>>, usize), CoreError>;
}

/// Wrapper implementing [`ServerBackend`] for [`OnnxEngine`].
pub struct OnnxServerBackend {
    engine: OnnxEngine,
    threads: usize,
}

impl OnnxServerBackend {
    pub fn new(engine: OnnxEngine, threads: usize) -> Self {
        Self {
            engine,
            threads: threads.max(1),
        }
    }
}

impl ServerBackend for OnnxServerBackend {
    fn metadata(&self) -> BackendMetadata {
        let m = &self.engine.bundle().manifest;
        BackendMetadata {
            model_id: m.model_id.clone(),
            tier: m.tier,
            embedding_dim: m.embedding_dim,
            supports_mrl_dims: m.supports_mrl_dims.clone(),
            quantization: m.quantization.clone(),
            threads: self.threads,
        }
    }

    fn encode_with_usage(
        &self,
        texts: &[&str],
        dim: usize,
        prompt_name: Option<&str>,
        batch_size: usize,
    ) -> Result<(Vec<Vec<f32>>, usize), CoreError> {
        self.engine
            .encode_f32_with_usage(texts, dim, prompt_name, batch_size)
    }
}

/// Server runtime configuration (zero hardcoded magic numbers).
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub default_dim: usize,
    pub default_prompt: Option<String>,
    pub batch_size: usize,
    pub max_batch_size: usize,
    pub max_body_bytes: usize,
    pub api_key: Option<String>,
    pub enable_cors: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8080".to_owned(),
            default_dim: 128,
            default_prompt: Some("query".to_owned()),
            batch_size: 16,
            max_batch_size: 256,
            max_body_bytes: 2 * 1024 * 1024,
            api_key: None,
            enable_cors: false,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenAiInput {
    Single(String),
    Batch(Vec<String>),
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbeddingsRequest {
    input: OpenAiInput,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum EmbeddingPayload {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Debug, Serialize)]
struct OpenAiEmbeddingItem {
    object: &'static str,
    index: usize,
    embedding: EmbeddingPayload,
}

#[derive(Debug, Serialize)]
struct OpenAiUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Serialize)]
struct OpenAiEmbeddingsResponse {
    object: &'static str,
    data: Vec<OpenAiEmbeddingItem>,
    model: String,
    usage: OpenAiUsage,
}

#[derive(Debug, Serialize)]
struct OpenAiModelObject {
    id: String,
    object: &'static str,
    owned_by: &'static str,
    tier: u8,
    embedding_dim: usize,
    supports_mrl_dims: Vec<usize>,
    quantization: String,
}

#[derive(Debug, Serialize)]
struct OpenAiModelsResponse {
    object: &'static str,
    data: Vec<OpenAiModelObject>,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    model_id: String,
    tier: u8,
    embedding_dim: usize,
    default_dim: usize,
    quantization: String,
    threads: usize,
    uptime_sec: u64,
    requests_served: u64,
    peak_rss_vmhwm_mb: f64,
}

#[derive(Debug, Serialize)]
struct OpenAiErrorEnvelope {
    error: OpenAiErrorBody,
}

#[derive(Debug, Serialize)]
struct OpenAiErrorBody {
    message: String,
    #[serde(rename = "type")]
    error_type: &'static str,
    code: &'static str,
}

/// Startup summary printed once as structured JSON to `stdout` when server binds.
#[derive(Debug, Serialize)]
pub struct ServerReadyEvent {
    pub event: &'static str,
    pub listen_addr: String,
    pub endpoints: [&'static str; 3],
    pub model_id: String,
    pub default_dim: usize,
    pub max_dim: usize,
    pub max_batch_size: usize,
    pub cors_enabled: bool,
    pub auth_enabled: bool,
}

/// Encode a `f32` vector into standard OpenAI little-endian IEEE-754 base64 format.
pub fn encode_f32_base64(vec: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    BASE64_STANDARD.encode(&bytes)
}

/// Start serving requests until `shutdown` becomes `true` (or forever if `None`).
pub fn serve_until<B: ServerBackend>(
    backend: &B,
    config: &ServerConfig,
    shutdown: Option<Arc<AtomicBool>>,
    on_ready: impl FnOnce(&ServerReadyEvent),
) -> Result<(), CoreError> {
    let meta = backend.metadata();
    if config.default_dim == 0 || config.default_dim > meta.embedding_dim {
        return Err(CoreError::InvalidDimension {
            requested: config.default_dim,
            max_supported: meta.embedding_dim,
        });
    }

    let server = Server::http(&config.bind_addr)
        .map_err(|err| CoreError::Server(format!("failed to bind {}: {err}", config.bind_addr)))?;
    let actual_addr = server.server_addr().to_string();

    let ready = ServerReadyEvent {
        event: "server_ready",
        listen_addr: actual_addr.clone(),
        endpoints: ["/v1/embeddings", "/v1/models", "/health"],
        model_id: meta.model_id.clone(),
        default_dim: config.default_dim,
        max_dim: meta.embedding_dim,
        max_batch_size: config.max_batch_size,
        cors_enabled: config.enable_cors,
        auth_enabled: config.api_key.is_some(),
    };
    on_ready(&ready);

    eprintln!(
        "[lite-embed] serving model={} dim={}/{} on http://{actual_addr} (threads={}, max_batch={})",
        meta.model_id, config.default_dim, meta.embedding_dim, meta.threads, config.max_batch_size
    );

    let started = Instant::now();
    let requests_served = AtomicU64::new(0);

    loop {
        if let Some(ref flag) = shutdown {
            if flag.load(Ordering::Relaxed) {
                break;
            }
        }

        let maybe_req = match server.recv_timeout(Duration::from_millis(200)) {
            Ok(req) => req,
            Err(err) => {
                eprintln!("[lite-embed] HTTP accept warning: {err}");
                continue;
            }
        };

        let Some(req) = maybe_req else {
            continue;
        };

        handle_request(req, backend, &meta, config, started, &requests_served);
    }

    Ok(())
}

fn handle_request<B: ServerBackend>(
    req: Request,
    backend: &B,
    meta: &BackendMetadata,
    config: &ServerConfig,
    started: Instant,
    requests_served: &AtomicU64,
) {
    let method = req.method().clone();
    let raw_url = req.url().to_owned();
    let path = raw_url.split('?').next().unwrap_or(&raw_url);

    // Handle CORS preflight cleanly if enabled
    if method == Method::Options && config.enable_cors {
        let resp = build_empty_response(204, true);
        let _ = req.respond(resp);
        return;
    }

    // Health endpoint is always public
    if path == "/health" {
        if method != Method::Get {
            respond_error(
                req,
                405,
                "invalid_request_error",
                "method_not_allowed",
                "Use GET /health",
                config.enable_cors,
            );
            return;
        }
        let body = HealthResponse {
            status: "ok",
            model_id: meta.model_id.clone(),
            tier: meta.tier,
            embedding_dim: meta.embedding_dim,
            default_dim: config.default_dim,
            quantization: meta.quantization.clone(),
            threads: meta.threads,
            uptime_sec: started.elapsed().as_secs(),
            requests_served: requests_served.load(Ordering::Relaxed),
            peak_rss_vmhwm_mb: round2(read_vmhwm_mb()),
        };
        respond_json(req, 200, &body, config.enable_cors);
        return;
    }

    // Optional Bearer API key check for `/v1/*`
    if let Some(ref expected_key) = config.api_key {
        let authorized = req.headers().iter().any(|h| {
            h.field.equiv("Authorization")
                && h.value
                    .as_str()
                    .strip_prefix("Bearer ")
                    .map(|k| k.trim() == expected_key.as_str())
                    .unwrap_or(false)
        });
        if !authorized {
            respond_error(
                req,
                401,
                "authentication_error",
                "invalid_api_key",
                "Missing or invalid Bearer API key",
                config.enable_cors,
            );
            return;
        }
    }

    match path {
        "/v1/models" => {
            if method != Method::Get {
                respond_error(
                    req,
                    405,
                    "invalid_request_error",
                    "method_not_allowed",
                    "Use GET /v1/models",
                    config.enable_cors,
                );
                return;
            }
            let body = OpenAiModelsResponse {
                object: "list",
                data: vec![OpenAiModelObject {
                    id: meta.model_id.clone(),
                    object: "model",
                    owned_by: "lite-embedding-agent",
                    tier: meta.tier,
                    embedding_dim: meta.embedding_dim,
                    supports_mrl_dims: meta.supports_mrl_dims.clone(),
                    quantization: meta.quantization.clone(),
                }],
            };
            respond_json(req, 200, &body, config.enable_cors);
        }
        "/v1/embeddings" => {
            if method != Method::Post {
                respond_error(
                    req,
                    405,
                    "invalid_request_error",
                    "method_not_allowed",
                    "Use POST /v1/embeddings",
                    config.enable_cors,
                );
                return;
            }
            handle_embeddings_post(req, backend, meta, config, requests_served);
        }
        _ => {
            respond_error(
                req,
                404,
                "invalid_request_error",
                "not_found",
                &format!("Unknown endpoint: {path}"),
                config.enable_cors,
            );
        }
    }
}

fn handle_embeddings_post<B: ServerBackend>(
    mut req: Request,
    backend: &B,
    meta: &BackendMetadata,
    config: &ServerConfig,
    requests_served: &AtomicU64,
) {
    let t0 = Instant::now();

    // Defensive body length check before reading into memory
    if let Some(len) = req.body_length() {
        if len > config.max_body_bytes {
            respond_error(
                req,
                413,
                "invalid_request_error",
                "payload_too_large",
                &format!(
                    "Request body ({len} bytes) exceeds limit of {} bytes",
                    config.max_body_bytes
                ),
                config.enable_cors,
            );
            return;
        }
    }

    let limit = (config.max_body_bytes as u64).saturating_add(1);
    let mut raw_body = Vec::new();
    if let Err(err) = req.as_reader().take(limit).read_to_end(&mut raw_body) {
        respond_error(
            req,
            400,
            "invalid_request_error",
            "read_error",
            &format!("Failed to read request body: {err}"),
            config.enable_cors,
        );
        return;
    }
    if raw_body.len() > config.max_body_bytes {
        respond_error(
            req,
            413,
            "invalid_request_error",
            "payload_too_large",
            &format!(
                "Request body exceeds limit of {} bytes",
                config.max_body_bytes
            ),
            config.enable_cors,
        );
        return;
    }

    let parsed: OpenAiEmbeddingsRequest = match serde_json::from_slice(&raw_body) {
        Ok(p) => p,
        Err(err) => {
            respond_error(
                req,
                400,
                "invalid_request_error",
                "invalid_json",
                &format!("Invalid JSON payload: {err}"),
                config.enable_cors,
            );
            return;
        }
    };

    let texts: Vec<String> = match parsed.input {
        OpenAiInput::Single(s) => vec![s],
        OpenAiInput::Batch(v) => v,
    };
    if texts.is_empty() {
        respond_error(
            req,
            400,
            "invalid_request_error",
            "empty_input",
            "`input` array must contain at least one string",
            config.enable_cors,
        );
        return;
    }
    if texts.len() > config.max_batch_size {
        respond_error(
            req,
            400,
            "invalid_request_error",
            "batch_too_large",
            &format!(
                "Batch size {} exceeds max_batch_size={}",
                texts.len(),
                config.max_batch_size
            ),
            config.enable_cors,
        );
        return;
    }

    let dim = parsed.dimensions.unwrap_or(config.default_dim);
    if dim == 0 || dim > meta.embedding_dim {
        respond_error(
            req,
            400,
            "invalid_request_error",
            "invalid_dimensions",
            &format!(
                "Invalid dimensions={dim}; must be in 1..={}",
                meta.embedding_dim
            ),
            config.enable_cors,
        );
        return;
    }

    let encoding_fmt = parsed.encoding_format.as_deref().unwrap_or("float");
    let use_base64 = match encoding_fmt {
        "float" => false,
        "base64" => true,
        other => {
            respond_error(
                req,
                400,
                "invalid_request_error",
                "invalid_encoding_format",
                &format!("Unsupported encoding_format '{other}'; expected 'float' or 'base64'"),
                config.enable_cors,
            );
            return;
        }
    };

    let prompt_override = parsed.prompt.as_deref().map(|p| {
        if p.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(p)
        }
    });
    let prompt_name: Option<&str> = match prompt_override {
        Some(opt) => opt,
        None => config.default_prompt.as_deref(),
    };

    let text_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let (vectors, prompt_tokens) =
        match backend.encode_with_usage(&text_refs, dim, prompt_name, config.batch_size) {
            Ok(res) => res,
            Err(err) => {
                respond_error(
                    req,
                    500,
                    "server_error",
                    "inference_failed",
                    &err.to_string(),
                    config.enable_cors,
                );
                return;
            }
        };

    let data: Vec<OpenAiEmbeddingItem> = vectors
        .into_iter()
        .enumerate()
        .map(|(index, vec)| OpenAiEmbeddingItem {
            object: "embedding",
            index,
            embedding: if use_base64 {
                EmbeddingPayload::Base64(encode_f32_base64(&vec))
            } else {
                EmbeddingPayload::Float(vec)
            },
        })
        .collect();

    let model_label = parsed
        .model
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| meta.model_id.clone());

    let response_body = OpenAiEmbeddingsResponse {
        object: "list",
        data,
        model: model_label,
        usage: OpenAiUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    };

    requests_served.fetch_add(1, Ordering::Relaxed);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "[lite-embed] POST /v1/embeddings texts={} dim={} fmt={} tokens={} latency_ms={:.2}",
        texts.len(),
        dim,
        encoding_fmt,
        prompt_tokens,
        elapsed_ms
    );

    respond_json(req, 200, &response_body, config.enable_cors);
}

fn respond_json<T: Serialize>(req: Request, status: u16, body: &T, enable_cors: bool) {
    let payload = serde_json::to_vec(body)
        .unwrap_or_else(|_| b"{\"error\":{\"message\":\"serialization error\"}}".to_vec());
    let mut resp = Response::from_data(payload).with_status_code(StatusCode(status));
    if let Ok(hdr) = Header::from_bytes("Content-Type", "application/json") {
        resp.add_header(hdr);
    }
    if enable_cors {
        add_cors_headers(&mut resp);
    }
    let _ = req.respond(resp);
}

fn build_empty_response(status: u16, enable_cors: bool) -> Response<std::io::Cursor<Vec<u8>>> {
    let mut resp = Response::from_data(Vec::new()).with_status_code(StatusCode(status));
    if enable_cors {
        add_cors_headers(&mut resp);
    }
    resp
}

fn add_cors_headers<R: Read>(resp: &mut Response<R>) {
    for (k, v) in [
        ("Access-Control-Allow-Origin", "*"),
        ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
        (
            "Access-Control-Allow-Headers",
            "Content-Type, Authorization",
        ),
    ] {
        if let Ok(hdr) = Header::from_bytes(k, v) {
            resp.add_header(hdr);
        }
    }
}

fn respond_error(
    req: Request,
    status: u16,
    error_type: &'static str,
    code: &'static str,
    message: &str,
    enable_cors: bool,
) {
    let envelope = OpenAiErrorEnvelope {
        error: OpenAiErrorBody {
            message: message.to_owned(),
            error_type,
            code,
        },
    };
    respond_json(req, status, &envelope, enable_cors);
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

fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread;

    use crate::{l2_normalize_in_place, L2_NORM_EPS};

    struct MockBackend;

    impl ServerBackend for MockBackend {
        fn metadata(&self) -> BackendMetadata {
            BackendMetadata {
                model_id: "lite-embed-edge-v1-test".to_owned(),
                tier: 2,
                embedding_dim: 128,
                supports_mrl_dims: vec![64, 128],
                quantization: "int4_nbits_b32".to_owned(),
                threads: 1,
            }
        }

        fn encode_with_usage(
            &self,
            texts: &[&str],
            dim: usize,
            _prompt_name: Option<&str>,
            _batch_size: usize,
        ) -> Result<(Vec<Vec<f32>>, usize), CoreError> {
            let mut out = Vec::with_capacity(texts.len());
            let mut tokens = 0_usize;
            for (idx, t) in texts.iter().enumerate() {
                tokens += t.split_whitespace().count().max(1);
                let mut v = vec![0.0_f32; dim];
                for (j, slot) in v.iter_mut().enumerate() {
                    *slot = ((idx + 1) as f32) * 0.25 + ((j % 7) as f32 - 3.0) * 0.1;
                }
                l2_normalize_in_place(&mut v, L2_NORM_EPS);
                out.push(v);
            }
            Ok((out, tokens))
        }
    }

    fn start_test_server(
        api_key: Option<String>,
        max_batch_size: usize,
        max_body_bytes: usize,
    ) -> Result<(String, Arc<AtomicBool>, thread::JoinHandle<()>), CoreError> {
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);
        let (tx, rx) = mpsc::channel::<String>();

        let cfg = ServerConfig {
            bind_addr: "127.0.0.1:0".to_owned(),
            default_dim: 128,
            default_prompt: Some("query".to_owned()),
            batch_size: 8,
            max_batch_size,
            max_body_bytes,
            api_key,
            enable_cors: true,
        };

        let handle = thread::spawn(move || {
            let backend = MockBackend;
            let _ = serve_until(&backend, &cfg, Some(shutdown_bg), |ready| {
                let _ = tx.send(ready.listen_addr.clone());
            });
        });

        let addr = rx
            .recv_timeout(Duration::from_secs(5))
            .map_err(|e| CoreError::Server(format!("server failed to start: {e}")))?;
        Ok((format!("http://{addr}"), shutdown, handle))
    }

    #[test]
    fn openai_embeddings_models_health_and_base64_roundtrip() -> Result<(), CoreError> {
        let (base, shutdown, handle) = start_test_server(None, 16, 65_536)?;
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(5))
            .build();

        let parse_json = |resp: ureq::Response| -> Result<serde_json::Value, CoreError> {
            serde_json::from_reader(resp.into_reader())
                .map_err(|e| CoreError::Server(e.to_string()))
        };

        // 1. GET /health
        let health = parse_json(
            agent
                .get(&format!("{base}/health"))
                .call()
                .map_err(|e| CoreError::Server(e.to_string()))?,
        )?;
        assert_eq!(health["status"], "ok");
        assert_eq!(health["embedding_dim"], 128);

        // 2. GET /v1/models
        let models = parse_json(
            agent
                .get(&format!("{base}/v1/models"))
                .call()
                .map_err(|e| CoreError::Server(e.to_string()))?,
        )?;
        assert_eq!(models["object"], "list");
        assert_eq!(models["data"][0]["id"], "lite-embed-edge-v1-test");

        // 3. POST /v1/embeddings (float, batch with empty string + PT-BR accents + MRL 64d)
        let float_resp = parse_json(
            agent
                .post(&format!("{base}/v1/embeddings"))
                .set("Content-Type", "application/json")
                .send_string(
                    r#"{"input":["apagar as luzes do escritório",""],"dimensions":64,"encoding_format":"float"}"#,
                )
                .map_err(|e| CoreError::Server(e.to_string()))?,
        )?;
        assert_eq!(float_resp["object"], "list");
        assert_eq!(float_resp["data"].as_array().map(Vec::len), Some(2));
        let vec0_len = float_resp["data"][0]["embedding"].as_array().map(Vec::len);
        assert_eq!(vec0_len, Some(64));
        assert!(float_resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0) >= 6);

        // 4. POST /v1/embeddings (base64 round-trip bit-exact vs float)
        let b64_resp = parse_json(
            agent
                .post(&format!("{base}/v1/embeddings"))
                .set("Content-Type", "application/json")
                .send_string(
                    r#"{"input":"apagar as luzes do escritório","dimensions":64,"encoding_format":"base64"}"#,
                )
                .map_err(|e| CoreError::Server(e.to_string()))?,
        )?;
        let b64_str = b64_resp["data"][0]["embedding"]
            .as_str()
            .ok_or_else(|| CoreError::Server("expected base64 string".to_owned()))?;
        let raw_bytes = BASE64_STANDARD
            .decode(b64_str)
            .map_err(|e| CoreError::Server(e.to_string()))?;
        assert_eq!(raw_bytes.len(), 64 * 4);
        let decoded_f32: Vec<f32> = raw_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let float_vec0: Vec<f32> = float_resp["data"][0]["embedding"]
            .as_array()
            .ok_or_else(|| CoreError::Server("expected array".to_owned()))?
            .iter()
            .map(|v| v.as_f64().unwrap_or(0.0) as f32)
            .collect();
        assert_eq!(decoded_f32.len(), float_vec0.len());
        for (a, b) in decoded_f32.iter().zip(float_vec0.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        Ok(())
    }

    #[test]
    fn adversarial_inputs_auth_and_limits_return_clean_http_errors() -> Result<(), CoreError> {
        let (base, shutdown, handle) = start_test_server(Some("secret-key".to_owned()), 2, 128)?;
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(5))
            .build();

        // Missing auth on /v1/embeddings -> 401
        let unauth = agent
            .post(&format!("{base}/v1/embeddings"))
            .send_string(r#"{"input":"hello"}"#);
        assert!(matches!(unauth, Err(ureq::Error::Status(401, _))));

        // Empty batch -> 400
        let empty = agent
            .post(&format!("{base}/v1/embeddings"))
            .set("Authorization", "Bearer secret-key")
            .send_string(r#"{"input":[]}"#);
        assert!(matches!(empty, Err(ureq::Error::Status(400, _))));

        // Batch > max_batch_size (2) -> 400
        let too_many = agent
            .post(&format!("{base}/v1/embeddings"))
            .set("Authorization", "Bearer secret-key")
            .send_string(r#"{"input":["a","b","c"]}"#);
        assert!(matches!(too_many, Err(ureq::Error::Status(400, _))));

        // Invalid dimensions (> 128) -> 400
        let bad_dim = agent
            .post(&format!("{base}/v1/embeddings"))
            .set("Authorization", "Bearer secret-key")
            .send_string(r#"{"input":"a","dimensions":512}"#);
        assert!(matches!(bad_dim, Err(ureq::Error::Status(400, _))));

        // Body > max_body_bytes (128) -> 413
        let huge = format!(r#"{{"input":"{}"}}"#, "x".repeat(200));
        let too_big = agent
            .post(&format!("{base}/v1/embeddings"))
            .set("Authorization", "Bearer secret-key")
            .send_string(&huge);
        assert!(matches!(too_big, Err(ureq::Error::Status(413, _))));

        // Unknown route -> 404
        let not_found = agent
            .get(&format!("{base}/v1/unknown"))
            .set("Authorization", "Bearer secret-key")
            .call();
        assert!(matches!(not_found, Err(ureq::Error::Status(404, _))));

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        Ok(())
    }
}
