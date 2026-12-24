#!/usr/bin/env python3
"""Official numerical parity auditor (Papel D — BENCHMARK.md Section 5.2).

Validates PyTorch FP32 reference embeddings against an exported ONNX model across
100 fixed control & adversarial probes (PT-BR accents, EN, CLI symbols, emojis,
empty/whitespace strings, and sequences exceeding max_seq_length), plus mixed-length
batch padding consistency.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from lite_lab.baseline.gemma_loader import EmbeddingGemmaBaseline, set_global_determinism
from lite_lab.compression.binary import binarize_and_bitpack, quantize_vectors_int8
from lite_lab.compression.mrl import truncate_and_normalize
from lite_lab.config import load_hf_token, load_tier1_config
from lite_lab.eval.onnx_backend import OnnxEmbeddingBackend


def build_fixed_100_probes() -> tuple[str, ...]:
    """Return exactly 100 fixed deterministic control and adversarial probe strings."""
    long_pt_text = (
        "Análise técnica detalhada de compressão de modelos de embeddings locais para dispositivos "
        "embarcados, roteadores inteligentes e automação residencial offline. "
        "Acentuação crítica em português: ação, coração, exceção, programação, conexão, permissão, "
        "lâmpada, ônibus, saúde, órgão, tênis, capítulo, eficiência, memória, latência. "
    ) * 10  # Exceeds max_seq_length=256 tokens intentionally

    long_en_text = (
        "Comprehensive evaluation of Matryoshka Representation Learning, post-training INT8 and "
        "INT4 quantization, attention mask pooling correctness, and binary 1-bit Hamming routing "
        "on resource-constrained ARM64 and x86_64 edge hardware without cloud dependencies. "
    ) * 10  # Exceeds max_seq_length=256 tokens intentionally

    probes: list[str] = [
        # 1-10: Adversarial empty, whitespace, single-char, and punctuation
        "",
        " ",
        "     \t\n   ",
        ".",
        "a",
        "ç",
        "ã",
        "0",
        "!!!???...",
        "---===***///\\\\\\",
        # 11-25: Heavy PT-BR accents, cedillas, nasal vowels, diacritics
        "ação, coração, exceção, organização, manutenção, programação",
        "lâmpada do escritório apagada após atualização de configuração",
        "permissão negada ao gravar no diretório /var/log/aplicação",
        "ônibus atrasou na estação central durante a tempestade de verão",
        "saúde pública, órgão responsável, pré-requisitos e pós-graduação",
        "tá muito escuro aqui no home office, acende a luz por favor",
        "qual é a temperatura e umidade atual no dormitório principal?",
        "verificar consumo anormal de energia elétrica na cozinha agora",
        "trancar a fechadura eletrônica da porta da frente imediatamente",
        "desarmar o alarme residencial porque já chegamos em casa",
        "mandar o robô aspirador voltar para a base de carregamento",
        "quanto tempo falta para terminar o ciclo da máquina de lavar?",
        "ativar modo dormir: apagar luzes, fechar cortinas e trancar tudo",
        "pão de fermentação natural com 70% de hidratação e 14h a frio",
        "coração acelerado na zona 2 de corrida aeróbica entre 135 e 148 bpm",
        # 26-40: English IoT, CLI, RAG, and general semantics
        "Turn off the office ceiling lights completely",
        "Dim the study room lamp to 30 percent warm bedtime glow",
        "Start bedroom air conditioner cooling at 22 degrees Celsius",
        "Check whether any exterior doors or windows are currently open",
        "Inspect kitchen smart plugs for abnormal wattage consumption",
        "List the twenty largest subdirectories inside /var sorted by size",
        "Search systemd journal error logs for disk permission failures",
        "Find which process is currently listening on TCP port 8080",
        "Enforce zero-swap hard memory limit with Docker cgroups",
        "Re-apply L2 normalization after slicing Matryoshka dimensions",
        "Static arena buffers guarantee zero malloc calls on ESP32 SRAM",
        "Bitpacking 256 dimensions into 32 bytes accelerates Hamming search",
        "Combine SQLite FTS5 BM25 keyword scores with vector cosine search",
        "Cross-compile optimized Rust release binary for Raspberry Pi ARM64",
        "Verify SHA256 checksums of downloaded artifacts before inference",
        # 41-60: Shell metacharacters, pipes, quotes, regex, JSON, SQL, code
        "journalctl -p err -n 200 --no-pager | grep -iE 'permission denied|I/O error'",
        "find / -xdev -type f -size +500M -exec ls -lh {} + 2>/dev/null",
        "awk -F',' 'NR>1 {sum+=$3} END {printf \"Total: %.2f\\n\", sum}' metrics.csv",
        "jq -r 'select(.level == \"error\") | [.timestamp, .message] | @tsv' app.jsonl",
        "sed -i 's/http:\\/\\/old.internal/https:\\/\\/new.internal/g' config/*.yaml",
        "curl -sS -o /dev/null -w '%{http_code} %{time_total}s\\n' https://example.com",
        "ssh -N -L 5433:127.0.0.1:5432 user@bastion.internal && echo 'ok'",
        "docker run --rm --cpus='1.0' --memory='512m' --memory-swap='512m' app:v1",
        "git log -S 'normalize_embeddings' -p --oneline | head -n 20",
        "CREATE INDEX idx_pending ON jobs(created_at) WHERE status = 'pending';",
        '{"model_id": "lite-embed-t1", "dim": 256, "norm": "l2", "eps": 1e-12}',
        "fn l2_normalize(vec: &mut [f32], eps: f32) -> Result<(), CoreError>",
        "int lite_mcu_encode_i8(lite_mcu_ctx_t* ctx, const char* text, int8_t* out);",
        "$(rm -rf /tmp/test_only); echo $HOME ${USER:-nobody} `date +%s`",
        "ERROR [2026-12-23T15:00:00Z] OOM-killer invoked: killed process 4812 (python3)",
        "WARN: EACCES permission denied, open '/etc/shadow' (errno=13)",
        "0xDEADBEEF 0b1010_1100 1.23e-12 NaN Inf -Inf NULL nullptr",
        "path/to/file with spaces/relatório_final (v2) [revisado].pdf",
        "SELECT u.id, COUNT(*) FROM users u WHERE u.name ILIKE '%joão%' GROUP BY 1;",
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1",
        # 61-75: Cross-lingual mixed PT-BR + EN technical jargon
        "fazer deploy do container Docker com hard limit de 128MB RAM sem swap",
        "checar se houve thermal throttling no CPU durante o benchmark BS=1",
        "rodar cargo clippy --all-targets -- -D warnings antes do commit",
        "calcular Spearman rank correlation para detectar anisotropia no espaço vetorial",
        "aplicar post-training quantization INT8 calibrada sem data leakage",
        "medir Peak RSS via VmHWM no /proc/self/status em subprocesso isolado",
        "usar Reciprocal Rank Fusion entre BM25 do SQLite FTS5 e cosine similarity",
        "fazer vocabulary pruning mantendo tokens de PT-BR, EN e sintaxe CLI",
        "configurar VLAN 30 isolada para dispositivos IoT com broker MQTT local",
        "habilitar zram com compressão zstd e vm.swappiness=100 no notebook Linux",
        "evitar .unwrap() em lib.rs tratando falhas com enum tipado CoreError",
        "comparar distância de Hamming via XOR e instrução POPCNT em uint64",
        "treinar modelo student via Knowledge Distillation com Cosine + Relational Loss",
        "tokenização por character trigram hashing usando FNV-1a sem dicionário",
        "exportar pipeline completo Transformer + Mean Pooling + Dense para ONNX",
        # 76-90: Emojis, Unicode math/currency/symbols, short numbers/dates
        "🚀 Deploy local concluído com sucesso! Latência p50 = 12ms 🔥",
        "🌡️ Temperatura: 23.5°C | 💧 Umidade: 61% | 🔒 Porta trancada",
        "⚡ Alerta: consumo na cozinha atingiu 2.4 kW às 19:30h",
        "Critério de paridade: Cosine ≥ 0.9999 (média) e ≥ 0.9995 (mínima)",
        "Fórmula L2: v̂ = v / max(‖v‖₂, ε), onde ε = 10⁻¹² e ρ × 100",
        "Preços: R$ 1.250,90 | US$ 249.99 | € 199,00 | £ 175.50 | ¥ 35000",
        "2026-12-23 15:30:00-03:00 São Paulo / Brasília (UTC-3)",
        "1234567890 9876543210 3.141592653589793 2.718281828459045",
        "α β γ δ ε θ λ μ π ρ σ φ ω ∑ ∏ √ ∞ ≠ ≈ ≤ ≥",
        "café ☕ + pão 🍞 + código 💻 = produtividade offline",
        "Aviso ⚠️: bateria em 15%, ativar modo economia de energia 🔋",
        "Luzes 💡: sala OFF | escritório ON (30%) | cozinha OFF",
        "IPv6: 2001:db8:85a3::8a2e:370:7334 | MAC: aa:bb:cc:dd:ee:ff",
        "mailto:engenharia@exemplo.org.br https://localhost:8080/api/v1?q=ação&k=5",
        "Olá, mundo! Hello, world! Bonjour! ¡Hola! Ciao!",
        # 91-98: Repetitive patterns, case sensitivity, whitespace normalization
        "luz luz luz luz luz luz luz luz luz luz luz luz",
        "ERROR ERROR ERROR ERROR ERROR ERROR ERROR ERROR",
        "APAGAR AS LUZES DO ESCRITÓRIO AGORA MESMO",
        "apagar as luzes do escritório agora mesmo",
        "ApAgAr As LuZeS dO eScRiTóRiO",
        "   espaços antes e depois   com   múltiplos   espaços   no meio   ",
        "linha um\nlinha dois\nlinha três\tcom tabulação",
        "subword_tokenization_with_very_long_snake_case_identifier_name_v2_final",
        # 99-100: Sequences strictly exceeding max_seq_length=256 tokens
        long_pt_text,
        long_en_text,
    ]
    assert len(probes) == 100, f"Expected exactly 100 probes, got {len(probes)}"
    return tuple(probes)


def run_parity_audit(
    config_path: Path,
    *,
    onnx_dir: Path | None = None,
    min_mean_cosine: float | None = None,
    min_worst_cosine: float | None = None,
    prompt_name: str | None = None,
) -> dict[str, Any]:
    """Run 100-probe PyTorch vs ONNX numerical parity audit + batch padding consistency."""
    cfg = load_tier1_config(config_path)
    base = cfg.baseline
    set_global_determinism(base.seed)
    hf_token = load_hf_token(cfg.repo_root)

    target_onnx_dir = (
        onnx_dir.resolve() if onnx_dir is not None else (cfg.repo_root / cfg.onnx_export.output_dir)
    )
    mean_gate = min_mean_cosine if min_mean_cosine is not None else cfg.parity.fp32_min_mean_cosine
    worst_gate = (
        min_worst_cosine if min_worst_cosine is not None else cfg.parity.fp32_min_worst_cosine
    )
    effective_prompt = prompt_name if prompt_name is not None else base.model.prompts.query

    probes = list(build_fixed_100_probes())

    print(
        f"[verify_parity] Loading PyTorch reference ({base.model.model_id})...",
        file=sys.stderr,
        flush=True,
    )
    pt_model = EmbeddingGemmaBaseline(
        base.model,
        hf_token=hf_token,
        num_threads=base.runtime.threads_multi,
    )

    print(
        f"[verify_parity] Loading ONNX model from {target_onnx_dir}...",
        file=sys.stderr,
        flush=True,
    )
    ort_model = OnnxEmbeddingBackend(target_onnx_dir, num_threads=base.runtime.threads_multi)

    print(
        f"[verify_parity] Encoding {len(probes)} probes (BS=1) in PyTorch and ONNX...",
        file=sys.stderr,
        flush=True,
    )
    pt_bs1 = pt_model.encode(probes, prompt_name=effective_prompt, batch_size=1)  # [100, D]
    ort_bs1 = ort_model.encode(probes, prompt_name=effective_prompt, batch_size=1)  # [100, D]

    if pt_bs1.shape != ort_bs1.shape:
        raise RuntimeError(f"Output shape mismatch: PyTorch {pt_bs1.shape} vs ONNX {ort_bs1.shape}")
    if not np.all(np.isfinite(ort_bs1)):
        raise RuntimeError("ONNX model produced non-finite (NaN/Inf) embedding values!")

    # Cosine similarity per probe (both outputs are already L2-normalized)
    cosines = np.sum(pt_bs1.astype(np.float64) * ort_bs1.astype(np.float64), axis=1)  # [100]
    abs_diffs = np.abs(pt_bs1.astype(np.float64) - ort_bs1.astype(np.float64))  # [100, D]

    mean_cos = float(np.mean(cosines))
    min_cos = float(np.min(cosines))
    worst_idx = int(np.argmin(cosines))
    max_abs_diff = float(np.max(abs_diffs))

    # Mixed-length batch padding check (catches attention_mask bugs in mean pooling!)
    batch_sz = cfg.parity.batch_test_size
    print(
        f"[verify_parity] Checking mixed-length batch consistency (BS={batch_sz} vs BS=1)...",
        file=sys.stderr,
        flush=True,
    )
    ort_batched = ort_model.encode(
        probes, prompt_name=effective_prompt, batch_size=batch_sz
    )  # [100, D]
    batch_cos = np.sum(ort_bs1.astype(np.float64) * ort_batched.astype(np.float64), axis=1)
    batch_min_cos = float(np.min(batch_cos))
    batch_mean_cos = float(np.mean(batch_cos))

    # Cross-check batched ONNX vs batched PyTorch
    pt_batched = pt_model.encode(probes, prompt_name=effective_prompt, batch_size=batch_sz)
    pt_vs_ort_batch_cos = np.sum(
        pt_batched.astype(np.float64) * ort_batched.astype(np.float64), axis=1
    )

    passed = (
        mean_cos >= mean_gate
        and min_cos >= worst_gate
        and batch_min_cos >= worst_gate
        and float(np.min(pt_vs_ort_batch_cos)) >= worst_gate
    )

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "transition": f"PyTorch FP32 -> ONNX ({ort_model.manifest.get('quantization', 'unknown')})",
        "onnx_dir": str(target_onnx_dir),
        "onnx_sha256": ort_model.manifest.get("sha256"),
        "prompt_name": effective_prompt,
        "num_probes": len(probes),
        "gates": {
            "min_mean_cosine": mean_gate,
            "min_worst_cosine": worst_gate,
        },
        "bs1_parity": {
            "mean_cosine": round(mean_cos, 8),
            "min_cosine": round(min_cos, 8),
            "max_abs_diff": round(max_abs_diff, 8),
            "worst_probe_index": worst_idx,
            "worst_probe_preview": probes[worst_idx][:80],
        },
        "batch_padding_consistency": {
            "batch_size": batch_sz,
            "ort_bs1_vs_batched_mean_cosine": round(batch_mean_cos, 8),
            "ort_bs1_vs_batched_min_cosine": round(batch_min_cos, 8),
            "pt_batched_vs_ort_batched_mean_cosine": round(float(np.mean(pt_vs_ort_batch_cos)), 8),
            "pt_batched_vs_ort_batched_min_cosine": round(float(np.min(pt_vs_ort_batch_cos)), 8),
        },
        "passed": passed,
    }
    return report


def _discover_ort_dylib(repo_root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    matches = sorted((repo_root / "lab" / ".venv").rglob("libonnxruntime.so*"))
    for candidate in matches:
        if candidate.is_file() and "providers" not in candidate.name:
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not auto-discover libonnxruntime.so inside lab/.venv; pass --ort-lib explicitly."
    )


def _invoke_rust_encode(
    rust_bin: Path,
    *,
    model_dir: Path,
    ort_lib: Path,
    probes: list[str],
    prompt_name: str,
    fmt: str,
    dim: int | None,
    batch_size: int,
    threads: int,
) -> dict[str, Any]:
    cmd = [
        str(rust_bin),
        "encode",
        "--model-dir",
        str(model_dir),
        "--ort-lib",
        str(ort_lib),
        "--format",
        fmt,
        "--prompt",
        prompt_name,
        "--threads",
        str(threads),
        "--batch-size",
        str(batch_size),
        "--stdin-json",
    ]
    if dim is not None:
        cmd.extend(["--dim", str(dim)])

    proc = subprocess.run(
        cmd,
        input=json.dumps(probes, ensure_ascii=False),
        capture_output=True,
        text=True,
        check=True,
    )
    parsed: dict[str, Any] = json.loads(proc.stdout)
    return parsed


def run_rust_parity_audit(
    config_path: Path,
    *,
    rust_bin: Path,
    onnx_dir: Path | None = None,
    ort_lib: Path | None = None,
    min_mean_cosine: float | None = None,
    min_worst_cosine: float | None = None,
    prompt_name: str | None = None,
    dim: int | None = None,
) -> dict[str, Any]:
    """Audit ONNX (Python) vs core-rs (Rust) across 100 probes for f32, i8, and bitpacked u64."""
    cfg = load_tier1_config(config_path)
    base = cfg.baseline
    set_global_determinism(base.seed)

    target_onnx_dir = (
        onnx_dir.resolve() if onnx_dir is not None else (cfg.repo_root / cfg.onnx_export.output_dir)
    )
    dylib_path = _discover_ort_dylib(cfg.repo_root, ort_lib)
    mean_gate = min_mean_cosine if min_mean_cosine is not None else cfg.parity.fp32_min_mean_cosine
    worst_gate = (
        min_worst_cosine if min_worst_cosine is not None else cfg.parity.fp32_min_worst_cosine
    )
    effective_prompt = prompt_name if prompt_name is not None else base.model.prompts.query
    threads = base.runtime.threads_multi if base.runtime.threads_multi > 0 else 4
    batch_sz = cfg.parity.batch_test_size

    probes = list(build_fixed_100_probes())

    print(
        f"[verify_parity/rust] Encoding {len(probes)} probes in Python ORT ({target_onnx_dir})...",
        file=sys.stderr,
        flush=True,
    )
    py_ort = OnnxEmbeddingBackend(target_onnx_dir, num_threads=threads)
    py_bs1 = py_ort.encode(probes, prompt_name=effective_prompt, batch_size=1)  # [100, D]

    print(
        f"[verify_parity/rust] Encoding {len(probes)} probes in Rust core-rs ({rust_bin})...",
        file=sys.stderr,
        flush=True,
    )
    rs_bs1_json = _invoke_rust_encode(
        rust_bin,
        model_dir=target_onnx_dir,
        ort_lib=dylib_path,
        probes=probes,
        prompt_name=effective_prompt,
        fmt="f32",
        dim=None,
        batch_size=1,
        threads=threads,
    )
    rs_bs1 = np.asarray(rs_bs1_json["vectors"], dtype=np.float32)  # [100, D]

    if py_bs1.shape != rs_bs1.shape:
        raise RuntimeError(f"Shape mismatch: Python {py_bs1.shape} vs Rust {rs_bs1.shape}")
    if not np.all(np.isfinite(rs_bs1)):
        raise RuntimeError("Rust core-rs produced non-finite values!")

    cosines = np.sum(py_bs1.astype(np.float64) * rs_bs1.astype(np.float64), axis=1)
    abs_diffs = np.abs(py_bs1.astype(np.float64) - rs_bs1.astype(np.float64))
    mean_cos = float(np.mean(cosines))
    min_cos = float(np.min(cosines))
    worst_idx = int(np.argmin(cosines))
    max_abs_diff = float(np.max(abs_diffs))

    # Batch padding consistency inside Rust core-rs
    rs_batched_json = _invoke_rust_encode(
        rust_bin,
        model_dir=target_onnx_dir,
        ort_lib=dylib_path,
        probes=probes,
        prompt_name=effective_prompt,
        fmt="f32",
        dim=None,
        batch_size=batch_sz,
        threads=threads,
    )
    rs_batched = np.asarray(rs_batched_json["vectors"], dtype=np.float32)
    batch_cos = np.sum(rs_bs1.astype(np.float64) * rs_batched.astype(np.float64), axis=1)
    batch_min_cos = float(np.min(batch_cos))
    batch_mean_cos = float(np.mean(batch_cos))

    # Compact output parity at requested or default MRL dim (clamped to model dim): i8 and 1-bit
    mrl_dim = dim if dim is not None else min(cfg.mrl.default_dim, int(py_bs1.shape[1]))
    py_256 = truncate_and_normalize(py_bs1, mrl_dim, eps=base.model.l2_eps)
    py_i8, _ = quantize_vectors_int8(py_256, eps=base.model.l2_eps)
    py_bits = binarize_and_bitpack(py_256)

    rs_i8_json = _invoke_rust_encode(
        rust_bin,
        model_dir=target_onnx_dir,
        ort_lib=dylib_path,
        probes=probes,
        prompt_name=effective_prompt,
        fmt="i8",
        dim=mrl_dim,
        batch_size=1,
        threads=threads,
    )
    rs_i8 = np.asarray(rs_i8_json["vectors"], dtype=np.int8)
    i8_max_abs_diff = int(np.max(np.abs(py_i8.astype(np.int16) - rs_i8.astype(np.int16))))

    rs_bits_json = _invoke_rust_encode(
        rust_bin,
        model_dir=target_onnx_dir,
        ort_lib=dylib_path,
        probes=probes,
        prompt_name=effective_prompt,
        fmt="bits",
        dim=mrl_dim,
        batch_size=1,
        threads=threads,
    )
    rs_bits = np.asarray(rs_bits_json["vectors"], dtype=np.uint64)
    xor_words = np.bitwise_xor(py_bits, rs_bits)
    total_bit_diffs = sum(int(val).bit_count() for val in xor_words.ravel())
    total_bits = int(len(probes) * mrl_dim)
    bit_agreement_pct = round((1.0 - (total_bit_diffs / total_bits)) * 100.0, 6)

    passed = (
        mean_cos >= mean_gate
        and min_cos >= worst_gate
        and batch_min_cos >= worst_gate
        and i8_max_abs_diff <= 1
        and total_bit_diffs == 0
    )

    return {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "transition": (
            f"ONNX ({py_ort.manifest.get('quantization', 'unknown')}) Python -> core-rs (Rust)"
        ),
        "onnx_dir": str(target_onnx_dir),
        "onnx_sha256": py_ort.manifest.get("sha256"),
        "rust_bin": str(rust_bin.resolve()),
        "prompt_name": effective_prompt,
        "num_probes": len(probes),
        "gates": {
            "min_mean_cosine": mean_gate,
            "min_worst_cosine": worst_gate,
        },
        "bs1_parity": {
            "mean_cosine": round(mean_cos, 8),
            "min_cosine": round(min_cos, 8),
            "max_abs_diff": round(max_abs_diff, 8),
            "worst_probe_index": worst_idx,
            "worst_probe_preview": probes[worst_idx][:80],
        },
        "batch_padding_consistency": {
            "batch_size": batch_sz,
            "rs_bs1_vs_batched_mean_cosine": round(batch_mean_cos, 8),
            "rs_bs1_vs_batched_min_cosine": round(batch_min_cos, 8),
        },
        "compact_format_parity": {
            "mrl_dim": mrl_dim,
            "i8_max_abs_diff": i8_max_abs_diff,
            "bitpacked_total_bit_diffs": total_bit_diffs,
            "bitpacked_total_bits": total_bits,
            "bitpacked_agreement_pct": bit_agreement_pct,
        },
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify numerical parity between PyTorch, ONNX (Python), and core-rs (Rust)."
    )
    parser.add_argument("--config", required=True, help="Path to configs/tier1_mrl_int8.yaml.")
    parser.add_argument("--onnx-dir", default=None, help="Override ONNX model directory.")
    parser.add_argument("--rust-bin", default=None, help="Path to compiled lite-embed binary.")
    parser.add_argument("--ort-lib", default=None, help="Path to libonnxruntime.so for Rust mode.")
    parser.add_argument("--min-mean-cosine", type=float, default=None)
    parser.add_argument("--min-worst-cosine", type=float, default=None)
    parser.add_argument("--prompt", default=None, help="Prompt name to test (default: query).")
    parser.add_argument("--dim", type=int, default=None, help="Override MRL dim for compact check.")
    parser.add_argument("--report-out", default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = load_tier1_config(config_path)
    if args.rust_bin:
        report = run_rust_parity_audit(
            config_path,
            rust_bin=Path(args.rust_bin).resolve(),
            onnx_dir=Path(args.onnx_dir) if args.onnx_dir else None,
            ort_lib=Path(args.ort_lib) if args.ort_lib else None,
            min_mean_cosine=args.min_mean_cosine,
            min_worst_cosine=args.min_worst_cosine,
            prompt_name=args.prompt,
            dim=args.dim,
        )
        default_name = "parity_rust_latest.json"
    else:
        report = run_parity_audit(
            config_path,
            onnx_dir=Path(args.onnx_dir) if args.onnx_dir else None,
            min_mean_cosine=args.min_mean_cosine,
            min_worst_cosine=args.min_worst_cosine,
            prompt_name=args.prompt,
            dim=args.dim,
        )
        default_name = f"{cfg.output.parity_report_prefix}_latest.json"

    artifacts_dir = cfg.repo_root / cfg.output.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_path = (
        Path(args.report_out).resolve() if args.report_out else (artifacts_dir / default_name)
    )
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    out_path.write_text(serialized, encoding="utf-8")

    status = "PASS" if report["passed"] else "FAIL"
    print(
        f"[verify_parity] {status}: mean_cos={report['bs1_parity']['mean_cosine']} "
        f"min_cos={report['bs1_parity']['min_cosine']}",
        file=sys.stderr,
        flush=True,
    )
    print(serialized, file=sys.stdout, flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
