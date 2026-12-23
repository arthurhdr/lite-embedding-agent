"""Unit & adversarial tests for Tier 1 compression primitives and parity probes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from lite_lab.compression.binary import (
    binarize_and_bitpack,
    dequantize_vectors_int8,
    hamming_distance_matrix,
    hamming_similarity_matrix,
    hybrid_rerank_similarity_matrix,
    int8_cosine_similarity_matrix,
    quantize_vectors_int8,
)
from lite_lab.compression.mrl import truncate_and_normalize
from lite_lab.config import load_tier1_config


def test_truncate_and_normalize_enforces_unit_l2_and_bounds() -> None:
    rng = np.random.default_rng(42)
    full = rng.standard_normal((8, 768)).astype(np.float32)

    for dim in (512, 256, 128, 64):
        sliced = truncate_and_normalize(full, dim, eps=1e-12)
        assert sliced.shape == (8, dim)
        assert sliced.dtype == np.float32
        norms = np.linalg.norm(sliced, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    # Zero-vector slice must remain finite zeros (no NaN)
    zeros = np.zeros((2, 768), dtype=np.float32)
    z_out = truncate_and_normalize(zeros, 64, eps=1e-12)
    assert np.all(np.isfinite(z_out))
    assert np.allclose(z_out, 0.0)

    # 1D vector support
    one_d = truncate_and_normalize(np.array([3.0, 4.0, 100.0], dtype=np.float32), 2)
    assert one_d.shape == (2,)
    assert np.allclose(one_d, [0.6, 0.8], atol=1e-6)

    with pytest.raises(ValueError, match="target_dim"):
        truncate_and_normalize(full, 0)
    with pytest.raises(ValueError, match="target_dim"):
        truncate_and_normalize(full, 1024)


def test_tier1_config_loads_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_tier1_config(repo_root / "configs" / "tier1_mrl_int8.yaml")
    assert cfg.tier == 1
    assert cfg.mrl.dims == (512, 256, 128, 64)
    assert cfg.parity.num_probes == 100
    assert cfg.parity.fp32_min_mean_cosine == pytest.approx(0.9999)
    assert cfg.parity.fp32_min_worst_cosine == pytest.approx(0.9995)


def test_verify_parity_has_100_adversarial_probes() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "verify_parity.py"
    spec = importlib.util.spec_from_file_location("verify_parity_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    probes = mod.build_fixed_100_probes()
    assert len(probes) == 100
    assert "" in probes
    assert any(p.strip() == "" and len(p) > 0 for p in probes)
    assert any("ação" in p and "coração" in p and "exceção" in p for p in probes)
    assert any("journalctl" in p and "|" in p for p in probes)
    assert any(len(p) > 1500 for p in probes)


def test_int8_vector_quantization_preserves_cosine_and_handles_zeros() -> None:
    rng = np.random.default_rng(7)
    vecs = rng.standard_normal((16, 256)).astype(np.float32)
    vecs[0] = 0.0  # Adversarial zero vector

    q, scales = quantize_vectors_int8(vecs)
    assert q.dtype == np.int8
    assert q.shape == vecs.shape
    assert np.all(q[0] == 0)

    recon = dequantize_vectors_int8(q, scales)
    assert np.all(np.isfinite(recon))

    # Non-zero vectors should retain >0.999 cosine after symmetric INT8 quantization
    sim_i8 = int8_cosine_similarity_matrix(q[1:], q[1:])
    assert np.allclose(np.diag(sim_i8), 1.0, atol=1e-5)
    norm_orig = vecs[1:] / np.linalg.norm(vecs[1:], axis=1, keepdims=True)
    sim_fp32 = norm_orig @ norm_orig.T
    assert float(np.max(np.abs(sim_i8 - sim_fp32))) < 0.01


def test_bitpack_and_hamming_exact_against_naive_bit_count() -> None:
    rng = np.random.default_rng(123)
    queries = rng.standard_normal((5, 256)).astype(np.float32)
    corpus = rng.standard_normal((7, 256)).astype(np.float32)

    pq = binarize_and_bitpack(queries)
    pc = binarize_and_bitpack(corpus)
    assert pq.dtype == np.uint64
    assert pq.shape == (5, 4)
    assert pc.shape == (7, 4)

    dist = hamming_distance_matrix(pq, pc)
    assert dist.shape == (5, 7)

    # Verify bit-exact equality against naive boolean mismatch count
    q_bits = queries > 0.0
    c_bits = corpus > 0.0
    for i in range(5):
        for j in range(7):
            expected = int(np.sum(q_bits[i] != c_bits[j]))
            assert int(dist[i, j]) == expected

    # Self-distance must be 0 and similarity must be 1.0
    self_sim = hamming_similarity_matrix(pq, pq, dim=256)
    assert np.allclose(np.diag(self_sim), 1.0)

    with pytest.raises(ValueError, match="divisible by 64"):
        binarize_and_bitpack(np.ones((2, 100), dtype=np.float32))


def test_hybrid_rerank_respects_top_k_stage1_filter() -> None:
    rng = np.random.default_rng(99)
    queries = rng.standard_normal((3, 128)).astype(np.float32)
    corpus = rng.standard_normal((20, 128)).astype(np.float32)
    pq = binarize_and_bitpack(queries)
    pc = binarize_and_bitpack(corpus)
    qi8, _ = quantize_vectors_int8(queries)
    ci8, _ = quantize_vectors_int8(corpus)

    hybrid = hybrid_rerank_similarity_matrix(pq, pc, qi8, ci8, dim=128, top_k=5)
    assert hybrid.shape == (3, 20)
    # Exactly 5 entries per row should be rescored (> -2.0); remaining 15 filtered out (== -2.0)
    for row in hybrid:
        assert int(np.sum(row > -2.0)) == 5
        assert int(np.sum(row == -2.0)) == 15


def test_calibration_dataset_has_zero_leakage_with_benchmarks() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    bench_texts: set[str] = set()
    for jf in (repo_root / "data" / "benchmarks").glob("*.jsonl"):
        for line in jf.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            for field in ("text", "query", "text_a", "text_b"):
                if field in row:
                    bench_texts.add(str(row[field]).strip().lower())

    calib_file = repo_root / "data" / "calibration" / "calib_pt_en.jsonl"
    calib_rows = [json.loads(line) for line in calib_file.read_text(encoding="utf-8").splitlines()]
    assert len(calib_rows) == 128
    for row in calib_rows:
        assert str(row["text"]).strip().lower() not in bench_texts
