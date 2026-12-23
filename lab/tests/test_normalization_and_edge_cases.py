"""Adversarial & numerical edge-case tests (Papel D — QA Auditor)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lite_lab.baseline.gemma_loader import l2_normalize_vectors
from lite_lab.config import load_baseline_config
from lite_lab.eval.profiler import read_process_peak_rss_mb


def test_l2_normalize_zero_and_tiny_vectors_never_nan() -> None:
    adversarial = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1e-20, -1e-20, 0.0, 0.0],
            [3.0, 4.0, 0.0, 0.0],
            [-1e6, 1e6, -1e6, 1e6],
        ],
        dtype=np.float32,
    )
    out = l2_normalize_vectors(adversarial, eps=1e-12)
    assert out.shape == adversarial.shape
    assert np.all(np.isfinite(out))
    assert np.allclose(out[0], 0.0)
    assert np.linalg.norm(out[2]) == pytest.approx(1.0, abs=1e-6)
    assert np.linalg.norm(out[3]) == pytest.approx(1.0, abs=1e-6)


def test_l2_normalize_1d_and_invalid_ndim() -> None:
    vec_1d = np.array([3.0, 4.0], dtype=np.float32)
    norm_1d = l2_normalize_vectors(vec_1d)
    assert norm_1d.shape == (2,)
    assert np.allclose(norm_1d, [0.6, 0.8], atol=1e-6)

    with pytest.raises(ValueError, match="Expected 1D or 2D"):
        l2_normalize_vectors(np.zeros((2, 2, 2), dtype=np.float32))


def test_baseline_config_loads_without_magic_numbers() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_baseline_config(repo_root / "configs" / "baseline_gemma.yaml")
    assert cfg.experiment_id == "BASE-00"
    assert cfg.model.model_id == "google/embeddinggemma-300m"
    assert cfg.model.dtype == "float32"
    assert cfg.model.l2_eps == pytest.approx(1e-12)
    assert cfg.runtime.batch_size_interactive == 1
    assert cfg.runtime.warmup_runs == 10


def test_peak_rss_probe_returns_positive_mib() -> None:
    rss_mb = read_process_peak_rss_mb()
    assert rss_mb > 1.0
    assert np.isfinite(rss_mb)
