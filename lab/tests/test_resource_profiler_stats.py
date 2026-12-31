"""Unit tests for latency dispersion & metadata helpers in public_resource_profiler."""

from __future__ import annotations

from lite_lab.eval.public_resource_profiler import _read_cpu_metadata, _summarize_latencies


def test_summarize_latencies_basic_stats() -> None:
    vals = [10.0, 12.0, 14.0, 16.0, 18.0]
    res = _summarize_latencies(vals)
    assert res["p50_ms"] == 14.0
    assert res["mean_ms"] == 14.0
    assert res["min_ms"] == 10.0
    assert res["max_ms"] == 18.0
    assert res["iqr_ms"] == 4.0
    assert res["std_ms"] > 3.1 and res["std_ms"] < 3.2
    assert res["p95_ms"] >= res["p50_ms"]


def test_summarize_latencies_edge_cases() -> None:
    empty = _summarize_latencies([])
    assert empty["p50_ms"] == 0.0
    assert empty["std_ms"] == 0.0

    single = _summarize_latencies([21.5])
    assert single["p50_ms"] == 21.5
    assert single["min_ms"] == 21.5
    assert single["max_ms"] == 21.5
    assert single["std_ms"] == 0.0
    assert single["iqr_ms"] == 0.0


def test_read_cpu_metadata_keys() -> None:
    meta = _read_cpu_metadata()
    assert "cpu_model" in meta
    assert "scaling_governor" in meta
    assert isinstance(meta["cpu_model"], str) and len(meta["cpu_model"]) > 0
    assert isinstance(meta["scaling_governor"], str) and len(meta["scaling_governor"]) > 0
