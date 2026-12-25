"""Unit, adversarial, and 100-probe bit-exact CLI parity tests for Python `lite_embed` (PyO3)."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import pytest
from lite_embed import LiteEmbedder, RouteHit, cosine_similarity, list_models

REPO_ROOT = Path(__file__).resolve().parents[3]
EDGE_INT4_DIR = REPO_ROOT / "artifacts" / "models" / "tier2_v3_int4"
CORE_RS_BIN = REPO_ROOT / "runtime" / "core-rs" / "target" / "release" / "lite-embed"


def _detect_ort_lib() -> str | None:
    if os.environ.get("ORT_DYLIB_PATH"):
        return os.environ["ORT_DYLIB_PATH"]
    pattern = "lib/python*/site-packages/onnxruntime/capi/libonnxruntime.so.*"
    cands = sorted((REPO_ROOT / "lab" / ".venv").glob(pattern))
    for p in cands:
        if "providers" not in p.name:
            return str(p)
    return None


def test_list_models_and_cosine_helper_without_model_weights() -> None:
    info = list_models()
    assert "cache_root" in info
    names = {m["name"] for m in info["models"]}
    assert {"edge-int4", "edge-int8", "core-int4", "core-int8"}.issubset(names)

    assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0, abs_tol=1e-6)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, abs_tol=1e-6)
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])


@pytest.mark.skipif(not EDGE_INT4_DIR.is_dir(), reason="Local tier2_v3_int4 artifact not present")
def test_encode_adversarial_similarity_and_routing() -> None:
    ort_lib = _detect_ort_lib()
    emb = LiteEmbedder.from_dir(EDGE_INT4_DIR, threads=1, ort_lib=ort_lib)
    assert emb.tier == 2
    assert emb.embedding_dim == 128

    # Single string & batch f32 / i8 / bits
    v_single = emb.encode("apagar as luzes do escritório agora", dim=128)
    assert len(v_single) == 128
    assert math.isclose(sum(x * x for x in v_single), 1.0, abs_tol=1e-4)

    v_64 = emb.encode("apagar as luzes do escritório agora", dim=64, dtype="i8")
    assert len(v_64) == 64
    assert all(-127 <= x <= 127 for x in v_64)

    v_bits = emb.encode("apagar as luzes do escritório agora", dim=128, dtype="bits")
    assert len(v_bits) == 2

    # Adversarial inputs: empty string, spaces, heavy PT-BR UTF-8, long text
    adv = ["", "   ", "ação, coração, exceção — café & crachá!", "palavra " * 400]
    adv_vecs = emb.encode(adv, dim=128)
    assert len(adv_vecs) == 4
    assert all(len(v) == 128 and all(math.isfinite(x) for x in v) for v in adv_vecs)

    with pytest.raises(ValueError):
        emb.encode("x", dim=512)
    with pytest.raises(ValueError):
        emb.encode("x", dtype="fp16")  # type: ignore[arg-type]

    # Cross-lingual similarity (PT-BR query -> EN target vs unrelated)
    sim_pos = emb.similarity("apagar as luzes do escritório", "Turn off the home office lights")
    sim_neg = emb.similarity("apagar as luzes do escritório", "List running Docker containers")
    assert sim_pos > sim_neg + 0.15

    # Semantic routing
    hits = emb.route(
        "apagar as luzes do escritório agora",
        intents={
            "office_lights_off": "Turn off the home office lights",
            "office_lights_on": "Turn on the home office lights",
            "docker_ps": "List running Docker containers",
        },
        top_k=2,
    )
    assert len(hits) == 2
    assert isinstance(hits[0], RouteHit)
    assert hits[0].id == "office_lights_off"
    assert hits[0].score > hits[1].score


@pytest.mark.skipif(
    not (EDGE_INT4_DIR.is_dir() and CORE_RS_BIN.is_file()),
    reason="Requires local tier2_v3_int4 artifact and compiled core-rs binary",
)
def test_100_probe_bit_exact_parity_against_rust_cli() -> None:
    ort_lib = _detect_ort_lib()
    probes = [
        f"ação coração exceção comando {i}: apagar luzes ou listar /var/log/app-{i}.log"
        for i in range(96)
    ] + ["", "   ", "Turn off all ceiling lights immediately", "a " * 300]
    assert len(probes) == 100

    env = dict(os.environ)
    if ort_lib:
        env["ORT_DYLIB_PATH"] = ort_lib

    cli_f32 = json.loads(
        subprocess.check_output(
            [
                str(CORE_RS_BIN),
                "encode",
                "--model-dir",
                str(EDGE_INT4_DIR),
                "--dim",
                "128",
                "--format",
                "f32",
                "--stdin-json",
            ],
            input=json.dumps(probes).encode("utf-8"),
            env=env,
        ).decode("utf-8")
    )["vectors"]

    cli_i8 = json.loads(
        subprocess.check_output(
            [
                str(CORE_RS_BIN),
                "encode",
                "--model-dir",
                str(EDGE_INT4_DIR),
                "--dim",
                "128",
                "--format",
                "i8",
                "--stdin-json",
            ],
            input=json.dumps(probes).encode("utf-8"),
            env=env,
        ).decode("utf-8")
    )["vectors"]

    emb = LiteEmbedder.from_dir(EDGE_INT4_DIR, threads=1, ort_lib=ort_lib)
    py_f32 = emb.encode(probes, dim=128, dtype="f32", batch_size=1)
    py_i8 = emb.encode(probes, dim=128, dtype="i8", batch_size=1)

    cosines = [
        sum(a * b for a, b in zip(v1, v2, strict=True))
        for v1, v2 in zip(cli_f32, py_f32, strict=True)
    ]
    max_i8_diff = max(
        abs(a - b)
        for v1, v2 in zip(cli_i8, py_i8, strict=True)
        for a, b in zip(v1, v2, strict=True)
    )
    assert min(cosines) >= 0.9999999
    assert max_i8_diff == 0
