#!/usr/bin/env python3
"""Consolidate official MTEB v2 quality JSONs + unified local 1T CPU resource profiles.

Generates:
  1. Structured Markdown comparison tables (`artifacts/mteb_v02/summary.md`)
  2. Publication-grade vector Pareto SVG (`docs/assets/mteb_public_pareto.svg`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MTEB_DIR = REPO_ROOT / "artifacts" / "mteb_v02"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"

FONT_STACK = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
MONO_STACK = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

# Measured zero-Python native runtime footprints from BENCHMARK.md (1T, BS=1, cgroups / ESP32)
NATIVE_RUNTIME_NOTES: dict[str, dict[str, Any]] = {
    "lite-embed-edge-v2-int4-384d": {
        "rss_mb": 40.0,
        "cold_ms": 94.1,
        "p50_ms": 15.5,
        "runtime_tag": "Rust `core-rs` (64M cap)",
    },
    "lite-embed-edge-v2-int4-256d": {
        "rss_mb": 40.0,
        "cold_ms": 94.1,
        "p50_ms": 15.5,
        "runtime_tag": "Rust `core-rs` (64M cap)",
    },
    "lite-embed-edge-v2-int4-128d": {
        "rss_mb": 40.0,
        "cold_ms": 94.1,
        "p50_ms": 15.5,
        "runtime_tag": "Rust `core-rs` (64M cap)",
    },
    "lite-embed-edge-v2-int4-64d": {
        "rss_mb": 40.0,
        "cold_ms": 94.1,
        "p50_ms": 15.5,
        "runtime_tag": "Rust `core-rs` (64M cap)",
    },
    "lite-embed-edge-v2-int8-384d": {
        "rss_mb": 49.3,
        "cold_ms": 93.6,
        "p50_ms": 8.1,
        "runtime_tag": "Rust `core-rs` (64M cap)",
    },
    "lite-embed-edge-v2-gguf-q4km-384d": {
        "rss_mb": 65.2,
        "cold_ms": 146.5,
        "p50_ms": 24.5,
        "runtime_tag": "llama.cpp server (Q4_K_M)",
    },
    "lite-embed-edge-v2-gguf-q4km-256d": {
        "rss_mb": 65.2,
        "cold_ms": 146.5,
        "p50_ms": 24.5,
        "runtime_tag": "llama.cpp server (Q4_K_M)",
    },
    "lite-embed-edge-v2-gguf-q4km-128d": {
        "rss_mb": 65.2,
        "cold_ms": 146.5,
        "p50_ms": 24.5,
        "runtime_tag": "llama.cpp server (Q4_K_M)",
    },
    "lite-embed-edge-v2-gguf-q4km-64d": {
        "rss_mb": 65.2,
        "cold_ms": 146.5,
        "p50_ms": 24.5,
        "runtime_tag": "llama.cpp server (Q4_K_M)",
    },
    "lite-embed-edge-v2-gguf-q4_0-384d": {
        "rss_mb": 70.7,
        "cold_ms": 387.8,
        "p50_ms": 18.7,
        "runtime_tag": "llama.cpp server (Q4_0)",
    },
    "lite-embed-edge-v2-gguf-q4_0-256d": {
        "rss_mb": 70.7,
        "cold_ms": 387.8,
        "p50_ms": 18.7,
        "runtime_tag": "llama.cpp server (Q4_0)",
    },
    "lite-embed-edge-v2-gguf-q4_0-128d": {
        "rss_mb": 70.7,
        "cold_ms": 387.8,
        "p50_ms": 18.7,
        "runtime_tag": "llama.cpp server (Q4_0)",
    },
    "lite-embed-edge-v2-gguf-q4_0-64d": {
        "rss_mb": 70.7,
        "cold_ms": 387.8,
        "p50_ms": 18.7,
        "runtime_tag": "llama.cpp server (Q4_0)",
    },
    "lite-embed-edge-v2-gguf-q8_0-384d": {
        "rss_mb": 71.2,
        "cold_ms": 388.6,
        "p50_ms": 22.0,
        "runtime_tag": "llama.cpp server (Q8_0)",
    },
    "lite-embed-edge-v2-gguf-q8_0-256d": {
        "rss_mb": 71.2,
        "cold_ms": 388.6,
        "p50_ms": 22.0,
        "runtime_tag": "llama.cpp server (Q8_0)",
    },
    "lite-embed-edge-v2-gguf-q8_0-128d": {
        "rss_mb": 71.2,
        "cold_ms": 388.6,
        "p50_ms": 22.0,
        "runtime_tag": "llama.cpp server (Q8_0)",
    },
    "lite-embed-edge-v2-gguf-q8_0-64d": {
        "rss_mb": 71.2,
        "cold_ms": 388.6,
        "p50_ms": 22.0,
        "runtime_tag": "llama.cpp server (Q8_0)",
    },
    "lite-embed-edge-v2-gguf-f16-384d": {
        "rss_mb": 93.7,
        "cold_ms": 352.7,
        "p50_ms": 27.4,
        "runtime_tag": "llama.cpp server (F16)",
    },
    "lite-embed-edge-v2-gguf-f16-128d": {
        "rss_mb": 93.7,
        "cold_ms": 352.7,
        "p50_ms": 27.4,
        "runtime_tag": "llama.cpp server (F16)",
    },
    "lite-embed-edge-v1-int4-128d": {
        "rss_mb": 34.7,
        "cold_ms": 83.2,
        "p50_ms": 15.7,
        "runtime_tag": "Rust `core-rs` (64M cap)",
    },
    "lite-embed-edge-v1-int4-64d": {
        "rss_mb": 34.7,
        "cold_ms": 83.2,
        "p50_ms": 15.7,
        "runtime_tag": "Rust `core-rs` (64M cap)",
    },
    "lite-embed-edge-v1-int8-128d": {
        "rss_mb": 45.6,
        "cold_ms": 84.6,
        "p50_ms": 8.1,
        "runtime_tag": "Rust `core-rs` (64M cap)",
    },
    "lite-embed-core-v1-int4-256d": {
        "rss_mb": 356.3,
        "cold_ms": 1665.0,
        "p50_ms": 63.3,
        "runtime_tag": "Rust `core-rs`",
    },
    "lite-embed-mcu-v1-64d": {
        "rss_mb": 0.0014,
        "cold_ms": 0.01,
        "p50_ms": 0.008,
        "runtime_tag": "C11 Static (1.4 KB SRAM)",
    },
}


def _extract_metrics(data: dict[str, Any]) -> dict[str, float | None]:
    t = data["tasks"]

    def _get(key: str, sub: str | None = None) -> float | None:
        if key not in t:
            return None
        if sub is not None:
            val = t[key]["subsets"].get(sub)
            return float(val) if val is not None else None
        return float(t[key]["mean_score_x100"])

    m: dict[str, float | None] = {
        "Assin2STS": _get("Assin2STS"),
        "Assin2RTE": _get("Assin2RTE"),
        "SICK-BR-STS": _get("SICK-BR-STS"),
        "Massive_por": _get("MassiveIntentClassification_por"),
        "Belebele_pt": _get("BelebeleRetrieval_por", "por_Latn-por_Latn"),
        "NanoMSMARCO_pt": _get("MultilingualNanoMSMARCORetrieval_por"),
        "Belebele_pt_en": _get("BelebeleRetrieval_por", "por_Latn-eng_Latn"),
        "Belebele_en_pt": _get("BelebeleRetrieval_por", "eng_Latn-por_Latn"),
        "SciFact": _get("SciFact"),
        "NFCorpus": _get("NFCorpus"),
        "ArguAna": _get("ArguAna"),
        "STSBenchmark": _get("STSBenchmark"),
        "Massive_eng": _get("MassiveIntentClassification_eng"),
        "Banking77": _get("Banking77Classification"),
    }

    def _avg(keys: list[str]) -> float | None:
        vals = [m[k] for k in keys if m[k] is not None]
        if len(vals) != len(keys):
            return None
        return round(sum(vals) / len(vals), 2)

    m["PT_Avg_6"] = _avg(
        [
            "Assin2STS",
            "Assin2RTE",
            "SICK-BR-STS",
            "Massive_por",
            "Belebele_pt",
            "NanoMSMARCO_pt",
        ]
    )
    m["XL_Avg_2"] = _avg(["Belebele_pt_en", "Belebele_en_pt"])
    m["BEIR_Avg_3"] = _avg(["SciFact", "NFCorpus", "ArguAna"])
    m["EN_SI_Avg_3"] = _avg(["STSBenchmark", "Massive_eng", "Banking77"])
    m["Short_Avg_7"] = _avg(
        [
            "Assin2STS",
            "Assin2RTE",
            "SICK-BR-STS",
            "Massive_por",
            "STSBenchmark",
            "Massive_eng",
            "Banking77",
        ]
    )
    all14_keys = [
        "Assin2STS",
        "Assin2RTE",
        "SICK-BR-STS",
        "Massive_por",
        "Belebele_pt",
        "NanoMSMARCO_pt",
        "Belebele_pt_en",
        "Belebele_en_pt",
        "SciFact",
        "NFCorpus",
        "ArguAna",
        "STSBenchmark",
        "Massive_eng",
        "Banking77",
    ]
    m["Overall_14"] = _avg(all14_keys)
    return m


def _fmt(v: float | None, suffix: str = "") -> str:
    if v is None:
        return "—"
    return f"{v:.2f}{suffix}"


def _fmt_res(v: float | None, decimals: int = 1) -> str:
    if v is None:
        return "—"
    return f"{v:,.{decimals}f}"


def generate_pareto_svg(records: list[dict[str, Any]], out_path: Path) -> None:
    """Plot Model Disk Size (MiB, log10 scale) vs Official MTEB v2 Overall-14 Average."""
    w, h = 960, 540
    ml, mr, mt, mb = 78, 36, 80, 82
    pw, ph = w - ml - mr, h - mt - mb

    # X axis: log10(disk_mb) from 10 MiB to 1600 MiB (1.0 to 3.22)
    x_min_log, x_max_log = 1.0, 3.25
    y_min, y_max = 50.0, 82.0

    def sx(disk_mb: float) -> float:
        lv = math.log10(max(disk_mb, 10.0))
        return ml + ((lv - x_min_log) / (x_max_log - x_min_log)) * pw

    def sy(score: float) -> float:
        return mt + (1.0 - (score - y_min) / (y_max - y_min)) * ph

    # Custom label placement (dx, dy, anchor, short_label) tuned for zero overlaps
    label_cfg: dict[str, tuple[int, int, str, str, str, int]] = {
        "lite-embed-edge-v2-gguf-q4km-384d": (
            15,
            -16,
            "start",
            "lite-embed-edge-v2 (GGUF Q4_K_M 384d)",
            "#00e5ff",
            10,
        ),
        "lite-embed-edge-v2-int4-384d": (
            15,
            5,
            "start",
            "lite-embed-edge-v2 (ONNX INT4 384d, Apache-2.0)",
            "#00e676",
            11,
        ),
        "lite-embed-edge-v2-int4-128d": (
            14,
            18,
            "start",
            "edge-v2 (INT4 128d MRL)",
            "#3fb950",
            7,
        ),
        "lite-embed-edge-v1-int4-128d": (
            14,
            0,
            "start",
            "edge-v1 (INT4 128d)",
            "#56d364",
            7,
        ),
        "lite-embed-edge-v1-int4-64d": (
            14,
            14,
            "start",
            "edge-v1 (INT4 64d)",
            "#56d364",
            6,
        ),
        "lite-embed-edge-v1-int8-128d": (
            12,
            16,
            "start",
            "edge-v1 (INT8 128d)",
            "#a371f7",
            6,
        ),
        "lite-embed-core-v1-int4-256d": (
            -14,
            -10,
            "end",
            "lite-embed-core-v1 (INT4 256d)",
            "#58a6ff",
            10,
        ),
        "base-embeddinggemma-300m": (
            -14,
            16,
            "end",
            "embeddinggemma-300m (FP32)",
            "#8b949e",
            9,
        ),
        "baseline-multilingual-e5-small": (
            12,
            -6,
            "start",
            "multilingual-e5-small",
            "#d29922",
            7,
        ),
        "baseline-granite-107m-multilingual": (
            12,
            14,
            "start",
            "granite-107m-multilingual",
            "#d29922",
            7,
        ),
        "baseline-paraphrase-multilingual-minilm": (
            10,
            4,
            "start",
            "paraphrase-mMiniLM",
            "#8b949e",
            6,
        ),
        "baseline-bge-small-en-v1-5": (
            12,
            -4,
            "start",
            "bge-small-en-v1.5 (EN)",
            "#8b949e",
            6,
        ),
        "baseline-static-similarity-mrl-multilingual": (
            -12,
            16,
            "end",
            "static-similarity-mrl (Static)",
            "#f0883e",
            6,
        ),
        "baseline-all-minilm-l6-v2": (
            -12,
            -4,
            "end",
            "all-MiniLM-L6-v2 (EN)",
            "#8b949e",
            6,
        ),
        "baseline-potion-multilingual-128m": (
            -12,
            -2,
            "end",
            "potion-multilingual-128M",
            "#f0883e",
            6,
        ),
        "baseline-snowflake-arctic-embed-xs": (
            12,
            16,
            "start",
            "snowflake-arctic-embed-xs (EN)",
            "#8b949e",
            6,
        ),
    }

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" role="img" '
        'aria-label="External Public MTEB v2 Pareto Frontier: Disk Size vs Quality">\n'
        "  <defs>\n"
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">\n'
        '      <stop offset="0%" stop-color="#0d1117"/>\n'
        '      <stop offset="100%" stop-color="#131922"/>\n'
        "    </linearGradient>\n"
        '    <filter id="glow" x="-40%" y="-40%" width="180%" height="180%">\n'
        '      <feGaussianBlur stdDeviation="3.5" result="blur"/>\n'
        '      <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>\n'
        "    </filter>\n"
        "  </defs>\n"
        f'  <rect width="{w}" height="{h}" rx="14" fill="url(#bgGrad)" '
        'stroke="#263042" stroke-width="1.5"/>\n',
        f'  <text x="{ml}" y="36" fill="#f0f6fc" font-family="{FONT_STACK}" '
        'font-size="19" font-weight="700">'
        "Public MTEB v2 Pareto Frontier: Disk Footprint vs. Bilingual Quality</text>\n",
        f'  <text x="{ml}" y="58" fill="#8b949e" font-family="{FONT_STACK}" font-size="12.5">'
        "12 Official MTEB v2 / BEIR / MASSIVE / MTEB(por) Tasks (14 Subsets, Zero Contamination) — "
        "Lower Disk &amp; Higher Score = Better</text>\n",
    ]

    # Y gridlines
    for yv in (55, 60, 65, 70, 75, 80):
        yy = sy(float(yv))
        parts.append(
            f'  <line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" '
            'stroke="#263042" stroke-width="1" stroke-dasharray="4 4"/>\n'
        )
        parts.append(
            f'  <text x="{ml - 12}" y="{yy + 4:.1f}" fill="#8b949e" text-anchor="end" '
            f'font-family="{MONO_STACK}" font-size="11">{yv}</text>\n'
        )

    # X log gridlines
    for rv, lbl in [
        (10.0, "10 MiB"),
        (20.0, "20 MiB"),
        (50.0, "50 MiB"),
        (100.0, "100 MiB"),
        (250.0, "250 MiB"),
        (500.0, "500 MiB"),
        (1200.0, "1.2 GiB"),
    ]:
        xx = sx(rv)
        parts.append(
            f'  <line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{h - mb}" '
            'stroke="#21262d" stroke-width="1"/>\n'
        )
        parts.append(
            f'  <text x="{xx:.1f}" y="{h - mb + 22}" fill="#8b949e" text-anchor="middle" '
            f'font-family="{MONO_STACK}" font-size="11">{lbl}</text>\n'
        )

    # Axes border
    parts.append(
        f'  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" '
        'fill="none" stroke="#30363d" stroke-width="1.2"/>\n'
    )

    # Axis titles
    parts.append(
        f'  <text x="{ml + pw / 2:.1f}" y="{h - 24}" fill="#c9d1d9" text-anchor="middle" '
        f'font-family="{FONT_STACK}" font-size="12.5" font-weight="600">'
        "Active Runtime Disk Footprint (MiB, Log Scale — Single Weight Format + Tokenizer)</text>\n"
    )
    parts.append(
        f'  <text x="22" y="{mt + ph / 2:.1f}" fill="#c9d1d9" text-anchor="middle" '
        f'font-family="{FONT_STACK}" font-size="12.5" font-weight="600" '
        f'transform="rotate(-90 22 {mt + ph / 2:.1f})">'
        "Official MTEB v2 Average (14 Subsets: PT + XL + BEIR + EN)</text>\n"
    )

    # Compute true Pareto frontier points (non-dominated in min disk, max overall_14)
    full_recs = [
        r for r in records if r["metrics"]["Overall_14"] is not None and r["disk_mb"] is not None
    ]
    by_disk = sorted(full_recs, key=lambda r: float(r["disk_mb"]))
    frontier: list[dict[str, Any]] = []
    best_so_far = -1.0
    for r in by_disk:
        sc = float(r["metrics"]["Overall_14"])
        if sc > best_so_far:
            frontier.append(r)
            best_so_far = sc

    if len(frontier) >= 2:
        pts_str = " ".join(
            f"{sx(float(r['disk_mb'])):.1f},{sy(float(r['metrics']['Overall_14'])):.1f}"
            for r in frontier
        )
        parts.append(
            f'  <polyline points="{pts_str}" fill="none" stroke="#3fb950" '
            'stroke-width="2.5" stroke-dasharray="7 5" opacity="0.85"/>\n'
        )

    # Plot points
    for r in full_recs:
        slug = str(r["slug"])
        if slug not in label_cfg:
            continue
        dx, dy, anchor, short_lbl, color, rad = label_cfg[slug]
        x = sx(float(r["disk_mb"]))
        y = sy(float(r["metrics"]["Overall_14"]))
        is_ours = slug.startswith("lite-embed-")
        glow = ' filter="url(#glow)"' if is_ours else ""
        stroke = "#f0f6fc" if is_ours else "#0d1117"
        sw = "2" if is_ours else "1.2"
        parts.append(
            f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{color}" '
            f'stroke="{stroke}" stroke-width="{sw}"{glow}/>\n'
        )
        fw = "700" if is_ours else "500"
        fill_txt = "#f0f6fc" if is_ours else "#c9d1d9"
        sc = float(r["metrics"]["Overall_14"])
        dk = float(r["disk_mb"])
        parts.append(
            f'  <text x="{x + dx:.1f}" y="{y + dy:.1f}" fill="{fill_txt}" '
            f'text-anchor="{anchor}" font-family="{FONT_STACK}" font-size="11.5" '
            f'font-weight="{fw}">{short_lbl} '
            f'<tspan fill="#8b949e" font-family="{MONO_STACK}" font-size="10.5">'
            f"({dk:.0f}M, {sc:.1f})</tspan></text>\n"
        )

    # Legend box (top-left, open dark region above our edge models)
    lx, ly = ml + 14, mt + 14
    parts.append(
        f'  <rect x="{lx}" y="{ly}" width="284" height="68" rx="8" '
        'fill="#0d1117" fill-opacity="0.88" stroke="#30363d" stroke-width="1"/>\n'
    )
    parts.append(
        f'  <circle cx="{lx + 16}" cy="{ly + 19}" r="5.5" fill="#3fb950" stroke="#f0f6fc" '
        'stroke-width="1.3"/>\n'
        f'  <text x="{lx + 28}" y="{ly + 23}" fill="#f0f6fc" font-family="{FONT_STACK}" '
        'font-size="11" font-weight="600">lite-embedding-agent (Ours — ONNX INT4/INT8)</text>\n'
        f'  <circle cx="{lx + 16}" cy="{ly + 39}" r="5" fill="#d29922"/>\n'
        f'  <text x="{lx + 28}" y="{ly + 43}" fill="#c9d1d9" font-family="{FONT_STACK}" '
        'font-size="11">Multilingual Transformer Baselines (FP32)</text>\n'
        f'  <circle cx="{lx + 16}" cy="{ly + 57}" r="5" fill="#f0883e"/>\n'
        f'  <text x="{lx + 28}" y="{ly + 61}" fill="#c9d1d9" font-family="{FONT_STACK}" '
        'font-size="11">Static Lookup Baselines (Model2Vec / MRL)</text>\n'
    )

    parts.append("</svg>\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(parts), encoding="utf-8")


def main() -> int:
    res_file = MTEB_DIR / "resource_profiles_local_1t.json"
    profiles: dict[str, Any] = (
        json.loads(res_file.read_text(encoding="utf-8")).get("models", {})
        if res_file.is_file()
        else {}
    )

    records: list[dict[str, Any]] = []
    for p in sorted(MTEB_DIR.glob("*.json")):
        if p.name == "resource_profiles_local_1t.json":
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        slug = str(data["slug"])
        prof = profiles.get(slug, {})
        metrics = _extract_metrics(data)
        records.append(
            {
                "slug": slug,
                "display_name": str(data["display_name"]),
                "license": str(data.get("license", "")),
                "backend": str(data.get("backend", "")),
                "disk_mb": prof.get("disk_mb"),
                "dim": prof.get("dim"),
                "py_rss_mb": prof.get("peak_rss_mb"),
                "py_cold_ms": prof.get("cold_start_median_ms"),
                "py_p50_ms": prof.get("warm_p50_ms"),
                "py_p95_ms": prof.get("warm_p95_ms"),
                "native": NATIVE_RUNTIME_NOTES.get(slug),
                "metrics": metrics,
            }
        )

    full_models = sorted(
        [r for r in records if r["metrics"]["Overall_14"] is not None],
        key=lambda r: float(r["metrics"]["Overall_14"]),
        reverse=True,
    )

    lines: list[str] = []
    lines.append("# Public External MTEB v2 Benchmark Summary\n")
    lines.append(
        "## Table 1 — Overall MTEB v2 Leaderboard & Unified Local CPU (`1T`, `BS=1`) Resources\n"
    )
    lines.append(
        "| Model | License | Dim | Disk (MiB) | Peak RSS (MiB) | Cold-Start (ms) | "
        "Warm `p50` (ms) | PT Avg (6) | XL PT↔EN (2) | EN BEIR (3) | EN STS/Intent (3) | "
        "**Overall (14)** |"
    )
    lines.append("| :--- |" + " :---: |" * 11)

    for r in full_models:
        slug = r["slug"]
        m = r["metrics"]
        is_ours = slug.startswith("lite-embed-")
        name = f"**{r['display_name']}**" if is_ours else r["display_name"]
        rss_s = _fmt_res(r["py_rss_mb"], 1)
        cold_s = _fmt_res(r["py_cold_ms"], 1)
        p50_s = _fmt_res(r["py_p50_ms"], 1)
        if r["native"]:
            n = r["native"]
            rss_s = f"**{n['rss_mb']:.1f}** *(Py: {rss_s})*"
            cold_s = f"**{n['cold_ms']:.1f}** *(Py: {cold_s})*"
            p50_s = f"**{n['p50_ms']:.1f}** *(Py: {p50_s})*"
        overall = f"**{m['Overall_14']:.2f}**" if is_ours else f"{m['Overall_14']:.2f}"
        lines.append(
            f"| {name} | `{r['license']}` | `{r['dim'] or '—'}` | "
            f"`{_fmt_res(r['disk_mb'], 1)}` | {rss_s} | {cold_s} | {p50_s} | "
            f"`{_fmt(m['PT_Avg_6'])}` | `{_fmt(m['XL_Avg_2'])}` | "
            f"`{_fmt(m['BEIR_Avg_3'])}` | `{_fmt(m['EN_SI_Avg_3'])}` | {overall} |"
        )

    lines.append("\n## Table 2 — Per-Task Granular MTEB v2 Breakdown (All 14 Subsets)\n")
    lines.append(
        "| Model | Assin2 STS | Assin2 RTE | SICK-BR | Massive PT | Belebele PT | "
        "NanoMS PT | Belebele PT→EN | Belebele EN→PT | SciFact | NFCorpus | ArguAna | "
        "STSB | Massive EN | Banking77 |"
    )
    lines.append("| :--- |" + " :---: |" * 14)
    for r in full_models:
        m = r["metrics"]
        name = (
            f"**{r['display_name']}**" if r["slug"].startswith("lite-embed-") else r["display_name"]
        )
        cols = [
            "Assin2STS",
            "Assin2RTE",
            "SICK-BR-STS",
            "Massive_por",
            "Belebele_pt",
            "NanoMSMARCO_pt",
            "Belebele_pt_en",
            "Belebele_en_pt",
            "SciFact",
            "NFCorpus",
            "ArguAna",
            "STSBenchmark",
            "Massive_eng",
            "Banking77",
        ]
        vals = " | ".join(f"`{_fmt(m[c])}`" for c in cols)
        lines.append(f"| {name} | {vals} |")

    lines.append(
        "\n## Table 3 — Short-Utterance / Intent / STS 7-Task Comparison "
        "(Including Tier 3 ESP32 `537 KB`)\n"
    )
    lines.append(
        "| Model | Disk (MiB) | Peak RAM (MiB) | Warm `p50` (ms) | Assin2 STS | Assin2 RTE | "
        "SICK-BR | Massive PT | STSB | Massive EN | Banking77 | **Short-7 Avg** |"
    )
    lines.append("| :--- |" + " :---: |" * 11)
    short_models = sorted(
        [r for r in records if r["metrics"]["Short_Avg_7"] is not None],
        key=lambda r: float(r["metrics"]["Short_Avg_7"]),
        reverse=True,
    )
    for r in short_models:
        m = r["metrics"]
        is_ours = r["slug"].startswith("lite-embed-")
        name = f"**{r['display_name']}**" if is_ours else r["display_name"]
        dk = (
            f"{r['disk_mb']:.3f}"
            if (r["disk_mb"] is not None and r["disk_mb"] < 1.0)
            else _fmt_res(r["disk_mb"], 1)
        )
        if r["native"]:
            n = r["native"]
            ram_s = f"`{n['rss_mb']:.4f}`" if n["rss_mb"] < 0.1 else f"`{n['rss_mb']:.1f}`"
            p50_s = f"`{n['p50_ms']:.3f}`" if n["p50_ms"] < 0.1 else f"`{n['p50_ms']:.1f}`"
        else:
            ram_s = f"`{_fmt_res(r['py_rss_mb'], 1)}`"
            p50_s = f"`{_fmt_res(r['py_p50_ms'], 1)}`"
        lines.append(
            f"| {name} | `{dk}` | {ram_s} | {p50_s} | "
            f"`{_fmt(m['Assin2STS'])}` | `{_fmt(m['Assin2RTE'])}` | `{_fmt(m['SICK-BR-STS'])}` | "
            f"`{_fmt(m['Massive_por'])}` | `{_fmt(m['STSBenchmark'])}` | "
            f"`{_fmt(m['Massive_eng'])}` | `{_fmt(m['Banking77'])}` | "
            f"**{m['Short_Avg_7']:.2f}** |"
        )

    out_md = MTEB_DIR / "summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    svg_out = ASSETS_DIR / "mteb_public_pareto.svg"
    if profiles:
        generate_pareto_svg(records, svg_out)
        print(f"Generated {svg_out}")
    print(f"Generated {out_md} ({len(records)} models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
