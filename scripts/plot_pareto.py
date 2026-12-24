#!/usr/bin/env python3
"""Generate publication-grade, deterministic SVG charts from measured BENCHMARK.md results.

Uses Python standard library only (zero matplotlib/cairo bloat) and writes crisp vector SVGs
for GitHub README.md, Hugging Face Model Cards, and the Technical Report (`docs/assets/`).
"""

from __future__ import annotations

import math
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"

FONT_STACK = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
MONO_STACK = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"


def _svg_header(width: int, height: int, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{title}">\n'
        "  <defs>\n"
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">\n'
        '      <stop offset="0%" stop-color="#0d1117"/>\n'
        '      <stop offset="100%" stop-color="#131922"/>\n'
        "    </linearGradient>\n"
        '    <filter id="glow" x="-30%" y="-30%" width="160%" height="160%">\n'
        '      <feGaussianBlur stdDeviation="3" result="blur"/>\n'
        '      <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>\n'
        "    </filter>\n"
        "  </defs>\n"
        f'  <rect width="{width}" height="{height}" rx="14" fill="url(#bgGrad)" '
        'stroke="#263042" stroke-width="1.5"/>\n'
    )


def generate_pareto_ram_quality_svg(out_path: Path) -> None:
    """Plot Peak RAM (MB, log10 scale, 6 orders of magnitude) vs Quality Retention (%)."""
    w, h = 920, 500
    ml, mr, mt, mb = 84, 42, 76, 78
    pw, ph = w - ml - mr, h - mt - mb

    # X axis: log10(RAM MB) from 0.001 MB (1 KB) to 3000 MB (3 GB)
    x_min_log, x_max_log = -3.0, 3.5
    # Y axis: Quality Retention (%) from 70% to 103%
    y_min, y_max = 70.0, 103.0

    def sx(ram_mb: float) -> float:
        lv = math.log10(max(ram_mb, 1e-4))
        return ml + ((lv - x_min_log) / (x_max_log - x_min_log)) * pw

    def sy(q_pct: float) -> float:
        return mt + (1.0 - (q_pct - y_min) / (y_max - y_min)) * ph

    # Official measured points from BENCHMARK.md
    # (label, sublabel, ram_mb, retention_pct, disk_mb, color, radius, dx, dy, anchor)
    points = [
        (
            "BASE-00 (PyTorch FP32)",
            "1,211 MiB disk | 1,640 MiB RAM | 128 ms",
            1639.5,
            100.0,
            1210.8,
            "#8b949e",
            20,
            -14,
            -26,
            "end",
        ),
        (
            "T1-RS-I4-256 (Rust Tier 1)",
            "240 MiB disk | 356 MiB RAM | 98.59%",
            356.3,
            98.59,
            240.4,
            "#58a6ff",
            15,
            -18,
            26,
            "end",
        ),
        (
            "T2-RS-I8-128-V3 (Rust Speed)",
            "26.2 MiB | 45.6 MiB RAM | 8.1 ms p50",
            45.64,
            92.99,
            26.16,
            "#a371f7",
            11,
            16,
            24,
            "start",
        ),
        (
            "T2-RS-I4-128-V3 (Edge Winner)",
            "17.2 MiB | 34.7 MiB RAM (64M cap) | 93.82% comp / 98.1% R@5",
            34.71,
            93.82,
            17.2,
            "#3fb950",
            13,
            16,
            -14,
            "start",
        ),
        (
            "T3-MCU-64 (ESP32 C11)",
            "537 KB Flash | 1.4 KB SRAM | 8.2 µs | 80.9% IOT R@5",
            0.0014,
            80.90,
            0.52,
            "#f0883e",
            10,
            15,
            -8,
            "start",
        ),
    ]

    parts = [_svg_header(w, h, "Pareto Frontier: Peak RAM vs Quality Retention across 3 Tiers")]
    # Title & subtitle
    parts.append(
        f'  <text x="{ml}" y="36" fill="#f0f6fc" font-family="{FONT_STACK}" '
        'font-size="19" font-weight="700">'
        "Pareto Frontier: Peak RAM (Log Scale) vs. Quality Retention</text>\n"
    )
    parts.append(
        f'  <text x="{ml}" y="58" fill="#8b949e" font-family="{FONT_STACK}" font-size="12.5">'
        "Measured across 4 orders of magnitude (Docker cgroups zero-swap for Tiers 1–2; "
        "static SRAM arena for Tier 3 ESP32)</text>\n"
    )

    # Horizontal gridlines (Y)
    for yv in (75, 80, 85, 90, 95, 100):
        yy = sy(float(yv))
        dash = ' stroke-dasharray="4 4"' if yv != 100 else ""
        stroke = "#30363d" if yv != 100 else "#484f58"
        parts.append(
            f'  <line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" '
            f'stroke="{stroke}" stroke-width="1"{dash}/>\n'
        )
        parts.append(
            f'  <text x="{ml - 12}" y="{yy + 4:.1f}" fill="#8b949e" text-anchor="end" '
            f'font-family="{MONO_STACK}" font-size="11">{yv}%</text>\n'
        )

    # Vertical gridlines (X log ticks)
    x_ticks = [
        (0.001, "1 KB"),
        (0.01, "10 KB"),
        (0.1, "100 KB"),
        (1.0, "1 MB"),
        (10.0, "10 MB"),
        (100.0, "100 MB"),
        (1000.0, "1 GB"),
    ]
    for rv, lbl in x_ticks:
        xx = sx(rv)
        parts.append(
            f'  <line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{h - mb}" '
            'stroke="#21262d" stroke-width="1"/>\n'
        )
        parts.append(
            f'  <text x="{xx:.1f}" y="{h - mb + 22}" fill="#8b949e" text-anchor="middle" '
            f'font-family="{MONO_STACK}" font-size="11">{lbl}</text>\n'
        )

    # Shaded hardware zones
    z_mcu_r = sx(0.35)
    parts.append(
        f'  <rect x="{ml}" y="{mt}" width="{z_mcu_r - ml:.1f}" height="{ph}" '
        'fill="#f0883e" fill-opacity="0.06"/>\n'
    )
    parts.append(
        f'  <text x="{ml + 8}" y="{mt + 18}" fill="#f0883e" font-family="{FONT_STACK}" '
        'font-size="10.5" font-weight="600">ESP32 SRAM (&lt;350 KB)</text>\n'
    )

    z_edge_l, z_edge_r = sx(10.0), sx(128.0)
    parts.append(
        f'  <rect x="{z_edge_l:.1f}" y="{mt}" width="{z_edge_r - z_edge_l:.1f}" height="{ph}" '
        'fill="#3fb950" fill-opacity="0.06"/>\n'
    )
    parts.append(
        f'  <text x="{z_edge_l + 6:.1f}" y="{mt + 18}" fill="#3fb950" font-family="{FONT_STACK}" '
        'font-size="10.5" font-weight="600">Edge 64–128 MB</text>\n'
    )

    # Pareto frontier polyline (MCU -> T2-I4 -> T1-I4 -> BASE-00)
    pareto_pts = [
        (0.0014, 80.90),
        (34.71, 93.82),
        (356.3, 98.59),
        (1639.5, 100.0),
    ]
    p_str = " ".join(f"{sx(r):.1f},{sy(q):.1f}" for r, q in pareto_pts)
    parts.append(
        f'  <polyline points="{p_str}" fill="none" stroke="#3fb950" stroke-width="2.2" '
        'stroke-dasharray="6 4" opacity="0.8"/>\n'
    )

    # Plot data points + crisp callouts
    for label, sub, ram_mb, q_pct, _disk, color, rad, dx, dy, anchor in points:
        cx, cy = sx(ram_mb), sy(q_pct)
        parts.append(
            f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{color}" '
            'fill-opacity="0.25" stroke="' + color + '" stroke-width="2.2" filter="url(#glow)"/>\n'
        )
        parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="{color}"/>\n')
        tx, ty = cx + dx, cy + dy
        parts.append(
            f'  <text x="{tx:.1f}" y="{ty:.1f}" fill="#f0f6fc" text-anchor="{anchor}" '
            f'font-family="{FONT_STACK}" font-size="12" font-weight="700">{label}</text>\n'
        )
        parts.append(
            f'  <text x="{tx:.1f}" y="{ty + 15:.1f}" fill="#9da7b3" text-anchor="{anchor}" '
            f'font-family="{MONO_STACK}" font-size="10.2">{sub}</text>\n'
        )

    # Axis titles
    parts.append(
        f'  <text x="{ml + pw / 2:.1f}" y="{h - 20}" fill="#c9d1d9" text-anchor="middle" '
        f'font-family="{FONT_STACK}" font-size="12.5" font-weight="600">'
        "Peak Memory Footprint — RAM / Static SRAM (Log Scale, Lower is Better → Left)</text>\n"
    )
    parts.append(
        f'  <text x="24" y="{mt + ph / 2:.1f}" fill="#c9d1d9" text-anchor="middle" '
        f'font-family="{FONT_STACK}" font-size="12.5" font-weight="600" '
        f'transform="rotate(-90 24 {mt + ph / 2:.1f})">'
        "Quality Retention vs. BASE-00 (%)</text>\n"
    )
    parts.append("</svg>\n")
    out_path.write_text("".join(parts), encoding="utf-8")


def generate_coldstart_latency_svg(out_path: Path) -> None:
    """Plot Cold-Start & Warm Latency (BS=1, 1T) on log scale showing 262k -> 10k tokenizer win."""
    w, h = 920, 420
    ml, mr, mt = 240, 120, 74
    pw = w - ml - mr

    rows = [
        ("BASE-00 (PyTorch 300M)", 7911.4, 128.3, "#8b949e"),
        ("T1-RS-I4-256 (Rust 262k tok)", 1496.6, 90.9, "#58a6ff"),
        ("T2-RS-I4-128-V3 (Rust 10k tok)", 83.2, 15.7, "#3fb950"),
        ("T2-RS-I8-128-V3 (Rust Speed)", 84.6, 8.1, "#a371f7"),
        ("T3-MCU-64 (C11 Static ESP32*)", 0.01, 0.0082, "#f0883e"),
    ]

    # Log10 mapping from 0.005 ms to 15000 ms
    lo, hi = math.log10(0.005), math.log10(15000.0)

    def bw(ms: float) -> float:
        lv = math.log10(max(ms, 0.005))
        return max(4.0, ((lv - lo) / (hi - lo)) * pw)

    parts = [_svg_header(w, h, "Cold-Start and Warm Latency Reduction across Tiers")]
    parts.append(
        f'  <text x="32" y="36" fill="#f0f6fc" font-family="{FONT_STACK}" '
        'font-size="18.5" font-weight="700">'
        "Cold-Start &amp; Warm Inference Latency (1 Thread, BS=1, Log Scale)</text>\n"
    )
    parts.append(
        f'  <text x="32" y="56" fill="#8b949e" font-family="{FONT_STACK}" font-size="12">'
        "Pruning Gemma's 262k BPE (33.5 MB, 1,576 ms load) → 10.2k Unigram (0.63 MB, 11.0 ms load) "
        "slashed cold-start by 18× in Rust (*host -O3)</text>\n"
    )

    row_h = 56
    for idx, (name, cold_ms, warm_ms, color) in enumerate(rows):
        y0 = mt + idx * row_h + 6
        parts.append(
            f'  <text x="{ml - 14}" y="{y0 + 23}" fill="#e6edf3" text-anchor="end" '
            f'font-family="{FONT_STACK}" font-size="12" font-weight="600">{name}</text>\n'
        )
        # Cold start bar (top half)
        cw = bw(cold_ms)
        parts.append(
            f'  <rect x="{ml}" y="{y0}" width="{cw:.1f}" height="16" rx="4" '
            f'fill="{color}" fill-opacity="0.38" stroke="{color}" stroke-width="1"/>\n'
        )
        c_lbl = f"{cold_ms:,.1f} ms" if cold_ms >= 0.1 else "< 0.01 ms"
        parts.append(
            f'  <text x="{ml + cw + 8:.1f}" y="{y0 + 12}" fill="#c9d1d9" '
            f'font-family="{MONO_STACK}" font-size="10.5">cold: {c_lbl}</text>\n'
        )
        # Warm p50 bar (bottom half)
        ww = bw(warm_ms)
        parts.append(
            f'  <rect x="{ml}" y="{y0 + 20}" width="{ww:.1f}" height="16" rx="4" '
            f'fill="{color}" fill-opacity="0.92"/>\n'
        )
        w_lbl = f"{warm_ms:,.1f} ms" if warm_ms >= 0.1 else f"{warm_ms * 1000:.1f} µs"
        parts.append(
            f'  <text x="{ml + ww + 8:.1f}" y="{y0 + 32}" fill="#f0f6fc" '
            f'font-family="{MONO_STACK}" font-size="10.5" font-weight="700">p50: {w_lbl}</text>\n'
        )

    # Legend
    ly = h - 22
    parts.append(
        f'  <rect x="{ml}" y="{ly - 10}" width="14" height="10" rx="2" '
        'fill="#58a6ff" fill-opacity="0.38" stroke="#58a6ff"/>\n'
    )
    parts.append(
        f'  <text x="{ml + 20}" y="{ly - 1}" fill="#8b949e" font-family="{FONT_STACK}" '
        'font-size="11">Cold-Start (process load + tokenizer + ORT + 1st inference)</text>\n'
    )
    parts.append(
        f'  <rect x="{ml + 350}" y="{ly - 10}" width="14" height="10" rx="2" fill="#58a6ff"/>\n'
    )
    parts.append(
        f'  <text x="{ml + 370}" y="{ly - 1}" fill="#8b949e" font-family="{FONT_STACK}" '
        'font-size="11">Warm Latency p50 (BS=1, 1 Thread)</text>\n'
    )
    parts.append("</svg>\n")
    out_path.write_text("".join(parts), encoding="utf-8")


def generate_distillation_ablation_svg(out_path: Path) -> None:
    """Plot Tier 2 scientific ablation progression from negative CPU run to 1M-pair v3 winner."""
    w, h = 920, 420
    ml, mr, mt, mb = 72, 36, 74, 92
    pw, ph = w - ml - mr, h - mt - mb

    stages = [
        ("T2-CPU\nGemma 4L SVD256\n12.7k (Rejected)", 45.25, 53.6, "#f85149"),
        ("T2-A (L4)\nGemma 4L SVD384\n155k (Rejected)", 76.98, 86.1, "#d29922"),
        ("T2-B v1 (L4)\nE5 8L 16k\n155k pairs", 88.27, 92.7, "#58a6ff"),
        ("T2-B v2 (L4)\nE5 12L 8k + Proc.\n155k pairs", 91.58, 95.70, "#a371f7"),
        ("T2-B v3 (T4)\nE5 12L 10k + Proc.\n1.0M pairs (17.2 MiB)", 93.82, 98.07, "#3fb950"),
    ]

    def sy(pct: float) -> float:
        return mt + (1.0 - (pct - 30.0) / 74.0) * ph

    parts = [_svg_header(w, h, "Tier 2 Distillation Ablation Progression")]
    parts.append(
        f'  <text x="{ml}" y="36" fill="#f0f6fc" font-family="{FONT_STACK}" '
        'font-size="18.5" font-weight="700">'
        "Tier 2 Knowledge Distillation Ablation: Architecture × Init × Scale</text>\n"
    )
    parts.append(
        f'  <text x="{ml}" y="56" fill="#8b949e" font-family="{FONT_STACK}" font-size="12">'
        "Every variable isolated and verified against BASE-00 (300M) on the 720-sample bilingual "
        "suite (zero leakage)</text>\n"
    )

    for yv in (40, 55, 70, 85, 90, 95, 100):
        yy = sy(float(yv))
        is_gate = yv == 90
        stroke = "#3fb950" if is_gate else "#21262d"
        dash = ' stroke-dasharray="5 4"' if is_gate else ""
        parts.append(
            f'  <line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" '
            f'stroke="{stroke}" stroke-width="{1.3 if is_gate else 1}"{dash} opacity="0.8"/>\n'
        )
        parts.append(
            f'  <text x="{ml - 10}" y="{yy + 4:.1f}" fill="{"#3fb950" if is_gate else "#8b949e"}" '
            f'text-anchor="end" font-family="{MONO_STACK}" font-size="10.5">{yv}%</text>\n'
        )

    slot = pw / len(stages)
    for i, (lbl, comp, r5, color) in enumerate(stages):
        cx = ml + slot * (i + 0.5)
        bw = 42.0
        # Composite bar (left)
        yc = sy(comp)
        hc = sy(30.0) - yc
        parts.append(
            f'  <rect x="{cx - bw - 3:.1f}" y="{yc:.1f}" width="{bw:.1f}" height="{hc:.1f}" '
            f'rx="5" fill="{color}" fill-opacity="0.90"/>\n'
        )
        parts.append(
            f'  <text x="{cx - bw / 2 - 3:.1f}" y="{yc - 7:.1f}" fill="#f0f6fc" '
            f'text-anchor="middle" font-family="{MONO_STACK}" font-size="10.5" font-weight="700">'
            f"{comp:.1f}%</text>\n"
        )
        # Mean R@5 bar (right)
        yr = sy(r5)
        hr = sy(30.0) - yr
        parts.append(
            f'  <rect x="{cx + 3:.1f}" y="{yr:.1f}" width="{bw:.1f}" height="{hr:.1f}" '
            f'rx="5" fill="{color}" fill-opacity="0.35" stroke="{color}" stroke-width="1.4"/>\n'
        )
        parts.append(
            f'  <text x="{cx + bw / 2 + 3:.1f}" y="{yr - 7:.1f}" fill="#c9d1d9" '
            f'text-anchor="middle" font-family="{MONO_STACK}" font-size="10.5">'
            f"{r5:.1f}%</text>\n"
        )
        # Multi-line x-axis label
        for li, line in enumerate(lbl.split("\n")):
            parts.append(
                f'  <text x="{cx:.1f}" y="{h - mb + 22 + li * 15}" '
                f'fill="{"#f0f6fc" if li == 0 else "#8b949e"}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="{"11.5" if li == 0 else "10.2"}" '
                f'font-weight="{"700" if li == 0 else "400"}">{line}</text>\n'
            )

    # Mini legend top-left
    parts.append(
        f'  <rect x="{ml + 10}" y="{mt + 6}" width="12" height="10" rx="2" fill="#3fb950"/>\n'
    )
    parts.append(
        f'  <text x="{ml + 28}" y="{mt + 15}" fill="#c9d1d9" font-family="{FONT_STACK}" '
        'font-size="11">Composite Retention (4 domains)</text>\n'
    )
    parts.append(
        f'  <rect x="{ml + 220}" y="{mt + 6}" width="12" height="10" rx="2" '
        'fill="#3fb950" fill-opacity="0.35" stroke="#3fb950"/>\n'
    )
    parts.append(
        f'  <text x="{ml + 238}" y="{mt + 15}" fill="#c9d1d9" font-family="{FONT_STACK}" '
        'font-size="11">Mean Recall@5 Retention</text>\n'
    )
    parts.append("</svg>\n")
    out_path.write_text("".join(parts), encoding="utf-8")


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    generate_pareto_ram_quality_svg(ASSETS_DIR / "pareto_ram_quality.svg")
    generate_coldstart_latency_svg(ASSETS_DIR / "coldstart_latency_breakdown.svg")
    generate_distillation_ablation_svg(ASSETS_DIR / "distillation_ablation.svg")
    print(f"Generated 3 SVG charts in {ASSETS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
