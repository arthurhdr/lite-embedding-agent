"""Static C11 exporter (.bin, .h, model_manifest.json, and 100-probe golden parity file)."""

from __future__ import annotations

import json
import struct
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lite_lab.exporters.onnx_export import sha256_file
from lite_lab.mcu.model import (
    IntegerMcuSimulator,
    QuantizedMcuWeights,
    pack_weights_to_binary,
    summarize_mcu_footprint,
    unpack_weights_from_binary,
)


def _format_c_byte_array(name: str, data: bytes, cols: int = 16) -> str:
    lines: list[str] = [
        "/* Auto-generated immutable Tier 3 MCU weight blob (do not hand-edit). */",
        "#ifndef LITE_MCU_WEIGHTS_H",
        "#define LITE_MCU_WEIGHTS_H",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        f"#define {name.upper()}_LEN ((size_t){len(data)}u)",
        "",
        f"static const uint8_t {name}[{len(data)}] = {{",
    ]
    for i in range(0, len(data), cols):
        chunk = data[i : i + cols]
        hex_vals = ", ".join(f"0x{b:02x}" for b in chunk)
        comma = "," if (i + cols) < len(data) else ""
        lines.append(f"    {hex_vals}{comma}")
    lines.extend(["};", "", "#endif /* LITE_MCU_WEIGHTS_H */", ""])
    return "\n".join(lines)


def write_golden_parity_binary(
    sim: IntegerMcuSimulator,
    probes: list[str],
    out_path: Path,
) -> dict[str, Any]:
    """Write deterministic binary fixture of 100 probes + exact int8/uint32 outputs for C tests.

    Binary format (little-endian):
      Header: magic="LGOL" (4B), num_probes (u32), dim (u32), bit_words (u32)
      For each probe:
        text_len (u32), utf8_bytes[text_len], expected_i8[dim], expected_bits[bit_words] (u32)
    """
    dim = sim.w.embedding_dim
    bit_words = (dim + 31) // 32
    buf = bytearray()
    buf.extend(struct.pack("<4sIII", b"LGOL", len(probes), dim, bit_words))

    for text in probes:
        raw = text.encode("utf-8")
        vec_i8 = sim.encode_i8(raw)
        bits = sim.encode_bits_u32(raw)
        buf.extend(struct.pack("<I", len(raw)))
        buf.extend(raw)
        buf.extend(vec_i8.tobytes())
        for w in bits:
            buf.extend(struct.pack("<I", w & 0xFFFFFFFF))

    out_path.write_bytes(bytes(buf))
    return {
        "golden_file": out_path.name,
        "num_probes": len(probes),
        "dim": dim,
        "bit_words": bit_words,
        "bytes": len(buf),
        "sha256": sha256_file(out_path),
    }


def export_mcu_bundle(
    weights: QuantizedMcuWeights,
    *,
    output_dir: Path,
    weights_bin_name: str = "lite_mcu_weights.bin",
    weights_header_name: str = "lite_mcu_weights.h",
    manifest_name: str = "model_manifest.json",
    golden_name: str = "parity_golden_100.bin",
    metrics_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export binary weights, C header, immutable manifest, and 100-probe golden parity file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    blob = pack_weights_to_binary(weights)
    # Round-trip sanity check before writing to disk
    _ = unpack_weights_from_binary(blob)

    bin_path = output_dir / weights_bin_name
    bin_path.write_bytes(blob)

    hdr_path = output_dir / weights_header_name
    hdr_path.write_text(_format_c_byte_array("lite_mcu_weights_blob", blob), encoding="utf-8")

    # Build 100 fixed control & adversarial probes from scripts/verify_parity.py
    repo_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repo_root / "scripts"))
    from verify_parity import build_fixed_100_probes

    sim = IntegerMcuSimulator(weights)
    golden_info = write_golden_parity_binary(
        sim, list(build_fixed_100_probes()), output_dir / golden_name
    )

    footprint = summarize_mcu_footprint(weights)
    manifest: dict[str, Any] = {
        "model_id": f"lite-embed-t3-mcu-{weights.embedding_dim}d-i8",
        "tier": 3,
        "base_model": "google/embeddinggemma-300m (distilled to Hash-TinyMLP INT8)",
        "license": "Apache-2.0 (runtime) / Gemma Terms of Use (teacher distillation)",
        "format": "lmcu_bin_v1",
        "model_file": weights_bin_name,
        "c_header_file": weights_header_name,
        "quantization": "int8_symmetric_integer_only",
        "max_seq_length": 512,
        "embedding_dim": weights.embedding_dim,
        "hidden_dim": weights.hidden_dim,
        "num_buckets": weights.num_buckets,
        "supports_mrl_dims": [weights.embedding_dim],
        "normalization": "integer_isqrt_l2",
        "binary_packing_supported": True,
        "zero_malloc": True,
        "zero_fpu": True,
        "footprint": footprint,
        "sha256": sha256_file(bin_path),
        "golden_parity": golden_info,
        "exported_at_utc": datetime.now(tz=UTC).isoformat(),
        "benchmark_ref": "tier3_mcu_esp32_v1",
    }
    if metrics_summary is not None:
        manifest["quality_summary"] = metrics_summary

    manifest_path = output_dir / manifest_name
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest
