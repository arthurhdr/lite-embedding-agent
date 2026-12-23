"""PTQ pipelines for Tier 1 ONNX models (INT8 Dynamic, INT8 Static QDQ, INT4 Weight-Only)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)
from transformers import AutoTokenizer

from lite_lab.config import Tier1Config, load_tier1_config
from lite_lab.exporters.onnx_export import (
    TOKENIZER_ASSETS,
    compute_bundle_disk_bytes,
    sha256_file,
)


def _copy_dir_assets(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    for filename in TOKENIZER_ASSETS:
        src = src_dir / filename
        dst = dst_dir / filename
        if src.is_file():
            if dst.exists():
                dst.unlink()
            shutil.copyfile(src, dst)
            copied.append(filename)
    return copied


def _write_quantized_manifest(
    *,
    src_manifest: dict[str, Any],
    output_dir: Path,
    model_id: str,
    quantization_label: str,
    model_filename: str,
    copied_assets: list[str],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    onnx_path = output_dir / model_filename
    external_data_files = sorted(
        p.name for p in output_dir.glob(f"{onnx_path.name}.*") if p.is_file()
    )
    external_hashes = {name: sha256_file(output_dir / name) for name in external_data_files}
    model_sha256 = sha256_file(onnx_path)
    total_disk_bytes = compute_bundle_disk_bytes(output_dir)

    manifest: dict[str, Any] = {
        "model_id": model_id,
        "tier": src_manifest["tier"],
        "base_model": src_manifest["base_model"],
        "license": src_manifest["license"],
        "format": "onnx",
        "model_file": model_filename,
        "external_data_files": external_data_files,
        "quantization": quantization_label,
        "opset_version": src_manifest["opset_version"],
        "max_seq_length": src_manifest["max_seq_length"],
        "embedding_dim": src_manifest["embedding_dim"],
        "supports_mrl_dims": src_manifest["supports_mrl_dims"],
        "normalization": src_manifest["normalization"],
        "l2_eps": src_manifest["l2_eps"],
        "binary_packing_supported": True,
        "tokenizer_assets": copied_assets,
        "source_fp32_sha256": src_manifest["sha256"],
        "sha256": model_sha256,
        "external_data_sha256": external_hashes,
        "total_disk_bytes": total_disk_bytes,
        "total_disk_mb": round(total_disk_bytes / (1024.0 * 1024.0), 2),
        "exported_at_utc": datetime.now(tz=UTC).isoformat(),
        "benchmark_ref": f"tier1_{quantization_label}_v1",
    }
    if extra_meta:
        manifest["quantization_details"] = extra_meta

    manifest_path = output_dir / "model_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _load_fp32_source(cfg: Tier1Config) -> tuple[Path, Path, dict[str, Any]]:
    fp32_dir = cfg.repo_root / cfg.onnx_export.output_dir
    fp32_model = fp32_dir / cfg.onnx_export.model_filename
    manifest_path = fp32_dir / cfg.onnx_export.manifest_filename
    if not fp32_model.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Exported FP32 ONNX model/manifest not found in {fp32_dir}. Run onnx_export first."
        )
    src_manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    return fp32_dir, fp32_model, src_manifest


def _clean_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("model.onnx*"):
        stale.unlink()


def _convert_to_external_data_mmap(model_path: Path) -> None:
    """Split protobuf graph from raw weight tensor blob so ORT can mmap weights cleanly."""
    model = onnx.load(str(model_path))
    data_filename = f"{model_path.name}.data"
    data_path = model_path.parent / data_filename
    if data_path.exists():
        data_path.unlink()
    onnx.save_model(
        model,
        str(model_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_filename,
        size_threshold=1024,
    )


def quantize_onnx_int8_dynamic(cfg: Tier1Config) -> dict[str, Any]:
    """Apply ORT dynamic INT8 quantization (MatMul + Gather) -> single portable ONNX file."""
    fp32_dir, fp32_model, src_manifest = _load_fp32_source(cfg)
    qcfg = cfg.quantization.int8_dynamic
    out_dir = cfg.repo_root / qcfg.output_dir
    _clean_output_dir(out_dir)

    out_model = out_dir / cfg.onnx_export.model_filename
    print(
        f"[lite-lab/quantize] Running INT8 Dynamic PTQ (ops={list(qcfg.op_types)}) -> {out_model}",
        file=sys.stderr,
        flush=True,
    )
    quantize_dynamic(
        model_input=str(fp32_model),
        model_output=str(out_model),
        op_types_to_quantize=list(qcfg.op_types),
        weight_type=QuantType.QUInt8,
        use_external_data_format=False,
        extra_options={
            "MatMulConstBOnly": True,
            "DefaultTensorType": onnx.TensorProto.FLOAT,
        },
    )
    _convert_to_external_data_mmap(out_model)
    copied = _copy_dir_assets(fp32_dir, out_dir)
    manifest = _write_quantized_manifest(
        src_manifest=src_manifest,
        output_dir=out_dir,
        model_id="lite-embed-t1-int8-dynamic",
        quantization_label="int8_dynamic",
        model_filename=cfg.onnx_export.model_filename,
        copied_assets=copied,
        extra_meta={"op_types": list(qcfg.op_types), "weight_type": "QUInt8"},
    )
    print(
        f"[lite-lab/quantize] INT8 Dynamic ready: {manifest['total_disk_mb']} MiB",
        file=sys.stderr,
        flush=True,
    )
    return manifest


class _JsonlCalibrationReader(CalibrationDataReader):  # type: ignore[misc]
    """Feeds disjoint bilingual PT-BR/EN calibration samples with official Gemma prompts."""

    def __init__(
        self,
        calib_path: Path,
        tokenizer_dir: Path,
        max_seq_length: int,
        limit: int,
    ) -> None:
        self._tokenizer: Any = AutoTokenizer.from_pretrained(
            str(tokenizer_dir), local_files_only=True
        )
        prompts_file = tokenizer_dir / "config_sentence_transformers.json"
        st_cfg = json.loads(prompts_file.read_text(encoding="utf-8"))
        prompts: dict[str, str] = dict(st_cfg.get("prompts", {}) or {})

        inputs: list[dict[str, np.ndarray[Any, Any]]] = []
        lines = calib_path.read_text(encoding="utf-8").splitlines()
        for raw_line in lines[:limit]:
            row = json.loads(raw_line)
            prefix = prompts.get(str(row.get("prompt_name", "query")), "")
            text = f"{prefix}{row['text']}"
            encoded = self._tokenizer(
                [text],
                padding=False,
                truncation=True,
                max_length=max_seq_length,
                return_tensors="np",
            )
            inputs.append(
                {
                    "input_ids": np.asarray(encoded["input_ids"], dtype=np.int64),
                    "attention_mask": np.asarray(encoded["attention_mask"], dtype=np.int64),
                }
            )
        self._iter = iter(inputs)

    def get_next(self) -> dict[str, np.ndarray[Any, Any]] | None:
        return next(self._iter, None)


def quantize_onnx_int8_static(cfg: Tier1Config) -> dict[str, Any]:
    """Apply calibrated static INT8 QDQ quantization using disjoint data/calibration/."""
    fp32_dir, fp32_model, src_manifest = _load_fp32_source(cfg)
    qcfg = cfg.quantization.int8_static
    calib_path = cfg.repo_root / cfg.quantization.calibration_file
    calib_manifest_path = cfg.repo_root / cfg.quantization.calibration_manifest

    calib_manifest = json.loads(calib_manifest_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(calib_path)
    if actual_sha != str(calib_manifest["sha256"]):
        raise ValueError(f"Calibration file SHA256 mismatch for {calib_path}")

    out_dir = cfg.repo_root / qcfg.output_dir
    _clean_output_dir(out_dir)
    out_model = out_dir / cfg.onnx_export.model_filename

    print(
        f"[lite-lab/quantize] Running INT8 Static QDQ PTQ "
        f"(ops={list(qcfg.op_types)}, calib_n={qcfg.calibration_limit}) -> {out_model}",
        file=sys.stderr,
        flush=True,
    )
    reader = _JsonlCalibrationReader(
        calib_path=calib_path,
        tokenizer_dir=fp32_dir,
        max_seq_length=cfg.baseline.model.max_seq_length,
        limit=qcfg.calibration_limit,
    )
    quantize_static(
        model_input=str(fp32_model),
        model_output=str(out_model),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=list(qcfg.op_types),
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        use_external_data_format=False,
        extra_options={
            "MatMulConstBOnly": True,
            "ActivationSymmetric": False,
            "WeightSymmetric": True,
            "DefaultTensorType": onnx.TensorProto.FLOAT,
        },
    )
    _convert_to_external_data_mmap(out_model)
    copied = _copy_dir_assets(fp32_dir, out_dir)
    manifest = _write_quantized_manifest(
        src_manifest=src_manifest,
        output_dir=out_dir,
        model_id="lite-embed-t1-int8-static",
        quantization_label="int8_static_qdq",
        model_filename=cfg.onnx_export.model_filename,
        copied_assets=copied,
        extra_meta={
            "op_types": list(qcfg.op_types),
            "calibration_file": cfg.quantization.calibration_file,
            "calibration_sha256": actual_sha,
            "calibration_samples": qcfg.calibration_limit,
        },
    )
    print(
        f"[lite-lab/quantize] INT8 Static ready: {manifest['total_disk_mb']} MiB",
        file=sys.stderr,
        flush=True,
    )
    return manifest


def quantize_onnx_int4(cfg: Tier1Config) -> dict[str, Any]:
    """Apply 4-bit block-wise weight-only quantization (MatMulNBits + GatherBlockQuantized)."""
    fp32_dir, fp32_model, src_manifest = _load_fp32_source(cfg)
    qcfg = cfg.quantization.int4_nbits
    out_dir = cfg.repo_root / qcfg.output_dir
    _clean_output_dir(out_dir)
    out_model = out_dir / cfg.onnx_export.model_filename

    print(
        f"[lite-lab/quantize] Running INT4 Weight-Only PTQ "
        f"(bits={qcfg.bits}, block_size={qcfg.block_size}, sym={qcfg.is_symmetric}, "
        f"ops={list(qcfg.op_types)}) -> {out_model}",
        file=sys.stderr,
        flush=True,
    )
    algo_cfg = DefaultWeightOnlyQuantConfig(
        block_size=qcfg.block_size,
        is_symmetric=qcfg.is_symmetric,
        bits=qcfg.bits,
        op_types_to_quantize=qcfg.op_types,
    )
    quantizer = MatMulNBitsQuantizer(
        model=str(fp32_model),
        bits=qcfg.bits,
        block_size=qcfg.block_size,
        is_symmetric=qcfg.is_symmetric,
        op_types_to_quantize=qcfg.op_types,
        algo_config=algo_cfg,
    )
    quantizer.process()
    quantizer.model.save_model_to_file(str(out_model), use_external_data_format=False)
    _convert_to_external_data_mmap(out_model)

    copied = _copy_dir_assets(fp32_dir, out_dir)
    manifest = _write_quantized_manifest(
        src_manifest=src_manifest,
        output_dir=out_dir,
        model_id=f"lite-embed-t1-int4-b{qcfg.block_size}",
        quantization_label=f"int4_nbits_b{qcfg.block_size}",
        model_filename=cfg.onnx_export.model_filename,
        copied_assets=copied,
        extra_meta={
            "bits": qcfg.bits,
            "block_size": qcfg.block_size,
            "is_symmetric": qcfg.is_symmetric,
            "op_types": list(qcfg.op_types),
        },
    )
    print(
        f"[lite-lab/quantize] INT4 Weight-Only ready: {manifest['total_disk_mb']} MiB",
        file=sys.stderr,
        flush=True,
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply PTQ INT8/INT4 to exported ONNX model.")
    parser.add_argument("--config", required=True, help="Path to configs/tier1_mrl_int8.yaml.")
    parser.add_argument(
        "--method",
        required=True,
        choices=["int8_dynamic", "int8_static", "int4", "all"],
        help="Quantization method to run.",
    )
    args = parser.parse_args()

    cfg = load_tier1_config(Path(args.config).resolve())
    outputs: dict[str, Any] = {}
    if args.method in ("int8_dynamic", "all"):
        outputs["int8_dynamic"] = quantize_onnx_int8_dynamic(cfg)
    if args.method in ("int8_static", "all"):
        outputs["int8_static"] = quantize_onnx_int8_static(cfg)
    if args.method in ("int4", "all"):
        outputs["int4"] = quantize_onnx_int4(cfg)

    print(json.dumps(outputs, indent=2, ensure_ascii=False), file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
