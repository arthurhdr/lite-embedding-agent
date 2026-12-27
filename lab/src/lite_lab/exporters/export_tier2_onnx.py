"""Tier 2 (lite-edge) ONNX FP32 exporter, INT8/INT4 quantizer, and 100-probe parity auditor.

Supports both distilled Tier 2 student architectures produced by `colab_train_tier2.py`:
  - `gemma3_4l_svd384`: Pure Gemma3 4-layer Student with SVD-384 factorized embeddings
  - `e5_small_pruned_16k`: Pruned 16k-vocab multilingual-e5-small Student

Produces immutable `model_manifest.json` + external-data ONNX (`mmap`) bundles directly
compatible with `runtime/core-rs` (`lite-embed`) with zero Rust runtime changes.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)
from tokenizers import Tokenizer
from torch import Tensor, nn

from lite_lab.baseline.gemma_loader import set_global_determinism
from lite_lab.eval.onnx_backend import OnnxEmbeddingBackend
from lite_lab.exporters.onnx_export import (
    TOKENIZER_ASSETS,
    compute_bundle_disk_bytes,
    sha256_file,
)


class FactorizedScaledEmbedding(nn.Module):
    """SVD-factorized token embedding matching `colab_train_tier2.py`."""

    def __init__(
        self,
        vocab_size: int,
        factor_dim: int,
        hidden_size: int,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embed_low = nn.Embedding(vocab_size, factor_dim, padding_idx=padding_idx)
        self.embed_proj = nn.Linear(factor_dim, hidden_size, bias=False)
        self.register_buffer(
            "embed_scale",
            torch.tensor(math.sqrt(float(hidden_size)), dtype=torch.float32),
        )

    def forward(self, input_ids: Tensor) -> Tensor:
        out: Tensor = self.embed_proj(self.embed_low(input_ids))  # [B, L, H]
        scale: Tensor = self.embed_scale  # type: ignore[assignment]
        return out * scale.to(dtype=out.dtype)


class LiteEdgeGemmaStudent(nn.Module):
    """Full-pipeline Tier 2 Gemma3 Student: Backbone -> Masked Mean Pool -> 128d -> L2."""

    def __init__(
        self,
        backbone_config: Any,
        *,
        embed_factor_dim: int | None,
        output_dim: int,
        l2_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        from transformers import Gemma3TextModel

        self.backbone = Gemma3TextModel(backbone_config)
        self.backbone.config.use_cache = False
        hidden = int(backbone_config.hidden_size)
        if embed_factor_dim is not None:
            self.backbone.embed_tokens = FactorizedScaledEmbedding(  # type: ignore[assignment]
                int(backbone_config.vocab_size),
                embed_factor_dim,
                hidden,
                padding_idx=int(backbone_config.pad_token_id or 0),
            )
        self.proj_head = nn.Linear(hidden, output_dim, bias=False)
        self.output_dim = output_dim
        self.l2_eps = float(l2_eps)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden: Tensor = out.last_hidden_state  # [B, L, H]
        mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)  # [B, L, 1]
        pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)  # [B, H]
        proj: Tensor = self.proj_head(pooled)  # [B, D]
        norms = torch.linalg.vector_norm(proj, ord=2, dim=1, keepdim=True)  # [B, 1]
        return proj / torch.clamp(norms, min=self.l2_eps)


class LiteEdgeE5Student(nn.Module):
    """Full-pipeline Tier 2 E5-Small Student: Pruned Backbone -> Masked Mean Pool -> proj -> L2."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        hidden_size: int,
        output_dim: int,
        l2_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.proj_head = nn.Linear(hidden_size, output_dim, bias=False)
        self.output_dim = output_dim
        self.l2_eps = float(l2_eps)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden: Tensor = out.last_hidden_state  # [B, L, H]
        mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)  # [B, L, 1]
        pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)  # [B, H]
        proj: Tensor = self.proj_head(pooled)  # [B, D]
        norms = torch.linalg.vector_norm(proj, ord=2, dim=1, keepdim=True)  # [B, 1]
        return proj / torch.clamp(norms, min=self.l2_eps)


class LiteEdgeE5Native384Student(nn.Module):
    """Pure 12-layer XLM-RoBERTa (`384d` native, zero `2_Dense`) -> Masked Mean Pool -> L2."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        output_dim: int = 384,
        l2_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.output_dim = output_dim
        self.l2_eps = float(l2_eps)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden: Tensor = out.last_hidden_state  # [B, L, 384]
        mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)  # [B, L, 1]
        pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(
            mask.sum(dim=1), min=1e-9
        )  # [B, 384]
        norms = torch.linalg.vector_norm(pooled, ord=2, dim=1, keepdim=True)  # [B, 1]
        return pooled / torch.clamp(norms, min=self.l2_eps)


def load_student_from_checkpoint(checkpoint_path: Path) -> tuple[nn.Module, dict[str, Any]]:
    """Reconstruct exact PyTorch Tier 2 Student model offline from checkpoint."""
    ckpt: dict[str, Any] = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    arch = str(ckpt["arch"])
    output_dim = int(ckpt["output_dim"])
    l2_eps = float(ckpt.get("l2_eps", 1e-12))
    cfg_dict = dict(ckpt["backbone_config"])

    if arch == "gemma3_4l_svd384":
        from transformers import Gemma3TextConfig

        cfg_dict["use_cache"] = False
        bcfg = Gemma3TextConfig(**cfg_dict)
        bcfg._attn_implementation = "eager"
        model: nn.Module = LiteEdgeGemmaStudent(
            bcfg,
            embed_factor_dim=int(ckpt["embed_factor_dim"]),
            output_dim=output_dim,
            l2_eps=l2_eps,
        )
        meta = {
            "arch": arch,
            "base_model": "google/embeddinggemma-300m",
            "license": "Gemma Terms of Use (derived via Knowledge Distillation)",
            "output_dim": output_dim,
            "l2_eps": l2_eps,
        }
    elif arch in ("e5_small_pruned_16k", "e5_small_pruned_16k_384d"):
        from transformers import AutoConfig, AutoModel

        model_type = str(cfg_dict.pop("model_type", "bert"))
        cfg_dict["_attn_implementation"] = "eager"
        e5_cfg: Any = AutoConfig.for_model(model_type, **cfg_dict)
        e5_cfg._attn_implementation = "eager"
        backbone: nn.Module = AutoModel.from_config(e5_cfg)  # type: ignore[no-untyped-call]
        if arch == "e5_small_pruned_16k_384d":
            model = LiteEdgeE5Native384Student(
                backbone,
                output_dim=output_dim,
                l2_eps=l2_eps,
            )
        else:
            model = LiteEdgeE5Student(
                backbone,
                hidden_size=int(e5_cfg.hidden_size),
                output_dim=output_dim,
                l2_eps=l2_eps,
            )
        teacher_id = str(ckpt.get("teacher_model_id", "google/embeddinggemma-300m"))
        default_lic = (
            "Apache-2.0"
            if "qwen" in teacher_id.lower()
            else (
                "MIT"
                if "bge-m3" in teacher_id.lower()
                else "MIT (student backbone) / Gemma Terms of Use (teacher distillation)"
            )
        )
        mrl_dims = list(ckpt.get("mrl_dims", [64, output_dim]))
        meta = {
            "arch": arch,
            "base_model": (
                f"{ckpt.get('base_model_id', 'intfloat/multilingual-e5-small')} "
                f"(distilled from {teacher_id})"
            ),
            "license": str(ckpt.get("license", default_lic)),
            "output_dim": output_dim,
            "mrl_dims": mrl_dims,
            "l2_eps": l2_eps,
        }
    else:
        raise ValueError(f"Unsupported Tier 2 checkpoint arch: {arch!r}")

    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, meta


def _copy_tokenizer_bundle(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    for filename in TOKENIZER_ASSETS:
        src = src_dir / filename
        dst = dst_dir / filename
        if src.is_file():
            if dst.exists():
                dst.unlink()
            shutil.copyfile(src.resolve(), dst)
            copied.append(filename)
    return copied


def _convert_to_external_data_mmap(model_path: Path) -> None:
    """Split protobuf graph from raw weights so ORT mmaps weights with minimal RSS."""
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


def _write_manifest(
    *,
    output_dir: Path,
    model_id: str,
    meta: dict[str, Any],
    quantization: str,
    opset_version: int,
    max_seq_length: int,
    copied_assets: list[str],
    export_mode: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    onnx_path = output_dir / "model.onnx"
    external_files = sorted(p.name for p in output_dir.glob("model.onnx.*") if p.is_file())
    external_hashes = {name: sha256_file(output_dir / name) for name in external_files}
    total_bytes = compute_bundle_disk_bytes(output_dir)

    manifest: dict[str, Any] = {
        "model_id": model_id,
        "tier": 2,
        "base_model": meta["base_model"],
        "student_arch": meta["arch"],
        "license": meta["license"],
        "format": "onnx",
        "model_file": "model.onnx",
        "external_data_files": external_files,
        "quantization": quantization,
        "opset_version": opset_version,
        "export_mode": export_mode,
        "max_seq_length": max_seq_length,
        "embedding_dim": int(meta["output_dim"]),
        "supports_mrl_dims": list(meta.get("mrl_dims", [64, int(meta["output_dim"])])),
        "normalization": "l2",
        "l2_eps": float(meta["l2_eps"]),
        "binary_packing_supported": True,
        "tokenizer_assets": copied_assets,
        "sha256": sha256_file(onnx_path),
        "external_data_sha256": external_hashes,
        "total_disk_bytes": total_bytes,
        "total_disk_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "exported_at_utc": datetime.now(tz=UTC).isoformat(),
        "benchmark_ref": f"tier2_{meta['arch']}_{quantization}_v1",
    }
    if extra:
        manifest["details"] = extra

    (output_dir / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


@torch.no_grad()
def _verify_pt_to_onnx_parity(
    pt_model: nn.Module,
    onnx_dir: Path,
    *,
    max_seq_length: int,
    min_mean_cos: float = 0.9999,
    min_worst_cos: float = 0.9995,
) -> dict[str, Any]:
    """Verify PyTorch Student FP32 -> ONNX FP32 across 100 fixed control/adversarial probes."""
    repo_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repo_root / "scripts"))
    from verify_parity import build_fixed_100_probes

    probes = list(build_fixed_100_probes())
    tok = Tokenizer.from_file(str(onnx_dir / "tokenizer.json"))
    pad_tok = "<pad>"
    tcfg = onnx_dir / "tokenizer_config.json"
    if tcfg.is_file():
        pad_tok = str(json.loads(tcfg.read_text(encoding="utf-8")).get("pad_token", "<pad>"))
    pad_id = int(tok.token_to_id(pad_tok) or 0)
    tok.enable_truncation(max_length=max_seq_length)
    tok.enable_padding(pad_id=pad_id, pad_token=pad_tok)

    prompts_file = onnx_dir / "config_sentence_transformers.json"
    prompts: dict[str, str] = (
        json.loads(prompts_file.read_text(encoding="utf-8")).get("prompts", {})
        if prompts_file.is_file()
        else {}
    )
    q_prefix = prompts.get("query", "")

    def _pt_encode(texts: list[str], batch_size: int) -> np.ndarray[Any, Any]:
        pref = [f"{q_prefix}{t}" for t in texts]
        chunks: list[np.ndarray[Any, Any]] = []
        for s in range(0, len(pref), batch_size):
            encs = tok.encode_batch(pref[s : s + batch_size])
            ids = torch.tensor([e.ids for e in encs], dtype=torch.long)
            msk = torch.tensor([e.attention_mask for e in encs], dtype=torch.long)
            vec = pt_model(ids, msk).cpu().numpy().astype(np.float32)
            chunks.append(vec)
        return np.vstack(chunks)

    pt_bs1 = _pt_encode(probes, batch_size=1)
    pt_bs8 = _pt_encode(probes, batch_size=8)

    ort_backend = OnnxEmbeddingBackend(onnx_dir, num_threads=4)
    ort_bs1 = ort_backend.encode(probes, prompt_name="query", batch_size=1)
    ort_bs8 = ort_backend.encode(probes, prompt_name="query", batch_size=8)

    cos_bs1 = np.sum(pt_bs1.astype(np.float64) * ort_bs1.astype(np.float64), axis=1)
    cos_batch = np.sum(ort_bs1.astype(np.float64) * ort_bs8.astype(np.float64), axis=1)
    cos_pt_ort_b8 = np.sum(pt_bs8.astype(np.float64) * ort_bs8.astype(np.float64), axis=1)
    max_abs = float(np.max(np.abs(pt_bs1.astype(np.float64) - ort_bs1.astype(np.float64))))

    mean_cos = float(np.mean(cos_bs1))
    min_cos = float(np.min(cos_bs1))
    min_b_cos = float(np.min(cos_batch))
    passed = (
        mean_cos >= min_mean_cos
        and min_cos >= min_worst_cos
        and min_b_cos >= min_worst_cos
        and float(np.min(cos_pt_ort_b8)) >= min_worst_cos
    )
    return {
        "transition": "PyTorch Tier 2 Student FP32 -> ONNX FP32",
        "num_probes": len(probes),
        "bs1_mean_cosine": round(mean_cos, 8),
        "bs1_min_cosine": round(min_cos, 8),
        "bs1_max_abs_diff": round(max_abs, 8),
        "ort_bs1_vs_bs8_min_cosine": round(min_b_cos, 8),
        "pt_bs8_vs_ort_bs8_min_cosine": round(float(np.min(cos_pt_ort_b8)), 8),
        "passed": passed,
    }


def export_tier2_pipeline(
    *,
    checkpoint_path: Path,
    tokenizer_dir: Path,
    fp32_out: Path,
    int8_out: Path,
    int4_out: Path | None = None,
    opset_version: int = 18,
    max_seq_length: int = 256,
    verify_parity: bool = True,
) -> dict[str, Any]:
    """Export Tier 2 PyTorch checkpoint to FP32 ONNX, INT8 Dynamic ONNX, and optional INT4."""
    set_global_determinism(42)
    pt_model, meta = load_student_from_checkpoint(checkpoint_path)

    fp32_out.mkdir(parents=True, exist_ok=True)
    for stale in fp32_out.glob("model.onnx*"):
        stale.unlink()
    fp32_onnx = fp32_out / "model.onnx"

    tok = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    pad_tok = "<pad>"
    tcfg = tokenizer_dir / "tokenizer_config.json"
    if tcfg.is_file():
        pad_tok = str(json.loads(tcfg.read_text(encoding="utf-8")).get("pad_token", "<pad>"))
    pad_id = int(tok.token_to_id(pad_tok) or 0)
    tok.enable_truncation(max_length=max_seq_length)
    tok.enable_padding(pad_id=pad_id, pad_token=pad_tok)

    encs = tok.encode_batch(
        [
            "apagar as luzes do escritório agora",
            "Turn off the office ceiling lights completely",
        ]
    )
    dummy_ids = torch.tensor([e.ids for e in encs], dtype=torch.int64)
    dummy_mask = torch.tensor([e.attention_mask for e in encs], dtype=torch.int64)

    print(
        f"[lite-lab/t2-export] Exporting {meta['arch']} FP32 -> {fp32_onnx} "
        f"(opset={opset_version})",
        file=sys.stderr,
        flush=True,
    )
    export_mode = "dynamo"
    with torch.inference_mode():
        try:
            b_dim = torch.export.Dim("batch_size", min=1, max=64)
            s_dim = torch.export.Dim("seq_len", min=2, max=max_seq_length)
            torch.onnx.export(
                pt_model,
                (dummy_ids, dummy_mask),
                str(fp32_onnx),
                input_names=["input_ids", "attention_mask"],
                output_names=["sentence_embedding"],
                dynamic_shapes=({0: b_dim, 1: s_dim}, {0: b_dim, 1: s_dim}),
                opset_version=opset_version,
                dynamo=True,
            )
        except Exception as exc:
            print(
                f"[lite-lab/t2-export] dynamo export failed ({exc!r}); falling back to legacy...",
                file=sys.stderr,
                flush=True,
            )
            export_mode = "legacy_torchscript"
            torch.onnx.export(
                pt_model,
                (dummy_ids, dummy_mask),
                str(fp32_onnx),
                input_names=["input_ids", "attention_mask"],
                output_names=["sentence_embedding"],
                dynamic_axes={
                    "input_ids": {0: "batch_size", 1: "seq_len"},
                    "attention_mask": {0: "batch_size", 1: "seq_len"},
                    "sentence_embedding": {0: "batch_size"},
                },
                opset_version=opset_version,
                dynamo=False,
            )

    _convert_to_external_data_mmap(fp32_onnx)
    copied_fp32 = _copy_tokenizer_bundle(tokenizer_dir, fp32_out)
    fp32_manifest = _write_manifest(
        output_dir=fp32_out,
        model_id=f"lite-embed-t2-{meta['arch']}-{meta['output_dim']}d-fp32",
        meta=meta,
        quantization="fp32",
        opset_version=opset_version,
        max_seq_length=max_seq_length,
        copied_assets=copied_fp32,
        export_mode=export_mode,
    )
    print(
        f"[lite-lab/t2-export] FP32 ONNX ready: {fp32_manifest['total_disk_mb']} MiB",
        file=sys.stderr,
        flush=True,
    )

    parity_report: dict[str, Any] | None = None
    if verify_parity:
        print(
            "[lite-lab/t2-export] Running 100-probe PyTorch -> ONNX FP32 parity audit...",
            file=sys.stderr,
            flush=True,
        )
        parity_report = _verify_pt_to_onnx_parity(pt_model, fp32_out, max_seq_length=max_seq_length)
        print(
            f"[lite-lab/t2-export] Parity {'PASS' if parity_report['passed'] else 'FAIL'}: "
            f"mean={parity_report['bs1_mean_cosine']} min={parity_report['bs1_min_cosine']}",
            file=sys.stderr,
            flush=True,
        )
        if not parity_report["passed"]:
            raise RuntimeError(f"Tier 2 FP32 ONNX parity check failed: {parity_report}")

    # Quantize to INT8 Dynamic (MatMul + Gather) with external data mmap
    int8_out.mkdir(parents=True, exist_ok=True)
    for stale in int8_out.glob("model.onnx*"):
        stale.unlink()
    int8_onnx = int8_out / "model.onnx"

    print(
        f"[lite-lab/t2-export] Quantizing INT8 Dynamic (MatMul, Gather) -> {int8_onnx}",
        file=sys.stderr,
        flush=True,
    )
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        op_types_to_quantize=["MatMul", "Gather"],
        weight_type=QuantType.QUInt8,
        use_external_data_format=False,
        extra_options={
            "MatMulConstBOnly": True,
            "DefaultTensorType": onnx.TensorProto.FLOAT,
        },
    )
    _convert_to_external_data_mmap(int8_onnx)
    copied_int8 = _copy_tokenizer_bundle(fp32_out, int8_out)
    int8_manifest = _write_manifest(
        output_dir=int8_out,
        model_id=f"lite-embed-t2-{meta['arch']}-{meta['output_dim']}d-int8",
        meta=meta,
        quantization="int8_dynamic",
        opset_version=opset_version,
        max_seq_length=max_seq_length,
        copied_assets=copied_int8,
        export_mode=export_mode,
        extra={"op_types": ["MatMul", "Gather"], "weight_type": "QUInt8"},
    )
    print(
        f"[lite-lab/t2-export] INT8 Dynamic ready: {int8_manifest['total_disk_mb']} MiB",
        file=sys.stderr,
        flush=True,
    )

    result: dict[str, Any] = {
        "fp32_manifest": fp32_manifest,
        "parity_fp32": parity_report,
        "int8_manifest": int8_manifest,
    }

    if int4_out is not None:
        int4_out.mkdir(parents=True, exist_ok=True)
        for stale in int4_out.glob("model.onnx*"):
            stale.unlink()
        int4_onnx = int4_out / "model.onnx"
        print(
            f"[lite-lab/t2-export] Quantizing INT4 (MatMul, Gather, b32) -> {int4_onnx}",
            file=sys.stderr,
            flush=True,
        )
        algo_cfg = DefaultWeightOnlyQuantConfig(
            block_size=32,
            is_symmetric=True,
            bits=4,
            op_types_to_quantize=("MatMul", "Gather"),
        )
        quantizer = MatMulNBitsQuantizer(
            model=str(fp32_onnx),
            bits=4,
            block_size=32,
            is_symmetric=True,
            op_types_to_quantize=("MatMul", "Gather"),
            algo_config=algo_cfg,
        )
        quantizer.process()
        quantizer.model.save_model_to_file(str(int4_onnx), use_external_data_format=False)
        _convert_to_external_data_mmap(int4_onnx)
        copied_int4 = _copy_tokenizer_bundle(fp32_out, int4_out)
        int4_manifest = _write_manifest(
            output_dir=int4_out,
            model_id=f"lite-embed-t2-{meta['arch']}-{meta['output_dim']}d-int4",
            meta=meta,
            quantization="int4_nbits_b32",
            opset_version=opset_version,
            max_seq_length=max_seq_length,
            copied_assets=copied_int4,
            export_mode=export_mode,
            extra={"bits": 4, "block_size": 32, "op_types": ["MatMul", "Gather"]},
        )
        print(
            f"[lite-lab/t2-export] INT4 ready: {int4_manifest['total_disk_mb']} MiB",
            file=sys.stderr,
            flush=True,
        )
        result["int4_manifest"] = int4_manifest

    return result


def export_hf_sentence_transformer_dir(
    *,
    checkpoint_path: Path,
    tokenizer_dir: Path,
    hf_out: Path,
    max_seq_length: int = 256,
) -> dict[str, Any]:
    """Save a standard HF + SentenceTransformers directory (ready for `llama.cpp` GGUF conversion).

    Writes `model.safetensors`, `config.json` (`architectures: ["XLMRobertaModel"]`),
    `modules.json`, `1_Pooling/config.json`, `sentence_bert_config.json`, plus the dual
    tokenizer bundle (`sentencepiece.bpe.model` + `tokenizer.json`).
    """
    from safetensors.torch import save_file

    pt_model, meta = load_student_from_checkpoint(checkpoint_path)
    if not isinstance(pt_model, LiteEdgeE5Native384Student):
        raise ValueError(
            "Standard zero-Dense HF/GGUF export requires `e5_small_pruned_16k_384d` checkpoint"
        )

    hf_out.mkdir(parents=True, exist_ok=True)
    bb: Any = pt_model.backbone
    bb.config.architectures = ["XLMRobertaModel"]
    bb.config.model_type = "xlm-roberta"
    bb.config.save_pretrained(str(hf_out))

    # Save backbone weights in safetensors (strip `backbone.` prefix naturally)
    sd = {k: v.detach().cpu().contiguous() for k, v in bb.state_dict().items()}
    st_path = hf_out / "model.safetensors"
    save_file(sd, str(st_path))

    # Standard SentenceTransformers `modules.json` (Transformer -> Mean Pooling -> L2 Normalize)
    modules = [
        {
            "idx": 0,
            "name": "0",
            "path": "",
            "type": "sentence_transformers.models.Transformer",
        },
        {
            "idx": 1,
            "name": "1",
            "path": "1_Pooling",
            "type": "sentence_transformers.models.Pooling",
        },
        {
            "idx": 2,
            "name": "2",
            "path": "2_Normalize",
            "type": "sentence_transformers.models.Normalize",
        },
    ]
    (hf_out / "modules.json").write_text(json.dumps(modules, indent=2) + "\n", encoding="utf-8")
    (hf_out / "sentence_bert_config.json").write_text(
        json.dumps({"max_seq_length": max_seq_length, "do_lower_case": False}, indent=2) + "\n",
        encoding="utf-8",
    )
    pooling_dir = hf_out / "1_Pooling"
    pooling_dir.mkdir(parents=True, exist_ok=True)
    (pooling_dir / "config.json").write_text(
        json.dumps(
            {
                "word_embedding_dimension": int(meta["output_dim"]),
                "pooling_mode_cls_token": False,
                "pooling_mode_mean_tokens": True,
                "pooling_mode_max_tokens": False,
                "pooling_mode_mean_sqrt_len_tokens": False,
                "pooling_mode_weightedmean_tokens": False,
                "pooling_mode_lasttoken": False,
                "include_prompt": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (hf_out / "2_Normalize").mkdir(parents=True, exist_ok=True)

    # Copy all tokenizer files including `sentencepiece.bpe.model`
    for fname in (
        "tokenizer.json",
        "sentencepiece.bpe.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "config_sentence_transformers.json",
    ):
        src = tokenizer_dir / fname
        if src.is_file():
            shutil.copyfile(src.resolve(), hf_out / fname)

    return {
        "hf_dir": str(hf_out),
        "safetensors_sha256": sha256_file(st_path),
        "safetensors_mb": round(st_path.stat().st_size / (1024.0 * 1024.0), 2),
        "has_sentencepiece": (hf_out / "sentencepiece.bpe.model").is_file(),
        "output_dim": int(meta["output_dim"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export Tier 2 Student checkpoint to FP32 & INT8 ONNX with parity check."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to best_student_*.pt.")
    parser.add_argument("--tokenizer-dir", required=True, help="Pruned 16k tokenizer directory.")
    parser.add_argument("--fp32-out", default="artifacts/models/tier2_student_fp32")
    parser.add_argument("--int8-out", default="artifacts/models/tier2_student_int8")
    parser.add_argument("--int4-out", default=None, help="Optional INT4 output directory.")
    parser.add_argument(
        "--hf-out",
        default=None,
        help="Optional HF/SentenceTransformers output dir (input for llama.cpp GGUF export).",
    )
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args()

    summary = export_tier2_pipeline(
        checkpoint_path=Path(args.checkpoint).resolve(),
        tokenizer_dir=Path(args.tokenizer_dir).resolve(),
        fp32_out=Path(args.fp32_out).resolve(),
        int8_out=Path(args.int8_out).resolve(),
        int4_out=Path(args.int4_out).resolve() if args.int4_out else None,
        opset_version=args.opset,
        max_seq_length=args.max_seq_length,
        verify_parity=not args.skip_parity,
    )
    if args.hf_out:
        summary["hf_export"] = export_hf_sentence_transformer_dir(
            checkpoint_path=Path(args.checkpoint).resolve(),
            tokenizer_dir=Path(args.tokenizer_dir).resolve(),
            hf_out=Path(args.hf_out).resolve(),
            max_seq_length=args.max_seq_length,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False), file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
