"""Full-pipeline ONNX FP32 exporter for EmbeddingGemma with immutable model_manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from lite_lab.baseline.gemma_loader import resolve_hf_snapshot_disk_bytes, set_global_determinism
from lite_lab.config import Tier1Config, load_hf_token, load_tier1_config

TOKENIZER_ASSETS: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "config_sentence_transformers.json",
)


def sha256_file(path: Path) -> str:
    """Compute SHA256 hex digest of a binary or text file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class EmbeddingGemmaOnnxWrapper(nn.Module):
    """Exports the complete EmbeddingGemma forward graph:
    Transformer -> Masked Mean Pooling -> 2_Dense -> 3_Dense -> L2 Normalize.
    """

    def __init__(
        self,
        transformer: nn.Module,
        dense_2: nn.Module,
        dense_3: nn.Module,
        l2_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.dense_2 = dense_2
        self.dense_3 = dense_3
        self.l2_eps = float(l2_eps)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        # input_ids: [batch_size, seq_len], attention_mask: [batch_size, seq_len]
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        token_embeddings: Tensor = outputs.last_hidden_state  # [batch_size, seq_len, hidden_dim]

        # Exact masked mean pooling matching SentenceTransformers 1_Pooling/config.json
        mask_expanded = attention_mask.unsqueeze(-1).to(dtype=token_embeddings.dtype)  # [B, L, 1]
        sum_embeddings = torch.sum(token_embeddings * mask_expanded, dim=1)  # [B, D]
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)  # [B, 1]
        pooled = sum_embeddings / sum_mask  # [B, D]

        # Projection heads 2_Dense (768->3072) and 3_Dense (3072->768)
        projected: Tensor = self.dense_3(self.dense_2(pooled))  # [B, D]

        # L2 normalization with epsilon guard matching DEFINITIONS.md
        norms = torch.linalg.vector_norm(projected, ord=2, dim=1, keepdim=True)  # [B, 1]
        normalized: Tensor = projected / torch.clamp(norms, min=self.l2_eps)  # [B, D]
        return normalized


def _extract_embeddinggemma_modules(st_model: Any) -> tuple[nn.Module, nn.Module, nn.Module, int]:
    transformer_module = st_model[0].auto_model
    if hasattr(transformer_module, "config"):
        transformer_module.config.use_cache = False
    dense_2 = st_model[2].linear
    dense_3 = st_model[3].linear

    get_dim = getattr(st_model, "get_embedding_dimension", None)
    dim = get_dim() if callable(get_dim) else st_model.get_sentence_embedding_dimension()
    if dim is None or int(dim) <= 0:
        raise RuntimeError("Could not resolve embedding dimension from SentenceTransformer.")
    return transformer_module, dense_2, dense_3, int(dim)


def _copy_tokenizer_assets(snapshot_dir: Path, output_dir: Path) -> list[str]:
    copied: list[str] = []
    for filename in TOKENIZER_ASSETS:
        src = snapshot_dir / filename
        dst = output_dir / filename
        if src.is_file():
            if dst.exists():
                dst.unlink()
            shutil.copyfile(src.resolve(), dst)
            copied.append(filename)
    return copied


def compute_bundle_disk_bytes(model_dir: Path) -> int:
    """Compute total disk footprint of an exported ONNX directory (model + external data + tok)."""
    total = 0
    for path in model_dir.rglob("*"):
        if path.is_file():
            total += path.stat().st_size
    return total


def export_embeddinggemma_onnx_fp32(cfg: Tier1Config) -> dict[str, Any]:
    """Export EmbeddingGemma FP32 full pipeline to ONNX and write model_manifest.json."""
    from sentence_transformers import SentenceTransformer

    base = cfg.baseline
    set_global_determinism(base.seed)
    hf_token = load_hf_token(cfg.repo_root)

    _, snapshot_dir_str = resolve_hf_snapshot_disk_bytes(base.model.model_id)
    if snapshot_dir_str is None:
        raise RuntimeError(f"Local HF snapshot not found for {base.model.model_id}")
    snapshot_dir = Path(snapshot_dir_str)

    output_dir = cfg.repo_root / cfg.onnx_export.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / cfg.onnx_export.model_filename

    # Clean stale external data files before re-export
    for stale in output_dir.glob(f"{onnx_path.name}*"):
        stale.unlink()

    print(
        f"[lite-lab/onnx-export] Loading {base.model.model_id} "
        f"(dtype={base.model.dtype}, attn={cfg.onnx_export.attn_implementation})...",
        file=sys.stderr,
        flush=True,
    )
    st_model = SentenceTransformer(
        base.model.model_id,
        device="cpu",
        token=hf_token,
        local_files_only=True,
        model_kwargs={
            "dtype": torch.float32,
            "attn_implementation": cfg.onnx_export.attn_implementation,
        },
    )
    st_model.max_seq_length = base.model.max_seq_length
    st_model.eval()

    transformer, dense_2, dense_3, embedding_dim = _extract_embeddinggemma_modules(st_model)
    wrapper = EmbeddingGemmaOnnxWrapper(
        transformer=transformer,
        dense_2=dense_2,
        dense_3=dense_3,
        l2_eps=base.model.l2_eps,
    )
    wrapper.eval()

    # Build representative dummy inputs (batch=2, seq_len=16) with real padding to preserve masking
    sample_texts = [
        "task: search result | query: apagar as luzes do escritório",
        "title: none | text: Turn off the office lights completely",
    ]
    encoded = st_model.tokenizer(
        sample_texts,
        padding=True,
        truncation=True,
        max_length=base.model.max_seq_length,
        return_tensors="pt",
    )
    dummy_input_ids: Tensor = encoded["input_ids"].to(dtype=torch.int64)
    dummy_attention_mask: Tensor = encoded["attention_mask"].to(dtype=torch.int64)

    print(
        f"[lite-lab/onnx-export] Exporting full graph to {onnx_path} "
        f"(opset={cfg.onnx_export.opset_version})...",
        file=sys.stderr,
        flush=True,
    )

    export_mode = "dynamo"
    with torch.inference_mode():
        try:
            batch_dim = torch.export.Dim("batch_size", min=1, max=64)
            seq_dim = torch.export.Dim("seq_len", min=2, max=base.model.max_seq_length)
            torch.onnx.export(
                wrapper,
                (dummy_input_ids, dummy_attention_mask),
                str(onnx_path),
                input_names=["input_ids", "attention_mask"],
                output_names=["sentence_embedding"],
                dynamic_shapes=(
                    {0: batch_dim, 1: seq_dim},
                    {0: batch_dim, 1: seq_dim},
                ),
                opset_version=cfg.onnx_export.opset_version,
                dynamo=True,
            )
        except Exception as exc:
            print(
                f"[lite-lab/onnx-export] dynamo export failed ({exc!r}); "
                f"falling back to TorchScript ONNX export...",
                file=sys.stderr,
                flush=True,
            )
            export_mode = "legacy_torchscript"
            torch.onnx.export(
                wrapper,
                (dummy_input_ids, dummy_attention_mask),
                str(onnx_path),
                input_names=["input_ids", "attention_mask"],
                output_names=["sentence_embedding"],
                dynamic_axes={
                    "input_ids": {0: "batch_size", 1: "seq_len"},
                    "attention_mask": {0: "batch_size", 1: "seq_len"},
                    "sentence_embedding": {0: "batch_size"},
                },
                opset_version=cfg.onnx_export.opset_version,
                dynamo=False,
            )

    copied_assets = _copy_tokenizer_assets(snapshot_dir, output_dir)

    external_data_files = sorted(
        p.name for p in output_dir.glob(f"{onnx_path.name}.*") if p.is_file()
    )
    external_hashes = {name: sha256_file(output_dir / name) for name in external_data_files}
    model_sha256 = sha256_file(onnx_path)
    total_disk_bytes = compute_bundle_disk_bytes(output_dir)

    manifest: dict[str, Any] = {
        "model_id": "lite-embed-t1-768d-fp32-onnx",
        "tier": cfg.tier,
        "base_model": base.model.model_id,
        "license": cfg.onnx_export.license,
        "format": "onnx",
        "model_file": cfg.onnx_export.model_filename,
        "external_data_files": external_data_files,
        "quantization": "fp32",
        "opset_version": cfg.onnx_export.opset_version,
        "export_mode": export_mode,
        "max_seq_length": base.model.max_seq_length,
        "embedding_dim": embedding_dim,
        "supports_mrl_dims": list(cfg.mrl.dims),
        "normalization": "l2",
        "l2_eps": base.model.l2_eps,
        "binary_packing_supported": True,
        "tokenizer_assets": copied_assets,
        "sha256": model_sha256,
        "external_data_sha256": external_hashes,
        "total_disk_bytes": total_disk_bytes,
        "total_disk_mb": round(total_disk_bytes / (1024.0 * 1024.0), 2),
        "exported_at_utc": datetime.now(tz=UTC).isoformat(),
        "benchmark_ref": "tier1_onnx_fp32_v1",
    }

    manifest_path = output_dir / cfg.onnx_export.manifest_filename
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[lite-lab/onnx-export] Export complete ({export_mode}): "
        f"{manifest['total_disk_mb']} MiB -> {manifest_path}",
        file=sys.stderr,
        flush=True,
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Export EmbeddingGemma FP32 full graph to ONNX.")
    parser.add_argument("--config", required=True, help="Path to configs/tier1_mrl_int8.yaml.")
    args = parser.parse_args()

    cfg = load_tier1_config(Path(args.config).resolve())
    manifest = export_embeddinggemma_onnx_fp32(cfg)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
