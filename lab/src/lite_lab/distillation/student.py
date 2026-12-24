"""Compact Tier 2 (lite-edge) Student derived from EmbeddingGemma via vocab pruning + SVD."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from transformers import Gemma3TextConfig, Gemma3TextModel

from lite_lab.config import StudentArchConfig, Tier2Config, load_hf_token


class FactorizedScaledEmbedding(nn.Module):
    """SVD-factorized token embedding matching Gemma3TextScaledWordEmbedding scale (`sqrt(D)`)."""

    def __init__(
        self,
        vocab_size: int,
        factor_dim: int,
        hidden_size: int,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.factor_dim = factor_dim
        self.hidden_size = hidden_size
        self.embed_low = nn.Embedding(vocab_size, factor_dim, padding_idx=padding_idx)
        self.embed_proj = nn.Linear(factor_dim, hidden_size, bias=False)
        self.register_buffer(
            "embed_scale",
            torch.tensor(math.sqrt(float(hidden_size)), dtype=torch.float32),
            persistent=True,
        )

    def forward(self, input_ids: Tensor) -> Tensor:
        # input_ids: [batch_size, seq_len]
        low: Tensor = self.embed_low(input_ids)  # [B, L, factor_dim]
        projected: Tensor = self.embed_proj(low)  # [B, L, hidden_size]
        scale: Tensor = self.embed_scale  # type: ignore[assignment]
        return projected * scale.to(dtype=projected.dtype)

    @torch.no_grad()
    def init_from_svd(self, teacher_pruned_weight: Tensor) -> float:
        """Initialize `embed_low` and `embed_proj` from exact truncated SVD of teacher matrix.

        Args:
            teacher_pruned_weight: Float32 tensor of shape [vocab_size, hidden_size].

        Returns:
            Fraction of Frobenius energy (variance) retained by top `factor_dim` singular values.
        """
        w = teacher_pruned_weight.detach().to(dtype=torch.float32, device="cpu")  # [V, D]
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        k = self.factor_dim
        total_energy = float(torch.sum(s * s).item())
        kept_energy = float(torch.sum(s[:k] * s[:k]).item())

        sqrt_s = torch.sqrt(torch.clamp(s[:k], min=1e-12))  # [k]
        low_w = u[:, :k] * sqrt_s.unsqueeze(0)  # [V, k]
        proj_w = (vh[:k, :].T) * sqrt_s.unsqueeze(0)  # [D, k] (Linear out=D, in=k)

        self.embed_low.weight.copy_(low_w)
        self.embed_proj.weight.copy_(proj_w)
        return kept_energy / max(total_energy, 1e-12)


class LiteEdgeStudent(nn.Module):
    """Tier 2 Student (~21M params): Pruned-Vocab Gemma3 + Masked Mean Pool + MRL Head."""

    def __init__(
        self,
        backbone_config: Gemma3TextConfig,
        *,
        embed_factor_dim: int | None,
        output_dim: int,
        l2_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.backbone_config = backbone_config
        self.embed_factor_dim = embed_factor_dim
        self.output_dim = output_dim
        self.l2_eps = float(l2_eps)

        self.backbone = Gemma3TextModel(backbone_config)
        self.backbone.config.use_cache = False

        hidden_size = int(backbone_config.hidden_size)
        if embed_factor_dim is not None:
            factorized = FactorizedScaledEmbedding(
                vocab_size=int(backbone_config.vocab_size),
                factor_dim=embed_factor_dim,
                hidden_size=hidden_size,
                padding_idx=int(backbone_config.pad_token_id or 0),
            )
            self.backbone.embed_tokens = factorized  # type: ignore[assignment]

        self.proj_head = nn.Linear(hidden_size, output_dim, bias=False)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        # input_ids: [B, L], attention_mask: [B, L]
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        token_embeddings: Tensor = outputs.last_hidden_state  # [B, L, hidden_size]

        # Exact masked mean pooling matching EmbeddingGemma
        mask_expanded = attention_mask.unsqueeze(-1).to(dtype=token_embeddings.dtype)  # [B, L, 1]
        sum_embeddings = torch.sum(token_embeddings * mask_expanded, dim=1)  # [B, hidden_size]
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)  # [B, 1]
        pooled = sum_embeddings / sum_mask  # [B, hidden_size]

        projected: Tensor = self.proj_head(pooled)  # [B, output_dim]
        norms = torch.linalg.vector_norm(projected, ord=2, dim=1, keepdim=True)  # [B, 1]
        normalized: Tensor = projected / torch.clamp(norms, min=self.l2_eps)  # [B, output_dim]
        return normalized

    def parameter_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        embed = sum(p.numel() for p in self.backbone.embed_tokens.parameters())
        layers = sum(p.numel() for p in self.backbone.layers.parameters())
        head = sum(p.numel() for p in self.proj_head.parameters())
        return {
            "total_params": total,
            "embed_params": embed,
            "transformer_layer_params": layers,
            "head_params": head,
        }


def build_student_config_from_teacher(
    teacher_config: Gemma3TextConfig,
    arch: StudentArchConfig,
) -> Gemma3TextConfig:
    """Create a pruned-depth, pruned-vocab Gemma3TextConfig preserving exact layer types."""
    cfg = copy.deepcopy(teacher_config)
    cfg.vocab_size = arch.vocab_size
    cfg.num_hidden_layers = len(arch.teacher_layer_indices)
    orig_layer_types: list[str] = list(teacher_config.layer_types or [])
    cfg.layer_types = [orig_layer_types[i] for i in arch.teacher_layer_indices]
    cfg.use_cache = False
    cfg._attn_implementation = "eager"
    return cfg


def initialize_student_from_teacher(cfg: Tier2Config) -> tuple[LiteEdgeStudent, dict[str, Any]]:
    """Initialize `LiteEdgeStudent` directly from frozen EmbeddingGemma teacher weights + SVD."""
    from sentence_transformers import SentenceTransformer

    hf_token = load_hf_token(cfg.repo_root)
    mapping_path = cfg.repo_root / cfg.tokenizer_pruning.output_dir / "vocab_mapping.json"
    if not mapping_path.is_file():
        raise FileNotFoundError(
            f"Pruned vocab mapping not found: {mapping_path}. Run vocab_pruner first."
        )
    mapping_data = json.loads(mapping_path.read_text(encoding="utf-8"))
    new_to_old_ids = torch.tensor(mapping_data["new_to_old_ids"], dtype=torch.long)

    print(
        f"[lite-lab/student] Loading Teacher ({cfg.baseline.model.model_id}) for init...",
        file=sys.stderr,
        flush=True,
    )
    st_teacher: Any = SentenceTransformer(
        cfg.baseline.model.model_id,
        device="cpu",
        token=hf_token,
        local_files_only=True,
        model_kwargs={"dtype": torch.float32, "attn_implementation": "eager"},
    )
    teacher_model: Gemma3TextModel = st_teacher[0].auto_model
    dense_2_w: Tensor = st_teacher[2].linear.weight.detach().to(torch.float32)  # [3072, 768]
    dense_3_w: Tensor = st_teacher[3].linear.weight.detach().to(torch.float32)  # [768, 3072]

    student_backbone_cfg = build_student_config_from_teacher(teacher_model.config, cfg.student)
    student = LiteEdgeStudent(
        student_backbone_cfg,
        embed_factor_dim=cfg.student.embed_factor_dim,
        output_dim=cfg.student.output_dim,
        l2_eps=cfg.student.l2_eps,
    )

    svd_energy_retained: float | None = None
    with torch.no_grad():
        # 1. Pruned token embeddings (SVD-factorized or direct)
        pruned_teacher_emb = teacher_model.embed_tokens.weight.detach()[new_to_old_ids]  # [V, 768]
        if isinstance(student.backbone.embed_tokens, FactorizedScaledEmbedding):
            svd_energy_retained = student.backbone.embed_tokens.init_from_svd(pruned_teacher_emb)
        else:
            student.backbone.embed_tokens.weight.copy_(pruned_teacher_emb)

        # 2. Inherit selected Transformer decoder layers directly
        for student_idx, teacher_idx in enumerate(cfg.student.teacher_layer_indices):
            student.backbone.layers[student_idx].load_state_dict(
                teacher_model.layers[teacher_idx].state_dict()
            )

        # 3. Inherit final RMSNorm
        student.backbone.norm.load_state_dict(teacher_model.norm.state_dict())

        # 4. Initialize MRL output projection directly from exact composed Teacher Dense head:
        #    y = (W_3 @ W_2) @ x -> take first `output_dim` MRL rows [output_dim, 768]
        composed_proj = (dense_3_w @ dense_2_w)[: cfg.student.output_dim, :]  # [128, 768]
        student.proj_head.weight.copy_(composed_proj)

    info: dict[str, Any] = {
        **student.parameter_summary(),
        "embed_factor_dim": cfg.student.embed_factor_dim,
        "teacher_layer_indices": list(cfg.student.teacher_layer_indices),
        "output_dim": cfg.student.output_dim,
        "svd_energy_retained": (
            round(svd_energy_retained, 4) if svd_energy_retained is not None else None
        ),
    }
    print(
        f"[lite-lab/student] Initialized {info['total_params']:,} params "
        f"(SVD energy retained={info['svd_energy_retained']})",
        file=sys.stderr,
        flush=True,
    )
    return student, info


def save_student_checkpoint(
    student: LiteEdgeStudent,
    checkpoint_path: Path,
    metadata: dict[str, Any],
) -> None:
    """Persist Student weights + config cleanly for resume or ONNX export."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backbone_config": student.backbone_config.to_dict(),
        "embed_factor_dim": student.embed_factor_dim,
        "output_dim": student.output_dim,
        "l2_eps": student.l2_eps,
        "state_dict": student.state_dict(),
        "metadata": metadata,
    }
    torch.save(payload, checkpoint_path)


def load_student_checkpoint(checkpoint_path: Path) -> tuple[LiteEdgeStudent, dict[str, Any]]:
    """Load a persisted `LiteEdgeStudent` checkpoint."""
    payload: dict[str, Any] = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    backbone_cfg = Gemma3TextConfig(**payload["backbone_config"])
    backbone_cfg._attn_implementation = "eager"
    student = LiteEdgeStudent(
        backbone_cfg,
        embed_factor_dim=payload["embed_factor_dim"],
        output_dim=int(payload["output_dim"]),
        l2_eps=float(payload["l2_eps"]),
    )
    student.load_state_dict(payload["state_dict"])
    student.eval()
    return student, dict(payload.get("metadata", {}))
