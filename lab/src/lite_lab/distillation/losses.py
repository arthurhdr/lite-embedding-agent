"""Distillation loss functions: Cosine + In-Batch Relational Similarity MSE + MRL 64d."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class LossBreakdown:
    total: Tensor
    cosine_128: Tensor
    relational_128: Tensor
    mrl_64: Tensor


def _l2_norm(x: Tensor, eps: float = 1e-12) -> Tensor:
    norms = torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True)
    return x / torch.clamp(norms, min=eps)


def compute_distillation_loss(
    student_emb: Tensor,
    teacher_emb: Tensor,
    *,
    cosine_weight: float = 1.0,
    relational_weight: float = 2.0,
    mrl_64_weight: float = 0.35,
    l2_eps: float = 1e-12,
) -> LossBreakdown:
    """Combine absolute angle alignment (Cosine) + neighborhood geometry (Relational MSE) + MRL 64d.

    Args:
        student_emb: L2-normalized student embeddings [B, D_s] (e.g., D_s=128).
        teacher_emb: L2-normalized teacher embeddings [B, D_t] (e.g., D_t=256 >= D_s).
    """
    dim_s = int(student_emb.shape[-1])
    s_full = _l2_norm(student_emb, eps=l2_eps)  # [B, D_s]
    t_full = _l2_norm(teacher_emb, eps=l2_eps)  # [B, D_t]
    t_match = _l2_norm(teacher_emb[:, :dim_s], eps=l2_eps)  # [B, D_s]

    # 1. Cosine alignment against Teacher's first D_s MRL dimensions
    cos_128 = 1.0 - torch.mean(torch.sum(s_full * t_match, dim=-1))

    # 2. In-batch relational similarity MSE against Teacher's richer D_t (256d) geometry
    s_sim = s_full @ s_full.T  # [B, B]
    t_sim = t_full @ t_full.T  # [B, B]
    rel_128 = torch.mean((s_sim - t_sim) ** 2)

    # 3. MRL 64d prefix supervision (so 64d truncation stays well-calibrated)
    if mrl_64_weight > 0.0 and dim_s >= 64:
        s_64 = _l2_norm(student_emb[:, :64], eps=l2_eps)  # [B, 64]
        t_64 = _l2_norm(teacher_emb[:, :64], eps=l2_eps)  # [B, 64]
        cos_64 = 1.0 - torch.mean(torch.sum(s_64 * t_64, dim=-1))
        rel_64 = torch.mean(((s_64 @ s_64.T) - t_sim) ** 2)
        mrl_64 = cos_64 + rel_64
    else:
        mrl_64 = torch.zeros((), dtype=student_emb.dtype, device=student_emb.device)

    total = cosine_weight * cos_128 + relational_weight * rel_128 + mrl_64_weight * mrl_64
    return LossBreakdown(
        total=total,
        cosine_128=cos_128,
        relational_128=rel_128,
        mrl_64=mrl_64,
    )
