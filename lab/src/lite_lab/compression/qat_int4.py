"""Block-wise INT4 Quantization-Aware Training (QAT) with Straight-Through Estimator (STE).

Mirrors the exact block-32 weight-only 4-bit layout shared by BOTH production backends:
  - ONNX Runtime `MatMulNBits` + `GatherBlockQuantized` (`bits=4, block_size=32, is_symmetric=True`)
  - `llama.cpp` GGUF `Q4_0` and `Q4_K_M` 32-weight quantization sub-blocks

Subclasses `nn.Linear` and `nn.Embedding` directly so PyTorch `state_dict()` keys remain
100% identical to standard FP32 checkpoints (zero export adapter overhead).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


def fake_quant_int4_blockwise_ste(
    weight: Tensor,
    *,
    block_size: int = 32,
    symmetric: bool = True,
    eps: float = 1e-8,
) -> Tensor:
    """Apply block-wise 4-bit fake quantization along the last dimension with STE.

    Args:
        weight: Float tensor `[..., K]` where blocks of `block_size` run along `K`.
        block_size: Elements per quantization group (32 for ONNX `MatMulNBits` & GGUF `Q4_*`).
        symmetric: If True, signed `[-8, 7]` around 0 (`scale = max(|block|) / 7`);
            if False, unsigned `[0, 15]` affine min-max.
        eps: Numerical floor preventing division by zero on all-zero blocks.
    """
    orig_shape = weight.shape  # [..., K]
    k_dim = orig_shape[-1]
    pad = (block_size - (k_dim % block_size)) % block_size

    w = weight.float()
    if pad > 0:
        w = F.pad(w, (0, pad), mode="constant", value=0.0)  # [..., K_pad]

    blocks = w.reshape(-1, block_size)  # [N_blocks, block_size]
    if symmetric:
        max_abs = blocks.abs().amax(dim=-1, keepdim=True)  # [N_blocks, 1]
        scale = torch.clamp(max_abs / 7.0, min=eps)  # [N_blocks, 1]
        q = torch.clamp(torch.round(blocks / scale), min=-8.0, max=7.0)  # [N_blocks, block_size]
        dequant = q * scale
    else:
        w_min = blocks.amin(dim=-1, keepdim=True)
        w_max = blocks.amax(dim=-1, keepdim=True)
        scale = torch.clamp((w_max - w_min) / 15.0, min=eps)
        zp = torch.clamp(torch.round(-w_min / scale), min=0.0, max=15.0)
        q = torch.clamp(torch.round(blocks / scale) + zp, min=0.0, max=15.0)
        dequant = (q - zp) * scale

    dequant_flat = dequant.reshape(*orig_shape[:-1], k_dim + pad)
    if pad > 0:
        dequant_flat = dequant_flat[..., :k_dim]
    dequant_typed = dequant_flat.to(dtype=weight.dtype)

    # Straight-Through Estimator: forward uses quantized weights, backward passes dL/dw directly
    return weight + (dequant_typed - weight).detach()


class QatInt4Linear(nn.Linear):
    """Drop-in `nn.Linear` with toggleable block-wise INT4 STE fake quantization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        block_size: int = 32,
        symmetric: bool = True,
        qat_enabled: bool = True,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.block_size = block_size
        self.symmetric = symmetric
        self.qat_enabled = qat_enabled

    def forward(self, input: Tensor) -> Tensor:
        w = (
            fake_quant_int4_blockwise_ste(
                self.weight, block_size=self.block_size, symmetric=self.symmetric
            )
            if self.qat_enabled
            else self.weight
        )
        return F.linear(input, w, self.bias)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        block_size: int = 32,
        symmetric: bool = True,
        qat_enabled: bool = True,
    ) -> QatInt4Linear:
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            block_size=block_size,
            symmetric=symmetric,
            qat_enabled=qat_enabled,
        ).to(device=linear.weight.device, dtype=linear.weight.dtype)
        with torch.no_grad():
            mod.weight.copy_(linear.weight)
            if linear.bias is not None and mod.bias is not None:
                mod.bias.copy_(linear.bias)
        return mod


class QatInt4Embedding(nn.Embedding):
    """Drop-in `nn.Embedding` with toggleable block-wise INT4 STE fake quantization."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
        *,
        block_size: int = 32,
        symmetric: bool = True,
        qat_enabled: bool = True,
    ) -> None:
        super().__init__(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.block_size = block_size
        self.symmetric = symmetric
        self.qat_enabled = qat_enabled

    def forward(self, input: Tensor) -> Tensor:
        w = (
            fake_quant_int4_blockwise_ste(
                self.weight, block_size=self.block_size, symmetric=self.symmetric
            )
            if self.qat_enabled
            else self.weight
        )
        return F.embedding(
            input,
            w,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )

    @classmethod
    def from_embedding(
        cls,
        emb: nn.Embedding,
        *,
        block_size: int = 32,
        symmetric: bool = True,
        qat_enabled: bool = True,
    ) -> QatInt4Embedding:
        mod = cls(
            emb.num_embeddings,
            emb.embedding_dim,
            padding_idx=emb.padding_idx,
            block_size=block_size,
            symmetric=symmetric,
            qat_enabled=qat_enabled,
        ).to(device=emb.weight.device, dtype=emb.weight.dtype)
        with torch.no_grad():
            mod.weight.copy_(emb.weight)
        return mod


def convert_model_to_qat_int4(
    model: nn.Module,
    *,
    block_size: int = 32,
    symmetric: bool = True,
    quantize_embeddings: bool = True,
) -> dict[str, int]:
    """In-place replace `nn.Linear` (and optionally `nn.Embedding`) with INT4 QAT equivalents.

    Preserves `state_dict()` parameter names 100% verbatim; `LayerNorm` and biases stay FP32.
    """
    counts = {"linear_converted": 0, "embedding_converted": 0}

    def _recurse(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and not isinstance(child, QatInt4Linear):
                setattr(
                    parent,
                    name,
                    QatInt4Linear.from_linear(
                        child, block_size=block_size, symmetric=symmetric, qat_enabled=True
                    ),
                )
                counts["linear_converted"] += 1
            elif (
                quantize_embeddings
                and isinstance(child, nn.Embedding)
                and not isinstance(child, QatInt4Embedding)
            ):
                setattr(
                    parent,
                    name,
                    QatInt4Embedding.from_embedding(
                        child, block_size=block_size, symmetric=symmetric, qat_enabled=True
                    ),
                )
                counts["embedding_converted"] += 1
            else:
                _recurse(child)

    _recurse(model)
    return counts


def set_qat_int4_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle INT4 fake-quantization on all converted QAT layers in `model`."""
    toggled = 0
    for mod in model.modules():
        if isinstance(mod, (QatInt4Linear, QatInt4Embedding)):
            mod.qat_enabled = enabled
            toggled += 1
    return toggled
