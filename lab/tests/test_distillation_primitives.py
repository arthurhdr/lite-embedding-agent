"""Unit & adversarial tests for Tier 2 LiteEdgeStudent, SVD init, and distillation losses."""

from __future__ import annotations

import torch
from transformers import Gemma3TextConfig

from lite_lab.distillation.losses import compute_distillation_loss
from lite_lab.distillation.student import FactorizedScaledEmbedding, LiteEdgeStudent


def test_factorized_embedding_svd_reconstruction_and_scaling() -> None:
    torch.manual_seed(42)
    # Rank-8 matrix should be reconstructed with ~100% energy by factor_dim=16
    u = torch.randn(64, 8)
    v = torch.randn(8, 32)
    teacher_w = u @ v

    emb = FactorizedScaledEmbedding(vocab_size=64, factor_dim=16, hidden_size=32)
    energy = emb.init_from_svd(teacher_w)
    assert energy > 0.9999

    ids = torch.tensor([[1, 5, 10]], dtype=torch.long)
    out = emb(ids)  # [1, 3, 32]
    expected = teacher_w[ids] * (32.0**0.5)
    assert torch.allclose(out, expected, atol=1e-4)


def test_lite_edge_student_forward_shapes_l2_norm_and_gradients() -> None:
    torch.manual_seed(7)
    tiny_cfg = Gemma3TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=64,
        layer_types=["sliding_attention", "full_attention"],
        use_bidirectional_attention=True,
        use_cache=False,
    )
    tiny_cfg._attn_implementation = "eager"
    student = LiteEdgeStudent(tiny_cfg, embed_factor_dim=32, output_dim=128)

    ids = torch.tensor([[2, 10, 20, 1], [2, 15, 0, 0]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.long)
    out = student(ids, mask)  # [2, 128]
    assert out.shape == (2, 128)
    assert torch.all(torch.isfinite(out))
    norms = torch.linalg.vector_norm(out, ord=2, dim=1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-5)

    # Verify gradients flow cleanly through FactorizedScaledEmbedding and Transformer layers
    teacher = torch.nn.functional.normalize(torch.randn(2, 256), dim=-1)
    lb = compute_distillation_loss(out, teacher)
    lb.total.backward()
    assert student.proj_head.weight.grad is not None
    assert student.backbone.embed_tokens.embed_low.weight.grad is not None


def test_distillation_loss_zero_on_identical_embeddings() -> None:
    torch.manual_seed(0)
    t_full = torch.nn.functional.normalize(torch.randn(8, 128), dim=-1)
    lb_full = compute_distillation_loss(t_full, t_full)
    assert float(lb_full.cosine_128.item()) < 1e-6
    assert float(lb_full.relational_128.item()) < 1e-6

    # When energy lies in the first 64 dims, MRL 64d loss is also identically zero
    t_64_only = torch.zeros(8, 128)
    t_64_only[:, :64] = torch.nn.functional.normalize(torch.randn(8, 64), dim=-1)
    lb_zero = compute_distillation_loss(t_64_only, t_64_only)
    assert float(lb_zero.mrl_64.item()) < 1e-6
    assert float(lb_zero.total.item()) < 1e-5
