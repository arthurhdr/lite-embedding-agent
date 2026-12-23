"""Unit tests for retrieval and STS metrics (Papel D — QA Auditor)."""

from __future__ import annotations

import numpy as np
import pytest

from lite_lab.eval.metrics import (
    compute_retrieval_metrics,
    compute_sts_metrics,
    cosine_similarity_matrix,
)


def test_retrieval_metrics_perfect_and_partial_ranking() -> None:
    # 3 orthogonal unit docs, 2 queries:
    # Q0 matches doc_0 perfectly (rank 1); Q1 has highest score on doc_2, second on doc_1 (target)
    corpus = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    queries = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.6, 0.8],
        ],
        dtype=np.float32,
    )
    metrics = compute_retrieval_metrics(
        query_embeddings=queries,
        corpus_embeddings=corpus,
        relevant_id_lists=[["doc_0"], ["doc_1"]],
        corpus_ids=["doc_0", "doc_1", "doc_2"],
        cross_lingual_flags=[True, False],
    )

    assert metrics.recall_at_1 == pytest.approx(0.5)
    assert metrics.recall_at_3 == pytest.approx(1.0)
    assert metrics.recall_at_5 == pytest.approx(1.0)
    # Q0 NDCG=1.0, Q1 NDCG=1/log2(3)
    expected_ndcg = (1.0 + 1.0 / np.log2(3.0)) / 2.0
    assert metrics.ndcg_at_10 == pytest.approx(expected_ndcg, rel=1e-5)
    # Q0 margin = 1.0 - 0.0 = 1.0; Q1 margin = 0.8 - 0.6 = 0.2 -> mean 0.6
    assert metrics.top1_top2_margin_mean == pytest.approx(0.6, abs=1e-5)
    assert metrics.cross_lingual_recall_at_1 == pytest.approx(1.0)
    assert metrics.cross_lingual_ndcg_at_10 == pytest.approx(1.0)


def test_sts_spearman_monotonic_and_constant_guard() -> None:
    emb_a = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )
    emb_b = np.array(
        [
            [1.0, 0.0],  # cos = 1.0
            [0.8, 0.6],  # cos = 0.8
            [0.0, 1.0],  # cos = 0.0
            [-1.0, 0.0],  # cos = -1.0
        ],
        dtype=np.float32,
    )
    gold = [5.0, 3.5, 1.5, 0.0]
    sts = compute_sts_metrics(emb_a, emb_b, gold, lang_pairs=["pt-pt", "pt-pt", "en-en", "en-en"])
    assert sts.spearman_rho == pytest.approx(1.0, abs=1e-6)
    assert sts.spearman_x100 == pytest.approx(100.0, abs=1e-4)

    # Constant embeddings (complete representation collapse) must return 0.0 without NaN
    collapsed = np.ones((4, 2), dtype=np.float32)
    sts_collapsed = compute_sts_metrics(collapsed, collapsed, gold)
    assert sts_collapsed.spearman_rho == 0.0


def test_cosine_similarity_handles_unnormalized_inputs() -> None:
    q = np.array([[30.0, 40.0]], dtype=np.float32)
    c = np.array([[6.0, 8.0], [-4.0, 3.0]], dtype=np.float32)
    sim = cosine_similarity_matrix(q, c)
    assert sim.shape == (1, 2)
    assert sim[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert sim[0, 1] == pytest.approx(0.0, abs=1e-6)
