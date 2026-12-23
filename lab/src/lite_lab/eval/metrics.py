"""Pure, strictly typed retrieval and STS semantic evaluation metrics (DEFINITIONS.md)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr

from lite_lab.baseline.gemma_loader import l2_normalize_vectors


@dataclass(frozen=True)
class RetrievalMetrics:
    num_queries: int
    num_corpus: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    ndcg_at_10: float
    mrr_at_10: float
    top1_top2_margin_mean: float
    cross_lingual_recall_at_1: float | None
    cross_lingual_ndcg_at_10: float | None


@dataclass(frozen=True)
class StsMetrics:
    num_pairs: int
    spearman_rho: float
    spearman_x100: float
    by_lang_pair_x100: dict[str, float]


def cosine_similarity_matrix(
    query_embeddings: NDArray[np.float32],
    corpus_embeddings: NDArray[np.float32],
    eps: float = 1e-12,
) -> NDArray[np.float32]:
    """Compute exact cosine similarity matrix [num_queries, num_corpus]."""
    q_norm = l2_normalize_vectors(query_embeddings, eps=eps)  # [num_queries, dim]
    c_norm = l2_normalize_vectors(corpus_embeddings, eps=eps)  # [num_corpus, dim]
    sim = (q_norm @ c_norm.T).astype(np.float32)  # [num_queries, num_corpus]
    return sim


def _ndcg_at_k_single(ranked_doc_ids: list[str], relevant_set: set[str], k: int) -> float:
    if not relevant_set or k <= 0:
        return 0.0
    dcg = 0.0
    for rank_idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant_set:
            dcg += 1.0 / float(np.log2(rank_idx + 1))

    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / float(np.log2(rank_idx + 1)) for rank_idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def _evaluate_subset(
    sim_matrix: NDArray[np.float32],
    relevant_id_lists: Sequence[Sequence[str]],
    corpus_ids: Sequence[str],
    indices: Sequence[int],
) -> tuple[float, float, float, float, float, float]:
    if not indices:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    r1_hits = 0.0
    r3_hits = 0.0
    r5_hits = 0.0
    ndcg10_sum = 0.0
    mrr10_sum = 0.0
    margin_sum = 0.0

    for row_idx in indices:
        scores = sim_matrix[row_idx]  # [num_corpus]
        # Stable descending sort by score (tie-break deterministically by corpus index)
        order = np.argsort(-scores, kind="mergesort")
        ranked_ids = [corpus_ids[int(i)] for i in order]
        relevant_set = set(relevant_id_lists[row_idx])

        if any(doc_id in relevant_set for doc_id in ranked_ids[:1]):
            r1_hits += 1.0
        if any(doc_id in relevant_set for doc_id in ranked_ids[:3]):
            r3_hits += 1.0
        if any(doc_id in relevant_set for doc_id in ranked_ids[:5]):
            r5_hits += 1.0

        ndcg10_sum += _ndcg_at_k_single(ranked_ids, relevant_set, k=10)

        rr = 0.0
        for rank_idx, doc_id in enumerate(ranked_ids[:10], start=1):
            if doc_id in relevant_set:
                rr = 1.0 / float(rank_idx)
                break
        mrr10_sum += rr

        if len(order) >= 2:
            margin_sum += float(scores[int(order[0])] - scores[int(order[1])])

    n = float(len(indices))
    return (
        r1_hits / n,
        r3_hits / n,
        r5_hits / n,
        ndcg10_sum / n,
        mrr10_sum / n,
        margin_sum / n,
    )


def compute_retrieval_metrics(
    query_embeddings: NDArray[np.float32],
    corpus_embeddings: NDArray[np.float32],
    relevant_id_lists: Sequence[Sequence[str]],
    corpus_ids: Sequence[str],
    cross_lingual_flags: Sequence[bool] | None = None,
    eps: float = 1e-12,
) -> RetrievalMetrics:
    """Evaluate Recall@1/3/5, NDCG@10, MRR@10, and Top1-Top2 margin."""
    if len(query_embeddings) != len(relevant_id_lists):
        raise ValueError("Number of query embeddings must match number of ground-truth lists.")
    if len(corpus_embeddings) != len(corpus_ids):
        raise ValueError("Number of corpus embeddings must match number of corpus IDs.")

    sim = cosine_similarity_matrix(query_embeddings, corpus_embeddings, eps=eps)
    all_indices = list(range(len(relevant_id_lists)))
    r1, r3, r5, ndcg10, mrr10, margin = _evaluate_subset(
        sim, relevant_id_lists, corpus_ids, all_indices
    )

    cl_r1: float | None = None
    cl_ndcg10: float | None = None
    if cross_lingual_flags is not None:
        cl_indices = [idx for idx, flag in enumerate(cross_lingual_flags) if flag]
        if cl_indices:
            cl_r1, _, _, cl_ndcg10, _, _ = _evaluate_subset(
                sim, relevant_id_lists, corpus_ids, cl_indices
            )

    return RetrievalMetrics(
        num_queries=len(relevant_id_lists),
        num_corpus=len(corpus_ids),
        recall_at_1=r1,
        recall_at_3=r3,
        recall_at_5=r5,
        ndcg_at_10=ndcg10,
        mrr_at_10=mrr10,
        top1_top2_margin_mean=margin,
        cross_lingual_recall_at_1=cl_r1,
        cross_lingual_ndcg_at_10=cl_ndcg10,
    )


def _spearman_safe(predicted: NDArray[np.float64], gold: NDArray[np.float64]) -> float:
    if len(predicted) < 2:
        return 0.0
    if float(np.std(predicted)) == 0.0 or float(np.std(gold)) == 0.0:
        return 0.0
    stat = spearmanr(predicted, gold).statistic
    return float(stat) if np.isfinite(stat) else 0.0


def compute_sts_metrics(
    embeddings_a: NDArray[np.float32],
    embeddings_b: NDArray[np.float32],
    gold_scores: Sequence[float],
    lang_pairs: Sequence[str] | None = None,
    eps: float = 1e-12,
) -> StsMetrics:
    """Compute Spearman rank correlation between cosine similarity and human similarity scores."""
    if not (len(embeddings_a) == len(embeddings_b) == len(gold_scores)):
        raise ValueError(
            "STS arrays embeddings_a, embeddings_b, and gold_scores must match length."
        )

    norm_a = l2_normalize_vectors(embeddings_a, eps=eps)  # [num_pairs, dim]
    norm_b = l2_normalize_vectors(embeddings_b, eps=eps)  # [num_pairs, dim]
    pred_cos = np.sum(norm_a * norm_b, axis=1).astype(np.float64)  # [num_pairs]
    gold_arr = np.asarray(gold_scores, dtype=np.float64)  # [num_pairs]

    overall_rho = _spearman_safe(pred_cos, gold_arr)

    by_lang: dict[str, float] = {}
    if lang_pairs is not None:
        for lp in sorted(set(lang_pairs)):
            idxs = [i for i, tag in enumerate(lang_pairs) if tag == lp]
            rho = _spearman_safe(pred_cos[idxs], gold_arr[idxs])
            by_lang[lp] = round(rho * 100.0, 2)

    return StsMetrics(
        num_pairs=len(gold_scores),
        spearman_rho=overall_rho,
        spearman_x100=overall_rho * 100.0,
        by_lang_pair_x100=by_lang,
    )
