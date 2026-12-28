from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def reciprocal_rank_fusion(
    ranked_lists: List[Tuple[str, float, List[Dict[str, Any]]]],
    k: int = 60,
) -> List[Dict[str, Any]]:
    """
    Reciprocal Rank Fusion (RRF) combining multiple ranked candidate lists
    (e.g., multilingual dense, English dense, BM25 sparse across sub-queries).

    Each tuple in `ranked_lists` is `(label, weight, hits)`.
    Formula: RRF(d) = sum_r (weight_r / (k + rank_r(d)))
    """
    rrf_scores: Dict[str, float] = {}
    doc_store: Dict[str, Dict[str, Any]] = {}
    matched_queries: Dict[str, List[str]] = {}
    best_dense: Dict[str, float] = {}
    best_sparse: Dict[str, float] = {}

    for label, weight, hits in ranked_lists:
        for rank_idx, doc in enumerate(hits, start=1):
            aid = doc["article_id"]
            rrf_scores[aid] = rrf_scores.get(aid, 0.0) + (weight / (k + rank_idx))

            if aid not in doc_store:
                doc_store[aid] = dict(doc)
                matched_queries[aid] = []
                best_dense[aid] = float(doc.get("dense_score", 0.0))
                best_sparse[aid] = float(doc.get("sparse_score", 0.0))
            else:
                best_dense[aid] = max(best_dense[aid], float(doc.get("dense_score", 0.0)))
                best_sparse[aid] = max(best_sparse[aid], float(doc.get("sparse_score", 0.0)))

            if label not in matched_queries[aid]:
                matched_queries[aid].append(label)

    fused: List[Dict[str, Any]] = []
    for aid, rrf in rrf_scores.items():
        merged = doc_store[aid]
        merged["dense_score"] = round(best_dense[aid], 4)
        merged["sparse_score"] = round(best_sparse[aid], 4)
        merged["rrf_score"] = round(rrf, 5)
        merged["score"] = round(rrf, 5)
        merged["matched_sub_queries"] = matched_queries[aid]
        fused.append(merged)

    fused.sort(key=lambda d: d["rrf_score"], reverse=True)
    return fused


def _cosine(vec_a: Optional[np.ndarray], vec_b: Optional[np.ndarray]) -> float:
    if vec_a is None or vec_b is None:
        return 0.0
    na = float(np.linalg.norm(vec_a))
    nb = float(np.linalg.norm(vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (na * nb))


def mmr_select(
    candidates: List[Dict[str, Any]],
    doc_vectors: Dict[str, np.ndarray],
    top_k: int = 6,
    lambda_mult: float = 0.72,
    sub_query_top_hits: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Maximal Marginal Relevance (MMR) diversity ranking.

    1. Guarantees at least 1 slot for the top hit of each distinct sub-query
       so multi-part compound questions never drop a secondary topic.
    2. Fills remaining slots iteratively maximizing:
         MMR(d) = lambda * norm_rel(d) - (1 - lambda) * max_{s in selected} cos(d, s)
    """
    if not candidates:
        return []

    max_rel = max(float(c.get("rrf_score", c.get("score", 0.0))) for c in candidates) or 1.0
    cand_map = {c["article_id"]: c for c in candidates}
    selected: List[Dict[str, Any]] = []
    selected_ids: set[str] = set()

    # Step 1: Reserve 1 slot per distinct sub-query's strongest candidate
    if sub_query_top_hits:
        for aid in sub_query_top_hits:
            if aid in cand_map and aid not in selected_ids and len(selected) < top_k:
                item = dict(cand_map[aid])
                norm_rel = float(item.get("rrf_score", item.get("score", 0.0))) / max_rel
                item["mmr_score"] = round(norm_rel, 4)
                item["combined_score"] = round(norm_rel, 4)
                selected.append(item)
                selected_ids.add(aid)

    # Step 2: Fill remaining slots with classic MMR diversity trade-off
    remaining = [c for c in candidates if c["article_id"] not in selected_ids]
    while remaining and len(selected) < top_k:
        best_idx = 0
        best_mmr = -1e9
        for i, cand in enumerate(remaining):
            aid = cand["article_id"]
            norm_rel = float(cand.get("rrf_score", cand.get("score", 0.0))) / max_rel
            if not selected:
                max_sim = 0.0
            else:
                v_cand = doc_vectors.get(aid)
                max_sim = max(
                    _cosine(v_cand, doc_vectors.get(sel["article_id"]))
                    for sel in selected
                )
            mmr_val = lambda_mult * norm_rel - (1.0 - lambda_mult) * max_sim
            if mmr_val > best_mmr:
                best_mmr = mmr_val
                best_idx = i
        chosen = dict(remaining.pop(best_idx))
        chosen["mmr_score"] = round(max(0.0, best_mmr), 4)
        chosen["combined_score"] = round(max(0.0, best_mmr), 4)
        selected.append(chosen)
        selected_ids.add(chosen["article_id"])

    return selected


def compute_mrr(
    retrieved_ids_list: List[List[str]],
    relevant_sets: List[set[str]],
) -> float:
    """Mean Reciprocal Rank (MRR) evaluation metric across queries."""
    if not retrieved_ids_list or len(retrieved_ids_list) != len(relevant_sets):
        return 0.0
    total_rr = 0.0
    count = 0
    for ret_ids, rel_set in zip(retrieved_ids_list, relevant_sets):
        if not rel_set:
            continue
        count += 1
        for rank, aid in enumerate(ret_ids, start=1):
            if aid in rel_set:
                total_rr += 1.0 / rank
                break
    return round(total_rr / count, 4) if count else 0.0
