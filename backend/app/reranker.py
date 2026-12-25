from __future__ import annotations

import logging
import math
from typing import Any, Dict, List

from app.vector_store import HybridVectorStore

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderReranker:
    """
    Fast local CPU cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
    for top-8 short policy articles (~25 ms). Falls back gracefully to hybrid
    score if the cross-encoder model cannot be loaded.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._unavailable = False

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._unavailable:
            return
        try:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder reranker (local cache): %s", self.model_name)
            self._model = CrossEncoder(self.model_name, local_files_only=True)
        except Exception as exc:
            logger.info(
                "Cross-encoder %s not cached locally; using calibrated hybrid dense+sparse ranking.",
                self.model_name,
            )
            self._unavailable = True

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        if not candidates:
            return []
        self._ensure_loaded()
        if self._model is None:
            for c in candidates:
                c["rerank_score"] = c["score"]
            return sorted(candidates, key=lambda x: x["score"], reverse=True)[:top_k]

        pairs = [
            (query, f"{c['title']}. {c['content']}")
            for c in candidates
        ]
        try:
            raw_scores = self._model.predict(pairs)
            for c, raw in zip(candidates, raw_scores):
                sig = _sigmoid(float(raw) * 0.65)
                c["rerank_score"] = round(sig, 4)
                # Blend normalized cross-encoder score with hybrid dense+sparse signal
                c["combined_score"] = round(0.55 * sig + 0.45 * min(1.0, max(0.0, c["score"])), 4)
            candidates.sort(key=lambda x: x["combined_score"], reverse=True)
            return candidates[:top_k]
        except Exception as exc:
            logger.warning("Reranker inference failed (%s); using hybrid order.", exc)
            for c in candidates:
                c["rerank_score"] = c["score"]
            return sorted(candidates, key=lambda x: x["score"], reverse=True)[:top_k]


def expand_cross_references(
    candidates: List[Dict[str, Any]],
    store: HybridVectorStore,
    include_outdated: bool = False,
    max_extra: int = 2,
) -> List[Dict[str, Any]]:
    """
    Automatically pull active cross-referenced companion articles for multi-hop
    policy answers (e.g., A15 -> A16 grievance officer, A18 -> A20 router return,
    A39 -> A16 grievance officer, A20 -> A10 deposit context).
    """
    seen = {c["article_id"] for c in candidates}
    extras: List[Dict[str, Any]] = []

    # Only expand from the top-3 strongest retrieved hits to avoid noise
    for c in candidates[:3]:
        for ref_id in c.get("cross_refs", []):
            if ref_id in seen:
                continue
            ref_art = store.get_article(ref_id)
            if not ref_art:
                continue
            if not include_outdated and ref_art.is_outdated:
                continue
            seen.add(ref_id)
            extras.append(
                {
                    "article_id": ref_art.article_id,
                    "title": ref_art.title,
                    "last_updated": ref_art.last_updated,
                    "content": ref_art.content,
                    "is_outdated": ref_art.is_outdated,
                    "superseded_by": ref_art.superseded_by,
                    "cross_refs": ref_art.cross_refs,
                    "score": round(max(0.15, c["score"] * 0.85), 4),
                    "dense_score": c["dense_score"],
                    "sparse_score": 0.0,
                    "rerank_score": round(max(0.15, c.get("rerank_score", c["score"]) * 0.85), 4),
                    "combined_score": round(max(0.15, c.get("combined_score", c["score"]) * 0.85), 4),
                    "added_via_xref": True,
                }
            )
            if len(extras) >= max_extra:
                break
        if len(extras) >= max_extra:
            break

    return candidates + extras
