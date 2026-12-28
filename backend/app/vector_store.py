from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np

from app.config import Settings
from app.embeddings import BM25SparseEncoder, HybridEmbedder, sparse_dot
from app.models import ArticleRecord

logger = logging.getLogger(__name__)


def _scale_hybrid(
    dense: List[float],
    sparse: Dict[str, List],
    alpha: float,
) -> tuple[List[float], Dict[str, List]]:
    """Pinecone hybrid convex weighting: alpha * dense + (1 - alpha) * sparse."""
    hdense = [v * alpha for v in dense]
    hsparse = {
        "indices": sparse.get("indices", []),
        "values": [v * (1.0 - alpha) for v in sparse.get("values", [])],
    }
    return hdense, hsparse


class _PineconeHybridREST:
    """
    Verified-TLS Pinecone Serverless REST client for hybrid dense+sparse
    `dotproduct` indexes. Respects OS trust store and `SSL_CERT_FILE` cleanly.
    """

    CONTROL_BASE = "https://api.pinecone.io"

    def __init__(self, settings: Settings, dimension: int) -> None:
        self.settings = settings
        self.headers = {
            "Api-Key": settings.pinecone_api_key,
            "Content-Type": "application/json",
            "X-Pinecone-API-Version": "2025-01",
        }
        self._client = httpx.Client(timeout=20.0, headers=self.headers)
        self.host = self._ensure_index(dimension)

    def _ensure_index(self, dimension: int) -> str:
        name = self.settings.pinecone_index_name
        r = self._client.get(f"{self.CONTROL_BASE}/indexes")
        r.raise_for_status()
        existing = {i["name"]: i for i in r.json().get("indexes", [])}
        if name not in existing:
            logger.info("Creating Pinecone serverless dotproduct index '%s'...", name)
            create_body = {
                "name": name,
                "dimension": dimension,
                "metric": "dotproduct",
                "spec": {
                    "serverless": {
                        "cloud": self.settings.pinecone_cloud,
                        "region": self.settings.pinecone_region,
                    }
                },
            }
            cr = self._client.post(f"{self.CONTROL_BASE}/indexes", json=create_body)
            if cr.status_code >= 400:
                raise RuntimeError(f"Pinecone create_index HTTP {cr.status_code}: {cr.text[:220]}")
        for _ in range(40):
            dr = self._client.get(f"{self.CONTROL_BASE}/indexes/{name}")
            dr.raise_for_status()
            info = dr.json()
            if info.get("status", {}).get("ready") and info.get("host"):
                return str(info["host"])
            time.sleep(1.5)
        raise RuntimeError(f"Pinecone index '{name}' did not become ready in time.")

    def upsert(self, vectors: List[Dict[str, Any]], namespace: str) -> None:
        url = f"https://{self.host}/vectors/upsert"
        batch_size = 50
        for i in range(0, len(vectors), batch_size):
            payload = {"vectors": vectors[i : i + batch_size], "namespace": namespace}
            r = self._client.post(url, json=payload, timeout=30.0)
            if r.status_code >= 400:
                raise RuntimeError(f"Pinecone upsert HTTP {r.status_code}: {r.text[:220]}")

    def query(
        self,
        vector: List[float],
        sparse_vector: Dict[str, List],
        top_k: int,
        namespace: str,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        url = f"https://{self.host}/query"
        payload: Dict[str, Any] = {
            "vector": vector,
            "topK": top_k,
            "includeMetadata": True,
            "namespace": namespace,
        }
        if sparse_vector.get("indices"):
            payload["sparseVector"] = sparse_vector
        if metadata_filter:
            payload["filter"] = metadata_filter
        r = self._client.post(url, json=payload, timeout=12.0)
        if r.status_code >= 400:
            raise RuntimeError(f"Pinecone query HTTP {r.status_code}: {r.text[:220]}")
        return r.json().get("matches", [])


class HybridVectorStore:
    """
    Production Pinecone Serverless hybrid vector store (dense + BM25 sparse
    in a single `dotproduct` index), with automatic persisted local hybrid
    fallback when `PINECONE_API_KEY` is not yet configured in `.env`.
    """

    def __init__(self, settings: Settings, embedder: HybridEmbedder) -> None:
        self.settings = settings
        self.embedder = embedder
        self.local_index_path: Path = settings.resolve_path(
            f"{settings.local_data_dir}/local_hybrid_index.json"
        )
        self.local_index_path.parent.mkdir(parents=True, exist_ok=True)
        self._pc_client: Optional[_PineconeHybridREST] = None
        self._backend = "local_hybrid_fallback"
        self._records: List[Dict[str, Any]] = []
        self._articles_by_id: Dict[str, ArticleRecord] = {}
        self._init_backend()

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def is_ready(self) -> bool:
        return bool(self._records) or self._pc_client is not None

    def _init_backend(self) -> None:
        if self.settings.pinecone_enabled:
            try:
                self._pc_client = _PineconeHybridREST(
                    settings=self.settings,
                    dimension=self.embedder.dimension,
                )
                self._backend = "pinecone"
                logger.info(
                    "Connected to LIVE Pinecone hybrid index '%s' (host=%s, namespace='%s')",
                    self.settings.pinecone_index_name,
                    self._pc_client.host,
                    self.settings.pinecone_namespace,
                )
            except Exception as exc:
                logger.warning(
                    "Pinecone initialization failed (%s). Falling back to local hybrid index.",
                    exc,
                )
                self._pc_client = None
                self._backend = "local_hybrid_fallback"
        else:
            logger.info(
                "PINECONE_API_KEY not set; using persisted local hybrid BM25 + dense index."
            )
            self._backend = "local_hybrid_fallback"

        self._load_local_cache()

    def _load_local_cache(self) -> None:
        if not self.local_index_path.exists():
            return
        try:
            payload = json.loads(self.local_index_path.read_text(encoding="utf-8"))
            self._records = payload.get("records", [])
            if payload.get("bm25"):
                self.embedder.sparse = BM25SparseEncoder.from_dict(payload["bm25"])
            self._articles_by_id = {
                r["id"]: ArticleRecord(**r["article"]) for r in self._records if "article" in r
            }
        except Exception as exc:
            logger.warning("Failed to read local hybrid index cache: %s", exc)

    def _save_local_cache(self) -> None:
        payload = {
            "embedding_model": self.embedder.backend_name,
            "dimension": self.embedder.dimension,
            "bm25": self.embedder.sparse.to_dict(),
            "records": self._records,
        }
        self.local_index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def upsert_articles(
        self,
        articles: List[ArticleRecord],
        dense_vectors: np.ndarray,
    ) -> int:
        texts = [a.contextual_text for a in articles]
        self.embedder.fit_sparse(texts)

        local_records: List[Dict[str, Any]] = []
        pinecone_vectors: List[Dict[str, Any]] = []

        for art, dvec in zip(articles, dense_vectors):
            dense_list = [round(float(x), 6) for x in dvec.tolist()]
            sparse_dict = self.embedder.sparse.encode_document(art.contextual_text)
            metadata = {
                "article_id": art.article_id,
                "title": art.title,
                "last_updated": art.last_updated,
                "last_updated_ts": art.last_updated_ts,
                "content": art.content,
                "is_outdated": bool(art.is_outdated),
                "superseded_by": art.superseded_by or "",
                "cross_refs": art.cross_refs,
                "sha256": art.sha256,
                "chunk_strategy": art.chunk_strategy,
            }
            local_records.append(
                {
                    "id": art.article_id,
                    "values": dense_list,
                    "sparse_values": sparse_dict,
                    "metadata": metadata,
                    "article": art.model_dump(),
                }
            )
            pc_vec: Dict[str, Any] = {
                "id": art.article_id,
                "values": dense_list,
                "metadata": metadata,
            }
            if sparse_dict.get("indices"):
                pc_vec["sparseValues"] = sparse_dict
            pinecone_vectors.append(pc_vec)

        self._records = local_records
        self._articles_by_id = {a.article_id: a for a in articles}
        self._save_local_cache()

        if self._pc_client is not None:
            try:
                self._pc_client.upsert(
                    vectors=pinecone_vectors,
                    namespace=self.settings.pinecone_namespace,
                )
                self._backend = "pinecone"
                logger.info(
                    "Upserted %d hybrid vectors to LIVE Pinecone index '%s' (namespace='%s')",
                    len(pinecone_vectors),
                    self.settings.pinecone_index_name,
                    self.settings.pinecone_namespace,
                )
            except Exception as exc:
                logger.warning("Pinecone upsert error (%s); kept local hybrid index.", exc)
                self._backend = "local_hybrid_fallback"

        return len(articles)

    def get_article(self, article_id: str) -> Optional[ArticleRecord]:
        return self._articles_by_id.get(article_id.upper())

    def list_articles(self) -> List[ArticleRecord]:
        return sorted(self._articles_by_id.values(), key=lambda a: a.article_id)

    def get_doc_vectors(self) -> Dict[str, np.ndarray]:
        """Return cached normalized document dense vectors for fast MMR diversity ranking."""
        return {
            rec["id"]: np.asarray(rec["values"], dtype=np.float32)
            for rec in self._records
            if rec.get("values")
        }

    def query_dense_vector(
        self,
        q_dense: List[float],
        top_k: int = 8,
        include_outdated: bool = False,
    ) -> List[Dict[str, Any]]:
        """Query Pinecone (or local fallback) using a precomputed dense vector."""
        local_map = {r["id"]: r for r in self._records}
        if self._pc_client is not None:
            try:
                metadata_filter = None if include_outdated else {"is_outdated": {"$ne": True}}
                matches = self._pc_client.query(
                    vector=q_dense,
                    sparse_vector={},
                    top_k=top_k,
                    namespace=self.settings.pinecone_namespace,
                    metadata_filter=metadata_filter,
                )
                hits: List[Dict[str, Any]] = []
                for match in matches:
                    mid = match["id"]
                    meta = match.get("metadata") or {}
                    hits.append(
                        {
                            "article_id": meta.get("article_id", mid),
                            "title": meta.get("title", ""),
                            "last_updated": meta.get("last_updated", ""),
                            "content": meta.get("content", ""),
                            "is_outdated": bool(meta.get("is_outdated", False)),
                            "superseded_by": meta.get("superseded_by") or None,
                            "cross_refs": meta.get("cross_refs", []) or [],
                            "score": round(float(match.get("score", 0.0)), 4),
                            "dense_score": round(float(match.get("score", 0.0)), 4),
                            "sparse_score": 0.0,
                        }
                    )
                return hits
            except Exception as exc:
                logger.warning("Pinecone dense query failed (%s); using local fallback.", exc)

        q_arr = np.asarray(q_dense, dtype=np.float32)
        results: List[Dict[str, Any]] = []
        for rec in self._records:
            meta = rec["metadata"]
            if not include_outdated and meta.get("is_outdated", False):
                continue
            rvec = np.asarray(rec["values"], dtype=np.float32)
            if rvec.shape != q_arr.shape:
                continue
            d_score = float(np.dot(q_arr, rvec))
            results.append(
                {
                    "article_id": meta["article_id"],
                    "title": meta["title"],
                    "last_updated": meta["last_updated"],
                    "content": meta["content"],
                    "is_outdated": bool(meta.get("is_outdated", False)),
                    "superseded_by": meta.get("superseded_by") or None,
                    "cross_refs": meta.get("cross_refs", []) or [],
                    "score": round(d_score, 4),
                    "dense_score": round(d_score, 4),
                    "sparse_score": 0.0,
                }
            )
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:top_k]

    def query_sparse_bm25(
        self,
        query_text: str,
        top_k: int = 8,
        include_outdated: bool = False,
    ) -> List[Dict[str, Any]]:
        """Rank documents lexically using BM25 sparse vector dotproduct."""
        q_sparse = self.embedder.sparse.encode_query(query_text)
        if not q_sparse.get("indices"):
            return []
        results: List[Dict[str, Any]] = []
        for rec in self._records:
            meta = rec["metadata"]
            if not include_outdated and meta.get("is_outdated", False):
                continue
            s_score = sparse_dot(q_sparse, rec["sparse_values"])
            if s_score <= 0.0:
                continue
            results.append(
                {
                    "article_id": meta["article_id"],
                    "title": meta["title"],
                    "last_updated": meta["last_updated"],
                    "content": meta["content"],
                    "is_outdated": bool(meta.get("is_outdated", False)),
                    "superseded_by": meta.get("superseded_by") or None,
                    "cross_refs": meta.get("cross_refs", []) or [],
                    "score": round(s_score, 4),
                    "dense_score": 0.0,
                    "sparse_score": round(s_score, 4),
                }
            )
        results.sort(key=lambda r: r["sparse_score"], reverse=True)
        return results[:top_k]

    def query(
        self,
        query_text: str,
        top_k: int = 8,
        include_outdated: bool = False,
        alpha: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        alpha = self.settings.hybrid_alpha if alpha is None else alpha
        q_dense, q_sparse = self.embedder.encode_query(query_text)
        local_map = {r["id"]: r for r in self._records}

        if self._pc_client is not None:
            try:
                hdense, hsparse = _scale_hybrid(q_dense, q_sparse, alpha)
                metadata_filter = None if include_outdated else {"is_outdated": {"$ne": True}}
                matches = self._pc_client.query(
                    vector=hdense,
                    sparse_vector=hsparse,
                    top_k=top_k,
                    namespace=self.settings.pinecone_namespace,
                    metadata_filter=metadata_filter,
                )
                hits: List[Dict[str, Any]] = []
                for match in matches:
                    mid = match["id"]
                    meta = match.get("metadata") or {}
                    rec = local_map.get(mid)
                    d_score = float(np.dot(q_dense, rec["values"])) if rec else float(match.get("score", 0.0))
                    s_score = (
                        sparse_dot(q_sparse, rec["sparse_values"])
                        if rec and q_sparse.get("indices")
                        else 0.0
                    )
                    hits.append(
                        {
                            "article_id": meta.get("article_id", mid),
                            "title": meta.get("title", ""),
                            "last_updated": meta.get("last_updated", ""),
                            "content": meta.get("content", ""),
                            "is_outdated": bool(meta.get("is_outdated", False)),
                            "superseded_by": meta.get("superseded_by") or None,
                            "cross_refs": meta.get("cross_refs", []) or [],
                            "score": round(float(match.get("score", 0.0)), 4),
                            "dense_score": round(d_score, 4),
                            "sparse_score": round(s_score, 4),
                        }
                    )
                return hits
            except Exception as exc:
                logger.warning("Pinecone query failed (%s); falling back locally.", exc)

        # Local hybrid dotproduct search mirroring Pinecone exactly
        q_arr = np.asarray(q_dense, dtype=np.float32)
        results: List[Dict[str, Any]] = []
        for rec in self._records:
            meta = rec["metadata"]
            if not include_outdated and meta.get("is_outdated", False):
                continue
            d_score = float(np.dot(q_arr, np.asarray(rec["values"], dtype=np.float32)))
            s_score = sparse_dot(q_sparse, rec["sparse_values"]) if q_sparse.get("indices") else 0.0
            hybrid_score = alpha * d_score + (1.0 - alpha) * s_score
            results.append(
                {
                    "article_id": meta["article_id"],
                    "title": meta["title"],
                    "last_updated": meta["last_updated"],
                    "content": meta["content"],
                    "is_outdated": bool(meta.get("is_outdated", False)),
                    "superseded_by": meta.get("superseded_by") or None,
                    "cross_refs": meta.get("cross_refs", []) or [],
                    "score": round(hybrid_score, 4),
                    "dense_score": round(d_score, 4),
                    "sparse_score": round(s_score, 4),
                }
            )
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:top_k]
