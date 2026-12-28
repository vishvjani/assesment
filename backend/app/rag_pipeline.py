from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from app.cache import ResponseCache
from app.config import Settings
from app.embeddings import HybridEmbedder
from app.fusion import mmr_select, reciprocal_rank_fusion
from app.guardrails import (
    build_sandboxed_messages,
    inspect_input,
    redact_secrets,
    verify_output,
)
from app.ingest import build_adaptive_chunks, detect_supersessions, load_articles
from app.llm_router import DualLLMRouter
from app.models import (
    ChatResponse,
    Citation,
    ConversationTurn,
    IngestResponse,
    QueryTransformInfo,
)
from app.query_transform import transform_query
from app.reranker import CrossEncoderReranker, expand_cross_references
from app.vector_store import HybridVectorStore

logger = logging.getLogger(__name__)

VALID_STATUSES = {"answered", "policy_refusal", "live_data_redirect", "unanswered"}


class HearthRAGPipeline:
    """
    Multilingual Hybrid RAG v2 Pipeline:
      - Layer 1/2: Unicode-safe input sanitization + EN/Hinglish/Devanagari injection firewall
      - Cache: Unicode-safe SHA-256 LRU+TTL cache (standalone queries only)
      - Query Understanding: Smart-gated Query Rewrite & Decomposition (multi-part, non-EN, follow-ups)
      - Embeddings: Pinecone Inference `multilingual-e5-large` (1024-d) + BM25 sparse
      - Fusion: Reciprocal Rank Fusion (RRF, k=60) across multi-query dense + sparse rankings
      - Diversity: Maximal Marginal Relevance (MMR, lambda=0.72) + sub-query coverage guard
      - Companion Recall: Cross-reference expansion (A15->A16, A18->A20, A39->A16)
      - Generation: Grounded multilingual answering (matches user's language/script)
      - Layer 5: Citation integrity, promise filter, secret leak scan, AST arithmetic verifier
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = HybridEmbedder(
            model_name=settings.embedding_model,
            embedding_provider=settings.embedding_provider,
            pinecone_api_key=settings.pinecone_api_key,
            local_fallback_model=settings.local_fallback_embedding_model,
        )
        self.vector_store = HybridVectorStore(settings=settings, embedder=self.embedder)
        self.reranker = CrossEncoderReranker(model_name=settings.reranker_model)
        self.llm_router = DualLLMRouter(settings=settings)
        self.cache = ResponseCache(
            max_size=settings.cache_max_size,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        self.superseded_pairs: List[Dict[str, str]] = []
        self._secrets = settings.secret_values()

        if not self.vector_store.is_ready or self._dimension_mismatch():
            logger.info("Vector store empty or embedding dimension changed; running ingestion.")
            self.ingest()
        else:
            self._rebuild_superseded_summary()

    def _dimension_mismatch(self) -> bool:
        vecs = self.vector_store.get_doc_vectors()
        if not vecs:
            return True
        sample = next(iter(vecs.values()))
        return int(sample.shape[0]) != self.embedder.dimension

    def _rebuild_superseded_summary(self) -> None:
        pairs: List[Dict[str, str]] = []
        for art in self.vector_store.list_articles():
            if art.is_outdated and art.superseded_by:
                newer = self.vector_store.get_article(art.superseded_by)
                pairs.append(
                    {
                        "outdated_id": art.article_id,
                        "outdated_title": art.title,
                        "outdated_date": art.last_updated,
                        "superseded_by": art.superseded_by,
                        "newer_title": newer.title if newer else "",
                        "newer_date": newer.last_updated if newer else "",
                        "reason": art.supersession_reason or "",
                    }
                )
        self.superseded_pairs = pairs

    def ingest(self) -> IngestResponse:
        t0 = time.perf_counter()
        articles_dir = self.settings.resolve_path(self.settings.articles_dir)
        articles = load_articles(articles_dir)
        chunks = build_adaptive_chunks(articles)

        dense_vectors = self.embedder.encode_documents([c.contextual_text for c in chunks])
        self.superseded_pairs = detect_supersessions(chunks, dense_vectors)
        upserted = self.vector_store.upsert_articles(chunks, dense_vectors)
        self.cache.clear()

        strategy_counts: Dict[str, int] = {}
        for c in chunks:
            strategy_counts[c.chunk_strategy] = strategy_counts.get(c.chunk_strategy, 0) + 1

        outdated_count = sum(1 for c in chunks if c.is_outdated)
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        logger.info(
            "Ingested %d articles (%d active, %d outdated superseded) into %s/%s (%s, %dd) in %.1f ms",
            len(chunks),
            len(chunks) - outdated_count,
            outdated_count,
            self.vector_store.backend,
            self.settings.pinecone_index_name,
            self.embedder.backend_name,
            self.embedder.dimension,
            duration_ms,
        )
        return IngestResponse(
            total_articles=len(chunks),
            active_articles=len(chunks) - outdated_count,
            outdated_articles=outdated_count,
            superseded_pairs=self.superseded_pairs,
            vector_backend=self.vector_store.backend,
            index_name=self.settings.pinecone_index_name,
            upserted_count=upserted,
            embedding_model=self.embedder.backend_name,
            chunk_strategy_summary=strategy_counts,
            duration_ms=duration_ms,
        )

    def retrieve_rrf_mmr(
        self,
        original_query: str,
        qt: QueryTransformInfo,
        include_outdated: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Multi-query Hybrid Retrieval + RRF Fusion + MMR Diversity Ranking.
        Batch-embeds all unique dense queries in ONE network call for low latency.
        """
        # Build ordered unique query list for dense multilingual search
        dense_queries: List[str] = []
        dense_labels: List[str] = []
        seen_q: set[str] = set()

        def _add_dense(q: str, label: str) -> None:
            key = q.strip().lower()
            if key and key not in seen_q:
                seen_q.add(key)
                dense_queries.append(q.strip())
                dense_labels.append(label)

        _add_dense(original_query, "orig")
        if qt.rewritten_query:
            _add_dense(qt.rewritten_query, "rewrite")
        for i, sq in enumerate(qt.sub_queries, 1):
            _add_dense(sq, f"sub{i}")

        q_matrix = self.embedder.encode_queries_dense(dense_queries)
        ranked_lists: List[Tuple[str, float, List[Dict[str, Any]]]] = []
        sub_top_hits: List[str] = []

        # Dense rankings (multilingual semantic)
        for idx, (label, vec) in enumerate(zip(dense_labels, q_matrix)):
            weight = 1.0 if label.startswith("sub") or label == "rewrite" else 0.9
            hits = self.vector_store.query_dense_vector(
                vec.tolist(),
                top_k=self.settings.top_k_per_query,
                include_outdated=include_outdated,
            )
            ranked_lists.append((f"dense:{label}", weight, hits))
            if hits and (label.startswith("sub") or label == "rewrite"):
                sub_top_hits.append(hits[0]["article_id"])

        # Sparse BM25 rankings on English rewritten + decomposed sub-queries
        sparse_targets: List[Tuple[str, str]] = []
        seen_sp: set[str] = set()
        for label, q_text in [("rewrite", qt.rewritten_query or original_query)] + [
            (f"sub{i}", sq) for i, sq in enumerate(qt.sub_queries, 1)
        ]:
            k = (q_text or "").strip().lower()
            if k and k not in seen_sp:
                seen_sp.add(k)
                sparse_targets.append((label, q_text.strip()))

        for label, q_text in sparse_targets:
            sp_hits = self.vector_store.query_sparse_bm25(
                q_text,
                top_k=self.settings.top_k_per_query,
                include_outdated=include_outdated,
            )
            if sp_hits:
                ranked_lists.append((f"bm25:{label}", 0.85, sp_hits))

        # Step 1: Reciprocal Rank Fusion (scale-invariant across dense/BM25/sub-queries)
        fused = reciprocal_rank_fusion(ranked_lists, k=self.settings.rrf_k)

        # Step 2: MMR Diversity Selection + 1 guaranteed slot per sub-query top hit
        doc_vectors = self.vector_store.get_doc_vectors()
        diverse = mmr_select(
            candidates=fused,
            doc_vectors=doc_vectors,
            top_k=self.settings.top_k_final,
            lambda_mult=self.settings.mmr_lambda,
            sub_query_top_hits=sub_top_hits if len(qt.sub_queries) > 1 else None,
        )

        # Step 3: Companion cross-reference expansion (A15->A16, A18->A20, A39->A16)
        return expand_cross_references(
            diverse,
            self.vector_store,
            include_outdated=include_outdated,
            max_extra=2,
        )

    def answer(
        self,
        question: str,
        include_outdated_audit: bool = False,
        skip_cache: bool = False,
        conversation_history: Optional[List[ConversationTurn]] = None,
    ) -> ChatResponse:
        t0 = time.perf_counter()
        history = conversation_history or []

        # Layers 1 & 2: Unicode-safe input sanitization & multilingual injection firewall
        cleaned_q, guardrail_report, block_msg = inspect_input(
            question, max_len=self.settings.max_question_length
        )
        if not guardrail_report.input_passed:
            return ChatResponse(
                question=question[:160] if question else "",
                answer=block_msg,
                status="blocked",
                article_ids=[],
                citations=[],
                confidence=0.0,
                provider="guardrail",
                model="deterministic-v2",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                vector_backend=self.vector_store.backend,
                guardrails=guardrail_report,
            )

        # Unicode-safe response cache (only for standalone single-turn queries)
        use_cache = (not skip_cache) and (len(history) == 0)
        if use_cache:
            cached = self.cache.get(cleaned_q, include_outdated=include_outdated_audit)
            if cached is not None:
                return cached

        # Smart-gated Query Rewrite & Decomposition (non-EN, Hinglish, compound, follow-up)
        qt = transform_query(
            question=cleaned_q,
            history=history,
            llm_transform_fn=(
                self.llm_router.generate_transform_json
                if self.settings.enable_query_transform
                else None
            ),
            enabled=self.settings.enable_query_transform,
            rrf_k=self.settings.rrf_k,
            mmr_lambda=self.settings.mmr_lambda,
        )

        # Multi-query Hybrid Retrieval + RRF Fusion + MMR Diversity Ranking + Cross-Ref
        context_docs = self.retrieve_rrf_mmr(
            original_query=cleaned_q,
            qt=qt,
            include_outdated=include_outdated_audit,
        )

        best_dense = max((d.get("dense_score", 0.0) for d in context_docs), default=0.0)
        if not context_docs or best_dense < self.settings.min_relevance_score:
            resp = ChatResponse(
                question=cleaned_q,
                answer=(
                    "I don't have information about that in Hearth Fibre's help centre articles. "
                    "Please contact support on 1800-200-4141 or chat in the Hearth app (8 am to 10 pm)."
                ),
                status="unanswered",
                article_ids=[],
                citations=[],
                confidence=round(float(best_dense), 3),
                provider="retrieval_gate",
                model="rrf-mmr-threshold",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                vector_backend=self.vector_store.backend,
                query_transform=qt,
                guardrails=guardrail_report,
            )
            if use_cache:
                self.cache.set(cleaned_q, resp, include_outdated=include_outdated_audit)
            return resp

        # Layer 3: XML-sandboxed grounded multilingual prompt
        messages = build_sandboxed_messages(
            sanitized_question=cleaned_q,
            context_docs=context_docs,
            response_language=qt.response_language,
            rewritten_query=qt.rewritten_query,
        )
        try:
            llm_json, provider, model_name, _ = self.llm_router.generate_json(messages)
        except Exception as exc:
            safe_err = redact_secrets(str(exc), self._secrets)
            logger.error("RAG generation error: %s", safe_err)
            return ChatResponse(
                question=cleaned_q,
                answer=(
                    "I'm temporarily unable to process your question. Please try again shortly "
                    "or call Hearth Fibre support at 1800-200-4141."
                ),
                status="error",
                article_ids=[],
                citations=[],
                confidence=0.0,
                provider="error",
                model="none",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                vector_backend=self.vector_store.backend,
                query_transform=qt,
                guardrails=guardrail_report,
            )

        raw_status = str(llm_json.get("status", "answered")).strip().lower()
        if raw_status not in VALID_STATUSES:
            raw_status = "answered"
        raw_answer = str(llm_json.get("answer", "")).strip()
        raw_ids = llm_json.get("article_ids", [])
        if isinstance(raw_ids, str):
            raw_ids = [x.strip() for x in raw_ids.replace(",", ";").split(";") if x.strip()]
        raw_calc = llm_json.get("calculation_steps", [])
        if not isinstance(raw_calc, list):
            raw_calc = []
        try:
            raw_conf = max(0.0, min(1.0, float(llm_json.get("confidence", best_dense))))
        except (TypeError, ValueError):
            raw_conf = round(float(best_dense), 3)

        # Layer 5: Post-generation guardrail verification
        allowed_ids = {d["article_id"] for d in context_docs if not d.get("is_outdated")}
        outdated_ids = {a.article_id for a in self.vector_store.list_articles() if a.is_outdated}
        if include_outdated_audit:
            allowed_ids = {d["article_id"] for d in context_docs}

        final_answer, final_ids, final_status, guardrail_report = verify_output(
            answer=raw_answer,
            cited_ids=list(raw_ids),
            allowed_context_ids=allowed_ids,
            outdated_ids=outdated_ids,
            status=raw_status,
            secret_values=self._secrets,
            report=guardrail_report,
            calculation_steps=[str(s) for s in raw_calc[:5]],
        )

        doc_map = {d["article_id"]: d for d in context_docs}
        citations: List[Citation] = []
        for cid in final_ids:
            d = doc_map.get(cid)
            if not d:
                continue
            snippet = d["content"].replace("\n", " ").strip()
            if len(snippet) > 260:
                snippet = snippet[:257] + "..."
            citations.append(
                Citation(
                    article_id=d["article_id"],
                    title=d["title"],
                    last_updated=d["last_updated"],
                    snippet=snippet,
                    score=round(float(d.get("mmr_score", d.get("score", 0.0))), 4),
                    dense_score=round(float(d.get("dense_score", 0.0)), 4),
                    sparse_score=round(float(d.get("sparse_score", 0.0)), 4),
                    rerank_score=round(float(d.get("rerank_score", d.get("mmr_score", 0.0))), 4),
                    rrf_score=round(float(d.get("rrf_score", 0.0)), 5),
                    mmr_score=round(float(d.get("mmr_score", 0.0)), 4),
                    matched_sub_queries=list(d.get("matched_sub_queries", [])),
                    is_outdated=bool(d.get("is_outdated", False)),
                    superseded_by=d.get("superseded_by"),
                    added_via_xref=bool(d.get("added_via_xref", False)),
                )
            )

        resp = ChatResponse(
            question=cleaned_q,
            answer=final_answer,
            status=final_status,  # type: ignore[arg-type]
            article_ids=final_ids,
            citations=citations,
            confidence=round(raw_conf, 3),
            calculation_steps=[str(s) for s in raw_calc[:5]],
            provider=provider,
            model=model_name,
            cache_hit=False,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            vector_backend=self.vector_store.backend,
            query_transform=qt,
            guardrails=guardrail_report,
        )
        if use_cache:
            self.cache.set(cleaned_q, resp, include_outdated=include_outdated_audit)
        return resp

    def health(self) -> Dict[str, Any]:
        articles = self.vector_store.list_articles()
        return {
            "status": "ok",
            "version": "2.0.0-multilingual-rrf-mmr",
            "vector_backend": self.vector_store.backend,
            "pinecone_index": self.settings.pinecone_index_name,
            "embedding_model": self.embedder.backend_name,
            "embedding_dimension": self.embedder.dimension,
            "reranker_model": f"RRF(k={self.settings.rrf_k})+MMR(lambda={self.settings.mmr_lambda})",
            "query_transform_enabled": self.settings.enable_query_transform,
            "query_transform_model": self.settings.groq_transform_model,
            "articles_total": len(articles),
            "articles_active": sum(1 for a in articles if not a.is_outdated),
            "articles_outdated": sum(1 for a in articles if a.is_outdated),
            "superseded_pairs": self.superseded_pairs,
            "llm_providers": self.llm_router.health_summary(),
            "cache": self.cache.stats(),
        }
