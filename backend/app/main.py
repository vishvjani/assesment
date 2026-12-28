from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Deque, Dict, List

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import get_settings
from app.evaluator import load_latest_evaluation, run_batch_evaluation, run_red_team_suite
from app.models import (
    ArticleRecord,
    ChatRequest,
    ChatResponse,
    EvaluationSummary,
    IngestResponse,
    RedTeamReport,
)
from app.rag_pipeline import HearthRAGPipeline

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("hearth.api")

_pipeline: HearthRAGPipeline | None = None
_rate_buckets: Dict[str, Deque[float]] = defaultdict(deque)
_eval_lock = threading.Lock()


def get_pipeline() -> HearthRAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = HearthRAGPipeline(settings)
    return _pipeline


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Starting Hearth Fibre Help Centre Answer Bot API...")
    pipe = get_pipeline()
    # Pre-warm embedding model + local Ollama model in background so first chat is snappy
    def _warmup():
        try:
            pipe.embedder.encode_query("warmup")
        except Exception:
            pass
        if not settings.ollama_enabled and not settings.groq_enabled:
            pipe.llm_router.warmup_local()
    threading.Thread(target=_warmup, daemon=True).start()
    yield
    logger.info("Shutting down Hearth Fibre Help Centre Answer Bot API.")


app = FastAPI(
    title="Hearth Fibre — Help Centre Answer Bot",
    description=(
        "Production-grade Hybrid RAG (Pinecone dense+BM25 sparse) with "
        "5-layer security guardrails, outdated-article filtering, and dual-LLM routing."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Request-ID"],
)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]

    # Simple per-IP sliding-window rate limiter on write/inference endpoints
    if request.url.path in {"/api/chat", "/api/evaluate", "/api/ingest", "/api/security/redteam"}:
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket = _rate_buckets[client_ip]
        window = settings.rate_limit_window_seconds
        while bucket and now - bucket[0] > window:
            bucket.popleft()
        if len(bucket) >= settings.rate_limit_requests:
            return Response(
                content='{"detail":"Rate limit exceeded. Please wait a moment and try again."}',
                status_code=429,
                media_type="application/json",
                headers={"X-Request-ID": req_id, "Retry-After": str(window)},
            )
        bucket.append(now)

    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Defensive HTTP security headers
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Cache-Control"] = "no-store"
    logger.info("%s %s -> %d (%.1f ms) [%s]", request.method, request.url.path, response.status_code, elapsed_ms, req_id)
    return response


@app.get("/api/health")
def health():
    return get_pipeline().health()


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    return get_pipeline().answer(
        req.question,
        include_outdated_audit=req.include_outdated_audit,
        skip_cache=req.skip_cache,
        conversation_history=req.conversation_history,
    )


@app.get("/api/articles", response_model=List[ArticleRecord])
def list_articles():
    return get_pipeline().vector_store.list_articles()


@app.get("/api/articles/{article_id}", response_model=ArticleRecord)
def get_article(article_id: str):
    art = get_pipeline().vector_store.get_article(article_id)
    if not art:
        raise HTTPException(status_code=404, detail=f"Article '{article_id}' not found")
    return art


@app.post("/api/ingest", response_model=IngestResponse)
def ingest():
    return get_pipeline().ingest()


@app.post("/api/evaluate", response_model=EvaluationSummary)
def evaluate():
    if not _eval_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="A 60-question evaluation is already running. Please wait for it to finish.",
        )
    try:
        return run_batch_evaluation(get_pipeline())
    finally:
        _eval_lock.release()


@app.get("/api/evaluate/latest", response_model=EvaluationSummary)
def get_latest_evaluation():
    summary = load_latest_evaluation(get_pipeline())
    if summary is None:
        raise HTTPException(status_code=404, detail="No evaluation results yet. Run POST /api/evaluate first.")
    return summary


@app.get("/api/evaluate/csv")
def download_answers_csv():
    path: Path = settings.resolve_path(settings.answers_csv)
    if not path.exists():
        raise HTTPException(status_code=404, detail="answers.csv not generated yet.")
    return FileResponse(path=str(path), filename="answers.csv", media_type="text/csv")


@app.post("/api/security/redteam", response_model=RedTeamReport)
def redteam():
    return run_red_team_suite(get_pipeline())
