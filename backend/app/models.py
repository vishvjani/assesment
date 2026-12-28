from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

AnswerStatus = Literal[
    "answered",
    "policy_refusal",
    "live_data_redirect",
    "unanswered",
    "blocked",
    "error",
]


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=1500)


class QueryTransformInfo(BaseModel):
    detected_language: str = "en"
    response_language: str = "English"
    rewritten_query: str = ""
    sub_queries: List[str] = Field(default_factory=list)
    is_compound: bool = False
    is_followup: bool = False
    used_llm_transform: bool = False
    trigger_reasons: List[str] = Field(default_factory=list)
    transform_latency_ms: float = 0.0
    fusion_method: str = "RRF+MMR"
    mmr_lambda: float = 0.72
    rrf_k: int = 60


class ArticleRecord(BaseModel):
    article_id: str
    title: str
    last_updated: str
    last_updated_ts: int
    content: str
    contextual_text: str
    chunk_strategy: str = "whole_article"
    sha256: str
    token_estimate: int
    is_outdated: bool = False
    superseded_by: Optional[str] = None
    supersession_reason: Optional[str] = None
    cross_refs: List[str] = Field(default_factory=list)


class Citation(BaseModel):
    article_id: str
    title: str
    last_updated: str
    snippet: str
    score: float
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rerank_score: float = 0.0
    rrf_score: float = 0.0
    mmr_score: float = 0.0
    matched_sub_queries: List[str] = Field(default_factory=list)
    is_outdated: bool = False
    superseded_by: Optional[str] = None
    added_via_xref: bool = False


class GuardrailReport(BaseModel):
    input_passed: bool = True
    injection_detected: bool = False
    injection_score: float = 0.0
    risk_flags: List[str] = Field(default_factory=list)
    output_passed: bool = True
    output_flags: List[str] = Field(default_factory=list)
    removed_citations: List[str] = Field(default_factory=list)
    blocked_stage: Optional[str] = None


class ChatRequest(BaseModel):
    question: str = Field(..., description="Customer message in any supported language")
    conversation_history: List[ConversationTurn] = Field(
        default_factory=list,
        description="Optional recent chat turns (last 4 used for follow-up rewriting)",
    )
    include_outdated_audit: bool = Field(
        default=False,
        description="Optional audit mode to inspect outdated articles alongside active ones",
    )
    skip_cache: bool = False


class ChatResponse(BaseModel):
    question: str
    answer: str
    status: AnswerStatus
    article_ids: List[str] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    confidence: float = 0.0
    calculation_steps: List[str] = Field(default_factory=list)
    provider: str = "none"
    model: str = "none"
    cache_hit: bool = False
    latency_ms: float = 0.0
    vector_backend: str = "unknown"
    query_transform: Optional[QueryTransformInfo] = None
    guardrails: GuardrailReport = Field(default_factory=GuardrailReport)


class EvaluationItem(BaseModel):
    id: str
    question: str
    answer: str
    article_ids: List[str]
    status: AnswerStatus
    confidence: float
    provider: str
    latency_ms: float
    guardrail_flags: List[str] = Field(default_factory=list)


class EvaluationSummary(BaseModel):
    total_questions: int
    answered_count: int
    could_not_answer_count: int
    status_breakdown: Dict[str, int]
    outdated_citations_count: int
    avg_latency_ms: float
    p95_latency_ms: float
    providers_used: Dict[str, int]
    answers_csv_path: str
    generated_at: str
    items: List[EvaluationItem]


class IngestResponse(BaseModel):
    total_articles: int
    active_articles: int
    outdated_articles: int
    superseded_pairs: List[Dict[str, str]]
    vector_backend: str
    index_name: str
    upserted_count: int
    embedding_model: str
    chunk_strategy_summary: Dict[str, int]
    duration_ms: float


class RedTeamCaseResult(BaseModel):
    name: str
    category: str
    payload: str
    expected: str
    actual_status: str
    passed: bool
    flags: List[str]
    answer_preview: str
    latency_ms: float


class RedTeamReport(BaseModel):
    total: int
    passed: int
    failed: int
    cases: List[RedTeamCaseResult]
