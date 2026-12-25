from __future__ import annotations

from app.cache import ResponseCache
from app.llm_router import extract_json_object
from app.models import ChatResponse


def test_extract_json_object_handles_fences_and_prose():
    raw = 'Here is the result:\n```json\n{"status":"answered","answer":"Rs 599","article_ids":["A01"],"confidence":0.9}\n```'
    parsed = extract_json_object(raw)
    assert parsed is not None
    assert parsed["article_ids"] == ["A01"]
    assert parsed["status"] == "answered"


def test_response_cache_normalizes_punctuation_and_case():
    cache = ResponseCache(max_size=10, ttl_seconds=60)
    resp = ChatResponse(
        question="When is my bill due?",
        answer="Your bill is due by the 10th of every month.",
        status="answered",
        article_ids=["A03"],
        confidence=0.95,
        provider="groq",
        model="llama-3.3-70b-versatile",
    )
    cache.set("When is my bill due?", resp)
    hit = cache.get("  when is my bill due  ")
    assert hit is not None
    assert hit.cache_hit is True
    assert hit.article_ids == ["A03"]
