from __future__ import annotations

import hashlib
import re
import time
import unicodedata
from collections import OrderedDict
from threading import Lock
from typing import Optional

from app.models import ChatResponse


def normalize_cache_key(question: str, include_outdated: bool = False) -> str:
    """
    Unicode-safe cache normalization.
    Preserves Latin, Devanagari, Gujarati, Tamil, Telugu, Bengali, and other Indic
    letters/marks/digits so non-English queries NEVER collide on an empty key.
    """
    text = unicodedata.normalize("NFKC", question or "").lower()
    kept_chars = []
    for ch in text:
        cat = unicodedata.category(ch)
        # Keep Letters (L*), Combining Marks / Indic matras (M*), Numbers (N*), and whitespace
        if cat[0] in ("L", "M", "N"):
            kept_chars.append(ch)
        else:
            kept_chars.append(" ")
    norm = re.sub(r"\s+", " ", "".join(kept_chars)).strip()
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]
    return f"{int(include_outdated)}::{digest}"


class ResponseCache:
    """Thread-safe Unicode-aware LRU + TTL response cache."""

    def __init__(self, max_size: int = 512, ttl_seconds: int = 900) -> None:
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, ChatResponse]] = OrderedDict()
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    def get(self, question: str, include_outdated: bool = False) -> Optional[ChatResponse]:
        key = normalize_cache_key(question, include_outdated)
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if not entry:
                self.misses += 1
                return None
            expires_at, resp = entry
            if now >= expires_at:
                del self._store[key]
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return resp.model_copy(update={"cache_hit": True, "latency_ms": 1.0})

    def set(self, question: str, response: ChatResponse, include_outdated: bool = False) -> None:
        if response.status == "error":
            return
        key = normalize_cache_key(question, include_outdated)
        now = time.monotonic()
        with self._lock:
            self._store[key] = (now + self.ttl_seconds, response.model_copy(deep=True))
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._store),
                "max_size": self.max_size,
                "ttl_seconds": self.ttl_seconds,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 3) if total else 0.0,
            }
