from __future__ import annotations

import logging
import math
import re
import zlib
from collections import Counter
from typing import Dict, List, Optional, Tuple

import httpx
import numpy as np

logger = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

DOMAIN_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "for", "and", "or", "at", "by", "with", "as",
    "it", "its", "this", "that", "from", "you", "your", "me", "my", "we",
    "our", "i", "am", "do", "does", "did", "can", "will", "would", "should",
    "could", "what", "when", "where", "how", "who", "which", "if", "there",
    "have", "has", "had", "get", "got", "so", "than", "then", "also", "very",
    "just", "only", "please", "tell", "give", "say", "want", "need",
}

NORMALIZE_PATTERNS = [
    (re.compile(r"\bwi[\s-]?fi\s*6\b", re.I), "wifi6 wifi"),
    (re.compile(r"\bwi[\s-]?fi\s*5\b", re.I), "wifi5 wifi"),
    (re.compile(r"\bwi[\s-]?fi\b", re.I), "wifi"),
    (re.compile(r"\b(\d+)\s*gbps\b", re.I), r"\1gbps gbps"),
    (re.compile(r"\b(\d+)\s*mbps\b", re.I), r"\1mbps mbps"),
    (re.compile(r"\b(\d+)\s*gb\b", re.I), r"\1gb gb"),
    (re.compile(r"\b(\d+)\s*months?\b", re.I), r"\1month months"),
    (re.compile(r"\b(\d+)\s*years?\b", re.I), r"\1year years"),
    (re.compile(r"\b(\d+)\s*days?\b", re.I), r"\1day days"),
    (re.compile(r"\brs\.?\s*([\d,]+)\b", re.I), lambda m: f"rs{m.group(1).replace(',', '')} rs"),
    (re.compile(r"\b1800[-\s]?200[-\s]?4141\b"), "18002004141 helpline"),
]

# Lightweight domain query-expansion map (improves lexical BM25 recall without hardcoding IDs)
QUERY_SYNONYMS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bmoney\s+back\b", re.I), "refund refunds"),
    (re.compile(r"\b(lawyer|attorney|police|court|subpoena|warrant)\b", re.I), "legal request privacy authority logs"),
    (re.compile(r"\b(pause|freeze|suspend\s+temporarily)\b", re.I), "vacation mode pause"),
    (re.compile(r"\b(shift|relocate|moving\s+home|new\s+flat)\b", re.I), "shifting moving city serviceable"),
    (re.compile(r"\b(60|6[1-9]|[78]\d)\s*(years?\s*old)?\b", re.I), "senior citizen"),
    (re.compile(r"\b(lost|stolen|missing|broken|damaged)\s+(the\s+)?router\b", re.I), "damaged missing deposit"),
]


def _expand_query_for_bm25(text: str) -> str:
    extras = [syn for pat, syn in QUERY_SYNONYMS if pat.search(text)]
    return f"{text} {' '.join(extras)}" if extras else text


def tokenize_for_bm25(text: str) -> List[str]:
    norm = text.lower()
    for pat, repl in NORMALIZE_PATTERNS:
        norm = pat.sub(repl, norm)
    raw_tokens = re.findall(r"[a-z0-9@._]+", norm)
    tokens: List[str] = []
    for tok in raw_tokens:
        tok = tok.strip("._")
        if len(tok) < 2 or tok in DOMAIN_STOPWORDS:
            continue
        if len(tok) > 5 and tok.endswith("ing"):
            tokens.append(tok[:-3])
        elif len(tok) > 4 and tok.endswith("ed"):
            tokens.append(tok[:-2])
        elif len(tok) > 4 and tok.endswith("s") and not tok.endswith(("ss", "mbps", "gbps", "los", "dns")):
            tokens.append(tok[:-1])
        tokens.append(tok)
    return tokens


def _token_to_sparse_id(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


class BM25SparseEncoder:
    """
    Deterministic BM25-weighted sparse encoder compatible with
    Pinecone `sparseValues: {"indices": [...], "values": [...]}`.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.idf: Dict[str, float] = {}
        self.avg_dl: float = 1.0
        self.fitted: bool = False

    def fit(self, documents: List[str]) -> None:
        n_docs = len(documents)
        if n_docs == 0:
            return
        df: Counter[str] = Counter()
        total_len = 0
        for doc in documents:
            toks = tokenize_for_bm25(doc)
            total_len += len(toks)
            for t in set(toks):
                df[t] += 1
        self.avg_dl = max(1.0, total_len / n_docs)
        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        self.fitted = True

    def encode_document(self, text: str) -> Dict[str, List]:
        toks = tokenize_for_bm25(text)
        if not toks:
            return {"indices": [0], "values": [0.0]}
        tf = Counter(toks)
        dl = len(toks)
        weights: Dict[int, float] = {}
        for term, freq in tf.items():
            idf = self.idf.get(term, 1.0)
            denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
            score = idf * ((freq * (self.k1 + 1.0)) / max(denom, 1e-9))
            if score > 0:
                idx = _token_to_sparse_id(term)
                weights[idx] = weights.get(idx, 0.0) + float(score)
        norm = math.sqrt(sum(v * v for v in weights.values())) or 1.0
        sorted_items = sorted(weights.items(), key=lambda x: x[0])
        return {
            "indices": [k for k, _ in sorted_items],
            "values": [round(v / norm, 6) for _, v in sorted_items],
        }

    def encode_query(self, text: str) -> Dict[str, List]:
        toks = tokenize_for_bm25(_expand_query_for_bm25(text))
        if not toks:
            return {"indices": [], "values": []}
        tf = Counter(toks)
        weights: Dict[int, float] = {}
        for term, freq in tf.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            score = idf * (1.0 + math.log(freq))
            if score > 0:
                idx = _token_to_sparse_id(term)
                weights[idx] = weights.get(idx, 0.0) + float(score)
        if not weights:
            return {"indices": [], "values": []}
        norm = math.sqrt(sum(v * v for v in weights.values())) or 1.0
        sorted_items = sorted(weights.items(), key=lambda x: x[0])
        return {
            "indices": [k for k, _ in sorted_items],
            "values": [round(v / norm, 6) for _, v in sorted_items],
        }

    def to_dict(self) -> Dict:
        return {"k1": self.k1, "b": self.b, "avg_dl": self.avg_dl, "idf": self.idf}

    @classmethod
    def from_dict(cls, data: Dict) -> "BM25SparseEncoder":
        enc = cls(k1=float(data.get("k1", 1.5)), b=float(data.get("b", 0.75)))
        enc.avg_dl = float(data.get("avg_dl", 1.0))
        enc.idf = {str(k): float(v) for k, v in data.get("idf", {}).items()}
        enc.fitted = bool(enc.idf)
        return enc


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


class HybridEmbedder:
    """
    Multilingual Hybrid Embedder (v2):
      - Primary Dense: **Pinecone Inference `multilingual-e5-large`** (1024-d, 100+ languages
        incl. Hindi Devanagari, Hinglish, Gujarati, Tamil, Telugu, English; 0 MB local download!)
      - Fallback Dense: local cached `sentence-transformers/all-MiniLM-L6-v2` (384-d)
      - Sparse Lexical: deterministic BM25 encoder for exact codes/numbers/acronyms
    """

    def __init__(
        self,
        model_name: str = "multilingual-e5-large",
        embedding_provider: str = "pinecone_inference",
        pinecone_api_key: str = "",
        local_fallback_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.model_name = model_name
        self.embedding_provider = embedding_provider
        self.pinecone_api_key = pinecone_api_key.strip()
        self.local_fallback_model = local_fallback_model
        self._use_pinecone_inf = (
            embedding_provider == "pinecone_inference"
            and bool(self.pinecone_api_key)
            and not self.pinecone_api_key.startswith("your_")
        )
        self.dimension = 1024 if self._use_pinecone_inf else 384
        self._model = None
        self._backend_name = (
            f"pinecone:{model_name}" if self._use_pinecone_inf else "uninitialized"
        )
        self._pc_client: Optional[httpx.Client] = None
        if self._use_pinecone_inf:
            self._pc_client = httpx.Client(
                timeout=20.0,
                headers={
                    "Api-Key": self.pinecone_api_key,
                    "Content-Type": "application/json",
                    "X-Pinecone-API-Version": "2025-01",
                },
            )
        self.sparse = BM25SparseEncoder()

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def _pinecone_embed(self, texts: List[str], input_type: str) -> np.ndarray:
        assert self._pc_client is not None
        vectors: List[List[float]] = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            payload = {
                "model": self.model_name,
                "parameters": {"input_type": input_type, "truncate": "END"},
                "inputs": [{"text": t} for t in batch],
            }
            resp = self._pc_client.post("https://api.pinecone.io/embed", json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"Pinecone /embed HTTP {resp.status_code}: {resp.text[:220]}")
            for item in resp.json().get("data", []):
                vectors.append(item["values"])
        arr = np.asarray(vectors, dtype=np.float32)
        self.dimension = int(arr.shape[1])
        self._backend_name = f"pinecone:{self.model_name}"
        return _l2_normalize(arr)

    def _load_local_model(self) -> None:
        if self._model is not None or self._backend_name == "hashed_fallback":
            return
        candidate = self.local_fallback_model if self._use_pinecone_inf else self.model_name
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading local dense embedding model: %s", candidate)
            try:
                self._model = SentenceTransformer(candidate, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(candidate)
            dim = (
                self._model.get_embedding_dimension()
                if hasattr(self._model, "get_embedding_dimension")
                else self._model.get_sentence_embedding_dimension()
            )
            if dim:
                self.dimension = int(dim)
            self._backend_name = candidate
            logger.info("Loaded local embedding model %s (dim=%d)", candidate, self.dimension)
        except Exception as exc:
            logger.warning(
                "Could not load SentenceTransformer %s (%s). Using deterministic hashed fallback.",
                candidate,
                exc,
            )
            self._backend_name = "hashed_fallback"
            self.dimension = 384

    def _hashed_embed(self, texts: List[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = tokenize_for_bm25(text)
            for tok in toks:
                h = zlib.crc32(tok.encode("utf-8"))
                idx = h % self.dimension
                sign = 1.0 if ((h >> 1) & 1) == 0 else -1.0
                vecs[i, idx] += sign
        return _l2_normalize(vecs)

    def encode_documents(self, texts: List[str]) -> np.ndarray:
        if self._use_pinecone_inf and self._pc_client is not None:
            try:
                return self._pinecone_embed(texts, input_type="passage")
            except Exception as exc:
                logger.warning("Pinecone Inference passage embed failed (%s); falling back locally.", exc)
                self._use_pinecone_inf = False
        self._load_local_model()
        if self._model is not None:
            arr = self._model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return np.asarray(arr, dtype=np.float32)
        return self._hashed_embed(texts)

    def encode_queries_dense(self, queries: List[str]) -> np.ndarray:
        """Batch-encode multiple sub-queries in a single API call for low latency."""
        if not queries:
            return np.zeros((0, self.dimension), dtype=np.float32)
        if self._use_pinecone_inf and self._pc_client is not None:
            try:
                return self._pinecone_embed(queries, input_type="query")
            except Exception as exc:
                logger.warning("Pinecone Inference query embed failed (%s); falling back locally.", exc)
                self._use_pinecone_inf = False
        self._load_local_model()
        if self._model is not None:
            prefixed = [
                f"{BGE_QUERY_PREFIX}{q}" if "bge" in self._backend_name.lower() else q
                for q in queries
            ]
            arr = self._model.encode(
                prefixed,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return np.asarray(arr, dtype=np.float32)
        return self._hashed_embed(queries)

    def encode_query(self, query: str) -> Tuple[List[float], Dict[str, List]]:
        dense_vec = self.encode_queries_dense([query])[0].tolist()
        sparse_vec = self.sparse.encode_query(query)
        return dense_vec, sparse_vec

    def fit_sparse(self, texts: List[str]) -> None:
        self.sparse.fit(texts)


def sparse_dot(a: Dict[str, List], b: Dict[str, List]) -> float:
    a_map = dict(zip(a.get("indices", []), a.get("values", [])))
    score = 0.0
    for idx, val in zip(b.get("indices", []), b.get("values", [])):
        if idx in a_map:
            score += a_map[idx] * val
    return float(score)
