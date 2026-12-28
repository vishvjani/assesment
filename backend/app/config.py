from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
ENV_FILE = BACKEND_DIR / ".env"

# Ensure backend/.env values take precedence over any stale OS-level keys
if ENV_FILE.exists():
    load_dotenv(dotenv_path=str(ENV_FILE), override=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Primary LLM: Ollama Cloud (set OLLAMA_CLOUD_ENABLED=true when account has credits)
    ollama_api_base: str = "https://ollama.com/api"
    ollama_api_key: str = ""
    ollama_cloud_enabled_flag: bool = Field(default=True, alias="OLLAMA_CLOUD_ENABLED")
    ollama_model: str = "mistral-large-4"
    ollama_timeout_seconds: float = 15.0

    # Active LLM: Groq (fast flagship generator + lightweight transform model on separate TPM bucket)
    groq_api_key: str = ""
    groq_enabled_flag: bool = Field(default=True, alias="GROQ_ENABLED")
    groq_model: str = "openai/gpt-oss-120b"
    groq_transform_model: str = "openai/gpt-oss-20b"
    groq_timeout_seconds: float = 15.0

    # Local Ollama backup (optional zero-API-cost fallback)
    local_ollama_base: str = "http://127.0.0.1:11434/api"
    local_ollama_model: str = "mistral:7b"
    local_ollama_enabled: bool = False
    local_ollama_timeout_seconds: float = 90.0

    # Pinecone Hybrid Vector DB (v2 uses clean 1024-d multilingual index)
    pinecone_api_key: str = ""
    pinecone_index_name: str = "hearth-fibre-kb-ml"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_namespace: str = "help-centre-v2-ml"

    # Embeddings: Pinecone Inference `multilingual-e5-large` (1024-d, 100+ languages, 0 MB local RAM)
    # Fallback: local `sentence-transformers/all-MiniLM-L6-v2` (384-d) when offline/no Pinecone key
    embedding_provider: str = "pinecone_inference"
    embedding_model: str = "multilingual-e5-large"
    local_fallback_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Hybrid retrieval + RRF + MMR tuning
    hybrid_alpha: float = Field(default=0.62, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=200)
    mmr_lambda: float = Field(default=0.72, ge=0.0, le=1.0)
    enable_query_transform: bool = True
    top_k_per_query: int = 8
    top_k_retrieve: int = 10
    top_k_final: int = 6

    # Data paths (relative to backend/ unless absolute)
    articles_dir: str = "../ml3-help-centre-answer-bot/articles"
    questions_csv: str = "../ml3-help-centre-answer-bot/questions.csv"
    answers_csv: str = "../answers.csv"
    local_data_dir: str = "data"

    # Security / Rate limiting / Caching
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60
    cache_ttl_seconds: int = 900
    cache_max_size: int = 512
    max_question_length: int = 1000
    min_relevance_score: float = 0.14
    log_level: str = "INFO"

    def resolve_path(self, raw: str) -> Path:
        p = Path(raw)
        return p if p.is_absolute() else (BACKEND_DIR / p).resolve()

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def pinecone_enabled(self) -> bool:
        key = self.pinecone_api_key.strip()
        return bool(key) and not key.startswith("your_")

    @property
    def ollama_enabled(self) -> bool:
        if not self.ollama_cloud_enabled_flag:
            return False
        key = self.ollama_api_key.strip()
        return bool(key) and not key.startswith("your_")

    @property
    def groq_enabled(self) -> bool:
        if not self.groq_enabled_flag:
            return False
        key = self.groq_api_key.strip()
        return bool(key) and not key.startswith("your_")

    def secret_values(self) -> List[str]:
        """Return active secret strings solely for log/output redaction checks."""
        secrets: List[str] = []
        for val in (self.ollama_api_key, self.groq_api_key, self.pinecone_api_key):
            cleaned = val.strip()
            if len(cleaned) >= 12 and not cleaned.startswith("your_"):
                secrets.append(cleaned)
        return secrets


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
