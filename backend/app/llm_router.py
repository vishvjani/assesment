from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.config import Settings
from app.guardrails import redact_secrets

logger = logging.getLogger(__name__)


@dataclass
class ProviderHealth:
    name: str
    model: str
    enabled: bool
    failures: int = 0
    consecutive_failures: int = 0
    successes: int = 0
    last_error: Optional[str] = None
    last_latency_ms: float = 0.0
    circuit_open_until: float = 0.0
    failure_threshold: int = 3
    cooldown_seconds: float = 60.0

    def is_available(self) -> bool:
        if not self.enabled:
            return False
        return time.monotonic() >= self.circuit_open_until

    def record_success(self, latency_ms: float) -> None:
        self.successes += 1
        self.consecutive_failures = 0
        self.last_latency_ms = round(latency_ms, 1)
        self.last_error = None
        self.circuit_open_until = 0.0

    def record_failure(self, err: str, trip_immediately: bool = False, cooldown: Optional[float] = None) -> None:
        self.failures += 1
        self.consecutive_failures += 1
        self.last_error = err[:180]
        if trip_immediately or self.consecutive_failures >= self.failure_threshold:
            self.circuit_open_until = time.monotonic() + (cooldown or self.cooldown_seconds)

    def status_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model,
            "enabled": self.enabled,
            "circuit_state": "open" if (self.enabled and not self.is_available()) else "closed",
            "successes": self.successes,
            "failures": self.failures,
            "consecutive_failures": self.consecutive_failures,
            "last_latency_ms": self.last_latency_ms,
            "last_error": self.last_error,
        }


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Robustly parse strict JSON even if a model wraps it in markdown fences."""
    if not raw_text:
        return None
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Tail-truncation recovery: extract fields cleanly if local model hit num_predict mid-JSON
    ans_m = re.search(r'"answer"\s*:\s*"((?:\\.|[^"\\])*)"', text, re.S)
    if ans_m:
        status_m = re.search(r'"status"\s*:\s*"([^"]+)"', text)
        ids_m = re.search(r'"article_ids"\s*:\s*\[([^\]]*)', text)
        ids = re.findall(r'A(?:0[1-9]|[1-3]\d|40)', ids_m.group(1)) if ids_m else []
        try:
            ans_text = json.loads(f'"{ans_m.group(1)}"')
        except json.JSONDecodeError:
            ans_text = ans_m.group(1).replace('\\"', '"')
        return {
            "status": status_m.group(1) if status_m else "answered",
            "answer": ans_text,
            "article_ids": ids,
            "confidence": 0.7,
            "calculation_steps": [],
        }
    return None


class DualLLMRouter:
    """
    Production multi-tier LLM router with circuit breakers:
      1. Primary:  Ollama Cloud (configurable OLLAMA_MODEL: mistral-large-4 / deepseek-v4.1-flash:1214)
      2. Fallback: Groq (ultra-low-latency GROQ_MODEL: llama-3.3-70b-versatile)
      3. Backup:   Local Ollama daemon (LOCAL_OLLAMA_MODEL: mistral:7b at 127.0.0.1:11434)

    Auth/billing errors (HTTP 401/402) immediately open the circuit breaker for 5 min
    so subsequent customer requests never waste latency on broken/unfunded cloud keys.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.secrets = settings.secret_values()
        self.ollama_health = ProviderHealth(
            name="ollama_cloud",
            model=settings.ollama_model,
            enabled=settings.ollama_enabled,
        )
        self.groq_health = ProviderHealth(
            name="groq",
            model=settings.groq_model,
            enabled=settings.groq_enabled,
        )
        self.local_ollama_health = ProviderHealth(
            name="ollama_local",
            model=settings.local_ollama_model,
            enabled=settings.local_ollama_enabled,
            failure_threshold=2,
            cooldown_seconds=30.0,
        )
        # Persistent HTTP clients reuse TCP/TLS connections for lower latency
        self._local_client = httpx.Client(
            timeout=settings.local_ollama_timeout_seconds,
            trust_env=False,
        )
        self._cloud_client = httpx.Client(timeout=settings.ollama_timeout_seconds)
        self._groq_client = httpx.Client(timeout=settings.groq_timeout_seconds)

    def warmup_local(self) -> None:
        """Preload local Ollama model into RAM so the first user chat has no cold-start delay."""
        if not self.local_ollama_health.enabled:
            return
        try:
            base = self.settings.local_ollama_base.rstrip("/")
            url = f"{base}/generate"
            self._local_client.post(
                url,
                json={
                    "model": self.settings.local_ollama_model,
                    "prompt": "hi",
                    "stream": False,
                    "keep_alive": "30m",
                    "options": {"num_predict": 1, "num_ctx": 1536},
                },
                timeout=60.0,
            )
            logger.info("Warmed up local Ollama model '%s' in RAM (keep_alive=30m).", self.settings.local_ollama_model)
        except Exception as exc:
            logger.info("Local Ollama warmup skipped (%s).", exc)

    def _call_ollama_cloud(self, messages: List[Dict[str, str]]) -> Tuple[str, float]:
        t0 = time.perf_counter()
        base = self.settings.ollama_api_base.rstrip("/")
        url = f"{base}/chat" if not base.endswith("/chat") else base
        headers = {
            "Authorization": f"Bearer {self.settings.ollama_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.ollama_model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0, "num_predict": 420},
        }
        resp = self._cloud_client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            safe_body = redact_secrets(resp.text[:220], self.secrets)
            raise RuntimeError(f"Ollama Cloud HTTP {resp.status_code}: {safe_body}")
        data = resp.json()
        content = data.get("message", {}).get("content") or data.get("response") or ""
        return content, (time.perf_counter() - t0) * 1000.0

    def _call_groq(self, messages: List[Dict[str, str]], model_override: Optional[str] = None, max_tokens: int = 700) -> Tuple[str, float]:
        t0 = time.perf_counter()
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_override or self.settings.groq_model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        last_err = ""
        for attempt in range(4):
            resp = self._groq_client.post(url, headers=headers, json=payload)
            if resp.status_code == 429 and attempt < 3:
                retry_hdr = resp.headers.get("retry-after")
                try:
                    wait_s = float(retry_hdr) if retry_hdr else (8.0 * (attempt + 1))
                except ValueError:
                    wait_s = 8.0 * (attempt + 1)
                wait_s = min(30.0, max(2.0, wait_s + 0.5))
                logger.info("Groq HTTP 429 (TPM limit); backing off %.1fs (attempt %d/3)", wait_s, attempt + 1)
                time.sleep(wait_s)
                continue
            if resp.status_code >= 400:
                safe_body = redact_secrets(resp.text[:220], self.secrets)
                last_err = f"Groq HTTP {resp.status_code}: {safe_body}"
                raise RuntimeError(last_err)
            data = resp.json()
            return data["choices"][0]["message"]["content"], (time.perf_counter() - t0) * 1000.0
        raise RuntimeError(last_err or "Groq HTTP 429: Rate limit persisted after retries")

    def _call_local_ollama(self, messages: List[Dict[str, str]]) -> Tuple[str, float]:
        t0 = time.perf_counter()
        base = self.settings.local_ollama_base.rstrip("/")
        url = f"{base}/chat" if not base.endswith("/chat") else base
        payload = {
            "model": self.settings.local_ollama_model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "keep_alive": "30m",
            "options": {
                "temperature": 0.0,
                "num_predict": 260,
                "num_ctx": 1536,
            },
        }
        resp = self._local_client.post(url, json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"Local Ollama HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        content = data.get("message", {}).get("content") or data.get("response") or ""
        return content, (time.perf_counter() - t0) * 1000.0

    def generate_json(
        self,
        messages: List[Dict[str, str]],
    ) -> Tuple[Dict[str, Any], str, str, float]:
        providers = [
            ("ollama_cloud", self.ollama_health, self._call_ollama_cloud),
            ("groq", self.groq_health, self._call_groq),
            ("ollama_local", self.local_ollama_health, self._call_local_ollama),
        ]
        errors: List[str] = []

        for name, health, caller in providers:
            if not health.is_available():
                continue
            try:
                raw, latency_ms = caller(messages)
                parsed = extract_json_object(raw)
                if not parsed or "answer" not in parsed:
                    preview = redact_secrets(raw[:160].replace("\n", " "), self.secrets)
                    raise ValueError(f"Model returned invalid JSON or missing 'answer' key | raw={preview}")
                health.record_success(latency_ms)
                return parsed, name, health.model, latency_ms
            except Exception as exc:
                safe_err = redact_secrets(str(exc), self.secrets)
                is_auth_or_billing = any(code in safe_err for code in ("HTTP 401", "HTTP 402", "HTTP 403"))
                health.record_failure(
                    safe_err,
                    trip_immediately=is_auth_or_billing,
                    cooldown=300.0 if is_auth_or_billing else None,
                )
                errors.append(f"{name}: {safe_err}")
                logger.warning("LLM provider '%s' failed: %s", name, safe_err)

        raise RuntimeError(
            "All configured LLM providers failed: " + " | ".join(errors or ["no provider enabled"])
        )

    def generate_transform_json(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Run lightweight Query Rewrite & Decomposition on a fast separate TPM bucket."""
        if self.groq_health.is_available():
            raw, _ = self._call_groq(
                messages,
                model_override=self.settings.groq_transform_model,
                max_tokens=450,
            )
            parsed = extract_json_object(raw)
            if parsed:
                return parsed
            raise ValueError("Invalid JSON from transform model")
        parsed, _, _, _ = self.generate_json(messages)
        return parsed

    def health_summary(self) -> Dict[str, Any]:
        return {
            "primary": self.ollama_health.status_dict(),
            "fallback": self.groq_health.status_dict(),
            "local_backup": self.local_ollama_health.status_dict(),
        }
