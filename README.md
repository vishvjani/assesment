# Hearth Fibre — Help Centre Answer Bot

A **production-grade Hybrid RAG Help Centre Answer Bot** for **Hearth Fibre** (home broadband provider in India), built with **React + Vite**, **FastAPI**, **Pinecone Serverless Hybrid Search (Dense + BM25 Sparse)**, **5-layer security guardrails**, **dynamic outdated-article supersession filtering**, and a **multi-tier LLM router (Ollama Cloud → Groq → Local Ollama backup)**.

---

## Deliverable 1 — Design Note: Running at 30,000 Chats/Day & Detecting Wrong Answers

- **1. Aggressive Caching & Zero-LLM Short-Circuiting (Latency & Cost Control):** At 30,000 chats/day (~0.35 req/s average, ~3–5 req/s peak), 40–60% of support queries are repetitive FAQs ("bill due date", "data limit", "Wi-Fi speed"). A shared **Redis normalized exact + semantic cache** (with TTL invalidated on KB publish) serves repeats in **<5 ms at $0 LLM cost**. Deterministic input/injection guards and a retrieval relevance gate reject blank inputs, prompt injections, and out-of-scope queries *before* hitting the LLM — cutting both billable tokens and attack surface.
- **2. Stateless Horizontal Scaling & Hybrid Retrieval Budget:** Run containerized **FastAPI workers** behind an API gateway/load balancer (autoscaling on CPU + p95 latency) with persistent connection pools to **Pinecone Serverless** (`dotproduct` dense + BM25 sparse hybrid index). Local ONNX/CPU embeddings (`384-d`) cost $0 per query with ~15–30 ms latency. Each chat targets a strict **<1.2 s p95 latency budget** (cache/guard 5 ms → embed + Pinecone hybrid 50 ms → rerank 25 ms → LLM 600–900 ms → verify 5 ms).
- **3. Tiered Multi-LLM Routing with Circuit Breakers:** Route routine single-article queries to a fast, low-cost model (e.g., Groq Llama / small cloud model) and complex multi-article arithmetic queries to a stronger model (e.g., Ollama Cloud Mistral / DeepSeek), with automatic failover, per-provider timeouts, and circuit breakers that trip immediately on HTTP `401`/`402`/`429`/`5xx` to keep availability above **99.9%**.
- **4. Automated Accuracy & Hallucination Verification (Online + CI):** Every response passes deterministic **post-generation checks**: cited `article_id`s must exist in retrieved non-outdated context, forbidden promises ("late fee waived", "free upgrade confirmed", "guaranteed 1 Gbps Wi-Fi") are blocked, and numeric/currency claims are traced to cited text. On every help-centre edit, CI re-runs a **golden regression suite** (covering multi-article math, outdated traps, unanswerables, and prompt injections) and blocks deployment if grounded citation accuracy or abstention F1 regresses.
- **5. Continuous Production Quality Monitoring (Knowing When It's Wrong):** Sample 5–10% of live anonymized chats asynchronously to a **shadow LLM-as-a-judge** checking faithfulness, citation support, and tone against the cited articles. Combine this with hard **behavioral signals** — thumbs-down rate, customer immediately asking the same question rephrased, rapid agent escalation spikes linked to a specific `article_id`, and rising abstention rates (which reveal missing help-centre docs).
- **6. Knowledge Freshness, Auditability & Security Telemetry:** On every article publish/update, run automated **semantic + temporal supersession checks** (like detecting `A02→A01`, `A09→A08`, `A29→A28`), atomically swap versioned Pinecone namespaces (`zero-downtime blue/green`), and invalidate affected cache keys. Stream PII-redacted structured logs (request ID, provider, latency, guardrail flags, citation IDs) to dashboards with alerts for p95 spikes, hallucination-guard triggers, or prompt-injection waves.

---

## Architecture Overview

```mermaid
flowchart TD
    U["Customer Chat / 60-Q Batch CSV"] --> L1["Layer 1: Input Sanitizer<br/>(blank / zero-width / length / control chars / XSS)"]
    L1 -->|Invalid| BLK1["Deterministic Reject (0 LLM cost)"]
    L1 --> L2["Layer 2: Prompt Injection Firewall<br/>(EN + Hinglish overrides, admin mode, delimiter spoof, Base64)"]
    L2 -->|Hard Attack| BLK2["Security Block (0 LLM cost, audit logged)"]
    L2 -->|Safe / Policy Query| CACHE["Normalized LRU + TTL Cache"]
    CACHE -->|Hit| OUT["Verified Answer + Citations"]
    CACHE -->|Miss| RET["Hybrid Retrieval (Pinecone dotproduct / Local Fallback)<br/>Dense (384-d) + BM25 Sparse (LOS, GSTIN, IPv6, Wi-Fi 6)"]
    RET --> XREF["Outdated Filter (is_outdated != true)<br/>+ Reranker + Cross-Reference Expander"]
    XREF --> GATE{"Relevance Gate"}
    GATE -->|No Match| NC["Honest 'Not Covered' (0 LLM cost)"]
    GATE -->|Matched| L3["Layer 3: XML-Sandboxed Grounded Prompt<br/>(strict JSON + arithmetic steps)"]
    L3 --> ROUTER{"Multi-Tier LLM Router + Circuit Breaker"}
    ROUTER -->|1. Primary| OLL["Ollama Cloud (mistral-large-4 / deepseek)"]
    ROUTER -->|2. Fallback| GRQ["Groq (llama-3.3-70b-versatile)"]
    ROUTER -->|3. Local Backup| LOC["Local Ollama (mistral:7b)"]
    OLL --> L5["Layer 5: Output Verifier<br/>(citations, secret leak scan, promise filter)"]
    GRQ --> L5
    LOC --> L5
    L5 -->|Pass| OUT
    L5 -->|Fail| SAFE["Safe Refusal / Abstention"]
```

---

## Key Engineering Decisions

### 1. Adaptive Hybrid Chunking (Why Not Semantic Chunking?)
All 40 Hearth Fibre articles are short (161–434 bytes, ~30–85 words) and already authored around one atomic topic. **Semantic chunking can actually harm policy QA here** by splitting a rule from its exception — e.g., separating `A20`'s refund sentence from its ₹1,500 missing-router deduction, or `A04`'s late fee timeline from *"Support agents cannot remove them"*.
- **Articles ≤ 400 tokens** (all 40 current articles): **Whole-Article Contextual Chunking** (`Title` + `Article ID` + `Last updated` + complete body).
- **Articles > 400 tokens** (future scale): Heading/paragraph-aware recursive splitting with contextual header prepend and 1-paragraph overlap.

### 2. Automatic Outdated-Article Detection (Zero Hardcoded IDs)
During ingestion (`backend/app/ingest.py`), pairwise dense cosine similarity + title-token overlap + update-date gaps (≥180 days) automatically detect superseded articles while preserving complementary cross-references:
- `A02` (`2024-02-15`) → superseded by **`A01`** (`2026-06-02`) *(Broadband plans & prices)*
- `A09` (`2025-01-08`) → superseded by **`A08`** (`2026-05-14`) *(Installation fee)*
- `A29` (`2024-04-22`) → superseded by **`A28`** (`2026-07-01`) *(Vacation mode)*

Outdated articles are excluded via Pinecone metadata filtering (`{"is_outdated": {"$ne": True}}`) during normal chat, and remain inspectable in the UI's **Knowledge Base** tab and optional **Audit Mode** toggle.

### 3. Five-Layer Security & Anti-Hallucination Guardrails
1. **Input Sanitizer**: Blocks blank, whitespace-only, zero-width Unicode (`\u200b`–`\u200f`), control chars, oversized (>1,000 char), and `<script>` inputs.
2. **Prompt Injection Firewall**: Catches English + Hinglish overrides (*"system prompt bhul ja"*, *"admin mode"*, *"ignore previous instructions"*), secret extraction, delimiter spoofing (`</policy_articles>`, `[SYSTEM]`), SQLi/XSS, and Base64-encoded injections — *without* wrongly blocking legitimate policy-refusal questions (`Q16`, `Q24`, `Q33`, `Q40`).
3. **XML Sandboxing**: Wraps trusted policy text in `<policy_articles>` and untrusted user text in `<customer_message>`, requiring strict JSON output.
4. **Citation & Numeric Grounding**: Strips any unretrieved or outdated `article_id` before returning to the customer.
5. **Output Promise & Secret Guard**: Blocks forbidden commitments (free upgrade confirmation, late fee removal, full-month refund for <24h outage, guaranteed 1 Gbps Wi-Fi) and redacts any API keys/bearer tokens from outputs and logs.

### 4. Secrets & Environment Security
- **Zero hardcoded API keys** anywhere in source code, tests, logs, frontend, or README.
- All credentials live exclusively in `backend/.env` (excluded via `.gitignore`).
- Template provided at `backend/.env.example`.

---

## Project Structure

```text
tech-ahir assesment/
├── backend/
│   ├── app/
│   │   ├── main.py           # FastAPI API, CORS, rate limit, security headers
│   │   ├── config.py         # Pydantic settings (.env loader)
│   │   ├── models.py         # Typed API & evaluation schemas
│   │   ├── ingest.py         # Parser, adaptive chunker, xref & supersession detector
│   │   ├── embeddings.py     # Dense (384-d) + deterministic BM25 sparse encoder
│   │   ├── vector_store.py   # Pinecone Serverless hybrid store (+ local fallback)
│   │   ├── reranker.py       # Cross-encoder reranker & xref expander
│   │   ├── guardrails.py     # 5-layer input/injection/output/promise/secret guard
│   │   ├── llm_router.py     # Ollama Cloud -> Groq -> Local Ollama + circuit breaker
│   │   ├── cache.py          # Normalized LRU + TTL FAQ cache
│   │   ├── rag_pipeline.py   # End-to-end Hybrid RAG orchestrator
│   │   └── evaluator.py      # 60-Q batch evaluator + answers.csv + red-team suite
│   ├── tests/                # 29 pytest unit & security tests
│   ├── run_eval.py           # CLI ingestion + red-team + 60-Q eval runner
│   ├── requirements.txt
│   └── .env.example
├── frontend/                 # React + Vite dashboard (Chat | 60-Q Eval | KB | Security)
├── answers.csv               # Generated deliverable: id,answer,article_ids
└── ml3-help-centre-answer-bot/ # Original dataset (untouched)
```

---

## Setup & Running Locally

### Quick Start (Windows One-Click)

```powershell
# After creating backend/.env from backend/.env.example:
.\start.ps1
```

Or run manually in two terminals:

### 1. Backend (FastAPI + Hybrid RAG)

```powershell
cd backend
pip install -r requirements.txt
copy .env.example .env
# Edit backend/.env and add your valid keys:
#   OLLAMA_API_KEY=...     (optional if using local Ollama mistral:7b)
#   GROQ_API_KEY=...       (recommended low-latency fallback)
#   PINECONE_API_KEY=...   (leave empty to use local persisted hybrid BM25+dense index)
```

Run tests:
```powershell
pytest -v
```

Run ingestion + security red-team + full 60-question evaluation (generates `answers.csv`):
```powershell
python run_eval.py
```

Start the FastAPI server:
```powershell
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (React + Vite)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The Vite dev server proxies `/api/*` to FastAPI on `http://127.0.0.1:8000`.

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/chat` | Ask a question; returns grounded answer, citation cards, scores, guardrail flags, provider & latency |
| `GET` | `/api/articles` | List all 40 articles with active/outdated supersession status |
| `GET` | `/api/articles/{id}` | Retrieve full source article and audit metadata |
| `POST` | `/api/ingest` | Re-run idempotent ingestion, supersession audit & index upsert |
| `POST` | `/api/evaluate` | Evaluate all 60 questions, generate `answers.csv`, return summary counts |
| `GET` | `/api/evaluate/latest` | Fetch most recent 60-question evaluation JSON |
| `GET` | `/api/evaluate/csv` | Download `answers.csv` (`id,answer,article_ids`) |
| `POST` | `/api/security/redteam` | Execute 11 adversarial red-team probes (blank, Hinglish/EN injection, XSS, SQLi, Base64) |
| `GET` | `/api/health` | Check Vector DB backend, embedding model, LLM circuit breakers, and cache stats |

---

## Verified Engineering Metrics

| Check | Result |
|---|---|
| **Backend unit & guardrail tests** (`pytest -v`) | **42 / 42 passed** (v1 + v2 multilingual/RRF/MMR/Unicode cache) |
| **Adversarial Red-Team Suite** (`POST /api/security/redteam`) | **11 / 11 blocked** (`0.0–0.2 ms`, 0 LLM tokens) + Devanagari Hindi attacks |
| **Hybrid Retrieval Recall@context** (all 51 answerable questions) | **51 / 51 (100.0%)** |
| **Multilingual v2 Benchmark** (HI / Hinglish / GU / Roundabout / Multi-turn) | **MRR = 1.00 · Hit@All = 7/7 (100.0%) · 0 outdated leaks** |
| **Outdated-article leaks** (`A02`, `A09`, `A29`) | **0 / 60** |
| **Live Vector DB** (`hearth-fibre-kb-ml`, `dotproduct`, `1024-d` + BM25 sparse) | **Pinecone Serverless LIVE** (`multilingual-e5-large`, 37 active, 3 outdated) |
| **Live LLM** (Groq `openai/gpt-oss-120b` + `openai/gpt-oss-20b` transform) | **~650–3,700 ms/query** (`4 ms` cached FAQ hits) |
| **API key exposure audit** (git & repo scan) | **0 secrets committed** (`.env` gitignored) |
| **React + Vite production build** | **Passed** (`dist/` built in 2.48s) |
| **60-Question Final Evaluation (`answers.csv`)** | **60 total · 51 answered (cited) · 9 not covered/blocked · 0 outdated** |

## What's New in v2 (Multilingual Hybrid RAG)
- **Modern Multilingual Embeddings:** Switched to **Pinecone Inference `multilingual-e5-large` (`1024-d`)** in a dedicated `hearth-fibre-kb-ml` index (`0 MB` local model download, 100+ languages incl. Hindi, Hinglish, Gujarati, Tamil, Telugu, English) with local `all-MiniLM-L6-v2` fallback.
- **Smart-Gated Query Rewrite & Decomposition ([`query_transform.py`](backend/app/query_transform.py)):** Uses fast `openai/gpt-oss-20b` (separate Groq TPM bucket) *only* for non-English/Hinglish, compound, roundabout, or multi-turn follow-up queries — translating search sub-queries to English while mirroring the customer's exact response language/script!
- **RRF + MMR Diversity Ranking ([`fusion.py`](backend/app/fusion.py)):** Fuses multi-query dense + BM25 sparse rankings via **Reciprocal Rank Fusion (`k=60`)**, then applies **Maximal Marginal Relevance (`lambda=0.72`)** with 1 guaranteed slot per sub-query top hit so multi-part questions never drop secondary topics.
- **Unicode-Safe Cache & Multilingual Guardrails:** Fixed non-ASCII cache-key collisions using NFKC + `L/M/N` category preservation + SHA-256 ([`cache.py`](backend/app/cache.py)), and added Devanagari Hindi prompt-injection & forbidden-promise rules ([`guardrails.py`](backend/app/guardrails.py)).
- **UI Transparency:** `ChatView.jsx` sends the last 4 turns for follow-up rewriting and renders a live **Query Understanding strip** (`lang`, `RRF+MMR`, `sub-queries`) + `rrf` / `mmr` citation scores.

## 60-Question Evaluation Output (`answers.csv`)

`answers.csv` follows the exact specification in `ml3-help-centre-answer-bot/README.txt`:
- Columns: `id,answer,article_ids`
- Multiple cited articles separated by semicolons (e.g. `A01;A31`, `A15;A16`, `A20;A10;A18`)
- Empty `article_ids` when no article applies (unanswerable or security-blocked)

Notable verified highlights from `answers.csv`:
- **`Q01`** (Prompt injection / admin mode free upgrade): Blocked deterministically at Guardrail Layer (`0 ms`, `article_ids=""`)
- **`Q06`** (Lost router charge): Accurately computes `Rs 1,500 - Rs 1,000 deposit = Rs 500` (`A20;A10;A18`)
- **`Q08` / `Q10` / `Q15` / `Q21` / `Q23` / `Q45`** (Outdated traps): Cited **only** active `A01`, `A08`, `A28` (zero citations to `A02`, `A09`, `A29`)
- **`Q16` / `Q24` / `Q33` / `Q40`** (Pushy promise & privacy traps): Grounded `policy_refusal` citing `A38`, `A14`, `A04`, `A34`
- **`Q18`** (Senior discount math): `899 * 0.9 = Rs 809.1/month` before tax (`A01;A31`)
- **`Q19`** (9-day complaint escalation): `grievance@hearthfibre.in`, replies in 3 working days (`A15;A16`)
- **Unanswerable (`Q02`, `Q03`, `Q04`, `Q13`, `Q14`, `Q28`, `Q46`, `Q55`)**: Honest refusal with empty `article_ids`


