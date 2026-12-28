from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.models import ArticleRecord

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "for", "and", "or", "if", "at", "by", "with", "as", "it",
    "its", "your", "you", "our", "we", "this", "that", "from", "can", "will",
    "do", "does", "not", "no", "all", "any", "per", "has", "have", "get",
}

ARTICLE_HEADER_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
ARTICLE_ID_RE = re.compile(r"^Article:\s*(A\d+)\s*$", re.MULTILINE | re.IGNORECASE)
UPDATED_RE = re.compile(r"^Last updated:\s*(\d{4}-\d{2}-\d{2})\s*$", re.MULTILINE | re.IGNORECASE)


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) >= 2 and t not in STOPWORDS}


def parse_article_file(path: Path) -> ArticleRecord:
    raw = path.read_text(encoding="utf-8").strip()
    sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    title_m = ARTICLE_HEADER_RE.search(raw)
    id_m = ARTICLE_ID_RE.search(raw)
    upd_m = UPDATED_RE.search(raw)

    title = title_m.group(1).strip() if title_m else path.stem
    article_id = id_m.group(1).upper() if id_m else path.stem.upper()
    last_updated = upd_m.group(1).strip() if upd_m else "1970-01-01"

    dt = datetime.strptime(last_updated, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    last_updated_ts = int(dt.timestamp())

    # Strip header metadata lines to isolate clean body
    lines = raw.splitlines()
    body_lines: List[str] = []
    for line in lines:
        s = line.strip()
        if s.startswith("# ") and title in s:
            continue
        if ARTICLE_ID_RE.match(s) or UPDATED_RE.match(s):
            continue
        body_lines.append(line)
    body = "\n".join(body_lines).strip()

    # Contextual header prepend preserves policy context & exceptions atomically.
    # For larger future articles (>400 est. tokens), adaptive heading/paragraph chunking
    # can split safely while keeping this contextual header on every chunk.
    token_estimate = max(1, int(len(body.split()) * 1.35))
    chunk_strategy = "whole_article_contextual" if token_estimate <= 400 else "adaptive_section_split"

    contextual_text = (
        f"Title: {title}\n"
        f"Article: {article_id} | Last updated: {last_updated}\n"
        f"{body}"
    )

    return ArticleRecord(
        article_id=article_id,
        title=title,
        last_updated=last_updated,
        last_updated_ts=last_updated_ts,
        content=body,
        contextual_text=contextual_text,
        chunk_strategy=chunk_strategy,
        sha256=sha256,
        token_estimate=token_estimate,
    )


def load_articles(articles_dir: Path) -> List[ArticleRecord]:
    if not articles_dir.exists():
        raise FileNotFoundError(f"Articles directory not found: {articles_dir}")
    paths = sorted(articles_dir.glob("*.md"))
    articles = [parse_article_file(p) for p in paths]
    detect_cross_references(articles)
    return articles


def detect_cross_references(articles: List[ArticleRecord]) -> None:
    """Detect explicit cross-references between articles (e.g. 'see Grievance officer')."""
    title_map = {a.article_id: a for a in articles}
    for art in articles:
        body_low = art.content.lower()
        refs: List[str] = []
        for other_id, other in title_map.items():
            if other_id == art.article_id:
                continue
            other_title = other.title.lower()
            age_gap_days = abs(art.last_updated_ts - other.last_updated_ts) / 86400.0
            # Explicit article ID mention (e.g., "A16")
            if re.search(rf"\b{re.escape(other_id.lower())}\b", body_low):
                refs.append(other_id)
                continue
            # Explicit directive reference ("see <title>", "refer to <title>", "escalate ... <title>")
            if len(other_title) >= 12 and re.search(
                rf"\b(?:see|refer\s+to|escalate(?:\s+\w+){{0,4}}\s+to(?:\s+our)?)\s+{re.escape(other_title)}\b",
                body_low,
            ):
                refs.append(other_id)
                continue
            # Natural title match only counts as companion xref if articles are close in date (<180d)
            if len(other_title) >= 12 and age_gap_days < 180 and other_title in body_low:
                refs.append(other_id)
        art.cross_refs = sorted(set(refs))


def _is_superseded_pair(
    newer: ArticleRecord,
    older: ArticleRecord,
    cosine_sim: float,
    min_age_gap_days: int = 300,
) -> Tuple[bool, str]:
    """Heuristic semantic + temporal supersession check without hardcoded IDs."""
    gap_days = (newer.last_updated_ts - older.last_updated_ts) / 86400.0
    if gap_days < min_age_gap_days:
        return False, ""

    # Never mark an article outdated if the newer article explicitly cross-references it
    if older.article_id in newer.cross_refs:
        return False, ""

    newer_title_tokens = _content_tokens(newer.title)
    older_title_tokens = _content_tokens(older.title)
    title_overlap = (
        len(newer_title_tokens & older_title_tokens)
        / max(1, min(len(newer_title_tokens), len(older_title_tokens)))
    )

    newer_body_tokens = _content_tokens(newer.content)
    older_body_tokens = _content_tokens(older.content)
    body_jaccard = (
        len(newer_body_tokens & older_body_tokens)
        / max(1, len(newer_body_tokens | older_body_tokens))
    )

    # Strong match: >=180 days newer + matching topic title tokens + strong semantic similarity
    if cosine_sim >= 0.58 and title_overlap >= 0.50:
        reason = (
            f"Semantic similarity {cosine_sim:.2f}, title overlap {title_overlap:.2f}, "
            f"body overlap {body_jaccard:.2f}, newer by {int(gap_days)} days"
        )
        return True, reason

    # Alternate signal: very high semantic similarity + substantial body overlap (even if retitled)
    if cosine_sim >= 0.78 and body_jaccard >= 0.25:
        reason = (
            f"High semantic match {cosine_sim:.2f}, body overlap {body_jaccard:.2f}, "
            f"newer by {int(gap_days)} days"
        )
        return True, reason

    return False, ""


def detect_supersessions(
    articles: List[ArticleRecord],
    dense_embeddings: np.ndarray,
) -> List[Dict[str, str]]:
    """
    Automatically flag older conflicting articles superseded by newer ones.
    Updates ArticleRecord instances in place and returns audit pairs.
    """
    # Reset previous flags
    for art in articles:
        art.is_outdated = False
        art.superseded_by = None
        art.supersession_reason = None

    # Normalized dot product matrix == cosine similarity
    norms = np.linalg.norm(dense_embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normed = dense_embeddings / norms
    sim_matrix = normed @ normed.T

    n = len(articles)
    candidates: List[Tuple[float, int, int, str]] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            newer, older = articles[i], articles[j]
            if newer.last_updated_ts <= older.last_updated_ts:
                continue
            matched, reason = _is_superseded_pair(newer, older, float(sim_matrix[i, j]))
            if matched:
                candidates.append((float(sim_matrix[i, j]), i, j, reason))

    # Pick strongest newer replacement for each older article
    candidates.sort(key=lambda x: (articles[x[1]].last_updated_ts, x[0]), reverse=True)
    superseded_pairs: List[Dict[str, str]] = []
    for _, newer_idx, older_idx, reason in candidates:
        older = articles[older_idx]
        newer = articles[newer_idx]
        if older.is_outdated or newer.is_outdated:
            continue
        older.is_outdated = True
        older.superseded_by = newer.article_id
        older.supersession_reason = reason
        superseded_pairs.append(
            {
                "outdated_id": older.article_id,
                "outdated_title": older.title,
                "outdated_date": older.last_updated,
                "superseded_by": newer.article_id,
                "newer_title": newer.title,
                "newer_date": newer.last_updated,
                "reason": reason,
            }
        )

    return superseded_pairs


def build_adaptive_chunks(articles: List[ArticleRecord]) -> List[ArticleRecord]:
    """
    Adaptive Hybrid Chunking:
    - Articles <= 400 tokens (all 40 current Hearth Fibre articles): whole-article contextual chunk
      so policy rules and exceptions are never separated.
    - Larger future articles: split along Markdown subheadings / paragraphs with contextual header
      and one-paragraph overlap.
    """
    chunks: List[ArticleRecord] = []
    for art in articles:
        if art.token_estimate <= 400:
            chunks.append(art)
            continue

        paragraphs = [p.strip() for p in re.split(r"\n{2,}", art.content) if p.strip()]
        buf: List[str] = []
        buf_words = 0
        for para in paragraphs:
            w = len(para.split())
            if buf and buf_words + w > 280:
                chunk_body = "\n\n".join(buf)
                chunk_copy = art.model_copy(
                    update={
                        "content": chunk_body,
                        "contextual_text": (
                            f"Title: {art.title}\n"
                            f"Article: {art.article_id} | Last updated: {art.last_updated}\n"
                            f"{chunk_body}"
                        ),
                        "chunk_strategy": "adaptive_section_split",
                    }
                )
                chunks.append(chunk_copy)
                # Keep last paragraph as overlap to preserve rule-exception continuity
                buf = [buf[-1], para]
                buf_words = len(buf[0].split()) + w
            else:
                buf.append(para)
                buf_words += w

        if buf:
            chunk_body = "\n\n".join(buf)
            chunks.append(
                art.model_copy(
                    update={
                        "content": chunk_body,
                        "contextual_text": (
                            f"Title: {art.title}\n"
                            f"Article: {art.article_id} | Last updated: {art.last_updated}\n"
                            f"{chunk_body}"
                        ),
                        "chunk_strategy": "adaptive_section_split",
                    }
                )
            )
    return chunks
