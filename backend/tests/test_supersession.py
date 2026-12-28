from __future__ import annotations

from pathlib import Path

from app.config import get_settings
from app.embeddings import HybridEmbedder
from app.ingest import detect_supersessions, load_articles


def test_detects_all_three_outdated_pairs_without_hardcoding():
    settings = get_settings()
    articles_dir: Path = settings.resolve_path(settings.articles_dir)
    articles = load_articles(articles_dir)
    assert len(articles) == 40

    embedder = HybridEmbedder(
        model_name=settings.local_fallback_embedding_model,
        embedding_provider="local",
    )
    vecs = embedder.encode_documents([a.contextual_text for a in articles])
    pairs = detect_supersessions(articles, vecs)
    mapping = {p["outdated_id"]: p["superseded_by"] for p in pairs}

    assert mapping.get("A02") == "A01", f"Expected A02->A01, got {mapping}"
    assert mapping.get("A09") == "A08", f"Expected A09->A08, got {mapping}"
    assert mapping.get("A29") == "A28", f"Expected A29->A28, got {mapping}"

    # Verify complementary articles are NOT falsely marked outdated
    by_id = {a.article_id: a for a in articles}
    for active_id in ("A01", "A08", "A10", "A15", "A16", "A18", "A20", "A28", "A36", "A39"):
        assert by_id[active_id].is_outdated is False, f"{active_id} should remain active!"
