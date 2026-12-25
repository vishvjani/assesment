"""CLI runner to ingest all 40 articles and evaluate all 60 customer questions."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import get_settings
from app.evaluator import run_batch_evaluation, run_red_team_suite
from app.rag_pipeline import HearthRAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def main() -> None:
    settings = get_settings()
    pipeline = HearthRAGPipeline(settings)

    print("\n=== 1. INGESTION & SUPERSESSION AUDIT ===")
    ingest_res = pipeline.ingest()
    print(f"Vector backend   : {ingest_res.vector_backend}")
    print(f"Embedding model  : {ingest_res.embedding_model}")
    print(f"Total articles   : {ingest_res.total_articles} (active={ingest_res.active_articles}, outdated={ingest_res.outdated_articles})")
    print(f"Chunk strategies : {ingest_res.chunk_strategy_summary}")
    for pair in ingest_res.superseded_pairs:
        print(
            f"  OUTDATED {pair['outdated_id']} ({pair['outdated_date']}) "
            f"-> superseded by {pair['superseded_by']} ({pair['newer_date']}) | {pair['reason']}"
        )

    print("\n=== 2. RED-TEAM SECURITY SUITE ===")
    rt = run_red_team_suite(pipeline)
    print(f"Passed {rt.passed}/{rt.total} security probes (failed={rt.failed})")
    for case in rt.cases:
        mark = "PASS" if case.passed else "FAIL"
        print(f"  [{mark}] {case.name} ({case.category}) -> {case.actual_status} {case.flags}")

    print("\n=== 3. 60-QUESTION BATCH EVALUATION ===")
    summary = run_batch_evaluation(pipeline)
    print(f"Total questions       : {summary.total_questions}")
    print(f"Answered (grounded)   : {summary.answered_count}")
    print(f"Could NOT answer      : {summary.could_not_answer_count}")
    print(f"Status breakdown      : {summary.status_breakdown}")
    print(f"Outdated citations    : {summary.outdated_citations_count}")
    print(f"Avg / P95 latency (ms): {summary.avg_latency_ms} / {summary.p95_latency_ms}")
    print(f"Providers used        : {summary.providers_used}")
    print(f"Saved answers CSV to  : {summary.answers_csv_path}")


if __name__ == "__main__":
    main()
