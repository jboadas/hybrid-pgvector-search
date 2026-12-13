from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from hybrid_search.embeddings import HashingEmbedder
from hybrid_search.evaluate import evaluate, load_golden, render_report

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


async def test_hybrid_matches_or_beats_lexical_recall(engine: AsyncEngine) -> None:
    golden = load_golden(ROOT / "data/golden.jsonl")
    results = await evaluate(
        engine,
        HashingEmbedder(384),
        golden,
        k=5,
        rrf_k=60,
        candidate_limit=50,
    )
    by_mode = {result.mode: result for result in results}
    assert by_mode["hybrid"].recall >= by_mode["lexical"].recall
    assert by_mode["hybrid"].recall >= 0.80
    assert by_mode["hybrid"].mrr >= 0.50
    assert by_mode["hybrid"].ndcg > 0.0


async def test_report_contains_the_three_modes(engine: AsyncEngine) -> None:
    golden = load_golden(ROOT / "data/golden.jsonl")
    results = await evaluate(
        engine,
        HashingEmbedder(384),
        golden,
        k=5,
        rrf_k=60,
        candidate_limit=50,
    )
    report = render_report(
        results,
        k=5,
        rrf_k=60,
        embedder=HashingEmbedder(384),
        documents=120,
    )
    assert "| lexical |" in report
    assert "| vector |" in report
    assert "| hybrid |" in report
    assert "Reciprocal Rank Fusion" in report
