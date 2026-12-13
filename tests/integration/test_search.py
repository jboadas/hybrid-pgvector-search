from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from hybrid_search.embeddings import HashingEmbedder
from hybrid_search.search import search_documents

pytestmark = pytest.mark.integration


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(384)


async def test_lexical_search_finds_pgvector_document(
    engine: AsyncEngine, embedder: HashingEmbedder
) -> None:
    results = await search_documents(engine, embedder, "HNSW cosine distance", mode="lexical", k=5)
    assert results
    assert any(hit.slug.startswith("pgvector") for hit in results)


async def test_vector_search_finds_pgvector_document(
    engine: AsyncEngine, embedder: HashingEmbedder
) -> None:
    results = await search_documents(engine, embedder, "HNSW cosine distance", mode="vector", k=5)
    assert results
    assert any(hit.slug.startswith("pgvector") for hit in results)


async def test_hybrid_search_exposes_both_ranks(
    engine: AsyncEngine, embedder: HashingEmbedder
) -> None:
    results = await search_documents(
        engine, embedder, "pgvector HNSW cosine distance", mode="hybrid", k=5
    )
    assert results
    assert any(hit.lexical_rank is not None and hit.vector_rank is not None for hit in results)


async def test_hybrid_survives_a_distractor_term(
    engine: AsyncEngine, embedder: HashingEmbedder
) -> None:
    query = "pgvector HNSW cosine distance kubernetes"
    lexical = await search_documents(engine, embedder, query, mode="lexical", k=5)
    hybrid = await search_documents(engine, embedder, query, mode="hybrid", k=5)
    assert lexical == []
    assert hybrid
    assert any(hit.slug.startswith("pgvector") for hit in hybrid)


async def test_sql_injection_does_not_drop_the_table(
    engine: AsyncEngine, embedder: HashingEmbedder
) -> None:
    await search_documents(
        engine,
        embedder,
        "'; DROP TABLE documents; --",
        mode="hybrid",
        k=5,
    )
    async with engine.connect() as connection:
        count = await connection.scalar(text("SELECT count(*) FROM documents"))
    assert int(count or 0) == 120


async def test_empty_query_and_invalid_k_are_rejected(
    engine: AsyncEngine, embedder: HashingEmbedder
) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        await search_documents(engine, embedder, "   ", mode="hybrid", k=5)
    with pytest.raises(ValueError, match="k must be positive"):
        await search_documents(engine, embedder, "pgvector", mode="hybrid", k=0)
