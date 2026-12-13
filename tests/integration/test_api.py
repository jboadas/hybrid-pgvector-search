from __future__ import annotations

import pytest
from httpx import AsyncClient

pytestmark = pytest.mark.integration


async def test_health_reports_pgvector(client: AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["pgvector"]


async def test_stats_reports_corpus_size(client: AsyncClient) -> None:
    response = await client.get("/stats")
    assert response.status_code == 200
    body = response.json()
    assert body["documents"] == 120
    assert body["embedder"] == "hashing"
    assert body["embedding_dim"] == 384


async def test_hybrid_search_returns_snippets(client: AsyncClient) -> None:
    response = await client.get("/search", params={"q": "pgvector HNSW", "mode": "hybrid", "k": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "hybrid"
    assert body["score_kind"] == "rrf"
    assert body["results"]
    assert all(result["snippet"] for result in body["results"])


async def test_lexical_and_vector_modes_are_available(client: AsyncClient) -> None:
    for mode in ("lexical", "vector"):
        response = await client.get(
            "/search", params={"q": "pgvector cosine distance", "mode": mode, "k": 3}
        )
        assert response.status_code == 200
        assert response.json()["results"]


async def test_blank_query_is_rejected(client: AsyncClient) -> None:
    response = await client.get("/search", params={"q": "   "})
    assert response.status_code == 422


async def test_k_out_of_range_is_rejected(client: AsyncClient) -> None:
    assert (await client.get("/search", params={"q": "pgvector", "k": 0})).status_code == 422
    assert (await client.get("/search", params={"q": "pgvector", "k": 51})).status_code == 422


async def test_invalid_mode_is_rejected(client: AsyncClient) -> None:
    response = await client.get("/search", params={"q": "pgvector", "mode": "magic"})
    assert response.status_code == 422


async def test_special_characters_do_not_break_the_query(client: AsyncClient) -> None:
    response = await client.get(
        "/search",
        params={"q": "C++ & PostgreSQL -- ' OR 1=1", "mode": "hybrid", "k": 3},
    )
    assert response.status_code == 200


async def test_sql_injection_attempt_leaves_the_table_intact(client: AsyncClient) -> None:
    response = await client.get(
        "/search",
        params={"q": "'; DROP TABLE documents; --", "mode": "lexical"},
    )
    assert response.status_code == 200
    stats = await client.get("/stats")
    assert stats.status_code == 200
    assert stats.json()["documents"] == 120
