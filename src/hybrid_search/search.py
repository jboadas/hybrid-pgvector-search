from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from .embeddings import Embedder
from .snippets import make_snippet

Mode = Literal["lexical", "vector", "hybrid"]

LEXICAL_SQL = text(
    """
    WITH query AS (
        SELECT websearch_to_tsquery('english', :q) AS tsq
    )
    SELECT d.id, d.slug, d.title, d.body,
           ts_rank_cd(d.search_vector, query.tsq) AS score
    FROM documents d, query
    WHERE d.search_vector @@ query.tsq
    ORDER BY score DESC, d.id ASC
    LIMIT :limit
    """
)

VECTOR_SQL = text(
    """
    SELECT d.id, d.slug, d.title, d.body,
           1 - (d.embedding <=> CAST(:embedding AS text)::vector) AS score
    FROM documents d
    ORDER BY d.embedding <=> CAST(:embedding AS text)::vector
    LIMIT :limit
    """
)


@dataclass(frozen=True)
class SearchHit:
    id: int
    slug: str
    title: str
    body: str
    score: float
    lexical_rank: int | None = None
    vector_rank: int | None = None

    def with_snippet(self, query: str, max_chars: int = 220) -> dict[str, object]:
        return {
            "id": self.id,
            "slug": self.slug,
            "title": self.title,
            "score": self.score,
            "lexical_rank": self.lexical_rank,
            "vector_rank": self.vector_rank,
            "snippet": make_snippet(self.body, query, max_chars=max_chars),
        }


def format_vector(vector: list[float]) -> str:
    return "[" + ",".join(f"{value:.8f}" for value in vector) + "]"


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[int, float]]:
    """Fuse ranked id lists with Reciprocal Rank Fusion.

    ``score(d) = sum(weight / (k + rank))`` where rank starts at 1. Ties are
    broken by document id so the output is deterministic.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights and rankings must have the same length")

    scores: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        if weight == 0:
            continue
        for rank, document_id in enumerate(ranking, start=1):
            scores[document_id] = scores.get(document_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


async def lexical_search(
    connection: AsyncConnection,
    query: str,
    limit: int,
) -> list[SearchHit]:
    rows = (await connection.execute(LEXICAL_SQL, {"q": query, "limit": limit})).mappings()
    return [
        SearchHit(
            id=int(row["id"]),
            slug=str(row["slug"]),
            title=str(row["title"]),
            body=str(row["body"]),
            score=float(row["score"]),
        )
        for row in rows
    ]


async def vector_search(
    connection: AsyncConnection,
    query: str,
    limit: int,
    embedder: Embedder,
) -> list[SearchHit]:
    embedding = format_vector(embedder.embed(query))
    rows = (
        await connection.execute(
            VECTOR_SQL,
            {"embedding": embedding, "limit": limit},
        )
    ).mappings()
    return [
        SearchHit(
            id=int(row["id"]),
            slug=str(row["slug"]),
            title=str(row["title"]),
            body=str(row["body"]),
            score=float(row["score"]),
        )
        for row in rows
    ]


async def hybrid_search(
    connection: AsyncConnection,
    query: str,
    limit: int,
    embedder: Embedder,
    *,
    rrf_k: int = 60,
    candidate_limit: int = 50,
) -> list[SearchHit]:
    candidates = max(limit, candidate_limit)
    lexical_hits = await lexical_search(connection, query, candidates)
    vector_hits = await vector_search(connection, query, candidates, embedder)

    lexical_ranks = {hit.id: rank for rank, hit in enumerate(lexical_hits, start=1)}
    vector_ranks = {hit.id: rank for rank, hit in enumerate(vector_hits, start=1)}
    by_id = {hit.id: hit for hit in vector_hits}
    by_id.update({hit.id: hit for hit in lexical_hits})

    fused = reciprocal_rank_fusion(
        [[hit.id for hit in lexical_hits], [hit.id for hit in vector_hits]],
        k=rrf_k,
    )
    results: list[SearchHit] = []
    for document_id, score in fused[:limit]:
        hit = by_id[document_id]
        results.append(
            replace(
                hit,
                score=score,
                lexical_rank=lexical_ranks.get(document_id),
                vector_rank=vector_ranks.get(document_id),
            )
        )
    return results


async def search_documents(
    engine: AsyncEngine,
    embedder: Embedder,
    query: str,
    *,
    mode: Mode = "hybrid",
    k: int = 10,
    rrf_k: int = 60,
    candidate_limit: int = 50,
) -> list[SearchHit]:
    if not query.strip():
        raise ValueError("query must not be empty")
    if k < 1:
        raise ValueError("k must be positive")

    async with engine.connect() as connection:
        if mode == "lexical":
            return await lexical_search(connection, query, k)
        if mode == "vector":
            return await vector_search(connection, query, k, embedder)
        if mode == "hybrid":
            return await hybrid_search(
                connection,
                query,
                k,
                embedder,
                rrf_k=rrf_k,
                candidate_limit=candidate_limit,
            )
        raise ValueError(f"unknown mode: {mode!r}")
