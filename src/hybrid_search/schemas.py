from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CorpusRecord(BaseModel):
    slug: str = Field(min_length=1, max_length=120, pattern=r"^[a-z0-9-]+$")
    title: str = Field(min_length=1, max_length=300)
    body: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GoldenRecord(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    relevant: list[str] = Field(min_length=1)


class SearchResult(BaseModel):
    id: int
    slug: str
    title: str
    score: float
    lexical_rank: int | None = None
    vector_rank: int | None = None
    snippet: str


class SearchResponse(BaseModel):
    query: str
    mode: Literal["lexical", "vector", "hybrid"]
    k: int
    score_kind: Literal["ts_rank_cd", "cosine_similarity", "rrf"]
    results: list[SearchResult]


class HealthResponse(BaseModel):
    status: str
    database: str
    pgvector: str


class StatsResponse(BaseModel):
    documents: int
    embedder: str
    embedding_dim: int
    rrf_k: int
