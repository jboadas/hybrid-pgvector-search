from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from .config import get_settings
from .db import build_engine
from .embeddings import Embedder, build_embedder
from .schemas import (
    HealthResponse,
    SearchResponse,
    SearchResult,
    StatsResponse,
)
from .search import search_documents

SCORE_KINDS = {
    "lexical": "ts_rank_cd",
    "vector": "cosine_similarity",
    "hybrid": "rrf",
}


def create_app(
    *,
    engine: AsyncEngine | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    settings = get_settings()
    owns_engine = engine is None
    engine = engine or build_engine(settings.database_url)
    embedder = embedder or build_embedder(settings.embedder, settings.embedding_dim)
    if embedder.dimension != settings.embedding_dim:
        raise ValueError(
            f"embedder dimension {embedder.dimension} does not match "
            f"SEARCH_EMBEDDING_DIM={settings.embedding_dim}; the vector column is fixed"
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        if app.state.owns_engine:
            await app.state.engine.dispose()

    app = FastAPI(
        title="hybrid-pgvector-search",
        version="0.1.0",
        description="Lexical, vector and hybrid search on PostgreSQL/pgvector.",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.embedder = embedder
    app.state.owns_engine = owns_engine

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        try:
            async with request.app.state.engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
                version = await connection.scalar(
                    text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
                )
        except Exception as exc:
            raise HTTPException(status_code=503, detail="database unavailable") from exc
        if version is None:
            raise HTTPException(status_code=503, detail="pgvector extension not installed")
        return HealthResponse(status="ok", database="ok", pgvector=str(version))

    @app.get("/stats", response_model=StatsResponse)
    async def stats(request: Request) -> StatsResponse:
        try:
            async with request.app.state.engine.connect() as connection:
                documents = await connection.scalar(text("SELECT count(*) FROM documents"))
        except Exception as exc:
            raise HTTPException(status_code=503, detail="database unavailable") from exc
        return StatsResponse(
            documents=int(documents or 0),
            embedder=request.app.state.embedder.name,
            embedding_dim=request.app.state.embedder.dimension,
            rrf_k=settings.rrf_k,
        )

    @app.get("/search", response_model=SearchResponse)
    async def search(
        request: Request,
        q: str = Query(min_length=1, max_length=500),
        mode: Literal["lexical", "vector", "hybrid"] = "hybrid",
        k: int = Query(default=10, ge=1, le=50),
    ) -> SearchResponse:
        if not q.strip():
            raise HTTPException(status_code=422, detail="q must not be blank")
        try:
            hits = await search_documents(
                request.app.state.engine,
                request.app.state.embedder,
                q,
                mode=mode,
                k=k,
                rrf_k=settings.rrf_k,
                candidate_limit=settings.candidate_limit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return SearchResponse(
            query=q,
            mode=mode,
            k=k,
            score_kind=SCORE_KINDS[mode],
            results=[SearchResult(**hit.with_snippet(q)) for hit in hits],
        )

    return app


app = create_app()
