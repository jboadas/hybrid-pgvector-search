from __future__ import annotations

import os
import socket
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from hybrid_search.api import create_app
from hybrid_search.embeddings import HashingEmbedder

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "postgresql+asyncpg://search:search@localhost:5432/search"


def _database_url() -> str:
    return os.getenv("SEARCH_TEST_DATABASE_URL") or os.getenv("SEARCH_DATABASE_URL") or DEFAULT_URL


def _port_open(url: str) -> bool:
    parsed = make_url(url)
    host = parsed.host or "localhost"
    port = parsed.port or 5432
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


@pytest.fixture(scope="session")
def database_url() -> str:
    url = _database_url()
    if not _port_open(url):
        if os.getenv("REQUIRE_DATABASE") == "1":
            pytest.fail("PostgreSQL with pgvector is required but is not reachable")
        pytest.skip("PostgreSQL with pgvector is required for integration tests")
    return url


@pytest.fixture(scope="session")
def prepared_database(database_url: str) -> str:
    env = {**os.environ, "SEARCH_DATABASE_URL": database_url}

    upgrade = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if upgrade.returncode != 0:
        pytest.fail(f"alembic upgrade failed:\n{upgrade.stdout}\n{upgrade.stderr}")

    seed = subprocess.run(
        [
            sys.executable,
            "-m",
            "hybrid_search.seed",
            "--corpus",
            "data/corpus.jsonl",
            "--replace",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if seed.returncode != 0:
        pytest.fail(f"seed failed:\n{seed.stdout}\n{seed.stderr}")

    return database_url


@pytest_asyncio.fixture
async def engine(prepared_database: str) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(prepared_database, pool_pre_ping=True)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def client(engine: AsyncEngine) -> AsyncIterator[AsyncClient]:
    app = create_app(engine=engine, embedder=HashingEmbedder(384))
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
