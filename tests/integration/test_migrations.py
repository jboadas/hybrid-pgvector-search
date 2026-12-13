from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path

import asyncpg
import pytest
from sqlalchemy.engine import make_url

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


def _run_alembic(command: list[str], database_url: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "SEARCH_DATABASE_URL": database_url}
    return subprocess.run(
        [sys.executable, "-m", "alembic", *command],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


async def test_migration_upgrade_and_downgrade(database_url: str) -> None:
    parsed = make_url(database_url)
    database_name = f"migration_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(
        host=parsed.host or "localhost",
        port=parsed.port or 5432,
        user=parsed.username,
        password=parsed.password,
        database="postgres",
    )
    await admin.execute(f'CREATE DATABASE "{database_name}"')
    await admin.close()

    # str(URL) masks the password as "***"; render it explicitly for the subprocess.
    test_url = parsed.set(database=database_name).render_as_string(hide_password=False)
    try:
        upgrade = _run_alembic(["upgrade", "head"], test_url)
        assert upgrade.returncode == 0, upgrade.stderr

        connection = await asyncpg.connect(
            host=parsed.host or "localhost",
            port=parsed.port or 5432,
            user=parsed.username,
            password=parsed.password,
            database=database_name,
        )
        try:
            assert (
                await connection.fetchval("SELECT to_regclass('public.documents')") == "documents"
            )
            assert await connection.fetchval(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )
            indexes = await connection.fetch(
                "SELECT indexname FROM pg_indexes WHERE tablename = 'documents'"
            )
            names = {row["indexname"] for row in indexes}
            assert "ix_documents_search_vector" in names
            assert "ix_documents_embedding_hnsw" in names
        finally:
            await connection.close()

        downgrade = _run_alembic(["downgrade", "base"], test_url)
        assert downgrade.returncode == 0, downgrade.stderr

        connection = await asyncpg.connect(
            host=parsed.host or "localhost",
            port=parsed.port or 5432,
            user=parsed.username,
            password=parsed.password,
            database=database_name,
        )
        try:
            assert await connection.fetchval("SELECT to_regclass('public.documents')") is None
        finally:
            await connection.close()
    finally:
        admin = await asyncpg.connect(
            host=parsed.host or "localhost",
            port=parsed.port or 5432,
            user=parsed.username,
            password=parsed.password,
            database="postgres",
        )
        await admin.execute(f'DROP DATABASE IF EXISTS "{database_name}"')
        await admin.close()
