from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from .config import get_settings
from .db import build_engine
from .embeddings import Embedder, build_embedder
from .schemas import CorpusRecord
from .search import format_vector

INSERT_SQL = text(
    """
    INSERT INTO documents (slug, title, body, metadata, embedding)
    VALUES (
        :slug,
        :title,
        :body,
        CAST(:metadata AS jsonb),
        CAST(:embedding AS text)::vector
    )
    ON CONFLICT (slug) DO UPDATE SET
        title = EXCLUDED.title,
        body = EXCLUDED.body,
        metadata = EXCLUDED.metadata,
        embedding = EXCLUDED.embedding
    """
)


def load_corpus(path: Path) -> list[CorpusRecord]:
    records: list[CorpusRecord] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                records.append(CorpusRecord.model_validate_json(raw))
            except Exception as exc:
                raise ValueError(f"{path}:{line_number}: invalid corpus record") from exc
    if not records:
        raise ValueError(f"{path} is empty")
    return records


async def seed_documents(
    engine: AsyncEngine,
    embedder: Embedder,
    records: list[CorpusRecord],
    *,
    replace: bool = False,
) -> int:
    async with engine.begin() as connection:
        if replace:
            await connection.execute(text("TRUNCATE TABLE documents RESTART IDENTITY"))
        for record in records:
            embedding = format_vector(embedder.embed(f"{record.title}\n{record.body}"))
            await connection.execute(
                INSERT_SQL,
                {
                    "slug": record.slug,
                    "title": record.title,
                    "body": record.body,
                    "metadata": json.dumps(record.metadata, ensure_ascii=False),
                    "embedding": embedding,
                },
            )
    return len(records)


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    database_url = args.database_url or settings.database_url
    embedder = build_embedder(args.embedder or settings.embedder, settings.embedding_dim)
    engine = build_engine(database_url)
    try:
        records = load_corpus(Path(args.corpus))
        count = await seed_documents(engine, embedder, records, replace=args.replace)
    finally:
        await engine.dispose()
    print(f"seeded {count} documents from {args.corpus}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed the pgvector document corpus.")
    parser.add_argument("--corpus", default="data/corpus.jsonl")
    parser.add_argument("--database-url")
    parser.add_argument("--embedder")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="truncate the documents table before inserting",
    )
    return asyncio.run(_run(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
