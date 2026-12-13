from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from .config import get_settings
from .db import build_engine
from .embeddings import Embedder, build_embedder
from .metrics import mean, ndcg_at_k, recall_at_k, reciprocal_rank
from .schemas import GoldenRecord
from .search import Mode, search_documents


@dataclass(frozen=True)
class ModeResult:
    mode: Mode
    recall: float
    mrr: float
    ndcg: float
    queries: int


def load_golden(path: Path) -> list[GoldenRecord]:
    records: list[GoldenRecord] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                records.append(GoldenRecord.model_validate_json(raw))
            except Exception as exc:
                raise ValueError(f"{path}:{line_number}: invalid golden record") from exc
    if not records:
        raise ValueError(f"{path} is empty")
    return records


async def evaluate_mode(
    engine: AsyncEngine,
    embedder: Embedder,
    golden: list[GoldenRecord],
    mode: Mode,
    *,
    k: int,
    rrf_k: int,
    candidate_limit: int,
) -> ModeResult:
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []

    for record in golden:
        results = await search_documents(
            engine,
            embedder,
            record.query,
            mode=mode,
            k=k,
            rrf_k=rrf_k,
            candidate_limit=candidate_limit,
        )
        ranked = [hit.slug for hit in results]
        relevant = set(record.relevant)
        recalls.append(recall_at_k(ranked, relevant, k))
        reciprocal_ranks.append(reciprocal_rank(ranked, relevant))
        ndcgs.append(ndcg_at_k(ranked, relevant, k))

    return ModeResult(
        mode=mode,
        recall=mean(recalls),
        mrr=mean(reciprocal_ranks),
        ndcg=mean(ndcgs),
        queries=len(golden),
    )


async def evaluate(
    engine: AsyncEngine,
    embedder: Embedder,
    golden: list[GoldenRecord],
    *,
    k: int = 10,
    rrf_k: int = 60,
    candidate_limit: int = 50,
) -> list[ModeResult]:
    return [
        await evaluate_mode(
            engine,
            embedder,
            golden,
            mode,
            k=k,
            rrf_k=rrf_k,
            candidate_limit=candidate_limit,
        )
        for mode in ("lexical", "vector", "hybrid")
    ]


def render_report(
    results: list[ModeResult],
    *,
    k: int,
    rrf_k: int,
    embedder: Embedder,
    documents: int,
) -> str:
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    lines = [
        "# Retrieval evaluation",
        "",
        f"- Date: {date}",
        f"- Documents: {documents}",
        f"- Embedder: `{embedder.name}` ({embedder.dimension} dimensions)",
        f"- Query set: {results[0].queries if results else 0} golden queries",
        f"- Recall/MRR/nDCG cut-off: k={k}",
        f"- RRF constant: k={rrf_k}",
        "",
        "| Mode | Recall@k | MRR | nDCG@k |",
        "|---|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result.mode} | {result.recall:.3f} | {result.mrr:.3f} | {result.ndcg:.3f} |"
        )
    lines.extend(
        [
            "",
            "## How to read this",
            "",
            "- Lexical uses PostgreSQL full-text search with `websearch_to_tsquery` "
            "and `ts_rank_cd`.",
            "- Vector uses cosine distance over deterministic hashing embeddings.",
            "- Hybrid fuses both ranked lists with Reciprocal Rank Fusion; the score is not",
            "  comparable across modes, only the ordering is.",
            "- The golden set is small and synthetic. These numbers demonstrate the evaluation",
            "  harness and guard against regressions; they are not a benchmark of model quality.",
            "",
        ]
    )
    return "\n".join(lines)


async def _document_count(engine: AsyncEngine) -> int:
    async with engine.connect() as connection:
        count = await connection.scalar(text("SELECT count(*) FROM documents"))
    return int(count or 0)


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    database_url = args.database_url or settings.database_url
    embedder = build_embedder(args.embedder or settings.embedder, settings.embedding_dim)
    golden = load_golden(Path(args.golden))
    engine = build_engine(database_url)
    try:
        documents = await _document_count(engine)
        if documents == 0:
            raise SystemExit("documents table is empty; run `make seed` first")
        results = await evaluate(
            engine,
            embedder,
            golden,
            k=args.k,
            rrf_k=settings.rrf_k,
            candidate_limit=settings.candidate_limit,
        )
    finally:
        await engine.dispose()

    report = render_report(
        results,
        k=args.k,
        rrf_k=settings.rrf_k,
        embedder=embedder,
        documents=documents,
    )
    out = Path(args.out)
    await asyncio.to_thread(out.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(out.write_text, report, encoding="utf-8")
    print(report)
    print(f"wrote {out}")

    hybrid = next(result for result in results if result.mode == "hybrid")
    if args.min_hybrid_recall is not None and hybrid.recall < args.min_hybrid_recall:
        print(
            f"hybrid recall {hybrid.recall:.3f} < {args.min_hybrid_recall:.3f}",
            file=sys.stderr,
        )
        return 1
    if args.min_hybrid_mrr is not None and hybrid.mrr < args.min_hybrid_mrr:
        print(
            f"hybrid MRR {hybrid.mrr:.3f} < {args.min_hybrid_mrr:.3f}",
            file=__import__("sys").stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate lexical, vector and hybrid retrieval.")
    parser.add_argument("--golden", default="data/golden.jsonl")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default="reports/eval.md")
    parser.add_argument("--database-url")
    parser.add_argument("--embedder")
    parser.add_argument("--min-hybrid-recall", type=float)
    parser.add_argument("--min-hybrid-mrr", type=float)
    return asyncio.run(_run(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
