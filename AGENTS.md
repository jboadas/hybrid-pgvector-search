# AGENTS.md

Instructions for agents working in `hybrid-pgvector-search`.

## Purpose

Hybrid retrieval on PostgreSQL: full-text search + pgvector cosine search fused
with Reciprocal Rank Fusion (RRF), exposed as FastAPI endpoints and evaluated
with Recall@k, MRR and nDCG@k. This is a lab, not production search.

## Commands (verified)

```bash
make install            # pip install -e ".[dev]"
make test               # unit tests, no database
make test-integration   # real PostgreSQL/pgvector; needs Docker or SEARCH_DATABASE_URL
make lint               # ruff check + ruff format --check
make fmt                # ruff format
make up                 # docker compose up -d
make migrate            # alembic upgrade head
make seed               # load data/corpus.jsonl
make eval               # write reports/eval.md
make eval-check         # fail if hybrid recall/MRR drops below the floor
make run                # API on :8000
```

`REQUIRE_DATABASE=1` makes integration tests fail instead of skipping when the
database is unreachable.

## Environment

| Variable | Default / meaning |
|---|---|
| `SEARCH_DATABASE_URL` | `postgresql+asyncpg://search:search@localhost:5432/search` |
| `SEARCH_EMBEDDER` | `hashing` (deterministic stand-in) or `sentence-transformers` |
| `SEARCH_EMBEDDING_DIM` | `384`; must match the `vector(384)` column |
| `SEARCH_RRF_K` | `60` |
| `SEARCH_CANDIDATE_LIMIT` | `50` |
| `REQUIRE_DATABASE` | `1` makes integration tests hard-fail without a database |

## Invariants

- The embedding dimension is fixed by the `vector(384)` column. Do not change one
  side without a migration and an evaluation run.
- The generated `tsvector` column, GIN index and HNSW `vector_cosine_ops` index
  are part of the schema contract.
- Hybrid ranking is RRF: `score(d) = sum(1 / (rrf_k + rank))`. Ties break by
  document id for determinism.
- `score_kind` is `ts_rank_cd`, `cosine_similarity` or `rrf`. Scores are not
  comparable across modes.
- CI's evaluation gate is `hybrid recall@10 >= 0.90` and `MRR >= 0.60`; the
  Makefile floor is lower. Do not lower the gate to make a change pass.
- Keep `HashingEmbedder` deterministic; it is the default so CI needs no model
  download.

## Validation before commit

```bash
make lint
make test
REQUIRE_DATABASE=1 make test-integration
make eval-check   # when retrieval or schema changes
```

## Contract and layout

- API: `docs/api.md`.
- `src/hybrid_search/` — API, search, embeddings, metrics, seed, evaluate.
- `migrations/` — Alembic schema.
- `tests/unit/`, `tests/integration/` — unit and real-pgvector suites.
- `reports/eval.md` — generated retrieval evaluation.
