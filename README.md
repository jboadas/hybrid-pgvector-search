# hybrid-pgvector-search

Reference implementation of **hybrid retrieval on PostgreSQL**: PostgreSQL full-text
search + `pgvector` cosine search, fused with Reciprocal Rank Fusion (RRF), exposed
through a small FastAPI service and shipped with an offline evaluation harness
(Recall@k, MRR, nDCG@k) over a golden query set.

> **This is a lab, not production experience.** It demonstrates schema design,
> migration hygiene, retrieval plumbing and evaluation. It is not a
> production search engine, and the default embedder is a deterministic stand-in,
> not a trained model. See [Limits](#limits).

## Why hybrid

Lexical search is precise when the query shares vocabulary with the document, and
blind when it does not. Dense vector search handles paraphrase and vocabulary
mismatch, but can drift on rare terms, identifiers and exact phrases. Fusing both
ranked lists with RRF is cheap, needs no score calibration and is a solid default
before reaching for a reranker.

## Architecture

```mermaid
flowchart LR
    Q[Query] --> API[FastAPI /search]
    API --> L[Lexical search<br/>websearch_to_tsquery + ts_rank_cd]
    API --> V[Vector search<br/>pgvector cosine distance]
    L --> F[Reciprocal Rank Fusion]
    V --> F
    F --> R[Top-k results<br/>score + ranks + snippet]
    DB[(PostgreSQL 16<br/>pgvector)] --- L
    DB --- V
```

- `documents` holds `title`, `body`, `metadata` (JSONB), a generated `tsvector`,
  and a `vector(384)` embedding.
- A GIN index serves the lexical path; an HNSW index with `vector_cosine_ops`
  serves the vector path.
- Hybrid retrieval fetches `candidate_limit` results from each path, fuses them
  with `score(d) = sum(1 / (rrf_k + rank))`, and returns the top `k`.

## Endpoints

| Method | Path      | Description                                              |
|--------|-----------|----------------------------------------------------------|
| GET    | `/health` | Database connectivity and installed `pgvector` version   |
| GET    | `/stats`  | Document count and active embedder configuration         |
| GET    | `/search` | `q`, `mode=lexical\|vector\|hybrid`, `k` (1–50)          |

`/search` reports `score_kind` so callers do not compare scores across modes:
`ts_rank_cd` for lexical, cosine similarity for vector, RRF for hybrid.

Example:

```bash
curl "http://localhost:8000/search?q=pgvector%20HNSW&mode=hybrid&k=5"
```

## Quickstart

```bash
cp .env.example .env
docker compose up -d
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
alembic upgrade head
python -m hybrid_search.seed --corpus data/corpus.jsonl --replace
uvicorn hybrid_search.api:app --reload
```

Run the evaluation:

```bash
python -m hybrid_search.evaluate --golden data/golden.jsonl --k 10 --out reports/eval.md
```

`make eval-check` fails the process when hybrid recall or MRR drops below the
configured floor, so the report doubles as a regression gate in CI.

## Data model and migrations

Alembic creates the extension, the table, the generated `tsvector` column, the
GIN index and the HNSW index. `alembic downgrade base` removes all of it, and an
integration test asserts both directions on a throwaway database.

The embedding dimension is fixed at 384 by the column type. The application
refuses to start when `SEARCH_EMBEDDING_DIM` and the configured embedder disagree,
because a silent mismatch would corrupt distance calculations.

## Embedders

| Name | Default | Notes |
|------|---------|-------|
| `hashing` | yes | Deterministic feature hashing over unigrams and bigrams. No downloads, fast CI. Captures lexical overlap, **not deep semantics**. |
| `sentence-transformers` | no | Optional extra (`pip install -e ".[embeddings]"`). Downloads `all-MiniLM-L6-v2`; used for manual experiments, not CI. |

The point of the default is reproducibility: the retrieval architecture and the
evaluation harness can be tested without downloading a model on every build.

## Evaluation

`data/corpus.jsonl` contains 120 synthetic documents across 12 backend topics and
`data/golden.jsonl` contains 24 queries, two per topic. Half of the queries append
an out-of-domain distractor term (`kubernetes`, `terraform`, ...), which breaks a
strict lexical match and exercises the vector and fusion paths.

The harness reports, per mode:

- **Recall@k** — did any relevant document appear in the top `k`.
- **MRR** — reciprocal rank of the first relevant document.
- **nDCG@k** — binary-relevance discounted gain.

Generated report: [`reports/eval.md`](reports/eval.md). Snapshot (k=10, 120 documents,
24 queries, `hashing` embedder):

| Mode | Recall@10 | MRR | nDCG@10 |
|---|---:|---:|---:|
| lexical | 0.042 | 0.042 | 0.020 |
| vector | 0.958 | 0.743 | 0.600 |
| hybrid | 0.958 | 0.743 | 0.596 |

Lexical recall collapses because the query set deliberately appends out-of-domain
distractor terms and `websearch_to_tsquery` requires every term. The vector path
absorbs them. Hybrid matches vector recall and MRR; its nDCG is marginally lower
because RRF reorders a few positions. The point is the gate: the same command fails
CI if hybrid quality regresses.

These numbers demonstrate the harness and guard against regressions. They are not
a benchmark of embedding quality: the corpus is synthetic and small, and the
default embedder is lexical.

## Tests

42 tests: 24 unit and 18 integration.

- **Unit** (no database): embedder determinism and normalisation, tokenisation,
  RRF maths, metric maths, snippet windows, schema validation, settings bounds.
- **Integration** (real PostgreSQL + pgvector): migrations up/down, seeding,
  lexical/vector/hybrid search, rank exposure, distractor tolerance, SQL-injection
  attempts, API contract, and the evaluation gate.

Integration tests skip unless a database is reachable, and fail when
`REQUIRE_DATABASE=1` is set (CI sets it). Run them locally with
`docker compose up -d && pytest -m integration`.

## Limits

- **Lab, not production.** No auth, rate limiting, pagination, multi-tenancy or
  deployment story. It is a reference for the retrieval path.
- **The default embedder is not semantic.** `HashingEmbedder` is a deterministic
  stand-in; it rewards lexical overlap. Numbers from it say nothing about a real
  model.
- **Synthetic corpus.** 120 documents and 24 queries are enough to exercise code
  paths, not to claim retrieval quality.
- **HNSW on tiny data.** The index is created and exercised, but approximate
  search trade-offs only matter at a scale this repo does not test.
- **No reranker, no query expansion, no filters.** Metadata is stored but not used
  for filtering in this version.
- **Single-node assumptions.** No replication, failover, connection pooling at the
  edge or read/write split.

## Related work

- [`async-ingest-workers`](https://github.com/jboadas/async-ingest-workers) —
  ingestion, retries and dead-letter queues with RabbitMQ.
- [`dedupe-lab`](https://github.com/jboadas/dedupe-lab) — record linkage and
  clustering, the data-quality side of the same pipeline.
- [`job-fit`](https://github.com/jboadas/job-fit) — deterministic retrieval and
  scoring over a Markdown profile.

## License

MIT

## Agent-readable layer

- [AGENTS.md](AGENTS.md) — commands, env vars, invariants.
- [llms.txt](llms.txt) — compact index for agents.
- [docs/api.md](docs/api.md) — exact request/response contract.
- [docs/architecture.md](docs/architecture.md) — schema, retrieval and evaluation.
