# Architecture

```mermaid
flowchart LR
    Q[Query] --> API[FastAPI /search]
    API --> L[Lexical: websearch_to_tsquery + ts_rank_cd]
    API --> V[Vector: pgvector cosine distance]
    L --> F[Reciprocal Rank Fusion]
    V --> F
    F --> R[Top-k: score + ranks + snippet]
    DB[(PostgreSQL 16 + pgvector)] --- L
    DB --- V
```

## Schema

- `documents` with `title`, `body`, JSONB `metadata`, generated `tsvector` and
  `vector(384)`.
- GIN index on `search_vector`; HNSW index with `vector_cosine_ops` on `embedding`.
- Alembic creates and removes the extension, table and indexes.

## Retrieval

- Lexical: `websearch_to_tsquery('english', q)` and `ts_rank_cd`.
- Vector: cosine distance `<=>` over the hashing (or optional sentence-transformer)
  embedding.
- Hybrid: fetch `candidate_limit` rows from each path, fuse with
  `1 / (rrf_k + rank)`, tie-break by id.

## Evaluation

`data/corpus.jsonl` (120 synthetic docs) and `data/golden.jsonl` (24 queries)
produce `reports/eval.md`: Recall@k, MRR and nDCG@k per mode. CI fails if hybrid
recall@10 < 0.90 or MRR < 0.60.

## Limits

Lab only: synthetic corpus, deterministic stand-in embedder, no ANN tuning at
scale, no authentication, pagination or metadata filters.
