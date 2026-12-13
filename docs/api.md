# API contract

Base URL: `http://localhost:8000`. JSON only. No authentication.

## `GET /search`

### Query parameters

| Name | Type | Required | Rules |
|---|---|---|---|
| `q` | string | yes | 1–500 chars, not blank |
| `mode` | enum | no | `lexical`, `vector`, `hybrid`; default `hybrid` |
| `k` | integer | no | 1–50; default `10` |

Example:

```http
GET /search?q=pgvector%20HNSW&mode=hybrid&k=10
```

### 200 response

```json
{
  "query": "pgvector HNSW",
  "mode": "hybrid",
  "k": 10,
  "score_kind": "rrf",
  "results": [
    {
      "id": 22,
      "slug": "pgvector-03",
      "title": "HNSW index trade-offs",
      "score": 0.032,
      "lexical_rank": 1,
      "vector_rank": 2,
      "snippet": "HNSW index trade-offs. This document explains fast approximate search..."
    }
  ]
}
```

| Field | Type | Notes |
|---|---|---|
| `query` | string | Echo of `q` |
| `mode` | enum | Echo of `mode` |
| `k` | integer | Echo of `k` |
| `score_kind` | enum | `ts_rank_cd`, `cosine_similarity`, `rrf` |
| `results[].id` | integer | Database id |
| `results[].slug` | string | Stable document slug |
| `results[].title` | string | Document title |
| `results[].score` | number | Mode-specific; not comparable across modes |
| `results[].lexical_rank` | integer \| null | Rank in the lexical list |
| `results[].vector_rank` | integer \| null | Rank in the vector list |
| `results[].snippet` | string | Plain-text match window |

Empty result sets are `200` with `"results": []`.

### Errors

| Status | Body | Meaning |
|---|---|---|
| `422` | `{"detail":"q must not be blank"}` | Blank `q` |
| `422` | FastAPI validation shape | Invalid `mode` or `k` |
| `503` | `{"detail":"database unavailable"}` | PostgreSQL unavailable or pgvector missing |

`400`, `404` and `409` are not used by this service.

## `GET /stats`

```json
{
  "documents": 120,
  "embedder": "hashing",
  "embedding_dim": 384,
  "rrf_k": 60
}
```

`503` uses `{"detail":"database unavailable"}`.

## `GET /health`

```json
{"status": "ok", "database": "ok", "pgvector": "0.8.0"}
```

`503` when the database is unavailable or the `vector` extension is missing.

## Out of scope

No authentication, pagination, metadata filters, reranking or multi-tenancy.
