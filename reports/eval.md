# Retrieval evaluation

- Date: 2026-12-13
- Documents: 120
- Embedder: `hashing` (384 dimensions)
- Query set: 24 golden queries
- Recall/MRR/nDCG cut-off: k=10
- RRF constant: k=60

| Mode | Recall@k | MRR | nDCG@k |
|---|---:|---:|---:|
| lexical | 0.042 | 0.042 | 0.020 |
| vector | 0.958 | 0.743 | 0.600 |
| hybrid | 0.958 | 0.743 | 0.596 |

## How to read this

- Lexical uses PostgreSQL full-text search with `websearch_to_tsquery` and `ts_rank_cd`.
- Vector uses cosine distance over deterministic hashing embeddings.
- Hybrid fuses both ranked lists with Reciprocal Rank Fusion; the score is not
  comparable across modes, only the ordering is.
- The golden set is small and synthetic. These numbers demonstrate the evaluation
  harness and guard against regressions; they are not a benchmark of model quality.
