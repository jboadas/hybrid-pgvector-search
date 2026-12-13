from __future__ import annotations

import math
from collections.abc import Iterable


def recall_at_k(ranked: Iterable[str], relevant: set[str], k: int) -> float:
    """1.0 when at least one relevant document appears in the first ``k``."""
    if k <= 0:
        raise ValueError("k must be positive")
    return 1.0 if any(slug in relevant for slug in list(ranked)[:k]) else 0.0


def reciprocal_rank(ranked: Iterable[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant document, or 0.0 when none is found."""
    for rank, slug in enumerate(ranked, start=1):
        if slug in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Iterable[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG@k."""
    if k <= 0:
        raise ValueError("k must be positive")
    ranked_list = list(ranked)[:k]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, slug in enumerate(ranked_list, start=1)
        if slug in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0
