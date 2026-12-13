import pytest

from hybrid_search.metrics import mean, ndcg_at_k, recall_at_k, reciprocal_rank


def test_recall_at_k() -> None:
    assert recall_at_k(["a", "b", "c"], {"b"}, 2) == 1.0
    assert recall_at_k(["a", "b", "c"], {"c"}, 2) == 0.0
    assert recall_at_k(["a", "b", "c"], {"c"}, 3) == 1.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["a", "b", "c"], {"b"}) == 0.5
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0
    assert reciprocal_rank(["a", "b", "c"], {"z"}) == 0.0


def test_ndcg_at_k_known_values() -> None:
    value = ndcg_at_k(["a", "b", "c"], {"b", "c"}, 2)
    expected = (1 / 1.5849625007211563) / (1 + 1 / 1.5849625007211563)
    assert value == pytest.approx(expected)
    assert ndcg_at_k(["a", "b"], {"z"}, 2) == 0.0


def test_metrics_reject_zero_k() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["a"], {"a"}, 0)
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a"}, 0)


def test_mean() -> None:
    assert mean([1.0, 0.0, 0.5]) == 0.5
    assert mean([]) == 0.0
