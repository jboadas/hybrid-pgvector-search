import pytest

from hybrid_search.search import reciprocal_rank_fusion


def test_rrf_fuses_two_rankings_deterministically() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]], k=60)
    assert [document_id for document_id, _ in fused] == [1, 2, 3, 4]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1][1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[2][1] == pytest.approx(1 / 63)


def test_rrf_respects_weights() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]], k=60, weights=[1.0, 0.0])
    assert [document_id for document_id, _ in fused] == [1, 2, 3]


def test_rrf_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        reciprocal_rank_fusion([[1]], k=0)
    with pytest.raises(ValueError, match="same length"):
        reciprocal_rank_fusion([[1], [2]], weights=[1.0])


def test_format_vector_is_stable() -> None:
    from hybrid_search.search import format_vector

    assert format_vector([0.5, -1.0]) == "[0.50000000,-1.00000000]"
