import math

import pytest

from hybrid_search.embeddings import HashingEmbedder, build_embedder, tokenize


def test_embedding_dimension_and_normalisation() -> None:
    embedder = HashingEmbedder(dimension=64)
    vector = embedder.embed("Hybrid search with PostgreSQL and pgvector")
    assert len(vector) == 64
    assert math.isclose(sum(value * value for value in vector), 1.0, rel_tol=1e-9)


def test_embedding_is_deterministic() -> None:
    embedder = HashingEmbedder(dimension=64)
    first = embedder.embed("asyncio event loop cancellation")
    second = embedder.embed("asyncio event loop cancellation")
    assert first == second


def test_different_text_produces_different_vectors() -> None:
    embedder = HashingEmbedder(dimension=64)
    assert embedder.embed("PostgreSQL index") != embedder.embed("Docker image layer")


def test_empty_text_is_zero_vector() -> None:
    embedder = HashingEmbedder(dimension=16)
    assert embedder.embed("") == [0.0] * 16


def test_tokenizer_drops_stopwords_and_short_tokens() -> None:
    assert tokenize("The a of PostgreSQL and pgvector") == ["postgresql", "pgvector"]


def test_unknown_embedder_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown embedder"):
        build_embedder("does-not-exist")


def test_hashing_is_the_default_alias() -> None:
    assert build_embedder("hashing", 32).dimension == 32
    assert build_embedder("deterministic", 32).name == "hashing"
