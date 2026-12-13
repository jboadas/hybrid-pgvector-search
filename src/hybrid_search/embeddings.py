from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable
from typing import Protocol

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


class Embedder(Protocol):
    name: str
    dimension: int

    def embed(self, text: str) -> list[float]:
        """Return a normalized vector for ``text``."""


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in TOKEN_RE.findall(text.lower())
        if token not in STOPWORDS and len(token) > 1
    ]


class HashingEmbedder:
    """Deterministic feature-hashing embedder.

    This is a stand-in for a trained model. It hashes word unigrams and bigrams
    into a fixed-size vector and L2-normalizes the result, so it is fast,
    dependency-free and reproducible in CI. It captures lexical overlap, not
    deep semantics; the README states that limitation explicitly.
    """

    name = "hashing"

    def __init__(self, dimension: int = 384) -> None:
        if dimension < 8:
            raise ValueError("dimension must be at least 8")
        self.dimension = dimension

    def _features(self, text: str) -> Iterable[str]:
        tokens = tokenize(text)
        yield from tokens
        for left, right in zip(tokens, tokens[1:], strict=False):
            yield f"{left}_{right}"

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for feature in self._features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]


class SentenceTransformerEmbedder:
    """Optional real embedding model.

    It is intentionally not a default dependency: downloading a model in CI is
    slow and fragile. Install the ``embeddings`` extra to use it.
    """

    name = "sentence-transformers"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Install the optional dependency with: pip install -e '.[embeddings]'"
            ) from exc

        self._model = SentenceTransformer(model_name)
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def embed(self, text: str) -> list[float]:
        vector = self._model.encode(text, normalize_embeddings=True)
        return [float(value) for value in vector]


def build_embedder(name: str, dimension: int = 384) -> Embedder:
    normalized = name.strip().lower()
    if normalized in {"hashing", "hash", "deterministic"}:
        return HashingEmbedder(dimension=dimension)
    if normalized in {"sentence-transformers", "sentence_transformers", "st"}:
        return SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder: {name!r}")
