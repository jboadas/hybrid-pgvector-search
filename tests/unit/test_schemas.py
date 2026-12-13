import pytest
from pydantic import ValidationError

from hybrid_search.config import Settings
from hybrid_search.schemas import CorpusRecord, GoldenRecord


def test_corpus_record_rejects_unsafe_slug() -> None:
    with pytest.raises(ValidationError):
        CorpusRecord(slug="Not A Slug", title="Title", body="Body")


def test_corpus_record_defaults_metadata() -> None:
    record = CorpusRecord(slug="valid-slug", title="Title", body="Body")
    assert record.metadata == {}


def test_golden_record_requires_relevant_ids() -> None:
    with pytest.raises(ValidationError):
        GoldenRecord(query="query", relevant=[])


def test_settings_defaults_are_sane() -> None:
    settings = Settings()
    assert settings.embedding_dim == 384
    assert settings.rrf_k == 60
    assert settings.candidate_limit == 50


def test_settings_reject_invalid_rrf_k() -> None:
    with pytest.raises(ValidationError):
        Settings(rrf_k=0)
