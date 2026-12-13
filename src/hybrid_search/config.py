from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration.

    Every environment variable uses the ``SEARCH_`` prefix, for example
    ``SEARCH_DATABASE_URL`` and ``SEARCH_RRF_K``.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="SEARCH_",
        extra="ignore",
    )

    database_url: str = "postgresql+asyncpg://search:search@localhost:5432/search"
    embedder: str = "hashing"
    embedding_dim: int = Field(default=384, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    candidate_limit: int = Field(default=50, ge=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
