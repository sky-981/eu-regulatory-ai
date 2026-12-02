from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://regulatory:regulatory@localhost:5432/regulatory_rag"
    gemini_api_key: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    llm_model: str = "gemini/gemini-3.5-flash"
    llm_timeout_seconds: int = 30
    dense_min_similarity: float = Field(default=0.30, ge=-1.0, le=1.0)
    rerank_enabled: bool = False
    evidence_min_strength: float = Field(default=0.35, ge=0.0, le=1.0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
