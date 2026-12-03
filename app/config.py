"""Application configuration for IntentMatch AI."""

from functools import lru_cache
import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings(BaseModel):
    """Runtime settings loaded from environment variables."""

    app_name: str = "IntentMatch AI"
    app_env: str = os.getenv("APP_ENV", "development")
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'data' / 'intentmatch.db').as_posix()}")
    dataset_label: str = os.getenv("DATASET_LABEL", "curated_demo")
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY") or None
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    gemini_embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    embedding_dimension: int = int(os.getenv("EMBEDDING_DIMENSION", "768"))


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
