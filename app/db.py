"""SQLModel database engine, initialization, and FastAPI session dependency."""

from collections.abc import Generator
from pathlib import Path

from sqlalchemy.engine import Engine
from sqlmodel import Session, SQLModel, create_engine

from app.config import get_settings


def _ensure_sqlite_dir(database_url: str) -> None:
    """Create parent directory for file-backed SQLite databases if needed."""
    if database_url.startswith("sqlite:///"):
        db_path = database_url.removeprefix("sqlite:///")
        if db_path and db_path != ":memory:":
            Path(db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def build_engine(database_url: str | None = None) -> Engine:
    """Create a SQLModel engine for the configured or provided database URL."""
    url = database_url or get_settings().database_url
    _ensure_sqlite_dir(url)
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, echo=False, connect_args=connect_args)


engine = build_engine()


def init_db(target_engine: Engine | None = None) -> None:
    """Create all database tables if they do not already exist."""
    import app.models  # noqa: F401

    SQLModel.metadata.create_all(target_engine or engine)


def get_session() -> Generator[Session, None, None]:
    """Yield a SQLModel database session for FastAPI dependency injection."""
    with Session(engine) as session:
        yield session
