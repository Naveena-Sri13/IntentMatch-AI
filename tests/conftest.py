"""Shared pytest fixtures for isolated SQLite database and FastAPI TestClient."""

from collections.abc import Generator
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from sqlmodel import Session

from app.api.routes import get_extraction_service
from app.db import build_engine, get_session, init_db
from app.main import create_app
from app.services.extraction import ExtractionService, MockGeminiClient
from app.services.job_intelligence import seed_job_intelligence
from app.services.seed import seed_curated_demo_jobs


@pytest.fixture()
def test_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create a fresh file-backed SQLite engine per test and isolate app lifespan."""
    db_file = tmp_path / "test_intentmatch.db"
    engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setattr("app.db.engine", engine)
    monkeypatch.setattr("app.main.engine", engine)
    monkeypatch.setattr("app.main.init_db", lambda: init_db(engine))
    init_db(engine)
    with Session(engine) as session:
        seed_curated_demo_jobs(session)
        seed_job_intelligence(session)
    return engine


@pytest.fixture()
def mock_responses() -> dict:
    """Mutable response dictionary for MockGeminiClient in tests."""
    return {}


@pytest.fixture()
def client(test_engine, mock_responses: dict) -> Generator[TestClient, None, None]:
    """Return a FastAPI TestClient wired to the isolated test DB and MockGeminiClient."""
    app = create_app()

    def override_session() -> Generator[Session, None, None]:
        with Session(test_engine) as session:
            yield session

    def override_extractor() -> ExtractionService:
        return ExtractionService(client=MockGeminiClient(responses=mock_responses))

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_extraction_service] = override_extractor

    with TestClient(app) as test_client:
        yield test_client
