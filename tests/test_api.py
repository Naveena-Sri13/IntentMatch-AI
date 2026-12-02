"""Integration tests for FastAPI endpoints, SQLite persistence, and append-only event history."""

from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.api.routes import get_extraction_service
from app.main import create_app
from app.models.tables import Candidate, Job, PreferenceEvent
from app.services.extraction import (
    ExtractionService,
    GeminiExtractionAdapter,
    GeminiExtractionError,
)


def test_health_endpoint_and_10_job_seed(client: TestClient, test_engine):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "status": "ok",
        "job_count": 10,
        "dataset_label": "curated_demo",
    }

    with Session(test_engine) as session:
        jobs = session.exec(select(Job)).all()
        assert len(jobs) == 10
        assert all(job.dataset_label == "curated_demo" for job in jobs)


def test_create_get_and_incremental_preference_update_append_only(
    client: TestClient,
    test_engine,
    mock_responses: dict,
):
    first_utterance = (
        "I have 3 years of Python and FastAPI backend experience in Austin, TX. "
        "I'm looking for a full-time remote backend engineer role."
    )
    mock_responses[first_utterance] = {
        "facts": {
            "roles": [{"role": "backend_engineer", "evidence_quote": "backend experience"}],
            "experience_intervals": [],
            "total_experience_months": 36,
            "locations": [{"location": "Austin, TX", "evidence_quote": "Austin, TX"}],
            "other_facts": [],
        },
        "skills": [
            {"name": "Python", "months": 36, "evidence_quote": "3 years of Python"},
            {"name": "FastAPI", "months": None, "evidence_quote": "FastAPI"},
        ],
        "constraints": {
            "hard": [
                {"field": "employment_type", "operator": "eq", "value": "full_time", "evidence_quote": "full-time"},
                {"field": "remote_policy", "operator": "eq", "value": "remote", "evidence_quote": "remote"},
                {"field": "role", "operator": "eq", "value": "backend_engineer", "evidence_quote": "backend engineer"},
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [{"field": "salary_min", "reason": "Salary not specified", "is_ambiguous": False}],
    }

    create_resp = client.post("/api/candidates", json={"utterance": first_utterance})
    assert create_resp.status_code == 201
    created = create_resp.json()
    candidate_id = created["id"]
    assert created["understanding"]["facts"]["total_experience_months"] == 36
    assert len(created["understanding"]["constraints"]["hard"]) == 3

    second_utterance = "Actually I am open to hybrid and need at least 150000 salary."
    mock_responses[second_utterance] = {
        "facts": {},
        "skills": [],
        "constraints": {
            "hard": [
                {"field": "salary_min", "operator": "gte", "value": 150000, "evidence_quote": "at least 150000 salary"},
            ],
            "soft": [
                {"field": "remote_policy", "operator": "eq", "value": "hybrid", "evidence_quote": "open to hybrid"},
            ],
            "alternative": [],
        },
        "gaps": [],
    }

    update_resp = client.post(
        f"/api/candidates/{candidate_id}/preferences",
        json={"utterance": second_utterance},
    )
    assert update_resp.status_code == 200
    updated = update_resp.json()
    hard_fields = {c["field"]: c["value"] for c in updated["understanding"]["constraints"]["hard"]}
    soft_fields = {c["field"]: c["value"] for c in updated["understanding"]["constraints"]["soft"]}

    assert hard_fields["salary_min"] == 150000
    assert "remote_policy" not in hard_fields
    assert soft_fields["remote_policy"] == "hybrid"
    assert updated["understanding"]["gaps"] == []

    # Retrieve candidate and verify append-only event history
    get_resp = client.get(f"/api/candidates/{candidate_id}")
    assert get_resp.status_code == 200
    detail = get_resp.json()
    assert len(detail["recent_events"]) == 2
    assert detail["recent_events"][0]["event_type"] == "preference_update"
    assert detail["recent_events"][1]["event_type"] == "initial_profile"
    assert detail["recent_events"][1]["raw_utterance"] == first_utterance

    # Verify SQLite persistence directly
    with Session(test_engine) as session:
        events = session.exec(
            select(PreferenceEvent)
            .where(PreferenceEvent.candidate_id == candidate_id)
            .order_by(PreferenceEvent.id.asc())
        ).all()
        assert len(events) == 2
        assert events[0].raw_utterance == first_utterance
        assert events[1].raw_utterance == second_utterance


def test_invalid_extraction_is_rejected_and_not_saved(
    client: TestClient,
    test_engine,
    mock_responses: dict,
):
    bad_utterance = "I want a wizard job."
    mock_responses[bad_utterance] = {
        "facts": {},
        "skills": [],
        "constraints": {
            "hard": [
                {
                    "field": "role",
                    "operator": "eq",
                    "value": "wizard",
                    "evidence_quote": "wizard",
                }
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [],
    }

    resp = client.post("/api/candidates", json={"utterance": bad_utterance})
    assert resp.status_code == 422

    with Session(test_engine) as session:
        assert session.exec(select(Candidate)).all() == []
        assert session.exec(select(PreferenceEvent)).all() == []


def test_missing_gemini_api_key_returns_503(test_engine, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = create_app()

    def override_session():
        with Session(test_engine) as session:
            yield session

    def override_live_without_key():
        return ExtractionService(client=GeminiExtractionAdapter(api_key=""))

    from app.db import get_session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_extraction_service] = override_live_without_key

    with TestClient(app) as live_client:
        resp = live_client.post("/api/candidates", json={"utterance": "Looking for backend role"})
        assert resp.status_code == 503
        assert "GEMINI_API_KEY" in resp.json()["detail"]


def test_gemini_sdk_failure_returns_502_and_invalid_update_does_not_mutate_profile(
    client: TestClient,
    test_engine,
    mock_responses: dict,
):
    first_utterance = "Looking for a remote backend role."
    mock_responses[first_utterance] = {
        "facts": {},
        "skills": [],
        "constraints": {
            "hard": [
                {"field": "remote_policy", "operator": "eq", "value": "remote", "evidence_quote": "remote"}
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [],
    }
    created = client.post("/api/candidates", json={"utterance": first_utterance}).json()
    candidate_id = created["id"]

    # Invalid update must return 422 and leave candidate & event history untouched
    bad_update = "I want a wizard role."
    mock_responses[bad_update] = {
        "facts": {},
        "skills": [],
        "constraints": {
            "hard": [
                {"field": "role", "operator": "eq", "value": "wizard", "evidence_quote": "wizard"}
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [],
    }
    bad_resp = client.post(f"/api/candidates/{candidate_id}/preferences", json={"utterance": bad_update})
    assert bad_resp.status_code == 422

    detail = client.get(f"/api/candidates/{candidate_id}").json()
    assert len(detail["recent_events"]) == 1
    assert detail["understanding"]["latest_raw_utterance"] == first_utterance

    # SDK/network failure returns controlled 502 Bad Gateway
    class FailingClient:
        def extract_raw(self, utterance: str) -> str:
            raise GeminiExtractionError("Upstream network timeout")

    app = client.app
    app.dependency_overrides[get_extraction_service] = lambda: ExtractionService(client=FailingClient())
    fail_resp = client.post("/api/candidates", json={"utterance": "Any role"})
    assert fail_resp.status_code == 502
    assert "Upstream network timeout" in fail_resp.json()["detail"]
