"""Tests for guided conversational clarification, readiness gating, and UI helpers."""

from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.models.tables import Message


def test_vague_prompt_triggers_progressive_clarification_before_recommendations(
    client: TestClient,
    test_engine,
    mock_responses: dict,
):
    turn1 = "I want an AI Engineer job."
    mock_responses[turn1] = {
        "facts": {},
        "skills": [],
        "constraints": {
            "hard": [
                {"field": "role", "operator": "eq", "value": "ml_engineer", "evidence_quote": "AI Engineer"}
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [],
    }
    resp1 = client.post("/api/chat", json={"utterance": turn1})
    assert resp1.status_code == 200
    body1 = resp1.json()
    candidate_id = body1["candidate_id"]
    assert body1["readiness"]["ready_for_recommendations"] is False
    assert body1["readiness"]["missing_core_fields"] == ["employment_type", "remote_policy", "experience"]
    assert "full-time" in body1["assistant_message"].lower()
    assert body1["recommendations"] is None

    # Turn 2: supply employment_type -> still missing remote_policy & experience
    turn2 = "Looking for a full-time role."
    mock_responses[turn2] = {
        "facts": {},
        "skills": [],
        "constraints": {
            "hard": [
                {"field": "employment_type", "operator": "eq", "value": "full_time", "evidence_quote": "full-time"}
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [],
    }
    resp2 = client.post("/api/chat", json={"candidate_id": candidate_id, "utterance": turn2})
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["readiness"]["ready_for_recommendations"] is False
    assert body2["readiness"]["missing_core_fields"] == ["remote_policy", "experience"]
    assert "remote" in body2["assistant_message"].lower()
    assert body2["recommendations"] is None

    # Turn 3: supply remote_policy, experience, and skills -> now ready and recommends!
    turn3 = "Remote only, I have 3 years of Python and PyTorch experience."
    mock_responses[turn3] = {
        "facts": {"total_experience_months": 36},
        "skills": [
            {"name": "Python", "months": 36, "evidence_quote": "3 years of Python"},
            {"name": "PyTorch", "evidence_quote": "PyTorch"},
        ],
        "constraints": {
            "hard": [
                {"field": "remote_policy", "operator": "eq", "value": "remote", "evidence_quote": "Remote only"}
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [],
    }
    resp3 = client.post("/api/chat", json={"candidate_id": candidate_id, "utterance": turn3})
    assert resp3.status_code == 200
    body3 = resp3.json()
    assert body3["readiness"]["ready_for_recommendations"] is True
    assert body3["recommendations"] is not None
    eligible = body3["recommendations"]["eligible_recommendations"]
    assert len(eligible) == 1
    assert eligible[0]["job_id"] == "demo-job-03"
    assert eligible[0]["dataset_label"] == "curated_demo"
    assert "Python" in eligible[0]["explanation"]["relevant_skills"]

    # Verify messages persisted (3 user + 3 assistant = 6)
    with Session(test_engine) as session:
        msgs = session.exec(select(Message).where(Message.candidate_id == candidate_id)).all()
        assert len(msgs) == 6


def test_detailed_initial_prompt_proceeds_directly_to_recommendations(
    client: TestClient,
    mock_responses: dict,
):
    detailed = (
        "I have 3 years of Python and FastAPI backend experience. "
        "I want a full-time remote backend engineer role."
    )
    mock_responses[detailed] = {
        "facts": {"total_experience_months": 36},
        "skills": [
            {"name": "Python", "months": 36, "evidence_quote": "3 years of Python"},
            {"name": "FastAPI", "evidence_quote": "FastAPI"},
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
        "gaps": [],
    }

    resp = client.post("/api/chat", json={"utterance": detailed})
    assert resp.status_code == 200
    body = resp.json()
    assert body["readiness"]["ready_for_recommendations"] is True
    assert body["recommendations"]["eligible_recommendations"][0]["job_id"] == "demo-job-01"
