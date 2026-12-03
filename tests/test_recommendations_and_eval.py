"""Tests for job intelligence, retrieval, eligibility, ranking, explanations, evaluation, and API."""

import math

from fastapi.testclient import TestClient
import pytest
from sqlmodel import Session, select

from app.api.routes import get_embedding_client
from app.models.tables import Job, JobEmbedding, JobIntelligence
from app.schemas.candidate import (
    CandidateConstraints,
    CandidateFacts,
    CandidateUnderstanding,
    ConstraintField,
    ConstraintItem,
    RoleCategory,
    RoleFact,
    SkillItem,
)
from app.services.eligibility import evaluate_eligibility
from app.services.evaluation import (
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
    run_evaluation_suite,
)
from app.services.job_intelligence import seed_job_intelligence
from app.services.recommendation import recommend_jobs
from app.services.retrieval import (
    BM25Retriever,
    EmbeddingValidationError,
    HybridRetriever,
    SemanticRetriever,
)


class DeterministicTestEmbeddingClient:
    """Deterministic local embedding client for offline unit/integration tests."""

    def __init__(self, model_name: str = "test-embed-v1", dimension: int = 4) -> None:
        self.model_name = model_name
        self.dimension = dimension

    def embed_text(self, text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float]:
        lower = text.lower()
        # 4D semantic basis: [backend/python, ml/ai, frontend/react, devops/cloud]
        vec = [
            1.0 if any(k in lower for k in ("backend", "python", "fastapi", "postgresql")) else 0.1,
            1.0 if any(k in lower for k in ("ml", "pytorch", "llm", "data scientist")) else 0.1,
            1.0 if any(k in lower for k in ("frontend", "react", "typescript", "css")) else 0.1,
            1.0 if any(k in lower for k in ("devops", "terraform", "kubernetes", "aws")) else 0.1,
        ]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]


def test_job_intelligence_seeded_idempotently_with_provenance(test_engine):
    with Session(test_engine) as session:
        jobs = session.exec(select(Job)).all()
        intels = session.exec(select(JobIntelligence)).all()
        assert len(jobs) == 10
        assert len(intels) == 10

        # Idempotent re-run inserts 0 duplicates
        assert seed_job_intelligence(session) == 0

        intel_by_job = {row.job_id: row for row in intels}
        # Company size is never fabricated from company name
        assert all(row.company_size is None for row in intels)
        assert all("company_size" in row.unknown_fields for row in intels)
        # Beacon Payments has 'payment settlement' in description -> inferred fintech
        assert intel_by_job["demo-job-02"].domain == "fintech"
        assert intel_by_job["demo-job-02"].provenance["domain"]["status"] == "inferred"
        # Seedling Tech has no domain keywords in text -> unknown
        assert intel_by_job["demo-job-08"].domain is None
        assert intel_by_job["demo-job-08"].provenance["domain"]["status"] == "unknown"


def test_bm25_keyword_retrieval_ranks_relevant_jobs_first(test_engine):
    with Session(test_engine) as session:
        jobs = session.exec(select(Job)).all()
        intels = {row.job_id: row for row in session.exec(select(JobIntelligence)).all()}

    retriever = BM25Retriever()
    hits = retriever.search("Python FastAPI PostgreSQL backend", jobs, intels, limit=5)
    assert len(hits) > 0
    assert hits[0].job_id == "demo-job-01"
    assert hits[0].keyword_rank == 1
    assert "python" in hits[0].matched_terms
    assert "fastapi" in hits[0].matched_terms


def test_semantic_retrieval_and_stale_embedding_handling(test_engine):
    client = DeterministicTestEmbeddingClient()
    semantic = SemanticRetriever(embedding_client=client)

    with Session(test_engine) as session:
        jobs = session.exec(select(Job)).all()
        intels = {row.job_id: row for row in session.exec(select(JobIntelligence)).all()}

        # Initially empty -> returns [] when auto_populate=False
        assert semantic.search("PyTorch LLM", session, jobs, intels, auto_populate=False) == []

        # Populate embeddings
        populated = semantic.ensure_job_embeddings(session, jobs, intels)
        assert populated == 10
        assert semantic.ensure_job_embeddings(session, jobs, intels) == 0

        hits = semantic.search("PyTorch LLM applied ml", session, jobs, intels, limit=3)
        assert len(hits) == 3
        assert hits[0].job_id == "demo-job-03"
        assert hits[0].semantic_rank == 1

        # Stale model_name is ignored safely
        row = session.exec(select(JobEmbedding).where(JobEmbedding.job_id == "demo-job-03")).one()
        row.model_name = "outdated-model"
        session.add(row)
        session.commit()

        hits_after_stale = semantic.search("PyTorch LLM applied ml", session, jobs, intels, limit=10)
        assert all(h.job_id != "demo-job-03" for h in hits_after_stale)


def test_hybrid_rrf_deduplicates_and_merges_ranks(test_engine):
    client = DeterministicTestEmbeddingClient()
    semantic = SemanticRetriever(embedding_client=client)
    hybrid = HybridRetriever(semantic_retriever=semantic)

    with Session(test_engine) as session:
        jobs = session.exec(select(Job)).all()
        intels = {row.job_id: row for row in session.exec(select(JobIntelligence)).all()}
        hits = hybrid.retrieve(
            "Python FastAPI backend",
            session,
            jobs,
            intels,
            limit=10,
            auto_populate_embeddings=True,
        )

    hit_ids = [h.job_id for h in hits]
    assert len(hit_ids) == len(set(hit_ids))
    top_hit = hits[0]
    assert top_hit.job_id == "demo-job-01"
    assert top_hit.keyword_rank is not None
    assert top_hit.semantic_rank is not None


def test_similarity_cannot_override_hard_constraints_and_unknowns_are_not_eligible(test_engine):
    with Session(test_engine) as session:
        jobs = {j.id: j for j in session.exec(select(Job)).all()}
        intels = {r.job_id: r for r in session.exec(select(JobIntelligence)).all()}

        # Candidate wants remote ONLY, has 36m exp, Python + Go + Distributed Systems
        # demo-job-02 matches skills strongly but is 'hybrid' -> MUST be ineligible
        understanding = CandidateUnderstanding(
            facts=CandidateFacts(total_experience_months=36),
            skills=[
                SkillItem(name="Python", evidence_quote="Python"),
                SkillItem(name="Go", evidence_quote="Go"),
                SkillItem(name="Distributed Systems", evidence_quote="Distributed Systems"),
            ],
            constraints=CandidateConstraints(
                hard=[
                    ConstraintItem(field=ConstraintField.REMOTE_POLICY, value="remote", evidence_quote="remote"),
                ],
                soft=[
                    ConstraintItem(field=ConstraintField.DOMAIN, value="fintech", evidence_quote="fintech"),
                ],
                alternative=[],
            ),
            latest_raw_utterance="Remote only, preferably fintech, Python Go Distributed Systems",
        )

        rec = recommend_jobs(
            candidate_id="c-1",
            understanding=understanding,
            session=session,
            embedding_client=DeterministicTestEmbeddingClient(),
            limit=10,
            auto_populate_embeddings=True,
        )
        eligible_ids = {i.job_id for i in rec.eligible_recommendations}
        ineligible_ids = {i.job_id for i in rec.ineligible_jobs}
        assert "demo-job-02" not in eligible_ids
        assert "demo-job-02" in ineligible_ids

        # Unknown candidate experience against job requiring 24m -> insufficient_information
        unknown_exp_candidate = CandidateUnderstanding(
            facts=CandidateFacts(total_experience_months=None),
            skills=[SkillItem(name="Python", evidence_quote="Python")],
            constraints=CandidateConstraints(),
            latest_raw_utterance="I know Python",
        )
        res_01 = evaluate_eligibility(unknown_exp_candidate, jobs["demo-job-01"], intels["demo-job-01"])
        assert res_01.status == "insufficient_information"
        assert "candidate_total_experience_months" in res_01.missing_mandatory_fields


def test_evaluation_metrics_and_curated_suite(test_engine):
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=2) == 0.5
    assert mean_reciprocal_rank(["x", "a", "b"], {"a"}) == 0.5
    assert ndcg_at_k(["a", "b"], {"a": 3.0, "b": 1.0}, k=2) == 1.0

    with Session(test_engine) as session:
        metrics = run_evaluation_suite(session, embedding_client=DeterministicTestEmbeddingClient())
        assert metrics["recall_at_5"] == 1.0
        assert metrics["mrr"] == 1.0
        assert metrics["ndcg_at_5"] == 1.0
        assert metrics["eligibility_accuracy"] == 1.0


def test_recommendation_api_endpoint_and_grounded_explanations(
    client: TestClient,
    mock_responses: dict,
):
    utterance = (
        "I have 3 years of Python and FastAPI backend experience. "
        "I want a full-time remote backend engineer role."
    )
    mock_responses[utterance] = {
        "facts": {
            "roles": [{"role": "backend_engineer", "evidence_quote": "backend experience"}],
            "experience_intervals": [],
            "total_experience_months": 36,
            "locations": [],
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
        "gaps": [],
    }

    created = client.post("/api/candidates", json={"utterance": utterance})
    assert created.status_code == 201
    candidate_id = created.json()["id"]

    client.app.dependency_overrides[get_embedding_client] = lambda: DeterministicTestEmbeddingClient()

    rec_resp = client.get(f"/api/candidates/{candidate_id}/recommendations?limit=5")
    assert rec_resp.status_code == 200
    body = rec_resp.json()
    assert body["total_jobs_evaluated"] == 10
    assert len(body["eligible_recommendations"]) == 1
    top = body["eligible_recommendations"][0]
    assert top["job_id"] == "demo-job-01"
    assert top["eligibility_status"] == "eligible"
    assert "Python" in top["explanation"]["relevant_skills"]
    assert "FastAPI" in top["explanation"]["relevant_skills"]
    assert len(body["ineligible_jobs"]) == 9

    # Unknown candidate returns 404
    assert client.get("/api/candidates/nonexistent-id/recommendations").status_code == 404
