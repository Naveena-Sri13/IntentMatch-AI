"""Reusable retrieval, eligibility, and ranking evaluation metrics and curated benchmark."""

from dataclasses import dataclass
import math
from typing import Optional

from sqlmodel import Session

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
from app.services.recommendation import recommend_jobs
from app.services.retrieval import EmbeddingClient


def recall_at_k(recommended_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute Recall@K for a ranked list of job IDs."""
    if not relevant_ids:
        return 1.0
    top_k = set(recommended_ids[:k])
    return len(top_k & relevant_ids) / len(relevant_ids)


def mean_reciprocal_rank(recommended_ids: list[str], relevant_ids: set[str]) -> float:
    """Compute Reciprocal Rank for a single query."""
    for idx, job_id in enumerate(recommended_ids, start=1):
        if job_id in relevant_ids:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(recommended_ids: list[str], relevance_grades: dict[str, float], k: int) -> float:
    """Compute Normalized Discounted Cumulative Gain (NDCG@K)."""
    top_k = recommended_ids[:k]
    dcg = sum(
        (2.0 ** relevance_grades.get(job_id, 0.0) - 1.0) / math.log2(idx + 1)
        for idx, job_id in enumerate(top_k, start=1)
        if relevance_grades.get(job_id, 0.0) > 0.0
    )
    ideal_grades = sorted(relevance_grades.values(), reverse=True)[:k]
    idcg = sum(
        (2.0 ** grade - 1.0) / math.log2(idx + 1)
        for idx, grade in enumerate(ideal_grades, start=1)
        if grade > 0.0
    )
    if idcg == 0.0:
        return 1.0 if not relevance_grades else 0.0
    return dcg / idcg


@dataclass
class EvalCase:
    """Single curated evaluation scenario."""

    name: str
    understanding: CandidateUnderstanding
    expected_eligible_ids: set[str]
    expected_ineligible_ids: set[str]
    expected_insufficient_ids: set[str]
    relevant_grades: dict[str, float]


CURATED_EVAL_CASES: list[EvalCase] = [
    EvalCase(
        name="remote_python_fastapi_backend_36m",
        understanding=CandidateUnderstanding(
            facts=CandidateFacts(
                roles=[RoleFact(role=RoleCategory.BACKEND_ENGINEER, evidence_quote="backend")],
                total_experience_months=36,
            ),
            skills=[
                SkillItem(name="Python", months=36, evidence_quote="Python"),
                SkillItem(name="FastAPI", evidence_quote="FastAPI"),
                SkillItem(name="PostgreSQL", evidence_quote="PostgreSQL"),
            ],
            constraints=CandidateConstraints(
                hard=[
                    ConstraintItem(field=ConstraintField.ROLE, value="backend_engineer", evidence_quote="backend"),
                    ConstraintItem(field=ConstraintField.REMOTE_POLICY, value="remote", evidence_quote="remote"),
                    ConstraintItem(field=ConstraintField.EMPLOYMENT_TYPE, value="full_time", evidence_quote="full-time"),
                ],
                soft=[],
                alternative=[],
            ),
            latest_raw_utterance="Remote full-time backend Python FastAPI PostgreSQL",
        ),
        expected_eligible_ids={"demo-job-01"},
        expected_ineligible_ids={"demo-job-02", "demo-job-08"},
        expected_insufficient_ids=set(),
        relevant_grades={"demo-job-01": 3.0},
    ),
    EvalCase(
        name="unknown_company_size_hard_constraint",
        understanding=CandidateUnderstanding(
            facts=CandidateFacts(total_experience_months=48),
            skills=[SkillItem(name="Python", evidence_quote="Python")],
            constraints=CandidateConstraints(
                hard=[
                    ConstraintItem(field=ConstraintField.COMPANY_SIZE, value="startup", evidence_quote="startup only"),
                ],
                soft=[],
                alternative=[],
            ),
            latest_raw_utterance="Python developer at a startup only",
        ),
        expected_eligible_ids=set(),
        expected_ineligible_ids=set(),
        expected_insufficient_ids={f"demo-job-{i:02d}" for i in range(1, 11)},
        relevant_grades={},
    ),
]


def run_evaluation_suite(
    session: Session,
    cases: Optional[list[EvalCase]] = None,
    embedding_client: Optional[EmbeddingClient] = None,
    k: int = 5,
) -> dict[str, float]:
    """Run evaluation cases and return aggregate Recall@K, MRR, NDCG@K, and eligibility accuracy."""
    eval_cases = cases or CURATED_EVAL_CASES
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    eligibility_checks: list[float] = []

    for idx, case in enumerate(eval_cases):
        rec = recommend_jobs(
            candidate_id=f"eval-{idx}",
            understanding=case.understanding,
            session=session,
            embedding_client=embedding_client,
            limit=10,
        )
        ranked_ids = [item.job_id for item in rec.eligible_recommendations]
        relevant_ids = set(case.relevant_grades.keys())

        recalls.append(recall_at_k(ranked_ids, relevant_ids, k))
        mrrs.append(mean_reciprocal_rank(ranked_ids, relevant_ids) if relevant_ids else 1.0)
        ndcgs.append(ndcg_at_k(ranked_ids, case.relevant_grades, k))

        actual_eligible = {i.job_id for i in rec.eligible_recommendations}
        actual_ineligible = {i.job_id for i in rec.ineligible_jobs}
        actual_insufficient = {i.job_id for i in rec.insufficient_information_jobs}

        ok = (
            case.expected_eligible_ids.issubset(actual_eligible)
            and case.expected_ineligible_ids.issubset(actual_ineligible)
            and case.expected_insufficient_ids.issubset(actual_insufficient)
        )
        eligibility_checks.append(1.0 if ok else 0.0)

    n = len(eval_cases) or 1
    return {
        f"recall_at_{k}": round(sum(recalls) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        f"ndcg_at_{k}": round(sum(ndcgs) / n, 4),
        "eligibility_accuracy": round(sum(eligibility_checks) / n, 4),
    }
