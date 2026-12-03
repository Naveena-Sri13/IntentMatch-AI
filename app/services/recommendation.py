"""Recommendation orchestrator separating retrieval, eligibility, ranking, and explanation."""

from typing import Optional

from sqlmodel import Session, select

from app.models.tables import Job, JobIntelligence
from app.schemas.candidate import CandidateUnderstanding
from app.schemas.recommendation import (
    ExplanationSchema,
    RecommendationResponse,
    RecommendedJobItem,
    RetrievalDebugSchema,
)
from app.services.eligibility import evaluate_eligibility
from app.services.explanation import build_grounded_explanation
from app.services.ranking import score_eligible_job
from app.services.retrieval import (
    EmbeddingClient,
    HybridRetriever,
    SemanticRetriever,
    build_candidate_query_text,
)


def recommend_jobs(
    candidate_id: str,
    understanding: CandidateUnderstanding,
    session: Session,
    embedding_client: Optional[EmbeddingClient] = None,
    limit: int = 10,
    auto_populate_embeddings: bool = False,
) -> RecommendationResponse:
    """Run retrieval -> eligibility -> ranking (eligible only) -> grounded explanation."""
    jobs = list(session.exec(select(Job)).all())
    intel_by_job = {
        row.job_id: row for row in session.exec(select(JobIntelligence)).all()
    }

    query_text = build_candidate_query_text(understanding)
    retriever = HybridRetriever(
        semantic_retriever=SemanticRetriever(embedding_client=embedding_client)
    )
    hits = retriever.retrieve(
        query_text=query_text,
        session=session,
        jobs=jobs,
        intel_by_job=intel_by_job,
        limit=max(len(jobs), limit),
        auto_populate_embeddings=auto_populate_embeddings,
    )
    hits_by_job = {h.job_id: h for h in hits}
    max_ret_score = max((h.score for h in hits), default=1.0)

    eligible_items: list[RecommendedJobItem] = []
    insufficient_items: list[RecommendedJobItem] = []
    ineligible_items: list[RecommendedJobItem] = []

    for job in jobs:
        intel = intel_by_job.get(job.id)
        hit = hits_by_job.get(job.id)
        eligibility = evaluate_eligibility(understanding, job, intel)

        retrieval_debug = (
            RetrievalDebugSchema(
                rrf_score=round(hit.score, 6),
                keyword_rank=hit.keyword_rank,
                keyword_score=round(hit.keyword_score, 4) if hit.keyword_score is not None else None,
                semantic_rank=hit.semantic_rank,
                semantic_score=round(hit.semantic_score, 4) if hit.semantic_score is not None else None,
                matched_terms=hit.matched_terms,
            )
            if hit is not None
            else None
        )

        if eligibility.status == "eligible":
            ranking = score_eligible_job(
                understanding=understanding,
                job=job,
                intel=intel,
                retrieval_hit=hit,
                max_retrieval_score=max_ret_score,
            )
            explanation = build_grounded_explanation(job, eligibility, ranking)
            eligible_items.append(
                RecommendedJobItem(
                    job_id=job.id,
                    title=job.title,
                    company=job.company,
                    role_category=job.role_category,
                    location=job.location,
                    remote_policy=job.remote_policy,
                    employment_type=job.employment_type,
                    min_experience_months=job.min_experience_months,
                    max_experience_months=job.max_experience_months,
                    required_skills=list(job.required_skills),
                    preferred_skills=list(job.preferred_skills),
                    dataset_label=job.dataset_label,
                    eligibility_status=eligibility.status,
                    final_score=ranking.final_score,
                    signals=ranking.signals,
                    retrieval=retrieval_debug,
                    explanation=ExplanationSchema(
                        summary=explanation.summary,
                        matched_requirements=explanation.matched_requirements,
                        relevant_skills=explanation.relevant_skills,
                        preference_alignment=explanation.preference_alignment,
                        missing_mandatory_info=explanation.missing_mandatory_info,
                        rejection_reasons=explanation.rejection_reasons,
                    ),
                )
            )
        else:
            explanation = build_grounded_explanation(job, eligibility, None)
            item = RecommendedJobItem(
                job_id=job.id,
                title=job.title,
                company=job.company,
                role_category=job.role_category,
                location=job.location,
                remote_policy=job.remote_policy,
                employment_type=job.employment_type,
                min_experience_months=job.min_experience_months,
                max_experience_months=job.max_experience_months,
                required_skills=list(job.required_skills),
                preferred_skills=list(job.preferred_skills),
                dataset_label=job.dataset_label,
                eligibility_status=eligibility.status,
                final_score=None,
                signals={},
                retrieval=retrieval_debug,
                explanation=ExplanationSchema(
                    summary=explanation.summary,
                    matched_requirements=explanation.matched_requirements,
                    relevant_skills=explanation.relevant_skills,
                    preference_alignment=explanation.preference_alignment,
                    missing_mandatory_info=explanation.missing_mandatory_info,
                    rejection_reasons=explanation.rejection_reasons,
                ),
            )
            if eligibility.status == "insufficient_information":
                insufficient_items.append(item)
            else:
                ineligible_items.append(item)

    eligible_items.sort(
        key=lambda x: (-(x.final_score or 0.0), -(x.retrieval.rrf_score if x.retrieval else 0.0), x.job_id)
    )

    return RecommendationResponse(
        candidate_id=candidate_id,
        query_text=query_text,
        eligible_recommendations=eligible_items[:limit],
        insufficient_information_jobs=insufficient_items,
        ineligible_jobs=ineligible_items,
        total_jobs_evaluated=len(jobs),
    )
