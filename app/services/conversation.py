"""Controlled conversational workflow with deterministic readiness and clarification."""

from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Session

from app.models.tables import Message
from app.schemas.candidate import CandidateUnderstanding, ConstraintField
from app.schemas.conversation import ConversationTurnResponse, ReadinessAssessment
from app.services.extraction import ExtractionService
from app.services.profile import ProfileService
from app.services.recommendation import recommend_jobs
from app.services.retrieval import EmbeddingClient

_CLARIFICATION_QUESTIONS: dict[str, str] = {
    "role": (
        "What target role are you looking for (e.g., backend engineer, AI/ML engineer, "
        "full-time data scientist), and are you open to any alternative roles?"
    ),
    "employment_type": (
        "Great! Are you looking for an internship, a full-time role, a contract, "
        "or are you open to multiple employment types?"
    ),
    "remote_policy": (
        "Got it. Do you require a remote role, or are you open to hybrid or onsite "
        "(and if so, in which location)?"
    ),
    "experience": (
        "How much total relevant experience do you have (in months or years), "
        "and what are your strongest technical skills?"
    ),
}


def assess_profile_readiness(understanding: CandidateUnderstanding) -> ReadinessAssessment:
    """Deterministically decide whether enough core info exists to recommend jobs.

    Core dimensions required before recommending:
    1. role (in constraints or candidate factual roles)
    2. employment_type (in hard, soft, or alternative constraints)
    3. remote_policy (in hard, soft, or alternative constraints)
    4. experience (total_experience_months is explicitly known, not None)
    """
    all_constraints = (
        understanding.constraints.hard
        + understanding.constraints.soft
        + understanding.constraints.alternative
    )
    present_fields = {c.field for c in all_constraints}

    has_role = ConstraintField.ROLE in present_fields or len(understanding.facts.roles) > 0
    has_employment = ConstraintField.EMPLOYMENT_TYPE in present_fields
    has_remote = ConstraintField.REMOTE_POLICY in present_fields
    has_experience = understanding.facts.total_experience_months is not None

    missing_core: list[str] = []
    if not has_role:
        missing_core.append("role")
    if not has_employment:
        missing_core.append("employment_type")
    if not has_remote:
        missing_core.append("remote_policy")
    if not has_experience:
        missing_core.append("experience")

    missing_optional: list[str] = []
    if ConstraintField.SALARY_MIN not in present_fields and ConstraintField.SALARY_MAX not in present_fields:
        missing_optional.append("salary_min")
    if ConstraintField.DOMAIN not in present_fields:
        missing_optional.append("domain")

    ready = len(missing_core) == 0
    next_question = _CLARIFICATION_QUESTIONS[missing_core[0]] if missing_core else None

    return ReadinessAssessment(
        ready_for_recommendations=ready,
        missing_core_fields=missing_core,
        missing_optional_fields=missing_optional,
        next_question=next_question,
    )


def handle_conversation_turn(
    utterance: str,
    session: Session,
    extractor: ExtractionService,
    candidate_id: Optional[str] = None,
    embedding_client: Optional[EmbeddingClient] = None,
    limit: int = 10,
) -> Optional[ConversationTurnResponse]:
    """Process one user turn: extract/merge profile, persist messages, clarify or recommend."""
    profile_service = ProfileService(session=session, extractor=extractor)

    if candidate_id is None:
        candidate = profile_service.create_candidate(utterance)
    else:
        candidate = profile_service.update_preferences(candidate_id, utterance)
        if candidate is None:
            return None

    understanding = CandidateUnderstanding.model_validate(candidate.understanding)
    readiness = assess_profile_readiness(understanding)

    now = datetime.now(timezone.utc)
    session.add(
        Message(
            candidate_id=candidate.id,
            role="user",
            content=utterance,
            metadata_json={"ready_after_turn": readiness.ready_for_recommendations},
            created_at=now,
        )
    )

    recommendations = None
    if readiness.ready_for_recommendations:
        recommendations = recommend_jobs(
            candidate_id=candidate.id,
            understanding=understanding,
            session=session,
            embedding_client=embedding_client,
            limit=limit,
            auto_populate_embeddings=embedding_client is not None,
        )
        eligible_count = len(recommendations.eligible_recommendations)
        if eligible_count > 0:
            top = recommendations.eligible_recommendations[0]
            assistant_message = (
                f"I found {eligible_count} eligible match(es) from the curated demo dataset. "
                f"Top match: {top.title} at {top.company} (score {top.final_score:.2f}). "
                "You can also refine any preference (e.g., remote policy, salary, or role)."
            )
        else:
            assistant_message = (
                "Your profile is complete, but 0 curated demo jobs satisfy all of your hard constraints. "
                "Check the ineligible/insufficient-information sections below or relax a constraint."
            )
    else:
        assistant_message = readiness.next_question or "Could you share a bit more about your job preferences?"

    session.add(
        Message(
            candidate_id=candidate.id,
            role="assistant",
            content=assistant_message,
            metadata_json={
                "missing_core_fields": readiness.missing_core_fields,
                "ready_for_recommendations": readiness.ready_for_recommendations,
            },
            created_at=datetime.now(timezone.utc),
        )
    )
    session.commit()

    return ConversationTurnResponse(
        candidate_id=candidate.id,
        assistant_message=assistant_message,
        readiness=readiness,
        understanding=understanding,
        recommendations=recommendations,
    )
