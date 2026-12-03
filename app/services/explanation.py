"""Grounded, deterministic explanations built strictly from matching evidence."""

from dataclasses import dataclass, field
from typing import Optional

from app.models.tables import Job
from app.services.eligibility import EligibilityResult
from app.services.ranking import RankingBreakdown


@dataclass
class JobExplanation:
    """Structured explanation grounded in eligibility and ranking evidence."""

    summary: str
    matched_requirements: list[str] = field(default_factory=list)
    relevant_skills: list[str] = field(default_factory=list)
    preference_alignment: list[str] = field(default_factory=list)
    missing_mandatory_info: list[str] = field(default_factory=list)
    rejection_reasons: list[str] = field(default_factory=list)


def build_grounded_explanation(
    job: Job,
    eligibility: EligibilityResult,
    ranking: Optional[RankingBreakdown] = None,
) -> JobExplanation:
    """Generate a grounded explanation without inventing unsupported claims."""
    relevant_skills: list[str] = []
    preference_alignment: list[str] = []

    if ranking is not None:
        relevant_skills = ranking.matched_required_skills + [
            f"{s} (preferred)" for s in ranking.matched_preferred_skills
        ]
        preference_alignment = list(ranking.aligned_preferences)

    if eligibility.status == "eligible":
        skill_note = (
            f"Matched skills: {', '.join(relevant_skills)}."
            if relevant_skills
            else "No direct skill overlap recorded."
        )
        summary = (
            f"{job.title} at {job.company} is eligible ({job.remote_policy}, {job.employment_type}). "
            f"{skill_note}"
        )
    elif eligibility.status == "insufficient_information":
        summary = (
            f"{job.title} at {job.company} requires verification for missing mandatory fields: "
            f"{', '.join(eligibility.missing_mandatory_fields)}."
        )
    else:
        summary = (
            f"{job.title} at {job.company} is ineligible: "
            f"{'; '.join(eligibility.rejection_reasons)}."
        )

    return JobExplanation(
        summary=summary,
        matched_requirements=list(eligibility.matched_requirements),
        relevant_skills=relevant_skills,
        preference_alignment=preference_alignment,
        missing_mandatory_info=list(eligibility.missing_mandatory_fields),
        rejection_reasons=list(eligibility.rejection_reasons),
    )
