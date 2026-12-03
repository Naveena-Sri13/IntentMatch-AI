"""Multi-signal personalized ranking for eligible jobs."""

from dataclasses import dataclass, field
from typing import Optional

from app.models.tables import Job, JobIntelligence
from app.schemas.candidate import CandidateUnderstanding, ConstraintField
from app.services.retrieval import RetrievalHit

# Explicit, documented weights summing to 1.00
RANKING_WEIGHTS: dict[str, float] = {
    "required_skill_coverage": 0.30,
    "semantic_relevance": 0.20,
    "role_alignment": 0.15,
    "preferred_skill_coverage": 0.10,
    "experience_compatibility": 0.10,
    "location_preference": 0.05,
    "employment_type": 0.05,
    "preference_strength": 0.05,
}


@dataclass
class RankingBreakdown:
    """Transparent per-signal ranking scores for a single eligible job."""

    job_id: str
    final_score: float
    signals: dict[str, float]
    matched_required_skills: list[str] = field(default_factory=list)
    matched_preferred_skills: list[str] = field(default_factory=list)
    aligned_preferences: list[str] = field(default_factory=list)


def _skill_overlap(candidate_skills: set[str], job_skills: list[str]) -> tuple[float, list[str]]:
    if not job_skills:
        return 1.0, []
    matched = [s for s in job_skills if s.lower() in candidate_skills]
    return len(matched) / len(job_skills), matched


def _role_alignment_score(understanding: CandidateUnderstanding, job: Job) -> tuple[float, list[str]]:
    job_role = job.role_category.lower()
    hard_roles = {
        str(v).lower()
        for c in understanding.constraints.hard
        if c.field == ConstraintField.ROLE
        for v in (c.value if isinstance(c.value, list) else [c.value])
    }
    fact_roles = {r.role.value.lower() for r in understanding.facts.roles}
    soft_roles = {
        str(v).lower()
        for c in understanding.constraints.soft
        if c.field == ConstraintField.ROLE
        for v in (c.value if isinstance(c.value, list) else [c.value])
    }
    alt_roles = {
        str(v).lower()
        for c in understanding.constraints.alternative
        if c.field == ConstraintField.ROLE
        for v in (c.value if isinstance(c.value, list) else [c.value])
    }

    if job_role in hard_roles or job_role in fact_roles:
        return 1.0, [f"role:{job.role_category}"]
    if job_role in soft_roles:
        return 0.8, [f"soft_role:{job.role_category}"]
    if job_role in alt_roles:
        return 0.65, [f"alternative_role:{job.role_category}"]
    if not hard_roles and not soft_roles and not alt_roles:
        return 0.5, []
    return 0.0, []


def _experience_compatibility_score(understanding: CandidateUnderstanding, job: Job) -> float:
    cand = understanding.facts.total_experience_months
    if cand is None:
        return 0.5
    min_m = job.min_experience_months
    max_m = job.max_experience_months
    if min_m is not None and cand < min_m:
        return 0.0
    if max_m is not None and cand > max_m:
        return 0.7
    return 1.0


def _location_preference_score(understanding: CandidateUnderstanding, job: Job) -> tuple[float, list[str]]:
    if job.remote_policy.lower() == "remote":
        return 1.0, ["remote_work"]
    job_loc = job.location.lower()
    cand_locs = [loc.location.lower() for loc in understanding.facts.locations]
    for c in understanding.constraints.hard + understanding.constraints.soft + understanding.constraints.alternative:
        if c.field == ConstraintField.LOCATION:
            vals = c.value if isinstance(c.value, list) else [c.value]
            cand_locs.extend(str(v).lower() for v in vals)
    if any(loc in job_loc or job_loc in loc for loc in cand_locs):
        return 1.0, [f"location:{job.location}"]
    return 0.5, []


def _employment_type_score(understanding: CandidateUnderstanding, job: Job) -> float:
    job_emp = job.employment_type.lower()
    hard_emp = {
        str(c.value).lower()
        for c in understanding.constraints.hard
        if c.field == ConstraintField.EMPLOYMENT_TYPE
    }
    soft_emp = {
        str(c.value).lower()
        for c in understanding.constraints.soft
        if c.field == ConstraintField.EMPLOYMENT_TYPE
    }
    alt_emp = {
        str(c.value).lower()
        for c in understanding.constraints.alternative
        if c.field == ConstraintField.EMPLOYMENT_TYPE
    }
    if job_emp in hard_emp or job_emp in soft_emp:
        return 1.0
    if job_emp in alt_emp:
        return 0.65
    if not hard_emp and not soft_emp and not alt_emp:
        return 0.5
    return 0.2


def _soft_preference_strength(
    understanding: CandidateUnderstanding,
    job: Job,
    intel: Optional[JobIntelligence],
) -> tuple[float, list[str]]:
    soft_items = understanding.constraints.soft
    if not soft_items:
        return 0.5, []
    aligned: list[str] = []
    for item in soft_items:
        val = str(item.value).lower()
        if item.field == ConstraintField.REMOTE_POLICY and job.remote_policy.lower() == val:
            aligned.append(f"soft_remote:{job.remote_policy}")
        elif item.field == ConstraintField.EMPLOYMENT_TYPE and job.employment_type.lower() == val:
            aligned.append(f"soft_employment:{job.employment_type}")
        elif item.field == ConstraintField.DOMAIN and intel and intel.domain and intel.domain.lower() == val:
            aligned.append(f"soft_domain:{intel.domain}")
        elif item.field == ConstraintField.LOCATION and val in job.location.lower():
            aligned.append(f"soft_location:{job.location}")
        elif item.field == ConstraintField.ROLE and job.role_category.lower() == val:
            aligned.append(f"soft_role:{job.role_category}")
    return len(aligned) / len(soft_items), aligned


def score_eligible_job(
    understanding: CandidateUnderstanding,
    job: Job,
    intel: Optional[JobIntelligence] = None,
    retrieval_hit: Optional[RetrievalHit] = None,
    max_retrieval_score: float = 1.0,
) -> RankingBreakdown:
    """Compute a transparent, multi-signal ranking breakdown for an eligible job."""
    cand_skills = {s.name.lower() for s in understanding.skills}

    req_cov, matched_req = _skill_overlap(cand_skills, job.required_skills)
    pref_cov, matched_pref = _skill_overlap(cand_skills, job.preferred_skills)

    if retrieval_hit and retrieval_hit.semantic_score is not None:
        sem_rel = max(0.0, min(1.0, (retrieval_hit.semantic_score + 1.0) / 2.0))
    elif retrieval_hit and max_retrieval_score > 0:
        sem_rel = max(0.0, min(1.0, retrieval_hit.score / max_retrieval_score))
    else:
        sem_rel = 0.0

    role_score, role_aligned = _role_alignment_score(understanding, job)
    exp_score = _experience_compatibility_score(understanding, job)
    loc_score, loc_aligned = _location_preference_score(understanding, job)
    emp_score = _employment_type_score(understanding, job)
    pref_strength, soft_aligned = _soft_preference_strength(understanding, job, intel)

    signals = {
        "required_skill_coverage": round(req_cov, 4),
        "preferred_skill_coverage": round(pref_cov, 4),
        "semantic_relevance": round(sem_rel, 4),
        "role_alignment": round(role_score, 4),
        "experience_compatibility": round(exp_score, 4),
        "location_preference": round(loc_score, 4),
        "employment_type": round(emp_score, 4),
        "preference_strength": round(pref_strength, 4),
    }

    final_score = sum(RANKING_WEIGHTS[k] * signals[k] for k in RANKING_WEIGHTS)
    aligned = role_aligned + loc_aligned + soft_aligned

    return RankingBreakdown(
        job_id=job.id,
        final_score=round(final_score, 4),
        signals=signals,
        matched_required_skills=matched_req,
        matched_preferred_skills=matched_pref,
        aligned_preferences=aligned,
    )
