"""Structured job intelligence builder and idempotent seeder."""

from datetime import datetime, timezone
import re
from typing import Any, Optional

from sqlmodel import Session, select

from app.models.tables import Job, JobIntelligence

_ROLE_FAMILY_MAP: dict[str, str] = {
    "backend_engineer": "engineering",
    "frontend_engineer": "engineering",
    "fullstack_engineer": "engineering",
    "devops_engineer": "engineering",
    "mobile_engineer": "engineering",
    "ml_engineer": "data_ai",
    "data_engineer": "data_ai",
    "data_scientist": "data_ai",
    "product_manager": "product",
    "qa_engineer": "quality_engineering",
}

_DOMAIN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("fintech", re.compile(r"\b(payment|payments|fintech|settlement|banking|ledger)\b", re.IGNORECASE)),
    ("ai", re.compile(r"\b(llm|model serving|pytorch|machine learning|applied ml)\b", re.IGNORECASE)),
    ("analytics", re.compile(r"\b(analytics|warehouse|a/b tests|experimentation|metrics)\b", re.IGNORECASE)),
    ("cloud_infrastructure", re.compile(r"\b(cloud infrastructure|terraform|kubernetes|multi-region|ci/cd)\b", re.IGNORECASE)),
]


def _infer_seniority(job: Job) -> tuple[str, str, Optional[str]]:
    title_lower = job.title.lower()
    if "intern" in title_lower or job.employment_type == "internship":
        return "intern", "curated", f"title/employment_type: {job.title}"
    if "junior" in title_lower or (job.min_experience_months is not None and job.min_experience_months == 0):
        return "junior", "inferred", f"title={job.title!r}, min_experience_months={job.min_experience_months}"
    if "senior" in title_lower or "staff" in title_lower or "principal" in title_lower:
        return "senior", "inferred", f"title={job.title!r}"
    if job.min_experience_months is not None:
        if job.min_experience_months >= 48:
            return "senior", "inferred", f"min_experience_months={job.min_experience_months}"
        if job.min_experience_months >= 12:
            return "mid", "inferred", f"min_experience_months={job.min_experience_months}"
        return "junior", "inferred", f"min_experience_months={job.min_experience_months}"
    return "unknown", "unknown", None


def _infer_domain_from_text(job: Job) -> tuple[Optional[str], str, Optional[str]]:
    # Only infer domain from title/description text, never from company name alone.
    text = f"{job.title} {job.description}"
    for domain_name, pattern in _DOMAIN_PATTERNS:
        match = pattern.search(text)
        if match:
            return domain_name, "inferred", match.group(0)
    return None, "unknown", None


def build_job_intelligence(job: Job) -> JobIntelligence:
    """Derive structured JobIntelligence with explicit provenance and unknown tracking."""
    now = datetime.now(timezone.utc)
    role_family = _ROLE_FAMILY_MAP.get(job.role_category, "other")
    seniority, seniority_status, seniority_evidence = _infer_seniority(job)
    domain, domain_status, domain_evidence = _infer_domain_from_text(job)

    is_internship = job.employment_type == "internship" or "intern" in job.title.lower()
    is_entry_level = (
        is_internship
        or seniority == "junior"
        or (job.min_experience_months is not None and job.min_experience_months <= 12)
    )

    qualifications: list[str] = list(job.required_skills)
    if job.min_experience_months is not None:
        qualifications.append(f"Minimum {job.min_experience_months} months experience")

    mandatory_requirements: list[dict[str, Any]] = [
        {
            "field": "role_category",
            "value": job.role_category,
            "provenance": "curated",
        },
        {
            "field": "remote_policy",
            "value": job.remote_policy,
            "provenance": "curated",
        },
        {
            "field": "employment_type",
            "value": job.employment_type,
            "provenance": "curated",
        },
        {
            "field": "required_skills",
            "value": list(job.required_skills),
            "provenance": "curated",
        },
    ]
    if job.min_experience_months is not None:
        mandatory_requirements.append(
            {
                "field": "min_experience_months",
                "value": job.min_experience_months,
                "provenance": "curated",
            }
        )

    preferred_requirements: list[dict[str, Any]] = []
    if job.preferred_skills:
        preferred_requirements.append(
            {
                "field": "preferred_skills",
                "value": list(job.preferred_skills),
                "provenance": "curated",
            }
        )
    if domain is not None:
        preferred_requirements.append(
            {
                "field": "domain",
                "value": domain,
                "provenance": domain_status,
                "evidence": domain_evidence,
            }
        )

    unknown_fields: list[str] = ["company_size", "industry"]
    if domain is None:
        unknown_fields.append("domain")
    if job.min_experience_months is None:
        unknown_fields.append("min_experience_months")
    if job.max_experience_months is None:
        unknown_fields.append("max_experience_months")
    if job.salary_min is None:
        unknown_fields.append("salary_min")
    if job.salary_max is None:
        unknown_fields.append("salary_max")

    provenance: dict[str, Any] = {
        "role_category": {"status": "curated", "evidence": job.role_category},
        "role_family": {"status": "curated", "evidence": job.role_category},
        "remote_policy": {"status": "curated", "evidence": job.remote_policy},
        "employment_type": {"status": "curated", "evidence": job.employment_type},
        "location": {"status": "curated", "evidence": job.location},
        "seniority": {"status": seniority_status, "evidence": seniority_evidence},
        "domain": {"status": domain_status, "evidence": domain_evidence},
        "industry": {"status": "unknown", "evidence": None},
        "company_size": {"status": "unknown", "evidence": None},
        "min_experience_months": {
            "status": "curated" if job.min_experience_months is not None else "unknown",
            "evidence": str(job.min_experience_months) if job.min_experience_months is not None else None,
        },
        "salary_range": {
            "status": "curated" if (job.salary_min is not None or job.salary_max is not None) else "unknown",
            "evidence": f"{job.salary_min}-{job.salary_max} {job.currency}"
            if (job.salary_min is not None or job.salary_max is not None)
            else None,
        },
    }

    source_metadata: dict[str, Any] = {
        "source_type": job.dataset_label,
        "verified": False,
        "source_url": None,
        "external_id": None,
    }

    return JobIntelligence(
        job_id=job.id,
        role_family=role_family,
        seniority=seniority,
        domain=domain,
        industry=None,
        company_size=None,
        qualifications=qualifications,
        mandatory_requirements=mandatory_requirements,
        preferred_requirements=preferred_requirements,
        is_internship=is_internship,
        is_entry_level=is_entry_level,
        unknown_fields=unknown_fields,
        provenance=provenance,
        source_metadata=source_metadata,
        created_at=now,
        updated_at=now,
    )


def seed_job_intelligence(session: Session) -> int:
    """Idempotently populate JobIntelligence for any Job missing a record."""
    existing_job_ids = set(session.exec(select(JobIntelligence.job_id)).all())
    jobs = session.exec(select(Job)).all()
    inserted = 0
    for job in jobs:
        if job.id not in existing_job_ids:
            session.add(build_job_intelligence(job))
            inserted += 1
    if inserted:
        session.commit()
    return inserted
