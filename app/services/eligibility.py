"""Independent hard-constraint eligibility filtering."""

from dataclasses import dataclass, field
from typing import Literal, Optional

from app.models.tables import Job, JobIntelligence
from app.schemas.candidate import (
    CandidateUnderstanding,
    ConstraintField,
    ConstraintItem,
    ConstraintOperator,
)

EligibilityStatus = Literal["eligible", "ineligible", "insufficient_information"]


@dataclass
class EligibilityResult:
    """Structured eligibility outcome for a (candidate, job) pair."""

    job_id: str
    status: EligibilityStatus
    matched_requirements: list[str] = field(default_factory=list)
    rejection_reasons: list[str] = field(default_factory=list)
    missing_mandatory_fields: list[str] = field(default_factory=list)


def _alt_values_for(understanding: CandidateUnderstanding, target_field: ConstraintField) -> set[str]:
    vals: set[str] = set()
    for item in understanding.constraints.alternative:
        if item.field == target_field and item.operator in (ConstraintOperator.EQ, ConstraintOperator.IN):
            if isinstance(item.value, list):
                vals.update(str(v).lower() for v in item.value)
            else:
                vals.add(str(item.value).lower())
    return vals


def _matches_item(item: ConstraintItem, actual_value: str) -> bool:
    actual = actual_value.lower()
    if item.operator == ConstraintOperator.EQ:
        return actual == str(item.value).lower()
    if item.operator == ConstraintOperator.NEQ:
        return actual != str(item.value).lower()
    if item.operator == ConstraintOperator.IN:
        allowed = [str(v).lower() for v in (item.value if isinstance(item.value, list) else [item.value])]
        return actual in allowed
    return True


def evaluate_eligibility(
    understanding: CandidateUnderstanding,
    job: Job,
    intel: Optional[JobIntelligence] = None,
) -> EligibilityResult:
    """Evaluate whether a job satisfies all hard constraints and mandatory requirements.

    Soft preferences are never treated as mandatory filters.
    Unknown mandatory requirements produce 'insufficient_information' rather than 'eligible'.
    """
    matched: list[str] = []
    rejections: list[str] = []
    missing: list[str] = []

    hard_items = understanding.constraints.hard

    # 1. Hard role constraints
    role_eq_items = [
        c for c in hard_items
        if c.field == ConstraintField.ROLE and c.operator in (ConstraintOperator.EQ, ConstraintOperator.IN)
    ]
    role_neq_items = [
        c for c in hard_items
        if c.field == ConstraintField.ROLE and c.operator == ConstraintOperator.NEQ
    ]
    for item in role_neq_items:
        if not _matches_item(item, job.role_category):
            rejections.append(f"Excluded role {job.role_category} (candidate ruled out {item.value})")
    if role_eq_items:
        allowed_roles = set()
        for item in role_eq_items:
            if isinstance(item.value, list):
                allowed_roles.update(str(v).lower() for v in item.value)
            else:
                allowed_roles.add(str(item.value).lower())
        alt_roles = _alt_values_for(understanding, ConstraintField.ROLE)
        if job.role_category.lower() in allowed_roles:
            matched.append(f"role_category={job.role_category}")
        elif job.role_category.lower() in alt_roles:
            matched.append(f"role_category={job.role_category} (alternative)")
        else:
            rejections.append(
                f"Role mismatch: job is {job.role_category}, candidate requires {sorted(allowed_roles)}"
            )

    # 2. Hard remote_policy constraints
    for item in [c for c in hard_items if c.field == ConstraintField.REMOTE_POLICY]:
        if _matches_item(item, job.remote_policy):
            matched.append(f"remote_policy={job.remote_policy}")
        else:
            alt_remote = _alt_values_for(understanding, ConstraintField.REMOTE_POLICY)
            if item.operator == ConstraintOperator.EQ and job.remote_policy.lower() in alt_remote:
                matched.append(f"remote_policy={job.remote_policy} (alternative)")
            else:
                rejections.append(
                    f"Remote policy mismatch: job is {job.remote_policy}, candidate requires {item.operator.value} {item.value}"
                )

    # 3. Hard employment_type constraints
    for item in [c for c in hard_items if c.field == ConstraintField.EMPLOYMENT_TYPE]:
        if _matches_item(item, job.employment_type):
            matched.append(f"employment_type={job.employment_type}")
        else:
            alt_emp = _alt_values_for(understanding, ConstraintField.EMPLOYMENT_TYPE)
            if item.operator == ConstraintOperator.EQ and job.employment_type.lower() in alt_emp:
                matched.append(f"employment_type={job.employment_type} (alternative)")
            else:
                rejections.append(
                    f"Employment type mismatch: job is {job.employment_type}, candidate requires {item.operator.value} {item.value}"
                )

    # 4. Hard location constraints (applies to non-remote jobs)
    loc_eq_items = [
        c for c in hard_items
        if c.field == ConstraintField.LOCATION and c.operator in (ConstraintOperator.EQ, ConstraintOperator.IN)
    ]
    if loc_eq_items and job.remote_policy.lower() != "remote":
        job_loc = job.location.lower()
        target_locs = []
        for item in loc_eq_items:
            vals = item.value if isinstance(item.value, list) else [item.value]
            target_locs.extend(str(v).lower() for v in vals)
        if any(loc in job_loc or job_loc in loc for loc in target_locs):
            matched.append(f"location={job.location}")
        else:
            rejections.append(
                f"Location mismatch: {job.remote_policy} job in {job.location} does not match required {target_locs}"
            )

    # 5. Hard salary constraints
    for item in [c for c in hard_items if c.field == ConstraintField.SALARY_MIN]:
        min_req = float(item.value)
        if job.salary_min is None and job.salary_max is None:
            missing.append("salary_range")
        elif job.salary_max is not None and job.salary_max < min_req:
            rejections.append(
                f"Salary below minimum: job max {job.salary_max} < candidate min {int(min_req)}"
            )
        else:
            matched.append(f"salary_max>={int(min_req)}")

    for item in [c for c in hard_items if c.field == ConstraintField.SALARY_MAX]:
        max_req = float(item.value)
        if job.salary_min is None and job.salary_max is None:
            missing.append("salary_range")
        elif job.salary_min is not None and job.salary_min > max_req:
            rejections.append(
                f"Salary above maximum: job min {job.salary_min} > candidate max {int(max_req)}"
            )

    # 6. Hard domain & company_size constraints (unknowns -> insufficient_information)
    for item in [c for c in hard_items if c.field == ConstraintField.DOMAIN]:
        job_domain = intel.domain if intel else None
        if job_domain is None:
            missing.append("domain")
        elif _matches_item(item, job_domain):
            matched.append(f"domain={job_domain}")
        else:
            rejections.append(f"Domain mismatch: job domain is {job_domain}, required {item.value}")

    for item in [c for c in hard_items if c.field == ConstraintField.COMPANY_SIZE]:
        job_size = intel.company_size if intel else None
        if job_size is None:
            missing.append("company_size")
        elif _matches_item(item, job_size):
            matched.append(f"company_size={job_size}")
        else:
            rejections.append(f"Company size mismatch: job is {job_size}, required {item.value}")

    # 7. Job's mandatory minimum experience requirement
    if job.min_experience_months is not None and job.min_experience_months > 0:
        cand_months = understanding.facts.total_experience_months
        if cand_months is None:
            missing.append("candidate_total_experience_months")
        elif cand_months < job.min_experience_months:
            rejections.append(
                f"Experience shortfall: candidate has {cand_months} months, job requires {job.min_experience_months} months"
            )
        else:
            matched.append(f"experience>={job.min_experience_months}m")

    if rejections:
        status: EligibilityStatus = "ineligible"
    elif missing:
        status = "insufficient_information"
    else:
        status = "eligible"

    return EligibilityResult(
        job_id=job.id,
        status=status,
        matched_requirements=matched,
        rejection_reasons=rejections,
        missing_mandatory_fields=sorted(set(missing)),
    )
