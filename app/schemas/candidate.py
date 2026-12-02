"""Pydantic schemas for candidate understanding, constraints, and API contracts."""

from datetime import datetime, timezone
from enum import Enum
import re
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class RoleCategory(str, Enum):
    """Controlled role taxonomy."""

    BACKEND_ENGINEER = "backend_engineer"
    FRONTEND_ENGINEER = "frontend_engineer"
    FULLSTACK_ENGINEER = "fullstack_engineer"
    ML_ENGINEER = "ml_engineer"
    DATA_ENGINEER = "data_engineer"
    DATA_SCIENTIST = "data_scientist"
    DEVOPS_ENGINEER = "devops_engineer"
    PRODUCT_MANAGER = "product_manager"
    QA_ENGINEER = "qa_engineer"
    MOBILE_ENGINEER = "mobile_engineer"


class EmploymentType(str, Enum):
    """Controlled employment type taxonomy."""

    FULL_TIME = "full_time"
    PART_TIME = "part_time"
    CONTRACT = "contract"
    INTERNSHIP = "internship"
    FREELANCE = "freelance"


class RemotePolicy(str, Enum):
    """Controlled remote policy taxonomy."""

    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"


class ConstraintField(str, Enum):
    """Controlled constraint fields for job preferences."""

    ROLE = "role"
    REMOTE_POLICY = "remote_policy"
    EMPLOYMENT_TYPE = "employment_type"
    LOCATION = "location"
    SALARY_MIN = "salary_min"
    SALARY_MAX = "salary_max"
    DOMAIN = "domain"
    COMPANY_SIZE = "company_size"
    NOTICE_PERIOD = "notice_period"
    OTHER = "other"


class ConstraintOperator(str, Enum):
    """Comparison operator for constraints."""

    EQ = "eq"
    NEQ = "neq"
    IN = "in"
    GTE = "gte"
    LTE = "lte"


_YM_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _ym_to_index(ym: str) -> int:
    year_str, month_str = ym.split("-")
    return int(year_str) * 12 + int(month_str)


def compute_merged_experience_months(
    intervals: list["ExperienceInterval"],
    reference_ym: Optional[str] = None,
) -> Optional[int]:
    """Compute total non-overlapping experience months from intervals.

    Uses inclusive month-granularity semantics: both start_ym and end_ym are
    counted (e.g. 2022-01..2022-12 = 12 months; 2023-05..2023-05 = 1 month).
    For intervals with is_current=True and start_ym set, reference_ym (or current
    UTC YYYY-MM) is used as the inclusive upper bound.
    Returns None when no interval has computable bounds or explicit duration.
    """
    if reference_ym is not None and not _YM_PATTERN.match(reference_ym):
        raise ValueError(f"Expected YYYY-MM format for reference_ym, got {reference_ym!r}")

    current_ym = reference_ym or datetime.now(timezone.utc).strftime("%Y-%m")
    current_idx = _ym_to_index(current_ym)

    bounded_spans: list[tuple[int, int]] = []
    unbounded_months = 0
    has_any_duration = False

    for item in intervals:
        if item.start_ym and item.end_ym:
            start_idx = _ym_to_index(item.start_ym)
            end_idx = _ym_to_index(item.end_ym)
            bounded_spans.append((start_idx, end_idx + 1))
            has_any_duration = True
        elif item.start_ym and item.is_current:
            start_idx = _ym_to_index(item.start_ym)
            end_idx = max(start_idx, current_idx)
            bounded_spans.append((start_idx, end_idx + 1))
            has_any_duration = True
        elif item.duration_months is not None:
            unbounded_months += item.duration_months
            has_any_duration = True

    if not has_any_duration:
        return None

    total = unbounded_months
    if bounded_spans:
        bounded_spans.sort(key=lambda pair: (pair[0], pair[1]))
        merged: list[tuple[int, int]] = [bounded_spans[0]]
        for start, end in bounded_spans[1:]:
            prev_start, prev_end = merged[-1]
            if start <= prev_end:
                merged[-1] = (prev_start, max(prev_end, end))
            else:
                merged.append((start, end))
        total += sum(end - start for start, end in merged)

    return total


class RoleFact(BaseModel):
    """Extracted factual role held by the candidate."""

    role: RoleCategory
    evidence_quote: str = Field(min_length=1)


class LocationFact(BaseModel):
    """Extracted factual location of the candidate."""

    location: str = Field(min_length=1)
    evidence_quote: str = Field(min_length=1)


class TextFact(BaseModel):
    """Extracted general factual statement about the candidate."""

    key: str = Field(min_length=1)
    value: str = Field(min_length=1)
    evidence_quote: str = Field(min_length=1)


class ExperienceInterval(BaseModel):
    """Candidate work experience interval with boundary validation."""

    role: RoleCategory
    start_ym: Optional[str] = None
    end_ym: Optional[str] = None
    is_current: bool = False
    duration_months: Optional[int] = Field(default=None, ge=0)
    evidence_quote: str = Field(min_length=1)

    @field_validator("start_ym", "end_ym")
    @classmethod
    def validate_ym(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _YM_PATTERN.match(value):
            raise ValueError(f"Expected YYYY-MM format, got {value!r}")
        return value

    @model_validator(mode="after")
    def validate_bounds(self) -> "ExperienceInterval":
        if self.start_ym and self.end_ym:
            if _ym_to_index(self.end_ym) < _ym_to_index(self.start_ym):
                raise ValueError("end_ym cannot be earlier than start_ym")
        if self.is_current and self.end_ym is not None:
            raise ValueError("Current experience interval must have end_ym=None")
        return self


class CandidateFacts(BaseModel):
    """Factual background of the candidate (distinct from job constraints)."""

    roles: list[RoleFact] = Field(default_factory=list)
    experience_intervals: list[ExperienceInterval] = Field(default_factory=list)
    total_experience_months: Optional[int] = Field(default=None, ge=0)
    locations: list[LocationFact] = Field(default_factory=list)
    other_facts: list[TextFact] = Field(default_factory=list)


class SkillItem(BaseModel):
    """Extracted candidate skill without invented numeric durations."""

    name: str = Field(min_length=1)
    proficiency: Optional[str] = None
    months: Optional[int] = Field(default=None, ge=0)
    evidence_quote: str = Field(min_length=1)


class ConstraintItem(BaseModel):
    """Typed job preference constraint with evidence quote."""

    field: ConstraintField
    operator: ConstraintOperator = ConstraintOperator.EQ
    value: Any
    evidence_quote: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_controlled_values(self) -> "ConstraintItem":
        if self.value is None or self.value == "":
            raise ValueError("Constraint value cannot be empty or None")

        values = self.value if isinstance(self.value, list) else [self.value]
        if self.field == ConstraintField.ROLE:
            self.value = (
                [RoleCategory(v).value for v in values]
                if isinstance(self.value, list)
                else RoleCategory(self.value).value
            )
        elif self.field == ConstraintField.REMOTE_POLICY:
            self.value = (
                [RemotePolicy(v).value for v in values]
                if isinstance(self.value, list)
                else RemotePolicy(self.value).value
            )
        elif self.field == ConstraintField.EMPLOYMENT_TYPE:
            self.value = (
                [EmploymentType(v).value for v in values]
                if isinstance(self.value, list)
                else EmploymentType(self.value).value
            )
        elif self.field in (ConstraintField.SALARY_MIN, ConstraintField.SALARY_MAX):
            if not isinstance(self.value, (int, float)) or isinstance(self.value, bool) or self.value <= 0:
                raise ValueError(f"{self.field.value} must be a positive number")
        return self


class CandidateConstraints(BaseModel):
    """Job preferences split into hard, soft, and alternative constraints."""

    hard: list[ConstraintItem] = Field(default_factory=list)
    soft: list[ConstraintItem] = Field(default_factory=list)
    alternative: list[ConstraintItem] = Field(default_factory=list)


class GapItem(BaseModel):
    """Missing, unknown, or ambiguous information identified during extraction."""

    field: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    is_ambiguous: bool = False


class CandidateUnderstanding(BaseModel):
    """Structured candidate profile understanding with five separate categories."""

    facts: CandidateFacts = Field(default_factory=CandidateFacts)
    skills: list[SkillItem] = Field(default_factory=list)
    constraints: CandidateConstraints = Field(default_factory=CandidateConstraints)
    gaps: list[GapItem] = Field(default_factory=list)
    latest_raw_utterance: str = ""


class CandidateCreateRequest(BaseModel):
    """Request payload to create a candidate from an initial utterance."""

    utterance: str = Field(min_length=1)


class PreferenceUpdateRequest(BaseModel):
    """Request payload to append a preference utterance and merge understanding."""

    utterance: str = Field(min_length=1)


class PreferenceEventResponse(BaseModel):
    """Serialized append-only preference event."""

    id: int
    candidate_id: str
    event_type: str
    raw_utterance: str
    extracted_delta: dict[str, Any]
    merged_understanding: dict[str, Any]
    created_at: datetime


class CandidateResponse(BaseModel):
    """Response returned after creating or updating a candidate."""

    id: str
    understanding: CandidateUnderstanding
    created_at: datetime
    updated_at: datetime


class CandidateDetailResponse(BaseModel):
    """Response returned when retrieving a candidate and recent preference events."""

    id: str
    understanding: CandidateUnderstanding
    recent_events: list[PreferenceEventResponse]
    created_at: datetime
    updated_at: datetime


class HealthResponse(BaseModel):
    """Service health check response."""

    status: str
    job_count: int
    dataset_label: str
