"""Pydantic response schemas for job recommendations and explanations."""

from typing import Optional

from pydantic import BaseModel, Field

from app.services.eligibility import EligibilityStatus


class RetrievalDebugSchema(BaseModel):
    """Component ranks and scores from hybrid retrieval."""

    rrf_score: float
    keyword_rank: Optional[int] = None
    keyword_score: Optional[float] = None
    semantic_rank: Optional[int] = None
    semantic_score: Optional[float] = None
    matched_terms: list[str] = Field(default_factory=list)


class ExplanationSchema(BaseModel):
    """Grounded explanation for a job recommendation or rejection."""

    summary: str
    matched_requirements: list[str] = Field(default_factory=list)
    relevant_skills: list[str] = Field(default_factory=list)
    preference_alignment: list[str] = Field(default_factory=list)
    missing_mandatory_info: list[str] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)


class RecommendedJobItem(BaseModel):
    """Single job evaluation and recommendation entry."""

    job_id: str
    title: str
    company: str
    role_category: str
    location: str
    remote_policy: str
    employment_type: str
    min_experience_months: Optional[int] = None
    max_experience_months: Optional[int] = None
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    dataset_label: str = "curated_demo"
    eligibility_status: EligibilityStatus
    final_score: Optional[float] = None
    signals: dict[str, float] = Field(default_factory=dict)
    retrieval: Optional[RetrievalDebugSchema] = None
    explanation: ExplanationSchema


class RecommendationResponse(BaseModel):
    """Full recommendation response separating eligible, unknown, and ineligible jobs."""

    candidate_id: str
    query_text: str
    eligible_recommendations: list[RecommendedJobItem] = Field(default_factory=list)
    insufficient_information_jobs: list[RecommendedJobItem] = Field(default_factory=list)
    ineligible_jobs: list[RecommendedJobItem] = Field(default_factory=list)
    total_jobs_evaluated: int
