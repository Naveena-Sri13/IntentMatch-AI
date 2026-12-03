"""Schemas for guided conversational turns and deterministic readiness checks."""

from typing import Optional

from pydantic import BaseModel, Field

from app.schemas.candidate import CandidateUnderstanding
from app.schemas.recommendation import RecommendationResponse


class ReadinessAssessment(BaseModel):
    """Deterministic assessment of whether a profile is ready for recommendations."""

    ready_for_recommendations: bool
    missing_core_fields: list[str] = Field(default_factory=list)
    missing_optional_fields: list[str] = Field(default_factory=list)
    next_question: Optional[str] = None


class ConversationTurnRequest(BaseModel):
    """Request payload for a conversational user turn."""

    utterance: str = Field(min_length=1)
    candidate_id: Optional[str] = None


class ConversationTurnResponse(BaseModel):
    """Response payload for a conversational turn with clarification or recommendations."""

    candidate_id: str
    assistant_message: str
    readiness: ReadinessAssessment
    understanding: CandidateUnderstanding
    recommendations: Optional[RecommendationResponse] = None
