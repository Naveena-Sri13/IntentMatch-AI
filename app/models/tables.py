"""SQLModel tables for candidates, preference events, messages, jobs, and job embeddings."""

from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from sqlalchemy import Column, JSON, Text
from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Candidate(SQLModel, table=True):
    """Persisted candidate profile and validated understanding state."""

    __tablename__ = "candidates"

    id: str = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    understanding: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSON, nullable=False),
    )
    latest_raw_utterance: str = Field(sa_column=Column(Text, nullable=False))
    created_at: datetime = Field(default_factory=utc_now, nullable=False)
    updated_at: datetime = Field(default_factory=utc_now, nullable=False)


class PreferenceEvent(SQLModel, table=True):
    """Append-only history of candidate preference utterances and merged states."""

    __tablename__ = "preference_events"

    id: Optional[int] = Field(default=None, primary_key=True)
    candidate_id: str = Field(foreign_key="candidates.id", index=True, nullable=False)
    event_type: str = Field(nullable=False)
    raw_utterance: str = Field(sa_column=Column(Text, nullable=False))
    extracted_delta: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSON, nullable=False),
    )
    merged_understanding: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSON, nullable=False),
    )
    created_at: datetime = Field(default_factory=utc_now, nullable=False)


class Message(SQLModel, table=True):
    """Conversation message log linked to a candidate."""

    __tablename__ = "messages"

    id: Optional[int] = Field(default=None, primary_key=True)
    candidate_id: str = Field(foreign_key="candidates.id", index=True, nullable=False)
    role: str = Field(nullable=False)
    content: str = Field(sa_column=Column(Text, nullable=False))
    metadata_json: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSON, nullable=False),
    )
    created_at: datetime = Field(default_factory=utc_now, nullable=False)


class Job(SQLModel, table=True):
    """Curated job listing record."""

    __tablename__ = "jobs"

    id: str = Field(primary_key=True)
    title: str = Field(nullable=False)
    role_category: str = Field(index=True, nullable=False)
    company: str = Field(nullable=False)
    location: str = Field(nullable=False)
    remote_policy: str = Field(index=True, nullable=False)
    employment_type: str = Field(index=True, nullable=False)
    min_experience_months: Optional[int] = Field(default=None, nullable=True)
    max_experience_months: Optional[int] = Field(default=None, nullable=True)
    salary_min: Optional[int] = Field(default=None, nullable=True)
    salary_max: Optional[int] = Field(default=None, nullable=True)
    currency: str = Field(default="USD", nullable=False)
    required_skills: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    preferred_skills: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    description: str = Field(sa_column=Column(Text, nullable=False))
    dataset_label: str = Field(default="curated_demo", index=True, nullable=False)
    created_at: datetime = Field(default_factory=utc_now, nullable=False)


class JobEmbedding(SQLModel, table=True):
    """Job embedding storage table (schema foundation for future retrieval)."""

    __tablename__ = "job_embeddings"

    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: str = Field(foreign_key="jobs.id", unique=True, index=True, nullable=False)
    model_name: str = Field(nullable=False)
    embedding: list[float] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    created_at: datetime = Field(default_factory=utc_now, nullable=False)


class JobIntelligence(SQLModel, table=True):
    """Structured job intelligence linked one-to-one with a Job record."""

    __tablename__ = "job_intelligence"

    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: str = Field(foreign_key="jobs.id", unique=True, index=True, nullable=False)
    role_family: str = Field(index=True, nullable=False)
    seniority: str = Field(index=True, nullable=False)
    domain: Optional[str] = Field(default=None, nullable=True)
    industry: Optional[str] = Field(default=None, nullable=True)
    company_size: Optional[str] = Field(default=None, nullable=True)
    qualifications: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    mandatory_requirements: list[dict[str, Any]] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    preferred_requirements: list[dict[str, Any]] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    is_internship: bool = Field(default=False, nullable=False)
    is_entry_level: bool = Field(default=False, nullable=False)
    unknown_fields: list[str] = Field(
        default_factory=list,
        sa_column=Column(JSON, nullable=False),
    )
    provenance: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSON, nullable=False),
    )
    source_metadata: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSON, nullable=False),
    )
    created_at: datetime = Field(default_factory=utc_now, nullable=False)
    updated_at: datetime = Field(default_factory=utc_now, nullable=False)
