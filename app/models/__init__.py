"""SQLModel database table definitions."""

from app.models.tables import Candidate, Job, JobEmbedding, Message, PreferenceEvent

__all__ = [
    "Candidate",
    "PreferenceEvent",
    "Message",
    "Job",
    "JobEmbedding",
]
