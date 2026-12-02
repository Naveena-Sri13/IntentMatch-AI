"""FastAPI routes for health check and candidate profile operations."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlmodel import Session, select

from app.config import get_settings
from app.db import get_session
from app.models.tables import Job
from app.schemas.candidate import (
    CandidateCreateRequest,
    CandidateDetailResponse,
    CandidateResponse,
    CandidateUnderstanding,
    HealthResponse,
    PreferenceEventResponse,
    PreferenceUpdateRequest,
)
from app.services.extraction import (
    ExtractionService,
    GeminiExtractionError,
    MissingGeminiKeyError,
)
from app.services.profile import ProfileService
from app.services.validation import ExtractionValidationError

router = APIRouter()


def get_extraction_service() -> ExtractionService:
    """Provide the default extraction service (overridable in tests)."""
    return ExtractionService()


@router.get("/health", response_model=HealthResponse)
def health_check(session: Session = Depends(get_session)) -> HealthResponse:
    """Return service status, seeded job count, and dataset label."""
    settings = get_settings()
    job_count = session.exec(select(func.count()).select_from(Job)).one()
    return HealthResponse(
        status="ok",
        job_count=int(job_count),
        dataset_label=settings.dataset_label,
    )


@router.post(
    "/api/candidates",
    response_model=CandidateResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_candidate(
    payload: CandidateCreateRequest,
    session: Session = Depends(get_session),
    extractor: ExtractionService = Depends(get_extraction_service),
) -> CandidateResponse:
    """Extract, validate, persist, and return a new candidate's understanding."""
    service = ProfileService(session=session, extractor=extractor)
    try:
        candidate = service.create_candidate(payload.utterance)
    except MissingGeminiKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except GeminiExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except ExtractionValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return CandidateResponse(
        id=candidate.id,
        understanding=CandidateUnderstanding.model_validate(candidate.understanding),
        created_at=candidate.created_at,
        updated_at=candidate.updated_at,
    )


@router.get("/api/candidates/{candidate_id}", response_model=CandidateDetailResponse)
def get_candidate(
    candidate_id: str,
    session: Session = Depends(get_session),
) -> CandidateDetailResponse:
    """Retrieve stored candidate understanding and recent preference events."""
    service = ProfileService(session=session)
    candidate = service.get_candidate(candidate_id)
    if candidate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Candidate {candidate_id!r} not found",
        )

    events = service.get_recent_events(candidate_id)
    return CandidateDetailResponse(
        id=candidate.id,
        understanding=CandidateUnderstanding.model_validate(candidate.understanding),
        recent_events=[
            PreferenceEventResponse(
                id=ev.id,
                candidate_id=ev.candidate_id,
                event_type=ev.event_type,
                raw_utterance=ev.raw_utterance,
                extracted_delta=ev.extracted_delta,
                merged_understanding=ev.merged_understanding,
                created_at=ev.created_at,
            )
            for ev in events
        ],
        created_at=candidate.created_at,
        updated_at=candidate.updated_at,
    )


@router.post(
    "/api/candidates/{candidate_id}/preferences",
    response_model=CandidateResponse,
)
def update_candidate_preferences(
    candidate_id: str,
    payload: PreferenceUpdateRequest,
    session: Session = Depends(get_session),
    extractor: ExtractionService = Depends(get_extraction_service),
) -> CandidateResponse:
    """Append a preference utterance event and incrementally merge understanding."""
    service = ProfileService(session=session, extractor=extractor)
    try:
        candidate = service.update_preferences(candidate_id, payload.utterance)
    except MissingGeminiKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except GeminiExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except ExtractionValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    if candidate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Candidate {candidate_id!r} not found",
        )

    return CandidateResponse(
        id=candidate.id,
        understanding=CandidateUnderstanding.model_validate(candidate.understanding),
        created_at=candidate.created_at,
        updated_at=candidate.updated_at,
    )
