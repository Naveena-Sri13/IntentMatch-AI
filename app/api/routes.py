"""FastAPI routes for health check and candidate profile operations."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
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
from app.schemas.conversation import ConversationTurnRequest, ConversationTurnResponse
from app.schemas.recommendation import RecommendationResponse
from app.services.conversation import handle_conversation_turn
from app.services.extraction import (
    ExtractionService,
    GeminiExtractionError,
    MissingGeminiKeyError,
)
from app.services.profile import ProfileService
from app.services.recommendation import recommend_jobs
from app.services.retrieval import (
    EmbeddingClient,
    EmbeddingUpstreamError,
    GeminiEmbeddingAdapter,
)
from app.services.validation import ExtractionValidationError

router = APIRouter()


def get_extraction_service() -> ExtractionService:
    """Provide the default extraction service (overridable in tests)."""
    return ExtractionService()


def get_embedding_client() -> Optional[EmbeddingClient]:
    """Provide GeminiEmbeddingAdapter if GEMINI_API_KEY is configured, else None."""
    settings = get_settings()
    if not settings.gemini_api_key:
        return None
    return GeminiEmbeddingAdapter()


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


@router.get(
    "/api/candidates/{candidate_id}/recommendations",
    response_model=RecommendationResponse,
)
def get_candidate_recommendations(
    candidate_id: str,
    limit: int = Query(default=10, ge=1, le=50),
    session: Session = Depends(get_session),
    embedding_client: Optional[EmbeddingClient] = Depends(get_embedding_client),
) -> RecommendationResponse:
    """Retrieve hybrid, eligibility-filtered, ranked, and grounded job recommendations."""
    service = ProfileService(session=session)
    candidate = service.get_candidate(candidate_id)
    if candidate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Candidate {candidate_id!r} not found",
        )

    understanding = CandidateUnderstanding.model_validate(candidate.understanding)
    try:
        return recommend_jobs(
            candidate_id=candidate.id,
            understanding=understanding,
            session=session,
            embedding_client=embedding_client,
            limit=limit,
            auto_populate_embeddings=embedding_client is not None,
        )
    except EmbeddingUpstreamError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.post("/api/chat", response_model=ConversationTurnResponse)
def conversation_turn(
    payload: ConversationTurnRequest,
    limit: int = Query(default=10, ge=1, le=50),
    session: Session = Depends(get_session),
    extractor: ExtractionService = Depends(get_extraction_service),
    embedding_client: Optional[EmbeddingClient] = Depends(get_embedding_client),
) -> ConversationTurnResponse:
    """Process a guided conversational turn with deterministic readiness and recommendations."""
    try:
        result = handle_conversation_turn(
            utterance=payload.utterance,
            session=session,
            extractor=extractor,
            candidate_id=payload.candidate_id,
            embedding_client=embedding_client,
            limit=limit,
        )
    except MissingGeminiKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except (GeminiExtractionError, EmbeddingUpstreamError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except ExtractionValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Candidate {payload.candidate_id!r} not found",
        )
    return result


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


@router.get(
    "/api/candidates/{candidate_id}/recommendations",
    response_model=RecommendationResponse,
)
def get_candidate_recommendations(
    candidate_id: str,
    limit: int = Query(default=10, ge=1, le=50),
    session: Session = Depends(get_session),
    embedding_client: Optional[EmbeddingClient] = Depends(get_embedding_client),
) -> RecommendationResponse:
    """Retrieve hybrid, eligibility-filtered, ranked, and grounded job recommendations."""
    service = ProfileService(session=session)
    candidate = service.get_candidate(candidate_id)
    if candidate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Candidate {candidate_id!r} not found",
        )

    understanding = CandidateUnderstanding.model_validate(candidate.understanding)
    try:
        return recommend_jobs(
            candidate_id=candidate.id,
            understanding=understanding,
            session=session,
            embedding_client=embedding_client,
            limit=limit,
            auto_populate_embeddings=embedding_client is not None,
        )
    except EmbeddingUpstreamError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.post("/api/chat", response_model=ConversationTurnResponse)
def conversation_turn(
    payload: ConversationTurnRequest,
    limit: int = Query(default=10, ge=1, le=50),
    session: Session = Depends(get_session),
    extractor: ExtractionService = Depends(get_extraction_service),
    embedding_client: Optional[EmbeddingClient] = Depends(get_embedding_client),
) -> ConversationTurnResponse:
    """Process a guided conversational turn with deterministic readiness and recommendations."""
    try:
        result = handle_conversation_turn(
            utterance=payload.utterance,
            session=session,
            extractor=extractor,
            candidate_id=payload.candidate_id,
            embedding_client=embedding_client,
            limit=limit,
        )
    except MissingGeminiKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except (GeminiExtractionError, EmbeddingUpstreamError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except ExtractionValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Candidate {payload.candidate_id!r} not found",
        )
    return result
