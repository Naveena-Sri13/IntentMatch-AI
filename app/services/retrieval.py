"""Keyword (BM25), semantic (Gemini/JobEmbedding), and hybrid (RRF) retrieval."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import re
from typing import Optional, Protocol

from google import genai
from google.genai import types
from sqlmodel import Session, select

from app.config import get_settings
from app.models.tables import Job, JobEmbedding, JobIntelligence
from app.schemas.candidate import CandidateUnderstanding

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#./_-]*")


class EmbeddingConfigError(RuntimeError):
    """Raised when live Gemini embeddings are requested without GEMINI_API_KEY."""


class EmbeddingUpstreamError(RuntimeError):
    """Raised when the Gemini embedding API call fails."""


class EmbeddingValidationError(ValueError):
    """Raised when an embedding vector has invalid dimensions or zero norm."""


def normalize_and_tokenize(text: str) -> list[str]:
    """Normalize text and split into lowercase search tokens."""
    if not text:
        return []
    raw_tokens = _TOKEN_RE.findall(text.lower().replace("_", " "))
    return [tok.strip(".,;:/-") for tok in raw_tokens if tok.strip(".,;:/-")]


def build_candidate_query_text(understanding: CandidateUnderstanding) -> str:
    """Build a search query string from structured CandidateUnderstanding."""
    parts: list[str] = []
    for role in understanding.facts.roles:
        parts.append(role.role.value.replace("_", " "))
    for skill in understanding.skills:
        parts.append(skill.name)
    for c in (
        understanding.constraints.hard
        + understanding.constraints.soft
        + understanding.constraints.alternative
    ):
        val = " ".join(str(v) for v in c.value) if isinstance(c.value, list) else str(c.value)
        parts.append(val.replace("_", " "))
    if understanding.latest_raw_utterance:
        parts.append(understanding.latest_raw_utterance)
    return " ".join(parts).strip()


def build_job_embedding_text(job: Job, intel: Optional[JobIntelligence] = None) -> str:
    """Build canonical document text for embedding a Job."""
    parts = [
        job.title,
        job.role_category.replace("_", " "),
        job.remote_policy,
        job.employment_type.replace("_", " "),
        job.location,
        f"Required skills: {', '.join(job.required_skills)}",
        f"Preferred skills: {', '.join(job.preferred_skills)}",
        job.description,
    ]
    if intel and intel.domain:
        parts.append(f"Domain: {intel.domain}")
    return " | ".join(p for p in parts if p)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise EmbeddingValidationError(
            f"Incompatible embedding dimensions: {len(vec_a)} vs {len(vec_b)}"
        )
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def validate_embedding_vector(vector: list[float], expected_dim: int) -> list[float]:
    """Validate embedding dimensionality and non-zero norm."""
    if len(vector) != expected_dim:
        raise EmbeddingValidationError(
            f"Expected embedding dimension {expected_dim}, got {len(vector)}"
        )
    if not any(v != 0.0 for v in vector):
        raise EmbeddingValidationError("Embedding vector cannot be all zeros")
    return vector


class EmbeddingClient(Protocol):
    """Protocol for embedding adapters (live Gemini or deterministic test client)."""

    model_name: str
    dimension: int

    def embed_text(self, text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float]:
        ...


class GeminiEmbeddingAdapter:
    """Live embedding adapter using the official google-genai SDK."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.gemini_api_key
        self.model_name = model_name or settings.gemini_embedding_model
        self.dimension = dimension or settings.embedding_dimension

    def embed_text(self, text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float]:
        if not self.api_key:
            raise EmbeddingConfigError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY to generate embeddings."
            )
        try:
            client = genai.Client(api_key=self.api_key)
            response = client.models.embed_content(
                model=self.model_name,
                contents=text,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimension,
                ),
            )
        except Exception as exc:
            raise EmbeddingUpstreamError(f"Gemini embedding request failed: {exc}") from exc
        if not response.embeddings or not response.embeddings[0].values:
            raise EmbeddingValidationError("Gemini embed_content returned empty embeddings")
        return validate_embedding_vector(list(response.embeddings[0].values), self.dimension)


@dataclass
class RetrievalHit:
    """Single retrieved job with component ranks, scores, and debug evidence."""

    job_id: str
    score: float
    keyword_rank: Optional[int] = None
    keyword_score: Optional[float] = None
    semantic_rank: Optional[int] = None
    semantic_score: Optional[float] = None
    matched_terms: list[str] = field(default_factory=list)


class BM25Retriever:
    """Lightweight BM25 keyword retriever with weighted job fields."""

    FIELD_WEIGHTS: dict[str, float] = {
        "title": 3.0,
        "required_skills": 2.5,
        "role_category": 2.0,
        "preferred_skills": 1.5,
        "metadata": 1.2,
        "description": 1.0,
    }

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def _weighted_doc_tokens(
        self, job: Job, intel: Optional[JobIntelligence] = None
    ) -> Counter[str]:
        counts: Counter[str] = Counter()
        fields = {
            "title": job.title,
            "required_skills": " ".join(job.required_skills),
            "role_category": f"{job.role_category} {intel.role_family if intel else ''}",
            "preferred_skills": " ".join(job.preferred_skills),
            "metadata": f"{job.location} {job.remote_policy} {job.employment_type} {intel.domain if intel and intel.domain else ''}",
            "description": job.description,
        }
        for field_name, text in fields.items():
            weight = self.FIELD_WEIGHTS[field_name]
            for token in normalize_and_tokenize(text):
                counts[token] += weight
        return counts

    def search(
        self,
        query_text: str,
        jobs: list[Job],
        intel_by_job: Optional[dict[str, JobIntelligence]] = None,
        limit: int = 10,
    ) -> list[RetrievalHit]:
        query_tokens = normalize_and_tokenize(query_text)
        if not query_tokens or not jobs:
            return []

        intel_map = intel_by_job or {}
        doc_tfs = [self._weighted_doc_tokens(job, intel_map.get(job.id)) for job in jobs]
        doc_lengths = [sum(tf.values()) for tf in doc_tfs]
        avg_dl = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 1.0
        n_docs = len(jobs)

        unique_query_tokens = set(query_tokens)
        df: dict[str, int] = {
            tok: sum(1 for tf in doc_tfs if tf.get(tok, 0.0) > 0.0)
            for tok in unique_query_tokens
        }

        hits: list[RetrievalHit] = []
        for job, tf, dl in zip(jobs, doc_tfs, doc_lengths):
            score = 0.0
            matched: list[str] = []
            for tok in unique_query_tokens:
                freq = tf.get(tok, 0.0)
                if freq <= 0.0:
                    continue
                matched.append(tok)
                idf = math.log((n_docs - df[tok] + 0.5) / (df[tok] + 0.5) + 1.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl if avg_dl > 0 else 1.0))
                score += idf * (freq * (self.k1 + 1.0) / denom)
            if score > 0.0:
                hits.append(
                    RetrievalHit(
                        job_id=job.id,
                        score=score,
                        keyword_score=score,
                        matched_terms=sorted(matched),
                    )
                )

        hits.sort(key=lambda h: (-h.score, h.job_id))
        limited = hits[:limit]
        for rank, hit in enumerate(limited, start=1):
            hit.keyword_rank = rank
        return limited


class SemanticRetriever:
    """Cosine-similarity semantic retriever backed by JobEmbedding."""

    def __init__(self, embedding_client: Optional[EmbeddingClient] = None) -> None:
        self.embedding_client = embedding_client

    def ensure_job_embeddings(
        self,
        session: Session,
        jobs: list[Job],
        intel_by_job: Optional[dict[str, JobIntelligence]] = None,
    ) -> int:
        """Populate missing or stale JobEmbedding rows using the configured client."""
        if self.embedding_client is None:
            return 0
        intel_map = intel_by_job or {}
        existing = {
            row.job_id: row
            for row in session.exec(select(JobEmbedding)).all()
        }
        updated = 0
        for job in jobs:
            row = existing.get(job.id)
            is_stale = (
                row is None
                or row.model_name != self.embedding_client.model_name
                or len(row.embedding) != self.embedding_client.dimension
            )
            if is_stale:
                doc_text = build_job_embedding_text(job, intel_map.get(job.id))
                vec = validate_embedding_vector(
                    self.embedding_client.embed_text(doc_text, task_type="RETRIEVAL_DOCUMENT"),
                    self.embedding_client.dimension,
                )
                if row is None:
                    session.add(
                        JobEmbedding(
                            job_id=job.id,
                            model_name=self.embedding_client.model_name,
                            embedding=vec,
                            created_at=datetime.now(timezone.utc),
                        )
                    )
                else:
                    row.model_name = self.embedding_client.model_name
                    row.embedding = vec
                    session.add(row)
                updated += 1
        if updated:
            session.commit()
        return updated

    def search(
        self,
        query_text: str,
        session: Session,
        jobs: list[Job],
        intel_by_job: Optional[dict[str, JobIntelligence]] = None,
        limit: int = 10,
        auto_populate: bool = False,
    ) -> list[RetrievalHit]:
        if self.embedding_client is None or not query_text.strip() or not jobs:
            return []

        if auto_populate:
            self.ensure_job_embeddings(session, jobs, intel_by_job)

        query_vec = validate_embedding_vector(
            self.embedding_client.embed_text(query_text, task_type="RETRIEVAL_QUERY"),
            self.embedding_client.dimension,
        )

        job_ids = {j.id for j in jobs}
        embeddings = {
            row.job_id: row
            for row in session.exec(select(JobEmbedding)).all()
            if row.job_id in job_ids
        }

        hits: list[RetrievalHit] = []
        for job in jobs:
            row = embeddings.get(job.id)
            if row is None:
                continue
            if row.model_name != self.embedding_client.model_name:
                continue
            if len(row.embedding) != self.embedding_client.dimension:
                continue
            sim = cosine_similarity(query_vec, row.embedding)
            hits.append(
                RetrievalHit(
                    job_id=job.id,
                    score=sim,
                    semantic_score=sim,
                )
            )

        hits.sort(key=lambda h: (-h.score, h.job_id))
        limited = hits[:limit]
        for rank, hit in enumerate(limited, start=1):
            hit.semantic_rank = rank
        return limited


class HybridRetriever:
    """Reciprocal Rank Fusion (RRF) combining BM25 keyword and semantic retrieval."""

    def __init__(
        self,
        keyword_retriever: Optional[BM25Retriever] = None,
        semantic_retriever: Optional[SemanticRetriever] = None,
        rrf_k: int = 60,
    ) -> None:
        self.keyword_retriever = keyword_retriever or BM25Retriever()
        self.semantic_retriever = semantic_retriever or SemanticRetriever()
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query_text: str,
        session: Session,
        jobs: list[Job],
        intel_by_job: Optional[dict[str, JobIntelligence]] = None,
        limit: int = 10,
        auto_populate_embeddings: bool = False,
    ) -> list[RetrievalHit]:
        keyword_hits = self.keyword_retriever.search(
            query_text=query_text,
            jobs=jobs,
            intel_by_job=intel_by_job,
            limit=max(limit, len(jobs)),
        )
        semantic_hits = self.semantic_retriever.search(
            query_text=query_text,
            session=session,
            jobs=jobs,
            intel_by_job=intel_by_job,
            limit=max(limit, len(jobs)),
            auto_populate=auto_populate_embeddings,
        )

        fused: dict[str, RetrievalHit] = {}
        for hit in keyword_hits:
            rrf = 1.0 / (self.rrf_k + (hit.keyword_rank or 1))
            fused[hit.job_id] = RetrievalHit(
                job_id=hit.job_id,
                score=rrf,
                keyword_rank=hit.keyword_rank,
                keyword_score=hit.keyword_score,
                matched_terms=hit.matched_terms,
            )

        for hit in semantic_hits:
            rrf = 1.0 / (self.rrf_k + (hit.semantic_rank or 1))
            if hit.job_id in fused:
                existing = fused[hit.job_id]
                existing.score += rrf
                existing.semantic_rank = hit.semantic_rank
                existing.semantic_score = hit.semantic_score
            else:
                fused[hit.job_id] = RetrievalHit(
                    job_id=hit.job_id,
                    score=rrf,
                    semantic_rank=hit.semantic_rank,
                    semantic_score=hit.semantic_score,
                )

        # Include remaining jobs with 0 retrieval score only if nothing matched,
        # otherwise return deduplicated fused hits sorted deterministically.
        results = sorted(fused.values(), key=lambda h: (-h.score, h.job_id))
        return results[:limit]
