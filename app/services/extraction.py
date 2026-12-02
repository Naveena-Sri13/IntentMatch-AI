"""Gemini extraction adapter, mocked test client, and extraction service."""

import json
from typing import Any, Callable, Protocol

from google import genai
from google.genai import types

from app.config import get_settings
from app.schemas.candidate import CandidateUnderstanding
from app.services.validation import validate_extraction

EXTRACTION_SYSTEM_PROMPT = """You are a strict structured extraction engine for IntentMatch AI.
Extract candidate information from the user's utterance into five distinct categories:
1. facts: Factual background (roles, experience_intervals, total_experience_months, locations, other_facts).
   Never place job preferences/constraints inside facts.
2. skills: Technical or domain skills with exact evidence_quote from the utterance.
   Leave months/proficiency as null if not explicitly stated. NEVER invent 0.
3. constraints: Job preferences split into hard, soft, and alternative.
   - Controlled role values: backend_engineer, frontend_engineer, fullstack_engineer, ml_engineer, data_engineer, data_scientist, devops_engineer, product_manager, qa_engineer, mobile_engineer.
   - Controlled employment_type values: full_time, part_time, contract, internship, freelance.
   - Controlled remote_policy values: remote, hybrid, onsite.
   - Every item MUST include an exact substring evidence_quote from the utterance.
4. gaps: Missing, unknown, or ambiguous information (do not guess missing numbers).
5. latest_raw_utterance: The exact input utterance.
"""


class MissingGeminiKeyError(RuntimeError):
    """Raised when live Gemini extraction is requested without GEMINI_API_KEY."""


class GeminiExtractionError(RuntimeError):
    """Raised when the Gemini SDK or network call fails."""


class ExtractionClient(Protocol):
    """Protocol for live and mocked extraction clients."""

    def extract_raw(self, utterance: str) -> dict[str, Any] | str:
        """Return raw JSON string or dict representing CandidateUnderstanding."""
        ...


class GeminiExtractionAdapter:
    """Live extraction adapter backed by the official google-genai SDK."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.gemini_api_key
        self.model = model or settings.gemini_model

    def extract_raw(self, utterance: str) -> str:
        if not self.api_key:
            raise MissingGeminiKeyError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY to use live extraction."
            )

        try:
            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.model,
                contents=utterance,
                config=types.GenerateContentConfig(
                    system_instruction=EXTRACTION_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=CandidateUnderstanding,
                    temperature=0.0,
                ),
            )
        except Exception as exc:
            raise GeminiExtractionError(f"Gemini extraction request failed: {exc}") from exc

        if not response.text:
            raise GeminiExtractionError("Gemini returned an empty response")
        return response.text


class MockGeminiClient:
    """Deterministic mocked Gemini client for offline testing without an API key."""

    def __init__(
        self,
        responses: dict[str, dict[str, Any] | str] | None = None,
        handler: Callable[[str], dict[str, Any] | str] | None = None,
    ) -> None:
        self._responses = responses or {}
        self._handler = handler

    def extract_raw(self, utterance: str) -> dict[str, Any] | str:
        if utterance in self._responses:
            return self._responses[utterance]
        if self._handler is not None:
            return self._handler(utterance)
        return self._default_extract(utterance)

    @staticmethod
    def _default_extract(utterance: str) -> dict[str, Any]:
        """Minimal deterministic fallback for simple smoke tests."""
        lower = utterance.lower()
        roles_facts = []
        skills = []
        hard = []
        soft = []
        alternative = []
        gaps = []

        if "python" in lower:
            skills.append({"name": "Python", "evidence_quote": "Python"})
        if "fastapi" in lower:
            skills.append({"name": "FastAPI", "evidence_quote": "FastAPI"})
        if "backend" in lower:
            hard.append(
                {
                    "field": "role",
                    "operator": "eq",
                    "value": "backend_engineer",
                    "evidence_quote": "backend",
                }
            )
        if "remote" in lower:
            hard.append(
                {
                    "field": "remote_policy",
                    "operator": "eq",
                    "value": "remote",
                    "evidence_quote": "remote",
                }
            )
        else:
            gaps.append(
                {
                    "field": "remote_policy",
                    "reason": "Remote policy preference was not specified",
                    "is_ambiguous": False,
                }
            )

        if "salary" not in lower and "$" not in lower:
            gaps.append(
                {
                    "field": "salary_min",
                    "reason": "Salary expectation was not specified",
                    "is_ambiguous": False,
                }
            )

        return {
            "facts": {
                "roles": roles_facts,
                "experience_intervals": [],
                "total_experience_months": None,
                "locations": [],
                "other_facts": [],
            },
            "skills": skills,
            "constraints": {
                "hard": hard,
                "soft": soft,
                "alternative": alternative,
            },
            "gaps": gaps,
            "latest_raw_utterance": utterance,
        }


class ExtractionService:
    """Coordinates raw extraction and strict validation."""

    def __init__(self, client: ExtractionClient | None = None) -> None:
        self.client: ExtractionClient = client or GeminiExtractionAdapter()

    def extract_and_validate(self, utterance: str) -> CandidateUnderstanding:
        raw_output = self.client.extract_raw(utterance)
        return validate_extraction(raw_output, utterance)
