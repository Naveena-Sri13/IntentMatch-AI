"""Validation rules for extracted candidate understanding."""

import json
import re
from typing import Any

from pydantic import ValidationError

from app.schemas.candidate import (
    CandidateUnderstanding,
    ConstraintItem,
    compute_merged_experience_months,
)

_WS_RE = re.compile(r"\s+")
_EXPLICIT_ZERO_RE = re.compile(
    r"\b(0\s*(months?|mos?|years?|yrs?)|zero\s*(months?|years?)|no\s+(prior\s+)?experience|no\s+formal\s+work\s+experience)\b",
    re.IGNORECASE,
)
_PREFERENCE_INTENT_RE = re.compile(
    r"\b(want|looking\s+for|seek|seeking|prefer|must|require|required|only|open\s+to|minimum|at\s+least|no\s+onsite|remote|hybrid|onsite|salary|pay|compensation|contract|full[- ]?time|part[- ]?time)\b",
    re.IGNORECASE,
)
_BACKGROUND_FACT_RE = re.compile(
    r"\b(i\s+have|i've\s+got|worked\s+as|used\s+to\s+work|previously|years?\s+of|months?\s+of|graduated|bachelor|master|phd|currently\s+(a|an|in)|based\s+in|located\s+in|i\s+live\s+in|i\s+am\s+from)\b",
    re.IGNORECASE,
)


class ExtractionValidationError(ValueError):
    """Raised when extracted candidate data fails schema, evidence, or semantic checks."""


def _normalize(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _assert_evidence_in_utterance(quote: str, normalized_utterance: str, context: str) -> None:
    norm_quote = _normalize(quote)
    if not norm_quote:
        raise ExtractionValidationError(f"Missing evidence_quote for {context}")
    if len(norm_quote) < 2 or not any(ch.isalnum() for ch in norm_quote):
        raise ExtractionValidationError(
            f"Evidence quote {quote!r} for {context} is too trivial to ground an extraction"
        )
    if norm_quote not in normalized_utterance:
        raise ExtractionValidationError(
            f"Evidence quote {quote!r} for {context} was not found in raw utterance"
        )


def _validate_constraint_not_fact(item: ConstraintItem, bucket: str) -> None:
    quote = item.evidence_quote
    if _BACKGROUND_FACT_RE.search(quote) and not _PREFERENCE_INTENT_RE.search(quote):
        raise ExtractionValidationError(
            f"Background fact {quote!r} was placed in constraints.{bucket}"
        )
    if isinstance(item.value, str) and _BACKGROUND_FACT_RE.search(item.value):
        if not _PREFERENCE_INTENT_RE.search(quote):
            raise ExtractionValidationError(
                f"Background fact value {item.value!r} was placed in constraints.{bucket}"
            )


def _validate_no_invented_zeros(understanding: CandidateUnderstanding, utterance: str) -> None:
    has_explicit_zero = bool(_EXPLICIT_ZERO_RE.search(utterance))

    if understanding.facts.total_experience_months == 0 and not has_explicit_zero:
        raise ExtractionValidationError(
            "Invented zero-month total_experience_months without explicit evidence"
        )

    for idx, interval in enumerate(understanding.facts.experience_intervals):
        if interval.duration_months == 0 and not _EXPLICIT_ZERO_RE.search(interval.evidence_quote):
            raise ExtractionValidationError(
                f"Invented zero-month duration in facts.experience_intervals[{idx}]"
            )

    for idx, skill in enumerate(understanding.skills):
        if skill.months == 0 and not _EXPLICIT_ZERO_RE.search(skill.evidence_quote):
            raise ExtractionValidationError(
                f"Invented zero-month duration in skills[{idx}] ({skill.name})"
            )


def validate_extraction(raw_payload: dict[str, Any] | str, raw_utterance: str) -> CandidateUnderstanding:
    """Validate raw model output against Pydantic schemas, evidence quotes, and domain rules."""
    if not raw_utterance or not raw_utterance.strip():
        raise ExtractionValidationError("Utterance must not be empty")

    payload: Any = raw_payload
    if isinstance(raw_payload, str):
        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            raise ExtractionValidationError(f"Malformed JSON from extractor: {exc}") from exc

    if not isinstance(payload, dict):
        raise ExtractionValidationError("Extractor output must be a JSON object")

    payload = {**payload, "latest_raw_utterance": raw_utterance}

    try:
        understanding = CandidateUnderstanding.model_validate(payload)
    except ValidationError as exc:
        raise ExtractionValidationError(f"Schema validation failed: {exc}") from exc

    norm_utterance = _normalize(raw_utterance)

    for idx, role_fact in enumerate(understanding.facts.roles):
        _assert_evidence_in_utterance(role_fact.evidence_quote, norm_utterance, f"facts.roles[{idx}]")

    for idx, interval in enumerate(understanding.facts.experience_intervals):
        _assert_evidence_in_utterance(
            interval.evidence_quote, norm_utterance, f"facts.experience_intervals[{idx}]"
        )

    for idx, loc in enumerate(understanding.facts.locations):
        _assert_evidence_in_utterance(loc.evidence_quote, norm_utterance, f"facts.locations[{idx}]")

    for idx, other in enumerate(understanding.facts.other_facts):
        _assert_evidence_in_utterance(other.evidence_quote, norm_utterance, f"facts.other_facts[{idx}]")

    for idx, skill in enumerate(understanding.skills):
        _assert_evidence_in_utterance(skill.evidence_quote, norm_utterance, f"skills[{idx}]")

    for bucket_name, items in (
        ("hard", understanding.constraints.hard),
        ("soft", understanding.constraints.soft),
        ("alternative", understanding.constraints.alternative),
    ):
        for idx, item in enumerate(items):
            _assert_evidence_in_utterance(
                item.evidence_quote, norm_utterance, f"constraints.{bucket_name}[{idx}]"
            )
            _validate_constraint_not_fact(item, bucket_name)

    _validate_no_invented_zeros(understanding, raw_utterance)

    computed_months = compute_merged_experience_months(understanding.facts.experience_intervals)
    if computed_months is not None:
        understanding.facts.total_experience_months = computed_months

    return understanding
