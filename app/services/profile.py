"""Candidate profile service: extraction orchestration, incremental merging, and event history."""

from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Session, select

from app.models.tables import Candidate, PreferenceEvent
from app.schemas.candidate import (
    CandidateConstraints,
    CandidateFacts,
    CandidateUnderstanding,
    ConstraintField,
    ConstraintItem,
    ConstraintOperator,
    GapItem,
    SkillItem,
    compute_merged_experience_months,
)
from app.services.extraction import ExtractionService

_SINGLE_VALUED_FIELDS = {
    ConstraintField.REMOTE_POLICY,
    ConstraintField.EMPLOYMENT_TYPE,
    ConstraintField.SALARY_MIN,
    ConstraintField.SALARY_MAX,
    ConstraintField.NOTICE_PERIOD,
}


def _dedupe_constraints(items: list[ConstraintItem]) -> list[ConstraintItem]:
    seen: set[tuple[str, str, str]] = set()
    result: list[ConstraintItem] = []
    for item in items:
        key = (item.field.value, item.operator.value, repr(item.value))
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def merge_understandings(
    existing: CandidateUnderstanding,
    delta: CandidateUnderstanding,
) -> CandidateUnderstanding:
    """Incrementally merge a new validated delta into an existing CandidateUnderstanding."""
    # 1. Merge facts
    role_map = {r.role: r for r in existing.facts.roles}
    for r in delta.facts.roles:
        role_map[r.role] = r

    interval_map = {
        (i.role, i.start_ym, i.end_ym, i.is_current, i.duration_months): i
        for i in existing.facts.experience_intervals
    }
    for i in delta.facts.experience_intervals:
        interval_map[(i.role, i.start_ym, i.end_ym, i.is_current, i.duration_months)] = i
    merged_intervals = list(interval_map.values())

    computed_months = compute_merged_experience_months(merged_intervals)
    if computed_months is not None:
        total_months = computed_months
    elif delta.facts.total_experience_months is not None:
        total_months = delta.facts.total_experience_months
    else:
        total_months = existing.facts.total_experience_months

    loc_map = {loc.location.lower(): loc for loc in existing.facts.locations}
    for loc in delta.facts.locations:
        loc_map[loc.location.lower()] = loc

    other_map = {(f.key.lower(), f.value.lower()): f for f in existing.facts.other_facts}
    for f in delta.facts.other_facts:
        other_map[(f.key.lower(), f.value.lower())] = f

    merged_facts = CandidateFacts(
        roles=list(role_map.values()),
        experience_intervals=merged_intervals,
        total_experience_months=total_months,
        locations=list(loc_map.values()),
        other_facts=list(other_map.values()),
    )

    # 2. Merge skills without losing existing known durations
    skill_map: dict[str, SkillItem] = {s.name.lower(): s for s in existing.skills}
    for new_skill in delta.skills:
        key = new_skill.name.lower()
        if key in skill_map:
            prev = skill_map[key]
            skill_map[key] = SkillItem(
                name=new_skill.name,
                proficiency=new_skill.proficiency or prev.proficiency,
                months=new_skill.months if new_skill.months is not None else prev.months,
                evidence_quote=new_skill.evidence_quote,
            )
        else:
            skill_map[key] = new_skill
    merged_skills = list(skill_map.values())

    # 3. Merge constraints with consistent contradiction resolution
    hard = list(existing.constraints.hard)
    soft = list(existing.constraints.soft)
    alternative = list(existing.constraints.alternative)

    new_hard_single = {
        c.field for c in delta.constraints.hard if c.field in _SINGLE_VALUED_FIELDS
    }
    new_soft_single = {
        c.field for c in delta.constraints.soft if c.field in _SINGLE_VALUED_FIELDS
    }

    if new_hard_single:
        hard = [c for c in hard if c.field not in new_hard_single]
        soft = [c for c in soft if c.field not in new_hard_single]
        alternative = [c for c in alternative if c.field not in new_hard_single]

    if new_soft_single:
        hard = [c for c in hard if c.field not in new_soft_single]
        soft = [c for c in soft if c.field not in new_soft_single]
        soft_single_pairs = {
            (c.field, repr(c.value))
            for c in delta.constraints.soft
            if c.field in _SINGLE_VALUED_FIELDS
        }
        alternative = [
            c for c in alternative if (c.field, repr(c.value)) not in soft_single_pairs
        ]

    # Resolve cross-bucket promotions/demotions for exact (field, value) pairs
    hard_pairs = {(c.field, repr(c.value)) for c in delta.constraints.hard}
    soft_pairs = {(c.field, repr(c.value)) for c in delta.constraints.soft}
    alt_pairs = {(c.field, repr(c.value)) for c in delta.constraints.alternative}

    soft = [c for c in soft if (c.field, repr(c.value)) not in hard_pairs]
    alternative = [c for c in alternative if (c.field, repr(c.value)) not in hard_pairs]

    hard = [c for c in hard if (c.field, repr(c.value)) not in soft_pairs]
    alternative = [c for c in alternative if (c.field, repr(c.value)) not in soft_pairs]

    hard = [c for c in hard if (c.field, repr(c.value)) not in alt_pairs]
    soft = [c for c in soft if (c.field, repr(c.value)) not in alt_pairs]

    # Explicit negations (operator == neq) clear matching positive constraints
    negated_pairs = {
        (c.field, repr(c.value))
        for c in (delta.constraints.hard + delta.constraints.soft + delta.constraints.alternative)
        if c.operator == ConstraintOperator.NEQ
    }
    if negated_pairs:
        hard = [
            c
            for c in hard
            if not (c.operator == ConstraintOperator.EQ and (c.field, repr(c.value)) in negated_pairs)
        ]
        soft = [
            c
            for c in soft
            if not (c.operator == ConstraintOperator.EQ and (c.field, repr(c.value)) in negated_pairs)
        ]
        alternative = [
            c
            for c in alternative
            if not (c.operator == ConstraintOperator.EQ and (c.field, repr(c.value)) in negated_pairs)
        ]

    hard = _dedupe_constraints(hard + delta.constraints.hard)
    soft = _dedupe_constraints(soft + delta.constraints.soft)
    alternative = _dedupe_constraints(alternative + delta.constraints.alternative)

    merged_constraints = CandidateConstraints(
        hard=hard,
        soft=soft,
        alternative=alternative,
    )

    # 4. Reconcile gaps
    satisfied_fields = {
        c.field.value for c in (merged_constraints.hard + merged_constraints.soft)
    }
    if merged_facts.total_experience_months is not None:
        satisfied_fields.add("total_experience_months")
    if merged_facts.locations:
        satisfied_fields.add("location")

    gap_map: dict[str, GapItem] = {
        g.field: g for g in existing.gaps if g.field not in satisfied_fields
    }
    for g in delta.gaps:
        if g.field not in satisfied_fields:
            gap_map[g.field] = g

    return CandidateUnderstanding(
        facts=merged_facts,
        skills=merged_skills,
        constraints=merged_constraints,
        gaps=list(gap_map.values()),
        latest_raw_utterance=delta.latest_raw_utterance,
    )


class ProfileService:
    """Service managing candidate profiles and append-only preference event history."""

    def __init__(
        self,
        session: Session,
        extractor: Optional[ExtractionService] = None,
    ) -> None:
        self.session = session
        self.extractor = extractor

    def create_candidate(self, utterance: str) -> Candidate:
        if self.extractor is None:
            raise RuntimeError("ExtractionService is required to create a candidate")
        understanding = self.extractor.extract_and_validate(utterance)
        now = datetime.now(timezone.utc)
        serialized = understanding.model_dump(mode="json")

        candidate = Candidate(
            understanding=serialized,
            latest_raw_utterance=utterance,
            created_at=now,
            updated_at=now,
        )
        self.session.add(candidate)
        self.session.flush()

        event = PreferenceEvent(
            candidate_id=candidate.id,
            event_type="initial_profile",
            raw_utterance=utterance,
            extracted_delta=serialized,
            merged_understanding=serialized,
            created_at=now,
        )
        self.session.add(event)
        self.session.commit()
        self.session.refresh(candidate)
        return candidate

    def get_candidate(self, candidate_id: str) -> Optional[Candidate]:
        return self.session.get(Candidate, candidate_id)

    def get_recent_events(
        self, candidate_id: str, limit: int = 20
    ) -> list[PreferenceEvent]:
        statement = (
            select(PreferenceEvent)
            .where(PreferenceEvent.candidate_id == candidate_id)
            .order_by(PreferenceEvent.id.desc())
            .limit(limit)
        )
        return list(self.session.exec(statement).all())

    def update_preferences(self, candidate_id: str, utterance: str) -> Optional[Candidate]:
        if self.extractor is None:
            raise RuntimeError("ExtractionService is required to update preferences")
        candidate = self.session.get(Candidate, candidate_id)
        if candidate is None:
            return None

        delta = self.extractor.extract_and_validate(utterance)
        existing = CandidateUnderstanding.model_validate(candidate.understanding)
        merged = merge_understandings(existing, delta)

        now = datetime.now(timezone.utc)
        merged_serialized = merged.model_dump(mode="json")

        candidate.understanding = merged_serialized
        candidate.latest_raw_utterance = utterance
        candidate.updated_at = now
        self.session.add(candidate)

        event = PreferenceEvent(
            candidate_id=candidate.id,
            event_type="preference_update",
            raw_utterance=utterance,
            extracted_delta=delta.model_dump(mode="json"),
            merged_understanding=merged_serialized,
            created_at=now,
        )
        self.session.add(event)
        self.session.commit()
        self.session.refresh(candidate)
        return candidate
