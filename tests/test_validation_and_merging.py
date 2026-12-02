"""Unit tests for extraction validation, experience boundaries, and incremental merging."""

import pytest
from pydantic import ValidationError

from app.schemas.candidate import (
    CandidateConstraints,
    CandidateFacts,
    CandidateUnderstanding,
    ConstraintField,
    ConstraintItem,
    ConstraintOperator,
    ExperienceInterval,
    GapItem,
    RoleCategory,
    compute_merged_experience_months,
)
from app.services.profile import merge_understandings
from app.services.validation import ExtractionValidationError, validate_extraction


APPROVED_EXAMPLE_UTTERANCE = (
    "I have 3 years of Python and FastAPI backend experience in Austin, TX. "
    "I'm looking for a full-time remote backend engineer role, preferably in fintech, "
    "or I'm open to a hybrid ML engineer role."
)


def test_approved_example_sentence_separation():
    payload = {
        "facts": {
            "roles": [
                {
                    "role": "backend_engineer",
                    "evidence_quote": "backend experience",
                }
            ],
            "experience_intervals": [],
            "total_experience_months": 36,
            "locations": [
                {
                    "location": "Austin, TX",
                    "evidence_quote": "Austin, TX",
                }
            ],
            "other_facts": [],
        },
        "skills": [
            {"name": "Python", "months": 36, "evidence_quote": "3 years of Python"},
            {"name": "FastAPI", "months": None, "evidence_quote": "FastAPI"},
        ],
        "constraints": {
            "hard": [
                {
                    "field": "employment_type",
                    "operator": "eq",
                    "value": "full_time",
                    "evidence_quote": "full-time",
                },
                {
                    "field": "remote_policy",
                    "operator": "eq",
                    "value": "remote",
                    "evidence_quote": "remote",
                },
                {
                    "field": "role",
                    "operator": "eq",
                    "value": "backend_engineer",
                    "evidence_quote": "backend engineer",
                },
            ],
            "soft": [
                {
                    "field": "domain",
                    "operator": "eq",
                    "value": "fintech",
                    "evidence_quote": "preferably in fintech",
                }
            ],
            "alternative": [
                {
                    "field": "remote_policy",
                    "operator": "eq",
                    "value": "hybrid",
                    "evidence_quote": "open to a hybrid ML engineer role",
                },
                {
                    "field": "role",
                    "operator": "eq",
                    "value": "ml_engineer",
                    "evidence_quote": "open to a hybrid ML engineer role",
                },
            ],
        },
        "gaps": [
            {
                "field": "salary_min",
                "reason": "Salary expectation was not mentioned",
                "is_ambiguous": False,
            }
        ],
    }

    result = validate_extraction(payload, APPROVED_EXAMPLE_UTTERANCE)

    assert result.facts.total_experience_months == 36
    assert result.facts.locations[0].location == "Austin, TX"
    assert [s.name for s in result.skills] == ["Python", "FastAPI"]
    assert result.skills[1].months is None
    assert len(result.constraints.hard) == 3
    assert len(result.constraints.soft) == 1
    assert result.constraints.soft[0].value == "fintech"
    assert len(result.constraints.alternative) == 2
    assert result.gaps[0].field == "salary_min"
    assert result.latest_raw_utterance == APPROVED_EXAMPLE_UTTERANCE


def test_evidence_validation_rejects_fabricated_quote():
    utterance = "I want a remote backend engineer role."
    payload = {
        "facts": {},
        "skills": [],
        "constraints": {
            "hard": [
                {
                    "field": "remote_policy",
                    "operator": "eq",
                    "value": "remote",
                    "evidence_quote": "work from anywhere on earth",
                }
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [],
    }

    with pytest.raises(ExtractionValidationError, match="was not found in raw utterance"):
        validate_extraction(payload, utterance)


def test_facts_incorrectly_placed_in_hard_constraints_rejected():
    utterance = "I have 3 years of experience in backend systems."
    payload = {
        "facts": {},
        "skills": [],
        "constraints": {
            "hard": [
                {
                    "field": "other",
                    "operator": "eq",
                    "value": "3 years of experience",
                    "evidence_quote": "I have 3 years of experience",
                }
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [],
    }

    with pytest.raises(ExtractionValidationError, match="Background fact"):
        validate_extraction(payload, utterance)


def test_invented_zero_month_requirements_rejected():
    utterance = "I know Python and want a remote backend role."
    payload = {
        "facts": {"total_experience_months": 0},
        "skills": [{"name": "Python", "months": 0, "evidence_quote": "Python"}],
        "constraints": {"hard": [], "soft": [], "alternative": []},
        "gaps": [],
    }

    with pytest.raises(ExtractionValidationError, match="Invented zero-month"):
        validate_extraction(payload, utterance)


def test_explicit_zero_month_experience_allowed():
    utterance = "I have 0 months of professional experience and want an internship."
    payload = {
        "facts": {"total_experience_months": 0},
        "skills": [],
        "constraints": {
            "hard": [
                {
                    "field": "employment_type",
                    "operator": "eq",
                    "value": "internship",
                    "evidence_quote": "internship",
                }
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [],
    }

    result = validate_extraction(payload, utterance)
    assert result.facts.total_experience_months == 0


def test_unknown_and_ambiguous_values_handling():
    utterance = "Looking for a role, maybe remote or something, pay TBD."
    valid_payload = {
        "facts": {"total_experience_months": None},
        "skills": [],
        "constraints": {"hard": [], "soft": [], "alternative": []},
        "gaps": [
            {
                "field": "remote_policy",
                "reason": "Candidate said 'maybe remote or something'",
                "is_ambiguous": True,
            },
            {
                "field": "salary_min",
                "reason": "Pay is TBD",
                "is_ambiguous": False,
            },
        ],
    }

    result = validate_extraction(valid_payload, utterance)
    assert result.facts.total_experience_months is None
    assert len(result.gaps) == 2
    assert result.gaps[0].is_ambiguous is True

    invalid_payload = {
        "facts": {},
        "skills": [],
        "constraints": {
            "hard": [
                {
                    "field": "remote_policy",
                    "operator": "eq",
                    "value": "maybe_remote",
                    "evidence_quote": "maybe remote",
                }
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [],
    }
    with pytest.raises(ExtractionValidationError, match="Schema validation failed"):
        validate_extraction(invalid_payload, utterance)


def test_experience_boundaries_and_overlapping_intervals():
    # Inclusive semantics: 2021-01..2023-06 + 2022-06..2024-01 -> merged 2021-01..2024-01 = 37m
    intervals = [
        ExperienceInterval(
            role=RoleCategory.BACKEND_ENGINEER,
            start_ym="2021-01",
            end_ym="2023-06",
            evidence_quote="backend 2021-2023",
        ),
        ExperienceInterval(
            role=RoleCategory.ML_ENGINEER,
            start_ym="2022-06",
            end_ym="2024-01",
            evidence_quote="ml 2022-2024",
        ),
    ]
    assert compute_merged_experience_months(intervals) == 37

    # Adjacent inclusive boundary: 2022-01..2022-12 (12m) + 2023-01..2023-12 (12m) = 24m
    adjacent = [
        ExperienceInterval(
            role=RoleCategory.BACKEND_ENGINEER,
            start_ym="2022-01",
            end_ym="2022-12",
            evidence_quote="first year",
        ),
        ExperienceInterval(
            role=RoleCategory.BACKEND_ENGINEER,
            start_ym="2023-01",
            end_ym="2023-12",
            evidence_quote="second year",
        ),
    ]
    assert compute_merged_experience_months(adjacent) == 24

    # Single-month boundary: start_ym == end_ym counts as 1 month
    same_month = [
        ExperienceInterval(
            role=RoleCategory.QA_ENGINEER,
            start_ym="2023-05",
            end_ym="2023-05",
            evidence_quote="May 2023",
        )
    ]
    assert compute_merged_experience_months(same_month) == 1

    # Current employment interval merged with overlapping past interval
    current_intervals = [
        ExperienceInterval(
            role=RoleCategory.BACKEND_ENGINEER,
            start_ym="2023-01",
            end_ym="2024-03",
            evidence_quote="past role",
        ),
        ExperienceInterval(
            role=RoleCategory.ML_ENGINEER,
            start_ym="2024-01",
            is_current=True,
            evidence_quote="current role",
        ),
    ]
    assert compute_merged_experience_months(current_intervals, reference_ym="2024-06") == 18

    # Invalid boundary: end_ym earlier than start_ym
    with pytest.raises(ValidationError):
        ExperienceInterval(
            role=RoleCategory.BACKEND_ENGINEER,
            start_ym="2024-05",
            end_ym="2023-01",
            evidence_quote="invalid dates",
        )


def test_contradictory_preference_updates_replace_conflicting_constraints():
    existing = CandidateUnderstanding(
        facts=CandidateFacts(total_experience_months=24),
        skills=[],
        constraints=CandidateConstraints(
            hard=[
                ConstraintItem(
                    field=ConstraintField.REMOTE_POLICY,
                    value="remote",
                    evidence_quote="remote only",
                ),
                ConstraintItem(
                    field=ConstraintField.ROLE,
                    value="backend_engineer",
                    evidence_quote="backend engineer",
                ),
            ],
            soft=[],
            alternative=[],
        ),
        gaps=[GapItem(field="salary_min", reason="Missing salary")],
        latest_raw_utterance="I want a remote only backend engineer role.",
    )

    delta = CandidateUnderstanding(
        facts=CandidateFacts(),
        skills=[],
        constraints=CandidateConstraints(
            hard=[],
            soft=[
                ConstraintItem(
                    field=ConstraintField.REMOTE_POLICY,
                    value="hybrid",
                    evidence_quote="actually hybrid is fine",
                )
            ],
            alternative=[],
        ),
        gaps=[],
        latest_raw_utterance="Actually hybrid is fine.",
    )

    merged = merge_understandings(existing, delta)

    # Hard remote_policy='remote' must be superseded by soft remote_policy='hybrid'
    assert [c for c in merged.constraints.hard if c.field == ConstraintField.REMOTE_POLICY] == []
    assert [c.value for c in merged.constraints.soft if c.field == ConstraintField.REMOTE_POLICY] == ["hybrid"]
    # Unrelated hard role constraint and facts are preserved
    assert [c.value for c in merged.constraints.hard if c.field == ConstraintField.ROLE] == ["backend_engineer"]
    assert merged.facts.total_experience_months == 24
    assert merged.latest_raw_utterance == "Actually hybrid is fine."


def test_past_role_and_past_location_rejected_in_hard_constraints():
    utterance = "I worked as a backend engineer based in Austin, TX."
    past_role_payload = {
        "facts": {},
        "skills": [],
        "constraints": {
            "hard": [
                {
                    "field": "role",
                    "operator": "eq",
                    "value": "backend_engineer",
                    "evidence_quote": "worked as a backend engineer",
                }
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [],
    }
    with pytest.raises(ExtractionValidationError, match="Background fact"):
        validate_extraction(past_role_payload, utterance)

    past_location_payload = {
        "facts": {},
        "skills": [],
        "constraints": {
            "hard": [
                {
                    "field": "location",
                    "operator": "eq",
                    "value": "Austin, TX",
                    "evidence_quote": "based in Austin, TX",
                }
            ],
            "soft": [],
            "alternative": [],
        },
        "gaps": [],
    }
    with pytest.raises(ExtractionValidationError, match="Background fact"):
        validate_extraction(past_location_payload, utterance)


def test_trivial_one_char_evidence_rejected_while_two_char_skill_allowed():
    utterance = "I know Go and want a remote role."
    trivial_payload = {
        "facts": {},
        "skills": [{"name": "Go", "evidence_quote": "I"}],
        "constraints": {"hard": [], "soft": [], "alternative": []},
        "gaps": [],
    }
    with pytest.raises(ExtractionValidationError, match="too trivial"):
        validate_extraction(trivial_payload, utterance)

    valid_payload = {
        "facts": {},
        "skills": [{"name": "Go", "evidence_quote": "Go"}],
        "constraints": {"hard": [], "soft": [], "alternative": []},
        "gaps": [],
    }
    result = validate_extraction(valid_payload, utterance)
    assert result.skills[0].name == "Go"


def test_multi_valued_preferences_accumulate_and_contradictory_alternatives_resolve():
    existing = CandidateUnderstanding(
        facts=CandidateFacts(),
        skills=[],
        constraints=CandidateConstraints(
            hard=[
                ConstraintItem(
                    field=ConstraintField.LOCATION,
                    value="Austin, TX",
                    evidence_quote="Austin, TX",
                )
            ],
            soft=[],
            alternative=[
                ConstraintItem(
                    field=ConstraintField.REMOTE_POLICY,
                    value="hybrid",
                    evidence_quote="or hybrid",
                )
            ],
        ),
        gaps=[],
        latest_raw_utterance="Austin, TX or hybrid",
    )

    delta = CandidateUnderstanding(
        facts=CandidateFacts(),
        skills=[],
        constraints=CandidateConstraints(
            hard=[
                ConstraintItem(
                    field=ConstraintField.LOCATION,
                    value="New York, NY",
                    evidence_quote="also New York, NY",
                ),
                ConstraintItem(
                    field=ConstraintField.REMOTE_POLICY,
                    value="remote",
                    evidence_quote="remote only now",
                ),
            ],
            soft=[],
            alternative=[],
        ),
        gaps=[],
        latest_raw_utterance="Also New York, NY, and remote only now.",
    )

    merged = merge_understandings(existing, delta)
    hard_locations = [c.value for c in merged.constraints.hard if c.field == ConstraintField.LOCATION]
    assert hard_locations == ["Austin, TX", "New York, NY"]
    assert [c for c in merged.constraints.alternative if c.field == ConstraintField.REMOTE_POLICY] == []
    assert [c.value for c in merged.constraints.hard if c.field == ConstraintField.REMOTE_POLICY] == ["remote"]

    # Explicit negation clears matching positive constraint
    neg_delta = CandidateUnderstanding(
        facts=CandidateFacts(),
        skills=[],
        constraints=CandidateConstraints(
            hard=[
                ConstraintItem(
                    field=ConstraintField.LOCATION,
                    operator=ConstraintOperator.NEQ,
                    value="Austin, TX",
                    evidence_quote="not Austin, TX",
                )
            ],
            soft=[],
            alternative=[],
        ),
        gaps=[],
        latest_raw_utterance="Actually not Austin, TX.",
    )
    merged_after_neg = merge_understandings(merged, neg_delta)
    remaining_eq_locations = [
        c.value
        for c in merged_after_neg.constraints.hard
        if c.field == ConstraintField.LOCATION and c.operator == ConstraintOperator.EQ
    ]
    assert remaining_eq_locations == ["New York, NY"]
