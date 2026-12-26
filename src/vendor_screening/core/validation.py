"""Strict validation utilities for probabilities, model IDs, and question keys."""

from __future__ import annotations

import math
from collections.abc import Mapping

from vendor_screening.core.types import Answer, Question

DEFAULT_PROBABILITY_SUM_TOLERANCE = 0.02
FORBIDDEN_MODEL_ALIASES = frozenset({"latest", "default", "current", "auto", "stable"})


def validate_answer_probabilities(
    question: Question,
    raw_probabilities: Mapping[str, object],
    *,
    tolerance: float = DEFAULT_PROBABILITY_SUM_TOLERANCE,
) -> tuple[Answer | None, str | None]:
    """Validate and normalize provider probabilities for a single question.

    Returns ``(Answer, None)`` on success or ``(None, failure_reason)`` when the
    provider response is incomplete, out-of-range, non-finite, or does not sum
    to approximately 1.0. Any failure becomes an evidence error (R8).
    """
    expected = question.expected_keys()
    received = frozenset(raw_probabilities.keys())

    missing = expected - received
    if missing:
        return None, f"missing_options:{','.join(sorted(missing))}"

    unexpected = received - expected
    if unexpected:
        return None, f"unexpected_options:{','.join(sorted(unexpected))}"

    parsed: dict[str, float] = {}
    for key in sorted(expected):
        raw_val = raw_probabilities[key]
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            return None, f"invalid_probability_type:{key}"
        val = float(raw_val)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            return None, f"invalid_probability_value:{key}"
        parsed[key] = val

    total = sum(parsed.values())
    if not math.isfinite(total) or abs(total - 1.0) > tolerance:
        return None, f"probability_sum_out_of_range:{total:.6f}"

    return Answer(question_id=question.id, probabilities=parsed), None


def validate_pinned_model_id(model_id: str) -> None:
    """Reject floating aliases like 'latest' so model versions stay auditable."""
    cleaned = model_id.strip()
    if not cleaned:
        raise ValueError("DECISION_MODEL_ID must be non-empty.")

    lowered = cleaned.lower()
    if lowered in FORBIDDEN_MODEL_ALIASES:
        raise ValueError(f"DECISION_MODEL_ID must be a pinned version, not {model_id!r}.")

    for suffix in (":latest", "@latest", "-latest", "/latest"):
        if lowered.endswith(suffix):
            raise ValueError(
                f"DECISION_MODEL_ID must be a pinned version, not alias {model_id!r}."
            )
