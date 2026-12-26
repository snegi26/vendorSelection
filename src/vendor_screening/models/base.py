"""Swappable DecisionModel interface, retry wrapper, and shared normalization helpers."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from vendor_screening.core.types import Answer, Capabilities, Question, Result


class ProviderError(Exception):
    """Base error raised by a decision model adapter."""


class TransientProviderError(ProviderError):
    """Retryable provider error (429 rate-limit, 5xx overload, network timeout)."""


class FatalProviderError(ProviderError):
    """Non-retryable provider error (4xx auth/schema error, whole-request refusal)."""


@runtime_checkable
class DecisionModel(Protocol):
    provider: str
    capabilities: Capabilities

    async def decide(self, state: dict[str, Any], questions: list[Question]) -> Result: ...


def yes_no_probabilities(p_yes: object) -> dict[str, object] | None:
    """Expand a single P(yes) into a distribution; None when it is not a number."""
    if isinstance(p_yes, bool) or not isinstance(p_yes, (int, float)):
        return None
    return {"yes": float(p_yes), "no": 1.0 - float(p_yes)}


def chunk_questions(questions: Sequence[Question], max_per_request: int) -> list[list[Question]]:
    """Split questions into chunks respecting provider request limits."""
    if max_per_request <= 0:
        raise ValueError("max_per_request must be positive")
    return [
        list(questions[i : i + max_per_request])
        for i in range(0, len(questions), max_per_request)
    ]


async def invoke_with_retry(
    model: DecisionModel,
    state: dict[str, Any],
    questions: Sequence[Question],
    *,
    max_retries: int = 3,
    base_backoff_seconds: float = 0.25,
) -> Result:
    """Invoke a single pinned decision model with exponential backoff and batching.

    Spec failure handling:
    - Rate-limited or overloaded: back off and retry three times, then record
      an evidence error (R8) for all affected questions rather than raising.
    - Never mixes two providers within one call.
    - Ensures every requested question is accounted for in either ``answers`` or ``failed``.
    """
    if not questions:
        return Result(provider=model.provider, model_version="", answers={}, failed={})

    batches = chunk_questions(questions, model.capabilities.max_questions_per_request)
    merged_answers: dict[str, Answer] = {}
    merged_failed: dict[str, str] = {}
    observed_versions: set[str] = set()

    for batch in batches:
        batch_result = await _invoke_batch_with_retry(
            model=model,
            state=state,
            batch=batch,
            max_retries=max_retries,
            base_backoff_seconds=base_backoff_seconds,
        )
        if batch_result.model_version:
            observed_versions.add(batch_result.model_version)
        merged_answers.update(batch_result.answers)
        merged_failed.update(batch_result.failed)

        # Guarantee no question silently disappears.
        for q in batch:
            if q.id not in merged_answers and q.id not in merged_failed:
                merged_failed[q.id] = "missing_answer"

    # If the provider returned conflicting versions across batches of the same item,
    # flag as an unexpected version mismatch by marking model_version ambiguous.
    if len(observed_versions) == 1:
        model_version = next(iter(observed_versions))
    elif len(observed_versions) > 1:
        model_version = f"mixed:{','.join(sorted(observed_versions))}"
    else:
        model_version = ""

    return Result(
        provider=model.provider,
        model_version=model_version,
        answers=merged_answers,
        failed=merged_failed,
    )


async def _invoke_batch_with_retry(
    *,
    model: DecisionModel,
    state: dict[str, Any],
    batch: list[Question],
    max_retries: int,
    base_backoff_seconds: float,
) -> Result:
    last_error: str | None = None
    for attempt in range(max_retries + 1):
        try:
            return await model.decide(state, batch)
        except TransientProviderError as exc:
            last_error = f"provider_transient_error:{exc}"
            if attempt < max_retries:
                await asyncio.sleep(base_backoff_seconds * (2**attempt))
        except FatalProviderError as exc:
            last_error = f"provider_fatal_error:{exc}"
            break
        except Exception as exc:  # pragma: no cover - defensive boundary
            last_error = f"provider_unexpected_error:{type(exc).__name__}"
            break

    return Result(
        provider=model.provider,
        model_version="",
        answers={},
        failed={q.id: last_error or "provider_error" for q in batch},
    )
