"""Jev and Ollaya (self-hosted Jev-compatible) decision model adapter.

Provider characteristics from spec:
- Yes/no question type is ``noul``.
- Answers arrive as a map keyed by question ID.
- Provider confidence fields are ignored; only validated probability distributions are kept.
- Compatible with self-hosted Ollaya endpoints via ``base_url``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from vendor_screening.core.types import Answer, Capabilities, Question, Result
from vendor_screening.core.validation import (
    validate_answer_probabilities,
    validate_pinned_model_id,
)
from vendor_screening.models.base import FatalProviderError, TransientProviderError

DEFAULT_JEV_BASE_URL = "https://api.typesafe.ai/v1/decisions"


def build_jev_request(
    model_id: str,
    state: Mapping[str, Any],
    questions: Sequence[Question],
) -> dict[str, Any]:
    """Translate core Question objects into Jev / Ollaya wire format."""
    q_payload: dict[str, Any] = {}
    for q in questions:
        if q.kind == "yes_no":
            q_payload[q.id] = {
                "type": "noul",
                "instructions": q.instructions,
            }
        elif q.kind == "choice":
            q_payload[q.id] = {
                "type": "choice",
                "instructions": q.instructions,
                "options": dict(q.options),
            }
        elif q.kind == "score":
            q_payload[q.id] = {
                "type": "score",
                "instructions": q.instructions,
                "levels": list(q.levels),
            }
        else:
            raise ValueError(f"Unsupported question kind: {q.kind}")

    return {
        "model": model_id,
        "state": dict(state),
        "questions": q_payload,
    }


def parse_jev_response(
    payload: Mapping[str, Any],
    questions: Sequence[Question],
    *,
    provider: str = "jev",
) -> Result:
    """Parse a Jev / Ollaya response into the normalized core Result.

    Discards any provider ``confidence`` value and validates every probability map.
    """
    model_version = str(payload.get("model") or payload.get("model_version") or "")
    raw_decisions = payload.get("decisions")
    if not isinstance(raw_decisions, Mapping):
        return Result(
            provider=provider,
            model_version=model_version,
            answers={},
            failed={q.id: "invalid_response_format" for q in questions},
        )

    answers: dict[str, Answer] = {}
    failed: dict[str, str] = {}

    for q in questions:
        entry = raw_decisions.get(q.id)
        if not isinstance(entry, Mapping):
            failed[q.id] = "missing_answer"
            continue

        if entry.get("refused") or entry.get("error"):
            failed[q.id] = str(entry.get("error") or "refusal")
            continue

        probs = _extract_jev_probabilities(q, entry)
        if probs is None:
            failed[q.id] = "missing_probabilities"
            continue

        answer, err = validate_answer_probabilities(q, probs)
        if err is not None or answer is None:
            failed[q.id] = err or "invalid_probabilities"
        else:
            answers[q.id] = answer

    return Result(
        provider=provider,
        model_version=model_version,
        answers=answers,
        failed=failed,
    )


def _extract_jev_probabilities(
    question: Question,
    entry: Mapping[str, Any],
) -> Mapping[str, object] | None:
    if isinstance(entry.get("probabilities"), Mapping):
        raw_probs: Mapping[str, object] = entry["probabilities"]
        # Normalize boolean keys if provider emitted true/false instead of yes/no
        if question.kind == "yes_no" and "true" in raw_probs and "false" in raw_probs:
            return {"yes": raw_probs["true"], "no": raw_probs["false"]}
        return raw_probs

    # Compact Jev noul shorthand: {"probability": 0.92}
    if question.kind == "yes_no" and "probability" in entry:
        p = entry["probability"]
        if isinstance(p, (int, float)) and not isinstance(p, bool):
            return {"yes": float(p), "no": 1.0 - float(p)}
    return None


class JevDecisionModel:
    """Async adapter for Jev and Jev-compatible self-hosted servers (e.g. Ollaya)."""

    def __init__(
        self,
        *,
        model_id: str,
        api_key: str = "",
        base_url: str = DEFAULT_JEV_BASE_URL,
        provider: str = "jev",
        client: httpx.AsyncClient | None = None,
        capabilities: Capabilities | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        validate_pinned_model_id(model_id)
        self.provider = provider
        self.model_id = model_id
        self.api_key = api_key
        self.base_url = base_url
        self._client = client
        self._timeout = timeout_seconds
        self.capabilities = capabilities or Capabilities(
            supports_yes_no=True,
            supports_choice=True,
            supports_score=True,
            returns_full_probabilities=True,
            reports_fixed_version=True,
            max_questions_per_request=200,
            approved_data_terms=True,
        )

    async def decide(self, state: dict[str, Any], questions: list[Question]) -> Result:
        payload = build_jev_request(self.model_id, state, questions)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response_json = await self._post_json(payload, headers)
        return parse_jev_response(response_json, questions, provider=self.provider)

    async def _post_json(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> Mapping[str, Any]:
        close_after = self._client is None
        client = self._client or httpx.AsyncClient(timeout=self._timeout)
        try:
            resp = await client.post(self.base_url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise TransientProviderError("timeout") from exc
        except httpx.HTTPError as exc:
            raise TransientProviderError(str(exc)) from exc
        finally:
            if close_after:
                await client.aclose()

        if resp.status_code == 429 or resp.status_code >= 500:
            raise TransientProviderError(f"http_{resp.status_code}")
        if resp.status_code >= 400:
            raise FatalProviderError(f"http_{resp.status_code}")

        data = resp.json()
        if not isinstance(data, Mapping):
            raise FatalProviderError("non_object_json_response")
        return data
