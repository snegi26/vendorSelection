"""OpenAI Decisions API adapter.

Provider characteristics from spec:
- Yes/no question type is ``predicate``.
- ``input`` is text, so the state is sent as JSON.
- Answers arrive in ``answers``, a list of named items.
- Supports up to 400 questions per request.
- A refused question comes back with type ``refusal`` -> recorded in ``Result.failed``.
- Wire format: https://developers.openai.com/api/docs/guides/decisions
- Provider confidence fields are ignored; only validated probability distributions are kept.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from vendor_screening.core.types import Answer, Capabilities, Kind, Question, Result
from vendor_screening.core.validation import (
    validate_answer_probabilities,
    validate_pinned_model_id,
)
from vendor_screening.models.base import (
    FatalProviderError,
    TransientProviderError,
    yes_no_probabilities,
)

DEFAULT_OPENAI_DECISIONS_URL = "https://api.openai.com/v1/decisions"


_WIRE_TYPES: dict[Kind, str] = {"yes_no": "predicate", "choice": "choice", "score": "score"}


def build_openai_decisions_request(
    model_id: str,
    state: Mapping[str, Any],
    questions: Sequence[Question],
) -> dict[str, Any]:
    """Translate core Question objects into OpenAI Decisions wire format."""
    q_list: list[dict[str, Any]] = []
    for q in questions:
        if q.kind == "yes_no":
            q_list.append(
                {
                    "name": q.id,
                    "type": "predicate",
                    "instructions": q.instructions,
                }
            )
        elif q.kind == "choice":
            q_list.append(
                {
                    "name": q.id,
                    "type": "choice",
                    "instructions": q.instructions,
                    "choices": [
                        {"value": k, "description": desc} for k, desc in q.options.items()
                    ],
                }
            )
        elif q.kind == "score":
            q_list.append(
                {
                    "name": q.id,
                    "type": "score",
                    "instructions": q.instructions,
                    "levels": [
                        {"label": str(i), "description": level}
                        for i, level in enumerate(q.levels)
                    ],
                }
            )
        else:
            raise ValueError(f"Unsupported question kind: {q.kind}")

    return {
        "model": model_id,
        "input": json.dumps(dict(state), ensure_ascii=False),
        "questions": q_list,
    }


def parse_openai_decisions_response(
    payload: Mapping[str, Any],
    questions: Sequence[Question],
    *,
    provider: str = "openai_decisions",
) -> Result:
    """Parse an OpenAI Decisions list-formatted response into the normalized core Result."""
    model_version = str(payload.get("model") or "")
    raw_answers = payload.get("answers")
    if not isinstance(raw_answers, list):
        return Result(
            provider=provider,
            model_version=model_version,
            answers={},
            failed={q.id: "invalid_response_format" for q in questions},
        )

    by_name: dict[str, Mapping[str, Any]] = {}
    duplicate_names: set[str] = set()
    for item in raw_answers:
        if isinstance(item, Mapping) and isinstance(item.get("name"), str):
            name = item["name"]
            if name in by_name:
                duplicate_names.add(name)
            by_name[name] = item

    answers: dict[str, Answer] = {}
    failed: dict[str, str] = {}

    for q in questions:
        if q.id in duplicate_names:
            failed[q.id] = "duplicate_answer"
            continue

        item = by_name.get(q.id)
        if item is None:
            failed[q.id] = "missing_answer"
            continue

        if item.get("type") == "refusal":
            failed[q.id] = "refusal"
            continue

        if item.get("type") != _WIRE_TYPES[q.kind]:
            failed[q.id] = "unexpected_answer_type"
            continue

        raw_probs = _extract_openai_probabilities(q, item)
        if raw_probs is None:
            failed[q.id] = "missing_probabilities"
            continue

        answer, err = validate_answer_probabilities(q, raw_probs)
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


def _extract_openai_probabilities(
    question: Question,
    item: Mapping[str, Any],
) -> Mapping[str, object] | None:
    if question.kind == "yes_no":
        return yes_no_probabilities(item.get("probability"))

    entries = item.get("probabilities")
    if not isinstance(entries, list):
        return None
    probs: dict[str, object] = {}
    for entry in entries:
        if not isinstance(entry, Mapping) or "value" not in entry:
            return None
        key = str(entry["value"])
        if key in probs:
            return None
        probs[key] = entry.get("probability")
    return probs


class OpenAIDecisionsModel:
    """Async adapter for OpenAI Decisions API."""

    def __init__(
        self,
        *,
        model_id: str,
        api_key: str = "",
        base_url: str = DEFAULT_OPENAI_DECISIONS_URL,
        provider: str = "openai_decisions",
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
            max_questions_per_request=400,
            approved_data_terms=True,
        )

    async def decide(self, state: dict[str, Any], questions: list[Question]) -> Result:
        payload = build_openai_decisions_request(self.model_id, state, questions)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response_json = await self._post_json(payload, headers)
        return parse_openai_decisions_response(response_json, questions, provider=self.provider)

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
