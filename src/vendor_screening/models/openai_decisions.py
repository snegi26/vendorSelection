"""OpenAI Decisions API adapter.

Provider characteristics from spec:
- Yes/no question type is ``predicate``.
- Answers arrive as a list of named items (``results``).
- Supports up to 400 questions per request.
- Refusals are reported per question (``refusal`` field) -> recorded in ``Result.failed``.
- Provider confidence fields are ignored; only validated probability distributions are kept.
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

DEFAULT_OPENAI_DECISIONS_URL = "https://api.openai.com/v1/decisions"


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
                    "description": q.instructions,
                }
            )
        elif q.kind == "choice":
            q_list.append(
                {
                    "name": q.id,
                    "type": "choice",
                    "description": q.instructions,
                    "choices": [
                        {"key": k, "description": desc} for k, desc in q.options.items()
                    ],
                }
            )
        elif q.kind == "score":
            q_list.append(
                {
                    "name": q.id,
                    "type": "score",
                    "description": q.instructions,
                    "levels": list(q.levels),
                }
            )
        else:
            raise ValueError(f"Unsupported question kind: {q.kind}")

    return {
        "model": model_id,
        "input": dict(state),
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
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        return Result(
            provider=provider,
            model_version=model_version,
            answers={},
            failed={q.id: "invalid_response_format" for q in questions},
        )

    by_name: dict[str, Mapping[str, Any]] = {}
    duplicate_names: set[str] = set()
    for item in raw_results:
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

        if item.get("refusal"):
            failed[q.id] = f"refusal:{item['refusal']}"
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
    probs = item.get("probabilities")
    if isinstance(probs, Mapping):
        if question.kind == "yes_no" and "true" in probs and "false" in probs:
            return {"yes": probs["true"], "no": probs["false"]}
        return probs

    # Predicate shorthand: {"p_true": 0.91}
    if question.kind == "yes_no" and "p_true" in item:
        p = item["p_true"]
        if isinstance(p, (int, float)) and not isinstance(p, bool):
            return {"yes": float(p), "no": 1.0 - float(p)}
    return None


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
