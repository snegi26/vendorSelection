"""Gemini Decision 2 adapter.

Provider characteristics from spec:
- Yes/no question type is ``noul``.
- Answers arrive as a map keyed by question ID.
- Up to 1,000 questions per request.
- Whole-request refusal fails all questions in the request (recorded in ``Result.failed``).
- Provider confidence fields are ignored; only validated probability distributions are kept.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from vendor_screening.core.types import Capabilities, Question, Result
from vendor_screening.core.validation import validate_pinned_model_id
from vendor_screening.models.base import FatalProviderError, TransientProviderError
from vendor_screening.models.jev import build_jev_request, parse_jev_response

DEFAULT_GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"


def build_gemini_decisions_request(
    model_id: str,
    state: Mapping[str, Any],
    questions: Sequence[Question],
) -> dict[str, Any]:
    """Build a Gemini request: Jev's question format, with the state as text ``input``."""
    base = build_jev_request(model_id, state, questions)
    return {
        "model": base["model"],
        "input": json.dumps(base["state"], ensure_ascii=False),
        "questions": base["questions"],
    }


def parse_gemini_decisions_response(
    payload: Mapping[str, Any],
    questions: Sequence[Question],
    *,
    provider: str = "gemini_decisions",
) -> Result:
    """Parse a Gemini response, whose answers match Jev's format.

    The documented response does not name the model. When it is absent ``model_version``
    stays empty rather than echoing the request, so no calibration profile can match and
    every vendor goes to review.
    """
    return parse_jev_response(payload, questions, provider=provider)


def _error_code(resp: httpx.Response) -> str | None:
    """Return the provider's error code, e.g. ``safety`` for a blocked input."""
    try:
        body = resp.json()
    except ValueError:
        return None
    error = body.get("error") if isinstance(body, Mapping) else None
    code = error.get("code") if isinstance(error, Mapping) else None
    return str(code) if code else None


class GeminiDecisionsModel:
    """Async adapter for Gemini Decision 2."""

    def __init__(
        self,
        *,
        model_id: str,
        api_key: str = "",
        base_url: str = DEFAULT_GEMINI_DECISIONS_URL,
        provider: str = "gemini_decisions",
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
            max_questions_per_request=1000,
            approved_data_terms=True,
        )

    async def decide(self, state: dict[str, Any], questions: list[Question]) -> Result:
        payload = build_gemini_decisions_request(self.model_id, state, questions)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key

        response_json = await self._post_json(payload, headers)
        return parse_gemini_decisions_response(response_json, questions, provider=self.provider)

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
            code = _error_code(resp)
            raise FatalProviderError(f"http_{resp.status_code}" + (f":{code}" if code else ""))

        data = resp.json()
        if not isinstance(data, Mapping):
            raise FatalProviderError("non_object_json_response")
        return data
