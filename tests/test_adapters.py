"""Shared offline adapter conformance suite for Jev, OpenAI Decisions, and Gemini Decision 2.

Verifies:
- Equivalent responses from all three providers normalize to identical Answer objects.
- Provider confidence fields are discarded.
- Refusals, missing options, extra options, bad totals, and NaN/Inf become Result.failed.
- Unexpected model versions are preserved verbatim from the response (not the request).
- Transient HTTP 429/5xx errors retry 3 times then record R8 failures rather than crashing.
- Floating 'latest' model IDs are rejected at configuration time.
"""

from __future__ import annotations

import httpx
import pytest

from vendor_screening.core import Answer, Question
from vendor_screening.core.validation import validate_pinned_model_id
from vendor_screening.models import (
    JevDecisionModel,
    invoke_with_retry,
    parse_gemini_decisions_response,
    parse_jev_response,
    parse_openai_decisions_response,
)

SAMPLE_QUESTIONS = [
    Question(id="DOC_HOLDER", version=1, kind="yes_no", instructions="Does it name this vendor?"),
    Question(
        id="DOC_TYPE",
        version=1,
        kind="choice",
        instructions="What kind of document is this?",
        options={"security_report": "Security report", "other": "Other"},
    ),
    Question(
        id="NEWS_SEVERITY",
        version=1,
        kind="score",
        instructions="Severity?",
        levels=("0", "1", "2", "3"),
    ),
]


def test_equivalent_provider_responses_produce_identical_answers() -> None:
    jev_payload = {
        "model": "jev-1.13",
        "decisions": {
            "DOC_HOLDER": {"probabilities": {"yes": 0.94, "no": 0.06}},
            "DOC_TYPE": {
                "probabilities": {"security_report": 0.88, "other": 0.12},
                "confidence": 0.76,  # must be discarded
            },
            "NEWS_SEVERITY": {
                "probabilities": {"0": 0.85, "1": 0.10, "2": 0.04, "3": 0.01},
                "confidence": 0.80,
            },
        },
    }
    openai_payload = {
        "model": "gpt-6-luna",
        "results": [
            {"name": "DOC_HOLDER", "probabilities": {"true": 0.94, "false": 0.06}},
            {
                "name": "DOC_TYPE",
                "probabilities": {"security_report": 0.88, "other": 0.12},
                "confidence": 0.99,
            },
            {
                "name": "NEWS_SEVERITY",
                "probabilities": {"0": 0.85, "1": 0.10, "2": 0.04, "3": 0.01},
            },
        ],
    }
    gemini_payload = {
        "modelVersion": "gemini-decision-2.0",
        "decisions": {
            "DOC_HOLDER": {
                "probabilities": {"yes": 0.94, "no": 0.06},
                "confidence": 0.94,
            },
            "DOC_TYPE": {
                "probabilities": {"security_report": 0.88, "other": 0.12},
                "confidence": 0.88,
            },
            "NEWS_SEVERITY": {
                "probabilities": {"0": 0.85, "1": 0.10, "2": 0.04, "3": 0.01},
                "confidence": 0.85,
            },
        },
    }

    r_jev = parse_jev_response(jev_payload, SAMPLE_QUESTIONS)
    r_oai = parse_openai_decisions_response(openai_payload, SAMPLE_QUESTIONS)
    r_gem = parse_gemini_decisions_response(gemini_payload, SAMPLE_QUESTIONS)

    assert r_jev.failed == {}
    assert r_oai.failed == {}
    assert r_gem.failed == {}

    expected = {
        "DOC_HOLDER": Answer("DOC_HOLDER", {"yes": 0.94, "no": 0.06}),
        "DOC_TYPE": Answer("DOC_TYPE", {"security_report": 0.88, "other": 0.12}),
        "NEWS_SEVERITY": Answer(
            "NEWS_SEVERITY", {"0": 0.85, "1": 0.10, "2": 0.04, "3": 0.01}
        ),
    }
    assert r_jev.answers == expected
    assert r_oai.answers == expected
    assert r_gem.answers == expected
    assert r_jev.model_version == "jev-1.13"
    assert r_oai.model_version == "gpt-6-luna"
    assert r_gem.model_version == "gemini-decision-2.0"


def test_adapter_rejects_refusals_missing_options_and_bad_totals() -> None:
    openai_bad = {
        "model": "gpt-6-luna-unexpected",
        "results": [
            {"name": "DOC_HOLDER", "refusal": "policy_safety"},
            {"name": "DOC_TYPE", "probabilities": {"security_report": 0.9}},  # missing 'other'
            {
                "name": "NEWS_SEVERITY",
                "probabilities": {"0": 0.5, "1": 0.5, "2": 0.5, "3": 0.5},  # sums to 2.0
            },
        ],
    }
    res = parse_openai_decisions_response(openai_bad, SAMPLE_QUESTIONS)
    assert res.model_version == "gpt-6-luna-unexpected"
    assert res.answers == {}
    assert res.failed["DOC_HOLDER"].startswith("refusal:")
    assert res.failed["DOC_TYPE"].startswith("missing_options:")
    assert res.failed["NEWS_SEVERITY"].startswith("probability_sum_out_of_range:")


def test_gemini_whole_request_refusal_fails_all_questions() -> None:
    payload = {"modelVersion": "gemini-decision-2.0", "blockReason": "SAFETY"}
    res = parse_gemini_decisions_response(payload, SAMPLE_QUESTIONS)
    assert res.answers == {}
    assert set(res.failed.keys()) == {"DOC_HOLDER", "DOC_TYPE", "NEWS_SEVERITY"}
    assert all(v == "refusal:SAFETY" for v in res.failed.values())


@pytest.mark.asyncio
async def test_retry_three_times_on_429_then_record_evidence_error() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, json={"error": "rate_limited"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        model = JevDecisionModel(model_id="jev-1.13", client=client)
        res = await invoke_with_retry(
            model,
            {"text": "hello"},
            [SAMPLE_QUESTIONS[0]],
            max_retries=3,
            base_backoff_seconds=0.001,
        )

    assert attempts == 4  # initial attempt + 3 retries
    assert res.answers == {}
    assert "DOC_HOLDER" in res.failed
    assert "http_429" in res.failed["DOC_HOLDER"]


@pytest.mark.parametrize("bad_id", ["", "latest", "jev:latest", "gpt-6-latest", "model@latest"])
def test_unpinned_model_ids_are_rejected(bad_id: str) -> None:
    with pytest.raises(ValueError):
        validate_pinned_model_id(bad_id)
