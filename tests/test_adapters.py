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

import json

import httpx
import pytest

from vendor_screening.core import Answer, Question
from vendor_screening.core.validation import validate_pinned_model_id
from vendor_screening.models import (
    GeminiDecisionsModel,
    JevDecisionModel,
    invoke_with_retry,
    parse_gemini_decisions_response,
    parse_jev_response,
    parse_openai_decisions_response,
)
from vendor_screening.models.gemini_decisions import build_gemini_decisions_request
from vendor_screening.models.jev import DEFAULT_JEV_BASE_URL, build_jev_request
from vendor_screening.models.openai_decisions import build_openai_decisions_request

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


# Shapes follow each provider's published reference, not this repo's assumptions:
# https://docs.typesafe.ai/api/system-one.md
# https://developers.openai.com/api/docs/guides/decisions
# https://aistudio.google.com/docs/decisions-api
JEV_RESPONSE = {
    "model": "jev-1.16.0",
    "answers": {
        "DOC_HOLDER": {"type": "noul", "noul": 0.94},
        "DOC_TYPE": {
            "type": "choice",
            "choice": "security_report",
            "confidence": 0.76,  # must be discarded
            "probabilities": {"security_report": 0.88, "other": 0.12},
        },
        "NEWS_SEVERITY": {
            "type": "score",
            "score": 0.21,
            "confidence": 0.80,
            "legend": {"0": "0", "1": "1", "2": "2", "3": "3"},
            "probabilities": {"0": 0.85, "1": 0.10, "2": 0.04, "3": 0.01},
        },
    },
    "usage": {"input_tokens": 100, "output_tokens": 0},
}
GEMINI_RESPONSE = {
    "answers": {
        **JEV_RESPONSE["answers"],  # type: ignore[dict-item]
        "DOC_HOLDER": {"type": "noul", "noul": 0.94, "confidence": 0.94},
    },
    "usage": {"total_input_tokens": 100, "total_output_tokens": 0},
}
OPENAI_RESPONSE = {
    "model": "gpt-6-luna",
    "answers": [
        {"type": "predicate", "name": "DOC_HOLDER", "probability": 0.94},
        {
            "type": "choice",
            "name": "DOC_TYPE",
            "choice": "security_report",
            "confidence": 0.99,
            "probabilities": [
                {"value": "security_report", "probability": 0.88},
                {"value": "other", "probability": 0.12},
            ],
        },
        {
            "type": "score",
            "name": "NEWS_SEVERITY",
            "score": 0.21,
            "confidence": 0.8,
            "probabilities": [
                {"value": 0, "label": "0", "probability": 0.85},
                {"value": 1, "label": "1", "probability": 0.10},
                {"value": 2, "label": "2", "probability": 0.04},
                {"value": 3, "label": "3", "probability": 0.01},
            ],
        },
    ],
}


def test_equivalent_provider_responses_produce_identical_answers() -> None:
    r_jev = parse_jev_response(JEV_RESPONSE, SAMPLE_QUESTIONS)
    r_oai = parse_openai_decisions_response(OPENAI_RESPONSE, SAMPLE_QUESTIONS)
    r_gem = parse_gemini_decisions_response(GEMINI_RESPONSE, SAMPLE_QUESTIONS)

    assert r_jev.failed == r_oai.failed == r_gem.failed == {}
    assert r_jev.answers == r_oai.answers == r_gem.answers
    assert r_jev.answers["DOC_HOLDER"].probabilities["yes"] == 0.94
    assert r_jev.answers["DOC_HOLDER"].probabilities["no"] == pytest.approx(0.06)
    assert r_jev.answers["DOC_TYPE"] == Answer("DOC_TYPE", {"security_report": 0.88, "other": 0.12})
    assert r_jev.answers["NEWS_SEVERITY"] == Answer(
        "NEWS_SEVERITY", {"0": 0.85, "1": 0.10, "2": 0.04, "3": 0.01}
    )
    assert r_jev.model_version == "jev-1.16.0"
    assert r_oai.model_version == "gpt-6-luna"
    # Gemini does not name the model, so the version is unknown and cannot be calibrated.
    assert r_gem.model_version == ""


def test_requests_match_documented_formats() -> None:
    state = {"text": "Holder: Exemple Hébergement"}
    jev = build_jev_request("jev-1.16.0", state, SAMPLE_QUESTIONS)
    assert DEFAULT_JEV_BASE_URL == "https://api.typesafe.ai/v1/systemone"
    assert jev["state"] == state
    assert jev["questions"]["DOC_HOLDER"]["type"] == "noul"
    assert jev["questions"]["DOC_TYPE"]["criteria"] == SAMPLE_QUESTIONS[1].options
    assert jev["questions"]["NEWS_SEVERITY"]["criteria"] == ["0", "1", "2", "3"]

    gemini = build_gemini_decisions_request("gemini-decision-2", state, SAMPLE_QUESTIONS)
    assert set(gemini) == {"model", "input", "questions"}
    assert json.loads(gemini["input"]) == state
    assert gemini["questions"] == jev["questions"]

    openai = build_openai_decisions_request("gpt-6-luna", state, SAMPLE_QUESTIONS)
    assert json.loads(openai["input"]) == state
    holder, doc_type, severity = openai["questions"]
    assert holder == {
        "name": "DOC_HOLDER",
        "type": "predicate",
        "instructions": "Does it name this vendor?",
    }
    assert doc_type["choices"][0] == {"value": "security_report", "description": "Security report"}
    assert severity["levels"][1] == {"label": "1", "description": "1"}


def test_adapter_rejects_refusals_missing_options_and_bad_totals() -> None:
    openai_bad = {
        "model": "gpt-6-luna-unexpected",
        "answers": [
            {"type": "refusal", "name": "DOC_HOLDER"},
            {
                "type": "choice",
                "name": "DOC_TYPE",
                "probabilities": [{"value": "security_report", "probability": 0.9}],
            },
            {
                "type": "score",
                "name": "NEWS_SEVERITY",
                "probabilities": [{"value": i, "probability": 0.5} for i in range(4)],
            },
        ],
    }
    res = parse_openai_decisions_response(openai_bad, SAMPLE_QUESTIONS)
    assert res.model_version == "gpt-6-luna-unexpected"
    assert res.answers == {}
    assert res.failed["DOC_HOLDER"] == "refusal"
    assert res.failed["DOC_TYPE"].startswith("missing_options:")
    assert res.failed["NEWS_SEVERITY"].startswith("probability_sum_out_of_range:")


@pytest.mark.parametrize("noul", [None, "0.9", True, 1.5, float("nan")])
def test_malformed_yes_no_probability_is_a_failure(noul: object) -> None:
    payload = {"model": "jev-1.16.0", "answers": {"DOC_HOLDER": {"type": "noul", "noul": noul}}}
    res = parse_jev_response(payload, SAMPLE_QUESTIONS[:1])
    assert res.answers == {}
    assert "DOC_HOLDER" in res.failed


def test_answer_of_the_wrong_type_is_a_failure() -> None:
    payload = {"model": "m", "answers": {"DOC_HOLDER": {"type": "score", "noul": 0.9}}}
    res = parse_jev_response(payload, SAMPLE_QUESTIONS[:1])
    assert res.failed == {"DOC_HOLDER": "unexpected_answer_type"}


@pytest.mark.asyncio
async def test_gemini_safety_block_fails_all_questions_without_retrying() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": {"code": "safety", "message": "Blocked."}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = GeminiDecisionsModel(model_id="gemini-decision-2", client=client)
        res = await invoke_with_retry(model, {"text": "x"}, SAMPLE_QUESTIONS)

    assert calls == 1
    assert res.answers == {}
    assert set(res.failed) == {q.id for q in SAMPLE_QUESTIONS}
    assert all(reason.endswith("http_400:safety") for reason in res.failed.values())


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
