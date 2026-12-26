"""Provider contracts and failures, driven through each adapter's real HTTP path.

Fixtures in ``tests/fixtures/providers`` follow the providers' published formats. They were
written by hand, not captured from live calls: see docs/testing/README.md for replacing them.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st

from support import (
    ScreeningCase,
    known_defect,
    make_article,
    run_screening,
)
from vendor_screening.core import Outcome, Question, Result
from vendor_screening.evidence import QuestionnaireItem
from vendor_screening.models import (
    DecisionModel,
    StubDecisionModel,
    TransientProviderError,
    invoke_with_retry,
)
from vendor_screening.models.config import build_decision_model

FIXTURES = Path(__file__).parent / "fixtures" / "providers"
PROVIDERS = {
    "jev": "jev-1.16.0",
    "openai_decisions": "gpt-6-luna",
    "gemini_decisions": "gemini-decision-2",
}
SECRET = "sk-test-do-not-leak"
QUESTIONS = [
    Question("DOC_HOLDER", 1, "yes_no", "Named as holder?"),
    Question("DOC_TYPE", 1, "choice", "Kind?", {"security_report": "Report", "other": "Other"}),
    Question("NEWS_SEVERITY", 1, "score", "How serious?", levels=("none", "minor", "major")),
]
Handler = Callable[[httpx.Request], httpx.Response]
each_provider = pytest.mark.parametrize("provider", PROVIDERS)


async def _ask(provider: str, handler: Handler) -> Result:
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = build_decision_model(
            provider=provider, model_id=PROVIDERS[provider], api_key=SECRET, client=client
        )
        return await invoke_with_retry(model, {"text": "x"}, QUESTIONS, base_backoff_seconds=0)


def _fixture(provider: str) -> Any:
    return json.loads((FIXTURES / f"{provider}_success.json").read_text(encoding="utf-8"))


@each_provider
async def test_documented_success_response(provider: str) -> None:
    result = await _ask(provider, lambda _: httpx.Response(200, json=_fixture(provider)))
    assert result.failed == {}
    assert {
        q: max(a.probabilities, key=a.probabilities.__getitem__) for q, a in result.answers.items()
    } == {
        "DOC_HOLDER": "yes",
        "DOC_TYPE": "security_report",
        "NEWS_SEVERITY": "0",
    }


@each_provider
async def test_credentials_are_sent_in_headers_only(provider: str) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_fixture(provider))

    await _ask(provider, handler)
    request = seen[0]
    assert any(SECRET in value for value in request.headers.values())
    assert SECRET not in str(request.url)
    assert SECRET not in request.content.decode()


FAILURES: dict[str, tuple[Handler, int]] = {
    "rate-limited": (lambda _: httpx.Response(429), 4),
    "overloaded": (lambda _: httpx.Response(529), 4),
    "server-error": (lambda _: httpx.Response(500, text="<html>oops</html>"), 4),
    "bad-key": (lambda _: httpx.Response(401, json={"error": SECRET}), 1),
    "context-too-long": (lambda _: httpx.Response(400, json={"detail": "max_tokens_exceeded"}), 1),
    "truncated-json": (lambda _: httpx.Response(200, text='{"answers": {"DOC_HO'), 1),
    "html-page": (lambda _: httpx.Response(200, text="<html>login</html>"), 1),
    "json-list": (lambda _: httpx.Response(200, json=[]), 1),
    "empty-object": (lambda _: httpx.Response(200, json={}), 1),
    "null-answers": (lambda _: httpx.Response(200, json={"answers": None}), 1),
}


def _timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


def _disconnect(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("down", request=request)


FAILURES |= {"timeout": (_timeout, 4), "disconnected": (_disconnect, 4)}


@each_provider
@pytest.mark.parametrize("failure", FAILURES)
async def test_provider_failure_yields_no_answers_and_bounded_retries(
    provider: str, failure: str
) -> None:
    handler, expected_calls = FAILURES[failure]
    calls = 0

    def counted(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return handler(request)

    result = await _ask(provider, counted)
    assert result.answers == {}
    assert set(result.failed) == {q.id for q in QUESTIONS}
    assert calls == expected_calls
    assert SECRET not in repr(result)


@each_provider
async def test_recovers_after_a_brief_outage(provider: str) -> None:
    responses = iter([httpx.Response(503), httpx.Response(200, json=_fixture(provider))])
    result = await _ask(provider, lambda _: next(responses))
    assert result.failed == {}


json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=5),
    lambda inner: (
        st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=5), inner, max_size=3)
    ),
    max_leaves=8,
)


@each_provider
@given(data=st.data())
async def test_corrupted_response_never_crashes_or_invents_an_answer(
    provider: str, data: st.DataObject
) -> None:
    body = _fixture(provider)
    entries = body["answers"]
    key = data.draw(st.sampled_from(sorted(entries) if isinstance(entries, dict) else range(3)))
    field = data.draw(st.sampled_from(sorted(entries[key])))
    original = entries[key][field]
    entries[key][field] = data.draw(json_values)

    result = await _ask(provider, lambda _: httpx.Response(200, json=body))
    assert set(result.answers) | set(result.failed) >= {q.id for q in QUESTIONS}
    assert not set(result.answers) & set(result.failed)
    if field in ("probability", "noul", "probabilities") and entries[key][field] != original:
        for question in QUESTIONS:
            if question.id in result.answers:
                probabilities = result.answers[question.id].probabilities
                assert set(probabilities) == question.expected_keys()
                assert sum(probabilities.values()) == pytest.approx(1, abs=0.02)


# --- Outages at screening level ----------------------------------------------------------------


class DownModel(StubDecisionModel):
    """Every call fails the way a rate-limited or unreachable provider does."""

    calls = 0

    async def decide(self, state: dict[str, Any], questions: list[Question]) -> Result:
        self.calls += 1
        raise TransientProviderError("http_503")


@pytest.fixture
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("vendor_screening.models.base.asyncio.sleep", sleep)
    return waits


async def test_provider_outage_never_approves(no_backoff: list[float]) -> None:
    result = await run_screening(ScreeningCase(model=DownModel()))
    assert result.decision.outcome == Outcome.REVIEW
    assert "R8_EVIDENCE_ERROR" in result.decision.reasons


async def test_outage_cost_grows_with_evidence(no_backoff: list[float]) -> None:
    """Characterises today's cost: four calls per item, with no breaker across items.

    There is no circuit breaker, so a large screening keeps calling a provider that
    is down. If one is added, lower these numbers.
    """
    model = DownModel()
    news = tuple(make_article(evidence_id=f"n-{i}") for i in range(20))
    await run_screening(ScreeningCase(model=model, news=news))
    assert model.calls == 4 * (1 + 20)
    assert no_backoff[:3] == [0.25, 0.5, 1.0]


async def test_partial_outage_still_goes_to_review(no_backoff: list[float]) -> None:
    class FailsOnNews(StubDecisionModel):
        async def decide(self, state: dict[str, Any], questions: list[Question]) -> Result:
            if "article_title" in state:
                raise TransientProviderError("http_503")
            return await super().decide(state, questions)

    result = await run_screening(ScreeningCase(model=FailsOnNews(), news=(make_article(),)))
    assert result.decision.outcome is Outcome.REVIEW
    assert "R8_EVIDENCE_ERROR" in result.decision.reasons


@pytest.mark.parametrize("step", ["fact_extractor", "cross_reader", "news_client"])
async def test_failed_helper_step_goes_to_review(step: str) -> None:
    class Broken:
        async def _fail(self, *_: Any) -> Any:
            raise RuntimeError("down")

        extract = cross_read = search = _fail

    result = await run_screening(ScreeningCase(parts={step: Broken()}))
    assert result.decision.reasons == ("R8_EVIDENCE_ERROR",)


# --- Versions ------------------------------------------------------------------------------------


class Versions(StubDecisionModel):
    """Reports the given model versions in turn, as a provider mid-rollout would."""

    def __init__(self, *versions: str) -> None:
        super().__init__()
        self._versions = list(versions)

    async def decide(self, state: dict[str, Any], questions: list[Question]) -> Result:
        result = await super().decide(state, questions)
        return Result(result.provider, self._versions.pop(0), result.answers, result.failed)


@pytest.mark.parametrize(
    "versions",
    [
        ("stub-2.0.0", "stub-2.0.0"),
        ("stub-1.0.0", "stub-2.0.0"),
        ("", ""),
        pytest.param(("", "stub-1.0.0"), marks=known_defect("VS-14"), id="one-unnamed"),
    ],
)
async def test_unexpected_model_version_stops_auto_pass(versions: tuple[str, str]) -> None:
    question = QuestionnaireItem("q-1", "Do you encrypt data?", "Yes, at rest.")
    result = await run_screening(
        ScreeningCase(model=Versions(*versions), questionnaire=(question,))
    )
    assert result.decision.reasons == ("R14_AUTO_PASS_OFF",)


def test_every_provider_satisfies_the_model_interface() -> None:
    for provider, model_id in PROVIDERS.items():
        assert isinstance(build_decision_model(provider=provider, model_id=model_id), DecisionModel)
