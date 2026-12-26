"""Business-critical invariants, checked over generated inputs rather than single examples."""

from __future__ import annotations

import math
from dataclasses import fields, replace
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from support import ScreeningCase, make_document, make_vendor, run_screening
from vendor_screening.core import (
    CORE_QUESTIONS,
    DEFAULT_THRESHOLDS,
    Answer,
    CalibrationProfile,
    Capabilities,
    EvaluationGates,
    Facts,
    Outcome,
    Question,
    Result,
    Signals,
    auto_pass_allowed,
    evaluate_document_answers,
    evaluate_news_answers,
    evaluate_policy,
    evaluate_questionnaire_answers,
    expand_choice_questions_with_reversal,
    validate_answer_probabilities,
)
from vendor_screening.evidence import (
    LocalSanctionsMatcher,
    OwnerRecord,
    SanctionsEntry,
)
from vendor_screening.models import StubDecisionModel

counts = st.integers(min_value=0, max_value=3)
any_facts = st.builds(
    Facts,
    confirmed_list_match=st.booleans(),
    listed_ownership_pct=st.floats(0, 100),
    open_list_candidates=counts,
    ownership_complete=st.booleans(),
    missing_documents=counts,
    expired_documents=counts,
    registry_verified=st.booleans(),
    evidence_errors=counts,
    risk_tier=st.sampled_from(["low", "medium", "high", "unknown"]),
    sanctions_list_fresh=st.booleans(),
    pack_review_reasons=st.lists(st.sampled_from(["PACK_A", "PACK_B"]), max_size=2).map(tuple),
)
any_signals = st.builds(
    Signals,
    adverse_items=counts,
    conflicts=counts,
    injection_flags=counts,
    uncertain_items=counts,
)
CLEAN_FACTS = Facts(ownership_complete=True, registry_verified=True, risk_tier="low")


@st.composite
def distributions(draw: st.DrawFn, question: Question) -> Answer:
    keys = sorted(question.expected_keys())
    weights = [draw(st.integers(0, 100)) for _ in keys]
    total = sum(weights) or 1
    if not sum(weights):
        weights[0] = 1
    return Answer(question.id, {k: w / total for k, w in zip(keys, weights, strict=True)})


@st.composite
def any_answers(draw: st.DrawFn) -> dict[str, Answer]:
    """Any subset of answers a model could give, each with any distribution."""
    answers = {}
    for question in expand_choice_questions_with_reversal(CORE_QUESTIONS):
        if draw(st.booleans()):
            answers[question.id] = draw(distributions(question))
    return answers


# --- Models cannot override deterministic controls -----------------------------------------


@given(any_facts, any_signals, st.booleans())
def test_block_depends_only_on_list_match_or_ownership(f: Facts, s: Signals, auto: bool) -> None:
    must_block = f.confirmed_list_match or f.listed_ownership_pct >= 50
    assert (evaluate_policy(f, s, auto).outcome == Outcome.BLOCK) is must_block


@given(any_facts, any_signals)
def test_pass_requires_every_fact_and_signal_to_be_clean(f: Facts, s: Signals) -> None:
    if evaluate_policy(f, s, True).outcome == Outcome.PASS:
        assert s == Signals()
        assert replace(f, sanctions_list_fresh=True) == CLEAN_FACTS
        assert f.sanctions_list_fresh


@given(any_facts, any_signals)
def test_nothing_passes_without_auto_pass(f: Facts, s: Signals) -> None:
    assert evaluate_policy(f, s, False).outcome != Outcome.PASS


@given(any_facts, any_signals, any_signals, st.booleans())
def test_more_doubt_never_improves_the_outcome(
    f: Facts, s: Signals, extra: Signals, auto: bool
) -> None:
    worse = Signals(
        **{x.name: getattr(s, x.name) + getattr(extra, x.name) for x in fields(Signals)}
    )
    severity = {Outcome.PASS: 0, Outcome.REVIEW: 1, Outcome.BLOCK: 2}
    before, after = evaluate_policy(f, s, auto), evaluate_policy(f, worse, auto)
    assert severity[after.outcome] >= severity[before.outcome]
    assert set(before.reasons) - {"R15_ALL_CLEAR"} <= set(after.reasons)


@given(any_facts, any_signals, st.booleans())
def test_same_inputs_give_the_same_decision_with_reasons(f: Facts, s: Signals, auto: bool) -> None:
    decision = evaluate_policy(f, s, auto)
    assert decision == evaluate_policy(f, s, auto)
    assert decision.reasons
    assert decision.policy_version


@given(any_answers())
async def test_no_model_answer_can_clear_a_sanctions_match(answers: dict[str, Answer]) -> None:
    def respond(_: Any, q: Question) -> Any:
        return answers[q.id].probabilities if q.id in answers else None

    entry = SanctionsEntry("Example Hosting", "CA_SEMA")
    result = await run_screening(
        ScreeningCase(sanctions=(entry,), model=StubDecisionModel(override_fn=respond))
    )
    assert result.decision.outcome == Outcome.REVIEW
    assert "R3_OPEN_LIST_CANDIDATE" in result.decision.reasons


@given(any_answers())
async def test_no_model_answer_can_block_a_vendor(answers: dict[str, Answer]) -> None:
    def respond(_: Any, q: Question) -> Any:
        return answers[q.id].probabilities if q.id in answers else None

    result = await run_screening(ScreeningCase(model=StubDecisionModel(override_fn=respond)))
    assert result.decision.outcome != Outcome.BLOCK


# --- Missing or doubtful evidence never counts as clear --------------------------------------


@given(any_answers())
def test_document_is_clear_only_when_every_answer_meets_its_threshold(
    answers: dict[str, Answer],
) -> None:
    result = evaluate_document_answers(
        answers, expected_doc_type="security_report", check_scope=True
    )
    if result.signals == Signals() and not result.missing_document_flags:
        limits = DEFAULT_THRESHOLDS
        for qid in ("DOC_HOLDER", "DOC_SCOPE"):
            assert answers[qid].probabilities["yes"] >= limits[qid]["clear_min"]
        for qid in ("DOC_TYPE", "DOC_TYPE__rev"):
            assert answers[qid].probabilities["security_report"] >= limits["DOC_TYPE"]["clear_min"]
        assert (
            answers["TEXT_INSTRUCTS"].probabilities["yes"] <= limits["TEXT_INSTRUCTS"]["clear_max"]
        )


@given(any_answers())
def test_news_is_clear_only_for_another_company_or_a_harmless_story(
    answers: dict[str, Answer],
) -> None:
    if evaluate_news_answers(answers).signals != Signals():
        return
    if answers["NEWS_SAME_VENDOR"].probabilities["yes"] <= 0.1:
        return
    severity = answers["NEWS_SEVERITY"].probabilities
    assert severity["2"] + severity["3"] <= 0.1
    assert answers["NEWS_TOPIC"].probabilities["none"] >= 0.8
    assert answers["NEWS_TOPIC__rev"].probabilities["none"] >= 0.8


@given(any_answers())
def test_questionnaire_is_clear_only_when_responsive_and_uncontradicted(
    answers: dict[str, Answer],
) -> None:
    if evaluate_questionnaire_answers(answers, has_conflict_check=True).signals == Signals():
        assert answers["QA_RESPONSIVE"].probabilities["yes"] >= 0.9
        assert answers["QA_CONFLICT"].probabilities["yes"] <= 0.1


@pytest.mark.parametrize("question", CORE_QUESTIONS, ids=lambda q: q.id)
@given(raw=st.dictionaries(st.text(max_size=8), st.floats() | st.text(max_size=3) | st.none()))
def test_malformed_probabilities_are_rejected_not_repaired(
    question: Question, raw: dict[str, Any]
) -> None:
    answer, error = validate_answer_probabilities(question, raw)
    assert (answer is None) != (error is None)
    if answer is not None:
        assert set(answer.probabilities) == question.expected_keys()
        assert math.isclose(sum(answer.probabilities.values()), 1, abs_tol=0.02)


# --- Confidence is not trusted without validation -------------------------------------------


@given(
    st.fixed_dictionaries(
        {
            "provider": st.sampled_from(["jev", "other"]),
            "model_version": st.sampled_from(["m-1", "m-2", ""]),
            "language": st.sampled_from(["en", "fr"]),
            "question_set_hash": st.sampled_from(["h", "x", None]),
            "questions_per_request": st.sampled_from([6, 7, None]),
            "approved_by": st.sampled_from(["owner", "engineer", None, " "]),
            "evaluation_gates": st.sampled_from(
                [
                    None,
                    EvaluationGates(300, 0, 1, 0),
                    EvaluationGates(299, 0, 1, 0),
                    EvaluationGates(300, 1, 1, 0),
                    EvaluationGates(300, 0, 0, 0),
                    EvaluationGates(300, 0, 1, 1),
                ]
            ),
        }
    )
)
def test_exactly_one_calibration_profile_shape_allows_auto_pass(changes: dict[str, Any]) -> None:
    good = {
        "provider": "jev",
        "model_version": "m-1",
        "language": "en",
        "question_set_hash": "h",
        "questions_per_request": 6,
        "approved_by": "owner",
        "evaluation_gates": EvaluationGates(300, 0, 1, 0),
    }
    profile = CalibrationProfile(
        profile_id="p", question_set="qs", created_by="engineer", **changes
    )
    allowed = auto_pass_allowed(
        profile,
        Result("jev", "m-1", {}),
        "qs",
        "en",
        question_set_hash="h",
        questions_per_request=6,
        capabilities=Capabilities(),
    )
    assert allowed is (changes == good)


# --- Decisions are stable when nothing relevant changes --------------------------------------


@given(st.permutations([("Ann A", 50.0), ("Bob B", 30.0), ("Cy C", 20.0)]))
async def test_owner_order_does_not_matter(owners: list[tuple[str, float]]) -> None:
    vendor = make_vendor(owners=tuple(OwnerRecord(n, p) for n, p in owners))
    listed = (SanctionsEntry("Bob B", "CA_SEMA", "individual"),)
    result = await run_screening(ScreeningCase(vendor=vendor, sanctions=listed))
    assert result.decision.reasons == ("R4_LISTED_MINORITY_OWNER",)


@given(st.permutations(["security_report", "insurance_certificate", "quality_certificate"]))
async def test_document_order_does_not_matter(kinds: list[str]) -> None:
    result = await run_screening(
        ScreeningCase(documents=[make_document(kind=kind) for kind in kinds])
    )
    assert result.decision.outcome == Outcome.PASS


@pytest.mark.parametrize(
    "legal_name",
    ["EXAMPLE HOSTING LTD.", "Example Hosting Limited", "Example  Hosting, Ltd", "example hosting"],
)
async def test_name_formatting_does_not_hide_a_listed_company(legal_name: str) -> None:
    entry = SanctionsEntry("Example Hosting Ltd.", "CA_SEMA")
    result = await run_screening(
        ScreeningCase(vendor=make_vendor(legal_name=legal_name), sanctions=(entry,))
    )
    assert result.decision.reasons == ("R3_OPEN_LIST_CANDIDATE",)


@given(st.floats(0, 100, exclude_min=True))
async def test_ownership_threshold_is_exact(stake: float) -> None:
    owners = (OwnerRecord("John Bad", stake), OwnerRecord("Jane Owner", 100 - stake))
    entry = SanctionsEntry("John Bad", "CA_SEMA", "individual")
    result = await run_screening(
        ScreeningCase(vendor=make_vendor(owners=owners), sanctions=(entry,))
    )
    expected = Outcome.BLOCK if stake >= 50 else Outcome.REVIEW
    assert result.decision.outcome == expected


async def test_any_listed_stake_is_reviewed_however_small() -> None:
    owners = (OwnerRecord("John Bad", 0.00001), OwnerRecord("Jane Owner", 99.99999))
    entry = SanctionsEntry("John Bad", "CA_SEMA", "individual")
    result = await run_screening(
        ScreeningCase(vendor=make_vendor(owners=owners), sanctions=(entry,))
    )
    assert result.decision.outcome == Outcome.REVIEW


async def test_listed_stakes_are_summed_exactly() -> None:
    """16.7 + 33.3 must reach 50, although their floating-point sum depends on order."""
    stakes = {"A Bad": 16.7, "B Bad": 33.3, "Jane Owner": 50.0}
    entries = tuple(SanctionsEntry(n, "CA_SEMA", "individual") for n in ("A Bad", "B Bad"))
    vendor = make_vendor(owners=tuple(OwnerRecord(n, pct) for n, pct in stakes.items()))
    result = await run_screening(ScreeningCase(vendor=vendor, sanctions=entries))
    assert result.decision.reasons == ("R2_LISTED_OWNERSHIP",)


@given(st.text(max_size=20), st.text(max_size=20))
async def test_any_text_can_be_screened_as_a_name(vendor_name: str, listed: str) -> None:
    """Unusual names must never crash matching, and an unreadable one must not look clean."""
    vendor = make_vendor(legal_name=vendor_name)
    result = await LocalSanctionsMatcher((SanctionsEntry(listed, "CA_SEMA"),)).check(
        vendor, lists=("CA_SEMA",)
    )
    if not any(c.isalnum() for c in vendor_name):
        assert result.open_list_candidates > 0
