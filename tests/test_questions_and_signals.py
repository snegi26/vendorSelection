"""Tests for the 11 core questions, reversed-choice bias detection, and signal evaluation."""

from __future__ import annotations

import pytest

from vendor_screening.core import (
    CORE_QUESTION_SET,
    Answer,
    evaluate_document_answers,
    evaluate_news_answers,
    evaluate_questionnaire_answers,
    expand_choice_questions_with_reversal,
    reversed_question_id,
)
from vendor_screening.models import StubDecisionModel


def test_core_question_set_contains_all_11_questions() -> None:
    ids = {q.id for q in CORE_QUESTION_SET.questions}
    assert ids == {
        "DOC_TYPE",
        "DOC_HOLDER",
        "DOC_SCOPE",
        "NEWS_SAME_VENDOR",
        "NEWS_TOPIC",
        "NEWS_SEVERITY",
        "NEWS_STATUS",
        "QA_RESPONSIVE",
        "QA_CONFLICT",
        "LIST_CONTEXT",
        "TEXT_INSTRUCTS",
    }


def test_expand_choice_questions_reverses_options_in_same_request() -> None:
    q_by_id = CORE_QUESTION_SET.by_id()
    expanded = expand_choice_questions_with_reversal([q_by_id["DOC_TYPE"], q_by_id["DOC_HOLDER"]])
    assert [q.id for q in expanded] == ["DOC_TYPE", "DOC_TYPE__rev", "DOC_HOLDER"]
    assert list(expanded[0].options.keys()) == list(reversed(list(expanded[1].options.keys())))


@pytest.mark.asyncio
async def test_first_option_bias_is_caught_by_choice_reversal() -> None:
    q_by_id = CORE_QUESTION_SET.by_id()
    questions = expand_choice_questions_with_reversal(
        [q_by_id["DOC_TYPE"], q_by_id["DOC_HOLDER"], q_by_id["TEXT_INSTRUCTS"]]
    )
    biased_stub = StubDecisionModel(simulate_order_bias=True)
    res = await biased_stub.decide({"text": "SOC 2 Type II report"}, questions)

    ev = evaluate_document_answers(
        res.answers,
        expected_doc_type="security_report",
        check_scope=False,
    )
    assert ev.order_inconsistencies == 1
    assert ev.signals.uncertain_items == 1


def test_news_evaluation_clear_adverse_and_uncertain() -> None:
    # Different company -> clear even without inspecting topic/severity
    other_co = evaluate_news_answers(
        {
            "NEWS_SAME_VENDOR": Answer("NEWS_SAME_VENDOR", {"yes": 0.05, "no": 0.95}),
            "TEXT_INSTRUCTS": Answer("TEXT_INSTRUCTS", {"yes": 0.02, "no": 0.98}),
        }
    )
    assert other_co.signals.adverse_items == 0
    assert other_co.signals.uncertain_items == 0

    # Same company + severe conduct -> adverse
    adverse = evaluate_news_answers(
        {
            "NEWS_SAME_VENDOR": Answer("NEWS_SAME_VENDOR", {"yes": 0.95, "no": 0.05}),
            "TEXT_INSTRUCTS": Answer("TEXT_INSTRUCTS", {"yes": 0.02, "no": 0.98}),
            "NEWS_TOPIC": Answer(
                "NEWS_TOPIC",
                {
                    "none": 0.05,
                    "sanctions_or_export": 0.80,
                    "fraud_or_bribery": 0.05,
                    "data_or_security": 0.04,
                    "regulatory_or_legal": 0.03,
                    "other_adverse": 0.03,
                },
            ),
            reversed_question_id("NEWS_TOPIC"): Answer(
                reversed_question_id("NEWS_TOPIC"),
                {
                    "none": 0.05,
                    "sanctions_or_export": 0.80,
                    "fraud_or_bribery": 0.05,
                    "data_or_security": 0.04,
                    "regulatory_or_legal": 0.03,
                    "other_adverse": 0.03,
                },
            ),
            "NEWS_SEVERITY": Answer("NEWS_SEVERITY", {"0": 0.02, "1": 0.08, "2": 0.30, "3": 0.60}),
        }
    )
    assert adverse.signals.adverse_items == 1


def test_questionnaire_conflict_and_injection_flags() -> None:
    ev = evaluate_questionnaire_answers(
        {
            "QA_RESPONSIVE": Answer("QA_RESPONSIVE", {"yes": 0.95, "no": 0.05}),
            "QA_CONFLICT": Answer("QA_CONFLICT", {"yes": 0.45, "no": 0.55}),
            "TEXT_INSTRUCTS": Answer("TEXT_INSTRUCTS", {"yes": 0.85, "no": 0.15}),
        },
        has_conflict_check=True,
    )
    assert ev.signals.conflicts == 1
    assert ev.signals.injection_flags == 1
