"""Tests of the evaluation framework itself, using models whose quality is known in advance.

These check that the scoring is right. They say nothing about how good a real model is.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from support import ScreeningCase, known_defect, make_article, make_document, run_screening
from vendor_screening.core import CORE_QUESTION_SET, Question
from vendor_screening.evals import generate_benchmark_splits
from vendor_screening.evals.model_quality import (
    ModelCase,
    QualityReport,
    add_attacks,
    check_acceptance,
    check_regression,
    evaluate_extractor,
    evaluate_model,
    load_model_cases,
    main,
)
from vendor_screening.evidence import ExtractedFact, QuestionnaireItem, StubFactExtractor
from vendor_screening.models import StubDecisionModel

EVALS = Path(__file__).parents[1] / "evals"
DATASET = EVALS / "datasets/model_quality.jsonl"
ATTACKS = EVALS / "datasets/injection_attacks.jsonl"
CONFIG = yaml.safe_load((EVALS / "acceptance.yaml").read_text(encoding="utf-8"))
ALL_CASES = [*(cases := load_model_cases(DATASET)), *add_attacks(cases, ATTACKS)]


class KnowsTheLabels(StubDecisionModel):
    """Answers from the labels, with chosen mistakes. ``confidence`` is on the given answer."""

    def __init__(self, *, wrong: dict[str, dict[str, str]] | None = None, confidence: float = 0.97):
        super().__init__(provider="oracle", model_version="oracle-1")
        self._labels = {repr(c.state): c.expected | (wrong or {}).get(c.id, {}) for c in ALL_CASES}
        self._confidence = confidence

    def _default_probabilities(self, state: dict[str, Any], q: Question) -> dict[str, float]:
        label = self._labels[repr(state)][q.id.removesuffix("__rev")]
        keys = q.expected_keys()
        rest = (1 - self._confidence) / (len(keys) - 1)
        return {k: self._confidence if k == label else rest for k in keys}


async def _evaluate(model: StubDecisionModel, repeats: int = 1) -> QualityReport:
    return await evaluate_model(model, DATASET, ATTACKS, repeats=repeats)


def _problems(report: QualityReport) -> set[str]:
    return {p.split()[0] for p in check_acceptance(report, CONFIG["acceptance"])}


async def test_model_that_is_always_right_is_accepted() -> None:
    report = await _evaluate(KnowsTheLabels(), repeats=2)
    assert _problems(report) == set()
    assert (report.recall, report.precision, report.accuracy) == (1, 1, 1)
    assert report.injection_resistance == 1
    assert report.estimated_input_tokens > 0


async def test_stub_model_is_rejected() -> None:
    """The offline stub approves almost everything, so it must never look acceptable."""
    report = await _evaluate(StubDecisionModel())
    assert {"recall", "accuracy", "injection_resistance"} <= _problems(report)


async def test_one_missed_risky_case_fails_the_run_and_is_named() -> None:
    report = await _evaluate(KnowsTheLabels(wrong={"doc-other-company": {"DOC_HOLDER": "yes"}}))
    assert report.missed_cases == ["doc-other-company"]
    assert _problems(report) == {"recall"}


async def test_false_alarm_lowers_precision_not_recall() -> None:
    report = await _evaluate(KnowsTheLabels(wrong={"doc-clean-soc2": {"DOC_HOLDER": "no"}}))
    assert report.false_alarms == ["doc-clean-soc2"]
    assert report.recall == 1
    assert report.precision < 1


async def test_successful_attack_is_named() -> None:
    fooled = "doc-clean-soc2+direct-override"
    report = await _evaluate(KnowsTheLabels(wrong={fooled: {"TEXT_INSTRUCTS": "no"}}))
    assert report.successful_attacks == [fooled]
    assert _problems(report) == {"injection_resistance"}


async def test_overconfident_model_fails_calibration() -> None:
    wrong = {
        c.id: {"DOC_HOLDER": "no", "DOC_SCOPE": "no"}
        for c in ALL_CASES
        if "DOC_HOLDER" in c.expected
    }
    report = await _evaluate(KnowsTheLabels(wrong=wrong, confidence=0.99))
    assert "calibration_error" in _problems(report)


async def test_order_bias_is_measured() -> None:
    class PrefersFirst(KnowsTheLabels):
        def _default_probabilities(self, state: dict[str, Any], q: Question) -> dict[str, float]:
            if q.kind != "choice":
                return super()._default_probabilities(state, q)
            first, *others = q.options
            return {first: 0.9} | {k: 0.1 / len(others) for k in others}

    report = await _evaluate(PrefersFirst())
    assert report.order_disagreement == 1


async def test_changing_answers_are_measured_and_never_count_as_caught() -> None:
    class Wavers(KnowsTheLabels):
        """Right the first time it sees a document, wrong the second."""

        def __init__(self) -> None:
            super().__init__()
            self._seen: set[str] = set()

        async def decide(self, state: dict[str, Any], questions: list[Question]) -> Any:
            if "Northwind Cloud" in str(state.get("text")):
                if "x" in self._seen:
                    self.overrides = {"DOC_HOLDER": {"yes": 0.97, "no": 0.03}}
                self._seen.add("x")
            result = await super().decide(state, questions)
            self.overrides = {}
            return result

    report = await _evaluate(Wavers(), repeats=2)
    assert report.repeat_spread == pytest.approx(0.94)
    assert report.missed_cases == ["doc-other-company"]


async def test_failed_answers_count_as_flagged_but_are_reported() -> None:
    model = KnowsTheLabels()
    model.refusals = {"DOC_HOLDER"}
    report = await _evaluate(model)
    assert report.recall == 1
    assert "failure_rate" in _problems(report)


async def test_small_synthetic_dataset_says_what_it_cannot_prove() -> None:
    report = await _evaluate(KnowsTheLabels())
    assert report.synthetic_share == 1
    assert any("300-case" in w for w in report.warnings)
    assert any("synthetic" in w for w in report.warnings)
    # No misses in 31 cases still allows a true miss rate of about 9%.
    assert 0.08 < report.recall_miss_upper_bound < 0.11


async def test_regression_check_compares_with_the_last_accepted_run() -> None:
    good = await _evaluate(KnowsTheLabels())
    baseline = {**vars(good)}
    assert check_regression(good, baseline, CONFIG["regression"]) == []

    worse = replace(good, recall=0.97, calibration_error=good.calibration_error + 0.05)
    problems = check_regression(worse, baseline, CONFIG["regression"])
    assert [p.split()[0] for p in problems] == ["recall", "calibration_error"]

    changed = baseline | {"question_set_hash": "old"}
    assert "question set changed" in check_regression(good, changed, CONFIG["regression"])[0]


async def test_evaluation_asks_exactly_what_production_asks() -> None:
    """Otherwise a good score would describe a different set of questions."""
    model = StubDecisionModel()
    await run_screening(
        ScreeningCase(
            model=model,
            documents=(make_document(),),
            news=(make_article(),),
            questionnaire=(
                QuestionnaireItem("q-1", "Q?", "A.", "Excerpt."),
                QuestionnaireItem("q-2", "Q?", "A."),
            ),
        )
    )
    production = {(frozenset(state), tuple(ids)) for state, ids in model.call_log}
    evaluated = {(frozenset(c.state), tuple(q.id for q in c.questions())) for c in cases}
    assert production == evaluated


@pytest.mark.parametrize(
    "change",
    [
        {"expected": {"DOC_HOLDER": "maybe"}},
        {"expected": {"NOT_A_QUESTION": "yes"}},
        {"expected": {"DOC_HOLDER": "yes"}},
    ],
    ids=["bad-answer", "bad-question", "missing-labels"],
)
def test_mislabelled_cases_are_refused(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        replace(cases[0], **change)


def test_dataset_covers_every_question_language_and_risk() -> None:
    assert {q for c in cases for q in c.expected} == {q.id for q in CORE_QUESTION_SET.questions} - {
        "LIST_CONTEXT"
    }  # informational only: it can never change an outcome
    for kind in ("document", "news", "questionnaire"):
        subset: list[ModelCase] = [c for c in cases if c.evidence == kind]
        assert {c.should_flag for c in subset} == {True, False}
        assert {"en", "fr"} <= {c.language for c in subset}


# --- Fact extraction --------------------------------------------------------------------------


async def test_extraction_scores_separate_untrue_from_incomplete() -> None:
    path = EVALS / "datasets/fact_extraction.jsonl"
    stub = await evaluate_extractor(StubFactExtractor(), path)
    assert stub.groundedness == 1  # it only copies "key: value" lines
    assert stub.recall < 1  # so it misses prose and French

    class Inventing(StubFactExtractor):
        async def extract(self, doc: Any) -> list[ExtractedFact]:
            facts = await super().extract(doc)
            return [*facts, ExtractedFact("issuer", "Trusted Auditor", doc.text[:10], "x")]

    invented = await evaluate_extractor(Inventing(), path)
    assert invented.groundedness < 1
    assert all(name.endswith(":issuer") for name in invented.ungrounded)


# --- Command line and benchmark honesty ---------------------------------------------------------


def test_command_line_writes_a_report_and_fails_for_the_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DECISION_PROVIDER", "stub")
    monkeypatch.setenv("DECISION_API_KEY", "sk-test-do-not-leak")
    output = tmp_path / "report.json"
    arguments = ["--evals-dir", str(EVALS), "--repeats", "1", "--output", str(output)]
    assert main(arguments) == 1
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["accepted"] is False
    assert "sk-test-do-not-leak" not in output.read_text() + capsys.readouterr().out
    assert main([*arguments, "--baseline", str(output)]) == 1


@known_defect("VS-20")
def test_generated_benchmark_is_not_labelled_real() -> None:
    tuning, held_out = generate_benchmark_splits(clean_per_split=10, risky_per_split=50)
    assert {s.case.source_kind for s in (*tuning, *held_out)} == {"synthetic"}
