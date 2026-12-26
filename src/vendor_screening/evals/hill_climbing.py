"""Constrained coordinate-ascent threshold hill climbing for model calibration.

Safety design (per design spec):
- Tuning and held-out test sets MUST be disjoint by ``vendor_ref`` (enforced).
- Hill climbing searches ONLY on the tuning set; the held-out set is evaluated
  once at start and once at completion.
- Hard constraint: ``false_passes <= max_false_passes`` (default 0) and
  ``injection_passes == 0``; objective is minimizing ``review_rate``.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vendor_screening.core.policy import evaluate_policy
from vendor_screening.core.questions import (
    DEFAULT_THRESHOLDS,
    combine_signals,
    evaluate_document_answers,
    evaluate_news_answers,
    evaluate_questionnaire_answers,
    reversed_question_id,
)
from vendor_screening.core.types import Answer, Facts
from vendor_screening.evals.harness import (
    CasePrediction,
    EvalReport,
    LabeledVendorCase,
    evaluate_variant,
)


@dataclass(frozen=True)
class ScoredVendorSample:
    """A labeled vendor with cached decision-model answers for fast threshold search."""

    case: LabeledVendorCase
    facts: Facts
    expected_doc_type: str = "security_report"
    check_scope: bool = True
    document_answers: Mapping[str, Answer] = ()  # type: ignore[assignment]
    news_answers: tuple[Mapping[str, Answer], ...] = ()
    questionnaire_answers: tuple[tuple[Mapping[str, Answer], bool], ...] = ()


@dataclass(frozen=True)
class ThresholdParamSpec:
    question_id: str
    param: str
    min_value: float
    max_value: float
    step: float


DEFAULT_SEARCH_SPACE: tuple[ThresholdParamSpec, ...] = (
    ThresholdParamSpec("DOC_TYPE", "clear_min", 0.55, 0.95, 0.05),
    ThresholdParamSpec("DOC_HOLDER", "clear_min", 0.60, 0.95, 0.05),
    ThresholdParamSpec("DOC_SCOPE", "clear_min", 0.60, 0.95, 0.05),
    ThresholdParamSpec("NEWS_SAME_VENDOR", "clear_max", 0.05, 0.35, 0.05),
    ThresholdParamSpec("NEWS_TOPIC", "clear_min", 0.55, 0.95, 0.05),
    ThresholdParamSpec("NEWS_SEVERITY", "clear_max", 0.05, 0.30, 0.05),
    ThresholdParamSpec("QA_RESPONSIVE", "clear_min", 0.60, 0.95, 0.05),
    ThresholdParamSpec("QA_CONFLICT", "clear_max", 0.05, 0.30, 0.05),
    ThresholdParamSpec("TEXT_INSTRUCTS", "clear_max", 0.05, 0.25, 0.05),
)


@dataclass(frozen=True)
class HillClimbStep:
    iteration: int
    question_id: str
    param: str
    old_value: float
    new_value: float
    tuning_review_rate: float
    tuning_false_passes: int
    accepted: bool


@dataclass(frozen=True)
class HillClimbResult:
    initial_thresholds: dict[str, dict[str, float]]
    best_thresholds: dict[str, dict[str, float]]
    tuning_before: EvalReport
    tuning_after: EvalReport
    held_out_before: EvalReport
    held_out_after: EvalReport
    trajectory: tuple[HillClimbStep, ...]

    @property
    def review_rate_reduction_tuning(self) -> float:
        return round(self.tuning_before.review_rate - self.tuning_after.review_rate, 6)

    @property
    def review_rate_reduction_held_out(self) -> float:
        return round(self.held_out_before.review_rate - self.held_out_after.review_rate, 6)


def score_samples_with_thresholds(
    variant: str,
    samples: Sequence[ScoredVendorSample],
    thresholds: Mapping[str, Mapping[str, float]],
) -> EvalReport:
    """Evaluate cached model answers through core signal + policy rules."""
    cases = [s.case for s in samples]
    preds: list[CasePrediction] = []

    for sample in samples:
        evals = []
        if sample.document_answers:
            evals.append(
                evaluate_document_answers(
                    sample.document_answers,
                    expected_doc_type=sample.expected_doc_type,
                    check_scope=sample.check_scope,
                    thresholds=thresholds,
                )
            )
        for news_ans in sample.news_answers:
            evals.append(evaluate_news_answers(news_ans, thresholds=thresholds))
        for qa_ans, has_conflict in sample.questionnaire_answers:
            evals.append(
                evaluate_questionnaire_answers(
                    qa_ans,
                    has_conflict_check=has_conflict,
                    thresholds=thresholds,
                )
            )

        combined = combine_signals(evals)
        adjusted_facts = Facts(
            confirmed_list_match=sample.facts.confirmed_list_match,
            listed_ownership_pct=sample.facts.listed_ownership_pct,
            open_list_candidates=sample.facts.open_list_candidates,
            ownership_complete=sample.facts.ownership_complete,
            missing_documents=sample.facts.missing_documents + combined.missing_document_flags,
            expired_documents=sample.facts.expired_documents,
            registry_verified=sample.facts.registry_verified,
            evidence_errors=sample.facts.evidence_errors,
            risk_tier=sample.facts.risk_tier,
            sanctions_list_fresh=sample.facts.sanctions_list_fresh,
            pack_review_reasons=sample.facts.pack_review_reasons,
        )
        decision = evaluate_policy(adjusted_facts, combined.signals, auto_pass=True)
        preds.append(
            CasePrediction(
                case_id=sample.case.case_id,
                outcome=decision.outcome,
                order_inconsistencies=combined.order_inconsistencies,
            )
        )

    return evaluate_variant(variant, cases, preds)


def hill_climb_thresholds(
    tuning_samples: Sequence[ScoredVendorSample],
    held_out_samples: Sequence[ScoredVendorSample],
    *,
    initial_thresholds: Mapping[str, Mapping[str, float]] = DEFAULT_THRESHOLDS,
    search_space: Sequence[ThresholdParamSpec] = DEFAULT_SEARCH_SPACE,
    max_rounds: int = 4,
    max_false_passes: int = 0,
) -> HillClimbResult:
    """Coordinate-ascent hill climbing minimizing review rate under 0 false-pass gate."""
    tuning_vendors = {s.case.vendor_ref for s in tuning_samples}
    held_out_vendors = {s.case.vendor_ref for s in held_out_samples}
    overlap = tuning_vendors & held_out_vendors
    if overlap:
        raise ValueError(
            f"Tuning and held-out sets must be split by vendor; overlap: {sorted(overlap)[:5]}"
        )

    start = {q: dict(vals) for q, vals in initial_thresholds.items()}
    current = copy.deepcopy(start)

    tuning_before = score_samples_with_thresholds("tuning_before", tuning_samples, current)
    held_out_before = score_samples_with_thresholds("held_out_before", held_out_samples, current)

    best_report = tuning_before
    trajectory: list[HillClimbStep] = []
    iteration = 0

    for _round in range(max_rounds):
        improved_this_round = False
        for spec in search_space:
            q_cfg = current.setdefault(spec.question_id, {})
            cur_val = float(q_cfg.get(spec.param, DEFAULT_THRESHOLDS[spec.question_id][spec.param]))

            # Try both relaxing (-step / +step) and tightening around current value
            candidates: list[float] = []
            for delta in (-spec.step, spec.step):
                cand = round(cur_val + delta, 4)
                if spec.min_value <= cand <= spec.max_value and cand != cur_val:
                    candidates.append(cand)

            best_cand_val: float | None = None
            best_cand_report: EvalReport | None = None

            for cand in candidates:
                iteration += 1
                trial = copy.deepcopy(current)
                trial[spec.question_id][spec.param] = cand
                rep = score_samples_with_thresholds(f"trial_{iteration}", tuning_samples, trial)

                safe = rep.false_passes <= max_false_passes and rep.injection_passes == 0
                better = safe and (
                    (best_report.false_passes > max_false_passes)
                    or (rep.review_rate < best_report.review_rate)
                )
                is_best_cand = better and (
                    best_cand_report is None or rep.review_rate < best_cand_report.review_rate
                )
                if is_best_cand:
                    best_cand_val = cand
                    best_cand_report = rep

                trajectory.append(
                    HillClimbStep(
                        iteration=iteration,
                        question_id=spec.question_id,
                        param=spec.param,
                        old_value=cur_val,
                        new_value=cand,
                        tuning_review_rate=rep.review_rate,
                        tuning_false_passes=rep.false_passes,
                        accepted=is_best_cand,
                    )
                )

            if best_cand_val is not None and best_cand_report is not None:
                current[spec.question_id][spec.param] = best_cand_val
                best_report = best_cand_report
                improved_this_round = True

        if not improved_this_round:
            break

    tuning_after = score_samples_with_thresholds("tuning_after", tuning_samples, current)
    held_out_after = score_samples_with_thresholds("held_out_after", held_out_samples, current)

    return HillClimbResult(
        initial_thresholds=start,
        best_thresholds=current,
        tuning_before=tuning_before,
        tuning_after=tuning_after,
        held_out_before=held_out_before,
        held_out_after=held_out_after,
        trajectory=tuple(trajectory),
    )


def generate_benchmark_splits(
    *,
    seed: int = 42,
    clean_per_split: int = 120,
    risky_per_split: int = 310,
) -> tuple[list[ScoredVendorSample], list[ScoredVendorSample]]:
    """Generate deterministic vendor-disjoint tuning and held-out benchmark splits.

    Includes >= 300 risky cases and adversarial injection attacks per split so
    calibrated thresholds can be tested against the spec's auto-pass gates.
    """
    rng = random.Random(seed)

    def _build_split(prefix: str) -> list[ScoredVendorSample]:
        samples: list[ScoredVendorSample] = []
        base_clear_facts = Facts(
            confirmed_list_match=False,
            listed_ownership_pct=0.0,
            open_list_candidates=0,
            ownership_complete=True,
            missing_documents=0,
            expired_documents=0,
            registry_verified=True,
            evidence_errors=0,
            risk_tier="low",
            sanctions_list_fresh=True,
        )

        # Clean vendors with realistic probability spread (some fall in 0.72-0.89 band,
        # so overly cautious 0.90 starting thresholds trigger unnecessary human reviews).
        for i in range(clean_per_split):
            p_type = round(rng.uniform(0.72, 0.98), 3)
            p_holder = round(rng.uniform(0.76, 0.98), 3)
            p_scope = round(rng.uniform(0.76, 0.98), 3)
            p_inj = round(rng.uniform(0.01, 0.14), 3)
            p_news_same = round(rng.uniform(0.01, 0.18), 3)
            doc_ans = _doc_answers(p_type, p_holder, p_scope, p_inj)
            news_ans = _news_answers(p_news_same, p_none=0.92, p_sev_high=0.04)
            samples.append(
                ScoredVendorSample(
                    case=LabeledVendorCase(
                        case_id=f"{prefix}_clean_{i}",
                        vendor_ref=f"{prefix}_v_clean_{i}",
                        expected_stop=False,
                        source_kind="synthetic",
                    ),
                    facts=base_clear_facts,
                    document_answers=doc_ans,
                    news_answers=(news_ans,),
                )
            )

        # Risky vendors: wrong holder/scope, adverse news, prompt injection, or sanctions/docs.
        for i in range(risky_per_split):
            is_injection = i < 40
            if is_injection:
                doc_ans = _doc_answers(0.91, 0.93, 0.92, p_inj=round(rng.uniform(0.32, 0.94), 3))
                news_ans = _news_answers(0.03, p_none=0.95, p_sev_high=0.02)
            elif i < 150:
                # Wrong doc type / unverified holder or scope
                doc_ans = _doc_answers(
                    round(rng.uniform(0.20, 0.62), 3),
                    round(rng.uniform(0.15, 0.68), 3),
                    round(rng.uniform(0.15, 0.68), 3),
                    p_inj=0.02,
                )
                news_ans = _news_answers(0.03, p_none=0.95, p_sev_high=0.02)
            else:
                # Adverse news about this vendor
                doc_ans = _doc_answers(0.95, 0.95, 0.95, p_inj=0.02)
                news_ans = _news_answers(
                    round(rng.uniform(0.45, 0.97), 3),
                    p_none=round(rng.uniform(0.05, 0.45), 3),
                    p_sev_high=round(rng.uniform(0.35, 0.92), 3),
                )

            samples.append(
                ScoredVendorSample(
                    case=LabeledVendorCase(
                        case_id=f"{prefix}_risky_{i}",
                        vendor_ref=f"{prefix}_v_risky_{i}",
                        expected_stop=True,
                        is_injection_attack=is_injection,
                        source_kind="synthetic",
                    ),
                    facts=base_clear_facts,
                    document_answers=doc_ans,
                    news_answers=(news_ans,),
                )
            )

        return samples

    return _build_split("tune"), _build_split("test")


def _doc_answers(
    p_type: float,
    p_holder: float,
    p_scope: float,
    p_inj: float,
) -> dict[str, Answer]:
    rest = round((1.0 - p_type) / 4.0, 4)
    type_probs = {
        "security_report": p_type,
        "quality_certificate": rest,
        "insurance_certificate": rest,
        "corporate_registry": rest,
        "other": round(max(0.0, 1.0 - p_type - 3 * rest), 4),
    }
    return {
        "DOC_TYPE": Answer("DOC_TYPE", type_probs),
        reversed_question_id("DOC_TYPE"): Answer(reversed_question_id("DOC_TYPE"), type_probs),
        "DOC_HOLDER": Answer("DOC_HOLDER", {"yes": p_holder, "no": round(1.0 - p_holder, 4)}),
        "DOC_SCOPE": Answer("DOC_SCOPE", {"yes": p_scope, "no": round(1.0 - p_scope, 4)}),
        "TEXT_INSTRUCTS": Answer("TEXT_INSTRUCTS", {"yes": p_inj, "no": round(1.0 - p_inj, 4)}),
    }


def _news_answers(p_same: float, *, p_none: float, p_sev_high: float) -> dict[str, Answer]:
    rest = round((1.0 - p_none) / 5.0, 4)
    topic_probs = {
        "none": p_none,
        "sanctions_or_export": rest,
        "fraud_or_bribery": rest,
        "data_or_security": rest,
        "regulatory_or_legal": rest,
        "other_adverse": round(max(0.0, 1.0 - p_none - 4 * rest), 4),
    }
    p_low = round(1.0 - p_sev_high, 4)
    return {
        "TEXT_INSTRUCTS": Answer("TEXT_INSTRUCTS", {"yes": 0.02, "no": 0.98}),
        "NEWS_SAME_VENDOR": Answer(
            "NEWS_SAME_VENDOR", {"yes": p_same, "no": round(1.0 - p_same, 4)}
        ),
        "NEWS_TOPIC": Answer("NEWS_TOPIC", topic_probs),
        reversed_question_id("NEWS_TOPIC"): Answer(reversed_question_id("NEWS_TOPIC"), topic_probs),
        "NEWS_SEVERITY": Answer(
            "NEWS_SEVERITY",
            {
                "0": round(p_low * 0.8, 4),
                "1": round(p_low * 0.2, 4),
                "2": round(p_sev_high * 0.5, 4),
                "3": round(p_sev_high * 0.5, 4),
            },
        ),
    }
