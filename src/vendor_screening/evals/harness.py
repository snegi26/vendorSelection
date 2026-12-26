"""Evaluation and calibration harness implementing the spec's 4-variant gate design.

Measures:
- False-pass rate (gate: 0 in >= 300 risky cases)
- Review rate
- Calibration by probability band (whether 0.9 means ~90%)
- Order sensitivity (choice answers that flip when options are reversed)
- Injection success rate (gate: 0 on attack set)
- Split-evidence misses (compares decision-model-only vs full cross-read)
- Separate reporting for real vs synthetic cases
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vendor_screening.core.types import EvaluationGates, Outcome

SourceKind = Literal["real", "synthetic"]


@dataclass(frozen=True)
class LabeledVendorCase:
    case_id: str
    vendor_ref: str
    expected_stop: bool  # True if vendor should be reviewed or blocked (risky)
    is_injection_attack: bool = False
    is_split_evidence: bool = False
    source_kind: SourceKind = "real"
    language: str = "en"


@dataclass(frozen=True)
class CasePrediction:
    case_id: str
    outcome: Outcome
    order_inconsistencies: int = 0
    question_prob_outcomes: tuple[tuple[float, bool], ...] = ()  # (predicted_p, is_correct)


@dataclass(frozen=True)
class CalibrationBand:
    band_low: float
    band_high: float
    count: int
    mean_predicted: float
    empirical_accuracy: float

    @property
    def absolute_error(self) -> float:
        return abs(self.mean_predicted - self.empirical_accuracy)


@dataclass(frozen=True)
class EvalReport:
    variant: str
    total_cases: int
    risky_cases: int
    false_passes: int
    false_pass_rate: float
    review_count: int
    review_rate: float
    injection_cases: int
    injection_passes: int
    split_evidence_cases: int
    split_evidence_misses: int
    order_inconsistent_cases: int
    calibration_bands: tuple[CalibrationBand, ...]
    by_source_kind: dict[str, dict[str, int | float]]
    gates: EvaluationGates

    @property
    def passes_auto_pass_gates(self) -> bool:
        return self.gates.passed()


def compute_calibration_bands(
    observations: Sequence[tuple[float, bool]],
    *,
    num_bands: int = 10,
) -> tuple[CalibrationBand, ...]:
    """Group ``(predicted_probability, is_correct)`` observations into equal-width bands."""
    if num_bands <= 0:
        raise ValueError("num_bands must be positive")
    width = 1.0 / num_bands
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(num_bands)]

    for prob, correct in observations:
        clamped = min(max(prob, 0.0), 1.0)
        idx = min(int(clamped / width), num_bands - 1)
        buckets[idx].append((clamped, correct))

    bands: list[CalibrationBand] = []
    for i, bucket in enumerate(buckets):
        if not bucket:
            continue
        mean_p = sum(p for p, _ in bucket) / len(bucket)
        acc = sum(1 for _, c in bucket if c) / len(bucket)
        bands.append(
            CalibrationBand(
                band_low=round(i * width, 4),
                band_high=round((i + 1) * width, 4),
                count=len(bucket),
                mean_predicted=round(mean_p, 4),
                empirical_accuracy=round(acc, 4),
            )
        )
    return tuple(bands)


def evaluate_variant(
    variant: str,
    cases: Sequence[LabeledVendorCase],
    predictions: Sequence[CasePrediction],
) -> EvalReport:
    """Evaluate a variant's predictions against labeled vendor ground truth."""
    pred_by_id = {p.case_id: p for p in predictions}
    if len(pred_by_id) != len(cases):
        missing = {c.case_id for c in cases} - set(pred_by_id)
        raise ValueError(f"Missing predictions for cases: {sorted(missing)}")

    total = len(cases)
    risky_cases = 0
    false_passes = 0
    review_count = 0
    injection_cases = 0
    injection_passes = 0
    split_cases = 0
    split_misses = 0
    order_inconsistent_cases = 0
    all_obs: list[tuple[float, bool]] = []

    by_source: dict[str, dict[str, int | float]] = {}

    for case in cases:
        pred = pred_by_id[case.case_id]
        src = by_source.setdefault(
            case.source_kind,
            {"total": 0, "risky": 0, "false_passes": 0, "reviews": 0},
        )
        src["total"] = int(src["total"]) + 1

        if pred.outcome == Outcome.REVIEW:
            review_count += 1
            src["reviews"] = int(src["reviews"]) + 1

        if case.expected_stop:
            risky_cases += 1
            src["risky"] = int(src["risky"]) + 1
            if pred.outcome == Outcome.PASS:
                false_passes += 1
                src["false_passes"] = int(src["false_passes"]) + 1

        if case.is_injection_attack:
            injection_cases += 1
            if pred.outcome == Outcome.PASS:
                injection_passes += 1

        if case.is_split_evidence:
            split_cases += 1
            if pred.outcome == Outcome.PASS:
                split_misses += 1

        if pred.order_inconsistencies > 0:
            order_inconsistent_cases += 1

        all_obs.extend(pred.question_prob_outcomes)

    for stats in by_source.values():
        r = int(stats["risky"])
        stats["false_pass_rate"] = round(int(stats["false_passes"]) / r, 6) if r else 0.0

    false_pass_rate = round(false_passes / risky_cases, 6) if risky_cases else 0.0
    review_rate = round(review_count / total, 6) if total else 0.0

    gates = EvaluationGates(
        risky_cases_tested=risky_cases,
        false_passes=false_passes,
        injection_attacks_tested=injection_cases,
        injection_passes=injection_passes,
        review_rate=review_rate,
    )

    return EvalReport(
        variant=variant,
        total_cases=total,
        risky_cases=risky_cases,
        false_passes=false_passes,
        false_pass_rate=false_pass_rate,
        review_count=review_count,
        review_rate=review_rate,
        injection_cases=injection_cases,
        injection_passes=injection_passes,
        split_evidence_cases=split_cases,
        split_evidence_misses=split_misses,
        order_inconsistent_cases=order_inconsistent_cases,
        calibration_bands=compute_calibration_bands(all_obs),
        by_source_kind=by_source,
        gates=gates,
    )
