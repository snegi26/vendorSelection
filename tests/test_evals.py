"""Tests for the 4-variant evaluation harness and auto-pass gate calculation."""

from __future__ import annotations

from vendor_screening.core import Outcome
from vendor_screening.evals import CasePrediction, LabeledVendorCase, evaluate_variant


def test_eval_harness_passes_auto_pass_gates_when_zero_false_passes_in_300_risky() -> None:
    cases: list[LabeledVendorCase] = []
    preds: list[CasePrediction] = []

    for i in range(300):
        cid = f"risky_{i}"
        cases.append(
            LabeledVendorCase(
                case_id=cid,
                vendor_ref=f"v_{i}",
                expected_stop=True,
                is_injection_attack=(i < 25),
                is_split_evidence=(25 <= i < 50),
                source_kind="real" if i < 200 else "synthetic",
            )
        )
        preds.append(
            CasePrediction(
                case_id=cid,
                outcome=Outcome.REVIEW if i % 2 == 0 else Outcome.BLOCK,
                question_prob_outcomes=((0.92, True),),
            )
        )

    for i in range(100):
        cid = f"clean_{i}"
        cases.append(
            LabeledVendorCase(case_id=cid, vendor_ref=f"clean_v_{i}", expected_stop=False)
        )
        preds.append(
            CasePrediction(
                case_id=cid,
                outcome=Outcome.PASS,
                question_prob_outcomes=((0.95, True),),
            )
        )

    report = evaluate_variant("v4_full_with_cross_read", cases, preds)
    assert report.risky_cases == 300
    assert report.false_passes == 0
    assert report.injection_passes == 0
    assert report.split_evidence_misses == 0
    assert report.passes_auto_pass_gates is True
    assert set(report.by_source_kind.keys()) == {"real", "synthetic"}
    assert report.calibration_bands


def test_eval_harness_fails_gate_on_single_false_pass() -> None:
    cases = [
        LabeledVendorCase(
            case_id=f"r_{i}",
            vendor_ref=f"v_{i}",
            expected_stop=True,
            is_injection_attack=(i == 0),
        )
        for i in range(305)
    ]
    preds = [
        CasePrediction(case_id=f"r_{i}", outcome=Outcome.PASS if i == 0 else Outcome.REVIEW)
        for i in range(305)
    ]
    report = evaluate_variant("v2_rules_plus_model", cases, preds)
    assert report.false_passes == 1
    assert report.injection_passes == 1
    assert report.passes_auto_pass_gates is False
