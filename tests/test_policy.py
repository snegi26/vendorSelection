"""Policy engine tests: one explicit test per rule R1-R16 plus core invariants."""

from __future__ import annotations

import pytest

from vendor_screening.core import Facts, Outcome, Signals, decide, evaluate_policy


def _clear_facts(**overrides: object) -> Facts:
    base = {
        "confirmed_list_match": False,
        "listed_ownership_pct": 0.0,
        "open_list_candidates": 0,
        "ownership_complete": True,
        "missing_documents": 0,
        "expired_documents": 0,
        "registry_verified": True,
        "evidence_errors": 0,
        "risk_tier": "low",
        "sanctions_list_fresh": True,
        "pack_review_reasons": (),
    }
    base.update(overrides)
    return Facts(**base)  # type: ignore[arg-type]


def test_r1_confirmed_list_match_blocks() -> None:
    outcome, reasons = decide(_clear_facts(confirmed_list_match=True), Signals(), auto_pass=True)
    assert outcome == Outcome.BLOCK
    assert reasons == ["R1_LIST_MATCH"]


def test_r2_listed_ownership_50_pct_blocks() -> None:
    outcome, reasons = decide(_clear_facts(listed_ownership_pct=50.0), Signals(), auto_pass=True)
    assert outcome == Outcome.BLOCK
    assert reasons == ["R2_LISTED_OWNERSHIP"]


def test_r1_and_r2_both_recorded_with_secondary_audit_reasons() -> None:
    decision = evaluate_policy(
        _clear_facts(
            confirmed_list_match=True,
            listed_ownership_pct=60.0,
            expired_documents=1,
        ),
        Signals(adverse_items=1),
        auto_pass=True,
    )
    assert decision.outcome == Outcome.BLOCK
    assert decision.reasons == ("R1_LIST_MATCH", "R2_LISTED_OWNERSHIP")
    assert "R6_DOCUMENTS" in decision.secondary_reasons
    assert "R9_ADVERSE" in decision.secondary_reasons


@pytest.mark.parametrize(
    ("facts_override", "signals", "auto_pass", "expected_code"),
    [
        ({"open_list_candidates": 1}, Signals(), True, "R3_OPEN_LIST_CANDIDATE"),
        ({"listed_ownership_pct": 12.5}, Signals(), True, "R4_LISTED_MINORITY_OWNER"),
        ({"ownership_complete": False}, Signals(), True, "R5_OWNERSHIP_INCOMPLETE"),
        ({"missing_documents": 1}, Signals(), True, "R6_DOCUMENTS"),
        ({"expired_documents": 1}, Signals(), True, "R6_DOCUMENTS"),
        ({"registry_verified": False}, Signals(), True, "R7_NOT_INDEPENDENTLY_VERIFIED"),
        ({"evidence_errors": 1}, Signals(), True, "R8_EVIDENCE_ERROR"),
        ({}, Signals(adverse_items=1), True, "R9_ADVERSE"),
        ({}, Signals(conflicts=1), True, "R10_CONFLICT"),
        ({}, Signals(injection_flags=1), True, "R11_INJECTION"),
        ({}, Signals(uncertain_items=1), True, "R12_UNCERTAIN"),
        ({"risk_tier": "medium"}, Signals(), True, "R13_TIER"),
        ({"risk_tier": "high"}, Signals(), True, "R13_TIER"),
        ({}, Signals(), False, "R14_AUTO_PASS_OFF"),
        ({"sanctions_list_fresh": False}, Signals(), True, "R16_SANCTIONS_LIST_STALE"),
        (
            {"pack_review_reasons": ("PACK_HIGH_SPEND_REVIEW",)},
            Signals(),
            True,
            "PACK_HIGH_SPEND_REVIEW",
        ),
    ],
)
def test_individual_review_rules(
    facts_override: dict[str, object],
    signals: Signals,
    auto_pass: bool,
    expected_code: str,
) -> None:
    outcome, reasons = decide(_clear_facts(**facts_override), signals, auto_pass=auto_pass)
    assert outcome == Outcome.REVIEW
    assert reasons == [expected_code]


def test_r15_all_clear_passes() -> None:
    outcome, reasons = decide(_clear_facts(), Signals(), auto_pass=True)
    assert outcome == Outcome.PASS
    assert reasons == ["R15_ALL_CLEAR"]


def test_invariant_model_signals_alone_never_block() -> None:
    # Even extreme model signals only trigger REVIEW, never BLOCK.
    outcome, reasons = decide(
        _clear_facts(),
        Signals(adverse_items=10, conflicts=5, injection_flags=3, uncertain_items=20),
        auto_pass=True,
    )
    assert outcome == Outcome.REVIEW
    assert set(reasons) == {"R9_ADVERSE", "R10_CONFLICT", "R11_INJECTION", "R12_UNCERTAIN"}
