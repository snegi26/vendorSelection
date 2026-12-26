"""Deterministic vendor screening policy engine (rules R1-R16).

Core invariants enforced here:
- Decision models never block a vendor (only R1/R2 or a human reviewer can).
- Decision models never clear a sanctions match (R1/R2/R3/R4 depend strictly on Facts).
- Missing or failed evidence never counts as a pass (R5/R6/R7/R8/R16 -> REVIEW).
- Uncalibrated models or disabled auto-pass never pass anyone (R14 -> REVIEW).
- Screening packs may add review reasons, never remove block rules or loosen invariants.
"""

from __future__ import annotations

from vendor_screening.core.types import Facts, Outcome, PolicyDecision, RiskTier, Signals

POLICY_VERSION = "1.0.0"


def evaluate_policy(f: Facts, s: Signals, auto_pass: bool) -> PolicyDecision:
    """Evaluate versioned policy rules and return full audit-ready decision.

    Unlike an early-return block check, this records *all* triggered block rules
    (e.g. both R1 and R2 when both apply) and preserves any review findings in
    ``secondary_reasons`` so the audit record remains complete even if one block
    input is later corrected.
    """
    block_reasons: list[str] = []
    if f.confirmed_list_match:
        block_reasons.append("R1_LIST_MATCH")
    if f.listed_ownership_pct >= 50.0:
        block_reasons.append("R2_LISTED_OWNERSHIP")

    review_checks: list[tuple[str, bool]] = [
        ("R3_OPEN_LIST_CANDIDATE", f.open_list_candidates > 0),
        ("R4_LISTED_MINORITY_OWNER", 0.0 < f.listed_ownership_pct < 50.0),
        ("R5_OWNERSHIP_INCOMPLETE", not f.ownership_complete),
        ("R6_DOCUMENTS", (f.missing_documents + f.expired_documents) > 0),
        ("R7_NOT_INDEPENDENTLY_VERIFIED", not f.registry_verified),
        ("R8_EVIDENCE_ERROR", f.evidence_errors > 0),
        ("R9_ADVERSE", s.adverse_items > 0),
        ("R10_CONFLICT", s.conflicts > 0),
        ("R11_INJECTION", s.injection_flags > 0),
        ("R12_UNCERTAIN", s.uncertain_items > 0),
        ("R13_TIER", f.risk_tier != RiskTier.LOW.value),
        ("R14_AUTO_PASS_OFF", not auto_pass),
        ("R16_SANCTIONS_LIST_STALE", not f.sanctions_list_fresh),
    ]
    review_reasons = [code for code, hit in review_checks if hit]

    # Packs can only append review reasons; they cannot alter block outcomes or clear reasons.
    for pack_code in f.pack_review_reasons:
        cleaned = pack_code.strip()
        if cleaned and cleaned not in review_reasons:
            review_reasons.append(cleaned)

    if block_reasons:
        return PolicyDecision(
            outcome=Outcome.BLOCK,
            reasons=tuple(block_reasons),
            secondary_reasons=tuple(review_reasons),
            policy_version=POLICY_VERSION,
        )

    if review_reasons:
        return PolicyDecision(
            outcome=Outcome.REVIEW,
            reasons=tuple(review_reasons),
            secondary_reasons=(),
            policy_version=POLICY_VERSION,
        )

    return PolicyDecision(
        outcome=Outcome.PASS,
        reasons=("R15_ALL_CLEAR",),
        secondary_reasons=(),
        policy_version=POLICY_VERSION,
    )


def decide(f: Facts, s: Signals, auto_pass: bool) -> tuple[Outcome, list[str]]:
    """Spec-compatible policy entrypoint returning ``(outcome, reasons)``."""
    decision = evaluate_policy(f, s, auto_pass)
    return decision.outcome, list(decision.reasons)
