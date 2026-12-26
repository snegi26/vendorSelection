"""Calibration profile gating and monotonic tenant mode tests."""

from __future__ import annotations

import pytest

from vendor_screening.core import (
    CORE_QUESTION_SET,
    CalibrationProfile,
    Capabilities,
    EvaluationGates,
    Result,
    ScreeningMode,
    auto_pass_allowed,
    largest_request_size,
    resolve_effective_mode,
    validate_tenant_mode,
)


def _approved_profile(**overrides: object) -> CalibrationProfile:
    base = {
        "profile_id": "cal_01",
        "provider": "jev",
        "model_version": "jev-1.13",
        "question_set": CORE_QUESTION_SET.name,
        "question_set_hash": CORE_QUESTION_SET.content_hash(),
        "language": "en",
        "questions_per_request": 6,
        "created_by": "ml-engineer@example.com",
        "approved_by": "compliance-owner@example.com",
        "evaluation_gates": EvaluationGates(
            risky_cases_tested=320,
            false_passes=0,
            injection_attacks_tested=50,
            injection_passes=0,
            review_rate=0.18,
        ),
    }
    base.update(overrides)
    return CalibrationProfile(**base)  # type: ignore[arg-type]


def _sample_result(provider: str = "jev", model_version: str = "jev-1.13") -> Result:
    return Result(provider=provider, model_version=model_version, answers={}, failed={})


def _allowed(
    profile: CalibrationProfile | None,
    *,
    result: Result | None = None,
    language: str = "en",
    question_set_hash: str = CORE_QUESTION_SET.content_hash(),
    questions_per_request: int = 6,
    capabilities: Capabilities | None = None,
) -> bool:
    return auto_pass_allowed(
        profile,
        result or _sample_result(),
        CORE_QUESTION_SET.name,
        language,
        question_set_hash=question_set_hash,
        questions_per_request=questions_per_request,
        capabilities=capabilities or Capabilities(),
    )


def test_auto_pass_allowed_happy_path() -> None:
    assert largest_request_size(CORE_QUESTION_SET) == 6
    assert _allowed(_approved_profile())


def test_auto_pass_blocked_when_unapproved_or_self_approved() -> None:
    assert not _allowed(None)
    assert not _allowed(_approved_profile(approved_by=None))
    assert not _allowed(_approved_profile(created_by="alice", approved_by="alice"))


def test_auto_pass_blocked_on_version_language_hash_or_batch_mismatch() -> None:
    profile = _approved_profile()
    # Unexpected model version in response
    assert not _allowed(profile, result=_sample_result(model_version="jev-1.14"))
    # Different language (XDecideBench rule)
    assert not _allowed(profile, language="fr")
    # Question wording drift changes hash
    assert not _allowed(profile, question_set_hash="deadbeef")
    # Different questions-per-request batch profile
    assert not _allowed(profile, questions_per_request=12)


@pytest.mark.parametrize(
    "missing", ["question_set_hash", "questions_per_request", "evaluation_gates"]
)
def test_unrecorded_calibration_item_blocks_auto_pass(missing: str) -> None:
    assert not _allowed(_approved_profile(**{missing: None}))


def test_auto_pass_blocked_on_insufficient_gates_or_capabilities() -> None:
    too_few_cases = EvaluationGates(
        risky_cases_tested=299, false_passes=0, injection_attacks_tested=20, injection_passes=0
    )
    assert not _allowed(_approved_profile(evaluation_gates=too_few_cases))

    had_false_pass = EvaluationGates(
        risky_cases_tested=400, false_passes=1, injection_attacks_tested=20, injection_passes=0
    )
    assert not _allowed(_approved_profile(evaluation_gates=had_false_pass))

    llm_caps = Capabilities(returns_full_probabilities=False)
    assert not _allowed(_approved_profile(), capabilities=llm_caps)


def test_tenant_mode_can_only_be_stricter_never_looser() -> None:
    assert validate_tenant_mode(ScreeningMode.AUTO, ScreeningMode.ASSIST) == ScreeningMode.ASSIST
    assert validate_tenant_mode(ScreeningMode.AUTO, ScreeningMode.SHADOW) == ScreeningMode.SHADOW
    assert resolve_effective_mode(ScreeningMode.ASSIST, ScreeningMode.AUTO) == ScreeningMode.ASSIST

    with pytest.raises(ValueError, match="looser"):
        validate_tenant_mode(ScreeningMode.SHADOW, ScreeningMode.ASSIST)
    with pytest.raises(ValueError, match="looser"):
        validate_tenant_mode(ScreeningMode.ASSIST, ScreeningMode.AUTO)
