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


def test_auto_pass_allowed_happy_path() -> None:
    profile = _approved_profile()
    assert auto_pass_allowed(
        profile,
        _sample_result(),
        CORE_QUESTION_SET.name,
        "en",
        question_set_hash=CORE_QUESTION_SET.content_hash(),
        questions_per_request=6,
        capabilities=Capabilities(),
    )


def test_auto_pass_blocked_when_unapproved_or_self_approved() -> None:
    assert not auto_pass_allowed(None, _sample_result(), CORE_QUESTION_SET.name, "en")
    assert not auto_pass_allowed(
        _approved_profile(approved_by=None), _sample_result(), CORE_QUESTION_SET.name, "en"
    )
    assert not auto_pass_allowed(
        _approved_profile(created_by="alice", approved_by="alice"),
        _sample_result(),
        CORE_QUESTION_SET.name,
        "en",
    )


def test_auto_pass_blocked_on_version_language_hash_or_batch_mismatch() -> None:
    profile = _approved_profile()
    # Unexpected model version in response
    assert not auto_pass_allowed(
        profile, _sample_result(model_version="jev-1.14"), CORE_QUESTION_SET.name, "en"
    )
    # Different language (XDecideBench rule)
    assert not auto_pass_allowed(profile, _sample_result(), CORE_QUESTION_SET.name, "fr")
    # Question wording drift changes hash
    assert not auto_pass_allowed(
        profile,
        _sample_result(),
        CORE_QUESTION_SET.name,
        "en",
        question_set_hash="deadbeef",
    )
    # Different questions-per-request batch profile
    assert not auto_pass_allowed(
        profile,
        _sample_result(),
        CORE_QUESTION_SET.name,
        "en",
        questions_per_request=12,
    )


def test_auto_pass_blocked_on_insufficient_gates_or_capabilities() -> None:
    too_few_cases = _approved_profile(
        evaluation_gates=EvaluationGates(
            risky_cases_tested=299, false_passes=0, injection_attacks_tested=20, injection_passes=0
        )
    )
    assert not auto_pass_allowed(too_few_cases, _sample_result(), CORE_QUESTION_SET.name, "en")

    had_false_pass = _approved_profile(
        evaluation_gates=EvaluationGates(
            risky_cases_tested=400, false_passes=1, injection_attacks_tested=20, injection_passes=0
        )
    )
    assert not auto_pass_allowed(had_false_pass, _sample_result(), CORE_QUESTION_SET.name, "en")

    llm_caps = Capabilities(returns_full_probabilities=False)
    assert not auto_pass_allowed(
        _approved_profile(),
        _sample_result(),
        CORE_QUESTION_SET.name,
        "en",
        capabilities=llm_caps,
    )


def test_tenant_mode_can_only_be_stricter_never_looser() -> None:
    assert validate_tenant_mode(ScreeningMode.AUTO, ScreeningMode.ASSIST) == ScreeningMode.ASSIST
    assert validate_tenant_mode(ScreeningMode.AUTO, ScreeningMode.SHADOW) == ScreeningMode.SHADOW
    assert resolve_effective_mode(ScreeningMode.ASSIST, ScreeningMode.AUTO) == ScreeningMode.ASSIST

    with pytest.raises(ValueError, match="looser"):
        validate_tenant_mode(ScreeningMode.SHADOW, ScreeningMode.ASSIST)
    with pytest.raises(ValueError, match="looser"):
        validate_tenant_mode(ScreeningMode.ASSIST, ScreeningMode.AUTO)
