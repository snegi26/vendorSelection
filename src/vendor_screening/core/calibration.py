"""Calibration profile verification and monotonic mode resolution."""

from __future__ import annotations

from vendor_screening.core.types import (
    CalibrationProfile,
    Capabilities,
    Result,
    ScreeningMode,
)

_MODE_AUTONOMY_RANK: dict[ScreeningMode, int] = {
    ScreeningMode.SHADOW: 0,
    ScreeningMode.ASSIST: 1,
    ScreeningMode.AUTO: 2,
}


def auto_pass_allowed(
    p: CalibrationProfile | None,
    r: Result,
    question_set: str,
    language: str,
    *,
    question_set_hash: str | None = None,
    questions_per_request: int | None = None,
    capabilities: Capabilities | None = None,
) -> bool:
    """Return True only when an approved calibration profile exactly matches the run.

    Hardened beyond the minimal 4-tuple check:
    - Enforces four-eyes separation when ``created_by`` is recorded.
    - Enforces exact ``question_set_hash`` match when provided (wording drift invalidates).
    - Enforces matching ``questions_per_request`` batch size when pinned on the profile.
    - Enforces provider capabilities required for auto-pass (full probabilities, fixed version).
    - Enforces recorded evaluation gates (0 false passes in >= 300 risky cases, 0 injection passes).
    """
    if p is None or p.approved_by is None or not p.approved_by.strip():
        return False

    if p.created_by is not None and p.approved_by == p.created_by:
        return False

    if (p.provider, p.model_version, p.question_set, p.language) != (
        r.provider,
        r.model_version,
        question_set,
        language,
    ):
        return False

    if (
        question_set_hash is not None
        and p.question_set_hash is not None
        and p.question_set_hash != question_set_hash
    ):
        return False

    if (
        questions_per_request is not None
        and p.questions_per_request is not None
        and p.questions_per_request != questions_per_request
    ):
        return False

    if capabilities is not None and not capabilities.supports_auto_pass:
        return False

    return not (p.evaluation_gates is not None and not p.evaluation_gates.passed())


def validate_tenant_mode(
    default_mode: ScreeningMode,
    tenant_mode: ScreeningMode | None,
) -> ScreeningMode:
    """Validate that a tenant's configured mode is not looser than the global default."""
    if tenant_mode is None:
        return default_mode
    if _MODE_AUTONOMY_RANK[tenant_mode] > _MODE_AUTONOMY_RANK[default_mode]:
        raise ValueError(
            f"Tenant mode {tenant_mode.value!r} is looser than default mode "
            f"{default_mode.value!r}; tenant settings may only be stricter."
        )
    return tenant_mode


def resolve_effective_mode(
    default_mode: ScreeningMode,
    tenant_mode: ScreeningMode | None,
) -> ScreeningMode:
    """Defensively return the stricter (lower autonomy) of default and tenant mode."""
    if tenant_mode is None:
        return default_mode
    if _MODE_AUTONOMY_RANK[tenant_mode] <= _MODE_AUTONOMY_RANK[default_mode]:
        return tenant_mode
    return default_mode
