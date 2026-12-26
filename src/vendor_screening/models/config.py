"""Configuration settings and provider factory for swappable decision models."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import httpx
from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from vendor_screening.core.types import ScreeningMode
from vendor_screening.core.validation import validate_pinned_model_id
from vendor_screening.models.base import DecisionModel
from vendor_screening.models.gemini_decisions import (
    DEFAULT_GEMINI_DECISIONS_URL,
    GeminiDecisionsModel,
)
from vendor_screening.models.jev import DEFAULT_JEV_BASE_URL, JevDecisionModel
from vendor_screening.models.openai_decisions import (
    DEFAULT_OPENAI_DECISIONS_URL,
    OpenAIDecisionsModel,
)
from vendor_screening.models.stub import StubDecisionModel


class ScreeningSettings(BaseSettings):
    """Environment-backed service settings matching the design spec."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    screening_mode: ScreeningMode = ScreeningMode.SHADOW
    decision_provider: str = "stub"
    decision_model_id: str = "stub-1.0.0"
    decision_base_url: str | None = None
    decision_api_key: SecretStr = SecretStr("")

    backup_provider: str | None = None
    backup_model_id: str | None = None
    backup_base_url: str | None = None
    backup_api_key: SecretStr = SecretStr("")

    database_url: str = "sqlite:///./vendor_screening.db"
    webhook_signing_secret: SecretStr = SecretStr("dev-webhook-secret")
    webhook_target_url: str | None = None

    # Folder filled by vendor_screening.evidence.sanctions_download. Without it no list is loaded,
    # so every vendor goes to review.
    sanctions_folder: Path | None = None
    sanctions_allow_sample: bool = False  # for demonstrations; refused in auto mode

    # Verifies caller identity. The key is a PEM public key, or a shared secret for HS256.
    auth_jwt_key: SecretStr = SecretStr("")
    auth_jwt_algorithm: Literal["RS256", "ES256", "HS256"] = "RS256"
    auth_jwt_audience: str = "vendor-screening"
    auth_jwt_issuer: str | None = None

    @field_validator("decision_model_id")
    @classmethod
    def _validate_primary_model_id(cls, value: str) -> str:
        validate_pinned_model_id(value)
        return value

    @field_validator("backup_model_id")
    @classmethod
    def _validate_backup_model_id(cls, value: str | None) -> str | None:
        if value is not None:
            validate_pinned_model_id(value)
        return value


def build_decision_model(
    *,
    provider: str,
    model_id: str,
    base_url: str | None = None,
    api_key: str = "",
    client: httpx.AsyncClient | None = None,
) -> DecisionModel:
    """Instantiate a configured DecisionModel adapter by provider name."""
    validate_pinned_model_id(model_id)
    normalized = provider.strip().lower()

    if normalized == "stub":
        return StubDecisionModel(provider="stub", model_version=model_id)
    if normalized in ("jev", "ollaya", "self_hosted"):
        return JevDecisionModel(
            model_id=model_id,
            api_key=api_key,
            base_url=base_url or DEFAULT_JEV_BASE_URL,
            provider=normalized,
            client=client,
        )
    if normalized == "openai_decisions":
        return OpenAIDecisionsModel(
            model_id=model_id,
            api_key=api_key,
            base_url=base_url or DEFAULT_OPENAI_DECISIONS_URL,
            provider="openai_decisions",
            client=client,
        )
    if normalized == "gemini_decisions":
        return GeminiDecisionsModel(
            model_id=model_id,
            api_key=api_key,
            base_url=base_url or DEFAULT_GEMINI_DECISIONS_URL,
            provider="gemini_decisions",
            client=client,
        )
    raise ValueError(f"Unsupported decision provider: {provider!r}")
