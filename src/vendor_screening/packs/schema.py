"""Versioned screening pack loader and invariant validator.

Spec rules:
- Industry differences live in versioned configuration packs, not code.
- Packs can add review rules, required documents, extra questions, risk tiers,
  sanctions lists, and expiry periods.
- Packs CANNOT remove a block rule or loosen the four core invariants.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vendor_screening.core.types import Question, QuestionSet, RiskTier
from vendor_screening.evidence.interfaces import VendorProfile

_FORBIDDEN_PACK_KEYS = frozenset(
    {
        "disable_block_rules",
        "override_block",
        "skip_sanctions",
        "skip_registry_verification",
        "allow_uncalibrated_pass",
        "allow_medium_tier_auto_pass",
        "allow_high_tier_auto_pass",
    }
)


class PackReviewRule(BaseModel):
    """Declarative pack-added review rule (strictly review-only, never clears or unblocks)."""

    model_config = ConfigDict(extra="forbid")

    code: str
    description: str
    field: Literal["country", "expected_annual_spend_amount"]
    operator: Literal["in", "gte"]
    value: list[str] | Decimal

    @field_validator("code")
    @classmethod
    def _prefix_code(cls, v: str) -> str:
        if not v.startswith("PACK_"):
            raise ValueError("Pack review rule codes must start with 'PACK_'.")
        return v

    def matches(self, vendor: VendorProfile) -> bool:
        if self.field == "country" and self.operator == "in" and isinstance(self.value, list):
            return vendor.country.upper() in {c.upper() for c in self.value}
        if (
            self.field == "expected_annual_spend_amount"
            and self.operator == "gte"
            and isinstance(self.value, Decimal)
        ):
            return vendor.expected_annual_spend_amount >= self.value
        return False


class ExtraQuestionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    version: int = Field(ge=1)
    kind: Literal["yes_no", "choice", "score"]
    instructions: str
    options: dict[str, str] = Field(default_factory=dict)
    levels: list[str] = Field(default_factory=list)

    def to_question(self) -> Question:
        return Question(
            id=self.id,
            version=self.version,
            kind=self.kind,
            instructions=self.instructions,
            options=dict(self.options),
            levels=tuple(self.levels),
        )


class RiskTierThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    low_max_annual_spend: Decimal = Field(gt=Decimal("0"))
    medium_max_annual_spend: Decimal = Field(gt=Decimal("0"))
    high_risk_countries: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_order(self) -> RiskTierThresholds:
        if self.low_max_annual_spend >= self.medium_max_annual_spend:
            raise ValueError("low_max_annual_spend must be < medium_max_annual_spend")
        return self


class ScreeningPack(BaseModel):
    """Validated versioned screening pack."""

    model_config = ConfigDict(extra="forbid")

    name: str
    version: int = Field(ge=1)
    industry: str
    required_documents: list[str] = Field(min_length=1)
    sanctions_lists: list[str] = Field(min_length=1)
    expiry_days: int = Field(ge=1, le=365)
    review_sla_hours: int = Field(default=48, ge=1, le=720)
    risk_tiers: RiskTierThresholds
    extra_questions: list[ExtraQuestionSpec] = Field(default_factory=list)
    review_rules: list[PackReviewRule] = Field(default_factory=list)

    @property
    def pack_id(self) -> str:
        return f"{self.name}@{self.version}"

    def determine_risk_tier(self, vendor: VendorProfile) -> RiskTier:
        if vendor.country.upper() in {c.upper() for c in self.risk_tiers.high_risk_countries}:
            return RiskTier.HIGH
        if vendor.expected_annual_spend_amount <= self.risk_tiers.low_max_annual_spend:
            return RiskTier.LOW
        if vendor.expected_annual_spend_amount <= self.risk_tiers.medium_max_annual_spend:
            return RiskTier.MEDIUM
        return RiskTier.HIGH

    def evaluate_pack_review_rules(self, vendor: VendorProfile) -> tuple[str, ...]:
        return tuple(rule.code for rule in self.review_rules if rule.matches(vendor))

    def build_question_set(self, base: QuestionSet) -> QuestionSet:
        if not self.extra_questions:
            return base
        combined = (*base.questions, *(q.to_question() for q in self.extra_questions))
        return QuestionSet(name=f"{base.name}+{self.pack_id}", questions=combined)


def load_pack_from_dict(raw: dict[str, object]) -> ScreeningPack:
    """Parse and validate a pack dict, rejecting any attempt to weaken core invariants."""
    forbidden_present = _FORBIDDEN_PACK_KEYS.intersection(raw.keys())
    if forbidden_present:
        raise ValueError(
            f"Screening pack attempts to weaken core invariants: {sorted(forbidden_present)}"
        )
    return ScreeningPack.model_validate(raw)


def load_pack_from_file(path: Path) -> ScreeningPack:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Screening pack {path} must be a YAML mapping.")
    return load_pack_from_dict(data)


class PackRegistry:
    """In-memory registry of versioned screening packs loaded from YAML files."""

    def __init__(self, packs: dict[str, ScreeningPack] | None = None) -> None:
        self._packs: dict[str, ScreeningPack] = dict(packs or {})

    def register(self, pack: ScreeningPack) -> None:
        self._packs[pack.pack_id] = pack

    def get(self, pack_id: str) -> ScreeningPack:
        if pack_id not in self._packs:
            raise KeyError(f"Unknown screening pack: {pack_id!r}")
        return self._packs[pack_id]

    def list_ids(self) -> list[str]:
        return sorted(self._packs.keys())

    @classmethod
    def load_builtin(cls) -> PackRegistry:
        registry = cls()
        pack_dir = Path(__file__).parent
        for yaml_file in sorted(pack_dir.glob("*.yaml")):
            registry.register(load_pack_from_file(yaml_file))
        return registry
