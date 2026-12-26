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

from vendor_screening.core.types import (
    EvidenceKind,
    Question,
    QuestionSet,
    RiskTier,
    SupplementalQuestion,
)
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

    def matches(self, vendor: VendorProfile, *, currency: str) -> bool:
        """Return True when the rule applies. ``currency`` is the pack's currency."""
        if self.field == "country" and self.operator == "in" and isinstance(self.value, list):
            return vendor.country.upper() in {c.upper() for c in self.value}
        if (
            self.field == "expected_annual_spend_amount"
            and self.operator == "gte"
            and isinstance(self.value, Decimal)
        ):
            # An amount in another currency cannot be compared, so ask a person.
            if vendor.expected_annual_spend_currency.upper() != currency:
                return True
            return vendor.expected_annual_spend_amount >= self.value
        return False


class ExtraQuestionSpec(BaseModel):
    """A pack-added question. Answers outside ``clear_when`` send the vendor to review."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^PACK_[A-Z0-9_]{1,50}$")
    version: int = Field(ge=1)
    kind: Literal["yes_no", "choice", "score"]
    instructions: str
    options: dict[str, str] = Field(default_factory=dict)
    levels: list[str] = Field(default_factory=list)
    applies_to: EvidenceKind
    document_kinds: list[str] = Field(default_factory=list)
    clear_when: list[str] = Field(min_length=1)
    clear_min: float = Field(default=0.9, gt=0.5, le=1.0)

    @model_validator(mode="after")
    def _check_answers(self) -> ExtraQuestionSpec:
        if self.kind == "choice" and len(self.options) < 2:
            raise ValueError(f"{self.id}: choice questions need at least two options.")
        if self.kind == "score" and len(self.levels) < 2:
            raise ValueError(f"{self.id}: score questions need at least two levels.")
        if self.document_kinds and self.applies_to != "document":
            raise ValueError(f"{self.id}: document_kinds only applies to documents.")
        valid = self.to_question().expected_keys()
        accepted = set(self.clear_when)
        if not accepted < valid:
            raise ValueError(
                f"{self.id}: clear_when must be some, but not all, of {sorted(valid)}."
            )
        return self

    def to_supplemental(self) -> SupplementalQuestion:
        return SupplementalQuestion(
            question=self.to_question(),
            applies_to=self.applies_to,
            clear_when=frozenset(self.clear_when),
            clear_min=self.clear_min,
            document_kinds=frozenset(self.document_kinds),
        )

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

    currency: str = Field(pattern=r"^[A-Z]{3}$")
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

    @model_validator(mode="after")
    def _check_unique_questions(self) -> ScreeningPack:
        ids = [q.id for q in self.extra_questions]
        if len(ids) != len(set(ids)):
            raise ValueError("extra_questions must have unique ids.")
        return self

    @property
    def pack_id(self) -> str:
        return f"{self.name}@{self.version}"

    def determine_risk_tier(self, vendor: VendorProfile) -> RiskTier:
        if vendor.country.upper() in {c.upper() for c in self.risk_tiers.high_risk_countries}:
            return RiskTier.HIGH
        # Limits are only meaningful in the pack's currency. Never guess a conversion.
        if vendor.expected_annual_spend_currency.upper() != self.risk_tiers.currency:
            return RiskTier.HIGH
        if vendor.expected_annual_spend_amount <= self.risk_tiers.low_max_annual_spend:
            return RiskTier.LOW
        if vendor.expected_annual_spend_amount <= self.risk_tiers.medium_max_annual_spend:
            return RiskTier.MEDIUM
        return RiskTier.HIGH

    def evaluate_pack_review_rules(self, vendor: VendorProfile) -> tuple[str, ...]:
        currency = self.risk_tiers.currency
        return tuple(
            rule.code for rule in self.review_rules if rule.matches(vendor, currency=currency)
        )

    def supplemental_questions(self) -> tuple[SupplementalQuestion, ...]:
        return tuple(q.to_supplemental() for q in self.extra_questions)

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
