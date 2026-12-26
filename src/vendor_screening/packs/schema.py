"""Versioned screening pack loader and invariant validator.

Spec rules:
- Industry differences live in versioned configuration packs, not code.
- Packs can add review rules, required documents (base, direction-specific, and
  commodity/HS-code conditional), extra questions, risk tiers, sanctions lists,
  and expiry periods.
- Packs CANNOT remove a block rule or loosen the four core invariants.
"""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vendor_screening.core.countries import normalize_country
from vendor_screening.core.questions import CORE_QUESTION_SET
from vendor_screening.core.types import (
    EvidenceKind,
    Question,
    QuestionSet,
    RiskTier,
    SupplementalQuestion,
    TradeDirection,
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

_HS_DIGITS_RE = re.compile(r"[^0-9]")


def normalize_hs_code(code: str) -> str:
    """Strip dots, spaces, and punctuation from an HS tariff code for prefix matching."""
    return _HS_DIGITS_RE.sub("", code.strip())


def _hs_matches_prefixes(hs_codes: tuple[str, ...], prefixes: list[str]) -> bool:
    norm_prefixes = [normalize_hs_code(p) for p in prefixes if normalize_hs_code(p)]
    if not norm_prefixes:
        return False
    for code in hs_codes:
        norm_code = normalize_hs_code(code)
        if any(norm_code.startswith(pref) for pref in norm_prefixes):
            return True
    return False


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


def _names_commodity(commodities: tuple[str, ...], terms: list[str]) -> bool:
    """Whether free-text commodities mention any of the pack's terms.

    Every word of a term must start some word of the commodity, so ``palm_oil`` matches
    "Palm Oil (crude)" and ``soy`` matches "soybeans". This can match too much, which only
    sends the vendor to a person.
    """
    for commodity in commodities:
        words = _words(commodity)
        for term in terms:
            stems = [w.removesuffix("s") for w in _words(term)]
            if stems and all(any(w.startswith(stem) for w in words) for stem in stems):
                return True
    return False


def _country_key(value: str) -> str:
    return value.strip().upper()


# The only way each rule field can be compared. Any other pair could never fire.
_COUNTRY_FIELDS = frozenset(
    {
        "country",
        "origin_countries",
        "destination_countries",
        "transit_countries",
        "all_trade_countries",
    }
)
_RULE_OPERATORS = {
    "country": "in",
    "expected_annual_spend_amount": "gte",
    "trade_direction": "in",
    "origin_countries": "intersects",
    "destination_countries": "intersects",
    "transit_countries": "intersects",
    "all_trade_countries": "intersects",
    "commodities": "intersects",
    "hs_codes": "prefix_match",
    "trade_metadata_missing": "is_true",
}


class PackReviewRule(BaseModel):
    """Declarative pack-added review rule (strictly review-only, never clears or unblocks)."""

    model_config = ConfigDict(extra="forbid")

    code: str
    description: str
    field: Literal[
        "country",
        "expected_annual_spend_amount",
        "trade_direction",
        "origin_countries",
        "destination_countries",
        "transit_countries",
        "all_trade_countries",
        "commodities",
        "hs_codes",
        "trade_metadata_missing",
    ]
    operator: Literal["in", "gte", "intersects", "prefix_match", "is_true"]
    value: list[str] | Decimal | bool

    @field_validator("code")
    @classmethod
    def _prefix_code(cls, v: str) -> str:
        if not v.startswith("PACK_"):
            raise ValueError("Pack review rule codes must start with 'PACK_'.")
        return v

    @model_validator(mode="after")
    def _can_fire(self) -> PackReviewRule:
        """Reject a rule that could never fire, because it would look like a working control."""
        operator = _RULE_OPERATORS[self.field]
        if self.operator != operator:
            raise ValueError(f"{self.code}: {self.field} can only be compared with {operator!r}.")
        if operator == "is_true":
            usable = self.value is True
        elif operator == "gte":
            usable = isinstance(self.value, Decimal)
        else:
            usable = isinstance(self.value, list) and bool(self.value)
        if not usable:
            raise ValueError(f"{self.code}: {self.value!r} is not a usable value for {operator!r}.")
        if isinstance(self.value, list):
            for item in self.value:
                self._check_item(item)
        return self

    def _check_item(self, item: str) -> None:
        if self.field in _COUNTRY_FIELDS:
            normalize_country(item)
        elif self.field == "trade_direction":
            TradeDirection(item.lower())
        elif not (normalize_hs_code(item) if self.field == "hs_codes" else _words(item)):
            raise ValueError(f"{self.code}: {item!r} can never match.")

    def matches(self, vendor: VendorProfile, *, currency: str) -> bool:
        """Return True when the rule applies. ``currency`` is the pack's currency."""
        if self.field == "country" and self.operator == "in" and isinstance(self.value, list):
            return _country_key(vendor.country) in {_country_key(c) for c in self.value}

        if (
            self.field == "expected_annual_spend_amount"
            and self.operator == "gte"
            and isinstance(self.value, Decimal)
        ):
            # An amount in another currency cannot be compared, so ask a person.
            if vendor.expected_annual_spend_currency.upper() != currency:
                return True
            return vendor.expected_annual_spend_amount >= self.value

        trade = vendor.trade

        if self.field == "trade_metadata_missing" and self.operator == "is_true":
            if not self.value:
                return False
            if trade is None:
                return True
            has_goods = bool(trade.commodities or trade.hs_codes)
            has_corridor = bool(trade.origin_countries or trade.destination_countries)
            return not (has_goods and has_corridor)

        if trade is None:
            return False

        if (
            self.field == "trade_direction"
            and self.operator == "in"
            and isinstance(self.value, list)
        ):
            return trade.trade_direction.value.lower() in {v.lower() for v in self.value}

        if self.field == "commodities" and isinstance(self.value, list):
            return _names_commodity(trade.commodities, self.value)

        if self.operator == "intersects" and isinstance(self.value, list):
            countries = {
                "origin_countries": trade.origin_countries,
                "destination_countries": trade.destination_countries,
                "transit_countries": trade.transit_countries,
                "all_trade_countries": (vendor.country, *trade.all_countries()),
            }[self.field]
            targets = {_country_key(c) for c in self.value}
            return any(_country_key(c) in targets for c in countries)

        if (
            self.field == "hs_codes"
            and self.operator == "prefix_match"
            and isinstance(self.value, list)
        ):
            return _hs_matches_prefixes(trade.hs_codes, self.value)

        return False


class ConditionalDocumentRequirement(BaseModel):
    """Requires additional documents when vendor commodities or HS codes match."""

    model_config = ConfigDict(extra="forbid")

    name: str
    commodities: list[str] = Field(default_factory=list)
    hs_code_prefixes: list[str] = Field(default_factory=list)
    required_documents: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _can_apply(self) -> ConditionalDocumentRequirement:
        if not (
            any(_words(c) for c in self.commodities)
            or any(normalize_hs_code(p) for p in self.hs_code_prefixes)
        ):
            raise ValueError(f"{self.name}: needs commodities or hs_code_prefixes to ever apply.")
        return self

    def applies_to(self, vendor: VendorProfile) -> bool:
        if vendor.trade is None:
            return False
        if _names_commodity(vendor.trade.commodities, self.commodities):
            return True
        return bool(
            self.hs_code_prefixes
            and _hs_matches_prefixes(vendor.trade.hs_codes, self.hs_code_prefixes)
        )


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

    def to_question(self) -> Question:
        return Question(
            id=self.id,
            version=self.version,
            kind=self.kind,
            instructions=self.instructions,
            options=dict(self.options),
            levels=tuple(self.levels),
        )

    def to_supplemental(self) -> SupplementalQuestion:
        return SupplementalQuestion(
            question=self.to_question(),
            applies_to=self.applies_to,
            clear_when=frozenset(self.clear_when),
            clear_min=self.clear_min,
            document_kinds=frozenset(self.document_kinds),
        )


class RiskTierThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    currency: str = Field(pattern=r"^[A-Z]{3}$")
    low_max_annual_spend: Decimal = Field(gt=Decimal("0"))
    medium_max_annual_spend: Decimal = Field(gt=Decimal("0"))
    high_risk_countries: list[str] = Field(default_factory=list)

    @field_validator("high_risk_countries")
    @classmethod
    def _check_countries(cls, value: list[str]) -> list[str]:
        return [normalize_country(c) for c in value]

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
    required_documents_by_direction: dict[TradeDirection, list[str]] = Field(default_factory=dict)
    conditional_documents: list[ConditionalDocumentRequirement] = Field(default_factory=list)
    document_types: dict[str, str] = Field(default_factory=dict)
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

    @field_validator("document_types")
    @classmethod
    def _keep_core_types(cls, value: dict[str, str]) -> dict[str, str]:
        core = CORE_QUESTION_SET.by_id()["DOC_TYPE"].options
        if redefined := sorted(value.keys() & core.keys()):
            raise ValueError(f"document_types cannot redefine core types: {redefined}")
        return value

    @property
    def pack_id(self) -> str:
        return f"{self.name}@{self.version}"

    def determine_risk_tier(self, vendor: VendorProfile) -> RiskTier:
        trade_countries = vendor.trade.all_countries() if vendor.trade is not None else ()
        for value in (vendor.country, *trade_countries):
            try:
                country = normalize_country(value)
            except ValueError:  # an unreadable country may be a high-risk one
                return RiskTier.HIGH
            if country in self.risk_tiers.high_risk_countries:
                return RiskTier.HIGH
        # Limits are only meaningful in the pack's currency. Never guess a conversion.
        if vendor.expected_annual_spend_currency.upper() != self.risk_tiers.currency:
            return RiskTier.HIGH
        if vendor.expected_annual_spend_amount <= self.risk_tiers.low_max_annual_spend:
            return RiskTier.LOW
        if vendor.expected_annual_spend_amount <= self.risk_tiers.medium_max_annual_spend:
            return RiskTier.MEDIUM
        return RiskTier.HIGH

    def required_documents_for(self, vendor: VendorProfile) -> tuple[str, ...]:
        """Compute full required document set: base + trade direction + commodity conditionals."""
        required: list[str] = list(self.required_documents)

        if vendor.trade is not None and self.required_documents_by_direction:
            direction = vendor.trade.trade_direction
            if direction == TradeDirection.BOTH:
                for key in (TradeDirection.IMPORT, TradeDirection.EXPORT, TradeDirection.BOTH):
                    for doc in self.required_documents_by_direction.get(key, []):
                        if doc not in required:
                            required.append(doc)
            else:
                for doc in self.required_documents_by_direction.get(direction, []):
                    if doc not in required:
                        required.append(doc)

        for cond in self.conditional_documents:
            if cond.applies_to(vendor):
                for doc in cond.required_documents:
                    if doc not in required:
                        required.append(doc)

        return tuple(required)

    def evaluate_pack_review_rules(self, vendor: VendorProfile) -> tuple[str, ...]:
        currency = self.risk_tiers.currency
        return tuple(
            rule.code for rule in self.review_rules if rule.matches(vendor, currency=currency)
        )

    def supplemental_questions(self) -> tuple[SupplementalQuestion, ...]:
        return tuple(q.to_supplemental() for q in self.extra_questions)

    def build_question_set(self, base: QuestionSet) -> QuestionSet:
        """Build the pack-scoped QuestionSet, merging pack document types & extra questions.

        Any pack document types or extra questions automatically change
        ``QuestionSet.content_hash()``, preventing calibration bleed across packs.
        """
        if not self.extra_questions and not self.document_types:
            return base

        updated_base: list[Question] = []
        for q in base.questions:
            if q.id == "DOC_TYPE" and self.document_types:
                merged_opts = dict(q.options)
                for key, desc in self.document_types.items():
                    merged_opts[key] = desc
                updated_base.append(
                    Question(
                        id=q.id,
                        version=q.version,
                        kind=q.kind,
                        instructions=q.instructions,
                        options=merged_opts,
                        levels=q.levels,
                    )
                )
            else:
                updated_base.append(q)

        combined = (*updated_base, *(q.to_question() for q in self.extra_questions))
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
