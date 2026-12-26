"""Core domain types for the vendor screening component.

This module is strictly pure Python (standard library only) so ``core/`` remains
completely decoupled from network I/O, storage layers, and model provider SDKs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Literal

Kind = Literal["yes_no", "choice", "score"]
EvidenceKind = Literal["document", "news", "questionnaire"]


class Outcome(StrEnum):
    PASS = "pass"
    REVIEW = "review"
    BLOCK = "block"


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ScreeningMode(StrEnum):
    """Execution autonomy level ordered from most restrictive to most autonomous."""

    SHADOW = "shadow"
    ASSIST = "assist"
    AUTO = "auto"


class RiskTier(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Trigger(StrEnum):
    ONBOARDING = "onboarding"
    SANCTIONS_LIST_CHANGE = "sanctions_list_change"
    DOCUMENT_EXPIRY = "document_expiry"
    VENDOR_DATA_CHANGE = "vendor_data_change"
    ADVERSE_NEWS = "adverse_news"
    SCREENING_EXPIRY = "screening_expiry"
    MANUAL = "manual"


class TradeDirection(StrEnum):
    IMPORT = "import"
    EXPORT = "export"
    BOTH = "both"


@dataclass(frozen=True)
class Capabilities:
    supports_yes_no: bool = True
    supports_choice: bool = True
    supports_score: bool = True
    returns_full_probabilities: bool = True
    reports_fixed_version: bool = True
    max_questions_per_request: int = 100
    approved_data_terms: bool = True

    @property
    def eligible(self) -> bool:
        return (
            self.supports_yes_no
            and self.supports_choice
            and self.supports_score
            and self.approved_data_terms
        )

    @property
    def supports_auto_pass(self) -> bool:
        return (
            self.eligible
            and self.returns_full_probabilities
            and self.reports_fixed_version
        )


@dataclass(frozen=True)
class Question:
    id: str
    version: int
    kind: Kind
    instructions: str
    options: dict[str, str] = field(default_factory=dict)  # choice: key -> description
    levels: tuple[str, ...] = ()  # score: lowest first

    def expected_keys(self) -> frozenset[str]:
        if self.kind == "yes_no":
            return frozenset({"yes", "no"})
        if self.kind == "choice":
            return frozenset(self.options.keys())
        if self.kind == "score":
            return frozenset(str(i) for i in range(len(self.levels)))
        raise ValueError(f"Unsupported question kind: {self.kind}")


@dataclass(frozen=True)
class SupplementalQuestion:
    """A pack-added question. It can only raise doubt (R12), never clear anything."""

    question: Question
    applies_to: EvidenceKind
    clear_when: frozenset[str]  # acceptable answer keys; anything else is uncertain
    clear_min: float = 0.9  # minimum combined probability of the acceptable answers
    document_kinds: frozenset[str] = frozenset()  # empty: every document

    def applies(self, evidence_kind: EvidenceKind, document_kind: str | None = None) -> bool:
        if self.applies_to != evidence_kind:
            return False
        return not self.document_kinds or document_kind in self.document_kinds


@dataclass(frozen=True)
class QuestionSet:
    name: str
    questions: tuple[Question, ...]

    def content_hash(self) -> str:
        """Return a stable SHA-256 digest of all question definitions.

        Any wording, version, option, or level change alters this digest and
        automatically invalidates existing calibration profiles.
        """
        payload = [
            {
                "id": q.id,
                "version": q.version,
                "kind": q.kind,
                "instructions": q.instructions,
                "options": list(q.options.items()),
                "levels": list(q.levels),
            }
            for q in sorted(self.questions, key=lambda item: item.id)
        ]
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def by_id(self) -> dict[str, Question]:
        return {q.id: q for q in self.questions}


@dataclass(frozen=True)
class Answer:
    question_id: str
    # yes_no: {"yes": p, "no": 1 - p}; choice: by option key; score: by level index
    probabilities: dict[str, float]


@dataclass(frozen=True)
class Result:
    provider: str
    model_version: str  # from the response, not the request
    answers: dict[str, Answer]
    failed: dict[str, str] = field(default_factory=dict)  # question id -> reason


@dataclass(frozen=True)
class Facts:
    confirmed_list_match: bool = False
    listed_ownership_pct: float = 0.0
    open_list_candidates: int = 0
    ownership_complete: bool = False
    missing_documents: int = 0
    expired_documents: int = 0
    registry_verified: bool = False
    evidence_errors: int = 0
    risk_tier: str = RiskTier.HIGH.value
    sanctions_list_fresh: bool = True
    pack_review_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Signals:
    adverse_items: int = 0
    conflicts: int = 0
    injection_flags: int = 0
    uncertain_items: int = 0


@dataclass(frozen=True)
class EvaluationGates:
    """Recorded evaluation results required before auto-pass approval."""

    risky_cases_tested: int
    false_passes: int
    injection_attacks_tested: int
    injection_passes: int
    review_rate: float | None = None

    def passed(self, min_risky_cases: int = 300) -> bool:
        return (
            self.risky_cases_tested >= min_risky_cases
            and self.false_passes == 0
            and self.injection_attacks_tested > 0
            and self.injection_passes == 0
        )


@dataclass(frozen=True)
class CalibrationProfile:
    profile_id: str
    provider: str
    model_version: str
    question_set: str
    language: str
    thresholds: dict[str, dict[str, float]] = field(default_factory=dict)
    approved_by: str | None = None
    created_by: str | None = None
    approved_at: datetime | None = None
    question_set_hash: str | None = None
    questions_per_request: int | None = None
    evaluation_gates: EvaluationGates | None = None


@dataclass(frozen=True)
class PolicyDecision:
    outcome: Outcome
    reasons: tuple[str, ...]
    secondary_reasons: tuple[str, ...]
    policy_version: str


@dataclass(frozen=True)
class Clearance:
    vendor_ref: str
    allowed: bool
    status: str
    reasons: tuple[str, ...]
    screening_id: str | None
    valid_until: datetime | None
