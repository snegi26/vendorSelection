"""Shared builders for pipeline tests: a vendor that passes, and one place to break it.

``run_screening`` drives the real orchestrator, policy and SQLite repository with offline
stubs. Defaults describe a clean, low-risk, calibrated vendor in AUTO mode, so a test changes
one thing and any change in outcome is attributable to it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from vendor_screening.core import (
    CORE_QUESTION_SET,
    CalibrationProfile,
    EvaluationGates,
    ScreeningMode,
    largest_request_size,
)
from vendor_screening.evidence import (
    DocumentInput,
    LocalSanctionsMatcher,
    NewsArticle,
    OwnerRecord,
    QuestionnaireItem,
    RegistryRecord,
    SanctionsEntry,
    SanctionsMatcher,
    StubNewsClient,
    StubRegistryClient,
    VendorProfile,
)
from vendor_screening.models import DecisionModel, StubDecisionModel
from vendor_screening.packs import PackRegistry
from vendor_screening.packs.schema import ScreeningPack
from vendor_screening.pipeline import PipelineResult, ScreeningOrchestrator, ScreeningRequestData
from vendor_screening.storage import ScreeningRepository

TENANT = "tenant-a"
SOFTWARE_PACK = "software-services@3"
CLEAN_TEXT = "Holder: Example Hosting Ltd.\nScope: hosting"
IN_A_YEAR = datetime.now(UTC).date() + timedelta(days=365)


def make_vendor(**changes: Any) -> VendorProfile:
    base: dict[str, Any] = {
        "vendor_ref": "v-1",
        "legal_name": "Example Hosting Ltd.",
        "country": "CA",
        "provides": "hosting",
        "expected_annual_spend_amount": Decimal("10000"),
        "owners": (OwnerRecord("Jane Owner", 100.0),),
    }
    return VendorProfile(**(base | changes))


def make_document(
    text: str = CLEAN_TEXT, *, kind: str = "security_report", expires_on: date | None = IN_A_YEAR
) -> DocumentInput:
    return DocumentInput(kind, f"https://docs.example.com/{kind}", text, expires_on)


def make_article(text: str = "Routine news.", *, evidence_id: str = "news-1") -> NewsArticle:
    now = datetime.now(UTC)
    return NewsArticle(
        evidence_id, "wire", "https://news.example.com/1", "Headline", text, "hash", now, now
    )


@dataclass
class ScreeningCase:
    """One end-to-end screening. Every default is the passing value."""

    vendor: VendorProfile = field(default_factory=make_vendor)
    documents: Sequence[DocumentInput] = field(default_factory=lambda: (make_document(),))
    questionnaire: Sequence[QuestionnaireItem] = ()
    news: Sequence[NewsArticle] = ()
    sanctions: Sequence[SanctionsEntry] = ()
    matcher: SanctionsMatcher | None = None
    registry: RegistryRecord | None = None
    model: DecisionModel = field(default_factory=StubDecisionModel)
    mode: ScreeningMode = ScreeningMode.AUTO
    pack: ScreeningPack | None = None
    calibrated: bool = True
    parts: dict[str, Any] = field(default_factory=dict)  # orchestrator parts to replace


def approve_calibration(
    repo: ScreeningRepository, pack: ScreeningPack, *, tenant_id: str = TENANT, **changes: Any
) -> CalibrationProfile:
    question_set = pack.build_question_set(CORE_QUESTION_SET)
    base: dict[str, Any] = {
        "profile_id": f"cal-{tenant_id}-{pack.pack_id}",
        "provider": "stub",
        "model_version": "stub-1.0.0",
        "question_set": question_set.name,
        "question_set_hash": question_set.content_hash(),
        "questions_per_request": largest_request_size(question_set, pack.supplemental_questions()),
        "language": "en",
        "created_by": "engineer",
        "approved_by": "compliance-owner",
        "approved_at": datetime.now(UTC),
        "evaluation_gates": EvaluationGates(300, 0, 20, 0),
    }
    profile = CalibrationProfile(**(base | changes))
    repo.save_calibration_profile(tenant_id=tenant_id, profile=profile)
    return profile


def build_orchestrator(case: ScreeningCase, repo: ScreeningRepository) -> ScreeningOrchestrator:
    packs = PackRegistry.load_builtin()
    pack = case.pack or packs.get(SOFTWARE_PACK)
    packs.register(pack)
    registry = case.registry or RegistryRecord(verified=True, owners=case.vendor.owners)
    parts: dict[str, Any] = {
        "sanctions_matcher": case.matcher or LocalSanctionsMatcher(entries=tuple(case.sanctions)),
        "registry_client": StubRegistryClient({case.vendor.legal_name: registry}),
        "news_client": StubNewsClient({case.vendor.vendor_ref: list(case.news)}),
    }
    return ScreeningOrchestrator(
        repository=repo,
        pack_registry=packs,
        decision_model=case.model,
        default_mode=case.mode,
        **(parts | case.parts),
    )


def start_screening(
    repo: ScreeningRepository,
    key: str,
    *,
    tenant_id: str = TENANT,
    vendor_ref: str = "v-1",
    pack_id: str = SOFTWARE_PACK,
    mode: ScreeningMode = ScreeningMode.AUTO,
) -> str:
    screening_id, _ = repo.create_or_get_screening(
        tenant_id=tenant_id,
        idempotency_key=key,
        request_hash=key,
        vendor_ref=vendor_ref,
        pack_version=pack_id,
        risk_tier="low",
        policy_version="1.0.0",
        trigger="onboarding",
        mode=mode,
        actor="tester",
    )
    return screening_id


async def run_screening(
    case: ScreeningCase, repo: ScreeningRepository | None = None, *, key: str = "k-1"
) -> PipelineResult:
    repo = repo or ScreeningRepository.from_url("sqlite://")
    orchestrator = build_orchestrator(case, repo)
    pack = case.pack or orchestrator.get_pack(SOFTWARE_PACK)
    if case.calibrated:
        approve_calibration(repo, pack)
    screening_id = start_screening(
        repo, key, vendor_ref=case.vendor.vendor_ref, pack_id=pack.pack_id, mode=case.mode
    )
    return await orchestrator.execute_screening(
        tenant_id=TENANT,
        screening_id=screening_id,
        request=ScreeningRequestData(
            vendor=case.vendor,
            pack_id=pack.pack_id,
            documents=tuple(case.documents),
            questionnaire=tuple(case.questionnaire),
        ),
    )


# --- Known defects -----------------------------------------------------------------------
# A test marked with ``known_defect`` states the behaviour the spec requires and fails today.
# The marks are strict: fixing a defect turns its test into an error until the mark is removed,
# and only a failed assertion counts, so an unrelated crash cannot hide behind one.

KNOWN_DEFECTS: dict[str, str] = {
    "VS-01": "Approving an old review clears a vendor that a newer screening blocked",
    "VS-02": "A slow older screening overwrites the outcome of a newer one",
    "VS-03": "Names written in non-Latin scripts are never matched against sanctions lists",
    "VS-04": "Reordered, accented or extended names are missed by sanctions matching",
    "VS-05": "A sanctions list the pack requires but nobody loaded counts as clean",
    "VS-06": "A high-risk trade country not written as an exact ISO code is ignored",
    "VS-07": "Tenant and roles come from request headers any caller can set",
    "VS-08": "The app cannot use the Postgres schema and row-level security it ships",
    "VS-09": "A commodity spelled differently skips its required documents and review",
    "VS-10": "A run that crashes stays pending and never reaches a reviewer",
    "VS-11": "Citing the same evidence in a second screening crashes it",
    "VS-12": "Owner and director names reach the LLM steps",
    "VS-13": "One tenant can overwrite another tenant's calibration profile",
    "VS-14": "An answer without a model version is treated as calibrated",
    "VS-15": "News articles are not checked for injected instructions",
    "VS-16": "Alternative spellings of internal addresses pass the SSRF guard",
    "VS-17": "The QA workbench runs models and heavy jobs without sign-in",
    "VS-18": "A pack review rule that can never fire is accepted without an error",
    "VS-19": "The facts behind a decision are not stored, so it cannot be reproduced",
    "VS-20": "Generated benchmark cases are labelled as real",
    "VS-21": "Concurrent requests with one idempotency key fail instead of replaying",
    "VS-22": "An extracted fact is accepted when its quote does not contain the value",
    "VS-23": "Permits and attestations with no expiry date are accepted",
    "VS-24": "A pack can redefine what a core document type means",
    "VS-25": "A reviewer can clear a vendor for longer than the pack allows",
    "VS-26": "Any signed-in user can create a calibration profile",
    "VS-27": "A blank vendor name is accepted for screening",
    "VS-28": "A listed owner's very small stake rounds to zero and is ignored",
}


def known_defect(defect_id: str) -> pytest.MarkDecorator:
    return pytest.mark.xfail(
        strict=True, raises=AssertionError, reason=f"{defect_id}: {KNOWN_DEFECTS[defect_id]}"
    )
