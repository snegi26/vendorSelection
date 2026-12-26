"""FastAPI HTTP API for the vendor screening component."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import date
from decimal import Decimal
from typing import Annotated, Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, status
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from vendor_screening.api.auth import (
    CALIBRATION_ROLES,
    REVIEW_ROLES,
    Principal,
    TokenVerifier,
    get_current_principal,
    require_any_role,
)
from vendor_screening.api.workbench import create_workbench_router
from vendor_screening.core.calibration import validate_tenant_mode
from vendor_screening.core.countries import normalize_country
from vendor_screening.core.policy import POLICY_VERSION
from vendor_screening.core.types import (
    CalibrationProfile,
    EvaluationGates,
    Outcome,
    ScreeningMode,
    TradeDirection,
    Trigger,
)
from vendor_screening.evidence.interfaces import (
    DocumentInput,
    OwnerRecord,
    QuestionnaireItem,
    SanctionsMatcher,
    TradeProfile,
    VendorProfile,
)
from vendor_screening.evidence.sanctions import LocalSanctionsMatcher
from vendor_screening.evidence.sanctions_lists import FolderSanctionsMatcher
from vendor_screening.models.config import ScreeningSettings, build_decision_model
from vendor_screening.packs.schema import PackRegistry
from vendor_screening.pipeline.orchestrator import (
    ScreeningOrchestrator,
    ScreeningRequestData,
)
from vendor_screening.storage.repository import (
    IdempotencyConflictError,
    InvalidReviewActionError,
    NotFoundError,
    ScreeningRepository,
)

logger = logging.getLogger(__name__)

RECOVERY_INTERVAL_SECONDS = 300


def _readable_name(value: str) -> str:
    if not any(char.isalnum() for char in value):
        raise ValueError("must contain at least one letter or digit")
    return value.strip()


Name = Annotated[str, AfterValidator(_readable_name)]
Country = Annotated[str, AfterValidator(normalize_country)]


class MoneyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    amount: Decimal = Field(ge=Decimal("0"))
    currency: str = Field(min_length=3, max_length=3)


class OwnerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Name
    ownership_pct: float = Field(ge=0.0, le=100.0)
    is_individual: bool = True
    country: str | None = None


class TradeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trade_direction: TradeDirection
    commodities: list[str] = Field(default_factory=list)
    hs_codes: list[str] = Field(default_factory=list)
    origin_countries: list[Country] = Field(default_factory=list)
    destination_countries: list[Country] = Field(default_factory=list)
    transit_countries: list[Country] = Field(default_factory=list)


class VendorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    legal_name: Name
    country: Country
    provides: str = Field(min_length=1)
    expected_annual_spend: MoneyInput
    owners: list[OwnerInput] = Field(default_factory=list)
    directors: list[Name] = Field(default_factory=list)
    language: str = Field(default="en", min_length=2, max_length=10)
    trade: TradeInput | None = None


class DocumentRequestInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind_expected: str = Field(min_length=1)
    uri: str = Field(min_length=1)
    inline_text: str | None = None
    expires_on: date | None = None


class QuestionnaireRequestInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer_text: str = Field(min_length=1)
    related_excerpt: str | None = None


class StartScreeningRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vendor_ref: str = Field(min_length=1)
    pack: str = Field(min_length=1)
    trigger: Trigger = Trigger.ONBOARDING
    vendor: VendorInput
    documents: list[DocumentRequestInput] = Field(default_factory=list)
    questionnaire: list[QuestionnaireRequestInput] = Field(default_factory=list)
    mode_override: ScreeningMode | None = None


class ReviewDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["pass", "block"]
    notes: str = Field(min_length=3)
    expiry_days: int = Field(default=365, ge=1, le=365)


class EvaluationGatesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    risky_cases_tested: int = Field(ge=0)
    false_passes: int = Field(ge=0)
    injection_attacks_tested: int = Field(ge=0)
    injection_passes: int = Field(ge=0)
    review_rate: float | None = None


class CreateCalibrationProfileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    question_set: str = Field(min_length=1)
    question_set_hash: str | None = None
    language: str = Field(default="en")
    questions_per_request: int | None = None
    thresholds: dict[str, dict[str, float]] = Field(default_factory=dict)
    evaluation_gates: EvaluationGatesInput | None = None


def _hash_request(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def _recover_stalled_forever(orchestrator: ScreeningOrchestrator) -> None:
    """Background tasks are lost on restart, so check regularly for runs that never finished."""
    while True:
        try:
            await asyncio.to_thread(orchestrator.recover_stalled_screenings)
        except Exception:
            logger.exception("Checking for stalled screenings failed")
        await asyncio.sleep(RECOVERY_INTERVAL_SECONDS)


def _build_sanctions_matcher(settings: ScreeningSettings) -> SanctionsMatcher:
    if settings.sanctions_folder is None:
        logger.warning("SANCTIONS_FOLDER is not set, so every vendor will go to review.")
        return LocalSanctionsMatcher()
    allow_sample = settings.sanctions_allow_sample
    if allow_sample and settings.screening_mode is ScreeningMode.AUTO:
        raise ValueError("SANCTIONS_ALLOW_SAMPLE cannot be used with SCREENING_MODE=auto.")
    return FolderSanctionsMatcher(settings.sanctions_folder, allow_sample=allow_sample)


def create_app(
    *,
    orchestrator: ScreeningOrchestrator | None = None,
    settings: ScreeningSettings | None = None,
) -> FastAPI:
    """Build the FastAPI application wired to the screening orchestrator."""
    cfg = settings or ScreeningSettings()
    token_verifier = TokenVerifier(cfg)  # refuse to start if callers could not be identified
    if orchestrator is None:
        repo = ScreeningRepository.from_url(cfg.database_url)
        model = build_decision_model(
            provider=cfg.decision_provider,
            model_id=cfg.decision_model_id,
            base_url=cfg.decision_base_url,
            api_key=cfg.decision_api_key.get_secret_value(),
        )
        orchestrator = ScreeningOrchestrator(
            repository=repo,
            pack_registry=PackRegistry.load_builtin(),
            decision_model=model,
            default_mode=cfg.screening_mode,
            sanctions_matcher=_build_sanctions_matcher(cfg),
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(_recover_stalled_forever(orchestrator))
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="Vendor Screening Component", version="0.1.0", lifespan=lifespan)
    app.state.orchestrator = orchestrator
    app.state.token_verifier = token_verifier
    app.include_router(
        create_workbench_router(
            pack_registry=orchestrator.pack_registry,
            decision_model=orchestrator.decision_model,
        )
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "policy_version": POLICY_VERSION}

    @app.get("/v1/packs")
    async def list_packs(
        principal: Principal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        del principal  # authenticated tenant check only
        packs = []
        for pid in orchestrator.pack_registry.list_ids():
            p = orchestrator.get_pack(pid)
            packs.append(
                {
                    "pack_id": p.pack_id,
                    "industry": p.industry,
                    "expiry_days": p.expiry_days,
                    "required_documents": p.required_documents,
                    "required_documents_by_direction": p.required_documents_by_direction,
                    "sanctions_lists": p.sanctions_lists,
                }
            )
        return {"packs": packs}

    @app.post("/v1/screenings", status_code=status.HTTP_202_ACCEPTED)
    async def start_screening(
        body: StartScreeningRequest,
        background_tasks: BackgroundTasks,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        principal: Principal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        if not idempotency_key or not idempotency_key.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Idempotency-Key header is required.",
            )

        try:
            pack = orchestrator.get_pack(body.pack)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        try:
            effective_mode = validate_tenant_mode(orchestrator.default_mode, body.mode_override)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        trade_profile = (
            TradeProfile(
                trade_direction=body.vendor.trade.trade_direction,
                commodities=tuple(body.vendor.trade.commodities),
                hs_codes=tuple(body.vendor.trade.hs_codes),
                origin_countries=tuple(body.vendor.trade.origin_countries),
                destination_countries=tuple(body.vendor.trade.destination_countries),
                transit_countries=tuple(body.vendor.trade.transit_countries),
            )
            if body.vendor.trade is not None
            else None
        )

        vendor_profile = VendorProfile(
            vendor_ref=body.vendor_ref,
            legal_name=body.vendor.legal_name,
            country=body.vendor.country,
            provides=body.vendor.provides,
            expected_annual_spend_amount=body.vendor.expected_annual_spend.amount,
            expected_annual_spend_currency=body.vendor.expected_annual_spend.currency,
            owners=tuple(
                OwnerRecord(
                    name=o.name,
                    ownership_pct=o.ownership_pct,
                    is_individual=o.is_individual,
                    country=o.country,
                )
                for o in body.vendor.owners
            ),
            directors=tuple(body.vendor.directors),
            language=body.vendor.language,
            trade=trade_profile,
        )

        request_hash = _hash_request(body.model_dump(mode="json"))
        risk_tier = pack.determine_risk_tier(vendor_profile)

        try:
            screening_id, created = orchestrator.repository.create_or_get_screening(
                tenant_id=principal.tenant_id,
                idempotency_key=idempotency_key.strip(),
                request_hash=request_hash,
                vendor_ref=body.vendor_ref,
                pack_version=pack.pack_id,
                risk_tier=risk_tier.value,
                policy_version=POLICY_VERSION,
                trigger=body.trigger.value,
                mode=effective_mode,
                actor=principal.user_id,
            )
        except IdempotencyConflictError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc

        if created:
            pipeline_req = ScreeningRequestData(
                vendor=vendor_profile,
                pack_id=pack.pack_id,
                trigger=body.trigger,
                documents=tuple(
                    DocumentInput(
                        kind_expected=d.kind_expected,
                        uri=d.uri,
                        inline_text=d.inline_text,
                        expires_on=d.expires_on,
                    )
                    for d in body.documents
                ),
                questionnaire=tuple(
                    QuestionnaireItem(
                        evidence_id=q.evidence_id,
                        question=q.question,
                        answer_text=q.answer_text,
                        related_excerpt=q.related_excerpt,
                    )
                    for q in body.questionnaire
                ),
                tenant_mode_override=body.mode_override,
            )
            background_tasks.add_task(
                orchestrator.run_screening,
                tenant_id=principal.tenant_id,
                screening_id=screening_id,
                request=pipeline_req,
            )

        return {
            "screening_id": screening_id,
            "status": "accepted",
            "idempotent_replay": not created,
        }

    @app.get("/v1/screenings/{screening_id}")
    async def get_screening(
        screening_id: str,
        principal: Principal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        try:
            return orchestrator.repository.get_screening(
                tenant_id=principal.tenant_id,
                screening_id=screening_id,
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.get("/v1/vendors/{vendor_ref}/clearance")
    async def get_vendor_clearance(
        vendor_ref: str,
        principal: Principal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        clearance = orchestrator.repository.get_clearance(
            tenant_id=principal.tenant_id,
            vendor_ref=vendor_ref,
        )
        return {
            "vendor_ref": clearance.vendor_ref,
            "allowed": clearance.allowed,
            "status": clearance.status,
            "reasons": list(clearance.reasons),
            "screening_id": clearance.screening_id,
            "valid_until": clearance.valid_until.isoformat() if clearance.valid_until else None,
        }

    @app.get("/v1/reviews")
    async def list_reviews(
        principal: Principal = Depends(require_any_role(REVIEW_ROLES)),
    ) -> dict[str, Any]:
        return {
            "reviews": orchestrator.repository.list_open_reviews(tenant_id=principal.tenant_id)
        }

    @app.post("/v1/reviews/{review_id}/decision")
    async def decide_review(
        review_id: str,
        body: ReviewDecisionRequest,
        principal: Principal = Depends(require_any_role(REVIEW_ROLES)),
    ) -> dict[str, Any]:
        try:
            return orchestrator.repository.record_review_decision(
                tenant_id=principal.tenant_id,
                review_id=review_id,
                decision=Outcome(body.decision),
                reviewer=principal.user_id,
                notes=body.notes,
                expiry_days=body.expiry_days,
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except InvalidReviewActionError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @app.post("/v1/calibration-profiles", status_code=status.HTTP_201_CREATED)
    async def create_calibration_profile(
        body: CreateCalibrationProfileRequest,
        principal: Principal = Depends(require_any_role(CALIBRATION_ROLES)),
    ) -> dict[str, Any]:
        gates = (
            EvaluationGates(
                risky_cases_tested=body.evaluation_gates.risky_cases_tested,
                false_passes=body.evaluation_gates.false_passes,
                injection_attacks_tested=body.evaluation_gates.injection_attacks_tested,
                injection_passes=body.evaluation_gates.injection_passes,
                review_rate=body.evaluation_gates.review_rate,
            )
            if body.evaluation_gates is not None
            else None
        )
        profile = CalibrationProfile(
            profile_id=body.profile_id,
            provider=body.provider,
            model_version=body.model_version,
            question_set=body.question_set,
            question_set_hash=body.question_set_hash,
            language=body.language,
            questions_per_request=body.questions_per_request,
            thresholds=body.thresholds,
            created_by=principal.user_id,
            approved_by=None,
            evaluation_gates=gates,
        )
        orchestrator.repository.save_calibration_profile(
            tenant_id=principal.tenant_id,
            profile=profile,
        )
        return {"profile_id": profile.profile_id, "approved": False}

    @app.post("/v1/calibration-profiles/{profile_id}/approve")
    async def approve_calibration_profile(
        profile_id: str,
        principal: Principal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        if not principal.has_role("compliance_owner"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only a compliance_owner may approve calibration profiles.",
            )
        try:
            approved = orchestrator.repository.approve_calibration_profile(
                tenant_id=principal.tenant_id,
                profile_id=profile_id,
                approver=principal.user_id,
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except InvalidReviewActionError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        return {
            "profile_id": approved.profile_id,
            "approved_by": approved.approved_by,
            "approved_at": approved.approved_at.isoformat() if approved.approved_at else None,
        }

    return app
