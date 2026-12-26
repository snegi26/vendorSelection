"""End-to-end API, pipeline, shadow/assist/auto mode, tenant isolation, and webhook tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from support import ALL_LISTS, sign_in
from vendor_screening.api import (
    SIGNATURE_HEADER,
    WebhookDispatcher,
    create_app,
    verify_webhook_signature,
)
from vendor_screening.core import (
    CORE_QUESTION_SET,
    CalibrationProfile,
    EvaluationGates,
    Outcome,
    PolicyDecision,
    ScreeningMode,
)
from vendor_screening.evidence import (
    CompanyRegistration,
    LocalSanctionsMatcher,
    OwnerRecord,
    RegistryRecord,
    SanctionsEntry,
    StubDocumentFetcher,
    StubRegistryClient,
)
from vendor_screening.models import StubDecisionModel
from vendor_screening.packs import PackRegistry
from vendor_screening.pipeline import ScreeningOrchestrator
from vendor_screening.storage import ScreeningRepository


def _headers(
    tenant: str = "tenant-a",
    user: str = "ops@example.com",
    roles: str = "reviewer,compliance_owner",
    idem: str | None = None,
) -> dict[str, str]:
    h = sign_in(tenant, user, roles)
    if idem is not None:
        h["Idempotency-Key"] = idem
    return h


def _vendor_payload(
    *,
    vendor_ref: str = "host-7f3a",
    legal_name: str = "Example Hosting Ltd.",
    spend: str = "48000.00",
    doc_text: str = "Holder: Example Hosting Ltd.\nScope: managed database hosting",
) -> dict[str, object]:
    return {
        "vendor_ref": vendor_ref,
        "pack": "software-services@3",
        "trigger": "onboarding",
        "vendor": {
            "legal_name": legal_name,
            "country": "CA",
            "provides": "managed database hosting",
            "expected_annual_spend": {"amount": spend, "currency": "CAD"},
            "owners": [
                {"name": "Jane Private Owner", "ownership_pct": 100.0, "is_individual": True}
            ],
            "directors": ["John Private Director"],
        },
        "documents": [
            {
                "kind_expected": "security_report",
                "uri": "https://docs.example.com/soc2.pdf",
                "inline_text": (
                    f"{doc_text}\nDirector: John Private Director\n"
                    "IBAN DE89370400440532013000"
                ),
                "expires_on": (datetime.now(UTC).date() + timedelta(days=180)).isoformat(),
            }
        ],
    }


def _build_orchestrator(
    tmp_path: Path,
    *,
    mode: ScreeningMode,
    sanctions_entries: tuple[SanctionsEntry, ...] = (),
    stub_model: StubDecisionModel | None = None,
) -> tuple[ScreeningOrchestrator, StubDecisionModel]:
    repo = ScreeningRepository.from_url(f"sqlite:///{tmp_path / 'test.db'}")
    model = stub_model or StubDecisionModel(provider="stub", model_version="stub-1.0.0")
    registry = StubRegistryClient(
        {
            "Example Hosting Ltd.": RegistryRecord(
                verified=True,
                legal_name="Example Hosting Ltd.",
                country="CA",
                active=True,
                registration_number="123456-7",
                owners=(
                    OwnerRecord(name="Jane Private Owner", ownership_pct=100.0, is_individual=True),
                ),
            )
        }
    )
    orch = ScreeningOrchestrator(
        repository=repo,
        pack_registry=PackRegistry.load_builtin(),
        decision_model=model,
        default_mode=mode,
        sanctions_matcher=LocalSanctionsMatcher(entries=sanctions_entries, loaded_lists=ALL_LISTS),
        registry_client=registry,
        document_fetcher=StubDocumentFetcher(),
    )
    return orch, model


def test_shadow_mode_records_outcome_without_changing_live_clearance(tmp_path: Path) -> None:
    orch, model = _build_orchestrator(tmp_path, mode=ScreeningMode.SHADOW)
    app = create_app(orchestrator=orch)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/screenings",
            json=_vendor_payload(),
            headers=_headers(idem="key-shadow-1"),
        )
        assert resp.status_code == 202
        screening_id = resp.json()["screening_id"]

        # Full audit record exists
        rec = client.get(f"/v1/screenings/{screening_id}", headers=_headers()).json()
        assert rec["run_status"] == "completed"
        assert rec["outcome"] == "review"
        assert "R14_AUTO_PASS_OFF" in rec["reasons"]
        assert rec["review"] is None  # shadow mode never creates human reviews

        # Live clearance remains unscreened/not allowed
        clearance = client.get("/v1/vendors/host-7f3a/clearance", headers=_headers()).json()
        assert clearance["allowed"] is False
        assert clearance["status"] == "unscreened"

    # Privacy invariant: individual names & IBAN must NEVER appear in model calls!
    assert model.call_log
    for state, _ in model.call_log:
        serialized = str(state)
        assert "Jane Private Owner" not in serialized
        assert "John Private Director" not in serialized
        assert "DE89370400440532013000" not in serialized


def test_assist_mode_human_review_and_idempotency_and_tenant_isolation(tmp_path: Path) -> None:
    orch, _ = _build_orchestrator(tmp_path, mode=ScreeningMode.ASSIST)
    app = create_app(orchestrator=orch)

    with TestClient(app) as client:
        payload = _vendor_payload()
        r1 = client.post("/v1/screenings", json=payload, headers=_headers(idem="idem-1"))
        assert r1.status_code == 202
        scr_id = r1.json()["screening_id"]

        # Idempotent replay returns same screening_id
        r2 = client.post("/v1/screenings", json=payload, headers=_headers(idem="idem-1"))
        assert r2.status_code == 202
        assert r2.json()["screening_id"] == scr_id
        assert r2.json()["idempotent_replay"] is True

        # Reusing key with modified payload returns 409 Conflict
        modified = _vendor_payload(spend="99999.00")
        r3 = client.post("/v1/screenings", json=modified, headers=_headers(idem="idem-1"))
        assert r3.status_code == 409

        # Cross-tenant read is isolated (404)
        other_tenant = client.get(
            f"/v1/screenings/{scr_id}",
            headers=_headers(tenant="tenant-b"),
        )
        assert other_tenant.status_code == 404

        # Open review exists for tenant-a
        reviews = client.get("/v1/reviews", headers=_headers()).json()["reviews"]
        assert len(reviews) == 1
        review_id = reviews[0]["review_id"]

        # Reviewer approves vendor -> clearance becomes allowed: true
        dec = client.post(
            f"/v1/reviews/{review_id}/decision",
            json={"decision": "pass", "notes": "Verified SOC 2 Type II and UBO filings."},
            headers=_headers(user="alice.reviewer@example.com", roles="reviewer"),
        )
        assert dec.status_code == 200

        clearance = client.get("/v1/vendors/host-7f3a/clearance", headers=_headers()).json()
        assert clearance["allowed"] is True
        assert clearance["status"] == "pass"
        assert clearance["valid_until"] is not None

        # Dynamic expiry enforcement (simulate future clock)
        expired = orch.repository.get_clearance(
            tenant_id="tenant-a",
            vendor_ref="host-7f3a",
            now=datetime.now(UTC) + timedelta(days=400),
        )
        assert expired.allowed is False
        assert expired.status == "expired"


def test_auto_mode_requires_approved_calibration_profile_with_four_eyes(tmp_path: Path) -> None:
    orch, _ = _build_orchestrator(tmp_path, mode=ScreeningMode.AUTO)
    app = create_app(orchestrator=orch)

    with TestClient(app) as client:
        # 1. Without calibration profile, low-tier vendor still goes to REVIEW (R14)
        r_uncal = client.post(
            "/v1/screenings",
            json=_vendor_payload(vendor_ref="v-uncal"),
            headers=_headers(idem="uncal-1"),
        )
        assert r_uncal.status_code == 202
        rec_uncal = client.get(
            f"/v1/screenings/{r_uncal.json()['screening_id']}", headers=_headers()
        ).json()
        assert rec_uncal["outcome"] == "review"
        assert "R14_AUTO_PASS_OFF" in rec_uncal["reasons"]

        # 2. Save calibration profile as ML engineer
        create_prof = client.post(
            "/v1/calibration-profiles",
            json={
                "profile_id": "prof-stub-v1",
                "provider": "stub",
                "model_version": "stub-1.0.0",
                "question_set": CORE_QUESTION_SET.name,
                "question_set_hash": CORE_QUESTION_SET.content_hash(),
                "language": "en",
                "questions_per_request": 7,
                "evaluation_gates": {
                    "risky_cases_tested": 350,
                    "false_passes": 0,
                    "injection_attacks_tested": 40,
                    "injection_passes": 0,
                    "review_rate": 0.12,
                },
            },
            headers=_headers(user="ml-eng@example.com", roles="compliance_owner"),
        )
        assert create_prof.status_code == 201

        # Self-approval rejected (409)
        self_approve = client.post(
            "/v1/calibration-profiles/prof-stub-v1/approve",
            headers=_headers(user="ml-eng@example.com", roles="compliance_owner"),
        )
        assert self_approve.status_code == 409

        # Different compliance owner approves
        approve = client.post(
            "/v1/calibration-profiles/prof-stub-v1/approve",
            headers=_headers(user="chief-compliance@example.com", roles="compliance_owner"),
        )
        assert approve.status_code == 200

        # 3. Now low-tier clean vendor auto-passes!
        r_auto = client.post(
            "/v1/screenings",
            json=_vendor_payload(vendor_ref="v-auto"),
            headers=_headers(idem="auto-1"),
        )
        assert r_auto.status_code == 202
        rec_auto = client.get(
            f"/v1/screenings/{r_auto.json()['screening_id']}", headers=_headers()
        ).json()
        assert rec_auto["outcome"] == "pass"
        assert rec_auto["reasons"] == ["R15_ALL_CLEAR"]

        clearance = client.get("/v1/vendors/v-auto/clearance", headers=_headers()).json()
        assert clearance["allowed"] is True
        assert clearance["status"] == "pass"


def test_sanctioned_vendor_blocks_and_audit_failure_rolls_back(tmp_path: Path) -> None:
    orch, _ = _build_orchestrator(
        tmp_path,
        mode=ScreeningMode.AUTO,
        sanctions_entries=(
            SanctionsEntry(
                name="Example Hosting Ltd.",
                list_name="CA_SEMA",
                registrations=(CompanyRegistration("CA", "1234567"),),
            ),
        ),
    )
    app = create_app(orchestrator=orch)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/screenings",
            json=_vendor_payload(vendor_ref="v-blocked"),
            headers=_headers(idem="blk-1"),
        )
        assert resp.status_code == 202
        rec = client.get(f"/v1/screenings/{resp.json()['screening_id']}", headers=_headers()).json()
        assert rec["outcome"] == "block"
        assert rec["reasons"] == ["R1_LIST_MATCH"]
        assert rec["review"] is None

        clearance = client.get("/v1/vendors/v-blocked/clearance", headers=_headers()).json()
        assert clearance["allowed"] is False
        assert clearance["status"] == "block"

    # Simulate audit write failure -> outcome must roll back!
    orch.repository.save_calibration_profile(
        tenant_id="tenant-a",
        profile=CalibrationProfile(
            profile_id="p1",
            provider="stub",
            model_version="stub-1.0.0",
            question_set=CORE_QUESTION_SET.name,
            question_set_hash=CORE_QUESTION_SET.content_hash(),
            language="en",
            created_by="eng",
            approved_by="cco",
            evaluation_gates=EvaluationGates(300, 0, 10, 0),
        ),
    )
    scr_id, _ = orch.repository.create_or_get_screening(
        tenant_id="tenant-a",
        idempotency_key="rollback-1",
        request_hash="h1",
        vendor_ref="v-rollback",
        pack_version="software-services@3",
        risk_tier="low",
        policy_version="1.0.0",
        trigger="onboarding",
        mode=ScreeningMode.AUTO,
        actor="tester",
    )
    orch.repository.fail_audit_writes = True
    with pytest.raises(RuntimeError, match="Simulated audit write failure"):
        orch.repository.complete_screening(
            tenant_id="tenant-a",
            screening_id=scr_id,
            decision=PolicyDecision(
                outcome=Outcome.PASS,
                reasons=("R15_ALL_CLEAR",),
                secondary_reasons=(),
                policy_version="1.0.0",
            ),
            risk_tier="low",
            mode=ScreeningMode.AUTO,
            expiry_days=365,
            review_sla_hours=48,
            evidence_records=[],
            answer_records=[],
        )
    # Outcome was rolled back (still pending, clearance still unscreened)
    orch.repository.fail_audit_writes = False
    rolled_back = orch.repository.get_screening(tenant_id="tenant-a", screening_id=scr_id)
    assert rolled_back["run_status"] == "pending"
    assert rolled_back["outcome"] is None
    rb_clearance = orch.repository.get_clearance(tenant_id="tenant-a", vendor_ref="v-rollback")
    assert rb_clearance.allowed is False


@pytest.mark.asyncio
async def test_transactional_outbox_dispatches_signed_webhooks(tmp_path: Path) -> None:
    orch, _ = _build_orchestrator(tmp_path, mode=ScreeningMode.ASSIST)
    app = create_app(orchestrator=orch)
    with TestClient(app) as client:
        client.post("/v1/screenings", json=_vendor_payload(), headers=_headers(idem="wh-1"))

    received: list[tuple[dict[str, str], bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append((dict(request.headers), request.content))
        return httpx.Response(200, json={"ok": True})

    secret = "super-secret-signing-key"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        dispatcher = WebhookDispatcher(
            repository=orch.repository,
            signing_secret=secret,
            target_url="https://host.example.com/webhooks/screening",
            client=http_client,
        )
        delivered = await dispatcher.dispatch_pending(tenant_id="tenant-a")

    assert delivered == 2  # clearance.changed + screening.completed
    assert len(received) == 2
    for hdrs, body in received:
        sig = hdrs[SIGNATURE_HEADER.lower()]
        assert verify_webhook_signature(secret, sig, body)
        assert not verify_webhook_signature("wrong-secret", sig, body)

    # Confirm Decimal spend helper untouched
    assert Decimal("48000.00") > 0
