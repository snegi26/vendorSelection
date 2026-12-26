"""QA-lead coverage tests for evidence, packs, pipeline failures, storage, API, and workbench."""

from __future__ import annotations

import socket
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from support import sign_in
from vendor_screening.api import (
    WebhookDispatcher,
    create_app,
    sign_webhook_payload,
    verify_webhook_signature,
)
from vendor_screening.core import Outcome, ScreeningMode, TradeDirection
from vendor_screening.evals import (
    CasePrediction,
    LabeledVendorCase,
    compute_calibration_bands,
    evaluate_variant,
    generate_benchmark_splits,
    hill_climb_thresholds,
)
from vendor_screening.evidence import (
    CrossReadFinding,
    DocumentInput,
    EvidenceDocument,
    ExtractedFact,
    LocalSanctionsMatcher,
    NewsArticle,
    OwnerRecord,
    QuestionnaireItem,
    RegistryRecord,
    SanctionsEntry,
    StubCrossReader,
    StubDocumentFetcher,
    StubFactExtractor,
    StubNewsClient,
    TradeProfile,
    UnsafeDocumentURIError,
    VendorProfile,
    validate_document_uri,
    verify_extracted_quotes,
)
from vendor_screening.models import StubDecisionModel
from vendor_screening.packs import PackRegistry, load_pack_from_dict, load_pack_from_file
from vendor_screening.pipeline import ScreeningOrchestrator, ScreeningRequestData
from vendor_screening.storage import (
    InvalidReviewActionError,
    NotFoundError,
    ScreeningRepository,
)


def _headers(
    tenant: str = "t1",
    user: str = "u1",
    roles: str = "reviewer,compliance_owner",
    idem: str | None = None,
) -> dict[str, str]:
    h = sign_in(tenant, user, roles)
    if idem is not None:
        h["Idempotency-Key"] = idem
    return h


def test_ssrf_dns_resolution_and_empty_hostname(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(UnsafeDocumentURIError):
        validate_document_uri("https:///no-host")

    # DNS resolves to private IP -> blocked
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", 443))],
    )
    with pytest.raises(UnsafeDocumentURIError):
        validate_document_uri("https://rebind.example.com/doc.pdf", resolve_dns=True)

    # DNS resolution failure -> blocked
    def fail_dns(host: str, port: int, type: int = 0) -> list[object]:
        raise socket.gaierror("nxdomain")

    monkeypatch.setattr(socket, "getaddrinfo", fail_dns)
    with pytest.raises(UnsafeDocumentURIError):
        validate_document_uri("https://missing.example.com/doc.pdf", resolve_dns=True)

    # Public IP passes
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    assert (
        validate_document_uri("https://public.example.com/doc.pdf", resolve_dns=True)
        == "https://public.example.com/doc.pdf"
    )


@pytest.mark.asyncio
async def test_evidence_quote_empty_sanctions_candidates_and_stubs() -> None:
    qres = verify_extracted_quotes("Some text", [ExtractedFact("x", "y", "   ", "ev_1")])
    assert qres.error_count == 1

    matcher = LocalSanctionsMatcher(
        entries=(
            SanctionsEntry(name="Acme Holdings", list_name="CA_SEMA"),
            SanctionsEntry(name="Ivan Suspect", list_name="US_OFAC", entity_type="individual"),
        )
    )
    vendor = VendorProfile(
        vendor_ref="v1",
        legal_name="Acme Holdingz Ltd.",  # fuzzy candidate
        country="CA",
        provides="goods",
        expected_annual_spend_amount=Decimal("1000"),
        owners=(OwnerRecord(name="   ", ownership_pct=100.0),),
        directors=("Ivan Suspect",),
    )
    sres = await matcher.check(vendor, lists=("CA_SEMA", "US_OFAC"))
    # The company, the director, and the owner whose blank name cannot be checked.
    assert sres.open_list_candidates == 3
    assert any(m.subject_role == "director" and m.match_type == "confirmed" for m in sres.matches)

    # StubDocumentFetcher URI lookup & FileNotFoundError
    fetcher = StubDocumentFetcher({"https://docs.example.com/a.pdf": "Holder: A"})
    doc = await fetcher.fetch(DocumentInput("security_report", "https://docs.example.com/a.pdf"))
    assert doc.text == "Holder: A"
    with pytest.raises(FileNotFoundError):
        await fetcher.fetch(DocumentInput("security_report", "https://docs.example.com/miss.pdf"))

    # StubCrossReader conflicting owners across two docs
    cross = StubCrossReader()
    findings = await cross.cross_read(
        vendor,
        [
            ExtractedFact("owner", "Alice", "Owner: Alice", "ev_1"),
            ExtractedFact("owner", "Bob", "Owner: Bob", "ev_2"),
        ],
        [],
        [],
    )
    assert len(findings) == 1 and findings[0].is_conflict


def test_pack_validation_edge_cases(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        load_pack_from_file(bad_yaml)

    with pytest.raises(ValueError):
        load_pack_from_dict(
            {
                "name": "p",
                "version": 1,
                "industry": "i",
                "required_documents": ["doc"],
                "sanctions_lists": ["CA_SEMA"],
                "expiry_days": 30,
                "risk_tiers": {
                    "currency": "CAD",
                    "low_max_annual_spend": "50000",
                    "medium_max_annual_spend": "10000",  # invalid: low >= medium
                },
            }
        )

    with pytest.raises(ValueError):
        load_pack_from_dict(
            {
                "name": "p",
                "version": 1,
                "industry": "i",
                "required_documents": ["doc"],
                "sanctions_lists": ["CA_SEMA"],
                "expiry_days": 30,
                "risk_tiers": {
                    "currency": "CAD",
                    "low_max_annual_spend": "10000",
                    "medium_max_annual_spend": "50000",
                },
                "review_rules": [
                    {
                        "code": "BAD_PREFIX",
                        "description": "missing PACK_",
                        "field": "country",
                        "operator": "in",
                        "value": ["CA"],
                    }
                ],
            }
        )

    # Exercise country, trade_direction, origin_countries, destination_countries rules
    custom_pack = load_pack_from_dict(
        {
            "name": "custom-trade",
            "version": 1,
            "industry": "trade",
            "required_documents": ["doc"],
            "sanctions_lists": ["CA_SEMA"],
            "expiry_days": 30,
            "risk_tiers": {
                "currency": "CAD",
                "low_max_annual_spend": "10000",
                "medium_max_annual_spend": "50000",
            },
            "review_rules": [
                {
                    "code": "PACK_COUNTRY",
                    "description": "d",
                    "field": "country",
                    "operator": "in",
                    "value": ["CA"],
                },
                {
                    "code": "PACK_DIR",
                    "description": "d",
                    "field": "trade_direction",
                    "operator": "in",
                    "value": ["import"],
                },
                {
                    "code": "PACK_ORIG",
                    "description": "d",
                    "field": "origin_countries",
                    "operator": "intersects",
                    "value": ["BR"],
                },
                {
                    "code": "PACK_DEST",
                    "description": "d",
                    "field": "destination_countries",
                    "operator": "intersects",
                    "value": ["US"],
                },
            ],
        }
    )
    v = VendorProfile(
        vendor_ref="v1",
        legal_name="Test",
        country="CA",
        provides="x",
        expected_annual_spend_amount=Decimal("25000"),
        trade=TradeProfile(
            trade_direction=TradeDirection.IMPORT,
            origin_countries=("BR",),
            destination_countries=("US",),
        ),
    )
    assert set(custom_pack.evaluate_pack_review_rules(v)) == {
        "PACK_COUNTRY",
        "PACK_DIR",
        "PACK_ORIG",
        "PACK_DEST",
    }
    assert custom_pack.determine_risk_tier(v).value == "medium"

    reg = PackRegistry()
    with pytest.raises(KeyError):
        reg.get("nonexistent@1")


@pytest.mark.asyncio
async def test_orchestrator_failure_paths_news_questionnaire_and_company_list_context(
    tmp_path: Path,
) -> None:
    repo = ScreeningRepository.from_url(f"sqlite:///{tmp_path / 'orch.db'}")
    model = StubDecisionModel(provider="stub", model_version="stub-1.0.0", refusals={"DOC_HOLDER"})

    class FailingRegistry:
        async def lookup(self, vendor: VendorProfile) -> RegistryRecord:
            raise RuntimeError("registry down")

    class FailingExtractor(StubFactExtractor):
        async def extract(self, doc: EvidenceDocument) -> list[ExtractedFact]:
            raise RuntimeError("extractor down")

    class FailingCrossReader:
        async def cross_read(
            self,
            vendor: VendorProfile,
            facts: list[ExtractedFact],
            documents: list[EvidenceDocument],
            questionnaire: list[QuestionnaireItem],
        ) -> list[CrossReadFinding]:
            raise RuntimeError("cross read down")

    news_article = NewsArticle(
        evidence_id="news_1",
        source="reuters",
        url="https://news.example.com/1",
        title="Compliance review",
        text="Clean company report",
        content_hash="abc123",
        published_at=datetime.now(UTC),
        retrieved_at=datetime.now(UTC),
    )
    orch = ScreeningOrchestrator(
        repository=repo,
        pack_registry=PackRegistry.load_builtin(),
        decision_model=model,
        default_mode=ScreeningMode.ASSIST,
        sanctions_matcher=LocalSanctionsMatcher(
            entries=(SanctionsEntry(name="Fuzzy Trade Corp", list_name="CA_SEMA"),)
        ),
        registry_client=FailingRegistry(),
        news_client=StubNewsClient({"v_fail": [news_article]}),
        document_fetcher=StubDocumentFetcher(),
        fact_extractor=FailingExtractor(),
        cross_reader=FailingCrossReader(),
    )

    scr_id, _ = repo.create_or_get_screening(
        tenant_id="t1",
        idempotency_key="k1",
        request_hash="h1",
        vendor_ref="v_fail",
        pack_version="software-services@3",
        risk_tier="low",
        policy_version="1.0.0",
        trigger="onboarding",
        mode=ScreeningMode.ASSIST,
        actor="tester",
    )
    req = ScreeningRequestData(
        vendor=VendorProfile(
            vendor_ref="v_fail",
            legal_name="Fuzzy Tradex Corp",  # triggers company-only candidate LIST_CONTEXT
            country="CA",
            provides="hosting",
            expected_annual_spend_amount=Decimal("1000"),
            owners=(OwnerRecord(name="Jane Secret", ownership_pct=100.0, is_individual=True),),
        ),
        pack_id="software-services@3",
        documents=(
            DocumentInput(
                "security_report", "https://docs.example.com/ok.pdf", inline_text="Holder: X"
            ),
            DocumentInput("security_report", "https://127.0.0.1/ssrf.pdf"),  # SSRF error -> R8
        ),
        questionnaire=(
            QuestionnaireItem("qa_1", "Do you encrypt?", "Yes", related_excerpt="AES-256"),
        ),
    )
    res = await orch.execute_screening(tenant_id="t1", screening_id=scr_id, request=req)
    assert res.decision.outcome == Outcome.REVIEW
    assert "R3_OPEN_LIST_CANDIDATE" in res.decision.reasons
    assert "R7_NOT_INDEPENDENTLY_VERIFIED" in res.decision.reasons
    assert "R8_EVIDENCE_ERROR" in res.decision.reasons

    # Also test news_client throwing exception -> R8
    class FailingNews:
        async def search(self, vendor: VendorProfile) -> list[NewsArticle]:
            raise RuntimeError("news down")

    orch.news_client = FailingNews()
    scr_id2, _ = repo.create_or_get_screening(
        tenant_id="t1",
        idempotency_key="k2",
        request_hash="h2",
        vendor_ref="v_fail2",
        pack_version="software-services@3",
        risk_tier="low",
        policy_version="1.0.0",
        trigger="onboarding",
        mode=ScreeningMode.ASSIST,
        actor="tester",
    )
    res2 = await orch.execute_screening(
        tenant_id="t1",
        screening_id=scr_id2,
        request=ScreeningRequestData(
            vendor=req.vendor, pack_id="software-services@3", documents=()
        ),
    )
    assert "R8_EVIDENCE_ERROR" in res2.decision.reasons


def test_storage_review_errors_escalation_and_webhook_failure_dead_letter(tmp_path: Path) -> None:
    repo = ScreeningRepository.from_url(f"sqlite:///{tmp_path / 'store.db'}")
    with pytest.raises(NotFoundError):
        repo.complete_screening(
            tenant_id="t1",
            screening_id="missing",
            decision=Outcome.REVIEW and __import__(
                "vendor_screening.core.types", fromlist=["PolicyDecision"]
            ).PolicyDecision(Outcome.REVIEW, ("R14_AUTO_PASS_OFF",), (), "1.0.0"),
            risk_tier="low",
            mode=ScreeningMode.ASSIST,
            expiry_days=30,
            review_sla_hours=24,
            evidence_records=[],
            answer_records=[],
        )

    # Create a review & test invalid review actions + escalation
    scr_id, _ = repo.create_or_get_screening(
        tenant_id="t1",
        idempotency_key="rk1",
        request_hash="rh1",
        vendor_ref="vr1",
        pack_version="software-services@3",
        risk_tier="low",
        policy_version="1.0.0",
        trigger="onboarding",
        mode=ScreeningMode.ASSIST,
        actor="u1",
    )
    from vendor_screening.core import PolicyDecision

    done = repo.complete_screening(
        tenant_id="t1",
        screening_id=scr_id,
        decision=PolicyDecision(Outcome.REVIEW, ("R14_AUTO_PASS_OFF",), (), "1.0.0"),
        risk_tier="low",
        mode=ScreeningMode.ASSIST,
        expiry_days=30,
        review_sla_hours=1,
        evidence_records=[],
        answer_records=[],
    )
    rev_id = str(done["review_id"])

    with pytest.raises(InvalidReviewActionError):
        repo.record_review_decision(
            tenant_id="t1", review_id=rev_id, decision=Outcome.REVIEW, reviewer="u1", notes="ok"
        )
    with pytest.raises(InvalidReviewActionError):
        repo.record_review_decision(
            tenant_id="t1", review_id=rev_id, decision=Outcome.PASS, reviewer="  ", notes="ok"
        )
    with pytest.raises(InvalidReviewActionError):
        repo.record_review_decision(
            tenant_id="t1", review_id=rev_id, decision=Outcome.PASS, reviewer="u1", notes="  "
        )
    with pytest.raises(NotFoundError):
        repo.record_review_decision(
            tenant_id="t1", review_id="no_rev", decision=Outcome.PASS, reviewer="u1", notes="ok"
        )
    with pytest.raises(NotFoundError):
        repo.approve_calibration_profile(tenant_id="t1", profile_id="no_prof", approver="cco")

    # Overdue SLA escalation keeps vendor uncleared
    escalated = repo.escalate_overdue_reviews(
        tenant_id="t1", now=datetime.now(UTC) + timedelta(hours=5)
    )
    assert escalated == [rev_id]
    assert repo.get_clearance(tenant_id="t1", vendor_ref="vr1").allowed is False

    # Decide once, then second decision rejected as already decided
    repo.record_review_decision(
        tenant_id="t1", review_id=rev_id, decision=Outcome.BLOCK, reviewer="u1", notes="rejected"
    )
    with pytest.raises(InvalidReviewActionError):
        repo.record_review_decision(
            tenant_id="t1", review_id=rev_id, decision=Outcome.PASS, reviewer="u2", notes="retry"
        )

    # Webhook signature edge cases
    assert not verify_webhook_signature("sec", "bad-header", b"{}")
    assert not verify_webhook_signature("sec", "t=notint,v1=abc", b"{}")
    old_sig = sign_webhook_payload("sec", int(time.time()) - 9999, b"{}")
    assert not verify_webhook_signature("sec", old_sig, b"{}")


@pytest.mark.asyncio
async def test_webhook_dispatcher_empty_http_error_and_dead_letter(tmp_path: Path) -> None:
    repo = ScreeningRepository.from_url(f"sqlite:///{tmp_path / 'wh.db'}")
    dispatcher = WebhookDispatcher(
        repository=repo,
        signing_secret="s",
        target_url="https://hook.example.com",
    )
    assert await dispatcher.dispatch_pending(tenant_id="t1") == 0

    scr_id, _ = repo.create_or_get_screening(
        tenant_id="t1",
        idempotency_key="wk1",
        request_hash="wh1",
        vendor_ref="vw1",
        pack_version="software-services@3",
        risk_tier="low",
        policy_version="1.0.0",
        trigger="onboarding",
        mode=ScreeningMode.SHADOW,
        actor="u1",
    )
    from vendor_screening.core import PolicyDecision

    repo.complete_screening(
        tenant_id="t1",
        screening_id=scr_id,
        decision=PolicyDecision(Outcome.REVIEW, ("R14_AUTO_PASS_OFF",), (), "1.0.0"),
        risk_tier="low",
        mode=ScreeningMode.SHADOW,
        expiry_days=30,
        review_sla_hours=24,
        evidence_records=[],
        answer_records=[],
    )

    # Non-2xx & network error mark failed until dead_letter
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(500))
    ) as client:
        d500 = WebhookDispatcher(
            repository=repo,
            signing_secret="s",
            target_url="https://hook.example.com",
            client=client,
        )
        assert await d500.dispatch_pending(tenant_id="t1") == 0

    def net_fail(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    async with httpx.AsyncClient(transport=httpx.MockTransport(net_fail)) as client:
        dnet = WebhookDispatcher(
            repository=repo,
            signing_secret="s",
            target_url="https://hook.example.com",
            client=client,
        )
        for _ in range(4):
            await dnet.dispatch_pending(tenant_id="t1")

    # After 5 failed attempts, outbox item moved to dead_letter (no longer pending)
    assert repo.list_pending_outbox_events(tenant_id="t1") == []


def test_api_auth_validation_rbac_and_workbench_and_hill_climbing(tmp_path: Path) -> None:
    repo = ScreeningRepository.from_url(f"sqlite:///{tmp_path / 'api.db'}")
    orch = ScreeningOrchestrator(
        repository=repo,
        pack_registry=PackRegistry.load_builtin(),
        decision_model=StubDecisionModel(),
        default_mode=ScreeningMode.ASSIST,
    )
    app = create_app(orchestrator=orch)

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        # Missing auth headers -> 401
        assert client.get("/v1/packs").status_code == 401
        assert client.get("/v1/packs", headers={"X-Tenant-Id": "t1"}).status_code == 401
        assert (
            client.post(
                "/v1/workbench/test-model", headers=_headers(roles="reviewer"), json={}
            ).status_code
            == 403
        )

        # Missing Idempotency-Key -> 400
        base_body = {
            "vendor_ref": "v1",
            "pack": "software-services@3",
            "vendor": {
                "legal_name": "Acme",
                "country": "CA",
                "provides": "saas",
                "expected_annual_spend": {"amount": "1000", "currency": "CAD"},
            },
        }
        assert client.post("/v1/screenings", json=base_body, headers=_headers()).status_code == 400

        # Unknown pack -> 400
        bad_pack = dict(base_body, pack="no-such-pack@9")
        assert (
            client.post("/v1/screenings", json=bad_pack, headers=_headers(idem="i1")).status_code
            == 400
        )

        # Looser mode_override -> 400
        looser = dict(base_body, mode_override="auto")
        assert (
            client.post("/v1/screenings", json=looser, headers=_headers(idem="i2")).status_code
            == 400
        )

        # RBAC 403 for user without reviewer/compliance_owner role
        no_role = _headers(roles="viewer")
        assert client.get("/v1/reviews", headers=no_role).status_code == 403
        assert (
            client.post(
                "/v1/reviews/rev_1/decision",
                json={"decision": "pass", "notes": "trying"},
                headers=no_role,
            ).status_code
            == 403
        )
        assert (
            client.post("/v1/calibration-profiles/p1/approve", headers=no_role).status_code == 403
        )

        # 404 on unknown review & unknown profile
        assert (
            client.post(
                "/v1/reviews/rev_missing/decision",
                json={"decision": "pass", "notes": "valid note"},
                headers=_headers(),
            ).status_code
            == 404
        )
        missing_prof = client.post(
            "/v1/calibration-profiles/p_missing/approve", headers=_headers()
        )
        assert missing_prof.status_code == 404

        # Workbench HTML UI & Dry-Run API
        wb_html = client.get("/workbench")
        assert wb_html.status_code == 200
        assert "Vendor Screening QA Workbench" in wb_html.text

        dry_clean = client.post(
            "/v1/workbench/test-model",
            headers=_headers(),
            json={
                "pack": "food-trade@1",
                "model_profile": "stub_clean",
                "kind_expected": "food_safety_certificate",
                "document_text": "Holder: Clean Co\nIBAN DE89370400440532013000",
                "individual_names": ["Secret Owner"],
            },
        )
        assert dry_clean.status_code == 200
        body_clean = dry_clean.json()
        assert body_clean["dry_run"] is True
        assert "[REDACTED_IBAN]" in body_clean["redacted_text"]
        assert body_clean["decision"]["outcome"] == "pass"

        dry_biased = client.post(
            "/v1/workbench/test-model",
            headers=_headers(),
            json={
                "pack": "software-services@3",
                "model_profile": "stub_order_biased",
                "kind_expected": "security_report",
            },
        )
        assert dry_biased.status_code == 200
        assert dry_biased.json()["order_inconsistencies"] >= 1
        assert dry_biased.json()["decision"]["outcome"] == "review"

        assert (
            client.post(
                "/v1/workbench/test-model", headers=_headers(), json={"pack": "missing@1"}
            ).status_code
            == 400
        )

        # Workbench Hill-Climbing API
        hc_resp = client.post(
            "/v1/workbench/hill-climb",
            headers=_headers(),
            json={"seed": 42, "clean_per_split": 80, "risky_per_split": 310, "max_rounds": 3},
        )
        assert hc_resp.status_code == 200
        hc_data = hc_resp.json()
        assert hc_data["held_out_after"]["false_passes"] == 0
        assert hc_data["held_out_after"]["injection_passes"] == 0
        assert hc_data["held_out_after"]["passes_auto_pass_gates"] is True
        assert hc_data["review_rate_reduction_held_out"] > 0.0
        assert len(hc_data["trajectory"]) > 0


def test_eval_harness_and_hill_climb_safety_guards() -> None:
    with pytest.raises(ValueError):
        compute_calibration_bands([], num_bands=0)

    with pytest.raises(ValueError, match="Missing predictions"):
        evaluate_variant(
            "v",
            [LabeledVendorCase("c1", "v1", expected_stop=True)],
            [],
        )

    rep = evaluate_variant(
        "v",
        [LabeledVendorCase("c1", "v1", expected_stop=False)],
        [CasePrediction("c1", Outcome.REVIEW, order_inconsistencies=1)],
    )
    assert rep.order_inconsistent_cases == 1

    # Hill climbing MUST reject overlapping vendor_ref across tuning & held-out splits!
    tune, held = generate_benchmark_splits(seed=7, clean_per_split=20, risky_per_split=50)
    with pytest.raises(ValueError, match="split by vendor"):
        hill_climb_thresholds(tune, [tune[0], *held])
