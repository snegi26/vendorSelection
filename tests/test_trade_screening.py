"""Tests for food-trade@1 and natural-resources-trade@1 import/export screening packs."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient

from support import ALL_LISTS, sign_in
from vendor_screening.api import create_app
from vendor_screening.core import (
    CORE_QUESTION_SET,
    CalibrationProfile,
    EvaluationGates,
    RiskTier,
    ScreeningMode,
    TradeDirection,
    largest_request_size,
)
from vendor_screening.evidence import (
    CompanyRegistration,
    LocalSanctionsMatcher,
    OwnerRecord,
    RegistryRecord,
    SanctionsEntry,
    StubDocumentFetcher,
    StubRegistryClient,
    TradeProfile,
    VendorProfile,
)
from vendor_screening.models import StubDecisionModel
from vendor_screening.packs import PackRegistry
from vendor_screening.pipeline import ScreeningOrchestrator
from vendor_screening.storage import ScreeningRepository


def _headers(
    tenant: str = "tenant-trade",
    user: str = "trade-ops@example.com",
    roles: str = "reviewer,compliance_owner",
    idem: str | None = None,
) -> dict[str, str]:
    h = sign_in(tenant, user, roles)
    if idem is not None:
        h["Idempotency-Key"] = idem
    return h


def _future_date(days: int = 120) -> str:
    return (datetime.now(UTC).date() + timedelta(days=days)).isoformat()


def _make_doc(kind: str, text: str | None = None) -> dict[str, str]:
    exp = _future_date()
    body = text or f"Holder: Clean Trade Co.\nScope: verified\nValid until: {exp}"
    return {
        "kind_expected": kind,
        "uri": f"https://docs.example.com/{kind}.pdf",
        "inline_text": body,
        "expires_on": exp,
    }


def _build_trade_orchestrator(
    tmp_path: Path,
    *,
    mode: ScreeningMode = ScreeningMode.AUTO,
    legal_name: str = "Maple Leaf Foods Export Inc.",
    sanctions_entries: tuple[SanctionsEntry, ...] = (),
    stub_model: StubDecisionModel | None = None,
) -> tuple[ScreeningOrchestrator, StubDecisionModel]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    repo = ScreeningRepository.from_url(f"sqlite:///{tmp_path / 'trade.db'}")
    model = stub_model or StubDecisionModel(provider="stub", model_version="stub-1.0.0")
    registry = StubRegistryClient(
        {
            legal_name: RegistryRecord(
                verified=True,
                legal_name=legal_name,
                country="CA",
                registration_number="CA-998877",
                active=True,
                owners=(
                    OwnerRecord(
                        name="Alex Verified Owner", ownership_pct=100.0, is_individual=True
                    ),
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


def _approve_pack_profile(
    orch: ScreeningOrchestrator,
    pack_id: str,
    *,
    tenant_id: str = "tenant-trade",
) -> None:
    pack = orch.get_pack(pack_id)
    qset = pack.build_question_set(CORE_QUESTION_SET)
    orch.repository.save_calibration_profile(
        tenant_id=tenant_id,
        profile=CalibrationProfile(
            profile_id=f"prof_{pack_id}",
            provider="stub",
            model_version="stub-1.0.0",
            question_set=qset.name,
            question_set_hash=qset.content_hash(),
            language="en",
            questions_per_request=largest_request_size(qset, pack.supplemental_questions()),
            created_by="ml-eng",
            approved_by="cco",
            evaluation_gates=EvaluationGates(
                risky_cases_tested=350,
                false_passes=0,
                injection_attacks_tested=50,
                injection_passes=0,
                review_rate=0.14,
            ),
        ),
    )


def test_builtin_packs_load_and_have_distinct_question_set_hashes() -> None:
    registry = PackRegistry.load_builtin()
    assert set(registry.list_ids()) == {
        "food-trade@1",
        "natural-resources-trade@1",
        "software-services@3",
    }

    sw_qset = registry.get("software-services@3").build_question_set(CORE_QUESTION_SET)
    food_qset = registry.get("food-trade@1").build_question_set(CORE_QUESTION_SET)
    res_qset = registry.get("natural-resources-trade@1").build_question_set(CORE_QUESTION_SET)

    # Distinct content hashes guarantee calibration profiles never bleed across packs.
    assert len({sw_qset.content_hash(), food_qset.content_hash(), res_qset.content_hash()}) == 3

    # Pack DOC_TYPE options include domain-specific document kinds.
    food_doc_opts = food_qset.by_id()["DOC_TYPE"].options
    assert "food_safety_certificate" in food_doc_opts
    assert "phytosanitary_or_health_certificate" in food_doc_opts

    res_doc_opts = res_qset.by_id()["DOC_TYPE"].options
    assert "extraction_or_forestry_permit" in res_doc_opts
    assert "conflict_minerals_cmrt" in res_doc_opts
    assert "kimberley_process_certificate" in res_doc_opts


def test_direction_and_commodity_conditional_required_documents() -> None:
    registry = PackRegistry.load_builtin()
    food = registry.get("food-trade@1")
    resources = registry.get("natural-resources-trade@1")

    cocoa_importer = VendorProfile(
        vendor_ref="v_cocoa",
        legal_name="Cocoa Importers Ltd.",
        country="CA",
        provides="bulk cocoa beans",
        expected_annual_spend_amount=Decimal("20000"),
        trade=TradeProfile(
            trade_direction=TradeDirection.IMPORT,
            commodities=("cocoa",),
            hs_codes=("1801.00",),
            origin_countries=("GH",),
            destination_countries=("CA",),
        ),
    )
    cocoa_docs = set(food.required_documents_for(cocoa_importer))
    assert "import_permit" in cocoa_docs
    assert "export_certificate" not in cocoa_docs
    assert "phytosanitary_or_health_certificate" in cocoa_docs
    assert "eudr_geolocation_attestation" in cocoa_docs
    assert "forced_labour_attestation" in cocoa_docs

    both_timber_gold = VendorProfile(
        vendor_ref="v_multi",
        legal_name="Global Resources Corp.",
        country="CA",
        provides="timber and gold",
        expected_annual_spend_amount=Decimal("20000"),
        trade=TradeProfile(
            trade_direction=TradeDirection.BOTH,
            commodities=("timber", "gold", "diamonds"),
            hs_codes=("4407.11", "7108.12", "7102.31", "7601.10"),
            origin_countries=("CA",),
            destination_countries=("DE",),
        ),
    )
    res_docs = set(resources.required_documents_for(both_timber_gold))
    assert {
        "extraction_or_forestry_permit",
        "environmental_compliance_certificate",
        "country_of_origin_certificate",
        "forced_labour_attestation",
        "import_license",
        "export_permit",
        "conflict_minerals_cmrt",
        "kimberley_process_certificate",
        "eudr_geolocation_attestation",
        "cites_permit",
        "cbam_emissions_declaration",
    }.issubset(res_docs)


def test_trade_corridor_elevates_risk_tier_and_flags_transshipment_and_missing_metadata() -> None:
    registry = PackRegistry.load_builtin()
    food = registry.get("food-trade@1")
    resources = registry.get("natural-resources-trade@1")

    # Missing trade metadata -> PACK_FOOD_MISSING_TRADE_METADATA
    no_trade_vendor = VendorProfile(
        vendor_ref="v_missing_meta",
        legal_name="Mystery Trader Inc.",
        country="CA",
        provides="food",
        expected_annual_spend_amount=Decimal("10000"),
        trade=None,
    )
    assert "PACK_FOOD_MISSING_TRADE_METADATA" in food.evaluate_pack_review_rules(no_trade_vendor)

    # Canadian low-spend shell transshipping through RU -> elevated to HIGH risk tier!
    shell_vendor = VendorProfile(
        vendor_ref="v_shell",
        legal_name="Northern Shell Minerals Ltd.",
        country="CA",
        provides="industrial minerals",
        expected_annual_spend_amount=Decimal("10000"),
        trade=TradeProfile(
            trade_direction=TradeDirection.IMPORT,
            commodities=("nickel",),
            hs_codes=("7502.10",),
            origin_countries=("RU",),
            destination_countries=("CA",),
            transit_countries=("AE",),
        ),
    )
    assert resources.determine_risk_tier(shell_vendor) == RiskTier.HIGH
    rules = resources.evaluate_pack_review_rules(shell_vendor)
    assert "PACK_RESOURCE_TRANSSHIPMENT_RISK" in rules


def test_food_trade_end_to_end_auto_pass_and_extra_question_failures(tmp_path: Path) -> None:
    orch, _ = _build_trade_orchestrator(tmp_path, mode=ScreeningMode.AUTO)
    _approve_pack_profile(orch, "food-trade@1")
    app = create_app(orchestrator=orch)

    clean_payload = {
        "vendor_ref": "food-clean-1",
        "pack": "food-trade@1",
        "trigger": "onboarding",
        "vendor": {
            "legal_name": "Maple Leaf Foods Export Inc.",
            "country": "CA",
            "provides": "bottled pure maple syrup",
            "expected_annual_spend": {"amount": "18000.00", "currency": "CAD"},
            "owners": [{"name": "Alex Verified Owner", "ownership_pct": 100.0}],
            "trade": {
                "trade_direction": "export",
                "commodities": ["maple_syrup"],
                "hs_codes": ["1702.20"],
                "origin_countries": ["CA"],
                "destination_countries": ["US"],
                "transit_countries": [],
            },
        },
        "documents": [
            _make_doc("food_safety_certificate"),
            _make_doc("facility_registration"),
            _make_doc("country_of_origin_certificate"),
            _make_doc("forced_labour_attestation"),
            _make_doc("export_certificate"),
            _make_doc("phytosanitary_or_health_certificate"),
        ],
    }

    with TestClient(app) as client:
        packs_resp = client.get("/v1/packs", headers=_headers())
        assert packs_resp.status_code == 200
        pack_ids = {p["pack_id"] for p in packs_resp.json()["packs"]}
        assert {"food-trade@1", "natural-resources-trade@1"}.issubset(pack_ids)

        r = client.post("/v1/screenings", json=clean_payload, headers=_headers(idem="food-1"))
        assert r.status_code == 202
        rec = client.get(
            f"/v1/screenings/{r.json()['screening_id']}", headers=_headers()
        ).json()
        assert rec["outcome"] == "pass"
        assert rec["reasons"] == ["R15_ALL_CLEAR"]

        # Verify extra questions (including reversed PACK_FOOD_CERT_STANDARD__rev) were audited!
        asked_qids = {a["question_id"] for a in rec["answers"]}
        assert {
            "PACK_FOOD_CERT_STANDARD",
            "PACK_FOOD_CERT_STANDARD__rev",
            "PACK_FOOD_BIOSECURITY_CONTROLS",
            "PACK_TRADE_ORIGIN_CONSISTENT",
            "PACK_LABOUR_SUPPLY_CHAIN_DISCLOSURE",
        }.issubset(asked_qids)

    # Now test origin mismatch (PACK_TRADE_ORIGIN_CONSISTENT fails -> R12_UNCERTAIN -> REVIEW)
    conflict_model = StubDecisionModel(
        provider="stub",
        model_version="stub-1.0.0",
        overrides={"PACK_TRADE_ORIGIN_CONSISTENT": {"yes": 0.15, "no": 0.85}},
    )
    orch_c, _ = _build_trade_orchestrator(
        tmp_path / "conflict",
        mode=ScreeningMode.AUTO,
        stub_model=conflict_model,
    )
    _approve_pack_profile(orch_c, "food-trade@1")
    with TestClient(create_app(orchestrator=orch_c)) as client:
        r2 = client.post("/v1/screenings", json=clean_payload, headers=_headers(idem="food-2"))
        rec2 = client.get(
            f"/v1/screenings/{r2.json()['screening_id']}", headers=_headers()
        ).json()
        assert rec2["outcome"] == "review"
        assert "R12_UNCERTAIN" in rec2["reasons"]


def test_natural_resources_trade_missing_conditional_docs_adverse_and_sanctions_block(
    tmp_path: Path,
) -> None:
    legal_name = "Boreal Timber & Gold Exports Ltd."
    adverse_model = StubDecisionModel(
        provider="stub",
        model_version="stub-1.0.0",
        overrides={"PACK_RESOURCE_CONFLICT_FREE_ATTESTATION": {"yes": 0.10, "no": 0.90}},
    )
    orch, _ = _build_trade_orchestrator(
        tmp_path,
        mode=ScreeningMode.AUTO,
        legal_name=legal_name,
        stub_model=adverse_model,
    )
    _approve_pack_profile(orch, "natural-resources-trade@1")

    timber_gold_payload = {
        "vendor_ref": "res-timber-gold-1",
        "pack": "natural-resources-trade@1",
        "trigger": "onboarding",
        "vendor": {
            "legal_name": legal_name,
            "country": "CA",
            "provides": "sawn timber and refined gold",
            "expected_annual_spend": {"amount": "20000.00", "currency": "CAD"},
            "owners": [{"name": "Alex Verified Owner", "ownership_pct": 100.0}],
            "trade": {
                "trade_direction": "export",
                "commodities": ["timber", "gold"],
                "hs_codes": ["4407.11", "7108.12"],
                "origin_countries": ["CA"],
                "destination_countries": ["DE"],
                "transit_countries": [],
            },
        },
        # Intentionally provide conflict_minerals_cmrt (which fails conflict-free check)
        # while omitting required cites_permit and eudr_geolocation_attestation
        "documents": [
            _make_doc("extraction_or_forestry_permit"),
            _make_doc("environmental_compliance_certificate"),
            _make_doc("country_of_origin_certificate"),
            _make_doc("forced_labour_attestation"),
            _make_doc("export_permit"),
            _make_doc("conflict_minerals_cmrt"),
        ],
    }

    with TestClient(create_app(orchestrator=orch)) as client:
        r = client.post(
            "/v1/screenings", json=timber_gold_payload, headers=_headers(idem="res-1")
        )
        assert r.status_code == 202
        rec = client.get(
            f"/v1/screenings/{r.json()['screening_id']}", headers=_headers()
        ).json()
        assert rec["outcome"] == "review"
        assert "R6_DOCUMENTS" in rec["reasons"]
        assert "R12_UNCERTAIN" in rec["reasons"]
        assert "PACK_RESOURCE_CONFLICT_MINERALS" in rec["reasons"]
        assert "PACK_RESOURCE_EUDR_CITES_FORESTRY" in rec["reasons"]

    # Confirm sanctions BLOCK invariant holds under natural-resources-trade@1
    orch_blk, _ = _build_trade_orchestrator(
        tmp_path / "blocked",
        mode=ScreeningMode.AUTO,
        legal_name=legal_name,
        sanctions_entries=(
            SanctionsEntry(
                name=legal_name,
                list_name="CA_SEMA",
                registrations=(CompanyRegistration(country="CA", number="CA-998877"),),
            ),
        ),
    )
    with TestClient(create_app(orchestrator=orch_blk)) as client:
        r_blk = client.post(
            "/v1/screenings", json=timber_gold_payload, headers=_headers(idem="res-blk")
        )
        rec_blk = client.get(
            f"/v1/screenings/{r_blk.json()['screening_id']}", headers=_headers()
        ).json()
        assert rec_blk["outcome"] == "block"
        assert rec_blk["reasons"] == ["R1_LIST_MATCH"]
