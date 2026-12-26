"""Regression tests for crashed runs, names sent to models, and tenant separation."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vendor_screening.api import create_app
from vendor_screening.core import CalibrationProfile, Outcome, PolicyDecision, ScreeningMode
from vendor_screening.evidence import (
    DocumentInput,
    NewsArticle,
    OwnerRecord,
    QuestionnaireItem,
    RegistryRecord,
    StubFactExtractor,
    StubNewsClient,
    StubRegistryClient,
    VendorProfile,
    redact_for_model,
    redact_vendor_for_model,
)
from vendor_screening.models import StubDecisionModel
from vendor_screening.packs import PackRegistry
from vendor_screening.pipeline import ScreeningOrchestrator, ScreeningRequestData
from vendor_screening.storage import ScreeningAlreadyFinishedError, ScreeningRepository

TENANT = "t"
PASS = PolicyDecision(Outcome.PASS, ("R15_ALL_CLEAR",), (), "1")
VENDOR = VendorProfile("v", "Example Hosting Ltd.", "CA", "hosting", Decimal("1000"))


class BrokenMatcher:
    async def check(self, *_: Any, **__: Any) -> Any:
        raise RuntimeError("list feed down")


@pytest.fixture
def repo(tmp_path: Path) -> ScreeningRepository:
    return ScreeningRepository.from_url(f"sqlite:///{tmp_path / 'test.db'}")


def _orchestrator(
    repo: ScreeningRepository, *, mode: ScreeningMode = ScreeningMode.ASSIST, **parts: Any
) -> ScreeningOrchestrator:
    return ScreeningOrchestrator(
        repository=repo,
        pack_registry=PackRegistry.load_builtin(),
        decision_model=parts.pop("decision_model", StubDecisionModel()),
        default_mode=mode,
        **parts,
    )


def _start(
    repo: ScreeningRepository,
    key: str,
    *,
    mode: ScreeningMode = ScreeningMode.ASSIST,
    pack: str = "software-services@3",
) -> str:
    screening_id, _ = repo.create_or_get_screening(
        tenant_id=TENANT,
        idempotency_key=key,
        request_hash="h",
        vendor_ref="v",
        pack_version=pack,
        risk_tier="low",
        policy_version="1",
        trigger="onboarding",
        mode=mode,
        actor="tester",
    )
    return screening_id


def _finish(repo: ScreeningRepository, screening_id: str, decision: PolicyDecision = PASS) -> None:
    repo.complete_screening(
        tenant_id=TENANT,
        screening_id=screening_id,
        decision=decision,
        risk_tier="low",
        mode=ScreeningMode.ASSIST,
        expiry_days=30,
        review_sla_hours=48,
        evidence_records=[],
        answer_records=[],
    )


# --- Crashed and stalled runs ----------------------------------------------------------


def test_crash_through_the_api_reaches_a_reviewer(repo: ScreeningRepository) -> None:
    app = create_app(orchestrator=_orchestrator(repo, sanctions_matcher=BrokenMatcher()))
    headers = {
        "X-Tenant-Id": TENANT,
        "X-User-Id": "u",
        "X-User-Roles": "reviewer",
        "Idempotency-Key": "1",
    }
    body = {
        "vendor_ref": "v",
        "pack": "software-services@3",
        "vendor": {
            "legal_name": "Example Hosting Ltd.",
            "country": "CA",
            "provides": "hosting",
            "expected_annual_spend": {"amount": "10", "currency": "CAD"},
        },
    }
    with TestClient(app) as client:
        screening_id = client.post("/v1/screenings", json=body, headers=headers).json()[
            "screening_id"
        ]
        record = client.get(f"/v1/screenings/{screening_id}", headers=headers).json()
        reviews = client.get("/v1/reviews", headers=headers).json()["reviews"]

    assert (record["run_status"], record["outcome"]) == ("failed", "review")
    assert record["reasons"] == ["R8_EVIDENCE_ERROR"]
    assert [r["screening_id"] for r in reviews] == [screening_id]


async def test_crash_ends_an_earlier_clearance(repo: ScreeningRepository) -> None:
    _finish(repo, _start(repo, "1"))
    assert repo.get_clearance(tenant_id=TENANT, vendor_ref="v").allowed

    await _orchestrator(repo, sanctions_matcher=BrokenMatcher()).run_screening(
        tenant_id=TENANT,
        screening_id=_start(repo, "2"),
        request=ScreeningRequestData(vendor=VENDOR, pack_id="software-services@3"),
    )
    assert not repo.get_clearance(tenant_id=TENANT, vendor_ref="v").allowed


async def test_shadow_crash_changes_nothing_live(repo: ScreeningRepository) -> None:
    _finish(repo, _start(repo, "1"))
    screening_id = _start(repo, "2", mode=ScreeningMode.SHADOW)
    await _orchestrator(
        repo, mode=ScreeningMode.SHADOW, sanctions_matcher=BrokenMatcher()
    ).run_screening(
        tenant_id=TENANT,
        screening_id=screening_id,
        request=ScreeningRequestData(vendor=VENDOR, pack_id="software-services@3"),
    )
    record = repo.get_screening(tenant_id=TENANT, screening_id=screening_id)
    assert record["run_status"] == "failed"
    assert repo.get_clearance(tenant_id=TENANT, vendor_ref="v").allowed
    assert repo.list_open_reviews(tenant_id=TENANT) == []


@pytest.mark.parametrize("pack", ["software-services@3", "retired-pack@1"])
def test_stalled_run_is_recovered_once(repo: ScreeningRepository, pack: str) -> None:
    screening_id = _start(repo, "1", pack=pack)
    orchestrator = _orchestrator(repo)
    later = datetime.now(UTC) + timedelta(minutes=16)

    assert orchestrator.recover_stalled_screenings() == []  # still within its time
    assert orchestrator.recover_stalled_screenings(now=later) == [screening_id]
    assert orchestrator.recover_stalled_screenings(now=later) == []
    assert len(repo.list_open_reviews(tenant_id=TENANT)) == 1


def test_late_result_cannot_replace_a_recorded_outcome(repo: ScreeningRepository) -> None:
    screening_id = _start(repo, "1")
    _orchestrator(repo).recover_stalled_screenings(now=datetime.now(UTC) + timedelta(hours=1))
    with pytest.raises(ScreeningAlreadyFinishedError):
        _finish(repo, screening_id)
    assert not repo.get_clearance(tenant_id=TENANT, vendor_ref="v").allowed


async def test_same_article_can_be_cited_again(repo: ScreeningRepository) -> None:
    now = datetime.now(UTC)
    article = NewsArticle("news_1", "wire", "https://n.example/1", "t", "x", "h", now, now)
    # The provider also returns it twice in one search.
    orchestrator = _orchestrator(repo, news_client=StubNewsClient({"v": [article, article]}))
    for key in ("1", "2"):
        screening_id = _start(repo, key)
        await orchestrator.run_screening(
            tenant_id=TENANT,
            screening_id=screening_id,
            request=ScreeningRequestData(vendor=VENDOR, pack_id="software-services@3"),
        )
        record = repo.get_screening(tenant_id=TENANT, screening_id=screening_id)
        assert record["run_status"] == "completed"
        assert [e["evidence_id"] for e in record["evidence"]] == ["news_1"]


# --- Names sent to models --------------------------------------------------------------


async def test_no_known_person_reaches_any_model(repo: ScreeningRepository) -> None:
    sent: list[str] = []

    class Extractor(StubFactExtractor):
        async def extract(self, doc: Any) -> Any:
            sent.append(repr(doc))
            return await super().extract(doc)

    class CrossReader:
        async def cross_read(self, *args: Any) -> list[Any]:
            sent.append(repr(args))
            return []

    model = StubDecisionModel()
    people = ("Jane Owner", "Maria Registry", "Omar Director", "Li")
    mention = "Contact Jane  Owner, Registry, Maria and Omar\nDirector."
    vendor = VendorProfile(
        "v",
        "Example Hosting Ltd.",
        "CA",
        "hosting",
        Decimal("1000"),
        owners=(OwnerRecord("Jane Owner", 50.0), OwnerRecord("Holding Corp", 10.0, False)),
        directors=("Omar Director", "Li"),
    )
    orchestrator = _orchestrator(
        repo,
        decision_model=model,
        fact_extractor=Extractor(),
        cross_reader=CrossReader(),
        registry_client=StubRegistryClient(
            {vendor.legal_name: RegistryRecord(True, owners=(OwnerRecord("Maria Registry", 40.0),))}
        ),
    )
    result = await orchestrator.run_screening(
        tenant_id=TENANT,
        screening_id=_start(repo, "1"),
        request=ScreeningRequestData(
            vendor=vendor,
            pack_id="software-services@3",
            documents=(
                DocumentInput(
                    "security_report", "https://d.example.com/r", mention, date(2099, 1, 1)
                ),
            ),
            questionnaire=(QuestionnaireItem("q1", f"Who? {mention}", mention, mention),),
        ),
    )
    assert result is not None
    sent += [repr(state) for state, _ in model.call_log]
    assert len(sent) == 4  # extraction, cross-read, one document, one questionnaire answer
    everything = " ".join(sent)
    for person in people:
        for part in person.split():
            assert f"{part}'" not in everything
            assert f"{part} " not in everything
            assert f"{part}," not in everything
    assert "Holding Corp" in everything  # companies are not personal data


def test_vendor_tokens_match_document_tokens() -> None:
    names = ("Jane Owner", "Maria Registry")
    vendor = VendorProfile(
        "v", "X", "CA", "h", Decimal(1), owners=tuple(OwnerRecord(n, 50.0) for n in names)
    )
    redacted = redact_vendor_for_model(vendor, individual_names=names)
    tokens = [o.name for o in redacted.owners]
    assert len(set(tokens)) == 2
    assert tokens == [redact_for_model(n, individual_names=names) for n in names]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Pay GB29 NWBK 6016 1331 9268 19 today", "Pay [REDACTED_IBAN] today"),
        ("Pay GB29 NWBK 6016 1331 9268 19 ASAP", "Pay [REDACTED_IBAN] ASAP"),
        ("DE89 3704 0044 0532 0130 00", "[REDACTED_IBAN]"),
        ("FY24 AUDIT DATA FROM MAIN SITE TEAM", "FY24 AUDIT DATA FROM MAIN SITE TEAM"),
    ],
)
def test_ibans_written_in_groups(text: str, expected: str) -> None:
    assert redact_for_model(text) == expected


# --- Tenant separation -----------------------------------------------------------------


def test_tenants_can_use_the_same_profile_id(repo: ScreeningRepository) -> None:
    for tenant, limit in (("a", 0.95), ("b", 0.5)):
        repo.save_calibration_profile(
            tenant_id=tenant,
            profile=CalibrationProfile(
                "default",
                "jev",
                "jev-1.16.0",
                "core-v1",
                "en",
                thresholds={"DOC_HOLDER": {"clear_min": limit}},
                approved_by="owner",
            ),
        )
    found = repo.find_calibration_profile(
        tenant_id="a",
        provider="jev",
        model_version="jev-1.16.0",
        question_set="core-v1",
        language="en",
    )
    assert found is not None
    assert found.thresholds == {"DOC_HOLDER": {"clear_min": 0.95}}
