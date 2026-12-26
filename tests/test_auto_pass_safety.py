"""Regression tests: risky vendors must never auto-pass, checked through the full pipeline.

Each case starts from a vendor that does pass (``test_clean_low_risk_vendor_passes``) and
changes one thing, so a failure points at the check that stopped working.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from support import ALL_LISTS
from vendor_screening.core import (
    CORE_QUESTION_SET,
    CalibrationProfile,
    EvaluationGates,
    Outcome,
    ScreeningMode,
    largest_request_size,
)
from vendor_screening.evidence import (
    CompanyRegistration,
    DocumentInput,
    LocalSanctionsMatcher,
    NewsArticle,
    OwnerRecord,
    RegistryRecord,
    SanctionsEntry,
    StubNewsClient,
    StubRegistryClient,
    VendorProfile,
    parse_unambiguous_date,
)
from vendor_screening.models import StubDecisionModel
from vendor_screening.packs import PackRegistry, load_pack_from_dict
from vendor_screening.packs.schema import ScreeningPack
from vendor_screening.pipeline import PipelineResult, ScreeningOrchestrator, ScreeningRequestData
from vendor_screening.storage import ScreeningRepository

TENANT = "t"
LISTED_PERSON = SanctionsEntry("John Bad", "CA_SEMA", "individual")
NEXT_YEAR = date.today() + timedelta(days=365)


def _vendor(**changes: Any) -> VendorProfile:
    base: dict[str, Any] = {
        "vendor_ref": "v",
        "legal_name": "Example Hosting Ltd.",
        "country": "CA",
        "provides": "hosting",
        "expected_annual_spend_amount": Decimal("48000"),
        "owners": (OwnerRecord("Jane Owner", 100.0),),
    }
    return VendorProfile(**(base | changes))


def _pack_with(*questions: dict[str, Any]) -> ScreeningPack:
    raw = PackRegistry.load_builtin().get("software-services@3").model_dump(mode="json")
    return load_pack_from_dict(
        raw | {"name": "custom", "version": 1, "extra_questions": list(questions)}
    )


MFA_QUESTION: dict[str, Any] = {
    "id": "PACK_MFA",
    "version": 1,
    "kind": "yes_no",
    "instructions": "Does the report say multi-factor authentication is enforced?",
    "applies_to": "document",
    "clear_when": ["yes"],
}


async def _screen(
    *,
    vendor: VendorProfile | None = None,
    entries: tuple[SanctionsEntry, ...] = (),
    registration_number: str | None = None,
    text: str = "Holder: Example Hosting Ltd.",
    expires_on: date | None = NEXT_YEAR,
    profile: dict[str, Any] | None = None,
    pack: ScreeningPack | None = None,
    model: StubDecisionModel | None = None,
    news: list[NewsArticle] | None = None,
) -> PipelineResult:
    vendor = vendor or _vendor()
    model = model or StubDecisionModel()
    packs = PackRegistry.load_builtin()
    pack = pack or packs.get("software-services@3")
    packs.register(pack)
    question_set = pack.build_question_set(CORE_QUESTION_SET)
    repo = ScreeningRepository.from_url("sqlite://")

    recorded: dict[str, Any] = {
        "question_set_hash": question_set.content_hash(),
        "questions_per_request": largest_request_size(
            question_set, pack.supplemental_questions()
        ),
        "evaluation_gates": EvaluationGates(300, 0, 10, 0),
    }
    repo.save_calibration_profile(
        tenant_id=TENANT,
        profile=CalibrationProfile(
            profile_id="p",
            provider=model.provider,
            model_version="stub-1.0.0",
            question_set=question_set.name,
            language="en",
            created_by="engineer",
            approved_by="compliance",
            approved_at=datetime.now(UTC),
            **(recorded | (profile or {})),
        ),
    )
    orchestrator = ScreeningOrchestrator(
        repository=repo,
        pack_registry=packs,
        decision_model=model,
        default_mode=ScreeningMode.AUTO,
        sanctions_matcher=LocalSanctionsMatcher(entries=entries, loaded_lists=ALL_LISTS),
        registry_client=StubRegistryClient(
            {
                vendor.legal_name: RegistryRecord(
                    verified=True, owners=vendor.owners, registration_number=registration_number
                )
            }
        ),
        news_client=StubNewsClient({"v": news or []}),
    )
    screening_id, _ = repo.create_or_get_screening(
        tenant_id=TENANT,
        idempotency_key="k",
        request_hash="h",
        vendor_ref=vendor.vendor_ref,
        pack_version=pack.pack_id,
        risk_tier="low",
        policy_version="1",
        trigger="onboarding",
        mode=ScreeningMode.AUTO,
        actor="tester",
    )
    return await orchestrator.execute_screening(
        tenant_id=TENANT,
        screening_id=screening_id,
        request=ScreeningRequestData(
            vendor=vendor,
            pack_id=pack.pack_id,
            documents=(
                DocumentInput("security_report", "https://docs.example.com/r", text, expires_on),
            ),
        ),
    )


def _assert_review(result: PipelineResult, *reasons: str) -> None:
    assert result.decision.outcome == Outcome.REVIEW
    assert set(result.decision.reasons) == set(reasons)


async def test_clean_low_risk_vendor_passes() -> None:
    result = await _screen()
    assert result.decision.outcome == Outcome.PASS


# --- Sanctions -------------------------------------------------------------------------


async def test_listed_director_goes_to_review() -> None:
    vendor = _vendor(directors=("John Bad",))
    _assert_review(await _screen(vendor=vendor, entries=(LISTED_PERSON,)), "R3_OPEN_LIST_CANDIDATE")


async def test_listed_owner_without_a_stake_goes_to_review() -> None:
    vendor = _vendor(owners=(OwnerRecord("Jane Owner", 100.0), OwnerRecord("John Bad", 0.0)))
    _assert_review(await _screen(vendor=vendor, entries=(LISTED_PERSON,)), "R3_OPEN_LIST_CANDIDATE")


@pytest.mark.parametrize("entity_type", ["company", "individual"])
async def test_vendor_name_match_alone_goes_to_review_not_block(entity_type: str) -> None:
    entry = SanctionsEntry("Example Hosting", "CA_SEMA", entity_type)
    model = StubDecisionModel()
    result = await _screen(entries=(entry,), model=model, registration_number="999")
    _assert_review(result, "R3_OPEN_LIST_CANDIDATE")
    # Context is asked about listed companies only; a listed person's name is never sent.
    asked = [q for _, questions in model.call_log for q in questions]
    assert ("LIST_CONTEXT" in asked) is (entity_type == "company")


async def test_registration_number_match_blocks_even_under_another_name() -> None:
    entry = SanctionsEntry(
        "Old Name Inc.", "CA_SEMA", registrations=(CompanyRegistration("CA", "1234567"),)
    )
    result = await _screen(entries=(entry,), registration_number="123 456-7")
    assert result.decision.outcome == Outcome.BLOCK
    assert result.decision.reasons == ("R1_LIST_MATCH",)


async def test_same_registration_number_in_another_country_is_not_a_match() -> None:
    entry = SanctionsEntry(
        "Unrelated GmbH", "CA_SEMA", registrations=(CompanyRegistration("DE", "1234567"),)
    )
    result = await _screen(entries=(entry,), registration_number="1234567")
    assert result.decision.outcome == Outcome.PASS


async def test_listed_majority_owner_still_blocks() -> None:
    vendor = _vendor(owners=(OwnerRecord("Jane Owner", 40.0), OwnerRecord("John Bad", 60.0)))
    result = await _screen(vendor=vendor, entries=(LISTED_PERSON,))
    assert result.decision.outcome == Outcome.BLOCK
    assert result.decision.reasons == ("R2_LISTED_OWNERSHIP",)


# --- Document expiry -------------------------------------------------------------------


@pytest.mark.parametrize("host_date", [None, NEXT_YEAR])
async def test_expiry_stated_in_document_beats_the_host(host_date: date | None) -> None:
    text = "Holder: Example Hosting Ltd.\nValid until: 2020-01-01"
    _assert_review(await _screen(text=text, expires_on=host_date), "R6_DOCUMENTS")


async def test_unexpired_stated_date_passes_without_a_host_date() -> None:
    text = f"Holder: Example Hosting Ltd.\nValid until: {NEXT_YEAR.isoformat()}"
    result = await _screen(text=text, expires_on=None)
    assert result.decision.outcome == Outcome.PASS


async def test_certificate_with_no_expiry_date_goes_to_review() -> None:
    _assert_review(await _screen(expires_on=None), "R8_EVIDENCE_ERROR")


async def test_ambiguous_expiry_date_goes_to_review() -> None:
    text = "Holder: Example Hosting Ltd.\nValid until: 03/04/2099"
    _assert_review(await _screen(text=text), "R8_EVIDENCE_ERROR")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2027-12-31", date(2027, 12, 31)),
        ("31 December 2027", date(2027, 12, 31)),
        ("Dec 31, 2027", date(2027, 12, 31)),
        ("12/31/2027", None),
        ("next year", None),
    ],
)
def test_date_parsing_accepts_only_unambiguous_formats(value: str, expected: date | None) -> None:
    assert parse_unambiguous_date(value) == expected


# --- Calibration -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "gap",
    [
        {"evaluation_gates": None},
        {"question_set_hash": None},
        {"questions_per_request": None},
        {"questions_per_request": 1},
    ],
)
async def test_incomplete_calibration_goes_to_review(gap: dict[str, Any]) -> None:
    _assert_review(await _screen(profile=gap), "R14_AUTO_PASS_OFF")


async def test_response_without_a_model_version_goes_to_review() -> None:
    result = await _screen(model=StubDecisionModel(model_version=""))
    _assert_review(result, "R14_AUTO_PASS_OFF")


# --- Pack questions --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("p_yes", "outcome"), [(0.95, Outcome.PASS), (0.6, Outcome.REVIEW), (0.02, Outcome.REVIEW)]
)
async def test_pack_question_is_asked_and_can_only_raise_doubt(
    p_yes: float, outcome: Outcome
) -> None:
    model = StubDecisionModel(overrides={"PACK_MFA": {"yes": p_yes, "no": 1 - p_yes}})
    result = await _screen(pack=_pack_with(MFA_QUESTION), model=model)
    assert any("PACK_MFA" in questions for _, questions in model.call_log)
    assert result.decision.outcome == outcome
    if outcome == Outcome.REVIEW:
        assert result.decision.reasons == ("R12_UNCERTAIN",)


async def test_pack_choice_question_is_checked_for_order_bias() -> None:
    question = MFA_QUESTION | {
        "id": "PACK_REPORT",
        "kind": "choice",
        "options": {"type_2": "SOC 2 Type II", "type_1": "SOC 2 Type I", "other": "Other"},
        "clear_when": ["type_2", "type_1"],
    }

    def answer(_: Any, q: Any) -> dict[str, float] | None:
        if q.id == "PACK_REPORT":
            return {"type_2": 0.95, "type_1": 0.03, "other": 0.02}
        if q.id == "PACK_REPORT__rev":
            return {"type_2": 0.03, "type_1": 0.95, "other": 0.02}
        return None

    result = await _screen(pack=_pack_with(question), model=StubDecisionModel(override_fn=answer))
    _assert_review(result, "R12_UNCERTAIN")
    assert result.order_inconsistencies == 1


async def test_pack_question_with_nothing_to_ask_about_goes_to_review() -> None:
    question = MFA_QUESTION | {"applies_to": "questionnaire"}
    _assert_review(await _screen(pack=_pack_with(question)), "R8_EVIDENCE_ERROR")


async def test_pack_news_question_ignores_articles_about_other_companies() -> None:
    now = datetime.now(UTC)
    article = NewsArticle("n1", "wire", "https://n.example/1", "t", "x", "h", now, now)
    pack = _pack_with(MFA_QUESTION | {"id": "PACK_NEWS", "applies_to": "news"})
    assert (await _screen(pack=pack, news=[article])).decision.outcome == Outcome.PASS

    about_vendor = StubDecisionModel(overrides={"NEWS_SAME_VENDOR": {"yes": 0.9, "no": 0.1}})
    _assert_review(await _screen(pack=pack, news=[article], model=about_vendor), "R12_UNCERTAIN")


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "DOC_HOLDER"},  # would replace a core question
        {"clear_when": ["yes", "no"]},  # accepts every answer
        {"clear_when": ["maybe"]},
        {"clear_min": 0.1},
        {"applies_to": "news", "document_kinds": ["security_report"]},
    ],
)
def test_unsafe_pack_questions_are_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _pack_with(MFA_QUESTION | bad)


# --- Currency --------------------------------------------------------------------------


async def test_spend_in_another_currency_is_not_compared_with_pack_limits() -> None:
    result = await _screen(vendor=_vendor(expected_annual_spend_currency="KWD"))
    _assert_review(result, "R13_TIER", "PACK_HIGH_SPEND_REVIEW")


async def test_currency_code_is_case_insensitive() -> None:
    result = await _screen(vendor=_vendor(expected_annual_spend_currency="cad"))
    assert result.decision.outcome == Outcome.PASS


def test_pack_must_state_its_currency() -> None:
    raw = PackRegistry.load_builtin().get("software-services@3").model_dump(mode="json")
    del raw["risk_tiers"]["currency"]
    with pytest.raises(ValueError, match="currency"):
        load_pack_from_dict(raw)
