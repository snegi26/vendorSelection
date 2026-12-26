"""Decision quality: sanctions recall, trade screening, evidence sensitivity and escalation."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from support import (
    IN_A_YEAR,
    SOFTWARE_PACK,
    ScreeningCase,
    make_article,
    make_document,
    make_vendor,
    run_screening,
)
from vendor_screening.core import Outcome, TradeDirection
from vendor_screening.evidence import (
    CrossReadFinding,
    OwnerRecord,
    QuestionnaireItem,
    RegistryRecord,
    SanctionsEntry,
    TradeProfile,
    VendorProfile,
)
from vendor_screening.models import StubDecisionModel
from vendor_screening.packs import PackRegistry, load_pack_from_dict

FOOD_PACK = PackRegistry.load_builtin().get("food-trade@1")

# --- Sanctions recall: the same party written differently must reach a person -----------------


@pytest.mark.parametrize(
    ("listed", "vendor_name"),
    [
        ("Example Hosting", "Example Hosting Ltd."),
        ("Example Hosting", "Exampel Hosting"),
        ("Example Hosting", "Example-Hosting Inc"),
        pytest.param("Рога и Копыта", "Рога и Копыта", id="cyrillic"),
        pytest.param("中国某某公司", "中国某某公司", id="chinese"),
        pytest.param("شركة المثال", "شركة المثال", id="arabic"),
        pytest.param("Societe Generique", "Société Générique", id="accents"),
        pytest.param("Example Hosting", "Hosting Example", id="word-order"),
        pytest.param(
            "Example Hosting",
            "Example Hosting International Group",
            id="extended",
        ),
    ],
)
async def test_listed_company_variants_reach_review(listed: str, vendor_name: str) -> None:
    result = await run_screening(
        ScreeningCase(
            vendor=make_vendor(legal_name=vendor_name),
            sanctions=(SanctionsEntry(listed, "CA_SEMA"),),
        )
    )
    assert "R3_OPEN_LIST_CANDIDATE" in result.decision.reasons


@pytest.mark.parametrize(
    "director",
    [
        "John Bad",
        "john  bad",
        "Jon Bad",
        pytest.param("BAD, John", id="surname-first"),
        pytest.param("John Quincy Bad", id="middle-name"),
    ],
)
async def test_listed_person_variants_reach_review(director: str) -> None:
    result = await run_screening(
        ScreeningCase(
            vendor=make_vendor(directors=(director,)),
            sanctions=(SanctionsEntry("John Bad", "CA_SEMA", "individual"),),
        )
    )
    assert "R3_OPEN_LIST_CANDIDATE" in result.decision.reasons


@pytest.mark.parametrize("owner", ["Jöhn Bad", "Bad John", "John Quincy Bad"])
async def test_only_an_identical_owner_name_can_block(owner: str) -> None:
    """A looser match on a majority owner goes to a person instead of blocking."""
    result = await run_screening(
        ScreeningCase(
            vendor=make_vendor(owners=(OwnerRecord(owner, 100.0),)),
            sanctions=(SanctionsEntry("John Bad", "CA_SEMA", "individual"),),
        )
    )
    assert result.decision.reasons == ("R3_OPEN_LIST_CANDIDATE",)


async def test_owners_with_non_latin_names_are_counted_separately() -> None:
    owners = (OwnerRecord("Иван Петров", 50.0), OwnerRecord("Анна Смирнова", 50.0))
    result = await run_screening(ScreeningCase(vendor=make_vendor(owners=owners)))
    assert result.decision.outcome == Outcome.PASS


async def test_invisible_characters_do_not_hide_a_listed_name() -> None:
    result = await run_screening(
        ScreeningCase(
            vendor=make_vendor(legal_name="Exa\u200bmple Hos\u00adting"),
            sanctions=(SanctionsEntry("Example Hosting", "CA_SEMA"),),
        )
    )
    assert result.decision.reasons == ("R3_OPEN_LIST_CANDIDATE",)


async def test_listed_alias_reaches_review() -> None:
    entry = SanctionsEntry("Unrelated Name", "CA_SEMA", aliases=("Example Hosting",))
    result = await run_screening(ScreeningCase(sanctions=(entry,)))
    assert "R3_OPEN_LIST_CANDIDATE" in result.decision.reasons


async def test_unrelated_listed_names_do_not_stop_a_clean_vendor() -> None:
    entries = tuple(
        SanctionsEntry(name, "CA_SEMA", kind)
        for name, kind in [
            ("Northwind Mining", "company"),
            ("Hosting Solutions Asia", "company"),
            ("James Oakes", "individual"),
        ]
    )
    result = await run_screening(ScreeningCase(sanctions=entries))
    assert result.decision.outcome == Outcome.PASS


async def test_required_list_that_was_never_loaded_is_not_clean() -> None:
    # The pack requires CA_SEMA, US_OFAC, EU_CFSP and UN_SC; only one has any data.
    result = await run_screening(
        ScreeningCase(sanctions=(SanctionsEntry("Someone Else", "CA_SEMA"),), loaded_lists=())
    )
    assert result.decision.outcome == Outcome.REVIEW


# --- Trade screening --------------------------------------------------------------------------


def _trade_vendor(**changes: Any) -> VendorProfile:
    base: dict[str, Any] = {
        "trade_direction": TradeDirection.IMPORT,
        "commodities": ("maple_syrup",),
        "hs_codes": ("1702.20",),
        "origin_countries": ("US",),
        "destination_countries": ("CA",),
    }
    return make_vendor(trade=TradeProfile(**(base | changes)))


async def _screen_food(vendor: VendorProfile) -> Any:
    documents = [
        make_document(f"Holder: Example\nValid until: {IN_A_YEAR}", kind=kind)
        for kind in FOOD_PACK.required_documents_for(vendor)
    ]
    return await run_screening(ScreeningCase(vendor=vendor, pack=FOOD_PACK, documents=documents))


async def test_ordinary_food_import_passes() -> None:
    assert (await _screen_food(_trade_vendor())).decision.outcome == Outcome.PASS


@pytest.mark.parametrize(
    "field", ["origin_countries", "destination_countries", "transit_countries"]
)
@pytest.mark.parametrize(
    "country",
    [
        "IR",
        "ir",
        "Iran",
        "IRN",
        pytest.param("IR ", id="trailing-space"),
    ],
)
async def test_high_risk_trade_country_never_passes(field: str, country: str) -> None:
    result = await _screen_food(_trade_vendor(**{field: (country,)}))
    assert result.decision.outcome == Outcome.REVIEW


@pytest.mark.parametrize(
    "commodity",
    [
        "palm_oil",
        "PALM_OIL",
        "Palm Oil",
        "palm-oil",
        "cocoa beans",
        "Soybeans",
    ],
)
async def test_deforestation_commodity_is_always_reviewed(commodity: str) -> None:
    result = await _screen_food(_trade_vendor(commodities=(commodity,)))
    assert "PACK_FOOD_EUDR_COMMODITY" in result.decision.reasons


async def test_trade_pack_without_trade_details_goes_to_review() -> None:
    result = await _screen_food(make_vendor())
    assert "PACK_FOOD_MISSING_TRADE_METADATA" in result.decision.reasons


@pytest.mark.parametrize(
    "rule",
    [
        {"field": "country", "operator": "intersects", "value": ["CA"]},
        {"field": "country", "operator": "gte", "value": ["CA"]},
        {"field": "hs_codes", "operator": "intersects", "value": ["1702"]},
        {"field": "commodities", "operator": "in", "value": ["maple_syrup"]},
    ],
    ids=lambda r: f"{r['field']}-{r['operator']}",
)
def test_pack_rule_that_can_never_fire_is_rejected(rule: dict[str, Any]) -> None:
    raw = PackRegistry.load_builtin().get(SOFTWARE_PACK).model_dump(mode="json")
    rejected = False
    try:
        load_pack_from_dict(raw | {"review_rules": [{"code": "PACK_X", "description": "d"} | rule]})
    except ValueError:
        rejected = True
    assert rejected


# --- Missing, conflicting or weak evidence ------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "reasons"),
    [
        # With nothing to ask about, no model ran, so there is no version to calibrate either.
        ({"documents": ()}, ("R6_DOCUMENTS", "R14_AUTO_PASS_OFF")),
        ({"registry": RegistryRecord(verified=False)}, ("R7_NOT_INDEPENDENTLY_VERIFIED",)),
        (
            {"registry": RegistryRecord(verified=True, active=False)},
            ("R7_NOT_INDEPENDENTLY_VERIFIED",),
        ),
        ({"vendor": make_vendor(owners=())}, ("R5_OWNERSHIP_INCOMPLETE",)),
        (
            {"vendor": make_vendor(owners=(OwnerRecord("Jane Owner", 80.0),))},
            ("R5_OWNERSHIP_INCOMPLETE",),
        ),
        (
            {"documents": (make_document(expires_on=IN_A_YEAR - timedelta(days=366)),)},
            ("R6_DOCUMENTS",),
        ),
    ],
    ids=["no-documents", "no-registry", "inactive", "no-owners", "80-percent", "expired-yesterday"],
)
async def test_gap_in_evidence_escalates_for_its_own_reason(
    changes: dict[str, Any], reasons: tuple[str, ...]
) -> None:
    result = await run_screening(ScreeningCase(**changes))
    assert result.decision.reasons == reasons


async def test_contradiction_across_documents_goes_to_review() -> None:
    class Reader:
        async def cross_read(self, *_: Any) -> list[CrossReadFinding]:
            return [CrossReadFinding("Owners differ")]

    result = await run_screening(ScreeningCase(parts={"cross_reader": Reader()}))
    assert result.decision.reasons == ("R10_CONFLICT",)


async def test_answer_contradicted_by_an_excerpt_goes_to_review() -> None:
    model = StubDecisionModel(overrides={"QA_CONFLICT": {"yes": 0.8, "no": 0.2}})
    item = QuestionnaireItem("q-1", "Any breaches?", "None.", "A breach occurred in May.")
    result = await run_screening(ScreeningCase(model=model, questionnaire=(item,)))
    assert result.decision.reasons == ("R10_CONFLICT",)


@pytest.mark.parametrize(
    ("same_vendor", "severe", "reason"),
    [(0.05, 0.9, "R15_ALL_CLEAR"), (0.5, 0.9, "R9_ADVERSE"), (0.95, 0.2, "R12_UNCERTAIN")],
)
async def test_news_escalates_by_relevance_and_severity(
    same_vendor: float, severe: float, reason: str
) -> None:
    model = StubDecisionModel(
        overrides={
            "NEWS_SAME_VENDOR": {"yes": same_vendor, "no": 1 - same_vendor},
            "NEWS_SEVERITY": {"0": 1 - severe, "1": 0.0, "2": 0.0, "3": severe},
        }
    )
    result = await run_screening(ScreeningCase(model=model, news=(make_article(),)))
    assert result.decision.reasons == (reason,)


@pytest.mark.parametrize("kind", ["import_permit", "forced_labour_attestation"])
async def test_required_permit_without_any_expiry_date_goes_to_review(kind: str) -> None:
    vendor = _trade_vendor()
    documents = [
        make_document(kind=k, expires_on=None if k == kind else IN_A_YEAR)
        for k in FOOD_PACK.required_documents_for(vendor)
    ]
    result = await run_screening(ScreeningCase(vendor=vendor, pack=FOOD_PACK, documents=documents))
    assert result.decision.outcome == Outcome.REVIEW


def test_pack_cannot_redefine_a_core_document_type() -> None:
    raw = PackRegistry.load_builtin().get(SOFTWARE_PACK).model_dump(mode="json")
    rejected = False
    try:
        load_pack_from_dict(raw | {"document_types": {"security_report": "Any document at all"}})
    except ValueError:
        rejected = True
    assert rejected
