"""Official list files: reading, downloading, and refusing anything that is not a complete list."""

from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from support import SOFTWARE_PACK, ScreeningCase, make_vendor, run_screening
from vendor_screening.api.app import create_app
from vendor_screening.core import ScreeningMode
from vendor_screening.evidence import (
    CompanyRegistration,
    LocalSanctionsMatcher,
    OwnerRecord,
    RegistryRecord,
    SanctionsEntry,
    sanctions_download,
)
from vendor_screening.evidence.sanctions_download import main, update_folder
from vendor_screening.evidence.sanctions_lists import (
    MANIFEST,
    SOURCES,
    FolderSanctionsMatcher,
    SanctionsDataError,
    load_sanctions_data,
    parse_source,
)
from vendor_screening.models.config import ScreeningSettings
from vendor_screening.packs import PackRegistry

SAMPLE = Path(__file__).parents[1] / "data/sample"
VENDORS = [
    json.loads(line) for line in (SAMPLE / "vendors.jsonl").read_text(encoding="utf-8").splitlines()
]
SOURCE = {s.source_id: s for s in SOURCES}
LISTS = tuple(PackRegistry.load_builtin().get(SOFTWARE_PACK).sanctions_lists)


def _sample_file(source_id: str) -> bytes:
    return (SAMPLE / "sanctions" / f"{source_id}.xml").read_bytes()


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """The sample files as if downloaded for real a moment ago."""
    target = tmp_path / "lists"
    shutil.copytree(SAMPLE / "sanctions", target)
    manifest = json.loads((target / MANIFEST).read_text())
    manifest["sample"] = False
    for record in manifest["files"].values():
        record["checked_at"] = datetime.now(UTC).isoformat()
    (target / MANIFEST).write_text(json.dumps(manifest))
    return target


def _edit_manifest(folder: Path, source_id: str, **changes: Any) -> None:
    manifest = json.loads((folder / MANIFEST).read_text())
    manifest["files"][source_id] |= changes
    (folder / MANIFEST).write_text(json.dumps(manifest))
    later = (folder / MANIFEST).stat().st_mtime + 10
    os.utime(folder / MANIFEST, (later, later))


# --- The sample dataset --------------------------------------------------------------------------


@pytest.mark.parametrize("sample", VENDORS, ids=lambda s: s["id"])
async def test_sample_vendors_give_the_expected_result(sample: dict[str, Any]) -> None:
    raw = sample["vendor"]
    owners = tuple(OwnerRecord(**o) for o in raw.pop("owners"))
    vendor = make_vendor(**(raw | {"owners": owners, "directors": tuple(raw["directors"])}))
    number = sample["registration"] or {}
    registry = RegistryRecord(
        verified=True,
        owners=owners,
        country=number.get("country"),
        registration_number=number.get("number"),
    )
    matcher = FolderSanctionsMatcher(SAMPLE / "sanctions", allow_sample=True)
    result = await run_screening(ScreeningCase(vendor=vendor, registry=registry, matcher=matcher))
    assert list(result.decision.reasons) == sample["expected_reasons"]
    assert result.decision.outcome.value == sample["expected_outcome"]


# --- Reading each publisher's file ----------------------------------------------------------------


def _entries(source_id: str) -> dict[str, SanctionsEntry]:
    parsed = parse_source(SOURCE[source_id], _sample_file(source_id))
    assert parsed.unreadable == 0
    return {e.name: e for e in parsed.entries}


def test_canadian_names_are_split() -> None:
    company, person = _entries("ca_sema").values()
    assert set(company.aliases) >= {
        "Zorvania Heavy Industries",
        "Industries lourdes de Zorvanie",
        "ZHI Group",
        "Zorvania Machine Works",
        "Зорванские тяжёлые машины",
    }
    assert "Ltd" not in company.aliases
    assert (person.name, person.entity_type) == ("Testislav Obrazcovich Primerov", "individual")


def test_us_weak_aliases_numbers_and_restricted_parties() -> None:
    company = _entries("us_ofac_sdn")["NORDEXEMPLAR SHIPPING LINES LIMITED"]
    assert company.aliases == ("NORDEXEMPLAR MARITIME",)
    assert company.weak_aliases == ("NORDEX",)
    assert company.registrations == (CompanyRegistration("CY", "SAMPLE-0001"),)
    assert not company.review_only
    assert _entries("us_ofac_non_sdn")["PRIMERBANK SECTORAL FINANCE"].review_only


def test_eu_number_without_a_country_is_not_used() -> None:
    company = _entries("eu_cfsp")["Beispielwerk Rüstungstechnik GmbH"]
    assert company.registrations == (CompanyRegistration("AT", "SAMPLE-0003"),)
    assert company.weak_aliases == ("BRT",)


def test_un_names_include_the_original_script() -> None:
    person = _entries("un_sc")["MITHAL IBN NAMUDHAJ"]
    assert person.aliases == ("مثال بن نموذج", "Mithal Ben Namuzaj")
    assert person.weak_aliases == ("Abu Mithal", "Namudhaj")


def test_ships_and_aircraft_are_counted_but_left_out() -> None:
    assert parse_source(SOURCE["ca_sema"], _sample_file("ca_sema")).skipped == 1
    assert parse_source(SOURCE["us_ofac_sdn"], _sample_file("us_ofac_sdn")).skipped == 2


@pytest.mark.parametrize("source_id", SOURCE)
@pytest.mark.parametrize(
    "damage",
    [
        lambda _: b"",
        lambda _: b"PK\x03\x04 a spreadsheet",  # Canada's XML address served one in December 2026
        lambda _: b"<!doctype html><html><body>Maintenance</body></html>",
        lambda content: content[: len(content) // 2],
        lambda _: b"<somethingElse/>",
        lambda content: content.replace(b"?>", b'?><!DOCTYPE x [<!ENTITY a "b">]>', 1),
    ],
    ids=["empty", "spreadsheet", "web-page", "cut-off", "other-xml", "entities"],
)
def test_wrong_or_damaged_file_is_refused(source_id: str, damage: Any) -> None:
    with pytest.raises(SanctionsDataError):
        parse_source(SOURCE[source_id], damage(_sample_file(source_id)))


@pytest.mark.parametrize(
    ("source_id", "field"),
    [
        ("ca_sema", "EntityOrShip"),
        ("us_ofac_sdn", "lastName"),
        ("eu_cfsp", "wholeName"),
        ("un_sc", "FIRST_NAME"),
    ],
)
def test_renamed_name_field_is_noticed(source_id: str, field: str) -> None:
    content = _sample_file(source_id).replace(field.encode(), b"Renamed")
    with pytest.raises(SanctionsDataError, match=r"readable name|no companies"):
        parse_source(SOURCE[source_id], content)


# --- Loading a folder ----------------------------------------------------------------------------


def test_complete_folder_loads_every_list_the_software_pack_needs(folder: Path) -> None:
    data = load_sanctions_data(folder)
    assert set(data.checked_at) == set(LISTS)
    assert data.problems == ()


def test_sample_data_is_refused_by_default() -> None:
    with pytest.raises(SanctionsDataError, match="sample"):
        load_sanctions_data(SAMPLE / "sanctions")


def test_manifest_that_does_not_say_is_treated_as_sample(folder: Path) -> None:
    manifest = json.loads((folder / MANIFEST).read_text())
    del manifest["sample"]
    (folder / MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(SanctionsDataError, match="sample"):
        load_sanctions_data(folder)


@pytest.mark.parametrize("problem", ["missing", "changed", "not-in-manifest", "no-time-zone"])
async def test_list_with_a_problem_sends_vendors_to_review(folder: Path, problem: str) -> None:
    """One of the two US files is enough to make the US list unusable. The others still load."""
    path = folder / "us_ofac_non_sdn.xml"
    if problem == "missing":
        path.unlink()
    elif problem == "changed":
        path.write_bytes(path.read_bytes() + b"\n")
    elif problem == "no-time-zone":
        _edit_manifest(folder, "us_ofac_non_sdn", checked_at="2026-12-26T12:00:00")
    else:
        manifest = json.loads((folder / MANIFEST).read_text())
        del manifest["files"]["us_ofac_non_sdn"]
        (folder / MANIFEST).write_text(json.dumps(manifest))

    matcher = FolderSanctionsMatcher(folder)
    assert set(matcher.data.checked_at) == {"CA_SEMA", "EU_CFSP", "UN_SC"}
    assert not [e for e in matcher.data.entries if e.list_name == "US_OFAC"]
    result = await run_screening(ScreeningCase(matcher=matcher))
    assert result.decision.reasons == ("R16_SANCTIONS_LIST_STALE",)


def test_manifest_cannot_point_outside_its_folder(folder: Path) -> None:
    outside = folder.parent / "un_sc_copy.xml"
    outside.write_bytes(_sample_file("un_sc"))
    _edit_manifest(folder, "un_sc", path="../un_sc_copy.xml")
    assert "UN_SC" not in load_sanctions_data(folder).checked_at


async def test_one_old_list_is_enough_to_stop_automatic_passes(folder: Path) -> None:
    yesterday = datetime.now(UTC) - timedelta(hours=25)
    _edit_manifest(folder, "us_ofac_sdn", checked_at=yesterday.isoformat())
    result = await run_screening(ScreeningCase(matcher=FolderSanctionsMatcher(folder)))
    assert result.decision.reasons == ("R16_SANCTIONS_LIST_STALE",)


async def test_running_service_picks_up_a_new_download(folder: Path) -> None:
    old = (datetime.now(UTC) - timedelta(days=3)).isoformat()
    _edit_manifest(folder, "un_sc", checked_at=old)
    matcher = FolderSanctionsMatcher(folder)
    assert not (await matcher.check(make_vendor(), lists=LISTS)).list_fresh
    _edit_manifest(folder, "un_sc", checked_at=datetime.now(UTC).isoformat())
    assert (await matcher.check(make_vendor(), lists=LISTS)).list_fresh


async def test_broken_manifest_keeps_the_last_good_lists(folder: Path) -> None:
    matcher = FolderSanctionsMatcher(folder)
    (folder / MANIFEST).write_text("{")
    listed = make_vendor(legal_name="Zorvania Heavy Industries")
    assert (await matcher.check(listed, lists=LISTS)).open_list_candidates == 1


# --- Matching rules the lists rely on ------------------------------------------------------------


async def test_restricted_party_can_never_block() -> None:
    entry = SanctionsEntry(
        "Restricted Co",
        "US_OFAC",
        registrations=(CompanyRegistration("CA", "1"),),
        review_only=True,
    )
    result = await LocalSanctionsMatcher((entry,)).check(
        make_vendor(owners=(OwnerRecord("Restricted Co", 100.0, is_individual=False),)),
        lists=("US_OFAC",),
        registration=CompanyRegistration("CA", "1"),
    )
    assert not result.confirmed_vendor_match
    assert result.listed_ownership_pct == 0
    assert result.open_list_candidates == 1


async def test_full_block_wins_over_a_restriction_on_the_same_name() -> None:
    entries = (
        SanctionsEntry("John Bad", "US_OFAC", "individual", review_only=True),
        SanctionsEntry("John Bad", "US_OFAC", "individual"),
    )
    result = await LocalSanctionsMatcher(entries).check(
        make_vendor(owners=(OwnerRecord("John Bad", 100.0),)), lists=("US_OFAC",)
    )
    assert result.listed_ownership_pct == 100


def test_us_file_with_missing_records_is_refused() -> None:
    content = _sample_file("us_ofac_sdn").replace(b"<Record_Count>4<", b"<Record_Count>5<")
    with pytest.raises(SanctionsDataError, match="states 5 records, but the file has 4"):
        parse_source(SOURCE["us_ofac_sdn"], content)


# --- Downloading ---------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    taken: list[float] = []
    monkeypatch.setattr(sanctions_download.time, "sleep", taken.append)
    return taken


class Publisher:
    """Serves the sample files at the official addresses."""

    def __init__(self) -> None:
        self.files: dict[str, httpx.Response | bytes] = {
            s.url: _sample_file(s.source_id) for s in SOURCES
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        answer = self.files[str(request.url)]
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, content=answer)

    def update(self, folder: Path, **options: Any) -> dict[str, str]:
        transport = httpx.MockTransport(self)
        with httpx.Client(transport=transport, follow_redirects=True) as client:
            return update_folder(folder, client, **options)


async def test_downloaded_lists_can_be_screened_against(tmp_path: Path) -> None:
    assert Publisher().update(tmp_path) == {}
    matcher = FolderSanctionsMatcher(tmp_path)
    assert (await matcher.check(make_vendor(), lists=LISTS)).list_fresh
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize("failures", [1, 2, 3])
def test_brief_outage_is_retried(tmp_path: Path, pauses: list[float], failures: int) -> None:
    publisher, asked = Publisher(), []

    def flaky(request: httpx.Request) -> httpx.Response:
        if str(request.url) == SOURCE["ca_sema"].url:
            asked.append(1)
            if len(asked) <= failures:
                raise httpx.ReadTimeout("timed out", request=request)
        return publisher(request)

    with httpx.Client(transport=httpx.MockTransport(flaky)) as client:
        problems = update_folder(tmp_path, client)
    assert problems == ({"ca_sema": "timed out"} if failures == 3 else {})
    assert pauses == [5, 10][:failures]


def test_refused_request_is_not_repeated(tmp_path: Path, pauses: list[float]) -> None:
    publisher = Publisher()
    publisher.files[SOURCE["ca_sema"].url] = httpx.Response(403)
    assert publisher.update(tmp_path).keys() == {"ca_sema"}
    assert pauses == []


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(503),
        b"PK\x03\x04 a spreadsheet",
        httpx.Response(302, headers={"Location": "http://mirror.example/list.xml"}),
    ],
    ids=["down", "spreadsheet", "redirect-without-https"],
)
def test_failed_source_keeps_its_previous_file(tmp_path: Path, answer: Any) -> None:
    publisher = Publisher()
    publisher.update(tmp_path)
    before = json.loads((tmp_path / MANIFEST).read_text())["files"]

    publisher.files[SOURCE["ca_sema"].url] = answer
    publisher.files["http://mirror.example/list.xml"] = _sample_file("ca_sema")
    assert publisher.update(tmp_path).keys() == {"ca_sema"}

    after = json.loads((tmp_path / MANIFEST).read_text())["files"]
    assert after["ca_sema"] == before["ca_sema"]  # including its older check time
    assert after["un_sc"]["checked_at"] > before["un_sc"]["checked_at"]
    assert load_sanctions_data(tmp_path).problems == ()


def test_sudden_drop_needs_a_person(tmp_path: Path) -> None:
    publisher = Publisher()
    publisher.update(tmp_path)
    record = b"<record><EntityOrShip>Only One Left</EntityOrShip></record>"
    publisher.files[SOURCE["ca_sema"].url] = b"<data-set>" + record + b"</data-set>"
    assert "fell from 2 to 1" in publisher.update(tmp_path)["ca_sema"]
    assert publisher.update(tmp_path, accept_drop=True) == {}


def test_only_the_last_two_versions_are_kept(tmp_path: Path) -> None:
    publisher = Publisher()
    for version in range(4):
        publisher.files[SOURCE["un_sc"].url] = _sample_file("un_sc") + b"\n" * version
        publisher.update(tmp_path)
    assert len(list(tmp_path.glob("un_sc.*.xml"))) == 2


def test_download_never_overwrites_the_sample(tmp_path: Path) -> None:
    shutil.copytree(SAMPLE / "sanctions", tmp_path / "s")
    with pytest.raises(SanctionsDataError, match="sample"):
        Publisher().update(tmp_path / "s")


def test_command_line_reports_and_fails_if_any_source_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    publisher = Publisher()
    client = httpx.Client(transport=httpx.MockTransport(publisher), follow_redirects=True)
    monkeypatch.setattr(sanctions_download.httpx, "Client", lambda **_: client)
    publisher.files[SOURCE["eu_cfsp"].url] = httpx.Response(500)
    assert main(["--folder", str(tmp_path)]) == 1
    output = capsys.readouterr().out
    assert "ca_sema: 2 companies and people, 1 ships and aircraft left out" in output
    assert "eu_cfsp: FAILED" in output
    with pytest.raises(SystemExit):
        main(["--folder", str(tmp_path), "--url", "unknown=https://example.com"])


# --- The service ---------------------------------------------------------------------------------


def _settings(tmp_path: Path, **changes: Any) -> ScreeningSettings:
    return ScreeningSettings(database_url=f"sqlite:///{tmp_path / 'app.db'}", **changes)


def test_service_uses_the_configured_folder(folder: Path, tmp_path: Path) -> None:
    app = create_app(settings=_settings(tmp_path, sanctions_folder=folder))
    assert isinstance(app.state.orchestrator.sanctions_matcher, FolderSanctionsMatcher)


async def test_service_without_a_folder_passes_nobody(tmp_path: Path) -> None:
    app = create_app(settings=_settings(tmp_path))
    matcher = app.state.orchestrator.sanctions_matcher
    assert not (await matcher.check(make_vendor(), lists=LISTS)).list_fresh


def test_service_refuses_sample_data_where_it_could_pass_a_vendor(tmp_path: Path) -> None:
    sample = SAMPLE / "sanctions"
    with pytest.raises(SanctionsDataError, match="sample"):
        create_app(settings=_settings(tmp_path, sanctions_folder=sample))
    allowed = {"sanctions_folder": sample, "sanctions_allow_sample": True}
    create_app(settings=_settings(tmp_path, screening_mode=ScreeningMode.ASSIST, **allowed))
    with pytest.raises(ValueError, match="SANCTIONS_ALLOW_SAMPLE"):
        create_app(settings=_settings(tmp_path, screening_mode=ScreeningMode.AUTO, **allowed))
