"""Load official sanctions lists from a local folder.

The folder is filled by ``sanctions_download`` and described by its ``manifest.json``. A list counts
as loaded only if every one of its files is present, unchanged since download, and readable.
Anything else leaves the list out, and the matcher then sends vendors to review (R16).

Ships and aircraft are left out: this component screens companies and people.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
from xml.etree.ElementTree import Element

from vendor_screening.core.countries import normalize_country
from vendor_screening.evidence.interfaces import (
    CompanyRegistration,
    OwnerRecord,
    SanctionsCheckResult,
    VendorProfile,
)
from vendor_screening.evidence.sanctions import (
    LocalSanctionsMatcher,
    SanctionsEntry,
    normalize_entity_name,
)

logger = logging.getLogger(__name__)

MANIFEST = "manifest.json"
# More unreadable records than this means the publisher changed the format.
MAX_UNREADABLE_SHARE = 0.01


class SanctionsDataError(ValueError):
    """The file is not the list it should be, so nothing in it can be trusted."""


@dataclass
class ParsedList:
    entries: list[SanctionsEntry] = field(default_factory=list)
    skipped: int = 0  # ships and aircraft
    unreadable: int = 0  # records without a usable name

    def add(self, entry: SanctionsEntry) -> None:
        if normalize_entity_name(entry.name):
            self.entries.append(entry)
        else:
            self.unreadable += 1


# --- XML helpers ---------------------------------------------------------------------------------


def _parse_xml(content: bytes, root_name: str) -> Element:
    if b"<!DOCTYPE" in content or b"<!ENTITY" in content:
        raise SanctionsDataError("The file declares XML entities, which these lists never do.")
    try:
        root = ElementTree.fromstring(content)
    except ElementTree.ParseError as exc:
        raise SanctionsDataError(f"Not a complete XML file: {exc}") from exc
    for element in root.iter():  # namespaces have changed before; the names have not
        element.tag = element.tag.rpartition("}")[2]
    if root.tag != root_name:
        raise SanctionsDataError(f"Expected <{root_name}>, found <{root.tag}>.")
    return root


def _text(node: Element, path: str) -> str:
    return " ".join((node.findtext(path) or "").split())


def _join(*parts: str) -> str:
    return " ".join(part for part in parts if part)


def _unique(names: Iterable[str], *, excluding: Iterable[str] = ()) -> tuple[str, ...]:
    seen = dict.fromkeys(n for n in names if normalize_entity_name(n))
    return tuple(n for n in seen if n not in set(excluding))


# --- Canada: Consolidated Canadian Autonomous Sanctions List --------------------------------------

# One field can hold several names, with labels such as "Russian:" or "(also known as ...)".
_CA_SEPARATOR = re.compile(
    r"[;,\n]|\(?\b(?:a\.k\.a\.?|aka|also known as)\b:?|\b[A-Z][a-z]+\s?:", re.IGNORECASE
)
_SUFFIX_ONLY = re.compile(
    r"(?:ltd|limited|inc|llc|llp|plc|corp|co|gmbh|sarl|jsc|ooo|oao|pjsc)\.?", re.IGNORECASE
)


def _split_canadian_names(text: str) -> list[str]:
    names = []
    for part in _CA_SEPARATOR.split(text):
        name = part.strip(" .\t")
        while name.endswith(")") and name.count(")") > name.count("("):
            name = name[:-1].rstrip()
        if name and not _SUFFIX_ONLY.fullmatch(name):  # from "Example, Ltd."
            names.append(name)
    return names


def parse_ca_sema(content: bytes) -> ParsedList:
    root = _parse_xml(content, "data-set")
    result = ParsedList()
    for record in root.iter("record"):
        # Tags are bilingual, such as "LastName-NomDeFamille". The English half is stable.
        row = {c.tag.partition("-")[0]: " ".join((c.text or "").split()) for c in record}
        if re.search(r"\d{7}", row.get("ShipIMONumber", "")):
            result.skipped += 1
            continue
        aliases = _split_canadian_names(row.get("Aliases", ""))
        person = _join(row.get("GivenName", ""), row.get("LastName", ""))
        organisation = row.get("EntityOrShip") or row.get("Entity") or ""
        if organisation:
            # "English name / French name (also known as ...)": match the whole and each part.
            parts = [n for half in organisation.split("/") for n in _split_canadian_names(half)]
            aliases = [*parts, *aliases]
        name = organisation or person
        result.add(
            SanctionsEntry(
                name=name,
                list_name="CA_SEMA",
                entity_type="company" if organisation else "individual",
                aliases=_unique(aliases, excluding=[name]),
            )
        )
    return result


# --- United States: OFAC SDN list and consolidated non-SDN list -----------------------------------

_US_COMPANY_IDS = frozenset(
    {
        "Registration Number",
        "Registration ID",
        "Company Number",
        "UK Company Number",
        "Business Registration Number",
        "Commercial Registry Number",
        "Business Number",
        "Public Registration Number",
        "Unified Social Credit Code (USCC)",
    }
)
# OFAC writes country names. These are the ones in use in December 2026. A new one would only lose
# the match on company number; the name is still matched.
_US_COUNTRY_CODES = {
    "Afghanistan": "AF", "Angola": "AO", "Argentina": "AR", "Armenia": "AM", "Australia": "AU",
    "Austria": "AT", "Azerbaijan": "AZ", "Bahamas, The": "BS", "Bahrain": "BH", "Bangladesh": "BD",
    "Belarus": "BY", "Belgium": "BE", "Belize": "BZ", "Benin": "BJ", "Bermuda": "BM",
    "Bolivia": "BO", "Bosnia and Herzegovina": "BA", "Brazil": "BR", "Bulgaria": "BG",
    "Burma": "MM", "Cambodia": "KH", "Canada": "CA", "Cayman Islands": "KY",
    "Central African Republic": "CF", "China": "CN", "Colombia": "CO",
    "Congo, Democratic Republic of the": "CD", "Costa Rica": "CR", "Cote d Ivoire": "CI",
    "Croatia": "HR", "Cuba": "CU", "Cyprus": "CY", "Czech Republic": "CZ", "Djibouti": "DJ",
    "Dominican Republic": "DO", "Ecuador": "EC", "Egypt": "EG", "Estonia": "EE", "Finland": "FI",
    "France": "FR", "Georgia": "GE", "Germany": "DE", "Gibraltar": "GI", "Greece": "GR",
    "Guatemala": "GT", "Guernsey": "GG", "Honduras": "HN", "Hong Kong": "HK", "Hungary": "HU",
    "India": "IN", "Indonesia": "ID", "Iran": "IR", "Iraq": "IQ", "Ireland": "IE", "Israel": "IL",
    "Italy": "IT", "Japan": "JP", "Jersey": "JE", "Jordan": "JO", "Kazakhstan": "KZ",
    "Kenya": "KE", "Korea, North": "KP", "Korea, South": "KR", "Kosovo": "XK", "Kuwait": "KW",
    "Kyrgyzstan": "KG", "Laos": "LA", "Latvia": "LV", "Lebanon": "LB", "Liberia": "LR",
    "Libya": "LY", "Liechtenstein": "LI", "Lithuania": "LT", "Luxembourg": "LU", "Macau": "MO",
    "Malaysia": "MY", "Maldives": "MV", "Malta": "MT", "Man, Isle of": "IM",
    "Marshall Islands": "MH", "Mauritius": "MU", "Mexico": "MX", "Moldova": "MD", "Monaco": "MC",
    "Mongolia": "MN", "Montenegro": "ME", "Mozambique": "MZ", "Namibia": "NA", "Netherlands": "NL",
    "New Zealand": "NZ", "Nicaragua": "NI", "Nigeria": "NG",
    "North Macedonia, The Republic of": "MK", "Norway": "NO", "Oman": "OM", "Pakistan": "PK",
    "Palau": "PW", "Palestinian": "PS", "Panama": "PA", "Paraguay": "PY", "Peru": "PE",
    "Philippines": "PH", "Poland": "PL", "Portugal": "PT", "Qatar": "QA", "Romania": "RO",
    "Russia": "RU", "Rwanda": "RW", "Saint Kitts and Nevis": "KN",
    "Saint Vincent and the Grenadines": "VC", "San Marino": "SM", "Saudi Arabia": "SA",
    "Serbia": "RS", "Seychelles": "SC", "Sierra Leone": "SL", "Singapore": "SG", "Slovakia": "SK",
    "Slovenia": "SI", "Somalia": "SO", "South Africa": "ZA", "South Sudan": "SS", "Spain": "ES",
    "Sri Lanka": "LK", "Sudan": "SD", "Sweden": "SE", "Switzerland": "CH", "Syria": "SY",
    "Taiwan": "TW", "Tajikistan": "TJ", "Thailand": "TH", "Tunisia": "TN", "Turkey": "TR",
    "Turkmenistan": "TM", "Uganda": "UG", "Ukraine": "UA", "United Arab Emirates": "AE",
    "United Kingdom": "GB", "United States": "US", "Uruguay": "UY", "Uzbekistan": "UZ",
    "Venezuela": "VE", "Vietnam": "VN", "Virgin Islands, British": "VG", "Yemen": "YE",
    "Zambia": "ZM", "Zimbabwe": "ZW",
}  # fmt: skip


def _parse_ofac(content: bytes, *, review_only: bool) -> ParsedList:
    root = _parse_xml(content, "sdnList")
    stated, found = _text(root, "publshInformation/Record_Count"), len(root.findall("sdnEntry"))
    if stated != str(found):
        raise SanctionsDataError(f"OFAC states {stated or 'no'} records, but the file has {found}.")
    result = ParsedList()
    for node in root.iter("sdnEntry"):
        kind = _text(node, "sdnType")
        if kind in ("Vessel", "Aircraft"):
            result.skipped += 1
            continue
        names: dict[bool, list[str]] = {False: [], True: []}
        for aka in node.iterfind("akaList/aka"):
            weak = _text(aka, "category").lower() == "weak"
            names[weak].append(_join(_text(aka, "firstName"), _text(aka, "lastName")))
        registrations = []
        for item in node.iterfind("idList/id"):
            country = _US_COUNTRY_CODES.get(_text(item, "idCountry"))
            number = _text(item, "idNumber")
            if country and number and _text(item, "idType") in _US_COMPANY_IDS:
                registrations.append(CompanyRegistration(country, number))
        name = _join(_text(node, "firstName"), _text(node, "lastName"))
        result.add(
            SanctionsEntry(
                name=name,
                list_name="US_OFAC",
                entity_type="individual" if kind == "Individual" else "company",
                aliases=_unique(names[False], excluding=[name]),
                weak_aliases=_unique(names[True], excluding=[name, *names[False]]),
                registrations=tuple(registrations),
                review_only=review_only,
            )
        )
    return result


def parse_us_ofac_sdn(content: bytes) -> ParsedList:
    return _parse_ofac(content, review_only=False)


def parse_us_ofac_non_sdn(content: bytes) -> ParsedList:
    """These lists restrict some dealings, such as new debt, but do not block the party."""
    return _parse_ofac(content, review_only=True)


# --- European Union: consolidated list of financial sanctions -------------------------------------


def parse_eu_cfsp(content: bytes) -> ParsedList:
    root = _parse_xml(content, "export")
    result = ParsedList()
    for node in root.iter("sanctionEntity"):
        strong: list[str] = []
        weak: list[str] = []
        for alias in node.iterfind("nameAlias"):
            name = alias.get("wholeName") or _join(
                alias.get("firstName", ""), alias.get("middleName", ""), alias.get("lastName", "")
            )
            (weak if alias.get("strong") == "false" else strong).append(" ".join(name.split()))
        registrations = []
        for item in node.iterfind("identification"):
            if item.get("identificationTypeCode") != "regnumber" or not item.get("number"):
                continue
            try:
                country = normalize_country(item.get("countryIso2Code", ""))
            except ValueError:  # the list writes "00" when it does not know
                continue
            registrations.append(CompanyRegistration(country, item.get("number", "")))
        names = _unique(strong) or _unique(weak)
        subject = node.find("subjectType")
        person = subject is not None and subject.get("code") == "person"
        result.add(
            SanctionsEntry(
                name=names[0] if names else "",
                list_name="EU_CFSP",
                entity_type="individual" if person else "company",
                aliases=names[1:],
                weak_aliases=_unique(weak, excluding=names),
                registrations=tuple(registrations),
            )
        )
    return result


# --- United Nations: Security Council Consolidated List -------------------------------------------


def parse_un_sc(content: bytes) -> ParsedList:
    root = _parse_xml(content, "CONSOLIDATED_LIST")
    result = ParsedList()
    for tag in ("INDIVIDUAL", "ENTITY"):
        for node in root.iter(tag):
            strong = [_text(node, "NAME_ORIGINAL_SCRIPT")]
            weak: list[str] = []
            for alias in node.iterfind(f"{tag}_ALIAS"):
                names = [n.strip() for n in _text(alias, "ALIAS_NAME").split(";")]
                (weak if _text(alias, "QUALITY").lower() == "low" else strong).extend(names)
            name = _join(
                *(_text(node, f"{n}_NAME") for n in ("FIRST", "SECOND", "THIRD", "FOURTH"))
            )
            result.add(
                SanctionsEntry(
                    name=name,
                    list_name="UN_SC",
                    entity_type="individual" if tag == "INDIVIDUAL" else "company",
                    aliases=_unique(strong, excluding=[name]),
                    weak_aliases=_unique(weak, excluding=[name, *strong]),
                )
            )
    return result


# --- Sources -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ListSource:
    """One published file. A list may need more than one."""

    source_id: str
    list_name: str
    url: str
    parse: Callable[[bytes], ParsedList]


SOURCES: tuple[ListSource, ...] = (
    ListSource(
        "ca_sema",
        "CA_SEMA",
        "https://www.international.gc.ca/world-monde/assets/office_docs/"
        "international_relations-relations_internationales/sanctions/sema-lmes.xml",
        parse_ca_sema,
    ),
    ListSource(
        "us_ofac_sdn",
        "US_OFAC",
        "https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/SDN.XML",
        parse_us_ofac_sdn,
    ),
    ListSource(
        "us_ofac_non_sdn",
        "US_OFAC",
        "https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/CONSOLIDATED.XML",
        parse_us_ofac_non_sdn,
    ),
    ListSource(
        "eu_cfsp",
        "EU_CFSP",
        # The token is the Commission's own public one, not a credential.
        "https://webgate.ec.europa.eu/fsd/fsf/public/files/xmlFullSanctionsList_1_1/content"
        "?token=dG9rZW4tMjAxNw",
        parse_eu_cfsp,
    ),
    ListSource(
        "un_sc",
        "UN_SC",
        "https://scsanctions.un.org/resources/xml/en/consolidated.xml",
        parse_un_sc,
    ),
)


def parse_source(source: ListSource, content: bytes) -> ParsedList:
    """Parse a file, refusing one that is empty or mostly unreadable."""
    parsed = source.parse(content)
    if not parsed.entries:
        raise SanctionsDataError(f"{source.source_id}: the file holds no companies or people.")
    total = len(parsed.entries) + parsed.unreadable
    if parsed.unreadable > MAX_UNREADABLE_SHARE * total:
        raise SanctionsDataError(
            f"{source.source_id}: {parsed.unreadable} of {total} records have no readable name."
        )
    if parsed.unreadable:
        logger.warning("%s: %d records have no name", source.source_id, parsed.unreadable)
    return parsed


# --- Folder --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SanctionsData:
    entries: tuple[SanctionsEntry, ...]
    checked_at: dict[str, datetime]  # per list: when its oldest file was last downloaded
    problems: tuple[str, ...]
    sample: bool


def read_manifest(folder: Path) -> dict[str, Any]:
    try:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SanctionsDataError(f"No readable {MANIFEST} in {folder}: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise SanctionsDataError(f"{folder / MANIFEST} is not a sanctions manifest.")
    return manifest


def _read_source(folder: Path, record: Any, source: ListSource) -> tuple[ParsedList, datetime]:
    if not isinstance(record, dict):
        raise SanctionsDataError(f"{source.source_id}: not downloaded.")
    try:
        # Only the file name is used, so a manifest cannot point outside its folder.
        content = (folder / Path(str(record["path"])).name).read_bytes()
        checked_at = datetime.fromisoformat(record["checked_at"])
        expected = record["sha256"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SanctionsDataError(f"{source.source_id}: cannot be read: {exc}") from exc
    if checked_at.tzinfo is None:
        raise SanctionsDataError(f"{source.source_id}: checked_at has no time zone.")
    if hashlib.sha256(content).hexdigest() != expected:
        raise SanctionsDataError(f"{source.source_id}: the file changed after download.")
    return parse_source(source, content), checked_at


def load_sanctions_data(folder: Path, *, allow_sample: bool = False) -> SanctionsData:
    """Read every list in ``folder``. A list with any problem is left out and reported.

    Sample data is refused unless ``allow_sample`` is set, because it names nobody real. It
    counts as checked now.
    """
    manifest = read_manifest(folder)
    sample = manifest.get("sample") is not False
    if sample and not allow_sample:
        raise SanctionsDataError(f"{folder} holds sample data, which protects against nobody.")

    entries: dict[str, list[SanctionsEntry]] = {}
    checked: dict[str, datetime] = {}
    failed: dict[str, str] = {}
    for source in SOURCES:
        try:
            parsed, checked_at = _read_source(
                folder, manifest["files"].get(source.source_id), source
            )
        except SanctionsDataError as exc:
            failed[source.list_name] = str(exc)
            logger.error("Sanctions list %s not loaded: %s", source.list_name, exc)
            continue
        if sample:
            checked_at = datetime.now(UTC)
        entries.setdefault(source.list_name, []).extend(parsed.entries)
        checked[source.list_name] = min(checked_at, checked.get(source.list_name, checked_at))
    return SanctionsData(
        entries=tuple(e for name, items in entries.items() if name not in failed for e in items),
        checked_at={name: at for name, at in checked.items() if name not in failed},
        problems=tuple(failed.values()),
        sample=sample,
    )


class FolderSanctionsMatcher:
    """Matches against the lists in a folder and picks up new downloads by itself."""

    def __init__(self, folder: Path, *, allow_sample: bool = False) -> None:
        self._folder = folder
        self._allow_sample = allow_sample
        self._lock = asyncio.Lock()
        self._version = self._current_version()
        self.data, self._matcher = self._load()

    def _current_version(self) -> int:
        try:
            return (self._folder / MANIFEST).stat().st_mtime_ns
        except OSError:
            return 0

    def _load(self) -> tuple[SanctionsData, LocalSanctionsMatcher]:
        data = load_sanctions_data(self._folder, allow_sample=self._allow_sample)
        return data, LocalSanctionsMatcher(data.entries, list_updated_at=data.checked_at)

    async def check(
        self,
        vendor: VendorProfile,
        *,
        lists: tuple[str, ...],
        registry_owners: tuple[OwnerRecord, ...] = (),
        registration: CompanyRegistration | None = None,
    ) -> SanctionsCheckResult:
        async with self._lock:
            version = self._current_version()
            if version != self._version:
                self._version = version
                try:
                    self.data, self._matcher = await asyncio.to_thread(self._load)
                except SanctionsDataError:
                    # Keep the last good data. It becomes stale, and then vendors go to review.
                    logger.exception("Could not reload sanctions lists")
            matcher = self._matcher
        return await matcher.check(
            vendor, lists=lists, registry_owners=registry_owners, registration=registration
        )
