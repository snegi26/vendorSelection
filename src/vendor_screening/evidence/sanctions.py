"""Deterministic sanctions matching and Canada 50% deemed-ownership calculation.

Rules implemented:
- Individual owners and directors are matched locally inside the component; their
  names are never sent to a decision model.
- A vendor match is confirmed (R1 BLOCK) only by company registration number. A name
  match, even an exact one, is a candidate (R3 REVIEW) because names are not unique.
- Listed directors, and listed owners with no recorded stake, are open candidates (R3).
- A name matches the same name in any script, without accents, in another word order, or with
  words added or removed. Only an identical name counts as confirmed; the rest are candidates.
- Listed ownership stakes are summed (Canada deemed-ownership rule):
  >= 50% -> R2 BLOCK, > 0% and < 50% -> R4 REVIEW.
- Incomplete ownership (missing or total disclosed < 100% within tolerance) -> R5 REVIEW.
- Stale sanctions lists (> max_age), or a required list that was never loaded -> R16 REVIEW.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from difflib import SequenceMatcher
from functools import lru_cache

from vendor_screening.evidence.interfaces import (
    CompanyRegistration,
    OwnerRecord,
    SanctionsCheckResult,
    SanctionsMatch,
    VendorProfile,
)

_LEGAL_SUFFIX_RE = re.compile(
    r"\b(?:ltd|limited|inc|incorporated|corp|corporation|llc|llp|plc|gmbh|sa|sarl|co)\b\.?"
)
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]")
# Letters that Unicode does not split into a base letter and an accent.
_BASE_LETTERS = str.maketrans(
    {"ø": "o", "ł": "l", "đ": "d", "ð": "d", "þ": "th", "æ": "ae", "œ": "oe", "ı": "i"}  # noqa: RUF001
)
_MIN_SINGLE_WORD = 4


@lru_cache(maxsize=100_000)
def normalize_entity_name(name: str) -> str:
    """Lower-case letters and digits of any script, without punctuation or legal suffix.

    Empty when the name has no letter or digit at all.
    """
    kept = []
    for char in unicodedata.normalize("NFKC", name).casefold():
        category = unicodedata.category(char)
        if category[0] in "LNM":
            kept.append(char)
        elif category != "Cf":  # invisible characters join; anything else separates words
            kept.append(" ")
    text = " ".join("".join(kept).split())
    if not any(char.isalnum() for char in text):
        return ""  # nothing to compare
    # A name made only of suffix words, such as "SA Co", must not become empty.
    return " ".join(_LEGAL_SUFFIX_RE.sub(" ", text).split()) or text


@lru_cache(maxsize=100_000)
def _without_accents(normalized: str) -> str:
    split = unicodedata.normalize("NFKD", normalized.translate(_BASE_LETTERS))
    return unicodedata.normalize("NFC", "".join(c for c in split if not unicodedata.combining(c)))


def _name_similarity(subject: str, listed: str) -> float:
    """Compare two normalized names, ignoring accents, word order and extra words."""
    a, b = _without_accents(subject), _without_accents(listed)
    words_a, words_b = sorted(a.split()), sorted(b.split())
    shorter, longer = sorted((set(words_a), set(words_b)), key=len)
    specific = len(shorter) > 1 or any(len(word) >= _MIN_SINGLE_WORD for word in shorter)
    if specific and shorter <= longer:
        return 1.0
    return max(
        SequenceMatcher(None, a, b).ratio(),
        SequenceMatcher(None, " ".join(words_a), " ".join(words_b)).ratio(),
    )


@dataclass(frozen=True)
class SanctionsEntry:
    name: str
    list_name: str  # e.g., "CA_SEMA", "US_OFAC", "EU_CFSP", "UN_SC"
    entity_type: str = "company"  # "company" | "individual"
    aliases: tuple[str, ...] = ()
    registrations: tuple[CompanyRegistration, ...] = ()


class LocalSanctionsMatcher:
    """In-component deterministic sanctions list matcher."""

    def __init__(
        self,
        entries: tuple[SanctionsEntry, ...] = (),
        *,
        loaded_lists: Collection[str] = (),
        list_updated_at: datetime | None = None,
        max_list_age: timedelta = timedelta(hours=24),
        candidate_threshold: float = 0.82,
    ) -> None:
        """``loaded_lists`` names lists that were loaded but may hold no entries."""
        self.entries = entries
        self.loaded_lists = frozenset(loaded_lists) | {e.list_name for e in entries}
        self.list_updated_at = list_updated_at or datetime.now(UTC)
        self.max_list_age = max_list_age
        self.candidate_threshold = candidate_threshold

    async def check(
        self,
        vendor: VendorProfile,
        *,
        lists: tuple[str, ...],
        registry_owners: tuple[OwnerRecord, ...] = (),
        registration: CompanyRegistration | None = None,
    ) -> SanctionsCheckResult:
        now = datetime.now(UTC)
        active_lists = set(lists)
        # A list nobody loaded cannot show that a vendor is clean.
        list_fresh = (
            now - self.list_updated_at
        ) <= self.max_list_age and active_lists <= self.loaded_lists
        scoped_entries = [
            e for e in self.entries if not active_lists or e.list_name in active_lists
        ]

        matches: list[SanctionsMatch] = []
        confirmed_vendor_match = False

        # 1. Check the vendor legal entity itself
        vendor_match = _match_registration(registration, scoped_entries)
        if vendor_match is None:
            vendor_match = self._match_name(
                vendor.legal_name,
                scoped_entries,
                subject_role="vendor",
                is_individual=False,
            )
            if vendor_match is not None:
                vendor_match = replace(vendor_match, match_type="candidate")
        if vendor_match is not None:
            matches.append(vendor_match)
            if vendor_match.match_type == "confirmed":
                confirmed_vendor_match = True

        # 2. Check beneficial owners (combine intake + registry, deduplicated by normalized name)
        owners = _merge_owners(vendor.owners, registry_owners)
        total_disclosed_pct = sum(max(0.0, o.ownership_pct) for o in owners)
        ownership_complete = bool(owners) and abs(total_disclosed_pct - 100.0) <= 0.5

        listed_ownership = Decimal(0)  # exact, so that 16.7 + 33.3 reaches the 50% limit
        for owner in owners:
            m = self._match_name(
                owner.name,
                scoped_entries,
                subject_role="owner",
                is_individual=owner.is_individual,
                ownership_pct=owner.ownership_pct,
            )
            if m is not None:
                matches.append(m)
                if m.match_type == "confirmed":
                    listed_ownership += max(Decimal(0), Decimal(str(owner.ownership_pct)))

        # 3. Check directors locally (never sent to a decision model)
        for director in vendor.directors:
            m = self._match_name(
                director,
                scoped_entries,
                subject_role="director",
                is_individual=True,
            )
            if m is not None:
                matches.append(m)

        # A confirmed match that feeds neither R1 nor the ownership total still needs a person.
        open_candidates = sum(
            1
            for m in matches
            if m.match_type == "candidate" or (m.subject_role != "vendor" and m.ownership_pct <= 0)
        )
        # A name with nothing to compare was not checked, so a person must look at it.
        people = (vendor.legal_name, *(o.name for o in owners), *vendor.directors)
        open_candidates += sum(1 for name in people if not normalize_entity_name(name))

        return SanctionsCheckResult(
            confirmed_vendor_match=confirmed_vendor_match,
            listed_ownership_pct=float(listed_ownership),
            open_list_candidates=open_candidates,
            ownership_complete=ownership_complete,
            list_fresh=list_fresh,
            matches=tuple(matches),
        )

    def _match_name(
        self,
        subject_name: str,
        entries: list[SanctionsEntry],
        *,
        subject_role: str,
        is_individual: bool,
        ownership_pct: float = 0.0,
    ) -> SanctionsMatch | None:
        norm_subject = normalize_entity_name(subject_name)
        if not norm_subject:
            return None

        best_candidate: SanctionsMatch | None = None
        for entry in entries:
            names_to_check = (entry.name, *entry.aliases)
            for listed_name in names_to_check:
                norm_listed = normalize_entity_name(listed_name)
                if not norm_listed:
                    continue
                if norm_subject == norm_listed:
                    return SanctionsMatch(
                        entity_name=entry.name,
                        list_name=entry.list_name,
                        match_type="confirmed",
                        subject_role=subject_role,
                        # A listed person's name must never reach a decision model.
                        is_individual=is_individual or entry.entity_type == "individual",
                        ownership_pct=ownership_pct,
                        score=1.0,
                    )
                ratio = _name_similarity(norm_subject, norm_listed)
                if ratio >= self.candidate_threshold and (
                    best_candidate is None or ratio > best_candidate.score
                ):
                    best_candidate = SanctionsMatch(
                        entity_name=entry.name,
                        list_name=entry.list_name,
                        match_type="candidate",
                        subject_role=subject_role,
                        # A listed person's name must never reach a decision model.
                        is_individual=is_individual or entry.entity_type == "individual",
                        ownership_pct=ownership_pct,
                        score=round(ratio, 4),
                    )
        return best_candidate


def _registration_key(registration: CompanyRegistration) -> tuple[str, str]:
    number = _NON_ALNUM_RE.sub("", registration.number).upper()
    return registration.country.strip().upper(), number


def _match_registration(
    registration: CompanyRegistration | None,
    entries: list[SanctionsEntry],
) -> SanctionsMatch | None:
    if registration is None:
        return None
    key = _registration_key(registration)
    if not all(key):
        return None
    for entry in entries:
        if any(_registration_key(listed) == key for listed in entry.registrations):
            return SanctionsMatch(
                entity_name=entry.name,
                list_name=entry.list_name,
                match_type="confirmed",
                subject_role="vendor",
                is_individual=False,
            )
    return None


def _merge_owners(
    intake_owners: tuple[OwnerRecord, ...],
    registry_owners: tuple[OwnerRecord, ...],
) -> tuple[OwnerRecord, ...]:
    merged: dict[str, OwnerRecord] = {}
    for owner in intake_owners:
        merged[normalize_entity_name(owner.name) or owner.name] = owner
    for owner in registry_owners:
        merged[normalize_entity_name(owner.name) or owner.name] = owner
    return tuple(merged.values())
