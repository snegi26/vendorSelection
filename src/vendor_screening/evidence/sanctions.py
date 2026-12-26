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

import asyncio
import re
import unicodedata
from collections.abc import Collection, Mapping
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


@lru_cache(maxsize=10_000)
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


def _without_accents(normalized: str) -> str:
    split = unicodedata.normalize("NFKD", normalized.translate(_BASE_LETTERS))
    return unicodedata.normalize("NFC", "".join(c for c in split if not unicodedata.combining(c)))


class _Name:
    """One name, prepared once so that it can be compared with many others."""

    __slots__ = ("exact", "plain", "sorted_words", "words")

    def __init__(self, normalized: str) -> None:
        self.exact = normalized
        self.plain = _without_accents(normalized)
        words = sorted(self.plain.split())
        self.sorted_words = " ".join(words)
        self.words = frozenset(words)

    def similarity(self, listed: _Name, minimum: float) -> float:
        """Compare names, ignoring accents, word order and extra words.

        Returns 0 for anything below ``minimum``, which most pairs are.
        """
        shorter, longer = sorted((self.words, listed.words), key=len)
        if shorter <= longer and (
            len(shorter) > 1 or any(len(word) >= _MIN_SINGLE_WORD for word in shorter)
        ):
            return 1.0
        # Cheap upper bounds first: the lengths, then the letters in common.
        length, listed_length = len(self.plain), len(listed.plain)
        if 2 * min(length, listed_length) < minimum * (length + listed_length):
            return 0.0
        matcher = SequenceMatcher(None, self.plain, listed.plain)
        if matcher.quick_ratio() < minimum:
            return 0.0
        by_word = SequenceMatcher(None, self.sorted_words, listed.sorted_words)
        best = max(matcher.ratio(), by_word.ratio())
        return best if best >= minimum else 0.0


@dataclass(frozen=True)
class SanctionsEntry:
    name: str
    list_name: str  # e.g., "CA_SEMA", "US_OFAC", "EU_CFSP", "UN_SC"
    entity_type: str = "company"  # "company" | "individual"
    aliases: tuple[str, ...] = ()
    registrations: tuple[CompanyRegistration, ...] = ()
    # Aliases the publisher calls weak: too common to match loosely, so only when identical.
    weak_aliases: tuple[str, ...] = ()
    # The list restricts some dealings but is not a full block, so a match is never confirmed.
    review_only: bool = False


class LocalSanctionsMatcher:
    """In-component deterministic sanctions list matcher."""

    def __init__(
        self,
        entries: tuple[SanctionsEntry, ...] = (),
        *,
        loaded_lists: Collection[str] = (),
        list_updated_at: datetime | Mapping[str, datetime] | None = None,
        max_list_age: timedelta = timedelta(hours=24),
        candidate_threshold: float = 0.82,
    ) -> None:
        """``loaded_lists`` names lists that were loaded but may hold no entries.

        ``list_updated_at`` is when the data was last checked with its publisher. It is one
        time for every list, or a time per list; a list without one is then not loaded.
        """
        self.entries = entries
        self.loaded_lists = frozenset(loaded_lists) | {e.list_name for e in entries}
        if isinstance(list_updated_at, Mapping):
            self.list_updated_at = dict(list_updated_at)
        else:
            updated_at = list_updated_at or datetime.now(UTC)
            self.list_updated_at = dict.fromkeys(self.loaded_lists, updated_at)
        self._names = [
            (entry, _Name(normalized), weak)
            for entry in entries
            for weak, names in ((False, (entry.name, *entry.aliases)), (True, entry.weak_aliases))
            for name in names
            if (normalized := normalize_entity_name(name))
        ]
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
        # Real lists hold tens of thousands of names, so do not hold up other requests.
        return await asyncio.to_thread(self._check, vendor, lists, registry_owners, registration)

    def _is_fresh(self, list_name: str) -> bool:
        updated_at = self.list_updated_at.get(list_name)
        # A list nobody loaded cannot show that a vendor is clean.
        return updated_at is not None and datetime.now(UTC) - updated_at <= self.max_list_age

    def _check(
        self,
        vendor: VendorProfile,
        lists: tuple[str, ...],
        registry_owners: tuple[OwnerRecord, ...],
        registration: CompanyRegistration | None,
    ) -> SanctionsCheckResult:
        active_lists = frozenset(lists) or self.loaded_lists
        list_fresh = all(self._is_fresh(name) for name in active_lists)
        scoped_entries = [e for e in self.entries if e.list_name in active_lists]

        matches: list[SanctionsMatch] = []
        confirmed_vendor_match = False

        # 1. Check the vendor legal entity itself
        vendor_match = _match_registration(registration, scoped_entries)
        if vendor_match is None:
            vendor_match = self._match_name(
                vendor.legal_name,
                active_lists,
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
                active_lists,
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
                active_lists,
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
        lists: Collection[str],
        *,
        subject_role: str,
        is_individual: bool,
        ownership_pct: float = 0.0,
    ) -> SanctionsMatch | None:
        normalized = normalize_entity_name(subject_name)
        if not normalized:
            return None
        subject = _Name(normalized)

        def match(entry: SanctionsEntry, match_type: str, score: float) -> SanctionsMatch:
            return SanctionsMatch(
                entity_name=entry.name,
                list_name=entry.list_name,
                match_type=match_type,
                subject_role=subject_role,
                # A listed person's name must never reach a decision model.
                is_individual=is_individual or entry.entity_type == "individual",
                ownership_pct=ownership_pct,
                score=round(score, 4),
            )

        best: tuple[float, SanctionsEntry] | None = None
        for entry, listed, weak in self._names:
            if entry.list_name not in lists:
                continue
            identical = subject.exact == listed.exact
            if identical and not (weak or entry.review_only):
                return match(entry, "confirmed", 1.0)
            if weak:
                score = 1.0 if identical else 0.0
            else:
                score = subject.similarity(listed, self.candidate_threshold)
            if score > (best[0] if best else 0.0):
                best = (score, entry)
        return match(best[1], "candidate", best[0]) if best else None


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
        if entry.review_only:
            continue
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
