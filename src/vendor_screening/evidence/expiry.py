"""Document expiry from the document's own verified text, checked in code.

The host's ``expires_on`` is a claim about the document, so it never overrides what the
document states: the earliest known date wins. A date that cannot be read with certainty,
or a certificate or required document with no date at all, is an evidence error (R8), never a
pass.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

from vendor_screening.evidence.interfaces import EvidenceDocument, ExtractedFact
from vendor_screening.evidence.quote_check import canonicalize_text

EXPIRY_FIELDS = frozenset({"valid_until", "expires_on", "expiry_date"})

# Unambiguous formats only: 03/04/2026 could be March or April, so a person decides.
_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y")


@dataclass(frozen=True)
class ExpiryAssessment:
    expires_on: date | None
    error: bool

    def expired(self, today: date) -> bool:
        return self.expires_on is not None and self.expires_on < today


def parse_unambiguous_date(value: str) -> date | None:
    text = canonicalize_text(value).rstrip(".")
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def assess_expiry(
    doc: EvidenceDocument,
    verified_facts: Sequence[ExtractedFact],
    *,
    required: bool = False,
) -> ExpiryAssessment:
    dates = [doc.expires_on] if doc.expires_on is not None else []
    error = False

    for fact in verified_facts:
        if fact.evidence_id != doc.evidence_id or fact.field_name not in EXPIRY_FIELDS:
            continue
        # The quote is verified against the source; the extracted value must be in the quote.
        value = canonicalize_text(fact.value)
        stated = parse_unambiguous_date(value)
        if stated is None or value not in canonicalize_text(fact.quote):
            error = True
        else:
            dates.append(stated)

    if not dates and (doc.is_certificate or required):
        error = True
    return ExpiryAssessment(expires_on=min(dates, default=None), error=error)
