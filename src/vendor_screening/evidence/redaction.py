"""Privacy redaction boundary applied before any external LLM or decision model call.

Spec privacy rules:
- Match individual owners and directors against lists inside the component.
  Do not send their names to a decision model.
- Remove bank details and personal identifiers before any model call.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from vendor_screening.evidence.interfaces import VendorProfile

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # IBAN (e.g., GB29 NWBK 6016 1331 9268 19 or DE89370400440532013000)
    (
        re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
        "[REDACTED_IBAN]",
    ),
    # Bank account / routing / SWIFT / transit numbers with common labels
    (
        re.compile(
            r"(?i)\b(?:account|acct|routing|transit|aba|bic|swift)\s*(?:no\.?|number|#|:)?\s*[A-Z0-9-]{6,24}\b"
        ),
        "[REDACTED_BANK_DETAIL]",
    ),
    # US SSN / Canadian SIN formatted 123-45-6789 or 123-456-789
    (
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\b\d{3}-\d{3}-\d{3}\b"),
        "[REDACTED_GOV_ID]",
    ),
    # Email addresses
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    # Phone numbers (North American and international)
    (
        re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"),
        "[REDACTED_PHONE]",
    ),
)


# Groups of four, as printed on invoices. Ordinary capitalised text can look like this,
# so a match is only redacted when the IBAN checksum is valid.
_SPACED_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ \u00a0-][A-Z0-9]{1,4}){3,8}\b")


def _redact_valid_iban(match: re.Match[str]) -> str:
    text = match.group(0)
    # The match may run on into following capitals, so try shorter endings too.
    ends = [m.start() for m in re.finditer(r"[ \u00a0-]", text)] + [len(text)]
    for end in reversed(ends):
        compact = re.sub(r"[^A-Z0-9]", "", text[:end])
        if len(compact) >= 15 and _iban_checksum_ok(compact):
            return "[REDACTED_IBAN]" + text[end:]
    return text


def _iban_checksum_ok(iban: str) -> bool:
    rearranged = iban[4:] + iban[:4]
    return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1


def _name_pattern(name: str) -> re.Pattern[str]:
    """Match a name across any spacing, and as ``Last, First``."""
    parts = [re.escape(p) for p in name.split()]
    forms = [r"\s+".join(parts)]
    if len(parts) > 1:
        forms.append(rf"{parts[-1]}\s*,\s*" + r"\s+".join(parts[:-1]))
    return re.compile(rf"(?i)(?<!\w)(?:{'|'.join(forms)})(?!\w)")


def redact_vendor_for_model(
    vendor: VendorProfile,
    *,
    individual_names: Sequence[str],
) -> VendorProfile:
    """Return the profile with people replaced by the same tokens used in the documents.

    Matching tokens let a model still notice that two documents name different owners.
    """

    def token(name: str) -> str:
        redacted = redact_for_model(name, individual_names=individual_names)
        return redacted if redacted != name else "[REDACTED_PERSON]"

    return replace(
        vendor,
        owners=tuple(
            replace(o, name=token(o.name)) if o.is_individual else o for o in vendor.owners
        ),
        directors=tuple(token(d) for d in vendor.directors),
    )


def redact_for_model(
    text: str,
    *,
    individual_names: Sequence[str] = (),
) -> str:
    """Strip bank details, personal identifiers, and named individual owners/directors."""
    redacted = text

    # Redact longest names first so full names match before partial tokens.
    unique_names = sorted(
        {name.strip() for name in individual_names if name and len(name.strip()) >= 3},
        key=len,
        reverse=True,
    )
    for idx, person_name in enumerate(unique_names, start=1):
        redacted = _name_pattern(person_name).sub(f"[REDACTED_PERSON_{idx}]", redacted)

    redacted = _SPACED_IBAN_RE.sub(_redact_valid_iban, redacted)
    for regex, replacement in _PATTERNS:
        redacted = regex.sub(replacement, redacted)

    return redacted
