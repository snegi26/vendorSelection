"""Privacy redaction boundary applied before any external LLM or decision model call.

Spec privacy rules:
- Match individual owners and directors against lists inside the component.
  Do not send their names to a decision model.
- Remove bank details and personal identifiers before any model call.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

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
        pattern = re.compile(rf"(?i)\b{re.escape(person_name)}\b")
        redacted = pattern.sub(f"[REDACTED_PERSON_{idx}]", redacted)

    for regex, replacement in _PATTERNS:
        redacted = regex.sub(replacement, redacted)

    return redacted
