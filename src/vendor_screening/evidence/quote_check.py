"""Deterministic quote verification for LLM-extracted facts.

Spec failure rule:
- Extracted quote is not in the source -> drop the fact and record an evidence error (R8).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from vendor_screening.evidence.interfaces import ExtractedFact

_WHITESPACE_RE = re.compile(r"\s+")


def canonicalize_text(text: str) -> str:
    """Normalize Unicode compatibility forms and collapse whitespace deterministically."""
    normalized = unicodedata.normalize("NFKC", text)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


@dataclass(frozen=True)
class VerifiedFact:
    fact: ExtractedFact
    canonical_start: int
    canonical_end: int


@dataclass(frozen=True)
class QuoteVerificationResult:
    verified: tuple[VerifiedFact, ...]
    dropped: tuple[ExtractedFact, ...]

    @property
    def error_count(self) -> int:
        return len(self.dropped)


def verify_extracted_quotes(
    source_text: str,
    facts: Sequence[ExtractedFact],
) -> QuoteVerificationResult:
    """Verify every extracted quote appears verbatim in the canonicalized source text."""
    canonical_source = canonicalize_text(source_text)
    verified: list[VerifiedFact] = []
    dropped: list[ExtractedFact] = []

    for fact in facts:
        canonical_quote = canonicalize_text(fact.quote)
        if not canonical_quote:
            dropped.append(fact)
            continue

        idx = canonical_source.find(canonical_quote)
        if idx == -1:
            dropped.append(fact)
        else:
            verified.append(
                VerifiedFact(
                    fact=fact,
                    canonical_start=idx,
                    canonical_end=idx + len(canonical_quote),
                )
            )

    return QuoteVerificationResult(verified=tuple(verified), dropped=tuple(dropped))
