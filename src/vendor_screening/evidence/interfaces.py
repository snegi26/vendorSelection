"""Evidence interfaces and normalized evidence records."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Protocol, runtime_checkable

from vendor_screening.core.types import TradeDirection


@dataclass(frozen=True)
class OwnerRecord:
    name: str
    ownership_pct: float
    is_individual: bool = True
    country: str | None = None


@dataclass(frozen=True)
class TradeProfile:
    """Import/export trade metadata for cross-border commodity screening."""

    trade_direction: TradeDirection
    commodities: tuple[str, ...] = ()
    hs_codes: tuple[str, ...] = ()
    origin_countries: tuple[str, ...] = ()
    destination_countries: tuple[str, ...] = ()
    transit_countries: tuple[str, ...] = ()

    def all_countries(self) -> tuple[str, ...]:
        return (*self.origin_countries, *self.destination_countries, *self.transit_countries)


@dataclass(frozen=True)
class VendorProfile:
    vendor_ref: str
    legal_name: str
    country: str
    provides: str
    expected_annual_spend_amount: Decimal
    expected_annual_spend_currency: str = "CAD"
    owners: tuple[OwnerRecord, ...] = ()
    directors: tuple[str, ...] = ()
    language: str = "en"
    trade: TradeProfile | None = None


@dataclass(frozen=True)
class DocumentInput:
    kind_expected: str
    uri: str
    inline_text: str | None = None
    expires_on: date | None = None


@dataclass(frozen=True)
class EvidenceDocument:
    evidence_id: str
    kind_expected: str
    source: str
    storage_uri: str
    content_hash: str
    text: str
    retrieved_at: datetime
    expires_on: date | None = None
    is_certificate: bool = False


@dataclass(frozen=True)
class NewsArticle:
    evidence_id: str
    source: str
    url: str
    title: str
    text: str
    content_hash: str
    published_at: datetime
    retrieved_at: datetime


@dataclass(frozen=True)
class QuestionnaireItem:
    evidence_id: str
    question: str
    answer_text: str
    related_excerpt: str | None = None


@dataclass(frozen=True)
class CompanyRegistration:
    """A company number, which is only unique within its country."""

    country: str
    number: str


@dataclass(frozen=True)
class SanctionsMatch:
    entity_name: str
    list_name: str
    match_type: str  # "confirmed" | "candidate"
    subject_role: str  # "vendor" | "owner" | "director"
    is_individual: bool
    ownership_pct: float = 0.0
    score: float = 1.0


@dataclass(frozen=True)
class SanctionsCheckResult:
    confirmed_vendor_match: bool
    listed_ownership_pct: float
    open_list_candidates: int
    ownership_complete: bool
    list_fresh: bool
    matches: tuple[SanctionsMatch, ...] = ()


@dataclass(frozen=True)
class RegistryRecord:
    verified: bool
    legal_name: str | None = None
    country: str | None = None
    registration_number: str | None = None
    active: bool = True
    owners: tuple[OwnerRecord, ...] = ()
    source: str = "registry"


@dataclass(frozen=True)
class ExtractedFact:
    field_name: str
    value: str
    quote: str
    evidence_id: str


@dataclass(frozen=True)
class CrossReadFinding:
    summary: str
    evidence_ids: tuple[str, ...] = ()
    is_conflict: bool = True
    details: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class SanctionsMatcher(Protocol):
    async def check(
        self,
        vendor: VendorProfile,
        *,
        lists: tuple[str, ...],
        registry_owners: tuple[OwnerRecord, ...] = (),
        registration: CompanyRegistration | None = None,
    ) -> SanctionsCheckResult: ...


@runtime_checkable
class RegistryClient(Protocol):
    async def lookup(self, vendor: VendorProfile) -> RegistryRecord: ...


@runtime_checkable
class NewsClient(Protocol):
    async def search(self, vendor: VendorProfile) -> list[NewsArticle]: ...


@runtime_checkable
class DocumentFetcher(Protocol):
    async def fetch(self, doc: DocumentInput) -> EvidenceDocument: ...


@runtime_checkable
class FactExtractor(Protocol):
    async def extract(self, doc: EvidenceDocument) -> list[ExtractedFact]: ...


@runtime_checkable
class CrossReader(Protocol):
    async def cross_read(
        self,
        vendor: VendorProfile,
        facts: list[ExtractedFact],
        documents: list[EvidenceDocument],
        questionnaire: list[QuestionnaireItem],
    ) -> list[CrossReadFinding]: ...
