"""Evidence interfaces, quote verification, PII redaction, SSRF protection, and sanctions."""

from vendor_screening.evidence.interfaces import (
    CrossReader,
    CrossReadFinding,
    DocumentFetcher,
    DocumentInput,
    EvidenceDocument,
    ExtractedFact,
    FactExtractor,
    NewsArticle,
    NewsClient,
    OwnerRecord,
    QuestionnaireItem,
    RegistryClient,
    RegistryRecord,
    SanctionsCheckResult,
    SanctionsMatch,
    SanctionsMatcher,
    TradeProfile,
    VendorProfile,
)
from vendor_screening.evidence.quote_check import (
    QuoteVerificationResult,
    VerifiedFact,
    canonicalize_text,
    verify_extracted_quotes,
)
from vendor_screening.evidence.redaction import redact_for_model
from vendor_screening.evidence.sanctions import (
    LocalSanctionsMatcher,
    SanctionsEntry,
    normalize_entity_name,
)
from vendor_screening.evidence.ssrf import UnsafeDocumentURIError, validate_document_uri
from vendor_screening.evidence.stubs import (
    StubCrossReader,
    StubDocumentFetcher,
    StubFactExtractor,
    StubNewsClient,
    StubRegistryClient,
)

__all__ = [
    "CrossReadFinding",
    "CrossReader",
    "DocumentFetcher",
    "DocumentInput",
    "EvidenceDocument",
    "ExtractedFact",
    "FactExtractor",
    "LocalSanctionsMatcher",
    "NewsArticle",
    "NewsClient",
    "OwnerRecord",
    "QuestionnaireItem",
    "QuoteVerificationResult",
    "RegistryClient",
    "RegistryRecord",
    "SanctionsCheckResult",
    "SanctionsEntry",
    "SanctionsMatch",
    "SanctionsMatcher",
    "StubCrossReader",
    "StubDocumentFetcher",
    "StubFactExtractor",
    "StubNewsClient",
    "StubRegistryClient",
    "TradeProfile",
    "UnsafeDocumentURIError",
    "VendorProfile",
    "VerifiedFact",
    "canonicalize_text",
    "normalize_entity_name",
    "redact_for_model",
    "validate_document_uri",
    "verify_extracted_quotes",
]
