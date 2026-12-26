"""Offline deterministic evidence adapters for local runs and testing."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime

from vendor_screening.evidence.interfaces import (
    CrossReadFinding,
    DocumentInput,
    EvidenceDocument,
    ExtractedFact,
    NewsArticle,
    QuestionnaireItem,
    RegistryRecord,
    VendorProfile,
)
from vendor_screening.evidence.ssrf import validate_document_uri


class StubDocumentFetcher:
    """Fetches inline text or stubbed document content after validating URI safety."""

    def __init__(self, documents_by_uri: dict[str, str] | None = None) -> None:
        self.documents_by_uri = dict(documents_by_uri or {})

    async def fetch(self, doc: DocumentInput) -> EvidenceDocument:
        validate_document_uri(doc.uri)
        text = doc.inline_text
        if text is None:
            text = self.documents_by_uri.get(doc.uri)
        if text is None:
            raise FileNotFoundError(f"Document content unavailable for URI: {doc.uri}")

        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        evidence_id = f"ev_{uuid.uuid4().hex[:12]}"
        return EvidenceDocument(
            evidence_id=evidence_id,
            kind_expected=doc.kind_expected,
            source="vendor_upload",
            storage_uri=f"blob://evidence/{content_hash}",
            content_hash=content_hash,
            text=text,
            retrieved_at=datetime.now(UTC),
            expires_on=doc.expires_on,
            is_certificate=doc.kind_expected.endswith("certificate")
            or doc.kind_expected == "security_report",
        )


class StubRegistryClient:
    """In-memory corporate registry client for offline verification."""

    def __init__(self, records_by_name: dict[str, RegistryRecord] | None = None) -> None:
        self.records_by_name = {k.lower(): v for k, v in (records_by_name or {}).items()}

    async def lookup(self, vendor: VendorProfile) -> RegistryRecord:
        record = self.records_by_name.get(vendor.legal_name.lower())
        if record is not None:
            return record
        return RegistryRecord(verified=False, source="stub_registry")


class StubNewsClient:
    """In-memory adverse news provider."""

    def __init__(self, articles_by_vendor_ref: dict[str, list[NewsArticle]] | None = None) -> None:
        self.articles_by_vendor_ref = dict(articles_by_vendor_ref or {})

    async def search(self, vendor: VendorProfile) -> list[NewsArticle]:
        return list(self.articles_by_vendor_ref.get(vendor.vendor_ref, []))


class StubFactExtractor:
    """Deterministic fact extractor producing verbatim quotes from document lines."""

    async def extract(self, doc: EvidenceDocument) -> list[ExtractedFact]:
        facts: list[ExtractedFact] = []
        for raw_line in doc.text.splitlines():
            line = raw_line.strip()
            if ":" in line:
                key, _, val = line.partition(":")
                key_clean = key.strip().lower().replace(" ", "_")
                val_clean = val.strip()
                if key_clean in {"holder", "scope", "valid_until", "issuer", "owner"} and val_clean:
                    facts.append(
                        ExtractedFact(
                            field_name=key_clean,
                            value=val_clean,
                            quote=line,
                            evidence_id=doc.evidence_id,
                        )
                    )
        return facts


class StubCrossReader:
    """Deterministic cross-document contradiction checker.

    Spec rule: cross-read can raise a flag, never clear one.
    """

    async def cross_read(
        self,
        vendor: VendorProfile,
        facts: list[ExtractedFact],
        documents: list[EvidenceDocument],
        questionnaire: list[QuestionnaireItem],
    ) -> list[CrossReadFinding]:
        owners_seen: dict[str, str] = {}
        findings: list[CrossReadFinding] = []
        for fact in facts:
            if fact.field_name == "owner":
                norm = fact.value.strip().lower()
                if owners_seen and norm not in owners_seen:
                    prior_ev = next(iter(owners_seen.values()))
                    findings.append(
                        CrossReadFinding(
                            summary="Documents report conflicting beneficial owners.",
                            evidence_ids=(prior_ev, fact.evidence_id),
                            is_conflict=True,
                        )
                    )
                owners_seen[norm] = fact.evidence_id
        return findings
