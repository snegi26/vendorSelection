"""Tests for quote verification, PII/owner redaction, SSRF guard, sanctions, and packs."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from vendor_screening.evidence import (
    ExtractedFact,
    LocalSanctionsMatcher,
    OwnerRecord,
    SanctionsEntry,
    UnsafeDocumentURIError,
    VendorProfile,
    redact_for_model,
    validate_document_uri,
    verify_extracted_quotes,
)
from vendor_screening.packs import PackRegistry, load_pack_from_dict


def test_quote_verification_drops_hallucinated_quotes() -> None:
    source = (
        "Holder:  Example Hosting Ltd.\n"
        "Scope: Managed database hosting\n"
        "Valid until: 2027-12-31"
    )
    facts = [
        ExtractedFact("holder", "Example Hosting Ltd.", "Holder: Example Hosting Ltd.", "ev_1"),
        ExtractedFact("issuer", "Trusted Auditor", "Issuer: Fabricated Quote", "ev_1"),
    ]
    res = verify_extracted_quotes(source, facts)
    assert len(res.verified) == 1
    assert res.verified[0].fact.field_name == "holder"
    assert res.error_count == 1
    assert res.dropped[0].field_name == "issuer"


def test_pii_bank_details_and_individual_names_redacted_before_model_call() -> None:
    raw = (
        "Director Jane Doe (jane.doe@example.com, +1 416-555-0199) "
        "authorized IBAN DE89370400440532013000 and Account # 1234567890, SIN 123-456-789."
    )
    redacted = redact_for_model(raw, individual_names=("Jane Doe",))
    assert "Jane Doe" not in redacted
    assert "jane.doe@example.com" not in redacted
    assert "416-555-0199" not in redacted
    assert "DE89370400440532013000" not in redacted
    assert "1234567890" not in redacted
    assert "123-456-789" not in redacted
    assert "[REDACTED_PERSON_1]" in redacted
    assert "[REDACTED_IBAN]" in redacted
    assert "[REDACTED_BANK_DETAIL]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_GOV_ID]" in redacted


@pytest.mark.parametrize(
    "bad_uri",
    [
        "http://example.com/doc.pdf",
        "file:///etc/passwd",
        "https://localhost/doc.pdf",
        "https://127.0.0.1/secret",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.5/internal.pdf",
        "https://metadata.google.internal/computeMetadata/v1/",
    ],
)
def test_ssrf_guard_blocks_unsafe_uris(bad_uri: str) -> None:
    with pytest.raises(UnsafeDocumentURIError):
        validate_document_uri(bad_uri)


def test_ssrf_guard_allows_public_https_uri() -> None:
    assert validate_document_uri("https://docs.example.com/soc2.pdf") == "https://docs.example.com/soc2.pdf"


@pytest.mark.asyncio
async def test_canada_deemed_ownership_sums_listed_holdings_and_detects_staleness() -> None:
    matcher = LocalSanctionsMatcher(
        entries=(
            SanctionsEntry(name="Alice Sanctioned", list_name="CA_SEMA", entity_type="individual"),
            SanctionsEntry(name="Bob Sanctioned", list_name="US_OFAC", entity_type="individual"),
        ),
        list_updated_at=datetime.now(UTC) - timedelta(hours=48),  # stale (>24h)
    )
    vendor = VendorProfile(
        vendor_ref="v_1",
        legal_name="Clean Shell Corp.",
        country="CA",
        provides="hosting",
        expected_annual_spend_amount=Decimal("10000.00"),
        owners=(
            OwnerRecord(name="Alice Sanctioned", ownership_pct=30.0, is_individual=True),
            OwnerRecord(name="Bob Sanctioned", ownership_pct=25.0, is_individual=True),
            OwnerRecord(name="Unlisted Partner", ownership_pct=45.0, is_individual=True),
        ),
    )
    res = await matcher.check(vendor, lists=("CA_SEMA", "US_OFAC"))
    assert not res.confirmed_vendor_match
    assert res.listed_ownership_pct == 55.0  # 30% + 25% >= 50% -> R2 BLOCK
    assert res.ownership_complete is True
    assert res.list_fresh is False  # -> R16


def test_screening_pack_cannot_weaken_core_invariants() -> None:
    registry = PackRegistry.load_builtin()
    pack = registry.get("software-services@3")
    assert "security_report" in pack.required_documents

    with pytest.raises(ValueError, match="weaken core invariants"):
        load_pack_from_dict(
            {
                "name": "bad-pack",
                "version": 1,
                "industry": "software",
                "required_documents": ["security_report"],
                "sanctions_lists": ["CA_SEMA"],
                "expiry_days": 90,
                "risk_tiers": {
                    "low_max_annual_spend": "10000",
                    "medium_max_annual_spend": "50000",
                },
                "disable_block_rules": True,
            }
        )
