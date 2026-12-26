"""Six-step vendor screening pipeline orchestrator.

Step 1: Intake (code) — pack lookup, risk tier, document fetch & SSRF validation, news.
Step 2: Rules & lists (code) — registry check, local sanctions & ownership totals, doc expiry.
Step 3: Extract facts (LLM) — extract structured facts, drop any unverified quote (-> R8).
Step 4: Decision model (swappable, single pinned provider) — one evidence item per request,
        PII/bank/individual-name redaction, option-reversed choice questions, calibration gate.
Step 5: Cross-read (LLM) — cross-document contradiction detection (can only raise flags).
Step 6: Policy (code) — deterministic R1-R16 evaluation + atomic audit/outbox persistence.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Any

from vendor_screening.core.calibration import auto_pass_allowed, resolve_effective_mode
from vendor_screening.core.policy import POLICY_VERSION, evaluate_policy
from vendor_screening.core.questions import (
    CERTIFICATE_QUESTION_IDS,
    CORE_QUESTION_SET,
    DEFAULT_THRESHOLDS,
    DOCUMENT_QUESTION_IDS,
    NEWS_QUESTION_IDS,
    QUESTIONNAIRE_CONFLICT_QUESTION_IDS,
    QUESTIONNAIRE_QUESTION_IDS,
    SignalEvaluation,
    combine_signals,
    evaluate_document_answers,
    evaluate_news_answers,
    evaluate_questionnaire_answers,
    evaluate_supplemental_answers,
    expand_choice_questions_with_reversal,
    is_other_company,
    largest_request_size,
)
from vendor_screening.core.types import (
    CalibrationProfile,
    Facts,
    Outcome,
    PolicyDecision,
    Question,
    Result,
    ScreeningMode,
    Signals,
    SupplementalQuestion,
    Trigger,
)
from vendor_screening.evidence.expiry import assess_expiry
from vendor_screening.evidence.interfaces import (
    CompanyRegistration,
    CrossReader,
    DocumentFetcher,
    DocumentInput,
    EvidenceDocument,
    ExtractedFact,
    NewsClient,
    QuestionnaireItem,
    RegistryClient,
    RegistryRecord,
    SanctionsMatcher,
    VendorProfile,
)
from vendor_screening.evidence.quote_check import verify_extracted_quotes
from vendor_screening.evidence.redaction import redact_for_model, redact_vendor_for_model
from vendor_screening.evidence.sanctions import LocalSanctionsMatcher
from vendor_screening.evidence.stubs import (
    StubCrossReader,
    StubDocumentFetcher,
    StubFactExtractor,
    StubNewsClient,
    StubRegistryClient,
)
from vendor_screening.models.base import DecisionModel, invoke_with_retry
from vendor_screening.packs.schema import PackRegistry, ScreeningPack
from vendor_screening.storage.repository import (
    AnswerAuditRecord,
    EvidenceAuditRecord,
    ScreeningAlreadyFinishedError,
    ScreeningRepository,
)

logger = logging.getLogger(__name__)

# Longer than any healthy run, including provider retries.
STALLED_AFTER = timedelta(minutes=15)
DEFAULT_REVIEW_SLA_HOURS = 48
# How long a reviewer may clear a vendor for when the pack is no longer known.
DEFAULT_EXPIRY_DAYS = 30


@dataclass(frozen=True)
class ScreeningRequestData:
    vendor: VendorProfile
    pack_id: str
    trigger: Trigger = Trigger.ONBOARDING
    documents: tuple[DocumentInput, ...] = ()
    questionnaire: tuple[QuestionnaireItem, ...] = ()
    tenant_mode_override: ScreeningMode | None = None


@dataclass(frozen=True)
class PipelineResult:
    screening_id: str
    decision: PolicyDecision
    facts: Facts
    signals: Signals
    mode: ScreeningMode
    auto_pass_enabled: bool
    profile_id: str | None
    order_inconsistencies: int = 0
    review_id: str | None = None


@dataclass
class ScreeningOrchestrator:
    repository: ScreeningRepository
    pack_registry: PackRegistry
    decision_model: DecisionModel
    default_mode: ScreeningMode = ScreeningMode.SHADOW
    sanctions_matcher: SanctionsMatcher = field(default_factory=LocalSanctionsMatcher)
    registry_client: RegistryClient = field(default_factory=StubRegistryClient)
    news_client: NewsClient = field(default_factory=StubNewsClient)
    document_fetcher: DocumentFetcher = field(default_factory=StubDocumentFetcher)
    fact_extractor: StubFactExtractor = field(default_factory=StubFactExtractor)
    cross_reader: CrossReader = field(default_factory=StubCrossReader)
    enable_cross_read: bool = True

    async def run_screening(
        self,
        *,
        tenant_id: str,
        screening_id: str,
        request: ScreeningRequestData,
    ) -> PipelineResult | None:
        """Execute a screening and guarantee it finishes: a crash goes to a reviewer."""
        try:
            return await self.execute_screening(
                tenant_id=tenant_id, screening_id=screening_id, request=request
            )
        except ScreeningAlreadyFinishedError:
            logger.warning("Screening %s finished after it was already closed", screening_id)
        except Exception as exc:
            logger.exception("Screening %s failed", screening_id)
            self._record_failure(tenant_id, screening_id, type(exc).__name__)
        return None

    def recover_stalled_screenings(self, *, now: datetime | None = None) -> list[str]:
        """Send runs that never finished, such as after a restart, to a reviewer."""
        cutoff = (now or datetime.now(UTC)) - STALLED_AFTER
        recovered: list[str] = []
        for tenant_id, screening_id in self.repository.list_unfinished_screenings(
            created_before=cutoff
        ):
            try:
                if self._record_failure(tenant_id, screening_id, "Stalled"):
                    recovered.append(screening_id)
            except Exception:  # one bad record must not stop the others
                logger.exception("Could not recover screening %s", screening_id)
        return recovered

    def _record_failure(self, tenant_id: str, screening_id: str, failure: str) -> bool:
        record = self.repository.get_screening(tenant_id=tenant_id, screening_id=screening_id)
        try:
            pack = self.pack_registry.get(record["pack_version"])
            sla_hours, expiry_days = pack.review_sla_hours, pack.expiry_days
        except KeyError:  # the pack was retired; the vendor still needs a reviewer
            sla_hours, expiry_days = DEFAULT_REVIEW_SLA_HOURS, DEFAULT_EXPIRY_DAYS
        try:
            self.repository.complete_screening(
                tenant_id=tenant_id,
                screening_id=screening_id,
                decision=PolicyDecision(
                    outcome=Outcome.REVIEW,
                    reasons=("R8_EVIDENCE_ERROR",),
                    secondary_reasons=(),
                    policy_version=POLICY_VERSION,
                ),
                risk_tier=record["risk_tier"],
                mode=ScreeningMode(record["mode"]),
                expiry_days=expiry_days,
                review_sla_hours=sla_hours,
                evidence_records=[],
                answer_records=[],
                failure=failure,
            )
        except ScreeningAlreadyFinishedError:
            return False
        return True

    async def execute_screening(
        self,
        *,
        tenant_id: str,
        screening_id: str,
        request: ScreeningRequestData,
        decision_model_override: DecisionModel | None = None,
    ) -> PipelineResult:
        """Execute all six steps and atomically commit outcome, audit, and outbox."""
        pack = self.pack_registry.get(request.pack_id)
        effective_mode = resolve_effective_mode(self.default_mode, request.tenant_mode_override)
        # Pin one single decision model instance for the entire screening run.
        model = decision_model_override or self.decision_model

        # --- Step 1: Intake (code) ---
        risk_tier = pack.determine_risk_tier(request.vendor)
        evidence_errors = 0
        evidence_records: list[EvidenceAuditRecord] = []
        fetched_docs: list[EvidenceDocument] = []

        for doc_input in request.documents:
            try:
                fetched = await self.document_fetcher.fetch(doc_input)
                fetched_docs.append(fetched)
                evidence_records.append(
                    EvidenceAuditRecord(
                        evidence_id=fetched.evidence_id,
                        kind=fetched.kind_expected,
                        source=fetched.source,
                        content_hash=fetched.content_hash,
                        storage_uri=fetched.storage_uri,
                        retrieved_at=fetched.retrieved_at,
                    )
                )
            except Exception:
                evidence_errors += 1

        try:
            found = await self.news_client.search(request.vendor)
            news_articles = list({article.evidence_id: article for article in found}.values())
        except Exception:
            news_articles = []
            evidence_errors += 1

        for article in news_articles:
            evidence_records.append(
                EvidenceAuditRecord(
                    evidence_id=article.evidence_id,
                    kind="news_article",
                    source=article.source,
                    content_hash=article.content_hash,
                    storage_uri=article.url,
                    retrieved_at=article.retrieved_at,
                )
            )

        # --- Step 2 & Step 3: Rules/lists (code), then fact extraction (LLM) ---
        # The registry comes first: it can name owners the host did not, and every known
        # person must be redacted before any text reaches a model.
        registry_record, registry_error = await self._safe_registry_lookup(request.vendor)
        individual_names = _collect_individual_names(request.vendor, registry_record)
        redacted_docs = [
            replace(d, text=redact_for_model(d.text, individual_names=individual_names))
            for d in fetched_docs
        ]
        redacted_questionnaire = [
            replace(
                qa,
                question=redact_for_model(qa.question, individual_names=individual_names),
                answer_text=redact_for_model(qa.answer_text, individual_names=individual_names),
                related_excerpt=(
                    redact_for_model(qa.related_excerpt, individual_names=individual_names)
                    if qa.related_excerpt
                    else None
                ),
            )
            for qa in request.questionnaire
        ]
        verified_facts, extract_errors = await self._extract_and_verify_docs(redacted_docs)
        if registry_error:
            evidence_errors += 1
        evidence_errors += extract_errors

        # Sanctions & Canada 50% deemed-ownership check (strictly local inside component)
        sanctions = await self.sanctions_matcher.check(
            request.vendor,
            lists=tuple(pack.sanctions_lists),
            registry_owners=registry_record.owners,
            registration=(
                CompanyRegistration(
                    country=registry_record.country or request.vendor.country,
                    number=registry_record.registration_number,
                )
                if registry_record.verified and registry_record.registration_number
                else None
            ),
        )

        # Required documents (base + trade direction + commodity conditionals) & expiry dates
        today = datetime.now(UTC).date()
        present_doc_kinds = {doc.kind_expected for doc in fetched_docs}
        required_docs = pack.required_documents_for(request.vendor)
        missing_docs = sum(1 for req in required_docs if req not in present_doc_kinds)
        expiries = [
            assess_expiry(doc, verified_facts, required=doc.kind_expected in required_docs)
            for doc in fetched_docs
        ]
        expired_docs = sum(1 for e in expiries if e.expired(today))
        evidence_errors += sum(1 for e in expiries if e.error)

        # --- Step 4: Decision model (one evidence item per request, redacted, reversed choices) ---
        question_set = pack.build_question_set(CORE_QUESTION_SET)
        q_by_id = question_set.by_id()
        qset_hash = question_set.content_hash()
        supplemental = pack.supplemental_questions()

        raw_item_results: list[tuple[str, str, dict[str, Any], Result]] = []
        answer_audit_records: list[AnswerAuditRecord] = []

        # 4a. Documents (core questions + applicable pack supplemental questions)
        for doc in redacted_docs:
            extras = [s for s in supplemental if s.applies("document", doc.kind_expected)]
            doc_ids = CERTIFICATE_QUESTION_IDS if doc.is_certificate else DOCUMENT_QUESTION_IDS
            expanded = _build_request(q_by_id, doc_ids, extras)
            doc_state: dict[str, Any] = {
                "vendor_legal_name": request.vendor.legal_name,
                "vendor_country": request.vendor.country,
                "vendor_provides": request.vendor.provides,
                "kind_expected": doc.kind_expected,
                "text": doc.text,
            }
            if request.vendor.trade is not None:
                doc_state["trade"] = {
                    "direction": request.vendor.trade.trade_direction.value,
                    "commodities": list(request.vendor.trade.commodities),
                    "hs_codes": list(request.vendor.trade.hs_codes),
                    "origin_countries": list(request.vendor.trade.origin_countries),
                    "destination_countries": list(request.vendor.trade.destination_countries),
                    "transit_countries": list(request.vendor.trade.transit_countries),
                }
            res = await invoke_with_retry(model, doc_state, expanded)
            raw_item_results.append(
                ("document", doc.evidence_id, {"doc": doc, "extras": extras}, res)
            )

        # 4b. News articles
        news_extras = [s for s in supplemental if s.applies("news")]
        for article in news_articles:
            news_questions = _build_request(q_by_id, NEWS_QUESTION_IDS, news_extras)
            state = {
                "vendor_legal_name": request.vendor.legal_name,
                "vendor_country": request.vendor.country,
                "article_title": redact_for_model(article.title, individual_names=individual_names),
                "text": redact_for_model(article.text, individual_names=individual_names),
            }
            res = await invoke_with_retry(model, state, news_questions)
            raw_item_results.append(
                ("news", article.evidence_id, {"extras": news_extras}, res)
            )

        # 4c. Questionnaire answers
        qa_extras = [s for s in supplemental if s.applies("questionnaire")]
        for qa in redacted_questionnaire:
            qa_ids = (
                QUESTIONNAIRE_CONFLICT_QUESTION_IDS
                if qa.related_excerpt
                else QUESTIONNAIRE_QUESTION_IDS
            )
            qa_qs = _build_request(q_by_id, qa_ids, qa_extras)
            qa_state: dict[str, Any] = {
                "question": qa.question,
                "text": qa.answer_text,
                "excerpt": qa.related_excerpt,
            }
            res = await invoke_with_retry(model, qa_state, qa_qs)
            raw_item_results.append(
                (
                    "questionnaire",
                    qa.evidence_id,
                    {"has_conflict": bool(qa.related_excerpt), "extras": qa_extras},
                    res,
                )
            )

        # 4d. Company-only list match context (never individuals; never clears a sanctions match)
        for idx, match in enumerate(sanctions.matches):
            if match.match_type == "candidate" and not match.is_individual:
                list_qs = expand_choice_questions_with_reversal([q_by_id["LIST_CONTEXT"]])
                state = {
                    "vendor_legal_name": request.vendor.legal_name,
                    "vendor_country": request.vendor.country,
                    "matched_company_name": match.entity_name,
                    "sanctions_list": match.list_name,
                }
                res = await invoke_with_retry(model, state, list_qs)
                raw_item_results.append(("list_context", f"list_match_{idx}", {}, res))

        # Determine response model version and look up approved CalibrationProfile
        # A response that answered without naming its version counts as an unknown version.
        observed_versions = {res.model_version for _, _, _, res in raw_item_results if res.answers}
        profile: CalibrationProfile | None = None
        auto_pass_permitted = False

        if len(observed_versions) == 1 and "" not in observed_versions:
            observed_version = next(iter(observed_versions))
            profile = self.repository.find_calibration_profile(
                tenant_id=tenant_id,
                provider=model.provider,
                model_version=observed_version,
                question_set=question_set.name,
                language=request.vendor.language,
            )
            if profile is not None:
                # Verify against the core calibration gate using response metadata.
                probe_result = Result(
                    provider=model.provider,
                    model_version=observed_version,
                    answers={},
                    failed={},
                )
                auto_pass_permitted = auto_pass_allowed(
                    profile,
                    probe_result,
                    question_set.name,
                    request.vendor.language,
                    question_set_hash=qset_hash,
                    questions_per_request=min(
                        largest_request_size(question_set, supplemental),
                        model.capabilities.max_questions_per_request,
                    ),
                    capabilities=model.capabilities,
                )
        elif not raw_item_results:
            # No model calls were made (e.g., no documents/news/questionnaire items);
            # missing required docs will already trigger R6, and auto_pass requires a profile.
            auto_pass_permitted = False

        thresholds = (
            profile.thresholds
            if (profile is not None and profile.thresholds)
            else DEFAULT_THRESHOLDS
        )

        # Evaluate item signals and collect immutable answer audit records
        evaluations: list[SignalEvaluation] = []
        for item_kind, evidence_id, meta, res in raw_item_results:
            if res.failed:
                evidence_errors += len(res.failed)

            for qid, ans in res.answers.items():
                base_qid = qid.removesuffix("__rev")
                q_ver = q_by_id[base_qid].version if base_qid in q_by_id else 1
                answer_audit_records.append(
                    AnswerAuditRecord(
                        evidence_id=evidence_id,
                        question_id=qid,
                        question_version=q_ver,
                        provider=res.provider,
                        model_version=res.model_version,
                        profile_id=profile.profile_id if profile else None,
                        probabilities=ans.probabilities,
                    )
                )
            for qid, reason in res.failed.items():
                base_qid = qid.removesuffix("__rev")
                q_ver = q_by_id[base_qid].version if base_qid in q_by_id else 1
                answer_audit_records.append(
                    AnswerAuditRecord(
                        evidence_id=evidence_id,
                        question_id=qid,
                        question_version=q_ver,
                        provider=res.provider,
                        model_version=res.model_version,
                        profile_id=profile.profile_id if profile else None,
                        probabilities={},
                        failed_reason=reason,
                    )
                )

            if item_kind == "document":
                doc = meta["doc"]
                evaluations.append(
                    evaluate_document_answers(
                        res.answers,
                        expected_doc_type=doc.kind_expected,
                        check_scope=doc.is_certificate,
                        thresholds=thresholds,
                    )
                )
            elif item_kind == "news":
                evaluations.append(evaluate_news_answers(res.answers, thresholds=thresholds))
            elif item_kind == "questionnaire":
                evaluations.append(
                    evaluate_questionnaire_answers(
                        res.answers,
                        has_conflict_check=bool(meta["has_conflict"]),
                        thresholds=thresholds,
                    )
                )

            # Extra news questions only matter when the article is about this vendor.
            if meta.get("extras") and not (
                item_kind == "news" and is_other_company(res.answers, thresholds=thresholds)
            ):
                evaluations.append(
                    evaluate_supplemental_answers(
                        res.answers, meta["extras"], thresholds=thresholds
                    )
                )

        # A pack question with nothing to ask it about is missing evidence, not a clear answer.
        # News is exempt, and document-scoped questions apply only when one of their target
        # document kinds is required for this vendor.
        asked = {
            s.question.id for _, _, meta, _ in raw_item_results for s in meta.get("extras", ())
        }
        required_doc_set = set(required_docs)
        evidence_errors += sum(
            1
            for s in supplemental
            if s.applies_to != "news"
            and (
                s.applies_to != "document"
                or not s.document_kinds
                or bool(s.document_kinds & required_doc_set)
            )
            and s.question.id not in asked
        )

        aggregated = combine_signals(evaluations)

        # --- Step 5: Cross-read (LLM) — can raise a conflict flag, never clear one ---
        cross_read_conflicts = 0
        if self.enable_cross_read:
            try:
                findings = await self.cross_reader.cross_read(
                    redact_vendor_for_model(request.vendor, individual_names=individual_names),
                    verified_facts,
                    redacted_docs,
                    redacted_questionnaire,
                )
                cross_read_conflicts = sum(1 for f in findings if f.is_conflict)
            except Exception:
                evidence_errors += 1

        final_signals = Signals(
            adverse_items=aggregated.signals.adverse_items,
            conflicts=aggregated.signals.conflicts + cross_read_conflicts,
            injection_flags=aggregated.signals.injection_flags,
            uncertain_items=aggregated.signals.uncertain_items,
        )

        # --- Step 6: Policy (code) ---
        facts = Facts(
            confirmed_list_match=sanctions.confirmed_vendor_match,
            listed_ownership_pct=sanctions.listed_ownership_pct,
            open_list_candidates=sanctions.open_list_candidates,
            ownership_complete=sanctions.ownership_complete,
            missing_documents=missing_docs + aggregated.missing_document_flags,
            expired_documents=expired_docs,
            registry_verified=registry_record.verified and registry_record.active,
            evidence_errors=evidence_errors,
            risk_tier=risk_tier.value,
            sanctions_list_fresh=sanctions.list_fresh,
            pack_review_reasons=pack.evaluate_pack_review_rules(request.vendor),
        )

        auto_pass = (effective_mode == ScreeningMode.AUTO) and auto_pass_permitted
        decision = evaluate_policy(facts, final_signals, auto_pass=auto_pass)

        persisted = self.repository.complete_screening(
            tenant_id=tenant_id,
            screening_id=screening_id,
            decision=decision,
            risk_tier=risk_tier.value,
            mode=effective_mode,
            expiry_days=pack.expiry_days,
            review_sla_hours=pack.review_sla_hours,
            evidence_records=evidence_records,
            answer_records=answer_audit_records,
            decision_input={
                "facts": asdict(facts),
                "signals": asdict(final_signals),
                "auto_pass": auto_pass,
            },
        )

        return PipelineResult(
            screening_id=screening_id,
            decision=decision,
            facts=facts,
            signals=final_signals,
            mode=effective_mode,
            auto_pass_enabled=auto_pass,
            profile_id=profile.profile_id if profile else None,
            order_inconsistencies=aggregated.order_inconsistencies,
            review_id=persisted["review_id"],
        )

    async def _safe_registry_lookup(
        self, vendor: VendorProfile
    ) -> tuple[RegistryRecord, bool]:
        try:
            return await self.registry_client.lookup(vendor), False
        except Exception:
            return RegistryRecord(verified=False), True

    async def _extract_and_verify_docs(
        self,
        docs: list[EvidenceDocument],
    ) -> tuple[list[ExtractedFact], int]:
        verified_all: list[ExtractedFact] = []
        errors = 0

        for doc in docs:
            try:
                raw_facts = await self.fact_extractor.extract(doc)
            except Exception:
                errors += 1
                continue
            check = verify_extracted_quotes(doc.text, raw_facts)
            errors += check.error_count
            verified_all.extend(vf.fact for vf in check.verified)

        return verified_all, errors

    def get_pack(self, pack_id: str) -> ScreeningPack:
        return self.pack_registry.get(pack_id)


def _build_request(
    questions: dict[str, Question],
    core_ids: tuple[str, ...],
    extras: list[SupplementalQuestion],
) -> list[Question]:
    """Core questions for one evidence item, plus pack questions, with choices reversed."""
    return expand_choice_questions_with_reversal(
        [*(questions[i] for i in core_ids), *(s.question for s in extras)]
    )


def _collect_individual_names(
    vendor: VendorProfile,
    registry: RegistryRecord,
) -> tuple[str, ...]:
    names: list[str] = list(vendor.directors)
    for owner in (*vendor.owners, *registry.owners):
        if owner.is_individual:
            names.append(owner.name)
    return tuple(names)
