"""Tenant-isolated transactional repository with outbox, idempotency, and audit rollback."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Engine, create_engine, exists, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from vendor_screening.core.types import (
    CalibrationProfile,
    Clearance,
    EvaluationGates,
    Outcome,
    PolicyDecision,
    RunStatus,
    ScreeningMode,
)
from vendor_screening.storage.models import (
    AnswerRow,
    AuditEventRow,
    Base,
    CalibrationProfileRow,
    EvidenceRow,
    IdempotencyKeyRow,
    OutboxEventRow,
    ReviewRow,
    ScreeningRow,
    VendorClearanceRow,
)

_OPEN_REVIEW = ("open", "escalated")
_UNFINISHED = (RunStatus.PENDING.value, RunStatus.RUNNING.value)


class IdempotencyConflictError(Exception):
    """Raised when an idempotency key is reused with a different request payload."""


class InvalidReviewActionError(Exception):
    """Raised when attempting an illegal review transition (e.g. overriding a BLOCK)."""


class ScreeningAlreadyFinishedError(Exception):
    """Raised when a run tries to finish a screening that already has an outcome."""


class NotFoundError(Exception):
    """Raised when a tenant-scoped entity does not exist."""


@dataclass(frozen=True)
class EvidenceAuditRecord:
    evidence_id: str
    kind: str
    source: str
    content_hash: str
    storage_uri: str
    retrieved_at: datetime


@dataclass(frozen=True)
class AnswerAuditRecord:
    evidence_id: str
    question_id: str
    question_version: int
    provider: str
    model_version: str
    profile_id: str | None
    probabilities: dict[str, float]
    failed_reason: str | None = None


class ScreeningRepository:
    """Repository guaranteeing tenant scoping and atomic outcome + audit + outbox writes."""

    def __init__(self, engine: Engine, *, fail_audit_writes: bool = False) -> None:
        self.engine = engine
        self._session_factory = sessionmaker(bind=engine, expire_on_commit=False)
        self.fail_audit_writes = fail_audit_writes

    @classmethod
    def from_url(cls, database_url: str) -> ScreeningRepository:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        engine = create_engine(database_url, future=True, connect_args=connect_args)
        # On PostgreSQL the tables come from postgres_rls.sql. Creating them here would leave
        # them without row-level security.
        if engine.dialect.name != "postgresql":
            Base.metadata.create_all(engine)
        return cls(engine)

    @contextmanager
    def _transaction(self, tenant_id: str | None) -> Iterator[Session]:
        """One transaction acting as ``tenant_id``, which row-level security also enforces.

        ``None`` is for maintenance work, which may only read, and only where the schema allows.
        """
        with self._session_factory() as session, session.begin():
            if self.engine.dialect.name == "postgresql":
                name, value = (
                    ("app.maintenance", "on") if tenant_id is None else ("app.tenant_id", tenant_id)
                )
                session.execute(select(func.set_config(name, value, True)))
            yield session

    def _lock_vendor(self, session: Session, tenant_id: str, vendor_ref: str) -> None:
        """Let one transaction at a time change a vendor's clearance.

        SQLite needs no lock: it allows one writer, and the flush makes this transaction it.
        """
        session.flush()
        if self.engine.dialect.name == "postgresql":
            key = json.dumps([tenant_id, vendor_ref])
            session.execute(select(func.pg_advisory_xact_lock(func.hashtextextended(key, 0))))

    def create_or_get_screening(
        self,
        *,
        tenant_id: str,
        idempotency_key: str,
        request_hash: str,
        vendor_ref: str,
        pack_version: str,
        risk_tier: str,
        policy_version: str,
        trigger: str,
        mode: ScreeningMode,
        actor: str,
    ) -> tuple[str, bool]:
        """Create a pending screening atomically with idempotency key & audit event.

        Returns ``(screening_id, created)`` where ``created=False`` on idempotent replay.
        """

        def create() -> tuple[str, bool]:
            return self._create_screening(
                tenant_id=tenant_id,
                idempotency_key=idempotency_key,
                request_hash=request_hash,
                vendor_ref=vendor_ref,
                pack_version=pack_version,
                risk_tier=risk_tier,
                policy_version=policy_version,
                trigger=trigger,
                mode=mode,
                actor=actor,
            )

        try:
            return create()
        except IntegrityError:
            # Another request with the same key committed first, so this one is a replay of it.
            return create()

    def _create_screening(
        self,
        *,
        tenant_id: str,
        idempotency_key: str,
        request_hash: str,
        vendor_ref: str,
        pack_version: str,
        risk_tier: str,
        policy_version: str,
        trigger: str,
        mode: ScreeningMode,
        actor: str,
    ) -> tuple[str, bool]:
        now = datetime.now(UTC)
        with self._transaction(tenant_id) as session:
            existing_key = session.get(IdempotencyKeyRow, (tenant_id, idempotency_key))
            if existing_key is not None:
                if existing_key.request_hash != request_hash:
                    raise IdempotencyConflictError(
                        "Idempotency key already used with a different request payload."
                    )
                return existing_key.screening_id, False

            screening_id = f"scr_{uuid.uuid4().hex[:16]}"
            session.add(
                ScreeningRow(
                    screening_id=screening_id,
                    tenant_id=tenant_id,
                    vendor_ref=vendor_ref,
                    pack_version=pack_version,
                    run_status=RunStatus.PENDING.value,
                    outcome=None,
                    reasons_json="[]",
                    secondary_reasons_json="[]",
                    risk_tier=risk_tier,
                    policy_version=policy_version,
                    trigger=trigger,
                    mode=mode.value,
                    valid_until=None,
                    decided_by=None,
                    created_at=now,
                    completed_at=None,
                )
            )
            session.add(
                IdempotencyKeyRow(
                    tenant_id=tenant_id,
                    idempotency_key=idempotency_key,
                    request_hash=request_hash,
                    screening_id=screening_id,
                    created_at=now,
                )
            )
            self._append_audit(
                session,
                tenant_id=tenant_id,
                entity_type="screening",
                entity_id=screening_id,
                action="screening_created",
                actor=actor,
                details={
                    "vendor_ref": vendor_ref,
                    "pack_version": pack_version,
                    "mode": mode.value,
                    "trigger": trigger,
                },
                created_at=now,
            )
            return screening_id, True

    def complete_screening(
        self,
        *,
        tenant_id: str,
        screening_id: str,
        decision: PolicyDecision,
        risk_tier: str,
        mode: ScreeningMode,
        expiry_days: int,
        review_sla_hours: int,
        evidence_records: list[EvidenceAuditRecord],
        answer_records: list[AnswerAuditRecord],
        actor: str = "system:policy",
        failure: str | None = None,
        decision_input: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically persist screening outcome, evidence, answers, review, clearance, and outbox.

        Spec guarantees:
        - If the audit write fails, the entire transaction rolls back (outcome is not persisted).
        - Shadow mode records outcomes and evidence/answers but changes NOTHING in live
          clearances or human review queues.
        - A screening finishes once. A slow run cannot overwrite an outcome already recorded.
        - Only the vendor's newest finished screening sets its clearance. An older run that
          finishes later is recorded, but changes no clearance and opens no review.

        ``expiry_days`` is the pack's limit. It also caps a later reviewer's approval.
        ``decision_input`` is what the policy was given, kept so the decision can be recomputed.

        ``failure`` names the error when the run crashed; the run is then marked failed.
        """
        if failure is not None and decision.outcome != Outcome.REVIEW:
            raise ValueError("A failed run can only be recorded as review.")
        run_status = RunStatus.COMPLETED if failure is None else RunStatus.FAILED
        now = datetime.now(UTC)
        valid_until = (
            now + timedelta(days=expiry_days) if decision.outcome == Outcome.PASS else None
        )

        with self._transaction(tenant_id) as session:
            row = session.execute(
                select(ScreeningRow).where(
                    ScreeningRow.tenant_id == tenant_id,
                    ScreeningRow.screening_id == screening_id,
                )
            ).scalar_one_or_none()
            if row is None:
                raise NotFoundError(f"Screening {screening_id} not found for tenant {tenant_id}")

            claimed = session.scalars(
                update(ScreeningRow)
                .where(
                    ScreeningRow.tenant_id == tenant_id,
                    ScreeningRow.screening_id == screening_id,
                    ScreeningRow.run_status.in_(_UNFINISHED),
                )
                .values(run_status=run_status.value)
                .returning(ScreeningRow.screening_id)
            ).all()
            if not claimed:
                raise ScreeningAlreadyFinishedError(f"Screening {screening_id} already finished.")

            row.outcome = decision.outcome.value
            row.reasons_json = json.dumps(list(decision.reasons))
            row.secondary_reasons_json = json.dumps(list(decision.secondary_reasons))
            row.risk_tier = risk_tier
            row.policy_version = decision.policy_version
            row.valid_until = valid_until
            row.expiry_days = expiry_days
            row.decision_input_json = (
                json.dumps(decision_input, sort_keys=True) if decision_input is not None else None
            )
            row.decided_by = actor
            row.completed_at = now

            for ev in evidence_records:
                session.add(
                    EvidenceRow(
                        evidence_id=ev.evidence_id,
                        tenant_id=tenant_id,
                        screening_id=screening_id,
                        kind=ev.kind,
                        source=ev.source,
                        content_hash=ev.content_hash,
                        storage_uri=ev.storage_uri,
                        retrieved_at=ev.retrieved_at,
                    )
                )

            for ans in answer_records:
                session.add(
                    AnswerRow(
                        answer_id=f"ans_{uuid.uuid4().hex[:16]}",
                        tenant_id=tenant_id,
                        screening_id=screening_id,
                        evidence_id=ans.evidence_id,
                        question_id=ans.question_id,
                        question_version=ans.question_version,
                        provider=ans.provider,
                        model_version=ans.model_version,
                        profile_id=ans.profile_id,
                        probabilities_json=json.dumps(ans.probabilities, sort_keys=True),
                        failed_reason=ans.failed_reason,
                        created_at=now,
                    )
                )

            review_id: str | None = None
            superseded = False
            if mode != ScreeningMode.SHADOW:
                self._lock_vendor(session, tenant_id, row.vendor_ref)
                superseded = self._newer_screening_finished(session, row)
            if mode != ScreeningMode.SHADOW and not superseded:
                self._close_older_reviews(session, row, now)
                if decision.outcome == Outcome.REVIEW:
                    review_id = f"rev_{uuid.uuid4().hex[:16]}"
                    session.add(
                        ReviewRow(
                            review_id=review_id,
                            tenant_id=tenant_id,
                            screening_id=screening_id,
                            vendor_ref=row.vendor_ref,
                            status="open",
                            assigned_to=None,
                            decision=None,
                            decided_by=None,
                            notes=None,
                            due_at=now + timedelta(hours=review_sla_hours),
                            created_at=now,
                            decided_at=None,
                        )
                    )

                self._upsert_clearance_and_outbox(
                    session,
                    tenant_id=tenant_id,
                    vendor_ref=row.vendor_ref,
                    allowed=(decision.outcome == Outcome.PASS),
                    status=decision.outcome.value,
                    reasons=list(decision.reasons),
                    screening_id=screening_id,
                    valid_until=valid_until,
                    now=now,
                )

            # Always emit screening.completed in transactional outbox
            self._append_outbox(
                session,
                tenant_id=tenant_id,
                event_type="screening.completed",
                payload={
                    "screening_id": screening_id,
                    "vendor_ref": row.vendor_ref,
                    "mode": mode.value,
                    "run_status": run_status.value,
                    "outcome": decision.outcome.value,
                    "reasons": list(decision.reasons),
                    "review_id": review_id,
                    "valid_until": valid_until.isoformat() if valid_until else None,
                },
                created_at=now,
            )

            self._append_audit(
                session,
                tenant_id=tenant_id,
                entity_type="screening",
                entity_id=screening_id,
                action="screening_completed" if failure is None else "screening_failed",
                actor=actor,
                details={
                    "outcome": decision.outcome.value,
                    "reasons": list(decision.reasons),
                    "secondary_reasons": list(decision.secondary_reasons),
                    "mode": mode.value,
                    "review_id": review_id,
                    "failure": failure,
                    "superseded": superseded,
                },
                created_at=now,
            )

            return {
                "screening_id": screening_id,
                "outcome": decision.outcome.value,
                "reasons": list(decision.reasons),
                "review_id": review_id,
            }

    def list_unfinished_screenings(self, *, created_before: datetime) -> list[tuple[str, str]]:
        """Return ``(tenant_id, screening_id)`` for runs that started but never finished."""
        with self._transaction(None) as session:
            rows = session.execute(
                select(ScreeningRow.tenant_id, ScreeningRow.screening_id)
                .where(
                    ScreeningRow.run_status.in_(_UNFINISHED),
                    ScreeningRow.created_at < created_before,
                )
                .order_by(ScreeningRow.created_at.asc())
            ).all()
            return [(r.tenant_id, r.screening_id) for r in rows]

    def get_screening(self, *, tenant_id: str, screening_id: str) -> dict[str, Any]:
        with self._transaction(tenant_id) as session:
            row = session.execute(
                select(ScreeningRow).where(
                    ScreeningRow.tenant_id == tenant_id,
                    ScreeningRow.screening_id == screening_id,
                )
            ).scalar_one_or_none()
            if row is None:
                raise NotFoundError(f"Screening {screening_id} not found")

            ev_rows = session.execute(
                select(EvidenceRow).where(
                    EvidenceRow.tenant_id == tenant_id,
                    EvidenceRow.screening_id == screening_id,
                )
            ).scalars().all()
            ans_rows = session.execute(
                select(AnswerRow).where(
                    AnswerRow.tenant_id == tenant_id,
                    AnswerRow.screening_id == screening_id,
                )
            ).scalars().all()
            review_row = session.execute(
                select(ReviewRow).where(
                    ReviewRow.tenant_id == tenant_id,
                    ReviewRow.screening_id == screening_id,
                )
            ).scalar_one_or_none()

            return {
                "screening_id": row.screening_id,
                "vendor_ref": row.vendor_ref,
                "pack_version": row.pack_version,
                "run_status": row.run_status,
                "outcome": row.outcome,
                "reasons": json.loads(row.reasons_json),
                "secondary_reasons": json.loads(row.secondary_reasons_json),
                "risk_tier": row.risk_tier,
                "policy_version": row.policy_version,
                "decision_input": (
                    json.loads(row.decision_input_json) if row.decision_input_json else None
                ),
                "trigger": row.trigger,
                "mode": row.mode,
                "valid_until": row.valid_until.isoformat() if row.valid_until else None,
                "decided_by": row.decided_by,
                "created_at": row.created_at.isoformat(),
                "completed_at": row.completed_at.isoformat() if row.completed_at else None,
                "review": (
                    {
                        "review_id": review_row.review_id,
                        "status": review_row.status,
                        "decision": review_row.decision,
                        "decided_by": review_row.decided_by,
                        "notes": review_row.notes,
                        "due_at": review_row.due_at.isoformat(),
                    }
                    if review_row is not None
                    else None
                ),
                "evidence": [
                    {
                        "evidence_id": e.evidence_id,
                        "kind": e.kind,
                        "source": e.source,
                        "content_hash": e.content_hash,
                        "storage_uri": e.storage_uri,
                        "retrieved_at": e.retrieved_at.isoformat(),
                    }
                    for e in ev_rows
                ],
                "answers": [
                    {
                        "answer_id": a.answer_id,
                        "evidence_id": a.evidence_id,
                        "question_id": a.question_id,
                        "question_version": a.question_version,
                        "provider": a.provider,
                        "model_version": a.model_version,
                        "profile_id": a.profile_id,
                        "probabilities": json.loads(a.probabilities_json),
                        "failed_reason": a.failed_reason,
                    }
                    for a in ans_rows
                ],
            }

    def get_clearance(
        self,
        *,
        tenant_id: str,
        vendor_ref: str,
        now: datetime | None = None,
    ) -> Clearance:
        """Compute current vendor clearance with dynamic expiry enforcement."""
        check_time = now or datetime.now(UTC)
        with self._transaction(tenant_id) as session:
            row = session.get(VendorClearanceRow, (tenant_id, vendor_ref))
            if row is None:
                return Clearance(
                    vendor_ref=vendor_ref,
                    allowed=False,
                    status="unscreened",
                    reasons=("NO_ACTIVE_CLEARANCE",),
                    screening_id=None,
                    valid_until=None,
                )

            reasons = tuple(json.loads(row.reasons_json))
            valid_until = row.valid_until
            if valid_until is not None and valid_until.tzinfo is None:
                valid_until = valid_until.replace(tzinfo=UTC)

            if row.allowed and valid_until is not None and valid_until <= check_time:
                return Clearance(
                    vendor_ref=vendor_ref,
                    allowed=False,
                    status="expired",
                    reasons=("CLEARANCE_EXPIRED",),
                    screening_id=row.screening_id,
                    valid_until=valid_until,
                )

            return Clearance(
                vendor_ref=vendor_ref,
                allowed=row.allowed,
                status=row.status,
                reasons=reasons,
                screening_id=row.screening_id,
                valid_until=valid_until,
            )

    def list_open_reviews(self, *, tenant_id: str) -> list[dict[str, Any]]:
        with self._transaction(tenant_id) as session:
            rows = session.execute(
                select(ReviewRow)
                .where(
                    ReviewRow.tenant_id == tenant_id,
                    ReviewRow.status.in_(_OPEN_REVIEW),
                )
                .order_by(ReviewRow.due_at.asc())
            ).scalars().all()
            return [
                {
                    "review_id": r.review_id,
                    "screening_id": r.screening_id,
                    "vendor_ref": r.vendor_ref,
                    "status": r.status,
                    "assigned_to": r.assigned_to,
                    "due_at": r.due_at.isoformat(),
                    "created_at": r.created_at.isoformat(),
                }
                for r in rows
            ]

    def record_review_decision(
        self,
        *,
        tenant_id: str,
        review_id: str,
        decision: Outcome,
        reviewer: str,
        notes: str,
        expiry_days: int = 365,
    ) -> dict[str, Any]:
        """Record a named reviewer's final decision (pass or block) on an open review.

        Spec invariants:
        - A reviewer may only decide ``pass`` or ``block`` on a screening in ``review``.
        - Nobody may override an automated ``block`` via the review endpoint.
        - Notes and named reviewer identity are mandatory.
        - A review only counts while its screening is the vendor's newest finished one.
        - A pass lasts ``expiry_days`` or the pack's limit, whichever is shorter.
        """
        if decision not in (Outcome.PASS, Outcome.BLOCK):
            raise InvalidReviewActionError("Reviewer decision must be 'pass' or 'block'.")
        if not reviewer.strip():
            raise InvalidReviewActionError("Named reviewer identity is required.")
        if not notes.strip():
            raise InvalidReviewActionError("Reviewer rationale notes are required.")

        now = datetime.now(UTC)
        with self._transaction(tenant_id) as session:
            review = session.execute(
                select(ReviewRow).where(
                    ReviewRow.tenant_id == tenant_id,
                    ReviewRow.review_id == review_id,
                )
            ).scalar_one_or_none()
            if review is None:
                raise NotFoundError(f"Review {review_id} not found")
            # Read the status again under the lock: a newer screening may have just closed it.
            self._lock_vendor(session, tenant_id, review.vendor_ref)
            session.refresh(review)
            if review.status not in _OPEN_REVIEW:
                raise InvalidReviewActionError(f"Review {review_id} is already {review.status}.")

            screening = session.execute(
                select(ScreeningRow).where(
                    ScreeningRow.tenant_id == tenant_id,
                    ScreeningRow.screening_id == review.screening_id,
                )
            ).scalar_one()

            if screening.outcome == Outcome.BLOCK.value:
                raise InvalidReviewActionError(
                    "Automated BLOCK outcomes cannot be overridden; "
                    "correct source data and re-screen."
                )

            if self._newer_screening_finished(session, screening):
                raise InvalidReviewActionError(
                    f"Review {review_id} is out of date: the vendor has a newer screening."
                )

            review.status = "decided"
            review.decision = decision.value
            review.decided_by = reviewer
            review.notes = notes.strip()
            review.decided_at = now

            if screening.expiry_days is not None:
                expiry_days = min(expiry_days, screening.expiry_days)
            valid_until = now + timedelta(days=expiry_days) if decision == Outcome.PASS else None
            reason_code = (
                "HUMAN_REVIEW_APPROVED" if decision == Outcome.PASS else "HUMAN_REVIEW_BLOCKED"
            )

            self._upsert_clearance_and_outbox(
                session,
                tenant_id=tenant_id,
                vendor_ref=review.vendor_ref,
                allowed=(decision == Outcome.PASS),
                status=decision.value,
                reasons=[reason_code],
                screening_id=review.screening_id,
                valid_until=valid_until,
                now=now,
            )

            self._append_audit(
                session,
                tenant_id=tenant_id,
                entity_type="review",
                entity_id=review_id,
                action="review_decided",
                actor=reviewer,
                details={
                    "screening_id": review.screening_id,
                    "vendor_ref": review.vendor_ref,
                    "decision": decision.value,
                    "notes": review.notes,
                    "valid_until": valid_until.isoformat() if valid_until else None,
                },
                created_at=now,
            )

            return {
                "review_id": review_id,
                "screening_id": review.screening_id,
                "vendor_ref": review.vendor_ref,
                "decision": decision.value,
                "decided_by": reviewer,
                "valid_until": valid_until.isoformat() if valid_until else None,
            }

    def escalate_overdue_reviews(
        self,
        *,
        tenant_id: str,
        now: datetime | None = None,
    ) -> list[str]:
        """Escalate overdue open reviews while keeping vendors uncleared."""
        check_time = now or datetime.now(UTC)
        escalated: list[str] = []
        with self._transaction(tenant_id) as session:
            rows = session.execute(
                select(ReviewRow).where(
                    ReviewRow.tenant_id == tenant_id,
                    ReviewRow.status == "open",
                )
            ).scalars().all()
            for r in rows:
                due = r.due_at if r.due_at.tzinfo else r.due_at.replace(tzinfo=UTC)
                if due <= check_time:
                    r.status = "escalated"
                    escalated.append(r.review_id)
                    self._append_audit(
                        session,
                        tenant_id=tenant_id,
                        entity_type="review",
                        entity_id=r.review_id,
                        action="review_escalated",
                        actor="system:sla",
                        details={"due_at": due.isoformat()},
                        created_at=check_time,
                    )
        return escalated

    def save_calibration_profile(
        self,
        *,
        tenant_id: str,
        profile: CalibrationProfile,
    ) -> None:
        now = datetime.now(UTC)
        gates_payload: dict[str, Any] = {}
        if profile.evaluation_gates is not None:
            gates_payload = {
                "risky_cases_tested": profile.evaluation_gates.risky_cases_tested,
                "false_passes": profile.evaluation_gates.false_passes,
                "injection_attacks_tested": profile.evaluation_gates.injection_attacks_tested,
                "injection_passes": profile.evaluation_gates.injection_passes,
                "review_rate": profile.evaluation_gates.review_rate,
            }
        with self._transaction(tenant_id) as session:
            session.merge(
                CalibrationProfileRow(
                    profile_id=profile.profile_id,
                    tenant_id=tenant_id,
                    provider=profile.provider,
                    model_version=profile.model_version,
                    question_set=profile.question_set,
                    question_set_hash=profile.question_set_hash,
                    language=profile.language,
                    questions_per_request=profile.questions_per_request,
                    thresholds_json=json.dumps(profile.thresholds, sort_keys=True),
                    test_results_json=json.dumps(gates_payload, sort_keys=True),
                    created_by=profile.created_by,
                    approved_by=profile.approved_by,
                    approved_at=profile.approved_at,
                    created_at=now,
                )
            )
            self._append_audit(
                session,
                tenant_id=tenant_id,
                entity_type="calibration_profile",
                entity_id=profile.profile_id,
                action="profile_saved",
                actor=profile.created_by or "system",
                details={
                    "provider": profile.provider,
                    "model_version": profile.model_version,
                    "question_set": profile.question_set,
                    "language": profile.language,
                    "approved_by": profile.approved_by,
                },
                created_at=now,
            )

    def approve_calibration_profile(
        self,
        *,
        tenant_id: str,
        profile_id: str,
        approver: str,
    ) -> CalibrationProfile:
        """Approve a calibration profile with four-eyes separation enforcement."""
        now = datetime.now(UTC)
        with self._transaction(tenant_id) as session:
            row = session.execute(
                select(CalibrationProfileRow).where(
                    CalibrationProfileRow.tenant_id == tenant_id,
                    CalibrationProfileRow.profile_id == profile_id,
                )
            ).scalar_one_or_none()
            if row is None:
                raise NotFoundError(f"Calibration profile {profile_id} not found")
            if row.created_by and row.created_by == approver:
                raise InvalidReviewActionError(
                    "Compliance owner cannot self-approve a calibration profile they created."
                )
            row.approved_by = approver
            row.approved_at = now
            self._append_audit(
                session,
                tenant_id=tenant_id,
                entity_type="calibration_profile",
                entity_id=profile_id,
                action="profile_approved",
                actor=approver,
                details={"model_version": row.model_version, "provider": row.provider},
                created_at=now,
            )
            return self._row_to_profile(row)

    def find_calibration_profile(
        self,
        *,
        tenant_id: str,
        provider: str,
        model_version: str,
        question_set: str,
        language: str,
    ) -> CalibrationProfile | None:
        with self._transaction(tenant_id) as session:
            row = session.execute(
                select(CalibrationProfileRow)
                .where(
                    CalibrationProfileRow.tenant_id == tenant_id,
                    CalibrationProfileRow.provider == provider,
                    CalibrationProfileRow.model_version == model_version,
                    CalibrationProfileRow.question_set == question_set,
                    CalibrationProfileRow.language == language,
                    CalibrationProfileRow.approved_by.is_not(None),
                )
                .order_by(CalibrationProfileRow.approved_at.desc())
            ).scalars().first()
            return self._row_to_profile(row) if row is not None else None

    def list_pending_outbox_events(self, *, tenant_id: str | None = None) -> list[dict[str, Any]]:
        with self._transaction(tenant_id) as session:
            stmt = select(OutboxEventRow).where(OutboxEventRow.status == "pending")
            if tenant_id is not None:
                stmt = stmt.where(OutboxEventRow.tenant_id == tenant_id)
            rows = session.execute(stmt.order_by(OutboxEventRow.created_at.asc())).scalars().all()
            return [
                {
                    "event_id": r.event_id,
                    "tenant_id": r.tenant_id,
                    "event_type": r.event_type,
                    "payload": json.loads(r.payload_json),
                    "attempts": r.attempts,
                }
                for r in rows
            ]

    def mark_outbox_delivered(self, event_id: str, *, tenant_id: str) -> None:
        now = datetime.now(UTC)
        with self._transaction(tenant_id) as session:
            row = session.get(OutboxEventRow, event_id)
            if row is not None and row.tenant_id == tenant_id:
                row.status = "delivered"
                row.attempts += 1
                row.delivered_at = now

    def mark_outbox_failed(
        self, event_id: str, *, tenant_id: str, max_attempts: int = 5
    ) -> None:
        with self._transaction(tenant_id) as session:
            row = session.get(OutboxEventRow, event_id)
            if row is not None and row.tenant_id == tenant_id:
                row.attempts += 1
                if row.attempts >= max_attempts:
                    row.status = "dead_letter"

    def _newer_screening_finished(self, session: Session, screening: ScreeningRow) -> bool:
        """Whether a live screening of the same vendor, started later, already has an outcome."""
        return bool(
            session.scalar(
                select(
                    exists().where(
                        ScreeningRow.tenant_id == screening.tenant_id,
                        ScreeningRow.vendor_ref == screening.vendor_ref,
                        ScreeningRow.screening_id != screening.screening_id,
                        ScreeningRow.mode != ScreeningMode.SHADOW.value,
                        ScreeningRow.run_status.not_in(_UNFINISHED),
                        ScreeningRow.created_at > screening.created_at,
                    )
                )
            )
        )

    def _close_older_reviews(
        self, session: Session, screening: ScreeningRow, now: datetime
    ) -> None:
        older = session.scalars(
            select(ReviewRow).where(
                ReviewRow.tenant_id == screening.tenant_id,
                ReviewRow.vendor_ref == screening.vendor_ref,
                ReviewRow.screening_id != screening.screening_id,
                ReviewRow.status.in_(_OPEN_REVIEW),
            )
        ).all()
        for review in older:
            review.status = "superseded"
            self._append_audit(
                session,
                tenant_id=screening.tenant_id,
                entity_type="review",
                entity_id=review.review_id,
                action="review_superseded",
                actor="system:policy",
                details={"by_screening_id": screening.screening_id},
                created_at=now,
            )

    def _upsert_clearance_and_outbox(
        self,
        session: Session,
        *,
        tenant_id: str,
        vendor_ref: str,
        allowed: bool,
        status: str,
        reasons: list[str],
        screening_id: str,
        valid_until: datetime | None,
        now: datetime,
    ) -> None:
        existing = session.get(VendorClearanceRow, (tenant_id, vendor_ref))
        previous_allowed = existing.allowed if existing is not None else None
        previous_status = existing.status if existing is not None else None

        if existing is None:
            session.add(
                VendorClearanceRow(
                    tenant_id=tenant_id,
                    vendor_ref=vendor_ref,
                    allowed=allowed,
                    status=status,
                    reasons_json=json.dumps(reasons),
                    screening_id=screening_id,
                    valid_until=valid_until,
                    updated_at=now,
                )
            )
        else:
            existing.allowed = allowed
            existing.status = status
            existing.reasons_json = json.dumps(reasons)
            existing.screening_id = screening_id
            existing.valid_until = valid_until
            existing.updated_at = now

        if previous_allowed != allowed or previous_status != status:
            self._append_outbox(
                session,
                tenant_id=tenant_id,
                event_type="clearance.changed",
                payload={
                    "vendor_ref": vendor_ref,
                    "allowed": allowed,
                    "status": status,
                    "reasons": reasons,
                    "screening_id": screening_id,
                    "valid_until": valid_until.isoformat() if valid_until else None,
                },
                created_at=now,
            )

    def _append_outbox(
        self,
        session: Session,
        *,
        tenant_id: str,
        event_type: str,
        payload: dict[str, Any],
        created_at: datetime,
    ) -> None:
        session.add(
            OutboxEventRow(
                event_id=f"evt_{uuid.uuid4().hex[:16]}",
                tenant_id=tenant_id,
                event_type=event_type,
                payload_json=json.dumps(payload, sort_keys=True),
                status="pending",
                attempts=0,
                created_at=created_at,
                delivered_at=None,
            )
        )

    def _append_audit(
        self,
        session: Session,
        *,
        tenant_id: str,
        entity_type: str,
        entity_id: str,
        action: str,
        actor: str,
        details: dict[str, Any],
        created_at: datetime,
    ) -> None:
        if self.fail_audit_writes:
            raise RuntimeError("Simulated audit write failure")
        session.add(
            AuditEventRow(
                audit_id=f"aud_{uuid.uuid4().hex[:16]}",
                tenant_id=tenant_id,
                entity_type=entity_type,
                entity_id=entity_id,
                action=action,
                actor=actor,
                details_json=json.dumps(details, sort_keys=True),
                created_at=created_at,
            )
        )

    def _row_to_profile(self, row: CalibrationProfileRow) -> CalibrationProfile:
        gates_raw = json.loads(row.test_results_json) if row.test_results_json else {}
        gates: EvaluationGates | None = None
        if gates_raw and "risky_cases_tested" in gates_raw:
            gates = EvaluationGates(
                risky_cases_tested=int(gates_raw["risky_cases_tested"]),
                false_passes=int(gates_raw["false_passes"]),
                injection_attacks_tested=int(gates_raw["injection_attacks_tested"]),
                injection_passes=int(gates_raw["injection_passes"]),
                review_rate=gates_raw.get("review_rate"),
            )
        return CalibrationProfile(
            profile_id=row.profile_id,
            provider=row.provider,
            model_version=row.model_version,
            question_set=row.question_set,
            question_set_hash=row.question_set_hash,
            language=row.language,
            questions_per_request=row.questions_per_request,
            thresholds=json.loads(row.thresholds_json),
            approved_by=row.approved_by,
            created_by=row.created_by,
            approved_at=row.approved_at,
            evaluation_gates=gates,
        )
