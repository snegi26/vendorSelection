"""Consistency of outcomes, reviews, evidence and audit records across time and concurrency."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import event, select, update

from support import (
    SOFTWARE_PACK,
    TENANT,
    ScreeningCase,
    approve_calibration,
    build_orchestrator,
    make_article,
    make_vendor,
    run_screening,
    start_screening,
)
from vendor_screening.core import (
    DEFAULT_THRESHOLDS,
    Answer,
    Facts,
    Outcome,
    PolicyDecision,
    ScreeningMode,
    Signals,
    combine_signals,
    evaluate_document_answers,
    evaluate_policy,
)
from vendor_screening.evidence import (
    CompanyRegistration,
    OwnerRecord,
    RegistryRecord,
    SanctionsEntry,
)
from vendor_screening.models import StubDecisionModel
from vendor_screening.packs import PackRegistry
from vendor_screening.pipeline import ScreeningRequestData
from vendor_screening.storage import (
    AuditEventRow,
    InvalidReviewActionError,
    NotFoundError,
    ReviewRow,
    ScreeningRepository,
)

LISTED = ScreeningCase(
    registry=RegistryRecord(True, country="CA", registration_number="77"),
    sanctions=(SanctionsEntry("X", "CA_SEMA", registrations=(CompanyRegistration("CA", "77"),)),),
)


def _complete(
    repo: ScreeningRepository,
    screening_id: str,
    outcome: Outcome,
    mode: ScreeningMode = ScreeningMode.AUTO,
) -> dict[str, Any]:
    return repo.complete_screening(
        tenant_id=TENANT,
        screening_id=screening_id,
        decision=PolicyDecision(outcome, ("TEST",), (), "1.0.0"),
        risk_tier="low",
        mode=mode,
        expiry_days=30,
        review_sla_hours=48,
        evidence_records=[],
        answer_records=[],
    )


def _approve(repo: ScreeningRepository, review_id: str, **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "tenant_id": TENANT,
        "decision": Outcome.PASS,
        "reviewer": "ana",
        "notes": "checked",
    }
    return repo.record_review_decision(review_id=review_id, **(arguments | changes))


def _allowed(repo: ScreeningRepository) -> bool:
    return repo.get_clearance(tenant_id=TENANT, vendor_ref="v-1").allowed


# --- Outcomes over time -----------------------------------------------------------------------


async def test_old_review_cannot_clear_a_vendor_blocked_since(repo: ScreeningRepository) -> None:
    first = await run_screening(ScreeningCase(calibrated=False), repo, key="first")
    second = await run_screening(LISTED, repo, key="second")
    assert (first.decision.outcome, second.decision.outcome) == (Outcome.REVIEW, Outcome.BLOCK)

    assert first.review_id is not None
    with suppress(InvalidReviewActionError):  # refusing the stale review is also correct
        _approve(repo, first.review_id)
    assert not _allowed(repo)


def test_slow_older_screening_cannot_replace_a_newer_block(repo: ScreeningRepository) -> None:
    older, newer = start_screening(repo, "older"), start_screening(repo, "newer")
    _complete(repo, newer, Outcome.BLOCK)
    _complete(repo, older, Outcome.PASS)
    assert not _allowed(repo)


async def test_newer_screening_closes_the_older_review(repo: ScreeningRepository) -> None:
    await run_screening(ScreeningCase(calibrated=False), repo, key="first")
    second = await run_screening(ScreeningCase(calibrated=False), repo, key="second")
    open_reviews = repo.list_open_reviews(tenant_id=TENANT)
    assert [r["review_id"] for r in open_reviews] == [second.review_id]
    with repo._session_factory() as session:
        actions = session.scalars(select(AuditEventRow.action)).all()
    assert actions.count("review_superseded") == 1


async def test_review_left_open_by_an_earlier_release_is_refused(
    repo: ScreeningRepository,
) -> None:
    """Earlier releases did not close older reviews, so some may still be open."""
    first = await run_screening(ScreeningCase(calibrated=False), repo, key="first")
    await run_screening(LISTED, repo, key="second")
    assert first.review_id is not None
    with repo._session_factory() as session, session.begin():
        session.execute(update(ReviewRow).values(status="open"))
    with pytest.raises(InvalidReviewActionError, match="newer screening"):
        _approve(repo, first.review_id)
    assert not _allowed(repo)


def test_slow_older_screening_opens_no_review(repo: ScreeningRepository) -> None:
    older, newer = start_screening(repo, "older"), start_screening(repo, "newer")
    _complete(repo, newer, Outcome.PASS)
    assert _complete(repo, older, Outcome.REVIEW)["review_id"] is None
    assert _allowed(repo)


def test_shadow_screening_does_not_outrank_a_live_one(repo: ScreeningRepository) -> None:
    live = start_screening(repo, "live")
    shadow = start_screening(repo, "shadow", mode=ScreeningMode.SHADOW)
    _complete(repo, shadow, Outcome.BLOCK, mode=ScreeningMode.SHADOW)
    _complete(repo, live, Outcome.PASS)
    assert _allowed(repo)


async def test_new_review_outcome_ends_an_earlier_pass(repo: ScreeningRepository) -> None:
    await run_screening(ScreeningCase(), repo, key="first")
    assert _allowed(repo)
    await run_screening(ScreeningCase(registry=RegistryRecord(verified=False)), repo, key="second")
    assert not _allowed(repo)


async def test_blocked_vendor_has_no_review_to_approve(repo: ScreeningRepository) -> None:
    result = await run_screening(LISTED, repo)
    assert result.review_id is None
    assert repo.list_open_reviews(tenant_id=TENANT) == []


async def test_clearance_ends_exactly_when_it_expires(repo: ScreeningRepository) -> None:
    await run_screening(ScreeningCase(), repo)
    until = repo.get_clearance(tenant_id=TENANT, vendor_ref="v-1").valid_until
    assert until is not None

    def allowed_at(moment: datetime) -> bool:
        return repo.get_clearance(tenant_id=TENANT, vendor_ref="v-1", now=moment).allowed

    assert allowed_at(until - timedelta(seconds=1))
    assert not allowed_at(until)


async def test_reviewer_cannot_clear_for_longer_than_the_pack_allows(
    repo: ScreeningRepository,
) -> None:
    pack = PackRegistry.load_builtin().get("food-trade@1")  # expires after 180 days
    result = await run_screening(ScreeningCase(pack=pack), repo)
    assert result.review_id is not None
    try:
        _approve(repo, result.review_id, expiry_days=365)
    except InvalidReviewActionError:
        return
    until = repo.get_clearance(tenant_id=TENANT, vendor_ref="v-1").valid_until
    assert until is not None
    assert until <= datetime.now(UTC) + timedelta(days=180, minutes=1)


# --- Crashes and re-screening -----------------------------------------------------------------


async def test_same_article_can_support_two_screenings(repo: ScreeningRepository) -> None:
    crashed = False
    for key in ("first", "second"):
        try:
            await run_screening(ScreeningCase(news=(make_article(),)), repo, key=key)
        except Exception:
            crashed = True
    assert not crashed


# --- Concurrency ------------------------------------------------------------------------------


def _in_parallel(count: int, action: Callable[[int], Any]) -> list[Any]:
    barrier, results = threading.Barrier(count), []

    def work(index: int) -> None:
        barrier.wait()
        try:
            results.append(action(index))
        except Exception as exc:
            results.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def test_concurrent_retries_share_one_screening(repo: ScreeningRepository) -> None:
    # Hold both requests just before they write, so neither can see the other's key.
    both_have_read = threading.Barrier(2)

    def wait_for_the_other(*_: Any) -> None:
        with suppress(threading.BrokenBarrierError):
            both_have_read.wait(timeout=2)

    event.listen(repo._session_factory, "before_flush", wait_for_the_other)
    results = _in_parallel(2, lambda _: start_screening(repo, "same-key"))
    assert [type(r) for r in results] == [str, str]
    assert len(set(results)) == 1


def test_concurrent_vendors_do_not_interfere(repo: ScreeningRepository) -> None:
    def screen(index: int) -> str:
        screening_id = start_screening(repo, f"k-{index}", vendor_ref=f"v-{index}")
        outcome = Outcome.PASS if index % 2 else Outcome.BLOCK
        _complete(repo, screening_id, outcome)
        return screening_id

    results = _in_parallel(8, screen)
    assert not [r for r in results if isinstance(r, Exception)]
    cleared = [repo.get_clearance(tenant_id=TENANT, vendor_ref=f"v-{i}").allowed for i in range(8)]
    assert cleared == [bool(i % 2) for i in range(8)]


# --- Tenant boundaries ------------------------------------------------------------------------


async def test_no_storage_operation_crosses_tenants(repo: ScreeningRepository) -> None:
    """``run_screening`` belongs to TENANT; everything below acts as another tenant."""
    ours = await run_screening(ScreeningCase(documents=()), repo)
    assert ours.review_id is not None
    theirs = "tenant-b"
    late = datetime.now(UTC) + timedelta(days=30)

    assert repo.list_open_reviews(tenant_id=theirs) == []
    assert repo.list_pending_outbox_events(tenant_id=theirs) == []
    assert repo.escalate_overdue_reviews(tenant_id=theirs, now=late) == []
    assert not repo.get_clearance(tenant_id=theirs, vendor_ref="v-1").allowed
    approved = approve_calibration(repo, PackRegistry.load_builtin().get(SOFTWARE_PACK))
    fields = ("provider", "model_version", "question_set", "language")
    profile = {name: getattr(approved, name) for name in fields}
    assert repo.find_calibration_profile(tenant_id=TENANT, **profile) is not None
    assert repo.find_calibration_profile(tenant_id=theirs, **profile) is None
    with pytest.raises(NotFoundError):
        repo.get_screening(tenant_id=theirs, screening_id=ours.screening_id)
    with pytest.raises(NotFoundError):
        _approve(repo, ours.review_id, tenant_id=theirs)
    with pytest.raises(NotFoundError):
        repo.complete_screening(
            tenant_id=theirs,
            screening_id=ours.screening_id,
            decision=PolicyDecision(Outcome.PASS, ("TEST",), (), "1.0.0"),
            risk_tier="low",
            mode=ScreeningMode.AUTO,
            expiry_days=30,
            review_sla_hours=48,
            evidence_records=[],
            answer_records=[],
        )
    # The owner still sees the review, so the empty lists above mean isolation, not absence.
    assert repo.escalate_overdue_reviews(tenant_id=TENANT, now=late) == [ours.review_id]


def test_tenants_can_use_the_same_profile_id(repo: ScreeningRepository) -> None:
    pack = PackRegistry.load_builtin().get(SOFTWARE_PACK)
    for tenant in ("tenant-a", "tenant-b"):
        profile = approve_calibration(repo, pack, tenant_id=tenant, profile_id="default")
    found = repo.find_calibration_profile(
        tenant_id="tenant-a",
        provider=profile.provider,
        model_version=profile.model_version,
        question_set=profile.question_set,
        language="en",
    )
    assert found is not None


def test_calibration_of_one_tenant_does_not_apply_to_another(repo: ScreeningRepository) -> None:
    pack = PackRegistry.load_builtin().get(SOFTWARE_PACK)
    profile = approve_calibration(repo, pack, tenant_id="tenant-b")
    assert (
        repo.find_calibration_profile(
            tenant_id="tenant-a",
            provider=profile.provider,
            model_version=profile.model_version,
            question_set=profile.question_set,
            language="en",
        )
        is None
    )


# --- Audit and reproducibility ----------------------------------------------------------------


async def test_recorded_answers_reproduce_the_model_signals(repo: ScreeningRepository) -> None:
    """The model's part of a decision can be recomputed without calling the model again."""
    model = StubDecisionModel(overrides={"DOC_HOLDER": {"yes": 0.6, "no": 0.4}})
    result = await run_screening(ScreeningCase(model=model), repo)
    record = repo.get_screening(tenant_id=TENANT, screening_id=result.screening_id)

    answers = {
        a["question_id"]: Answer(a["question_id"], a["probabilities"]) for a in record["answers"]
    }
    replayed = combine_signals(
        [
            evaluate_document_answers(
                answers,
                expected_doc_type="security_report",
                check_scope=True,
                thresholds=DEFAULT_THRESHOLDS,
            )
        ]
    )
    assert replayed.signals == result.signals


async def test_record_names_everything_that_produced_the_answers(repo: ScreeningRepository) -> None:
    result = await run_screening(ScreeningCase(news=(make_article(),)), repo)
    record = repo.get_screening(tenant_id=TENANT, screening_id=result.screening_id)
    assert record["policy_version"]
    assert record["pack_version"] == SOFTWARE_PACK
    evidence_ids = {e["evidence_id"] for e in record["evidence"] if e["content_hash"]}
    assert evidence_ids
    for answer in record["answers"]:
        assert answer["evidence_id"] in evidence_ids
        assert answer["provider"] == "stub"
        assert answer["model_version"] == "stub-1.0.0"
        assert answer["profile_id"]
        assert answer["question_version"] >= 1


async def test_stored_inputs_reproduce_the_decision(repo: ScreeningRepository) -> None:
    owners = (OwnerRecord("John Bad", 37.5), OwnerRecord("Jane Owner", 62.5))
    listed = (SanctionsEntry("John Bad", "CA_SEMA", "individual"),)
    case = ScreeningCase(vendor=make_vendor(owners=owners), sanctions=listed)
    result = await run_screening(case, repo)
    assert result.decision.reasons == ("R4_LISTED_MINORITY_OWNER",)

    record = repo.get_screening(tenant_id=TENANT, screening_id=result.screening_id)
    stored = record["decision_input"]
    assert stored["facts"]["listed_ownership_pct"] == 37.5
    stored["facts"]["pack_review_reasons"] = tuple(stored["facts"]["pack_review_reasons"])
    replayed = evaluate_policy(
        Facts(**stored["facts"]), Signals(**stored["signals"]), auto_pass=stored["auto_pass"]
    )
    assert replayed == result.decision


async def test_every_state_change_leaves_an_audit_event(repo: ScreeningRepository) -> None:
    result = await run_screening(ScreeningCase(calibrated=False), repo)
    assert result.review_id is not None
    _approve(repo, result.review_id)
    with repo._session_factory() as session:
        events = session.scalars(select(AuditEventRow).order_by(AuditEventRow.created_at)).all()
    assert [e.action for e in events] == [
        "screening_created",
        "screening_completed",
        "review_decided",
    ]
    assert events[-1].actor == "ana"
    assert {e.tenant_id for e in events} == {TENANT}


async def test_shadow_mode_changes_nothing_live(repo: ScreeningRepository) -> None:
    result = await run_screening(ScreeningCase(mode=ScreeningMode.SHADOW), repo)
    record = repo.get_screening(tenant_id=TENANT, screening_id=result.screening_id)
    assert record["outcome"] == "review"
    assert not _allowed(repo)
    assert repo.list_open_reviews(tenant_id=TENANT) == []


async def test_failed_run_rolls_back_completely(repo: ScreeningRepository) -> None:
    case = ScreeningCase(news=(make_article(),))
    orchestrator = build_orchestrator(case, repo)
    screening_id = start_screening(repo, "k")
    repo.fail_audit_writes = True
    with pytest.raises(RuntimeError):
        await orchestrator.execute_screening(
            tenant_id=TENANT,
            screening_id=screening_id,
            request=ScreeningRequestData(vendor=case.vendor, pack_id=SOFTWARE_PACK),
        )
    record = repo.get_screening(tenant_id=TENANT, screening_id=screening_id)
    assert (record["outcome"], record["evidence"], record["answers"]) == (None, [], [])
    assert repo.list_pending_outbox_events() == []
