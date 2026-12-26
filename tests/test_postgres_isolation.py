"""Row-level security and append-only rules, checked on a real PostgreSQL server.

Skipped unless ``VENDOR_SCREENING_TEST_POSTGRES_URL`` is set. CI sets it.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

import vendor_screening.storage
from support import (
    TENANT,
    ScreeningCase,
    build_orchestrator,
    make_article,
    run_screening,
    start_screening,
)
from vendor_screening.api import WebhookDispatcher
from vendor_screening.core import Outcome, PolicyDecision, ScreeningMode
from vendor_screening.storage import NotFoundError, ScreeningRepository

DDL = Path(vendor_screening.storage.__file__).with_name("postgres_rls.sql")
APP_ROLE = "vs_app"  # not the table owner and not a superuser, as in production
TENANT_TABLES = [
    "screenings",
    "evidence",
    "answers",
    "calibration_profiles",
    "reviews",
    "vendor_clearances",
    "idempotency_keys",
    "outbox_events",
    "audit_events",
]


@pytest.fixture
def app_url(postgres_admin_url: str) -> str:
    import psycopg

    with psycopg.connect(postgres_admin_url, autocommit=True) as conn:
        conn.execute(DDL.read_text(encoding="utf-8"))
        if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (APP_ROLE,)).fetchone():
            conn.execute(f"CREATE ROLE {APP_ROLE}")
        conn.execute(
            f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {APP_ROLE}"
        )
    return postgres_admin_url


@pytest.fixture
def app(app_url: str) -> Iterator[Any]:
    import psycopg

    with psycopg.connect(app_url, autocommit=True) as conn:
        conn.execute(f"SET ROLE {APP_ROLE}")
        yield conn


def _as_tenant(conn: Any, tenant: str) -> None:
    conn.execute("SELECT set_config('app.tenant_id', %s, false)", (tenant,))


def _insert_audit(conn: Any, tenant: str, audit_id: str = "a-1") -> None:
    conn.execute(
        "INSERT INTO audit_events (audit_id, tenant_id, entity_type, entity_id, action, actor,"
        " details_json) VALUES (%s, %s, 'screening', 's', 'created', 'ana', '{}')",
        (audit_id, tenant),
    )


def _count(conn: Any, table: str) -> int:
    return int(conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0])


@pytest.mark.parametrize("table", TENANT_TABLES)
def test_every_tenant_table_enforces_row_level_security(app: Any, table: str) -> None:
    enabled, forced = app.execute(
        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE oid = %s::regclass",
        (table,),
    ).fetchone()
    assert enabled
    assert forced


def test_no_table_is_missing_from_the_security_check(app: Any) -> None:
    rows = app.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'").fetchall()
    assert {r[0] for r in rows} == set(TENANT_TABLES)


def test_rows_are_visible_only_to_their_tenant(app: Any) -> None:
    _as_tenant(app, "tenant-a")
    _insert_audit(app, "tenant-a")
    assert _count(app, "audit_events") == 1
    _as_tenant(app, "tenant-b")
    assert _count(app, "audit_events") == 0


def test_no_tenant_set_means_no_rows(app: Any) -> None:
    _as_tenant(app, "tenant-a")
    _insert_audit(app, "tenant-a")
    app.execute("RESET app.tenant_id")
    assert _count(app, "audit_events") == 0


def test_tenant_cannot_write_rows_for_another(app: Any) -> None:
    import psycopg

    _as_tenant(app, "tenant-a")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        _insert_audit(app, "tenant-b")


@pytest.mark.parametrize(
    "statement", ["UPDATE audit_events SET actor = 'x'", "DELETE FROM audit_events"]
)
def test_audit_events_cannot_be_changed(app: Any, statement: str) -> None:
    import psycopg

    _as_tenant(app, "tenant-a")
    _insert_audit(app, "tenant-a")
    with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
        app.execute(statement)
    assert _count(app, "audit_events") == 1


def test_schema_can_be_applied_again(app_url: str) -> None:
    import psycopg

    with psycopg.connect(app_url, autocommit=True) as conn:
        conn.execute(DDL.read_text(encoding="utf-8"))


def test_maintenance_can_find_work_but_not_change_it(app: Any) -> None:
    import psycopg

    _as_tenant(app, "tenant-a")
    _insert_audit(app, "tenant-a")
    app.execute(
        "INSERT INTO outbox_events (event_id, tenant_id, event_type, payload_json)"
        " VALUES ('e-1', 'tenant-a', 'x', '{}')"
    )
    app.execute("RESET app.tenant_id")
    app.execute("SET app.maintenance = 'on'")
    assert _count(app, "outbox_events") == 1
    assert _count(app, "audit_events") == 0
    assert app.execute("UPDATE outbox_events SET status = 'delivered'").rowcount == 0
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        app.execute(
            "INSERT INTO outbox_events (event_id, tenant_id, event_type, payload_json)"
            " VALUES ('e-2', 'tenant-a', 'x', '{}')"
        )


# --- The application itself, as the restricted role -----------------------------------------------


@pytest.fixture
def pg_repo(app_url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[ScreeningRepository]:
    monkeypatch.setenv("PGOPTIONS", f"-c role={APP_ROLE}")
    repo = ScreeningRepository.from_url(
        app_url.replace("postgresql://", "postgresql+psycopg://", 1)
    )
    yield repo
    repo.engine.dispose()


async def test_screening_review_and_clearance_work(pg_repo: ScreeningRepository) -> None:
    passed = await run_screening(ScreeningCase(news=(make_article(),)), pg_repo, key="first")
    assert passed.decision.outcome is Outcome.PASS
    assert pg_repo.get_clearance(tenant_id=TENANT, vendor_ref="v-1").allowed
    assert not pg_repo.get_clearance(tenant_id="tenant-b", vendor_ref="v-1").allowed

    review = await run_screening(
        ScreeningCase(news=(make_article(),), calibrated=False, documents=()), pg_repo, key="second"
    )
    assert not pg_repo.get_clearance(tenant_id=TENANT, vendor_ref="v-1").allowed
    assert review.review_id is not None
    with pytest.raises(NotFoundError):
        _approve(pg_repo, "tenant-b", review.review_id)
    _approve(pg_repo, TENANT, review.review_id)
    assert pg_repo.get_clearance(tenant_id=TENANT, vendor_ref="v-1").allowed

    record = pg_repo.get_screening(tenant_id=TENANT, screening_id=review.screening_id)
    assert record["decision_input"]["facts"]["missing_documents"] == 1


def _approve(repo: ScreeningRepository, tenant: str, review_id: str) -> None:
    repo.record_review_decision(
        tenant_id=tenant,
        review_id=review_id,
        decision=Outcome.PASS,
        reviewer="ana",
        notes="checked",
    )


def test_stalled_runs_of_every_tenant_are_recovered(pg_repo: ScreeningRepository) -> None:
    for tenant in ("tenant-a", "tenant-b"):
        start_screening(pg_repo, "k", tenant_id=tenant)
    orchestrator = build_orchestrator(ScreeningCase(), pg_repo)
    recovered = orchestrator.recover_stalled_screenings(now=datetime.now(UTC) + timedelta(days=1))
    assert len(recovered) == 2
    for tenant in ("tenant-a", "tenant-b"):
        assert len(pg_repo.list_open_reviews(tenant_id=tenant)) == 1


async def test_webhooks_are_delivered_once(pg_repo: ScreeningRepository) -> None:
    await run_screening(ScreeningCase(), pg_repo)
    transport = httpx.MockTransport(lambda _: httpx.Response(200))
    async with httpx.AsyncClient(transport=transport) as client:
        dispatcher = WebhookDispatcher(
            repository=pg_repo, signing_secret="s", target_url="https://host.example", client=client
        )
        assert await dispatcher.dispatch_pending() == 2  # completed and clearance changed
        assert await dispatcher.dispatch_pending() == 0


def test_concurrent_runs_leave_the_newest_outcome(pg_repo: ScreeningRepository) -> None:
    """Whichever run commits first, the vendor's newest screening decides."""
    for attempt in range(10):
        vendor = f"v-{attempt}"
        older = start_screening(pg_repo, f"old-{attempt}", vendor_ref=vendor)
        newer = start_screening(pg_repo, f"new-{attempt}", vendor_ref=vendor)

        def finish(run: tuple[str, Outcome]) -> None:
            pg_repo.complete_screening(
                tenant_id=TENANT,
                screening_id=run[0],
                decision=PolicyDecision(run[1], ("TEST",), (), "1.0.0"),
                risk_tier="low",
                mode=ScreeningMode.AUTO,
                expiry_days=30,
                review_sla_hours=48,
                evidence_records=[],
                answer_records=[],
            )

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(finish, [(older, Outcome.PASS), (newer, Outcome.BLOCK)]))
        assert pg_repo.get_clearance(tenant_id=TENANT, vendor_ref=vendor).status == "block"


def test_concurrent_requests_with_one_key_share_a_screening(pg_repo: ScreeningRepository) -> None:
    with ThreadPoolExecutor(4) as pool:
        ids = list(pool.map(lambda _: start_screening(pg_repo, "same"), range(4)))
    assert len(set(ids)) == 1
