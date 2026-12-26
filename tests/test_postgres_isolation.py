"""Row-level security and append-only rules, checked on a real PostgreSQL server.

Skipped unless ``VENDOR_SCREENING_TEST_POSTGRES_URL`` is set. CI sets it.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError

import vendor_screening.storage
from support import TENANT, known_defect, start_screening
from vendor_screening.storage import ScreeningRepository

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


@known_defect("VS-08")
def test_application_can_use_the_schema_it_ships(app_url: str) -> None:
    engine = create_engine(
        app_url.replace("postgresql://", "postgresql+psycopg://", 1),
        connect_args={"options": f"-c role={APP_ROLE}"},
    )
    repo, error = ScreeningRepository(engine), None
    try:
        screening_id = start_screening(repo, "k-1")
        repo.get_screening(tenant_id=TENANT, screening_id=screening_id)
    except SQLAlchemyError as exc:
        error = exc
    finally:
        engine.dispose()
    assert error is None
