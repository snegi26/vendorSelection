"""Shared pytest configuration: reproducible property tests and the optional Postgres server."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

from support import TOKEN_SECRET
from vendor_screening.storage import ScreeningRepository

# Same examples on every run, so a CI failure always reproduces locally.
settings.register_profile(
    "deterministic",
    derandomize=True,
    deadline=None,
    max_examples=100,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
settings.load_profile("deterministic")

# Every app built in the tests verifies tokens made by ``support.make_token``.
os.environ["AUTH_JWT_KEY"] = TOKEN_SECRET
os.environ["AUTH_JWT_ALGORITHM"] = "HS256"

POSTGRES_ENV = "VENDOR_SCREENING_TEST_POSTGRES_URL"


@pytest.fixture
def repo(tmp_path: Path) -> ScreeningRepository:
    """A file-backed database, so several threads or connections see the same data."""
    return ScreeningRepository.from_url(f"sqlite:///{tmp_path / 'screening.db'}")


@pytest.fixture
def postgres_admin_url() -> Iterator[str]:
    """A throwaway database on the server named by ``VENDOR_SCREENING_TEST_POSTGRES_URL``."""
    server = os.environ.get(POSTGRES_ENV)
    if not server:
        pytest.skip(f"{POSTGRES_ENV} is not set")
    psycopg = pytest.importorskip("psycopg")
    name = f"vs_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(server, autocommit=True) as conn:
        conn.execute(f"CREATE DATABASE {name}")
    try:
        yield server.rsplit("/", 1)[0] + f"/{name}"
    finally:
        with psycopg.connect(server, autocommit=True) as conn:
            conn.execute(f"DROP DATABASE {name} WITH (FORCE)")
