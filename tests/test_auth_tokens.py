"""Identity comes only from a token signed for this service."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from pydantic import SecretStr

from support import TENANT, TOKEN_SECRET, ScreeningCase, build_orchestrator, make_token
from vendor_screening.api import create_app
from vendor_screening.api.auth import TokenVerifier
from vendor_screening.models.config import ScreeningSettings
from vendor_screening.storage import ScreeningRepository


def _settings(key: str = TOKEN_SECRET, algorithm: Any = "HS256", **more: Any) -> ScreeningSettings:
    return ScreeningSettings(auth_jwt_key=SecretStr(key), auth_jwt_algorithm=algorithm, **more)


def test_valid_token_gives_tenant_user_and_roles() -> None:
    principal = TokenVerifier(_settings()).verify(make_token(roles=["Reviewer"]))
    assert (principal.tenant_id, principal.user_id) == (TENANT, "user-1")
    assert principal.has_role("reviewer")


@pytest.mark.parametrize(
    "claims",
    [
        {"exp": datetime.now(UTC) - timedelta(hours=1)},
        {"exp": None},
        {"aud": "another-service"},
        {"aud": None},
        {"sub": None},
        {"sub": " "},
        {"tenant_id": None},
        {"tenant_id": ""},
        {"tenant_id": ["tenant-a"]},
        {"roles": "compliance_owner"},
        {"secret": "a-different-secret-of-sufficient-length"},
        {"algorithm": "HS512"},
        {"algorithm": "none", "secret": ""},
    ],
    ids=str,
)
def test_unusable_token_is_refused(claims: dict[str, Any], repo: ScreeningRepository) -> None:
    app = create_app(orchestrator=build_orchestrator(ScreeningCase(), repo), settings=_settings())
    headers = {"Authorization": f"Bearer {make_token(**claims)}"}
    with TestClient(app) as client:
        response = client.get("/v1/packs", headers=headers)
    assert response.status_code == 401
    assert response.json() == {"detail": "A valid bearer token is required."}


def test_issuer_is_checked_when_configured() -> None:
    verifier = TokenVerifier(_settings(auth_jwt_issuer="https://id.example.com"))
    verifier.verify(make_token(iss="https://id.example.com"))
    for issuer in ("https://evil.example.com", None):
        with pytest.raises(jwt.InvalidTokenError):
            verifier.verify(make_token(iss=issuer))


def test_public_key_verifies_but_cannot_sign() -> None:
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    public = (
        private.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )
    verifier = TokenVerifier(_settings(public, "RS256"))
    assert verifier.verify(make_token(secret=pem, algorithm="RS256")).tenant_id == TENANT
    with pytest.raises(jwt.InvalidTokenError):
        verifier.verify(make_token())


@pytest.mark.parametrize(
    ("key", "algorithm"), [("", "RS256"), ("", "HS256"), ("short-secret", "HS256")]
)
def test_service_does_not_start_without_a_usable_key(
    key: str, algorithm: str, repo: ScreeningRepository
) -> None:
    orchestrator = build_orchestrator(ScreeningCase(), repo)
    with pytest.raises(ValueError, match="AUTH_JWT_KEY"):
        create_app(orchestrator=orchestrator, settings=_settings(key, algorithm))
