"""Verified caller identity (fail-closed).

The host's identity provider signs a token. This service checks the signature, expiry, audience and
issuer, then takes the tenant, user and roles from it. Nothing else in a request can set them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from vendor_screening.models.config import ScreeningSettings

REVIEW_ROLES = frozenset({"reviewer", "compliance_officer", "compliance_owner"})
# Creating a calibration profile, or running models from the workbench.
CALIBRATION_ROLES = frozenset({"model_engineer", "compliance_officer", "compliance_owner"})

_MIN_SECRET_BYTES = 32
_CLOCK_SKEW_SECONDS = 30


@dataclass(frozen=True)
class Principal:
    tenant_id: str
    user_id: str
    roles: frozenset[str]

    def has_role(self, role: str) -> bool:
        return role in self.roles


class TokenVerifier:
    """Checks signed tokens (JWT) with one fixed key and algorithm."""

    def __init__(self, settings: ScreeningSettings) -> None:
        self._key = settings.auth_jwt_key.get_secret_value()
        self._algorithm = settings.auth_jwt_algorithm
        self._audience = settings.auth_jwt_audience
        self._issuer = settings.auth_jwt_issuer
        if not self._key:
            raise ValueError(
                "AUTH_JWT_KEY is required: the public key, or HS256 secret, that verifies tokens."
            )
        if self._algorithm == "HS256" and len(self._key.encode()) < _MIN_SECRET_BYTES:
            raise ValueError(f"AUTH_JWT_KEY must be at least {_MIN_SECRET_BYTES} bytes for HS256.")

    def verify(self, token: str) -> Principal:
        """Return the caller, or raise ``jwt.InvalidTokenError``."""
        required = ["exp", "aud", "sub", "tenant_id", *(["iss"] if self._issuer else [])]
        claims: dict[str, Any] = jwt.decode(
            token,
            self._key,
            algorithms=[self._algorithm],
            audience=self._audience,
            issuer=self._issuer,
            leeway=_CLOCK_SKEW_SECONDS,
            options={"require": required},
        )
        tenant, user, roles = claims["tenant_id"], claims["sub"], claims.get("roles", [])
        if not all(isinstance(v, str) and v.strip() for v in (tenant, user)):
            raise jwt.InvalidTokenError("tenant_id and sub must be non-empty text.")
        if not (isinstance(roles, list) and all(isinstance(r, str) for r in roles)):
            raise jwt.InvalidTokenError("roles must be a list of names.")
        return Principal(
            tenant_id=tenant.strip(),
            user_id=user.strip(),
            roles=frozenset(r.strip().lower() for r in roles if r.strip()),
        )


_bearer = HTTPBearer(auto_error=False)


def get_current_principal(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> Principal:
    verifier: TokenVerifier = request.app.state.token_verifier
    if credentials is not None:
        try:
            return verifier.verify(credentials.credentials)
        except jwt.InvalidTokenError:
            pass  # the caller learns only that the token was refused
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="A valid bearer token is required.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_any_role(roles: frozenset[str]) -> Callable[[Principal], Principal]:
    """A dependency that returns the caller if they hold one of ``roles``."""

    def check(principal: Annotated[Principal, Depends(get_current_principal)]) -> Principal:
        if not principal.roles & roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"One of these roles is required: {', '.join(sorted(roles))}.",
            )
        return principal

    return check
