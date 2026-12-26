"""Tenant and principal authentication dependencies (fail-closed)."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Header, HTTPException, status


@dataclass(frozen=True)
class Principal:
    tenant_id: str
    user_id: str
    roles: frozenset[str]

    def has_role(self, role: str) -> bool:
        return role in self.roles


def get_current_principal(
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    x_user_id: str | None = Header(default=None, alias="X-User-Id"),
    x_user_roles: str | None = Header(default=None, alias="X-User-Roles"),
) -> Principal:
    """Extract authenticated tenant & principal identity.

    In production, replace or front this dependency with OIDC/JWT verification
    from the host gateway so headers cannot be forged by untrusted callers.
    """
    if not x_tenant_id or not x_tenant_id.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authenticated tenant identity (X-Tenant-Id).",
        )
    if not x_user_id or not x_user_id.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authenticated user identity (X-User-Id).",
        )
    roles = frozenset(
        r.strip().lower() for r in (x_user_roles or "").split(",") if r.strip()
    )
    return Principal(
        tenant_id=x_tenant_id.strip(),
        user_id=x_user_id.strip(),
        roles=roles,
    )
