"""SSRF protection for host-supplied document URIs."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
    }
)


class UnsafeDocumentURIError(ValueError):
    """Raised when a document URI violates scheme, hostname, or IP network rules."""


def validate_document_uri(
    uri: str,
    *,
    allow_http: bool = False,
    resolve_dns: bool = False,
) -> str:
    """Validate that a document URI is safe to fetch (no SSRF to private/metadata IPs)."""
    parsed = urlparse(uri.strip())
    allowed_schemes = {"https", "http"} if allow_http else {"https"}
    if parsed.scheme.lower() not in allowed_schemes:
        raise UnsafeDocumentURIError(
            f"Unsupported URI scheme {parsed.scheme!r}; allowed: {sorted(allowed_schemes)}"
        )

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise UnsafeDocumentURIError("Document URI must include a hostname.")

    if (
        hostname in _BLOCKED_HOSTNAMES
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise UnsafeDocumentURIError(f"Blocked internal hostname: {hostname!r}")

    _check_ip_if_literal(hostname)

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(hostname, parsed.port or 443, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise UnsafeDocumentURIError(f"Could not resolve hostname {hostname!r}") from exc
        for info in infos:
            addr = info[4][0]
            _reject_non_global_ip(str(addr))

    return uri.strip()


def _check_ip_if_literal(hostname: str) -> None:
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        return
    _reject_non_global_ip(str(ip))


def _reject_non_global_ip(addr: str) -> None:
    ip = ipaddress.ip_address(addr)
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        raise UnsafeDocumentURIError(f"Blocked non-public IP address: {addr}")
