"""SSRF protection for host-supplied document URIs."""

from __future__ import annotations

import ipaddress
import socket
import unicodedata
from urllib.parse import urlparse

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
    }
)


# IPv6 ranges that carry an IPv4 address inside, and so can reach an internal one.
_TUNNEL_NETWORKS = (ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("2002::/16"))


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

    hostname = unicodedata.normalize("NFKC", parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise UnsafeDocumentURIError("Document URI must include a hostname.")

    if (
        hostname in _BLOCKED_HOSTNAMES
        or hostname.endswith((".local", ".localhost"))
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
        ip = str(ipaddress.ip_address(hostname))
    except ValueError:
        try:
            # Clients also accept shortened, decimal, octal and hexadecimal IPv4 addresses.
            ip = str(ipaddress.IPv4Address(socket.inet_aton(hostname)))
        except (OSError, UnicodeError):
            return
    _reject_non_global_ip(ip)


def _reject_non_global_ip(addr: str) -> None:
    ip = ipaddress.ip_address(addr)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        not ip.is_global
        or ip.is_multicast
        or ip.is_reserved
        or any(ip in network for network in _TUNNEL_NETWORKS)
    ):
        raise UnsafeDocumentURIError(f"Blocked non-public IP address: {addr}")
