"""HMAC-SHA256 signed webhook delivery and transactional outbox dispatcher."""

from __future__ import annotations

import hashlib
import hmac
import json
import time

import httpx

from vendor_screening.storage.repository import ScreeningRepository

SIGNATURE_HEADER = "X-Screening-Signature"


def sign_webhook_payload(secret: str, timestamp: int, body: bytes) -> str:
    """Generate a replay-protected HMAC-SHA256 signature header: ``t=<ts>,v1=<hex>``."""
    signed_content = f"{timestamp}.".encode("ascii") + body
    digest = hmac.new(secret.encode("utf-8"), signed_content, hashlib.sha256).hexdigest()
    return f"t={timestamp},v1={digest}"


def verify_webhook_signature(
    secret: str,
    signature_header: str,
    body: bytes,
    *,
    now: int | None = None,
    tolerance_seconds: int = 300,
) -> bool:
    """Verify HMAC-SHA256 webhook signature and timestamp replay window."""
    parts: dict[str, str] = {}
    for segment in signature_header.split(","):
        if "=" in segment:
            k, _, v = segment.partition("=")
            parts[k.strip()] = v.strip()

    raw_ts = parts.get("t")
    sig = parts.get("v1")
    if not raw_ts or not sig:
        return False
    try:
        ts = int(raw_ts)
    except ValueError:
        return False

    current = int(time.time()) if now is None else now
    if abs(current - ts) > tolerance_seconds:
        return False

    expected = sign_webhook_payload(secret, ts, body).split("v1=", 1)[1]
    return hmac.compare_digest(expected, sig)


class WebhookDispatcher:
    """Dispatches pending transactional outbox events with HMAC signatures."""

    def __init__(
        self,
        *,
        repository: ScreeningRepository,
        signing_secret: str,
        target_url: str,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.repository = repository
        self.signing_secret = signing_secret
        self.target_url = target_url
        self._client = client

    async def dispatch_pending(self, *, tenant_id: str | None = None) -> int:
        events = self.repository.list_pending_outbox_events(tenant_id=tenant_id)
        if not events:
            return 0

        delivered = 0
        close_after = self._client is None
        client = self._client or httpx.AsyncClient(timeout=10.0)
        try:
            for event in events:
                body = json.dumps(
                    {
                        "event_id": event["event_id"],
                        "event_type": event["event_type"],
                        "tenant_id": event["tenant_id"],
                        "data": event["payload"],
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                ts = int(time.time())
                sig = sign_webhook_payload(self.signing_secret, ts, body)
                try:
                    resp = await client.post(
                        self.target_url,
                        content=body,
                        headers={
                            "Content-Type": "application/json",
                            SIGNATURE_HEADER: sig,
                            "X-Event-Id": event["event_id"],
                            "X-Event-Type": event["event_type"],
                        },
                    )
                    if 200 <= resp.status_code < 300:
                        self.repository.mark_outbox_delivered(
                            event["event_id"], tenant_id=event["tenant_id"]
                        )
                        delivered += 1
                    else:
                        self.repository.mark_outbox_failed(
                            event["event_id"], tenant_id=event["tenant_id"]
                        )
                except httpx.HTTPError:
                    self.repository.mark_outbox_failed(
                        event["event_id"], tenant_id=event["tenant_id"]
                    )
        finally:
            if close_after:
                await client.aclose()
        return delivered
