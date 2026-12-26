"""FastAPI service, auth dependencies, and signed webhook delivery."""

from vendor_screening.api.app import create_app
from vendor_screening.api.auth import Principal, get_current_principal
from vendor_screening.api.webhooks import (
    SIGNATURE_HEADER,
    WebhookDispatcher,
    sign_webhook_payload,
    verify_webhook_signature,
)
from vendor_screening.api.workbench import create_workbench_router

__all__ = [
    "SIGNATURE_HEADER",
    "Principal",
    "WebhookDispatcher",
    "create_app",
    "create_workbench_router",
    "get_current_principal",
    "sign_webhook_payload",
    "verify_webhook_signature",
]
