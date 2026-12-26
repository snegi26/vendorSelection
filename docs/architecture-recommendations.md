# Architectural Hardening Recommendations

This document reviews the attached design specification (`docs/design-spec.md`) and details ten concrete changes to make the vendor screening component robust in production. Items marked **Implemented** are already built into this codebase; items marked **Recommended for Production** outline infrastructure next steps.

## 1. Complete Block & Rule Auditability + Explicit Stale Sanctions Rule (`Implemented`)

- **Spec gap:** The reference `decide()` function returns immediately on `R1_LIST_MATCH`, hiding `R2_LISTED_OWNERSHIP` and any concurrent review flags. In addition, the failure table specifies *"Sanctions list is out of date -> No new passes until it refreshes"*, but `R1..R15` had no corresponding rule code.
- **Change:** `core/policy.py` collects **all** block rules (`R1` and `R2`), preserves review findings in `secondary_reasons` even when a vendor is blocked, adds explicit `R16_SANCTIONS_LIST_STALE`, and provides a review-only extension hook (`pack_review_reasons`) that is structurally incapable of suppressing blocks or clearing flags.

## 2. Separate Immutable Screening Runs from Live Clearance Projection (`Implemented`)

- **Spec gap:** Shadow mode must *"record outcomes and change nothing"*, while `POST /v1/screenings` is asynchronous (`202 Accepted`) and clearances expire dynamically. Mixing shadow runs and live clearances in one table risks shadow model swaps accidentally revoking or granting production clearances.
- **Change:** Separate append-only `screenings` (with `run_status`: `pending | running | completed | failed` distinct from `outcome`) from a materialized `vendor_clearances` projection. Shadow runs write full evidence/answers/outcomes but **never** modify `vendor_clearances` or enqueue human reviews. `get_clearance()` also evaluates `valid_until <= now()` dynamically on every read rather than relying on background expiry jobs.

## 3. Transactional Outbox + Replay-Protected Signed Webhooks (`Implemented`)

- **Spec gap:** The spec requires atomic rollback if an audit write fails and signed webhooks for `screening.completed` and `clearance.changed`, without specifying how to avoid dual-write inconsistencies between the database and webhook HTTP calls.
- **Change:** Write `outbox_events` and `audit_events` in the **exact same database transaction** as the screening outcome and clearance projection. A separate `WebhookDispatcher` signs payloads with HMAC-SHA256 + Unix timestamp (`t=...,v1=...`) for replay protection and retries failed deliveries before dead-lettering.

## 4. Payload-Hashed Idempotency Keys (`Implemented`)

- **Spec gap:** Reusing an `Idempotency-Key` with a modified vendor payload could silently return a stale screening for different vendor data.
- **Change:** Persist `(tenant_id, idempotency_key, request_hash, screening_id)`. Exact retries return the existing screening ID (`202`), while mismatched payloads fail fast with `409 Conflict`.

## 5. True Multi-Tenant Isolation on Every Table + Postgres RLS & Append-Only Triggers (`Implemented`)

- **Spec gap:** The table sketch listed `tenant_id` only on `screenings`, leaving `evidence`, `answers`, `calibration_profiles`, and `reviews` without direct tenant columns for Row-Level Security.
- **Change:** Add `tenant_id` to every table, enforce composite foreign keys `(tenant_id, screening_id)`, and ship `storage/postgres_rls.sql` with `ENABLE/FORCE ROW LEVEL SECURITY` bound to `current_setting('app.tenant_id', true)` plus `BEFORE UPDATE OR DELETE` immutability triggers on `evidence`, `answers`, and `audit_events`.

## 6. Hardened Calibration Profile Keys & Four-Eyes Governance (`Implemented`)

- **Spec gap:** The spec notes that wording edits require recalibration and that changing questions-per-request can shift model outputs, yet the reference `auto_pass_allowed()` key only checked `(provider, model_version, question_set, language)`.
- **Change:** Extend `CalibrationProfile` and `auto_pass_allowed()` to also verify:
  - Cryptographic `question_set_hash` (any wording/option edit automatically invalidates calibration)
  - `questions_per_request` batch size parity
  - `Capabilities.supports_auto_pass` (full probability distributions + pinned version + approved data terms)
  - Recorded `EvaluationGates` (0 false passes in >= 300 risky cases, 0 injection passes)
  - Four-eyes approval (`approved_by != created_by`) restricted to the `compliance_owner` role.

## 7. Quantitative Choice-Order Consistency & Single-Provider Pinning (`Implemented`)

- **Spec gap:** "If the answers differ, treat it as uncertain" needs a deterministic definition over probability distributions, and mid-screening failover to a backup model would violate "Never average answers from two models or combine them within one screening."
- **Change:** `check_choice_consistency()` requires both forward and reversed presentations to pick the same top option, keep max probability shift within `max_order_delta` (default `0.15`), and independently satisfy `clear_min`, while storing **both** raw distributions for audit. The orchestrator pins one provider per screening run; failover restarts the entire screening rather than mixing answers.

## 8. Structural Privacy Redaction, Quote Span Verification & SSRF Guard (`Implemented`)

- **Spec gap:** Accepting host-provided `documents[].uri` introduces SSRF and post-fetch document mutation risks; sending raw text risks leaking individual owner/director names or bank details to external providers.
- **Change:**
  - `evidence/ssrf.py` blocks non-HTTPS schemes, internal/metadata hostnames, and private/loopback/link-local IP ranges; fetched bytes are SHA-256 hashed and snapshotted to internal storage.
  - `evidence/redaction.py` strips IBANs, bank account/routing details, SSN/SIN, emails, phones, and all known natural-person owner/director names structurally before any LLM or decision model call.
  - `evidence/quote_check.py` normalizes Unicode/whitespace and verifies verbatim character spans, dropping hallucinated quotes as `R8_EVIDENCE_ERROR`.

## 9. Explicit `pipeline/` and `storage/` Modules + Automated AST Boundary Check (`Implemented`)

- **Spec gap:** Putting orchestration and database logic directly into `api/` couples HTTP transport to background workers and re-screening jobs.
- **Change:** Add dedicated `pipeline/` and `storage/` modules alongside `core/`, `models/`, `evidence/`, `packs/`, `api/`, and `evals/`, and enforce `core/` purity with an automated AST test (`tests/test_architecture_boundaries.py`) that fails CI if `core/` imports anything outside Python stdlib + `core.*`.

## 10. Production Infrastructure Next Steps (`Recommended for Production`)

1. **Durable Job Queue for Step 1–6 Execution & Re-screening:** Replace FastAPI `BackgroundTasks` with a durable queue (Temporal, Celery, or Postgres-backed worker like Procrastinate/River) with deduplicated re-screening triggers (sanctions list diff, document expiry cron, vendor update events).
2. **Gateway OIDC/JWT Auth + mTLS:** Replace header extraction in `api/auth.py` with verified OIDC/JWT tokens from the host identity provider and enforce RBAC claims (`reviewer`, `compliance_officer`, `compliance_owner`).
3. **Database Migrations & Partitioned Retention:** Manage PostgreSQL schema evolution with Alembic, partition `screenings`/`answers`/`audit_events` by `created_at` month for retention-compliant purging without violating append-only triggers.
4. **Live Sanctions & Registry Connectors + Circuit Breakers:** Implement production adapters for CA SEMA / US OFAC / EU CFSP / UN SC feeds with cryptographic feed checksums and automated freshness alerts before the 24h staleness threshold triggers `R16`.
5. **Observability:** Emit structured OpenTelemetry spans and Prometheus metrics (per-provider latency, refusal rate, order-inconsistency rate, review queue SLA age, and unexpected-version alerts).
