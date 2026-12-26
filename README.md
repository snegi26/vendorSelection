# Vendor Screening Component

Standalone vendor screening service powered by deterministic policy rules and swappable decision models (Jev / Ollaya, OpenAI Decisions, Gemini Decision 2, or self-hosted).

## Core Invariants

1. **The model never blocks a vendor.** Only a confirmed sanctions list match, an ownership calculation, or a human reviewer can.
2. **The model never clears a sanctions match.** It can only supply context for the reviewer.
3. **Missing evidence means review.** Timeouts, refusals, unreadable files, unverified quotes, and expired requests never count as a pass.
4. **An uncalibrated model cannot pass anyone.** Every vendor routes to review until an approved calibration profile matches provider, exact response model version, question set hash, language, and batch profile.

## Layout

- `src/vendor_screening/core/` — Pure deterministic policy, calibration gating, question set, and signal evaluation (zero network/DB/provider imports, enforced by automated boundary tests).
- `src/vendor_screening/models/` — Swappable `DecisionModel` protocol, Jev/Ollaya, OpenAI Decisions, Gemini Decision 2 adapters, retry/pinning policy, and offline stub.
- `src/vendor_screening/evidence/` — Evidence source protocols, quote verification, PII/bank/owner redaction, SSRF URL guard, and deterministic sanctions + Canada 50% deemed-ownership aggregation.
- `src/vendor_screening/packs/` — Versioned YAML screening packs (`software-services@3`, `food-trade@1`, `natural-resources-trade@1`) with structural validation ensuring packs can only tighten rules.
- `src/vendor_screening/storage/` — Tenant-isolated SQLAlchemy repository, append-only audit trail, transactional outbox, idempotency ledger, and PostgreSQL RLS DDL (`postgres_rls.sql`).
- `src/vendor_screening/pipeline/` — Six-step screening orchestrator (Intake → Rules/Lists & Extract Facts → Decision Model & Cross-Read → Policy → Transactional Persistence + Outbox).
- `src/vendor_screening/api/` — FastAPI HTTP API (`/v1/screenings`, `/v1/vendors/{ref}/clearance`, `/v1/reviews`), tenant/role auth boundary, and HMAC-SHA256 signed webhooks.
- `src/vendor_screening/evals/` — Four-variant evaluation harness (Rules-only, Rules+DecisionModel, Rules+LLM, Full+CrossRead) and calibration/auto-pass gate checks.
- `docs/` — Original design specification (`design-spec.md`) and architectural hardening recommendations (`architecture-recommendations.md`).

## Quickstart

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
.venv/bin/ruff check src tests
.venv/bin/mypy src
```
