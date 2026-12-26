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

## Requirements for automatic passes

Anything missing below sends the vendor to review.

- **Calibration profile:** must record `question_set_hash`, `questions_per_request` and passing `evaluation_gates`. `questions_per_request` is the largest request the pipeline sends, from `core.largest_request_size(question_set, pack.supplemental_questions())`. It is 7 for the core question set.
- **Model version:** must be named in every response that answers a question. Gemini's documented response does not name one, so Gemini cannot support automatic passes yet.
- **Document expiry:** every certificate and required document needs a date, read from its own text. The earliest of that date and the host's `expires_on` applies. Dates such as `03/04/2027` are treated as unreadable.
- **Sanctions:** a vendor is blocked on a matching company registration number and country. A name match alone goes to review. This includes the same name in another word order, without accents, or with words added or removed. Names are not transliterated, so a list must hold the script a vendor uses.
- **Sanctions lists:** every list the pack requires must be loaded and checked with its publisher within 24 hours. See [Sanctions lists](#sanctions-lists).
- **Countries:** ISO 3166 two-letter codes only. The API refuses anything else.
- **Currency:** a pack states one `risk_tiers.currency`. Spend in any other currency is treated as high risk.

### Pack questions

```yaml
extra_questions:
  - id: PACK_MFA                      # must start with PACK_
    version: 1
    kind: yes_no                      # or choice, score
    instructions: Does the report say multi-factor authentication is enforced?
    applies_to: document              # or news, questionnaire
    document_kinds: [security_report] # optional; default is every document
    clear_when: ["yes"]               # quotes needed; any other answer goes to review
    clear_min: 0.9
```

A document or questionnaire question with nothing to ask it about counts as missing evidence.

## Sanctions lists

```bash
python -m vendor_screening.evidence.sanctions_download --folder data/sanctions   # at least daily
SANCTIONS_FOLDER=data/sanctions                                                  # for the service
```

| List | Files |
|---|---|
| `CA_SEMA` | Consolidated Canadian Autonomous Sanctions List |
| `US_OFAC` | SDN list, and the consolidated non-SDN list. The second restricts some dealings without blocking, so a match there goes to review and never blocks |
| `EU_CFSP` | EU consolidated list of financial sanctions |
| `UN_SC` | UN Security Council Consolidated List |

These cover `software-services@3`. The trade packs also need lists with no loader yet, such as `US_BIS`, so their vendors still go to review.

- A file that is damaged, empty, a different format, or more than 10% shorter than the last one is refused, and the previous file stays. After 24 hours without a good check, vendors go to review.
- The running service picks up new downloads by itself.
- Ships and aircraft are left out. Aliases that a publisher marks as weak match only when identical.
- If a publisher moves a file, pass `--url SOURCE=URL`.
- Canada's own page says its list can lag behind the regulations. These files help find matches; they are not legal advice.

`data/sample/` has invented lists and vendors for tests and demonstrations.

The "Check sanctions sources" workflow confirms that every file can still be read. On 26 December 2026 the live files held:

| File | Companies and people | Ships and aircraft left out |
|---|---|---|
| Canada | 5,099 | 731 |
| US SDN | 17,736 | 1,899 |
| US non-SDN | 486 | 0 |
| EU | 8,009 | 0 |
| UN | 1,008 | 0 |

The US totals equal the record counts OFAC states in each file, which every download checks.

**Expect harmless matches.** Against those lists, 33 of 300 invented company names, 9 of 52 well-known companies and 58 of 300 common personal names were flagged for review. Matching uses names only, not birth dates or addresses. Tune `candidate_threshold` with compliance, on labelled examples: raising it lowers this load but misses more misspellings.

## Identity

Callers send `Authorization: Bearer <JWT>`. The service will not start without a key to verify it.

| Setting | Meaning |
|---|---|
| `AUTH_JWT_KEY` | PEM public key, or a secret of at least 32 bytes for `HS256` |
| `AUTH_JWT_ALGORITHM` | `RS256` (default), `ES256` or `HS256` |
| `AUTH_JWT_AUDIENCE` | Required `aud`; default `vendor-screening` |
| `AUTH_JWT_ISSUER` | Required `iss`, if set |

The token must have `exp`, `sub` (the user) and `tenant_id`. `roles` is a list: `reviewer`, `compliance_officer`, `compliance_owner` or `model_engineer`. Creating calibration profiles and using the QA workbench need one of the last three. The `X-Tenant-Id`, `X-User-Id` and `X-User-Roles` headers are ignored.

## Which screening counts

A vendor's clearance follows its newest finished live screening. An older run that finishes late is recorded but changes nothing, and older open reviews are closed as `superseded`. A reviewer's approval lasts no longer than the pack's `expiry_days`. Each screening stores its `decision_input`, so the policy decision can be recomputed.

## PostgreSQL

Install the `postgres` extra and run `storage/postgres_rls.sql` as the table owner, now and after each upgrade. Connect the service with `postgresql+psycopg://` as another role with `SELECT`, `INSERT`, `UPDATE` and `DELETE`, no superuser rights and no `BYPASSRLS`. A SQLite file from an earlier version has the old tables, so delete it.

## Failed and interrupted runs

A run that crashes is marked `failed` and goes to a reviewer with `R8_EVIDENCE_ERROR`. The API also checks every five minutes for runs that never finished, such as after a restart, and treats those older than 15 minutes the same way. As with any review outcome, an earlier clearance ends until the review is decided.

## Personal data sent to models

Owners and directors named by the host or the registry are replaced with tokens before any model call. People named only inside a document cannot be recognised, so their names are not removed.

## Quickstart

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
.venv/bin/ruff check src tests
.venv/bin/mypy src
```

## Testing

See the [testing guide](docs/testing/README.md), the
[assessment](docs/testing/assessment.md) and [model evaluation](evals/README.md).
