# Architecture and testing assessment

Based on reading and running the code, not on the design spec. The review of `e1662cc` found 28
defects. All are fixed, and each has a test that failed before its fix.

## System under test

```mermaid
flowchart LR
  Host[Host application] -->|signed token| API[FastAPI service]
  QA[QA workbench] -->|signed token with a calibration role| API
  API -->|background task| ORC[Screening orchestrator]
  Packs[Screening packs, YAML] --> ORC

  subgraph Sources[Evidence sources, stubs today]
    DOC[Document fetcher + SSRF guard]
    REG[Company registry]
    NEWS[News search]
    LLM[Fact extraction and cross-reading]
  end
  ORC --> Sources
  ORC --> SAN[Sanctions and ownership matching, code]
  ORC --> RED[Redaction]
  RED --> DM[Decision model: Jev, OpenAI, Gemini or stub]

  SAN --> FACTS[Facts]
  Sources --> FACTS
  DM -->|probabilities| VAL[Validation, thresholds, reversed choices]
  VAL --> SIG[Signals]
  CAL[Approved calibration profile] --> GATE[Automatic-pass gate]
  FACTS --> POL[Policy rules R1 to R16, code]
  SIG --> POL
  GATE --> POL
  POL -->|pass, review or block| DB[(Clearance, reviews, answers, audit, outbox)]
  DB --> Reviewer[Human reviewer]
  Reviewer --> DB
  DB -.->|dispatcher exists, nothing runs it| WH[Signed webhooks]
```

| Area | What the code does |
|---|---|
| AI components | A swappable decision model returns probabilities for fixed questions. Fact extraction and cross-reading are designed as LLM steps but are stubs. |
| Deterministic logic | `core/policy.py` alone decides. Only R1 (list match) and R2 (listed ownership of 50% or more) block. A pass needs every check to be clean. |
| Persistence | SQLAlchemy, SQLite by default. A Postgres script adds row-level security, and the app sets the tenant in every transaction. |
| Tenant isolation | Every query filters by tenant. The tenant comes from a verified token. |
| Audit | Outcome, audit event and outbox event commit together. Model answers and the policy's inputs are stored, so a decision can be recomputed. |
| Privacy | Emails, phone and account numbers and known people are redacted before any model call. |

## Testing before this work

The existing suite was good by the usual measures: about 97% branch coverage, strict typing, an
architecture test, and adapter tests. Its gaps were in behaviour, not lines:

- It checked each control on its own, rarely two screenings, two tenants or two requests together.
- Sanctions names were tested mostly in the form in which they are listed.
- The Postgres script had never been run.
- The model benchmark generated its own data and labelled half of it real.
- There was no CI on `main`.

## Maturity

| Area | Before | Now | What is still missing |
|---|---|---|---|
| Policy logic | Strong | Strong, with property-based tests | – |
| Sanctions matching | Weak | Scripts, accents, word order and missing lists handled | A run against the live files; transliteration; tuning for false matches |
| Tenant isolation | Partial | Verified identity; tested in the app and on Postgres | Key rotation |
| Model quality | None | Framework, 47 cases, 10 attacks | A live run, real cases, a second labeller |
| Provider contracts | Partial | Tested against documented formats | Recorded real responses |
| Resilience | Partial | Outages, corruption, retries, crashes | Circuit breaker, load test |
| Observability | None | None | Metrics, traces, cost |

**Overall: the test suite is now at a good level for the deterministic parts, and early for the AI
parts,** because no live model has been evaluated.

**Production readiness: ready for a pilot in assist mode on test data once real sources are connected,
and not ready for automatic passes.** The official sanctions lists have a loader, not yet run against
the live files. Every other evidence source is a stub, and no live model has been evaluated.

## Remaining work

| Step | Work | Unlocks |
|---|---|---|
| 1 | Run the sanctions loader against the live files; connect registry, news and document sources | Pilot |
| 2 | Metrics, traces and cost records; circuit breaker; parallel model calls | Pilot under load |
| 3 | Re-screening triggers, webhook delivery and overdue-review escalation on a schedule | Unattended use |
| 4 | Real labelled cases, a live evaluation, and calibration linked to its report | Automatic passes |
| 5 | Database migrations; key rotation; document size limit; language detection | – |

Compliance should also decide whether an owner whose name is identical to a listed name should block
the vendor at 50% ownership. The code does this today; the spec asks for a confirmed identity first.
