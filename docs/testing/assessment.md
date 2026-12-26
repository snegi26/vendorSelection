# Architecture and testing assessment

Based on reading and running the code at `e1662cc`, not on the design spec. `VS-` numbers are listed in `tests/support.py`.

## System under test

```mermaid
flowchart LR
  Host[Host application] -->|"X-Tenant-Id, X-User-Roles headers"| API[FastAPI service]
  QA[QA workbench, no sign-in] --> API
  API -->|background task| ORC[Screening orchestrator]
  Packs[Screening packs, YAML] --> ORC

  subgraph Sources[Evidence sources, all stubs today]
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
| Persistence | SQLAlchemy, SQLite by default. A Postgres script adds row-level security but does not work with the app (VS-08). |
| Tenant isolation | Every query filters by tenant. The tenant itself comes from an unverified header (VS-07). |
| Audit | Outcome, audit event and outbox event commit together. Model answers are stored; facts are not (VS-19). |
| Privacy | Emails, phone and account numbers and known people are redacted before the decision model, but not before the LLM steps (VS-12). |

## Testing before this work

The existing suite was good by the usual measures: about 97% branch coverage, strict typing, an
architecture test, and adapter tests. Its gaps were in behaviour, not lines:

- It checked each control on its own, rarely two screenings, two tenants or two requests together.
- Sanctions names were tested mostly in the form in which they are listed.
- The Postgres script had never been run.
- The model benchmark generated its own data and labelled half of it real (VS-20).
- There was no CI on `main`.

## Maturity

| Area | Before | Now | What is still missing |
|---|---|---|---|
| Policy logic | Strong | Strong, with property-based tests | – |
| Sanctions matching | Weak | Tested, and shown to fail | Fixes, then real list data |
| Tenant isolation | Partial | Tested in the app and on Postgres | Verified identity (VS-07), working RLS (VS-08) |
| Model quality | None | Framework, 47 cases, 10 attacks | A live run, real cases, a second labeller |
| Provider contracts | Partial | Tested against documented formats | Recorded real responses |
| Resilience | Partial | Outages, corruption, retries, crashes | Circuit breaker, load test |
| Observability | None | None | Metrics, traces, cost |

**Overall: the test suite is now at a good level for the deterministic parts, and early for the AI
parts,** because no live model has been evaluated.

**Production readiness: not ready for automatic passes, and not ready for real tenants.** Shadow mode
on test data is reasonable today. Assist mode, where a person decides, needs the P0 items first,
because VS-01 to VS-06 affect what the reviewer sees or what a review does.

## Remediation plan

| Step | Work | Unlocks |
|---|---|---|
| 1 | Merge `fix/run-recovery-privacy-tenancy` after resolving its conflict with `main` (VS-10 to VS-13) | Reliable runs |
| 2 | VS-01, VS-02: only the newest screening sets clearance | Trustworthy clearances |
| 3 | VS-03 to VS-06, VS-09: names, missing lists, countries, commodities | Trustworthy sanctions and trade checks |
| 4 | VS-07, VS-08, VS-17, VS-26: identity, Postgres, workbench | More than one tenant |
| 5 | VS-14 to VS-16, VS-18, VS-19, and metrics | Assist mode |
| 6 | Real sources; circuit breaker and parallel calls | Realistic pilot |
| 7 | Real labelled cases, live evaluation, calibration linked to its report | Automatic passes |
| 8 | P2 and P3 items | – |
