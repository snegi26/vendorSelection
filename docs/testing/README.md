# Testing guide

- [Architecture and testing assessment](assessment.md): diagram, maturity, readiness, plan
- [Model evaluation](../../evals/README.md): datasets, scoring and limits

## Layers

| Layer | Runs | Uses a live model |
|---|---|---|
| 1. Unit, property, integration, API, security | Every push | No: a deterministic stub |
| 2. Provider contracts | Every push | No: saved responses over a fake transport |
| 3. PostgreSQL isolation | Every push in CI; locally if a server is available | No |
| 4. Model evaluation | By hand, before changing a model, question or threshold | Yes |

Layers 1 to 3 must always give the same result. Layer 4 measures probabilities, so it has thresholds
and a baseline instead of exact answers. No LLM is used as a judge: answers are compared with labels.

## Run

```bash
pip install -e ".[dev]"
ruff check src tests && mypy src
pytest                                   # layers 1 and 2; layer 3 is skipped
pytest --cov --cov-report=term-missing   # with coverage
pytest -rx                               # also list the known defects
```

Layer 3 needs a PostgreSQL 16 server used only for tests. Each test gets its own database, and a role
called `vs_app` is created:

```bash
docker run -d -p 55432:5432 -e POSTGRES_HOST_AUTH_METHOD=trust postgres:16
VENDOR_SCREENING_TEST_POSTGRES_URL=postgresql://postgres@127.0.0.1:55432/postgres pytest
```

## Report results

- State the commit, the command, and the passed, failed, skipped and expected-failure counts.
- Say so if layer 3 was skipped or layer 4 was not run. Green layers 1 to 3 say nothing about how good
  a real model is.
- `XPASS(strict)` means a known defect was fixed: remove its mark and its entry in
  `tests/support.py`.
- An unexpected failure is a defect in the code or in the test. Decide which before changing either,
  and do not loosen an assertion to make it pass.

## Check that a test can fail

Before trusting a new safety test, break the code it protects in a scratch copy and confirm that it
fails. This was done for 19 policy, pipeline, storage and API controls and for every tenant filter in the
repository. Four filters can be removed unnoticed. They re-check rows whose screening or review was
already checked, so they are a second layer.

## CI

`ci.yml` runs lint, types and layers 1 to 3 on Python 3.12 and 3.13. `model-evaluation.yml` runs layer 4
by hand and needs a repository secret, `DECISION_API_KEY`, limited to evaluation use.

Recommended settings, which need a repository admin: require CI before merging to `main`, protect the
evaluation secret with a GitHub environment that needs approval, and set a spending limit at the
provider.

## Files

| Path | Purpose |
|---|---|
| `tests/support.py`, `tests/conftest.py` | Shared builders, known-defect marks and database fixtures |
| `tests/test_invariants.py` | Property-based tests of the rules that must always hold |
| `tests/test_decision_quality.py` | Realistic vendors: name variants, trade rules, missing and conflicting evidence |
| `tests/test_provider_contracts.py` | Provider formats, outages, corrupted responses, model versions |
| `tests/test_security_adversarial.py` | Injection, invented evidence, SSRF, privacy, access |
| `tests/test_storage_integrity.py` | Order of outcomes, concurrency, tenants, audit |
| `tests/test_postgres_isolation.py` | Row-level security on a real server |
| `tests/test_operational_budget.py` | Model calls and request sizes per screening |
| `tests/test_eval_framework.py` | Checks that the evaluation scores correctly |
| `tests/test_known_defects.py` | Checks that every known defect has a test |
| `tests/fixtures/providers/` | Saved provider responses |
| `src/vendor_screening/evals/model_quality.py` | The evaluation runner; in the package because it reuses production rules |
| `evals/` | Datasets and acceptance limits |

## Assumptions

- The provider fixtures were written by hand from published documentation. They have not been compared
  with real responses. Replace them with recorded ones, with keys removed, once access exists.
- Required behaviour comes from `docs/design-spec.md` and the invariants in the main README. Where they
  are silent, a test expects the safer outcome: a person reviews.
- A vendor name in another script or order should reach review, not block.
- Severities and acceptance limits are proposals for the compliance owner to confirm.
