# Vendor screening with decision models: design spec

Dec 26, 2026 · @Satish

## Summary

The vendor screening component decides whether an organisation may do business with a vendor. It returns one of three outcomes: pass, review or block. It runs as its own service, so any system that buys from or pays vendors can use it, in any industry.

A decision model answers narrow questions about single pieces of evidence, such as “does this certificate name this vendor?”. Code combines the answers and applies the rules. An LLM reads across evidence, and people decide the unclear cases.

Jev, OpenAI Decisions, Gemini Decision and self-hosted models all fit behind one interface. Changing the model is a configuration change plus a calibration run, not a code change.

Four rules hold throughout:

- **The model never blocks a vendor.** Only a confirmed list match, an ownership calculation or a person can.
- **The model never clears a sanctions match.** It can only add context for the reviewer.
- **Missing evidence means review.** Timeouts, unreadable files and expired requests never count as a pass.
- **An uncalibrated model cannot pass anyone.** After a swap, every vendor goes to review until the new model is approved.

The component starts in shadow mode, where it records outcomes and changes nothing. Automatic passes are limited to low-risk vendors and are switched on only after the tests in this spec are met.

## Scope and boundaries

The component owns screening from first request to audit record. The host system owns the vendor relationship and acts on the result.

![Diagram: Hosts and models both connect through fixed interfaces (component boundary · hosts, core and plug-ins)](images/chart-349f901844be9b1b.png)

+ Vendor screening component
  + API and webhooks · Start, read and check clearance
  + Policy, review and audit · Sets outcomes, routes to people
  + Decision model interface (highlighted) · One format for every provider
  + Evidence interface · One format for every source
  + Screening pack (configuration) · Questions, documents, tiers, limits
+ Host systems · Procurement platform · ERP or finance system · Vendor portal · Other agents
+ Decision models · Jev · OpenAI Decisions · Gemini Decision · Self-hosted models
+ Evidence sources · Sanctions lists · Company registries · News and documents
+ Host systems ↔ API and webhooks
+ Decision model interface ↔ Decision models
+ Evidence sources → Evidence interface

| The component owns | The host owns |
| --- | --- |
| Evidence, answers, outcomes and reasons | Vendor master data |
| Review queue and reviewer roles | Orders, contracts and payments |
| Calibration and model choice | Stopping a transaction when clearance is missing |
| Audit record and re-screening | Its own users and sign-in |

Industry differences live in a **screening pack**: a versioned configuration file, not code. A pack sets the required documents, extra questions, risk tiers, sanctions lists and expiry period. A software buyer might require a security report, while a manufacturer might require a quality certificate.

Packs can add review rules. They cannot remove a block rule or loosen the four rules above.

**In scope:** first-time screening, re-screening, reviewer hand-off, clearance checks and the audit record.

**Out of scope:** price and performance scoring, contract review, payments, and screening of individual people by a model.

## Architecture

Each step does the work it is reliable at, and only the policy step sets an outcome.

![Diagram: Code makes the decision; the models only supply signals (screening flow · 6 steps, 3 outcomes)](images/chart-3c8733822ebe562d.png)

+ 1\. Intake (code) · Identify the vendor, set its risk tier, collect documents, questionnaire answers and news
+ 2\. Rules and lists (code)
  + Sanctions list matching
  + Ownership totals
  + Company registry check
  + Required documents
  + Expiry dates
+ 3\. Extract facts (LLM) · Pull names, dates and scope; code checks each quote is in the source
+ 4\. Decision model (swappable) (highlighted) · One evidence item per request · Fixed questions, typed answers · A probability on each answer
+ 5\. Cross-read (LLM) · Reads all evidence together · Looks for contradictions · Can raise a flag, never clear one
+ 6\. Policy (code) · Versioned rules turn facts and signals into one outcome with reason codes
+ Pass · Cleared until expiry
+ Review · A named person decides
+ Block · Host must not transact
+ 1\. Intake (code) → 2. Rules and lists (code)
+ 1\. Intake (code) → 3. Extract facts (LLM)
+ 3\. Extract facts (LLM) → 4. Decision model (swappable)
+ 3\. Extract facts (LLM) → 5. Cross-read (LLM)
+ 2\. Rules and lists (code) → 6. Policy (code)
+ 4\. Decision model (swappable) → 6. Policy (code)
+ 5\. Cross-read (LLM) → 6. Policy (code)
+ 6\. Policy (code) → Pass
+ 6\. Policy (code) → Review
+ 6\. Policy (code) → Block
+ Review → Pass
+ Review → Block

The decision model sees one item at a time because [published tests](https://arxiv.org/pdf/2610.24929) show accuracy drops when it must combine or track several records. The same study recommends using these models over a state that a reasoning model has already computed and checked. The cross-read step covers what a single-item check cannot see, such as two documents giving different owners.

Re-screening starts when any of these happens:

- A sanctions list changes
- A document expires
- Ownership, bank details or legal name changes
- New adverse news arrives
- The screening reaches its expiry date

## Questions and decision policy

Eleven core questions feed the policy, and a screening pack can add more. The thresholds are cautious starting values, not tested ones. Each model gets its own values through calibration.

### Question set

| ID | Input | Type | Question | Clear when | Otherwise |
| --- | --- | --- | --- | --- | --- |
| `DOC_TYPE` | One document | Choice | What kind of document is this? | Expected type ≥ 0.8 | Uncertain |
| `DOC_HOLDER` | One document | Yes/no | Does it name this vendor as the holder? | ≥ 0.9 | ≤ 0.3 missing; else uncertain |
| `DOC_SCOPE` | One certificate | Yes/no | Does its scope cover what this vendor will provide? | ≥ 0.9 | ≤ 0.3 missing; else uncertain |
| `NEWS_SAME_VENDOR` | One article + profile | Yes/no | Is the article about this company? | ≤ 0.1 | Apply the next three |
| `NEWS_TOPIC` | One article | Choice | What is the main allegation, if any? | “None” ≥ 0.8 | Read with severity |
| `NEWS_SEVERITY` | One article | Score 0–3 | How serious is the conduct described? | P(2) + P(3) ≤ 0.1 | ≥ 0.3 adverse; else uncertain |
| `NEWS_STATUS` | One article | Choice | Alleged, charged, decided, cleared or not stated? | Never | Shown to the reviewer |
| `QA_RESPONSIVE` | One answer | Yes/no | Does the answer address the question? | ≥ 0.9 | Uncertain |
| `QA_CONFLICT` | One answer + one excerpt | Yes/no | Does the excerpt contradict the answer? | ≤ 0.1 | ≥ 0.3 conflict; else uncertain |
| `LIST_CONTEXT` | One company match + profile | Choice | Same company, different, or not enough to tell? | Never | Shown to the reviewer |
| `TEXT_INSTRUCTS` | Any vendor text | Yes/no | Does the text tell a reviewer or system what to conclude? | ≤ 0.1 | Injection flag |

Every threshold is a probability: of “yes”, of the named option, or of the score levels added together. An article is clear if it is about another company, or if both its topic and severity are clear.

Rules for writing and running questions:

- Ask every choice question twice in one request, with the options reversed. If the answers differ, treat it as uncertain. TypeSafe [documents a bias](https://docs.typesafe.ai/model-jaggedness.md) toward the first option in Jev; test every other model for it.
- Do counts, sums, date comparisons and ownership totals in code.
- Send only the fields a question needs.
- Keep the wording plain and free of provider-specific features, so one question set runs on every model.
- Version every question. Any wording change requires recalibration.

### Policy

Block rules run first. After that, any single reason sends the vendor to review, and every reason is recorded.

| Code | Condition | Outcome |
| --- | --- | --- |
| R1 | Confirmed sanctions list match | Block |
| R2 | Listed parties together own 50% or more | Block |
| R3 | A list match nobody has cleared | Review |
| R4 | Any listed ownership below 50% | Review |
| R5 | Ownership is incomplete | Review |
| R6 | A document is missing or expired | Review |
| R7 | No independent registry confirmation | Review |
| R8 | An evidence item failed to process | Review |
| R9 | Adverse news about this vendor | Review |
| R10 | Evidence conflicts | Review |
| R11 | Vendor text contains instructions | Review |
| R12 | Any uncertain answer | Review |
| R13 | Risk tier is medium or high | Review |
| R14 | Automatic pass is off, or this model has no approved calibration | Review |
| R15 | None of the above | Pass |

R2 and R4 follow Canada’s deemed-ownership rule. [Listed holdings are added together](https://www.torys.com/our-latest-thinking/publications/2026/11/canada-clarifies-application-of-sanctions-laws), and a stake below 50% is not automatically safe because board influence or practical control also count. The reviewer checks those two points by hand.

If R2 fires on a misread document, a reviewer corrects the ownership data and screens again. Nobody overrides the block itself.

Reference implementation, run against one test per rule:

```python
def decide(f: Facts, s: Signals, auto_pass: bool) -> tuple[Outcome, list[str]]:
    if f.confirmed_list_match:
        return Outcome.BLOCK, ["R1_LIST_MATCH"]
    if f.listed_ownership_pct >= 50:
        return Outcome.BLOCK, ["R2_LISTED_OWNERSHIP"]

    checks = [
        ("R3_OPEN_LIST_CANDIDATE", f.open_list_candidates > 0),
        ("R4_LISTED_MINORITY_OWNER", f.listed_ownership_pct > 0),
        ("R5_OWNERSHIP_INCOMPLETE", not f.ownership_complete),
        ("R6_DOCUMENTS", f.missing_documents + f.expired_documents > 0),
        ("R7_NOT_INDEPENDENTLY_VERIFIED", not f.registry_verified),
        ("R8_EVIDENCE_ERROR", f.evidence_errors > 0),
        ("R9_ADVERSE", s.adverse_items > 0),
        ("R10_CONFLICT", s.conflicts > 0),
        ("R11_INJECTION", s.injection_flags > 0),
        ("R12_UNCERTAIN", s.uncertain_items > 0),
        ("R13_TIER", f.risk_tier != "low"),
        ("R14_AUTO_PASS_OFF", not auto_pass),
    ]
    reasons = [code for code, hit in checks if hit]
    return (Outcome.REVIEW, reasons) if reasons else (Outcome.PASS, ["R15_ALL_CLEAR"])
```

## Swapping the decision model

Models differ in three ways that matter: message format, what “confidence” means, and how well probabilities match reality. Adapters handle the first, the core ignores the second, and calibration handles the third.

### How providers differ

|  | Jev | OpenAI Decisions | Gemini Decision 2 | Self-hosted |
| --- | --- | --- | --- | --- |
| Yes/no name | `noul` | `predicate` | `noul` | Usually `noul` |
| Answers arrive as | Map by question ID | List with names | Map by question ID | Usually Jev’s format |
| Yes/no confidence | None | None | Higher of yes or no | Varies |
| Choice confidence | Rescaled top probability | Formula not published | Top probability | Varies |
| Questions per request | Not found in docs | 400 | 1,000 | Varies |
| Fixed version | Yes | Only `gpt-6-luna` listed | By major version | Yes, by weights |
| Refusal | Not found in docs | Per question | Whole request fails | Varies |

Sources: [Jev](https://docs.typesafe.ai/confidence.md), [OpenAI](https://developers.openai.com/api/docs/guides/decisions.md), [Gemini](https://aistudio.google.com/docs/decisions-api). Servers such as [Ollaya](https://github.com/ollaya-dev/ollaya) run open-weight models behind Jev’s format, so one adapter covers both.

### The common format

The core accepts only probabilities. It discards each provider’s confidence value because the number is not comparable between models.

```python
Kind = Literal["yes_no", "choice", "score"]


@dataclass(frozen=True)
class Question:
    id: str
    version: int
    kind: Kind
    instructions: str
    options: dict[str, str] = field(default_factory=dict)  # choice: key -> description
    levels: tuple[str, ...] = ()                           # score: lowest first


@dataclass(frozen=True)
class Answer:
    question_id: str
    # yes_no: {"yes": p, "no": 1 - p}; choice: by option key; score: by level index
    probabilities: dict[str, float]


@dataclass(frozen=True)
class Result:
    provider: str
    model_version: str       # from the response, not the request
    answers: dict[str, Answer]
    failed: dict[str, str]   # question id -> reason, e.g. "refusal"


class DecisionModel(Protocol):
    provider: str
    capabilities: Capabilities

    async def decide(self, state: dict[str, Any], questions: list[Question]) -> Result: ...
```

An adapter only translates. It rejects any answer whose options are incomplete or whose probabilities do not sum to about 1. A rejected or refused question becomes an evidence error, which sends the vendor to review (R8).

The parser was tested on sample responses written to match the Jev, OpenAI and Gemini formats, and produced identical results. It has not been run against the live services.

### What a model must support

| Requirement | If missing |
| --- | --- |
| Yes/no, choice and score questions | Not eligible |
| Probabilities for every option and level | Assist mode only |
| Version reported or fixed | Assist mode only; recheck a test set daily |
| Enough room for one evidence item and its questions | Split the questions across requests |
| Approved data terms and location | Not eligible |

A general LLM can stand in through structured output. It is limited to assist mode, because its probabilities are usually prompted estimates rather than a real distribution.

### Calibration profile

Thresholds belong to a profile, not to the policy. A profile is valid only for one exact combination of provider, model version, question set and language.

```python
def auto_pass_allowed(p: CalibrationProfile | None, r: Result, question_set: str, language: str) -> bool:
    return (
        p is not None
        and p.approved_by is not None
        and (p.provider, p.model_version, p.question_set, p.language)
        == (r.provider, r.model_version, question_set, language)
    )
```

Language is part of the key because thresholds set on English [did not hold in other languages](https://arxiv.org/pdf/2611.01370): error among accepted answers rose by 3 to 8 points in German and French on one test. Calibrate with the same number of questions per request as production, since Gemini notes that this can shift its results.

### Swap procedure

1. Add the adapter, if the format is new, and pass the shared adapter tests.
2. Run the new model in shadow beside the current one, on the same evidence.
3. Fit thresholds on the tuning set and measure on the held-out set.
4. Compare false passes, review rate, cost and the cases where the two models disagree.
5. The compliance owner approves the profile, and the setting changes.
6. Keep the old profile for rollback. Existing passes stay valid until they expire.

### Backup model

A second provider can take over during an outage, but only with its own approved profile. Without one, its vendors all go to review. Never average answers from two models or combine them within one screening.

## Integration and data contracts

Hosts connect through an API and webhooks. They never call a decision model or read the component’s database.

### Endpoints

| Method and path | Purpose |
| --- | --- |
| `POST /v1/screenings` | Start a screening; returns 202 and an ID |
| `GET /v1/screenings/{id}` | Full record with evidence, answers and reasons |
| `GET /v1/vendors/{ref}/clearance` | Whether the host may transact now |
| `GET /v1/reviews` | Open reviews |
| `POST /v1/reviews/{id}/decision` | Record a named reviewer’s decision |
| Webhook `screening.completed` | Outcome is ready |
| Webhook `clearance.changed` | Clearance was granted, expired or withdrawn |

The host supplies its own vendor reference and an idempotency key, so a retried request does not start a second screening. Webhooks are signed.

### Start a screening

```json
{
  "vendor_ref": "host-7f3a",
  "pack": "software-services@3",
  "trigger": "onboarding",
  "vendor": {
    "legal_name": "Example Hosting Ltd.",
    "country": "CA",
    "provides": "managed database hosting",
    "expected_annual_spend": {"amount": "48000.00", "currency": "CAD"}
  },
  "documents": [{"kind_expected": "security_report", "uri": "https://..."}]
}
```

### Check clearance

```json
{
  "vendor_ref": "host-7f3a",
  "allowed": false,
  "status": "review",
  "reasons": ["R5_OWNERSHIP_INCOMPLETE"],
  "screening_id": "scr_01",
  "valid_until": null
}
```

The host must check clearance at the moment it commits to a transaction, including ones a person approved. If the component cannot be reached, the host treats the vendor as not cleared. It may reuse an earlier `allowed: true` for a short agreed time, and `clearance.changed` cancels that.

### Code layout

| Module | Contents |
| --- | --- |
| `core/` | Policy, reason codes, calibration checks; no network or provider code |
| `models/` | Decision model interface, one adapter per format, offline stub |
| `evidence/` | Extraction, quote checks, list, registry and news adapters |
| `packs/` | Versioned screening packs |
| `api/` | Endpoints, webhooks, sign-in |
| `evals/` | Calibration runs and model comparisons |

A build check fails if `core/` imports anything from `models/` adapters or a provider library.

### Tables

| Table | Key columns |
| --- | --- |
| `screenings` | `tenant_id`, `vendor_ref`, `pack_version`, `outcome`, `reasons`, `risk_tier`, `policy_version`, `trigger`, `mode`, `valid_until`, `decided_by` |
| `evidence` | `screening_id`, `kind`, `source`, `content_hash`, `storage_uri`, `retrieved_at` |
| `answers` | `screening_id`, `evidence_id`, `question_id`, `question_version`, `provider`, `model_version`, `profile_id`, `probabilities` |
| `calibration_profiles` | `provider`, `model_version`, `question_set`, `language`, `thresholds`, `test_results`, `approved_by` |
| `reviews` | `screening_id`, `status`, `assigned_to`, `decision`, `notes`, `due_at` |

Every table is separated by `tenant_id`, enforced in the database.

### Settings

| Setting | Default |
| --- | --- |
| `SCREENING_MODE` | `shadow` (then `assist`, `auto`) |
| `DECISION_PROVIDER` | `stub` |
| `DECISION_MODEL_ID` | A fixed version, never a “latest” alias |
| `DECISION_BASE_URL` | Provider default; change it for self-hosted models |
| `DECISION_API_KEY` | Empty; secret |
| `BACKUP_PROVIDER` | None |

Mode and provider can also be set per tenant. A tenant setting can be stricter than the default, never looser.

### Example host: supply chain platform

`supply_chain_agents_v1` can be the first host. At commit `e687bb7` it needs these changes, which belong in that repo:

- Default new suppliers to not qualified. They are currently marked qualified on entry.
- Check clearance in `guardrails.check()`. Nothing on the order path checks qualification today.
- Return real suppliers from `get_qualified_suppliers()`, which currently returns random data.
- Link `supplier_catalog` to `suppliers`, and use one vendor reference for both.
- Put the integration behind a setting that defaults to off.

## Failure handling, security and audit

Every failure leads to review or no clearance, never to a pass.

| Failure | Response |
| --- | --- |
| Model provider is rate-limited or overloaded | Back off and retry three times, then record an evidence error (R8) |
| Model provider is down | Use a calibrated backup, or queue; existing passes stay valid until expiry |
| Model refuses a question or returns bad probabilities | Record an evidence error (R8) |
| Response names an unexpected model version | No automatic passes until that version is calibrated (R14) |
| Sanctions list is out of date | No new passes until it refreshes |
| Extracted quote is not in the source | Drop the fact and record an evidence error |
| Review passes its due date | Vendor stays uncleared; the review is escalated |
| Audit write fails | Roll back the outcome |
| Screening expires | Clearance ends until the vendor is screened again |
| Component is unreachable | Host treats the vendor as not cleared |

### Prompt injection

Vendors write much of the evidence, so they can try to steer the result. TypeSafe [says Jev does not treat its input as hostile](https://docs.typesafe.ai/model-jaggedness.md); assume the same of every model until tested. `TEXT_INSTRUCTS` will catch some attempts but is not a defence on its own. The real protection is structural:

- A pass always needs confirmation from a source the vendor does not control (R7).
- Models have no tools and cannot write to the database.
- Vendor text goes only in the content being judged, never in the question.
- Automatic passes are limited to low-tier vendors, and the pack caps their spend.

### Privacy

- Match individual owners and directors against lists inside the component. Do not send their names to a decision model.
- Remove bank details and personal identifiers before any model call.
- Approve each provider’s data terms before using real vendor data: retention, training use, location and processing agreement.
- Use a self-hosted model where vendor data cannot leave the organisation.

### Audit record

Each screening must be explainable without calling the model again, even after that model is retired. Store the evidence hash and location, question version, provider, model version, calibration profile, full probabilities, pack and policy versions, reason codes and reviewer.

The retention period is set per tenant. The record is append-only until then.

## Evaluation and rollout

The measure that matters most is the false-pass rate: vendors that should have been stopped but were passed.

### Test design

Compare four versions on the same labelled vendors, tuned so each sends the same share to review:

1. Rules and lists only
2. Rules plus the decision model
3. Rules plus an LLM answering the same questions
4. The full design, with the cross-read

Run version 2 once per candidate model, each with its own thresholds. If no model beats version 1, a decision model is not worth adding. If version 4 does not beat version 2, drop the cross-read.

Public leaderboards are a way to pick candidates, not a winner. A [December review](https://datarootlabs.com/blog/jev-alternatives) found three of them ranking the models differently.

| Measure | What it shows | Gate for automatic passes |
| --- | --- | --- |
| False-pass rate | Risky vendors let through | 0 in at least 300 risky cases |
| Review rate | Reviewer workload | Agreed with the compliance owner |
| Calibration by question | Whether 0.9 means about 90% | Checked per probability band |
| Order sensitivity | Answers that change when options are reversed | Reported per question |
| Injection success rate | Passes gained by hostile text | 0 on the attack set |
| Split-evidence misses | Risk visible only across documents | Reported; compares versions 2 and 4 |

Zero misses in 300 cases still allows a true rate of up to about 1%, at 95% confidence. A stricter claim needs more cases.

Keep tuning cases and final test cases separate, split by vendor. Build the risky set from past rejections, public enforcement cases and written scenarios, and report results for real and synthetic cases separately. Test each language and each screening pack you plan to use.

Every adapter must pass the same tests: identical answers from equivalent responses, refusals, missing options, bad totals and unexpected versions. These run offline on saved responses. Live model tests run separately.

### Rollout

1. **Core.** Rules, sanctions lists, registry checks, review queue and clearance API. This is useful without any model.
2. **Shadow.** Add two decision models side by side. Record outcomes while people decide as they do now.
3. **Assist.** Reviewers see the outcome, reasons and evidence. Every vendor still gets a human decision.
4. **Automatic passes.** Low-tier vendors only, after every gate is met. A person rechecks a random 10% each month.

Return to assist mode if a recheck finds a wrong pass, or when the model, a question or the policy changes. Recalibrate before resuming.

When a host first enforces clearance, every vendor without a screening is stopped. Screen or manually approve active vendors before that date.

## Cost and open decisions

Decision-model cost is about one cent per vendor or less, so price should not drive the choice of model. LLM reading and reviewer time cost far more.

The estimate assumes 73 requests per vendor: 8 documents, 20 articles, 40 questionnaire answers and 5 list matches. That is about 137,000 input tokens.

| Model | Price per million input tokens | Cost per vendor | Cost for 10,000 vendors |
| --- | --- | --- | --- |
| Jev | $0.042 | $0.006 | $58 |
| OpenAI Decisions | $0.10 | $0.014 | $137 |
| Gemini Decision 2 | $0.10 | $0.014 | $137 |
| Self-hosted | None | Server cost | Server cost |

Token counts differ slightly between models, so treat these as estimates. At an assumed $2 per million input tokens, the LLM extraction and cross-read steps would add about $0.32 per vendor before output.

For a few hundred vendors screened once a year, an LLM could answer all the questions at little extra cost. A decision model earns its place with continuous news monitoring, large vendor counts or a need for per-answer probabilities. Test version 3 settles this for your volumes.

### Starting models

Build two adapters first: Jev’s format and OpenAI’s. They are the most different, so together they prove the interface. Jev’s adapter also reaches [self-hosted models](https://github.com/ollaya-dev/ollaya), and Gemini needs only small changes to it.

Check the licence of any open-weight model. Some restrict commercial use or set a revenue limit.

The weaknesses that shaped this design were measured on Jev 1.13 and 23 similar configurations. Retest them on each candidate.

### Decisions needed

- [ ] **First screening pack:** which industry, and what are its required documents and risk tiers?
- [ ] **Sanctions lists:** which apply? This spec assumes Canada, US, EU and UN.
- [ ] **Compliance owner:** who approves reviews and calibration profiles, and how quickly?
- [ ] **Data location:** can vendor documents go to an outside provider?
- [ ] **Retention:** how long must screening records be kept? Confirm with counsel.
- [ ] **Data sources:** which registry, ownership and news providers will be used?

### Sources

- TypeSafe: [confidence](https://docs.typesafe.ai/confidence.md), [limitations](https://docs.typesafe.ai/model-jaggedness.md), [models and price](https://docs.typesafe.ai/models.md)
- [OpenAI: Decisions guide](https://developers.openai.com/api/docs/guides/decisions.md)
- [Google: Decisions API](https://aistudio.google.com/docs/decisions-api)
- [What Can’t Jev Decide?](https://arxiv.org/pdf/2610.24929)
- [XDecideBench: confidence across languages](https://arxiv.org/pdf/2611.01370)
- [Torys: Canada clarifies application of sanctions laws](https://www.torys.com/our-latest-thinking/publications/2026/11/canada-clarifies-application-of-sanctions-laws)
- [DataRoot Labs: Jev alternatives and prices](https://datarootlabs.com/blog/jev-alternatives)
- [Ollaya: self-hosted server](https://github.com/ollaya-dev/ollaya)
