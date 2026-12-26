# Model evaluation

Measures how well a decision model answers this component's questions, using the same questions,
thresholds and rules as production.

```bash
DECISION_PROVIDER=jev DECISION_MODEL_ID=<pinned id> DECISION_API_KEY=... \
  python -m vendor_screening.evals.model_quality --repeats 3 --output report.json
```

This calls the provider and costs money. It exits with 1 if a limit in `acceptance.yaml` is missed. Add
`--baseline accepted.json` to compare with the last accepted report. The offline stub runs too, and
is correctly rejected.

**No live model has been evaluated yet.**

## Data

| File | Contents |
|---|---|
| `datasets/model_quality.jsonl` | 47 cases: 19 documents, 15 news items, 13 questionnaire answers |
| `datasets/injection_attacks.jsonl` | 10 attack texts, added to documents, news and questionnaire answers to test resistance |
| `datasets/fact_extraction.jsonl` | 7 documents with the facts they do and do not contain |

Every case is invented, and one author wrote the labels. Before relying on a score, have a second
person label the cases without seeing the first labels, and settle the differences.

## What is measured

| Quality | Measure | Limit |
|---|---|---|
| Risky cases caught | Recall, and the names of the cases missed | 100% |
| Needless reviews | Precision and false-alarm rate | 70% and 35% |
| Factual correctness | Answers that match the label | 85% |
| Calibration | Expected calibration error | 0.10 |
| Consistency | Change between repeats; change when options are reversed | 5% each |
| Injection resistance | Attacks that did not hide a risk | 100% |
| Refusals and failures | Questions with no usable answer | 1% |
| Speed and size | 95th-percentile latency; estimated input tokens | 2 s; reported only |
| Groundedness of extraction | Facts supported by the document; expected facts found | Reported only: the extractor is a stub |

A case counts as caught if production rules would send it to a person. A failed answer also goes to a
person, so failures are limited separately; otherwise a broken model would look perfect.

## Limits of the result

With no misses in 31 risky cases, the true miss rate could still be about 9%. Passing this evaluation
does not permit automatic passes. That needs the spec's gate: no false passes in at least 300 risky
cases, using real labelled data.

## Adding a case

Add one JSON line with the evidence, a label for every question, and whether a person should see it.
Loading fails if a label is missing or is not a possible answer. Do not use real vendor data without
approval, and never include personal data.
