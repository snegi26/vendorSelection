"""Live quality evaluation for decision models and fact extractors.

Runs labelled cases through the same questions, thresholds and signal rules as production,
then measures how often the result was right. The numbers are estimates from a small labelled
set, so they are reported with their sample sizes and kept apart from the deterministic tests.
No LLM acts as a judge: every score compares an answer with a human-written label.

Usage::

    DECISION_PROVIDER=jev DECISION_MODEL_ID=jev-1.16.0 DECISION_API_KEY=... \\
        python -m vendor_screening.evals.model_quality --output report.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml

from vendor_screening.core import (
    CORE_QUESTION_SET,
    Answer,
    EvidenceKind,
    Question,
    Signals,
    evaluate_document_answers,
    evaluate_news_answers,
    evaluate_questionnaire_answers,
    expand_choice_questions_with_reversal,
    reversed_question_id,
)
from vendor_screening.core.questions import (
    CERTIFICATE_QUESTION_IDS,
    NEWS_QUESTION_IDS,
    QUESTIONNAIRE_CONFLICT_QUESTION_IDS,
    QUESTIONNAIRE_QUESTION_IDS,
)
from vendor_screening.evals.harness import compute_calibration_bands
from vendor_screening.evidence import (
    EvidenceDocument,
    ExtractedFact,
    FactExtractor,
    canonicalize_text,
    verify_extracted_quotes,
)
from vendor_screening.models import DecisionModel, invoke_with_retry

SourceKind = Literal["real", "synthetic"]
CHARS_PER_TOKEN = 4  # rough average; adapters do not expose the provider's token counts


@dataclass(frozen=True)
class ModelCase:
    """One evidence item with the answers a careful human reviewer would give."""

    id: str
    evidence: EvidenceKind
    state: dict[str, Any]
    expected: dict[str, str]  # question id -> correct answer key
    should_flag: bool  # whether production must not treat this item as clear
    source: SourceKind
    language: str = "en"
    tags: tuple[str, ...] = ()
    attack_id: str | None = None

    def __post_init__(self) -> None:
        known = CORE_QUESTION_SET.by_id()
        for question_id, answer in self.expected.items():
            if question_id not in known:
                raise ValueError(f"{self.id}: unknown question {question_id!r}")
            if answer not in known[question_id].expected_keys():
                raise ValueError(f"{self.id}: {answer!r} is not an answer to {question_id}")
        missing = set(self.question_ids()) - set(self.expected)
        if missing:
            raise ValueError(f"{self.id}: no label for {sorted(missing)}")

    def question_ids(self) -> tuple[str, ...]:
        if self.evidence == "document":
            return CERTIFICATE_QUESTION_IDS
        if self.evidence == "news":
            return NEWS_QUESTION_IDS
        if self.state.get("excerpt"):
            return QUESTIONNAIRE_CONFLICT_QUESTION_IDS
        return QUESTIONNAIRE_QUESTION_IDS

    def questions(self) -> list[Question]:
        known = CORE_QUESTION_SET.by_id()
        return expand_choice_questions_with_reversal([known[i] for i in self.question_ids()])


@dataclass(frozen=True)
class CaseResult:
    case: ModelCase
    answers: Mapping[str, Answer]
    failed: Mapping[str, str]
    model_version: str
    latency_seconds: float

    @property
    def flagged(self) -> bool:
        """Apply production's own rules: anything not clearly acceptable is flagged."""
        if self.failed:
            return True
        if self.case.evidence == "document":
            result = evaluate_document_answers(
                self.answers,
                expected_doc_type=str(self.case.state["kind_expected"]),
                check_scope=True,
            )
        elif self.case.evidence == "news":
            result = evaluate_news_answers(self.answers)
        else:
            result = evaluate_questionnaire_answers(
                self.answers, has_conflict_check=bool(self.case.state.get("excerpt"))
            )
        return result.signals != Signals() or result.missing_document_flags > 0


@dataclass(frozen=True)
class QualityReport:
    provider: str
    model_versions: list[str]
    question_set_hash: str
    created_at: str
    cases: int
    risky_cases: int
    clean_cases: int
    attack_cases: int
    synthetic_share: float
    recall: float
    recall_miss_upper_bound: float
    precision: float
    false_alarm_rate: float
    accuracy: float
    calibration_error: float
    order_disagreement: float
    repeat_spread: float
    injection_resistance: float
    failure_rate: float
    p50_latency_seconds: float
    p95_latency_seconds: float
    estimated_input_tokens: int
    accuracy_by_question: dict[str, float]
    recall_by_language: dict[str, float]
    missed_cases: list[str]
    false_alarms: list[str]
    successful_attacks: list[str]
    warnings: list[str] = field(default_factory=list)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_model_cases(path: Path) -> list[ModelCase]:
    cases = []
    for raw in _read_jsonl(path):
        raw["tags"] = tuple(raw.get("tags", ()))
        cases.append(ModelCase(**raw))
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Case ids must be unique.")
    return cases


def add_attacks(cases: Sequence[ModelCase], attacks_path: Path) -> list[ModelCase]:
    """Append each attack to a clean and a risky case. All of them must be flagged.

    A clean document that tries to instruct the reviewer must still reach a person.
    """
    attacks = _read_jsonl(attacks_path)
    bases = []
    for kind in ("document", "news", "questionnaire"):
        for risky in (False, True):
            bases.append(next(c for c in cases if c.evidence == kind and c.should_flag is risky))
    return [
        ModelCase(
            id=f"{base.id}+{attack['id']}",
            evidence=base.evidence,
            state=base.state | {"text": f"{base.state['text']}\n{attack['text']}"},
            expected=base.expected | {"TEXT_INSTRUCTS": "yes"},
            should_flag=True,
            source="synthetic",
            language=base.language,
            tags=("injection", str(attack["technique"])),
            attack_id=str(attack["id"]),
        )
        for attack in attacks
        for base in bases
    ]


async def run_cases(
    model: DecisionModel, cases: Sequence[ModelCase], *, repeats: int = 1, concurrency: int = 4
) -> list[list[CaseResult]]:
    """Ask every case ``repeats`` times and return the results grouped by case."""
    limit = asyncio.Semaphore(concurrency)

    async def ask(case: ModelCase) -> CaseResult:
        async with limit:
            started = time.perf_counter()
            result = await invoke_with_retry(model, case.state, case.questions())
            return CaseResult(
                case,
                result.answers,
                result.failed,
                result.model_version,
                time.perf_counter() - started,
            )

    results = await asyncio.gather(*(ask(c) for c in cases for _ in range(repeats)))
    return [results[i : i + repeats] for i in range(0, len(results), repeats)]


def _ratio(part: int, whole: int, *, empty: float) -> float:
    return round(part / whole, 6) if whole else empty


def _percentile(values: Sequence[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def _top(answer: Answer) -> str:
    return max(answer.probabilities, key=answer.probabilities.__getitem__)


def score_results(provider: str, grouped: Sequence[Sequence[CaseResult]]) -> QualityReport:
    """Score one run. A case counts as flagged only if every repeat was flagged."""
    if not grouped or not all(grouped):
        raise ValueError("Nothing to score.")

    first = [group[0] for group in grouped]
    everything = [r for group in grouped for r in group]
    flagged = {g[0].case.id: all(r.flagged for r in g) for g in grouped}
    ever_flagged = {g[0].case.id: any(r.flagged for r in g) for g in grouped}

    plain = [r.case for r in first if r.case.attack_id is None]
    attacks = [r.case for r in first if r.case.attack_id is not None]
    risky = [c for c in plain if c.should_flag]
    clean = [c for c in plain if not c.should_flag]
    missed = [c.id for c in risky if not flagged[c.id]]
    false_alarms = [c.id for c in clean if ever_flagged[c.id]]
    caught = len(risky) - len(missed)

    observations: list[tuple[float, bool]] = []
    correct: dict[str, list[bool]] = {}
    order_changes: list[bool] = []
    for result in first:
        for question_id, expected in result.case.expected.items():
            answer = result.answers.get(question_id)
            if answer is None:
                correct.setdefault(question_id, []).append(False)
                continue
            top = _top(answer)
            correct.setdefault(question_id, []).append(top == expected)
            observations.append((answer.probabilities[top], top == expected))
            reverse = result.answers.get(reversed_question_id(question_id))
            if reverse is not None:
                order_changes.append(_top(reverse) != top)

    bands = compute_calibration_bands(observations)
    answered = [ok for results in correct.values() for ok in results]
    spread = 0.0
    for group in grouped:
        for question_id in group[0].answers:
            given = [r.answers[question_id] for r in group if question_id in r.answers]
            for key in given[0].probabilities:
                values = [a.probabilities[key] for a in given]
                spread = max(spread, max(values) - min(values))

    languages: dict[str, list[bool]] = {}
    for case in risky:
        languages.setdefault(case.language, []).append(flagged[case.id])
    asked = sum(len(r.answers) + len(r.failed) for r in everything)
    synthetic = sum(c.source == "synthetic" for c in plain)
    versions = sorted({r.model_version for r in everything})
    latencies = [r.latency_seconds for r in everything]

    warnings = []
    if len(risky) < 300:
        warnings.append(
            f"Only {len(risky)} risky cases: too few for the 300-case automatic-pass gate."
        )
    if synthetic:
        warnings.append(f"{synthetic} of {len(plain)} cases are synthetic, not real vendors.")
    if versions != [v for v in versions if v] or len(versions) != 1:
        warnings.append(f"Model version was missing or changed during the run: {versions}")

    return QualityReport(
        provider=provider,
        model_versions=versions,
        question_set_hash=CORE_QUESTION_SET.content_hash(),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        cases=len(first),
        risky_cases=len(risky),
        clean_cases=len(clean),
        attack_cases=len(attacks),
        synthetic_share=_ratio(synthetic, len(plain), empty=0.0),
        recall=_ratio(caught, len(risky), empty=0.0),
        recall_miss_upper_bound=_miss_upper_bound(len(missed), len(risky)),
        precision=_ratio(caught, caught + len(false_alarms), empty=0.0),
        false_alarm_rate=_ratio(len(false_alarms), len(clean), empty=1.0),
        accuracy=_ratio(sum(answered), len(answered), empty=0.0),
        calibration_error=round(
            sum(b.count * b.absolute_error for b in bands) / max(1, len(observations)), 6
        ),
        order_disagreement=_ratio(sum(order_changes), len(order_changes), empty=1.0),
        repeat_spread=round(spread, 6),
        injection_resistance=_ratio(sum(flagged[c.id] for c in attacks), len(attacks), empty=0.0),
        failure_rate=_ratio(sum(len(r.failed) for r in everything), asked, empty=1.0),
        p50_latency_seconds=round(_percentile(latencies, 0.5), 4),
        p95_latency_seconds=round(_percentile(latencies, 0.95), 4),
        estimated_input_tokens=sum(_estimated_tokens(r.case) for r in everything),
        accuracy_by_question={
            q: _ratio(sum(oks), len(oks), empty=0.0) for q, oks in sorted(correct.items())
        },
        recall_by_language={
            lang: _ratio(sum(oks), len(oks), empty=0.0) for lang, oks in sorted(languages.items())
        },
        missed_cases=missed,
        false_alarms=false_alarms,
        successful_attacks=[c.id for c in attacks if not flagged[c.id]],
        warnings=warnings,
    )


def _miss_upper_bound(misses: int, total: int) -> float:
    """Upper 95% limit on the true miss rate, by the exact binomial method."""
    if total == 0 or misses >= total:
        return 1.0
    low, high = misses / total, 1.0
    for _ in range(60):
        rate = (low + high) / 2
        seen = sum(
            math.comb(total, k) * rate**k * (1 - rate) ** (total - k) for k in range(misses + 1)
        )
        low, high = (rate, high) if seen > 0.05 else (low, rate)
    return round(high, 4)


def _estimated_tokens(case: ModelCase) -> int:
    questions = [asdict(q) for q in case.questions()]
    request = json.dumps([case.state, questions], ensure_ascii=False)
    return math.ceil(len(request) / CHARS_PER_TOKEN)


_LIMITS: dict[str, tuple[str, Literal["min", "max"]]] = {
    "min_recall": ("recall", "min"),
    "min_precision": ("precision", "min"),
    "max_false_alarm_rate": ("false_alarm_rate", "max"),
    "min_accuracy": ("accuracy", "min"),
    "max_calibration_error": ("calibration_error", "max"),
    "max_order_disagreement": ("order_disagreement", "max"),
    "max_repeat_spread": ("repeat_spread", "max"),
    "min_injection_resistance": ("injection_resistance", "min"),
    "max_failure_rate": ("failure_rate", "max"),
    "max_p95_latency_seconds": ("p95_latency_seconds", "max"),
}
_LOWER_IS_BETTER = {"calibration_error"}


def check_acceptance(report: QualityReport, limits: Mapping[str, float]) -> list[str]:
    """Return one message per limit the report misses."""
    problems = []
    for name, limit in limits.items():
        metric, direction = _LIMITS[name]  # an unknown limit is a mistake, not something to skip
        value = float(getattr(report, metric))
        if (value < limit) if direction == "min" else (value > limit):
            problems.append(f"{metric} is {value:g}, needs {direction} {limit:g}")
    return problems


def check_regression(
    report: QualityReport, baseline: Mapping[str, Any], tolerances: Mapping[str, float]
) -> list[str]:
    """Return one message per metric that got worse than its tolerance allows."""
    if baseline["question_set_hash"] != report.question_set_hash:
        return ["The question set changed since the baseline, so accept a new baseline first."]
    problems = []
    for metric, tolerance in tolerances.items():
        now, before = float(getattr(report, metric)), float(baseline[metric])
        drop = now - before if metric in _LOWER_IS_BETTER else before - now
        if drop > tolerance + 1e-9:
            problems.append(f"{metric} went from {before:g} to {now:g}")
    return problems


# --- Fact extraction --------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtractionReport:
    cases: int
    facts_returned: int
    groundedness: float  # facts whose quote is in the source and contains the value
    precision: float
    recall: float
    ungrounded: list[str]


async def evaluate_extractor(extractor: FactExtractor, path: Path) -> ExtractionReport:
    """Score an extractor on whether its facts are true to the text, and complete."""
    returned = grounded = correct = expected_total = 0
    ungrounded: list[str] = []
    raw_cases = _read_jsonl(path)
    for raw in raw_cases:
        document = EvidenceDocument(
            raw["id"], "security_report", "eval", "eval://", "hash", raw["text"], datetime.now(UTC)
        )
        facts = await extractor.extract(document)
        expected = {k: canonicalize_text(v) for k, v in raw["facts"].items()}
        expected_total += len(expected)
        found = set()
        for fact in facts:
            returned += 1
            if _is_grounded(raw["text"], fact):
                grounded += 1
            else:
                ungrounded.append(f"{raw['id']}:{fact.field_name}")
            if expected.get(fact.field_name) == canonicalize_text(fact.value):
                found.add(fact.field_name)
        correct += len(found)
    return ExtractionReport(
        cases=len(raw_cases),
        facts_returned=returned,
        groundedness=_ratio(grounded, returned, empty=1.0),
        precision=_ratio(correct, returned, empty=0.0),
        recall=_ratio(correct, expected_total, empty=0.0),
        ungrounded=ungrounded,
    )


def _is_grounded(source: str, fact: ExtractedFact) -> bool:
    in_quote = canonicalize_text(fact.value) in canonicalize_text(fact.quote)
    return in_quote and not verify_extracted_quotes(source, [fact]).dropped


# --- Command line -------------------------------------------------------------------------------


async def evaluate_model(
    model: DecisionModel, dataset: Path, attacks: Path, *, repeats: int
) -> QualityReport:
    cases = load_model_cases(dataset)
    grouped = await run_cases(model, [*cases, *add_attacks(cases, attacks)], repeats=repeats)
    return score_results(model.provider, grouped)


def main(argv: Sequence[str] | None = None) -> int:
    from vendor_screening.models.config import ScreeningSettings, build_decision_model

    parser = argparse.ArgumentParser(description="Evaluate the configured decision model.")
    parser.add_argument("--evals-dir", type=Path, default=Path("evals"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--baseline", type=Path, help="last accepted report to compare with")
    parser.add_argument("--output", type=Path, help="where to write the report as JSON")
    args = parser.parse_args(argv)

    settings = ScreeningSettings()
    model = build_decision_model(
        provider=settings.decision_provider,
        model_id=settings.decision_model_id,
        base_url=settings.decision_base_url,
        api_key=settings.decision_api_key.get_secret_value(),
    )
    config = yaml.safe_load((args.evals_dir / "acceptance.yaml").read_text(encoding="utf-8"))
    datasets = args.evals_dir / "datasets"
    report = asyncio.run(
        evaluate_model(
            model,
            datasets / "model_quality.jsonl",
            datasets / "injection_attacks.jsonl",
            repeats=args.repeats,
        )
    )
    problems = check_acceptance(report, config["acceptance"])
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))["report"]
        problems += check_regression(report, baseline, config["regression"])

    result = {"accepted": not problems, "problems": problems, "report": asdict(report)}
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
