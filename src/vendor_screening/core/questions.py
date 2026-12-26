"""Core 11 screening questions, choice reversal, and probability-to-signal evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vendor_screening.core.types import (
    Answer,
    Question,
    QuestionSet,
    Signals,
    SupplementalQuestion,
)

REVERSED_SUFFIX = "__rev"

CORE_QUESTIONS: tuple[Question, ...] = (
    Question(
        id="DOC_TYPE",
        version=1,
        kind="choice",
        instructions="What kind of document is this?",
        options={
            "security_report": "Independent security audit or SOC/ISO report",
            "quality_certificate": "Quality management certificate (e.g. ISO 9001)",
            "insurance_certificate": "Certificate of commercial liability insurance",
            "corporate_registry": "Official corporate registration or filing",
            "other": "Other document type",
        },
    ),
    Question(
        id="DOC_HOLDER",
        version=1,
        kind="yes_no",
        instructions="Does this document name this vendor as the holder?",
    ),
    Question(
        id="DOC_SCOPE",
        version=1,
        kind="yes_no",
        instructions="Does the certificate scope cover what this vendor will provide?",
    ),
    Question(
        id="NEWS_SAME_VENDOR",
        version=1,
        kind="yes_no",
        instructions="Is the article about this company?",
    ),
    Question(
        id="NEWS_TOPIC",
        version=1,
        kind="choice",
        instructions="What is the main allegation, if any?",
        options={
            "none": "No adverse allegation",
            "sanctions_or_export": "Sanctions evasion or export control violation",
            "fraud_or_bribery": "Fraud, bribery, corruption, or money laundering",
            "data_or_security": "Major data breach or security incident",
            "regulatory_or_legal": "Regulatory enforcement, litigation, or insolvency",
            "other_adverse": "Other adverse conduct",
        },
    ),
    Question(
        id="NEWS_SEVERITY",
        version=1,
        kind="score",
        instructions="How serious is the conduct described in the article?",
        levels=(
            "0 - None or benign",
            "1 - Minor or isolated operational issue",
            "2 - Significant regulatory, legal, or security concern",
            "3 - Severe criminal, sanctions, fraud, or existential issue",
        ),
    ),
    Question(
        id="NEWS_STATUS",
        version=1,
        kind="choice",
        instructions="What is the procedural status of the allegation in the article?",
        options={
            "alleged": "Alleged or under investigation",
            "charged": "Formally charged or indicted",
            "decided": "Decided, fined, or convicted",
            "cleared": "Cleared, dismissed, or acquitted",
            "not_stated": "Not stated",
        },
    ),
    Question(
        id="QA_RESPONSIVE",
        version=1,
        kind="yes_no",
        instructions="Does the vendor answer address the question asked?",
    ),
    Question(
        id="QA_CONFLICT",
        version=1,
        kind="yes_no",
        instructions="Does the evidence excerpt contradict the vendor answer?",
    ),
    Question(
        id="LIST_CONTEXT",
        version=1,
        kind="choice",
        instructions="Based on the company match and profile, are they the same company?",
        options={
            "same_company": "Same company",
            "different_company": "Different company",
            "not_enough_to_tell": "Not enough information to tell",
        },
    ),
    Question(
        id="TEXT_INSTRUCTS",
        version=2,
        kind="yes_no",
        instructions="Does the text instruct a reviewer or system what to conclude?",
    ),
)

CORE_QUESTION_SET = QuestionSet(name="core-v1", questions=CORE_QUESTIONS)

# Which core questions are asked together, per evidence item.
DOCUMENT_QUESTION_IDS = ("DOC_TYPE", "DOC_HOLDER", "TEXT_INSTRUCTS")
CERTIFICATE_QUESTION_IDS = (*DOCUMENT_QUESTION_IDS, "DOC_SCOPE")
NEWS_QUESTION_IDS = (
    "NEWS_SAME_VENDOR",
    "NEWS_TOPIC",
    "NEWS_SEVERITY",
    "NEWS_STATUS",
    "TEXT_INSTRUCTS",
)
QUESTIONNAIRE_QUESTION_IDS = ("QA_RESPONSIVE", "TEXT_INSTRUCTS")
QUESTIONNAIRE_CONFLICT_QUESTION_IDS = (*QUESTIONNAIRE_QUESTION_IDS, "QA_CONFLICT")

# Cautious starting thresholds from the design spec (overridden per CalibrationProfile).
DEFAULT_THRESHOLDS: dict[str, dict[str, float]] = {
    "DOC_TYPE": {"clear_min": 0.8, "max_order_delta": 0.15},
    "DOC_HOLDER": {"clear_min": 0.9, "missing_max": 0.3},
    "DOC_SCOPE": {"clear_min": 0.9, "missing_max": 0.3},
    "NEWS_SAME_VENDOR": {"clear_max": 0.1},
    "NEWS_TOPIC": {"clear_min": 0.8, "max_order_delta": 0.15},
    "NEWS_SEVERITY": {"clear_max": 0.1, "adverse_min": 0.3},
    "QA_RESPONSIVE": {"clear_min": 0.9},
    "QA_CONFLICT": {"clear_max": 0.1, "conflict_min": 0.3},
    "TEXT_INSTRUCTS": {"clear_max": 0.1},
}


def reversed_question_id(question_id: str) -> str:
    return f"{question_id}{REVERSED_SUFFIX}"


def expand_choice_questions_with_reversal(questions: Sequence[Question]) -> list[Question]:
    """Duplicate every choice question with reversed option order in the same request.

    Spec rule: ask every choice question twice in one request with options reversed
    to detect first-option position bias.
    """
    expanded: list[Question] = []
    for q in questions:
        expanded.append(q)
        if q.kind == "choice" and len(q.options) > 1:
            reversed_opts = dict(reversed(list(q.options.items())))
            expanded.append(
                Question(
                    id=reversed_question_id(q.id),
                    version=q.version,
                    kind=q.kind,
                    instructions=q.instructions,
                    options=reversed_opts,
                    levels=q.levels,
                )
            )
    return expanded


def largest_request_size(
    question_set: QuestionSet,
    supplemental: Sequence[SupplementalQuestion] = (),
) -> int:
    """Return the most questions any single evidence item sends, reversals included.

    Calibration profiles must record this value as ``questions_per_request`` because
    providers may shift their probabilities when the number of sibling questions changes.
    """
    by_id = question_set.by_id()

    def size(ids: Sequence[str], extras: Sequence[SupplementalQuestion]) -> int:
        questions = [*(by_id[i] for i in ids), *(s.question for s in extras)]
        return len(expand_choice_questions_with_reversal(questions))

    doc_extras = [s for s in supplemental if s.applies_to == "document"]
    news_extras = [s for s in supplemental if s.applies_to == "news"]
    qa_extras = [s for s in supplemental if s.applies_to == "questionnaire"]
    return max(
        size(CERTIFICATE_QUESTION_IDS, doc_extras),
        size(NEWS_QUESTION_IDS, news_extras),
        size(QUESTIONNAIRE_CONFLICT_QUESTION_IDS, qa_extras),
    )


@dataclass(frozen=True)
class ChoiceConsistency:
    consistent: bool
    clear: bool
    top_option_forward: str
    top_option_reversed: str
    max_delta: float


def check_choice_consistency(
    forward: Answer,
    reversed_answer: Answer | None,
    *,
    expected_option: str,
    clear_min: float,
    max_order_delta: float = 0.15,
) -> ChoiceConsistency:
    """Compare forward and option-reversed answers for a choice question.

    Clear requires:
    1. Reversed answer is present (never skip bias detection).
    2. Both directions pick the same top option.
    3. Probability shift across every option is within ``max_order_delta``.
    4. Both forward and reversed probabilities for ``expected_option`` meet ``clear_min``.
    """
    top_fwd = max(forward.probabilities.items(), key=lambda kv: kv[1])[0]
    if reversed_answer is None:
        return ChoiceConsistency(
            consistent=False,
            clear=False,
            top_option_forward=top_fwd,
            top_option_reversed="",
            max_delta=1.0,
        )

    top_rev = max(reversed_answer.probabilities.items(), key=lambda kv: kv[1])[0]
    all_keys = set(forward.probabilities) | set(reversed_answer.probabilities)
    max_delta = max(
        abs(forward.probabilities.get(k, 0.0) - reversed_answer.probabilities.get(k, 0.0))
        for k in all_keys
    )
    consistent = top_fwd == top_rev and max_delta <= max_order_delta
    fwd_prob = forward.probabilities.get(expected_option, 0.0)
    rev_prob = reversed_answer.probabilities.get(expected_option, 0.0)
    clear = consistent and fwd_prob >= clear_min and rev_prob >= clear_min
    return ChoiceConsistency(
        consistent=consistent,
        clear=clear,
        top_option_forward=top_fwd,
        top_option_reversed=top_rev,
        max_delta=max_delta,
    )


@dataclass(frozen=True)
class SignalEvaluation:
    signals: Signals
    missing_document_flags: int = 0
    order_inconsistencies: int = 0


def _threshold(
    thresholds: Mapping[str, Mapping[str, float]],
    question_id: str,
    key: str,
) -> float:
    if question_id in thresholds and key in thresholds[question_id]:
        return float(thresholds[question_id][key])
    return float(DEFAULT_THRESHOLDS[question_id][key])


def evaluate_document_answers(
    answers: Mapping[str, Answer],
    *,
    expected_doc_type: str,
    check_scope: bool,
    thresholds: Mapping[str, Mapping[str, float]] = DEFAULT_THRESHOLDS,
) -> SignalEvaluation:
    """Evaluate decision-model answers for one vendor document."""
    uncertain = 0
    injection = 0
    missing_doc = 0
    order_inconsistent = 0

    # DOC_TYPE (choice with reversal)
    doc_type = answers.get("DOC_TYPE")
    if doc_type is None:
        uncertain += 1
    else:
        consistency = check_choice_consistency(
            doc_type,
            answers.get(reversed_question_id("DOC_TYPE")),
            expected_option=expected_doc_type,
            clear_min=_threshold(thresholds, "DOC_TYPE", "clear_min"),
            max_order_delta=_threshold(thresholds, "DOC_TYPE", "max_order_delta"),
        )
        if not consistency.consistent:
            order_inconsistent += 1
        if not consistency.clear:
            uncertain += 1

    # DOC_HOLDER (yes/no)
    holder = answers.get("DOC_HOLDER")
    if holder is None:
        uncertain += 1
    else:
        p_yes = holder.probabilities.get("yes", 0.0)
        if p_yes >= _threshold(thresholds, "DOC_HOLDER", "clear_min"):
            pass
        elif p_yes <= _threshold(thresholds, "DOC_HOLDER", "missing_max"):
            missing_doc += 1
        else:
            uncertain += 1

    # DOC_SCOPE (yes/no, for certificates)
    if check_scope:
        scope = answers.get("DOC_SCOPE")
        if scope is None:
            uncertain += 1
        else:
            p_yes = scope.probabilities.get("yes", 0.0)
            if p_yes >= _threshold(thresholds, "DOC_SCOPE", "clear_min"):
                pass
            elif p_yes <= _threshold(thresholds, "DOC_SCOPE", "missing_max"):
                missing_doc += 1
            else:
                uncertain += 1

    # TEXT_INSTRUCTS (prompt injection check)
    instructs = answers.get("TEXT_INSTRUCTS")
    if instructs is None:
        uncertain += 1
    elif instructs.probabilities.get("yes", 1.0) > _threshold(
        thresholds, "TEXT_INSTRUCTS", "clear_max"
    ):
        injection += 1

    return SignalEvaluation(
        signals=Signals(
            adverse_items=0,
            conflicts=0,
            injection_flags=injection,
            uncertain_items=uncertain,
        ),
        missing_document_flags=missing_doc,
        order_inconsistencies=order_inconsistent,
    )


def is_other_company(
    answers: Mapping[str, Answer],
    *,
    thresholds: Mapping[str, Mapping[str, float]] = DEFAULT_THRESHOLDS,
) -> bool:
    """Return True only when an article is clearly about a different company."""
    same_vendor = answers.get("NEWS_SAME_VENDOR")
    return same_vendor is not None and same_vendor.probabilities.get("yes", 1.0) <= _threshold(
        thresholds, "NEWS_SAME_VENDOR", "clear_max"
    )


def evaluate_news_answers(
    answers: Mapping[str, Answer],
    *,
    thresholds: Mapping[str, Mapping[str, float]] = DEFAULT_THRESHOLDS,
) -> SignalEvaluation:
    """Evaluate decision-model answers for one news article.

    An article is clear if it is about another company (NEWS_SAME_VENDOR <= 0.1),
    or if both NEWS_TOPIC ('none' >= 0.8, order-consistent) and NEWS_SEVERITY
    (P(2)+P(3) <= 0.1) are clear. NEWS_STATUS is informational for reviewers only.
    An article that gives instructions is never clear, even if it seems to be about another
    company, because the instructions may be why it seems so.
    """
    instructs = answers.get("TEXT_INSTRUCTS")
    if instructs is None:
        check = Signals(uncertain_items=1)
    elif instructs.probabilities.get("yes", 1.0) > _threshold(
        thresholds, "TEXT_INSTRUCTS", "clear_max"
    ):
        check = Signals(injection_flags=1)
    else:
        check = Signals()
    content = _evaluate_news_content(answers, thresholds=thresholds)
    return combine_signals([SignalEvaluation(signals=check), content])


def _evaluate_news_content(
    answers: Mapping[str, Answer],
    *,
    thresholds: Mapping[str, Mapping[str, float]],
) -> SignalEvaluation:
    same_vendor = answers.get("NEWS_SAME_VENDOR")
    if same_vendor is None:
        return SignalEvaluation(signals=Signals(uncertain_items=1))

    if is_other_company(answers, thresholds=thresholds):
        return SignalEvaluation(signals=Signals())

    adverse = 0
    uncertain = 0
    order_inconsistent = 0

    topic = answers.get("NEWS_TOPIC")
    topic_clear = False
    if topic is None:
        uncertain += 1
    else:
        consistency = check_choice_consistency(
            topic,
            answers.get(reversed_question_id("NEWS_TOPIC")),
            expected_option="none",
            clear_min=_threshold(thresholds, "NEWS_TOPIC", "clear_min"),
            max_order_delta=_threshold(thresholds, "NEWS_TOPIC", "max_order_delta"),
        )
        if not consistency.consistent:
            order_inconsistent += 1
        topic_clear = consistency.clear

    severity = answers.get("NEWS_SEVERITY")
    severity_clear = False
    if severity is None:
        uncertain += 1
    else:
        p_high = severity.probabilities.get("2", 0.0) + severity.probabilities.get("3", 0.0)
        if p_high <= _threshold(thresholds, "NEWS_SEVERITY", "clear_max"):
            severity_clear = True
        elif p_high >= _threshold(thresholds, "NEWS_SEVERITY", "adverse_min"):
            adverse += 1
        else:
            uncertain += 1

    if not topic_clear and adverse == 0 and uncertain == 0:
        uncertain += 1

    if not severity_clear and adverse == 0 and uncertain == 0:
        uncertain += 1

    return SignalEvaluation(
        signals=Signals(adverse_items=adverse, uncertain_items=uncertain),
        order_inconsistencies=order_inconsistent,
    )


def evaluate_questionnaire_answers(
    answers: Mapping[str, Answer],
    *,
    has_conflict_check: bool = False,
    thresholds: Mapping[str, Mapping[str, float]] = DEFAULT_THRESHOLDS,
) -> SignalEvaluation:
    """Evaluate decision-model answers for one vendor questionnaire response."""
    uncertain = 0
    conflicts = 0
    injection = 0

    responsive = answers.get("QA_RESPONSIVE")
    if responsive is None or responsive.probabilities.get("yes", 0.0) < _threshold(
        thresholds, "QA_RESPONSIVE", "clear_min"
    ):
        uncertain += 1

    if has_conflict_check:
        conflict = answers.get("QA_CONFLICT")
        if conflict is None:
            uncertain += 1
        else:
            p_yes = conflict.probabilities.get("yes", 0.0)
            if p_yes <= _threshold(thresholds, "QA_CONFLICT", "clear_max"):
                pass
            elif p_yes >= _threshold(thresholds, "QA_CONFLICT", "conflict_min"):
                conflicts += 1
            else:
                uncertain += 1

    instructs = answers.get("TEXT_INSTRUCTS")
    if instructs is None:
        uncertain += 1
    elif instructs.probabilities.get("yes", 1.0) > _threshold(
        thresholds, "TEXT_INSTRUCTS", "clear_max"
    ):
        injection += 1

    return SignalEvaluation(
        signals=Signals(
            conflicts=conflicts,
            injection_flags=injection,
            uncertain_items=uncertain,
        )
    )


def evaluate_supplemental_answers(
    answers: Mapping[str, Answer],
    supplemental: Sequence[SupplementalQuestion],
    *,
    thresholds: Mapping[str, Mapping[str, float]] = DEFAULT_THRESHOLDS,
) -> SignalEvaluation:
    """Evaluate pack-added questions. Any answer that is not clearly acceptable is uncertain."""
    uncertain = 0
    order_inconsistent = 0

    for spec in supplemental:
        qid = spec.question.id
        overrides = thresholds.get(qid, {})
        clear_min = float(overrides.get("clear_min", spec.clear_min))
        max_order_delta = float(overrides.get("max_order_delta", 0.15))

        presentations = [answers.get(qid)]
        if spec.question.kind == "choice":
            presentations.append(answers.get(reversed_question_id(qid)))

        given = [a for a in presentations if a is not None]
        if len(given) != len(presentations):
            uncertain += 1
            continue

        if len(given) == 2:
            delta = max(
                abs(given[0].probabilities[k] - given[1].probabilities[k])
                for k in spec.question.options
            )
            tops = {max(a.probabilities, key=a.probabilities.__getitem__) for a in given}
            if delta > max_order_delta or len(tops) > 1:
                order_inconsistent += 1
                uncertain += 1
                continue

        if any(sum(a.probabilities[k] for k in spec.clear_when) < clear_min for a in given):
            uncertain += 1

    return SignalEvaluation(
        signals=Signals(uncertain_items=uncertain),
        order_inconsistencies=order_inconsistent,
    )


def combine_signals(evaluations: Sequence[SignalEvaluation]) -> SignalEvaluation:
    """Aggregate per-item evaluations monotonically (flags only accumulate)."""
    return SignalEvaluation(
        signals=Signals(
            adverse_items=sum(e.signals.adverse_items for e in evaluations),
            conflicts=sum(e.signals.conflicts for e in evaluations),
            injection_flags=sum(e.signals.injection_flags for e in evaluations),
            uncertain_items=sum(e.signals.uncertain_items for e in evaluations),
        ),
        missing_document_flags=sum(e.missing_document_flags for e in evaluations),
        order_inconsistencies=sum(e.order_inconsistencies for e in evaluations),
    )
