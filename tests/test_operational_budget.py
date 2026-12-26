"""Model calls and request sizes per screening: the drivers of cost and latency."""

from __future__ import annotations

import asyncio
from typing import Any

from support import ScreeningCase, make_article, make_document, run_screening
from vendor_screening.core import CORE_QUESTION_SET, Question, Result, largest_request_size
from vendor_screening.evidence import QuestionnaireItem
from vendor_screening.models import StubDecisionModel

# The volume the design spec costs a screening on: 8 documents, 20 articles, 40 answers.
TYPICAL = {
    "documents": [make_document(kind="insurance_certificate")] * 7 + [make_document()],
    "news": [make_article(evidence_id=f"n-{i}") for i in range(20)],
    "questionnaire": [QuestionnaireItem(f"q-{i}", "Question?", "Answer.") for i in range(40)],
}


async def test_one_model_call_per_evidence_item() -> None:
    model = StubDecisionModel()
    await run_screening(ScreeningCase(model=model, **TYPICAL))
    assert len(model.call_log) == 8 + 20 + 40


async def test_no_request_is_larger_than_calibration_assumes() -> None:
    model = StubDecisionModel()
    await run_screening(ScreeningCase(model=model, **TYPICAL))
    assert max(len(ids) for _, ids in model.call_log) == largest_request_size(CORE_QUESTION_SET)


async def test_only_needed_text_is_sent() -> None:
    model = StubDecisionModel()
    documents = [make_document("ALPHA"), make_document("BRAVO", kind="insurance_certificate")]
    await run_screening(ScreeningCase(model=model, documents=documents))
    assert [("ALPHA" in str(s), "BRAVO" in str(s)) for s, _ in model.call_log] == [
        (True, False),
        (False, True),
    ]


async def test_model_calls_run_one_at_a_time() -> None:
    """Characterises today's behaviour: latency grows with every evidence item.

    At 0.25 s a call, the typical screening above waits about 17 seconds for the model.
    """
    running = peak = 0

    class Slow(StubDecisionModel):
        async def decide(self, state: dict[str, Any], questions: list[Question]) -> Result:
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0)
            running -= 1
            return await super().decide(state, questions)

    await run_screening(ScreeningCase(model=Slow(), news=TYPICAL["news"]))
    assert peak == 1


async def test_concurrent_screenings_do_not_share_state() -> None:
    results = await asyncio.gather(
        *(run_screening(ScreeningCase(calibrated=bool(i % 2)), key=str(i)) for i in range(50))
    )
    assert [r.auto_pass_enabled for r in results] == [bool(i % 2) for i in range(50)]
