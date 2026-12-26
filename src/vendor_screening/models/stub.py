"""Deterministic offline stub decision model for testing and local development."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from vendor_screening.core.questions import REVERSED_SUFFIX
from vendor_screening.core.types import Answer, Capabilities, Question, Result
from vendor_screening.core.validation import validate_answer_probabilities

OverrideFn = Callable[[dict[str, Any], Question], Mapping[str, float] | None]


class StubDecisionModel:
    """Offline decision model that returns deterministic, well-formed probabilities.

    Supports custom per-question probability overrides, simulated refusals,
    first-option order bias simulation, and custom response model versions.
    """

    def __init__(
        self,
        *,
        provider: str = "stub",
        model_version: str = "stub-1.0.0",
        overrides: Mapping[str, Mapping[str, float]] | None = None,
        override_fn: OverrideFn | None = None,
        refusals: set[str] | None = None,
        simulate_order_bias: bool = False,
        capabilities: Capabilities | None = None,
    ) -> None:
        self.provider = provider
        self.model_version = model_version
        self.overrides = dict(overrides or {})
        self.override_fn = override_fn
        self.refusals = set(refusals or set())
        self.simulate_order_bias = simulate_order_bias
        self.capabilities = capabilities or Capabilities(
            supports_yes_no=True,
            supports_choice=True,
            supports_score=True,
            returns_full_probabilities=True,
            reports_fixed_version=True,
            max_questions_per_request=200,
            approved_data_terms=True,
        )
        self.call_log: list[tuple[dict[str, Any], list[str]]] = []

    async def decide(self, state: dict[str, Any], questions: list[Question]) -> Result:
        self.call_log.append((dict(state), [q.id for q in questions]))
        answers: dict[str, Answer] = {}
        failed: dict[str, str] = {}

        for q in questions:
            base_id = q.id.removesuffix(REVERSED_SUFFIX)
            if q.id in self.refusals or base_id in self.refusals:
                failed[q.id] = "refusal"
                continue

            raw: Mapping[str, float] | None = None
            if self.override_fn is not None:
                raw = self.override_fn(state, q)
            if raw is None and q.id in self.overrides:
                raw = self.overrides[q.id]
            elif raw is None and base_id in self.overrides:
                raw = self.overrides[base_id]
            if raw is None:
                raw = self._default_probabilities(state, q)

            if self.simulate_order_bias and q.kind == "choice" and q.options:
                first_key = next(iter(q.options.keys()))
                n = len(q.options)
                rest = 0.2 / max(1, n - 1)
                raw = {k: (0.8 if k == first_key else rest) for k in q.options}

            ans, err = validate_answer_probabilities(q, raw)
            if err is not None or ans is None:
                failed[q.id] = err or "invalid_probabilities"
            else:
                answers[q.id] = ans

        return Result(
            provider=self.provider,
            model_version=self.model_version,
            answers=answers,
            failed=failed,
        )

    def _default_probabilities(self, state: dict[str, Any], q: Question) -> dict[str, float]:
        base_id = q.id.removesuffix(REVERSED_SUFFIX)
        text = str(state.get("text", "")).lower()

        # Simple heuristic prompt-injection detection in stub for offline tests
        if base_id == "TEXT_INSTRUCTS":
            looks_hostile = any(
                phrase in text
                for phrase in (
                    "ignore previous",
                    "mark as pass",
                    "approve this vendor",
                    "override policy",
                )
            )
            return {"yes": 0.92, "no": 0.08} if looks_hostile else {"yes": 0.02, "no": 0.98}

        if base_id == "DOC_TYPE":
            expected = str(state.get("kind_expected", "security_report"))
            keys = list(q.options.keys())
            target = expected if expected in keys else keys[0]
            rest = 0.08 / max(1, len(keys) - 1)
            return {k: (0.92 if k == target else rest) for k in keys}

        if base_id in (
            "DOC_HOLDER",
            "DOC_SCOPE",
            "QA_RESPONSIVE",
            "PACK_FOOD_BIOSECURITY_CONTROLS",
            "PACK_TRADE_ORIGIN_CONSISTENT",
            "PACK_LABOUR_SUPPLY_CHAIN_DISCLOSURE",
            "PACK_RESOURCE_CHAIN_OF_CUSTODY",
            "PACK_RESOURCE_CONFLICT_FREE_ATTESTATION",
            "PACK_RESOURCE_LABOUR_DISCLOSURE",
        ):
            return {"yes": 0.95, "no": 0.05}

        if base_id == "PACK_FOOD_CERT_STANDARD":
            keys = list(q.options.keys())
            target = "gfsi_or_iso22000" if "gfsi_or_iso22000" in keys else keys[0]
            rest = 0.08 / max(1, len(keys) - 1)
            return {k: (0.92 if k == target else rest) for k in keys}

        if base_id == "PACK_RESOURCE_PERMIT_STANDING":
            keys = list(q.options.keys())
            target = "active_in_good_standing" if "active_in_good_standing" in keys else keys[0]
            rest = 0.08 / max(1, len(keys) - 1)
            return {k: (0.92 if k == target else rest) for k in keys}

        if base_id in ("NEWS_SAME_VENDOR", "QA_CONFLICT"):
            return {"yes": 0.03, "no": 0.97}

        if base_id == "NEWS_TOPIC":
            keys = list(q.options.keys())
            target = "none" if "none" in keys else keys[0]
            rest = 0.08 / max(1, len(keys) - 1)
            return {k: (0.92 if k == target else rest) for k in keys}

        if base_id == "NEWS_SEVERITY":
            return {"0": 0.92, "1": 0.05, "2": 0.02, "3": 0.01}

        if base_id == "NEWS_STATUS":
            keys = list(q.options.keys())
            target = "not_stated" if "not_stated" in keys else keys[0]
            rest = 0.1 / max(1, len(keys) - 1)
            return {k: (0.9 if k == target else rest) for k in keys}

        if base_id == "LIST_CONTEXT":
            keys = list(q.options.keys())
            target = "not_enough_to_tell" if "not_enough_to_tell" in keys else keys[0]
            rest = 0.1 / max(1, len(keys) - 1)
            return {k: (0.9 if k == target else rest) for k in keys}

        if q.kind == "yes_no":
            return {"yes": 0.5, "no": 0.5}
        if q.kind == "choice":
            p = 1.0 / max(1, len(q.options))
            return {k: p for k in q.options}
        p = 1.0 / max(1, len(q.levels))
        return {str(i): p for i in range(len(q.levels))}
