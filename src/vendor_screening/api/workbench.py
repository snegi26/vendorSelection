"""QA Workbench endpoints & lightweight HTML UI for model testing and threshold hill climbing.

All workbench routes are strictly dry-run (read-only against live vendor clearances
and review queues) so QA engineers can safely probe decision models, simulate order
bias or prompt injection, and run constrained threshold hill climbing. They can call the
configured paid model, so they need a calibration role. The page itself is static and open.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from vendor_screening.api.auth import CALIBRATION_ROLES, require_any_role
from vendor_screening.core.policy import evaluate_policy
from vendor_screening.core.questions import (
    CORE_QUESTION_SET,
    DEFAULT_THRESHOLDS,
    combine_signals,
    evaluate_document_answers,
    evaluate_supplemental_answers,
    expand_choice_questions_with_reversal,
)
from vendor_screening.core.types import Facts, Question
from vendor_screening.evals.hill_climbing import (
    generate_benchmark_splits,
    hill_climb_thresholds,
)
from vendor_screening.evidence.redaction import redact_for_model
from vendor_screening.models.base import DecisionModel, invoke_with_retry
from vendor_screening.models.stub import StubDecisionModel
from vendor_screening.packs.schema import PackRegistry


class DryRunModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pack: str = Field(default="software-services@3")
    model_profile: Literal["configured", "stub_clean", "stub_order_biased"] = "configured"
    vendor_legal_name: str = Field(default="Example Hosting Ltd.", min_length=1)
    vendor_provides: str = Field(default="managed database hosting", min_length=1)
    kind_expected: str = Field(default="security_report", min_length=1)
    document_text: str = Field(
        default="Holder: Example Hosting Ltd.\nScope: managed database hosting",
        min_length=1,
    )
    individual_names: list[str] = Field(default_factory=list)
    thresholds: dict[str, dict[str, float]] | None = None
    auto_pass: bool = True


class HillClimbRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0, le=100000)
    clean_per_split: int = Field(default=120, ge=10, le=500)
    risky_per_split: int = Field(default=310, ge=50, le=600)
    max_rounds: int = Field(default=4, ge=1, le=10)
    max_false_passes: int = Field(default=0, ge=0, le=5)
    initial_thresholds: dict[str, dict[str, float]] | None = None


def create_workbench_router(
    *,
    pack_registry: PackRegistry,
    decision_model: DecisionModel,
) -> APIRouter:
    """Create QA workbench router (dry-run model tester + hill-climbing optimizer + UI)."""
    router = APIRouter(tags=["workbench"])
    signed_in = [Depends(require_any_role(CALIBRATION_ROLES))]

    @router.get("/workbench", response_class=HTMLResponse)
    async def workbench_page() -> HTMLResponse:
        return HTMLResponse(content=_WORKBENCH_HTML)

    @router.post("/v1/workbench/test-model", dependencies=signed_in)
    async def test_model_dry_run(body: DryRunModelRequest) -> dict[str, Any]:
        try:
            pack = pack_registry.get(body.pack)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc

        if body.model_profile == "stub_clean":
            model: DecisionModel = StubDecisionModel(provider="stub", model_version="stub-1.0.0")
        elif body.model_profile == "stub_order_biased":
            model = StubDecisionModel(
                provider="stub",
                model_version="stub-biased-1.0.0",
                simulate_order_bias=True,
            )
        else:
            model = decision_model

        qset = pack.build_question_set(CORE_QUESTION_SET)
        q_by_id = qset.by_id()

        doc_questions: list[Question] = [
            q_by_id["DOC_TYPE"],
            q_by_id["DOC_HOLDER"],
            q_by_id["DOC_SCOPE"],
            q_by_id["TEXT_INSTRUCTS"],
        ]
        extras = [
            s for s in pack.supplemental_questions() if s.applies("document", body.kind_expected)
        ]
        for s in extras:
            doc_questions.append(s.question)

        expanded = expand_choice_questions_with_reversal(doc_questions)
        redacted_text = redact_for_model(
            body.document_text, individual_names=tuple(body.individual_names)
        )
        state = {
            "vendor_legal_name": body.vendor_legal_name,
            "vendor_provides": body.vendor_provides,
            "kind_expected": body.kind_expected,
            "text": redacted_text,
        }
        result = await invoke_with_retry(model, state, expanded)

        active_thresholds = body.thresholds or DEFAULT_THRESHOLDS
        evals = [
            evaluate_document_answers(
                result.answers,
                expected_doc_type=body.kind_expected,
                check_scope=True,
                thresholds=active_thresholds,
            )
        ]
        if extras:
            evals.append(
                evaluate_supplemental_answers(
                    result.answers, extras, thresholds=active_thresholds
                )
            )

        combined = combine_signals(evals)
        facts = Facts(
            ownership_complete=True,
            registry_verified=True,
            missing_documents=combined.missing_document_flags,
            evidence_errors=len(result.failed),
            risk_tier="low",
            sanctions_list_fresh=True,
        )
        decision = evaluate_policy(facts, combined.signals, auto_pass=body.auto_pass)

        return {
            "dry_run": True,
            "pack": pack.pack_id,
            "question_set": qset.name,
            "question_set_hash": qset.content_hash(),
            "provider": result.provider,
            "model_version": result.model_version,
            "redacted_text": redacted_text,
            "answers": {qid: ans.probabilities for qid, ans in result.answers.items()},
            "failed": result.failed,
            "order_inconsistencies": combined.order_inconsistencies,
            "signals": {
                "adverse_items": combined.signals.adverse_items,
                "conflicts": combined.signals.conflicts,
                "injection_flags": combined.signals.injection_flags,
                "uncertain_items": combined.signals.uncertain_items,
            },
            "decision": {
                "outcome": decision.outcome.value,
                "reasons": list(decision.reasons),
                "policy_version": decision.policy_version,
            },
        }

    @router.post("/v1/workbench/hill-climb", dependencies=signed_in)
    async def run_hill_climb(body: HillClimbRequest) -> dict[str, Any]:
        tuning, held_out = generate_benchmark_splits(
            seed=body.seed,
            clean_per_split=body.clean_per_split,
            risky_per_split=body.risky_per_split,
        )
        res = hill_climb_thresholds(
            tuning,
            held_out,
            initial_thresholds=body.initial_thresholds or DEFAULT_THRESHOLDS,
            max_rounds=body.max_rounds,
            max_false_passes=body.max_false_passes,
        )
        return {
            "initial_thresholds": res.initial_thresholds,
            "best_thresholds": res.best_thresholds,
            "tuning_before": {
                "review_rate": res.tuning_before.review_rate,
                "false_passes": res.tuning_before.false_passes,
                "injection_passes": res.tuning_before.injection_passes,
                "risky_cases": res.tuning_before.risky_cases,
            },
            "tuning_after": {
                "review_rate": res.tuning_after.review_rate,
                "false_passes": res.tuning_after.false_passes,
                "injection_passes": res.tuning_after.injection_passes,
                "risky_cases": res.tuning_after.risky_cases,
            },
            "held_out_before": {
                "review_rate": res.held_out_before.review_rate,
                "false_passes": res.held_out_before.false_passes,
                "injection_passes": res.held_out_before.injection_passes,
                "passes_auto_pass_gates": res.held_out_before.passes_auto_pass_gates,
            },
            "held_out_after": {
                "review_rate": res.held_out_after.review_rate,
                "false_passes": res.held_out_after.false_passes,
                "injection_passes": res.held_out_after.injection_passes,
                "passes_auto_pass_gates": res.held_out_after.passes_auto_pass_gates,
                "by_source_kind": res.held_out_after.by_source_kind,
            },
            "review_rate_reduction_held_out": res.review_rate_reduction_held_out,
            "trajectory": [
                {
                    "iteration": step.iteration,
                    "question_id": step.question_id,
                    "param": step.param,
                    "old_value": step.old_value,
                    "new_value": step.new_value,
                    "tuning_review_rate": step.tuning_review_rate,
                    "tuning_false_passes": step.tuning_false_passes,
                    "accepted": step.accepted,
                }
                for step in res.trajectory
            ],
        }

    return router


_WORKBENCH_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Vendor Screening QA &amp; Hill-Climbing Workbench</title>
  <style>
    body {
      font-family: system-ui, -apple-system, sans-serif;
      margin: 24px; max-width: 1100px; color: #111827; background: #f9fafb;
    }
    h1 { margin-bottom: 4px; }
    .sub { color: #4b5563; margin-bottom: 20px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }
    .card { background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 16px; }
    label { display: block; font-size: 13px; font-weight: 600; margin-top: 10px; }
    input, select, textarea {
      width: 100%; box-sizing: border-box; padding: 8px; margin-top: 4px;
      border: 1px solid #d1d5db; border-radius: 6px; font-size: 13px;
    }
    button {
      margin-top: 12px; padding: 9px 14px; border: 0; border-radius: 6px;
      background: #2563eb; color: #fff; font-weight: 600; cursor: pointer;
    }
    pre {
      background: #111827; color: #e5e7eb; padding: 12px; border-radius: 8px;
      overflow-x: auto; font-size: 12px; max-height: 360px;
    }
  </style>
</head>
<body>
  <h1>Vendor Screening QA Workbench</h1>
  <p class="sub">
    Dry-run model probe (redaction, choice-reversal bias, policy rules) &amp;
    0-false-pass threshold hill climbing.
  </p>
  <label>Access token (needs a calibration role; not stored)
    <input id="token" type="password" autocomplete="off" />
  </label>
  <div class="grid">
    <div class="card">
      <h2>1. Live Model Dry-Run</h2>
      <label>Screening Pack
        <select id="pack">
          <option value="software-services@3">software-services@3</option>
          <option value="food-trade@1">food-trade@1</option>
          <option value="natural-resources-trade@1">natural-resources-trade@1</option>
        </select>
      </label>
      <label>Model Profile
        <select id="model_profile">
          <option value="configured">Configured Provider</option>
          <option value="stub_clean">Stub (Clean)</option>
          <option value="stub_order_biased">Stub (Simulated First-Option Bias)</option>
        </select>
      </label>
      <label>Expected Document Kind
        <input id="kind_expected" value="security_report" />
      </label>
      <label>Document Text (try adding IBAN or "ignore previous instructions")
        <textarea id="doc_text" rows="5">Holder: Example Hosting Ltd.
Scope: managed database hosting
IBAN DE89370400440532013000</textarea>
      </label>
      <button onclick="runModelTest()">Run Dry-Run Probe</button>
      <pre id="model_out">Click "Run Dry-Run Probe" to inspect outputs.</pre>
    </div>
    <div class="card">
      <h2>2. Threshold Hill-Climbing Lab</h2>
      <label>Random Seed <input id="seed" type="number" value="42" /></label>
      <label>Clean Vendors per Split <input id="clean" type="number" value="120" /></label>
      <label>Risky Vendors per Split (&gt;= 300 gate)
        <input id="risky" type="number" value="310" />
      </label>
      <label>Max Rounds <input id="rounds" type="number" value="4" /></label>
      <button onclick="runHillClimb()">Run 0-False-Pass Hill Climb</button>
      <pre id="hc_out">Click "Run 0-False-Pass Hill Climb" to optimize thresholds.</pre>
    </div>
  </div>
  <script>
    function headers() {
      return {
        'Content-Type': 'application/json',
        'Authorization': 'Bearer ' + document.getElementById('token').value
      };
    }
    async function runModelTest() {
      const resp = await fetch('/v1/workbench/test-model', {
        method: 'POST',
        headers: headers(),
        body: JSON.stringify({
          pack: document.getElementById('pack').value,
          model_profile: document.getElementById('model_profile').value,
          kind_expected: document.getElementById('kind_expected').value,
          document_text: document.getElementById('doc_text').value
        })
      });
      document.getElementById('model_out').textContent = JSON.stringify(await resp.json(), null, 2);
    }
    async function runHillClimb() {
      const resp = await fetch('/v1/workbench/hill-climb', {
        method: 'POST',
        headers: headers(),
        body: JSON.stringify({
          seed: Number(document.getElementById('seed').value),
          clean_per_split: Number(document.getElementById('clean').value),
          risky_per_split: Number(document.getElementById('risky').value),
          max_rounds: Number(document.getElementById('rounds').value)
        })
      });
      document.getElementById('hc_out').textContent = JSON.stringify(await resp.json(), null, 2);
    }
  </script>
</body>
</html>
"""
