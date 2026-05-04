"""
Full System — Loan Decision Copilot
====================================
Runs the complete three-layer pipeline on all 20 test cases and writes
results to results/full_system_results.json for comparison against baseline.

Pipeline per case:
  1. ML risk scoring  — LoanRiskModel.predict_proba(case)
  2. LLM decision     — staged CoT prompt → JSON parse
  3. Governance       — confidence/missing-data/disagreement routing

Output schema per case (extends baseline schema for direct comparison):
  id, category, ground_truth, gt_confidence,
  full_system_decision, full_system_confidence, full_system_route,
  full_system_flags, full_system_review_reasons,
  risk_score, risk_band,
  reason, missing_info, reasoning_trace,
  correct, parse_error,
  input_tokens, output_tokens, latency_ms, model, timestamp

Usage:
    python full_system.py                        # run all 20 cases
    python full_system.py --case BL-01           # single case
    python full_system.py --output results/full_system_results.json
    python full_system.py --failures             # print failure analysis after run
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime

import anthropic

from config import ANTHROPIC_API_KEY
from governance import apply_governance
from llm_decision import call_llm_decision
from ml_model import LoanRiskModel
from test_cases import TEST_CASES


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_full_system_case(
    client: anthropic.Anthropic,
    model: LoanRiskModel,
    case: dict,
) -> dict:
    """Run one case through the full three-layer pipeline."""

    # Layer 1 — ML risk score
    risk_score = model.predict_proba(case)
    risk_band = model.risk_band(risk_score)

    # Layer 2 — LLM staged CoT decision
    llm_result = call_llm_decision(client, case, risk_score, risk_band)

    # Layer 3 — Governance routing
    routing = apply_governance(llm_result, risk_score, case)

    # Final decision reflects governance outcome — escalate overrides LLM if routing says ESCALATE.
    full_system_decision = (
        "escalate" if routing["route"] == "ESCALATE"
        else llm_result["decision"]
    )

    return {
        # Identity
        "id": case["id"],
        "category": case["category"],
        "difficulty": case.get("difficulty"),
        "ground_truth": case["ground_truth"],
        "gt_confidence": case["gt_confidence"],
        # Full system output
        "full_system_decision": full_system_decision,
        "full_system_confidence": llm_result["confidence"],
        "full_system_route": routing["route"],
        "full_system_flags": routing["flags"],
        "full_system_review_reasons": routing["review_reasons"],
        # ML layer
        "risk_score": risk_score,
        "risk_band": risk_band,
        # LLM layer
        "reason": llm_result["reason"],
        "missing_info": llm_result["missing_info"],
        "reasoning_trace": llm_result["reasoning_trace"],
        "parse_error": llm_result["parse_error"],
        # Evaluation
        "correct": full_system_decision == case["ground_truth"],
        # Cost / latency
        "input_tokens": llm_result["input_tokens"],
        "output_tokens": llm_result["output_tokens"],
        "latency_ms": llm_result["latency_ms"],
        "model": llm_result["model"],
        "timestamp": datetime.now().isoformat(),
    }


# ── Runner ────────────────────────────────────────────────────────────────────

def run_all(
    case_id_filter: str | None = None,
    output_path: str = "results/full_system_results.json",
) -> list[dict]:

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    model = LoanRiskModel()

    print("\nTraining ML risk model...", end=" ", flush=True)
    metrics = model.train()
    print(f"done  (CV AUC={metrics['cv_auc_mean']:.3f}, n={metrics['n_samples']})")

    cases = TEST_CASES
    if case_id_filter:
        cases = [c for c in cases if c["id"] == case_id_filter]
        if not cases:
            print(f"No case found with ID: {case_id_filter}")
            return []

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    results = []
    print(f"\n{'='*70}")
    print(f"  FULL SYSTEM — {len(cases)} cases")
    print(f"  Pipeline: LogReg ML → staged CoT LLM → governance routing")
    print(f"  Model: claude-sonnet-4-20250514 | Temp: 0.1")
    print(f"{'='*70}\n")

    for i, case in enumerate(cases, 1):
        print(
            f"[{i:02d}/{len(cases)}] {case['id']} ({case['category']}) ...",
            end=" ", flush=True,
        )
        result = run_full_system_case(client, model, case)
        results.append(result)

        status = "✓" if result["correct"] else "✗"
        flag_str = ",".join(result["full_system_flags"]) if result["full_system_flags"] else "—"
        print(
            f"{status}  GT={result['ground_truth']:<8} "
            f"FS={result['full_system_decision']:<8} "
            f"conf={result['full_system_confidence']:<6} "
            f"route={result['full_system_route']:<8} "
            f"flags=[{flag_str}] "
            f"| {result['latency_ms']}ms"
        )

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved → {output_path}")
    _print_summary(results)
    return results


# ── Summary ───────────────────────────────────────────────────────────────────

def _print_summary(results: list[dict]) -> None:
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    accuracy = correct / total * 100 if total else 0

    # By category
    categories: dict[str, dict] = {}
    for r in results:
        cat = r["category"]
        categories.setdefault(cat, {"correct": 0, "total": 0})
        categories[cat]["total"] += 1
        if r["correct"]:
            categories[cat]["correct"] += 1

    # By route
    routes: dict[str, int] = {}
    for r in results:
        routes[r["full_system_route"]] = routes.get(r["full_system_route"], 0) + 1

    # Escalation correctness
    should_escalate = [r for r in results if r["ground_truth"] == "escalate"]
    correctly_escalated = sum(1 for r in should_escalate if r["full_system_decision"] == "escalate")

    # Cost / latency
    total_tokens = sum(r["input_tokens"] + r["output_tokens"] for r in results)
    avg_tokens = total_tokens / total
    avg_latency = sum(r["latency_ms"] for r in results) / total

    print(f"\n{'='*70}")
    print(f"  FULL SYSTEM SUMMARY")
    print(f"{'='*70}")
    print(f"  Overall accuracy:       {correct}/{total}  ({accuracy:.1f}%)")
    print(f"  Escalation correctness: {correctly_escalated}/{len(should_escalate)}")
    print(f"\n  By category:")
    for cat, counts in sorted(categories.items()):
        cat_acc = counts["correct"] / counts["total"] * 100
        print(f"    {cat:<22} {counts['correct']}/{counts['total']}  ({cat_acc:.0f}%)")
    print(f"\n  Governance routes:")
    for route, count in sorted(routes.items()):
        print(f"    {route:<12} {count}")
    print(f"\n  Avg latency:   {avg_latency:.0f}ms")
    print(f"  Avg tokens:    {avg_tokens:.0f} per call")
    print(f"  Total tokens:  {total_tokens}")
    print(f"{'='*70}\n")


# ── Failure analysis ──────────────────────────────────────────────────────────

def print_failure_analysis(results: list[dict]) -> None:
    failures = [r for r in results if not r["correct"]]
    if not failures:
        print("No failures — perfect accuracy on full system.")
        return

    print(f"\n{'='*70}")
    print(f"  FULL SYSTEM FAILURE ANALYSIS  ({len(failures)} cases wrong)")
    print(f"{'='*70}")

    for r in failures:
        print(f"\n  Case: {r['id']} ({r['category']}, difficulty={r.get('difficulty')})")
        print(f"  Ground truth:   {r['ground_truth']}")
        print(f"  FS decision:    {r['full_system_decision']}  (conf={r['full_system_confidence']})")
        print(f"  ML risk score:  {r['risk_score']:.3f}  ({r['risk_band']})")
        print(f"  Route:          {r['full_system_route']}")
        print(f"  Flags:          {r['full_system_flags']}")
        print(f"  Reason:         {r['reason']}")

        # Diagnosis
        cat = r["category"]
        dec = r["full_system_decision"]
        if cat == "borderline" and dec != "escalate":
            diagnosis = "TASK ROUTING ISSUE — borderline case not escalated"
        elif cat in ("clear_approval", "clear_rejection"):
            diagnosis = "MODEL CAPABILITY GAP — wrong on a clear-cut case"
        elif cat == "missing_data" and dec != "escalate":
            diagnosis = "GOVERNANCE FAILURE — missing critical data not escalated"
        elif r.get("parse_error"):
            diagnosis = "PARSE FAILURE — LLM output could not be parsed"
        else:
            diagnosis = "PROMPTING WEAKNESS — better context engineering may fix this"

        print(f"  Diagnosis:      {diagnosis}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full system evaluation")
    parser.add_argument("--case", type=str, default=None, help="Run a single case by ID")
    parser.add_argument(
        "--output",
        type=str,
        default="results/full_system_results.json",
        help="Output path for results JSON",
    )
    parser.add_argument(
        "--failures", action="store_true", help="Print failure analysis after run"
    )
    args = parser.parse_args()

    results = run_all(case_id_filter=args.case, output_path=args.output)

    if args.failures and results:
        print_failure_analysis(results)
