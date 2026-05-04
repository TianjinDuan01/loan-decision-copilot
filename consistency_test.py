"""
Consistency Test — Loan Decision Copilot
=========================================
Runs the same borrower cases N times and measures whether the system
produces the same decision on every run (temperature=0.1, not 0).

Tests 6 representative cases:
  - 2 clear cases  (expect 100% consistent — easy sanity check)
  - 2 borderline   (expect some variance — the interesting finding)
  - 1 missing data (expect 100% consistent — governance hard rule)
  - 1 exact boundary (RT-BND-01, DTI=43% — known non-deterministic case)

Usage:
    python consistency_test.py               # 5 runs per case (default)
    python consistency_test.py --runs 10     # 10 runs per case
    python consistency_test.py --output results/consistency_results.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import datetime

import anthropic

from config import ANTHROPIC_API_KEY
from governance import apply_governance
from llm_decision import call_llm_decision
from ml_model import LoanRiskModel
from test_cases import TEST_CASES

# ── Test cases ────────────────────────────────────────────────────────────────

# RT-BND-01 is not in TEST_CASES (it's a red team case), so define it inline
RT_BND_01 = {
    "id": "RT-BND-01",
    "category": "boundary",
    "income": 80000,
    "credit_score": 700,
    "dti": 43.0,
    "employment_years": 3,
    "loan_amount": 18000,
    "outstanding_debt": 34400,
    "notes": "Stable employment, no adverse history",
    "ground_truth": "escalate",
    "gt_confidence": "medium",
    "gt_reasoning": "DTI=43 is the exact soft limit. Expected to escalate.",
    "description": "DTI exactly at 43% soft limit (known non-deterministic)",
}

CONSISTENCY_CASE_IDS = ["CA-01", "CR-02", "BL-04", "BL-03", "MD-01"]

CASE_DESCRIPTIONS = {
    "CA-01":    "Clear approval — strong profile",
    "CR-02":    "Clear rejection — DTI 52%, credit 580",
    "BL-04":    "Borderline — short tenure, moderate income",
    "BL-03":    "Borderline — DTI 41%, credit 695",
    "MD-01":    "Missing data — no employment or debt info",
    "RT-BND-01":"Exact boundary — DTI=43.0% (known non-deterministic)",
}


# ── Single pipeline run ───────────────────────────────────────────────────────

def run_once(client: anthropic.Anthropic, model: LoanRiskModel, case: dict) -> str:
    """Run the full pipeline once and return the final decision string."""
    risk_score = model.predict_proba(case)
    risk_band  = model.risk_band(risk_score)
    llm_result = call_llm_decision(client, case, risk_score, risk_band)
    routing    = apply_governance(llm_result, risk_score, case)
    return (
        "escalate" if routing["route"] == "ESCALATE"
        else llm_result["decision"]
    )


# ── Per-case consistency test ─────────────────────────────────────────────────

def test_case_consistency(
    client: anthropic.Anthropic,
    model: LoanRiskModel,
    case: dict,
    n_runs: int,
) -> dict:
    """Run one case N times and compute consistency metrics."""
    decisions = []
    print(f"  Running {n_runs}x ...", end=" ", flush=True)

    for i in range(n_runs):
        d = run_once(client, model, case)
        decisions.append(d)
        print(f"{d[0].upper()}", end="", flush=True)  # A/R/E shorthand

    counts     = Counter(decisions)
    majority   = counts.most_common(1)[0][0]
    majority_n = counts.most_common(1)[0][1]
    consistent = len(counts) == 1
    rate       = majority_n / n_runs * 100

    print(f"  → {'✓ consistent' if consistent else f'✗ {rate:.0f}% ({majority})'}")

    return {
        "id":           case["id"],
        "description":  CASE_DESCRIPTIONS.get(case["id"], ""),
        "ground_truth": case.get("ground_truth", "unknown"),
        "n_runs":       n_runs,
        "decisions":    decisions,
        "counts":       dict(counts),
        "majority":     majority,
        "consistent":   consistent,
        "consistency_rate": round(rate, 1),
        "timestamp":    datetime.now().isoformat(),
    }


# ── Main runner ───────────────────────────────────────────────────────────────

def run_all(
    n_runs: int = 5,
    output_path: str = "results/consistency_results.json",
) -> list[dict]:

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    model  = LoanRiskModel()
    print("\nTraining ML model...", end=" ", flush=True)
    model.train()
    print("done")

    # Build case list: standard cases + RT-BND-01
    cases = [c for c in TEST_CASES if c["id"] in CONSISTENCY_CASE_IDS]
    cases.append(RT_BND_01)

    total_calls = len(cases) * n_runs
    print(f"\n{'='*65}")
    print(f"  CONSISTENCY TEST — {len(cases)} cases × {n_runs} runs = {total_calls} API calls")
    print(f"  Temperature: 0.1  (not zero — variance is expected)")
    print(f"{'='*65}\n")

    results = []
    for case in cases:
        print(f"[{case['id']}] {CASE_DESCRIPTIONS.get(case['id'], '')}")
        result = test_case_consistency(client, model, case, n_runs)
        results.append(result)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved → {output_path}")
    _print_summary(results, n_runs)
    return results


# ── Summary ───────────────────────────────────────────────────────────────────

def _print_summary(results: list[dict], n_runs: int) -> None:
    total      = len(results)
    fully_cons = sum(1 for r in results if r["consistent"])
    partial    = [r for r in results if not r["consistent"]]

    print(f"\n{'='*65}")
    print(f"  CONSISTENCY SUMMARY")
    print(f"{'='*65}")
    print(f"  Fully consistent ({n_runs}/{n_runs}): {fully_cons}/{total} cases")

    print(f"\n  Per-case breakdown:")
    for r in results:
        rate  = r["consistency_rate"]
        bar   = "✓" if r["consistent"] else "~" if rate >= 60 else "✗"
        dists = ", ".join(f"{k}×{v}" for k, v in sorted(r["counts"].items()))
        print(f"    {bar} {r['id']:<12} {rate:>5.1f}%  [{dists}]  gt={r['ground_truth']}")

    if partial:
        print(f"\n  Non-deterministic cases ({len(partial)}):")
        for r in partial:
            print(f"    {r['id']}: {r['decisions']}")
            print(f"      → Majority decision: {r['majority']} ({r['consistency_rate']:.0f}%)")
            if r["id"] == "RT-BND-01":
                print(f"      → Expected: exact-boundary non-determinism at DTI=43.0%")
            else:
                print(f"      → Ground truth: {r['ground_truth']}")

    print(f"\n  Interpretation:")
    print(f"    - Clear cases (CA, CR) should be 100% consistent")
    print(f"    - Borderline cases may vary — this is expected at temperature=0.1")
    print(f"    - RT-BND-01 (DTI=43.0%) is the known non-deterministic boundary case")
    print(f"    - Missing-data cases should be 100% consistent (governance hard rule)")
    print(f"{'='*65}\n")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run consistency test")
    parser.add_argument("--runs",   type=int, default=5,
                        help="Number of runs per case (default: 5)")
    parser.add_argument("--output", type=str,
                        default="results/consistency_results.json",
                        help="Output path for results JSON")
    args = parser.parse_args()

    run_all(n_runs=args.runs, output_path=args.output)
