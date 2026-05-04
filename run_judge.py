"""
Model-as-Judge Runner — Loan Decision Copilot
=============================================
Runs the model-as-judge on full system results and produces
a structured evaluation report.

Two modes:
  spot    — judge 5 hand-picked cases (default); fast, good for validation
  full    — judge all 20 cases; use for evaluation appendix

Usage:
    python run_judge.py                          # spot check (5 cases)
    python run_judge.py --mode full              # all 20 cases
    python run_judge.py --mode full --case BL-04 # single case
    python run_judge.py --mode full --output results/judge_full.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import anthropic

from config import ANTHROPIC_API_KEY
from judge_prompt import DIMENSIONS, run_judge
from test_cases import TEST_CASES

# ── Default paths ─────────────────────────────────────────────────────────────

FS_RESULTS_PATH  = "results/full_system_results.json"
SPOT_OUTPUT_PATH = "results/judge_spot_check.json"
FULL_OUTPUT_PATH = "results/judge_full.json"

# 5 representative cases covering all five categories + known failure
SPOT_CHECK_IDS = ["CA-01", "CR-02", "BL-04", "MD-01", "EC-01"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_fs_results(path: str) -> dict[str, dict]:
    if not os.path.exists(path):
        print(f"[!] Full system results not found at {path}")
        print("    Run full_system.py first.")
        sys.exit(1)
    with open(path) as f:
        return {r["id"]: r for r in json.load(f)}


def _print_case_result(judge: dict) -> None:
    scores = {d: judge[d]["score"] for d in DIMENSIONS}
    passed = judge["overall"]["pass"]
    status = "PASS" if passed else "FAIL"

    print(
        f"  {status}  "
        f"DA={scores['decision_accuracy']} "
        f"EA={scores['explanation_accuracy']} "
        f"CO={scores['completeness']} "
        f"AC={scores['actionability']} "
        f"| {judge['latency_ms']}ms"
    )
    if not passed:
        for issue in judge["overall"]["blocking_issues"]:
            print(f"       blocked by: {issue}")


def _print_summary(results: list[dict]) -> None:
    total    = len(results)
    passed_n = sum(1 for r in results if r["overall"]["pass"])

    avg_scores = {
        d: round(sum(r[d]["score"] for r in results) / total, 2)
        for d in DIMENSIONS
    }

    # By category
    categories: dict[str, dict] = {}
    for r in results:
        cat = r["category"]
        categories.setdefault(cat, {"pass": 0, "total": 0})
        categories[cat]["total"] += 1
        if r["overall"]["pass"]:
            categories[cat]["pass"] += 1

    # Failures
    failures = [r for r in results if not r["overall"]["pass"]]
    low_da   = sum(1 for r in failures if r["decision_accuracy"]["score"] <= 2)

    # Cost
    total_tokens = sum(r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in results)
    avg_latency  = sum(r.get("latency_ms", 0) for r in results) / total

    print(f"\n{'='*65}")
    print(f"  JUDGE SUMMARY")
    print(f"{'='*65}")
    print(f"  Pass rate:   {passed_n}/{total}  ({passed_n/total*100:.0f}%)")
    print(f"\n  Avg scores:")
    print(f"    Decision Accuracy:    {avg_scores['decision_accuracy']}")
    print(f"    Explanation Accuracy: {avg_scores['explanation_accuracy']}")
    print(f"    Completeness:         {avg_scores['completeness']}")
    print(f"    Actionability:        {avg_scores['actionability']}")
    print(f"\n  By category:")
    for cat, counts in sorted(categories.items()):
        pct = counts["pass"] / counts["total"] * 100
        print(f"    {cat:<22} {counts['pass']}/{counts['total']}  ({pct:.0f}%)")
    if failures:
        print(f"\n  Failures:    {len(failures)}  (low DA: {low_da})")
        for r in failures:
            issues = "; ".join(r["overall"]["blocking_issues"])
            print(f"    {r['case_id']}: {issues}")
    print(f"\n  Avg latency: {avg_latency:.0f}ms")
    print(f"  Total tokens: {total_tokens}")
    print(f"{'='*65}\n")


# ── Runner ────────────────────────────────────────────────────────────────────

def run(
    mode: str = "spot",
    case_id_filter: str | None = None,
    output_path: str | None = None,
) -> list[dict]:

    fs_results = load_fs_results(FS_RESULTS_PATH)
    client     = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # Determine which cases to judge
    if case_id_filter:
        cases = [c for c in TEST_CASES if c["id"] == case_id_filter]
        if not cases:
            print(f"No case found with ID: {case_id_filter}")
            sys.exit(1)
    elif mode == "spot":
        cases = [c for c in TEST_CASES if c["id"] in SPOT_CHECK_IDS]
    else:
        cases = TEST_CASES

    if output_path is None:
        output_path = SPOT_OUTPUT_PATH if mode == "spot" else FULL_OUTPUT_PATH

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  MODEL-AS-JUDGE — {mode} mode  ({len(cases)} cases)")
    print(f"  Temperature: 0.0  (deterministic)")
    print(f"{'='*65}\n")

    results = []
    for i, case in enumerate(cases, 1):
        fs_result = fs_results.get(case["id"])
        if not fs_result:
            print(f"  [!] {case['id']} not in full system results — skipping")
            continue

        print(
            f"[{i:02d}/{len(cases)}] {case['id']} ({case['category']}) ...",
            end=" ", flush=True,
        )
        judge = run_judge(client, case, fs_result)
        results.append(judge)
        _print_case_result(judge)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {output_path}")

    _print_summary(results)
    return results


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run model-as-judge evaluation")
    parser.add_argument(
        "--mode", choices=["spot", "full"], default="spot",
        help="spot = 5 hand-picked cases (default); full = all 20 cases",
    )
    parser.add_argument(
        "--case", type=str, default=None,
        help="Judge a single case by ID (e.g. BL-04)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Override default output path",
    )
    args = parser.parse_args()

    run(mode=args.mode, case_id_filter=args.case, output_path=args.output)
