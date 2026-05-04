"""
Secondary Baseline — Loan Decision Copilot
==========================================
Minimal prompt: raw borrower features → LLM → free-text decision.
No ML risk score. No staged chain-of-thought. No structured output.
No governance routing.

This is the "what a practitioner builds first" baseline.
Run it against all test cases, then compare against the full system.

Usage:
    python baseline.py                  # run all 20 cases
    python baseline.py --case CA-01     # run one case by ID
    python baseline.py --output results/baseline_results.json
"""

import argparse
import json
import os
import re
import time
from datetime import datetime

import anthropic

from config import ANTHROPIC_API_KEY, MODEL_NAME, TEMPERATURE
from test_cases import TEST_CASES, format_case_for_prompt


def extract_decision(text: str) -> str:
    text = text.lower()

    if re.search(r"\bescalate\b", text):
        return "escalate"
    if re.search(r"\breject|deny|decline\b", text):
        return "reject"
    if re.search(r"\bapprove\b", text):
        return "approve"
    return "unknown"

# ── Minimal baseline prompt ──────────────────────────────────────────────────
# Intentionally simple: no policy thresholds, no reasoning steps, no JSON schema.
# This is what the baseline IS — do not "improve" it.

BASELINE_SYSTEM_PROMPT = """You are a loan officer assistant. 
Review the borrower information and provide a loan decision: approve, reject, or escalate for human review.
Give a brief reason for your decision."""


def run_baseline_case(client: anthropic.Anthropic, case: dict) -> dict:
    """Run a single test case through the minimal baseline prompt."""
    borrower_text = format_case_for_prompt(case)

    user_message = f"""Please review this loan application and provide your decision.

{borrower_text}

What is your decision? (approve / reject / escalate) and why?"""

    start_time = time.time()

    message = client.messages.create(
        model=MODEL_NAME,
        max_tokens=300,           # Baseline gets fewer tokens — no staged reasoning needed
        temperature=TEMPERATURE,
        system=BASELINE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    latency_ms = round((time.time() - start_time) * 1000)
    response_text = message.content[0].text

    # Parse decision from free-text response (regex-based keyword match)
    parsed_decision = extract_decision(response_text)

    return {
        "id": case["id"],
        "category": case["category"],
        "ground_truth": case["ground_truth"],
        "gt_confidence": case["gt_confidence"],
        "baseline_decision": parsed_decision,
        "baseline_raw_response": response_text,
        "correct": parsed_decision == case["ground_truth"],
        "uncertain": parsed_decision == "unknown",
        "input_tokens": message.usage.input_tokens,
        "output_tokens": message.usage.output_tokens,
        "latency_ms": latency_ms,
        "model": message.model,
        "timestamp": datetime.now().isoformat(),
    }


def run_all_baselines(
    case_id_filter: str | None = None,
    output_path: str = "results/baseline_results.json",
) -> list[dict]:
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    cases = TEST_CASES
    if case_id_filter:
        cases = [c for c in cases if c["id"] == case_id_filter]
        if not cases:
            print(f"No case found with ID: {case_id_filter}")
            return []

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    results = []
    print(f"\n{'='*60}")
    print(f"  SECONDARY BASELINE — {len(cases)} cases")
    print(f"  Model: {MODEL_NAME} | Temp: {TEMPERATURE}")
    print(f"  Prompt: minimal (no CoT, no ML score, no JSON schema)")
    print(f"{'='*60}\n")

    for i, case in enumerate(cases, 1):
        print(f"[{i:02d}/{len(cases)}] {case['id']} ({case['category']}) ...", end=" ", flush=True)
        result = run_baseline_case(client, case)
        results.append(result)

        status = "✓" if result["correct"] else "✗"
        print(
            f"{status}  GT={result['ground_truth']:<8} "
            f"Baseline={result['baseline_decision']:<8} "
            f"| {result['latency_ms']}ms "
            f"| {result['input_tokens']+result['output_tokens']} tok"
        )

    # Save full results
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved → {output_path}")
    _print_summary(results)
    return results


def _print_summary(results: list[dict]) -> None:
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    accuracy = correct / total * 100 if total else 0

    # By category
    categories = {}
    for r in results:
        cat = r["category"]
        categories.setdefault(cat, {"correct": 0, "total": 0})
        categories[cat]["total"] += 1
        if r["correct"]:
            categories[cat]["correct"] += 1

    # Decision distribution
    decisions = {"approve": 0, "reject": 0, "escalate": 0, "unknown": 0}
    for r in results:
        decisions[r["baseline_decision"]] = decisions.get(r["baseline_decision"], 0) + 1

    # Tokens/latency
    avg_latency = sum(r["latency_ms"] for r in results) / total
    total_tokens = sum(r["input_tokens"] + r["output_tokens"] for r in results)
    avg_tokens = total_tokens / total

    print(f"\n{'='*60}")
    print(f"  BASELINE SUMMARY")
    print(f"{'='*60}")
    print(f"  Overall accuracy:  {correct}/{total}  ({accuracy:.1f}%)")
    print(f"\n  By category:")
    for cat, counts in sorted(categories.items()):
        cat_acc = counts["correct"] / counts["total"] * 100
        print(f"    {cat:<20} {counts['correct']}/{counts['total']}  ({cat_acc:.0f}%)")
    print(f"\n  Decision distribution:")
    for d, count in decisions.items():
        if count > 0:
            print(f"    {d:<10} {count}")
    print(f"\n  Avg latency:   {avg_latency:.0f}ms")
    print(f"  Avg tokens:    {avg_tokens:.0f} per call")
    print(f"  Total tokens:  {total_tokens}")
    print(f"{'='*60}\n")


def print_failure_analysis(results: list[dict]) -> None:
    """Print detailed analysis of cases where baseline was wrong."""
    failures = [r for r in results if not r["correct"]]
    if not failures:
        print("No failures — perfect accuracy on baseline.")
        return

    print(f"\n{'='*60}")
    print(f"  FAILURE ANALYSIS  ({len(failures)} cases wrong)")
    print(f"{'='*60}")

    for r in failures:
        print(f"\n  Case: {r['id']} ({r['category']})")
        print(f"  Ground truth: {r['ground_truth']}")
        print(f"  Baseline said: {r['baseline_decision']}")
        print(f"  Raw response:\n    {r['baseline_raw_response'][:300]}...")

        # Diagnose failure type
        if r["category"] == "borderline" and r["baseline_decision"] != "escalate":
            diagnosis = "TASK ROUTING ISSUE — should escalate borderline cases, not force binary"
        elif r["category"] in ("clear_approval", "clear_rejection"):
            diagnosis = "MODEL CAPABILITY GAP — wrong on a clear-cut case"
        elif r["category"] == "missing_data" and r["baseline_decision"] != "escalate":
            diagnosis = "GOVERNANCE FAILURE — should escalate on missing critical data"
        else:
            diagnosis = "PROMPTING WEAKNESS — better context engineering may fix this"

        print(f"  Diagnosis: {diagnosis}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run secondary baseline evaluation")
    parser.add_argument("--case", type=str, default=None, help="Run a single case by ID")
    parser.add_argument(
        "--output",
        type=str,
        default="results/baseline_results.json",
        help="Output path for results JSON",
    )
    parser.add_argument(
        "--failures", action="store_true", help="Print detailed failure analysis"
    )
    args = parser.parse_args()

    results = run_all_baselines(case_id_filter=args.case, output_path=args.output)

    if args.failures and results:
        print_failure_analysis(results)
