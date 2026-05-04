"""
Evaluation Comparison Table
============================
Loads baseline_results.json (and optionally full_system_results.json)
and produces a comparison table across:
  - Decision accuracy
  - Escalation correctness (borderline + missing-data cases)
  - Failure mode breakdown
  - Token cost and latency

Usage:
    python compare_results.py                             # baseline only
    python compare_results.py --full results/full_system_results.json
    python compare_results.py --format markdown           # markdown table output
"""

import argparse
import json
import os
import sys


# ── Helpers ──────────────────────────────────────────────────────────────────

def load(path: str) -> list[dict]:
    if not os.path.exists(path):
        print(f"  [!] File not found: {path}")
        return []
    with open(path) as f:
        return json.load(f)


def accuracy(results: list[dict], category_filter: str | None = None) -> tuple[int, int]:
    filtered = results if not category_filter else [
        r for r in results if r["category"] == category_filter
    ]
    correct = sum(1 for r in filtered if r["correct"])
    return correct, len(filtered)


def escalation_rate(results: list[dict], decision_key: str) -> tuple[int, int]:
    """% of cases with ground_truth==escalate that were correctly escalated."""
    should_escalate = [
        r for r in results
        if r["ground_truth"] == "escalate"
    ]
    correctly_escalated = sum(1 for r in should_escalate if r.get(decision_key) == "escalate")
    return correctly_escalated, len(should_escalate)


def avg_tokens(results: list[dict]) -> float:
    if not results:
        return 0
    return sum(r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in results) / len(results)


def avg_latency(results: list[dict]) -> float:
    if not results:
        return 0
    return sum(r.get("latency_ms", 0) for r in results) / len(results)


def consistency_rate(results_runs: list[list[dict]]) -> float:
    """
    Placeholder for future implementation.
    results_runs: list of multiple runs on same dataset
    """
    return 0.0


def failure_types(results: list[dict], decision_key: str) -> dict:
    counts = {"routing": 0, "capability": 0, "governance": 0, "prompting": 0}
    for r in results:
        if r.get("correct"):
            continue
        cat = r["category"]
        decision = r.get(decision_key, "unknown")
        if cat == "borderline" and decision != "escalate":
            counts["routing"] += 1
        elif cat in ("clear_approval", "clear_rejection"):
            counts["capability"] += 1
        elif cat == "missing_data" and decision != "escalate":
            counts["governance"] += 1
        else:
            counts["prompting"] += 1
    return counts


# ── Formatting ────────────────────────────────────────────────────────────────

def pct(num: int, den: int) -> str:
    if den == 0:
        return "N/A"
    return f"{num}/{den}  ({num/den*100:.0f}%)"


def print_table(
    baseline: list[dict],
    full_system: list[dict],
    fmt: str = "plain",
) -> None:
    categories = [
        ("clear_approval", "Clear Approval"),
        ("clear_rejection", "Clear Rejection"),
        ("borderline", "Borderline"),
        ("missing_data", "Missing Data"),
        ("edge_case", "Edge Case"),
    ]

    has_full = bool(full_system)

    # Map full system decision key
    fs_key = "full_system_decision" if full_system and "full_system_decision" in full_system[0] else "baseline_decision"

    rows = []

    # ── Decision accuracy by category ────────────────────────────────
    rows.append(("METRIC", "BASELINE", "FULL SYSTEM" if has_full else "(not yet run)"))
    rows.append(("─" * 30, "─" * 20, "─" * 20))

    b_total_c, b_total_n = accuracy(baseline)
    rows.append(("Overall accuracy", pct(b_total_c, b_total_n),
                 pct(*accuracy(full_system)) if has_full else "—"))

    rows.append(("", "", ""))
    rows.append(("  by category:", "", ""))

    for cat_key, cat_label in categories:
        b_c, b_n = accuracy(baseline, cat_key)
        if b_n == 0:
            continue
        fs_str = pct(*accuracy(full_system, cat_key)) if has_full else "—"
        rows.append((f"    {cat_label}", pct(b_c, b_n), fs_str))

    # ── Escalation correctness ────────────────────────────────────────
    rows.append(("", "", ""))
    rows.append(("─" * 30, "─" * 20, "─" * 20))

    # Baseline escalation
    b_esc_cases = [r for r in baseline if r["ground_truth"] == "escalate"]
    b_esc_correct = sum(1 for r in b_esc_cases if r.get("baseline_decision") == "escalate")
    rows.append(("Escalation correctness",
                 pct(*escalation_rate(baseline, "baseline_decision")),
                 "—" if not has_full else pct(*escalation_rate(full_system, "full_system_decision"))))

    # False escalations (approved/rejected when should escalate)
    b_false_esc = [r for r in b_esc_cases if r.get("baseline_decision") != "escalate"]
    rows.append(("  false non-escalations",
                 str(len(b_false_esc)),
                 "—" if not has_full else str(
                     sum(1 for r in full_system if r["ground_truth"] == "escalate" and r.get(fs_key) != "escalate")
                 )))

    # ── Failure mode breakdown ────────────────────────────────────────
    rows.append(("", "", ""))
    rows.append(("─" * 30, "─" * 20, "─" * 20))
    rows.append(("Failure mode breakdown", "", ""))

    b_failures = failure_types(baseline, "baseline_decision")
    fs_failures = failure_types(full_system, fs_key) if has_full else {}

    for mode, label in [
        ("routing", "  Task routing failures"),
        ("capability", "  Model capability gaps"),
        ("governance", "  Governance failures"),
        ("prompting", "  Prompting weaknesses"),
    ]:
        rows.append((label,
                     str(b_failures.get(mode, 0)),
                     str(fs_failures.get(mode, 0)) if has_full else "—"))

    # ── Cost / Latency ────────────────────────────────────────────────
    rows.append(("", "", ""))
    rows.append(("─" * 30, "─" * 20, "─" * 20))
    rows.append(("Avg tokens per call",
                 f"{avg_tokens(baseline):.0f}",
                 f"{avg_tokens(full_system):.0f}" if has_full else "—"))
    rows.append(("Avg latency (ms)",
                 f"{avg_latency(baseline):.0f}",
                 f"{avg_latency(full_system):.0f}" if has_full else "—"))

    # ── Print ─────────────────────────────────────────────────────────
    if fmt == "markdown":
        # Markdown table
        print(f"\n| {'Metric':<30} | {'Baseline':<22} | {'Full System':<22} |")
        print(f"|{'-'*32}|{'-'*24}|{'-'*24}|")
        for r in rows:
            if r[0].startswith("─"):
                continue
            if r == ("", "", ""):
                continue
            print(f"| {r[0]:<30} | {r[1]:<22} | {r[2]:<22} |")
    else:
        col_w = [33, 23, 23]
        print(f"\n{'='*79}")
        print(f"  COMPARISON TABLE — Baseline vs Full System")
        print(f"{'='*79}")
        for r in rows:
            print(f"  {r[0]:<{col_w[0]}} {r[1]:<{col_w[1]}} {r[2]:<{col_w[2]}}")
        print(f"{'='*79}\n")


def print_disagreement_analysis(
    baseline: list[dict],
    full_system: list[dict],
    fs_key: str = "full_system_decision",
) -> None:
    """Show cases where baseline and full system disagree."""
    if not full_system:
        print("Full system results not loaded — skipping disagreement analysis.")
        return

    b_map = {r["id"]: r for r in baseline}
    disagreements = []
    for fs_r in full_system:
        b_r = b_map.get(fs_r["id"])
        if not b_r:
            continue
        if b_r.get("baseline_decision") != fs_r.get(fs_key):
            disagreements.append((b_r, fs_r))

    print(f"\n{'='*60}")
    print(f"  DISAGREEMENT ANALYSIS  ({len(disagreements)} cases differ)")
    print(f"{'='*60}")

    for b_r, fs_r in disagreements:
        b_dec = b_r.get("baseline_decision", "?")
        fs_dec = fs_r.get(fs_key, "?")
        gt = b_r["ground_truth"]
        winner = "full_system" if fs_dec == gt else ("baseline" if b_dec == gt else "both wrong")

        print(f"\n  {b_r['id']} ({b_r['category']})")
        print(f"    Ground truth:  {gt}")
        print(f"    Baseline:      {b_dec}")
        print(f"    Full system:   {fs_dec}")
        print(f"    Winner:        {winner}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare baseline vs full system results")
    parser.add_argument("--baseline", default="results/baseline_results.json")
    parser.add_argument("--full", default=None, help="Path to full system results JSON")
    parser.add_argument("--format", choices=["plain", "markdown"], default="plain")
    parser.add_argument("--disagreements", action="store_true")
    args = parser.parse_args()

    baseline = load(args.baseline)
    full_system = load(args.full) if args.full else []

    if not baseline:
        print("No baseline results found. Run baseline.py first.")
        sys.exit(1)

    print_table(baseline, full_system, fmt=args.format)

    if args.disagreements and full_system:
        print_disagreement_analysis(baseline, full_system)
