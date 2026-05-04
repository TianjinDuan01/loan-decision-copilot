"""
Governance Routing Layer — Loan Decision Copilot
================================================
Applies post-LLM rules to the structured output before surfacing it
to the loan officer.  Three routing paths:

  PROCEED   — high-confidence approve or reject; no human review required
  REVIEW    — medium-confidence or ML/LLM disagreement; flag for human review
  ESCALATE  — low-confidence, missing critical data, or LLM said escalate

The governance layer does NOT change the LLM's decision — it only adds
a routing label and a set of flags that the UI uses to display banners.

Public interface:
    routing = apply_governance(llm_result, risk_score, case)
    # routing keys: route, flags, review_reasons
"""

from __future__ import annotations


# ── Thresholds ────────────────────────────────────────────────────────────────

# If ML risk score and LLM decision disagree beyond this threshold, flag for review.
# e.g. ML says 0.75 (high risk) but LLM says "approve" → disagreement
ML_HIGH_RISK_THRESHOLD = 0.60   # above this = ML thinks high default risk
ML_LOW_RISK_THRESHOLD  = 0.30   # below this = ML thinks low default risk

CRITICAL_FIELDS = ["income", "credit_score", "dti", "employment_years"]


# ── Missing data check ────────────────────────────────────────────────────────

def _missing_critical_fields(case: dict) -> list[str]:
    """Return list of critical fields that are None in this case."""
    return [f for f in CRITICAL_FIELDS if case.get(f) is None]


# ── ML / LLM agreement check ──────────────────────────────────────────────────

def _ml_llm_disagree(risk_score: float, llm_decision: str) -> bool:
    """
    True when the ML score and LLM decision send conflicting signals.
    Cases:
      - ML says high risk (>= 0.60) but LLM says "approve"
      - ML says low risk  (<= 0.30) but LLM says "reject"
    """
    if risk_score >= ML_HIGH_RISK_THRESHOLD and llm_decision == "approve":
        return True
    if risk_score <= ML_LOW_RISK_THRESHOLD and llm_decision == "reject":
        return True
    return False


# ── Main routing function ─────────────────────────────────────────────────────

def apply_governance(
    llm_result: dict,
    risk_score: float,
    case: dict,
) -> dict:
    """
    Apply governance rules and return a routing dict.

    Args:
        llm_result:  parsed output from call_llm_decision()
        risk_score:  float from LoanRiskModel.predict_proba()
        case:        original test case dict

    Returns dict with keys:
        route          — "PROCEED" | "REVIEW" | "ESCALATE"
        flags          — list of string flag codes
        review_reasons — list of human-readable strings for the UI banner
    """
    decision   = llm_result.get("decision", "escalate")
    confidence = llm_result.get("confidence", "low")
    parse_err  = llm_result.get("parse_error")

    flags: list[str] = []
    review_reasons: list[str] = []

    # ── Flag: parse failure ───────────────────────────────────────────
    if parse_err:
        flags.append("PARSE_FAILURE")
        review_reasons.append(f"System could not parse LLM output: {parse_err}")

    # ── Flag: missing critical data ───────────────────────────────────
    missing = _missing_critical_fields(case)
    if missing:
        flags.append("MISSING_DATA")
        review_reasons.append(f"Critical fields missing: {', '.join(missing)}")

    # ── Flag: ML / LLM disagreement ───────────────────────────────────
    if _ml_llm_disagree(risk_score, decision):
        flags.append("ML_LLM_DISAGREE")
        review_reasons.append(
            f"ML risk score ({risk_score:.2f}) conflicts with LLM decision ({decision}). "
            "Human review required."
        )

    # ── Flag: low or medium confidence ───────────────────────────────
    if confidence == "low":
        flags.append("LOW_CONFIDENCE")
        review_reasons.append("LLM confidence is low.")
    elif confidence == "medium":
        flags.append("MEDIUM_CONFIDENCE")
        review_reasons.append("LLM confidence is medium — borderline case.")

    # ── Determine route ───────────────────────────────────────────────
    escalate_flags = {"MISSING_DATA", "LOW_CONFIDENCE", "PARSE_FAILURE"}

    has_escalate_flag = any(f in escalate_flags for f in flags)

    if decision == "escalate" or has_escalate_flag:
        route = "ESCALATE"
    elif flags:
        route = "REVIEW"
    else:
        route = "PROCEED"

    return {
        "route": route,
        "flags": flags,
        "review_reasons": review_reasons,
    }


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    scenarios = [
        {
            "label": "High-confidence approve, clean",
            "llm": {"decision": "approve", "confidence": "high", "parse_error": None},
            "risk_score": 0.04,
            "case": {"income": 120000, "credit_score": 760, "dti": 18, "employment_years": 7},
        },
        {
            "label": "Medium confidence → REVIEW",
            "llm": {"decision": "approve", "confidence": "medium", "parse_error": None},
            "risk_score": 0.30,
            "case": {"income": 70000, "credit_score": 680, "dti": 38, "employment_years": 2},
        },
        {
            "label": "ML/LLM disagree → REVIEW",
            "llm": {"decision": "approve", "confidence": "high", "parse_error": None},
            "risk_score": 0.72,
            "case": {"income": 50000, "credit_score": 620, "dti": 42, "employment_years": 3},
        },
        {
            "label": "Missing DTI → ESCALATE",
            "llm": {"decision": "escalate", "confidence": "low", "parse_error": None},
            "risk_score": 0.32,
            "case": {"income": 80000, "credit_score": 710, "dti": None, "employment_years": None},
        },
        {
            "label": "Clear reject, high confidence",
            "llm": {"decision": "reject", "confidence": "high", "parse_error": None},
            "risk_score": 0.82,
            "case": {"income": 35000, "credit_score": 540, "dti": 58, "employment_years": 1},
        },
    ]

    print("Governance routing smoke test\n")
    for s in scenarios:
        routing = apply_governance(s["llm"], s["risk_score"], s["case"])
        print(f"  {s['label']}")
        print(f"    Route:   {routing['route']}")
        print(f"    Flags:   {routing['flags']}")
        if routing["review_reasons"]:
            for r in routing["review_reasons"]:
                print(f"    Reason:  {r}")
        print()
