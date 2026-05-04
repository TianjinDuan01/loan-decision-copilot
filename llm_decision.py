"""
LLM Decision Layer — Loan Decision Copilot
==========================================
Staged chain-of-thought prompt: the model reasons step-by-step through
DTI, credit, income stability, and missing data before rendering a final
decision.  Output is forced to a JSON schema and parsed back to a dict.

Prompt architecture (per project plan, Week 2-3 concepts):
  - System prompt: role + policy constraints + output contract
  - User prompt:   borrower profile + ML risk score + explicit reasoning steps
  - Temperature:   0.1 for repeatability
  - max_tokens:    600 — enough for CoT reasoning + JSON block

Public interface:
    result = call_llm_decision(client, case, risk_score)
    # result is a validated dict with keys:
    #   decision, confidence, reason, missing_info, reasoning_trace
"""

from __future__ import annotations

import json
import re
import time

import anthropic

from config import MODEL_NAME, TEMPERATURE
from test_cases import format_case_for_prompt


# ── System prompt ─────────────────────────────────────────────────────────────
# Role, constraints, and output contract in one stable prefix.
# Kept here (not inlined) so prompt caching applies across all calls.

SYSTEM_PROMPT = """You are a credit risk analyst at a lending institution.
Your job is to assess loan applications against policy criteria and return a structured decision.

POLICY THRESHOLDS (non-negotiable):
- DTI > 50%: automatic reject. Do not approve under any circumstances.
- DTI > 43%: strong reject signal. Approve only with exceptional compensating factors.
- Credit score < 600: strong reject signal.
- Credit score 600–699: marginal; weigh against other factors.
- Credit score >= 700: positive signal.
- Employment < 1 year: flag as unstable income.
- Employment < 2 years AND loan amount > 20% of annual income: soft escalation signal.
- Loan amount > 25% of annual income with employment < 2 years: escalate for human review.
- Any critical field missing (income, DTI, credit score): escalate immediately.

ESCALATION RULES:
- Escalate when confidence is medium or low.
- Escalate when any critical field is missing.
- Escalate when ML risk score and your assessment strongly disagree.
- Escalate when employment tenure is short (< 2 years) and income is modest relative to the loan amount — even if hard thresholds are not breached.
- When a policy threshold is breached but compensating factors exist, prefer "escalate" over "approve".
- Never force a binary approve/reject when signals are genuinely mixed.

OUTPUT CONTRACT:
You must respond with ONLY a valid JSON object — no preamble, no markdown fences.
Do NOT include detailed step-by-step reasoning in reasoning_trace — provide a concise summary only.
Required fields:
{
  "reasoning_trace": "<brief summary of key decision factors, not full step-by-step reasoning>",
  "decision": "approve" | "reject" | "escalate",
  "confidence": "high" | "medium" | "low",
  "reason": "<one or two sentence explanation citing only the borrower's own data (income, DTI, credit score, employment, notes) — do NOT mention the ML risk score>",
  "missing_info": "<fields missing or unverifiable; empty string if none>"
}"""


# ── User prompt builder ───────────────────────────────────────────────────────

def _build_user_prompt(case: dict, risk_score: float, risk_band: str) -> str:
    """
    Construct the staged chain-of-thought user prompt.
    Reasoning steps are explicit so the model works through each dimension
    before arriving at a final decision.
    """
    borrower_text = format_case_for_prompt(case)

    return f"""Review this loan application and follow the reasoning steps below.

{borrower_text}

ML Risk Score: {risk_score:.3f} ({risk_band} risk)
[The ML model outputs a probability of default: 0 = no risk, 1 = certain default]

Reason through the application in this exact order:

STEP 1 — DTI Assessment
Compare the DTI ratio against policy thresholds (43% soft limit, 50% hard limit).
Note whether it is clearly within policy, near the threshold, or over the limit.

STEP 2 — Credit History Assessment
Evaluate the credit score against the thresholds (< 600 reject signal, 600-699 marginal, >= 700 positive).
Note any concerns about credit history mentioned in the notes.

STEP 3 — Income and Employment Stability
Assess income level relative to loan amount. Note employment tenure and any instability signals
(freelance, recent job change, gaps, tenure < 1 year).

STEP 4 — Missing or Unverifiable Data
List any critical fields that are missing (shown as NOT PROVIDED). If income, DTI, credit score,
or employment history is missing, this triggers an escalation.

STEP 5 — ML Risk Score Alignment
Does the ML risk score ({risk_score:.3f}) align with your qualitative assessment?
Note if there is a significant disagreement.

STEP 6 — Final Decision
Synthesize the above. Apply escalation rules. Render your decision with confidence level.
In the reason field, cite only the borrower's own data (income, DTI, credit score, employment tenure, notes).
Do NOT mention the ML risk score in the reason field — it is an internal signal not visible to the loan officer.

Now output ONLY the JSON object — no other text.
Keep reasoning_trace to 1–2 sentences summarising the key factors; do not reproduce the full step-by-step analysis."""


# ── JSON extraction and validation ────────────────────────────────────────────

VALID_DECISIONS = {"approve", "reject", "escalate"}
VALID_CONFIDENCE = {"high", "medium", "low"}

_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}", re.MULTILINE)


def _parse_llm_response(raw: str) -> dict:
    """
    Extract and validate JSON from the LLM response.
    Falls back to a safe escalate result if parsing fails.
    """
    match = _JSON_BLOCK_RE.search(raw)
    if not match:
        return _fallback("no JSON block found in response", raw)

    try:
        data = json.loads(match.group())
    except json.JSONDecodeError as e:
        return _fallback(f"JSON parse error: {e}", raw)

    # Validate required fields and enum values
    decision = data.get("decision", "").lower()
    confidence = data.get("confidence", "").lower()

    if decision not in VALID_DECISIONS:
        return _fallback(f"invalid decision value: {decision!r}", raw)
    if confidence not in VALID_CONFIDENCE:
        return _fallback(f"invalid confidence value: {confidence!r}", raw)

    return {
        "decision": decision,
        "confidence": confidence,
        "reason": str(data.get("reason", "")).strip(),
        "missing_info": str(data.get("missing_info", "")).strip(),
        "reasoning_trace": str(data.get("reasoning_trace", "")).strip(),
        "parse_error": None,
    }


def _fallback(reason: str, raw: str) -> dict:
    """Safe default when JSON parsing fails — always escalates."""
    return {
        "decision": "escalate",
        "confidence": "low",
        "reason": f"System error: {reason}. Requires human review.",
        "missing_info": "",
        "reasoning_trace": raw[:500],
        "parse_error": reason,
    }


# ── Main call ─────────────────────────────────────────────────────────────────

def call_llm_decision(
    client: anthropic.Anthropic,
    case: dict,
    risk_score: float,
    risk_band: str,
) -> dict:
    """
    Run the staged CoT prompt for one borrower case.

    Returns a dict with keys:
        decision, confidence, reason, missing_info, reasoning_trace,
        parse_error, input_tokens, output_tokens, latency_ms, model
    """
    user_prompt = _build_user_prompt(case, risk_score, risk_band)

    start = time.time()
    message = client.messages.create(
        model=MODEL_NAME,
        max_tokens=600,
        temperature=TEMPERATURE,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    latency_ms = round((time.time() - start) * 1000)

    raw = message.content[0].text
    parsed = _parse_llm_response(raw)

    parsed["input_tokens"] = message.usage.input_tokens
    parsed["output_tokens"] = message.usage.output_tokens
    parsed["latency_ms"] = latency_ms
    parsed["model"] = message.model

    return parsed


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    client = anthropic.Anthropic()

    test_case = {
        "id": "BL-01",
        "category": "borderline",
        "income": 70000,
        "credit_score": 660,
        "dti": 40,
        "employment_years": 3,
        "loan_amount": 18000,
        "outstanding_debt": 28000,
        "notes": "Freelancer, some income gaps last year",
    }

    print(f"Running LLM decision for {test_case['id']}...")
    result = call_llm_decision(client, test_case, risk_score=0.302, risk_band="low")

    print(f"\nDecision:    {result['decision']}")
    print(f"Confidence:  {result['confidence']}")
    print(f"Reason:      {result['reason']}")
    print(f"Missing:     {result['missing_info']}")
    print(f"Parse error: {result['parse_error']}")
    print(f"Tokens:      {result['input_tokens']} in / {result['output_tokens']} out")
    print(f"Latency:     {result['latency_ms']}ms")
    print(f"\nReasoning trace:\n{result['reasoning_trace']}")
