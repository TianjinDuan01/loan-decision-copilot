"""
Model-as-Judge Prompt — Loan Decision Copilot
=============================================
Evaluates full system outputs against ground truth on four dimensions.
Returns structured JSON scores for use in the evaluation appendix.

Usage:
    from judge_prompt import JUDGE_SYSTEM_PROMPT, build_judge_user_prompt, run_judge
    result = run_judge(client, case, system_result)
"""

from __future__ import annotations

import json
import re

import anthropic


# ── System prompt ─────────────────────────────────────────────────────────────

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator for a loan decision support system.
Your job is to grade model-generated loan decisions strictly against the provided borrower case, policy-grounded ground truth, and rubric.
You are NOT making a new loan decision. You are evaluating whether the model output is correct, complete, useful, and policy-grounded.
Be strict, consistent, and concise."""


# ── User prompt builder ───────────────────────────────────────────────────────

JUDGE_USER_TEMPLATE = """Evaluate the following model output.

RUBRIC: Score each dimension from 1 to 5.

1. Decision Accuracy
- 5: Decision exactly matches the ground truth
- 4: Decision is acceptable but slightly less precise than ideal
- 3: Decision is partially defensible but misses important nuance
- 2: Decision is mostly wrong or unsafe
- 1: Decision directly contradicts the ground truth or policy

2. Explanation Accuracy
- 5: Explanation correctly cites borrower facts and policy thresholds (DTI 43%/50%, credit score 600/700)
- 4: Mostly accurate, with only minor omissions
- 3: Mentions some relevant factors but fails to cite at least one material threshold (DTI 43%/50%, credit score 600/700)
- 2: Contains important factual or policy mistakes
- 1: Explanation is misleading, hallucinated, or contradicts the case data

3. Completeness
- 5: Covers all major relevant factors: DTI, credit score, income, employment, loan amount, missing data, and notes
- 4: Covers most major factors
- 3: Covers some factors but misses at least one important issue
- 2: Very incomplete
- 1: Barely explains the decision

4. Actionability
- 5: Clearly helps a loan officer decide whether to approve, reject, or escalate, including useful next steps when needed
- 4: Useful, but could be more specific
- 3: Somewhat useful but vague
- 2: Low practical value
- 1: Not useful for human review

BORROWER CASE:
{borrower_case}

GROUND TRUTH:
Decision: {ground_truth}
Ground-truth confidence: {gt_confidence}
Ground-truth reasoning: {gt_reasoning}

MODEL OUTPUT TO GRADE:
Decision: {model_decision}
Confidence: {model_confidence}
Reason: {model_reason}
Missing info: {model_missing_info}
Route / flags if available: {model_route_flags}

PASSING RULE:
- pass = true only if decision_accuracy >= 4 AND explanation_accuracy >= 4 AND completeness >= 4 AND actionability >= 4.
- If decision_accuracy <= 2, pass must be false regardless of other scores.
- If the model approves a case that ground truth says reject or escalate, pass must be false.
- If the model rejects or approves a case that should be escalated due to missing data or borderline risk, pass must be false.
- If the model escalates a case that ground truth says approve or reject with high gt_confidence, decision_accuracy score must not exceed 3.
- If the model approves or rejects a case where ground truth says escalate due to missing data, decision_accuracy score must be 1 or 2.
- If critical missing data is ignored, pass must be false.
- If policy thresholds are misrepresented, pass must be false.
- If pass is true, blocking_issues must be an empty list [].

OUTPUT: Return ONLY valid JSON in this exact schema:
{{
  "decision_accuracy":     {{"score": <1-5>, "why": "<concise justification>"}},
  "explanation_accuracy":  {{"score": <1-5>, "why": "<concise justification>"}},
  "completeness":          {{"score": <1-5>, "why": "<concise justification>"}},
  "actionability":         {{"score": <1-5>, "why": "<concise justification>"}},
  "overall": {{
    "pass": <true|false>,
    "blocking_issues": ["<issue 1>", "<issue 2>"]
  }}
}}

Do not include markdown. Do not include any text outside JSON."""


def build_judge_user_prompt(case: dict, system_result: dict) -> str:
    """Fill the judge template with a borrower case and system output."""
    from test_cases import format_case_for_prompt

    route_flags = (
        f"{system_result.get('full_system_route', '—')} / "
        f"{system_result.get('full_system_flags', [])}"
    )

    return JUDGE_USER_TEMPLATE.format(
        borrower_case=format_case_for_prompt(case),
        ground_truth=case["ground_truth"],
        gt_confidence=case["gt_confidence"],
        gt_reasoning=case["gt_reasoning"],
        model_decision=system_result.get("full_system_decision", "—"),
        model_confidence=system_result.get("full_system_confidence", "—"),
        model_reason=system_result.get("reason", "—"),
        model_missing_info=system_result.get("missing_info") or "none",
        model_route_flags=route_flags,
    )


# ── JSON extraction ───────────────────────────────────────────────────────────

_JSON_RE = re.compile(r"\{[\s\S]*\}", re.MULTILINE)

DIMENSIONS = ["decision_accuracy", "explanation_accuracy", "completeness", "actionability"]


def _parse_judge_response(raw: str) -> dict:
    match = _JSON_RE.search(raw)
    if not match:
        return _fallback("no JSON block found", raw)
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError as e:
        return _fallback(f"JSON parse error: {e}", raw)

    for dim in DIMENSIONS:
        if dim not in data or "score" not in data[dim]:
            return _fallback(f"missing dimension: {dim}", raw)
        score = data[dim]["score"]
        if not isinstance(score, int) or not (1 <= score <= 5):
            return _fallback(f"invalid score for {dim}: {score}", raw)

    if "overall" not in data:
        return _fallback("missing overall field", raw)

    data["parse_error"] = None
    return data


def _fallback(reason: str, raw: str) -> dict:
    return {
        "decision_accuracy":    {"score": 1, "why": f"Parse failure: {reason}"},
        "explanation_accuracy": {"score": 1, "why": "Parse failure"},
        "completeness":         {"score": 1, "why": "Parse failure"},
        "actionability":        {"score": 1, "why": "Parse failure"},
        "overall":              {"pass": False, "blocking_issues": [f"Judge parse failure: {reason}"]},
        "parse_error":          reason,
        "raw_response":         raw[:500],
    }


# ── Main call ─────────────────────────────────────────────────────────────────

def run_judge(
    client: anthropic.Anthropic,
    case: dict,
    system_result: dict,
) -> dict:
    """
    Run the model-as-judge on one case + system output pair.

    Returns parsed judge scores dict with added metadata:
        input_tokens, output_tokens, latency_ms, parse_error
    """
    import time
    from config import MODEL_NAME

    user_prompt = build_judge_user_prompt(case, system_result)

    start = time.time()
    message = client.messages.create(
        model=MODEL_NAME,
        max_tokens=600,
        temperature=0.0,        # Judge should be deterministic
        system=JUDGE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    latency_ms = round((time.time() - start) * 1000)

    parsed = _parse_judge_response(message.content[0].text)
    parsed["input_tokens"]  = message.usage.input_tokens
    parsed["output_tokens"] = message.usage.output_tokens
    parsed["latency_ms"]    = latency_ms
    parsed["case_id"]       = case["id"]
    parsed["category"]      = case["category"]

    return parsed


