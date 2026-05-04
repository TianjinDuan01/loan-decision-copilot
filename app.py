"""
Loan Decision Copilot — Streamlit App
======================================
Interactive loan risk assessment system.
Pipeline: Borrower Input → ML Risk Score → Decision Engine → Governance Routing → Evaluation

Run:
    streamlit run app.py
"""

import json
import os
import time

import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Decision Copilot",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Imports ───────────────────────────────────────────────────────────────────
import anthropic
from config import ANTHROPIC_API_KEY
from governance import apply_governance
from judge_prompt import run_judge
from llm_decision import call_llm_decision
from ml_model import LoanRiskModel
from test_cases import TEST_CASES

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    background-color: #F8FAFC;
    color: #111827;
}
.stApp { background-color: #F8FAFC; }

/* ── Header ── */
.app-header {
    margin-bottom: 0.75rem;
    padding-bottom: 1.25rem;
    border-bottom: 1px solid #E5E7EB;
}
.app-title  { font-size: 1.5rem; font-weight: 700; color: #111827; margin: 0 0 0.2rem 0; letter-spacing: -0.01em; }
.app-sub    { font-size: 0.875rem; color: #6B7280; margin: 0; }
.app-notice { font-size: 0.72rem; color: #9CA3AF; margin-top: 0.3rem; }

/* ── KPI row ── */
.kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; margin: 1rem 0 1.5rem 0; }
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-left: 4px solid #1F2937;
    border-radius: 8px;
    padding: 1rem 1.25rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08), 0 4px 12px rgba(0,0,0,0.06);
}
.kpi-value { font-size: 1.5rem; font-weight: 700; color: #111827; line-height: 1.2; }
.kpi-label { font-size: 0.72rem; font-weight: 500; color: #6B7280; text-transform: uppercase; letter-spacing: 0.05em; margin-top: 0.3rem; }

/* ── Section headers ── */
.sec-header {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #6B7280;
    margin-bottom: 0.875rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #E5E7EB;
}

/* ── Cards ── */
.decision-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 8px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.125rem;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04), 0 4px 12px rgba(0,0,0,0.06);
}
.info-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 8px;
    padding: 1.125rem 1.375rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04), 0 4px 12px rgba(0,0,0,0.06);
}
.info-card-title { font-size: 0.78rem; font-weight: 600; color: #374151; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.625rem; }
.info-card-body  { font-size: 0.9rem; color: #374151; line-height: 1.75; }

/* ── Decision typography — PART 4 ── */
.decision-label { font-size: 0.72rem; font-weight: 600; color: #6B7280; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.4rem; }
.decision-value { font-size: 1.875rem; font-weight: 800; margin-bottom: 0.5rem; line-height: 1.1; letter-spacing: -0.02em; }
.decision-approve  { color: #166534; }
.decision-reject   { color: #991B1B; }
.decision-escalate { color: #92400E; }
.decision-secondary { font-size: 0.82rem; color: #6B7280; margin-top: 0.1rem; }
.decision-meta { display: flex; align-items: center; gap: 0.4rem; flex-wrap: wrap; margin-top: 0.625rem; }

/* ── Badges ── */
.badge {
    display: inline-flex;
    align-items: center;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.25rem 0.625rem;
    border-radius: 4px;
    margin-right: 0.35rem;
    white-space: nowrap;
}
.badge-approve  { background: #DCFCE7; color: #166534; }
.badge-reject   { background: #FEE2E2; color: #991B1B; }
.badge-escalate { background: #FEF3C7; color: #92400E; }
.badge-neutral  { background: #F3F4F6; color: #374151; }
.badge-low      { background: #DCFCE7; color: #166534; }
.badge-medium   { background: #FEF3C7; color: #92400E; }
.badge-high     { background: #FEE2E2; color: #991B1B; }
.badge-pass     { background: #DCFCE7; color: #166534; }
.badge-review   { background: #FEF3C7; color: #92400E; }
.badge-fail     { background: #FEE2E2; color: #991B1B; }

/* ── Route banner ── */
.route-bar {
    padding: 0.625rem 1rem;
    border-left: 3px solid;
    border-radius: 0 6px 6px 0;
    font-size: 0.82rem;
    font-weight: 500;
    margin-bottom: 1rem;
}
.route-PROCEED  { background: #F0FDF4; border-color: #166534; color: #166534; }
.route-REVIEW   { background: #FFFBEB; border-color: #B45309; color: #92400E; }
.route-ESCALATE { background: #FFFBEB; border-color: #B45309; color: #92400E; }

/* ── Flags ── */
.flag {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 500;
    background: #F3F4F6;
    color: #374151;
    border: 1px solid #D1D5DB;
    border-radius: 3px;
    padding: 0.15rem 0.45rem;
    margin-right: 0.3rem;
}

/* ── Progress bar ── */
.prog-outer { background: #E5E7EB; border-radius: 4px; height: 8px; margin: 0.4rem 0; }
.prog-inner { height: 8px; border-radius: 4px; }

/* ── Risk factors list — NEW PART 2 ── */
.risk-factor-item {
    display: flex;
    align-items: flex-start;
    gap: 0.5rem;
    padding: 0.45rem 0;
    border-bottom: 1px solid #F3F4F6;
    font-size: 0.875rem;
    color: #374151;
    line-height: 1.5;
}
.risk-factor-item:last-child { border-bottom: none; }
.risk-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-top: 0.4rem;
    flex-shrink: 0;
}

/* ── Policy checks table — NEW PART 3 ── */
.policy-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
.policy-table th {
    text-align: left;
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #9CA3AF;
    padding: 0 0 0.5rem 0;
    border-bottom: 1px solid #E5E7EB;
}
.policy-table td {
    padding: 0.5rem 0;
    border-bottom: 1px solid #F3F4F6;
    color: #374151;
    vertical-align: middle;
}
.policy-table tr:last-child td { border-bottom: none; }
.policy-rule-text { font-size: 0.82rem; color: #374151; }
.policy-desc-text { font-size: 0.75rem; color: #9CA3AF; margin-top: 0.1rem; }

/* ── Score grid ── */
.score-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.625rem; margin-top: 0.625rem; }
.score-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 6px;
    padding: 0.875rem 1rem;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04), 0 4px 12px rgba(0,0,0,0.06);
}
.score-pass { border-left: 3px solid #166534; }
.score-fail { border-left: 3px solid #991B1B; }
.score-dim  { font-size: 0.68rem; font-weight: 500; color: #6B7280; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.35rem; }
.score-val  { font-size: 1.375rem; font-weight: 700; }

/* ── Pass/fail badge ── */
.pass-badge {
    display: inline-block;
    font-size: 0.875rem;
    font-weight: 700;
    padding: 0.4rem 1.125rem;
    border-radius: 6px;
    margin-bottom: 1rem;
    letter-spacing: 0.02em;
}

/* ── Comparison row ── */
.comparison-row { display: flex; gap: 1rem; align-items: flex-start; margin-bottom: 0.75rem; }
.comparison-cell { flex: 1; }
.comparison-label { font-size: 0.7rem; font-weight: 600; color: #6B7280; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.35rem; }

/* ── Why-this-matters block ── */
.why-matters {
    background: #F8FAFC;
    border: 1px solid #E5E7EB;
    border-left: 3px solid #2563EB;
    border-radius: 0 8px 8px 0;
    padding: 0.875rem 1.125rem;
    margin-top: 1rem;
}
.why-matters-title { font-size: 0.72rem; font-weight: 600; color: #2563EB; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.35rem; }
.why-matters-body  { font-size: 0.85rem; color: #374151; line-height: 1.6; }

/* ── Dim explanation rows ── */
.dim-row { padding: 0.625rem 0; border-bottom: 1px solid #F3F4F6; font-size: 0.82rem; }
.dim-row:last-child { border-bottom: none; }
.dim-name  { font-weight: 600; color: #374151; }
.dim-why   { color: #6B7280; margin-top: 0.15rem; line-height: 1.5; }

/* ── Misc ── */
.detail-text { font-size: 0.75rem; color: #9CA3AF; }
.sep { border: none; border-top: 1px solid #F3F4F6; margin: 1rem 0; }

/* ── Streamlit overrides ── */
.stButton > button {
    background-color: #1F2937;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    font-size: 0.875rem;
    font-weight: 500;
    padding: 0.5rem 1.5rem;
    width: 100%;
    max-width: 220px;
    transition: background 0.15s;
}
.stButton > button:hover { background-color: #374151; border: none; }
.stTabs [data-baseweb="tab-list"] { border-bottom: 1px solid #E5E7EB; gap: 0; }
.stTabs [data-baseweb="tab"] { font-size: 0.875rem; font-weight: 500; padding: 0.625rem 1.25rem; }
.stTabs [aria-selected="true"] { color: #111827 !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #1F2937 !important; }
</style>
""", unsafe_allow_html=True)


# ── Cached resources ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model():
    m = LoanRiskModel()
    m.train()
    return m

@st.cache_resource(show_spinner=False)
def load_client():
    return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


# ── Load KPI stats ────────────────────────────────────────────────────────────

def load_kpi_stats() -> dict:
    defaults = {"accuracy": "— / 20", "escalation": "— / 10", "judge_pass": "— / 20", "judge_score": "—"}
    try:
        fs_path, judge_path = "results/full_system_results.json", "results/judge_full.json"
        if not (os.path.exists(fs_path) and os.path.exists(judge_path)):
            return defaults
        with open(fs_path) as f: fs = json.load(f)
        with open(judge_path) as f: jd = json.load(f)
        dims = ["decision_accuracy", "explanation_accuracy", "completeness", "actionability"]
        correct  = sum(1 for r in fs if r.get("correct"))
        esc_gt   = [r for r in fs if r.get("ground_truth") == "escalate"]
        esc_ok   = sum(1 for r in esc_gt if r.get("full_system_decision") == "escalate")
        j_pass   = sum(1 for r in jd if r.get("overall", {}).get("pass"))
        avg_s    = [sum(r[d]["score"] for r in jd if d in r) / len(jd) for d in dims if jd]
        avg_score = round(sum(avg_s) / len(avg_s), 1) if avg_s else "—"
        return {
            "accuracy":    f"{correct} / {len(fs)} ({round(correct/len(fs)*100)}%)" if fs else defaults["accuracy"],
            "escalation":  f"{esc_ok} / {len(esc_gt)}",
            "judge_pass":  f"{j_pass} / {len(jd)} ({round(j_pass/len(jd)*100)}%)" if jd else defaults["judge_pass"],
            "judge_score": f"{avg_score} / 5",
        }
    except Exception:
        return defaults

kpi = load_kpi_stats()


# NEW: Risk Factors — PART 2 ──────────────────────────────────────────────────

def build_risk_factors(case: dict, risk_score: float, risk_band: str) -> list[dict]:
    """
    Generate 3–6 human-readable risk factor bullets from borrower data.
    Returns list of dicts: {text, severity} where severity is 'warn'|'ok'|'info'.
    Uses only borrower-visible data — no internal chain-of-thought.
    """
    factors = []
    income           = case.get("income") or 0
    dti              = case.get("dti")
    credit_score     = case.get("credit_score")
    employment_years = case.get("employment_years") or 0
    loan_amount      = case.get("loan_amount") or 0
    notes            = (case.get("notes") or "").lower()

    # DTI checks
    if dti is None:
        factors.append({"text": "Debt-to-income ratio not provided — cannot assess debt burden", "severity": "warn"})
    elif dti > 50:
        factors.append({"text": f"DTI of {dti}% exceeds the hard reject threshold (50%)", "severity": "warn"})
    elif dti > 43:
        factors.append({"text": f"DTI of {dti}% breaches the 43% policy soft limit", "severity": "warn"})
    elif dti > 35:
        factors.append({"text": f"DTI of {dti}% is approaching the 43% policy threshold", "severity": "info"})
    else:
        factors.append({"text": f"DTI of {dti}% is comfortably within policy limits", "severity": "ok"})

    # Credit score checks
    if credit_score is None:
        factors.append({"text": "Credit score not available — creditworthiness cannot be assessed", "severity": "warn"})
    elif credit_score < 600:
        factors.append({"text": f"Credit score of {credit_score} falls below the minimum threshold (600)", "severity": "warn"})
    elif credit_score < 700:
        factors.append({"text": f"Credit score of {credit_score} is in the marginal range (600–699)", "severity": "info"})
    else:
        factors.append({"text": f"Credit score of {credit_score} is in the acceptable range (≥700)", "severity": "ok"})

    # Employment tenure
    if employment_years < 1:
        factors.append({"text": f"Employment tenure of {employment_years} yrs indicates unstable income", "severity": "warn"})
    elif employment_years < 2:
        factors.append({"text": f"Employment tenure of {employment_years} yrs is below the 2-year stability threshold", "severity": "warn"})
    else:
        factors.append({"text": f"Employment tenure of {employment_years} yrs indicates stable income history", "severity": "ok"})

    # Loan-to-income ratio
    if income > 0 and loan_amount > 0:
        lti = loan_amount / income
        if lti > 0.40:
            factors.append({"text": f"Loan amount is {lti*100:.0f}% of annual income — elevated relative size", "severity": "warn"})
        elif lti > 0.25 and employment_years < 2:
            factors.append({"text": f"Loan size ({lti*100:.0f}% of income) is elevated given short employment tenure", "severity": "warn"})
        elif lti <= 0.20:
            factors.append({"text": f"Loan size is modest relative to income ({lti*100:.0f}%)", "severity": "ok"})

    # Notes-based signals
    if any(w in notes for w in ["freelanc", "self-employ", "contract", "gig"]):
        factors.append({"text": "Self-employment or freelance income carries higher income variability risk", "severity": "warn"})
    if any(w in notes for w in ["bankrupt", "bankruptcy"]):
        factors.append({"text": "Recent bankruptcy history warrants additional underwriter review", "severity": "warn"})
    if any(w in notes for w in ["job change", "recent job", "new job"]):
        factors.append({"text": "Recent employment change introduces short-term income uncertainty", "severity": "info"})

    return factors[:6]


# NEW: Policy Checks — PART 3 ─────────────────────────────────────────────────

def build_policy_checks(case: dict) -> list[dict]:
    """
    Rule-based policy check table. Returns list of dicts:
    {rule, description, status} where status is 'Pass'|'Review'|'Fail'.
    """
    dti              = case.get("dti")
    credit_score     = case.get("credit_score")
    employment_years = case.get("employment_years")
    income           = case.get("income")
    loan_amount      = case.get("loan_amount") or 0

    checks = []

    # DTI hard reject
    if dti is None:
        checks.append({"rule": "DTI > 50% (hard reject)", "desc": "Automatic rejection threshold", "status": "Review"})
    elif dti > 50:
        checks.append({"rule": "DTI > 50% (hard reject)", "desc": "Automatic rejection threshold", "status": "Fail"})
    else:
        checks.append({"rule": "DTI > 50% (hard reject)", "desc": "Automatic rejection threshold", "status": "Pass"})

    # DTI soft threshold
    if dti is None:
        checks.append({"rule": "DTI > 43% (policy limit)", "desc": "Requires compensating factors", "status": "Review"})
    elif dti > 43:
        checks.append({"rule": "DTI > 43% (policy limit)", "desc": "Requires compensating factors", "status": "Review"})
    else:
        checks.append({"rule": "DTI > 43% (policy limit)", "desc": "Requires compensating factors", "status": "Pass"})

    # Credit score
    if credit_score is None:
        checks.append({"rule": "Credit score ≥ 600", "desc": "Minimum creditworthiness threshold", "status": "Review"})
    elif credit_score < 600:
        checks.append({"rule": "Credit score ≥ 600", "desc": "Minimum creditworthiness threshold", "status": "Fail"})
    else:
        checks.append({"rule": "Credit score ≥ 600", "desc": "Minimum creditworthiness threshold", "status": "Pass"})

    # Employment tenure
    if employment_years is None:
        checks.append({"rule": "Employment ≥ 2 years", "desc": "Income stability indicator", "status": "Review"})
    elif employment_years < 2:
        checks.append({"rule": "Employment ≥ 2 years", "desc": "Income stability indicator", "status": "Review"})
    else:
        checks.append({"rule": "Employment ≥ 2 years", "desc": "Income stability indicator", "status": "Pass"})

    # Loan-to-income with short tenure (the BL-04 rule)
    if income and income > 0 and employment_years is not None:
        lti = loan_amount / income
        if employment_years < 2 and lti > 0.25:
            checks.append({"rule": "Loan-to-income < 25% if tenure < 2 yrs", "desc": f"Loan is {lti*100:.0f}% of income with {employment_years} yr tenure", "status": "Review"})
        else:
            checks.append({"rule": "Loan-to-income < 25% if tenure < 2 yrs", "desc": "No elevated loan-to-income risk given tenure", "status": "Pass"})

    # Critical fields present
    missing = [f for f, v in [("income", income), ("credit score", credit_score), ("DTI", dti)] if v is None]
    if missing:
        checks.append({"rule": "No missing critical fields", "desc": f"Missing: {', '.join(missing)}", "status": "Fail"})
    else:
        checks.append({"rule": "No missing critical fields", "desc": "All required fields provided", "status": "Pass"})

    return checks


def render_policy_checks(checks: list[dict]) -> str:
    status_badge = {
        "Pass":   '<span class="badge badge-pass">Pass</span>',
        "Review": '<span class="badge badge-review">Review</span>',
        "Fail":   '<span class="badge badge-fail">Fail</span>',
    }
    rows = ""
    for c in checks:
        rows += f"""
        <tr>
            <td>
                <div class="policy-rule-text">{c["rule"]}</div>
                <div class="policy-desc-text">{c["desc"]}</div>
            </td>
            <td style="text-align:right; white-space:nowrap;">{status_badge.get(c["status"], c["status"])}</td>
        </tr>"""
    return f"""
    <table class="policy-table">
        <thead><tr><th>Policy Rule</th><th style="text-align:right;">Status</th></tr></thead>
        <tbody>{rows}</tbody>
    </table>"""


def render_risk_factors(factors: list[dict]) -> str:
    dot_color = {"warn": "#991B1B", "ok": "#166534", "info": "#B45309"}
    items = ""
    for f in factors:
        col = dot_color.get(f["severity"], "#6B7280")
        items += f"""
        <div class="risk-factor-item">
            <div class="risk-dot" style="background:{col};"></div>
            <span>{f["text"]}</span>
        </div>"""
    return items


# ── Header ────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="app-header">
  <div class="app-title">Loan Decision Copilot</div>
  <div class="app-sub">Risk scoring and decision support for loan officers</div>
  <div class="app-notice">Synthetic data for demonstration purposes only</div>
</div>
""", unsafe_allow_html=True)

# ── KPI row ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="kpi-row">
  <div class="kpi-card">
    <div class="kpi-value">{kpi["accuracy"]}</div>
    <div class="kpi-label">System Accuracy</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">{kpi["escalation"]}</div>
    <div class="kpi-label">Escalation Correctness</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">{kpi["judge_pass"]}</div>
    <div class="kpi-label">Evaluation Pass Rate</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">{kpi["judge_score"]}</div>
    <div class="kpi-label">Avg Evaluation Score</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
# PART 6: Rename Tab 2
tab1, tab2 = st.tabs(["Live Decision Tool", "Validation Results"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Live Decision Tool
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    col_input, col_result = st.columns([1, 1], gap="large")

    # ── Left: Input form (unchanged) ──────────────────────────────────────────
    with col_input:
        st.markdown('<div class="sec-header">Borrower Profile</div>', unsafe_allow_html=True)

        with st.form("borrower_form"):
            income = st.number_input(
                "Annual Income (USD)",
                min_value=0, max_value=1_000_000,
                value=75000, step=1000,
                help="Gross annual income in USD",
            )
            credit_score = st.number_input(
                "Credit Score",
                min_value=300, max_value=850,
                value=700, step=1,
                help="FICO credit score (300–850)",
            )
            dti = st.number_input(
                "Debt-to-Income Ratio (%)",
                min_value=0.0, max_value=100.0,
                value=30.0, step=0.5,
                format="%.1f",
                help="Monthly debt payments ÷ gross monthly income × 100",
            )
            employment_years = st.number_input(
                "Employment Tenure (years)",
                min_value=0.0, max_value=50.0,
                value=3.0, step=0.5,
                format="%.1f",
                help="Years at current employer",
            )
            loan_amount = st.number_input(
                "Loan Amount Requested (USD)",
                min_value=1000, max_value=500_000,
                value=20000, step=500,
                help="Total loan amount requested",
            )
            outstanding_debt = st.number_input(
                "Outstanding Debt (USD)",
                min_value=0, max_value=1_000_000,
                value=10000, step=500,
                help="Total existing debt balance",
            )
            notes = st.text_input(
                "Additional Notes (optional)",
                value="",
                placeholder="e.g. freelancer, recent job change, bankruptcy history…",
            )
            submitted = st.form_submit_button("Assess Application")

    # ── Right: Output ─────────────────────────────────────────────────────────
    with col_result:
        st.markdown('<div class="sec-header">Decision Output</div>', unsafe_allow_html=True)

        if not submitted:
            st.markdown(
                '<div style="padding:2.5rem 1.75rem; color:#9CA3AF; '
                'background:#FFFFFF; border:1px solid #D1D5DB; border-radius:8px; '
                'box-shadow:0 1px 3px rgba(0,0,0,0.08), 0 4px 12px rgba(0,0,0,0.06);">'
                '<div style="font-size:0.95rem; font-weight:600; color:#374151; margin-bottom:0.75rem;">Ready to assess</div>'
                '<div style="font-size:0.85rem; color:#6B7280; margin-bottom:1.25rem;">Complete the borrower profile and click Assess Application.</div>'
                '<div style="border-top:1px solid #F3F4F6; padding-top:1rem;">'
                '<div style="font-size:0.72rem; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; color:#9CA3AF; margin-bottom:0.6rem;">Assessment Pipeline</div>'
                '<div style="font-size:0.82rem; color:#6B7280; line-height:1.9;">'
                '① &nbsp;Statistical risk model scores default probability<br>'
                '② &nbsp;Decision engine applies policy thresholds and generates explanation<br>'
                '③ &nbsp;Governance layer checks confidence and flags missing data<br>'
                '④ &nbsp;Final recommendation routed to officer or escalated for review'
                '</div></div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            # Build case dict — unchanged
            case = {
                "id": "live_input",
                "category": "live",
                "income":           income if income > 0 else None,
                "credit_score":     credit_score if credit_score > 0 else None,
                "dti":              dti if dti > 0 else None,
                "employment_years": employment_years,
                "loan_amount":      loan_amount,
                "outstanding_debt": outstanding_debt,
                "notes":            notes.strip() or "None",
                "ground_truth":     "unknown",
                "gt_confidence":    "n/a",
                "gt_reasoning":     "Live input — no ground truth available.",
            }

            with st.spinner("Analyzing application…"):
                t0 = time.time()
                risk_model = load_model()
                client     = load_client()

                # Layer 1 — ML
                risk_score = risk_model.predict_proba(case)
                risk_band  = risk_model.risk_band(risk_score)

                # Layer 2 — Decision engine
                llm_result = call_llm_decision(client, case, risk_score, risk_band)

                # Layer 3 — Governance
                routing = apply_governance(llm_result, risk_score, case)

                # Final decision (mirrors full_system.py)
                final_decision = (
                    "escalate" if routing["route"] == "ESCALATE"
                    else llm_result["decision"]
                )
                total_ms = round((time.time() - t0) * 1000)

            conf  = llm_result["confidence"]
            route = routing["route"]
            decision_label = {
                "approve":  "Approve",
                "reject":   "Reject",
                "escalate": "Escalate for Review",
            }.get(final_decision, final_decision.title())

            # ── PART 4: Decision Summary card ─────────────────────────────────
            conf_route_line = f"{conf.title()} confidence  ·  {route.title()}"
            st.markdown(f"""
            <div class="decision-card">
                <div class="decision-label">Recommendation</div>
                <div class="decision-value decision-{final_decision}">{decision_label}</div>
                <div class="decision-secondary">{conf_route_line}</div>
            </div>
            """, unsafe_allow_html=True)

            # ── PART 1+2+3: Risk & Signals section ───────────────────────────
            st.markdown('<div class="sec-header" style="margin-top:1.375rem;">Risk &amp; Signals</div>', unsafe_allow_html=True)
            gauge_color = {"low": "#166534", "medium": "#B45309", "high": "#991B1B"}.get(risk_band, "#6B7280")
            gauge_pct   = int(risk_score * 100)
            risk_factors = build_risk_factors(case, risk_score, risk_band)
            policy_checks = build_policy_checks(case)

            st.markdown(f"""
            <div class="info-card">
                <div class="info-card-title">Default Risk Score</div>
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
                    <span style="font-size:0.85rem; color:#6B7280;">Estimated default probability</span>
                    <span style="font-size:1.05rem; font-weight:700; color:#111827;">
                        {risk_score:.3f} &nbsp;<span class="badge badge-{risk_band}">{risk_band.title()} Risk</span>
                    </span>
                </div>
                <div class="prog-outer">
                    <div class="prog-inner" style="width:{gauge_pct}%; background:{gauge_color};"></div>
                </div>
                <div class="detail-text" style="margin-top:0.35rem;">0 = no default risk &nbsp;·&nbsp; 1 = certain default</div>
            </div>
            """, unsafe_allow_html=True)

            # NEW: Risk Factors card
            st.markdown(
                f'<div class="info-card">'
                f'<div class="info-card-title">Risk Factors</div>'
                f'{render_risk_factors(risk_factors)}'
                f'</div>',
                unsafe_allow_html=True,
            )

            # NEW: Policy Checks card
            st.markdown(
                f'<div class="info-card">'
                f'<div class="info-card-title">Policy Checks</div>'
                f'{render_policy_checks(policy_checks)}'
                f'</div>',
                unsafe_allow_html=True,
            )

            # ── Governance & Review section ───────────────────────────────────
            st.markdown('<div class="sec-header" style="margin-top:1.375rem;">Governance &amp; Review</div>', unsafe_allow_html=True)
            if routing["flags"]:
                flags_html = "".join(f'<span class="flag">{f}</span>' for f in routing["flags"])
                st.markdown(f'<div class="route-bar route-{route}"><strong>Requires Human Review</strong> &nbsp; {flags_html}</div>', unsafe_allow_html=True)
                for reason in routing["review_reasons"]:
                    st.warning(reason, icon="⚠️")
            else:
                st.markdown('<div class="route-bar route-PROCEED">✓ &nbsp; No review flags triggered. Application may proceed.</div>', unsafe_allow_html=True)

            # ── Policy Explanation ────────────────────────────────────────────
            # PART 5: renamed from "Policy-Grounded Explanation" → "Policy Explanation"
            st.markdown('<div class="sec-header" style="margin-top:1.375rem;">Explanation</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="info-card">
                <div class="info-card-title">Policy Explanation</div>
                <div class="info-card-body">{llm_result["reason"]}</div>
            </div>
            """, unsafe_allow_html=True)

            if llm_result.get("missing_info"):
                st.markdown(
                    f'<div class="detail-text" style="margin-bottom:0.875rem;">'
                    f'⚠ Missing / unverifiable: {llm_result["missing_info"]}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # ── Technical Details (unchanged, collapsed) ──────────────────────
            # PART 5: AI terminology only inside this expander
            with st.expander("Show technical details"):
                st.markdown(f"""
                | Field | Value |
                |---|---|
                | Risk score | {risk_score:.4f} |
                | Risk band | {risk_band} |
                | Model confidence | {conf} |
                | Governance route | {route} |
                | Flags | {", ".join(routing["flags"]) or "none"} |
                | Input tokens | {llm_result.get("input_tokens", "—")} |
                | Output tokens | {llm_result.get("output_tokens", "—")} |
                | LLM latency | {llm_result.get("latency_ms", "—")} ms |
                | Total latency | {total_ms} ms |
                """)
                if llm_result.get("reasoning_trace"):
                    st.markdown("**Reasoning trace:**")
                    st.markdown(f'<div class="detail-text">{llm_result["reasoning_trace"]}</div>', unsafe_allow_html=True)

            st.markdown(
                '<div class="detail-text" style="margin-top:1rem; padding-top:0.75rem; border-top:1px solid #F3F4F6;">'
                'Evaluation scoring is available in the <strong>Validation Results</strong> tab.'
                '</div>',
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Validation Results (renamed from Evaluation Demo)
# ══════════════════════════════════════════════════════════════════════════════

WHY_THIS_MATTERS = {
    "BL-04": "This case demonstrates the system's handling of borderline risk profiles where no hard threshold is violated. After policy refinement, the model correctly escalates for human review instead of auto-approving — showing how targeted prompt engineering resolves soft-signal failures.",
    "CR-02": "This case shows how the full system outperforms the baseline on clear rejections. Without explicit policy thresholds, the baseline incorrectly escalated; the full system correctly rejects based on DTI and credit score criteria.",
    "CR-04": "A DTI above 43% with credit below 600 is a clear policy violation, yet the baseline escalated rather than rejected. This case illustrates how explicit threshold reasoning enforces policy the baseline's minimal prompt cannot.",
    "MD-01": "Missing employment and debt data triggers an automatic escalation rule. This case validates the governance layer's missing-data detection — a critical safety boundary in any real deployment.",
    "EC-01": "A high-income borrower with DTI above the policy limit and significant assets. The system correctly escalates for human review rather than forcing a binary outcome — demonstrating the 'prefer escalate over approve' rule in action.",
}
DEFAULT_WHY = "This case tests a specific aspect of the system's decision-making. The evaluation scores below reflect how well the output meets policy standards across accuracy, completeness, and actionability."

with tab2:
    st.markdown(
        '<div style="font-size:0.875rem; color:#6B7280; margin-bottom:1.25rem;">'
        'Select a test case to run the full assessment pipeline and review automated evaluation scores.'
        '</div>',
        unsafe_allow_html=True,
    )

    case_ids    = [c["id"] for c in TEST_CASES]
    case_labels = [f"{c['id']}  —  {c['category'].replace('_', ' ').title()}" for c in TEST_CASES]
    bl04_index  = case_ids.index("BL-04") if "BL-04" in case_ids else 0
    selected_label = st.selectbox("Select Test Case", options=case_labels, index=bl04_index)
    selected_id    = case_ids[case_labels.index(selected_label)]
    selected_case  = next(c for c in TEST_CASES if c["id"] == selected_id)

    # Check if saved results exist for this case
    _fs_path    = "results/full_system_results.json"
    _judge_path = "results/judge_full.json"
    _has_saved  = os.path.exists(_fs_path) and os.path.exists(_judge_path)

    col_btn1, col_btn2 = st.columns([1, 3], gap="small")
    with col_btn1:
        run_eval = st.button("Run Full Evaluation")
    with col_btn2:
        load_saved = st.button("Load Saved Results", disabled=not _has_saved,
                               help="Load pre-computed results from results/ folder (faster, no API cost)" if _has_saved
                               else "No saved results found — run full_system.py and run_judge.py first")

    # ── Resolve results: saved or live ───────────────────────────────────────
    eval_result = None   # dict with keys: final_decision, llm_result, routing, judge, source

    if load_saved and _has_saved:
        try:
            with open(_fs_path) as f:
                fs_all = {r["id"]: r for r in json.load(f)}
            with open(_judge_path) as f:
                jd_all = {r["case_id"]: r for r in json.load(f)}

            fs_r  = fs_all.get(selected_id)
            jd_r  = jd_all.get(selected_id)

            if fs_r and jd_r:
                # Reconstruct minimal llm_result and routing shapes for display
                _llm = {
                    "decision":   fs_r.get("full_system_decision"),
                    "confidence": fs_r.get("full_system_confidence"),
                    "reason":     fs_r.get("reason", ""),
                    "missing_info": fs_r.get("missing_info", ""),
                    "reasoning_trace": fs_r.get("reasoning_trace", ""),
                    "input_tokens":  fs_r.get("input_tokens", "—"),
                    "output_tokens": fs_r.get("output_tokens", "—"),
                    "latency_ms":    fs_r.get("latency_ms", "—"),
                }
                _routing = {
                    "route":          fs_r.get("full_system_route", "PROCEED"),
                    "flags":          fs_r.get("full_system_flags", []),
                    "review_reasons": fs_r.get("full_system_review_reasons", []),
                }
                eval_result = {
                    "final_decision": fs_r.get("full_system_decision"),
                    "llm_result":     _llm,
                    "routing":        _routing,
                    "judge":          jd_r,
                    "source":         "saved",
                }
            else:
                st.warning(f"No saved results found for {selected_id}. Click Run Full Evaluation instead.")
        except Exception as e:
            st.error(f"Could not load saved results: {e}")

    elif run_eval:
        with st.spinner("Running assessment pipeline and evaluation…"):
            risk_model = load_model()
            client     = load_client()

            risk_score = risk_model.predict_proba(selected_case)
            risk_band  = risk_model.risk_band(risk_score)
            llm_result = call_llm_decision(client, selected_case, risk_score, risk_band)
            routing    = apply_governance(llm_result, risk_score, selected_case)
            final_decision = (
                "escalate" if routing["route"] == "ESCALATE"
                else llm_result["decision"]
            )
            system_result = {
                "full_system_decision":   final_decision,
                "full_system_confidence": llm_result["confidence"],
                "full_system_route":      routing["route"],
                "full_system_flags":      routing["flags"],
                "reason":                 llm_result["reason"],
                "missing_info":           llm_result.get("missing_info", ""),
            }
            judge = run_judge(client, selected_case, system_result)

        eval_result = {
            "final_decision": final_decision,
            "llm_result":     llm_result,
            "routing":        routing,
            "judge":          judge,
            "source":         "live",
        }

    # ── Render results ────────────────────────────────────────────────────────
    if eval_result:
        final_decision = eval_result["final_decision"]
        llm_result     = eval_result["llm_result"]
        routing        = eval_result["routing"]
        judge          = eval_result["judge"]

        if eval_result["source"] == "saved":
            st.markdown(
                '<div class="detail-text" style="margin-bottom:0.75rem; color:#6B7280;">'
                '✓ &nbsp;Loaded from saved results — no API call made.'
                '</div>',
                unsafe_allow_html=True,
            )

        col_case, col_eval = st.columns([1, 1], gap="large")
        with col_case:
            st.markdown('<div class="sec-header">Borrower Case</div>', unsafe_allow_html=True)

            income_val = f"${selected_case.get('income', 0):,}" if selected_case.get("income") else "Not provided"
            st.markdown(f"""
            <div class="info-card">
                <div class="info-card-title">Profile — {selected_case["id"]} &nbsp;
                    <span class="badge badge-neutral">{selected_case.get("category","").replace("_"," ").title()}</span>
                    <span class="badge badge-neutral">{selected_case.get("difficulty","").title()}</span>
                </div>
                <div class="info-card-body">
                    <table style="width:100%; font-size:0.85rem; border-collapse:collapse;">
                        <tr><td style="color:#6B7280; padding:0.2rem 0; width:45%;">Annual Income</td><td style="font-weight:500;">{income_val}</td></tr>
                        <tr><td style="color:#6B7280; padding:0.2rem 0;">Credit Score</td><td style="font-weight:500;">{selected_case.get("credit_score", "Not provided")}</td></tr>
                        <tr><td style="color:#6B7280; padding:0.2rem 0;">DTI Ratio</td><td style="font-weight:500;">{selected_case.get("dti", "Not provided")}{"%" if selected_case.get("dti") else ""}</td></tr>
                        <tr><td style="color:#6B7280; padding:0.2rem 0;">Employment</td><td style="font-weight:500;">{selected_case.get("employment_years", "Not provided")} {"yrs" if selected_case.get("employment_years") else ""}</td></tr>
                        <tr><td style="color:#6B7280; padding:0.2rem 0;">Loan Amount</td><td style="font-weight:500;">${selected_case.get("loan_amount", 0):,}</td></tr>
                        <tr><td style="color:#6B7280; padding:0.2rem 0;">Notes</td><td style="font-weight:500; color:#374151;">{selected_case.get("notes", "—")}</td></tr>
                    </table>
                </div>
            </div>
            """, unsafe_allow_html=True)

            gt    = selected_case["ground_truth"]
            match = final_decision == gt
            match_icon  = "✓" if match else "✗"
            match_color = "#166534" if match else "#991B1B"
            match_bg    = "#DCFCE7" if match else "#FEE2E2"
            match_label = "Match" if match else "Mismatch"

            st.markdown(f"""
            <div class="info-card">
                <div class="info-card-title">Decision Comparison</div>
                <div class="comparison-row">
                    <div class="comparison-cell">
                        <div class="comparison-label">Ground Truth</div>
                        <span class="badge badge-{gt}" style="font-size:0.8rem; padding:0.3rem 0.75rem;">{gt.title()}</span>
                        <div style="font-size:0.72rem; color:#6B7280; margin-top:0.3rem;">{selected_case["gt_confidence"].title()} confidence</div>
                    </div>
                    <div class="comparison-cell">
                        <div class="comparison-label">System Output</div>
                        <span class="badge badge-{final_decision}" style="font-size:0.8rem; padding:0.3rem 0.75rem;">{final_decision.title()}</span>
                        <div style="font-size:0.72rem; color:#6B7280; margin-top:0.3rem;">{llm_result["confidence"].title()} confidence</div>
                    </div>
                    <div style="display:flex; align-items:center; padding-top:1.2rem;">
                        <div style="background:{match_bg}; color:{match_color}; font-weight:700; font-size:1rem;
                                    padding:0.3rem 0.6rem; border-radius:5px;">
                            {match_icon} {match_label}
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="info-card">
                <div class="info-card-title">Policy Explanation</div>
                <div class="info-card-body">{llm_result["reason"]}</div>
            </div>
            """, unsafe_allow_html=True)

        with col_eval:
            st.markdown('<div class="sec-header">Automated Evaluation Results</div>', unsafe_allow_html=True)

            passed     = judge["overall"]["pass"]
            pass_label = "Pass" if passed else "Fail"
            pass_color = "#166534" if passed else "#991B1B"
            pass_bg    = "#DCFCE7" if passed else "#FEE2E2"

            st.markdown(f"""
            <div class="pass-badge" style="background:{pass_bg}; color:{pass_color};">
                {"✓" if passed else "✗"} &nbsp; Overall: {pass_label}
            </div>
            """, unsafe_allow_html=True)

            dims = {
                "decision_accuracy":    "Decision Accuracy",
                "explanation_accuracy": "Explanation Accuracy",
                "completeness":         "Completeness",
                "actionability":        "Actionability",
            }

            cells_html = ""
            for key, label in dims.items():
                score   = judge[key]["score"]
                why     = judge[key]["why"]
                cls     = "score-pass" if score >= 4 else "score-fail"
                val_col = "#166534" if score >= 4 else "#991B1B"
                cells_html += (
                    f'<div class="score-card {cls}" title="{why}">'
                    f'<div class="score-dim">{label}</div>'
                    f'<div class="score-val" style="color:{val_col};">{score}'
                    f'<span style="font-size:0.875rem; font-weight:400; color:#9CA3AF;"> / 5</span></div>'
                    f'</div>'
                )
            st.markdown(f'<div class="score-grid">{cells_html}</div>', unsafe_allow_html=True)

            st.markdown('<hr class="sep">', unsafe_allow_html=True)
            st.markdown('<div style="font-size:0.72rem; font-weight:600; color:#6B7280; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:0.5rem;">Score Rationale</div>', unsafe_allow_html=True)

            for key, label in dims.items():
                score = judge[key]["score"]
                why   = judge[key]["why"]
                dot   = "#166534" if score >= 4 else "#991B1B"
                st.markdown(f"""
                <div class="dim-row">
                    <div class="dim-name">
                        <span style="display:inline-block; width:8px; height:8px; border-radius:50%;
                               background:{dot}; margin-right:0.4rem; vertical-align:middle;"></span>
                        {label} &nbsp;<span style="font-weight:400; color:#6B7280;">{score}/5</span>
                    </div>
                    <div class="dim-why">{why}</div>
                </div>
                """, unsafe_allow_html=True)

            if not passed and judge["overall"]["blocking_issues"]:
                st.markdown('<hr class="sep">', unsafe_allow_html=True)
                st.markdown('<div style="font-size:0.72rem; font-weight:600; color:#991B1B; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:0.5rem;">Blocking Issues</div>', unsafe_allow_html=True)
                for issue in judge["overall"]["blocking_issues"]:
                    st.error(issue)

            why_text = WHY_THIS_MATTERS.get(selected_id, DEFAULT_WHY)
            st.markdown(f"""
            <div class="why-matters">
                <div class="why-matters-title">Why this matters</div>
                <div class="why-matters-body">{why_text}</div>
            </div>
            """, unsafe_allow_html=True)
