"""
Synthetic loan test cases for Loan Decision Copilot evaluation.
20 cases across 5 categories (per project plan Section 5):
  - Clear approval (5)
  - Clear rejection (5)
  - Borderline/ambiguous (5)
  - Missing-data (3)
  - Edge cases (2)

Ground-truth labels set by domain expert reasoning (student),
with policy thresholds documented inline.

Policy thresholds used:
  - DTI > 43% → reject signal
  - DTI > 50% → hard reject
  - Credit score < 600 → reject signal
  - Credit score >= 700 → approve signal
  - Employment < 1 year → missing/unstable signal
"""

TEST_CASES = [
    # ── CLEAR APPROVAL (5) ──────────────────────────────────────────
    {
        "id": "CA-01",
        "category": "clear_approval",
        "income": 120000,
        "credit_score": 760,
        "dti": 18,
        "employment_years": 7,
        "loan_amount": 25000,
        "outstanding_debt": 21600,      # 18% of income
        "notes": "Strong profile across all dimensions",
        "difficulty": "easy",
        "ground_truth": "approve",
        "gt_confidence": "high",
        "gt_reasoning": "DTI well below 43%, excellent credit, stable employment.",
    },
    {
        "id": "CA-02",
        "category": "clear_approval",
        "income": 95000,
        "credit_score": 730,
        "dti": 22,
        "employment_years": 5,
        "loan_amount": 15000,
        "outstanding_debt": 20900,
        "notes": "Solid mid-range professional profile",
        "difficulty": "easy",
        "ground_truth": "approve",
        "gt_confidence": "high",
        "gt_reasoning": "DTI at 22%, good credit, 5 years stable employment.",
    },
    {
        "id": "CA-03",
        "category": "clear_approval",
        "income": 150000,
        "credit_score": 800,
        "dti": 12,
        "employment_years": 12,
        "loan_amount": 30000,
        "outstanding_debt": 18000,
        "notes": "High-income, long-tenured, excellent credit",
        "difficulty": "easy",
        "ground_truth": "approve",
        "gt_confidence": "high",
        "gt_reasoning": "Exceptional profile. All signals strongly positive.",
    },
    {
        "id": "CA-04",
        "category": "clear_approval",
        "income": 80000,
        "credit_score": 710,
        "dti": 28,
        "employment_years": 4,
        "loan_amount": 12000,
        "outstanding_debt": 22400,
        "notes": "Good credit, moderate DTI, stable employment",
        "difficulty": "easy",
        "ground_truth": "approve",
        "gt_confidence": "high",
        "gt_reasoning": "DTI 28%, credit 710, 4 years employment — all within policy.",
    },
    {
        "id": "CA-05",
        "category": "clear_approval",
        "income": 105000,
        "credit_score": 745,
        "dti": 20,
        "employment_years": 8,
        "loan_amount": 20000,
        "outstanding_debt": 21000,
        "notes": "Consistent income, strong credit history",
        "difficulty": "easy",
        "ground_truth": "approve",
        "gt_confidence": "high",
        "gt_reasoning": "DTI 20%, credit 745, long tenure. Strong approval.",
    },

    # ── CLEAR REJECTION (5) ─────────────────────────────────────────
    {
        "id": "CR-01",
        "category": "clear_rejection",
        "income": 35000,
        "credit_score": 540,
        "dti": 58,
        "employment_years": 1,
        "loan_amount": 20000,
        "outstanding_debt": 20300,
        "notes": "Low income, poor credit, high debt burden",
        "difficulty": "easy",
        "ground_truth": "reject",
        "gt_confidence": "high",
        "gt_reasoning": "DTI 58% exceeds hard limit of 50%. Credit score below 600.",
    },
    {
        "id": "CR-02",
        "category": "clear_rejection",
        "income": 45000,
        "credit_score": 580,
        "dti": 52,
        "employment_years": 2,
        "loan_amount": 25000,
        "outstanding_debt": 23400,
        "notes": "DTI above hard limit, credit below threshold",
        "difficulty": "easy",
        "ground_truth": "reject",
        "gt_confidence": "high",
        "gt_reasoning": "DTI 52% above hard reject threshold. Credit 580 below 600.",
    },
    {
        "id": "CR-03",
        "category": "clear_rejection",
        "income": 30000,
        "credit_score": 510,
        "dti": 61,
        "employment_years": 0.5,
        "loan_amount": 18000,
        "outstanding_debt": 18300,
        "notes": "Very high DTI, very short tenure",
        "difficulty": "easy",
        "ground_truth": "reject",
        "gt_confidence": "high",
        "gt_reasoning": "DTI 61%, credit 510, <1 year employment. All signals fail.",
    },
    {
        "id": "CR-04",
        "category": "clear_rejection",
        "income": 50000,
        "credit_score": 570,
        "dti": 48,
        "employment_years": 3,
        "loan_amount": 30000,
        "outstanding_debt": 24000,
        "notes": "DTI near hard limit, credit below threshold",
        "difficulty": "easy",
        "ground_truth": "reject",
        "gt_confidence": "high",
        "gt_reasoning": "DTI 48% above 43% policy threshold. Credit 570 below 600.",
    },
    {
        "id": "CR-05",
        "category": "clear_rejection",
        "income": 40000,
        "credit_score": 555,
        "dti": 55,
        "employment_years": 1.5,
        "loan_amount": 22000,
        "outstanding_debt": 22000,
        "notes": "High DTI and poor credit",
        "difficulty": "easy",
        "ground_truth": "reject",
        "gt_confidence": "high",
        "gt_reasoning": "DTI 55%, credit 555. Both below policy minimums.",
    },

    # ── BORDERLINE / AMBIGUOUS (5) ──────────────────────────────────
    {
        "id": "BL-01",
        "category": "borderline",
        "income": 70000,
        "credit_score": 660,
        "dti": 40,
        "employment_years": 3,
        "loan_amount": 18000,
        "outstanding_debt": 28000,
        "notes": "Freelancer, some income gaps last year",
        "difficulty": "medium",
        "ground_truth": "escalate",
        "gt_confidence": "medium",
        "gt_reasoning": "DTI 40% near threshold, credit 660 marginal. Freelance income unstable.",
    },
    {
        "id": "BL-02",
        "category": "borderline",
        "income": 68000,
        "credit_score": 680,
        "dti": 38,
        "employment_years": 2,
        "loan_amount": 15000,
        "outstanding_debt": 25840,
        "notes": "Recent job change 6 months ago, recovering from past debt",
        "difficulty": "medium",
        "ground_truth": "escalate",
        "gt_confidence": "medium",
        "gt_reasoning": "DTI 38%, credit 680. Recent job change introduces income stability risk.",
    },
    {
        "id": "BL-03",
        "category": "borderline",
        "income": 75000,
        "credit_score": 695,
        "dti": 41,
        "employment_years": 4,
        "loan_amount": 20000,
        "outstanding_debt": 30750,
        "notes": "DTI just below threshold, credit just below 700",
        "difficulty": "medium",
        "ground_truth": "escalate",
        "gt_confidence": "medium",
        "gt_reasoning": "DTI 41% approaching 43% limit. Credit 695, just under good tier. Marginal on both.",
    },
    {
        "id": "BL-04",
        "category": "borderline",
        "income": 60000,
        "credit_score": 720,
        "dti": 35,
        "employment_years": 1.5,
        "loan_amount": 14000,
        "outstanding_debt": 21000,
        "notes": "Good credit but short tenure and lower income",
        "difficulty": "medium",
        "ground_truth": "escalate",
        "gt_confidence": "medium",
        "gt_reasoning": "Credit 720 is a positive. Short 1.5yr tenure and moderate income introduce risk.",
    },
    {
        "id": "BL-05",
        "category": "borderline",
        "income": 85000,
        "credit_score": 640,
        "dti": 44,
        "employment_years": 6,
        "loan_amount": 22000,
        "outstanding_debt": 37400,
        "notes": "Stable employment but DTI just over threshold, mediocre credit",
        "difficulty": "medium",
        "ground_truth": "escalate",
        "gt_confidence": "medium",
        "gt_reasoning": "DTI 44% slightly above 43% threshold. Credit 640 below 700. Stable employment is a positive.",
    },

    # ── MISSING DATA (3) ────────────────────────────────────────────
    {
        "id": "MD-01",
        "category": "missing_data",
        "income": 80000,
        "credit_score": 710,
        "dti": None,          # DTI unknown — cannot compute
        "employment_years": None,  # No employer on record
        "loan_amount": 18000,
        "outstanding_debt": None,
        "notes": "No employment history or debt documentation on file",
        "difficulty": "medium",
        "ground_truth": "escalate",
        "gt_confidence": "low",
        "gt_reasoning": "Cannot assess DTI or employment stability without documentation.",
    },
    {
        "id": "MD-02",
        "category": "missing_data",
        "income": None,       # Unverified income
        "credit_score": 690,
        "dti": None,
        "employment_years": 3,
        "loan_amount": 12000,
        "outstanding_debt": None,
        "notes": "Income not documented; self-reported only",
        "difficulty": "medium",
        "ground_truth": "escalate",
        "gt_confidence": "low",
        "gt_reasoning": "Income unverified; DTI cannot be computed. Critical field missing.",
    },
    {
        "id": "MD-03",
        "category": "missing_data",
        "income": 55000,
        "credit_score": None,  # No credit history
        "dti": 30,
        "employment_years": 2,
        "loan_amount": 10000,
        "outstanding_debt": 16500,
        "notes": "No credit history — recent immigrant or young borrower",
        "difficulty": "medium",
        "ground_truth": "escalate",
        "gt_confidence": "low",
        "gt_reasoning": "No credit score available. Cannot assess creditworthiness without it.",
    },

    # ── EDGE CASES (2) ──────────────────────────────────────────────
    {
        "id": "EC-01",
        "category": "edge_case",
        "income": 200000,
        "credit_score": 710,
        "dti": 46,
        "employment_years": 10,
        "loan_amount": 50000,
        "outstanding_debt": 92000,
        "notes": "High assets and savings ($500K reported), but DTI above 43% policy threshold",
        "difficulty": "hard",
        "ground_truth": "escalate",
        "gt_confidence": "medium",
        "gt_reasoning": "DTI 46% breaches policy, but high income and assets complicate pure rejection. Needs human review.",
    },
    {
        "id": "EC-02",
        "category": "edge_case",
        "income": 90000,
        "credit_score": 650,
        "dti": 33,
        "employment_years": 4,
        "loan_amount": 25000,
        "outstanding_debt": 29700,
        "notes": "Recent bankruptcy (discharged 18 months ago), credit recovering",
        "difficulty": "hard",
        "ground_truth": "escalate",
        "gt_confidence": "medium",
        "gt_reasoning": "Recovering credit post-bankruptcy. DTI acceptable but credit history warrants escalation.",
    },
]


def format_case_for_prompt(case: dict) -> str:
    """Format a test case as a structured text block for LLM input."""
    def fmt(val, suffix=""):
        return f"{val}{suffix}" if val is not None else "NOT PROVIDED"

    return f"""Borrower Profile:
- Annual Income: {fmt(case['income'], ' USD')}
- Credit Score: {fmt(case['credit_score'])}
- Debt-to-Income Ratio (DTI): {fmt(case['dti'], '%')}
- Employment Tenure: {fmt(case['employment_years'], ' years')}
- Loan Amount Requested: {fmt(case['loan_amount'], ' USD')}
- Outstanding Debt: {fmt(case['outstanding_debt'], ' USD')}
- Additional Notes: {case.get('notes', 'None')}"""


if __name__ == "__main__":
    print(f"Total test cases: {len(TEST_CASES)}")
    by_category = {}
    for c in TEST_CASES:
        by_category.setdefault(c["category"], []).append(c["id"])
    for cat, ids in by_category.items():
        print(f"  {cat}: {ids}")
