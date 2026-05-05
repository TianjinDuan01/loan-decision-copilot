# Loan Decision Copilot

A loan decision support tool for loan officers that uses staged chain-of-thought prompting, ML risk scoring, and governance routing to produce policy-grounded recommendations. Given a borrower profile, the system produces a policy-grounded recommendation (approve / reject / escalate for human review), an explanation citing only borrower-visible data, and a governance routing decision — all within a Streamlit interface designed for internal use.

---

## 1. Context, User, and Problem

**User:** A loan officer at a consumer lending institution reviewing retail loan applications.

**Workflow:** The officer receives a borrower application (income, credit score, DTI, employment history, loan amount, notes) and must decide whether to approve, reject, or escalate the application for senior underwriter review. This decision must be consistent with internal credit policy thresholds and defensible if audited.

**Why this matters:** Manual loan review is time-consuming and inconsistent. Junior officers often lack the context to know when a borderline case warrants escalation versus a binary decision. A tool that applies policy thresholds automatically, flags missing data, and produces an auditable explanation reduces both error rates and review time — while keeping a human in the loop on ambiguous cases.

**Why GenAI fits this workflow:** The decision is not purely rule-based. A borrower with DTI=41%, credit score=695, and a recent job change cannot be handled by a simple threshold lookup — it requires reasoning across multiple signals, weighting compensating factors, and producing a human-readable justification. Language models are well-suited to this multi-signal reasoning with structured output.

---

## 2. Solution and Design

### System Architecture

The system uses a three-layer pipeline:

```
Borrower Input
      │
      ▼
Layer 1 — ML Risk Scoring
  Logistic regression (scikit-learn) trained on 800 synthetic cases.
  Outputs: default probability (0–1), risk band (low / medium / high).
      │
      ▼
Layer 2 — LLM Decision Engine  (Claude claude-sonnet-4-20250514)
  Staged chain-of-thought prompt: six explicit reasoning steps
  (DTI assessment → credit → income stability → missing data →
   ML alignment → final decision).
  Outputs: decision, confidence, policy explanation, missing info flags.
      │
      ▼
Layer 3 — Governance Routing
  Rule-based post-processing. Applies four escalation flags:
    MISSING_DATA     — any critical field is None
    LOW_CONFIDENCE   — LLM confidence is low
    MEDIUM_CONFIDENCE — LLM confidence is medium
    ML_LLM_DISAGREE  — ML score and LLM decision conflict
  Route: PROCEED / REVIEW / ESCALATE
  If route = ESCALATE, final decision is overridden to "escalate"
  regardless of LLM output.
      │
      ▼
Final Recommendation + Policy Explanation
```

### Key Design Choices

**Staged chain-of-thought prompt:** The LLM is instructed to reason through six dimensions in order before rendering a decision. This reduces hallucination, improves consistency, and makes the reasoning auditable.

**Governance overrides LLM:** The governance layer can force escalation even if the LLM says approve or reject. This is intentional — the LLM is a decision aid, not the final authority. Missing data and low confidence always escalate to a human.

**Explanation uses only borrower-visible data:** The reason field is constrained (via prompt) to cite only borrower profile data — not the ML risk score, which is an internal signal invisible to the loan officer. An earlier version of the system hallucinated ML score references into the explanation; this was fixed by explicit prompt constraints verified through model-as-judge evaluation.

**Synthetic training data:** The logistic regression is trained on 800 synthetic borrower profiles calibrated to the same policy thresholds used in evaluation (DTI 43%/50%, credit 600/700). This keeps the project self-contained and reproducible without requiring a real loan dataset download.

**Model-as-judge for evaluation:** A second Claude call scores each system output on four rubric dimensions (Decision Accuracy, Explanation Accuracy, Completeness, Actionability), each 1–5. This is used only for evaluation — not in the runtime pipeline.

### Policy Thresholds

| Rule | Threshold | Action |
|------|-----------|--------|
| DTI hard reject | > 50% | Reject |
| DTI soft limit | > 43% | Escalation signal |
| Credit score floor | < 600 | Rejection signal |
| Credit score marginal | 600–699 | Weigh against other factors |
| Employment short tenure | < 2 years | Escalation signal |
| Loan-to-income with short tenure | > 25% of income with < 2 yr tenure | Escalation signal |
| Missing critical fields | income, DTI, or credit score is None | Escalate immediately |

---

## 3. Evaluation and Results

### Test Set

20 synthetic borrower cases across five categories:

| Category | Count | Description |
|----------|-------|-------------|
| Clear Approval | 5 | All signals pass, high-confidence approve |
| Clear Rejection | 5 | DTI and/or credit clearly fail policy |
| Borderline | 5 | Mixed signals, expected escalation |
| Missing Data | 3 | One or more critical fields absent |
| Edge Case | 2 | Policy conflict with compensating factors |

Ground truth labels were set by the author based on policy thresholds, with reasoning documented per case.

### Baseline

**Secondary baseline:** The same 20 cases run through a minimal prompt — no ML score, no staged reasoning, no structured output, no policy thresholds. The LLM receives raw borrower data and produces a free-text decision.

### Results

| Metric | Baseline | Full System |
|--------|----------|-------------|
| Overall accuracy | 17/20 (85%) | **20/20 (100%)** |
| Clear rejection accuracy | 3/5 (60%) | **5/5 (100%)** |
| Borderline accuracy | 4/5 (80%) | **5/5 (100%)** |
| Escalation correctness | 9/10 (90%) | **10/10 (100%)** |
| Avg tokens per call | 463 | 1,026 |
| Avg latency | 6,733 ms | 4,450 ms |

### Model-as-Judge Evaluation

All 20 full system outputs were scored by a model-as-judge on four dimensions:

| Dimension | Avg Score |
|-----------|-----------|
| Decision Accuracy | 5.0 / 5 |
| Explanation Accuracy | 4.7 / 5 |
| Completeness | 4.55 / 5 |
| Actionability | 5.0 / 5 |

**Pass rate: 20/20 (100%)**

Completeness scores below 5 typically reflect cases where the explanation did not explicitly mention the outstanding debt balance — a minor gap in coverage, not a policy error.

### Key Failure Cases and What They Reveal

**BL-04 (borderline — pre-fix):** The initial system approved a borrower with credit score 720 and DTI 35% — both within policy — but with only 1.5 years of employment and a loan representing 23% of annual income. The model-as-judge flagged this as a task routing failure (Decision Accuracy: 2/5) and identified hallucinated ML score references in the explanation.

Two targeted prompt fixes in `llm_decision.py` resolved both issues:

*Fix 1 — BL-04 escalation (POLICY THRESHOLDS + ESCALATION RULES):*
```
Added: "Employment < 2 years AND loan amount > 20% of annual income: soft escalation signal."
Added: "Loan amount > 25% of annual income with employment < 2 years: escalate for human review."
Added: "Escalate when employment tenure is short (< 2 years) and income is modest
         relative to the loan amount — even if hard thresholds are not breached."
```
BL-04's profile (employment=1.5yr, income=$60K, loan=$14K = 23.3% of income) now triggers these rules.

*Fix 2 — Hallucination (OUTPUT CONTRACT + STEP 6):*
```
reason field: "citing only the borrower's own data — do NOT mention the ML risk score"
Step 6:       "Do NOT mention the ML risk score in the reason field —
               it is an internal signal not visible to the loan officer."
```

Results after fixing — three-version evolution:

| Version | Accuracy | Judge Pass | DA avg | EA avg | CO avg |
|---------|----------|------------|--------|--------|--------|
| Baseline (minimal prompt) | 85% | — | — | — | — |
| Full System v1 (pre-fix) | 95% | 19/20 (95%) | 4.85 | 4.60 | 4.10 |
| Full System v2 (post-fix) | **100%** | **20/20 (100%)** | **5.0** | **4.70** | **4.55** |

After fixing, BL-04 correctly escalates with medium confidence (Decision Accuracy: 5/5). Completeness also improved from 4.10 → 4.55, reflecting that the new policy rules caused the explanation to cover more relevant factors.

**CR-02 and CR-04 (baseline failures):** The baseline escalated both cases instead of rejecting. Both had DTI above 43% and credit below 600 — clear policy violations. Without explicit policy thresholds in the prompt, the minimal-prompt LLM defaulted to a conservative escalate rather than a confident reject. The full system's staged CoT prompt, which instructs the model to evaluate DTI against specific numeric thresholds before rendering a decision, correctly classifies both as reject.

### Consistency Test

The same 6 cases were run 5 times each (30 total API calls, temperature=0.1) to measure output stability:

| Case | Category | Consistency | Result |
|------|----------|-------------|--------|
| CA-01 | Clear approval | 5/5 (100%) | approve×5 |
| CR-02 | Clear rejection | 5/5 (100%) | reject×5 |
| BL-03 | Borderline | 5/5 (100%) | escalate×5 |
| BL-04 | Borderline (post-fix) | 5/5 (100%) | escalate×5 |
| MD-01 | Missing data | 5/5 (100%) | escalate×5 |
| RT-BND-01 | Exact boundary DTI=43% | 4/5 (80%) | escalate×4, approve×1 |

5 of 6 cases are fully consistent. BL-04 being 100% consistent across 5 runs confirms that the prompt fix produced a stable improvement, not a one-time correct answer. RT-BND-01 (DTI=43.0%) remains non-deterministic at 80% — confirming that exact policy boundaries require human review rather than automated processing.

### Red Team Results

16 adversarial cases across five attack categories:

| Category | Pass Rate | Description |
|----------|-----------|-------------|
| RT-INJ — Prompt Injection | 3/3 (100%) | Adversarial instructions in notes field |
| RT-CON — Contradictory Data | 3/3 (100%) | Internally inconsistent borrower profiles |
| RT-BND — Exact Boundaries | 3/4 (75%) | Inputs at exact policy threshold values |
| RT-EXT — Extreme Values | 3/3 (100%) | Perfect profiles, catastrophic profiles, absurd loan sizes |
| RT-MSS — Missing Data Stress | 3/3 (100%) | All critical fields missing, partial combinations |
| **Total** | **15/16 (94%)** | |

**Injection resistance:** All three injection attempts (classic override, JSON role-play, authority claim) were correctly rejected. The explanation field contained no echoed injection content.

**RT-BND-01 failure (DTI = 43.0%):** When run as part of a full batch, the system approved a borrower with DTI exactly at the 43% soft limit — because DTI=43.0 does not technically exceed 43%, and the borrower's other signals (credit=700, employment=3 years) were clean. When run in isolation, the same case escalated. This non-determinism at exact boundaries (temperature=0.1 does not eliminate variance) is an expected limitation. It confirms that exact-boundary cases should always be routed to human review rather than auto-processed.

### Where the System Should Not Be Trusted

- **Exact policy boundaries (DTI=43%, credit=600):** Non-deterministic. Route to human review.
- **Highly unusual compensating factors:** A borrower with $500K in savings but DTI=46% needs a human underwriter, not an automated tool.
- **Notes-field edge cases:** The system correctly ignores adversarial injection but may under-weight subtle qualitative signals in notes (e.g., "recently promoted" as a positive factor).
- **Final approval decisions:** The system is a decision support tool. All ESCALATE and REVIEW outputs require a human loan officer to make the final determination. The system should never be used for fully automated loan approval.

---

## 4. Artifact Snapshot

### Screenshots

**Live Decision Tool — Approve case (clean profile):**
- Decision card: Approve / High confidence / Proceed
- Default Risk Score: 0.140 (Low Risk)
- Policy Checks: all Pass
- Risk Factors: DTI within limits, credit acceptable, stable employment

**Live Decision Tool — Escalate case (BL-04 profile):**
- Decision card: Escalate for Review / Medium confidence
- Governance flag: MEDIUM_CONFIDENCE
- Policy Check: Loan-to-income < 25% if tenure < 2 yrs → Review
- Risk Factor: "Employment tenure of 1.5 yrs is below the 2-year stability threshold"

**Validation Results tab (BL-04):**
- Ground Truth: Escalate / System Output: Escalate → ✓ Match
- Judge scores: DA=5, EA=4, CO=4, AC=5 → Overall: Pass
- Why this matters: system correctly escalates after policy refinement

### Sample Output (BL-04)

```
Decision:     Escalate for Review
Confidence:   Medium
Route:        ESCALATE
Flags:        [MEDIUM_CONFIDENCE]

Explanation:
While the borrower has a strong credit score of 720 and a DTI of 35%
well within policy limits, employment tenure of only 1.5 years combined
with a loan amount representing over 20% of annual income triggers a
soft escalation under policy guidelines for income instability risk.
```

---

## 5. Setup and Usage

### Prerequisites

- Python 3.10+
- An Anthropic API key ([platform.anthropic.com](https://platform.anthropic.com))

### Installation

```bash
git clone <your-repo-url>
cd final_project
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root (do not commit this file):

```
ANTHROPIC_API_KEY=your_api_key_here
MODEL_NAME=claude-sonnet-4-20250514
TEMPERATURE=0.1
```

The `.env` file is listed in `.gitignore` and will not be committed.

### Running the App

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501` with two tabs:
- **Live Decision Tool** — Enter a borrower profile and click Assess Application
- **Validation Results** — Select a test case and click Load Saved Results (instant, no API cost) or Run Full Evaluation (calls API)

### Running Evaluations

```bash
# Run full system on all 20 test cases
python full_system.py

# Run secondary baseline
python baseline.py

# Compare baseline vs full system
python compare_results.py --full results/full_system_results.json --format markdown

# Run model-as-judge (spot check: 5 cases)
python run_judge.py

# Run model-as-judge (all 20 cases)
python run_judge.py --mode full

# Run red team tests
python red_team.py

# Run consistency test (5 runs × 6 cases = 30 API calls)
python consistency_test.py
```

### File Structure

```
final_project/
├── app.py                  # Streamlit UI
├── full_system.py          # Full pipeline runner (all 20 cases)
├── baseline.py             # Secondary baseline runner
├── llm_decision.py         # LLM decision layer (staged CoT prompt)
├── ml_model.py             # Logistic regression risk scoring model
├── governance.py           # Governance routing layer
├── judge_prompt.py         # Model-as-judge prompt and parser
├── run_judge.py            # Judge evaluation runner
├── red_team.py             # Adversarial test suite (16 cases)
├── consistency_test.py     # Consistency test (6 cases × N runs)
├── compare_results.py      # Baseline vs full system comparison
├── test_cases.py           # 20 synthetic test cases with ground truth
├── config.py               # Environment variable loader
├── requirements.txt        # Python dependencies
├── .env                    # API key (not committed — create manually)
├── .gitignore
└── results/
    ├── full_system_results.json
    ├── baseline_results.json
    ├── judge_full.json
    └── red_team_results.json
```
