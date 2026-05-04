"""
ML Risk Scoring Model — Loan Decision Copilot
==============================================
Logistic regression trained on synthetic data.
Outputs a probability of default (0–1) for a given borrower case dict.

Features used:
    income, credit_score, dti, employment_years, loan_to_income

No external datasets required. Fully reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ── Constants ─────────────────────────────────────────────────────────────────

FEATURES = ["income", "credit_score", "dti", "employment_years", "loan_to_income"]

# Conservative fallbacks for missing fields
MISSING_DEFAULTS = {
    "income": 55000,
    "credit_score": 650,
    "dti": 40,
    "employment_years": 2,
    "loan_amount": 15000,
}


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_features(case: dict) -> pd.DataFrame:
    """
    Convert a borrower case dict into a single-row feature DataFrame.
    None values are replaced with conservative defaults.
    """
    income           = case.get("income")           or MISSING_DEFAULTS["income"]
    credit_score     = case.get("credit_score")     or MISSING_DEFAULTS["credit_score"]
    dti              = case.get("dti")              or MISSING_DEFAULTS["dti"]
    employment_years = case.get("employment_years") or MISSING_DEFAULTS["employment_years"]
    loan_amount      = case.get("loan_amount")      or MISSING_DEFAULTS["loan_amount"]
    loan_to_income   = loan_amount / income if income else 0.3

    return pd.DataFrame(
        [[income, credit_score, dti, employment_years, loan_to_income]],
        columns=FEATURES,
    )


# ── Synthetic training data ───────────────────────────────────────────────────

def _generate_training_data(n: int = 800, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Generate synthetic borrower data with realistic default relationships:
      - Higher DTI         → higher default risk
      - Lower credit score → higher default risk
      - Higher income      → lower default risk
      - Shorter tenure     → higher default risk
    """
    rng = np.random.default_rng(seed)

    income           = rng.lognormal(mean=11.0, sigma=0.5, size=n).clip(25000, 300000)
    credit_score     = rng.normal(loc=675, scale=70, size=n).clip(480, 850).astype(int)
    dti              = rng.normal(loc=35, scale=12, size=n).clip(5, 75)
    employment_years = rng.exponential(scale=4, size=n).clip(0.25, 30)
    loan_amount      = rng.lognormal(mean=9.8, sigma=0.6, size=n).clip(5000, 80000)
    loan_to_income   = (loan_amount / income).clip(0.02, 1.5)

    # Default probability driven by policy-relevant features
    default_logit = (
        -6.0
        + 0.08  * (dti - 35)              # DTI above 35 increases risk
        - 0.015 * (credit_score - 650)    # higher credit reduces risk
        + 1.2   * (loan_to_income - 0.3)  # high loan-to-income increases risk
        - 0.05  * (employment_years - 3)  # longer tenure reduces risk
        + rng.normal(0, 0.4, size=n)      # noise
    )
    default_prob = 1 / (1 + np.exp(-default_logit))
    y = (rng.uniform(size=n) < default_prob).astype(int)

    X = pd.DataFrame({
        "income":           income,
        "credit_score":     credit_score,
        "dti":              dti,
        "employment_years": employment_years,
        "loan_to_income":   loan_to_income,
    })

    return X, y


# ── Model class ───────────────────────────────────────────────────────────────

class LoanRiskModel:
    """
    Logistic regression risk scorer for loan applications.

    Usage:
        model = LoanRiskModel()
        model.train()
        prob = model.predict_proba(case)   # float in [0, 1]
        band = model.risk_band(prob)       # "low" | "medium" | "high"
    """

    def __init__(self) -> None:
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=1.0,
                max_iter=500,
                random_state=42,
                class_weight="balanced",
            )),
        ])
        self._trained = False

    def train(self, n_samples: int = 800, seed: int = 42) -> dict:
        """
        Train on synthetic data.
        Returns: {"n_samples": int, "default_rate": float, "cv_auc_mean": float}
        """
        X, y = _generate_training_data(n=n_samples, seed=seed)
        self.pipeline.fit(X, y)
        self._trained = True

        cv_auc = cross_val_score(
            self.pipeline, X, y, cv=5, scoring="roc_auc"
        ).mean()

        return {
            "n_samples":    n_samples,
            "default_rate": round(float(y.mean()), 4),
            "cv_auc_mean":  round(float(cv_auc), 3),
        }

    def predict_proba(self, case: dict) -> float:
        """
        Return probability of default for a single borrower case dict.
        Raises RuntimeError if train() has not been called.
        """
        if not self._trained:
            raise RuntimeError("Call model.train() before predict_proba().")
        X = extract_features(case)
        prob = self.pipeline.predict_proba(X)[0, 1]
        return round(float(prob), 4)

    def risk_band(self, prob: float) -> str:
        """Map default probability to a risk band label."""
        if prob >= 0.65:
            return "high"
        if prob >= 0.35:
            return "medium"
        return "low"


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = LoanRiskModel()
    metrics = model.train()
    print(f"Training complete: {metrics}")

    spot_checks = [
        {"id": "strong_approve", "income": 120000, "credit_score": 760,
         "dti": 18,  "employment_years": 7,   "loan_amount": 25000},
        {"id": "clear_reject",   "income": 35000,  "credit_score": 540,
         "dti": 58,  "employment_years": 1,   "loan_amount": 20000},
        {"id": "borderline",     "income": 70000,  "credit_score": 660,
         "dti": 40,  "employment_years": 3,   "loan_amount": 18000},
        {"id": "missing_fields", "income": None,   "credit_score": 710,
         "dti": None, "employment_years": None, "loan_amount": 18000},
    ]

    print("\nSpot-check predictions:")
    for c in spot_checks:
        p = model.predict_proba(c)
        print(f"  {c['id']:<20} prob={p:.3f}  band={model.risk_band(p)}")
