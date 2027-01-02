"""Phase 5 Model 3: Regularized Logistic Regression (L1/L2) + log-odds interpretability exporter.

What: Implements sklearn-version-safe build_logistic_regression(cfg, **overrides) and extract_log_odds_coefficients().
Where: Registered lazily in src/model/__init__.py; configured via config.yaml:models.logistic_regression.
How: Maps penalty ('l1'/'l2') and C cleanly to l1_ratio/alpha on scikit-learn >= 1.10 or penalty/C on older versions.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

_LR_INIT_PARAMS = set(inspect.signature(LogisticRegression.__init__).parameters)


def build_logistic_regression(cfg: Dict[str, Any], **overrides: Any) -> LogisticRegression:
    """Instantiate L1 or L2 LogisticRegression from config.yaml (compatible with sklearn 1.4–1.10+).

    What: Factory function configuring LogisticRegression regularization strength (C/alpha), penalty (L1/L2), and weights.
    Why: Ensures consistent linear model construction across scikit-learn versions without deprecation crashes.
    Input: cfg (dict from config.yaml), optional overrides (penalty='l1'|'l2', C=float, class_weight, max_iter, solver).
    Output: Unfitted sklearn.linear_model.LogisticRegression instance.
    How: Detects whether sklearn expects (alpha, l1_ratio) or (C, penalty) and selects a valid solver automatically.
    """
    model_cfg = dict(cfg.get("models", {}).get("logistic_regression", {}))
    seed = int(cfg.get("project", {}).get("random_state", 42))

    merged: Dict[str, Any] = {
        "penalty": str(model_cfg.get("penalty", "l2")).lower(),
        "C": float(model_cfg.get("C", 1.0)),
        "max_iter": int(model_cfg.get("max_iter", 1000)),
        "solver": str(model_cfg.get("solver", "lbfgs")),
        "random_state": seed,
    }
    merged.update(overrides)

    penalty = str(merged.pop("penalty", "l2")).lower()
    c_val = float(merged.pop("C", 1.0))
    if c_val <= 0.0:
        raise ValueError(f"LogisticRegression C must be > 0, got {c_val}.")

    is_sklearn_110_plus = "alpha" in _LR_INIT_PARAMS and "penalty" not in _LR_INIT_PARAMS
    solver = str(merged.get("solver", "lbfgs"))
    if penalty == "l1":
        if is_sklearn_110_plus and solver not in {"newton-cd", "newton-cd-gram", "saga"}:
            merged["solver"] = "newton-cd"
        elif not is_sklearn_110_plus and solver not in {"liblinear", "saga"}:
            merged["solver"] = "liblinear"
    elif penalty == "l2" and solver not in {"lbfgs", "liblinear", "saga", "newton-cg", "sag", "newton-cd"}:
        merged["solver"] = "lbfgs"
    elif penalty not in {"l1", "l2"}:
        raise ValueError(f"Unsupported penalty '{penalty}'. Expected 'l1' or 'l2'.")

    if is_sklearn_110_plus:
        # scikit-learn >= 1.10 API: alpha = 1 / C, l1_ratio = 1.0 (L1) or 0.0 (L2)
        merged["alpha"] = 1.0 / c_val
        merged["l1_ratio"] = 1.0 if penalty == "l1" else 0.0
    else:
        # scikit-learn <= 1.9 API
        merged["C"] = c_val
        merged["penalty"] = penalty

    return LogisticRegression(**merged)


def extract_log_odds_coefficients(
    fitted_estimator: Any,
    feature_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Extract sorted log-odds coefficients and odds ratios from a fitted Logistic Regression model/pipeline.

    What: Builds a ranked DataFrame of feature names, log-odds coefficients, odds ratios exp(beta), and direction.
    Why: Supplies human-readable linear interpretability for Phase 5 documentation and Phase 7 Top-15 analysis.
    Input: fitted_estimator (LogisticRegression or Pipeline wrapping one), optional feature_names sequence.
    Output: pd.DataFrame with columns ['feature', 'coef_log_odds', 'odds_ratio', 'abs_coef', 'direction'].
    How: Unwraps Pipeline step ('model'/'classifier'), reads coef_[0], and resolves feature names automatically.
    """
    lr = fitted_estimator
    resolved_names = list(feature_names) if feature_names is not None else None

    if hasattr(fitted_estimator, "named_steps"):
        if "model" in fitted_estimator.named_steps:
            lr = fitted_estimator.named_steps["model"]
        elif "classifier" in fitted_estimator.named_steps:
            lr = fitted_estimator.named_steps["classifier"]
        if resolved_names is None:
            from src.preprocess import get_make_pipeline_feature_names

            resolved_names = get_make_pipeline_feature_names(fitted_estimator)

    if not isinstance(lr, LogisticRegression) or not hasattr(lr, "coef_"):
        raise ValueError(
            "extract_log_odds_coefficients expects a fitted LogisticRegression or Pipeline wrapping one."
        )

    coefs = np.asarray(lr.coef_[0], dtype=float)
    if resolved_names is None:
        if hasattr(lr, "feature_names_in_"):
            resolved_names = [str(c) for c in lr.feature_names_in_]
        else:
            resolved_names = [f"x{i}" for i in range(len(coefs))]
    if len(resolved_names) != len(coefs):
        raise ValueError(
            f"Length mismatch between feature_names ({len(resolved_names)}) and coef_ ({len(coefs)})."
        )

    df = pd.DataFrame({
        "feature": resolved_names,
        "coef_log_odds": coefs,
        "odds_ratio": np.exp(np.clip(coefs, -20.0, 20.0)),
        "abs_coef": np.abs(coefs),
        "direction": np.where(coefs > 0, "increases_late_risk", np.where(coefs < 0, "decreases_late_risk", "neutral")),
    })
    return df.sort_values("abs_coef", ascending=False).reset_index(drop=True)
