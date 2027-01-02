"""Phase 4 Baseline 0: Train-only quantile Rule-Based classifier for late delivery.

What: Implements RuleBasedBaseline (sklearn-compatible) and build_rule_baseline(cfg).
Where: Registered lazily in src/model/__init__.py; configured via config.yaml:models.rule_baseline.
How: Learns P90(km_per_promised_day) and P10(promised_days) on Train only and predicts binary {0.0, 1.0}.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class RuleBasedBaseline(BaseEstimator, ClassifierMixin):
    """Rule-based Baseline 0 predicting late delivery from Train EDA quantile cutoffs.

    Predicts ``is_late = 1`` if:
        ``km_per_promised_day > Q_high`` OR ``promised_days < Q_low``
    where both quantiles are learned strictly on the Train split.
    Outputs pure binary probabilities ``{0.0, 1.0}`` so threshold 0.5 matches the exact hard OR rule.
    """

    def __init__(
        self,
        km_per_day_quantile: float = 0.90,
        min_promised_days_quantile: float = 0.10,
        km_per_day_col: str = "km_per_promised_day",
        promised_days_col: str = "promised_days",
    ) -> None:
        self.km_per_day_quantile = km_per_day_quantile
        self.min_promised_days_quantile = min_promised_days_quantile
        self.km_per_day_col = km_per_day_col
        self.promised_days_col = promised_days_col

    def _validate_input(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "RuleBasedBaseline requires a pandas DataFrame with named domain columns "
                f"('{self.km_per_day_col}', '{self.promised_days_col}'), got {type(X).__name__}."
            )
        missing = [c for c in (self.km_per_day_col, self.promised_days_col) if c not in X.columns]
        if missing:
            raise ValueError(f"RuleBasedBaseline missing required columns: {missing}")
        return X

    def fit(self, X: pd.DataFrame, y: Optional[Any] = None) -> "RuleBasedBaseline":
        """Learn Train-only quantile thresholds for km_per_promised_day and promised_days.

        What: Fits upper quantile threshold for km_per_promised_day and lower quantile for promised_days.
        Why: Derives simple domain rules strictly on Train without leaking Val/Test distributions.
        Input: X (pd.DataFrame with domain features), y (optional binary target for diagnostics).
        Output: Fitted RuleBasedBaseline instance.
        How: Computes np.nanquantile on non-null Train values and stores learned cutoffs and trigger summary.
        """
        df = self._validate_input(X)
        if not (0.0 < float(self.km_per_day_quantile) < 1.0):
            raise ValueError(
                f"km_per_day_quantile must be in (0, 1), got {self.km_per_day_quantile}"
            )
        if not (0.0 < float(self.min_promised_days_quantile) < 1.0):
            raise ValueError(
                f"min_promised_days_quantile must be in (0, 1), got {self.min_promised_days_quantile}"
            )

        km_vals = df[self.km_per_day_col].to_numpy(dtype=float)
        promised_vals = df[self.promised_days_col].to_numpy(dtype=float)
        if np.isnan(km_vals).all():
            raise ValueError(f"Column '{self.km_per_day_col}' contains only NaN values on Train.")
        if np.isnan(promised_vals).all():
            raise ValueError(f"Column '{self.promised_days_col}' contains only NaN values on Train.")

        self.km_per_day_threshold_ = float(np.nanquantile(km_vals, self.km_per_day_quantile))
        self.min_promised_days_threshold_ = float(
            np.nanquantile(promised_vals, self.min_promised_days_quantile)
        )
        self.classes_ = np.array([0, 1], dtype=int)
        self.n_features_in_ = int(df.shape[1])
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)

        conds = self.evaluate_conditions(df)
        summary: Dict[str, Any] = {
            "km_per_day_quantile": float(self.km_per_day_quantile),
            "km_per_day_threshold": self.km_per_day_threshold_,
            "min_promised_days_quantile": float(self.min_promised_days_quantile),
            "min_promised_days_threshold": self.min_promised_days_threshold_,
            "n_train": int(len(df)),
            "n_km_missing_train": int(np.isnan(km_vals).sum()),
            "n_promised_missing_train": int(np.isnan(promised_vals).sum()),
            "n_rule_high_km_train": int(conds["rule_high_km_per_day"].sum()),
            "n_rule_short_promised_train": int(conds["rule_short_promised_days"].sum()),
            "n_both_rules_train": int(
                (conds["rule_high_km_per_day"] & conds["rule_short_promised_days"]).sum()
            ),
            "n_triggered_train": int(conds["rule_triggered"].sum()),
            "trigger_rate_train": float(conds["rule_triggered"].mean()),
        }
        if y is not None:
            y_arr = np.asarray(y, dtype=int)
            trig = conds["rule_triggered"].to_numpy(dtype=bool)
            summary["train_late_rate_overall"] = float(y_arr.mean())
            summary["train_late_rate_triggered"] = float(y_arr[trig].mean()) if trig.any() else 0.0
            summary["train_late_rate_not_triggered"] = (
                float(y_arr[~trig].mean()) if (~trig).any() else 0.0
            )
        self.train_rule_summary_ = summary
        return self

    def evaluate_conditions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Evaluate each sub-rule and the combined OR decision on input DataFrame.

        What: Returns boolean indicator flags for each individual rule and their logical OR.
        Why: Provides transparent rule auditing, coverage breakdown, and error analysis.
        Input: X (pd.DataFrame containing km_per_promised_day and promised_days).
        Output: pd.DataFrame with columns ['rule_high_km_per_day', 'rule_short_promised_days', 'rule_triggered'].
        How: Compares numeric arrays against learned Train thresholds (NaNs evaluate safely to False).
        """
        check_is_fitted(self, ["km_per_day_threshold_", "min_promised_days_threshold_"])
        df = self._validate_input(X)

        km_vals = df[self.km_per_day_col].to_numpy(dtype=float)
        promised_vals = df[self.promised_days_col].to_numpy(dtype=float)

        with np.errstate(invalid="ignore"):
            rule_high_km = np.where(np.isnan(km_vals), False, km_vals > self.km_per_day_threshold_)
            rule_short_promised = np.where(
                np.isnan(promised_vals), False, promised_vals < self.min_promised_days_threshold_
            )
        triggered = rule_high_km | rule_short_promised
        return pd.DataFrame(
            {
                "rule_high_km_per_day": rule_high_km.astype(bool),
                "rule_short_promised_days": rule_short_promised.astype(bool),
                "rule_triggered": triggered.astype(bool),
            },
            index=df.index,
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict pure binary {0.0, 1.0} class probabilities from the hard OR rule.

        What: Returns two-column probability matrix [P(y=0), P(y=1)] in {0.0, 1.0}.
        Why: Keeps strict rule-based semantics (no ML ranking) while supporting uniform PR-AUC/ROC-AUC calls.
        Input: X (pd.DataFrame).
        Output: np.ndarray of shape (n_samples, 2) with float64 probabilities.
        How: Sets P(y=1)=1.0 when either rule condition fires, else 0.0.
        """
        triggered = self.evaluate_conditions(X)["rule_triggered"].to_numpy(dtype=float)
        return np.column_stack([1.0 - triggered, triggered])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict binary late-delivery class labels {0, 1} from the fitted rule.

        What: Returns hard 0/1 predictions for late delivery.
        Why: Provides standard scikit-learn classifier interface for evaluation and cost computation.
        Input: X (pd.DataFrame).
        Output: np.ndarray of shape (n_samples,) with integer labels {0, 1}.
        How: Applies threshold 0.5 to predict_proba(X)[:, 1], identical to the logical OR rule.
        """
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def get_rule_description(self) -> str:
        """Return a human-readable string describing the learned Train thresholds.

        What: Formats the fitted IF-OR-THEN decision rule with exact numeric cutoffs.
        Why: Documents the exact rule in reports/metrics/baselines_val.csv and docs.
        Input: None (requires fitted estimator).
        Output: str describing the rule.
        How: Formats km_per_day_threshold_ and min_promised_days_threshold_ to 2 decimal places.
        """
        check_is_fitted(self, ["km_per_day_threshold_", "min_promised_days_threshold_"])
        q_hi = int(round(self.km_per_day_quantile * 100))
        q_lo = int(round(self.min_promised_days_quantile * 100))
        return (
            f"IF ({self.km_per_day_col} > {self.km_per_day_threshold_:.2f} [P{q_hi}]) "
            f"OR ({self.promised_days_col} < {self.min_promised_days_threshold_:.2f} [P{q_lo}]) "
            "THEN is_late=1 ELSE 0"
        )


def build_rule_baseline(cfg: Dict[str, Any], **overrides: Any) -> RuleBasedBaseline:
    """Instantiate Baseline 0 (RuleBasedBaseline) from config.yaml with optional overrides.

    What: Factory function creating a configured RuleBasedBaseline estimator.
    Why: Integrates Baseline 0 seamlessly into src.model.build_model('rule_baseline', cfg).
    Input: cfg (dict from config.yaml), optional keyword overrides.
    Output: Unfitted RuleBasedBaseline instance.
    How: Reads models.rule_baseline quantiles from cfg and merges overrides.
    """
    model_cfg = dict(cfg.get("models", {}).get("rule_baseline", {}))
    params: Dict[str, Any] = {
        "km_per_day_quantile": float(model_cfg.get("km_per_day_quantile", 0.90)),
        "min_promised_days_quantile": float(model_cfg.get("min_promised_days_quantile", 0.10)),
    }
    params.update(overrides)
    return RuleBasedBaseline(**params)
