"""Phase 5 Model 2: Gaussian Naive Bayes with cost-sensitive sample_weight and correlation audit.

What: Implements build_naive_bayes(cfg, **overrides), cost sample_weight builder, and correlation ablation check.
Where: Registered lazily in src/model/__init__.py; configured via config.yaml:models.naive_bayes.
How: Applies GaussianNB on log-transformed standardized features and audits independence violation on distance/freight.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB


def build_naive_bayes(cfg: Dict[str, Any], **overrides: Any) -> GaussianNB:
    """Instantiate GaussianNB from config.yaml with optional overrides.

    What: Factory function creating a GaussianNB classifier for standardized/log-transformed features.
    Why: Provides a fast probabilistic baseline from Chapter 4 to test conditional independence assumptions.
    Input: cfg (dict from config.yaml), optional keyword overrides (e.g., var_smoothing, priors).
    Output: Unfitted sklearn.naive_bayes.GaussianNB instance.
    How: Reads models.naive_bayes.var_smoothing from cfg and merges overrides.
    """
    model_cfg = dict(cfg.get("models", {}).get("naive_bayes", {}))
    params: Dict[str, Any] = {
        "var_smoothing": float(model_cfg.get("var_smoothing", 1.0e-9)),
    }
    params.update(overrides)
    return GaussianNB(**params)


def build_cost_sample_weights(y: Any, pos_weight: float = 5.0) -> np.ndarray:
    """Construct per-sample weights for GaussianNB under asymmetric cost-weighted learning.

    What: Maps y=1 samples to weight=pos_weight (default 5.0) and y=0 samples to weight=1.0.
    Why: GaussianNB lacks a class_weight init parameter, so cost-sensitive weighting uses fit(sample_weight=...).
    Input: y (binary array-like), pos_weight (float=5.0 from config.yaml:imbalance.pos_weight).
    Output: np.ndarray of float64 sample weights with shape (len(y),).
    How: Uses np.where(y == 1, pos_weight, 1.0).
    """
    y_arr = np.asarray(y, dtype=int)
    if float(pos_weight) <= 0.0:
        raise ValueError(f"pos_weight must be positive, got {pos_weight}.")
    return np.where(y_arr == 1, float(pos_weight), 1.0).astype(np.float64)


def analyze_correlated_features_impact(
    X_train_t: pd.DataFrame,
    y_train: np.ndarray,
    X_val_t: pd.DataFrame,
    y_val: np.ndarray,
    cfg: Dict[str, Any],
    redundant_cols: Sequence[str] = ("total_freight", "freight_per_km", "km_per_promised_day"),
    var_smoothing: float = 1.0e-9,
    pos_weight: float | None = None,
) -> Dict[str, Any]:
    """Audit the impact of strongly correlated distance & freight features on GaussianNB.

    What: Measures Spearman correlation between distance_km and freight features, and compares full vs. pruned feature sets.
    Why: Phase 5 explicitly investigates how violating Naive Bayes conditional independence impacts PR-AUC/ROC-AUC.
    Input: Preprocessed DataFrames X_train_t, X_val_t, binary targets y_train, y_val, cfg, redundant_cols, var_smoothing, pos_weight.
    Output: Dict with pairwise Spearman correlations and Val PR-AUC/ROC-AUC before vs. after dropping correlated features.
    How: Fits GaussianNB on all columns vs. columns without redundant_cols (strictly on Train) and evaluates on Val.
    """
    y_tr = np.asarray(y_train, dtype=int)
    y_va = np.asarray(y_val, dtype=int)
    sw = build_cost_sample_weights(y_tr, pos_weight) if pos_weight is not None else None

    corr_pairs: Dict[str, float] = {}
    for col_a, col_b in [
        ("distance_km", "total_freight"),
        ("distance_km", "km_per_promised_day"),
        ("total_freight", "freight_per_km"),
        ("total_price", "total_freight"),
    ]:
        if col_a in X_train_t.columns and col_b in X_train_t.columns:
            corr_val = float(X_train_t[col_a].corr(X_train_t[col_b], method="spearman"))
            corr_pairs[f"spearman_{col_a}__vs__{col_b}"] = round(corr_val, 4)

    gnb_full = build_naive_bayes(cfg, var_smoothing=var_smoothing)
    gnb_full.fit(X_train_t, y_tr, sample_weight=sw)
    p_full = gnb_full.predict_proba(X_val_t)[:, 1]

    drop_present = [c for c in redundant_cols if c in X_train_t.columns]
    kept_cols = [c for c in X_train_t.columns if c not in drop_present]
    gnb_reduced = build_naive_bayes(cfg, var_smoothing=var_smoothing)
    gnb_reduced.fit(X_train_t[kept_cols], y_tr, sample_weight=sw)
    p_reduced = gnb_reduced.predict_proba(X_val_t[kept_cols])[:, 1]

    return {
        "var_smoothing": float(var_smoothing),
        "pos_weight": pos_weight,
        "dropped_correlated_cols": drop_present,
        "train_spearman_correlations": corr_pairs,
        "full_n_features": int(X_train_t.shape[1]),
        "full_val_pr_auc": round(float(average_precision_score(y_va, p_full)), 6),
        "full_val_roc_auc": round(float(roc_auc_score(y_va, p_full)), 6),
        "reduced_n_features": int(len(kept_cols)),
        "reduced_val_pr_auc": round(float(average_precision_score(y_va, p_reduced)), 6),
        "reduced_val_roc_auc": round(float(roc_auc_score(y_va, p_reduced)), 6),
        "delta_val_pr_auc": round(
            float(average_precision_score(y_va, p_reduced) - average_precision_score(y_va, p_full)),
            6,
        ),
    }
