"""Phase 4–6 Evaluation, Cost-Sensitive Thresholding, Learning Curve & Paired Bootstrap (Holm–Bonferroni).

What: Provides shared binary/calibration metrics plus the complete Phase 6 evaluation pipeline:
      (1) Val Champion selection across calibrated/uncalibrated Phase 5 candidates + baselines,
      (2) Cost-sensitive threshold sweep t in [0.01, 0.95] vs. theoretical Bayes threshold (1/6) & sensitivity (3:1, 5:1, 10:1),
      (3) Offline Champion serialization (models/champion_calibrated_pipeline.joblib compress=3 + training_metadata.json),
      (4) Learning Curve (10% -> 100% Train),
      (5) Single-open Test evaluation + Paired Bootstrap (b=10,000, alpha=0.01, Holm–Bonferroni correction).
Where: Run via `python -m src.evaluate --phase phase6` (or `--smoke` for fast isolated verification).
How: Strictly locks Test until Champion and t* are frozen on Val; uses vectorized bootstrap + tqdm progress bars.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.features import BINARY_FEATURES, CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES
from src.utils import ensure_dir, get_path, load_config, make_progress, set_global_seeds


# ==============================================================================
# SHARED METRICS (PHASE 4–6)
# ==============================================================================


def compute_brier_score(y_true: Any, y_prob: Any) -> float:
    """Compute Brier score (mean squared probability error) for binary classification.

    What: Evaluates proper scoring rule measuring probability calibration and sharpness.
    Why: Required Phase 5–6 metric to compare Uncalibrated vs. Platt ('sigmoid') vs. Isotonic probabilities.
    Input: y_true (binary array-like), y_prob (predicted P(y=1) in [0, 1]).
    Output: float — Brier score (lower is better).
    How: Clips probabilities to [0, 1] and computes sklearn.metrics.brier_score_loss.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    return float(brier_score_loss(y_t, y_p))


def compute_ece(y_true: Any, y_prob: Any, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins.

    What: Measures weighted absolute gap between predicted probability and empirical late frequency across bins.
    Why: Complements Brier Score in auditing probability reliability for cost-sensitive threshold selection.
    Input: y_true (binary array-like), y_prob (predicted P(y=1) in [0, 1]), n_bins (int=10).
    Output: float — Expected Calibration Error in [0, 1] (lower is better).
    How: Partitions [0, 1] into n_bins intervals and sums (|B_m|/N) * |acc(B_m) - conf(B_m)|.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y_t) == 0:
        raise ValueError("Cannot compute ECE on empty arrays.")

    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n = float(len(y_t))
    for i in range(int(n_bins)):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (y_p >= lo) & (y_p <= hi if i == n_bins - 1 else y_p < hi)
        if np.any(mask):
            acc = float(np.mean(y_t[mask]))
            conf = float(np.mean(y_p[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def compute_total_cost(
    y_true: Any,
    y_pred: Any,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
) -> float:
    """Compute total asymmetric business cost: fn_cost * FN + fp_cost * FP.

    What: Evaluates total operational penalty for missed late orders (FN) and false alarms (FP).
    Why: Aligns model selection with Olist business reality where missing a late order costs 5x a false alarm.
    Input: y_true (binary array-like), y_pred (binary array-like), fn_cost (float=5.0), fp_cost (float=1.0).
    Output: float — total cost across all evaluated orders.
    How: Computes binary confusion matrix with labels=[0, 1] and returns fn_cost * fn + fp_cost * fp.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_pred {y_p.shape}.")
    _, fp, fn, _ = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    return float(fn_cost * int(fn) + fp_cost * int(fp))


def evaluate_binary_predictions(
    y_true: Any,
    y_prob: Any,
    threshold: float = 0.5,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
) -> Dict[str, Any]:
    """Compute full classification and cost-sensitive metrics at a given decision threshold.

    What: Evaluates PR-AUC, ROC-AUC, Precision, Recall, F1, TP/FP/TN/FN, and Total Cost simultaneously.
    Why: Guarantees identical metric definitions across Phase 4 baselines, Phase 5 models, and Phase 6 tuning.
    Input: y_true (0/1 array-like), y_prob (predicted P(y=1) array-like), threshold (float), fn_cost, fp_cost.
    Output: Dict[str, Any] with standardized metric keys.
    How: Validates inputs, thresholds y_prob >= threshold, and computes ranking, thresholded, and cost metrics.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_prob, dtype=float)
    if y_t.ndim != 1 or y_s.ndim != 1 or len(y_t) != len(y_s):
        raise ValueError(
            f"y_true and y_prob must be 1-D arrays of equal length, got {y_t.shape} and {y_s.shape}."
        )
    if len(y_t) == 0:
        raise ValueError("Cannot evaluate empty arrays.")
    if np.isnan(y_s).any():
        raise ValueError("y_prob contains NaN values.")
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"threshold must be within [0, 1], got {threshold}.")

    y_pred = (y_s >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()

    has_both_classes = len(np.unique(y_t)) == 2
    pr_auc = float(average_precision_score(y_t, y_s)) if has_both_classes else float("nan")
    roc_auc = float(roc_auc_score(y_t, y_s)) if has_both_classes else float("nan")
    ll = float(log_loss(y_t, np.clip(y_s, 1e-6, 1.0 - 1e-6), labels=[0, 1]))

    precision = float(precision_score(y_t, y_pred, zero_division=0))
    recall = float(recall_score(y_t, y_pred, zero_division=0))
    f1 = float(f1_score(y_t, y_pred, zero_division=0))
    f2 = float(fbeta_score(y_t, y_pred, beta=2.0, zero_division=0))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
    total_cost = float(fn_cost * int(fn) + fp_cost * int(fp))

    return {
        "threshold": float(threshold),
        "n_samples": int(len(y_t)),
        "n_late": int(np.sum(y_t == 1)),
        "late_rate": float(np.mean(y_t == 1)),
        "positive_rate_pred": float(np.mean(y_pred == 1)),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "log_loss": ll,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "fpr": fpr,
        "fnr": fnr,
        "f1": f1,
        "f2": f2,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "fn_cost_weight": float(fn_cost),
        "fp_cost_weight": float(fp_cost),
        "total_cost": total_cost,
        "avg_cost_per_order": float(total_cost / len(y_t)),
    }


# ==============================================================================
# PHASE 6 CORE: THRESHOLD SWEEP, SENSITIVITY, LEARNING CURVE & PAIRED BOOTSTRAP
# ==============================================================================


def compute_bayes_threshold(fn_cost: float = 5.0, fp_cost: float = 1.0) -> float:
    """Compute theoretical Bayes-optimal decision threshold t* = c_FP / (c_FN + c_FP).

    What: Computes exact cost-minimizing threshold for calibrated probabilities.
    Why: Serves as the theoretical benchmark (1/6 ≈ 0.1667 for 5:1; 0.250 for 3:1; 0.0909 for 10:1).
    Input: fn_cost (float), fp_cost (float).
    Output: float in (0, 1).
    How: Returns fp_cost / (fn_cost + fp_cost).
    """
    if fn_cost <= 0.0 or fp_cost <= 0.0:
        raise ValueError(f"Costs must be strictly positive, got fn_cost={fn_cost}, fp_cost={fp_cost}.")
    return float(fp_cost / (fn_cost + fp_cost))


def sweep_cost_thresholds(
    y_true: Any,
    y_prob: Any,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
    start: float = 0.01,
    stop: float = 0.95,
    step: float = 0.01,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Sweep probability thresholds in [start, stop] to minimize Total Cost = fn_cost*FN + fp_cost*FP.

    What: Evaluates confusion counts, F1, Precision, Recall, and Total Cost across the threshold grid.
    Why: Finds empirical optimal threshold t* on Val and contrasts it with theoretical Bayes t* = c_FP/(c_FN+c_FP).
    Input: y_true, y_prob, fn_cost, fp_cost, start, stop, step.
    Output: Tuple (grid_df: DataFrame, best_summary: Dict with optimal threshold and Bayes comparison).
    How: Vectorizes confusion counts across thresholds and breaks exact cost ties closest to t_Bayes.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_prob, dtype=float)
    n = len(y_t)
    n_pos = int(np.sum(y_t == 1))
    n_neg = n - n_pos
    bayes_t = compute_bayes_threshold(fn_cost=fn_cost, fp_cost=fp_cost)

    grid = np.round(np.arange(float(start), float(stop) + 1e-9, float(step)), 4)
    rows: List[Dict[str, Any]] = []
    for t in grid:
        pred = y_s >= t
        tp = int(np.sum(pred & (y_t == 1)))
        fp = int(np.sum(pred & (y_t == 0)))
        fn = n_pos - tp
        tn = n_neg - fp
        cost = float(fn_cost * fn + fp_cost * fp)
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / n_pos) if n_pos > 0 else 0.0
        f1_val = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append({
            "threshold": float(t),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1_val, 6),
            "positive_rate_pred": round(float((tp + fp) / n), 6),
            "total_cost": round(cost, 2),
            "avg_cost_per_order": round(cost / n, 6),
        })

    grid_df = pd.DataFrame(rows)
    grid_df["_bayes_dist"] = np.abs(grid_df["threshold"] - bayes_t)
    best_row = grid_df.sort_values(["total_cost", "_bayes_dist", "f1"], ascending=[True, True, False]).iloc[0]
    grid_df = grid_df.drop(columns=["_bayes_dist"])

    bayes_m = evaluate_binary_predictions(y_t, y_s, threshold=bayes_t, fn_cost=fn_cost, fp_cost=fp_cost)
    default_m = evaluate_binary_predictions(y_t, y_s, threshold=0.5, fn_cost=fn_cost, fp_cost=fp_cost)
    no_action_cost = float(fn_cost * n_pos)

    opt_cost = float(best_row["total_cost"])
    best_summary: Dict[str, Any] = {
        "ratio_label": f"{int(round(fn_cost))}:{int(round(fp_cost))}",
        "fn_cost": float(fn_cost),
        "fp_cost": float(fp_cost),
        "bayes_threshold": round(bayes_t, 6),
        "optimal_threshold": float(best_row["threshold"]),
        "threshold_gap_vs_bayes": round(float(best_row["threshold"]) - bayes_t, 6),
        "cost_at_optimal_t": round(opt_cost, 2),
        "cost_at_bayes_t": round(float(bayes_m["total_cost"]), 2),
        "cost_at_default_05": round(float(default_m["total_cost"]), 2),
        "no_intervention_cost": round(no_action_cost, 2),
        "saving_vs_default_05_pct": round(
            100.0 * (default_m["total_cost"] - opt_cost) / max(default_m["total_cost"], 1e-9), 2
        ),
        "saving_vs_no_action_pct": round(
            100.0 * (no_action_cost - opt_cost) / max(no_action_cost, 1e-9), 2
        ),
        "precision_at_t_star": float(best_row["precision"]),
        "recall_at_t_star": float(best_row["recall"]),
        "f1_at_t_star": float(best_row["f1"]),
        "positive_rate_at_t_star": float(best_row["positive_rate_pred"]),
        "tp_at_t_star": int(best_row["tp"]),
        "fp_at_t_star": int(best_row["fp"]),
        "tn_at_t_star": int(best_row["tn"]),
        "fn_at_t_star": int(best_row["fn"]),
    }
    return grid_df, best_summary


def run_cost_sensitivity_analysis(
    y_true: Any,
    y_prob: Any,
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Run threshold optimization & Bayes comparison across sensitivity ratios (3:1, 5:1, 10:1).

    What: Sweeps threshold grid for each (c_FN, c_FP) pair configured in config.yaml:cost_matrix.sensitivity_ratios.
    Why: Tests robustness of operational policy when relative late-delivery penalties shift (3:1 vs 5:1 vs 10:1).
    Input: y_true, y_prob, cfg.
    Output: Tuple (sensitivity_summary_df, grids_by_ratio dict).
    How: Calls sweep_cost_thresholds() per ratio and aggregates results into threshold_cost_sensitivity.csv schema.
    """
    cost_cfg = cfg["cost_matrix"]
    t_cfg = cost_cfg["threshold_grid"]
    ratios = cost_cfg["sensitivity_ratios"]

    summary_rows: List[Dict[str, Any]] = []
    grids: Dict[str, pd.DataFrame] = {}
    for fn_c, fp_c in ratios:
        g_df, summ = sweep_cost_thresholds(
            y_true=y_true,
            y_prob=y_prob,
            fn_cost=float(fn_c),
            fp_cost=float(fp_c),
            start=float(t_cfg["start"]),
            stop=float(t_cfg["stop"]),
            step=float(t_cfg["step"]),
        )
        summary_rows.append(summ)
        grids[summ["ratio_label"]] = g_df
    return pd.DataFrame(summary_rows), grids


def _weighted_average_precision_from_sorted(
    y_sorted: np.ndarray,
    group_ends: np.ndarray,
    weights_sorted: np.ndarray,
) -> float:
    """Exact sklearn average_precision_score for pre-sorted binary labels & bootstrap counts (weights)."""
    w_pos = weights_sorted * y_sorted
    cum_pos = np.cumsum(w_pos)[group_ends]
    cum_all = np.cumsum(weights_sorted)[group_ends]
    total_pos = float(cum_pos[-1])
    if total_pos <= 0.0:
        return float("nan")

    recalls = cum_pos / total_pos
    precisions = np.divide(cum_pos, cum_all, out=np.zeros_like(cum_pos, dtype=np.float64), where=cum_all > 0)
    prev_recalls = np.empty_like(recalls)
    prev_recalls[0] = 0.0
    prev_recalls[1:] = recalls[:-1]
    return float(np.sum((recalls - prev_recalls) * precisions))


def _prepare_sorted_ap_index(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute descending-score sort order and unique-score group boundaries for exact fast AP."""
    order = np.argsort(-y_prob, kind="mergesort")
    p_sorted = y_prob[order]
    y_sorted = y_true[order].astype(np.float64)
    # Mark last index of each tied score group (matching sklearn precision_recall_curve)
    distinct = np.where(np.diff(p_sorted) != 0.0)[0]
    group_ends = np.r_[distinct, len(p_sorted) - 1]
    return order, y_sorted, group_ends


def apply_holm_bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Apply step-down Holm–Bonferroni multiple-comparison p-value adjustment.

    What: Adjusts raw two-sided p-values to control Family-Wise Error Rate (FWER <= alpha).
    Why: Required by RQ3 & Phase 6 DoD when comparing Champion against multiple baselines simultaneously.
    Input: p_values (sequence of float in [0, 1]).
    Output: np.ndarray of adjusted p-values in original input order.
    How: Sorts p-values ascending, multiplies p_(i) by (m - i), enforces monotonicity, clips at 1.0.
    """
    p_arr = np.asarray(p_values, dtype=np.float64)
    m = len(p_arr)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p_arr, kind="mergesort")
    p_sorted = p_arr[order]
    adjusted_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i in range(m):
        val = min(1.0, float((m - i) * p_sorted[i]))
        running_max = max(running_max, val)
        adjusted_sorted[i] = running_max
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted


def paired_bootstrap_test(
    y_true: Any,
    prob_a: Any,
    prob_b: Any,
    threshold_a: float,
    threshold_b: float,
    n_bootstrap: int = 10000,
    alpha: float = 0.01,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
    seed: int = 42,
    desc: str = "",
) -> Dict[str, Any]:
    """Run exact Paired Bootstrap test (b=10,000, alpha=0.01) comparing Model A (Champion) vs. Model B (Baseline).

    What: Tests paired differences Delta_PR_AUC = PR_AUC(A) - PR_AUC(B) and Delta_Cost = Cost(A) - Cost(B).
    Why: Quantifies statistical significance (99% CI and two-sided p-value) on the locked Test set (RQ3).
    Input: y_true, prob_a, prob_b, threshold_a, threshold_b, n_bootstrap=10000, alpha=0.01, fn_cost=5, fp_cost=1, seed=42.
    Output: Dict with observed metrics, deltas, CI bounds, raw p-values, and bootstrap delta arrays.
    How: Draws exact Multinomial(n, 1/n) resample counts per iteration so Cost & AP are mathematically identical
         to with-replacement resampling while executing 10,000 iterations in a few seconds on CPU.
    """
    y_t = np.asarray(y_true, dtype=int)
    p_a = np.asarray(prob_a, dtype=np.float64)
    p_b = np.asarray(prob_b, dtype=np.float64)
    n = len(y_t)
    if not (len(p_a) == n and len(p_b) == n):
        raise ValueError("y_true, prob_a, and prob_b must have identical lengths.")

    pred_a = (p_a >= float(threshold_a)).astype(int)
    pred_b = (p_b >= float(threshold_b)).astype(int)

    unit_cost_a = np.where((y_t == 1) & (pred_a == 0), fn_cost, np.where((y_t == 0) & (pred_a == 1), fp_cost, 0.0))
    unit_cost_b = np.where((y_t == 1) & (pred_b == 0), fn_cost, np.where((y_t == 0) & (pred_b == 1), fp_cost, 0.0))
    diff_unit_cost = unit_cost_a - unit_cost_b

    obs_pr_a = float(average_precision_score(y_t, p_a))
    obs_pr_b = float(average_precision_score(y_t, p_b))
    obs_delta_pr = obs_pr_a - obs_pr_b

    obs_cost_a = float(np.sum(unit_cost_a))
    obs_cost_b = float(np.sum(unit_cost_b))
    obs_delta_cost = obs_cost_a - obs_cost_b

    ord_a, y_sa, ends_a = _prepare_sorted_ap_index(y_t, p_a)
    ord_b, y_sb, ends_b = _prepare_sorted_ap_index(y_t, p_b)

    rng = np.random.default_rng(int(seed))
    probs_uniform = np.full(n, 1.0 / float(n), dtype=np.float64)

    delta_pr = np.empty(int(n_bootstrap), dtype=np.float64)
    delta_cost = np.empty(int(n_bootstrap), dtype=np.float64)

    batch_size = 500
    bar_desc = desc or f"[Bootstrap b={n_bootstrap:,}]"
    with make_progress(total=int(n_bootstrap), desc=bar_desc, unit="iter", leave=False) as bar:
        done = 0
        while done < int(n_bootstrap):
            cur = min(batch_size, int(n_bootstrap) - done)
            # Draw exact paired bootstrap counts (cur x n)
            weights_mat = rng.multinomial(n, probs_uniform, size=cur)
            # Vectorized paired cost difference: (cur x n) @ (n,) -> (cur,)
            delta_cost[done : done + cur] = weights_mat @ diff_unit_cost
            # Exact paired AP difference
            for j in range(cur):
                w = weights_mat[j]
                ap_a = _weighted_average_precision_from_sorted(y_sa, ends_a, w[ord_a])
                ap_b = _weighted_average_precision_from_sorted(y_sb, ends_b, w[ord_b])
                delta_pr[done + j] = ap_a - ap_b
            done += cur
            bar.update(cur)

    valid_pr = delta_pr[np.isfinite(delta_pr)]
    lo_q, hi_q = float(alpha / 2.0), float(1.0 - alpha / 2.0)

    def _two_sided_p(arr: np.ndarray) -> float:
        b_eff = len(arr)
        if b_eff == 0:
            return 1.0
        p_neg = float(np.sum(arr <= 0.0))
        p_pos = float(np.sum(arr >= 0.0))
        return float(min(1.0, (2.0 * min(p_neg, p_pos) + 1.0) / (b_eff + 1.0)))

    return {
        "n_bootstrap": int(n_bootstrap),
        "alpha": float(alpha),
        "obs_pr_auc_a": round(obs_pr_a, 6),
        "obs_pr_auc_b": round(obs_pr_b, 6),
        "obs_delta_pr_auc": round(obs_delta_pr, 6),
        "ci_pr_auc_low": round(float(np.quantile(valid_pr, lo_q)), 6),
        "ci_pr_auc_high": round(float(np.quantile(valid_pr, hi_q)), 6),
        "p_value_pr_auc_raw": _two_sided_p(valid_pr),
        "obs_cost_a": round(obs_cost_a, 2),
        "obs_cost_b": round(obs_cost_b, 2),
        "obs_delta_cost": round(obs_delta_cost, 2),
        "cost_reduction_pct": round(100.0 * (obs_cost_b - obs_cost_a) / max(obs_cost_b, 1e-9), 2),
        "ci_cost_low": round(float(np.quantile(delta_cost, lo_q)), 2),
        "ci_cost_high": round(float(np.quantile(delta_cost, hi_q)), 2),
        "p_value_cost_raw": _two_sided_p(delta_cost),
    }


def compute_learning_curve(
    unfitted_pipeline: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    fractions: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 1.0),
    fit_params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Compute expanding-prefix temporal Learning Curve from 10% to 100% of Train evaluated on Val.

    What: Fits Champion pipeline on increasing chronological prefixes of Train and records Train vs. Val PR-AUC & ROC-AUC.
    Why: Diagnoses Bias vs. Variance convergence as historical order volume grows (Phase 6 DoD item 4).
    Input: unfitted_pipeline, X_train, y_train, X_val, y_val, fractions, optional fit_params.
    Output: pd.DataFrame with fraction, n_train_samples, train/val PR-AUC, ROC-AUC, and generalization gap.
    How: Slices first int(len(X_train) * frac) chronological rows, clones & fits pipeline, scores Train slice & Val.
    """
    n_total = len(y_train)
    rows: List[Dict[str, Any]] = []
    with make_progress(fractions, total=len(fractions), desc="[Phase 6 | 3/4] Learning Curve (10%->100%)", unit="frac") as bar:
        for frac in bar:
            k = max(200, int(round(n_total * float(frac))))
            k = min(k, n_total)
            bar.set_postfix_str(f"frac={int(round(100 * frac))}% (n={k:,})")

            X_sub = X_train.iloc[:k]
            y_sub = y_train[:k]
            sliced_params: Dict[str, Any] = {}
            if fit_params:
                for key, val in fit_params.items():
                    if hasattr(val, "__len__") and len(val) == n_total:
                        sliced_params[key] = np.asarray(val)[:k]
                    else:
                        sliced_params[key] = val

            est = clone(unfitted_pipeline)
            est.fit(X_sub, y_sub, **sliced_params)
            p_tr = est.predict_proba(X_sub)[:, 1]
            p_va = est.predict_proba(X_val)[:, 1]

            tr_pr = float(average_precision_score(y_sub, p_tr))
            va_pr = float(average_precision_score(y_val, p_va))
            tr_roc = float(roc_auc_score(y_sub, p_tr))
            va_roc = float(roc_auc_score(y_val, p_va))
            tr_ll = float(log_loss(y_sub, np.clip(p_tr, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
            va_ll = float(log_loss(y_val, np.clip(p_va, 1e-6, 1.0 - 1e-6), labels=[0, 1]))

            rows.append({
                "fraction": float(frac),
                "n_train_samples": int(k),
                "train_late_rate": round(float(np.mean(y_sub)), 6),
                "train_pr_auc": round(tr_pr, 6),
                "val_pr_auc": round(va_pr, 6),
                "pr_auc_gap": round(tr_pr - va_pr, 6),
                "train_roc_auc": round(tr_roc, 6),
                "val_roc_auc": round(va_roc, 6),
                "roc_auc_gap": round(tr_roc - va_roc, 6),
                "train_log_loss": round(tr_ll, 6),
                "val_log_loss": round(va_ll, 6),
                "log_loss_gap": round(va_ll - tr_ll, 6),
            })
    return pd.DataFrame(rows)


# ==============================================================================
# PHASE 6 ORCHESTRATOR: CHAMPION SELECTION -> CALIBRATION -> TEST 1x -> BOOTSTRAP
# ==============================================================================


def _load_locked_test_split(cfg: Dict[str, Any], val_df: pd.DataFrame) -> pd.DataFrame:
    """Open data/processed/test.parquet ONCE with strict temporal & zero-leakage verification."""
    test_path = get_path(cfg["paths"]["processed_dir"]) / "test.parquet"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing Test split: {test_path}. Run `python -m src.features` first.")
    test_df = pd.read_parquet(test_path)
    target_col = cfg["data"]["target_column"]
    forbidden = set(cfg["data"]["forbidden_columns"])
    leaked = forbidden & set(test_df.columns)
    if leaked:
        raise ValueError(f"Leakage detected in test.parquet: {sorted(leaked)}")
    if "prediction_time" in val_df.columns and "prediction_time" in test_df.columns:
        if not (val_df["prediction_time"].max() < test_df["prediction_time"].min()):
            raise ValueError("Temporal split violated: val.max >= test.min.")
    if test_df[target_col].isna().any() or not test_df[target_col].isin([0, 1]).all():
        raise ValueError("Test target contains invalid values.")
    return test_df


def _build_candidate_pipeline(
    model_family: str,
    strategy: str,
    best_params: Dict[str, Any],
    cfg: Dict[str, Any],
    y_train: np.ndarray,
) -> Tuple[Any, Dict[str, Any]]:
    """Construct unfitted make_pipeline() and fit_params for a winning Phase 5 (family, strategy) config."""
    from src.model import build_model
    from src.model.naive_bayes import build_cost_sample_weights
    from src.preprocess import make_pipeline
    from src.train import _build_strategy_overrides

    pos_weight = float(cfg["imbalance"]["pos_weight"])
    overrides = _build_strategy_overrides(model_family, strategy, best_params, pos_weight)
    if model_family == "mlp":
        overrides["show_progress"] = False
    est = build_model(model_family, cfg, **overrides)
    pipe = make_pipeline(model=est, use_smote=(strategy == "smotenc"), cfg=cfg)
    fit_params: Dict[str, Any] = {}
    if model_family == "naive_bayes" and strategy == "cost_weighted":
        fit_params["model__sample_weight"] = build_cost_sample_weights(y_train, pos_weight=pos_weight)
    return pipe, fit_params


def run_phase6_evaluation(
    cfg: Optional[Dict[str, Any]] = None,
    save_artifacts: bool = True,
    smoke: bool = False,
    output_dirs: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Run complete Phase 6: Val Champion selection, Threshold/Sensitivity sweep, Learning Curve, Single-Open Test & Bootstrap.

    What: Evaluates top Phase 5 models across calibration regimes (uncalibrated, 5-fold OOF, 85/15 temporal OOF) on Val,
          locks 1 Champion + optimal threshold t*, exports offline joblib + metadata, computes Learning Curve, and opens
          Test ONCE for Paired Bootstrap (b=10,000, alpha=0.01, Holm–Bonferroni).
    Why: Delivers all Phase 6 DoD tables, 5 evaluation figures (300 DPI), and Handoff 2 artifacts for Phase 7–8.
    Input: cfg (optional dict), save_artifacts (bool=True), smoke (bool=False), optional output_dirs (for isolated testing).
    Output: Dict containing champion metadata, Val selection table, sensitivity table, Test metrics, Bootstrap p-values, artifacts.
    How: Strictly isolates Val decisions before loading test.parquet; logs every step via RunTracker + tqdm.
    """
    from src import visualize
    from src.model import build_model
    from src.model.calibration import ChampionPipeline, fit_all_calibration_variants
    from src.preprocess import make_pipeline
    from src.tracking import RunTracker
    from src.train import load_train_val_splits

    cfg = cfg or load_config()
    seed = int(cfg["project"]["random_state"])
    set_global_seeds(seed)

    target_col = cfg["data"]["target_column"]
    fn_cost = float(cfg["cost_matrix"]["primary_fn_cost"])
    fp_cost = float(cfg["cost_matrix"]["primary_fp_cost"])
    t_cfg = cfg["cost_matrix"]["threshold_grid"]
    eval_cfg = cfg["evaluation"]
    n_bootstrap = 300 if smoke else int(eval_cfg["bootstrap_iterations"])
    alpha = float(eval_cfg["alpha"])
    cal_ratio = float(cfg["calibration"]["train_fit_ratio"])
    lc_fractions = [0.25, 0.5, 1.0] if smoke else list(eval_cfg["learning_curve_fractions"])

    tracker = RunTracker(cfg)
    t_start = time.perf_counter()
    tracker.log_stage(
        "phase6_evaluation_bootstrap",
        "STARTED",
        {
            "smoke": smoke,
            "bootstrap_iterations": n_bootstrap,
            "alpha": alpha,
            "fn_cost": fn_cost,
            "fp_cost": fp_cost,
        },
    )

    try:
        # ------------------------------------------------------------------
        # 1. Load Train & Val ONLY (Test remains strictly locked during steps 1–3)
        # ------------------------------------------------------------------
        train_df, val_df = load_train_val_splits(cfg)
        if smoke:
            train_df = train_df.tail(2500).reset_index(drop=True)
            val_df = val_df.head(1000).reset_index(drop=True)

        X_train, y_train = train_df[FEATURES], train_df[target_col].to_numpy(dtype=int)
        X_val, y_val = val_df[FEATURES], val_df[target_col].to_numpy(dtype=int)

        metrics_read_dir = get_path(cfg["paths"]["metrics_dir"])
        p5_val_csv = metrics_read_dir / "val_model_comparison.csv"
        if not p5_val_csv.exists():
            raise FileNotFoundError(
                f"Missing Phase 5 output {p5_val_csv}. Run `python -m src.train --phase phase5` first."
            )
        p5_val_df = pd.read_csv(p5_val_csv)

        # Pick best strategy per family from Phase 5 Val results (top 1 per family = 5 families)
        top_per_family = (
            p5_val_df.sort_values(["val_pr_auc", "val_total_cost"], ascending=[False, True])
            .groupby("model_family", as_index=False)
            .first()
            .sort_values("val_pr_auc", ascending=False)
            .reset_index(drop=True)
        )
        if smoke:
            # Keep LR + DT + RF in smoke mode so test runs in ~15 seconds while exercising all code paths
            top_per_family = top_per_family[
                top_per_family["model_family"].isin(["logistic_regression", "decision_tree", "random_forest"])
            ].reset_index(drop=True)

        # Calibration regimes compared on Val: uncalibrated + 5-fold OOF (sigmoid/isotonic) + 85/15 temporal OOF (sigmoid/isotonic)
        cal_modes = (
            ["uncalibrated", "oof_5fold_sigmoid", "oof_85_15_sigmoid"]
            if smoke
            else ["uncalibrated", "oof_5fold_sigmoid", "oof_5fold_isotonic", "oof_85_15_sigmoid", "oof_85_15_isotonic"]
        )

        # ------------------------------------------------------------------
        # 2. Val Champion Selection across 5 families x calibration regimes + Rule Baseline
        # ------------------------------------------------------------------
        selection_rows: List[Dict[str, Any]] = []
        fitted_candidates: Dict[str, Dict[str, Any]] = {}
        best_fitted_by_family: Dict[str, Dict[str, Any]] = {}

        # Baseline 0 (Rule-Based) on Val for reference
        rule_model = build_model("rule_baseline", cfg).fit(X_train, y_train)
        p_val_rule = rule_model.predict_proba(X_val)[:, 1]
        m_val_rule = evaluate_binary_predictions(y_val, p_val_rule, threshold=0.5, fn_cost=fn_cost, fp_cost=fp_cost)
        selection_rows.append({
            "candidate_id": "rule_baseline__default__none",
            "model_family": "rule_baseline",
            "imbalance_strategy": "default",
            "calibration_method": "none",
            "best_params": rule_model.get_rule_description(),
            "val_pr_auc": round(m_val_rule["pr_auc"], 6),
            "val_roc_auc": round(m_val_rule["roc_auc"], 6),
            "val_brier_score": round(compute_brier_score(y_val, p_val_rule), 6),
            "val_ece_10bins": round(compute_ece(y_val, p_val_rule, n_bins=10), 6),
            "optimal_threshold_val": 0.5,
            "val_cost_at_t_star": round(m_val_rule["total_cost"], 2),
            "val_cost_at_bayes_1_6": round(m_val_rule["total_cost"], 2),
            "val_cost_at_default_05": round(m_val_rule["total_cost"], 2),
            "val_precision_at_t_star": round(m_val_rule["precision"], 6),
            "val_recall_at_t_star": round(m_val_rule["recall"], 6),
            "val_f1_at_t_star": round(m_val_rule["f1"], 6),
            "is_champion": False,
            "run_id": tracker.run_id,
        })

        # Baseline 1 (Raw CART) on Val for reference & Test bootstrap
        raw_cart_pipe = make_pipeline(model=build_model("decision_tree", cfg), use_smote=False, cfg=cfg)
        raw_cart_pipe.fit(X_train, y_train)
        p_val_raw_cart = raw_cart_pipe.predict_proba(X_val)[:, 1]
        m_val_raw_cart = evaluate_binary_predictions(
            y_val, p_val_raw_cart, threshold=0.5, fn_cost=fn_cost, fp_cost=fp_cost
        )
        selection_rows.append({
            "candidate_id": "decision_tree_raw__default__none",
            "model_family": "decision_tree_raw",
            "imbalance_strategy": "default",
            "calibration_method": "none",
            "best_params": "unpruned_raw_cart",
            "val_pr_auc": round(m_val_raw_cart["pr_auc"], 6),
            "val_roc_auc": round(m_val_raw_cart["roc_auc"], 6),
            "val_brier_score": round(compute_brier_score(y_val, p_val_raw_cart), 6),
            "val_ece_10bins": round(compute_ece(y_val, p_val_raw_cart, n_bins=10), 6),
            "optimal_threshold_val": 0.5,
            "val_cost_at_t_star": round(m_val_raw_cart["total_cost"], 2),
            "val_cost_at_bayes_1_6": round(m_val_raw_cart["total_cost"], 2),
            "val_cost_at_default_05": round(m_val_raw_cart["total_cost"], 2),
            "val_precision_at_t_star": round(m_val_raw_cart["precision"], 6),
            "val_recall_at_t_star": round(m_val_raw_cart["recall"], 6),
            "val_f1_at_t_star": round(m_val_raw_cart["f1"], 6),
            "is_champion": False,
            "run_id": tracker.run_id,
        })

        total_val_evals = len(top_per_family) * len(cal_modes)
        with make_progress(total=total_val_evals, desc="[Phase 6 | 1/4] Val Champion & Calibration", unit="cand") as bar:
            for _, row_f in top_per_family.iterrows():
                fam = str(row_f["model_family"])
                strat = str(row_f["imbalance_strategy"])
                best_params = json.loads(str(row_f["best_params"]))
                if smoke and fam == "random_forest":
                    best_params = {**best_params, "n_estimators": 30}
                if smoke and fam == "mlp":
                    best_params = {**best_params, "max_epochs": 4, "patience": 2}

                unfitted_pipe, fit_params = _build_candidate_pipeline(fam, strat, best_params, cfg, y_train)
                bar.set_postfix_str(f"fitting {fam}[{strat}] calibration variants")
                fitted_variants = fit_all_calibration_variants(
                    base_pipeline=unfitted_pipe,
                    X_train=X_train,
                    y_train=y_train,
                    cal_modes=cal_modes,
                    fit_params=fit_params,
                    n_splits=3 if smoke else 5,
                    train_fit_ratio=cal_ratio,
                    random_state=seed,
                )

                for cal_mode in cal_modes:
                    cand_id = f"{fam}__{strat}__{cal_mode}"
                    bar.set_postfix_str(cand_id)
                    est_obj = fitted_variants[cal_mode]
                    p_val = est_obj.predict_proba(X_val)[:, 1]
                    _, sweep_sum = sweep_cost_thresholds(
                        y_true=y_val,
                        y_prob=p_val,
                        fn_cost=fn_cost,
                        fp_cost=fp_cost,
                        start=float(t_cfg["start"]),
                        stop=float(t_cfg["stop"]),
                        step=float(t_cfg["step"]),
                    )
                    pr_v = float(average_precision_score(y_val, p_val))
                    roc_v = float(roc_auc_score(y_val, p_val))
                    brier_v = compute_brier_score(y_val, p_val)
                    ece_v = compute_ece(y_val, p_val, n_bins=10)

                    sel_row = {
                        "candidate_id": cand_id,
                        "model_family": fam,
                        "imbalance_strategy": strat,
                        "calibration_method": cal_mode,
                        "best_params": json.dumps(best_params, sort_keys=True),
                        "val_pr_auc": round(pr_v, 6),
                        "val_roc_auc": round(roc_v, 6),
                        "val_brier_score": round(brier_v, 6),
                        "val_ece_10bins": round(ece_v, 6),
                        "optimal_threshold_val": sweep_sum["optimal_threshold"],
                        "val_cost_at_t_star": sweep_sum["cost_at_optimal_t"],
                        "val_cost_at_bayes_1_6": sweep_sum["cost_at_bayes_t"],
                        "val_cost_at_default_05": sweep_sum["cost_at_default_05"],
                        "val_precision_at_t_star": sweep_sum["precision_at_t_star"],
                        "val_recall_at_t_star": sweep_sum["recall_at_t_star"],
                        "val_f1_at_t_star": sweep_sum["f1_at_t_star"],
                        "is_champion": False,
                        "run_id": tracker.run_id,
                    }
                    selection_rows.append(sel_row)
                    fitted_candidates[cand_id] = {
                        "estimator": est_obj,
                        "unfitted_base_pipe": unfitted_pipe,
                        "fit_params": fit_params,
                        "row": sel_row,
                        "val_prob": p_val,
                    }

                    # Track best calibrated/uncalibrated variant per family
                    prev = best_fitted_by_family.get(fam)
                    if prev is None or (
                        sel_row["val_cost_at_t_star"],
                        -sel_row["val_pr_auc"],
                        sel_row["val_brier_score"],
                    ) < (
                        prev["row"]["val_cost_at_t_star"],
                        -prev["row"]["val_pr_auc"],
                        prev["row"]["val_brier_score"],
                    ):
                        best_fitted_by_family[fam] = fitted_candidates[cand_id]

                    bar.update(1)

        val_sel_df = pd.DataFrame(selection_rows)
        ml_only = val_sel_df[~val_sel_df["model_family"].isin(["rule_baseline", "decision_tree_raw"])].copy()
        # Select single Champion on Val: lowest Val Optimal Cost (5:1) -> highest Val PR-AUC -> lowest Val Brier
        champ_row = ml_only.sort_values(
            ["val_cost_at_t_star", "val_pr_auc", "val_brier_score"],
            ascending=[True, False, True],
        ).iloc[0]
        champ_id = str(champ_row["candidate_id"])
        val_sel_df.loc[val_sel_df["candidate_id"] == champ_id, "is_champion"] = True
        val_sel_df = val_sel_df.sort_values(["val_cost_at_t_star", "val_pr_auc"], ascending=[True, False]).reset_index(drop=True)

        champ_bundle = fitted_candidates[champ_id]
        t_star = float(champ_row["optimal_threshold_val"])
        tracker.logger.info(
            "Champion LOCKED on Val | %s | t*=%.2f | Val Cost=%.0f | Val PR-AUC=%.4f | Val ROC-AUC=%.4f | Val Brier=%.4f",
            champ_id,
            t_star,
            champ_row["val_cost_at_t_star"],
            champ_row["val_pr_auc"],
            champ_row["val_roc_auc"],
            champ_row["val_brier_score"],
        )

        # ------------------------------------------------------------------
        # 3. Threshold Sweep (5:1) & Cost Sensitivity (3:1, 5:1, 10:1) on Val
        # ------------------------------------------------------------------
        with make_progress(total=1, desc="[Phase 6 | 2/4] Cost Sensitivity (3:1/5:1/10:1)", unit="sweep") as sbar:
            sensitivity_df, grids_by_ratio = run_cost_sensitivity_analysis(
                y_true=y_val, y_prob=champ_bundle["val_prob"], cfg=cfg
            )
            sensitivity_df["champion_id"] = champ_id
            sensitivity_df["run_id"] = tracker.run_id
            sbar.update(1)

        # ------------------------------------------------------------------
        # 4. Learning Curve (10% -> 100% Train) using Champion architecture
        # ------------------------------------------------------------------
        lc_df = compute_learning_curve(
            unfitted_pipeline=champ_bundle["unfitted_base_pipe"],
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            fractions=lc_fractions,
            fit_params=champ_bundle["fit_params"],
        )
        lc_df["champion_id"] = champ_id
        lc_df["run_id"] = tracker.run_id

        # ------------------------------------------------------------------
        # 5. Package Offline Champion Bundle (models/champion_calibrated_pipeline.joblib)
        # ------------------------------------------------------------------
        champion_pkg = ChampionPipeline(
            estimator=champ_bundle["estimator"],
            threshold=t_star,
            model_family=str(champ_row["model_family"]),
            imbalance_strategy=str(champ_row["imbalance_strategy"]),
            calibration_method=str(champ_row["calibration_method"]),
            feature_names=FEATURES,
            fn_cost=fn_cost,
            fp_cost=fp_cost,
            run_id=tracker.run_id,
        )

        # ------------------------------------------------------------------
        # 6. SINGLE-OPEN LOCKED TEST EVALUATION + PAIRED BOOTSTRAP (b=10,000, Holm–Bonferroni)
        # ------------------------------------------------------------------
        test_df = _load_locked_test_split(cfg, val_df=val_df)
        if smoke:
            test_df = test_df.head(1000).reset_index(drop=True)
        X_test, y_test = test_df[FEATURES], test_df[target_col].to_numpy(dtype=int)
        tracker.logger.info(
            "OPENED LOCKED TEST SPLIT (ONCE) | shape=%s | late_rate=%.2f%% (%d late)",
            X_test.shape,
            100.0 * y_test.mean(),
            int(y_test.sum()),
        )

        # Assemble exact Test comparison roster per RQ3 & Phase 6 DoD:
        # Champion (t*) vs. (1) Raw CART (0.5), (2) Best Interpretable (Pruned DT if Champ=LR else LR), (3) Rule Baseline (0.5), (4) Best Runner-Up
        champ_fam = str(champ_row["model_family"])
        interpretable_fam = "decision_tree" if champ_fam == "logistic_regression" else "logistic_regression"
        if interpretable_fam not in best_fitted_by_family:
            interpretable_fam = next(f for f in best_fitted_by_family if f != champ_fam)

        runner_up_candidates = [
            f for f in best_fitted_by_family if f not in {champ_fam, interpretable_fam}
        ]
        runner_up_fam = None
        if runner_up_candidates:
            runner_up_fam = min(
                runner_up_candidates,
                key=lambda f: (best_fitted_by_family[f]["row"]["val_cost_at_t_star"], -best_fitted_by_family[f]["row"]["val_pr_auc"]),
            )

        test_roster: List[Tuple[str, str, Any, float]] = [
            ("champion", f"Champion: {champ_id}", champion_pkg, t_star),
            ("baseline0_rule", "Baseline 0: Rule-Based (t=0.5)", rule_model, 0.5),
            ("baseline1_raw_cart", "Baseline 1: Raw CART Unpruned (t=0.5)", raw_cart_pipe, 0.5),
            (
                f"interpretable_{interpretable_fam}",
                f"Best Interpretable: {best_fitted_by_family[interpretable_fam]['row']['candidate_id']}",
                best_fitted_by_family[interpretable_fam]["estimator"],
                float(best_fitted_by_family[interpretable_fam]["row"]["optimal_threshold_val"]),
            ),
        ]
        if runner_up_fam is not None:
            test_roster.append((
                f"runner_up_{runner_up_fam}",
                f"Runner-Up: {best_fitted_by_family[runner_up_fam]['row']['candidate_id']}",
                best_fitted_by_family[runner_up_fam]["estimator"],
                float(best_fitted_by_family[runner_up_fam]["row"]["optimal_threshold_val"]),
            ))

        test_probs_map: Dict[str, np.ndarray] = {}
        test_thresh_map: Dict[str, float] = {}
        test_label_map: Dict[str, str] = {}
        test_metric_rows: List[Dict[str, Any]] = []

        for key, label, model_obj, thr in test_roster:
            p_te = model_obj.predict_proba(X_test)[:, 1]
            test_probs_map[key] = p_te
            test_thresh_map[key] = thr
            test_label_map[key] = label

            m_te = evaluate_binary_predictions(y_test, p_te, threshold=thr, fn_cost=fn_cost, fp_cost=fp_cost)
            m_te_05 = evaluate_binary_predictions(y_test, p_te, threshold=0.5, fn_cost=fn_cost, fp_cost=fp_cost)
            test_metric_rows.append({
                "model_key": key,
                "model_label": label,
                "threshold_used": thr,
                "test_pr_auc": round(m_te["pr_auc"], 6),
                "test_roc_auc": round(m_te["roc_auc"], 6),
                "test_precision": round(m_te["precision"], 6),
                "test_recall": round(m_te["recall"], 6),
                "test_specificity": round(m_te["specificity"], 6),
                "test_fpr": round(m_te["fpr"], 6),
                "test_fnr": round(m_te["fnr"], 6),
                "test_f1": round(m_te["f1"], 6),
                "test_f2": round(m_te["f2"], 6),
                "test_log_loss": round(m_te["log_loss"], 6),
                "test_tp": m_te["tp"],
                "test_fp": m_te["fp"],
                "test_tn": m_te["tn"],
                "test_fn": m_te["fn"],
                "test_total_cost": round(m_te["total_cost"], 2),
                "test_cost_at_default_05": round(m_te_05["total_cost"], 2),
                "test_avg_cost_per_order": round(m_te["avg_cost_per_order"], 6),
                "test_brier_score": round(compute_brier_score(y_test, p_te), 6),
                "test_ece_10bins": round(compute_ece(y_test, p_te, n_bins=10), 6),
                "run_id": tracker.run_id,
            })

        test_final_df = pd.DataFrame(test_metric_rows)
        champ_test_cost = float(test_final_df.loc[test_final_df["model_key"] == "champion", "test_total_cost"].iloc[0])
        champ_test_cost_05 = float(test_final_df.loc[test_final_df["model_key"] == "champion", "test_cost_at_default_05"].iloc[0])
        rule_test_cost = float(test_final_df.loc[test_final_df["model_key"] == "baseline0_rule", "test_total_cost"].iloc[0])
        raw_cart_test_cost = float(test_final_df.loc[test_final_df["model_key"] == "baseline1_raw_cart", "test_total_cost"].iloc[0])
        no_action_test_cost = float(fn_cost * int(y_test.sum()))

        cost_reduction_summary = {
            "champion_test_cost_t_star": champ_test_cost,
            "champion_test_cost_t_05": champ_test_cost_05,
            "no_intervention_test_cost": no_action_test_cost,
            "reduction_vs_rule_baseline_pct": round(100.0 * (rule_test_cost - champ_test_cost) / max(rule_test_cost, 1e-9), 2),
            "reduction_vs_raw_cart_pct": round(100.0 * (raw_cart_test_cost - champ_test_cost) / max(raw_cart_test_cost, 1e-9), 2),
            "reduction_vs_champion_t05_pct": round(100.0 * (champ_test_cost_05 - champ_test_cost) / max(champ_test_cost_05, 1e-9), 2),
            "reduction_vs_no_action_pct": round(100.0 * (no_action_test_cost - champ_test_cost) / max(no_action_test_cost, 1e-9), 2),
        }

        # Paired Bootstrap Tests (Champion vs. each comparator, with Holm–Bonferroni correction)
        boot_rows: List[Dict[str, Any]] = []
        comparators = [k for k, _, _, _ in test_roster if k != "champion"]
        with make_progress(
            enumerate(comparators, start=1),
            total=len(comparators),
            desc=f"[Phase 6 | 4/4] Paired Bootstrap (b={n_bootstrap:,})",
            unit="cmp",
        ) as bbar:
            for cmp_idx, comp_key in bbar:
                bbar.set_postfix_str(f"Champion vs {comp_key}")
                bres = paired_bootstrap_test(
                    y_true=y_test,
                    prob_a=test_probs_map["champion"],
                    prob_b=test_probs_map[comp_key],
                    threshold_a=t_star,
                    threshold_b=test_thresh_map[comp_key],
                    n_bootstrap=n_bootstrap,
                    alpha=alpha,
                    fn_cost=fn_cost,
                    fp_cost=fp_cost,
                    seed=seed + cmp_idx,
                    desc=f"    [Bootstrap vs {comp_key}]",
                )
                boot_rows.append({
                    "champion_id": champ_id,
                    "comparator_key": comp_key,
                    "comparator_label": test_label_map[comp_key],
                    "champion_threshold": t_star,
                    "comparator_threshold": test_thresh_map[comp_key],
                    **bres,
                    "run_id": tracker.run_id,
                })

        boot_df = pd.DataFrame(boot_rows)
        boot_df["p_value_pr_auc_holm"] = np.round(apply_holm_bonferroni(boot_df["p_value_pr_auc_raw"]), 6)
        boot_df["p_value_cost_holm"] = np.round(apply_holm_bonferroni(boot_df["p_value_cost_raw"]), 6)
        boot_df["significant_pr_auc_alpha001"] = (boot_df["p_value_pr_auc_holm"] < alpha) & (boot_df["obs_delta_pr_auc"] > 0)
        boot_df["significant_cost_alpha001"] = (boot_df["p_value_cost_holm"] < alpha) & (boot_df["obs_delta_cost"] < 0)

        # Build test_predictions_latest.csv (also serves Phase 7 error & regional fairness analysis)
        p_te_champ = test_probs_map["champion"]
        pred_te_champ = (p_te_champ >= t_star).astype(int)
        unit_cost_te = np.where(
            (y_test == 1) & (pred_te_champ == 0),
            fn_cost,
            np.where((y_test == 0) & (pred_te_champ == 1), fp_cost, 0.0),
        )
        err_type = np.where(
            (y_test == 1) & (pred_te_champ == 1),
            "TP",
            np.where((y_test == 0) & (pred_te_champ == 1), "FP", np.where((y_test == 1) & (pred_te_champ == 0), "FN", "TN")),
        )
        test_preds_df = pd.DataFrame({
            "order_id": test_df["order_id"].to_numpy(),
            "prediction_time": test_df["prediction_time"].to_numpy(),
            "seller_state": test_df["seller_state"].to_numpy(),
            "customer_state": test_df["customer_state"].to_numpy(),
            "customer_region": test_df["customer_region"].to_numpy(),
            "is_late": y_test,
            "prob_late": np.round(p_te_champ, 6),
            "pred_late": pred_te_champ,
            "risk_tier": champion_pkg.predict_risk_tier(X_test),
            "threshold_used": t_star,
            "unit_cost_5_1": unit_cost_te,
            "error_type": err_type,
            "run_id": tracker.run_id,
        })

        # ------------------------------------------------------------------
        # 7. Export all Phase 6 DoD artifacts & 5 Evaluation Figures (300 DPI)
        # ------------------------------------------------------------------
        artifact_paths: Dict[str, str] = {}
        if save_artifacts:
            dirs = output_dirs or {}
            metrics_dir = ensure_dir(dirs.get("metrics_dir", cfg["paths"]["metrics_dir"]))
            models_dir = ensure_dir(dirs.get("models_dir", cfg["paths"]["models_dir"]))
            preds_dir = ensure_dir(dirs.get("predictions_dir", cfg["paths"]["predictions_dir"]))
            figures_dir = ensure_dir(dirs.get("figures_dir", get_path(cfg["paths"]["figures_dir"]) / "evaluation"))

            # Official DoD CSVs
            val_sel_csv = metrics_dir / "val_champion_selection.csv"
            sens_csv = metrics_dir / "threshold_cost_sensitivity.csv"
            grid51_csv = metrics_dir / "threshold_grid_val_5_1.csv"
            lc_csv = metrics_dir / "learning_curve.csv"
            test_metrics_csv = metrics_dir / "test_final_metrics.csv"
            boot_csv = metrics_dir / "bootstrap_pvalues.csv"
            test_preds_csv = preds_dir / "test_predictions_latest.csv"

            val_sel_df.to_csv(val_sel_csv, index=False, encoding="utf-8")
            sensitivity_df.to_csv(sens_csv, index=False, encoding="utf-8")
            grids_by_ratio["5:1"].assign(run_id=tracker.run_id).to_csv(grid51_csv, index=False, encoding="utf-8")
            lc_df.to_csv(lc_csv, index=False, encoding="utf-8")
            test_final_df.to_csv(test_metrics_csv, index=False, encoding="utf-8")
            boot_df.to_csv(boot_csv, index=False, encoding="utf-8")
            test_preds_df.to_csv(test_preds_csv, index=False, encoding="utf-8")

            # Handoff 2 offline Champion pipeline (compress=3) & training_metadata.json
            champ_joblib = models_dir / "champion_calibrated_pipeline.joblib"
            joblib.dump(champion_pkg, champ_joblib, compress=3)

            # Verify offline reload parity immediately
            reloaded_champ = joblib.load(champ_joblib)
            probe_p_orig = champion_pkg.predict_proba(X_val.head(32))[:, 1]
            probe_p_reload = reloaded_champ.predict_proba(X_val.head(32))[:, 1]
            if not np.allclose(probe_p_orig, probe_p_reload, atol=1e-6):
                raise AssertionError("Reloaded champion_calibrated_pipeline.joblib failed parity check!")

            champ_test_row = test_final_df[test_final_df["model_key"] == "champion"].iloc[0].to_dict()
            metadata_payload: Dict[str, Any] = {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "run_id": tracker.run_id,
                "champion_id": champ_id,
                "champion_model_family": str(champ_row["model_family"]),
                "imbalance_strategy": str(champ_row["imbalance_strategy"]),
                "calibration_method": str(champ_row["calibration_method"]),
                "best_params": json.loads(str(champ_row["best_params"])),
                "optimal_threshold": t_star,
                "bayes_threshold_5_1": round(compute_bayes_threshold(fn_cost, fp_cost), 6),
                "cost_matrix": {"fn_cost": fn_cost, "fp_cost": fp_cost},
                "risk_tiers": {"green_lt": round(0.5 * t_star, 4), "yellow_ge": round(0.5 * t_star, 4), "red_ge": t_star},
                "feature_columns": list(FEATURES),
                "feature_groups": {
                    "numeric": list(NUMERIC_FEATURES),
                    "binary": list(BINARY_FEATURES),
                    "categorical": list(CATEGORICAL_FEATURES),
                },
                "feature_dtypes": {c: str(train_df[c].dtype) for c in FEATURES},
                "val_metrics_at_t_star": {
                    "val_pr_auc": float(champ_row["val_pr_auc"]),
                    "val_roc_auc": float(champ_row["val_roc_auc"]),
                    "val_brier_score": float(champ_row["val_brier_score"]),
                    "val_ece_10bins": float(champ_row["val_ece_10bins"]),
                    "val_cost_at_t_star": float(champ_row["val_cost_at_t_star"]),
                    "val_f1_at_t_star": float(champ_row["val_f1_at_t_star"]),
                },
                "test_metrics_at_t_star": {k: (None if pd.isna(v) else v) for k, v in champ_test_row.items()},
                "cost_reduction_summary": cost_reduction_summary,
                "artifact_size_bytes": int(champ_joblib.stat().st_size),
            }
            meta_json = models_dir / "training_metadata.json"
            meta_json.write_text(json.dumps(metadata_payload, indent=2, ensure_ascii=False), encoding="utf-8")

            # 5 Required 300-DPI Evaluation Figures
            fig_pr = visualize.eval_pr_curve_test(
                y_test=y_test,
                probs_map=test_probs_map,
                labels_map=test_label_map,
                folder=figures_dir,
                run_id=tracker.run_id,
            )
            fig_roc = visualize.eval_roc_curve_test(
                y_test=y_test,
                probs_map=test_probs_map,
                labels_map=test_label_map,
                folder=figures_dir,
                run_id=tracker.run_id,
            )
            fig_cost = visualize.eval_cost_vs_threshold(
                grid_51_df=grids_by_ratio["5:1"],
                sensitivity_df=sensitivity_df,
                folder=figures_dir,
                champion_label=champ_id,
                run_id=tracker.run_id,
            )
            fig_lc = visualize.eval_learning_curve(
                lc_df=lc_df,
                folder=figures_dir,
                champion_label=champ_id,
                run_id=tracker.run_id,
            )
            fig_boot = visualize.eval_bootstrap_ci(
                boot_df=boot_df,
                folder=figures_dir,
                run_id=tracker.run_id,
            )
            cm_rows = test_final_df[test_final_df["model_key"].isin(["champion", "baseline0_rule"])].copy()
            fig_cm = visualize.eval_confusion_matrix_test(
                test_metrics_df=cm_rows,
                folder=figures_dir,
                run_id=tracker.run_id,
            )
            clf_report_txt = metrics_dir / "test_classification_report.txt"
            clf_rep_str = classification_report(
                y_test,
                pred_te_champ,
                target_names=["On-time (0)", "Late (1)"],
                digits=4,
                zero_division=0,
            )
            clf_f2 = float(fbeta_score(y_test, pred_te_champ, beta=2.0, zero_division=0))
            clf_report_txt.write_text(
                f"Champion: {champ_id} | Threshold t*={t_star:.2f} | Run_ID: {tracker.run_id}\n"
                f"{'=' * 72}\n{clf_rep_str}\n"
                f"F2-Score (beta=2.0, Recall-prioritized): {clf_f2:.4f}\n",
                encoding="utf-8",
            )

            if not smoke:
                tracker.append_experiment_row({
                    "stage": "phase6_test_final",
                    "model_name": champ_id,
                    "imbalance_strategy": str(champ_row["imbalance_strategy"]),
                    "split": "test",
                    "pr_auc": champ_test_row["test_pr_auc"],
                    "roc_auc": champ_test_row["test_roc_auc"],
                    "f1_late": champ_test_row["test_f1"],
                    "threshold": t_star,
                    "total_cost_5_1": champ_test_row["test_total_cost"],
                    "notes": f"red_vs_rule={cost_reduction_summary['reduction_vs_rule_baseline_pct']}%; red_vs_cart={cost_reduction_summary['reduction_vs_raw_cart_pct']}%",
                })

            artifact_paths = {
                "val_champion_selection_csv": str(val_sel_csv),
                "threshold_cost_sensitivity_csv": str(sens_csv),
                "threshold_grid_val_5_1_csv": str(grid51_csv),
                "learning_curve_csv": str(lc_csv),
                "test_final_metrics_csv": str(test_metrics_csv),
                "bootstrap_pvalues_csv": str(boot_csv),
                "test_predictions_latest_csv": str(test_preds_csv),
                "champion_joblib": str(champ_joblib),
                "training_metadata_json": str(meta_json),
                "fig_pr_curve": str(fig_pr),
                "fig_roc_curve": str(fig_roc),
                "fig_cost_threshold": str(fig_cost),
                "fig_learning_curve": str(fig_lc),
                "fig_bootstrap_ci": str(fig_boot),
                "fig_confusion_matrix": str(fig_cm),
                "test_classification_report_txt": str(clf_report_txt),
            }

        elapsed = round(time.perf_counter() - t_start, 2)
        tracker.log_stage(
            "phase6_evaluation_bootstrap",
            "COMPLETED",
            {
                "elapsed_sec": elapsed,
                "champion_id": champ_id,
                "optimal_threshold": t_star,
                "cost_reduction_summary": cost_reduction_summary,
                "artifacts": artifact_paths,
            },
        )
        return {
            "run_id": tracker.run_id,
            "champion_id": champ_id,
            "optimal_threshold": t_star,
            "val_selection_df": val_sel_df,
            "sensitivity_df": sensitivity_df,
            "learning_curve_df": lc_df,
            "test_final_df": test_final_df,
            "bootstrap_df": boot_df,
            "cost_reduction_summary": cost_reduction_summary,
            "artifacts": artifact_paths,
        }
    except Exception as exc:
        tracker.log_stage("phase6_evaluation_bootstrap", "FAILED", {"error": str(exc)})
        raise
    finally:
        tracker.close()


def main() -> None:
    """CLI entrypoint for Phase 6 evaluation, thresholding, learning curve & single-open Test bootstrap."""
    parser = argparse.ArgumentParser(description="Olist Late-Delivery Phase 6 Evaluation & Bootstrap Runner")
    parser.add_argument("--phase", choices=["phase6"], default="phase6")
    parser.add_argument("--smoke", action="store_true", help="Run fast isolated smoke verification.")
    args = parser.parse_args()
    if args.phase == "phase6":
        run_phase6_evaluation(smoke=args.smoke)


if __name__ == "__main__":
    main()
