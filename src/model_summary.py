"""Master Model Summary Registry (Phases 4–7, modeled on Lab_TimeSeries Master Model Summary).

What: Automatically extracts and aggregates comprehensive statistical profiles across Phase 4 baselines,
      Phase 5 (5 families x 3 imbalance strategies + OOF calibration), Phase 6 (Val Champion cost sweep,
      sensitivity, learning curve, locked Test evaluation & Paired Bootstrap Holm–Bonferroni), and Phase 7
      (3-layer explainability, Global SHAP Top-15, Error Root Causes & RQ4 Regional Fairness Z-tests).
Where: Called automatically at the end of `python -m src.train --phase phase5` or standalone via
       `python -m src.model_summary`.
How: Reads verified artifacts from reports/metrics/, reports/predictions/ & models/ and exports the
     canonical 3-file registry ONLY into `reports/model_summary/model_summary.{md,csv,json}` (plus run
     snapshots under `reports/model_summary/runs/`), and optionally syncs `docs/Model_Summary.md`.
"""

from __future__ import annotations

import json
import math
import platform
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    fbeta_score,
    log_loss,
    matthews_corrcoef,
    roc_curve,
)

from src.utils import ensure_dir, get_path, load_config


def _chi2_sf(x: float, df: int) -> float:
    if x <= 0.0 or df <= 0:
        return 1.0
    try:
        from scipy.stats import chi2

        return float(chi2.sf(x, df))
    except Exception:
        z = ((x / float(df)) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(2.0 / (9.0 * df))
        return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def compute_classification_diagnostics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_groups: int = 10,
) -> Dict[str, Any]:
    """Compute binary-classification statistical diagnostics (valid Olist equivalents of Lab_TimeSeries tests).

    What: Computes Log-Loss, Brier Skill Score (BSS), Hosmer–Lemeshow Chi2/p-value, KS Statistic,
          Lift@Top-10%, and Matthews Correlation Coefficient (MCC).
    Why: Continuous time-series tests (Ljung–Box, Jarque–Bera, Durbin–Watson, H-test) are invalid for
         Bernoulli tabular classification; these tests rigorously audit probability fit & discrimination.
    Input: y_true (0/1 array), y_prob (predicted P(y=1)), threshold (float), n_groups (int=10).
    Output: Dict of rounded statistical diagnostic metrics.
    How: Clips probabilities, bins deciles for Hosmer–Lemeshow GOF, computes KS via ROC curve, and Top-10% Lift.
    """
    y_t = np.asarray(y_true, dtype=int).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    n = len(y_t)
    base_rate = float(np.mean(y_t))
    brier = float(np.mean((y_p - y_t) ** 2))
    brier_clim = base_rate * (1.0 - base_rate)
    bss = 1.0 - (brier / max(brier_clim, 1e-12))
    ll = float(log_loss(y_t, y_p, labels=[0, 1]))

    # Hosmer–Lemeshow Goodness-of-Fit test across probability deciles
    q_bins = pd.qcut(pd.Series(y_p).rank(method="first"), q=min(n_groups, max(2, n // 20)), duplicates="drop")
    hl_stat = 0.0
    g_eff = 0
    for _, grp_idx in q_bins.groupby(q_bins, observed=False).indices.items():
        if len(grp_idx) == 0:
            continue
        g_eff += 1
        n_g = float(len(grp_idx))
        o_pos = float(np.sum(y_t[grp_idx] == 1))
        e_pos = float(np.sum(y_p[grp_idx]))
        e_pos_c = min(max(e_pos, 1e-6), n_g - 1e-6)
        hl_stat += ((o_pos - e_pos) ** 2) / e_pos_c + (((n_g - o_pos) - (n_g - e_pos)) ** 2) / (n_g - e_pos_c)
    hl_df = max(1, g_eff - 2)
    hl_p = _chi2_sf(hl_stat, hl_df)

    # Kolmogorov–Smirnov (KS) discrimination statistic = max(TPR - FPR)
    fpr, tpr, _ = roc_curve(y_t, y_p)
    ks_stat = float(np.max(tpr - fpr)) if len(tpr) else 0.0

    # Lift @ Top-10% highest risk scores
    top_k = max(1, int(round(0.10 * n)))
    top_idx = np.argsort(-y_p)[:top_k]
    top10_rate = float(np.mean(y_t[top_idx]))
    lift_top10 = top10_rate / max(base_rate, 1e-12)

    y_pred = (y_p >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr_val = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    fnr_val = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
    f2_val = float(fbeta_score(y_t, y_pred, beta=2.0, zero_division=0))
    mcc = float(matthews_corrcoef(y_t, y_pred)) if len(np.unique(y_pred)) > 1 else 0.0

    return {
        "log_loss": round(ll, 6),
        "brier_score": round(brier, 6),
        "brier_skill_score": round(bss, 6),
        "hosmer_lemeshow_chi2": round(hl_stat, 3),
        "hosmer_lemeshow_df": int(hl_df),
        "hosmer_lemeshow_p": round(hl_p, 6),
        "ks_statistic": round(ks_stat, 4),
        "lift_top10_pct": round(lift_top10, 3),
        "specificity_at_threshold": round(specificity, 4),
        "fpr_at_threshold": round(fpr_val, 4),
        "fnr_at_threshold": round(fnr_val, 4),
        "f2_at_threshold": round(f2_val, 4),
        "mcc_at_threshold": round(mcc, 4),
    }


def _detect_hardware_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"cuda ({torch.cuda.get_device_name(0)})"
    except Exception:
        pass
    return f"cpu ({platform.processor() or platform.machine()})"


def _extract_pytorch_state_dict_stats(pth_path: Path) -> Dict[str, Any]:
    """Extract layer-by-layer parameter tensor anatomy from a saved PyTorch .pth state_dict."""
    if not pth_path.exists():
        return {
            "file_name": pth_path.name,
            "exists": False,
            "trainable_params": 0,
            "buffer_params": 0,
            "total_elements": 0,
            "layers": [],
        }

    tensors_dict: Dict[str, np.ndarray] = OrderedDict()
    try:
        import torch

        sd = torch.load(pth_path, map_location="cpu", weights_only=True)
        if isinstance(sd, dict):
            for k, v in sd.items():
                if hasattr(v, "detach"):
                    tensors_dict[str(k)] = v.detach().cpu().float().numpy()
                elif isinstance(v, np.ndarray):
                    tensors_dict[str(k)] = v.astype(np.float32)
    except Exception:
        return {
            "file_name": pth_path.name,
            "exists": True,
            "trainable_params": 0,
            "buffer_params": 0,
            "total_elements": 0,
            "layers": [],
        }

    layers_info: List[Dict[str, Any]] = []
    trainable_params = 0
    buffer_params = 0

    for name, arr in tensors_dict.items():
        numel = int(arr.size)
        is_buffer = ("running_" in name) or ("num_batches_tracked" in name)
        if is_buffer:
            buffer_params += numel
        else:
            trainable_params += numel

        flat = arr.astype(np.float64).ravel()
        layers_info.append({
            "layer_name": name,
            "shape": list(arr.shape),
            "numel": numel,
            "trainable": not is_buffer,
            "mean": round(float(np.mean(flat)), 6) if numel > 0 else 0.0,
            "std": round(float(np.std(flat)), 6) if numel > 1 else 0.0,
            "l2_norm": round(float(np.linalg.norm(flat)), 4) if numel > 0 else 0.0,
            "min": round(float(np.min(flat)), 6) if numel > 0 else 0.0,
            "max": round(float(np.max(flat)), 6) if numel > 0 else 0.0,
            "q025": round(float(np.percentile(flat, 2.5)), 6) if numel > 0 else 0.0,
            "q975": round(float(np.percentile(flat, 97.5)), 6) if numel > 0 else 0.0,
        })

    return {
        "file_name": pth_path.name,
        "exists": True,
        "file_size_bytes": int(pth_path.stat().st_size),
        "trainable_params": trainable_params,
        "buffer_params": buffer_params,
        "total_elements": trainable_params + buffer_params,
        "layers": layers_info,
    }


def _fmt_opt(val: Any, fmt: str = ".4f", dash: str = "—") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return dash
    return format(float(val), fmt)


def _format_rule_card(
    run_id: str,
    base_df: pd.DataFrame,
    rule_json: Dict[str, Any],
) -> str:
    if base_df.empty or "model_id" not in base_df.columns:
        return ""
    row = base_df[base_df["model_id"] == "rule_baseline"]
    if row.empty:
        return ""
    r = row.iloc[0]
    lines = [
        "Baseline 0: Rule-Based Logistics Heuristic Model Card",
        "=" * 82,
        f"Run ID: {r.get('run_id', run_id)} | Phase: Phase 4 Baseline | Strategy: default",
        f"Rule  : {rule_json.get('rule_description', r.get('rule_summary', ''))}",
        f"Thresholds (Train-only): km_per_promised_day > {rule_json.get('km_per_day_threshold', 0.0):.4f} (P90) "
        f"| promised_days < {rule_json.get('min_promised_days_threshold', 0.0):.1f} (P10)",
        "-" * 82,
        f"Train Trigger Rate : {100.0 * rule_json.get('trigger_rate_train', 0.0):5.2f}% "
        f"({rule_json.get('n_triggered_train', 0):,}/{rule_json.get('n_train', 0):,}) "
        f"| Late Rate Triggered={100.0 * rule_json.get('train_late_rate_triggered', 0.0):.2f}% vs. Non-Triggered={100.0 * rule_json.get('train_late_rate_not_triggered', 0.0):.2f}%",
        f"Val Trigger Rate   : {100.0 * rule_json.get('trigger_rate_val', 0.0):5.2f}% "
        f"({rule_json.get('n_triggered_val', 0):,}/{rule_json.get('n_val', 0):,}) "
        f"| Late Rate Triggered={100.0 * rule_json.get('val_late_rate_triggered', 0.0):.2f}% vs. Non-Triggered={100.0 * rule_json.get('val_late_rate_not_triggered', 0.0):.2f}%",
        "-" * 82,
        f"VAL METRICS (t=0.5): PR-AUC={r['pr_auc']:.4f} | ROC-AUC={r['roc_auc']:.4f} | "
        f"Precision={r['precision']:.4f} | Recall={r['recall']:.4f} | F1={r['f1']:.4f}",
        f"CONFUSION & COST   : TP={int(r['tp']):,} | FP={int(r['fp']):,} | TN={int(r['tn']):,} | FN={int(r['fn']):,} "
        f"| Total Cost (5xFN+FP)={r['total_cost']:,.0f}",
        "=" * 82,
    ]
    return "\n".join(lines)


def _format_dt_card(
    run_id: str,
    val_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    dt_stages: pd.DataFrame,
    dt_rules_text: str = "",
) -> str:
    sub = val_df[val_df["model_family"] == "decision_tree"].sort_values("val_pr_auc", ascending=False)
    lines = [
        "Decision Tree (CART) — Overfitting Control & Pruning Model Card",
        "=" * 82,
        f"Run ID: {run_id} | Family: decision_tree | Criteria Audited: Gini vs. Entropy",
        "-" * 82,
        "1. 3-STAGE PRUNING PROGRESSION (Raw CART -> Pre-Pruned -> Post-Pruned ccp_alpha):",
        f"{'Stage':<26} {'Crit':<8} {'Depth':>5} {'Leaves':>7} {'Tr_PR':>8} {'Val_PR':>8} {'Val_ROC':>8} {'ccp_alpha':>10}",
        "-" * 82,
    ]
    if not dt_stages.empty:
        for _, s in dt_stages.iterrows():
            alpha_str = f"{float(s['ccp_alpha']):.2e}" if pd.notna(s.get("ccp_alpha")) and float(s["ccp_alpha"]) > 0 else "0.0"
            lines.append(
                f"{str(s['stage']):<26} {str(s['criterion']):<8} {int(s['tree_depth']):>5d} {int(s['n_leaves']):>7d} "
                f"{float(s['train_pr_auc']):>8.4f} {float(s['val_pr_auc']):>8.4f} {float(s['val_roc_auc']):>8.4f} {alpha_str:>10}"
            )
    lines.extend([
        "-" * 82,
        "2. 5-FOLD CV & VAL PERFORMANCE ACROSS 3 IMBALANCE STRATEGIES (t=0.5):",
        f"{'Strategy':<16} {'CV PR-AUC (mean±std)':>22} {'Val PR':>8} {'Val ROC':>8} {'Val F1':>8} {'Cost@0.5':>9} {'Brier':>8}",
        "-" * 82,
    ])
    for _, r in sub.iterrows():
        cv_str = f"{r['cv_pr_auc_mean']:.4f} ± {r['cv_pr_auc_std']:.4f}"
        lines.append(
            f"{str(r['imbalance_strategy']):<16} {cv_str:>22} {r['val_pr_auc']:>8.4f} {r['val_roc_auc']:>8.4f} "
            f"{r['val_f1']:>8.4f} {r['val_total_cost']:>9,.0f} {r['val_brier_score']:>8.4f}"
        )
    cal_sub = cal_df[cal_df["model_family"] == "decision_tree"] if not cal_df.empty else pd.DataFrame()
    if not cal_sub.empty:
        lines.append("-" * 82)
        lines.append("3. OOF CALIBRATION (85/15 Train) ON TOP DT STRATEGY:")
        for _, c in cal_sub.iterrows():
            lines.append(
                f"   [{c['calibration_method']:<12}] Val Brier={c['val_brier_score']:.4f} | ECE={c['val_ece_10bins']:.4f} "
                f"| Val PR-AUC={c['val_pr_auc']:.4f} | Mean Pred={c['mean_pred_prob']:.4f}"
            )
    if dt_rules_text.strip():
        lines.append("-" * 82)
        lines.append("4. LAYER-1 EXPLAINABILITY — PRUNED CART TOP-3-LEVEL IF-THEN RULES (Train 5:1):")
        for rline in dt_rules_text.strip().splitlines():
            lines.append(f"   {rline}")
    lines.append("=" * 82)
    return "\n".join(lines)


def _format_nb_card(
    run_id: str,
    val_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    nb_ablation: Dict[str, Any],
) -> str:
    sub = val_df[val_df["model_family"] == "naive_bayes"].sort_values("val_pr_auc", ascending=False)
    lines = [
        "Gaussian Naive Bayes — Collinearity & Sample-Weight Model Card",
        "=" * 82,
        f"Run ID: {run_id} | Family: naive_bayes | Cost Mechanism: sample_weight=5.0",
        "-" * 82,
        "1. 5-FOLD CV & VAL PERFORMANCE ACROSS 3 IMBALANCE STRATEGIES (t=0.5):",
        f"{'Strategy':<16} {'CV PR-AUC (mean±std)':>22} {'Val PR':>8} {'Val ROC':>8} {'Val F1':>8} {'Cost@0.5':>9} {'Brier':>8}",
        "-" * 82,
    ]
    for _, r in sub.iterrows():
        cv_str = f"{r['cv_pr_auc_mean']:.4f} ± {r['cv_pr_auc_std']:.4f}"
        lines.append(
            f"{str(r['imbalance_strategy']):<16} {cv_str:>22} {r['val_pr_auc']:>8.4f} {r['val_roc_auc']:>8.4f} "
            f"{r['val_f1']:>8.4f} {r['val_total_cost']:>9,.0f} {r['val_brier_score']:>8.4f}"
        )
    if nb_ablation:
        lines.append("-" * 82)
        lines.append("2. CONDITIONAL INDEPENDENCE & CORRELATION ABLATION (Train Spearman):")
        for k, v in nb_ablation.get("train_spearman_correlations", {}).items():
            lines.append(f"   {k:<48}: {float(v):+.4f}")
        lines.append(
            f"   Full ({nb_ablation.get('full_n_features')} feats) Val PR-AUC={nb_ablation.get('full_val_pr_auc'):.4f} "
            f"vs. Reduced ({nb_ablation.get('reduced_n_features')} feats) Val PR-AUC={nb_ablation.get('reduced_val_pr_auc'):.4f} "
            f"(Delta={nb_ablation.get('delta_val_pr_auc'):+.4f}, var_smoothing={nb_ablation.get('var_smoothing')})"
        )
    cal_sub = cal_df[cal_df["model_family"] == "naive_bayes"] if not cal_df.empty else pd.DataFrame()
    if not cal_sub.empty:
        lines.append("-" * 82)
        lines.append("3. OOF CALIBRATION (85/15 Train) ON TOP NB STRATEGY:")
        for _, c in cal_sub.iterrows():
            lines.append(
                f"   [{c['calibration_method']:<12}] Val Brier={c['val_brier_score']:.4f} | ECE={c['val_ece_10bins']:.4f} "
                f"| Val PR-AUC={c['val_pr_auc']:.4f} | Mean Pred={c['mean_pred_prob']:.4f}"
            )
    lines.append("=" * 82)
    return "\n".join(lines)


def _format_lr_card(
    run_id: str,
    val_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    lr_coefs: pd.DataFrame,
) -> str:
    sub = val_df[val_df["model_family"] == "logistic_regression"].sort_values("val_pr_auc", ascending=False)
    n_total_f = len(lr_coefs)
    n_nonzero = int((lr_coefs["abs_coef"] > 1e-12).sum()) if not lr_coefs.empty else 0
    n_zero = n_total_f - n_nonzero
    lines = [
        "Regularized Logistic Regression (L1/L2) — Log-Odds Interpretability Model Card",
        "=" * 82,
        f"Run ID: {run_id} | Family: logistic_regression | Active Non-Zero Features: {n_nonzero}/{n_total_f} (L1 zeroed: {n_zero})",
        "-" * 82,
        "1. 5-FOLD CV & VAL PERFORMANCE ACROSS 3 IMBALANCE STRATEGIES (t=0.5):",
        f"{'Strategy':<16} {'CV PR-AUC (mean±std)':>22} {'Val PR':>8} {'Val ROC':>8} {'Val F1':>8} {'Cost@0.5':>9} {'Brier':>8}",
        "-" * 82,
    ]
    for _, r in sub.iterrows():
        cv_str = f"{r['cv_pr_auc_mean']:.4f} ± {r['cv_pr_auc_std']:.4f}"
        lines.append(
            f"{str(r['imbalance_strategy']):<16} {cv_str:>22} {r['val_pr_auc']:>8.4f} {r['val_roc_auc']:>8.4f} "
            f"{r['val_f1']:>8.4f} {r['val_total_cost']:>9,.0f} {r['val_brier_score']:>8.4f}"
        )
    if not lr_coefs.empty:
        lines.extend([
            "-" * 82,
            "2. TOP 20 LOG-ODDS COEFFICIENTS & ODDS RATIOS (Best Val LR Model):",
            f"{'Rank':>4} {'Feature':<34} {'Log-Odds':>10} {'OddsRatio':>10} {'Direction':<20}",
            "-" * 82,
        ])
        for idx, c in lr_coefs.head(20).iterrows():
            lines.append(
                f"{int(idx) + 1:>4d} {str(c['feature']):<34} {float(c['coef_log_odds']):>+10.4f} "
                f"{float(c['odds_ratio']):>10.4f} {str(c['direction']):<20}"
            )
    cal_sub = cal_df[cal_df["model_family"] == "logistic_regression"] if not cal_df.empty else pd.DataFrame()
    if not cal_sub.empty:
        lines.append("-" * 82)
        lines.append("3. OOF CALIBRATION (85/15 Train) ON TOP LR STRATEGY:")
        for _, c in cal_sub.iterrows():
            lines.append(
                f"   [{c['calibration_method']:<12}] Val Brier={c['val_brier_score']:.4f} | ECE={c['val_ece_10bins']:.4f} "
                f"| Val PR-AUC={c['val_pr_auc']:.4f} | Mean Pred={c['mean_pred_prob']:.4f}"
            )
    lines.append("=" * 82)
    return "\n".join(lines)


def _format_mlp_card(
    run_id: str,
    val_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    mlp_meta: Dict[str, Any],
    mlp_hist_df: pd.DataFrame,
    pth_stats: Dict[str, Any],
) -> str:
    sub = val_df[val_df["model_family"] == "mlp"].sort_values("val_pr_auc", ascending=False)
    hp = mlp_meta.get("hyperparams", {})
    hidden_str = " -> ".join(str(x) for x in hp.get("hidden_dims", [64, 32]))
    lines = [
        "PyTorch MLP (6-Step Pure PyTorch DNN) — Convergence & Tensor Anatomy Card",
        "=" * 82,
        f"Run ID: {run_id} | Best Strategy: {mlp_meta.get('strategy', 'N/A')} | Architecture: Input -> {hidden_str} -> 1",
        f"Hyperparams: dropout={hp.get('dropout')} | BatchNorm1d={hp.get('use_batchnorm')} | lr={hp.get('lr')} "
        f"| wd={hp.get('weight_decay')} | pos_weight={hp.get('pos_weight')}",
        f"Parameters : Trainable={pth_stats.get('trainable_params', 0):,} | Buffers={pth_stats.get('buffer_params', 0):,} "
        f"| Best Epoch={mlp_meta.get('best_epoch')} / {len(mlp_hist_df)} | Best Internal-Val Loss={mlp_meta.get('best_val_loss')}",
        "-" * 82,
        "1. 5-FOLD CV & VAL PERFORMANCE ACROSS 3 IMBALANCE STRATEGIES (t=0.5):",
        f"{'Strategy':<16} {'CV PR-AUC (mean±std)':>22} {'Val PR':>8} {'Val ROC':>8} {'Val F1':>8} {'Cost@0.5':>9} {'Brier':>8}",
        "-" * 82,
    ]
    for _, r in sub.iterrows():
        cv_str = f"{r['cv_pr_auc_mean']:.4f} ± {r['cv_pr_auc_std']:.4f}"
        lines.append(
            f"{str(r['imbalance_strategy']):<16} {cv_str:>22} {r['val_pr_auc']:>8.4f} {r['val_roc_auc']:>8.4f} "
            f"{r['val_f1']:>8.4f} {r['val_total_cost']:>9,.0f} {r['val_brier_score']:>8.4f}"
        )
    if pth_stats.get("layers"):
        lines.extend([
            "-" * 82,
            f"2. LAYER-BY-LAYER TENSOR PARAMETER ANATOMY (Extracted from {pth_stats.get('file_name')}):",
            f"{'Layer / Tensor Name':<32} {'Shape':<14} {'Params':>7} {'Mean':>9} {'Std':>9} {'L2 Norm':>9}",
            "-" * 82,
        ])
        for lay in pth_stats["layers"]:
            shape_str = str(tuple(lay["shape"]))
            lines.append(
                f"{str(lay['layer_name']):<32} {shape_str:<14} {int(lay['numel']):>7,d} "
                f"{float(lay['mean']):>+9.5f} {float(lay['std']):>9.5f} {float(lay['l2_norm']):>9.4f}"
            )
    if not mlp_hist_df.empty:
        lines.extend([
            "-" * 82,
            "3. EPOCH-BY-EPOCH TRAINING & INTERNAL-VAL CONVERGENCE HISTORY:",
            f"{'Epoch':>5} {'Train Loss':>12} {'Val Loss':>12} {'Val PR-AUC':>12} {'Val ROC-AUC':>12} {'Status':<20}",
            "-" * 82,
        ])
        for _, h in mlp_hist_df.iterrows():
            status = "<-- Best Checkpoint" if bool(h.get("is_best_epoch")) else ""
            lines.append(
                f"{int(h['epoch']):>5d} {float(h['train_loss']):>12.6f} {float(h['val_loss']):>12.6f} "
                f"{_fmt_opt(h.get('val_pr_auc'), '.4f'):>12} {_fmt_opt(h.get('val_roc_auc'), '.4f'):>12} {status:<20}"
            )
    cal_sub = cal_df[cal_df["model_family"] == "mlp"] if not cal_df.empty else pd.DataFrame()
    if not cal_sub.empty:
        lines.append("-" * 82)
        lines.append("4. OOF CALIBRATION (85/15 Train) ON TOP MLP STRATEGY:")
        for _, c in cal_sub.iterrows():
            lines.append(
                f"   [{c['calibration_method']:<12}] Val Brier={c['val_brier_score']:.4f} | ECE={c['val_ece_10bins']:.4f} "
                f"| Val PR-AUC={c['val_pr_auc']:.4f} | Mean Pred={c['mean_pred_prob']:.4f}"
            )
    lines.append("=" * 82)
    return "\n".join(lines)


def _format_rf_card(
    run_id: str,
    val_df: pd.DataFrame,
    cal_df: pd.DataFrame,
) -> str:
    sub = val_df[val_df["model_family"] == "random_forest"].sort_values("val_pr_auc", ascending=False)
    top_params = str(sub.iloc[0]["best_params"]) if not sub.empty else "{}"
    lines = [
        "Random Forest Ensemble — Bagging Variance-Reduction Model Card",
        "=" * 82,
        f"Run ID: {run_id} | Family: random_forest | Top Params: {top_params}",
        "-" * 82,
        "1. 5-FOLD CV & VAL PERFORMANCE ACROSS 3 IMBALANCE STRATEGIES (t=0.5):",
        f"{'Strategy':<16} {'CV PR-AUC (mean±std)':>22} {'Val PR':>8} {'Val ROC':>8} {'Val F1':>8} {'Cost@0.5':>9} {'Brier':>8}",
        "-" * 82,
    ]
    for _, r in sub.iterrows():
        cv_str = f"{r['cv_pr_auc_mean']:.4f} ± {r['cv_pr_auc_std']:.4f}"
        lines.append(
            f"{str(r['imbalance_strategy']):<16} {cv_str:>22} {r['val_pr_auc']:>8.4f} {r['val_roc_auc']:>8.4f} "
            f"{r['val_f1']:>8.4f} {r['val_total_cost']:>9,.0f} {r['val_brier_score']:>8.4f}"
        )
    cal_sub = cal_df[cal_df["model_family"] == "random_forest"] if not cal_df.empty else pd.DataFrame()
    if not cal_sub.empty:
        lines.append("-" * 82)
        lines.append("2. OOF CALIBRATION (85/15 Train) ON TOP RF STRATEGY:")
        for _, c in cal_sub.iterrows():
            lines.append(
                f"   [{c['calibration_method']:<12}] Val Brier={c['val_brier_score']:.4f} | ECE={c['val_ece_10bins']:.4f} "
                f"| Val PR-AUC={c['val_pr_auc']:.4f} | Mean Pred={c['mean_pred_prob']:.4f}"
            )
    lines.append("=" * 82)
    return "\n".join(lines)


def build_model_summary(
    cfg: Optional[Dict[str, Any]] = None,
    metrics_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    summary_dir: Optional[Path] = None,
    docs_dir: Optional[Path] = None,
    run_id: Optional[str] = None,
    sync_docs: bool = False,
) -> Dict[str, Any]:
    """Aggregate Phase 4–7 metrics, statistical diagnostics, and individual model cards into reports/model_summary/.

    What: Builds a Master Statistical Model Summary Registry covering all baselines, 15 tuned Phase 5 runs,
          OOF calibration comparisons, binary-classification statistical diagnostics, Phase 6 Test/Bootstrap
          results, Phase 7 SHAP/Error/Fairness RQ4 audits, multi-criteria leaders, and 6 individual model cards.
    Why: Matches Lab_TimeSeries Master Model Summary rigor (`reports/model_summary/model_summary.{md,csv,json}`
         + per-run archive) adapted for Olist imbalanced cost-sensitive classification.
    Input: cfg (optional dict), optional metrics_dir/models_dir/summary_dir/docs_dir, optional run_id, sync_docs.
    Output: Dict containing summary_df, payload, cards, and written output paths.
    How: Reads CSV/JSON/PTH/Parquet artifacts, joins Val diagnostics & Phase 6/7 tables, and writes synchronized files.
    """
    cfg = cfg or load_config()
    m_dir = ensure_dir(metrics_dir or cfg["paths"]["metrics_dir"])
    mod_dir = get_path(models_dir or cfg["paths"]["models_dir"])
    if summary_dir is not None:
        s_dir = ensure_dir(summary_dir)
    elif metrics_dir is not None:
        s_dir = ensure_dir(Path(m_dir).parent / "model_summary")
    else:
        s_dir = ensure_dir(cfg["paths"].get("model_summary_dir", "reports/model_summary"))
    runs_dir = ensure_dir(s_dir / "runs")
    d_dir = ensure_dir(docs_dir or cfg["paths"]["docs_dir"]) if sync_docs else None

    val_comp_path = m_dir / "val_model_comparison.csv"
    if not val_comp_path.exists():
        raise FileNotFoundError(
            f"Missing {val_comp_path}. Run `python -m src.train --phase phase5` before generating model summary."
        )

    val_df = pd.read_csv(val_comp_path)
    cv_df = pd.read_csv(m_dir / "cv_results_train.csv") if (m_dir / "cv_results_train.csv").exists() else pd.DataFrame()
    base_df = pd.read_csv(m_dir / "baselines_val.csv") if (m_dir / "baselines_val.csv").exists() else pd.DataFrame()
    cal_df = pd.read_csv(m_dir / "calibration_comparison.csv") if (m_dir / "calibration_comparison.csv").exists() else pd.DataFrame()
    dt_stages = pd.read_csv(m_dir / "dt_pruning_stages.csv") if (m_dir / "dt_pruning_stages.csv").exists() else pd.DataFrame()
    dt_rules_text = (
        (m_dir / "dt_top3_levels_rules.txt").read_text(encoding="utf-8")
        if (m_dir / "dt_top3_levels_rules.txt").exists()
        else ""
    )
    lr_coefs = pd.read_csv(m_dir / "lr_log_odds_coefficients.csv") if (m_dir / "lr_log_odds_coefficients.csv").exists() else pd.DataFrame()
    split_df = pd.read_csv(m_dir / "eda_split_summary.csv") if (m_dir / "eda_split_summary.csv").exists() else pd.DataFrame()

    nb_ablation: Dict[str, Any] = {}
    if (m_dir / "nb_correlation_ablation.json").exists():
        nb_ablation = json.loads((m_dir / "nb_correlation_ablation.json").read_text(encoding="utf-8"))

    rule_json: Dict[str, Any] = {}
    if (m_dir / "rule_baseline_thresholds.json").exists():
        rule_json = json.loads((m_dir / "rule_baseline_thresholds.json").read_text(encoding="utf-8"))

    mlp_meta: Dict[str, Any] = {}
    if (mod_dir / "mlp_training_history.json").exists():
        mlp_meta = json.loads((mod_dir / "mlp_training_history.json").read_text(encoding="utf-8"))
    mlp_hist_df = pd.read_csv(mod_dir / "mlp_training_history.csv") if (mod_dir / "mlp_training_history.csv").exists() else pd.DataFrame()
    pth_stats = _extract_pytorch_state_dict_stats(mod_dir / "mlp_best_weights.pth")

    # Optional Phase 6 & Phase 7 artifacts + binary-classification statistical diagnostics
    preds_dir = Path(m_dir).parent / "predictions" if metrics_dir is not None else get_path(cfg["paths"]["predictions_dir"])
    val_probs_path = preds_dir / "phase5_val_probabilities.parquet"
    diag_rows: List[Dict[str, Any]] = []
    diag_lookup: Dict[str, Dict[str, Any]] = {}
    if val_probs_path.exists():
        vp_df = pd.read_parquet(val_probs_path)
        if "y_val" in vp_df.columns:
            y_v = vp_df["y_val"].to_numpy(dtype=int)
            for col in vp_df.columns:
                if col == "y_val":
                    continue
                d_m = compute_classification_diagnostics(y_v, vp_df[col].to_numpy(dtype=float), threshold=0.5)
                diag_rows.append({"model_variant": col, **d_m})
                diag_lookup[col] = d_m
    diag_df = pd.DataFrame(diag_rows)

    p6_val_champ_df = pd.read_csv(m_dir / "val_champion_selection.csv") if (m_dir / "val_champion_selection.csv").exists() else pd.DataFrame()
    p6_test_df = pd.read_csv(m_dir / "test_final_metrics.csv") if (m_dir / "test_final_metrics.csv").exists() else pd.DataFrame()
    p6_boot_df = pd.read_csv(m_dir / "bootstrap_pvalues.csv") if (m_dir / "bootstrap_pvalues.csv").exists() else pd.DataFrame()
    p6_sens_df = pd.read_csv(m_dir / "threshold_cost_sensitivity.csv") if (m_dir / "threshold_cost_sensitivity.csv").exists() else pd.DataFrame()
    p6_lc_df = pd.read_csv(m_dir / "learning_curve.csv") if (m_dir / "learning_curve.csv").exists() else pd.DataFrame()

    p6_test_preds = preds_dir / "test_predictions_latest.csv"
    champ_test_diag: Dict[str, Any] = {}
    champ_clf_report: str = ""
    if p6_test_preds.exists():
        tp_df = pd.read_csv(p6_test_preds)
        if {"is_late", "prob_late", "threshold_used"}.issubset(tp_df.columns):
            t_used = float(tp_df["threshold_used"].iloc[0])
            y_te_arr = tp_df["is_late"].to_numpy(dtype=int)
            p_te_arr = tp_df["prob_late"].to_numpy(dtype=float)
            champ_test_diag = compute_classification_diagnostics(y_te_arr, p_te_arr, threshold=t_used)
            pred_te_arr = (p_te_arr >= t_used).astype(int)
            champ_clf_report = classification_report(
                y_te_arr,
                pred_te_arr,
                target_names=["On-time (0)", "Late (1)"],
                digits=4,
                zero_division=0,
            )

    # Optional Phase 7 artifacts (SHAP, Error Analysis, Regional Fairness RQ4)
    p7_shap_df = pd.read_csv(m_dir / "shap_global_importance.csv") if (m_dir / "shap_global_importance.csv").exists() else pd.DataFrame()
    p7_err_df = pd.read_csv(m_dir / "error_root_causes_summary.csv") if (m_dir / "error_root_causes_summary.csv").exists() else pd.DataFrame()
    p7_fair_df = pd.read_csv(m_dir / "fairness_by_region.csv") if (m_dir / "fairness_by_region.csv").exists() else pd.DataFrame()
    p7_disp: Dict[str, Any] = {}
    if (m_dir / "fairness_disparity_tests.json").exists():
        p7_disp = json.loads((m_dir / "fairness_disparity_tests.json").read_text(encoding="utf-8"))

    # Lookup optimal Val threshold/cost from Phase 6 val_champion_selection.csv
    p6_opt_lookup: Dict[tuple, Dict[str, Any]] = {}
    if not p6_val_champ_df.empty and {"model_family", "imbalance_strategy", "calibration_method"}.issubset(p6_val_champ_df.columns):
        for _, pr in p6_val_champ_df.iterrows():
            key = (str(pr["model_family"]), str(pr["imbalance_strategy"]), str(pr["calibration_method"]))
            p6_opt_lookup[key] = {
                "val_t_opt_5_1": float(pr["optimal_threshold_val"]) if pd.notna(pr.get("optimal_threshold_val")) else None,
                "val_cost_opt_5_1": float(pr["val_cost_at_t_star"]) if pd.notna(pr.get("val_cost_at_t_star")) else None,
            }

    p6_run_id = str(p6_test_df["run_id"].iloc[0]) if not p6_test_df.empty and "run_id" in p6_test_df.columns else None
    p7_run_id = str(p7_fair_df["run_id"].iloc[0]) if not p7_fair_df.empty and "run_id" in p7_fair_df.columns else None

    resolved_run_id = run_id or (
        str(val_df["run_id"].iloc[0]) if "run_id" in val_df.columns and not val_df.empty else "unknown"
    )
    device_str = _detect_hardware_device()
    generated_at = datetime.now().isoformat(timespec="seconds")

    # ------------------------------------------------------------------
    # Build unified Master Comparison Table (Phase 4 + Phase 5 + Calibrated)
    # ------------------------------------------------------------------
    rows: List[Dict[str, Any]] = []
    if not base_df.empty:
        for _, r in base_df.iterrows():
            rows.append({
                "phase": "phase4_baseline",
                "model_family": str(r["model_id"]),
                "imbalance_strategy": "default",
                "calibration_method": "none",
                "cv_pr_auc_mean": None,
                "cv_pr_auc_std": None,
                "cv_roc_auc_mean": None,
                "val_pr_auc": float(r["pr_auc"]),
                "val_roc_auc": float(r["roc_auc"]),
                "val_precision": float(r["precision"]),
                "val_recall": float(r["recall"]),
                "val_f1": float(r["f1"]),
                "val_tp": int(r["tp"]),
                "val_fp": int(r["fp"]),
                "val_tn": int(r["tn"]),
                "val_fn": int(r["fn"]),
                "val_total_cost": float(r["total_cost"]),
                "val_brier_score": None,
                "val_ece_10bins": None,
                "elapsed_sec": None,
                "best_params": str(r.get("rule_summary", "")),
                "run_id": str(r.get("run_id", resolved_run_id)),
            })

    for _, r in val_df.iterrows():
        rows.append({
            "phase": "phase5_modeling",
            "model_family": str(r["model_family"]),
            "imbalance_strategy": str(r["imbalance_strategy"]),
            "calibration_method": str(r.get("calibration_method", "uncalibrated")),
            "cv_pr_auc_mean": float(r["cv_pr_auc_mean"]) if pd.notna(r.get("cv_pr_auc_mean")) else None,
            "cv_pr_auc_std": float(r["cv_pr_auc_std"]) if pd.notna(r.get("cv_pr_auc_std")) else None,
            "cv_roc_auc_mean": float(r["cv_roc_auc_mean"]) if pd.notna(r.get("cv_roc_auc_mean")) else None,
            "val_pr_auc": float(r["val_pr_auc"]),
            "val_roc_auc": float(r["val_roc_auc"]),
            "val_precision": float(r["val_precision"]),
            "val_recall": float(r["val_recall"]),
            "val_f1": float(r["val_f1"]),
            "val_tp": int(r["val_tp"]) if pd.notna(r.get("val_tp")) else None,
            "val_fp": int(r["val_fp"]) if pd.notna(r.get("val_fp")) else None,
            "val_tn": int(r["val_tn"]) if pd.notna(r.get("val_tn")) else None,
            "val_fn": int(r["val_fn"]) if pd.notna(r.get("val_fn")) else None,
            "val_total_cost": float(r["val_total_cost"]),
            "val_brier_score": float(r["val_brier_score"]) if pd.notna(r.get("val_brier_score")) else None,
            "val_ece_10bins": float(r["val_ece_10bins"]) if pd.notna(r.get("val_ece_10bins")) else None,
            "elapsed_sec": float(r["elapsed_sec"]) if pd.notna(r.get("elapsed_sec")) else None,
            "best_params": str(r.get("best_params", "")),
            "run_id": str(r.get("run_id", resolved_run_id)),
        })

    # Also append calibrated variants from calibration_comparison.csv as distinct audited entities
    if not cal_df.empty:
        for _, c in cal_df[cal_df["calibration_method"] != "uncalibrated"].iterrows():
            rows.append({
                "phase": "phase5_calibrated",
                "model_family": str(c["model_family"]),
                "imbalance_strategy": str(c["imbalance_strategy"]),
                "calibration_method": f"oof_85_15_{c['calibration_method']}",
                "cv_pr_auc_mean": None,
                "cv_pr_auc_std": None,
                "cv_roc_auc_mean": None,
                "val_pr_auc": float(c["val_pr_auc"]),
                "val_roc_auc": float(c["val_roc_auc"]),
                "val_precision": float(c["val_precision"]),
                "val_recall": float(c["val_recall"]),
                "val_f1": float(c["val_f1"]),
                "val_tp": None,
                "val_fp": None,
                "val_tn": None,
                "val_fn": None,
                "val_total_cost": float(c["val_total_cost"]),
                "val_brier_score": float(c["val_brier_score"]),
                "val_ece_10bins": float(c["val_ece_10bins"]),
                "elapsed_sec": None,
                "best_params": f"train_fit_ratio={c.get('train_fit_ratio', 0.85)}",
                "run_id": str(c.get("run_id", resolved_run_id)),
            })

    summary_df = pd.DataFrame(rows)

    # Enrich summary_df with Val statistical diagnostics & Phase 6 optimal Val cost/threshold
    diag_cols = [
        ("val_log_loss", "log_loss"),
        ("val_brier_skill_score", "brier_skill_score"),
        ("val_hl_chi2", "hosmer_lemeshow_chi2"),
        ("val_hl_p", "hosmer_lemeshow_p"),
        ("val_ks_stat", "ks_statistic"),
        ("val_lift_top10", "lift_top10_pct"),
        ("val_mcc_t05", "mcc_at_threshold"),
    ]
    for out_col, _ in diag_cols:
        summary_df[out_col] = np.nan
    summary_df["val_t_opt_5_1"] = np.nan
    summary_df["val_cost_opt_5_1"] = np.nan

    for idx_r, row_r in summary_df.iterrows():
        fam_r = str(row_r["model_family"])
        strat_r = str(row_r["imbalance_strategy"])
        cal_r = str(row_r["calibration_method"])
        cal_short = cal_r.replace("oof_85_15_", "")
        d_key = f"{fam_r}__{strat_r}__{cal_short}"
        if d_key in diag_lookup:
            for out_col, src_k in diag_cols:
                summary_df.at[idx_r, out_col] = diag_lookup[d_key][src_k]
        opt_hit = p6_opt_lookup.get((fam_r, strat_r, cal_r)) or p6_opt_lookup.get((fam_r, strat_r, cal_short))
        if opt_hit:
            summary_df.at[idx_r, "val_t_opt_5_1"] = opt_hit["val_t_opt_5_1"]
            summary_df.at[idx_r, "val_cost_opt_5_1"] = opt_hit["val_cost_opt_5_1"]

    summary_df["rank_val_pr_auc"] = summary_df["val_pr_auc"].rank(ascending=False, method="min").astype(int)
    summary_df["rank_val_total_cost"] = summary_df["val_total_cost"].rank(ascending=True, method="min").astype(int)
    summary_df = summary_df.sort_values(["rank_val_pr_auc", "val_total_cost"], ascending=[True, True]).reset_index(drop=True)

    p5_only = summary_df[summary_df["phase"] == "phase5_modeling"]
    best_per_family = (
        p5_only.sort_values(["val_pr_auc", "val_total_cost"], ascending=[False, True])
        .groupby("model_family", as_index=False)
        .first()
        .to_dict(orient="records")
    )

    def _clean_rec(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (None if pd.isna(v) else v) for k, v in d.items()}

    top_pr_row = _clean_rec(p5_only.sort_values(["val_pr_auc", "val_total_cost"], ascending=[False, True]).iloc[0].to_dict())
    top_roc_row = _clean_rec(p5_only.sort_values(["val_roc_auc", "val_pr_auc"], ascending=[False, False]).iloc[0].to_dict())
    top_f1_row = _clean_rec(p5_only.sort_values(["val_f1", "val_pr_auc"], ascending=[False, False]).iloc[0].to_dict())
    top_cost_row = _clean_rec(p5_only.sort_values(["val_total_cost", "val_pr_auc"], ascending=[True, False]).iloc[0].to_dict())
    top_brier_row = _clean_rec(
        summary_df.dropna(subset=["val_brier_score"]).sort_values("val_brier_score", ascending=True).iloc[0].to_dict()
    )
    top_cv_row = _clean_rec(
        p5_only.dropna(subset=["cv_pr_auc_mean"]).sort_values("cv_pr_auc_mean", ascending=False).iloc[0].to_dict()
    )

    best_calibration: Dict[str, Any] = {}
    if not cal_df.empty:
        best_calibration = _clean_rec(cal_df.sort_values("val_brier_score", ascending=True).iloc[0].to_dict())

    # Build individual statistical model cards
    cards = OrderedDict([
        ("baseline0_rule", _format_rule_card(resolved_run_id, base_df, rule_json)),
        ("decision_tree", _format_dt_card(resolved_run_id, val_df, cal_df, dt_stages, dt_rules_text=dt_rules_text)),
        ("naive_bayes", _format_nb_card(resolved_run_id, val_df, cal_df, nb_ablation)),
        ("logistic_regression", _format_lr_card(resolved_run_id, val_df, cal_df, lr_coefs)),
        ("mlp", _format_mlp_card(resolved_run_id, val_df, cal_df, mlp_meta, mlp_hist_df, pth_stats)),
        ("random_forest", _format_rf_card(resolved_run_id, val_df, cal_df)),
    ])

    # Baseline uplift calculations
    raw_cart_pr = (
        float(base_df.loc[base_df["model_id"] == "decision_tree_raw", "pr_auc"].iloc[0])
        if not base_df.empty and (base_df["model_id"] == "decision_tree_raw").any()
        else None
    )
    rule_pr = (
        float(base_df.loc[base_df["model_id"] == "rule_baseline", "pr_auc"].iloc[0])
        if not base_df.empty and (base_df["model_id"] == "rule_baseline").any()
        else None
    )

    payload: Dict[str, Any] = {
        "generated_at": generated_at,
        "run_id": resolved_run_id,
        "hardware_device": device_str,
        "n_total_entities": int(len(summary_df)),
        "n_phase4_baselines": int((summary_df["phase"] == "phase4_baseline").sum()),
        "n_phase5_models": int(len(p5_only)),
        "n_phase5_calibrated": int((summary_df["phase"] == "phase5_calibrated").sum()),
        "n_cv_rows": int(len(cv_df)),
        "multi_criteria_leaders": {
            "top_val_pr_auc": top_pr_row,
            "top_val_roc_auc": top_roc_row,
            "top_val_f1_t05": top_f1_row,
            "top_val_total_cost_t05": top_cost_row,
            "top_cv_pr_auc": top_cv_row,
            "best_val_brier_overall": top_brier_row,
            "best_calibration_by_brier": best_calibration,
        },
        "uplift_vs_baselines": {
            "top_pr_vs_raw_cart_ratio": round(top_pr_row["val_pr_auc"] / raw_cart_pr, 3) if raw_cart_pr else None,
            "top_pr_vs_rule_ratio": round(top_pr_row["val_pr_auc"] / rule_pr, 3) if rule_pr else None,
        },
        "mlp_tensor_anatomy": pth_stats,
        "mlp_convergence": {
            "best_epoch": mlp_meta.get("best_epoch"),
            "best_val_loss": mlp_meta.get("best_val_loss"),
            "strategy": mlp_meta.get("strategy"),
            "total_epochs_run": int(len(mlp_hist_df)),
        },
        "nb_correlation_ablation": nb_ablation,
        "lr_sparsity": {
            "total_features": int(len(lr_coefs)),
            "nonzero_features": int((lr_coefs["abs_coef"] > 1e-12).sum()) if not lr_coefs.empty else 0,
            "top_10_features": lr_coefs.head(10).to_dict(orient="records") if not lr_coefs.empty else [],
        },
        "run_ids": {
            "phase5_modeling": resolved_run_id,
            "phase6_evaluation": p6_run_id,
            "phase7_explainability_fairness": p7_run_id,
        },
        "best_per_family": [_clean_rec(rec) for rec in best_per_family],
        "classification_diagnostics_val": diag_df.to_dict(orient="records") if not diag_df.empty else [],
        "champion_test_diagnostics": champ_test_diag,
        "champion_test_classification_report": champ_clf_report,
        "phase6_cost_sensitivity_val": p6_sens_df.to_dict(orient="records") if not p6_sens_df.empty else [],
        "phase6_learning_curve": p6_lc_df.to_dict(orient="records") if not p6_lc_df.empty else [],
        "phase6_test_metrics": p6_test_df.to_dict(orient="records") if not p6_test_df.empty else [],
        "phase6_bootstrap_pvalues": p6_boot_df.to_dict(orient="records") if not p6_boot_df.empty else [],
        "phase7_shap_global_top15": p7_shap_df.head(15).to_dict(orient="records") if not p7_shap_df.empty else [],
        "phase7_error_root_causes": p7_err_df.to_dict(orient="records") if not p7_err_df.empty else [],
        "phase7_fairness_by_region": p7_fair_df.to_dict(orient="records") if not p7_fair_df.empty else [],
        "phase7_fairness_disparity_tests": p7_disp,
        # Backward-compatible top-level keys
        "top_by_val_pr_auc": top_pr_row,
        "top_by_val_total_cost_t05": top_cost_row,
        "best_calibration_by_brier": best_calibration,
    }

    # ------------------------------------------------------------------
    # Write canonical 3 files ONLY into reports/model_summary/ (+ runs/ archive)
    # ------------------------------------------------------------------
    summary_csv_out = s_dir / "model_summary.csv"
    summary_json_out = s_dir / "model_summary.json"
    summary_md_out = s_dir / "model_summary.md"

    run_tag = p7_run_id or p6_run_id or resolved_run_id
    run_csv_out = runs_dir / f"experiment_{run_tag}_summary.csv"
    run_json_out = runs_dir / f"experiment_{run_tag}_summary.json"
    run_md_out = runs_dir / f"experiment_{run_tag}_summary.md"

    payload_json_text = json.dumps(payload, indent=2, ensure_ascii=False)
    summary_df.to_csv(summary_csv_out, index=False, encoding="utf-8")
    summary_df.to_csv(run_csv_out, index=False, encoding="utf-8")

    summary_json_out.write_text(payload_json_text, encoding="utf-8")
    run_json_out.write_text(payload_json_text, encoding="utf-8")

    # Rich Master Markdown Report (Lab_TimeSeries style)
    md_lines = [
        "# BÁO CÁO TỔNG HỢP HỒ SƠ THỐNG KÊ TOÀN BỘ MÔ HÌNH (MASTER MODEL SUMMARY)",
        "",
        f"- **Run IDs**: Phase 5 = `{resolved_run_id}`"
        + (f" | Phase 6 = `{p6_run_id}`" if p6_run_id else "")
        + (f" | Phase 7 = `{p7_run_id}`" if p7_run_id else "")
        + f" | **Thời điểm kết xuất**: `{generated_at}`",
        f"- **Thư mục chuẩn hóa**: `reports/model_summary/model_summary.{{md,csv,json}}` (kèm bản lưu trữ theo phiên tại `reports/model_summary/runs/`)",
        f"- **Thiết bị tính toán**: `{device_str}`",
        f"- **Tổng số thực thể mô hình được thống kê**: **{len(summary_df)} thực thể** "
        f"(`{payload['n_phase4_baselines']}` Phase 4 Baselines + `{payload['n_phase5_models']}` Phase 5 Models [5 họ × 3 chiến lược] + `{payload['n_phase5_calibrated']}` bản OOF Calibrated 85/15)",
        f"- **Số cấu hình đã duyệt trên 5-Fold TimeSeriesSplit CV (Train)**: `{len(cv_df)}` cấu hình",
        "",
        "---",
        "",
        "## 1. Thông tin Phiên Thực nghiệm & Bộ dữ liệu (Provenance & Dataset Info)",
    ]
    if not split_df.empty:
        test_status = (
            "Đã mở **đúng 1 lần duy nhất** ở Phase 6 (ngưỡng $t^*$ khóa từ Val) & kiểm toán Phase 7"
            if not p6_test_df.empty
            else "**Khóa kín hoàn toàn**"
        )
        md_lines.extend([
            "",
            "| Tập dữ liệu | Số đơn hợp lệ | Tỷ trọng | Số đơn trễ (`is_late=1`) | Tỷ lệ trễ | Trạng thái sử dụng |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ])
        status_map = {
            "train": "Dùng cho 5-Fold TimeSeriesSplit CV, fit mô hình & OOF Calibration",
            "val": "Dùng so sánh mô hình, chọn Champion & tối ưu ngưỡng chi phí $t^*$",
            "test": test_status,
        }
        for _, sp in split_df.iterrows():
            s_name = str(sp["split"])
            md_lines.append(
                f"| **{s_name.upper()}** | {int(sp['n_orders']):,} | {100.0 * float(sp['share']):.2f}% | "
                f"{int(sp['n_late']):,} | {100.0 * float(sp['late_rate']):.2f}% | {status_map.get(s_name, '')} |"
            )

    md_lines.extend([
        "",
        "## 2. Bảng So sánh Tổng hợp Toàn bộ Thực thể Mô hình (Master Comparison Table)",
        "",
        "> Mọi chỉ số đánh giá phân lớp ngưỡng cứng (`Precision`, `Recall`, `F1`, `Total Cost = 5 × FN + 1 × FP`) được đo đồng bộ tại ngưỡng mặc định `t = 0.5` trên tập **Val (14.405 đơn, 628 đơn trễ; mốc không can thiệp All-0 = 3.140)**.",
        "",
        "| Hạng | Giai đoạn | Họ mô hình | Chiến lược | Hiệu chỉnh | CV PR-AUC (mean±std) | Val PR-AUC | Val ROC-AUC | Val F1 | Val Cost@0.5 | Val Brier | Val ECE |",
        "| ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for _, r in summary_df.iterrows():
        cv_cell = (
            f"{float(r['cv_pr_auc_mean']):.4f} ± {float(r['cv_pr_auc_std']):.4f}"
            if pd.notna(r.get("cv_pr_auc_mean")) and pd.notna(r.get("cv_pr_auc_std"))
            else "—"
        )
        md_lines.append(
            f"| {int(r['rank_val_pr_auc'])} | `{r['phase']}` | **{r['model_family']}** | `{r['imbalance_strategy']}` | "
            f"`{r['calibration_method']}` | {cv_cell} | **{float(r['val_pr_auc']):.4f}** | {float(r['val_roc_auc']):.4f} | "
            f"{float(r['val_f1']):.4f} | {float(r['val_total_cost']):,.0f} | {_fmt_opt(r.get('val_brier_score'))} | {_fmt_opt(r.get('val_ece_10bins'))} |"
        )

    md_lines.extend([
        "",
        "## 3. Diễn giải Đa Tiêu chí Tự động (Multi-Criteria Leaders)",
        "",
        f"- **Tiêu chí 1 — Cao nhất về Val PR-AUC (Chỉ số chính):** **{top_pr_row['model_family']} (`{top_pr_row['imbalance_strategy']}`)** — `Val PR-AUC = {top_pr_row['val_pr_auc']:.4f}`, `Val ROC-AUC = {top_pr_row['val_roc_auc']:.4f}`"
        + (
            f" (gấp **{payload['uplift_vs_baselines']['top_pr_vs_raw_cart_ratio']:.2f}×** Raw CART và **{payload['uplift_vs_baselines']['top_pr_vs_rule_ratio']:.2f}×** Rule Baseline)."
            if payload["uplift_vs_baselines"]["top_pr_vs_raw_cart_ratio"]
            else "."
        ),
        f"- **Tiêu chí 2 — Cao nhất về Val ROC-AUC:** **{top_roc_row['model_family']} (`{top_roc_row['imbalance_strategy']}`)** — `ROC-AUC = {top_roc_row['val_roc_auc']:.4f}`.",
        f"- **Tiêu chí 3 — Cao nhất về Val F1 tại ngưỡng `t = 0.5`:** **{top_f1_row['model_family']} (`{top_f1_row['imbalance_strategy']}`)** — `F1 = {top_f1_row['val_f1']:.4f}` (`Precision = {top_f1_row['val_precision']:.4f}`, `Recall = {top_f1_row['val_recall']:.4f}`).",
        f"- **Tiêu chí 4 — Chi phí thấp nhất tại ngưỡng mặc định `t = 0.5`:** **{top_cost_row['model_family']} (`{top_cost_row['imbalance_strategy']}`)** — `Total Cost = {top_cost_row['val_total_cost']:,.0f}` (giảm so với mốc không can thiệp `3.140` ngay cả khi chưa tối ưu ngưỡng ở Phase 6).",
        f"- **Tiêu chí 5 — Ổn định & mạnh nhất trên 5-Fold Train CV:** **{top_cv_row['model_family']} (`{top_cv_row['imbalance_strategy']}`)** — `CV PR-AUC = {top_cv_row['cv_pr_auc_mean']:.4f} ± {top_cv_row['cv_pr_auc_std']:.4f}`.",
        f"- **Tiêu chí 6 — Xác suất hiệu chỉnh tốt nhất (Brier Score thấp nhất trên Val):** **{top_brier_row['model_family']} (`{top_brier_row['imbalance_strategy']} / {top_brier_row['calibration_method']}`)** — `Brier = {top_brier_row['val_brier_score']:.4f}`, `ECE = {_fmt_opt(top_brier_row['val_ece_10bins'])}`.",
        "- **Phát hiện quan trọng về OOF Calibration 85/15:** 15% cuối của Train rơi đúng giai đoạn khủng hoảng trễ giao **02–03/2018 (13,6%–19,2%)**, trong khi Val (`04–06/2018`) hạ nhiệt về **4,36%**. Vì vậy OOF 85/15 giúp giảm cực mạnh Brier cho các mô hình bị phồng xác suất (`Naive Bayes`, `DT SMOTENC`, `RF cost_weighted`), nhưng đẩy nhẹ xác suất trung bình lên ~13% với `LR default`/`MLP default`. Phase 6 sẽ đối chứng cả Uncalibrated, Temporal 85/15 OOF và 5-Fold OOF Calibration kết hợp quét ngưỡng $t^*$ trên Val để chọn Champion tối ưu tuyệt đối.",
        "",
        "---",
        "",
        "## 4. Hồ sơ Thống kê Chi tiết Từng Họ Mô hình (Individual Statistical Model Cards)",
        "",
    ])

    card_titles = {
        "baseline0_rule": "4.1. Baseline 0 — Rule-Based Heuristic",
        "decision_tree": "4.2. Decision Tree (CART — Raw → Pre-Pruning → Post-Pruning `ccp_alpha`)",
        "naive_bayes": "4.3. Gaussian Naive Bayes (Sample-Weight 5:1 & Collinearity Ablation)",
        "logistic_regression": "4.4. Logistic Regression (L1/L2 Regularization & Top 20 Log-Odds)",
        "mlp": "4.5. PyTorch MLP (6-Step Pure PyTorch DNN — Tensor Anatomy & Epoch History)",
        "random_forest": "4.6. Random Forest Ensemble",
    }
    for key, card_text in cards.items():
        if card_text:
            md_lines.extend([
                f"### {card_titles.get(key, key)}",
                "```text",
                card_text,
                "```",
                "",
            ])

    # Section 5: Classification Statistical Diagnostics (Olist-valid analogs of Lab_TimeSeries residual tests)
    if not diag_df.empty:
        md_lines.extend([
            "---",
            "",
            "## 5. Kiểm định Thống kê Chuyên biệt cho Phân lớp Nhị phân (Val Diagnostics)",
            "",
            "> Khác với chuỗi thời gian liên tục (`Ljung-Box`, `Jarque-Bera`, `Durbin-Watson`), bài toán phân lớp nhị phân Olist dùng các kiểm định đúng bản chất phân phối Bernoulli: **Log-Loss**, **Brier Skill Score (`BSS > 0` vượt dự báo nền)**, **Hosmer–Lemeshow Goodness-of-Fit (`Chi2`, `p-value`)**, **KS Statistic**, **Lift@Top-10%** và **MCC**.",
            "",
            "| Biến thể mô hình (Val) | Log-Loss | Brier | BSS | Hosmer–Lemeshow $\\chi^2$ | HL p-value | KS Stat | Lift@Top10% | MCC@0.5 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for _, dr in diag_df.sort_values("brier_score", ascending=True).iterrows():
            md_lines.append(
                f"| `{dr['model_variant']}` | {dr['log_loss']:.4f} | {dr['brier_score']:.4f} | {dr['brier_skill_score']:+.4f} | "
                f"{dr['hosmer_lemeshow_chi2']:.2f} | {dr['hosmer_lemeshow_p']:.4f} | {dr['ks_statistic']:.4f} | "
                f"{dr['lift_top10_pct']:.2f}× | {dr['mcc_at_threshold']:+.4f} |"
            )
        md_lines.append("")

    # Section 6: Phase 6 Cost Sensitivity, Learning Curve, Champion (Test Mở 1 Lần) & Paired Bootstrap
    if not p6_test_df.empty:
        md_lines.extend([
            "---",
            "",
            "## 6. Kết quả Phase 6 — Tối ưu Chi phí, Độ nhạy, Learning Curve, Test (Mở 1 Lần) & Paired Bootstrap",
            "",
        ])
        if champ_test_diag:
            md_lines.append(
                f"- **Kiểm định thống kê Champion trên Test (`t*`):** `Log-Loss = {champ_test_diag['log_loss']:.4f}` | "
                f"`Brier = {champ_test_diag['brier_score']:.4f}` | `BSS = {champ_test_diag['brier_skill_score']:+.4f}` | "
                f"`HL Chi2 = {champ_test_diag['hosmer_lemeshow_chi2']:.2f}` | `KS = {champ_test_diag['ks_statistic']:.4f}` | "
                f"`Lift@Top10% = {champ_test_diag['lift_top10_pct']:.2f}×` | `Specificity = {100.0 * champ_test_diag['specificity_at_threshold']:.2f}%` | "
                f"`FPR = {100.0 * champ_test_diag['fpr_at_threshold']:.2f}%` | `FNR = {100.0 * champ_test_diag['fnr_at_threshold']:.2f}%` | "
                f"`F2 = {champ_test_diag['f2_at_threshold']:.4f}` | `MCC@t* = {champ_test_diag['mcc_at_threshold']:+.4f}`."
            )
            md_lines.append("")
        if not p6_val_champ_df.empty:
            md_lines.extend([
                "### 6.0. Bảng Xếp hạng Chọn Champion trên Tập Val (Top 10 / 27 Ứng viên theo Chi phí tối ưu 5:1)",
                "",
                "| Hạng | Ứng viên (`family__strategy__calibration`) | Ngưỡng $t^*$ | Val Cost@$t^*$ | Val Cost@Bayes (1/6) | Val PR-AUC | Val Brier | Val ECE | Trạng thái |",
                "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
            ])
            for rk_c, (_, vc) in enumerate(p6_val_champ_df.head(10).iterrows(), start=1):
                badge = "**CHAMPION**" if bool(vc.get("is_champion")) else ""
                md_lines.append(
                    f"| {rk_c} | `{vc['candidate_id']}` | {float(vc['optimal_threshold_val']):.2f} | "
                    f"**{float(vc['val_cost_at_t_star']):,.0f}** | {float(vc['val_cost_at_bayes_1_6']):,.0f} | "
                    f"{float(vc['val_pr_auc']):.4f} | {float(vc['val_brier_score']):.4f} | {float(vc['val_ece_10bins']):.4f} | {badge} |"
                )
            md_lines.append("")
        if not p6_sens_df.empty:
            md_lines.extend([
                "### 6.1. Khảo sát Độ nhạy Ma trận Chi phí trên Val (`3:1` / `5:1` / `10:1` vs. Ngưỡng Bayes)",
                "",
                "| Kịch bản Chi phí | Ngưỡng Bayes $t^*_{\\text{Bayes}}$ | Ngưỡng thực nghiệm $t^*$ | Chênh lệch ($t^* - t^*_{\\text{Bayes}}$) | Val Cost@$t^*$ | Mốc không can thiệp | Tiết kiệm vs. No-Action |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for _, sr in p6_sens_df.iterrows():
                md_lines.append(
                    f"| **{sr['ratio_label']}** | {float(sr['bayes_threshold']):.4f} | **{float(sr['optimal_threshold']):.2f}** | "
                    f"{float(sr['threshold_gap_vs_bayes']):+.4f} | **{float(sr['cost_at_optimal_t']):,.0f}** | {float(sr['no_intervention_cost']):,.0f} | "
                    f"{float(sr['saving_vs_no_action_pct']):+.2f}% |"
                )
            md_lines.append("")
        if not p6_lc_df.empty:
            md_lines.extend([
                "### 6.2. Learning Curve (Kiểm tra Hội tụ Bias / Variance từ 10% → 100% tập Train)",
                "",
                "| Tỷ lệ Train | Số mẫu Train | Tỷ lệ trễ Train | Train PR-AUC | Val PR-AUC | Chênh lệch PR-AUC | Val ROC-AUC |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for _, lr_row in p6_lc_df.iterrows():
                md_lines.append(
                    f"| {100.0 * float(lr_row['fraction']):.0f}% | {int(lr_row['n_train_samples']):,} | "
                    f"{100.0 * float(lr_row['train_late_rate']):.2f}% | {float(lr_row['train_pr_auc']):.4f} | "
                    f"**{float(lr_row['val_pr_auc']):.4f}** | {float(lr_row['pr_auc_gap']):+.4f} | "
                    f"{float(lr_row['val_roc_auc']):.4f} |"
                )
            md_lines.append("")
        md_lines.extend([
            "### 6.3. Đánh giá Khóa trên Tập Test (14.563 đơn, 620 đơn trễ = 4.26%) & Paired Bootstrap ($b=10.000, \\alpha=0,01$)",
            "",
            "| Mô hình (Test) | Ngưỡng | Test PR-AUC | Test ROC-AUC | TP | FP | FN | F1 | Test Cost (5:1) | Test Brier |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for _, tr in p6_test_df.iterrows():
            md_lines.append(
                f"| **{tr['model_label']}** | {float(tr['threshold_used']):.2f} | **{float(tr['test_pr_auc']):.4f}** | "
                f"{float(tr['test_roc_auc']):.4f} | {int(tr['test_tp']):,} | {int(tr['test_fp']):,} | {int(tr['test_fn']):,} | "
                f"{float(tr['test_f1']):.4f} | **{float(tr['test_total_cost']):,.0f}** | {float(tr['test_brier_score']):.4f} |"
            )
        if champ_clf_report:
            md_lines.extend([
                "",
                "**Classification Report đầy đủ (Champion trên Test tại $t^*$, kèm Support 2 lớp):**",
                "```text",
                champ_clf_report.strip(),
                "```",
            ])
        if not p6_boot_df.empty:
            md_lines.extend([
                "",
                "| Đối chứng Paired Bootstrap ($b=10.000, \\alpha=0,01$, Holm–Bonferroni) | $\\Delta$ PR-AUC (99% CI) | $p_{\\text{Holm}}$ (PR) | $\\Delta$ Cost (99% CI) | Giảm Cost (%) | $p_{\\text{Holm}}$ (Cost) |",
                "| :--- | :--- | ---: | :--- | ---: | ---: |",
            ])
            for _, br in p6_boot_df.iterrows():
                pr_ci = f"{float(br['obs_delta_pr_auc']):+.4f} `[{float(br['ci_pr_auc_low']):+.4f}, {float(br['ci_pr_auc_high']):+.4f}]`"
                c_ci = f"{float(br['obs_delta_cost']):+,.0f} `[{float(br['ci_cost_low']):+,.0f}, {float(br['ci_cost_high']):+,.0f}]`"
                md_lines.append(
                    f"| Champion vs. `{br['comparator_key']}` | {pr_ci} | {float(br['p_value_pr_auc_holm']):.4f} | "
                    f"{c_ci} | {float(br['cost_reduction_pct']):+.2f}% | {float(br['p_value_cost_holm']):.4f} |"
                )
        md_lines.append("")

    # Section 7: Phase 7 Explainability (Global SHAP Top-15), Error Root Causes & Regional Fairness RQ4
    if not p7_shap_df.empty or not p7_fair_df.empty:
        md_lines.extend([
            "---",
            "",
            "## 7. Kết quả Phase 7 — Diễn giải SHAP, Phân tích Lỗi FN/FP & Kiểm toán Công bằng Vùng miền (RQ4)",
            "",
        ])
        if not p7_shap_df.empty:
            md_lines.extend([
                "### 7.1. Top 15 Đặc trưng Ảnh hưởng Mạnh nhất (Champion Global SHAP — `PermutationExplainer`)",
                "",
                "| Hạng | Đặc trưng | Mean \\|SHAP\\| | Mean Signed SHAP | Chiều tác động trung bình |",
                "| ---: | :--- | ---: | ---: | :--- |",
            ])
            for rank_i, (_, sr) in enumerate(p7_shap_df.head(15).iterrows(), start=1):
                md_lines.append(
                    f"| {rank_i} | `{sr['feature']}` | **{float(sr['mean_abs_shap']):.6f}** | "
                    f"{float(sr['mean_shap']):+.6f} | `{sr['direction']}` |"
                )
            md_lines.append("")
        if not p7_err_df.empty:
            md_lines.extend([
                "### 7.2. Phân nhóm Nguyên nhân Lỗi Định tính trên Tập Test (504 FN & 1.163 FP)",
                "",
                "| Loại lỗi | Nhóm nguyên nhân | Số đơn | Tỷ trọng trong nhóm lỗi | P(late) TB | Khoảng cách TB (km) | SLA TB (ngày) | Tổng Cost (5:1) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for _, er in p7_err_df.iterrows():
                md_lines.append(
                    f"| **{er['error_type']}** | `{er['root_cause_group']}` | {int(er['n_cases']):,} | "
                    f"{float(er['share_within_error_type_pct']):.2f}% | {float(er['mean_prob_late']):.4f} | "
                    f"{float(er['mean_distance_km']):,.1f} | {float(er['mean_promised_days']):.1f} | {float(er['total_cost_5_1']):,.0f} |"
                )
            md_lines.append("")
        if not p7_fair_df.empty:
            md_lines.extend([
                "### 7.3. Kiểm toán Công bằng Vùng miền — RQ4 (Core `SP, RJ` vs. Remote `North/Northeast` & 5 Đại vùng)",
                "",
            ])
            if p7_disp:
                md_lines.append(
                    f"- **Kiểm định Two-Proportion Z-test (Remote vs. Core):** "
                    f"$\\Delta\\text{{FNR}} = {100.0 * float(p7_disp['delta_fnr_remote_minus_core']):+.2f}\\text{{pp}}$ "
                    f"($z = {float(p7_disp['fnr_z_stat']):.2f}, p = {float(p7_disp['fnr_p_value']):.4f}$) | "
                    f"$\\Delta\\text{{FPR}} = {100.0 * float(p7_disp['delta_fpr_remote_minus_core']):+.2f}\\text{{pp}}$ "
                    f"($z = {float(p7_disp['fpr_z_stat']):.2f}, p = {float(p7_disp['fpr_p_value']):.4f}$). "
                    "Chênh lệch có ý nghĩa thống kê rất cao do dùng 1 ngưỡng toàn cục $t^*=0{,}21$ kết hợp trọng số địa lý từ Train → **khuyến nghị áp dụng hiệu chỉnh ngưỡng theo vùng (`group-specific thresholds`)** khi vận hành."
                )
                md_lines.append("")
            md_lines.extend([
                "| Phân nhóm | Vùng / Nhóm bang | Số đơn | Tỷ lệ trễ | Tỷ lệ cảnh báo | Recall | FNR (Bỏ sót) | FPR (Báo giả) | PR-AUC | Cost (5:1) | Cost/Đơn |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for _, fr in p7_fair_df.iterrows():
                md_lines.append(
                    f"| `{fr['group_scheme']}` | **{fr['region_group']}** | {int(fr['n_orders']):,} | "
                    f"{100.0 * float(fr['late_rate']):.2f}% | {100.0 * float(fr['pred_positive_rate']):.2f}% | "
                    f"{100.0 * float(fr['recall']):.2f}% | **{100.0 * float(fr['fnr']):.2f}%** | "
                    f"**{100.0 * float(fr['fpr']):.2f}%** | {float(fr['pr_auc']):.4f} | "
                    f"{float(fr['total_cost_5_1']):,.0f} | {float(fr['avg_cost_per_order']):.4f} |"
                )
            md_lines.append("")

    md_content = "\n".join(md_lines)
    summary_md_out.write_text(md_content, encoding="utf-8")
    run_md_out.write_text(md_content, encoding="utf-8")

    docs_md_path: Optional[Path] = None
    if sync_docs and d_dir is not None:
        docs_md_path = d_dir / "Model_Summary.md"
        docs_md_path.write_text(md_content, encoding="utf-8")

    return {
        "summary_df": summary_df,
        "payload": payload,
        "cards": dict(cards),
        "paths": {
            "csv": str(summary_csv_out),
            "json": str(summary_json_out),
            "md": str(summary_md_out),
            "run_csv": str(run_csv_out),
            "run_json": str(run_json_out),
            "run_md": str(run_md_out),
            **({"docs_md": str(docs_md_path)} if docs_md_path else {}),
        },
    }


def main() -> None:
    """CLI entrypoint to rebuild reports/model_summary/model_summary.{md,csv,json} and docs/Model_Summary.md."""
    res = build_model_summary(sync_docs=True)
    print(f"Generated Model Summary Registry ({res['payload']['n_total_entities']} entities) -> {res['paths']}")


if __name__ == "__main__":
    main()
