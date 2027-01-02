"""Phase 7: 3-Layer Explainability (DT Top-3 Rules, LR Top-15 Log-Odds, SHAP), Error Analysis & Regional Fairness (RQ4).

What: Executes all quantitative Phase 7 explainability, qualitative FN/FP error extraction, and regional fairness audits:
      (1) Top-3-level pruned Decision Tree IF-THEN rules,
      (2) Top-15 Logistic Regression log-odds coefficients,
      (3) Global SHAP Summary & Local SHAP Waterfall (TP, FN, FP) on the locked Champion pipeline,
      (4) 20 representative FN/FP error cases (reports/predictions/error_cases_fn_fp.csv) with root-cause tags,
      (5) Regional Fairness Audit (SP/RJ Core vs. North/Northeast Remote + 5 macro-regions, Two-Proportion Z-tests).
Where: Run via `python -m src.explain_fairness` (or `--smoke` for fast isolated testing).
How: Loads models/champion_calibrated_pipeline.joblib and reports/predictions/test_predictions_latest.csv,
     logs via RunTracker with tqdm progress bars, and writes DoD CSVs and 5 figures (>=300 DPI).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.tree import export_text

from src.features import FEATURES
from src.model import build_model
from src.model.logistic_regression import extract_log_odds_coefficients
from src.preprocess import get_make_pipeline_feature_names, make_pipeline
from src.tracking import RunTracker
from src.utils import ensure_dir, get_path, load_config, make_progress, set_global_seeds


def _unwrap_champion_components(
    champion_pkg: Any,
) -> Tuple[Any, Callable[[np.ndarray], np.ndarray], List[str]]:
    """Unwrap ChampionPipeline into (fitted_preprocessor, calibrated_prob_fn(X_transformed), feature_names)."""
    est = champion_pkg.estimator if hasattr(champion_pkg, "estimator") else champion_pkg
    calibrator_wrapper = None
    base_pipe = est

    if hasattr(est, "estimator_") and hasattr(est, "_calibrate_raw_probs"):
        calibrator_wrapper = est
        base_pipe = est.estimator_

    if not hasattr(base_pipe, "named_steps"):
        raise ValueError("Champion estimator must wrap a scikit-learn/imblearn Pipeline.")

    pre_pipe = base_pipe[:-1]
    model_step = base_pipe.named_steps["model"]
    feature_names = get_make_pipeline_feature_names(base_pipe)

    def _predict_pos_prob(X_mat: np.ndarray) -> np.ndarray:
        arr = np.asarray(X_mat, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        df_in = pd.DataFrame(arr, columns=feature_names)
        raw_p = model_step.predict_proba(df_in)[:, 1]
        if calibrator_wrapper is not None:
            return np.asarray(calibrator_wrapper._calibrate_raw_probs(raw_p), dtype=np.float64)
        return np.asarray(raw_p, dtype=np.float64)

    return pre_pipe, _predict_pos_prob, feature_names


def extract_dt_top3_rules(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cfg: Dict[str, Any],
    max_depth: int = 3,
    min_samples_leaf: int = 50,
) -> Tuple[Any, List[str], str]:
    """Fit a shallow interpretable CART (top 3 levels) strictly on Train and export IF-THEN text rules.

    What: Builds a depth-3 pruned CART via make_pipeline() and formats readable decision rules.
    Why: Supplies Layer-1 global rule-based interpretability (Phase 7 DoD item 1).
    Input: X_train, y_train, cfg, max_depth=3, min_samples_leaf=50.
    Output: Tuple (fitted_tree_estimator, feature_names, rules_text).
    How: Fits DecisionTreeClassifier(max_depth=3, min_samples_leaf=50) inside make_pipeline() and calls export_text().
    """
    dt = build_model(
        "decision_tree",
        cfg,
        criterion="gini",
        max_depth=int(max_depth),
        min_samples_leaf=int(min_samples_leaf),
        ccp_alpha=0.0,
        class_weight={0: 1.0, 1: float(cfg["imbalance"]["pos_weight"])},
    )
    pipe = make_pipeline(model=dt, use_smote=False, cfg=cfg)
    pipe.fit(X_train, y_train)
    feat_names = get_make_pipeline_feature_names(pipe)
    fitted_tree = pipe.named_steps["model"]
    rules_text = export_text(fitted_tree, feature_names=feat_names, max_depth=int(max_depth), decimals=3)
    return fitted_tree, feat_names, rules_text


def extract_lr_top15_log_odds(
    metrics_dir: Path,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Load Phase 5 LR log-odds coefficients (or refit on Train if absent) and return Top 15 by |coef|."""
    p5_lr_csv = metrics_dir / "lr_log_odds_coefficients.csv"
    if p5_lr_csv.exists():
        df = pd.read_csv(p5_lr_csv)
    else:
        lr = build_model("logistic_regression", cfg, penalty="l1", C=0.1)
        pipe = make_pipeline(model=lr, use_smote=False, cfg=cfg)
        pipe.fit(X_train, y_train)
        df = extract_log_odds_coefficients(pipe)
    return df.sort_values("abs_coef", ascending=False).head(15).reset_index(drop=True)


def compute_champion_shap(
    champion_pkg: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    test_preds_df: pd.DataFrame,
    n_background: int = 50,
    n_explain: int = 180,
    nsamples: int = 128,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute Global SHAP values and Local SHAP Waterfall explanations (1 TP, 1 FN, 1 FP) on the Champion.

    What: Runs model-agnostic PermutationExplainer over calibrated Champion probabilities in transformed feature space.
    Why: Explains non-linear Champion (PyTorch MLP + 5-fold OOF Sigmoid) globally and locally with exact Shapley additivity.
    Input: champion_pkg, X_train, X_test, test_preds_df, n_background, n_explain, nsamples, seed.
    Output: Dict with feature_names, shap_values_global, X_explain_df, global_importance_df, expected_value, local_cases.
    How: Uses Independent Train background masker, explains stratified Test sample + 3 selected TP/FN/FP cases.
    """
    import shap

    rng = np.random.default_rng(int(seed))
    pre_pipe, prob_fn, feat_names = _unwrap_champion_components(champion_pkg)

    # Sample Train background for fast representative masker (Independent tabular masker)
    bg_raw = X_train.sample(min(2000, len(X_train)), random_state=int(seed))
    X_bg_t = np.asarray(pre_pipe.transform(bg_raw), dtype=np.float64)
    k_bg = min(int(n_background), len(X_bg_t))
    masker = shap.maskers.Independent(X_bg_t, max_samples=k_bg)

    # Pick stratified sample from Test for global SHAP summary (ensures both late & on-time representation)
    y_te = test_preds_df["is_late"].to_numpy(dtype=int)
    pos_idx = np.where(y_te == 1)[0]
    neg_idx = np.where(y_te == 0)[0]
    n_pos_pick = min(len(pos_idx), max(10, int(n_explain // 3)))
    n_neg_pick = min(len(neg_idx), max(10, int(n_explain) - n_pos_pick))
    chosen_idx = np.concatenate([
        rng.choice(pos_idx, size=n_pos_pick, replace=False),
        rng.choice(neg_idx, size=n_neg_pick, replace=False),
    ])
    rng.shuffle(chosen_idx)

    X_exp_t = np.asarray(pre_pipe.transform(X_test.iloc[chosen_idx]), dtype=np.float64)
    min_evals = 2 * X_exp_t.shape[1] + 1
    max_evals_global = max(min_evals, int(nsamples) * 2)
    explainer = shap.PermutationExplainer(prob_fn, masker, seed=int(seed))
    exp_global = explainer(X_exp_t, max_evals=max_evals_global, silent=True)
    shap_vals_global = np.asarray(exp_global.values, dtype=np.float64)
    if shap_vals_global.ndim == 3:
        shap_vals_global = shap_vals_global[:, :, 0]

    expected_val = float(np.mean(np.ravel(exp_global.base_values)))
    mean_abs = np.mean(np.abs(shap_vals_global), axis=0)
    mean_signed = np.mean(shap_vals_global, axis=0)
    global_df = (
        pd.DataFrame({
            "feature": feat_names,
            "mean_abs_shap": np.round(mean_abs, 6),
            "mean_shap": np.round(mean_signed, 6),
            "direction": np.where(mean_signed >= 0, "increases_late_prob", "decreases_late_prob"),
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # Select 3 representative local orders: 1 TP (highest prob), 1 FN (lowest prob among missed), 1 FP (highest prob)
    local_specs = []
    tp_df = test_preds_df[test_preds_df["error_type"] == "TP"].sort_values("prob_late", ascending=False)
    fn_df = test_preds_df[test_preds_df["error_type"] == "FN"].sort_values("prob_late", ascending=True)
    fp_df = test_preds_df[test_preds_df["error_type"] == "FP"].sort_values("prob_late", ascending=False)
    for tag, sub in (("TP", tp_df), ("FN", fn_df), ("FP", fp_df)):
        if not sub.empty:
            idx_pos = int(sub.index[0])
            local_specs.append((tag, idx_pos, sub.iloc[0].to_dict()))

    local_cases: List[Dict[str, Any]] = []
    for tag, idx_pos, meta_row in local_specs:
        x_row_t = np.asarray(pre_pipe.transform(X_test.iloc[[idx_pos]]), dtype=np.float64)
        exp_loc = explainer(x_row_t, max_evals=max(min_evals, int(nsamples) * 3), silent=True)
        sv = np.asarray(exp_loc.values, dtype=np.float64).ravel()
        loc_base = float(np.ravel(exp_loc.base_values)[0])
        pred_p = float(prob_fn(x_row_t)[0])
        top_idx = np.argsort(-np.abs(sv))[:8]
        local_cases.append({
            "case_type": tag,
            "order_id": str(meta_row["order_id"]),
            "customer_state": str(meta_row.get("customer_state", "")),
            "seller_state": str(meta_row.get("seller_state", "")),
            "is_late": int(meta_row["is_late"]),
            "prob_late": round(pred_p, 6),
            "threshold_used": float(meta_row["threshold_used"]),
            "expected_value": round(loc_base, 6),
            "shap_values": sv,
            "feature_values": x_row_t.ravel(),
            "top_contributors": [
                {"feature": feat_names[i], "shap_value": round(float(sv[i]), 6), "scaled_value": round(float(x_row_t.ravel()[i]), 4)}
                for i in top_idx
            ],
        })

    return {
        "feature_names": feat_names,
        "expected_value": expected_val,
        "shap_values_global": shap_vals_global,
        "X_explain_df": pd.DataFrame(X_exp_t, columns=feat_names),
        "global_importance_df": global_df,
        "local_cases": local_cases,
    }


def _assign_error_root_cause(row: pd.Series) -> str:
    """Assign transparent domain root-cause category to an FN or FP error case."""
    err = str(row["error_type"])
    seller_orders = float(row.get("seller_past_orders", 0) or 0)
    seller_rate = float(row.get("seller_past_late_rate", 0.0) or 0.0)
    promised = float(row.get("promised_days", 20.0) or 20.0)
    dist = float(row.get("distance_km", 0.0) if pd.notna(row.get("distance_km")) else 0.0)
    km_day = float(row.get("km_per_promised_day", 0.0) if pd.notna(row.get("km_per_promised_day")) else 0.0)
    same_state = int(row.get("is_same_state", 0) or 0)
    weight = float(row.get("total_weight_g", 0.0) if pd.notna(row.get("total_weight_g")) else 0.0)

    if seller_orders < 5:
        return "cold_start_seller"
    if promised < 15.0:
        return "tight_sla_regime_shift"
    if same_state == 0 and (km_day > 49.02 or dist > 1000.0):
        return "long_interstate_corridor"
    if weight >= 5000.0:
        return "heavy_or_bulky_parcel"
    if err == "FP" and seller_rate >= 0.10:
        return "high_risk_seller_delivered_ontime"
    return "unobserved_post_approval_disruption"


def extract_error_cases_fn_fp(
    test_df: pd.DataFrame,
    test_preds_df: pd.DataFrame,
    n_fn: int = 10,
    n_fp: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract 15–20 representative FN & FP error cases with domain root-cause tags (Phase 7 DoD).

    What: Joins test predictions with raw domain features, picks top-severity FN and FP orders, and tags causes.
    Why: Enables qualitative error analysis (cold-start sellers, SLA shift, interstate corridors, carrier shocks).
    Input: test_df (DataFrame), test_preds_df (DataFrame), n_fn=10, n_fp=10.
    Output: Tuple (error_cases_df [<=20 rows], root_cause_summary_df [all Test errors grouped by error_type & cause]).
    How: Ranks FN by lowest predicted probability (most confident misses) and FP by highest probability (strongest false alarms).
    """
    keep_feat_cols = [
        "order_id",
        "distance_km",
        "promised_days",
        "km_per_promised_day",
        "total_price",
        "total_freight",
        "total_weight_g",
        "seller_past_orders",
        "seller_past_late_rate",
        "is_same_state",
        "product_category",
        "payment_type",
    ]
    avail_cols = [c for c in keep_feat_cols if c in test_df.columns]
    merged = test_preds_df.merge(test_df[avail_cols], on="order_id", how="left", validate="1:1")
    errors_all = merged[merged["error_type"].isin(["FN", "FP"])].copy()
    errors_all["root_cause_group"] = errors_all.apply(_assign_error_root_cause, axis=1)

    fn_cases = errors_all[errors_all["error_type"] == "FN"].sort_values("prob_late", ascending=True).head(int(n_fn))
    fp_cases = errors_all[errors_all["error_type"] == "FP"].sort_values("prob_late", ascending=False).head(int(n_fp))
    selected = pd.concat([fn_cases, fp_cases], ignore_index=True)

    summary = (
        errors_all.groupby(["error_type", "root_cause_group"], as_index=False)
        .agg(
            n_cases=("order_id", "size"),
            mean_prob_late=("prob_late", "mean"),
            mean_distance_km=("distance_km", "mean"),
            mean_promised_days=("promised_days", "mean"),
            total_cost_5_1=("unit_cost_5_1", "sum"),
        )
        .sort_values(["error_type", "n_cases"], ascending=[True, False])
        .reset_index(drop=True)
    )
    summary["share_within_error_type_pct"] = (
        100.0 * summary["n_cases"] / summary.groupby("error_type")["n_cases"].transform("sum")
    ).round(2)
    return selected, summary


def _two_proportion_z_test(k1: int, n1: int, k2: int, n2: int) -> Tuple[float, float]:
    """Two-sided two-proportion z-test returning (z_stat, p_value)."""
    if n1 <= 0 or n2 <= 0:
        return 0.0, 1.0
    p1 = k1 / float(n1)
    p2 = k2 / float(n2)
    p_pool = (k1 + k2) / float(n1 + n2)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2), 1e-12))
    z = (p1 - p2) / se
    p_val = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return round(z, 4), round(p_val, 6)


def compute_regional_fairness(
    test_preds_df: pd.DataFrame,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Audit Regional Fairness (Recall, FNR, FPR, Cost) across Core (SP/RJ) vs. Remote (N/NE) & 5 Macro-Regions (RQ4).

    What: Computes disaggregated error rates (FNR, FPR, Recall, Precision, PR-AUC, Cost) by geographic subgroup.
    Why: Directly answers RQ4 — tests whether remote North/Northeast customers suffer unequal FNR/FPR vs. SP/RJ hubs.
    Input: test_preds_df (DataFrame with customer_state, customer_region, is_late, prob_late, pred_late), fn_cost, fp_cost.
    Output: Tuple (fairness_df -> fairness_by_region.csv, disparity_tests_dict).
    How: Evaluates subgroup confusion matrices and runs two-proportion z-tests on FNR and FPR gaps.
    """
    df = test_preds_df.copy()
    df["rq4_group"] = np.where(
        df["customer_state"].isin(["SP", "RJ"]),
        "Core_Hubs (SP, RJ)",
        np.where(
            df["customer_region"].isin(["north", "northeast"]),
            "Remote (North & Northeast)",
            "Other_States (South/CW/MG/ES)",
        ),
    )

    rows: List[Dict[str, Any]] = []
    for scheme, col in (("rq4_core_vs_remote", "rq4_group"), ("macro_region_5", "customer_region")):
        for grp_name, sub in df.groupby(col, sort=True):
            y_t = sub["is_late"].to_numpy(dtype=int)
            y_p = sub["prob_late"].to_numpy(dtype=float)
            y_hat = sub["pred_late"].to_numpy(dtype=int)
            tn, fp, fn, tp = confusion_matrix(y_t, y_hat, labels=[0, 1]).ravel()
            n_orders = int(len(y_t))
            n_late = int(tp + fn)
            n_ontime = int(tn + fp)
            recall = float(tp / n_late) if n_late > 0 else 0.0
            fnr = float(fn / n_late) if n_late > 0 else 0.0
            fpr = float(fp / n_ontime) if n_ontime > 0 else 0.0
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            f1 = float(2.0 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0
            has_two = len(np.unique(y_t)) == 2
            pr_auc = float(average_precision_score(y_t, y_p)) if has_two else float("nan")
            roc_auc = float(roc_auc_score(y_t, y_p)) if has_two else float("nan")
            tot_cost = float(fn_cost * fn + fp_cost * fp)

            rows.append({
                "group_scheme": scheme,
                "region_group": str(grp_name),
                "n_orders": n_orders,
                "n_late": n_late,
                "late_rate": round(float(n_late / max(1, n_orders)), 6),
                "pred_positive_rate": round(float(np.mean(y_hat == 1)), 6),
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "recall": round(recall, 6),
                "fnr": round(fnr, 6),
                "fpr": round(fpr, 6),
                "precision": round(prec, 6),
                "f1": round(f1, 6),
                "pr_auc": round(pr_auc, 6) if not np.isnan(pr_auc) else None,
                "roc_auc": round(roc_auc, 6) if not np.isnan(roc_auc) else None,
                "total_cost_5_1": round(tot_cost, 2),
                "avg_cost_per_order": round(tot_cost / max(1, n_orders), 6),
            })

    fairness_df = pd.DataFrame(rows)

    # Statistical disparity test: Remote (North & Northeast) vs. Core_Hubs (SP, RJ)
    rq4 = fairness_df[fairness_df["group_scheme"] == "rq4_core_vs_remote"].set_index("region_group")
    disparity: Dict[str, Any] = {}
    if "Remote (North & Northeast)" in rq4.index and "Core_Hubs (SP, RJ)" in rq4.index:
        rem = rq4.loc["Remote (North & Northeast)"]
        cor = rq4.loc["Core_Hubs (SP, RJ)"]
        z_fnr, p_fnr = _two_proportion_z_test(int(rem["fn"]), int(rem["n_late"]), int(cor["fn"]), int(cor["n_late"]))
        z_fpr, p_fpr = _two_proportion_z_test(
            int(rem["fp"]), int(rem["tn"] + rem["fp"]), int(cor["fp"]), int(cor["tn"] + cor["fp"])
        )
        disparity = {
            "remote_group": "Remote (North & Northeast)",
            "core_group": "Core_Hubs (SP, RJ)",
            "remote_fnr": float(rem["fnr"]),
            "core_fnr": float(cor["fnr"]),
            "delta_fnr_remote_minus_core": round(float(rem["fnr"]) - float(cor["fnr"]), 6),
            "fnr_z_stat": z_fnr,
            "fnr_p_value": p_fnr,
            "remote_fpr": float(rem["fpr"]),
            "core_fpr": float(cor["fpr"]),
            "delta_fpr_remote_minus_core": round(float(rem["fpr"]) - float(cor["fpr"]), 6),
            "fpr_z_stat": z_fpr,
            "fpr_p_value": p_fpr,
            "remote_recall": float(rem["recall"]),
            "core_recall": float(cor["recall"]),
            "delta_recall_remote_minus_core": round(float(rem["recall"]) - float(cor["recall"]), 6),
        }
    return fairness_df, disparity


def run_phase7_explain_fairness(
    cfg: Optional[Dict[str, Any]] = None,
    save_artifacts: bool = True,
    smoke: bool = False,
    output_dirs: Optional[Dict[str, Path]] = None,
    champion_path: Optional[Path] = None,
    test_preds_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run complete Phase 7 Explainability, Error Analysis & Regional Fairness pipeline.

    What: Extracts DT top-3 rules, LR top-15 log-odds, Champion global/local SHAP, 20 FN/FP error cases,
          and regional fairness metrics (Core SP/RJ vs. Remote N/NE), saving all CSV/JSON/PNG DoD outputs.
    Why: Answers RQ4 and provides 3-layer transparency + error diagnosis before Phase 8 Demo & Final Report.
    Input: cfg, save_artifacts, smoke, optional output_dirs/champion_path/test_preds_path (for isolated tests).
    Output: Dict with dt_rules, lr_top15_df, shap_res, error_cases_df, fairness_df, disparity, and artifact paths.
    How: Loads locked Champion & Test predictions from Phase 6, runs 5 progress-tracked steps, writes artifacts.
    """
    from src import visualize

    cfg = cfg or load_config()
    seed = int(cfg["project"]["random_state"])
    set_global_seeds(seed)

    target_col = cfg["data"]["target_column"]
    fn_cost = float(cfg["cost_matrix"]["primary_fn_cost"])
    fp_cost = float(cfg["cost_matrix"]["primary_fp_cost"])

    tracker = RunTracker(cfg)
    t_start = time.perf_counter()
    tracker.log_stage("phase7_explainability_fairness", "STARTED", {"smoke": smoke})

    try:
        processed_dir = get_path(cfg["paths"]["processed_dir"])
        train_df = pd.read_parquet(processed_dir / "train.parquet")
        test_df = pd.read_parquet(processed_dir / "test.parquet")

        champ_file = Path(champion_path) if champion_path else (get_path(cfg["paths"]["models_dir"]) / "champion_calibrated_pipeline.joblib")
        preds_file = Path(test_preds_path) if test_preds_path else (get_path(cfg["paths"]["predictions_dir"]) / "test_predictions_latest.csv")
        if not champ_file.exists():
            raise FileNotFoundError(f"Missing Champion bundle {champ_file}. Run Phase 6 first.")
        if not preds_file.exists():
            raise FileNotFoundError(f"Missing Test predictions {preds_file}. Run Phase 6 first.")

        champion_pkg = joblib.load(champ_file)
        test_preds_df = pd.read_csv(preds_file)

        if smoke:
            train_df = train_df.tail(2000).reset_index(drop=True)
            test_df = test_df.head(len(test_preds_df)).reset_index(drop=True)

        # Ensure test_df and test_preds_df align identically on order_id
        test_df = test_preds_df[["order_id"]].merge(test_df, on="order_id", how="left", validate="1:1")
        X_train, y_train = train_df[FEATURES], train_df[target_col].to_numpy(dtype=int)
        X_test = test_df[FEATURES]

        with make_progress(total=5, desc="[Phase 7] Explainability & Fairness", unit="step") as bar:
            # 1. Layer 1: Top-3-level Decision Tree IF-THEN rules
            bar.set_postfix_str("1/5 DT top-3 rules")
            dt_tree, dt_feats, dt_rules_txt = extract_dt_top3_rules(X_train, y_train, cfg=cfg, max_depth=3, min_samples_leaf=50)
            bar.update(1)

            # 2. Layer 2: Top-15 Logistic Regression Log-Odds
            bar.set_postfix_str("2/5 LR top-15 log-odds")
            lr_top15_df = extract_lr_top15_log_odds(get_path(cfg["paths"]["metrics_dir"]), X_train, y_train, cfg)
            bar.update(1)

            # 3. Layer 3: Global & Local SHAP on Champion
            bar.set_postfix_str("3/5 Champion SHAP (global + 3 waterfall)")
            shap_res = compute_champion_shap(
                champion_pkg=champion_pkg,
                X_train=X_train,
                X_test=X_test,
                test_preds_df=test_preds_df,
                n_background=15 if smoke else 50,
                n_explain=24 if smoke else 180,
                nsamples=32 if smoke else 128,
                seed=seed,
            )
            bar.update(1)

            # 4. Qualitative Error Analysis (20 representative FN/FP cases)
            bar.set_postfix_str("4/5 Error analysis (20 FN/FP cases)")
            error_cases_df, error_summary_df = extract_error_cases_fn_fp(test_df, test_preds_df, n_fn=10, n_fp=10)
            bar.update(1)

            # 5. Regional Fairness Audit (RQ4: Core SP/RJ vs. Remote N/NE + 5 macro-regions)
            bar.set_postfix_str("5/5 Regional fairness audit (RQ4)")
            fairness_df, disparity = compute_regional_fairness(test_preds_df, fn_cost=fn_cost, fp_cost=fp_cost)
            fairness_df["run_id"] = tracker.run_id
            disparity["run_id"] = tracker.run_id
            bar.update(1)

        artifact_paths: Dict[str, str] = {}
        if save_artifacts:
            dirs = output_dirs or {}
            metrics_dir = ensure_dir(dirs.get("metrics_dir", cfg["paths"]["metrics_dir"]))
            preds_dir = ensure_dir(dirs.get("predictions_dir", cfg["paths"]["predictions_dir"]))
            figures_dir = ensure_dir(dirs.get("figures_dir", get_path(cfg["paths"]["figures_dir"]) / "explainability"))

            dt_rules_path = metrics_dir / "dt_top3_levels_rules.txt"
            lr_top15_csv = metrics_dir / "lr_top15_log_odds.csv"
            shap_global_csv = metrics_dir / "shap_global_importance.csv"
            error_cases_csv = preds_dir / "error_cases_fn_fp.csv"
            error_summary_csv = metrics_dir / "error_root_causes_summary.csv"
            fairness_csv = metrics_dir / "fairness_by_region.csv"
            disparity_json = metrics_dir / "fairness_disparity_tests.json"

            dt_rules_path.write_text(dt_rules_txt, encoding="utf-8")
            lr_top15_df.to_csv(lr_top15_csv, index=False, encoding="utf-8")
            shap_res["global_importance_df"].assign(run_id=tracker.run_id).to_csv(shap_global_csv, index=False, encoding="utf-8")
            error_cases_df.to_csv(error_cases_csv, index=False, encoding="utf-8")
            error_summary_df.assign(run_id=tracker.run_id).to_csv(error_summary_csv, index=False, encoding="utf-8")
            fairness_df.to_csv(fairness_csv, index=False, encoding="utf-8")
            disparity_json.write_text(json.dumps(disparity, indent=2, ensure_ascii=False), encoding="utf-8")

            # 5 Explainability & Fairness 300-DPI Figures
            fig_dt = visualize.explain_dt_top3_tree(dt_tree, dt_feats, figures_dir, run_id=tracker.run_id)
            fig_lr = visualize.explain_lr_top15_log_odds(lr_top15_df, figures_dir, run_id=tracker.run_id)
            fig_shap_global = visualize.explain_shap_summary_global(
                shap_values=shap_res["shap_values_global"],
                X_explain_df=shap_res["X_explain_df"],
                global_imp_df=shap_res["global_importance_df"],
                folder=figures_dir,
                run_id=tracker.run_id,
            )
            fig_shap_local = visualize.explain_shap_waterfall_local(
                local_cases=shap_res["local_cases"],
                feature_names=shap_res["feature_names"],
                folder=figures_dir,
                run_id=tracker.run_id,
            )
            fig_fair = visualize.explain_fairness_by_region(
                fairness_df=fairness_df,
                disparity=disparity,
                folder=figures_dir,
                run_id=tracker.run_id,
            )

            artifact_paths = {
                "dt_top3_rules_txt": str(dt_rules_path),
                "lr_top15_log_odds_csv": str(lr_top15_csv),
                "shap_global_importance_csv": str(shap_global_csv),
                "error_cases_fn_fp_csv": str(error_cases_csv),
                "error_root_causes_summary_csv": str(error_summary_csv),
                "fairness_by_region_csv": str(fairness_csv),
                "fairness_disparity_json": str(disparity_json),
                "fig_dt_top3": str(fig_dt),
                "fig_lr_top15": str(fig_lr),
                "fig_shap_global": str(fig_shap_global),
                "fig_shap_local": str(fig_shap_local),
                "fig_fairness": str(fig_fair),
            }

        elapsed = round(time.perf_counter() - t_start, 2)
        tracker.log_stage(
            "phase7_explainability_fairness",
            "COMPLETED",
            {"elapsed_sec": elapsed, "disparity": disparity, "artifacts": artifact_paths},
        )
        return {
            "run_id": tracker.run_id,
            "dt_rules_text": dt_rules_txt,
            "lr_top15_df": lr_top15_df,
            "shap_res": shap_res,
            "error_cases_df": error_cases_df,
            "error_summary_df": error_summary_df,
            "fairness_df": fairness_df,
            "disparity": disparity,
            "artifacts": artifact_paths,
        }
    except Exception as exc:
        tracker.log_stage("phase7_explainability_fairness", "FAILED", {"error": str(exc)})
        raise
    finally:
        tracker.close()


def main() -> None:
    """CLI entrypoint for Phase 7 Explainability, Error Analysis & Regional Fairness."""
    parser = argparse.ArgumentParser(description="Olist Late-Delivery Phase 7 Explainability & Fairness Runner")
    parser.add_argument("--smoke", action="store_true", help="Run fast isolated smoke verification.")
    args = parser.parse_args()
    run_phase7_explain_fairness(smoke=args.smoke)


if __name__ == "__main__":
    main()
