"""Phase 4–5 training entrypoint (Phase 4: Baselines | Phase 5: 5 Model Families, Imbalance & OOF Calibration).

What: Orchestrates Train-only fitting, TimeSeriesSplit 5-fold CV, 3 imbalance strategies, OOF calibration, and artifact export.
Where: Uses src/model/*, src/preprocess.py (make_pipeline), src/evaluate.py, src/model_summary.py, src/visualize.py, src/tracking.py.
How:
    Phase 4: python -m src.train --phase baselines
    Phase 5: python -m src.train --phase phase5
    Fast smoke test: python -m src.train --phase phase5 --smoke
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src import visualize
from src.evaluate import compute_brier_score, compute_ece, evaluate_binary_predictions
from src.features import FEATURES
from src.model import build_model
from src.model.calibration import compare_calibration_methods
from src.model.decision_tree import compute_pruning_curves, inspect_tree_complexity
from src.model.logistic_regression import extract_log_odds_coefficients
from src.model.mlp import (
    load_and_verify_mlp_weights,
    save_mlp_training_history,
    save_mlp_weights,
)
from src.model.naive_bayes import analyze_correlated_features_impact, build_cost_sample_weights
from src.model_summary import build_model_summary
from src.preprocess import make_pipeline
from src.tracking import RunTracker
from src.utils import ensure_dir, get_path, load_config, make_progress, set_global_seeds


def load_train_val_splits(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load Train and Val processed Parquet splits while keeping Test strictly locked.

    What: Reads data/processed/train.parquet and data/processed/val.parquet and validates schema.
    Why: Enforces Data Leakage Rule Tier 3 (Test is never opened during Phase 4–5 development).
    Input: cfg (dict from config.yaml).
    Output: Tuple (train_df, val_df) with verified target and zero forbidden columns.
    How: Loads Parquet files via get_path(), asserts required FEATURES/target and temporal ordering.
    """
    processed_dir = get_path(cfg["paths"]["processed_dir"])
    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Missing processed splits ({train_path}, {val_path}). "
            "Run `python -m src.data_integration` and `python -m src.features` first."
        )

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    target_col = cfg["data"]["target_column"]
    forbidden = set(cfg["data"]["forbidden_columns"])
    for name, df in (("train", train_df), ("val", val_df)):
        missing_cols = [c for c in [*FEATURES, target_col] if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Split '{name}' missing required columns: {missing_cols}")
        leaked = forbidden & set(df.columns)
        if leaked:
            raise ValueError(f"Leakage detected in split '{name}': forbidden columns {sorted(leaked)}")
        if df[target_col].isna().any() or not df[target_col].isin([0, 1]).all():
            raise ValueError(f"Split '{name}' target '{target_col}' must contain only binary 0/1 with no NaNs.")

    if "prediction_time" in train_df.columns and "prediction_time" in val_df.columns:
        if not (train_df["prediction_time"].max() < val_df["prediction_time"].min()):
            raise ValueError("Temporal split integrity violated: train.max >= val.min.")

    return train_df, val_df


# ==============================================================================
# PHASE 4: BASELINE 0 (RULE-BASED) & BASELINE 1 (RAW CART)
# ==============================================================================


def run_phase4_baselines(
    cfg: Dict[str, Any] | None = None,
    save_artifacts: bool = True,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Fit and evaluate Baseline 0 (Rule-Based) and Baseline 1 (Raw CART) on Train and Val.

    What: Trains Baseline 0 and Baseline 1 strictly on Train and evaluates all required metrics at threshold=0.5.
    Why: Produces the official benchmark reports/metrics/baselines_val.csv and proves raw CART overfitting.
    Input: cfg (optional dict), save_artifacts (bool=True), threshold (float=0.5).
    Output: Dict containing val_df, train_val_df, rule_model, cart_pipeline, rule_summary, tree_complexity, run_id.
    How: Fits RuleBasedBaseline on raw Train features and Raw CART via make_pipeline(), logs via RunTracker.
    """
    cfg = cfg or load_config()
    seed = int(cfg["project"]["random_state"])
    set_global_seeds(seed)

    target_col = cfg["data"]["target_column"]
    fn_cost = float(cfg["cost_matrix"]["primary_fn_cost"])
    fp_cost = float(cfg["cost_matrix"]["primary_fp_cost"])

    tracker = RunTracker(cfg)
    t_start = time.perf_counter()
    tracker.log_stage(
        "phase4_baselines",
        "STARTED",
        {"random_state": seed, "threshold": threshold, "fn_cost": fn_cost, "fp_cost": fp_cost},
    )

    try:
        p4_bar = make_progress(total=4, desc="[Phase 4] Baselines", unit="step")
        p4_bar.set_postfix_str("loading Train/Val")
        train_df, val_df = load_train_val_splits(cfg)
        X_train, y_train = train_df[FEATURES], train_df[target_col].to_numpy(dtype=int)
        X_val, y_val = val_df[FEATURES], val_df[target_col].to_numpy(dtype=int)
        p4_bar.update(1)
        tracker.logger.info(
            "Loaded splits | train=%s (late=%.2f%%) | val=%s (late=%.2f%%)",
            X_train.shape,
            100.0 * y_train.mean(),
            X_val.shape,
            100.0 * y_val.mean(),
        )

        # 1. Baseline 0: Rule-Based (Train-only quantiles from config.yaml)
        p4_bar.set_postfix_str("fitting Baseline 0 (Rule)")
        rule_model = build_model("rule_baseline", cfg)
        rule_model.fit(X_train, y_train)
        rule_desc = rule_model.get_rule_description()
        p4_bar.update(1)
        tracker.logger.info("Baseline 0 fitted | %s", rule_desc)

        val_conds = rule_model.evaluate_conditions(X_val)
        rule_summary = dict(rule_model.train_rule_summary_)
        rule_summary.update({
            "rule_description": rule_desc,
            "n_val": int(len(X_val)),
            "n_km_missing_val": int(X_val["km_per_promised_day"].isna().sum()),
            "n_promised_missing_val": int(X_val["promised_days"].isna().sum()),
            "n_rule_high_km_val": int(val_conds["rule_high_km_per_day"].sum()),
            "n_rule_short_promised_val": int(val_conds["rule_short_promised_days"].sum()),
            "n_both_rules_val": int(
                (val_conds["rule_high_km_per_day"] & val_conds["rule_short_promised_days"]).sum()
            ),
            "n_triggered_val": int(val_conds["rule_triggered"].sum()),
            "trigger_rate_val": float(val_conds["rule_triggered"].mean()),
            "val_late_rate_overall": float(y_val.mean()),
            "val_late_rate_triggered": (
                float(y_val[val_conds["rule_triggered"].to_numpy()].mean())
                if val_conds["rule_triggered"].any()
                else 0.0
            ),
            "val_late_rate_not_triggered": (
                float(y_val[~val_conds["rule_triggered"].to_numpy()].mean())
                if (~val_conds["rule_triggered"]).any()
                else 0.0
            ),
            "run_id": tracker.run_id,
        })

        # 2. Baseline 1: Raw CART (unpruned default tree via make_pipeline)
        p4_bar.set_postfix_str("fitting Baseline 1 (Raw CART)")
        raw_cart = build_model("decision_tree", cfg)
        cart_pipe = make_pipeline(model=raw_cart, use_smote=False, cfg=cfg)
        cart_pipe.fit(X_train, y_train)
        tree_complexity = inspect_tree_complexity(cart_pipe)
        p4_bar.update(1)
        p4_bar.set_postfix_str("evaluating & exporting")
        tracker.logger.info("Baseline 1 (Raw CART) fitted | complexity=%s", tree_complexity)

        # 3. Synchronized Train & Val evaluation at threshold = 0.5
        records = []
        eval_specs = [
            (
                "rule_baseline",
                "Baseline 0: Rule-Based (P90 km/day OR P10 promised_days)",
                rule_model,
                None,
                None,
                None,
                rule_desc,
            ),
            (
                "decision_tree_raw",
                "Baseline 1: Raw CART (Unpruned, Gini, max_depth=None)",
                cart_pipe,
                tree_complexity["tree_depth"],
                tree_complexity["n_leaves"],
                tree_complexity["n_nodes"],
                "unpruned_cart_default",
            ),
        ]

        for model_id, model_name, estimator, depth, leaves, nodes, rule_note in eval_specs:
            for split_name, X_split, y_split in (("train", X_train, y_train), ("val", X_val, y_val)):
                y_prob = estimator.predict_proba(X_split)[:, 1]
                metrics = evaluate_binary_predictions(
                    y_true=y_split,
                    y_prob=y_prob,
                    threshold=threshold,
                    fn_cost=fn_cost,
                    fp_cost=fp_cost,
                )
                row: Dict[str, Any] = {
                    "model_id": model_id,
                    "model_name": model_name,
                    "split": split_name,
                    "threshold": metrics["threshold"],
                    "pr_auc": round(metrics["pr_auc"], 6),
                    "roc_auc": round(metrics["roc_auc"], 6),
                    "precision": round(metrics["precision"], 6),
                    "recall": round(metrics["recall"], 6),
                    "f1": round(metrics["f1"], 6),
                    "tp": metrics["tp"],
                    "fp": metrics["fp"],
                    "tn": metrics["tn"],
                    "fn": metrics["fn"],
                    "fn_cost_weight": metrics["fn_cost_weight"],
                    "fp_cost_weight": metrics["fp_cost_weight"],
                    "total_cost": round(metrics["total_cost"], 2),
                    "avg_cost_per_order": round(metrics["avg_cost_per_order"], 6),
                    "positive_rate_pred": round(metrics["positive_rate_pred"], 6),
                    "tree_depth": depth,
                    "n_leaves": leaves,
                    "n_nodes": nodes,
                    "rule_summary": rule_note,
                    "run_id": tracker.run_id,
                }
                records.append(row)
                tracker.logger.info(
                    "%s [%s] | PR-AUC=%.4f | ROC-AUC=%.4f | P=%.4f | R=%.4f | F1=%.4f | Cost=%.0f (FN=%d, FP=%d)",
                    model_id,
                    split_name,
                    metrics["pr_auc"],
                    metrics["roc_auc"],
                    metrics["precision"],
                    metrics["recall"],
                    metrics["f1"],
                    metrics["total_cost"],
                    metrics["fn"],
                    metrics["fp"],
                )

        train_val_df = pd.DataFrame(records)
        for col in ("tree_depth", "n_leaves", "n_nodes"):
            train_val_df[col] = train_val_df[col].astype("Int64")
        val_summary_df = train_val_df[train_val_df["split"] == "val"].reset_index(drop=True)

        artifact_paths: Dict[str, str] = {}
        if save_artifacts:
            metrics_dir = ensure_dir(cfg["paths"]["metrics_dir"])
            figures_dir = ensure_dir(get_path(cfg["paths"]["figures_dir"]) / "baselines")

            val_csv = metrics_dir / "baselines_val.csv"
            train_val_csv = metrics_dir / "baselines_train_val.csv"
            rule_json = metrics_dir / "rule_baseline_thresholds.json"

            val_summary_df.to_csv(val_csv, index=False, encoding="utf-8")
            train_val_df.to_csv(train_val_csv, index=False, encoding="utf-8")
            with rule_json.open("w", encoding="utf-8") as f:
                json.dump(rule_summary, f, indent=2, ensure_ascii=False)

            fig_rules = visualize.baseline_rule_thresholds(
                train=train_df,
                km_threshold=rule_model.km_per_day_threshold_,
                promised_threshold=rule_model.min_promised_days_threshold_,
                folder=figures_dir,
                target_col=target_col,
                run_id=tracker.run_id,
            )
            fig_overfit = visualize.baseline_overfitting_comparison(
                metrics_df=train_val_df,
                folder=figures_dir,
                run_id=tracker.run_id,
            )
            artifact_paths = {
                "baselines_val_csv": str(val_csv),
                "baselines_train_val_csv": str(train_val_csv),
                "rule_thresholds_json": str(rule_json),
                "fig_rule_thresholds": str(fig_rules),
                "fig_overfitting": str(fig_overfit),
            }

            for rec in records:
                note = (
                    f"depth={rec['tree_depth']}, leaves={rec['n_leaves']}"
                    if rec["tree_depth"] is not None
                    else rec["rule_summary"]
                )
                tracker.append_experiment_row({
                    "stage": "phase4_baselines",
                    "model_name": rec["model_id"],
                    "imbalance_strategy": "default",
                    "split": rec["split"],
                    "pr_auc": rec["pr_auc"],
                    "roc_auc": rec["roc_auc"],
                    "f1_late": rec["f1"],
                    "threshold": rec["threshold"],
                    "total_cost_5_1": rec["total_cost"],
                    "notes": note,
                })

        elapsed = round(time.perf_counter() - t_start, 2)
        p4_bar.update(1)
        p4_bar.close()
        tracker.log_stage(
            "phase4_baselines",
            "COMPLETED",
            {
                "elapsed_sec": elapsed,
                "tree_complexity": tree_complexity,
                "artifacts": artifact_paths,
            },
        )
        return {
            "run_id": tracker.run_id,
            "val_df": val_summary_df,
            "train_val_df": train_val_df,
            "rule_model": rule_model,
            "cart_pipeline": cart_pipe,
            "rule_summary": rule_summary,
            "tree_complexity": tree_complexity,
            "artifacts": artifact_paths,
        }
    except Exception as exc:
        tracker.log_stage("phase4_baselines", "FAILED", {"error": str(exc)})
        raise
    finally:
        tracker.close()


# ==============================================================================
# PHASE 5: 5 MODEL FAMILIES x 3 IMBALANCE STRATEGIES + OOF CALIBRATION
# ==============================================================================


def get_phase5_param_grids(smoke: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    """Return hyperparameter grids for all 5 Chapter 4 model families.

    What: Defines focused, reproducible candidate hyperparameter dicts for DT, NB, LR, MLP, and RF.
    Why: Covers Gini/Entropy, Pre/Post-pruning, L1/L2 + C, 2–3 layer PyTorch MLP, and RF depth/leaves/features.
    Input: smoke (bool=False) — if True, returns tiny fast grids for smoke/unit testing.
    Output: Dict[model_family, List[param_dict]].
    How: Constructs explicit lists of parameter overrides compatible with src.model.build_model().
    """
    if smoke:
        return {
            "decision_tree": [
                {"criterion": "gini", "max_depth": 6, "min_samples_leaf": 20, "ccp_alpha": 0.0},
                {"criterion": "entropy", "max_depth": 8, "min_samples_leaf": 20, "ccp_alpha": 0.0002},
            ],
            "naive_bayes": [
                {"var_smoothing": 1e-9},
                {"var_smoothing": 1e-3},
            ],
            "logistic_regression": [
                {"penalty": "l2", "C": 1.0},
                {"penalty": "l1", "C": 0.5},
            ],
            "mlp": [
                {"hidden_dims": (32, 16), "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4, "max_epochs": 4, "patience": 2},
            ],
            "random_forest": [
                {"n_estimators": 20, "max_depth": 8, "min_samples_leaf": 10, "max_features": "sqrt"},
            ],
        }

    return {
        "decision_tree": [
            {"criterion": "gini", "max_depth": 6, "min_samples_leaf": 30, "ccp_alpha": 0.0},
            {"criterion": "gini", "max_depth": 8, "min_samples_leaf": 30, "ccp_alpha": 0.0},
            {"criterion": "gini", "max_depth": 10, "min_samples_leaf": 50, "ccp_alpha": 0.0},
            {"criterion": "gini", "max_depth": 12, "min_samples_leaf": 50, "ccp_alpha": 0.0002},
            {"criterion": "gini", "max_depth": 12, "min_samples_leaf": 30, "ccp_alpha": 0.0005},
            {"criterion": "entropy", "max_depth": 6, "min_samples_leaf": 30, "ccp_alpha": 0.0},
            {"criterion": "entropy", "max_depth": 8, "min_samples_leaf": 30, "ccp_alpha": 0.0},
            {"criterion": "entropy", "max_depth": 10, "min_samples_leaf": 50, "ccp_alpha": 0.0002},
        ],
        "naive_bayes": [
            {"var_smoothing": 1e-9},
            {"var_smoothing": 1e-7},
            {"var_smoothing": 1e-5},
            {"var_smoothing": 1e-3},
            {"var_smoothing": 1e-1},
        ],
        "logistic_regression": [
            {"penalty": "l2", "C": 0.01},
            {"penalty": "l2", "C": 0.1},
            {"penalty": "l2", "C": 1.0},
            {"penalty": "l2", "C": 10.0},
            {"penalty": "l1", "C": 0.1},
            {"penalty": "l1", "C": 1.0},
        ],
        "mlp": [
            {"hidden_dims": (128, 64), "dropout": 0.25, "lr": 1e-3, "weight_decay": 1e-4},
            {"hidden_dims": (128, 64, 32), "dropout": 0.30, "lr": 1e-3, "weight_decay": 1e-4},
            {"hidden_dims": (64, 32), "dropout": 0.20, "lr": 1e-3, "weight_decay": 1e-3},
        ],
        "random_forest": [
            {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 20, "max_features": "sqrt"},
            {"n_estimators": 300, "max_depth": 14, "min_samples_leaf": 10, "max_features": "sqrt"},
            {"n_estimators": 300, "max_depth": 18, "min_samples_leaf": 5, "max_features": "sqrt"},
            {"n_estimators": 300, "max_depth": 14, "min_samples_leaf": 10, "max_features": "log2"},
        ],
    }


def _build_strategy_overrides(
    model_family: str,
    strategy: str,
    base_params: Dict[str, Any],
    pos_weight: float,
) -> Dict[str, Any]:
    """Attach imbalance-strategy-specific estimator overrides cleanly per model family."""
    params = dict(base_params)
    if strategy == "cost_weighted":
        if model_family in {"decision_tree", "logistic_regression", "random_forest"}:
            params["class_weight"] = {0: 1.0, 1: float(pos_weight)}
        elif model_family == "mlp":
            params["pos_weight"] = float(pos_weight)
    elif strategy == "smotenc":
        if model_family == "mlp":
            # SMOTENC appends synthetic positives at the tail; stratify internal early-stopping slice
            params["early_stopping_split"] = "stratified"
            params["pos_weight"] = 1.0
    else:
        if model_family == "mlp":
            params["early_stopping_split"] = "temporal"
            params["pos_weight"] = 1.0
    return params


def _fit_transform_fold(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    use_smote: bool,
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Fit make_pipeline preprocessing (and optional SMOTENC) strictly on Train fold, transform Val fold.

    Mathematically identical to ImbPipeline(make_pipeline(model=est, use_smote=use_smote)).fit(X_tr, y_tr),
    allowing safe reuse of identical preprocessed fold matrices across all 5 model families.
    """
    pre = make_pipeline(model=None, use_smote=use_smote, cfg=cfg)
    X_tr_clean = pre.named_steps["clean"].fit_transform(X_tr, y_tr)
    X_tr_col = pre.named_steps["columns"].fit_transform(X_tr_clean, y_tr)

    X_va_clean = pre.named_steps["clean"].transform(X_va)
    X_va_col = pre.named_steps["columns"].transform(X_va_clean)

    y_tr_out = np.asarray(y_tr, dtype=int)
    if use_smote and "smote" in pre.named_steps:
        X_tr_col, y_tr_out = pre.named_steps["smote"].fit_resample(X_tr_col, y_tr_out)

    if "onehot" in pre.named_steps:
        X_tr_out = pre.named_steps["onehot"].fit_transform(X_tr_col)
        X_va_out = pre.named_steps["onehot"].transform(X_va_col)
    else:
        X_tr_out, X_va_out = X_tr_col, X_va_col
    return X_tr_out, y_tr_out, X_va_out


def _precompute_cv_folds(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_splits: int,
    cfg: Dict[str, Any],
    logger: Any,
) -> Dict[str, List[Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]]]:
    """Precompute Train-only TimeSeriesSplit folds once for non-SMOTE and SMOTENC pipelines."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    folds: Dict[str, List[Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]]] = {
        "base": [],
        "smotenc": [],
    }
    split_list = list(tscv.split(X_train))
    with make_progress(
        enumerate(split_list, start=1),
        total=n_splits,
        desc="[Phase 5 | 1/4] 5-Fold Prep + SMOTENC",
        unit="fold",
    ) as fold_bar:
        for fold_idx, (tr_idx, va_idx) in fold_bar:
            t0 = time.perf_counter()
            X_tr, y_tr = X_train.iloc[tr_idx], y_train[tr_idx]
            X_va, y_va = X_train.iloc[va_idx], y_train[va_idx]

            fold_bar.set_postfix_str(f"fold={fold_idx}/{n_splits} step=base_preprocess")
            X_tr_b, y_tr_b, X_va_b = _fit_transform_fold(X_tr, y_tr, X_va, use_smote=False, cfg=cfg)
            folds["base"].append((X_tr_b, y_tr_b, X_va_b, y_va))

            fold_bar.set_postfix_str(f"fold={fold_idx}/{n_splits} step=SMOTENC_resample")
            X_tr_s, y_tr_s, X_va_s = _fit_transform_fold(X_tr, y_tr, X_va, use_smote=True, cfg=cfg)
            folds["smotenc"].append((X_tr_s, y_tr_s, X_va_s, y_va))

            dt_sec = time.perf_counter() - t0
            fold_bar.set_postfix_str(f"fold={fold_idx}/{n_splits} done ({dt_sec:.1f}s)")
            logger.info(
                "Prepared TimeSeriesSplit fold %d/%d | base_train=%s | smotenc_train=%s | val=%s (%.1fs)",
                fold_idx,
                n_splits,
                X_tr_b.shape,
                X_tr_s.shape,
                X_va_b.shape,
                dt_sec,
            )
    return folds


def run_phase5_modeling(
    cfg: Dict[str, Any] | None = None,
    save_artifacts: bool = True,
    smoke: bool = False,
    threshold: float = 0.5,
    output_dirs: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Run full Phase 5 training: 5 model families x 3 imbalance strategies (5-fold TimeSeriesSplit CV) + OOF Calibration.

    What: Tunes DT, NB, LR, PyTorch MLP, and RF across Default, Cost-Weighted (5:1), and SMOTENC; runs OOF calibration & summary.
    Why: Produces all Phase 5 DoD metrics, figures, histories, and model_summary artifacts strictly without touching Test.
    Input: cfg (optional dict), save_artifacts (bool=True), smoke (bool=False), threshold (float=0.5), optional output_dirs.
    Output: Dict with cv_df, val_df, cal_df, summary, and artifact paths.
    How: Precomputes leak-free TimeSeriesSplit folds inside Train, tunes each (family x strategy), refits full make_pipeline()
         on Train for Val scoring, calibrates top candidate per family via 85/15 temporal OOF split, and calls model_summary.
    """
    cfg = cfg or load_config()
    seed = int(cfg["project"]["random_state"])
    set_global_seeds(seed)

    target_col = cfg["data"]["target_column"]
    fn_cost = float(cfg["cost_matrix"]["primary_fn_cost"])
    fp_cost = float(cfg["cost_matrix"]["primary_fp_cost"])
    pos_weight = float(cfg["imbalance"]["pos_weight"])
    strategies = list(cfg["imbalance"]["strategies"])
    n_splits = 2 if smoke else int(cfg["split"]["cv_n_splits"])

    tracker = RunTracker(cfg)
    t_start = time.perf_counter()
    tracker.log_stage(
        "phase5_modeling_calibration",
        "STARTED",
        {
            "random_state": seed,
            "smoke": smoke,
            "cv_n_splits": n_splits,
            "strategies": strategies,
            "pos_weight": pos_weight,
        },
    )

    try:
        train_df, val_df = load_train_val_splits(cfg)
        if smoke:
            train_df = train_df.tail(2500).reset_index(drop=True)
            val_df = val_df.head(1000).reset_index(drop=True)

        X_train, y_train = train_df[FEATURES], train_df[target_col].to_numpy(dtype=int)
        X_val, y_val = val_df[FEATURES], val_df[target_col].to_numpy(dtype=int)
        tracker.logger.info(
            "Phase 5 splits ready | smoke=%s | train=%s (late=%.2f%%) | val=%s (late=%.2f%%)",
            smoke,
            X_train.shape,
            100.0 * y_train.mean(),
            X_val.shape,
            100.0 * y_val.mean(),
        )

        # ------------------------------------------------------------------
        # 1. Precompute leak-free TimeSeriesSplit folds strictly inside Train
        # ------------------------------------------------------------------
        cv_folds = _precompute_cv_folds(X_train, y_train, n_splits=n_splits, cfg=cfg, logger=tracker.logger)
        param_grids = get_phase5_param_grids(smoke=smoke)

        cv_records: List[Dict[str, Any]] = []
        val_records: List[Dict[str, Any]] = []
        fitted_val_pipelines: Dict[Tuple[str, str], Dict[str, Any]] = {}
        best_mlp_bundle: Optional[Dict[str, Any]] = None
        best_lr_bundle: Optional[Dict[str, Any]] = None

        # ------------------------------------------------------------------
        # 2. Tune & evaluate 5 model families x 3 imbalance strategies
        # ------------------------------------------------------------------
        total_fits = sum((len(grid) * n_splits + 1) * len(strategies) for grid in param_grids.values())
        with make_progress(
            total=total_fits,
            desc="[Phase 5 | 2/4] CV Tuning & Val Eval",
            unit="fit",
        ) as tune_bar:
            for model_family, grid in param_grids.items():
                for strategy in strategies:
                    t_pair = time.perf_counter()
                    fold_key = "smotenc" if strategy == "smotenc" else "base"
                    best_cv_row: Optional[Dict[str, Any]] = None
                    best_params_raw: Dict[str, Any] = {}

                    for cand_idx, base_params in enumerate(grid, start=1):
                        overrides = _build_strategy_overrides(model_family, strategy, base_params, pos_weight)
                        fold_metrics = []

                        for f_i, (X_tr_f, y_tr_f, X_va_f, y_va_f) in enumerate(cv_folds[fold_key], start=1):
                            tune_bar.set_postfix_str(
                                f"{model_family}[{strategy}] cand={cand_idx}/{len(grid)} fold={f_i}/{n_splits}"
                            )
                            est = build_model(model_family, cfg, **overrides)
                            if model_family == "naive_bayes" and strategy == "cost_weighted":
                                sw = build_cost_sample_weights(y_tr_f, pos_weight=pos_weight)
                                est.fit(X_tr_f, y_tr_f, sample_weight=sw)
                            else:
                                est.fit(X_tr_f, y_tr_f)

                            p_va_f = est.predict_proba(X_va_f)[:, 1]
                            m_f = evaluate_binary_predictions(
                                y_va_f, p_va_f, threshold=threshold, fn_cost=fn_cost, fp_cost=fp_cost
                            )
                            fold_metrics.append(m_f)
                            tune_bar.update(1)

                        pr_list = [m["pr_auc"] for m in fold_metrics]
                        roc_list = [m["roc_auc"] for m in fold_metrics]
                        f1_list = [m["f1"] for m in fold_metrics]
                        p_list = [m["precision"] for m in fold_metrics]
                        r_list = [m["recall"] for m in fold_metrics]
                        cost_list = [m["total_cost"] for m in fold_metrics]

                        cv_row: Dict[str, Any] = {
                            "model_family": model_family,
                            "imbalance_strategy": strategy,
                            "candidate_id": cand_idx,
                            "params_json": json.dumps(base_params, sort_keys=True),
                            "cv_n_splits": n_splits,
                            "cv_pr_auc_mean": round(float(np.mean(pr_list)), 6),
                            "cv_pr_auc_std": round(float(np.std(pr_list)), 6),
                            "cv_roc_auc_mean": round(float(np.mean(roc_list)), 6),
                            "cv_roc_auc_std": round(float(np.std(roc_list)), 6),
                            "cv_precision_mean": round(float(np.mean(p_list)), 6),
                            "cv_recall_mean": round(float(np.mean(r_list)), 6),
                            "cv_f1_mean": round(float(np.mean(f1_list)), 6),
                            "cv_f1_std": round(float(np.std(f1_list)), 6),
                            "cv_total_cost_mean": round(float(np.mean(cost_list)), 2),
                            "cv_total_cost_std": round(float(np.std(cost_list)), 2),
                            "is_selected_for_val": False,
                            "run_id": tracker.run_id,
                        }
                        cv_records.append(cv_row)

                        if best_cv_row is None or cv_row["cv_pr_auc_mean"] > best_cv_row["cv_pr_auc_mean"]:
                            best_cv_row = cv_row
                            best_params_raw = dict(base_params)

                    assert best_cv_row is not None
                    best_cv_row["is_selected_for_val"] = True

                    # Refit winning hyperparameter config end-to-end on FULL Train using make_pipeline()
                    tune_bar.set_postfix_str(f"{model_family}[{strategy}] FULL-TRAIN refit + Val")
                    final_overrides = _build_strategy_overrides(model_family, strategy, best_params_raw, pos_weight)
                    if model_family == "mlp":
                        final_overrides["show_progress"] = True
                    final_est = build_model(model_family, cfg, **final_overrides)
                    full_pipe = make_pipeline(
                        model=final_est,
                        use_smote=(strategy == "smotenc"),
                        cfg=cfg,
                    )
                    fit_params: Dict[str, Any] = {}
                    if model_family == "naive_bayes" and strategy == "cost_weighted":
                        fit_params["model__sample_weight"] = build_cost_sample_weights(y_train, pos_weight=pos_weight)

                    full_pipe.fit(X_train, y_train, **fit_params)
                    p_val = full_pipe.predict_proba(X_val)[:, 1]
                    tune_bar.update(1)
                    val_m = evaluate_binary_predictions(
                        y_val, p_val, threshold=threshold, fn_cost=fn_cost, fp_cost=fp_cost
                    )
                    val_brier = compute_brier_score(y_val, p_val)
                    val_ece = compute_ece(y_val, p_val, n_bins=10)

                    tree_depth = None
                    n_leaves = None
                    if model_family == "decision_tree":
                        comp = inspect_tree_complexity(full_pipe)
                        tree_depth = comp["tree_depth"]
                        n_leaves = comp["n_leaves"]

                    val_row: Dict[str, Any] = {
                        "model_family": model_family,
                        "imbalance_strategy": strategy,
                        "calibration_method": "uncalibrated",
                        "best_params": json.dumps(best_params_raw, sort_keys=True),
                        "cv_pr_auc_mean": best_cv_row["cv_pr_auc_mean"],
                        "cv_pr_auc_std": best_cv_row["cv_pr_auc_std"],
                        "cv_roc_auc_mean": best_cv_row["cv_roc_auc_mean"],
                        "cv_roc_auc_std": best_cv_row["cv_roc_auc_std"],
                        "threshold": val_m["threshold"],
                        "val_pr_auc": round(val_m["pr_auc"], 6),
                        "val_roc_auc": round(val_m["roc_auc"], 6),
                        "val_precision": round(val_m["precision"], 6),
                        "val_recall": round(val_m["recall"], 6),
                        "val_f1": round(val_m["f1"], 6),
                        "val_tp": val_m["tp"],
                        "val_fp": val_m["fp"],
                        "val_tn": val_m["tn"],
                        "val_fn": val_m["fn"],
                        "val_total_cost": round(val_m["total_cost"], 2),
                        "val_avg_cost_per_order": round(val_m["avg_cost_per_order"], 6),
                        "val_brier_score": round(val_brier, 6),
                        "val_ece_10bins": round(val_ece, 6),
                        "tree_depth": tree_depth,
                        "n_leaves": n_leaves,
                        "elapsed_sec": round(time.perf_counter() - t_pair, 2),
                        "run_id": tracker.run_id,
                    }
                    val_records.append(val_row)

                    # Store unfitted template + fit_params for calibration stage
                    cal_overrides = dict(final_overrides)
                    if model_family == "mlp":
                        cal_overrides["show_progress"] = False
                    unfitted_template = make_pipeline(
                        model=build_model(model_family, cfg, **cal_overrides),
                        use_smote=(strategy == "smotenc"),
                        cfg=cfg,
                    )
                    fitted_val_pipelines[(model_family, strategy)] = {
                        "unfitted_pipeline": unfitted_template,
                        "fit_params": fit_params,
                        "val_row": val_row,
                        "val_prob": p_val,
                    }

                    if model_family == "mlp" and (
                        best_mlp_bundle is None or val_row["val_pr_auc"] > best_mlp_bundle["val_pr_auc"]
                    ):
                        best_mlp_bundle = {
                            "pipeline": full_pipe,
                            "strategy": strategy,
                            "val_pr_auc": val_row["val_pr_auc"],
                            "params": best_params_raw,
                        }

                    if model_family == "logistic_regression" and (
                        best_lr_bundle is None or val_row["val_pr_auc"] > best_lr_bundle["val_pr_auc"]
                    ):
                        best_lr_bundle = {
                            "pipeline": full_pipe,
                            "strategy": strategy,
                            "val_pr_auc": val_row["val_pr_auc"],
                            "params": best_params_raw,
                        }

                    tracker.logger.info(
                        "Finished %s [%s] (%.1fs) | CV PR-AUC=%.4f±%.4f | Val PR-AUC=%.4f | Val ROC-AUC=%.4f | Val Cost@0.5=%.0f | Brier=%.4f",
                        model_family,
                        strategy,
                        val_row["elapsed_sec"],
                        val_row["cv_pr_auc_mean"],
                        val_row["cv_pr_auc_std"],
                        val_row["val_pr_auc"],
                        val_row["val_roc_auc"],
                        val_row["val_total_cost"],
                        val_row["val_brier_score"],
                    )

        cv_df = pd.DataFrame(cv_records)
        val_comp_df = pd.DataFrame(val_records)
        for col in ("tree_depth", "n_leaves"):
            val_comp_df[col] = val_comp_df[col].astype("Int64")

        # ------------------------------------------------------------------
        # 3. Domain diagnostics: DT pruning curves, NB correlation ablation, LR log-odds
        # ------------------------------------------------------------------
        with make_progress(total=3, desc="[Phase 5 | 3/4] Domain Diagnostics", unit="task") as diag_bar:
            diag_bar.set_postfix_str("DT pruning curves")
            pre_full = make_pipeline(model=None, use_smote=False, cfg=cfg)
            X_train_t = pre_full.fit_transform(X_train, y_train)
            X_val_t = pre_full.transform(X_val)

            dt_depths = (2, 4, 8, None) if smoke else (2, 4, 6, 8, 10, 12, 16, 20, None)
            dt_pruning = compute_pruning_curves(
                X_train_t,
                y_train,
                X_val_t,
                y_val,
                cfg=cfg,
                depths=dt_depths,
                min_samples_leaf_pre=20 if smoke else 30,
                n_alpha_points=6 if smoke else 12,
            )
            diag_bar.update(1)

            diag_bar.set_postfix_str("NB correlation ablation")
            nb_ablation = analyze_correlated_features_impact(
                X_train_t,
                y_train,
                X_val_t,
                y_val,
                cfg=cfg,
                pos_weight=pos_weight,
            )
            nb_ablation["run_id"] = tracker.run_id
            diag_bar.update(1)

            diag_bar.set_postfix_str("LR log-odds coefficients")
            assert best_lr_bundle is not None
            lr_coefs_df = extract_log_odds_coefficients(best_lr_bundle["pipeline"])
            lr_coefs_df["strategy"] = best_lr_bundle["strategy"]
            lr_coefs_df["run_id"] = tracker.run_id
            diag_bar.update(1)

        # ------------------------------------------------------------------
        # 4. OOF Calibration (85% Train fit / 15% Train calibrate, ensemble=False)
        #    Run on top-performing strategy per model family
        # ------------------------------------------------------------------
        cal_rows: List[Dict[str, Any]] = []
        top_family_strategies = (
            val_comp_df.sort_values(["val_pr_auc", "val_total_cost"], ascending=[False, True])
            .groupby("model_family", as_index=False)
            .first()
        )
        overall_best_family = str(
            top_family_strategies.sort_values(["val_pr_auc", "val_total_cost"], ascending=[False, True])
            .iloc[0]["model_family"]
        )
        hero_cal_result: Optional[Dict[str, Any]] = None
        hero_cal_label = ""
        val_pred_store: Dict[str, np.ndarray] = {"y_val": y_val}

        with make_progress(
            top_family_strategies.iterrows(),
            total=len(top_family_strategies),
            desc="[Phase 5 | 4/4] OOF Calibration (85/15)",
            unit="model",
        ) as cal_bar:
            for _, row_top in cal_bar:
                fam = str(row_top["model_family"])
                strat = str(row_top["imbalance_strategy"])
                label = f"{fam}__{strat}"
                cal_bar.set_postfix_str(label)
                bundle = fitted_val_pipelines[(fam, strat)]

                cal_res = compare_calibration_methods(
                    base_pipeline=bundle["unfitted_pipeline"],
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    cfg=cfg,
                    model_label=label,
                    fit_params=bundle["fit_params"],
                    threshold=threshold,
                )
                for c_row in cal_res["rows"]:
                    c_row["model_family"] = fam
                    c_row["imbalance_strategy"] = strat
                    c_row["run_id"] = tracker.run_id
                    cal_rows.append(c_row)

                for meth, probs in cal_res["val_probs"].items():
                    val_pred_store[f"{label}__{meth}"] = probs

                if fam == overall_best_family:
                    hero_cal_result = cal_res
                    hero_cal_label = label

                tracker.logger.info(
                    "Calibrated %s | Uncal Brier=%.4f -> Sigmoid=%.4f | Isotonic=%.4f",
                    label,
                    cal_res["rows"][0]["val_brier_score"],
                    cal_res["rows"][1]["val_brier_score"],
                    cal_res["rows"][2]["val_brier_score"],
                )

        cal_df = pd.DataFrame(cal_rows)

        # ------------------------------------------------------------------
        # 5. Export DoD artifacts, figures, MLP history, and Model Summary
        # ------------------------------------------------------------------
        artifact_paths: Dict[str, str] = {}
        summary_res: Dict[str, Any] = {}
        if save_artifacts:
            dirs = output_dirs or {}
            metrics_dir = ensure_dir(dirs.get("metrics_dir", cfg["paths"]["metrics_dir"]))
            models_dir = ensure_dir(dirs.get("models_dir", cfg["paths"]["models_dir"]))
            preds_dir = ensure_dir(dirs.get("predictions_dir", cfg["paths"]["predictions_dir"]))
            figures_dir = ensure_dir(dirs.get("figures_dir", get_path(cfg["paths"]["figures_dir"]) / "training"))

            cv_csv = metrics_dir / "cv_results_train.csv"
            val_csv = metrics_dir / "val_model_comparison.csv"
            cal_csv = metrics_dir / "calibration_comparison.csv"
            dt_depth_csv = metrics_dir / "dt_pruning_depth_curve.csv"
            dt_alpha_csv = metrics_dir / "dt_pruning_ccp_alpha_curve.csv"
            dt_stage_csv = metrics_dir / "dt_pruning_stages.csv"
            lr_coef_csv = metrics_dir / "lr_log_odds_coefficients.csv"
            nb_ablation_json = metrics_dir / "nb_correlation_ablation.json"
            val_probs_parquet = preds_dir / "phase5_val_probabilities.parquet"

            cv_df.to_csv(cv_csv, index=False, encoding="utf-8")
            val_comp_df.to_csv(val_csv, index=False, encoding="utf-8")
            cal_df.to_csv(cal_csv, index=False, encoding="utf-8")
            dt_pruning["depth_curve"].assign(run_id=tracker.run_id).to_csv(dt_depth_csv, index=False, encoding="utf-8")
            dt_pruning["ccp_alpha_curve"].assign(run_id=tracker.run_id).to_csv(dt_alpha_csv, index=False, encoding="utf-8")
            dt_pruning["stage_comparison"].assign(run_id=tracker.run_id).to_csv(dt_stage_csv, index=False, encoding="utf-8")
            lr_coefs_df.to_csv(lr_coef_csv, index=False, encoding="utf-8")
            nb_ablation_json.write_text(json.dumps(nb_ablation, indent=2, ensure_ascii=False), encoding="utf-8")
            pd.DataFrame(val_pred_store).to_parquet(val_probs_parquet, index=False)

            assert best_mlp_bundle is not None
            mlp_pipe = best_mlp_bundle["pipeline"]
            mlp_csv, mlp_json = save_mlp_training_history(
                mlp_pipe,
                models_dir=models_dir,
                metadata={
                    "strategy": best_mlp_bundle["strategy"],
                    "val_pr_auc": best_mlp_bundle["val_pr_auc"],
                    "run_id": tracker.run_id,
                },
            )
            # Step 6 PyTorch standard: save state_dict (.pth) and verify exact reload parity
            mlp_weights_pth = save_mlp_weights(mlp_pipe, models_dir / "mlp_best_weights.pth")
            mlp_est = mlp_pipe.named_steps["model"]
            X_val_probe_t = mlp_pipe[:-1].transform(X_val.head(64))
            expected_probe_p = mlp_pipe.predict_proba(X_val.head(64))[:, 1]
            load_and_verify_mlp_weights(
                weights_path=mlp_weights_pth,
                input_dim=mlp_est.n_features_in_,
                hidden_dims=mlp_est.hidden_dims,
                dropout=mlp_est.dropout,
                use_batchnorm=mlp_est.use_batchnorm,
                X_sample=X_val_probe_t,
                expected_probs=expected_probe_p,
                device=mlp_est.device_,
            )
            tracker.logger.info("Verified PyTorch Step 6 save/load state_dict parity at %s", mlp_weights_pth)

            # Figures (>= 300 DPI)
            eda_split_csv = get_path(cfg["paths"]["metrics_dir"]) / "eda_split_summary.csv"
            if eda_split_csv.exists():
                split_summary_df = pd.read_csv(eda_split_csv)
            else:
                split_summary_df = pd.DataFrame([
                    {"split": "train", "n_orders": len(train_df), "n_late": int(y_train.sum()), "late_rate": float(y_train.mean()), "share": len(train_df) / (len(train_df) + len(val_df))},
                    {"split": "val", "n_orders": len(val_df), "n_late": int(y_val.sum()), "late_rate": float(y_val.mean()), "share": len(val_df) / (len(train_df) + len(val_df))},
                ])
            fig_split = visualize.training_split_distribution(split_summary_df, figures_dir, run_id=tracker.run_id)
            fig_dt = visualize.dt_pruning_curves(
                dt_pruning["depth_curve"], dt_pruning["ccp_alpha_curve"], figures_dir, run_id=tracker.run_id
            )
            fig_mlp = visualize.mlp_loss_curve(
                pd.read_csv(mlp_csv),
                figures_dir,
                strategy_label=best_mlp_bundle["strategy"],
                run_id=tracker.run_id,
            )
            assert hero_cal_result is not None
            fig_cal = visualize.calibration_reliability_curves(
                y_val=y_val,
                val_probs_by_method=hero_cal_result["val_probs"],
                cal_metrics_df=cal_df[cal_df["model_label"] == hero_cal_label],
                folder=figures_dir,
                model_label=hero_cal_label,
                run_id=tracker.run_id,
            )
            fig_comp = visualize.val_model_comparison_chart(
                val_comp_df,
                figures_dir,
                no_action_cost=fn_cost * float(np.sum(y_val == 1)),
                run_id=tracker.run_id,
            )

            # Build official Model Summary (CSV, JSON, MD) in reports/model_summary/
            summary_res = build_model_summary(
                cfg=cfg,
                metrics_dir=metrics_dir,
                models_dir=models_dir,
                run_id=tracker.run_id,
            )

            # Append experiment rows cleanly when running real full training
            if not smoke:
                for _, vr in val_comp_df.iterrows():
                    tracker.append_experiment_row({
                        "stage": "phase5_modeling",
                        "model_name": vr["model_family"],
                        "imbalance_strategy": vr["imbalance_strategy"],
                        "split": "val",
                        "pr_auc": vr["val_pr_auc"],
                        "roc_auc": vr["val_roc_auc"],
                        "f1_late": vr["val_f1"],
                        "threshold": vr["threshold"],
                        "total_cost_5_1": vr["val_total_cost"],
                        "notes": f"cv_pr={vr['cv_pr_auc_mean']:.4f}±{vr['cv_pr_auc_std']:.4f}; brier={vr['val_brier_score']:.4f}",
                    })

            artifact_paths = {
                "cv_results_train_csv": str(cv_csv),
                "val_model_comparison_csv": str(val_csv),
                "calibration_comparison_csv": str(cal_csv),
                "dt_pruning_depth_curve_csv": str(dt_depth_csv),
                "dt_pruning_ccp_alpha_curve_csv": str(dt_alpha_csv),
                "dt_pruning_stages_csv": str(dt_stage_csv),
                "lr_log_odds_coefficients_csv": str(lr_coef_csv),
                "nb_correlation_ablation_json": str(nb_ablation_json),
                "val_probabilities_parquet": str(val_probs_parquet),
                "mlp_training_history_csv": str(mlp_csv),
                "mlp_training_history_json": str(mlp_json),
                "mlp_best_weights_pth": str(mlp_weights_pth),
                "fig_split": str(fig_split),
                "fig_dt_pruning": str(fig_dt),
                "fig_mlp_loss": str(fig_mlp),
                "fig_calibration": str(fig_cal),
                "fig_val_comparison": str(fig_comp),
                "model_summary_csv": summary_res["paths"]["csv"],
                "model_summary_json": summary_res["paths"]["json"],
                "model_summary_md": summary_res["paths"]["md"],
            }

        elapsed = round(time.perf_counter() - t_start, 2)
        tracker.log_stage(
            "phase5_modeling_calibration",
            "COMPLETED",
            {"elapsed_sec": elapsed, "smoke": smoke, "n_val_models": len(val_comp_df), "artifacts": artifact_paths},
        )
        return {
            "run_id": tracker.run_id,
            "cv_df": cv_df,
            "val_df": val_comp_df,
            "cal_df": cal_df,
            "dt_pruning": dt_pruning,
            "nb_ablation": nb_ablation,
            "lr_coefs_df": lr_coefs_df,
            "summary": summary_res,
            "artifacts": artifact_paths,
        }
    except Exception as exc:
        tracker.log_stage("phase5_modeling_calibration", "FAILED", {"error": str(exc)})
        raise
    finally:
        tracker.close()


def main() -> None:
    """CLI entrypoint for Phase 4 & Phase 5 training runs.

    What: Parses --phase and --smoke arguments and dispatches the selected training stage.
    Why: Provides reproducible command-line execution for local and automated pipeline runs.
    Input: CLI args (--phase baselines|phase5, optional --smoke).
    Output: None (writes configured metrics, figures, histories, and logs).
    How: Uses argparse to call run_phase4_baselines() or run_phase5_modeling().
    """
    parser = argparse.ArgumentParser(description="Olist Late-Delivery Training Runner (Phase 4–5)")
    parser.add_argument(
        "--phase",
        choices=["baselines", "phase5"],
        default="phase5",
        help="Training stage to run: 'baselines' (Phase 4) or 'phase5' (5 families + calibration).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast subsampled smoke test (Phase 5 only) without appending to experiment_logs.csv.",
    )
    args = parser.parse_args()
    if args.phase == "baselines":
        run_phase4_baselines()
    elif args.phase == "phase5":
        run_phase5_modeling(smoke=args.smoke)


if __name__ == "__main__":
    main()
