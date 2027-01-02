"""Phase 7 unit & end-to-end smoke tests: 3-Layer Explainability (DT, LR, SHAP), FN/FP Error Cases & Regional Fairness."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.explain_fairness import (
    compute_regional_fairness,
    extract_error_cases_fn_fp,
    run_phase7_explain_fairness,
)
from src.model_summary import build_model_summary, compute_classification_diagnostics
from src.utils import get_path, load_config

cfg = load_config()
PROCESSED_DIR = get_path(cfg["paths"]["processed_dir"])
MODELS_DIR = get_path(cfg["paths"]["models_dir"])
METRICS_DIR = get_path(cfg["paths"]["metrics_dir"])
PREDS_DIR = get_path(cfg["paths"]["predictions_dir"])


def test_classification_diagnostics_valid_ranges() -> None:
    rng = np.random.default_rng(42)
    y = np.array([1] * 50 + [0] * 450)
    p = np.where(y == 1, rng.uniform(0.15, 0.70, size=500), rng.uniform(0.01, 0.25, size=500))
    diag = compute_classification_diagnostics(y, p, threshold=0.20)
    assert diag["log_loss"] > 0.0
    assert diag["brier_skill_score"] > 0.0
    assert 0.0 <= diag["hosmer_lemeshow_p"] <= 1.0
    assert 0.0 <= diag["ks_statistic"] <= 1.0
    assert diag["lift_top10_pct"] > 1.5
    assert -1.0 <= diag["mcc_at_threshold"] <= 1.0


def test_regional_fairness_and_error_cases_logic() -> None:
    preds = pd.DataFrame({
        "order_id": [f"o{i}" for i in range(12)],
        "prediction_time": pd.date_range("2018-07-01", periods=12, freq="D"),
        "seller_state": ["SP"] * 12,
        "customer_state": ["SP", "SP", "RJ", "RJ", "BA", "BA", "CE", "AM", "MG", "PR", "SP", "PE"],
        "customer_region": [
            "southeast", "southeast", "southeast", "southeast",
            "northeast", "northeast", "northeast", "north",
            "southeast", "south", "southeast", "northeast",
        ],
        "is_late": [1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1],
        "prob_late": [0.40, 0.35, 0.10, 0.05, 0.08, 0.32, 0.28, 0.07, 0.04, 0.03, 0.30, 0.12],
        "pred_late": [1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0],
        "threshold_used": [0.21] * 12,
        "unit_cost_5_1": [0.0, 1.0, 5.0, 0.0, 5.0, 0.0, 1.0, 5.0, 0.0, 0.0, 1.0, 5.0],
        "error_type": ["TP", "FP", "FN", "TN", "FN", "TP", "FP", "FN", "TN", "TN", "FP", "FN"],
    })
    feats = pd.DataFrame({
        "order_id": [f"o{i}" for i in range(12)],
        "distance_km": [100.0, 50.0, 350.0, 120.0, 1500.0, 1400.0, 2100.0, 2800.0, 500.0, 400.0, 30.0, 2200.0],
        "promised_days": [12, 18, 10, 20, 25, 22, 14, 30, 20, 18, 19, 13],
        "km_per_promised_day": [8.3, 2.8, 35.0, 6.0, 60.0, 63.6, 150.0, 93.3, 25.0, 22.2, 1.6, 169.2],
        "total_price": [100.0] * 12,
        "total_freight": [20.0] * 12,
        "total_weight_g": [500.0] * 12,
        "seller_past_orders": [1, 20, 15, 50, 2, 30, 40, 12, 10, 10, 25, 8],
        "seller_past_late_rate": [0.08, 0.15, 0.05, 0.03, 0.08, 0.12, 0.14, 0.06, 0.04, 0.04, 0.12, 0.09],
        "is_same_state": [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
        "product_category": ["bed_bath_table"] * 12,
        "payment_type": ["credit_card"] * 12,
    })

    fair_df, disp = compute_regional_fairness(preds, fn_cost=5.0, fp_cost=1.0)
    assert set(fair_df["group_scheme"]) == {"rq4_core_vs_remote", "macro_region_5"}
    rq4 = fair_df[fair_df["group_scheme"] == "rq4_core_vs_remote"].set_index("region_group")
    assert np.isclose(rq4.loc["Core_Hubs (SP, RJ)", "fnr"], 0.5)
    assert np.isclose(rq4.loc["Remote (North & Northeast)", "fnr"], 0.75)
    assert np.isclose(disp["delta_fnr_remote_minus_core"], 0.25)

    err_df, err_sum = extract_error_cases_fn_fp(feats, preds, n_fn=10, n_fp=10)
    assert set(err_df["error_type"]) == {"FN", "FP"}
    assert "root_cause_group" in err_df.columns
    assert not err_sum.empty


def test_phase7_end_to_end_smoke_isolated(tmp_path: Path) -> None:
    if not (MODELS_DIR / "champion_calibrated_pipeline.joblib").exists():
        pytest.skip("Phase 6 champion_calibrated_pipeline.joblib not available.")
    if not (PREDS_DIR / "test_predictions_latest.csv").exists():
        pytest.skip("Phase 6 test_predictions_latest.csv not available.")

    # Use a 250-row slice of test_predictions_latest.csv for fast smoke test
    sub_preds = pd.read_csv(PREDS_DIR / "test_predictions_latest.csv").head(250)
    sub_preds_path = tmp_path / "test_preds_sub.csv"
    sub_preds.to_csv(sub_preds_path, index=False)

    cfg_tmp = copy.deepcopy(cfg)
    cfg_tmp["paths"]["logs_dir"] = str(tmp_path / "logs")
    cfg_tmp["paths"]["progress_dir"] = str(tmp_path / "progress")
    cfg_tmp["paths"]["docs_dir"] = str(tmp_path / "docs")

    out_dirs = {
        "metrics_dir": tmp_path / "metrics",
        "predictions_dir": tmp_path / "predictions",
        "figures_dir": tmp_path / "figures" / "explainability",
    }
    res = run_phase7_explain_fairness(
        cfg=cfg_tmp,
        save_artifacts=True,
        smoke=True,
        output_dirs=out_dirs,
        test_preds_path=sub_preds_path,
    )

    required = [
        "dt_top3_rules_txt",
        "lr_top15_log_odds_csv",
        "shap_global_importance_csv",
        "error_cases_fn_fp_csv",
        "error_root_causes_summary_csv",
        "fairness_by_region_csv",
        "fairness_disparity_json",
        "fig_dt_top3",
        "fig_lr_top15",
        "fig_shap_global",
        "fig_shap_local",
        "fig_fairness",
    ]
    for key in required:
        p = Path(res["artifacts"][key])
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty Phase 7 artifact: {key}"


def test_model_summary_exports_canonical_three_files_in_model_summary_dir(tmp_path: Path) -> None:
    if not (METRICS_DIR / "val_model_comparison.csv").exists():
        pytest.skip("Phase 5 val_model_comparison.csv not available.")

    out_summary_dir = tmp_path / "model_summary"
    out_metrics_dir = tmp_path / "metrics"
    out_metrics_dir.mkdir(parents=True, exist_ok=True)
    # Copy minimal required CSVs into isolated metrics_dir so real reports/ is untouched
    for fname in (
        "val_model_comparison.csv",
        "baselines_val.csv",
        "calibration_comparison.csv",
        "cv_results_train.csv",
        "test_final_metrics.csv",
        "bootstrap_pvalues.csv",
        "threshold_cost_sensitivity.csv",
        "learning_curve.csv",
        "val_champion_selection.csv",
        "shap_global_importance.csv",
        "error_root_causes_summary.csv",
        "fairness_by_region.csv",
        "fairness_disparity_tests.json",
    ):
        src_p = METRICS_DIR / fname
        if src_p.exists():
            (out_metrics_dir / fname).write_bytes(src_p.read_bytes())

    res = build_model_summary(
        cfg=cfg,
        metrics_dir=out_metrics_dir,
        models_dir=MODELS_DIR,
        summary_dir=out_summary_dir,
        sync_docs=False,
    )
    for fname in ("model_summary.md", "model_summary.csv", "model_summary.json"):
        p = out_summary_dir / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing canonical summary file: {p}"
    assert Path(res["paths"]["run_md"]).exists()
    assert Path(res["paths"]["run_csv"]).exists()
    assert Path(res["paths"]["run_json"]).exists()
