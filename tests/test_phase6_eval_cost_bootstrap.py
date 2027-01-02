"""Phase 6 unit & end-to-end smoke tests: Cost threshold sweep, sensitivity, Paired Bootstrap, Holm–Bonferroni & Champion joblib."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.evaluate import (
    _prepare_sorted_ap_index,
    _weighted_average_precision_from_sorted,
    apply_holm_bonferroni,
    compute_bayes_threshold,
    paired_bootstrap_test,
    run_cost_sensitivity_analysis,
    run_phase6_evaluation,
    sweep_cost_thresholds,
)
from src.model import build_model
from src.model.calibration import CVOOFCalibratedClassifier, ChampionPipeline
from src.utils import get_path, load_config

cfg = load_config()
PROCESSED_DIR = get_path(cfg["paths"]["processed_dir"])
METRICS_DIR = get_path(cfg["paths"]["metrics_dir"])


def test_bayes_threshold_and_cost_sensitivity_exactness() -> None:
    assert np.isclose(compute_bayes_threshold(3.0, 1.0), 0.25)
    assert np.isclose(compute_bayes_threshold(5.0, 1.0), 1.0 / 6.0)
    assert np.isclose(compute_bayes_threshold(10.0, 1.0), 1.0 / 11.0)

    rng = np.random.default_rng(42)
    y = np.array([1] * 40 + [0] * 360)
    p = np.where(y == 1, rng.uniform(0.18, 0.70, size=len(y)), rng.uniform(0.01, 0.22, size=len(y)))

    grid_df, best = sweep_cost_thresholds(y, p, fn_cost=5.0, fp_cost=1.0, start=0.01, stop=0.95, step=0.01)
    assert len(grid_df) == 95
    assert best["cost_at_optimal_t"] <= best["no_intervention_cost"]
    assert best["cost_at_optimal_t"] == float(grid_df["total_cost"].min())

    sens_df, grids = run_cost_sensitivity_analysis(y, p, cfg)
    assert list(sens_df["ratio_label"]) == ["3:1", "5:1", "10:1"]
    assert set(grids.keys()) == {"3:1", "5:1", "10:1"}
    # Higher FN penalty should push optimal threshold lower or equal
    t3 = float(sens_df.loc[sens_df["ratio_label"] == "3:1", "optimal_threshold"].iloc[0])
    t10 = float(sens_df.loc[sens_df["ratio_label"] == "10:1", "optimal_threshold"].iloc[0])
    assert t10 <= t3 + 0.05


def test_fast_weighted_ap_matches_exact_sklearn_resampling_with_ties() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=300)
    # Include deliberate score ties to test tie-handling equivalence
    p = np.round(rng.uniform(0.0, 1.0, size=300), 1)
    order, y_s, ends = _prepare_sorted_ap_index(y, p)

    for _ in range(15):
        idx = rng.integers(0, len(y), size=len(y))
        exact_ap = float(average_precision_score(y[idx], p[idx]))
        w = np.bincount(idx, minlength=len(y)).astype(np.float64)
        fast_ap = _weighted_average_precision_from_sorted(y_s, ends, w[order])
        assert np.isclose(fast_ap, exact_ap, atol=1e-12)


def test_holm_bonferroni_exact_step_down() -> None:
    # m = 4: sorted [0.002, 0.015, 0.04, 0.20]
    # adjusted sorted: [0.008, 0.045, 0.080, 0.20]
    raw = [0.04, 0.002, 0.20, 0.015]
    adj = apply_holm_bonferroni(raw)
    assert np.allclose(adj, [0.08, 0.008, 0.20, 0.045], atol=1e-12)


def test_paired_bootstrap_detects_real_gain_and_null_equivalence() -> None:
    rng = np.random.default_rng(42)
    n = 600
    y = np.array([1] * 60 + [0] * (n - 60))
    p_strong = np.where(y == 1, rng.uniform(0.25, 0.85, size=n), rng.uniform(0.01, 0.22, size=n))
    p_weak = rng.uniform(0.0, 1.0, size=n)

    res_sig = paired_bootstrap_test(
        y, p_strong, p_weak, threshold_a=0.20, threshold_b=0.50, n_bootstrap=400, alpha=0.01, seed=42
    )
    assert res_sig["obs_delta_pr_auc"] > 0.3
    assert res_sig["p_value_pr_auc_raw"] < 0.01
    assert res_sig["obs_delta_cost"] < 0.0
    assert res_sig["p_value_cost_raw"] < 0.01

    res_null = paired_bootstrap_test(
        y, p_strong, p_strong, threshold_a=0.20, threshold_b=0.20, n_bootstrap=200, alpha=0.01, seed=42
    )
    assert res_null["obs_delta_pr_auc"] == 0.0
    assert res_null["obs_delta_cost"] == 0.0
    assert res_null["p_value_pr_auc_raw"] >= 0.99


def test_cv_oof_calibrator_and_champion_pipeline_offline_joblib(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(240, 5)), columns=[f"f{i}" for i in range(5)])
    y = (X["f0"] - 0.8 * X["f1"] + rng.normal(scale=0.5, size=240) > 1.0).astype(int).to_numpy()
    if y.sum() < 20:
        y[:20] = 1

    base_lr = build_model("logistic_regression", cfg, penalty="l2", C=1.0)
    cal = CVOOFCalibratedClassifier(base_estimator=base_lr, method="sigmoid", n_splits=3, random_state=42)
    cal.fit(X, y)

    champ = ChampionPipeline(
        estimator=cal,
        threshold=0.20,
        model_family="logistic_regression",
        imbalance_strategy="default",
        calibration_method="oof_5fold_sigmoid",
        feature_names=list(X.columns),
        run_id="test_r1",
    )
    p_orig = champ.predict_proba(X)
    y_orig = champ.predict(X)
    tiers = champ.predict_risk_tier(X)
    assert set(tiers).issubset({"GREEN", "YELLOW", "RED"})
    assert np.array_equal(y_orig, (p_orig[:, 1] >= 0.20).astype(int))

    out_joblib = tmp_path / "champion_calibrated_pipeline.joblib"
    joblib.dump(champ, out_joblib, compress=3)
    reloaded = joblib.load(out_joblib)
    assert np.allclose(p_orig, reloaded.predict_proba(X), atol=1e-12)
    assert np.array_equal(y_orig, reloaded.predict(X))


def test_phase6_end_to_end_smoke_isolated(tmp_path: Path) -> None:
    if not all((PROCESSED_DIR / f"{s}.parquet").exists() for s in ("train", "val", "test")):
        pytest.skip("Processed train/val/test parquet not available.")
    if not (METRICS_DIR / "val_model_comparison.csv").exists():
        pytest.skip("Phase 5 val_model_comparison.csv not available.")

    cfg_tmp = copy.deepcopy(cfg)
    cfg_tmp["paths"]["logs_dir"] = str(tmp_path / "logs")
    cfg_tmp["paths"]["progress_dir"] = str(tmp_path / "progress")
    cfg_tmp["paths"]["docs_dir"] = str(tmp_path / "docs")

    out_dirs = {
        "metrics_dir": tmp_path / "metrics",
        "models_dir": tmp_path / "models",
        "predictions_dir": tmp_path / "predictions",
        "figures_dir": tmp_path / "figures" / "evaluation",
    }
    res = run_phase6_evaluation(cfg=cfg_tmp, save_artifacts=True, smoke=True, output_dirs=out_dirs)

    required_keys = [
        "val_champion_selection_csv",
        "threshold_cost_sensitivity_csv",
        "threshold_grid_val_5_1_csv",
        "learning_curve_csv",
        "test_final_metrics_csv",
        "bootstrap_pvalues_csv",
        "test_predictions_latest_csv",
        "champion_joblib",
        "training_metadata_json",
        "fig_pr_curve",
        "fig_roc_curve",
        "fig_cost_threshold",
        "fig_learning_curve",
        "fig_bootstrap_ci",
    ]
    for key in required_keys:
        path = Path(res["artifacts"][key])
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty Phase 6 artifact: {key}"

    meta = json.loads(Path(res["artifacts"]["training_metadata_json"]).read_text(encoding="utf-8"))
    assert meta["optimal_threshold"] == res["optimal_threshold"]
    assert 0.01 <= meta["optimal_threshold"] <= 0.95

    boot_df = pd.read_csv(res["artifacts"]["bootstrap_pvalues_csv"])
    assert {"p_value_pr_auc_holm", "p_value_cost_holm", "ci_pr_auc_low", "ci_cost_high"}.issubset(boot_df.columns)
    assert len(boot_df) >= 2
