"""Phase 5 unit & end-to-end smoke tests: 5 model families, imbalance strategies, OOF calibration, and model_summary."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.evaluate import compute_brier_score, compute_ece
from src.features import FEATURES
from src.model import MODEL_REGISTRY, build_model
from src.model.calibration import TemporalCalibratedClassifier, compare_calibration_methods
from src.model.decision_tree import compute_pruning_curves
from src.model.logistic_regression import extract_log_odds_coefficients
from src.model.mlp import (
    OlistTabularDataset,
    OlistTabularMLP,
    PyTorchMLPClassifier,
    load_and_verify_mlp_weights,
    save_mlp_training_history,
    save_mlp_weights,
    validate,
)
from src.model.naive_bayes import analyze_correlated_features_impact, build_cost_sample_weights
from src.preprocess import make_pipeline
from src.train import run_phase5_modeling
from src.utils import get_path, load_config

cfg = load_config()
TARGET_COL = cfg["data"]["target_column"]
PROCESSED_DIR = get_path(cfg["paths"]["processed_dir"])


def _synthetic_binary_data(n: int = 240, n_features: int = 8, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    logits = 1.4 * X[:, 0] - 0.9 * X[:, 1] - 1.6
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(int)
    if y.sum() < 15:
        y[:15] = 1
    cols = [
        "distance_km",
        "total_freight",
        "freight_per_km",
        "km_per_promised_day",
        "total_price",
        "promised_days",
        "seller_past_late_rate",
        "n_items",
    ][:n_features]
    return pd.DataFrame(X, columns=cols), y


def test_all_six_registered_models_build_cleanly() -> None:
    for name in MODEL_REGISTRY:
        est = build_model(name, cfg)
        assert est is not None


def test_naive_bayes_cost_weights_and_correlation_ablation() -> None:
    X, y = _synthetic_binary_data(n=200)
    sw = build_cost_sample_weights(y, pos_weight=5.0)
    assert sw.shape == y.shape
    assert np.all(sw[y == 1] == 5.0)
    assert np.all(sw[y == 0] == 1.0)

    gnb = build_model("naive_bayes", cfg)
    gnb.fit(X, y, sample_weight=sw)
    probs = gnb.predict_proba(X)
    assert probs.shape == (len(X), 2)
    assert not np.isnan(probs).any()

    ablation = analyze_correlated_features_impact(
        X.iloc[:150], y[:150], X.iloc[150:], y[150:], cfg=cfg, pos_weight=5.0
    )
    assert "train_spearman_correlations" in ablation
    assert ablation["reduced_n_features"] < ablation["full_n_features"]


@pytest.mark.parametrize("penalty", ["l2", "l1"])
def test_logistic_regression_l1_l2_and_log_odds_extraction(penalty: str) -> None:
    X, y = _synthetic_binary_data(n=200)
    lr = build_model("logistic_regression", cfg, penalty=penalty, C=0.5, class_weight={0: 1.0, 1: 5.0})
    lr.fit(X, y)
    probs = lr.predict_proba(X)
    assert probs.shape == (len(X), 2)
    assert not np.isnan(probs).any()

    coefs_df = extract_log_odds_coefficients(lr, feature_names=list(X.columns))
    assert list(coefs_df.columns) == ["feature", "coef_log_odds", "odds_ratio", "abs_coef", "direction"]
    assert len(coefs_df) == X.shape[1]
    assert np.allclose(coefs_df["odds_ratio"], np.exp(coefs_df["coef_log_odds"]))


@pytest.mark.parametrize("hidden_dims,es_split,pos_w", [((32, 16), "temporal", 1.0), ((32, 16, 8), "stratified", 5.0)])
def test_pytorch_mlp_clone_fit_predict_and_history_export(
    tmp_path: Path, hidden_dims: tuple[int, ...], es_split: str, pos_w: float
) -> None:
    X, y = _synthetic_binary_data(n=220)
    mlp = build_model(
        "mlp",
        cfg,
        hidden_dims=hidden_dims,
        max_epochs=4,
        patience=2,
        pos_weight=pos_w,
        early_stopping_split=es_split,
    )
    assert isinstance(mlp, PyTorchMLPClassifier)
    cloned = clone(mlp)
    cloned.fit(X, y)
    probs = cloned.predict_proba(X)
    assert probs.shape == (len(X), 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert 1 <= cloned.best_epoch_ <= 4

    csv_p, json_p = save_mlp_training_history(cloned, models_dir=tmp_path, metadata={"strategy": "test", "run_id": "r1"})
    assert csv_p.exists() and json_p.exists()
    hist = pd.read_csv(csv_p)
    assert {"epoch", "train_loss", "val_loss", "is_best_epoch"}.issubset(hist.columns)
    assert int(hist["is_best_epoch"].sum()) == 1

    # Verify Step 1 Dataset, Step 2 Module, Step 5 validate(), and Step 6 state_dict save/load parity
    ds = OlistTabularDataset(X.to_numpy(dtype=np.float32), y)
    assert len(ds) == len(X)
    x0, y0 = ds[0]
    assert x0.shape[0] == X.shape[1] and y0.ndim == 0
    assert isinstance(cloned.model_, OlistTabularMLP)

    from torch.utils.data import DataLoader
    import torch.nn as nn

    val_loss, val_metrics = validate(cloned.model_, DataLoader(ds, batch_size=64, shuffle=False), nn.BCEWithLogitsLoss(), cloned.device_)
    assert val_loss >= 0.0 and "pr_auc" in val_metrics

    pth_path = save_mlp_weights(cloned, tmp_path / "mlp_test.pth")
    assert pth_path.exists()
    reloaded, reloaded_p = load_and_verify_mlp_weights(
        weights_path=pth_path,
        input_dim=cloned.n_features_in_,
        hidden_dims=cloned.hidden_dims,
        dropout=cloned.dropout,
        use_batchnorm=cloned.use_batchnorm,
        X_sample=X.head(20),
        expected_probs=probs[:20, 1],
        device=cloned.device_,
    )
    assert isinstance(reloaded, OlistTabularMLP)
    assert np.allclose(reloaded_p, probs[:20, 1], atol=1e-5)


def test_decision_tree_pruning_curves_and_random_forest() -> None:
    X, y = _synthetic_binary_data(n=260)
    curves = compute_pruning_curves(
        X.iloc[:180], y[:180], X.iloc[180:], y[180:], cfg=cfg, depths=(2, 4, None), min_samples_leaf_pre=5, n_alpha_points=4
    )
    assert set(curves["depth_curve"]["criterion"]) == {"gini", "entropy"}
    assert len(curves["stage_comparison"]) == 3

    rf = build_model("random_forest", cfg, n_estimators=20, max_depth=6, class_weight={0: 1.0, 1: 5.0})
    rf.fit(X.iloc[:180], y[:180])
    p = rf.predict_proba(X.iloc[180:])[:, 1]
    assert p.shape == (80,) and not np.isnan(p).any()


def test_temporal_calibration_sigmoid_isotonic_and_joblib_roundtrip(tmp_path: Path) -> None:
    X, y = _synthetic_binary_data(n=300)
    base = build_model("logistic_regression", cfg, penalty="l2", C=1.0)

    res = compare_calibration_methods(
        base_pipeline=base,
        X_train=X.iloc[:220],
        y_train=y[:220],
        X_val=X.iloc[220:],
        y_val=y[220:],
        cfg=cfg,
        model_label="lr_test",
    )
    assert len(res["rows"]) == 3
    assert {r["calibration_method"] for r in res["rows"]} == {"uncalibrated", "sigmoid", "isotonic"}

    for method in ("sigmoid", "isotonic"):
        cal_model = res["models"][method]
        assert isinstance(cal_model, TemporalCalibratedClassifier)
        p_before = cal_model.predict_proba(X.iloc[220:])
        assert np.all((p_before >= 0.0) & (p_before <= 1.0))
        assert compute_brier_score(y[220:], p_before[:, 1]) >= 0.0
        assert 0.0 <= compute_ece(y[220:], p_before[:, 1], n_bins=10) <= 1.0

        dump_path = tmp_path / f"cal_{method}.joblib"
        joblib.dump(cal_model, dump_path)
        reloaded = joblib.load(dump_path)
        assert np.allclose(p_before, reloaded.predict_proba(X.iloc[220:]))


def test_phase5_end_to_end_smoke_pipeline_isolated(tmp_path: Path) -> None:
    if not (PROCESSED_DIR / "train.parquet").exists() or not (PROCESSED_DIR / "val.parquet").exists():
        pytest.skip("Processed train/val parquet not available.")

    cfg_tmp = copy.deepcopy(cfg)
    cfg_tmp["paths"]["logs_dir"] = str(tmp_path / "logs")
    cfg_tmp["paths"]["progress_dir"] = str(tmp_path / "progress")
    cfg_tmp["paths"]["docs_dir"] = str(tmp_path / "docs")

    out_dirs = {
        "metrics_dir": tmp_path / "metrics",
        "models_dir": tmp_path / "models",
        "predictions_dir": tmp_path / "predictions",
        "figures_dir": tmp_path / "figures" / "training",
    }
    res = run_phase5_modeling(cfg=cfg_tmp, save_artifacts=True, smoke=True, output_dirs=out_dirs)

    assert len(res["val_df"]) == 15  # 5 model families x 3 imbalance strategies
    assert set(res["val_df"]["model_family"]) == {
        "decision_tree",
        "naive_bayes",
        "logistic_regression",
        "mlp",
        "random_forest",
    }
    assert set(res["val_df"]["imbalance_strategy"]) == {"default", "cost_weighted", "smotenc"}
    assert len(res["cal_df"]) == 15  # 5 families x (uncalibrated, sigmoid, isotonic)

    expected_keys = [
        "cv_results_train_csv",
        "val_model_comparison_csv",
        "calibration_comparison_csv",
        "dt_pruning_depth_curve_csv",
        "dt_pruning_ccp_alpha_curve_csv",
        "dt_pruning_stages_csv",
        "lr_log_odds_coefficients_csv",
        "nb_correlation_ablation_json",
        "val_probabilities_parquet",
        "mlp_training_history_csv",
        "mlp_training_history_json",
        "mlp_best_weights_pth",
        "fig_split",
        "fig_dt_pruning",
        "fig_mlp_loss",
        "fig_calibration",
        "fig_val_comparison",
        "model_summary_csv",
        "model_summary_json",
        "model_summary_md",
    ]
    for key in expected_keys:
        path = Path(res["artifacts"][key])
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty artifact: {key} ({path})"

    # Ensure model summary files are written strictly to model_summary/, never metrics/
    for fname in ("model_summary.csv", "model_summary.json", "model_summary.md", "model_summary.txt"):
        assert not (out_dirs["metrics_dir"] / fname).exists()

    summary_payload = json.loads(Path(res["artifacts"]["model_summary_json"]).read_text(encoding="utf-8"))
    assert summary_payload["n_phase5_models"] == 15
