"""Phase 4 unit & integration tests: Baseline 0 (Rule-Based), Baseline 1 (Raw CART), and metrics/cost."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluate import compute_total_cost, evaluate_binary_predictions
from src.features import FEATURES
from src.model import build_model
from src.model.decision_tree import inspect_tree_complexity
from src.model.rule_baseline import RuleBasedBaseline
from src.preprocess import make_pipeline
from src.utils import get_path, load_config

cfg = load_config()
TARGET_COL = cfg["data"]["target_column"]
PROCESSED_DIR = get_path(cfg["paths"]["processed_dir"])
METRICS_DIR = get_path(cfg["paths"]["metrics_dir"])


def _synthetic_rule_df() -> pd.DataFrame:
    return pd.DataFrame({
        "km_per_promised_day": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0],
        "promised_days": [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0],
    })


def test_rule_baseline_fits_train_only_quantiles_and_predicts_binary() -> None:
    df_train = _synthetic_rule_df()
    y_train = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])

    model = build_model("rule_baseline", cfg)
    assert isinstance(model, RuleBasedBaseline)
    assert np.isclose(model.km_per_day_quantile, cfg["models"]["rule_baseline"]["km_per_day_quantile"])
    assert np.isclose(
        model.min_promised_days_quantile,
        cfg["models"]["rule_baseline"]["min_promised_days_quantile"],
    )

    model.fit(df_train, y_train)
    assert np.isclose(model.km_per_day_threshold_, np.quantile(df_train["km_per_promised_day"], 0.90))
    assert np.isclose(model.min_promised_days_threshold_, np.quantile(df_train["promised_days"], 0.10))

    # Row 0: promised_days=5 < P10 (~9.5) -> trigger
    # Row 9: km_per_promised_day=100 > P90 (~91.0) -> trigger
    # Middle rows -> not triggered
    probs = model.predict_proba(df_train)
    preds = model.predict(df_train)
    assert probs.shape == (10, 2)
    assert set(np.unique(probs)).issubset({0.0, 1.0})
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.array_equal(preds, np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1]))
    assert "IF (km_per_promised_day >" in model.get_rule_description()


def test_rule_baseline_handles_missing_values_safely() -> None:
    df_train = _synthetic_rule_df()
    model = build_model("rule_baseline", cfg).fit(df_train)

    df_probe = pd.DataFrame({
        "km_per_promised_day": [np.nan, np.nan, 120.0],
        "promised_days": [25.0, 2.0, np.nan],
    })
    preds = model.predict(df_probe)
    probs = model.predict_proba(df_probe)
    assert not np.isnan(probs).any()
    # Row 0: NaN km + normal promised_days -> 0
    # Row 1: NaN km + very short promised_days -> 1
    # Row 2: very high km + NaN promised_days -> 1
    assert np.array_equal(preds, np.array([0, 1, 1]))


def test_rule_baseline_rejects_invalid_inputs() -> None:
    model = build_model("rule_baseline", cfg)
    with pytest.raises(TypeError, match="DataFrame"):
        model.fit(np.zeros((5, 2)))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing required columns"):
        model.fit(pd.DataFrame({"wrong_col": [1.0, 2.0]}))


def test_raw_cart_builder_reads_config_and_supports_overrides() -> None:
    cart = build_model("decision_tree", cfg)
    assert cart.criterion == cfg["models"]["decision_tree"]["criterion"]
    assert cart.max_depth == cfg["models"]["decision_tree"]["max_depth"]
    assert cart.min_samples_leaf == cfg["models"]["decision_tree"]["min_samples_leaf"]
    assert cart.ccp_alpha == cfg["models"]["decision_tree"]["ccp_alpha"]
    assert cart.random_state == cfg["project"]["random_state"]

    pruned = build_model("decision_tree", cfg, max_depth=6, min_samples_leaf=20, ccp_alpha=0.001)
    assert pruned.max_depth == 6
    assert pruned.min_samples_leaf == 20
    assert np.isclose(pruned.ccp_alpha, 0.001)


def test_evaluate_binary_predictions_and_total_cost_exactness() -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    # Threshold 0.5 -> y_pred = [1, 0, 0, 1, 0, 0, 0, 0]
    # TP=1, FN=2, FP=1, TN=4 -> Total cost (5:1) = 5*2 + 1*1 = 11.0
    y_prob = np.array([0.9, 0.4, 0.2, 0.6, 0.1, 0.1, 0.05, 0.05])
    y_pred = (y_prob >= 0.5).astype(int)

    assert compute_total_cost(y_true, y_pred, fn_cost=5.0, fp_cost=1.0) == 11.0
    metrics = evaluate_binary_predictions(y_true, y_prob, threshold=0.5, fn_cost=5.0, fp_cost=1.0)
    assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (1, 1, 4, 2)
    assert metrics["total_cost"] == 11.0
    assert np.isclose(metrics["precision"], 0.5)
    assert np.isclose(metrics["recall"], 1.0 / 3.0)
    assert np.isclose(metrics["f1"], 0.4)
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_raw_cart_in_make_pipeline_overfits_on_real_sample() -> None:
    train_path = PROCESSED_DIR / "train.parquet"
    val_path = PROCESSED_DIR / "val.parquet"
    if not train_path.exists() or not val_path.exists():
        pytest.skip("Processed train/val parquet not available.")

    train = pd.read_parquet(train_path).sample(4000, random_state=42)
    val = pd.read_parquet(val_path).sample(2000, random_state=42)

    pipe = make_pipeline(model=build_model("decision_tree", cfg), use_smote=False, cfg=cfg)
    pipe.fit(train[FEATURES], train[TARGET_COL])

    complexity = inspect_tree_complexity(pipe)
    assert complexity["tree_depth"] > 10
    assert complexity["n_leaves"] > 50

    train_m = evaluate_binary_predictions(
        train[TARGET_COL], pipe.predict_proba(train[FEATURES])[:, 1], threshold=0.5
    )
    val_m = evaluate_binary_predictions(
        val[TARGET_COL], pipe.predict_proba(val[FEATURES])[:, 1], threshold=0.5
    )
    assert train_m["f1"] > 0.95
    assert train_m["f1"] - val_m["f1"] > 0.50


def test_baselines_val_csv_contract() -> None:
    csv_path = METRICS_DIR / "baselines_val.csv"
    if not csv_path.exists():
        pytest.skip("baselines_val.csv not generated yet; run `python -m src.train --phase baselines`.")

    df = pd.read_csv(csv_path)
    required_cols = {
        "model_id",
        "model_name",
        "split",
        "threshold",
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "tp",
        "fp",
        "tn",
        "fn",
        "total_cost",
        "run_id",
    }
    assert required_cols.issubset(df.columns)
    assert set(df["model_id"]) == {"rule_baseline", "decision_tree_raw"}
    assert (df["split"] == "val").all()
    assert np.allclose(df["threshold"], 0.5)
    assert np.allclose(df["total_cost"], 5.0 * df["fn"] + 1.0 * df["fp"])
    assert df["run_id"].notna().all()
