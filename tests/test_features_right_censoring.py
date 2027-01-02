"""Phase 3 tests: right-censoring seller history, multi-seller bottleneck, temporal splits, and preprocessor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTENC
from sklearn.linear_model import LogisticRegression

from src.features import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    seller_history,
)
from src.model.base import wrap_with_preprocessor
from src.preprocess import (
    DomainCleaner,
    build_preprocessor,
    get_make_pipeline_feature_names,
    make_pipeline,
)
from src.utils import get_path, load_config

cfg = load_config()
TARGET_COL = cfg["data"]["target_column"]
PROCESSED_DIR = get_path(cfg["paths"]["processed_dir"])


def _make_outcomes(rows: list[list[str]]) -> pd.DataFrame:
    df = pd.DataFrame(
        rows,
        columns=[
            "prediction_time",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    df = df.apply(lambda s: pd.to_datetime(s, format="mixed"))
    df["order_id"] = [f"o{i}" for i in range(len(df))]
    df["main_seller_id"] = "s"
    df[TARGET_COL] = (
        df["order_delivered_customer_date"].dt.normalize()
        > df["order_estimated_delivery_date"].dt.normalize()
    ).astype(int)
    return df


def _history_at(rows: list[list[str]], t: str) -> tuple[int, int]:
    df = _make_outcomes(rows + [[t, "2018-12-01", "2018-12-31"]])
    got = seller_history(df, target_col=TARGET_COL).iloc[-1]
    return int(got["n_known"]), int(got["n_late"])


def test_delivered_order_counts_only_after_delivery() -> None:
    rows = [["2018-01-01", "2018-01-05 12:00", "2018-01-10"]]
    assert _history_at(rows, "2018-01-05 11:00") == (0, 0)
    assert _history_at(rows, "2018-01-05 13:00") == (1, 0)


def test_overdue_undelivered_order_counts_as_late() -> None:
    rows = [["2018-01-01", "2018-01-20", "2018-01-10"]]
    assert _history_at(rows, "2018-01-10 15:00") == (0, 0)
    assert _history_at(rows, "2018-01-11 00:00") == (1, 1)


def test_on_promised_day_is_not_late() -> None:
    rows = [["2018-01-01", "2018-01-10 18:00", "2018-01-10"]]
    assert _history_at(rows, "2018-01-10 12:00") == (0, 0)


def test_current_order_never_counts_itself() -> None:
    df = _make_outcomes([["2018-01-09", "2018-01-05", "2018-01-10"]])
    got = seller_history(df, target_col=TARGET_COL).iloc[0]
    assert (int(got["n_known"]), int(got["n_late"])) == (0, 0)


def test_multi_seller_bottleneck_uses_max_past_late_rate() -> None:
    # Seller s1 has 1 known late order; s2 has 1 known on-time order; o2 has both s1 and s2
    outcomes = _make_outcomes([
        ["2018-01-01", "2018-01-15", "2018-01-05"],  # late (s1)
        ["2018-01-01", "2018-01-03", "2018-01-10"],  # on-time (s2)
        ["2018-01-20", "2018-01-25", "2018-01-30"],  # target order o2 (main_seller s2)
    ])
    outcomes.loc[0, "main_seller_id"] = "s1"
    outcomes.loc[1, "main_seller_id"] = "s2"
    outcomes.loc[2, "main_seller_id"] = "s2"
    pairs = pd.DataFrame({
        "order_id": ["o0", "o1", "o2", "o2"],
        "seller_id": ["s1", "s2", "s1", "s2"],
    })
    got = seller_history(outcomes, order_seller_pairs=pairs, target_col=TARGET_COL, prior=0.07, m=10.0)
    # o2 must inherit bottleneck seller s1: (1 + 10*0.07) / (1 + 10)
    expected_rate = (1.0 + 10.0 * 0.07) / 11.0
    assert np.isclose(got.loc[2, "seller_past_late_rate"], expected_rate)
    assert got.loc[2, "n_known"] == 1


def test_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    n = 300
    start = pd.Timestamp("2018-01-01") + pd.to_timedelta(rng.integers(0, 2000, n), unit="h")
    done = start + pd.to_timedelta(rng.integers(-24, 500, n), unit="h")
    due = start.normalize() + pd.to_timedelta(rng.integers(1, 15, n), unit="D")
    df = _make_outcomes(list(zip(start, done, due)))
    df["main_seller_id"] = rng.choice(["a", "b", "c"], n)
    got = seller_history(df, target_col=TARGET_COL)
    for i, row in df.iterrows():
        t = row["prediction_time"]
        other = df[(df["main_seller_id"] == row["main_seller_id"]) & (df.index != i)]
        ontime = (other[TARGET_COL] == 0) & (other["order_delivered_customer_date"] < t)
        late = (other[TARGET_COL] == 1) & (other["order_estimated_delivery_date"] < t.normalize())
        assert (int(got.loc[i, "n_known"]), int(got.loc[i, "n_late"])) == (
            int(ontime.sum() + late.sum()),
            int(late.sum()),
        )


@pytest.fixture(scope="module")
def splits() -> list[pd.DataFrame]:
    files = [PROCESSED_DIR / f"{n}.parquet" for n in ("train", "val", "test")]
    if not all(f.exists() for f in files):
        pytest.skip("Processed train/val/test.parquet not found; run `python -m src.features` first.")
    return [pd.read_parquet(f) for f in files]


def test_split_is_temporal_complete_and_contract_compliant(splits: list[pd.DataFrame]) -> None:
    train, val, test = splits
    assert train["prediction_time"].max() < val["prediction_time"].min()
    assert val["prediction_time"].max() < test["prediction_time"].min()
    assert sum(map(len, splits)) == cfg["data"]["expected_valid_delivered_orders"]
    assert pd.concat(splits)["order_id"].is_unique
    for part in splits:
        assert TARGET_COL in part.columns
        assert part[TARGET_COL].isin([0, 1]).all()
        assert part[TARGET_COL].notna().all()
    forbidden = set(cfg["data"]["forbidden_columns"]) | {
        "order_status",
        "order_estimated_delivery_date",
    }
    assert not (set(FEATURES) & forbidden)
    assert (PROCESSED_DIR / "seller_latest_stats.parquet").exists()


def test_build_preprocessor_handoff_contract_with_phase0_wrapper(splits: list[pd.DataFrame]) -> None:
    train, val, _ = splits
    sample = train.sample(4000, random_state=42)
    pre = build_preprocessor(NUMERIC_FEATURES + BINARY_FEATURES, CATEGORICAL_FEATURES, cfg)
    pipe = wrap_with_preprocessor(pre, LogisticRegression(max_iter=1000))
    pipe.fit(sample[FEATURES], sample[TARGET_COL])

    cleaner = pipe.named_steps["preprocessor"].named_steps["clean"]
    assert len(cleaner.top_) == cfg["features"]["top_categories"]

    unseen = val.head(50).copy()
    unseen["product_category"] = "unseen_category_xyz"
    unseen["seller_state"] = "ZZ"
    probs = pipe.predict_proba(unseen[FEATURES])
    assert probs.shape == (50, 2)
    assert not np.isnan(probs).any()

    matrix = pipe.named_steps["preprocessor"].transform(val[FEATURES])
    assert len(matrix) == len(val) and not np.isnan(np.asarray(matrix)).any()
    assert len(pipe.named_steps["preprocessor"].get_feature_names_out()) == matrix.shape[1]


def test_wrap_with_preprocessor_rejects_smotenc_after_onehot() -> None:
    pre = build_preprocessor(NUMERIC_FEATURES + BINARY_FEATURES, CATEGORICAL_FEATURES, cfg)
    with pytest.raises(ValueError, match="SMOTENC"):
        wrap_with_preprocessor(
            pre,
            LogisticRegression(max_iter=1000),
            sampler=SMOTENC(categorical_features=[0], random_state=42),
        )


def test_domain_cleaner_recomputes_derived_ratios_after_imputation(splits: list[pd.DataFrame]) -> None:
    train, _, _ = splits
    sample = train.head(500)[FEATURES].copy()
    cleaner = DomainCleaner(
        numeric_cols=NUMERIC_FEATURES,
        categorical_cols=CATEGORICAL_FEATURES,
        binary_cols=BINARY_FEATURES,
        top_categories=cfg["features"]["top_categories"],
    ).fit(sample)

    probe = sample.iloc[:3].copy().reset_index(drop=True)
    probe.loc[0, ["distance_km", "km_per_promised_day", "freight_per_km"]] = np.nan
    probe.loc[0, "distance_missing"] = 0
    probe.loc[1, ["total_weight_g", "density"]] = [0.0, 0.0]

    cleaned = cleaner.transform(probe)
    assert cleaned.loc[0, "distance_missing"] == 1
    assert np.isclose(
        cleaned.loc[0, "km_per_promised_day"],
        cleaned.loc[0, "distance_km"] / max(cleaned.loc[0, "promised_days"], 1.0),
    )
    assert np.isclose(
        cleaned.loc[0, "freight_per_km"],
        cleaned.loc[0, "total_freight"] / max(cleaned.loc[0, "distance_km"], 1.0),
    )
    assert cleaned.loc[1, "weight_missing"] == 1
    assert cleaned.loc[1, "total_weight_g"] > 0
    assert np.isclose(
        cleaned.loc[1, "density"],
        cleaned.loc[1, "total_weight_g"] / cleaned.loc[1, "volume_cm3"],
    )


@pytest.mark.parametrize("use_smote", [False, True])
def test_make_pipeline_fits_train_only_keeps_rows_and_readable_names(
    splits: list[pd.DataFrame], use_smote: bool
) -> None:
    train, val, _ = splits
    sample = train.sample(4000, random_state=42)
    pipe = make_pipeline(LogisticRegression(max_iter=1000), use_smote=use_smote, cfg=cfg)
    pipe.fit(sample[FEATURES], sample[TARGET_COL])
    unseen = val.head(50).copy()
    unseen["product_category"] = "unseen_category_xyz"
    probs = pipe.predict_proba(unseen[FEATURES])
    assert probs.shape == (50, 2)
    matrix = pipe[:-1].transform(val[FEATURES])
    assert len(matrix) == len(val) and not np.isnan(matrix.to_numpy()).any()

    names = get_make_pipeline_feature_names(pipe)
    assert len(names) == matrix.shape[1]
    assert "distance_km" in names
    assert "seller_past_late_rate" in names
    assert any(n.startswith("product_category_") for n in names)
    assert not any(n.startswith(("oh__x", "remainder__")) for n in names)
