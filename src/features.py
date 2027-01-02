"""Phase 3a: 5-group feature engineering, right-censoring-free seller history, and 70-15-15 split.

Run (after Phase 1 & 2): python -m src.features
"""

from __future__ import annotations

import unicodedata
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.data_integration import load_raw
from src.eda import assign_split
from src.tracking import RunTracker
from src.utils import ensure_dir, get_path, load_config, set_global_seeds

REGIONS: Dict[str, str] = {
    "north": "AC AP AM PA RO RR TO",
    "northeast": "AL BA CE MA PB PE PI RN SE",
    "central_west": "DF GO MT MS",
    "southeast": "ES MG RJ SP",
    "south": "PR RS SC",
}
STATE_REGION: Dict[str, str] = {
    state: region for region, states in REGIONS.items() for state in states.split()
}

NUMERIC_FEATURES = [
    "distance_km",
    "promised_days",
    "approval_delay_hours",
    "shipping_limit_days",
    "purchase_month",
    "purchase_dayofweek",
    "purchase_hour",
    "total_price",
    "total_freight",
    "freight_ratio",
    "total_weight_g",
    "volume_cm3",
    "density",
    "n_items",
    "n_sellers",
    "max_installments",
    "seller_past_orders",
    "seller_past_late_rate",
    "km_per_promised_day",
    "freight_per_km",
]
BINARY_FEATURES = [
    "is_same_state",
    "is_same_city",
    "is_weekend",
    "is_approved_at_missing",
    "distance_missing",
]
CATEGORICAL_FEATURES = [
    "product_category",
    "payment_type",
    "seller_region",
    "customer_region",
    "seller_state",
    "customer_state",
]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def normalize_city(s: pd.Series) -> pd.Series:
    """Normalize Brazilian city names by stripping diacritics and collapsing whitespace.

    What: Converts city names to lowercase ASCII strings without accents.
    Why: Avoids false mismatches between seller_city and customer_city (e.g. 'sao paulo' vs 'são paulo').
    Input: s (pd.Series) of city names.
    Output: pd.Series of normalized ASCII city strings.
    How: Applies NFKD Unicode normalization, ASCII encoding, lowercasing, and whitespace join.
    """

    def _clean(x: Any) -> str:
        text = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode()
        return " ".join(text.lower().split())

    return s.map(_clean, na_action="ignore")


def smooth_rate(n_late: np.ndarray | pd.Series, n_known: np.ndarray | pd.Series, prior: float, m: float):
    """Apply Bayesian/Laplace smoothing to seller historical late rate.

    What: Shrinks empirical seller late rate toward the Train global prior.
    Why: Stabilizes cold-start or low-volume sellers using smoothing strength m.
    Input: n_late, n_known, prior (Train mean late rate), m (smoothing parameter).
    Output: Smoothed late rate array/Series in [0, 1].
    How: Computes (n_late + m * prior) / (n_known + m).
    """
    return (n_late + m * prior) / (n_known + m)


def _expanding_counts_by_seller(
    seller_outcomes: pd.DataFrame,
    target_col: str = "is_late",
) -> pd.DataFrame:
    """Compute right-censoring-free (n_known, n_late) for each (order_id, seller_id) row."""
    delivered = seller_outcomes["order_delivered_customer_date"]
    overdue_at = seller_outcomes["order_estimated_delivery_date"].dt.normalize() + pd.Timedelta(days=1)
    late = seller_outcomes[target_col].to_numpy() == 1
    known_at = delivered.where(~late, overdue_at).to_numpy()
    t0 = seller_outcomes["prediction_time"].to_numpy()

    n_known = np.zeros(len(seller_outcomes), dtype="int64")
    n_late = np.zeros(len(seller_outcomes), dtype="int64")
    for idx in seller_outcomes.groupby("seller_id", sort=False).indices.values():
        order = idx[np.argsort(known_at[idx], kind="stable")]
        times = known_at[order]
        ontime_t = times[~late[order]]
        late_t = times[late[order]]
        ontime = np.searchsorted(ontime_t, t0[idx], side="left")
        overdue = np.searchsorted(late_t, t0[idx], side="right")
        n_known[idx] = ontime + overdue
        n_late[idx] = overdue

    # Never count the current order itself (even if data contains delivered < approved anomalies)
    self_known = np.where(late, known_at <= t0, known_at < t0)
    n_known -= self_known
    n_late -= self_known & late
    return pd.DataFrame(
        {"n_known": n_known, "n_late": n_late},
        index=seller_outcomes.index,
    )


def seller_history(
    outcomes: pd.DataFrame,
    order_seller_pairs: pd.DataFrame | None = None,
    target_col: str = "is_late",
    prior: float = 0.0,
    m: float = 10.0,
) -> pd.DataFrame:
    """Compute de-biased expanding seller history at T0 with multi-seller bottleneck aggregation.

    What: Counts prior orders of each seller whose outcome is guaranteed known at T0.
    Why: Eliminates right-censoring leakage and applies max(seller_past_late_rate) for multi-seller orders.
    Input: outcomes (DataFrame), optional order_seller_pairs (DataFrame), target_col (str), prior (float), m (float).
    Output: pd.DataFrame aligned to outcomes.index with ['n_known', 'n_late', 'seller_past_late_rate'].
    How: Counts on-time orders if delivered < T0 and late orders if calendar(T0) > promised_date, then takes bottleneck max rate.
    """
    if order_seller_pairs is None:
        df = outcomes.copy()
        df["seller_id"] = df["main_seller_id"]
        counts = _expanding_counts_by_seller(df, target_col=target_col)
        counts["seller_past_late_rate"] = smooth_rate(
            counts["n_late"], counts["n_known"], prior, m
        )
        return counts

    pairs = order_seller_pairs[["order_id", "seller_id"]].drop_duplicates()
    seller_outcomes = pairs.merge(outcomes, on="order_id", how="inner")
    counts = _expanding_counts_by_seller(seller_outcomes, target_col=target_col)
    seller_outcomes = seller_outcomes.assign(
        n_known=counts["n_known"].to_numpy(),
        n_late=counts["n_late"].to_numpy(),
    )
    seller_outcomes["seller_past_late_rate"] = smooth_rate(
        seller_outcomes["n_late"], seller_outcomes["n_known"], prior, m
    )
    seller_outcomes["is_main"] = (
        seller_outcomes["seller_id"] == seller_outcomes["main_seller_id"]
    ).astype("int8")

    # Bottleneck principle: pick the seller with highest smoothed late rate (tie-break: more known orders, main seller)
    bottleneck = (
        seller_outcomes.sort_values(
            ["order_id", "seller_past_late_rate", "n_known", "is_main", "seller_id"],
            ascending=[True, False, False, False, True],
        )
        .drop_duplicates("order_id")
        .set_index("order_id")
    )
    aligned = bottleneck.reindex(outcomes["order_id"])
    return pd.DataFrame(
        {
            "n_known": aligned["n_known"].to_numpy(dtype="int64"),
            "n_late": aligned["n_late"].to_numpy(dtype="int64"),
            "seller_past_late_rate": aligned["seller_past_late_rate"].to_numpy(dtype="float64"),
        },
        index=outcomes.index,
    )


def add_features(master: pd.DataFrame, raw: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Engineer spatial, temporal, physical/economic, and interaction features from master_orders.

    What: Builds 4 of the 5 feature groups (spatial, temporal, physical/economic, interaction).
    Why: Captures domain logistics signals prior to Train-only preprocessing.
    Input: master (DataFrame from Phase 1), raw (Dict[str, DataFrame]).
    Output: pd.DataFrame enriched with engineered feature columns.
    How: Joins customer/seller city, maps 5 Brazilian macro-regions, extracts purchase calendar features, and computes ratios.
    """
    df = master.rename(
        columns={"estimated_days": "promised_days", "total_volume_cm3": "volume_cm3"}
    ).copy()
    cities = raw["orders"][["order_id", "customer_id"]].merge(
        raw["customers"][["customer_id", "customer_city"]], on="customer_id", validate="m:1"
    )
    df = df.merge(cities[["order_id", "customer_city"]], on="order_id", how="left", validate="1:1")
    df = df.merge(
        raw["sellers"][["seller_id", "seller_city"]].rename(
            columns={"seller_id": "main_seller_id"}
        ),
        on="main_seller_id",
        how="left",
        validate="m:1",
    )

    df["is_same_state"] = (df["seller_state"] == df["customer_state"]).astype("int8")
    df["is_same_city"] = (
        (normalize_city(df["seller_city"]) == normalize_city(df["customer_city"]))
        & (df["is_same_state"] == 1)
    ).astype("int8")
    df["seller_region"] = df["seller_state"].map(STATE_REGION)
    df["customer_region"] = df["customer_state"].map(STATE_REGION)

    bought = df["order_purchase_timestamp"]
    df["purchase_month"] = bought.dt.month.astype("int8")
    df["purchase_dayofweek"] = bought.dt.dayofweek.astype("int8")
    df["purchase_hour"] = bought.dt.hour.astype("int8")
    df["is_weekend"] = (bought.dt.dayofweek >= 5).astype("int8")

    df["freight_ratio"] = df["total_freight"] / (df["total_price"] + df["total_freight"])
    df["density"] = df["total_weight_g"] / df["volume_cm3"].where(df["volume_cm3"] > 0)
    df["km_per_promised_day"] = df["distance_km"] / df["promised_days"].clip(lower=1)
    df["freight_per_km"] = df["total_freight"] / df["distance_km"].clip(lower=1)
    return df.drop(columns=["customer_city", "seller_city"])


def add_seller_features(
    df: pd.DataFrame,
    outcomes: pd.DataFrame,
    prior: float,
    m: float,
    order_seller_pairs: pd.DataFrame | None = None,
    target_col: str = "is_late",
) -> pd.DataFrame:
    """Attach right-censoring-free seller_past_orders and seller_past_late_rate to orders.

    What: Merges expanding seller history features onto the feature DataFrame.
    Why: Supplies historical seller reliability at T0 without future leakage.
    Input: df (DataFrame), outcomes (DataFrame), prior (float), m (float), optional order_seller_pairs, target_col.
    Output: pd.DataFrame with seller_past_orders and seller_past_late_rate columns.
    How: Calls seller_history() and joins on order_id.
    """
    hist = seller_history(
        outcomes,
        order_seller_pairs=order_seller_pairs,
        target_col=target_col,
        prior=prior,
        m=m,
    )
    hist["order_id"] = outcomes["order_id"].to_numpy()
    out = df.merge(
        hist[["order_id", "n_known", "seller_past_late_rate"]],
        on="order_id",
        how="left",
        validate="1:1",
    )
    out["seller_past_orders"] = out["n_known"]
    return out.drop(columns=["n_known"])


def latest_seller_stats(
    outcomes: pd.DataFrame,
    prior: float,
    m: float,
    order_seller_pairs: pd.DataFrame | None = None,
    target_col: str = "is_late",
) -> pd.DataFrame:
    """Build end-of-dataset seller lookup table strictly for offline Streamlit demo use.

    What: Aggregates full-dataset order counts and smoothed late rates per seller_id.
    Why: Powers Phase 8 Streamlit demo inference (with cold-start fallback to Train prior).
    Input: outcomes (DataFrame), prior (float), m (float), optional order_seller_pairs, target_col.
    Output: pd.DataFrame keyed by seller_id with seller_past_orders, seller_past_late_rate, prior, as_of.
    How: Groups all delivered orders by seller_id and computes Bayesian smoothed late rate.
    """
    if order_seller_pairs is None:
        seller_outcomes = outcomes.rename(columns={"main_seller_id": "seller_id"})
    else:
        seller_outcomes = order_seller_pairs[["order_id", "seller_id"]].drop_duplicates().merge(
            outcomes[["order_id", "order_delivered_customer_date", target_col]],
            on="order_id",
            how="inner",
        )

    stats = (
        seller_outcomes.groupby("seller_id")[target_col]
        .agg(n_known="size", n_late="sum")
        .reset_index()
    )
    stats["seller_past_orders"] = stats["n_known"]
    stats["seller_past_late_rate"] = smooth_rate(stats["n_late"], stats["n_known"], prior, m)
    stats["prior"] = prior
    stats["smoothing_m"] = m
    stats["as_of"] = outcomes["order_delivered_customer_date"].max()
    return stats


def main() -> None:
    """Run Phase 3a feature engineering and write train/val/test.parquet and seller_latest_stats.parquet.

    What: Computes all 5 feature groups, applies locked 70-15-15 split, and exports Parquet files.
    Why: Produces the Data Contract Freeze artifacts for Phase 4–8 modeling and demo.
    Input: None (reads config.yaml and data/interim/*).
    Output: None (writes data/processed/{train,val,test,seller_latest_stats}.parquet).
    How: Computes Train-only prior, engineers features, verifies zero leakage, and logs via RunTracker.
    """
    cfg = load_config()
    set_global_seeds(cfg["project"]["random_state"])
    tracker = RunTracker(cfg)
    tracker.log_stage("phase3a_feature_engineering", "STARTED")

    try:
        train_end_date = cfg["split"]["train_end_date"]
        val_end_date = cfg["split"]["val_end_date"]
        if not train_end_date or not val_end_date:
            raise ValueError("split.train_end_date / val_end_date are null; run Phase 2 `python -m src.eda` first.")

        target_col = cfg["data"]["target_column"]
        meta_cols = ["order_id", "main_seller_id", "prediction_time", target_col]
        interim_dir = get_path(cfg["paths"]["interim_dir"])
        processed_dir = ensure_dir(cfg["paths"]["processed_dir"])

        master = pd.read_parquet(interim_dir / "master_orders.parquet")
        outcomes = pd.read_parquet(interim_dir / "order_outcomes.parquet")
        pairs_path = interim_dir / "order_seller_pairs.parquet"
        order_seller_pairs = pd.read_parquet(pairs_path) if pairs_path.exists() else None

        split = assign_split(master["prediction_time"], train_end_date, val_end_date)
        m = float(cfg["features"]["seller_smoothing_m"])
        prior = float(master.loc[split == "train", target_col].mean())

        df = add_features(master, load_raw(cfg))
        df = add_seller_features(
            df,
            outcomes,
            prior=prior,
            m=m,
            order_seller_pairs=order_seller_pairs,
            target_col=target_col,
        )

        forbidden = set(cfg["data"]["forbidden_columns"]) | {
            "order_status",
            "order_estimated_delivery_date",
        }
        assert not (set(FEATURES) & forbidden), "Forbidden column detected in FEATURES!"
        assert len(df) == len(master) and df["order_id"].is_unique

        shapes = {}
        for name in ("train", "val", "test"):
            part = df.loc[split == name, meta_cols + FEATURES].sort_values(
                ["prediction_time", "order_id"]
            )
            part.to_parquet(processed_dir / f"{name}.parquet", index=False)
            shapes[name] = list(part.shape)
            print(f"{name}: {part.shape}, late_rate={part[target_col].mean():.2%}")

        latest_seller_stats(
            outcomes,
            prior=prior,
            m=m,
            order_seller_pairs=order_seller_pairs,
            target_col=target_col,
        ).to_parquet(processed_dir / "seller_latest_stats.parquet", index=False)

        tracker.log_stage(
            "phase3a_feature_engineering",
            "COMPLETED",
            {"prior_train": round(prior, 6), "smoothing_m": m, "shapes": shapes},
        )
        print(f"prior (train) = {prior:.4f} | m = {m}")
    except Exception as exc:
        tracker.log_stage("phase3a_feature_engineering", "FAILED", {"error": str(exc)})
        raise
    finally:
        tracker.close()


if __name__ == "__main__":
    main()
