"""Phase 1: Integrate 8 Olist relational tables at order grain with Tier-1 leakage prevention.

Prediction anchor T0 = order_approved_at (fallback: order_purchase_timestamp).
Run: python -m src.data_integration
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.tracking import RunTracker
from src.utils import ensure_dir, get_path, haversine_km, load_config, set_global_seeds

DATE_COLS: Dict[str, list[str]] = {
    "orders": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "order_items": ["shipping_limit_date"],
}

INTEGRATED_TABLES: Tuple[str, ...] = (
    "orders",
    "customers",
    "geolocation",
    "order_items",
    "order_payments",
    "products",
    "sellers",
    "category_translation",
)


def normalize_zip(df: pd.DataFrame) -> pd.DataFrame:
    """Zero-pad Brazilian zip_code_prefix columns to 5 characters.

    What: Ensures all *_zip_code_prefix columns retain leading zeros as 5-char strings.
    Why: Prevents losing leading zeros (e.g. São Paulo '01xxx') during CSV parsing or joins.
    Input: df (pd.DataFrame) containing zero or more *_zip_code_prefix columns.
    Output: pd.DataFrame with normalized 5-character string zip prefixes.
    How: Converts non-null values to stripped strings and applies .str.zfill(5).
    """
    out = df.copy()
    for col in [c for c in out.columns if c.endswith("zip_code_prefix")]:
        mask = out[col].notna()
        out.loc[mask, col] = (
            out.loc[mask, col]
            .astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
            .str.zfill(5)
        )
    return out


def load_raw(cfg: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """Load the 8 integrated raw Olist CSV tables (excluding reviews).

    What: Reads the 8 relational Olist datasets configured in config.yaml.
    Why: Centralizes UTF-8 BOM handling, zip string typing, and date parsing while excluding reviews.
    Input: cfg (dict) loaded from config.yaml.
    Output: Dict[str, pd.DataFrame] keyed by table name in INTEGRATED_TABLES.
    How: Uses get_path(cfg['paths']['raw_dir']), encoding='utf-8-sig', and dtype=str for zip columns.
    """
    raw_dir = get_path(cfg["paths"]["raw_dir"])
    raw_files: Dict[str, str] = cfg["data"]["raw_files"]
    zip_cols = set(cfg["data"].get("zip_code_columns", {}).values())
    encoding = cfg["data"].get("csv_encoding", "utf-8-sig")

    missing = [raw_files[k] for k in INTEGRATED_TABLES if not (raw_dir / raw_files[k]).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required raw CSV files in {raw_dir}: {missing}")

    tables: Dict[str, pd.DataFrame] = {}
    for key in INTEGRATED_TABLES:
        fpath = raw_dir / raw_files[key]
        dtype_map = {c: str for c in zip_cols}
        df = pd.read_csv(
            fpath,
            parse_dates=DATE_COLS.get(key, []),
            dtype=dtype_map,
            encoding=encoding,
        )
        tables[key] = normalize_zip(df)
    return tables


def prepare_orders(orders: pd.DataFrame, target_col: str = "is_late") -> pd.DataFrame:
    """Filter valid delivered orders, define prediction anchor T0, and compute binary label.

    What: Keeps delivered orders with non-null delivery date, sets T0, and labels late orders.
    Why: Establishes the exact observation grain (96,470 orders) and calendar-date late target.
    Input: orders (pd.DataFrame), target_col (str, default 'is_late').
    Output: pd.DataFrame with is_approved_at_missing, prediction_time, and target_col.
    How: Imputes missing order_approved_at with order_purchase_timestamp and compares normalized dates.
    """
    df = orders[orders["order_status"] == "delivered"].copy()
    df = df.dropna(subset=["order_delivered_customer_date"]).copy()
    df["is_approved_at_missing"] = df["order_approved_at"].isna().astype("int8")
    df["prediction_time"] = df["order_approved_at"].fillna(df["order_purchase_timestamp"])
    df[target_col] = (
        df["order_delivered_customer_date"].dt.normalize()
        > df["order_estimated_delivery_date"].dt.normalize()
    ).astype("int8")
    return df


def zip_centroids(
    geo: pd.DataFrame,
    bounds: Dict[str, float] | None = None,
) -> pd.DataFrame:
    """Deduplicate geolocation rows into median (lat, lng) centroids per zip prefix.

    What: Filters coordinates inside Brazil bounds and aggregates to 1 row per zip prefix.
    Why: Prevents cartesian row explosion on joins and removes 29 extreme coordinate outliers.
    Input: geo (pd.DataFrame), optional bounds dict with lat_min/lat_max/lng_min/lng_max.
    Output: pd.DataFrame indexed by geolocation_zip_code_prefix with columns ['lat', 'lng'].
    How: Applies bounding-box filter then groupby('geolocation_zip_code_prefix').median().
    """
    b = bounds or {"lat_min": -35.0, "lat_max": 6.0, "lng_min": -75.0, "lng_max": -30.0}
    inside = geo["geolocation_lat"].between(b["lat_min"], b["lat_max"]) & geo[
        "geolocation_lng"
    ].between(b["lng_min"], b["lng_max"])
    return (
        geo.loc[inside]
        .groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]]
        .median()
        .rename(columns={"geolocation_lat": "lat", "geolocation_lng": "lng"})
    )


def translate_products(
    products: pd.DataFrame,
    translation: pd.DataFrame,
    fallback_map: Dict[str, str] | None = None,
) -> pd.DataFrame:
    """Translate product categories to English, clean zero weights, and compute volume in cm3.

    What: Joins category translations, maps fallback names, converts non-positive weights to NaN, and computes volume_cm3.
    Why: Resolves untranslated categories and prevents illogical product_weight_g == 0 from creating density == 0.
    Input: products (DataFrame), translation (DataFrame), optional fallback_map (dict).
    Output: pd.DataFrame with ['product_id', 'category', 'product_weight_g', 'volume_cm3'].
    How: Left-joins translation, applies fallback_map, masks product_weight_g <= 0 as NaN, computes L*H*W.
    """
    prod = products.merge(translation, on="product_category_name", how="left")
    fb = fallback_map or {}
    mapped_fallback = prod["product_category_name"].map(fb)
    prod["category"] = (
        prod["product_category_name_english"]
        .fillna(mapped_fallback)
        .fillna(prod["product_category_name"])
        .fillna("unknown")
    )
    prod["product_weight_g"] = prod["product_weight_g"].where(prod["product_weight_g"] > 0)
    prod["volume_cm3"] = (
        prod["product_length_cm"] * prod["product_height_cm"] * prod["product_width_cm"]
    )
    return prod[["product_id", "category", "product_weight_g", "volume_cm3"]]


def aggregate_items(items: pd.DataFrame) -> pd.DataFrame:
    """Aggregate item-level attributes to order grain using bottleneck rules.

    What: Summarizes price, freight, counts, weight, volume, max distance, max shipping limit, and main seller.
    Why: Converts 1-to-N order items into 1 row per order without row duplication.
    Input: items (pd.DataFrame) enriched with seller, category, distance_km, and shipping_limit_days.
    Output: pd.DataFrame at order_id grain.
    How: Uses sum (min_count=1 for weight/volume), max for bottlenecks, and highest total price for main seller/category.
    """
    g = items.groupby("order_id")
    out = g.agg(
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        n_items=("order_item_id", "size"),
        n_sellers=("seller_id", "nunique"),
        distance_km=("distance_km", "max"),
        shipping_limit_days=("shipping_limit_days", "max"),
    )
    # min_count=1 keeps genuinely missing weight/volume as NaN for Train-only imputation
    out["total_weight_g"] = g["product_weight_g"].sum(min_count=1)
    out["total_volume_cm3"] = g["volume_cm3"].sum(min_count=1)

    def _main_value(col: str) -> pd.Series:
        val = items.groupby(["order_id", col], as_index=False)["price"].sum()
        val = val.sort_values(["order_id", "price", col], ascending=[True, False, True])
        return val.drop_duplicates("order_id").set_index("order_id")[col]

    out["main_seller_id"] = _main_value("seller_id")
    out["seller_state"] = _main_value("seller_state")
    out["product_category"] = _main_value("category")
    return out.reset_index()


def aggregate_payments(payments: pd.DataFrame) -> pd.DataFrame:
    """Aggregate multi-row payment records to order grain.

    What: Computes total_payment, max_installments, and primary payment_type per order_id.
    Why: Preserves 1-to-1 order grain when orders use multiple payment instruments.
    Input: payments (pd.DataFrame) from olist_order_payments_dataset.csv.
    Output: pd.DataFrame at order_id grain.
    How: Sums payment_value, takes max installments, and picks payment_type of highest payment_value.
    """
    g = payments.groupby("order_id")
    out = g.agg(
        total_payment=("payment_value", "sum"),
        max_installments=("payment_installments", "max"),
    )
    main = payments.sort_values(
        ["order_id", "payment_value", "payment_type"], ascending=[True, False, True]
    ).drop_duplicates("order_id")
    out["payment_type"] = main.set_index("order_id")["payment_type"]
    return out.reset_index()


def build_master_tables(
    raw: Dict[str, pd.DataFrame],
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build master_orders, order_outcomes, and order_seller_pairs from 8 raw tables.

    What: Executes the full Phase 1 relational join and Tier-1 leakage filtering.
    Why: Produces a clean order-level master dataset plus separated outcome/seller-pair tables for Phase 3.
    Input: raw (Dict[str, DataFrame]), cfg (dict) from config.yaml.
    Output: Tuple (master_orders, order_outcomes, order_seller_pairs).
    How: Filters delivered orders, deduplicates geo centroids, aggregates items/payments, and asserts order_id uniqueness.
    """
    target_col = cfg["data"]["target_column"]
    orders = prepare_orders(raw["orders"], target_col=target_col)
    assert orders["order_id"].is_unique

    centroids = zip_centroids(raw["geolocation"], cfg["data"].get("brazil_geo_bounds"))
    products = translate_products(
        raw["products"],
        raw["category_translation"],
        cfg["data"].get("category_fallback_map"),
    )

    items = (
        raw["order_items"]
        .merge(orders[["order_id", "customer_id", "prediction_time"]], on="order_id", how="inner")
        .merge(products, on="product_id", how="left", validate="m:1")
        .merge(raw["sellers"], on="seller_id", how="left", validate="m:1")
        .merge(
            raw["customers"][["customer_id", "customer_zip_code_prefix"]],
            on="customer_id",
            how="left",
            validate="m:1",
        )
        .merge(
            centroids.add_prefix("seller_"),
            left_on="seller_zip_code_prefix",
            right_index=True,
            how="left",
        )
        .merge(
            centroids.add_prefix("customer_"),
            left_on="customer_zip_code_prefix",
            right_index=True,
            how="left",
        )
    )
    items["distance_km"] = haversine_km(
        items["seller_lat"],
        items["seller_lng"],
        items["customer_lat"],
        items["customer_lng"],
    )
    items["shipping_limit_days"] = (
        items["shipping_limit_date"] - items["prediction_time"]
    ).dt.total_seconds() / 86400.0

    order_seller_pairs = items[["order_id", "seller_id"]].drop_duplicates().reset_index(drop=True)

    df = orders.merge(
        raw["customers"][["customer_id", "customer_state"]],
        on="customer_id",
        how="left",
        validate="m:1",
    )
    assert df["order_id"].is_unique

    df = df.merge(aggregate_items(items), on="order_id", how="left", validate="1:1")
    assert df["order_id"].is_unique

    df = df.merge(aggregate_payments(raw["order_payments"]), on="order_id", how="left", validate="1:1")
    assert df["order_id"].is_unique

    # Handle rare missing payment (1 order in Olist)
    df["total_payment"] = df["total_payment"].fillna(df["total_price"] + df["total_freight"])
    df["max_installments"] = df["max_installments"].fillna(1).astype("int16")
    df["payment_type"] = df["payment_type"].fillna("unknown")
    df["distance_missing"] = df["distance_km"].isna().astype("int8")
    df["estimated_days"] = (
        df["order_estimated_delivery_date"].dt.normalize() - df["prediction_time"].dt.normalize()
    ).dt.days
    df["approval_delay_hours"] = (
        df["prediction_time"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600.0

    master_cols = [
        "order_id",
        "main_seller_id",
        "order_purchase_timestamp",
        "prediction_time",
        "customer_state",
        "seller_state",
        "product_category",
        "payment_type",
        "total_price",
        "total_freight",
        "total_payment",
        "max_installments",
        "n_items",
        "n_sellers",
        "total_weight_g",
        "total_volume_cm3",
        "distance_km",
        "distance_missing",
        "shipping_limit_days",
        "estimated_days",
        "approval_delay_hours",
        "is_approved_at_missing",
        target_col,
    ]
    outcome_cols = [
        "order_id",
        "main_seller_id",
        "prediction_time",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        target_col,
    ]
    return (
        df[master_cols].reset_index(drop=True),
        df[outcome_cols].reset_index(drop=True),
        order_seller_pairs,
    )


def main() -> None:
    """Run Phase 1 data integration pipeline and save interim/sample artifacts.

    What: Executes load_raw -> build_master_tables, validates leakage, and writes Parquet/CSV outputs.
    Why: Produces the canonical master_orders.parquet and sample_1000.csv with RunTracker logging.
    Input: None (reads config.yaml).
    Output: None (writes data/interim/* and data/processed/sample_1000.csv).
    How: Sets global seed 42, tracks run via RunTracker, asserts leakage & grain invariants.
    """
    cfg = load_config()
    seed = cfg["project"]["random_state"]
    set_global_seeds(seed)
    tracker = RunTracker(cfg)
    tracker.log_stage("phase1_data_integration", "STARTED")

    try:
        raw = load_raw(cfg)
        master, outcomes, order_seller_pairs = build_master_tables(raw, cfg)
        target_col = cfg["data"]["target_column"]
        forbidden = set(cfg["data"]["forbidden_columns"]) | {
            "order_status",
            "order_estimated_delivery_date",
        }
        leaked = set(master.columns) & forbidden
        assert not leaked, f"Forbidden columns leaked into master_orders: {leaked}"
        assert master["order_id"].is_unique, "order_id is not unique!"
        assert master[target_col].notna().all(), f"{target_col} contains NaN!"
        assert len(master) == cfg["data"]["expected_valid_delivered_orders"], (
            f"Expected {cfg['data']['expected_valid_delivered_orders']} orders, got {len(master)}"
        )

        interim_dir = ensure_dir(cfg["paths"]["interim_dir"])
        processed_dir = ensure_dir(cfg["paths"]["processed_dir"])
        master.to_parquet(interim_dir / "master_orders.parquet", index=False)
        outcomes.to_parquet(interim_dir / "order_outcomes.parquet", index=False)
        order_seller_pairs.to_parquet(interim_dir / "order_seller_pairs.parquet", index=False)

        sample_n = cfg["data"].get("sample_size", 1000)
        master.sample(sample_n, random_state=seed).sort_values("prediction_time").to_csv(
            processed_dir / "sample_1000.csv", index=False
        )

        late_rate = float(master[target_col].mean())
        tracker.log_stage(
            "phase1_data_integration",
            "COMPLETED",
            {
                "n_rows": int(len(master)),
                "n_cols": int(master.shape[1]),
                "late_rate": round(late_rate, 6),
            },
        )
        print(f"master_orders: {master.shape}, late_rate={late_rate:.2%}")
    except Exception as exc:
        tracker.log_stage("phase1_data_integration", "FAILED", {"error": str(exc)})
        raise
    finally:
        tracker.close()


if __name__ == "__main__":
    main()
