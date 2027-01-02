"""Phase 1 tests: relational integration, 6 Olist data traps, grain uniqueness, and Tier-1 leakage."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_integration import (
    aggregate_items,
    normalize_zip,
    prepare_orders,
    translate_products,
    zip_centroids,
)
from src.utils import get_path, load_config

cfg = load_config()
TARGET_COL = cfg["data"]["target_column"]
MASTER_PATH = get_path(cfg["paths"]["interim_dir"]) / "master_orders.parquet"


@pytest.fixture(scope="module")
def master() -> pd.DataFrame:
    if not MASTER_PATH.exists():
        pytest.skip("master_orders.parquet not found; run `python -m src.data_integration` first.")
    return pd.read_parquet(MASTER_PATH)


def test_label_uses_calendar_date_and_imputes_approved_at() -> None:
    ts = pd.to_datetime
    orders = pd.DataFrame({
        "order_id": ["same_day", "next_day", "canceled"],
        "order_status": ["delivered", "delivered", "canceled"],
        "order_purchase_timestamp": ts(["2018-01-01"] * 3),
        "order_approved_at": ts(["2018-01-01", None, "2018-01-01"]),
        "order_delivered_customer_date": ts(
            ["2018-01-10 23:00", "2018-01-11 00:10", "2018-01-20"], format="mixed"
        ),
        "order_estimated_delivery_date": ts(["2018-01-10"] * 3),
    })
    out = prepare_orders(orders, target_col=TARGET_COL).set_index("order_id")
    assert out[TARGET_COL].to_dict() == {"same_day": 0, "next_day": 1}
    assert out.loc["next_day", "is_approved_at_missing"] == 1
    assert out.loc["next_day", "prediction_time"] == pd.Timestamp("2018-01-01")


def test_missing_weight_stays_missing_and_bottleneck_items() -> None:
    items = pd.DataFrame({
        "order_id": ["a", "a"],
        "order_item_id": [1, 2],
        "seller_id": ["s1", "s2"],
        "seller_state": ["SP", "RJ"],
        "category": ["toys", "auto"],
        "price": [10.0, 90.0],
        "freight_value": [1.0, 2.0],
        "product_weight_g": [float("nan")] * 2,
        "volume_cm3": [float("nan")] * 2,
        "distance_km": [500.0, 20.0],
        "shipping_limit_days": [3.0, 5.0],
    })
    row = aggregate_items(items).iloc[0]
    assert pd.isna(row["total_weight_g"])
    assert pd.isna(row["total_volume_cm3"])
    assert row["main_seller_id"] == "s2"
    assert row["product_category"] == "auto"
    assert row["n_sellers"] == 2
    assert row["distance_km"] == 500.0
    assert row["shipping_limit_days"] == 5.0


def test_zip_leading_zero_restored() -> None:
    df = pd.DataFrame({"customer_zip_code_prefix": ["1151", "14409", None]})
    out = normalize_zip(df)["customer_zip_code_prefix"].tolist()
    assert out[:2] == ["01151", "14409"]
    assert pd.isna(out[2])


def test_brazil_geo_bounds_filter_outliers() -> None:
    geo = pd.DataFrame({
        "geolocation_zip_code_prefix": ["01001", "01001", "01001"],
        "geolocation_lat": [-23.55, -23.56, 45.0],
        "geolocation_lng": [-46.63, -46.64, 10.0],
    })
    centroids = zip_centroids(geo, cfg["data"]["brazil_geo_bounds"])
    assert len(centroids) == 1
    assert -24.0 < centroids.loc["01001", "lat"] < -23.0


def test_category_fallback_map_applied_and_zero_weight_cleaned() -> None:
    products = pd.DataFrame({
        "product_id": ["p1", "p2", "p3", "p4"],
        "product_category_name": [
            "pc_gamer",
            "portateis_cozinha_e_preparadores_de_alimentos",
            None,
            "toys",
        ],
        "product_weight_g": [100.0, 200.0, 300.0, 0.0],
        "product_length_cm": [10.0, 10.0, 10.0, 10.0],
        "product_height_cm": [10.0, 10.0, 10.0, 10.0],
        "product_width_cm": [10.0, 10.0, 10.0, 10.0],
    })
    translation = pd.DataFrame({
        "product_category_name": ["cama_mesa_banho"],
        "product_category_name_english": ["bed_bath_table"],
    })
    out = translate_products(products, translation, cfg["data"]["category_fallback_map"])
    assert out["category"].tolist() == [
        "pc_gamer",
        "kitchen_portables_and_food_preparers",
        "unknown",
        "toys",
    ]
    assert pd.isna(out.loc[3, "product_weight_g"])


def test_distance_mostly_present_and_no_zero_weight(master: pd.DataFrame) -> None:
    assert master["distance_km"].isna().mean() < 0.02
    assert (master["total_weight_g"].dropna() > 0).all()


def test_no_forbidden_columns(master: pd.DataFrame) -> None:
    forbidden = set(cfg["data"]["forbidden_columns"]) | {
        "order_status",
        "order_estimated_delivery_date",
    }
    assert not (set(master.columns) & forbidden)


def test_grain_and_label_and_sample(master: pd.DataFrame) -> None:
    assert master["order_id"].is_unique
    assert master[TARGET_COL].isin([0, 1]).all()
    assert master[TARGET_COL].notna().all()
    assert len(master) == cfg["data"]["expected_valid_delivered_orders"]

    sample_path = get_path(cfg["paths"]["processed_dir"]) / "sample_1000.csv"
    assert sample_path.exists()
    sample = pd.read_csv(sample_path)
    assert len(sample) == cfg["data"]["sample_size"]
