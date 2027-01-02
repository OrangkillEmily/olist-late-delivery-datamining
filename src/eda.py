"""Phase 2: Dirty-data audit, Train-only descriptive statistics, 70-15-15 split lock, and EDA charts.

Run (after Phase 1): python -m src.eda
"""

from __future__ import annotations

import re
from typing import Any, Dict, Tuple

import pandas as pd

from src import visualize
from src.data_integration import INTEGRATED_TABLES, load_raw
from src.tracking import RunTracker
from src.utils import ensure_dir, get_path, load_config, set_global_seeds

NUMERIC = [
    "total_price",
    "total_freight",
    "total_payment",
    "max_installments",
    "n_items",
    "n_sellers",
    "total_weight_g",
    "total_volume_cm3",
    "distance_km",
    "shipping_limit_days",
    "estimated_days",
    "approval_delay_hours",
]

KEYS = {
    "orders": ["order_id"],
    "order_items": ["order_id", "order_item_id"],
    "products": ["product_id"],
    "sellers": ["seller_id"],
    "customers": ["customer_id"],
    "order_payments": ["order_id", "payment_sequential"],
    "category_translation": ["product_category_name"],
}


def quality_audit(
    raw: Dict[str, pd.DataFrame],
    master: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Audit raw tables and master_orders for missingness, duplicate keys, and illogical values.

    What: Collects missing counts, duplicate key counts, geo outliers, and timestamp/value anomalies.
    Why: Documents all 6 Olist data traps quantitatively before feature engineering.
    Input: raw (Dict[str, DataFrame]), master (DataFrame), cfg (dict).
    Output: pd.DataFrame with columns ['table', 'check', 'column', 'n_flagged', 'n_total', 'pct'].
    How: Iterates raw schemas, checks order timestamp ordering, zero weights, and Brazil bounds.
    """
    rows = []

    def add(table: str, check: str, column: str, count: int, total: int) -> None:
        pct = round(100.0 * count / total, 4) if total else 0.0
        rows.append((table, check, column, int(count), int(total), pct))

    for name in INTEGRATED_TABLES:
        df = raw[name]
        for col in df.columns:
            add(name, "missing", col, int(df[col].isna().sum()), len(df))
        if name in KEYS:
            add(
                name,
                "duplicate_key",
                "+".join(KEYS[name]),
                int(df.duplicated(KEYS[name]).sum()),
                len(df),
            )

    for col in master.columns:
        add("master", "missing", col, int(master[col].isna().sum()), len(master))

    o = raw["orders"][raw["orders"]["order_status"] == "delivered"]
    carrier = pd.to_datetime(o["order_delivered_carrier_date"])
    checks = {
        "approved_before_purchase": o["order_approved_at"] < o["order_purchase_timestamp"],
        "delivered_before_purchase": o["order_delivered_customer_date"]
        < o["order_purchase_timestamp"],
        "carrier_before_approved": carrier < o["order_approved_at"],
        "delivered_before_carrier": o["order_delivered_customer_date"] < carrier,
    }
    for check, mask in checks.items():
        add("orders_delivered", check, "-", int(mask.sum()), len(o))

    add(
        "master",
        "promised_days<=0",
        "estimated_days",
        int((master["estimated_days"] <= 0).sum()),
        len(master),
    )
    add(
        "master",
        "negative_value",
        "shipping_limit_days",
        int((master["shipping_limit_days"] < 0).sum()),
        len(master),
    )
    add(
        "products",
        "zero_value",
        "product_weight_g",
        int((raw["products"]["product_weight_g"] == 0).sum()),
        len(raw["products"]),
    )

    geo = raw["geolocation"]
    b = cfg["data"]["brazil_geo_bounds"]
    inside = geo["geolocation_lat"].between(b["lat_min"], b["lat_max"]) & geo[
        "geolocation_lng"
    ].between(b["lng_min"], b["lng_max"])
    add("geolocation", "outside_brazil", "lat,lng", int((~inside).sum()), len(geo))
    add("geolocation", "exact_duplicate_row", "-", int(geo.duplicated().sum()), len(geo))

    geo_zips = set(geo.loc[inside, "geolocation_zip_code_prefix"].dropna().unique())
    cust_missing_zip = (~raw["customers"]["customer_zip_code_prefix"].isin(geo_zips)).sum()
    sell_missing_zip = (~raw["sellers"]["seller_zip_code_prefix"].isin(geo_zips)).sum()
    add("customers", "zip_not_in_geo", "customer_zip_code_prefix", int(cust_missing_zip), len(raw["customers"]))
    add("sellers", "zip_not_in_geo", "seller_zip_code_prefix", int(sell_missing_zip), len(raw["sellers"]))

    return pd.DataFrame(
        rows, columns=["table", "check", "column", "n_flagged", "n_total", "pct"]
    )


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute extended descriptive statistics (mean, median, 5% trimmed mean, IQR, P90, P99).

    What: Calculates robust and tail summary statistics for numeric features.
    Why: Quantifies heavy skew and outliers on Train without touching Val/Test.
    Input: df (pd.DataFrame) — Train subset of master_orders.
    Output: pd.DataFrame indexed by feature name.
    How: Sorts non-null series for 5% trimmed mean and computes quantiles via pandas.
    """

    def trimmed_mean(s: pd.Series, cut: float = 0.05) -> float:
        s_clean = s.dropna().sort_values()
        k = int(len(s_clean) * cut)
        return float(s_clean.iloc[k : len(s_clean) - k].mean())

    stats = {
        col: {
            "count": int(df[col].count()),
            "mean": df[col].mean(),
            "median": df[col].median(),
            "trimmed_mean_5": trimmed_mean(df[col]),
            "iqr": df[col].quantile(0.75) - df[col].quantile(0.25),
            "p90": df[col].quantile(0.90),
            "p99": df[col].quantile(0.99),
            "min": df[col].min(),
            "max": df[col].max(),
        }
        for col in NUMERIC
    }
    return pd.DataFrame(stats).T.round(3).rename_axis("feature")


def monthly_late_rate(df: pd.DataFrame, target_col: str = "is_late") -> pd.DataFrame:
    """Aggregate monthly order volume and late rate by approval month.

    What: Groups orders by YYYY-MM of prediction_time and calculates count, late count, and rate.
    Why: Reveals seasonal spikes (Black Friday 2017-11, backlog/strike 2018-03..05).
    Input: df (DataFrame), target_col (str).
    Output: pd.DataFrame with ['month', 'n_orders', 'n_late', 'late_rate'].
    How: Converts prediction_time to period('M') and aggregates target_col.
    """
    month = df["prediction_time"].dt.to_period("M").astype(str).rename("month")
    out = df.groupby(month)[target_col].agg(n_orders="size", n_late="sum", late_rate="mean")
    return out.reset_index()


def compute_split_dates(df: pd.DataFrame, cfg: Dict[str, Any]) -> Tuple[str, str]:
    """Compute inclusive calendar end dates (train_end_date, val_end_date) for 70-15-15 split.

    What: Finds normalized temporal cutoff dates at train_ratio and train_ratio + val_ratio quantiles.
    Why: Produces clean calendar-day boundaries to lock into config.yaml.
    Input: df (DataFrame), cfg (dict).
    Output: Tuple (train_end_date, val_end_date) formatted as 'YYYY-MM-DD'.
    How: Takes prediction_time quantiles normalized to midnight and subtracts 1 day for inclusive end dates.
    """
    s = cfg["split"]
    t = df["prediction_time"]
    val_start = t.quantile(s["train_ratio"]).normalize()
    test_start = t.quantile(s["train_ratio"] + s["val_ratio"]).normalize()
    train_end_date = str((val_start - pd.Timedelta(days=1)).date())
    val_end_date = str((test_start - pd.Timedelta(days=1)).date())
    return train_end_date, val_end_date


def assign_split(
    t: pd.Series,
    train_end_date: str,
    val_end_date: str,
) -> pd.Series:
    """Assign 'train', 'val', or 'test' labels based on inclusive end dates.

    What: Maps each prediction_time to its temporal split bucket.
    Why: Guarantees strict chronological ordering across Train, Val, and Test.
    Input: t (Series of Timestamps), train_end_date (str), val_end_date (str).
    Output: pd.Series of split names ('train', 'val', 'test').
    How: Compares t < (end_date + 1 day) for train and val boundaries.
    """
    val_start = pd.Timestamp(train_end_date) + pd.Timedelta(days=1)
    test_start = pd.Timestamp(val_end_date) + pd.Timedelta(days=1)
    out = pd.Series("test", index=t.index)
    out[t < test_start] = "val"
    out[t < val_start] = "train"
    return out


def update_config_split_dates(
    train_end_date: str,
    val_end_date: str,
    config_path: str = "config.yaml",
) -> None:
    """Persist train_end_date and val_end_date into config.yaml while preserving comments.

    What: Updates split.train_end_date and split.val_end_date in config.yaml.
    Why: Locks the canonical temporal split contract for Phase 3–8 without stripping YAML comments.
    Input: train_end_date (str), val_end_date (str), config_path (str).
    Output: None (writes config.yaml in place).
    How: Applies targeted line regex replacements under the split section.
    """
    cfg_file = get_path(config_path)
    text = cfg_file.read_text(encoding="utf-8")
    text = re.sub(
        r"(^\s*train_end_date:\s*).*$",
        rf'\g<1>"{train_end_date}"',
        text,
        count=1,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r"(^\s*val_end_date:\s*).*$",
        rf'\g<1>"{val_end_date}"',
        text,
        count=1,
        flags=re.MULTILINE,
    )
    cfg_file.write_text(text, encoding="utf-8")


def main() -> None:
    """Execute Phase 2 EDA audit, summary tables, split-date locking, and 300-DPI charts.

    What: Generates eda_*.csv reports, locks config.yaml split dates, and renders 5 EDA charts.
    Why: Satisfies Phase 2 DoD with strict Train-only inspection for feature-target analyses.
    Input: None (reads config.yaml and data/interim/master_orders.parquet).
    Output: None (writes reports/metrics/eda_*.csv, reports/figures/eda/*.png, updates config.yaml).
    How: Coordinates audit, split calculation, Train-only stats/plots, and RunTracker logging.
    """
    cfg = load_config()
    set_global_seeds(cfg["project"]["random_state"])
    tracker = RunTracker(cfg)
    tracker.log_stage("phase2_eda_audit", "STARTED")

    try:
        target_col = cfg["data"]["target_column"]
        master = pd.read_parquet(get_path(cfg["paths"]["interim_dir"]) / "master_orders.parquet")
        metrics_dir = ensure_dir(cfg["paths"]["metrics_dir"])
        figures_eda_dir = ensure_dir(get_path(cfg["paths"]["figures_dir"]) / "eda")

        audit = quality_audit(load_raw(cfg), master, cfg)
        audit["run_id"] = tracker.run_id
        audit.to_csv(metrics_dir / "eda_data_quality_audit.csv", index=False)

        train_end_date, val_end_date = compute_split_dates(master, cfg)
        update_config_split_dates(train_end_date, val_end_date)

        val_start = pd.Timestamp(train_end_date) + pd.Timedelta(days=1)
        test_start = pd.Timestamp(val_end_date) + pd.Timedelta(days=1)
        split = assign_split(master["prediction_time"], train_end_date, val_end_date)

        summary = master.groupby(split)[target_col].agg(
            n_orders="size", n_late="sum", late_rate="mean"
        )
        summary = summary.loc[["train", "val", "test"]]
        summary["share"] = summary["n_orders"] / len(master)
        summary["run_id"] = tracker.run_id
        summary.rename_axis("split").to_csv(metrics_dir / "eda_split_summary.csv")

        train = master[split == "train"]
        desc = descriptive_stats(train)
        desc["run_id"] = tracker.run_id
        desc.to_csv(metrics_dir / "eda_descriptive_statistics.csv")

        monthly = monthly_late_rate(master, target_col=target_col)
        monthly["run_id"] = tracker.run_id
        monthly.to_csv(metrics_dir / "eda_monthly_late_rate.csv", index=False)

        visualize.label_distribution(master, figures_eda_dir, target_col=target_col, run_id=tracker.run_id)
        visualize.monthly_trend(monthly, val_start, test_start, figures_eda_dir, run_id=tracker.run_id)
        visualize.state_heatmap(train, figures_eda_dir, target_col=target_col, run_id=tracker.run_id)
        visualize.distance_by_class(train, figures_eda_dir, target_col=target_col, run_id=tracker.run_id)
        visualize.correlation(train, NUMERIC + [target_col], figures_eda_dir, run_id=tracker.run_id)

        tracker.log_stage(
            "phase2_eda_audit",
            "COMPLETED",
            {
                "train_end_date": train_end_date,
                "val_end_date": val_end_date,
                "n_train": int(summary.loc["train", "n_orders"]),
                "n_val": int(summary.loc["val", "n_orders"]),
                "n_test": int(summary.loc["test", "n_orders"]),
            },
        )
        print(summary[["n_orders", "n_late", "late_rate", "share"]].round(4))
        print(f"Locked config.yaml: train_end_date={train_end_date} | val_end_date={val_end_date}")
    except Exception as exc:
        tracker.log_stage("phase2_eda_audit", "FAILED", {"error": str(exc)})
        raise
    finally:
        tracker.close()


if __name__ == "__main__":
    main()
