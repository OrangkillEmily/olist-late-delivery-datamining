"""Publication-grade visualizations (>= 300 DPI) across Phases 2–7 (100% Academic English).

What: Renders all 23 standardized figures saved under reports/figures/{eda,baselines,training,evaluation,explainability}/.
Why: Guarantees consistent academic terminology, clean model/feature labels, LaTeX math symbols, thousands commas,
     (a)/(b) subplot hierarchy, and non-overlapping layouts across report, slides, and notebooks.
How: Uses shared label formatters (`pretty_model_name`, `pretty_feature_name`, `_format_thousands`) and `_save(..., dpi=300)`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns

BLUE, ORANGE, GREEN, RED, PURPLE = "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"
_THOUSANDS_FMT = FuncFormatter(lambda x, _pos: f"{x:,.0f}")

PRETTY_FEATURE_NAMES: dict[str, str] = {
    "total_price": "Order Price (BRL)",
    "total_freight": "Freight Value (BRL)",
    "total_payment": "Total Payment (BRL)",
    "max_installments": "Max Installments",
    "n_items": "Items per Order",
    "n_sellers": "Distinct Sellers",
    "total_weight_g": "Parcel Weight (g)",
    "total_volume_cm3": "Parcel Volume (cm³)",
    "volume_cm3": "Parcel Volume (cm³)",
    "density": "Parcel Density (g/cm³)",
    "distance_km": "Haversine Distance (km)",
    "shipping_limit_days": "Seller Dispatch Window (Days)",
    "estimated_days": "Promised Delivery Window (Days)",
    "promised_days": "Promised Delivery Window (Days)",
    "km_per_promised_day": "Required Delivery Speed (km/day)",
    "freight_ratio": "Freight-to-Price Ratio",
    "freight_per_km": "Freight per km (BRL/km)",
    "approval_delay_hours": "Approval Delay (Hours)",
    "is_same_state": "Intra-State Delivery",
    "is_weekend": "Weekend Order",
    "purchase_month": "Order Approval Month",
    "purchase_dayofweek": "Order Day of Week",
    "purchase_hour": "Order Hour of Day",
    "seller_past_orders": "Seller Historical Orders",
    "seller_past_late_rate": "Seller Historical Late Rate",
    "customer_state": "Customer State (Encoded)",
    "seller_state": "Seller State (Encoded)",
    "is_late": "Late Delivery",
}

_REGION_NAMES = {
    "central_west": "Central-West",
    "northeast": "Northeast",
    "southeast": "Southeast",
    "north": "North",
    "south": "South",
}

_FAMILY_NAMES = {
    "decision_tree": "Decision Tree",
    "naive_bayes": "Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "mlp": "MLP",
    "random_forest": "Random Forest",
    "rule_baseline": "Baseline 0: Rule-Based Heuristic",
    "decision_tree_raw": "Baseline 1: Unpruned CART",
}

_STRATEGY_NAMES = {
    "default": "Default",
    "cost_weighted": "Cost-Weighted 5:1",
    "smotenc": "SMOTENC",
}

_CALIB_NAMES = {
    "uncalibrated": "Uncalibrated",
    "oof_5fold_sigmoid": "5-Fold OOF, Sigmoid",
    "oof_5fold_isotonic": "5-Fold OOF, Isotonic",
    "oof_85_15_sigmoid": "85/15 OOF, Sigmoid",
    "oof_85_15_isotonic": "85/15 OOF, Isotonic",
    "sigmoid": "Platt Sigmoid",
    "isotonic": "Isotonic",
}


def pretty_feature_name(raw: str) -> str:
    """Convert raw snake_case DataFrame column names into concise academic English labels."""
    key = str(raw).strip()
    if key in PRETTY_FEATURE_NAMES:
        return PRETTY_FEATURE_NAMES[key]
    if key.startswith("customer_region_"):
        reg = key[len("customer_region_"):]
        return f"Customer Region: {_REGION_NAMES.get(reg, reg.replace('_', ' ').title())}"
    if key.startswith("seller_region_"):
        reg = key[len("seller_region_"):]
        return f"Seller Region: {_REGION_NAMES.get(reg, reg.replace('_', ' ').title())}"
    if key.startswith("product_category_"):
        cat = key[len("product_category_"):].replace("_", " ").title()
        cat = cat.replace("Bed Bath Table", "Bed, Bath & Table").replace("Health Beauty", "Health & Beauty")
        return f"Category: {cat}"
    if key.startswith("payment_type_"):
        pay = key[len("payment_type_"):].replace("_", " ").title()
        return f"Payment: {pay}"
    return key.replace("_", " ").title()


def pretty_model_name(raw: str) -> str:
    """Convert raw model IDs/slugs into concise academic model display names."""
    s = str(raw).strip()
    if not s:
        return "Champion Model"

    prefix = ""
    for pfx in ("Champion: ", "Best Interpretable: ", "Runner-Up: "):
        if s.startswith(pfx):
            prefix = pfx
            s = s[len(pfx):].strip()
            break

    exact_map = {
        "baseline0_rule": "Rule-Based Heuristic (Baseline 0)",
        "baseline1_raw_cart": "Unpruned CART (Baseline 1)",
        "interpretable_logistic_regression": "Logistic Regression (L1, OOF Isotonic)",
        "runner_up_random_forest": "Random Forest (Runner-Up)",
        "Baseline 0: Rule-Based (t=0.5)": "Baseline 0: Rule-Based Heuristic",
        "Baseline 1: Raw CART Unpruned (t=0.5)": "Baseline 1: Unpruned CART",
    }
    if s in exact_map:
        return f"{prefix}{exact_map[s]}" if prefix else exact_map[s]

    if "__" in s:
        parts = s.split("__")
        fam = _FAMILY_NAMES.get(parts[0], parts[0].replace("_", " ").title())
        details: list[str] = []
        if parts[0] == "logistic_regression":
            details.append("L1")
        if len(parts) >= 2 and parts[1] in _STRATEGY_NAMES:
            if parts[1] != "default" or len(parts) == 2:
                details.append(_STRATEGY_NAMES[parts[1]])
        if len(parts) >= 3 and parts[2] in _CALIB_NAMES:
            if parts[2] != "uncalibrated":
                details.append(_CALIB_NAMES[parts[2]])
        inner = f"{fam} ({', '.join(details)})" if details else fam
        return f"{prefix}{inner}" if prefix else inner

    if s in _FAMILY_NAMES:
        return f"{prefix}{_FAMILY_NAMES[s]}"
    if s in _STRATEGY_NAMES:
        return _STRATEGY_NAMES[s]
    return f"{prefix}{s}"


def _format_thousands(ax: plt.Axes, axis: str = "y") -> None:
    """Apply consistent thousands-comma formatting to numeric axes."""
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(_THOUSANDS_FMT)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(_THOUSANDS_FMT)


def _save(fig: plt.Figure, folder: Path, name: str, run_id: str = "") -> Path:
    if run_id:
        fig.text(
            0.99,
            0.005,
            f"Run_ID: {run_id}",
            ha="right",
            va="bottom",
            fontsize=7.2,
            color="#777777",
        )
    out = folder / name
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ==============================================================================
# PHASE 2 EDA VISUALIZATIONS (>= 300 DPI)
# ==============================================================================


def label_distribution(
    df: pd.DataFrame,
    folder: Path,
    target_col: str = "is_late",
    run_id: str = "",
) -> Path:
    """Plot bar chart of on-time vs. late order counts and percentages."""
    counts = df[target_col].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.6, 4.7))
    bars = ax.bar(["On-Time Delivery", "Late Delivery"], counts, width=0.52, color=[BLUE, ORANGE])
    ax.bar_label(bars, [f"{v:,} ({v / counts.sum():.2%})" for v in counts], padding=5, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, counts.max() * 1.16)
    _format_thousands(ax, "y")
    ax.set_title("Delivery Outcome Distribution (Olist Valid Orders)", fontsize=11.5)
    ax.set_xlabel("Delivery Outcome")
    ax.set_ylabel("Number of Orders")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    return _save(fig, folder, "01_label_distribution.png", run_id=run_id)


def monthly_trend(
    monthly: pd.DataFrame,
    val_start: pd.Timestamp,
    test_start: pd.Timestamp,
    folder: Path,
    min_orders: int = 100,
    run_id: str = "",
) -> Path:
    """Plot monthly late-delivery rate and approved order volume with event and split markers."""
    m = monthly[monthly["n_orders"] >= min_orders].reset_index(drop=True)
    x = np.arange(len(m))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11.8, 7.6), sharex=True)

    top.plot(x, m["late_rate"] * 100.0, marker="o", linewidth=2.1, color=ORANGE)
    top.set_ylabel("Late-Delivery Rate (%)")
    top.set_ylim(0, m["late_rate"].max() * 130.0)
    top.set_title("(a) Monthly Late-Delivery Rate (%)", fontsize=10.8)
    top.grid(axis="y", linestyle=":", alpha=0.5)

    for month, label, dx, dy in [
        ("2017-11", "Black Friday\n(2017-11)", 0, 12),
        ("2018-03", "Peak Late Rate\n(2018-03)", -18, 12),
        ("2018-05", "Truckers' Strike\n(2018-05)", 0, 14),
    ]:
        hit = m.index[m["month"] == month]
        if len(hit):
            i = hit[0]
            top.annotate(
                label,
                (i, m["late_rate"].iloc[i] * 100.0),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
            )

    bottom.bar(x, m["n_orders"], color=BLUE)
    bottom.set_title("(b) Monthly Approved Order Volume", fontsize=10.8)
    bottom.set_xlabel("Order Approval Month")
    bottom.set_ylabel("Number of Orders")
    _format_thousands(bottom, "y")
    bottom.set_xticks(x, m["month"], rotation=45, ha="right")
    bottom.grid(axis="y", linestyle=":", alpha=0.5)

    for day, label in [(val_start, "Validation Start"), (test_start, "Test Start")]:
        month = str(day.to_period("M"))
        hit = m.index[m["month"] == month]
        if len(hit):
            pos = hit[0] - 0.5 + (day.day - 1) / day.days_in_month
            for ax in (top, bottom):
                ax.axvline(pos, color="#444444", linestyle="--", linewidth=1.2)
            top.text(
                pos + 0.12,
                m["late_rate"].max() * 116.0,
                f"{label}\n({day.date()})",
                fontsize=8.3,
                va="top",
            )

    fig.suptitle(
        rf"Monthly Late-Delivery Rate and Order Volume (Months with $\geq {min_orders}$ Orders)",
        fontsize=12.2,
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "02_monthly_late_rate.png", run_id=run_id)


def state_heatmap(
    train: pd.DataFrame,
    folder: Path,
    target_col: str = "is_late",
    top_n: int = 10,
    min_orders: int = 30,
    run_id: str = "",
) -> Path:
    """Plot Training-set late-delivery rate heatmap across top seller–customer state pairs."""
    sellers = train["seller_state"].value_counts().head(top_n).index
    customers = train["customer_state"].value_counts().head(top_n).index
    d = train[train["seller_state"].isin(sellers) & train["customer_state"].isin(customers)]
    g = d.groupby(["seller_state", "customer_state"])[target_col]
    rate = (g.mean().where(g.size() >= min_orders) * 100.0).unstack().reindex(
        index=sellers, columns=customers
    )

    fig, ax = plt.subplots(figsize=(10.4, 7.2))
    sns.heatmap(
        rate,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "Late-Delivery Rate (%)"},
    )
    ax.set_title(
        f"Late-Delivery Rate by Seller–Customer State Pair (Training Set; Masked if < {min_orders} Orders)",
        fontsize=11.3,
        pad=10,
    )
    ax.set_xlabel("Customer State (Brazil)")
    ax.set_ylabel("Seller State (Brazil)")
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    return _save(fig, folder, "03_state_pair_heatmap.png", run_id=run_id)


def distance_by_class(
    train: pd.DataFrame,
    folder: Path,
    target_col: str = "is_late",
    run_id: str = "",
) -> Path:
    """Plot Training-set Haversine shipping distance distributions by delivery outcome."""
    d = train.dropna(subset=["distance_km"])
    bins = np.linspace(0, d["distance_km"].quantile(0.995), 50)
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    for value, label, color in [(0, "On-Time", BLUE), (1, "Late", ORANGE)]:
        s = d.loc[d[target_col] == value, "distance_km"]
        ax.hist(
            s,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2.1,
            color=color,
            label=f"{label} (Median: {s.median():,.0f} km)",
        )
    _format_thousands(ax, "x")
    ax.set_title("Haversine Shipping Distance Distribution by Delivery Outcome (Training Set)", fontsize=11.5)
    ax.set_xlabel("Haversine Distance (km)")
    ax.set_ylabel("Probability Density")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True)
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    return _save(fig, folder, "04_distance_by_class.png", run_id=run_id)


def correlation(
    train: pd.DataFrame,
    columns: Sequence[str],
    folder: Path,
    run_id: str = "",
) -> Path:
    """Plot Training-set lower-triangular Spearman rank correlation heatmap with readable feature names."""
    corr = train[list(columns)].corr(method="spearman")
    pretty_cols = [pretty_feature_name(c) for c in corr.columns]
    corr_disp = corr.copy()
    corr_disp.index = pretty_cols
    corr_disp.columns = pretty_cols

    fig, ax = plt.subplots(figsize=(12.2, 9.6))
    sns.heatmap(
        corr_disp,
        mask=np.triu(np.ones_like(corr_disp, dtype=bool), k=1),
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        annot_kws={"size": 8},
        cbar_kws={"label": r"Spearman Rank Correlation ($\rho$)"},
        ax=ax,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8.8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8.8)
    ax.set_title("Spearman Rank Correlation Matrix — Numeric Features and Target (Training Set)", fontsize=11.8, pad=10)
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    return _save(fig, folder, "05_correlation.png", run_id=run_id)


# ==============================================================================
# PHASE 4 BASELINES VISUALIZATIONS (>= 300 DPI)
# ==============================================================================


def baseline_rule_thresholds(
    train: pd.DataFrame,
    km_threshold: float,
    promised_threshold: float,
    folder: Path,
    target_col: str = "is_late",
    run_id: str = "",
) -> Path:
    """Plot Training-set distributions of required delivery speed and promised window with Baseline 0 cutoffs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    km_df = train.dropna(subset=["km_per_promised_day"])
    km_cap = float(km_df["km_per_promised_day"].quantile(0.99))
    bins_km = np.linspace(0.0, km_cap, 45)
    for cls, label, color in [(0, "On-Time Delivery", BLUE), (1, "Late Delivery", ORANGE)]:
        vals = km_df.loc[km_df[target_col] == cls, "km_per_promised_day"].clip(upper=km_cap)
        ax1.hist(vals, bins=bins_km, density=True, histtype="step", linewidth=2.0, color=color, label=label)
    ax1.axvline(km_threshold, color=RED, linestyle="--", linewidth=1.8, label=rf"$P_{{90}} = {km_threshold:.2f}$ km/day")
    ax1.axvspan(km_threshold, km_cap, color=RED, alpha=0.10, label=r"Alert Region ($> P_{90}$)")
    ax1.set_title("(a) Required Delivery Speed (90th Percentile Cutoff)", fontsize=10.5)
    ax1.set_xlabel("Required Delivery Speed (km/day, Capped at P99)")
    ax1.set_ylabel("Probability Density")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.3, frameon=True)

    pr_df = train.dropna(subset=["promised_days"])
    pr_cap = float(pr_df["promised_days"].quantile(0.99))
    bins_pr = np.linspace(0.0, pr_cap, 45)
    for cls, label, color in [(0, "On-Time Delivery", BLUE), (1, "Late Delivery", ORANGE)]:
        vals = pr_df.loc[pr_df[target_col] == cls, "promised_days"].clip(upper=pr_cap)
        ax2.hist(vals, bins=bins_pr, density=True, histtype="step", linewidth=2.0, color=color, label=label)
    ax2.axvline(promised_threshold, color=RED, linestyle="--", linewidth=1.8, label=rf"$P_{{10}} = {promised_threshold:.1f}$ days")
    ax2.axvspan(0.0, promised_threshold, color=RED, alpha=0.10, label=r"Alert Region ($< P_{10}$)")
    ax2.set_title("(b) Promised Delivery Window (10th Percentile Cutoff)", fontsize=10.5)
    ax2.set_xlabel("Promised Delivery Window (Days, Capped at P99)")
    ax2.set_ylabel("Probability Density")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.3, frameon=True)

    fig.suptitle("Baseline 0 (Rule-Based Heuristic) Cutoffs Derived Strictly on Training Set", fontsize=12.0, y=1.02)
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "01_rule_baseline_thresholds.png", run_id=run_id)


def baseline_overfitting_comparison(
    metrics_df: pd.DataFrame,
    folder: Path,
    run_id: str = "",
) -> Path:
    """Plot Training vs. Validation ranking/F1 scores and Validation business cost for Baseline 0 & Baseline 1."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), gridspec_kw={"width_ratios": [1.6, 1.0]})

    metric_cols = [("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"), ("f1", "F1-Score")]
    series_spec = [
        ("rule_baseline", "train", "Baseline 0 (Rule) — Train", "#8DA0CB"),
        ("rule_baseline", "val", "Baseline 0 (Rule) — Validation", BLUE),
        ("decision_tree_raw", "train", "Baseline 1 (Unpruned CART) — Train", "#FC8D62"),
        ("decision_tree_raw", "val", "Baseline 1 (Unpruned CART) — Validation", RED),
    ]

    x = np.arange(len(metric_cols))
    width = 0.20
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    for (model_id, split, label, color), offset in zip(series_spec, offsets):
        row = metrics_df[(metrics_df["model_id"] == model_id) & (metrics_df["split"] == split)]
        vals = [float(row[col].iloc[0]) if not row.empty else 0.0 for col, _ in metric_cols]
        bars = ax1.bar(x + offset, vals, width=width, color=color, label=label)
        ax1.bar_label(bars, [f"{v:.3f}" for v in vals], padding=3, fontsize=7.6)

    ax1.set_xticks(x, [lbl for _, lbl in metric_cols])
    ax1.set_ylim(0.0, 1.28)
    ax1.set_xlabel("Evaluation Metric")
    ax1.set_ylabel("Metric Score")
    ax1.set_title("(a) Training vs. Validation Ranking and F1 Scores", fontsize=10.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.0, loc="upper center", ncol=2, frameon=True)

    val_df = metrics_df[metrics_df["split"] == "val"].copy()
    labels_cost, costs, colors_cost = [], [], []
    for model_id, short_label, color in [
        ("rule_baseline", "Baseline 0\n(Rule-Based)", BLUE),
        ("decision_tree_raw", "Baseline 1\n(Unpruned CART)", RED),
    ]:
        row = val_df[val_df["model_id"] == model_id]
        if not row.empty:
            labels_cost.append(short_label)
            costs.append(float(row["total_cost"].iloc[0]))
            colors_cost.append(color)

    bars2 = ax2.bar(labels_cost, costs, width=0.46, color=colors_cost)
    ax2.bar_label(bars2, [f"{v:,.0f}" for v in costs], padding=5, fontsize=9.5, fontweight="bold")

    if not val_df.empty and {"tp", "fn", "fn_cost_weight"}.issubset(val_df.columns):
        first = val_df.iloc[0]
        no_action_cost = float(first["fn_cost_weight"]) * float(int(first["tp"]) + int(first["fn"]))
        ax2.axhline(
            no_action_cost,
            color="#555555",
            linestyle="--",
            linewidth=1.3,
            label=f"No-Intervention Baseline ({no_action_cost:,.0f})",
        )
        ax2.legend(fontsize=8.2, loc="upper right", frameon=True)

    ax2.set_ylim(0.0, max(costs) * 1.24 if costs else 1.0)
    _format_thousands(ax2, "y")
    ax2.set_xlabel("Baseline Model")
    ax2.set_ylabel("Total Business Cost")
    ax2.set_title("(b) Validation Total Business Cost (5:1 FN:FP Penalty)", fontsize=10.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(r"Baseline Performance Comparison — Unpruned CART Overfitting Proof ($t = 0.50$)", fontsize=12.0, y=1.01)
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "02_baselines_train_vs_val_overfitting.png", run_id=run_id)


# ==============================================================================
# PHASE 5 TRAINING & CALIBRATION VISUALIZATIONS (>= 300 DPI)
# ==============================================================================


def training_split_distribution(
    split_summary_df: pd.DataFrame,
    folder: Path,
    run_id: str = "",
) -> Path:
    """Plot 70–15–15 chronological dataset split order volumes and late-delivery base rates."""
    order_map = {"train": 0, "val": 1, "test": 2}
    disp_map = {"train": "Train", "val": "Validation", "test": "Test"}
    df = split_summary_df.copy()
    df["_ord"] = df["split"].map(order_map).fillna(9)
    df = df.sort_values("_ord").reset_index(drop=True)

    labels = [disp_map.get(str(s).lower(), str(s).title()) for s in df["split"]]
    colors = [BLUE, ORANGE, GREEN][: len(df)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    bars1 = ax1.bar(labels, df["n_orders"], width=0.50, color=colors)
    ax1.bar_label(
        bars1,
        [f"{int(n):,}\n({100.0 * sh:.1f}%)" for n, sh in zip(df["n_orders"], df["share"])],
        padding=4,
        fontsize=9.2,
    )
    ax1.set_ylim(0, df["n_orders"].max() * 1.26)
    _format_thousands(ax1, "y")
    ax1.set_xlabel("Dataset Split")
    ax1.set_ylabel("Number of Valid Orders")
    ax1.set_title("(a) Order Volume by Split", fontsize=10.8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    bars2 = ax2.bar(labels, df["late_rate"] * 100.0, width=0.50, color=colors)
    ax2.bar_label(
        bars2,
        [f"{100.0 * r:.2f}%\n({int(nl):,} late)" for r, nl in zip(df["late_rate"], df["n_late"])],
        padding=4,
        fontsize=9.2,
    )
    ax2.set_ylim(0, (df["late_rate"].max() * 100.0) * 1.32)
    ax2.set_xlabel("Dataset Split")
    ax2.set_ylabel("Late-Delivery Rate (%)")
    ax2.set_title("(b) Late-Delivery Base Rate by Split", fontsize=10.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle("Chronological 70–15–15 Dataset Split and Base-Rate Shift", fontsize=12.2, y=1.02)
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "01_split_distribution_70_15_15.png", run_id=run_id)


def dt_pruning_curves(
    depth_df: pd.DataFrame,
    alpha_df: pd.DataFrame,
    folder: Path,
    run_id: str = "",
) -> Path:
    """Plot Decision Tree pre-pruning (max depth, Gini vs. Entropy) and cost-complexity post-pruning curves."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0))
    ax_d_err, ax_a_err = axes[0, 0], axes[0, 1]
    ax_d_pr, ax_a_pr = axes[1, 0], axes[1, 1]

    for crit, color, marker in [("gini", BLUE, "o"), ("entropy", ORANGE, "s")]:
        sub = depth_df[depth_df["criterion"] == crit].reset_index(drop=True)
        x = np.arange(len(sub))
        ax_d_err.plot(x, sub["train_error"] * 100, linestyle="--", marker=marker, color=color, alpha=0.65, label=f"{crit.title()} — Train")
        ax_d_err.plot(x, sub["val_error"] * 100, linestyle="-", marker=marker, linewidth=2.0, color=color, label=f"{crit.title()} — Validation")
        ax_d_pr.plot(x, sub["train_pr_auc"], linestyle="--", marker=marker, color=color, alpha=0.65, label=f"{crit.title()} — Train")
        ax_d_pr.plot(x, sub["val_pr_auc"], linestyle="-", marker=marker, linewidth=2.0, color=color, label=f"{crit.title()} — Validation")
        if crit == "gini":
            depth_ticks = [
                "Unbounded" if (pd.isna(p) or str(p).strip().lower() in ("none", "nan", "")) else str(int(float(p)))
                for p in sub["max_depth_param"]
            ]
            x_labels = [f"{dt}\n({int(l):,})" for dt, l in zip(depth_ticks, sub["n_leaves"])]
            ax_d_err.set_xticks(x, depth_ticks, fontsize=8.2)
            ax_d_pr.set_xticks(x, x_labels, fontsize=7.6)

    ax_d_err.set_title("(a) Pre-Pruning: Classification Error", fontsize=10.5)
    ax_d_err.set_xlabel("Maximum Tree Depth")
    ax_d_err.set_ylabel("Classification Error (%)")
    ax_d_err.grid(linestyle=":", alpha=0.5)
    ax_d_err.legend(fontsize=8.0, ncol=2, frameon=True)

    ax_d_pr.set_title("(c) Pre-Pruning: PR-AUC", fontsize=10.5)
    ax_d_pr.set_xlabel("Maximum Tree Depth (Gini Leaf Count)")
    ax_d_pr.set_ylabel("PR-AUC")
    ax_d_pr.grid(linestyle=":", alpha=0.5)
    ax_d_pr.legend(fontsize=8.0, ncol=2, frameon=True)

    a_sub = alpha_df.sort_values("ccp_alpha").reset_index(drop=True)
    xa = np.arange(len(a_sub))
    alpha_short = [f"{v:.1e}" if v > 0 else "0" for v in a_sub["ccp_alpha"]]
    alpha_leaves = [f"{s}\n({int(l):,})" for s, l in zip(alpha_short, a_sub["n_leaves"])]

    ax_a_err.plot(xa, a_sub["train_error"] * 100, linestyle="--", marker="o", color=GREEN, alpha=0.75, label="Training")
    ax_a_err.plot(xa, a_sub["val_error"] * 100, linestyle="-", marker="o", linewidth=2.0, color=RED, label="Validation")
    ax_a_err.set_xticks(xa, alpha_short, rotation=35, ha="right", fontsize=7.6)
    ax_a_err.set_title("(b) Post-Pruning: Classification Error", fontsize=10.5)
    ax_a_err.set_xlabel(r"Cost-Complexity Parameter ($\alpha$)")
    ax_a_err.set_ylabel("Classification Error (%)")
    ax_a_err.grid(linestyle=":", alpha=0.5)
    ax_a_err.legend(fontsize=8.4, frameon=True)

    ax_a_pr.plot(xa, a_sub["train_pr_auc"], linestyle="--", marker="o", color=GREEN, alpha=0.75, label="Training")
    ax_a_pr.plot(xa, a_sub["val_pr_auc"], linestyle="-", marker="o", linewidth=2.0, color=RED, label="Validation")
    ax_a_pr.set_xticks(xa, alpha_leaves, rotation=35, ha="right", fontsize=7.2)
    ax_a_pr.set_title("(d) Post-Pruning: PR-AUC", fontsize=10.5)
    ax_a_pr.set_xlabel(r"Cost-Complexity Parameter $\alpha$ (Leaf Count)")
    ax_a_pr.set_ylabel("PR-AUC")
    ax_a_pr.grid(linestyle=":", alpha=0.5)
    ax_a_pr.legend(fontsize=8.4, frameon=True)

    fig.suptitle(
        r"Decision Tree Overfitting Control: Unpruned $\rightarrow$ Pre-Pruning $\rightarrow$ Cost-Complexity Pruning",
        fontsize=12.2,
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "02_dt_pruning_curves.png", run_id=run_id)


def mlp_loss_curve(
    history_df: pd.DataFrame,
    folder: Path,
    strategy_label: str = "",
    run_id: str = "",
) -> Path:
    """Plot PyTorch MLP training vs. internal-validation binary cross-entropy loss and ranking metrics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    epochs = history_df["epoch"].to_numpy()
    best_rows = history_df[history_df["is_best_epoch"] == True]  # noqa: E712
    best_ep = int(best_rows["epoch"].iloc[0]) if not best_rows.empty else int(epochs[np.argmin(history_df["val_loss"])])
    strat_disp = pretty_model_name(strategy_label) if strategy_label else "Default Weighting"
    if strat_disp == "Default":
        strat_disp = "Default Weighting"

    ax1.plot(epochs, history_df["train_loss"], marker="o", linewidth=2.0, color=BLUE, label="Training Loss")
    ax1.plot(epochs, history_df["val_loss"], marker="s", linewidth=2.0, color=ORANGE, label="Internal Validation Loss")
    ax1.axvline(best_ep, color=RED, linestyle="--", linewidth=1.5, label=f"Early-Stopping Checkpoint (Epoch {best_ep})")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.set_xlabel("Training Epoch")
    ax1.set_ylabel("Binary Cross-Entropy Loss")
    ax1.set_title("(a) Binary Cross-Entropy Loss per Epoch", fontsize=10.6)
    ax1.grid(linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.3, frameon=True)

    if "val_pr_auc" in history_df.columns and history_df["val_pr_auc"].notna().any():
        ax2.plot(epochs, history_df["val_pr_auc"], marker="o", linewidth=2.0, color=GREEN, label="Validation PR-AUC")
    if "val_roc_auc" in history_df.columns and history_df["val_roc_auc"].notna().any():
        ax2.plot(epochs, history_df["val_roc_auc"], marker="s", linewidth=2.0, color=PURPLE, label="Validation ROC-AUC")
    ax2.axvline(best_ep, color=RED, linestyle="--", linewidth=1.5, label=f"Checkpoint (Epoch {best_ep})")
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_xlabel("Training Epoch")
    ax2.set_ylabel("Ranking Score")
    ax2.set_title("(b) Internal Validation Ranking Metrics", fontsize=10.6)
    ax2.grid(linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.3, frameon=True)

    fig.suptitle(f"PyTorch MLP Convergence and Early Stopping ({strat_disp})", fontsize=12.0, y=1.02)
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "03_mlp_loss_curve.png", run_id=run_id)


def calibration_reliability_curves(
    y_val: np.ndarray,
    val_probs_by_method: dict[str, np.ndarray],
    cal_metrics_df: pd.DataFrame,
    folder: Path,
    model_label: str = "",
    n_bins: int = 10,
    run_id: str = "",
) -> Path:
    """Plot Reliability Diagram and predicted probability distribution for Uncalibrated vs. Platt vs. Isotonic."""
    from sklearn.calibration import calibration_curve

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.1))
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.2, label=r"Perfect Calibration ($y = x$)")

    styles = {
        "uncalibrated": (RED, "o", "Uncalibrated"),
        "sigmoid": (BLUE, "s", "Platt Sigmoid (85/15 OOF)"),
        "isotonic": (GREEN, "^", "Isotonic (85/15 OOF)"),
    }
    for method, (color, marker, title_lbl) in styles.items():
        if method not in val_probs_by_method:
            continue
        p = np.clip(np.asarray(val_probs_by_method[method], dtype=float), 0.0, 1.0)
        frac_pos, mean_pred = calibration_curve(y_val, p, n_bins=n_bins, strategy="quantile")
        row = cal_metrics_df[cal_metrics_df["calibration_method"] == method]
        if not row.empty:
            brier = float(row["val_brier_score"].iloc[0])
            ece = float(row["val_ece_10bins"].iloc[0])
            lbl = f"{title_lbl} (Brier = {brier:.4f}, ECE = {ece:.4f})"
        else:
            lbl = title_lbl
        ax1.plot(mean_pred, frac_pos, marker=marker, linewidth=2.0, color=color, label=lbl)
        ax2.hist(p, bins=30, range=(0.0, 1.0), histtype="step", linewidth=1.9, density=True, color=color, label=title_lbl)

    ax1.set_xlabel("Mean Predicted Late Probability")
    ax1.set_ylabel("Observed Late-Delivery Fraction")
    ax1.set_title(f"(a) Validation Reliability Diagram ({n_bins} Quantile Bins)", fontsize=10.5)
    ax1.grid(linestyle=":", alpha=0.5)
    ax1.legend(fontsize=7.9, loc="upper left", frameon=True)

    ax2.set_xlabel("Predicted Late Probability")
    ax2.set_ylabel("Probability Density")
    ax2.set_title("(b) Validation Predicted Probability Distribution", fontsize=10.5)
    ax2.grid(linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.3, frameon=True)

    pretty_lbl = pretty_model_name(model_label) if model_label else "Top Validation Candidate"
    fig.suptitle(f"Probability Calibration Diagnostics — {pretty_lbl}", fontsize=12.0, y=1.02)
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "04_calibration_curves.png", run_id=run_id)


def val_model_comparison_chart(
    val_df: pd.DataFrame,
    folder: Path,
    no_action_cost: float | None = None,
    run_id: str = "",
) -> Path:
    """Plot Validation PR-AUC and Total Business Cost (t = 0.50) across 5 model families x 3 imbalance strategies."""
    families = list(dict.fromkeys(val_df["model_family"].tolist()))
    strategies = ["default", "cost_weighted", "smotenc"]
    strat_colors = {"default": BLUE, "cost_weighted": ORANGE, "smotenc": GREEN}
    strat_labels = {"default": "Default", "cost_weighted": "Cost-Weighted (5:1)", "smotenc": "SMOTENC"}

    x = np.arange(len(families))
    width = 0.26
    offsets = [-width, 0.0, width]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.5))
    for strat, offset in zip(strategies, offsets):
        pr_vals, cost_vals = [], []
        for fam in families:
            hit = val_df[(val_df["model_family"] == fam) & (val_df["imbalance_strategy"] == strat)]
            pr_vals.append(float(hit["val_pr_auc"].iloc[0]) if not hit.empty else 0.0)
            cost_vals.append(float(hit["val_total_cost"].iloc[0]) if not hit.empty else 0.0)

        b1 = ax1.bar(x + offset, pr_vals, width=width, color=strat_colors[strat], label=strat_labels[strat])
        ax1.bar_label(b1, [f"{v:.3f}" for v in pr_vals], padding=3, fontsize=7.4, rotation=90)

        b2 = ax2.bar(x + offset, cost_vals, width=width, color=strat_colors[strat], label=strat_labels[strat])
        ax2.bar_label(b2, [f"{v:,.0f}" for v in cost_vals], padding=3, fontsize=7.2, rotation=90)

    fam_labels = [_FAMILY_NAMES.get(f, f.replace("_", " ").title()).replace(" ", "\n") for f in families]
    ax1.set_xticks(x, fam_labels, fontsize=8.8)
    ax1.set_ylim(0.0, max(val_df["val_pr_auc"].max() * 1.34, 0.24))
    ax1.set_xlabel("Model Family")
    ax1.set_ylabel("Validation PR-AUC")
    ax1.set_title("(a) Validation PR-AUC (Higher Is Better)", fontsize=10.6)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.3, loc="upper left", frameon=True)

    if no_action_cost is not None:
        ax2.axhline(
            no_action_cost,
            color="#444444",
            linestyle="--",
            linewidth=1.3,
            label=f"No-Intervention Baseline ({no_action_cost:,.0f})",
        )
    ax2.set_xticks(x, fam_labels, fontsize=8.8)
    ax2.set_ylim(0.0, val_df["val_total_cost"].max() * 1.30)
    _format_thousands(ax2, "y")
    ax2.set_xlabel("Model Family")
    ax2.set_ylabel("Total Business Cost")
    ax2.set_title("(b) Validation Total Business Cost (5:1 Penalty, Lower Is Better)", fontsize=10.6)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.1, loc="upper right", frameon=True)

    fig.suptitle(r"Validation Comparison Across 5 Model Families and 3 Imbalance Strategies ($t = 0.50$)", fontsize=12.2, y=1.01)
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "05_val_model_comparison.png", run_id=run_id)


# ==============================================================================
# PHASE 6 EVALUATION VISUALIZATIONS (>= 300 DPI)
# ==============================================================================


def eval_pr_curve_test(
    y_test: np.ndarray,
    probs_map: dict[str, np.ndarray],
    labels_map: dict[str, str],
    folder: Path,
    run_id: str = "",
) -> Path:
    """Plot Precision–Recall curves on the locked Test set; discrete hard-rule models shown as operating points."""
    from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

    fig, ax = plt.subplots(figsize=(9.0, 5.9))
    palette = [RED, BLUE, ORANGE, GREEN, PURPLE]
    discrete_markers = ["*", "D", "P", "X"]
    d_idx = 0
    base_rate = float(np.mean(y_test))
    ax.axhline(base_rate, color="#666666", linestyle="--", linewidth=1.2, label=f"No-Skill Base Rate ({base_rate:.4f})")

    for idx, (key, probs) in enumerate(probs_map.items()):
        p_arr = np.asarray(probs, dtype=float)
        pretty_lbl = pretty_model_name(labels_map.get(key, key))
        color = palette[idx % len(palette)]

        if len(np.unique(np.round(p_arr, 6))) <= 2:
            y_hat = (p_arr >= 0.5).astype(int)
            _, fp, fn, tp = confusion_matrix(y_test, y_hat, labels=[0, 1]).ravel()
            pt_rec = float(tp / max(tp + fn, 1))
            pt_prec = float(tp / max(tp + fp, 1))
            mk = discrete_markers[d_idx % len(discrete_markers)]
            d_idx += 1
            ax.scatter(
                [pt_rec],
                [pt_prec],
                marker=mk,
                s=190 if mk == "*" else 95,
                color=color,
                edgecolors="#222222",
                linewidths=0.7,
                zorder=6,
                label=f"{pretty_lbl} (Point: R = {pt_rec:.3f}, P = {pt_prec:.3f})",
            )
            ax.annotate(
                f"R={pt_rec:.2f}, P={pt_prec:.3f}",
                (pt_rec, pt_prec),
                textcoords="offset points",
                xytext=(0, -15 if pt_rec < 0.5 else 11),
                ha="center",
                fontsize=8.0,
                color=color,
                fontweight="bold",
            )
            continue

        prec, rec, _ = precision_recall_curve(y_test, p_arr)
        ap = float(average_precision_score(y_test, p_arr))
        lw = 2.6 if key == "champion" else 1.8
        ls = "-" if key == "champion" else "-."
        ax.plot(rec, prec, color=color, linewidth=lw, linestyle=ls, label=f"{pretty_lbl} (AP = {ap:.4f})")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.42)
    ax.set_xlabel("Recall (Sensitivity — Late Orders Caught)")
    ax.set_ylabel("Precision")
    ax.set_title("Locked Test Set — Precision–Recall Curves (Champion vs. Comparators)", fontsize=11.6)
    ax.grid(linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    return _save(fig, folder, "01_pr_curve_test.png", run_id=run_id)


def eval_roc_curve_test(
    y_test: np.ndarray,
    probs_map: dict[str, np.ndarray],
    labels_map: dict[str, str],
    folder: Path,
    run_id: str = "",
) -> Path:
    """Plot ROC curves on the locked Test set; discrete hard-rule models shown as operating points."""
    from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

    fig, ax = plt.subplots(figsize=(9.0, 5.9))
    palette = [RED, BLUE, ORANGE, GREEN, PURPLE]
    discrete_markers = ["*", "D", "P", "X"]
    d_idx = 0
    ax.plot([0, 1], [0, 1], color="#666666", linestyle="--", linewidth=1.2, label="Random Classifier (AUC = 0.5000)")

    for idx, (key, probs) in enumerate(probs_map.items()):
        p_arr = np.asarray(probs, dtype=float)
        pretty_lbl = pretty_model_name(labels_map.get(key, key))
        color = palette[idx % len(palette)]

        if len(np.unique(np.round(p_arr, 6))) <= 2:
            y_hat = (p_arr >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, y_hat, labels=[0, 1]).ravel()
            pt_fpr = float(fp / max(tn + fp, 1))
            pt_tpr = float(tp / max(tp + fn, 1))
            mk = discrete_markers[d_idx % len(discrete_markers)]
            d_idx += 1
            ax.scatter(
                [pt_fpr],
                [pt_tpr],
                marker=mk,
                s=200 if mk == "*" else 95,
                color=color,
                edgecolors="#222222",
                linewidths=0.7,
                zorder=6,
                label=f"{pretty_lbl} (Point: TPR = {pt_tpr:.3f}, FPR = {pt_fpr:.3f})",
            )
            ax.annotate(
                f"({pt_fpr:.2f}, {pt_tpr:.2f})",
                (pt_fpr, pt_tpr),
                textcoords="offset points",
                xytext=(-10, 8) if pt_tpr > 0.7 else (10, -10),
                ha="right" if pt_tpr > 0.7 else "left",
                fontsize=8.0,
                color=color,
                fontweight="bold",
            )
            continue

        fpr, tpr, _ = roc_curve(y_test, p_arr)
        auc_v = float(roc_auc_score(y_test, p_arr))
        lw = 2.6 if key == "champion" else 1.8
        ls = "-" if key == "champion" else "-."
        ax.plot(fpr, tpr, color=color, linewidth=lw, linestyle=ls, label=f"{pretty_lbl} (AUC = {auc_v:.4f})")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
    ax.set_title("Locked Test Set — ROC Curves (Champion vs. Comparators)", fontsize=11.6)
    ax.grid(linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.2, loc="lower right", frameon=True)
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    return _save(fig, folder, "02_roc_curve_test.png", run_id=run_id)


def eval_cost_vs_threshold(
    grid_51_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    folder: Path,
    champion_label: str = "",
    run_id: str = "",
) -> Path:
    """Plot Validation cost sweep (5:1) against Bayes threshold and sensitivity across 3:1, 5:1, and 10:1 ratios."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))

    row_51 = sensitivity_df[sensitivity_df["ratio_label"] == "5:1"].iloc[0]
    t_star = float(row_51["optimal_threshold"])
    t_bayes = float(row_51["bayes_threshold"])
    c_opt = float(row_51["cost_at_optimal_t"])
    c_no_act = float(row_51["no_intervention_cost"])

    ax1.plot(grid_51_df["threshold"], grid_51_df["total_cost"], linewidth=2.2, color=BLUE, label="Validation Cost Curve")
    ax1.axhline(c_no_act, color="#555555", linestyle="--", linewidth=1.2, label=f"No-Intervention Baseline ({c_no_act:,.0f})")
    ax1.axvline(t_star, color=RED, linestyle="-", linewidth=1.7, label=rf"Empirical $t^* = {t_star:.2f}$ (Cost: {c_opt:,.0f})")
    ax1.axvline(t_bayes, color=GREEN, linestyle=":", linewidth=1.9, label=rf"Theoretical $t_{{\mathrm{{Bayes}}}} = 1/6$ ({t_bayes:.3f})")
    ax1.scatter([t_star], [c_opt], color=RED, s=55, zorder=5)
    _format_thousands(ax1, "y")
    ax1.set_xlabel(r"Decision Threshold ($t$)")
    ax1.set_ylabel("Total Business Cost (Lower Is Better)")
    ax1.set_title("(a) Validation Cost Sweep (5:1 FN:FP Penalty)", fontsize=10.6)
    ax1.grid(linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.2, loc="upper right", frameon=True)

    ratios = sensitivity_df["ratio_label"].tolist()
    x = np.arange(len(ratios))
    w = 0.27
    b1 = ax2.bar(x - w, sensitivity_df["cost_at_optimal_t"], width=w, color=GREEN, label=r"Empirical $t^*$ (Val)")
    b2 = ax2.bar(x, sensitivity_df["cost_at_bayes_t"], width=w, color=BLUE, label=r"Theoretical $t_{\mathrm{Bayes}}$")
    b3 = ax2.bar(x + w, sensitivity_df["no_intervention_cost"], width=w, color="#999999", label="No-Intervention Baseline")
    for bars in (b1, b2, b3):
        ax2.bar_label(bars, [f"{v:,.0f}" for v in bars.datavalues], padding=3, fontsize=7.6)

    x_lbls = [
        f"{r}\n" + rf"($t^*={o:.2f}$ vs. $t_{{\mathrm{{B}}}}={b:.2f}$)"
        for r, o, b in zip(ratios, sensitivity_df["optimal_threshold"], sensitivity_df["bayes_threshold"])
    ]
    ax2.set_xticks(x, x_lbls, fontsize=8.4)
    ax2.set_ylim(0.0, float(sensitivity_df[["cost_at_optimal_t", "cost_at_bayes_t", "no_intervention_cost"]].max().max()) * 1.24)
    _format_thousands(ax2, "y")
    ax2.set_xlabel("FN:FP Penalty Ratio")
    ax2.set_ylabel("Total Business Cost (Lower Is Better)")
    ax2.set_title("(b) Sensitivity Across Penalty Ratios (3:1, 5:1, 10:1)", fontsize=10.6)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.2, loc="upper left", frameon=True)

    pretty_champ = pretty_model_name(champion_label) if champion_label else "Champion Model"
    fig.suptitle(f"Cost-Sensitive Threshold Optimization on Validation — {pretty_champ}", fontsize=12.0, y=1.01)
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "03_cost_vs_threshold_val.png", run_id=run_id)


def eval_learning_curve(
    lc_df: pd.DataFrame,
    folder: Path,
    champion_label: str = "",
    run_id: str = "",
) -> Path:
    """Plot expanding-prefix temporal Learning Curve (10% -> 100% of Training set) evaluated on Validation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    pct = lc_df["fraction"].to_numpy() * 100.0

    ax1.plot(pct, lc_df["train_pr_auc"], marker="o", linestyle="--", linewidth=2.0, color=BLUE, label="Training")
    ax1.plot(pct, lc_df["val_pr_auc"], marker="s", linestyle="-", linewidth=2.2, color=RED, label="Validation")
    for x_v, y_v in zip(pct, lc_df["val_pr_auc"]):
        ax1.annotate(f"{y_v:.3f}", (x_v, y_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.2)
    ax1.set_ylim(lc_df["val_pr_auc"].min() * 0.85, max(lc_df["train_pr_auc"].max(), lc_df["val_pr_auc"].max()) * 1.12)
    ax1.set_xlabel("Training Set Prefix Used (%)")
    ax1.set_ylabel("PR-AUC")
    ax1.set_title("(a) PR-AUC Convergence", fontsize=10.6)
    ax1.grid(linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5, frameon=True)

    ax2.plot(pct, lc_df["train_roc_auc"], marker="o", linestyle="--", linewidth=2.0, color=BLUE, label="Training")
    ax2.plot(pct, lc_df["val_roc_auc"], marker="s", linestyle="-", linewidth=2.2, color=GREEN, label="Validation")
    for x_v, y_v, tr_v in zip(pct, lc_df["val_roc_auc"], lc_df["train_roc_auc"]):
        dy = -15 if abs(tr_v - y_v) < 0.02 and tr_v >= y_v else 8
        ax2.annotate(f"{y_v:.3f}", (x_v, y_v), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.2)
    ax2.set_ylim(lc_df["val_roc_auc"].min() * 0.96, max(lc_df["train_roc_auc"].max(), lc_df["val_roc_auc"].max()) * 1.04)
    ax2.set_xlabel("Training Set Prefix Used (%)")
    ax2.set_ylabel("ROC-AUC")
    ax2.set_title("(b) ROC-AUC Convergence", fontsize=10.6)
    ax2.grid(linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5, frameon=True)

    pretty_champ = pretty_model_name(champion_label) if champion_label else "Champion Model"
    fig.suptitle(f"Temporal Learning Curves (Bias–Variance Check) — {pretty_champ}", fontsize=12.0, y=1.02)
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "04_learning_curve.png", run_id=run_id)


def eval_bootstrap_ci(
    boot_df: pd.DataFrame,
    folder: Path,
    run_id: str = "",
) -> Path:
    """Plot 99% Paired Bootstrap confidence intervals for Delta PR-AUC and Delta Total Business Cost on Test."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2))
    y_pos = np.arange(len(boot_df))
    labels = [f"vs. {pretty_model_name(k)}" for k in boot_df["comparator_key"]]

    d_pr = boot_df["obs_delta_pr_auc"].to_numpy()
    err_pr_lo = np.maximum(0.0, d_pr - boot_df["ci_pr_auc_low"].to_numpy())
    err_pr_hi = np.maximum(0.0, boot_df["ci_pr_auc_high"].to_numpy() - d_pr)
    ax1.axvline(0.0, color="#555555", linestyle="--", linewidth=1.2)
    ax1.errorbar(d_pr, y_pos, xerr=[err_pr_lo, err_pr_hi], fmt="o", color=BLUE, ecolor=BLUE, elinewidth=2.2, capsize=5)
    for i, (val, p_adj) in enumerate(zip(d_pr, boot_df["p_value_pr_auc_holm"])):
        ax1.annotate(
            rf"{val:+.4f} ($p_{{\mathrm{{Holm}}}} = {p_adj:.4f}$)",
            (val, i),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.1,
        )
    ax1.set_yticks(y_pos, labels, fontsize=8.6)
    ax1.set_ylim(-0.55, len(boot_df) - 0.30)
    ax1.margins(x=0.16)
    ax1.set_xlabel(r"$\Delta$ PR-AUC (Champion $-$ Comparator)")
    ax1.set_title(r"(a) Difference in PR-AUC ($\Delta\mathrm{PR\text{-}AUC} > 0$ Favors Champion)", fontsize=10.3)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    d_cost = boot_df["obs_delta_cost"].to_numpy()
    err_c_lo = np.maximum(0.0, d_cost - boot_df["ci_cost_low"].to_numpy())
    err_c_hi = np.maximum(0.0, boot_df["ci_cost_high"].to_numpy() - d_cost)
    ax2.axvline(0.0, color="#555555", linestyle="--", linewidth=1.2)
    ax2.errorbar(d_cost, y_pos, xerr=[err_c_lo, err_c_hi], fmt="s", color=RED, ecolor=RED, elinewidth=2.2, capsize=5)
    for i, (val, p_adj, pct) in enumerate(zip(d_cost, boot_df["p_value_cost_holm"], boot_df["cost_reduction_pct"])):
        ax2.annotate(
            rf"{val:+,.0f} ({pct:+.1f}%, $p_{{\mathrm{{Holm}}}} = {p_adj:.4f}$)",
            (val, i),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.1,
        )
    ax2.set_yticks(y_pos, labels, fontsize=8.6)
    ax2.set_ylim(-0.55, len(boot_df) - 0.30)
    ax2.margins(x=0.30)
    _format_thousands(ax2, "x")
    ax2.set_xlabel(r"$\Delta$ Total Business Cost (Champion $-$ Comparator)")
    ax2.set_title(r"(b) Difference in Business Cost ($\Delta\mathrm{Cost} < 0$ Favors Champion)", fontsize=10.3)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    fig.suptitle(
        r"Paired Bootstrap Significance Tests on Locked Test Set ($b = 10{,}000$, 99% CI, Holm–Bonferroni)",
        fontsize=12.0,
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "05_bootstrap_ci_test.png", run_id=run_id)


def eval_confusion_matrix_test(
    test_metrics_df: pd.DataFrame,
    folder: Path,
    run_id: str = "",
) -> Path:
    """Plot side-by-side 2x2 Confusion Matrix heatmaps on the locked Test set (Champion vs. Baseline 0)."""
    rows = test_metrics_df.reset_index(drop=True)
    n_panels = max(1, len(rows))
    fig, axes = plt.subplots(1, n_panels, figsize=(5.8 * n_panels, 5.0), sharey=True)
    if n_panels == 1:
        axes = [axes]

    cell_tags = np.array([
        ["TN\n(Correct On-Time)", "FP — Type I Error\n(Cost = 1)"],
        ["FN — Type II Error\n(Cost = 5)", "TP\n(Caught Late)"],
    ])
    pretty_titles = {
        "champion": "(a) Champion: MLP (5-Fold OOF, Sigmoid)",
        "baseline0_rule": "(b) Baseline 0: Rule-Based Heuristic",
        "baseline1_raw_cart": "Baseline 1: Unpruned CART",
    }

    for idx, (ax, (_, row)) in enumerate(zip(axes, rows.iterrows())):
        tn = int(row["test_tn"])
        fp = int(row["test_fp"])
        fn = int(row["test_fn"])
        tp = int(row["test_tp"])
        cm = np.array([[tn, fp], [fn, tp]], dtype=int)
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(2):
            for j in range(2):
                txt_color = "white" if cm_pct[i, j] > 0.55 else "#111111"
                ax.text(
                    j,
                    i,
                    f"{cell_tags[i, j]}\n{cm[i, j]:,}\n({100.0 * cm_pct[i, j]:.1f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=8.8,
                    fontweight="bold",
                )
        ax.set_xticks([0, 1], ["Predicted: On-Time", "Predicted: Late"])
        ax.set_yticks([0, 1], [f"Actual: On-Time\n(n = {tn + fp:,})", f"Actual: Late\n(n = {fn + tp:,})"])
        ax.set_xlabel("Predicted Delivery Outcome")
        if idx == 0:
            ax.set_ylabel("Actual Delivery Outcome")
        thr = float(row["threshold_used"])
        cost_val = float(row["test_total_cost"])
        m_key = str(row.get("model_key", ""))
        base_t = pretty_titles.get(m_key, pretty_model_name(str(row.get("model_label", m_key))))
        thr_sym = r"t^*" if m_key == "champion" else "t"
        ax.set_title(rf"{base_t}" + "\n" + rf"(${thr_sym} = {thr:.2f}$, Total Cost = {cost_val:,.0f})", fontsize=10.2)

    fig.suptitle(
        "Locked Test Set — Confusion Matrices and Error Breakdown (5:1 FN:FP Penalty)",
        fontsize=12.0,
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "06_confusion_matrix_test.png", run_id=run_id)


# ==============================================================================
# PHASE 7 EXPLAINABILITY & REGIONAL FAIRNESS VISUALIZATIONS (>= 300 DPI)
# ==============================================================================


def explain_dt_top3_tree(
    fitted_tree: object,
    feature_names: Sequence[str],
    folder: Path,
    run_id: str = "",
) -> Path:
    """Plot the top 3 levels of the pruned CART Decision Tree with human-readable feature names."""
    from sklearn.tree import plot_tree

    pretty_names = [pretty_feature_name(f) for f in feature_names]
    fig, ax = plt.subplots(figsize=(17.2, 8.0))
    plot_tree(
        fitted_tree,
        max_depth=3,
        feature_names=pretty_names,
        class_names=["On-Time", "Late"],
        filled=True,
        rounded=True,
        proportion=True,
        precision=2,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(
        "Layer 1 Explainability — Pruned CART Top 3 Decision Levels (Cost-Weighted 5:1, Standardized Feature Scale)",
        fontsize=12.2,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    return _save(fig, folder, "01_dt_top3_rules.png", run_id=run_id)


def explain_lr_top15_log_odds(
    lr_top15_df: pd.DataFrame,
    folder: Path,
    run_id: str = "",
) -> Path:
    """Plot diverging horizontal bar chart of Top 15 Logistic Regression log-odds coefficients."""
    df = lr_top15_df.iloc[::-1].reset_index(drop=True)
    colors = [RED if c > 0 else BLUE for c in df["coef_log_odds"]]
    labels = [pretty_feature_name(f) for f in df["feature"]]

    fig, ax = plt.subplots(figsize=(11.2, 6.6))
    bars = ax.barh(labels, df["coef_log_odds"], color=colors, height=0.68)
    ax.axvline(0.0, color="#333333", linewidth=1.1)

    for bar, coef, or_val in zip(bars, df["coef_log_odds"], df["odds_ratio"]):
        offset = 0.018 if coef >= 0 else -0.018
        ha = "left" if coef >= 0 else "right"
        ax.text(
            coef + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{coef:+.3f} (OR = {or_val:.2f})",
            va="center",
            ha=ha,
            fontsize=8.3,
        )

    max_abs = max(float(df["coef_log_odds"].abs().max()), 0.25)
    ax.set_xlim(-max_abs * 1.48, max_abs * 1.48)
    ax.set_xlabel(r"Standardized Log-Odds Coefficient ($\beta$)")
    ax.set_ylabel("Feature")
    ax.set_title("Layer 2 Explainability — Logistic Regression (L1) Top 15 Log-Odds Coefficients", fontsize=11.6)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(
        handles=[
            Patch(facecolor=RED, label="Increases Late-Delivery Risk"),
            Patch(facecolor=BLUE, label="Decreases Late-Delivery Risk"),
        ],
        loc="lower right",
        fontsize=8.5,
        frameon=True,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    return _save(fig, folder, "02_lr_top15_log_odds.png", run_id=run_id)


def explain_shap_summary_global(
    shap_values: np.ndarray,
    X_explain_df: pd.DataFrame,
    global_imp_df: pd.DataFrame,
    folder: Path,
    top_k: int = 15,
    run_id: str = "",
) -> Path:
    """Plot 2-panel Champion Global SHAP summary: (a) Top 15 Mean |SHAP| and (b) Directional Beeswarm."""
    top_feats = global_imp_df["feature"].head(top_k).tolist()[::-1]
    pretty_top = [pretty_feature_name(f) for f in top_feats]
    feat_to_idx = {col: idx for idx, col in enumerate(X_explain_df.columns)}
    rng = np.random.default_rng(42)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.8), gridspec_kw={"width_ratios": [1.0, 1.25]}, sharey=True)

    sub_imp = global_imp_df.set_index("feature").loc[top_feats]
    bar_colors = [RED if d == "increases_late_prob" else BLUE for d in sub_imp["direction"]]
    y_pos = np.arange(len(top_feats))
    bars = ax1.barh(y_pos, sub_imp["mean_abs_shap"], color=bar_colors, height=0.68)
    for bar, val in zip(bars, sub_imp["mean_abs_shap"]):
        ax1.text(val + 0.0008, bar.get_y() + bar.get_height() / 2.0, f"{val:.4f}", va="center", ha="left", fontsize=8.1)
    ax1.set_yticks(y_pos, pretty_top, fontsize=8.6)
    ax1.set_xlim(0.0, float(sub_imp["mean_abs_shap"].max()) * 1.26)
    ax1.set_xlabel(r"Mean $|\mathrm{SHAP}|$ (Impact on $P(\mathrm{Late})$)")
    ax1.set_ylabel("Feature")
    ax1.set_title(f"(a) Top {top_k} Features by Mean |SHAP|", fontsize=10.6)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    ax2.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1)
    sc = None
    for row_i, feat in enumerate(top_feats):
        col_idx = feat_to_idx[feat]
        sv = shap_values[:, col_idx]
        fv = X_explain_df.iloc[:, col_idx].to_numpy(dtype=float)
        lo, hi = np.nanpercentile(fv, 2), np.nanpercentile(fv, 98)
        f_norm = np.clip((fv - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        jitter = rng.uniform(-0.22, 0.22, size=len(sv))
        sc = ax2.scatter(sv, np.full_like(sv, row_i, dtype=float) + jitter, c=f_norm, cmap="coolwarm", s=14, alpha=0.82, edgecolors="none")

    ax2.set_xlabel(r"SHAP Value (Contribution to $P(\mathrm{Late})$)")
    ax2.set_title("(b) Directional Impact Across Orders", fontsize=10.6)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    if sc is not None:
        cbar = fig.colorbar(sc, ax=ax2, fraction=0.04, pad=0.02)
        cbar.set_label("Relative Feature Value (Low to High)", fontsize=8.6)

    fig.suptitle("Layer 3 Explainability — Champion Global SHAP Feature Attribution (MLP, Test Sample)", fontsize=12.0, y=1.01)
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "03_shap_summary_global.png", run_id=run_id)


def explain_shap_waterfall_local(
    local_cases: Sequence[dict],
    feature_names: Sequence[str],
    folder: Path,
    top_k: int = 8,
    run_id: str = "",
) -> Path:
    """Plot local SHAP contribution waterfalls for representative TP, FN, and FP Test orders."""
    n_cases = max(1, len(local_cases))
    fig, axes = plt.subplots(1, n_cases, figsize=(5.8 * n_cases, 5.6))
    if n_cases == 1:
        axes = [axes]

    case_titles = {"TP": "True Positive", "FN": "False Negative", "FP": "False Positive"}
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]

    for idx, (ax, case) in enumerate(zip(axes, local_cases)):
        sv = np.asarray(case["shap_values"], dtype=float)
        top_idx = np.argsort(-np.abs(sv))[:top_k][::-1]
        names = [pretty_feature_name(feature_names[i]) for i in top_idx]
        vals = sv[top_idx]
        colors = [RED if v >= 0 else BLUE for v in vals]

        bars = ax.barh(names, vals, color=colors, height=0.65)
        ax.axvline(0.0, color="#444444", linewidth=1.0)
        max_v = max(float(np.max(np.abs(vals))), 0.01)
        for bar, v in zip(bars, vals):
            ha = "left" if v >= 0 else "right"
            off = max_v * 0.035 if v >= 0 else -max_v * 0.035
            ax.text(v + off, bar.get_y() + bar.get_height() / 2.0, f"{v:+.4f}", va="center", ha=ha, fontsize=7.9)
        ax.set_xlim(-max_v * 1.68, max_v * 1.68)
        ax.set_xlabel(r"SHAP Contribution to $P(\mathrm{Late})$")
        tag_full = case_titles.get(str(case["case_type"]), str(case["case_type"]))
        p_lbl = panel_tags[idx] if idx < len(panel_tags) else ""
        ax.set_title(
            f"{p_lbl} {tag_full} (Order {case['order_id'][:8]}, {case['seller_state']}→{case['customer_state']})\n"
            + rf"$y = {case['is_late']},\ \hat{{p}} = {case['prob_late']:.3f}\ (\mathbb{{E}}[p] = {case['expected_value']:.3f},\ t^* = {case['threshold_used']:.2f})$",
            fontsize=9.2,
        )
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Layer 3 Explainability — Champion Local SHAP Attributions for Representative Test Orders",
        fontsize=11.8,
        y=1.02,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "04_shap_waterfall_local.png", run_id=run_id)


def explain_fairness_by_region(
    fairness_df: pd.DataFrame,
    disparity: dict,
    folder: Path,
    run_id: str = "",
) -> Path:
    """Plot 2-panel RQ4 Regional Fairness Audit: (a) Core SP/RJ vs. Remote N/NE, (b) 5 Brazilian Macro-Regions."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5))

    rq4 = fairness_df[fairness_df["group_scheme"] == "rq4_core_vs_remote"].reset_index(drop=True)
    x1 = np.arange(len(rq4))
    w1 = 0.25
    b_rec = ax1.bar(x1 - w1, rq4["recall"] * 100.0, width=w1, color=GREEN, label="Recall (TPR)")
    b_fnr = ax1.bar(x1, rq4["fnr"] * 100.0, width=w1, color=RED, label="FNR (Missed Late)")
    b_fpr = ax1.bar(x1 + w1, rq4["fpr"] * 100.0, width=w1, color=BLUE, label="FPR (False Alarm)")
    for bars in (b_rec, b_fnr, b_fpr):
        ax1.bar_label(bars, [f"{v:.1f}%" for v in bars.datavalues], padding=3, fontsize=8.0)

    tier_map = {
        "Core_Hubs (SP, RJ)": "Core Hubs (SP, RJ)",
        "Other_States (South/CW/MG/ES)": "Other States (South/CW/MG/ES)",
        "Remote (North & Northeast)": "Remote (North/NE)",
    }
    x1_lbls = [
        f"{tier_map.get(str(g), str(g))}\n(n = {int(n):,}; Late = {100.0 * lr:.1f}%)"
        for g, n, lr in zip(rq4["region_group"], rq4["n_orders"], rq4["late_rate"])
    ]
    ax1.set_xticks(x1, x1_lbls, fontsize=8.4)
    ax1.set_ylim(0.0, 118.0)
    ax1.set_xlabel("Regional Tier")
    ax1.set_ylabel("Metric Rate (%)")
    d_fnr = 100.0 * float(disparity.get("delta_fnr_remote_minus_core", 0.0))
    d_fpr = 100.0 * float(disparity.get("delta_fpr_remote_minus_core", 0.0))
    p_fnr = float(disparity.get("fnr_p_value", 1.0))
    p_fpr = float(disparity.get("fpr_p_value", 1.0))
    p_txt = r"p < 0.0001" if (p_fnr < 1e-4 and p_fpr < 1e-4) else rf"p_{{\mathrm{{FNR}}}}={p_fnr:.4f},\ p_{{\mathrm{{FPR}}}}={p_fpr:.4f}"
    ax1.set_title(
        rf"(a) Core vs. Remote Tiers ($\Delta\mathrm{{FNR}} = {d_fnr:+.1f}$ pp, $\Delta\mathrm{{FPR}} = {d_fpr:+.1f}$ pp, ${p_txt}$)",
        fontsize=9.8,
    )
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.3, loc="upper right", frameon=True)

    reg5 = fairness_df[fairness_df["group_scheme"] == "macro_region_5"].sort_values("fnr", ascending=False).reset_index(drop=True)
    x2 = np.arange(len(reg5))
    w2 = 0.34
    b2_fnr = ax2.bar(x2 - w2 / 2, reg5["fnr"] * 100.0, width=w2, color=RED, label="FNR (Missed Late)")
    b2_fpr = ax2.bar(x2 + w2 / 2, reg5["fpr"] * 100.0, width=w2, color=BLUE, label="FPR (False Alarm)")
    for bars in (b2_fnr, b2_fpr):
        ax2.bar_label(bars, [f"{v:.1f}%" for v in bars.datavalues], padding=3, fontsize=8.0)

    x2_lbls = [
        f"{_REGION_NAMES.get(str(g), str(g).replace('_', ' ').title())}\n(n = {int(n):,})"
        for g, n in zip(reg5["region_group"], reg5["n_orders"])
    ]
    ax2.set_xticks(x2, x2_lbls, fontsize=8.5)
    ax2.set_ylim(0.0, 118.0)
    ax2.set_xlabel("Brazilian Macro-Region")
    ax2.set_ylabel("Error Rate (%)")
    ax2.set_title("(b) Disaggregated Error Rates Across Five Brazilian Macro-Regions", fontsize=10.2)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.3, loc="upper right", frameon=True)

    fig.suptitle(r"RQ4 Regional Fairness Audit on Locked Test Set — Champion MLP ($t^* = 0.21$)", fontsize=12.0, y=1.01)
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    return _save(fig, folder, "05_fairness_by_region.png", run_id=run_id)
