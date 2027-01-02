"""Phase 2 EDA visualizations (>= 300 DPI) saved under reports/figures/eda/."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BLUE, ORANGE = "#4C72B0", "#DD8452"


def _save(fig: plt.Figure, folder: Path, name: str, run_id: str = "") -> Path:
    if run_id:
        fig.text(
            0.99,
            0.005,
            f"Run_ID: {run_id}",
            ha="right",
            va="bottom",
            fontsize=7.5,
            color="#555555",
        )
    out = folder / name
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def label_distribution(
    df: pd.DataFrame,
    folder: Path,
    target_col: str = "is_late",
    run_id: str = "",
) -> Path:
    """Plot bar chart of on-time vs. late order counts and percentages.

    What: Visualizes class imbalance for calendar-date late delivery target.
    Why: Documents exact positive class prevalence (~6.77%) for cost-sensitive modeling.
    Input: df (DataFrame), folder (Path), target_col (str), run_id (str).
    Output: Path to saved 300-DPI PNG figure.
    How: Counts target_col classes, renders annotated bars, and saves 01_label_distribution.png.
    """
    counts = df[target_col].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    bars = ax.bar(["On-time (is_late=0)", "Late (is_late=1)"], counts, color=[BLUE, ORANGE])
    ax.bar_label(bars, [f"{v:,} ({v / counts.sum():.2%})" for v in counts], padding=4)
    ax.set_ylim(0, counts.max() * 1.14)
    ax.set_title("Label Distribution (Calendar Date Comparison)")
    ax.set_ylabel("Number of Orders")
    return _save(fig, folder, "01_label_distribution.png", run_id=run_id)


def monthly_trend(
    monthly: pd.DataFrame,
    val_start: pd.Timestamp,
    test_start: pd.Timestamp,
    folder: Path,
    min_orders: int = 100,
    run_id: str = "",
) -> Path:
    """Plot monthly late rate and order volume with Black Friday, strike, and split markers.

    What: Renders dual-panel monthly late rate line plot and order volume bar chart.
    Why: Guides locking the 70-15-15 temporal split dates and documents seasonal regime shifts.
    Input: monthly (DataFrame), val_start (Timestamp), test_start (Timestamp), folder (Path), min_orders (int), run_id (str).
    Output: Path to saved 300-DPI PNG figure.
    How: Filters months with >= min_orders, annotates 2017-11 and 2018-03/05 events, draws split lines.
    """
    m = monthly[monthly["n_orders"] >= min_orders].reset_index(drop=True)
    x = np.arange(len(m))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True)

    top.plot(x, m["late_rate"] * 100.0, marker="o", linewidth=2, color=ORANGE)
    top.set_ylabel("Late Rate (%)")
    top.set_ylim(0, m["late_rate"].max() * 128.0)
    top.set_title(f"Monthly Late Rate & Order Volume by Approval Month (months >= {min_orders} orders)")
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
                arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.8},
            )

    bottom.bar(x, m["n_orders"], color=BLUE)
    bottom.set_ylabel("Orders")
    bottom.set_xticks(x, m["month"], rotation=45, ha="right")
    bottom.grid(axis="y", linestyle=":", alpha=0.5)

    for day, label in [(val_start, "Val start"), (test_start, "Test start")]:
        month = str(day.to_period("M"))
        hit = m.index[m["month"] == month]
        if len(hit):
            pos = hit[0] - 0.5 + (day.day - 1) / day.days_in_month
            for ax in (top, bottom):
                ax.axvline(pos, color="#444444", linestyle="--", linewidth=1.2)
            top.text(
                pos + 0.12,
                m["late_rate"].max() * 114.0,
                f"{label}\n({day.date()})",
                fontsize=8.5,
                va="top",
            )

    fig.tight_layout(rect=[0, 0.02, 1, 1])
    return _save(fig, folder, "02_monthly_late_rate.png", run_id=run_id)


def state_heatmap(
    train: pd.DataFrame,
    folder: Path,
    target_col: str = "is_late",
    top_n: int = 10,
    min_orders: int = 30,
    run_id: str = "",
) -> Path:
    """Plot Train-only late-rate heatmap across top seller and customer states.

    What: Computes pairwise (seller_state, customer_state) late rate on Train.
    Why: Identifies high-delay interstate logistics corridors without peeking at Val/Test.
    Input: train (DataFrame), folder (Path), target_col (str), top_n (int), min_orders (int), run_id (str).
    Output: Path to saved 300-DPI PNG figure.
    How: Masks pairs with < min_orders and plots seaborn heatmap.
    """
    sellers = train["seller_state"].value_counts().head(top_n).index
    customers = train["customer_state"].value_counts().head(top_n).index
    d = train[train["seller_state"].isin(sellers) & train["customer_state"].isin(customers)]
    g = d.groupby(["seller_state", "customer_state"])[target_col]
    rate = (g.mean().where(g.size() >= min_orders) * 100.0).unstack().reindex(
        index=sellers, columns=customers
    )

    fig, ax = plt.subplots(figsize=(10.2, 7.2))
    sns.heatmap(
        rate,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "Late Rate (%)"},
    )
    ax.set_title(f"Late Rate by Seller-Customer State Pair (Train only, blank: < {min_orders} orders)")
    ax.set_xlabel("Customer State")
    ax.set_ylabel("Seller State")
    return _save(fig, folder, "03_state_pair_heatmap.png", run_id=run_id)


def distance_by_class(
    train: pd.DataFrame,
    folder: Path,
    target_col: str = "is_late",
    run_id: str = "",
) -> Path:
    """Plot Train-only Haversine distance density histograms by delivery outcome.

    What: Compares Haversine shipping distance distributions between on-time and late orders.
    Why: Validates spatial separation signal before designing interaction features.
    Input: train (DataFrame), folder (Path), target_col (str), run_id (str).
    Output: Path to saved 300-DPI PNG figure.
    How: Plots step histograms up to 99.5th percentile on Train with class medians in legend.
    """
    d = train.dropna(subset=["distance_km"])
    bins = np.linspace(0, d["distance_km"].quantile(0.995), 50)
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for value, label, color in [(0, "On-time", BLUE), (1, "Late", ORANGE)]:
        s = d.loc[d[target_col] == value, "distance_km"]
        ax.hist(
            s,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2,
            color=color,
            label=f"{label} (median {s.median():.0f} km)",
        )
    ax.set_title("Haversine Distance Distribution by Class (Train only)")
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Density")
    ax.legend()
    return _save(fig, folder, "04_distance_by_class.png", run_id=run_id)


def correlation(
    train: pd.DataFrame,
    columns: Sequence[str],
    folder: Path,
    run_id: str = "",
) -> Path:
    """Plot Train-only Spearman rank correlation heatmap for numeric features and target.

    What: Computes lower-triangular Spearman correlation matrix on Train.
    Why: Detects multicollinearity (e.g. total_price vs total_payment) and monotonic associations.
    Input: train (DataFrame), columns (sequence of column names), folder (Path), run_id (str).
    Output: Path to saved 300-DPI PNG figure.
    How: Evaluates df[columns].corr(method='spearman') and renders annotated heatmap.
    """
    corr = train[list(columns)].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11.5, 9.2))
    sns.heatmap(
        corr,
        mask=np.triu(np.ones_like(corr, dtype=bool), k=1),
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Spearman Correlation: Numeric Features & Target (Train only)")
    return _save(fig, folder, "05_correlation.png", run_id=run_id)
