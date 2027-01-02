"""Phase 3b: Train-only preprocessing pipeline and SMOTENC support.

Standard Phase 4-5 entrypoint:
    make_pipeline(model=estimator, use_smote=(strategy == "smotenc"), cfg=cfg) -> imblearn.Pipeline.
Handoff 1 contract:
    build_preprocessor(numeric_cols, categorical_cols, cfg) -> unfitted sklearn Pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.utils import load_config

LOG_FEATURES = {
    "distance_km",
    "approval_delay_hours",
    "total_price",
    "total_freight",
    "total_weight_g",
    "volume_cm3",
    "density",
    "n_items",
    "seller_past_orders",
    "km_per_promised_day",
    "freight_per_km",
}
FREQUENCY_FEATURES = {"seller_state", "customer_state"}


class DomainCleaner(BaseEstimator, TransformerMixin):
    """Train-only cleaner: corridor/category imputation, consistent derived recomputation, top-N & state freq."""

    def __init__(
        self,
        numeric_cols: Sequence[str],
        categorical_cols: Sequence[str],
        binary_cols: Sequence[str],
        top_categories: int = 20,
    ) -> None:
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.binary_cols = list(binary_cols)
        self.top_categories = top_categories

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DomainCleaner":
        """Fit Train-only medians, top categories, and state frequencies.

        What: Learns imputation medians, top-N categories, and state frequencies from Train data only.
        Why: Prevents Val/Test leakage in missingness handling and high-cardinality encoding.
        Input: X (pd.DataFrame), y (optional target).
        Output: fitted DomainCleaner instance.
        How: Masks total_weight_g <= 0 as NaN, then aggregates Train medians globally, by category, and by state corridor.
        """
        df = X.copy()
        if "total_weight_g" in df.columns:
            df["total_weight_g"] = df["total_weight_g"].where(df["total_weight_g"] > 0)
        self.impute_cols_ = [c for c in self.numeric_cols if c in df.columns]
        self.medians_ = df[self.impute_cols_].median()

        self.has_category_ = "product_category" in df.columns
        if self.has_category_:
            self.category_medians_ = df.groupby("product_category")[self.impute_cols_].median()
            self.top_ = (
                df["product_category"]
                .value_counts()
                .head(self.top_categories)
                .index.tolist()
            )
        else:
            self.category_medians_ = pd.DataFrame()
            self.top_ = []

        self.has_corridor_ = (
            "distance_km" in self.impute_cols_
            and "seller_state" in df.columns
            and "customer_state" in df.columns
        )
        if self.has_corridor_:
            self.corridor_distance_medians_ = (
                df.groupby(["seller_state", "customer_state"])["distance_km"].median().to_dict()
            )
        else:
            self.corridor_distance_medians_ = {}

        self.freq_cols_ = [
            c for c in self.categorical_cols if c in FREQUENCY_FEATURES and c in df.columns
        ]
        self.frequencies_ = {
            col: df[col].value_counts(normalize=True).to_dict() for col in self.freq_cols_
        }
        self.add_weight_flag_ = (
            "total_weight_g" in self.impute_cols_ and "weight_missing" not in self.binary_cols
        )
        self.add_distance_flag_ = (
            "distance_km" in self.impute_cols_ and "distance_missing" not in self.binary_cols
        )
        self.extra_flags_ = (["weight_missing"] if self.add_weight_flag_ else []) + (
            ["distance_missing"] if self.add_distance_flag_ else []
        )
        self.output_cols_ = (
            list(self.numeric_cols)
            + list(self.categorical_cols)
            + list(self.binary_cols)
            + self.extra_flags_
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values, recompute derived interaction ratios, and encode states/categories.

        What: Cleans raw features into a consistent DataFrame free of numeric NaNs and physical contradictions.
        Why: Ensures imputed distance/weight rows have matching km_per_promised_day, freight_per_km, and density.
        Input: X (pd.DataFrame).
        Output: pd.DataFrame with columns self.output_cols_.
        How: Masks total_weight_g <= 0, fills corridor/category/global medians, then recomputes derived ratios.
        """
        df = X.copy()
        if "total_weight_g" in df.columns:
            df["total_weight_g"] = df["total_weight_g"].where(df["total_weight_g"] > 0)

        missing_dist = (
            df["distance_km"].isna()
            if "distance_km" in df.columns
            else pd.Series(False, index=df.index)
        )
        missing_weight_or_vol = (
            (df["total_weight_g"].isna() | df["volume_cm3"].isna())
            if ("total_weight_g" in df.columns and "volume_cm3" in df.columns)
            else pd.Series(False, index=df.index)
        )

        if self.add_weight_flag_:
            df["weight_missing"] = df["total_weight_g"].isna().astype("int8")
        if self.add_distance_flag_:
            df["distance_missing"] = missing_dist.astype("int8")

        if self.has_corridor_ and missing_dist.any():
            corridor_vals = pd.Series(
                [
                    self.corridor_distance_medians_.get((s, c), np.nan)
                    for s, c in zip(df["seller_state"], df["customer_state"])
                ],
                index=df.index,
                dtype="float64",
            )
            df["distance_km"] = df["distance_km"].fillna(corridor_vals)

        primary_cols = [c for c in self.impute_cols_ if c not in {"km_per_promised_day", "freight_per_km", "density"}]
        derived_cols = [c for c in ("km_per_promised_day", "freight_per_km", "density") if c in self.impute_cols_]

        for col in primary_cols:
            if df[col].isna().any():
                if self.has_category_ and col in self.category_medians_.columns:
                    by_cat = df["product_category"].map(self.category_medians_[col])
                    df[col] = df[col].fillna(by_cat)
                df[col] = df[col].fillna(self.medians_[col])

        # Recompute derived interaction features so imputed rows stay physically consistent
        if "km_per_promised_day" in derived_cols and "distance_km" in df.columns and "promised_days" in df.columns:
            mask = missing_dist | df["km_per_promised_day"].isna()
            if mask.any():
                df.loc[mask, "km_per_promised_day"] = (
                    df.loc[mask, "distance_km"] / df.loc[mask, "promised_days"].clip(lower=1)
                )

        if "freight_per_km" in derived_cols and "distance_km" in df.columns and "total_freight" in df.columns:
            mask = missing_dist | df["freight_per_km"].isna()
            if mask.any():
                df.loc[mask, "freight_per_km"] = (
                    df.loc[mask, "total_freight"] / df.loc[mask, "distance_km"].clip(lower=1)
                )

        if "density" in derived_cols and "total_weight_g" in df.columns and "volume_cm3" in df.columns:
            mask = missing_weight_or_vol | df["density"].isna()
            if mask.any():
                valid_vol = df.loc[mask, "volume_cm3"].where(df.loc[mask, "volume_cm3"] > 0)
                df.loc[mask, "density"] = (
                    df.loc[mask, "total_weight_g"] / valid_vol
                ).fillna(self.medians_.get("density", np.nan))

        for col in derived_cols:
            if df[col].isna().any():
                if self.has_category_ and col in self.category_medians_.columns:
                    by_cat = df["product_category"].map(self.category_medians_[col])
                    df[col] = df[col].fillna(by_cat)
                df[col] = df[col].fillna(self.medians_[col])

        if self.has_category_:
            df["product_category"] = (
                df["product_category"]
                .fillna("unknown")
                .where(df["product_category"].isin(self.top_), "other")
            )

        for col in self.categorical_cols:
            if col in self.freq_cols_:
                df[col] = df[col].map(self.frequencies_[col]).fillna(0.0).astype("float64")
            else:
                df[col] = df[col].fillna("unknown").astype(str)

        for col in self.binary_cols:
            df[col] = df[col].fillna(0).astype("int8")
        if "distance_missing" in self.binary_cols:
            df.loc[missing_dist, "distance_missing"] = 1

        return df[self.output_cols_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output column names for sklearn Pipeline introspection."""
        return np.asarray(self.output_cols_, dtype=object)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Upper-tail Winsorization capped at a Train quantile (e.g. P99)."""

    def __init__(self, quantile: float = 0.99) -> None:
        self.quantile = quantile

    def fit(self, X: Any, y: Any = None) -> "Winsorizer":
        """Compute upper quantile caps per numeric column on Train.

        What: Calculates nanquantile at self.quantile along axis 0.
        Why: Prevents extreme shipping weights/prices from distorting StandardScaler and linear/MLP models.
        Input: X (array-like or DataFrame), y (ignored).
        Output: fitted Winsorizer.
        How: Calls np.nanquantile on float-cast X and records feature_names_in_ when given a DataFrame.
        """
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.upper_ = np.nanquantile(np.asarray(X, dtype=float), self.quantile, axis=0)
        return self

    def transform(self, X: Any) -> Any:
        """Clip values above learned Train upper quantiles while preserving DataFrame schema if given.

        What: Caps feature values elementwise at self.upper_.
        Why: Ensures identical Winsorization bounds across Train, Val, and Test.
        Input: X (array-like or DataFrame).
        Output: Clipped DataFrame (if X is DataFrame) or np.ndarray.
        How: Applies np.minimum(X, self.upper_) and rewraps DataFrame columns/index when applicable.
        """
        arr = np.minimum(np.asarray(X, dtype=float), self.upper_)
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(arr, index=X.index, columns=X.columns)
        return arr

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Preserve input feature names for sklearn get_feature_names_out()."""
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(len(self.upper_))], dtype=object)


def _split_feature_roles(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
) -> Tuple[list[str], list[str], list[str]]:
    binary_set = set(BINARY_FEATURES)
    num_only: list[str] = []
    cat_only: list[str] = []
    bin_cols: list[str] = []

    for c in numeric_cols:
        if c in binary_set:
            if c not in bin_cols:
                bin_cols.append(c)
        elif c not in num_only:
            num_only.append(c)

    for c in categorical_cols:
        if c in binary_set:
            if c not in bin_cols:
                bin_cols.append(c)
        elif c not in cat_only:
            cat_only.append(c)

    return num_only, cat_only, bin_cols


def _numeric_subpipeline(quantile: float, log: bool) -> Pipeline:
    steps = [("cap", Winsorizer(quantile))]
    if log:
        steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    steps.append(("scale", StandardScaler()))
    return Pipeline(steps).set_output(transform="pandas")


def build_preprocessor(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    cfg: Dict[str, Any] | None = None,
) -> Pipeline:
    """Build an unfitted Train-only preprocessing Pipeline (Handoff 1 contract).

    What: Constructs DomainCleaner + ColumnTransformer (Winsorize, log1p, StandardScaler, OneHot).
    Why: Provides a reusable, leakage-free preprocessor with preserved column names for non-SMOTE models.
    Input: numeric_cols (sequence of str), categorical_cols (sequence of str), optional cfg (dict).
    Output: Unfitted sklearn.pipeline.Pipeline (note: do not pair with SMOTENC; use make_pipeline instead).
    How: Separates skewed-log, plain-numeric, frequency-encoded states, binary flags, and one-hot columns.
    """
    cfg = cfg or load_config()
    feat_cfg = cfg["features"]
    q = float(feat_cfg["winsorize_upper_quantile"])
    top_k = int(feat_cfg["top_categories"])

    num_only, cat_only, bin_cols = _split_feature_roles(numeric_cols, categorical_cols)
    log_cols = [c for c in num_only if c in LOG_FEATURES]
    plain_cols = [c for c in num_only if c not in LOG_FEATURES]
    freq_cols = [c for c in cat_only if c in FREQUENCY_FEATURES]
    onehot_cols = [c for c in cat_only if c not in FREQUENCY_FEATURES]

    flag_cols = list(bin_cols)
    if "total_weight_g" in num_only and "weight_missing" not in flag_cols:
        flag_cols.append("weight_missing")
    if "distance_km" in num_only and "distance_missing" not in flag_cols:
        flag_cols.append("distance_missing")

    transformers = []
    if log_cols:
        transformers.append(("log", _numeric_subpipeline(q, log=True), log_cols))
    if plain_cols:
        transformers.append(("num", _numeric_subpipeline(q, log=False), plain_cols))
    if freq_cols:
        transformers.append(("freq", StandardScaler(), freq_cols))
    if flag_cols:
        transformers.append(("flag", "passthrough", flag_cols))
    if onehot_cols:
        transformers.append(
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), onehot_cols)
        )

    cleaner = DomainCleaner(
        numeric_cols=num_only,
        categorical_cols=cat_only,
        binary_cols=bin_cols,
        top_categories=top_k,
    )
    columns = ColumnTransformer(
        transformers, remainder="drop", verbose_feature_names_out=False
    ).set_output(transform="pandas")
    return Pipeline([("clean", cleaner), ("columns", columns)])


def make_pipeline(
    model: Any = None,
    use_smote: bool = False,
    numeric_cols: Sequence[str] | None = None,
    categorical_cols: Sequence[str] | None = None,
    cfg: Dict[str, Any] | None = None,
) -> ImbPipeline:
    """Build unified Phase 4-5 imblearn.Pipeline with optional SMOTENC and preserved feature names.

    What: Wraps DomainCleaner, numeric/frequency scaling, optional SMOTENC, OneHotEncoder, and estimator.
    Why: Serves all 3 strategies (default, cost_weighted, smotenc) while keeping readable feature names for SHAP.
    Input: model (optional estimator), use_smote (bool), numeric_cols, categorical_cols, cfg.
    Output: Unfitted imblearn.pipeline.Pipeline preserving DataFrame feature names across transforms.
    How: Uses set_output(transform='pandas') so SMOTENC receives named discrete columns before OneHotEncoder.
    """
    cfg = cfg or load_config()
    feat_cfg = cfg["features"]
    q = float(feat_cfg["winsorize_upper_quantile"])
    top_k = int(feat_cfg["top_categories"])
    seed = int(cfg["project"]["random_state"])

    if numeric_cols is None:
        numeric_cols = NUMERIC_FEATURES + BINARY_FEATURES
    if categorical_cols is None:
        categorical_cols = CATEGORICAL_FEATURES

    num_only, cat_only, bin_cols = _split_feature_roles(numeric_cols, categorical_cols)
    log_cols = [c for c in num_only if c in LOG_FEATURES]
    plain_cols = [c for c in num_only if c not in LOG_FEATURES]
    freq_cols = [c for c in cat_only if c in FREQUENCY_FEATURES]
    onehot_cols = [c for c in cat_only if c not in FREQUENCY_FEATURES]

    flag_cols = list(bin_cols)
    if "total_weight_g" in num_only and "weight_missing" not in flag_cols:
        flag_cols.append("weight_missing")
    if "distance_km" in num_only and "distance_missing" not in flag_cols:
        flag_cols.append("distance_missing")

    transformers = []
    if log_cols:
        transformers.append(("log", _numeric_subpipeline(q, log=True), log_cols))
    if plain_cols:
        transformers.append(("num", _numeric_subpipeline(q, log=False), plain_cols))
    if freq_cols:
        transformers.append(("freq", StandardScaler(), freq_cols))
    if flag_cols:
        transformers.append(("flag", "passthrough", flag_cols))
    if onehot_cols:
        transformers.append(("cat", "passthrough", onehot_cols))

    smote_cat_cols = flag_cols + onehot_cols
    cleaner = DomainCleaner(
        numeric_cols=num_only,
        categorical_cols=cat_only,
        binary_cols=bin_cols,
        top_categories=top_k,
    )
    columns = ColumnTransformer(
        transformers, remainder="drop", verbose_feature_names_out=False
    ).set_output(transform="pandas")

    steps: list[tuple[str, Any]] = [
        ("clean", cleaner),
        ("columns", columns),
    ]
    if use_smote and smote_cat_cols:
        steps.append(("smote", SMOTENC(categorical_features=smote_cat_cols, random_state=seed)))
    if onehot_cols:
        onehot = ColumnTransformer(
            [("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), onehot_cols)],
            remainder="passthrough",
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")
        steps.append(("onehot", onehot))
    if model is not None:
        steps.append(("model", model))
    return ImbPipeline(steps)


def get_make_pipeline_feature_names(fitted_pipe: Pipeline | ImbPipeline) -> list[str]:
    """Extract clean human-readable feature names from a fitted preprocessing/model pipeline.

    What: Returns exact transformed column names (e.g. 'distance_km', 'product_category_bed_bath_table').
    Why: Supplies readable labels for Phase 7 SHAP plots and Logistic Regression coefficient inspection.
    Input: fitted_pipe (fitted Pipeline or ImbPipeline built by make_pipeline or build_preprocessor).
    Output: list[str] of transformed feature names matching transform() output width.
    How: Calls get_feature_names_out() on the final preprocessing transformer step before any estimator.
    """
    if "onehot" in fitted_pipe.named_steps:
        return list(fitted_pipe.named_steps["onehot"].get_feature_names_out())
    if "columns" in fitted_pipe.named_steps:
        return list(fitted_pipe.named_steps["columns"].get_feature_names_out())
    return list(fitted_pipe[:-1].get_feature_names_out())
