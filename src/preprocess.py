"""Phase 3b: Train-only preprocessing pipeline and SMOTENC support.

Contract (Handoff 1):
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
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from src.features import BINARY_FEATURES, CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES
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
IMPUTE_NUMERIC = {
    "total_weight_g",
    "volume_cm3",
    "density",
    "distance_km",
    "km_per_promised_day",
    "freight_per_km",
}


class DomainCleaner(BaseEstimator, TransformerMixin):
    """Train-only cleaner: category/corridor imputation + missing flag, top-N grouping, state frequency encoding."""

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
        How: Aggregates Train medians globally, by product_category, and by state corridor for distance_km.
        """
        df = X.copy()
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

        self.freq_cols_ = [c for c in self.categorical_cols if c in FREQUENCY_FEATURES and c in df.columns]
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
        """Apply learned imputation, category grouping, and state frequency encoding.

        What: Transforms raw feature DataFrame into imputed, encoded DataFrame without NaNs in numerics.
        Why: Ensures consistent clean inputs for downstream scaling and OneHot encoding.
        Input: X (pd.DataFrame).
        Output: pd.DataFrame with columns self.output_cols_.
        How: Fills corridor/category/global medians, groups rare categories into 'other', maps state frequencies.
        """
        df = X.copy()
        if self.add_weight_flag_:
            df["weight_missing"] = df["total_weight_g"].isna().astype("int8")
        if self.add_distance_flag_:
            df["distance_missing"] = df["distance_km"].isna().astype("int8")

        if self.has_corridor_ and df["distance_km"].isna().any():
            corridor_vals = pd.Series(
                [
                    self.corridor_distance_medians_.get((s, c), np.nan)
                    for s, c in zip(df["seller_state"], df["customer_state"])
                ],
                index=df.index,
                dtype="float64",
            )
            df["distance_km"] = df["distance_km"].fillna(corridor_vals)

        for col in self.impute_cols_:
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
        Input: X (array-like), y (ignored).
        Output: fitted Winsorizer.
        How: Calls np.nanquantile on float-cast X.
        """
        self.upper_ = np.nanquantile(np.asarray(X, dtype=float), self.quantile, axis=0)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Clip values above learned Train upper quantiles.

        What: Caps feature values elementwise at self.upper_.
        Why: Ensures identical Winsorization bounds across Train, Val, and Test.
        Input: X (array-like).
        Output: np.ndarray clipped at self.upper_.
        How: Applies np.minimum(X, self.upper_).
        """
        return np.minimum(np.asarray(X, dtype=float), self.upper_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Preserve input feature names for sklearn get_feature_names_out()."""
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(len(self.upper_))], dtype=object)
        return np.asarray(input_features, dtype=object)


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
    return Pipeline(steps)


def build_preprocessor(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    cfg: Dict[str, Any] | None = None,
) -> Pipeline:
    """Build an unfitted Train-only preprocessing Pipeline (Handoff 1 contract).

    What: Constructs DomainCleaner + ColumnTransformer (Winsorize, log1p, StandardScaler, OneHot).
    Why: Provides a single reusable, leakage-free preprocessor for Phase 4–8 models and SHAP.
    Input: numeric_cols (sequence of str), categorical_cols (sequence of str), optional cfg (dict).
    Output: Unfitted sklearn.pipeline.Pipeline ready for wrap_with_preprocessor() or direct fit().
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
    return Pipeline(
        [
            ("clean", cleaner),
            ("columns", ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)),
        ]
    )


def make_pipeline(
    model: Any = None,
    use_smote: bool = False,
    numeric_cols: Sequence[str] | None = None,
    categorical_cols: Sequence[str] | None = None,
    cfg: Dict[str, Any] | None = None,
) -> ImbPipeline:
    """Build an imblearn.Pipeline with optional SMOTENC positioned strictly before OneHotEncoder.

    What: Wraps DomainCleaner, numeric/frequency scaling, optional SMOTENC, OneHotEncoder, and optional estimator.
    Why: Ensures SMOTENC oversampling preserves discrete categorical columns and runs strictly on Train folds.
    Input: model (optional estimator), use_smote (bool), numeric_cols, categorical_cols, cfg.
    Output: Unfitted imblearn.pipeline.Pipeline.
    How: Applies OrdinalEncoder before SMOTENC so categorical indices stay discrete, then OneHotEncodes them.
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
        transformers.append(
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                onehot_cols,
            )
        )

    n_continuous = len(log_cols) + len(plain_cols) + len(freq_cols)
    cat_start = n_continuous + len(flag_cols)
    cat_idx = list(range(cat_start, cat_start + len(onehot_cols)))
    smote_cat_idx = list(range(n_continuous, cat_start)) + cat_idx

    cleaner = DomainCleaner(
        numeric_cols=num_only,
        categorical_cols=cat_only,
        binary_cols=bin_cols,
        top_categories=top_k,
    )
    steps: list[tuple[str, Any]] = [
        ("clean", cleaner),
        ("columns", ColumnTransformer(transformers, remainder="drop")),
    ]
    if use_smote and smote_cat_idx:
        steps.append(("smote", SMOTENC(categorical_features=smote_cat_idx, random_state=seed)))
    if cat_idx:
        steps.append(
            (
                "onehot",
                ColumnTransformer(
                    [("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_idx)],
                    remainder="passthrough",
                ),
            )
        )
    if model is not None:
        steps.append(("model", model))
    return ImbPipeline(steps)
