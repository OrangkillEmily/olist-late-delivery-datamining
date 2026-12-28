"""Shared model helpers and scikit-learn/imblearn pipeline builder."""

from __future__ import annotations

from typing import Any, Optional

from sklearn.pipeline import Pipeline


def wrap_with_preprocessor(
    preprocessor: Any,
    estimator: Any,
    sampler: Optional[Any] = None,
) -> Any:
    """Wrap preprocessor, optional imbalanced sampler, and classifier into one pipeline.

    What: Constructs a leakage-free Pipeline or imblearn.Pipeline.
    Why: Ensures imputation, scaling, encoding, and SMOTENC only fit on Train folds.
    Input: preprocessor (ColumnTransformer), estimator (classifier), optional sampler (e.g. SMOTENC).
    Output: Pipeline or imblearn.pipeline.Pipeline instance.
    How: Uses imblearn.pipeline.Pipeline when sampler is provided, otherwise sklearn Pipeline.
    """
    if sampler is not None:
        from imblearn.pipeline import Pipeline as ImbPipeline

        return ImbPipeline([
            ("preprocessor", preprocessor),
            ("sampler", sampler),
            ("classifier", estimator),
        ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", estimator),
    ])
