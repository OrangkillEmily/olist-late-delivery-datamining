"""Shared model helpers and scikit-learn/imblearn pipeline builder."""

from __future__ import annotations

from typing import Any, Optional

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def _contains_onehot_encoder(obj: Any) -> bool:
    """Recursively check whether a preprocessor contains a OneHotEncoder."""
    if isinstance(obj, OneHotEncoder):
        return True
    if isinstance(obj, Pipeline):
        return any(_contains_onehot_encoder(step) for _, step in obj.steps)
    if isinstance(obj, ColumnTransformer):
        return any(_contains_onehot_encoder(trans) for _, trans, _ in obj.transformers)
    return False


def wrap_with_preprocessor(
    preprocessor: Any,
    estimator: Any,
    sampler: Optional[Any] = None,
) -> Any:
    """Wrap preprocessor, optional imbalanced sampler, and classifier into one pipeline.

    What: Constructs a leakage-free Pipeline or imblearn.Pipeline.
    Why: Ensures imputation, scaling, encoding, and samplers only fit on Train folds while guarding SMOTENC misuse.
    Input: preprocessor (ColumnTransformer/Pipeline), estimator (classifier), optional sampler.
    Output: Pipeline or imblearn.pipeline.Pipeline instance.
    How: Rejects SMOTENC after OneHotEncoder preprocessors, otherwise builds sklearn or imblearn Pipeline.
    """
    if sampler is not None:
        if sampler.__class__.__name__ == "SMOTENC" and _contains_onehot_encoder(preprocessor):
            raise ValueError(
                "SMOTENC cannot be passed to wrap_with_preprocessor() with a preprocessor that "
                "already applies OneHotEncoder. Use src.preprocess.make_pipeline(model=estimator, "
                "use_smote=True, cfg=cfg) so SMOTENC runs before one-hot encoding."
            )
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
