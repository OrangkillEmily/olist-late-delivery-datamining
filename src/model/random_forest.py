"""Phase 5 Model 5: Random Forest ensemble classifier.

What: Implements build_random_forest(cfg, **overrides) with full config-driven hyperparameters.
Where: Registered lazily in src/model/__init__.py; configured via config.yaml:models.random_forest.
How: Reads n_estimators, max_depth, min_samples_leaf, max_features, n_jobs, and random_state from config.yaml.
"""

from __future__ import annotations

from typing import Any, Dict

from sklearn.ensemble import RandomForestClassifier


def build_random_forest(cfg: Dict[str, Any], **overrides: Any) -> RandomForestClassifier:
    """Instantiate RandomForestClassifier from config.yaml with optional overrides.

    What: Factory function configuring Random Forest tree ensemble for late-delivery classification.
    Why: Captures nonlinear interactions and reduces variance relative to single CART trees.
    Input: cfg (dict from config.yaml), optional overrides (n_estimators, max_depth, min_samples_leaf, max_features, class_weight).
    Output: Unfitted sklearn.ensemble.RandomForestClassifier instance.
    How: Reads models.random_forest settings and project.random_state from cfg and merges overrides.
    """
    model_cfg = dict(cfg.get("models", {}).get("random_forest", {}))
    seed = int(cfg.get("project", {}).get("random_state", 42))

    params: Dict[str, Any] = {
        "n_estimators": int(model_cfg.get("n_estimators", 300)),
        "max_depth": model_cfg.get("max_depth", 14),
        "min_samples_leaf": int(model_cfg.get("min_samples_leaf", 10)),
        "max_features": model_cfg.get("max_features", "sqrt"),
        "n_jobs": int(model_cfg.get("n_jobs", -1)),
        "random_state": seed,
    }
    params.update(overrides)
    return RandomForestClassifier(**params)
