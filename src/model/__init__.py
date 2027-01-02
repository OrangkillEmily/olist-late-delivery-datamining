# """Model registry exposing unified build_model(name, cfg) across all 6 algorithms."""

# from __future__ import annotations

# from typing import Any, Callable, Dict

# from .decision_tree import build_decision_tree
# from .logistic_regression import build_logistic_regression
# from .mlp import build_mlp
# from .naive_bayes import build_naive_bayes
# from .random_forest import build_random_forest
# from .rule_baseline import build_rule_baseline

# MODEL_REGISTRY: Dict[str, Callable[..., Any]] = {
#     "rule_baseline": build_rule_baseline,
#     "decision_tree": build_decision_tree,
#     "naive_bayes": build_naive_bayes,
#     "logistic_regression": build_logistic_regression,
#     "mlp": build_mlp,
#     "random_forest": build_random_forest,
# }


# def build_model(name: str, cfg: Dict[str, Any], **overrides: Any) -> Any:
#     """Instantiate a registered model by name using centralized config.

#     What: Factory function mapping model keys to their builder functions.
#     Why: Decouples src/train.py from individual algorithm implementations and avoids Git conflicts.
#     Input: name (str) in MODEL_REGISTRY, cfg (dict), optional keyword overrides.
#     Output: Configured classifier/estimator object.
#     How: Looks up name in MODEL_REGISTRY and invokes the corresponding builder.
#     """
#     if name not in MODEL_REGISTRY:
#         raise ValueError(f"Unknown model '{name}'. Available models: {sorted(MODEL_REGISTRY)}")
#     return MODEL_REGISTRY[name](cfg, **overrides) 


"""Model registry with lazy imports (Phase 0 safe)."""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

MODEL_REGISTRY: Dict[str, Tuple[str, str]] = {
    "rule_baseline": (".rule_baseline", "build_rule_baseline"),
    "decision_tree": (".decision_tree", "build_decision_tree"),
    "naive_bayes": (".naive_bayes", "build_naive_bayes"),
    "logistic_regression": (".logistic_regression", "build_logistic_regression"),
    "mlp": (".mlp", "build_mlp"),
    "random_forest": (".random_forest", "build_random_forest"),
}


def build_model(name: str, cfg: Dict[str, Any], **overrides: Any) -> Any:
    """Lazily import and instantiate a registered model by name."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available models: {sorted(MODEL_REGISTRY)}")

    module_path, builder_name = MODEL_REGISTRY[name]
    full_module_name = f"{__name__}{module_path}"
    try:
        module = importlib.import_module(module_path, package=__name__)
        builder = getattr(module, builder_name)
    except ModuleNotFoundError as exc:
        if exc.name == full_module_name:
            raise NotImplementedError(
                f"Model '{name}' ({full_module_name}.{builder_name}) is not implemented yet."
            ) from exc
        raise
    except AttributeError as exc:
        raise NotImplementedError(
            f"Model '{name}' ({full_module_name}.{builder_name}) is not implemented yet."
        ) from exc

    return builder(cfg, **overrides)