"""Phase 4 Baseline 1 (Raw CART) & Phase 5 pruned Decision Tree builder + pruning diagnostics.

What: Implements build_decision_tree(cfg, **overrides), inspect_tree_complexity(), and DT pruning sweeps.
Where: Registered lazily in src/model/__init__.py; configured via config.yaml:models.decision_tree.
How: Supports Gini/Entropy, Pre-pruning (max_depth, min_samples_leaf), and Post-pruning (ccp_alpha).
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from src.utils import make_progress


def build_decision_tree(cfg: Dict[str, Any], **overrides: Any) -> DecisionTreeClassifier:
    """Instantiate a CART DecisionTreeClassifier from config.yaml with optional overrides.

    What: Factory function returning raw unpruned CART by default (Baseline 1) or tuned CART via overrides.
    Why: Establishes the unpruned ML baseline in Phase 4 (proving overfitting) and supports Phase 5 pruning.
    Input: cfg (dict from config.yaml), optional keyword overrides (criterion, max_depth, min_samples_leaf, ccp_alpha, class_weight).
    Output: Unfitted sklearn.tree.DecisionTreeClassifier instance.
    How: Reads criterion, max_depth, min_samples_leaf, ccp_alpha, and random_state from cfg and merges overrides.
    """
    model_cfg = dict(cfg.get("models", {}).get("decision_tree", {}))
    seed = int(cfg.get("project", {}).get("random_state", 42))

    params: Dict[str, Any] = {
        "criterion": model_cfg.get("criterion", "gini"),
        "max_depth": model_cfg.get("max_depth", None),
        "min_samples_leaf": int(model_cfg.get("min_samples_leaf", 1)),
        "ccp_alpha": float(model_cfg.get("ccp_alpha", 0.0)),
        "random_state": seed,
    }
    params.update(overrides)
    return DecisionTreeClassifier(**params)


def inspect_tree_complexity(fitted_estimator: Any) -> Dict[str, int]:
    """Extract structural complexity metrics from a fitted DecisionTreeClassifier or Pipeline.

    What: Reports maximum tree depth, number of leaf nodes, and total node count.
    Why: Quantifies memorization/overfitting of unpruned raw CART compared to pruned trees in Phase 5.
    Input: fitted_estimator — fitted DecisionTreeClassifier or Pipeline ending with one.
    Output: Dict[str, int] with keys ['tree_depth', 'n_leaves', 'n_nodes'].
    How: Unwraps Pipeline step ('model' or 'classifier') if needed and queries tree_ attributes.
    """
    tree = fitted_estimator
    if hasattr(fitted_estimator, "named_steps"):
        if "model" in fitted_estimator.named_steps:
            tree = fitted_estimator.named_steps["model"]
        elif "classifier" in fitted_estimator.named_steps:
            tree = fitted_estimator.named_steps["classifier"]

    if not isinstance(tree, DecisionTreeClassifier) or not hasattr(tree, "tree_"):
        raise ValueError(
            "inspect_tree_complexity expects a fitted DecisionTreeClassifier or Pipeline wrapping one."
        )

    return {
        "tree_depth": int(tree.get_depth()),
        "n_leaves": int(tree.get_n_leaves()),
        "n_nodes": int(tree.tree_.node_count),
    }


def compute_pruning_curves(
    X_train_t: Any,
    y_train: np.ndarray,
    X_val_t: Any,
    y_val: np.ndarray,
    cfg: Dict[str, Any],
    depths: Sequence[int | None] = (2, 4, 6, 8, 10, 12, 16, 20, None),
    min_samples_leaf_pre: int = 30,
    n_alpha_points: int = 12,
    class_weight: Any = None,
) -> Dict[str, pd.DataFrame]:
    """Evaluate DT complexity curves: Gini vs. Entropy, max_depth Pre-pruning, and ccp_alpha Post-pruning.

    What: Generates structured diagnostic tables comparing Raw, Pre-pruned, and Post-pruned Decision Trees.
    Why: Directly answers RQ2 by plotting Train vs. Val error & PR-AUC across depth, leaves, and ccp_alpha.
    Input: Preprocessed Train/Val matrices and labels, cfg, depth grid, min_samples_leaf_pre, n_alpha_points, class_weight.
    Output: Dict with DataFrames: 'depth_curve', 'ccp_alpha_curve', 'stage_comparison'.
    How: Fits trees across (criterion x depths) and across sampled cost_complexity_pruning_path alphas on Train.
    """
    y_tr = np.asarray(y_train, dtype=int)
    y_va = np.asarray(y_val, dtype=int)

    def _eval_tree(tree: DecisionTreeClassifier, extra: Dict[str, Any]) -> Dict[str, Any]:
        p_tr = tree.predict_proba(X_train_t)[:, 1]
        p_va = tree.predict_proba(X_val_t)[:, 1]
        yhat_tr = (p_tr >= 0.5).astype(int)
        yhat_va = (p_va >= 0.5).astype(int)
        comp = inspect_tree_complexity(tree)
        return {
            **extra,
            **comp,
            "train_error": float(np.mean(yhat_tr != y_tr)),
            "val_error": float(np.mean(yhat_va != y_va)),
            "train_pr_auc": float(average_precision_score(y_tr, p_tr)),
            "val_pr_auc": float(average_precision_score(y_va, p_va)),
            "train_roc_auc": float(roc_auc_score(y_tr, p_tr)),
            "val_roc_auc": float(roc_auc_score(y_va, p_va)),
        }

    # 1. Depth curve comparing Gini vs. Entropy
    depth_rows = []
    depth_pairs = [(crit, d) for crit in ("gini", "entropy") for d in depths]
    with make_progress(depth_pairs, total=len(depth_pairs), desc="  [DT Pre-Pruning Depth]", unit="tree", leave=False) as bar:
        for criterion, d in bar:
            bar.set_postfix_str(f"crit={criterion} depth={d}")
            tree = build_decision_tree(
                cfg,
                criterion=criterion,
                max_depth=d,
                min_samples_leaf=1 if d is None else min_samples_leaf_pre,
                ccp_alpha=0.0,
                class_weight=class_weight,
            )
            tree.fit(X_train_t, y_tr)
            depth_rows.append(
                _eval_tree(
                    tree,
                    {
                        "criterion": criterion,
                        "max_depth_param": "None" if d is None else str(d),
                        "min_samples_leaf": 1 if d is None else min_samples_leaf_pre,
                    },
                )
            )
    depth_df = pd.DataFrame(depth_rows)

    # 2. Cost-complexity Post-pruning path (ccp_alpha) starting from a reasonably deep base tree
    base_tree = build_decision_tree(
        cfg,
        criterion="gini",
        max_depth=16,
        min_samples_leaf=20,
        ccp_alpha=0.0,
        class_weight=class_weight,
    )
    path = base_tree.cost_complexity_pruning_path(X_train_t, y_tr)
    raw_alphas = np.unique(path.ccp_alphas)
    pos_alphas = raw_alphas[raw_alphas > 0.0]
    if len(pos_alphas) > n_alpha_points:
        # Log-spaced selection across positive alphas + 0.0 for smooth pruning visualization
        quantiles = np.linspace(0.0, 0.995, n_alpha_points)
        sampled = np.unique(np.quantile(pos_alphas, quantiles))
        alphas = np.concatenate([[0.0], sampled])
    else:
        alphas = np.unique(np.concatenate([[0.0], pos_alphas]))

    alpha_rows = []
    with make_progress(alphas, total=len(alphas), desc="  [DT Post-Pruning ccp_alpha]", unit="tree", leave=False) as bar:
        for alpha in bar:
            bar.set_postfix_str(f"alpha={float(alpha):.1e}")
            tree = build_decision_tree(
                cfg,
                criterion="gini",
                max_depth=16,
                min_samples_leaf=20,
                ccp_alpha=float(alpha),
                class_weight=class_weight,
            )
            tree.fit(X_train_t, y_tr)
            alpha_rows.append(_eval_tree(tree, {"criterion": "gini", "ccp_alpha": float(alpha)}))
    alpha_df = pd.DataFrame(alpha_rows)

    # 3. Direct 3-stage comparison: Raw CART -> Best Pre-pruned -> Best Post-pruned (selected by Train/Val curve)
    raw_row = depth_df[(depth_df["criterion"] == "gini") & (depth_df["max_depth_param"] == "None")].iloc[0]
    pre_candidates = depth_df[depth_df["max_depth_param"] != "None"]
    best_pre = pre_candidates.sort_values("val_pr_auc", ascending=False).iloc[0]
    best_post = alpha_df[alpha_df["ccp_alpha"] > 0.0].sort_values("val_pr_auc", ascending=False).iloc[0]

    stage_df = pd.DataFrame([
        {"stage": "1_raw_unpruned_cart", **raw_row.to_dict()},
        {"stage": "2_pre_pruned_cart", **best_pre.to_dict()},
        {"stage": "3_post_pruned_ccp_alpha", **best_post.to_dict()},
    ])
    return {
        "depth_curve": depth_df,
        "ccp_alpha_curve": alpha_df,
        "stage_comparison": stage_df,
    }
