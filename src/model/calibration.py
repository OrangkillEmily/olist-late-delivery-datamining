"""Phase 5 OOF / Temporal Probability Calibration (Platt Sigmoid vs. Isotonic).

What: Implements TemporalCalibratedClassifier (85% early Train fit, 15% late Train calibration, ensemble=False).
Where: Configured via config.yaml:calibration (method, train_fit_ratio, ensemble); called by src/train.py.
How: Fits base pipeline on first 85% of chronological Train and calibrates probabilities on held-out last 15% of Train.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_is_fitted

from src.evaluate import compute_brier_score, compute_ece, evaluate_binary_predictions

_LR_INIT_PARAMS = set(inspect.signature(LogisticRegression.__init__).parameters)


def _logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _build_platt_lr() -> LogisticRegression:
    if "alpha" in _LR_INIT_PARAMS and "penalty" not in _LR_INIT_PARAMS:
        return LogisticRegression(alpha=1e-12, l1_ratio=0.0, solver="lbfgs", max_iter=500)
    return LogisticRegression(C=1e12, penalty="l2", solver="lbfgs", max_iter=500)


class TemporalCalibratedClassifier(BaseEstimator, ClassifierMixin):
    """Leakage-free temporal OOF calibrator (85% fit / 15% calibrate inside Train, ensemble=False).

    Avoids weak early folds dragging down predictions (ensemble=False) and remains fully compatible
    with scikit-learn 1.10+, imblearn.Pipeline, PyTorchMLPClassifier, and joblib serialization.
    """

    def __init__(
        self,
        base_estimator: Any,
        method: str = "isotonic",
        train_fit_ratio: float = 0.85,
    ) -> None:
        self.base_estimator = base_estimator
        self.method = method
        self.train_fit_ratio = train_fit_ratio

    def fit(
        self,
        X: Any,
        y: Any,
        fit_params: Optional[Dict[str, Any]] = None,
    ) -> "TemporalCalibratedClassifier":
        """Fit base estimator on first train_fit_ratio of Train and calibrator on held-out tail of Train.

        What: Trains base model on early chronological Train and fits Platt ('sigmoid') or 'isotonic' on late Train.
        Why: Corrects probability distortion from class_weight / SMOTENC / temporal shift without touching Val/Test.
        Input: X (chronologically sorted Train DataFrame/array), y (binary target), optional fit_params (e.g. sample_weight).
        Output: Fitted TemporalCalibratedClassifier instance.
        How: Slices X/y at int(len(X) * train_fit_ratio), clones & fits base_estimator, then fits calibrator on OOF tail.
        """
        if self.method not in {"sigmoid", "isotonic"}:
            raise ValueError(f"Unsupported calibration method '{self.method}'. Choose 'sigmoid' or 'isotonic'.")
        if not (0.5 <= float(self.train_fit_ratio) < 1.0):
            raise ValueError(f"train_fit_ratio must be in [0.5, 1.0), got {self.train_fit_ratio}.")

        y_arr = np.asarray(y, dtype=int).ravel()
        n = len(y_arr)
        cut = int(n * float(self.train_fit_ratio))
        if cut < 10 or (n - cut) < 10:
            raise ValueError(
                f"Not enough samples ({n}) for temporal calibration split at ratio {self.train_fit_ratio}."
            )

        X_fit = X.iloc[:cut] if hasattr(X, "iloc") else X[:cut]
        y_fit = y_arr[:cut]
        X_cal = X.iloc[cut:] if hasattr(X, "iloc") else X[cut:]
        y_cal = y_arr[cut:]

        self.estimator_ = clone(self.base_estimator)
        sliced_params: Dict[str, Any] = {}
        if fit_params:
            for k, v in fit_params.items():
                if hasattr(v, "__len__") and len(v) == n:
                    sliced_params[k] = v[:cut]
                else:
                    sliced_params[k] = v

        self.estimator_.fit(X_fit, y_fit, **sliced_params)
        raw_cal_probs = self.estimator_.predict_proba(X_cal)[:, 1]

        if self.method == "isotonic":
            calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            calibrator.fit(raw_cal_probs, y_cal)
        else:
            calibrator = _build_platt_lr()
            calibrator.fit(_logit(raw_cal_probs).reshape(-1, 1), y_cal)

        self.calibrator_ = calibrator
        self.classes_ = np.array([0, 1], dtype=int)
        self.fit_size_ = int(cut)
        self.cal_size_ = int(n - cut)
        self.oof_brier_before_ = compute_brier_score(y_cal, raw_cal_probs)
        self.oof_brier_after_ = compute_brier_score(y_cal, self._calibrate_raw_probs(raw_cal_probs))
        return self

    def _calibrate_raw_probs(self, raw_probs: np.ndarray) -> np.ndarray:
        raw_arr = np.asarray(raw_probs, dtype=np.float64)
        if self.method == "isotonic":
            cal_p = self.calibrator_.predict(raw_arr)
        else:
            cal_p = self.calibrator_.predict_proba(_logit(raw_arr).reshape(-1, 1))[:, 1]
        return np.clip(np.asarray(cal_p, dtype=np.float64), 0.0, 1.0)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict calibrated class probabilities [P(y=0), P(y=1)]."""
        check_is_fitted(self, ["estimator_", "calibrator_", "classes_"])
        raw_probs = self.estimator_.predict_proba(X)[:, 1]
        cal_probs = self._calibrate_raw_probs(raw_probs)
        return np.column_stack([1.0 - cal_probs, cal_probs])

    def predict(self, X: Any) -> np.ndarray:
        """Predict binary labels {0, 1} using calibrated probabilities at threshold 0.5."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def compare_calibration_methods(
    base_pipeline: Any,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    cfg: Dict[str, Any],
    model_label: str = "candidate",
    fit_params: Optional[Dict[str, Any]] = None,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compare Uncalibrated vs. Platt ('sigmoid') vs. Isotonic calibration on Val.

    What: Fits uncalibrated base pipeline + TemporalCalibratedClassifier('sigmoid') + ('isotonic') and scores on Val.
    Why: Verifies whether OOF calibration improves Brier Score & ECE while preserving PR-AUC/ROC-AUC.
    Input: unfitted base_pipeline, Train/Val features & targets, cfg, model_label, optional fit_params, threshold.
    Output: Dict with 'rows' (list of metric dicts), 'val_probs' (dict method -> array), 'models' (dict method -> fitted).
    How: Fits base_pipeline on 100% Train for uncalibrated reference, and 85/15 temporal calibrators for sigmoid & isotonic.
    """
    cal_cfg = cfg.get("calibration", {})
    ratio = float(cal_cfg.get("train_fit_ratio", 0.85))
    fn_cost = float(cfg["cost_matrix"]["primary_fn_cost"])
    fp_cost = float(cfg["cost_matrix"]["primary_fp_cost"])

    y_tr = np.asarray(y_train, dtype=int)
    y_va = np.asarray(y_val, dtype=int)

    # 1. Uncalibrated reference trained on 100% Train
    uncal_model = clone(base_pipeline)
    uncal_model.fit(X_train, y_tr, **(fit_params or {}))
    p_uncal = uncal_model.predict_proba(X_val)[:, 1]

    # 2. Temporal 85/15 OOF Platt ('sigmoid') and Isotonic — share the 85% fitted estimator to save compute!
    cut = int(len(y_tr) * ratio)
    X_fit = X_train.iloc[:cut] if hasattr(X_train, "iloc") else X_train[:cut]
    y_fit = y_tr[:cut]
    X_cal = X_train.iloc[cut:] if hasattr(X_train, "iloc") else X_train[cut:]
    y_cal = y_tr[cut:]

    sliced_params: Dict[str, Any] = {}
    if fit_params:
        for k, v in fit_params.items():
            if hasattr(v, "__len__") and len(v) == len(y_tr):
                sliced_params[k] = v[:cut]
            else:
                sliced_params[k] = v

    shared_base = clone(base_pipeline)
    shared_base.fit(X_fit, y_fit, **sliced_params)
    raw_cal_probs = shared_base.predict_proba(X_cal)[:, 1]
    raw_val_85 = shared_base.predict_proba(X_val)[:, 1]

    fitted_models: Dict[str, Any] = {"uncalibrated": uncal_model}
    val_probs: Dict[str, np.ndarray] = {"uncalibrated": p_uncal}
    oof_brier_map: Dict[str, Optional[float]] = {"uncalibrated": None}

    for method in ("sigmoid", "isotonic"):
        cal_wrapper = TemporalCalibratedClassifier(
            base_estimator=base_pipeline,
            method=method,
            train_fit_ratio=ratio,
        )
        cal_wrapper.estimator_ = shared_base
        cal_wrapper.classes_ = np.array([0, 1], dtype=int)
        cal_wrapper.fit_size_ = int(cut)
        cal_wrapper.cal_size_ = int(len(y_tr) - cut)

        if method == "isotonic":
            cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            cal.fit(raw_cal_probs, y_cal)
        else:
            cal = _build_platt_lr()
            cal.fit(_logit(raw_cal_probs).reshape(-1, 1), y_cal)

        cal_wrapper.calibrator_ = cal
        cal_wrapper.oof_brier_before_ = compute_brier_score(y_cal, raw_cal_probs)
        cal_wrapper.oof_brier_after_ = compute_brier_score(y_cal, cal_wrapper._calibrate_raw_probs(raw_cal_probs))

        p_val_cal = cal_wrapper._calibrate_raw_probs(raw_val_85)
        fitted_models[method] = cal_wrapper
        val_probs[method] = p_val_cal
        oof_brier_map[method] = round(cal_wrapper.oof_brier_after_, 6)

    rows = []
    for method in ("uncalibrated", "sigmoid", "isotonic"):
        p_va = val_probs[method]
        m = evaluate_binary_predictions(y_va, p_va, threshold=threshold, fn_cost=fn_cost, fp_cost=fp_cost)
        rows.append({
            "model_label": model_label,
            "calibration_method": method,
            "train_fit_ratio": 1.0 if method == "uncalibrated" else ratio,
            "oof_brier_score": oof_brier_map[method],
            "val_brier_score": round(compute_brier_score(y_va, p_va), 6),
            "val_ece_10bins": round(compute_ece(y_va, p_va, n_bins=10), 6),
            "val_pr_auc": round(m["pr_auc"], 6),
            "val_roc_auc": round(m["roc_auc"], 6),
            "val_precision": round(m["precision"], 6),
            "val_recall": round(m["recall"], 6),
            "val_f1": round(m["f1"], 6),
            "val_total_cost": round(m["total_cost"], 2),
            "mean_pred_prob": round(float(np.mean(p_va)), 6),
            "actual_val_late_rate": round(float(np.mean(y_va)), 6),
        })

    return {
        "rows": rows,
        "val_probs": val_probs,
        "models": fitted_models,
    }


class CVOOFCalibratedClassifier(BaseEstimator, ClassifierMixin):
    """5-Fold OOF probability calibrator inside Train with ensemble=False (refits single base model on 100% Train).

    Generates unbiased out-of-fold probabilities across all of Train (avoiding single-regime distortion such
    as the Feb–Mar 2018 crisis peak in the last 15% of Train), fits Platt ('sigmoid') or 'isotonic' on those
    OOF probabilities, and refits one clean base_estimator on 100% Train (ensemble=False).
    """

    def __init__(
        self,
        base_estimator: Any,
        method: str = "sigmoid",
        n_splits: int = 5,
        random_state: int = 42,
    ) -> None:
        self.base_estimator = base_estimator
        self.method = method
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(
        self,
        X: Any,
        y: Any,
        fit_params: Optional[Dict[str, Any]] = None,
    ) -> "CVOOFCalibratedClassifier":
        """Generate 5-fold OOF probabilities inside Train, fit calibrator, and refit base model on 100% Train."""
        if self.method not in {"sigmoid", "isotonic"}:
            raise ValueError(f"Unsupported calibration method '{self.method}'. Choose 'sigmoid' or 'isotonic'.")

        y_arr = np.asarray(y, dtype=int).ravel()
        n = len(y_arr)
        skf = StratifiedKFold(n_splits=int(self.n_splits), shuffle=True, random_state=int(self.random_state))
        oof_probs = np.zeros(n, dtype=np.float64)

        for tr_idx, va_idx in skf.split(np.zeros(n), y_arr):
            X_tr = X.iloc[tr_idx] if hasattr(X, "iloc") else X[tr_idx]
            X_va = X.iloc[va_idx] if hasattr(X, "iloc") else X[va_idx]
            y_tr = y_arr[tr_idx]

            sliced_params: Dict[str, Any] = {}
            if fit_params:
                for k, v in fit_params.items():
                    if hasattr(v, "__len__") and len(v) == n:
                        sliced_params[k] = np.asarray(v)[tr_idx]
                    else:
                        sliced_params[k] = v

            fold_est = clone(self.base_estimator)
            fold_est.fit(X_tr, y_tr, **sliced_params)
            oof_probs[va_idx] = fold_est.predict_proba(X_va)[:, 1]

        if self.method == "isotonic":
            calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            calibrator.fit(oof_probs, y_arr)
        else:
            calibrator = _build_platt_lr()
            calibrator.fit(_logit(oof_probs).reshape(-1, 1), y_arr)

        # Refit single full-Train estimator (ensemble=False)
        full_est = clone(self.base_estimator)
        full_est.fit(X, y_arr, **(fit_params or {}))

        self.estimator_ = full_est
        self.calibrator_ = calibrator
        self.classes_ = np.array([0, 1], dtype=int)
        self.oof_brier_before_ = compute_brier_score(y_arr, oof_probs)
        self.oof_brier_after_ = compute_brier_score(y_arr, self._calibrate_raw_probs(oof_probs))
        return self

    def _calibrate_raw_probs(self, raw_probs: np.ndarray) -> np.ndarray:
        raw_arr = np.asarray(raw_probs, dtype=np.float64)
        if self.method == "isotonic":
            cal_p = self.calibrator_.predict(raw_arr)
        else:
            cal_p = self.calibrator_.predict_proba(_logit(raw_arr).reshape(-1, 1))[:, 1]
        return np.clip(np.asarray(cal_p, dtype=np.float64), 0.0, 1.0)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict calibrated class probabilities [P(y=0), P(y=1)]."""
        check_is_fitted(self, ["estimator_", "calibrator_", "classes_"])
        raw_probs = self.estimator_.predict_proba(X)[:, 1]
        cal_probs = self._calibrate_raw_probs(raw_probs)
        return np.column_stack([1.0 - cal_probs, cal_probs])

    def predict(self, X: Any) -> np.ndarray:
        """Predict binary labels {0, 1} using calibrated probabilities at threshold 0.5."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class ChampionPipeline(BaseEstimator, ClassifierMixin):
    """Self-contained offline Champion bundle packaging preprocessor + model + calibrator + optimal threshold t*.

    Serialized to models/champion_calibrated_pipeline.joblib (compress=3) for Phase 7 Explainability
    and Phase 8 offline Streamlit Demo inference.
    """

    def __init__(
        self,
        estimator: Any,
        threshold: float = 0.5,
        model_family: str = "",
        imbalance_strategy: str = "default",
        calibration_method: str = "uncalibrated",
        feature_names: Optional[Sequence[str]] = None,
        fn_cost: float = 5.0,
        fp_cost: float = 1.0,
        run_id: str = "",
    ) -> None:
        self.estimator = estimator
        self.threshold = float(threshold)
        self.model_family = model_family
        self.imbalance_strategy = imbalance_strategy
        self.calibration_method = calibration_method
        self.feature_names = list(feature_names) if feature_names is not None else None
        self.fn_cost = float(fn_cost)
        self.fp_cost = float(fp_cost)
        self.run_id = run_id
        self.classes_ = np.array([0, 1], dtype=int)

    def fit(self, X: Any, y: Any = None) -> "ChampionPipeline":
        """No-op fit preserving sklearn estimator protocol when estimator is already fitted."""
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict calibrated [P(y=0), P(y=1)] probabilities."""
        X_in = X[self.feature_names] if (self.feature_names is not None and hasattr(X, "__getitem__") and hasattr(X, "columns")) else X
        return self.estimator.predict_proba(X_in)

    def predict(self, X: Any) -> np.ndarray:
        """Predict binary late-delivery labels using the locked Val-optimal threshold t*."""
        return (self.predict_proba(X)[:, 1] >= float(self.threshold)).astype(int)

    def predict_risk_tier(self, X: Any) -> List[str]:
        """Classify orders into operational Green / Yellow / Red alert tiers around t* for Phase 8 Demo."""
        probs = self.predict_proba(X)[:, 1]
        t_star = float(self.threshold)
        t_low = 0.5 * t_star
        tiers: List[str] = []
        for p in probs:
            if p >= t_star:
                tiers.append("RED")
            elif p >= t_low:
                tiers.append("YELLOW")
            else:
                tiers.append("GREEN")
        return tiers


def fit_all_calibration_variants(
    base_pipeline: Any,
    X_train: Any,
    y_train: Any,
    cal_modes: Sequence[str],
    fit_params: Optional[Dict[str, Any]] = None,
    n_splits: int = 5,
    train_fit_ratio: float = 0.85,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit requested calibration variants efficiently by sharing identical base estimator fits.

    What: Fits uncalibrated, oof_5fold_{sigmoid,isotonic}, and oof_85_15_{sigmoid,isotonic} without redundant refits.
    Why: Cuts Phase 6 Val calibration compute by >55% while producing mathematically identical estimators.
    Input: unfitted base_pipeline, X_train, y_train, cal_modes sequence, optional fit_params, n_splits, train_fit_ratio, seed.
    Output: Dict[cal_mode -> fitted estimator with predict_proba()].
    How: Reuses 1 full-Train fit for uncalibrated & 5-fold OOF calibrators, and 1 85%-Train fit for temporal calibrators.
    """
    modes_set = set(cal_modes)
    y_arr = np.asarray(y_train, dtype=int).ravel()
    n = len(y_arr)
    fitted: Dict[str, Any] = {}

    need_full = bool(modes_set & {"uncalibrated", "oof_5fold_sigmoid", "oof_5fold_isotonic"})
    need_5fold = bool(modes_set & {"oof_5fold_sigmoid", "oof_5fold_isotonic"})
    need_8515 = bool(modes_set & {"oof_85_15_sigmoid", "oof_85_15_isotonic"})

    full_est = None
    if need_full:
        full_est = clone(base_pipeline)
        full_est.fit(X_train, y_arr, **(fit_params or {}))
        if "uncalibrated" in modes_set:
            fitted["uncalibrated"] = full_est

    if need_5fold and full_est is not None:
        skf = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=int(random_state))
        oof_probs = np.zeros(n, dtype=np.float64)
        for tr_idx, va_idx in skf.split(np.zeros(n), y_arr):
            X_tr = X_train.iloc[tr_idx] if hasattr(X_train, "iloc") else X_train[tr_idx]
            X_va = X_train.iloc[va_idx] if hasattr(X_train, "iloc") else X_train[va_idx]
            sliced: Dict[str, Any] = {}
            if fit_params:
                for k, v in fit_params.items():
                    sliced[k] = np.asarray(v)[tr_idx] if (hasattr(v, "__len__") and len(v) == n) else v
            fold_est = clone(base_pipeline)
            fold_est.fit(X_tr, y_arr[tr_idx], **sliced)
            oof_probs[va_idx] = fold_est.predict_proba(X_va)[:, 1]

        for meth in ("sigmoid", "isotonic"):
            mode_key = f"oof_5fold_{meth}"
            if mode_key not in modes_set:
                continue
            wrapper = CVOOFCalibratedClassifier(
                base_estimator=base_pipeline,
                method=meth,
                n_splits=n_splits,
                random_state=random_state,
            )
            if meth == "isotonic":
                cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                cal.fit(oof_probs, y_arr)
            else:
                cal = _build_platt_lr()
                cal.fit(_logit(oof_probs).reshape(-1, 1), y_arr)
            wrapper.estimator_ = full_est
            wrapper.calibrator_ = cal
            wrapper.classes_ = np.array([0, 1], dtype=int)
            wrapper.oof_brier_before_ = compute_brier_score(y_arr, oof_probs)
            wrapper.oof_brier_after_ = compute_brier_score(y_arr, wrapper._calibrate_raw_probs(oof_probs))
            fitted[mode_key] = wrapper

    if need_8515:
        cut = int(n * float(train_fit_ratio))
        X_fit = X_train.iloc[:cut] if hasattr(X_train, "iloc") else X_train[:cut]
        X_cal = X_train.iloc[cut:] if hasattr(X_train, "iloc") else X_train[cut:]
        y_fit, y_cal = y_arr[:cut], y_arr[cut:]
        sliced_85: Dict[str, Any] = {}
        if fit_params:
            for k, v in fit_params.items():
                sliced_85[k] = v[:cut] if (hasattr(v, "__len__") and len(v) == n) else v
        shared_85 = clone(base_pipeline)
        shared_85.fit(X_fit, y_fit, **sliced_85)
        raw_cal = shared_85.predict_proba(X_cal)[:, 1]

        for meth in ("sigmoid", "isotonic"):
            mode_key = f"oof_85_15_{meth}"
            if mode_key not in modes_set:
                continue
            wrapper_t = TemporalCalibratedClassifier(
                base_estimator=base_pipeline,
                method=meth,
                train_fit_ratio=train_fit_ratio,
            )
            if meth == "isotonic":
                cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                cal.fit(raw_cal, y_cal)
            else:
                cal = _build_platt_lr()
                cal.fit(_logit(raw_cal).reshape(-1, 1), y_cal)
            wrapper_t.estimator_ = shared_85
            wrapper_t.calibrator_ = cal
            wrapper_t.classes_ = np.array([0, 1], dtype=int)
            wrapper_t.fit_size_ = int(cut)
            wrapper_t.cal_size_ = int(n - cut)
            wrapper_t.oof_brier_before_ = compute_brier_score(y_cal, raw_cal)
            wrapper_t.oof_brier_after_ = compute_brier_score(y_cal, wrapper_t._calibrate_raw_probs(raw_cal))
            fitted[mode_key] = wrapper_t

    return fitted


