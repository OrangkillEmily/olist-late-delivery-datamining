"""Phase 5 Model 4: Pure PyTorch 6-Step MLP wrapped as scikit-learn BaseEstimator + ClassifierMixin.

What: Implements 2–3 hidden-layer PyTorch DNN following the strict 6-step pure-PyTorch structure:
      Device -> (1) Dataset/DataLoader -> (2) nn.Module (BatchNorm1d + Dropout + Kaiming init)
      -> (3) Loss & Optimizer -> (4) 6-step Training Loop -> (5) validate() -> (6) Save/Load state_dict (.pth).
Where: Registered lazily in src/model/__init__.py; configured via config.yaml:models.mlp.
How: Uses internal Train-only Early Stopping (temporal or stratified after SMOTENC) and exports weights + history.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.validation import check_is_fitted
from torch.utils.data import DataLoader, Dataset

from src.utils import make_progress

logger = logging.getLogger(__name__)


# ==============================================================================
# BƯỚC 1: PREPARE DATA — Custom PyTorch Dataset (tabular numpy/tensor -> Dataset)
# ==============================================================================


class OlistTabularDataset(Dataset):
    """Custom PyTorch Dataset for preprocessed Olist tabular features and binary targets."""

    def __init__(self, features: np.ndarray, labels: Optional[np.ndarray] = None) -> None:
        self.features = torch.from_numpy(np.array(features, dtype=np.float32, copy=True))
        self.labels = (
            torch.from_numpy(np.array(labels, dtype=np.float32, copy=True).ravel())
            if labels is not None
            else None
        )

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if self.labels is None:
            return self.features[idx]
        return self.features[idx], self.labels[idx]


# ==============================================================================
# BƯỚC 2: DEFINE MODEL — Custom DNN (nn.Module + BatchNorm1d + Dropout + nn.init)
# ==============================================================================


class OlistTabularMLP(nn.Module):
    """Pure PyTorch feed-forward DNN with Linear -> BatchNorm1d -> ReLU -> Dropout blocks."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.25,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev_dim = int(input_dim)
        for h_dim in hidden_dims:
            h_int = int(h_dim)
            layers.append(nn.Linear(prev_dim, h_int))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h_int))
            layers.append(nn.ReLU())
            if float(dropout) > 0.0:
                layers.append(nn.Dropout(p=float(dropout)))
            prev_dim = h_int

        self.feature_extractor = nn.Sequential(*layers)
        self.output_head = nn.Linear(prev_dim, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        """Apply Kaiming (He) normal initialization for ReLU layers and Xavier for output logit layer."""
        for module in self.feature_extractor.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.output_head.weight)
        if self.output_head.bias is not None:
            nn.init.zeros_(self.output_head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.feature_extractor(x)
        return self.output_head(hidden).squeeze(-1)


# ==============================================================================
# BƯỚC 5: VALIDATION — Dedicated evaluation loop returning (avg_loss, metrics)
# ==============================================================================


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    """Evaluate a PyTorch binary classifier over a DataLoader in eval/no_grad mode.

    What: Computes average BCE loss, PR-AUC, and ROC-AUC across all validation batches.
    Why: Follows pure PyTorch Step 5 structure and uses PR-AUC (primary metric for 6.77% imbalanced Olist data).
    Input: model (nn.Module), dataloader (DataLoader with shuffle=False), criterion (nn.Module), device (torch.device).
    Output: Tuple (avg_loss: float, metrics: dict with 'pr_auc' and 'roc_auc').
    How: Switches model.eval(), iterates under torch.no_grad(), aggregates weighted batch loss and sigmoid probs.
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    with torch.no_grad():
        for data, labels in dataloader:
            data = data.to(device)
            labels = labels.to(device)
            outputs = model(data)
            loss = criterion(outputs, labels)

            batch_n = int(labels.size(0))
            total_loss += float(loss.item()) * batch_n
            total_samples += batch_n
            all_probs.append(torch.sigmoid(outputs).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    avg_loss = float(total_loss / max(1, total_samples))
    y_true = np.concatenate(all_labels).astype(int) if all_labels else np.array([], dtype=int)
    y_prob = np.concatenate(all_probs).astype(np.float64) if all_probs else np.array([], dtype=np.float64)

    has_two_classes = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_two_classes else float("nan")
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_two_classes else float("nan")
    return avg_loss, {"pr_auc": pr_auc, "roc_auc": roc_auc}


# ==============================================================================
# SCIKIT-LEARN WRAPPER FOR PIPELINE / SMOTENC / CALIBRATION COMPATIBILITY
# ==============================================================================


class PyTorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Scikit-learn compatible wrapper around the pure 6-step PyTorch OlistTabularMLP.

    Supports 2–3 hidden layers (Linear -> BatchNorm1d -> ReLU -> Dropout), Kaiming init,
    BCEWithLogitsLoss(pos_weight=5.0), Adam + weight_decay, and strict Train-only Early Stopping.
    """

    def __init__(
        self,
        hidden_dims: Tuple[int, ...] = (128, 64),
        dropout: float = 0.25,
        use_batchnorm: bool = True,
        lr: float = 1.0e-3,
        weight_decay: float = 1.0e-4,
        batch_size: int = 256,
        max_epochs: int = 50,
        patience: int = 7,
        pos_weight: float = 1.0,
        val_fraction: float = 0.15,
        early_stopping_split: str = "temporal",
        show_progress: bool = False,
        random_state: int = 42,
    ) -> None:
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.use_batchnorm = use_batchnorm
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.pos_weight = pos_weight
        self.val_fraction = val_fraction
        self.early_stopping_split = early_stopping_split
        self.show_progress = show_progress
        self.random_state = random_state

    def _split_internal_validation(
        self, X_arr: np.ndarray, y_arr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(y_arr)
        val_n = max(1, int(round(n * float(self.val_fraction))))
        if n < 20 or val_n >= n:
            return X_arr, y_arr, X_arr, y_arr

        if self.early_stopping_split == "stratified" and len(np.unique(y_arr)) == 2:
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=float(self.val_fraction), random_state=int(self.random_state)
            )
            tr_idx, va_idx = next(splitter.split(X_arr, y_arr))
            return X_arr[tr_idx], y_arr[tr_idx], X_arr[va_idx], y_arr[va_idx]

        # Default: chronological tail holdout strictly inside Train (zero Val/Test leakage)
        cut = n - val_n
        if len(np.unique(y_arr[cut:])) < 2 and len(np.unique(y_arr)) == 2:
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=float(self.val_fraction), random_state=int(self.random_state)
            )
            tr_idx, va_idx = next(splitter.split(X_arr, y_arr))
            return X_arr[tr_idx], y_arr[tr_idx], X_arr[va_idx], y_arr[va_idx]
        return X_arr[:cut], y_arr[:cut], X_arr[cut:], y_arr[cut:]

    def fit(self, X: Any, y: Any) -> "PyTorchMLPClassifier":
        """Fit OlistTabularMLP following the strict 6-step pure PyTorch workflow.

        What: Prepares OlistTabularDataset/DataLoaders, builds OlistTabularMLP, trains with Early Stopping.
        Why: Captures nonlinear feature interactions while avoiding overfitting and preserving sklearn compatibility.
        Input: X (2D array-like or DataFrame), y (1D binary array-like).
        Output: Fitted PyTorchMLPClassifier with model_, history_, best_epoch_, best_val_loss_.
        How: Executes Device setup -> Steps 1..5 cleanly and restores best internal-Val state_dict.
        """
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).ravel()
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array for X, got shape {X_arr.shape}.")
        if len(X_arr) != len(y_arr):
            raise ValueError(f"Length mismatch: X ({len(X_arr)}) vs y ({len(y_arr)}).")
        if np.isnan(X_arr).any():
            raise ValueError("PyTorchMLPClassifier received NaN values in X.")

        torch.manual_seed(int(self.random_state))
        np.random.seed(int(self.random_state))

        # ------------------------------------------------------------------
        # Thiết lập Device
        # ------------------------------------------------------------------
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_ = device
        self.n_features_in_ = int(X_arr.shape[1])
        self.classes_ = np.array([0, 1], dtype=int)

        # ------------------------------------------------------------------
        # Bước 1: Prepare Data (OlistTabularDataset & train/val DataLoaders)
        # ------------------------------------------------------------------
        X_tr, y_tr, X_es, y_es = self._split_internal_validation(X_arr, y_arr)
        train_dataset = OlistTabularDataset(X_tr, y_tr)
        val_dataset = OlistTabularDataset(X_es, y_es)

        bs = min(int(self.batch_size), max(2, len(train_dataset)))
        # Guard BatchNorm1d against a trailing 1-sample batch during training
        drop_last_train = bool(self.use_batchnorm) and (len(train_dataset) > bs) and (len(train_dataset) % bs == 1)

        generator = torch.Generator()
        generator.manual_seed(int(self.random_state))
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=bs,
            shuffle=True,
            drop_last=drop_last_train,
            generator=generator,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=max(bs * 4, 1024),
            shuffle=False,
        )

        # ------------------------------------------------------------------
        # Bước 2: Define Model (OlistTabularMLP -> .to(device))
        # ------------------------------------------------------------------
        hidden_seq = tuple(int(h) for h in self.hidden_dims)
        model = OlistTabularMLP(
            input_dim=self.n_features_in_,
            hidden_dims=hidden_seq,
            dropout=float(self.dropout),
            use_batchnorm=bool(self.use_batchnorm),
        ).to(device)

        # ------------------------------------------------------------------
        # Bước 3: Loss Function & Optimizer
        # ------------------------------------------------------------------
        pos_w = torch.tensor([float(self.pos_weight)], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(self.lr),
            weight_decay=float(self.weight_decay),
        )

        # ------------------------------------------------------------------
        # Bước 4 & Bước 5: Training Loop + Validation (Early Stopping)
        # ------------------------------------------------------------------
        num_epochs = int(self.max_epochs)
        best_val_loss = float("inf")
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_epoch = 1
        epochs_no_improve = 0
        history: List[Dict[str, Any]] = []

        model.train()
        epoch_bar = make_progress(
            range(1, num_epochs + 1),
            total=num_epochs,
            desc="    [PyTorch MLP Epochs]",
            unit="ep",
            leave=False,
            disable=(not self.show_progress) or None,
        )
        for epoch in epoch_bar:
            running_loss = 0.0
            n_seen = 0

            for batch_idx, (data, labels) in enumerate(train_dataloader):
                # (1) Chuyển batch sang device
                data = data.to(device)
                labels = labels.to(device)
                # (2) Xóa gradient cũ
                optimizer.zero_grad()
                # (3) Lan truyền xuôi (Forward pass)
                outputs = model(data)
                # (4) Tính hàm mất mát (Loss)
                loss = criterion(outputs, labels)
                # (5) Lan truyền ngược (Backward pass)
                loss.backward()
                # (6) Cập nhật trọng số (Optimizer step)
                optimizer.step()

                batch_n = int(labels.size(0))
                running_loss += float(loss.item()) * batch_n
                n_seen += batch_n

            train_loss = float(running_loss / max(1, n_seen))

            # Bước 5: Gọi validate() cuối mỗi epoch và gọi lại model.train() ngay sau đó
            val_loss, val_metrics = validate(model, val_dataloader, criterion, device)
            model.train()

            val_pr_auc = val_metrics["pr_auc"]
            val_roc_auc = val_metrics["roc_auc"]
            logger.debug(
                "MLP Epoch %d/%d | train_loss=%.5f | val_loss=%.5f | val_pr_auc=%.4f",
                epoch,
                num_epochs,
                train_loss,
                val_loss,
                val_pr_auc if not np.isnan(val_pr_auc) else 0.0,
            )

            improved = val_loss < (best_val_loss - 1e-5)
            if improved:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            epoch_bar.set_postfix_str(
                f"tr_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"pr={val_pr_auc if not np.isnan(val_pr_auc) else 0.0:.3f} best_ep={best_epoch}"
            )

            history.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_pr_auc": round(val_pr_auc, 6) if not np.isnan(val_pr_auc) else None,
                "val_roc_auc": round(val_roc_auc, 6) if not np.isnan(val_roc_auc) else None,
                "is_best_epoch": False,
            })

            if epochs_no_improve >= int(self.patience):
                break
        epoch_bar.close()

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()

        for row in history:
            row["is_best_epoch"] = row["epoch"] == best_epoch

        self.model_ = model
        self.history_ = history
        self.best_epoch_ = int(best_epoch)
        self.best_val_loss_ = float(best_val_loss)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities [P(y=0), P(y=1)] via eval/no_grad DataLoader forward pass."""
        check_is_fitted(self, ["model_", "classes_"])
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array for X, got shape {X_arr.shape}.")

        pred_loader = DataLoader(
            OlistTabularDataset(X_arr, labels=None),
            batch_size=max(int(self.batch_size) * 4, 1024),
            shuffle=False,
        )
        self.model_.eval()
        probs_chunks: List[np.ndarray] = []
        with torch.no_grad():
            for xb in pred_loader:
                xb = xb.to(self.device_)
                p1 = torch.sigmoid(self.model_(xb)).cpu().numpy().astype(np.float64)
                probs_chunks.append(p1)

        p_pos = np.concatenate(probs_chunks) if probs_chunks else np.array([], dtype=np.float64)
        p_pos = np.clip(p_pos, 0.0, 1.0)
        return np.column_stack([1.0 - p_pos, p_pos])

    def predict(self, X: Any) -> np.ndarray:
        """Predict binary class labels {0, 1} at threshold 0.5."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def get_history_df(self) -> pd.DataFrame:
        """Return per-epoch training & internal-validation history as a DataFrame."""
        check_is_fitted(self, ["history_"])
        return pd.DataFrame(self.history_)


# ==============================================================================
# BƯỚC 6: SAVE & LOAD MODEL — state_dict (.pth) + Reload Verification & History
# ==============================================================================


def _unwrap_mlp(fitted_estimator: Any) -> PyTorchMLPClassifier:
    mlp = fitted_estimator
    if hasattr(fitted_estimator, "named_steps"):
        if "model" in fitted_estimator.named_steps:
            mlp = fitted_estimator.named_steps["model"]
        elif "classifier" in fitted_estimator.named_steps:
            mlp = fitted_estimator.named_steps["classifier"]
    if not isinstance(mlp, PyTorchMLPClassifier) or not hasattr(mlp, "model_"):
        raise ValueError("Expected a fitted PyTorchMLPClassifier or Pipeline wrapping one.")
    return mlp


def save_mlp_weights(fitted_estimator: Any, weights_path: Path) -> Path:
    """Save best PyTorch MLP weights using torch.save(model.state_dict(), path) (Step 6).

    What: Serializes only the PyTorch state_dict tensors to a .pth file.
    Why: Follows pure PyTorch Step 6 best practice for portable, architecture-safe weight saving.
    Input: fitted_estimator (PyTorchMLPClassifier or Pipeline), weights_path (Path, e.g. models/mlp_best_weights.pth).
    Output: Path to saved .pth weights file.
    How: Unwraps PyTorchMLPClassifier, ensures parent directory exists, and calls torch.save(state_dict).
    """
    mlp = _unwrap_mlp(fitted_estimator)
    weights_path = Path(weights_path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mlp.model_.state_dict(), weights_path)
    return weights_path


def load_and_verify_mlp_weights(
    weights_path: Path,
    input_dim: int,
    hidden_dims: Sequence[int],
    dropout: float,
    use_batchnorm: bool,
    X_sample: Any,
    expected_probs: Optional[np.ndarray] = None,
    device: Optional[torch.device] = None,
) -> Tuple[OlistTabularMLP, np.ndarray]:
    """Re-instantiate OlistTabularMLP, load state_dict from .pth, call .eval(), and verify predictions (Step 6).

    What: Reloads saved PyTorch weights into a fresh model instance and optionally checks exact output parity.
    Why: Verifies lossless Step 6 save/load round-trip on CPU/GPU before handoff to Phase 6–8.
    Input: weights_path, architecture params (input_dim, hidden_dims, dropout, use_batchnorm), X_sample, optional expected_probs/device.
    Output: Tuple (reloaded_model: OlistTabularMLP, reloaded_probs: np.ndarray of P(y=1)).
    How: Builds OlistTabularMLP, calls load_state_dict(torch.load(..., map_location=device, weights_only=True)) and .eval().
    """
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reloaded_model = OlistTabularMLP(
        input_dim=int(input_dim),
        hidden_dims=hidden_dims,
        dropout=float(dropout),
        use_batchnorm=bool(use_batchnorm),
    ).to(target_device)

    state_dict = torch.load(Path(weights_path), map_location=target_device, weights_only=True)
    reloaded_model.load_state_dict(state_dict)
    reloaded_model.eval()

    X_arr = np.asarray(X_sample, dtype=np.float32)
    with torch.no_grad():
        logits = reloaded_model(torch.from_numpy(X_arr).to(target_device))
        reloaded_probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)

    if expected_probs is not None:
        exp_arr = np.asarray(expected_probs, dtype=np.float64).ravel()
        if not np.allclose(reloaded_probs, exp_arr, atol=1e-5):
            raise AssertionError("Reloaded PyTorch MLP weights produced predictions mismatched with original model!")

    return reloaded_model, reloaded_probs


def save_mlp_training_history(
    fitted_estimator: Any,
    models_dir: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Export MLP training history to models/mlp_training_history.csv and .json.

    What: Writes epoch-by-epoch train_loss, val_loss, val_pr_auc, and metadata to CSV and JSON.
    Why: Required Phase 5 DoD artifact powering loss curve visualization and convergence verification.
    Input: fitted_estimator (PyTorchMLPClassifier or Pipeline wrapping one), models_dir (Path), optional metadata dict.
    Output: Tuple (csv_path, json_path).
    How: Unwraps Pipeline if needed, attaches metadata columns, and writes both CSV and JSON files.
    """
    mlp = _unwrap_mlp(fitted_estimator)
    models_dir.mkdir(parents=True, exist_ok=True)
    hist_df = mlp.get_history_df()
    meta = dict(metadata or {})
    for key in ("strategy", "run_id"):
        if key in meta:
            hist_df[key] = meta[key]

    csv_path = models_dir / "mlp_training_history.csv"
    json_path = models_dir / "mlp_training_history.json"

    hist_df.to_csv(csv_path, index=False, encoding="utf-8")
    payload = {
        "best_epoch": mlp.best_epoch_,
        "best_val_loss": round(mlp.best_val_loss_, 6),
        "hyperparams": {
            "hidden_dims": list(mlp.hidden_dims),
            "dropout": mlp.dropout,
            "use_batchnorm": mlp.use_batchnorm,
            "lr": mlp.lr,
            "weight_decay": mlp.weight_decay,
            "batch_size": mlp.batch_size,
            "max_epochs": mlp.max_epochs,
            "patience": mlp.patience,
            "pos_weight": mlp.pos_weight,
            "early_stopping_split": mlp.early_stopping_split,
            "random_state": mlp.random_state,
        },
        **meta,
        "history": mlp.history_,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return csv_path, json_path


def build_mlp(cfg: Dict[str, Any], **overrides: Any) -> PyTorchMLPClassifier:
    """Instantiate PyTorchMLPClassifier from config.yaml with optional overrides.

    What: Factory function configuring PyTorch MLP architecture, optimizer, BatchNorm, and early stopping.
    Why: Integrates pure 6-step PyTorch MLP cleanly into src.model.build_model('mlp', cfg) and sklearn pipelines.
    Input: cfg (dict from config.yaml), optional overrides (hidden_dims, dropout, use_batchnorm, pos_weight, early_stopping_split).
    Output: Unfitted PyTorchMLPClassifier instance.
    How: Reads models.mlp parameters and project.random_state from cfg, converts hidden_dims to tuple, merges overrides.
    """
    model_cfg = dict(cfg.get("models", {}).get("mlp", {}))
    seed = int(cfg.get("project", {}).get("random_state", 42))

    raw_hidden = overrides.pop("hidden_dims", model_cfg.get("hidden_dims", [128, 64]))
    params: Dict[str, Any] = {
        "hidden_dims": tuple(int(h) for h in raw_hidden),
        "dropout": float(model_cfg.get("dropout", 0.25)),
        "use_batchnorm": bool(model_cfg.get("use_batchnorm", True)),
        "lr": float(model_cfg.get("lr", 1.0e-3)),
        "weight_decay": float(model_cfg.get("weight_decay", 1.0e-4)),
        "batch_size": int(model_cfg.get("batch_size", 256)),
        "max_epochs": int(model_cfg.get("max_epochs", 50)),
        "patience": int(model_cfg.get("patience", 7)),
        "pos_weight": 1.0,
        "random_state": seed,
    }
    params.update(overrides)
    if not isinstance(params["hidden_dims"], tuple):
        params["hidden_dims"] = tuple(int(h) for h in params["hidden_dims"])
    return PyTorchMLPClassifier(**params)
