"""Shared utilities: project paths, YAML config loader, global seeds, and Haversine."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def is_running_under_pytest() -> bool:
    """Return True when code executes inside pytest so progress bars stay quiet in test logs."""
    return "PYTEST_CURRENT_TEST" in os.environ


def make_progress(
    iterable: Optional[Iterable[Any]] = None,
    total: Optional[int] = None,
    desc: str = "",
    unit: str = "it",
    leave: bool = True,
    disable: Optional[bool] = None,
) -> Any:
    """Create a Windows-safe tqdm progress bar that coordinates cleanly with logging.

    What: Wraps an iterable or manual counter in a tqdm progress bar with elapsed time and ETA.
    Why: Gives continuous live feedback during long CPU runs (SMOTENC, 5-fold CV, PyTorch MLP, RF, Calibration).
    Input: iterable (optional), total (optional int), desc (str), unit (str), leave (bool), disable (optional bool).
    Output: tqdm progress bar object (or lightweight no-op fallback if tqdm is not installed).
    How: Uses tqdm with ascii=True (safe on Windows cp1252/PowerShell) and auto-disables under pytest unless forced.
    """
    should_disable = is_running_under_pytest() if disable is None else bool(disable)
    try:
        from tqdm.auto import tqdm

        return tqdm(
            iterable=iterable,
            total=total,
            desc=desc,
            unit=unit,
            leave=leave,
            disable=should_disable,
            dynamic_ncols=True,
            ascii=True,
            mininterval=0.2,
        )
    except ImportError:
        class _FallbackBar:
            def __init__(self, it: Optional[Iterable[Any]]) -> None:
                self._it = it

            def __iter__(self) -> Any:
                return iter(self._it) if self._it is not None else iter(())

            def __enter__(self) -> "_FallbackBar":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def update(self, n: int = 1) -> None:
                return None

            def set_postfix_str(self, s: str = "", refresh: bool = True) -> None:
                return None

            def set_description(self, desc_str: str = "", refresh: bool = True) -> None:
                return None

            def close(self) -> None:
                return None

        return _FallbackBar(iterable)


def get_path(relative_path: str | Path) -> Path:
    """Resolve a path relative to the project root.

    What: Converts a relative path string into an absolute Path anchored at PROJECT_ROOT.
    Why: Prevents broken file paths regardless of the current working directory.
    Input: relative_path (str | Path) — path relative to repository root.
    Output: Path — resolved absolute path.
    How: Joins PROJECT_ROOT with the provided relative path if not already absolute.
    """
    path = Path(relative_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not exist.

    What: Ensures a target directory exists on disk.
    Why: Safely writes logs, checkpoints, figures, and processed artifacts.
    Input: path (str | Path) — directory path (relative to root or absolute).
    Output: Path — absolute Path to the created/existing directory.
    How: Resolves path via get_path() and calls mkdir(parents=True, exist_ok=True).
    """
    target = get_path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Load centralized YAML configuration.

    What: Reads and parses config.yaml into a Python dictionary.
    Why: Keeps schemas, hyperparameters, file paths, and cost matrix in one source of truth.
    Input: config_path (str | Path) — path to YAML configuration file.
    Output: Dict[str, Any] — parsed configuration dictionary.
    How: Resolves path relative to PROJECT_ROOT and loads using yaml.safe_load().
    """
    cfg_file = get_path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")
    with cfg_file.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_global_seeds(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch (if installed).

    What: Sets deterministic seeds for reproducible experiments.
    Why: Ensures identical data splits, CV folds, and model initializations across machines.
    Input: seed (int) — integer seed value (default: 42).
    Output: None.
    How: Configures PYTHONHASHSEED, random, numpy.random, and torch seeds if torch is available.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray:
    """Compute vectorized great-circle distance in kilometers via Haversine formula.

    What: Calculates shortest distance over the Earth's surface between coordinate pairs.
    Why: Shipping distance between seller and customer is a primary spatial predictor of delay.
    Input: lat1, lon1, lat2, lon2 — scalar or array-like coordinates in decimal degrees.
    Output: np.ndarray — distances in kilometers (NaN preserved if any coordinate is missing).
    How: Converts degrees to radians and applies Earth radius R = 6371.0088 km.
    """
    r_earth_km = 6371.0088
    lat1_rad = np.radians(np.asarray(lat1, dtype=float))
    lon1_rad = np.radians(np.asarray(lon1, dtype=float))
    lat2_rad = np.radians(np.asarray(lat2, dtype=float))
    lon2_rad = np.radians(np.asarray(lon2, dtype=float))

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r_earth_km * c
