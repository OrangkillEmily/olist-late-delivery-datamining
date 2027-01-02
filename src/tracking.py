"""Experiment tracking: Run_ID generation, structured logging, and JSON checkpoints."""

from __future__ import annotations

import csv
import json
import logging
import uuid
from datetime import datetime
from typing import Any, Dict, Optional

from src.utils import ensure_dir


class _TqdmSafeStreamHandler(logging.StreamHandler):
    """Console log handler that writes via tqdm.write() so active progress bars stay unbroken."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            try:
                from tqdm.auto import tqdm

                tqdm.write(msg)
            except ImportError:
                super().emit(record)
        except Exception:
            self.handleError(record)


def generate_run_id() -> str:
    """Generate a unique timestamped Run_ID.

    What: Creates an identifier formatted as YYYYMMDD_HHMMSS_<6-char-hex>.
    Why: Links logs, progress checkpoints, metrics, and figures to a specific experiment run.
    Input: None.
    Output: str — unique Run_ID string.
    How: Combines current local timestamp with 6 hex characters from uuid4().
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_hash = uuid.uuid4().hex[:6]
    return f"{ts}_{short_hash}"


class RunTracker:
    """Manage logging, JSON stage checkpoints, and experiment_logs.csv per run."""

    def __init__(self, cfg: Dict[str, Any], run_id: Optional[str] = None) -> None:
        """Initialize RunTracker with file/console logger and checkpoint paths.

        What: Sets up Run_ID, logger writing to logs/run_<id>.log, and JSON checkpoint state.
        Why: Guarantees full auditability and reproducibility for every pipeline run.
        Input: cfg (dict) from config.yaml; optional run_id (str).
        Output: None.
        How: Creates directories via ensure_dir() and attaches a StreamHandler + FileHandler.
        """
        self.cfg = cfg
        self.run_id = run_id or generate_run_id()
        paths = cfg.get("paths", {})

        self.logs_dir = ensure_dir(paths.get("logs_dir", "logs"))
        self.progress_dir = ensure_dir(paths.get("progress_dir", "progress_results"))
        self.docs_dir = ensure_dir(paths.get("docs_dir", "docs"))

        self.log_file = self.logs_dir / f"run_{self.run_id}.log"
        self.progress_file = self.progress_dir / f"progress_{self.run_id}.json"
        self.experiment_log_csv = self.docs_dir / "experiment_logs.csv"

        self.state: Dict[str, Any] = {
            "run_id": self.run_id,
            "project": cfg.get("project", {}).get("name", "olist-late-delivery-datamining"),
            "random_state": cfg.get("project", {}).get("random_state", 42),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "stages": {},
        }
        self.logger = self._setup_logger()
        self._save_progress()

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"olist_pipeline.{self.run_id}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
            fh = logging.FileHandler(self.log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            sh = _TqdmSafeStreamHandler()
            sh.setFormatter(fmt)
            logger.addHandler(fh)
            logger.addHandler(sh)
        return logger

    def _save_progress(self) -> None:
        with self.progress_file.open("w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)

    def log_stage(self, stage_name: str, status: str, details: Optional[Dict[str, Any]] = None) -> None:
        """Record the status and metadata of a pipeline stage.

        What: Updates the JSON checkpoint and logs a structured stage message.
        Why: Tracks exact completion state and runtime metrics for every phase.
        Input: stage_name (str), status (str, e.g., 'STARTED'|'COMPLETED'|'FAILED'), details (dict).
        Output: None.
        How: Writes timestamped stage entry into progress_<run_id>.json and emits a log line.
        """
        self.state["stages"][stage_name] = {
            "status": status,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "details": details or {},
        }
        self._save_progress()
        self.logger.info("[%s] status=%s | details=%s", stage_name, status, details or {})

    def append_experiment_row(self, row: Dict[str, Any]) -> None:
        """Append a summary experiment row to docs/experiment_logs.csv.

        What: Records model evaluation metrics for a completed run in CSV format.
        Why: Maintains an immutable history of experiments across Phases 4–6.
        Input: row (dict) containing keys such as model_name, split, pr_auc, roc_auc, total_cost.
        Output: None.
        How: Creates header if missing, then appends row prefixed with run_id and timestamp.
        """
        fieldnames = [
            "run_id",
            "timestamp",
            "stage",
            "model_name",
            "imbalance_strategy",
            "split",
            "pr_auc",
            "roc_auc",
            "f1_late",
            "threshold",
            "total_cost_5_1",
            "notes",
        ]
        write_header = not self.experiment_log_csv.exists() or self.experiment_log_csv.stat().st_size == 0
        payload = {k: row.get(k, "") for k in fieldnames}
        payload["run_id"] = self.run_id
        payload["timestamp"] = datetime.now().isoformat(timespec="seconds")

        with self.experiment_log_csv.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(payload)

    def close(self) -> None:
        """Flush and close attached file handlers cleanly.

        What: Releases file handles held by the run logger.
        Why: Prevents file-locking issues on Windows during pytest or repeated runs.
        Input: None.
        Output: None.
        How: Closes and removes all handlers from self.logger.
        """
        for handler in list(self.logger.handlers):
            handler.flush()
            handler.close()
            self.logger.removeHandler(handler)
