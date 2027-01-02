"""Phase 0 smoke & raw-schema tests: verify config, seeds, Haversine, RunTracker, Registry, and raw CSVs."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_validator import validate_raw_datasets
from src.model import MODEL_REGISTRY, build_model
from src.tracking import RunTracker
from src.utils import get_path, haversine_km, load_config, set_global_seeds


def test_load_config_core_keys() -> None:
    cfg = load_config()
    assert cfg["project"]["random_state"] == 42
    assert cfg["cost_matrix"]["primary_fn_cost"] == 5.0
    assert cfg["cost_matrix"]["primary_fp_cost"] == 1.0
    assert cfg["data"]["csv_encoding"] == "utf-8-sig"
    assert cfg["data"]["expected_valid_delivered_orders"] == 96470
    assert "order_delivered_carrier_date" in cfg["data"]["forbidden_columns"]
    assert "product_name_lenght" in cfg["data"]["expected_schemas"]["products"]


def test_global_seeds_reproducibility() -> None:
    set_global_seeds(42)
    a = np.random.rand(5)
    set_global_seeds(42)
    b = np.random.rand(5)
    assert np.allclose(a, b)


def test_haversine_known_distance() -> None:
    dist = float(haversine_km(-23.5505, -46.6333, -22.9068, -43.1729))
    assert 350.0 < dist < 370.0
    assert float(haversine_km(10.77, 106.70, 10.77, 106.70)) == 0.0


def test_model_registry_builds_all_models() -> None:
    cfg = load_config()
    expected = {
        "rule_baseline",
        "decision_tree",
        "naive_bayes",
        "logistic_regression",
        "mlp",
        "random_forest",
    }
    assert set(MODEL_REGISTRY.keys()) == expected
    for name in expected:
        try:
            model = build_model(name, cfg)
            assert model is not None
        except NotImplementedError:
            # Phase 0: các tệp thuật toán Phase 4–5 chưa triển khai
            continue

def test_run_tracker_creates_log_and_checkpoint(tmp_path) -> None:
    cfg = load_config()
    cfg_copy = dict(cfg)
    cfg_copy["paths"] = {
        "logs_dir": str(tmp_path / "logs"),
        "progress_dir": str(tmp_path / "progress_results"),
        "docs_dir": str(tmp_path / "docs"),
    }
    tracker = RunTracker(cfg_copy, run_id="test_run_001")
    tracker.log_stage("smoke", "COMPLETED", {"ok": True})
    tracker.append_experiment_row({"stage": "smoke", "model_name": "dummy", "pr_auc": 0.5})
    tracker.close()

    assert (tmp_path / "logs" / "run_test_run_001.log").exists()
    assert (tmp_path / "progress_results" / "progress_test_run_001.json").exists()
    assert (tmp_path / "docs" / "experiment_logs.csv").exists()


def test_raw_olist_csv_schemas_if_present() -> None:
    cfg = load_config()
    raw_dir = get_path(cfg["paths"]["raw_dir"])
    if not (raw_dir / cfg["data"]["raw_files"]["orders"]).exists():
        pytest.skip("Raw Olist CSVs not placed in data/raw/ yet.")

    audit = validate_raw_datasets(cfg, save_report=False)
    assert audit["all_required_present"], f"Missing CSVs: {audit['missing_files']}"
    assert audit["all_schemas_valid"], f"Schema errors: {audit['schema_errors']}"
    assert audit["tables"]["category_translation"]["has_utf8_bom"] is True
    assert audit["tables"]["customers"]["zip_sample_lengths"] == [5]
