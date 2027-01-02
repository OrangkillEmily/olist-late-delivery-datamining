"""Raw Data Validator: verify all 8 integrated Olist CSVs against config.yaml."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.utils import ensure_dir, get_path


def validate_raw_datasets(
    cfg: Dict[str, Any],
    raw_dir_override: str | Path | None = None,
    save_report: bool = True,
) -> Dict[str, Any]:
    """Validate existence, exact columns, encoding, and zip format of raw Olist CSVs.

    What: Audits the 8 integrated Olist CSV files (and logs status of excluded reviews CSV).
    Why: Catches missing files, UTF-8 BOM bugs, schema mismatches, and stripped leading zeros before Phase 1.
    Input: cfg (dict), optional raw_dir_override (Path), save_report (bool).
    Output: Dict summarizing presence, row/column counts, BOM detection, and schema validation status.
    How: Reads CSV headers/dtypes using encoding='utf-8-sig' and verifies against cfg['data']['expected_schemas'].
    """
    raw_dir = Path(raw_dir_override) if raw_dir_override is not None else get_path(cfg["paths"]["raw_dir"])
    raw_files: Dict[str, str] = cfg["data"]["raw_files"]
    expected_schemas: Dict[str, List[str]] = cfg["data"]["expected_schemas"]
    zip_cols: Dict[str, str] = cfg["data"].get("zip_code_columns", {})
    encoding = cfg["data"].get("csv_encoding", "utf-8-sig")

    report: Dict[str, Any] = {
        "raw_dir": str(raw_dir),
        "all_required_present": True,
        "all_schemas_valid": True,
        "missing_files": [],
        "schema_errors": {},
        "tables": {},
    }

    for key, filename in raw_files.items():
        fpath = raw_dir / filename
        is_excluded = key == "reviews_excluded"
        if not fpath.exists():
            if not is_excluded:
                report["all_required_present"] = False
                report["missing_files"].append(filename)
            report["tables"][key] = {"filename": filename, "exists": False, "excluded_from_modeling": is_excluded}
            continue

        with fpath.open("rb") as fb:
            has_bom = fb.read(3) == b"\xef\xbb\xbf"

        # Read header fast first, then count rows safely with dtype=str on zip columns
        dtype_map = {zip_cols[key]: str} if key in zip_cols else None
        df_head = pd.read_csv(fpath, nrows=5, encoding=encoding, dtype=dtype_map)
        actual_cols = list(df_head.columns)

        # Count lines quickly without loading geolocation fully into memory twice
        with fpath.open("rb") as fb:
            n_lines = sum(1 for _ in fb)
        approx_rows = max(0, n_lines - 1)

        table_info: Dict[str, Any] = {
            "filename": filename,
            "exists": True,
            "excluded_from_modeling": is_excluded,
            "size_mb": round(fpath.stat().st_size / (1024 * 1024), 3),
            "has_utf8_bom": has_bom,
            "approx_rows": approx_rows,
            "n_cols": len(actual_cols),
            "columns": actual_cols,
        }

        if not is_excluded and key in expected_schemas:
            expected_cols = expected_schemas[key]
            missing_cols = [c for c in expected_cols if c not in actual_cols]
            extra_cols = [c for c in actual_cols if c not in expected_cols]
            if missing_cols or extra_cols:
                report["all_schemas_valid"] = False
                report["schema_errors"][key] = {
                    "missing_columns": missing_cols,
                    "extra_columns": extra_cols,
                }
            table_info["schema_valid"] = not (missing_cols or extra_cols)

        if key in zip_cols and zip_cols[key] in df_head.columns:
            sample_lens = sorted(df_head[zip_cols[key]].dropna().astype(str).str.len().unique().tolist())
            table_info["zip_sample_lengths"] = sample_lens

        report["tables"][key] = table_info

    if save_report and report["all_required_present"]:
        metrics_dir = ensure_dir(cfg["paths"]["metrics_dir"])
        out_path = metrics_dir / "phase0_raw_schema_audit.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report
