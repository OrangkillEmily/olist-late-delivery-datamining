"""Phase 8 End-to-End Pipeline Orchestrator (Phases 1 -> 8).

What: Executes the complete reproducible Olist Early Late-Delivery Prediction workflow in a single command:
      Phase 1 (Data Integration) -> Phase 2 (EDA) -> Phase 3 (Feature Engineering) -> Phase 4 (Baselines) ->
      Phase 5 (5 Model Families, Imbalance & OOF Calibration) -> Phase 6 (Cost Optimization, Locked Test & Bootstrap) ->
      Phase 7 (3-Layer Explainability, Error Analysis & RQ4 Regional Fairness) -> Phase 8 (Model Summary & Multi-Format Reports).
Where: Invoked via `python scripts/run_pipeline.py` or `python -m src.pipeline`.
How: Supports `--from-phase`, `--to-phase`, `--skip-train`, and `--smoke` flags with RunTracker logging & tqdm progress.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.tracking import RunTracker
from src.utils import load_config, make_progress, set_global_seeds


def _build_stage_registry(
    cfg: Dict[str, Any],
    smoke: bool = False,
) -> List[Tuple[int, str, Callable[[], Any]]]:
    """Return ordered list of (phase_number, stage_name, callable) for Phases 1 through 8."""

    def _p1() -> Any:
        from src import data_integration

        return data_integration.main()

    def _p2() -> Any:
        from src import eda

        return eda.main()

    def _p3() -> Any:
        from src import features

        return features.main()

    def _p4() -> Any:
        from src.train import run_phase4_baselines

        return run_phase4_baselines(cfg=cfg, save_artifacts=True)

    def _p5() -> Any:
        from src.train import run_phase5_modeling

        return run_phase5_modeling(cfg=cfg, save_artifacts=True, smoke=smoke)

    def _p6() -> Any:
        from src.evaluate import run_phase6_evaluation

        return run_phase6_evaluation(cfg=cfg, save_artifacts=True, smoke=smoke)

    def _p7() -> Any:
        from src.explain_fairness import run_phase7_explain_fairness

        return run_phase7_explain_fairness(cfg=cfg, save_artifacts=True, smoke=smoke)

    def _p8() -> Any:
        from src.model_summary import build_model_summary
        from src.report import render_all_reports

        summary_res = build_model_summary(cfg=cfg, sync_docs=True)
        report_res = render_all_reports(cfg=cfg)
        return {"model_summary": summary_res["paths"], "reports": report_res["paths"]}

    return [
        (1, "phase1_data_integration", _p1),
        (2, "phase2_eda_audit", _p2),
        (3, "phase3_feature_engineering", _p3),
        (4, "phase4_baselines", _p4),
        (5, "phase5_modeling_calibration", _p5),
        (6, "phase6_evaluation_bootstrap", _p6),
        (7, "phase7_explainability_fairness", _p7),
        (8, "phase8_summary_and_reports", _p8),
    ]


def run_full_pipeline(
    cfg: Optional[Dict[str, Any]] = None,
    from_phase: int = 1,
    to_phase: int = 8,
    skip_train: bool = False,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Run selected phases of the end-to-end Olist pipeline reproducibly with global seed locking.

    What: Runs phases in [from_phase, to_phase] sequentially and logs stage durations via RunTracker.
    Why: Satisfies Phase 8 DoD single-command reproducibility (`python scripts/run_pipeline.py`).
    Input: cfg (optional dict), from_phase (1..8), to_phase (1..8), skip_train (skip Phases 4-7), smoke (fast mode).
    Output: Dict with run_id, completed_stages, stage_timings_sec, and outputs.
    How: Locks random_state from config.yaml, iterates over filtered stage registry, logs progress & checkpoints.
    """
    cfg = cfg or load_config()
    if not (1 <= int(from_phase) <= int(to_phase) <= 8):
        raise ValueError(f"Invalid phase range: from_phase={from_phase}, to_phase={to_phase} (expected 1..8).")

    seed = int(cfg["project"]["random_state"])
    set_global_seeds(seed)

    tracker = RunTracker(cfg)
    t_total = time.perf_counter()
    tracker.log_stage(
        "pipeline_orchestrator",
        "STARTED",
        {
            "from_phase": from_phase,
            "to_phase": to_phase,
            "skip_train": skip_train,
            "smoke": smoke,
            "random_state": seed,
        },
    )

    stages = _build_stage_registry(cfg, smoke=smoke)
    selected: List[Tuple[int, str, Callable[[], Any]]] = []
    for p_num, s_name, fn in stages:
        if p_num < from_phase or p_num > to_phase:
            continue
        if skip_train and p_num in (4, 5, 6, 7):
            continue
        selected.append((p_num, s_name, fn))

    timings: Dict[str, float] = {}
    outputs: Dict[str, Any] = {}
    try:
        with make_progress(selected, total=len(selected), desc="[Pipeline] End-to-End", unit="phase") as pbar:
            for p_num, s_name, fn in pbar:
                pbar.set_postfix_str(f"Phase {p_num}: {s_name}")
                tracker.logger.info("Executing Phase %d (%s)...", p_num, s_name)
                t0 = time.perf_counter()
                res = fn()
                dt = round(time.perf_counter() - t0, 2)
                timings[s_name] = dt
                outputs[s_name] = res
                tracker.log_stage(s_name, "COMPLETED", {"phase": p_num, "elapsed_sec": dt})

        total_sec = round(time.perf_counter() - t_total, 2)
        tracker.log_stage(
            "pipeline_orchestrator",
            "COMPLETED",
            {"total_elapsed_sec": total_sec, "stages_run": list(timings.keys())},
        )
        return {
            "run_id": tracker.run_id,
            "stages_run": list(timings.keys()),
            "stage_timings_sec": timings,
            "total_elapsed_sec": total_sec,
            "outputs": outputs,
        }
    except Exception as exc:
        tracker.log_stage("pipeline_orchestrator", "FAILED", {"error": str(exc)})
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser shared by `src/pipeline.py` and `scripts/run_pipeline.py`."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end Olist Early Late-Delivery Prediction pipeline (Phases 1–8)."
    )
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.yaml.")
    parser.add_argument("--from-phase", type=int, default=1, choices=range(1, 9), help="First phase to execute (1..8).")
    parser.add_argument("--to-phase", type=int, default=8, choices=range(1, 9), help="Last phase to execute (1..8).")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip heavy modeling/evaluation/explainability phases (4–7) and reuse saved artifacts.",
    )
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke settings for Phases 5–7.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entrypoint for single-command pipeline execution."""
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config)
    run_full_pipeline(
        cfg=cfg,
        from_phase=args.from_phase,
        to_phase=args.to_phase,
        skip_train=args.skip_train,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
