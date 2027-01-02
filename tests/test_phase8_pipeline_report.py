"""Phase 8 unit & integration tests: End-to-End Pipeline CLI & Zero-Hardcoding Multi-Format Report Engine."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from src.pipeline import build_arg_parser, run_full_pipeline
from src.report import build_report_context, fmt_vi_float, fmt_vi_int, render_all_reports
from src.utils import get_path, load_config

cfg = load_config()
METRICS_DIR = get_path(cfg["paths"]["metrics_dir"])
SUMMARY_DIR = get_path(cfg["paths"].get("model_summary_dir", "reports/model_summary"))
MODELS_DIR = get_path(cfg["paths"]["models_dir"])
FIGURES_DIR = get_path(cfg["paths"]["figures_dir"])
PREDS_DIR = get_path(cfg["paths"]["predictions_dir"])
LATEX_DIR = get_path(cfg["paths"].get("report_latex_dir", "latex_report"))


def test_vietnamese_formatters_and_pipeline_cli_validation() -> None:
    assert fmt_vi_int(96470) == "96.470"
    assert fmt_vi_float(0.07384, 4) == "0,0738"
    assert fmt_vi_float(-46.51, 2, signed=True) == "-46,51"

    parser = build_arg_parser()
    args = parser.parse_args(["--from-phase", "5", "--to-phase", "8", "--skip-train", "--smoke"])
    assert args.from_phase == 5
    assert args.to_phase == 8
    assert args.skip_train is True
    assert args.smoke is True

    with pytest.raises(ValueError, match="Invalid phase range"):
        run_full_pipeline(cfg=cfg, from_phase=7, to_phase=3)


def test_render_all_reports_isolated_and_latex_macros_complete(tmp_path: Path) -> None:
    if not (METRICS_DIR / "test_final_metrics.csv").exists() or not (SUMMARY_DIR / "model_summary.json").exists():
        pytest.skip("Phases 5–7 artifacts not available on disk.")

    cfg_tmp = copy.deepcopy(cfg)
    cfg_tmp["paths"]["logs_dir"] = str(tmp_path / "logs")
    cfg_tmp["paths"]["progress_dir"] = str(tmp_path / "progress")

    out_reports = tmp_path / "reports"
    out_latex = tmp_path / "latex_report"
    out_docs = tmp_path / "docs"

    res = render_all_reports(
        cfg=cfg_tmp,
        metrics_dir=METRICS_DIR,
        summary_dir=SUMMARY_DIR,
        models_dir=MODELS_DIR,
        figures_dir=FIGURES_DIR,
        predictions_dir=PREDS_DIR,
        reports_dir=out_reports,
        latex_dir=out_latex,
        docs_dir=out_docs,
    )

    # 1. Verify every output file exists and is non-empty
    for key in (
        "report_context_json",
        "metrics_ledger_md",
        "latex_macros_tex",
        "final_report_md",
        "final_report_html",
        "slides_html",
        "slides_md",
    ):
        p = Path(res["paths"][key])
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty Phase 8 deliverable: {key} ({p})"

    # 2. Verify zero leftover placeholder markers in generated MD, HTML Report, and HTML Slides
    for key in ("metrics_ledger_md", "final_report_md", "final_report_html", "slides_html", "slides_md"):
        content = Path(res["paths"][key]).read_text(encoding="utf-8")
        for forbidden in ("[TODO]", "???", "CẦN BỔ SUNG"):
            assert forbidden not in content, f"Placeholder {forbidden!r} leaked into {key}"

    # 3. Verify Base64 never leaks into clean GitHub Markdown report
    md_text = Path(res["paths"]["final_report_md"]).read_text(encoding="utf-8")
    assert "data:image/png;base64" not in md_text

    # 4. Verify 24 slides (20 main + 4 Backup Q&A), Progress Bar, Grid ('G'), Speaker Notes & valid images
    slides_html = Path(res["paths"]["slides_html"]).read_text(encoding="utf-8")
    assert slides_html.count('<section class="slide') == 24
    assert slides_html.count('data-notes=') == 24
    assert 'id="progressBar"' in slides_html
    assert 'id="gridOverlay"' in slides_html
    assert slides_html.count('BACKUP · Q&amp;A') >= 4
    img_srcs = re.findall(r'<img[^>]+src="([^"]*)"', slides_html)
    assert len(img_srcs) >= 16, f"Expected >=16 embedded images in 24-slide deck, got {len(img_srcs)}"
    assert all(s.startswith("data:image/") and len(s) > 200 for s in img_srcs), "Empty or broken <img> src found in slides!"

    # 4b. Verify Task 1 fixes (Spearman macros populated, Mean |SHAP| distinct, region names & error causes formatted)
    macros_text = Path(res["paths"]["latex_macros_tex"]).read_text(encoding="utf-8")
    assert r"\newcommand{\ValNbSpearmanDistKmday}{0,9641}" in macros_text
    assert r"\newcommand{\ValNbSpearmanDistFreight}{0,5844}" in macros_text
    shap_tab = (out_latex / "generated" / "tables" / "tab_shap_top10.tex").read_text(encoding="utf-8")
    assert r"Mean \textbar{}SHAP\textbar{}" in shap_tab
    fair_tab = (out_latex / "generated" / "tables" / "tab_fairness_rq4.tex").read_text(encoding="utf-8")
    for reg in ("Central-West", "North", "Northeast", "South", "Southeast"):
        assert f"& {reg} &" in fair_tab
    err_tab = (out_latex / "generated" / "tables" / "tab_error_causes.tex").read_text(encoding="utf-8")
    assert "Siết chặt SLA hậu 20/06" in err_tab
    feat_tab = (out_latex / "generated" / "tables" / "tab_features_5groups.tex").read_text(encoding="utf-8")
    assert "km_per_promised_day" in feat_tab

    # 5. Verify EVERY \Val... macro and \input{generated/tables/...} used in real latex_report/chapters/*.tex exists!
    defined_macros = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", macros_text))

    chapters_dir = LATEX_DIR / "chapters"
    if chapters_dir.exists():
        for tex_file in chapters_dir.glob("*.tex"):
            tex_src = tex_file.read_text(encoding="utf-8")
            used_macros = set(re.findall(r"\\((?:Val|Report|RunID)[A-Za-z]+)", tex_src))
            missing_macros = used_macros - defined_macros
            assert not missing_macros, f"Undefined LaTeX macros in {tex_file.name}: {sorted(missing_macros)}"

            used_tables = re.findall(r"\\input\{generated/tables/([^}]+)\}", tex_src)
            for tab_name in used_tables:
                tab_p = out_latex / "generated" / "tables" / tab_name
                assert tab_p.exists() and tab_p.stat().st_size > 0, (
                    f"Missing generated LaTeX table referenced in {tex_file.name}: {tab_name}"
                )

    # 6. Verify report_context.json integrity
    ctx_loaded = json.loads(Path(res["paths"]["report_context_json"]).read_text(encoding="utf-8"))
    assert ctx_loaded["meta"]["lecturer"] == "TS. Tăng Lê Ngọc Gia Huy"
    assert len(ctx_loaded["meta"]["authors"]) == 3
    assert all(f["exists"] for f in ctx_loaded["figures"].values()), "One or more of the 23 figures missing on disk!"
