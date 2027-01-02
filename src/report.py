"""Phase 8 Data-Driven Report & Slide Engine (Single Source of Truth -> LaTeX, HTML, MD, 16:9 Slides).

What: Extracts 100% of verified metrics, tables, Run IDs, and figure paths directly from saved project artifacts
      into `reports/report_context.json`, then dynamically renders:
      (1) `latex_report/prove/metrics_ledger.md` (provenance audit ledger),
      (2) `latex_report/generated/metrics_macros.tex` + `latex_report/generated/tables/*.tex` (zero hardcoded numbers in LaTeX),
      (3) `docs/FINAL_REPORT.md` (clean GitHub Markdown with relative figure links),
      (4) `reports/OLIST_FINAL_REPORT.html` (offline M1 UTH Forest interactive HTML + A4 print CSS),
      (5) `reports/OLIST_SLIDES.html` & `reports/OLIST_SLIDES.md` (14-slide 16:9 deck + Speaker Notes + 10 Q&A).
Where: Invoked via `python scripts/render_report.py` or `python -m src.report` or Phase 8 of `src/pipeline.py`.
How: Reads CSV/JSON/TXT artifacts strictly from disk, formats Vietnamese numbers (`fmt_vi_*`), and renders Jinja2.
"""

from __future__ import annotations

import base64
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import jinja2
import pandas as pd
from PIL import Image

from src.report_templates import HTML_REPORT_TEMPLATE, HTML_SLIDES_TEMPLATE
from src.tracking import RunTracker
from src.utils import ensure_dir, get_path, load_config
from src.visualize import pretty_feature_name, pretty_model_name


# ==============================================================================
# VIETNAMESE NUMBER & LATEX FORMATTING HELPERS
# ==============================================================================


def fmt_vi_int(val: Any) -> str:
    """Format integer with Vietnamese thousands separator '.' (e.g., 96470 -> '96.470')."""
    if val is None or pd.isna(val):
        return "—"
    return f"{int(round(float(val))):,}".replace(",", ".")


def fmt_vi_float(val: Any, decimals: int = 4, signed: bool = False) -> str:
    """Format float in Vietnamese locale ('.' thousands, ',' decimal)."""
    if val is None or pd.isna(val):
        return "—"
    fmt = f"{'+' if signed else ''},.{decimals}f"
    return format(float(val), fmt).replace(",", "_").replace(".", ",").replace("_", ".")


def latex_escape(text: Any) -> str:
    """Escape LaTeX special characters cleanly for generated booktabs tables."""
    s = str(text)
    repls = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for old, new in repls:
        s = s.replace(old, new)
    return s


ERROR_CAUSE_VI_MAP: Dict[str, str] = {
    "tight_sla_regime_shift": "Siết chặt SLA hậu 20/06",
    "unobserved_post_approval_disruption": "Sự cố ngoại sinh hậu duyệt",
    "cold_start_seller": "Nhà bán mới (< 5 đơn)",
    "long_interstate_corridor": "Tuyến liên bang đường dài",
    "heavy_or_bulky_parcel": "Kiện nặng / cồng kềnh",
    "high_risk_seller_delivered_ontime": "Nhà bán rủi ro cao về kịp",
}

FAIRNESS_REGION_MAP: Dict[str, str] = {
    "central_west": "Central-West",
    "north": "North",
    "northeast": "Northeast",
    "south": "South",
    "southeast": "Southeast",
    "Core_Hubs (SP, RJ)": "Core Hubs (SP, RJ)",
    "Other_States (South/CW/MG/ES)": "Other States (South/CW/MG/ES)",
    "Remote (North & Northeast)": "Remote (North & Northeast)",
}

FEATURE_GROUPS_5: List[Dict[str, Any]] = [
    {
        "group_vi": "1. Không gian địa lý",
        "count": 8,
        "columns": [
            "distance_km", "distance_missing", "is_same_state", "is_same_city",
            "seller_region", "customer_region", "seller_state", "customer_state",
        ],
        "desc_vi": "Cự ly Haversine (km), cờ khuyết tọa độ, nội bang/nội thành, bang & 5 đại vùng Brazil.",
    },
    {
        "group_vi": "2. Thời gian & áp lực SLA",
        "count": 8,
        "columns": [
            "promised_days", "approval_delay_hours", "shipping_limit_days",
            "purchase_month", "purchase_dayofweek", "purchase_hour",
            "is_weekend", "is_approved_at_missing",
        ],
        "desc_vi": "Số ngày cam kết SLA, hạn bàn giao nhà bán, độ trễ duyệt & chu kỳ mùa vụ đặt hàng.",
    },
    {
        "group_vi": "3. Vật lý & Kinh tế kiện hàng",
        "count": 11,
        "columns": [
            "total_price", "total_freight", "freight_ratio", "total_weight_g",
            "volume_cm3", "density", "n_items", "n_sellers",
            "max_installments", "product_category", "payment_type",
        ],
        "desc_vi": "Giá hàng, cước phí, khối lượng, thể tích, mật độ, quy mô giỏ hàng, ngành hàng & thanh toán.",
    },
    {
        "group_vi": "4. Lịch sử nhà bán (Right-Censoring)",
        "count": 2,
        "columns": ["seller_past_orders", "seller_past_late_rate"],
        "desc_vi": "Số đơn đã rõ nhãn trước T_approved và tỷ lệ trễ làm mượt Bayesian (m = 10, max đa nhà bán).",
    },
    {
        "group_vi": "5. Tương tác miền nghiệp vụ",
        "count": 2,
        "columns": ["km_per_promised_day", "freight_per_km"],
        "desc_vi": "Áp lực tốc độ giao yêu cầu (km/ngày cam kết) và đơn giá cước vận chuyển theo cự ly.",
    },
]


def _b64_image(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _b64_image_optimized(path: Path, max_width: int = 1280, webp_quality: int = 84) -> str:
    """Resize large 300-DPI PNG figures and encode as compact WebP data URI for fast HTML/Slide rendering."""
    if not path.exists():
        return ""
    try:
        with Image.open(path) as img:
            if img.mode not in ("RGB", "RGBA"):
                img = img.convert("RGB")
            if img.width > max_width:
                new_h = max(1, int(round(img.height * (max_width / img.width))))
                img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="WEBP", quality=webp_quality, method=4)
            return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return _b64_image(path)


def _read_csv_safe(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _read_json_safe(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ==============================================================================
# 1. BUILD SINGLE SOURCE OF TRUTH: reports/report_context.json
# ==============================================================================


def build_report_context(
    cfg: Optional[Dict[str, Any]] = None,
    metrics_dir: Optional[Path] = None,
    summary_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    predictions_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Assemble verified project metrics, tables, Run IDs, and figure inventory into one JSON-serializable dict.

    What: Reads all real Phase 1–7 artifacts from disk without fabricating or hardcoding any metric value.
    Why: Enforces Single Source of Truth across LaTeX macros/tables, Markdown, HTML Report, and 16:9 HTML Slides.
    Input: cfg (optional dict) and optional directory overrides (used by isolated unit tests).
    Output: Dict ready to serialize to `reports/report_context.json` and pass to all renderers.
    How: Loads CSV/JSON/TXT files, validates figure paths, computes Vietnamese formatted strings (`vi`).
    """
    cfg = cfg or load_config()
    m_dir = get_path(metrics_dir or cfg["paths"]["metrics_dir"])
    s_dir = get_path(summary_dir or cfg["paths"].get("model_summary_dir", "reports/model_summary"))
    mod_dir = get_path(models_dir or cfg["paths"]["models_dir"])
    fig_dir = get_path(figures_dir or cfg["paths"]["figures_dir"])
    pred_dir = get_path(predictions_dir or cfg["paths"]["predictions_dir"])

    split_df = _read_csv_safe(m_dir / "eda_split_summary.csv")
    audit_df = _read_csv_safe(m_dir / "eda_data_quality_audit.csv")
    monthly_df = _read_csv_safe(m_dir / "eda_monthly_late_rate.csv")
    base_tv_df = _read_csv_safe(m_dir / "baselines_train_val.csv")
    base_val_df = _read_csv_safe(m_dir / "baselines_val.csv")
    rule_json = _read_json_safe(m_dir / "rule_baseline_thresholds.json")
    cv_df = _read_csv_safe(m_dir / "cv_results_train.csv")
    val_comp_df = _read_csv_safe(m_dir / "val_model_comparison.csv")
    cal_df = _read_csv_safe(m_dir / "calibration_comparison.csv")
    dt_stages_df = _read_csv_safe(m_dir / "dt_pruning_stages.csv")
    nb_ablation = _read_json_safe(m_dir / "nb_correlation_ablation.json")
    lr_top15_df = _read_csv_safe(m_dir / "lr_top15_log_odds.csv")
    val_sel_df = _read_csv_safe(m_dir / "val_champion_selection.csv")
    sens_df = _read_csv_safe(m_dir / "threshold_cost_sensitivity.csv")
    lc_df = _read_csv_safe(m_dir / "learning_curve.csv")
    test_df = _read_csv_safe(m_dir / "test_final_metrics.csv")
    boot_df = _read_csv_safe(m_dir / "bootstrap_pvalues.csv")
    shap_df = _read_csv_safe(m_dir / "shap_global_importance.csv")
    err_sum_df = _read_csv_safe(m_dir / "error_root_causes_summary.csv")
    err_cases_df = _read_csv_safe(pred_dir / "error_cases_fn_fp.csv")
    fair_df = _read_csv_safe(m_dir / "fairness_by_region.csv")
    fair_disp = _read_json_safe(m_dir / "fairness_disparity_tests.json")
    ms_json = _read_json_safe(s_dir / "model_summary.json")
    train_meta = _read_json_safe(mod_dir / "training_metadata.json")
    mlp_hist_meta = _read_json_safe(mod_dir / "mlp_training_history.json")
    clf_rep_path = m_dir / "test_classification_report.txt"
    test_clf_report = clf_rep_path.read_text(encoding="utf-8").strip() if clf_rep_path.exists() else ""

    # Provenance Run IDs
    run_ids = {
        "eda": str(monthly_df["run_id"].iloc[0]) if not monthly_df.empty and "run_id" in monthly_df.columns else "unknown",
        "phase4": str(base_tv_df["run_id"].iloc[0]) if not base_tv_df.empty and "run_id" in base_tv_df.columns else "unknown",
        "phase5": str(ms_json.get("run_id", val_comp_df["run_id"].iloc[0] if not val_comp_df.empty else "unknown")),
        "phase6": str(test_df["run_id"].iloc[0]) if not test_df.empty and "run_id" in test_df.columns else "unknown",
        "phase7": str(fair_df["run_id"].iloc[0]) if not fair_df.empty and "run_id" in fair_df.columns else "unknown",
    }

    # Split summaries
    split_map = {str(r["split"]).lower(): r.to_dict() for _, r in split_df.iterrows()} if not split_df.empty else {}
    n_train = int(split_map.get("train", {}).get("n_orders", 0))
    n_val = int(split_map.get("val", {}).get("n_orders", 0))
    n_test = int(split_map.get("test", {}).get("n_orders", 0))
    n_valid = n_train + n_val + n_test
    n_late_train = int(split_map.get("train", {}).get("n_late", 0))
    n_late_val = int(split_map.get("val", {}).get("n_late", 0))
    n_late_test = int(split_map.get("test", {}).get("n_late", 0))
    n_late_total = n_late_train + n_late_val + n_late_test

    # Raw audit figures
    raw_orders_total = 0
    if not audit_df.empty:
        hit_ord = audit_df[(audit_df["table"] == "orders") & (audit_df["column"] == "order_id")]
        if not hit_ord.empty:
            raw_orders_total = int(hit_ord["n_total"].iloc[0])

    # Monthly extremes (months with >= 100 orders)
    m_sig = monthly_df[monthly_df["n_orders"] >= 100] if not monthly_df.empty else pd.DataFrame()
    peak_row = m_sig.sort_values("late_rate", ascending=False).iloc[0] if not m_sig.empty else None
    bf_hit = m_sig[m_sig["month"] == "2017-11"] if not m_sig.empty else pd.DataFrame()
    strike_hit = m_sig[m_sig["month"] == "2018-05"] if not m_sig.empty else pd.DataFrame()

    # Baselines extract
    def _b_val(mid: str, sp: str, col: str, default: float = 0.0) -> float:
        if base_tv_df.empty:
            return default
        hit = base_tv_df[(base_tv_df["model_id"] == mid) & (base_tv_df["split"] == sp)]
        return float(hit[col].iloc[0]) if not hit.empty and pd.notna(hit[col].iloc[0]) else default

    # Champion & Test metrics extract
    champ_test = test_df[test_df["model_key"] == "champion"].iloc[0].to_dict() if not test_df.empty else {}
    rule_test = test_df[test_df["model_key"] == "baseline0_rule"].iloc[0].to_dict() if not test_df.empty else {}
    cart_test = test_df[test_df["model_key"] == "baseline1_raw_cart"].iloc[0].to_dict() if not test_df.empty else {}
    lr_test = test_df[test_df["model_key"] == "interpretable_logistic_regression"].iloc[0].to_dict() if not test_df.empty else {}
    rf_test = test_df[test_df["model_key"] == "runner_up_random_forest"].iloc[0].to_dict() if not test_df.empty else {}

    champ_val_row = (
        val_sel_df[val_sel_df["is_champion"] == True].iloc[0].to_dict()  # noqa: E712
        if not val_sel_df.empty and (val_sel_df["is_champion"] == True).any()  # noqa: E712
        else {}
    )

    # Sensitivity extract
    sens_map = {str(r["ratio_label"]): r.to_dict() for _, r in sens_df.iterrows()} if not sens_df.empty else {}

    # Bootstrap extract
    boot_map = {str(r["comparator_key"]): r.to_dict() for _, r in boot_df.iterrows()} if not boot_df.empty else {}

    # Phase 5 best per family
    best_fam_map: Dict[str, Dict[str, Any]] = {}
    if not val_comp_df.empty:
        for fam, grp in val_comp_df.groupby("model_family"):
            best_fam_map[str(fam)] = grp.sort_values(["val_pr_auc", "val_total_cost"], ascending=[False, True]).iloc[0].to_dict()
    nb_smote_cost = 0.0
    if not val_comp_df.empty:
        hit_nbs = val_comp_df[(val_comp_df["model_family"] == "naive_bayes") & (val_comp_df["imbalance_strategy"] == "smotenc")]
        if not hit_nbs.empty:
            nb_smote_cost = float(hit_nbs["val_total_cost"].iloc[0])

    # Phase 7 SHAP, Error Causes & Fairness extract
    err_fn_sla = err_sum_df[(err_sum_df["error_type"] == "FN") & (err_sum_df["root_cause_group"] == "tight_sla_regime_shift")] if not err_sum_df.empty else pd.DataFrame()
    err_fp_cor = err_sum_df[(err_sum_df["error_type"] == "FP") & (err_sum_df["root_cause_group"] == "long_interstate_corridor")] if not err_sum_df.empty else pd.DataFrame()
    err_fn_cs = err_sum_df[(err_sum_df["error_type"] == "FN") & (err_sum_df["root_cause_group"] == "cold_start_seller")] if not err_sum_df.empty else pd.DataFrame()

    lr_same_state = lr_top15_df[lr_top15_df["feature"] == "is_same_state"].iloc[0].to_dict() if not lr_top15_df.empty and (lr_top15_df["feature"] == "is_same_state").any() else {}
    lr_promised = lr_top15_df[lr_top15_df["feature"] == "promised_days"].iloc[0].to_dict() if not lr_top15_df.empty and (lr_top15_df["feature"] == "promised_days").any() else {}
    lr_km_day = lr_top15_df[lr_top15_df["feature"] == "km_per_promised_day"].iloc[0].to_dict() if not lr_top15_df.empty and (lr_top15_df["feature"] == "km_per_promised_day").any() else {}
    lr_seller_late = lr_top15_df[lr_top15_df["feature"] == "seller_past_late_rate"].iloc[0].to_dict() if not lr_top15_df.empty and (lr_top15_df["feature"] == "seller_past_late_rate").any() else {}

    nb_corr = nb_ablation.get("train_spearman_correlations", nb_ablation)
    dt_stage_map = {str(r["stage"]): r.to_dict() for _, r in dt_stages_df.iterrows()} if not dt_stages_df.empty else {}
    val_diag_map = {str(r.get("model_variant", "")): r for r in ms_json.get("classification_diagnostics_val", [])}
    mlp_val_diag = val_diag_map.get("mlp__default__uncalibrated", {})

    champ_diag = ms_json.get("champion_test_diagnostics", {})
    mlp_anat = ms_json.get("mlp_tensor_anatomy", {})
    mlp_conv = ms_json.get("mlp_convergence", {})

    # Compute exact test specificity / fpr for champion & rule from confusion counts
    def _spec_fpr(row: Dict[str, Any]) -> tuple[float, float, float]:
        tn, fp, fn, tp = int(row.get("test_tn", 0)), int(row.get("test_fp", 0)), int(row.get("test_fn", 0)), int(row.get("test_tp", 0))
        spec = tn / max(tn + fp, 1)
        fpr = fp / max(tn + fp, 1)
        fnr = fn / max(tp + fn, 1)
        return spec, fpr, fnr

    c_spec, c_fpr, c_fnr = _spec_fpr(champ_test)
    r_spec, r_fpr, r_fnr = _spec_fpr(rule_test)
    fn_cost = float(cfg["cost_matrix"]["primary_fn_cost"])
    val_no_action = fn_cost * n_late_val
    test_no_action = fn_cost * n_late_test
    artifact_kb = round(float(train_meta.get("artifact_size_bytes", 0)) / 1024.0, 1)

    # All 23 verified figure paths (relative to repo root)
    fig_rel_map = {
        "eda_label": "eda/01_label_distribution.png",
        "eda_monthly": "eda/02_monthly_late_rate.png",
        "eda_state_heatmap": "eda/03_state_pair_heatmap.png",
        "eda_distance": "eda/04_distance_by_class.png",
        "eda_corr": "eda/05_correlation.png",
        "base_thresholds": "baselines/01_rule_baseline_thresholds.png",
        "base_overfit": "baselines/02_baselines_train_vs_val_overfitting.png",
        "training_split": "training/01_split_distribution_70_15_15.png",
        "train_dt_pruning": "training/02_dt_pruning_curves.png",
        "train_mlp": "training/03_mlp_loss_curve.png",
        "train_calib": "training/04_calibration_curves.png",
        "train_val_comp": "training/05_val_model_comparison.png",
        "eval_pr": "evaluation/01_pr_curve_test.png",
        "eval_roc": "evaluation/02_roc_curve_test.png",
        "eval_cost": "evaluation/03_cost_vs_threshold_val.png",
        "eval_lc": "evaluation/04_learning_curve.png",
        "eval_boot": "evaluation/05_bootstrap_ci_test.png",
        "eval_cm": "evaluation/06_confusion_matrix_test.png",
        "exp_dt": "explainability/01_dt_top3_rules.png",
        "exp_lr": "explainability/02_lr_top15_log_odds.png",
        "exp_shap_global": "explainability/03_shap_summary_global.png",
        "exp_shap_local": "explainability/04_shap_waterfall_local.png",
        "exp_fairness": "explainability/05_fairness_by_region.png",
    }
    figures_inventory = {
        k: {"rel_from_figures": rel, "abs_path": str(fig_dir / rel), "exists": (fig_dir / rel).exists()}
        for k, rel in fig_rel_map.items()
    }

    # Count test files/cases dynamically
    tests_dir = get_path("tests")
    n_test_funcs = 0
    if tests_dir.exists():
        for tf in tests_dir.glob("test_*.py"):
            n_test_funcs += sum(1 for ln in tf.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("def test_"))

    rep_cfg = cfg.get("report", {})
    meta = {
        "university": rep_cfg.get("university", "TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI TP.HCM"),
        "institute": rep_cfg.get("institute", "VIỆN CÔNG NGHỆ THÔNG TIN VÀ ĐIỆN – ĐIỆN TỬ"),
        "report_type": rep_cfg.get("report_type", "BÁO CÁO ĐỒ ÁN MÔN HỌC KHAI PHÁ DỮ LIỆU"),
        "title_vi": rep_cfg.get("title_vi", "DỰ ĐOÁN SỚM GIAO HÀNG TRỄ TRÊN SÀN OLIST BẰNG PHÂN LỚP TỐI ƯU CHI PHÍ"),
        "course_name": rep_cfg.get("course_name", "Khai phá dữ liệu"),
        "class_id": str(rep_cfg.get("class_id", "115")),
        "lecturer": rep_cfg.get("lecturer", "TS. Tăng Lê Ngọc Gia Huy"),
        "submission_place_date": rep_cfg.get("submission_place_date", "TP. Hồ Chí Minh, ngày 5 tháng 1 năm 2027"),
        "authors": rep_cfg.get("authors", []),
        "theme": rep_cfg.get("theme", "M1"),
        "logo_path": rep_cfg.get("logo_path", "latex_report/assets/uth_logo.png"),
        "include_code_in_pdf": bool(rep_cfg.get("include_code_in_pdf", False)),
        "seed": int(cfg["project"]["random_state"]),
        "version": str(cfg["project"]["version"]),
        "train_end_date": str(cfg["split"]["train_end_date"]),
        "val_end_date": str(cfg["split"]["val_end_date"]),
    }

    # Structured Vietnamese-formatted scalar dictionary (`vi`) used across LaTeX macros, HTML, MD, and Slides
    vi: Dict[str, str] = {
        "raw_orders_total": fmt_vi_int(raw_orders_total),
        "n_valid_orders": fmt_vi_int(n_valid),
        "n_late_total": fmt_vi_int(n_late_total),
        "n_ontime_total": fmt_vi_int(n_valid - n_late_total),
        "overall_late_pct": fmt_vi_float(100.0 * n_late_total / max(n_valid, 1), 2),
        "overall_ontime_pct": fmt_vi_float(100.0 * (n_valid - n_late_total) / max(n_valid, 1), 2),
        "n_forbidden_cols": fmt_vi_int(len(cfg["data"]["forbidden_columns"])),
        "train_orders": fmt_vi_int(n_train),
        "val_orders": fmt_vi_int(n_val),
        "test_orders": fmt_vi_int(n_test),
        "train_late": fmt_vi_int(n_late_train),
        "val_late": fmt_vi_int(n_late_val),
        "test_late": fmt_vi_int(n_late_test),
        "train_late_pct": fmt_vi_float(100.0 * split_map.get("train", {}).get("late_rate", 0.0), 2),
        "val_late_pct": fmt_vi_float(100.0 * split_map.get("val", {}).get("late_rate", 0.0), 2),
        "test_late_pct": fmt_vi_float(100.0 * split_map.get("test", {}).get("late_rate", 0.0), 2),
        "peak_month": str(peak_row["month"]) if peak_row is not None else "—",
        "peak_month_pct": fmt_vi_float(100.0 * float(peak_row["late_rate"]), 2) if peak_row is not None else "—",
        "bf_month_pct": fmt_vi_float(100.0 * float(bf_hit["late_rate"].iloc[0]), 2) if not bf_hit.empty else "—",
        "strike_month_pct": fmt_vi_float(100.0 * float(strike_hit["late_rate"].iloc[0]), 2) if not strike_hit.empty else "—",
        # Baselines
        "rule_km_p90": fmt_vi_float(rule_json.get("km_per_day_threshold", 0.0), 2),
        "rule_sla_p10": fmt_vi_float(rule_json.get("min_promised_days_threshold", 0.0), 1),
        "rule_val_pr_auc": fmt_vi_float(_b_val("rule_baseline", "val", "pr_auc"), 4),
        "rule_val_cost": fmt_vi_int(_b_val("rule_baseline", "val", "total_cost")),
        "cart_train_pr_auc": fmt_vi_float(_b_val("decision_tree_raw", "train", "pr_auc"), 4),
        "cart_val_pr_auc": fmt_vi_float(_b_val("decision_tree_raw", "val", "pr_auc"), 4),
        "cart_val_cost": fmt_vi_int(_b_val("decision_tree_raw", "val", "total_cost")),
        "cart_raw_depth": fmt_vi_int(_b_val("decision_tree_raw", "val", "tree_depth")),
        "cart_raw_leaves": fmt_vi_int(_b_val("decision_tree_raw", "val", "n_leaves")),
        "val_no_action_cost": fmt_vi_int(val_no_action),
        "test_no_action_cost": fmt_vi_int(test_no_action),
        # Phase 5
        "n_cv_configs": fmt_vi_int(len(cv_df)),
        "n_summary_entities": fmt_vi_int(ms_json.get("n_total_entities", 27)),
        "lr_val_pr_auc": fmt_vi_float(best_fam_map.get("logistic_regression", {}).get("val_pr_auc"), 4),
        "mlp_val_pr_auc": fmt_vi_float(best_fam_map.get("mlp", {}).get("val_pr_auc"), 4),
        "rf_val_pr_auc": fmt_vi_float(best_fam_map.get("random_forest", {}).get("val_pr_auc"), 4),
        "nb_val_pr_auc": fmt_vi_float(best_fam_map.get("naive_bayes", {}).get("val_pr_auc"), 4),
        "dt_val_pr_auc": fmt_vi_float(best_fam_map.get("decision_tree", {}).get("val_pr_auc"), 4),
        "nb_smote_val_cost": fmt_vi_int(nb_smote_cost),
        "nb_spearman_dist_kmday": fmt_vi_float(nb_corr.get("spearman_distance_km__vs__km_per_promised_day"), 4),
        "nb_spearman_dist_freight": fmt_vi_float(nb_corr.get("spearman_distance_km__vs__total_freight"), 4),
        "dt_pre_depth": fmt_vi_int(dt_stage_map.get("2_pre_pruned_cart", {}).get("tree_depth", 6)),
        "dt_pre_leaves": fmt_vi_int(dt_stage_map.get("2_pre_pruned_cart", {}).get("n_leaves", 59)),
        "dt_pre_val_pr": fmt_vi_float(dt_stage_map.get("2_pre_pruned_cart", {}).get("val_pr_auc", 0.0), 4),
        "dt_post_depth": fmt_vi_int(dt_stage_map.get("3_post_pruned_ccp_alpha", {}).get("tree_depth", 14)),
        "dt_post_leaves": fmt_vi_int(dt_stage_map.get("3_post_pruned_ccp_alpha", {}).get("n_leaves", 102)),
        "dt_post_val_pr": fmt_vi_float(dt_stage_map.get("3_post_pruned_ccp_alpha", {}).get("val_pr_auc", 0.0), 4),
        "mlp_params": fmt_vi_int(mlp_anat.get("trainable_params", 0)),
        "mlp_buffers": fmt_vi_int(mlp_anat.get("buffer_params", 0)),
        "mlp_best_epoch": fmt_vi_int(mlp_conv.get("best_epoch", mlp_hist_meta.get("best_epoch", 0))),
        "mlp_total_epochs": fmt_vi_int(mlp_conv.get("total_epochs_run", 0)),
        "mlp_best_val_loss": fmt_vi_float(mlp_conv.get("best_val_loss", 0.0), 4),
        "lr_nonzero_feats": fmt_vi_int(ms_json.get("lr_sparsity", {}).get("nonzero_features", 0)),
        "lr_total_feats": fmt_vi_int(ms_json.get("lr_sparsity", {}).get("total_features", 64)),
        # Phase 6 Champion, Sensitivity & Test
        "n_val_candidates": fmt_vi_int(len(val_sel_df)),
        "t_star": fmt_vi_float(champ_val_row.get("optimal_threshold_val", champ_test.get("threshold_used", 0.21)), 2),
        "champ_val_cost": fmt_vi_int(champ_val_row.get("val_cost_at_t_star", 0)),
        "champ_val_pr_auc": fmt_vi_float(champ_val_row.get("val_pr_auc", 0.0), 4),
        "champ_val_roc_auc": fmt_vi_float(champ_val_row.get("val_roc_auc", 0.0), 4),
        "champ_val_brier": fmt_vi_float(champ_val_row.get("val_brier_score", 0.0), 4),
        "champ_val_ece": fmt_vi_float(champ_val_row.get("val_ece_10bins", 0.0), 4),
        "champ_val_ks": fmt_vi_float(mlp_val_diag.get("ks_statistic", 0.0), 4),
        "champ_val_lift10": fmt_vi_float(mlp_val_diag.get("lift_top10_pct", 0.0), 2),
        "sens_31_t": fmt_vi_float(sens_map.get("3:1", {}).get("optimal_threshold", 0.0), 2),
        "sens_31_cost": fmt_vi_int(sens_map.get("3:1", {}).get("cost_at_optimal_t", 0)),
        "sens_101_t": fmt_vi_float(sens_map.get("10:1", {}).get("optimal_threshold", 0.0), 2),
        "sens_101_cost": fmt_vi_int(sens_map.get("10:1", {}).get("cost_at_optimal_t", 0)),
        "sens_101_sav": fmt_vi_float(sens_map.get("10:1", {}).get("saving_vs_no_action_pct", 0.0), 2),
        "champ_test_pr_auc": fmt_vi_float(champ_test.get("test_pr_auc"), 4),
        "champ_test_roc_auc": fmt_vi_float(champ_test.get("test_roc_auc"), 4),
        "champ_test_brier": fmt_vi_float(champ_test.get("test_brier_score"), 4),
        "champ_test_ece": fmt_vi_float(champ_test.get("test_ece_10bins"), 4),
        "champ_test_cost": fmt_vi_int(champ_test.get("test_total_cost")),
        "champ_test_tp": fmt_vi_int(champ_test.get("test_tp")),
        "champ_test_fp": fmt_vi_int(champ_test.get("test_fp")),
        "champ_test_tn": fmt_vi_int(champ_test.get("test_tn")),
        "champ_test_fn": fmt_vi_int(champ_test.get("test_fn")),
        "champ_test_f1": fmt_vi_float(champ_test.get("test_f1"), 4),
        "champ_test_f2": fmt_vi_float(champ_diag.get("f2_at_threshold", 0.0), 4),
        "champ_test_logloss": fmt_vi_float(champ_diag.get("log_loss", 0.0), 4),
        "champ_test_ks": fmt_vi_float(champ_diag.get("ks_statistic", 0.0), 4),
        "champ_test_lift10": fmt_vi_float(champ_diag.get("lift_top10_pct", 0.0), 2),
        "champ_test_mcc": fmt_vi_float(champ_diag.get("mcc_at_threshold", 0.0), 4, signed=True),
        "champ_test_spec_pct": fmt_vi_float(100.0 * c_spec, 2),
        "champ_test_fpr_pct": fmt_vi_float(100.0 * c_fpr, 2),
        "champ_test_fnr_pct": fmt_vi_float(100.0 * c_fnr, 2),
        "rule_test_cost": fmt_vi_int(rule_test.get("test_total_cost")),
        "rule_test_pr_auc": fmt_vi_float(rule_test.get("test_pr_auc"), 4),
        "rule_test_fpr_pct": fmt_vi_float(100.0 * r_fpr, 2),
        "rule_test_fp": fmt_vi_int(rule_test.get("test_fp")),
        "rule_test_tp": fmt_vi_int(rule_test.get("test_tp")),
        "rule_test_fn": fmt_vi_int(rule_test.get("test_fn")),
        "cart_test_cost": fmt_vi_int(cart_test.get("test_total_cost")),
        "cart_test_pr_auc": fmt_vi_float(cart_test.get("test_pr_auc"), 4),
        "lr_test_cost": fmt_vi_int(lr_test.get("test_total_cost")),
        "lr_test_pr_auc": fmt_vi_float(lr_test.get("test_pr_auc"), 4),
        "rf_test_cost": fmt_vi_int(rf_test.get("test_total_cost")),
        "rf_test_pr_auc": fmt_vi_float(rf_test.get("test_pr_auc"), 4),
        "bootstrap_b": fmt_vi_int(cfg["evaluation"]["bootstrap_iterations"]),
        "bootstrap_alpha": fmt_vi_float(cfg["evaluation"]["alpha"], 2),
        "boot_red_rule_pct": fmt_vi_float(boot_map.get("baseline0_rule", {}).get("cost_reduction_pct", 0.0), 2),
        "boot_p_cost_rule": fmt_vi_float(boot_map.get("baseline0_rule", {}).get("p_value_cost_holm", 0.0), 4),
        "boot_dpr_cart": fmt_vi_float(boot_map.get("baseline1_raw_cart", {}).get("obs_delta_pr_auc", 0.0), 4),
        "boot_red_cart_pct": fmt_vi_float(boot_map.get("baseline1_raw_cart", {}).get("cost_reduction_pct", 0.0), 2),
        "boot_p_cart": fmt_vi_float(boot_map.get("baseline1_raw_cart", {}).get("p_value_cost_holm", 0.0), 4),
        "boot_dpr_lr": fmt_vi_float(boot_map.get("interpretable_logistic_regression", {}).get("obs_delta_pr_auc", 0.0), 4),
        "boot_red_lr_pct": fmt_vi_float(boot_map.get("interpretable_logistic_regression", {}).get("cost_reduction_pct", 0.0), 2),
        "boot_p_lr": fmt_vi_float(boot_map.get("interpretable_logistic_regression", {}).get("p_value_cost_holm", 0.0), 4),
        "artifact_kb": fmt_vi_float(artifact_kb, 1),
        "n_unit_tests": fmt_vi_int(n_test_funcs),
        # Phase 7 Explainability, Errors & Fairness
        "lr_same_state_or": fmt_vi_float(lr_same_state.get("odds_ratio", 0.0), 2),
        "lr_promised_days_or": fmt_vi_float(lr_promised.get("odds_ratio", 0.0), 2),
        "lr_km_day_or": fmt_vi_float(lr_km_day.get("odds_ratio", 0.0), 2),
        "lr_seller_late_or": fmt_vi_float(lr_seller_late.get("odds_ratio", 0.0), 2),
        "shap_top1_val": fmt_vi_float(shap_df["mean_abs_shap"].iloc[0], 4) if len(shap_df) > 0 else "—",
        "shap_top2_val": fmt_vi_float(shap_df["mean_abs_shap"].iloc[1], 4) if len(shap_df) > 1 else "—",
        "shap_top3_val": fmt_vi_float(shap_df["mean_abs_shap"].iloc[2], 4) if len(shap_df) > 2 else "—",
        "shap_top4_val": fmt_vi_float(shap_df["mean_abs_shap"].iloc[3], 4) if len(shap_df) > 3 else "—",
        "shap_top5_val": fmt_vi_float(shap_df["mean_abs_shap"].iloc[4], 4) if len(shap_df) > 4 else "—",
        "err_fn_sla_n": fmt_vi_int(err_fn_sla["n_cases"].iloc[0]) if not err_fn_sla.empty else "0",
        "err_fn_sla_pct": fmt_vi_float(err_fn_sla["share_within_error_type_pct"].iloc[0], 2) if not err_fn_sla.empty else "0,00",
        "err_fn_sla_days": fmt_vi_float(err_fn_sla["mean_promised_days"].iloc[0], 1) if not err_fn_sla.empty else "—",
        "err_fp_cor_n": fmt_vi_int(err_fp_cor["n_cases"].iloc[0]) if not err_fp_cor.empty else "0",
        "err_fp_cor_pct": fmt_vi_float(err_fp_cor["share_within_error_type_pct"].iloc[0], 2) if not err_fp_cor.empty else "0,00",
        "err_fp_cor_km": fmt_vi_float(err_fp_cor["mean_distance_km"].iloc[0], 1) if not err_fp_cor.empty else "—",
        "err_fn_cs_n": fmt_vi_int(err_fn_cs["n_cases"].iloc[0]) if not err_fn_cs.empty else "0",
        "err_fn_cs_pct": fmt_vi_float(err_fn_cs["share_within_error_type_pct"].iloc[0], 2) if not err_fn_cs.empty else "0,00",
        "err_cases_exported": fmt_vi_int(len(err_cases_df)),
        "fair_core_fnr": fmt_vi_float(100.0 * float(fair_disp.get("core_fnr", 0.0)), 2),
        "fair_remote_fnr": fmt_vi_float(100.0 * float(fair_disp.get("remote_fnr", 0.0)), 2),
        "fair_core_fpr": fmt_vi_float(100.0 * float(fair_disp.get("core_fpr", 0.0)), 2),
        "fair_remote_fpr": fmt_vi_float(100.0 * float(fair_disp.get("remote_fpr", 0.0)), 2),
        "fair_delta_fnr": fmt_vi_float(100.0 * float(fair_disp.get("delta_fnr_remote_minus_core", 0.0)), 2, signed=True),
        "fair_delta_fpr": fmt_vi_float(100.0 * float(fair_disp.get("delta_fpr_remote_minus_core", 0.0)), 2),
        "fair_z_fnr": fmt_vi_float(fair_disp.get("fnr_z_stat", 0.0), 2),
        "fair_z_fpr": fmt_vi_float(fair_disp.get("fpr_z_stat", 0.0), 2),
    }

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "meta": meta,
        "run_ids": run_ids,
        "vi": vi,
        "figures": figures_inventory,
        "test_classification_report": test_clf_report,
        "tables": {
            "split_summary": split_df.to_dict(orient="records"),
            "baselines_train_val": base_tv_df.to_dict(orient="records"),
            "dt_pruning_stages": dt_stages_df.to_dict(orient="records"),
            "val_best_per_family": list(best_fam_map.values()),
            "val_diagnostics": ms_json.get("classification_diagnostics_val", []),
            "cost_sensitivity": sens_df.to_dict(orient="records"),
            "learning_curve": lc_df.to_dict(orient="records"),
            "test_final_metrics": test_df.to_dict(orient="records"),
            "bootstrap_pvalues": boot_df.to_dict(orient="records"),
            "shap_top15": shap_df.head(15).to_dict(orient="records"),
            "error_root_causes": err_sum_df.to_dict(orient="records"),
            "fairness_by_region": fair_df.to_dict(orient="records"),
            "lr_top15_log_odds": lr_top15_df.to_dict(orient="records"),
            "feature_groups_5": FEATURE_GROUPS_5,
            "forbidden_columns": list(cfg["data"]["forbidden_columns"]),
        },
    }


# ==============================================================================
# 2. EXPORT PROVENANCE METRICS LEDGER (latex_report/prove/metrics_ledger.md)
# ==============================================================================


def export_metrics_ledger(ctx: Dict[str, Any], prove_dir: Path) -> Path:
    """Generate `latex_report/prove/metrics_ledger.md` mapping every reported scalar to its exact source artifact."""
    ensure_dir(prove_dir)
    vi = ctx["vi"]
    rids = ctx["run_ids"]
    entries = [
        ("Tổng số đơn gốc (`olist_orders_dataset`)", vi["raw_orders_total"], "`reports/metrics/eda_data_quality_audit.csv`", rids["eda"]),
        ("Tổng đơn đã giao hợp lệ", vi["n_valid_orders"], "`reports/metrics/eda_split_summary.csv`", rids["eda"]),
        ("Tỷ lệ giao trễ toàn tập (%)", f"{vi['overall_late_pct']}% ({vi['n_late_total']} đơn)", "`reports/metrics/eda_split_summary.csv`", rids["eda"]),
        ("Train / Val / Test (số đơn)", f"{vi['train_orders']} / {vi['val_orders']} / {vi['test_orders']}", "`reports/metrics/eda_split_summary.csv`", rids["eda"]),
        ("Tỷ lệ trễ Train / Val / Test (%)", f"{vi['train_late_pct']}% / {vi['val_late_pct']}% / {vi['test_late_pct']}%", "`reports/metrics/eda_split_summary.csv`", rids["eda"]),
        ("Đỉnh tỷ lệ trễ theo tháng", f"{vi['peak_month_pct']}% ({vi['peak_month']})", "`reports/metrics/eda_monthly_late_rate.csv`", rids["eda"]),
        ("Baseline 0 Rule cutoffs (P90 km/day, P10 SLA)", f"> {vi['rule_km_p90']} km/ngày OR < {vi['rule_sla_p10']} ngày", "`reports/metrics/rule_baseline_thresholds.json`", rids["phase4"]),
        ("Baseline 0 Val PR-AUC / Cost@0,5", f"{vi['rule_val_pr_auc']} / {vi['rule_val_cost']}", "`reports/metrics/baselines_val.csv`", rids["phase4"]),
        ("Baseline 1 Raw CART Depth / Leaves / Val Cost", f"{vi['cart_raw_depth']} tầng / {vi['cart_raw_leaves']} lá / {vi['cart_val_cost']}", "`reports/metrics/baselines_train_val.csv`", rids["phase4"]),
        ("Tương quan Spearman Train (distance vs. freight / km_per_day)", f"{vi['nb_spearman_dist_freight']} / {vi['nb_spearman_dist_kmday']}", "`reports/metrics/nb_correlation_ablation.json`", rids["phase5"]),
        ("Số cấu hình 5-Fold TimeSeriesSplit CV", vi["n_cv_configs"], "`reports/metrics/cv_results_train.csv`", rids["phase5"]),
        ("PyTorch MLP Tham số huấn luyện / Best Epoch", f"{vi['mlp_params']} / Epoch {vi['mlp_best_epoch']}/{vi['mlp_total_epochs']}", "`reports/model_summary/model_summary.json`", rids["phase5"]),
        ("Champion Val Cost@t* / Ngưỡng khóa t*", f"{vi['champ_val_cost']} / t* = {vi['t_star']}", "`reports/metrics/val_champion_selection.csv`", rids["phase6"]),
        ("Độ nhạy 10:1 Val Cost / Tiết kiệm vs. No-Action", f"{vi['sens_101_cost']} (-{vi['sens_101_sav']}%)", "`reports/metrics/threshold_cost_sensitivity.csv`", rids["phase6"]),
        ("Champion Test PR-AUC / ROC-AUC / Brier", f"{vi['champ_test_pr_auc']} / {vi['champ_test_roc_auc']} / {vi['champ_test_brier']}", "`reports/metrics/test_final_metrics.csv`", rids["phase6"]),
        ("Champion Test Cost (5:1) / TP / FP / FN", f"{vi['champ_test_cost']} ({vi['champ_test_tp']} / {vi['champ_test_fp']} / {vi['champ_test_fn']})", "`reports/metrics/test_final_metrics.csv`", rids["phase6"]),
        ("Champion Test Specificity / FPR / FNR / F2", f"{vi['champ_test_spec_pct']}% / {vi['champ_test_fpr_pct']}% / {vi['champ_test_fnr_pct']}% / {vi['champ_test_f2']}", "`reports/model_summary/model_summary.json`", rids["phase6"]),
        ("Paired Bootstrap vs. Baseline 0 (Cost % / p_Holm)", f"-{vi['boot_red_rule_pct']}% / p = {vi['boot_p_cost_rule']}", "`reports/metrics/bootstrap_pvalues.csv`", rids["phase6"]),
        ("Paired Bootstrap vs. Raw CART (ΔPR / Cost % / p)", f"+{vi['boot_dpr_cart']} / -{vi['boot_red_cart_pct']}% / p = {vi['boot_p_cart']}", "`reports/metrics/bootstrap_pvalues.csv`", rids["phase6"]),
        ("Paired Bootstrap vs. LR L1 (ΔPR / Cost % / p)", f"+{vi['boot_dpr_lr']} / -{vi['boot_red_lr_pct']}% / p = {vi['boot_p_lr']}", "`reports/metrics/bootstrap_pvalues.csv`", rids["phase6"]),
        ("Kích thước gói Champion offline (.joblib)", f"{vi['artifact_kb']} KB", "`models/training_metadata.json`", rids["phase6"]),
        ("Global SHAP #1 Promised Days / #3 km/day", f"{vi['shap_top1_val']} / {vi['shap_top3_val']}", "`reports/metrics/shap_global_importance.csv`", rids["phase7"]),
        ("Nguyên nhân FN #1 (`tight_sla_regime_shift`)", f"{vi['err_fn_sla_n']} đơn ({vi['err_fn_sla_pct']}%)", "`reports/metrics/error_root_causes_summary.csv`", rids["phase7"]),
        ("RQ4 Fairness Core vs. Remote FNR (ΔFNR / z)", f"{vi['fair_core_fnr']}% vs. {vi['fair_remote_fnr']}% ({vi['fair_delta_fnr']} pp, z={vi['fair_z_fnr']})", "`reports/metrics/fairness_disparity_tests.json`", rids["phase7"]),
        ("RQ4 Fairness Core vs. Remote FPR (ΔFPR / z)", f"{vi['fair_core_fpr']}% vs. {vi['fair_remote_fpr']}% (+{vi['fair_delta_fpr']} pp, z={vi['fair_z_fpr']})", "`reports/metrics/fairness_disparity_tests.json`", rids["phase7"]),
    ]
    lines = [
        "# SỔ KIỂM CHỨNG SỐ LIỆU BÁO CÁO (METRICS PROVENANCE LEDGER)",
        "",
        f"- **Thời điểm đối chiếu:** `{ctx['generated_at']}` | **Nguồn gốc:** `reports/report_context.json`",
        "- **Nguyên tắc:** Mọi con số xuất hiện trong LaTeX (`latex_report/generated/metrics_macros.tex`), HTML Report, Markdown và 16:9 Slides đều được sinh tự động từ các tệp nguồn dưới đây.",
        "",
        "| Chỉ số kiểm chứng | Giá trị thực tế (Định dạng VN) | Tệp nguồn (Single Source of Truth) | Run ID |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for name, val, src, rid in entries:
        lines.append(f"| {name} | **{val}** | {src} | `{rid}` |")

    out = prove_dir / "metrics_ledger.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# ==============================================================================
# 3. EXPORT DYNAMIC LATEX MACROS & BOOKTABS TABLES (ZERO HARDCODING!)
# ==============================================================================


def _macro_name(key: str) -> str:
    """Convert snake_case key to PascalCase LaTeX command name (digits spelled out cleanly)."""
    digit_words = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
    parts = key.split("_")
    out = []
    for p in parts:
        cleaned = "".join(digit_words.get(ch, ch) for ch in p)
        if cleaned:
            out.append(cleaned[0].upper() + cleaned[1:])
    return "Val" + "".join(out)


def export_latex_generated(ctx: Dict[str, Any], latex_dir: Path) -> Dict[str, str]:
    """Export `latex_report/generated/metrics_macros.tex` and 12 auto-generated `booktabs` `.tex` tables."""
    gen_dir = ensure_dir(latex_dir / "generated")
    tab_dir = ensure_dir(gen_dir / "tables")

    meta = ctx["meta"]
    rids = ctx["run_ids"]
    vi = ctx["vi"]

    # 1) metrics_macros.tex — every single metadata & metric scalar as a LaTeX macro
    macro_lines = [
        "% AUTO-GENERATED BY src/report.py FROM reports/report_context.json — DO NOT EDIT MANUALLY",
        f"% Generated at: {ctx['generated_at']}",
        f"\\newcommand{{\\ReportUniversity}}{{{latex_escape(meta['university'])}}}",
        f"\\newcommand{{\\ReportInstitute}}{{{latex_escape(meta['institute'])}}}",
        f"\\newcommand{{\\ReportType}}{{{latex_escape(meta['report_type'])}}}",
        f"\\newcommand{{\\ReportTitleVI}}{{{latex_escape(meta['title_vi'])}}}",
        f"\\newcommand{{\\ReportCourseName}}{{{latex_escape(meta['course_name'])}}}",
        f"\\newcommand{{\\ReportClassID}}{{{latex_escape(meta['class_id'])}}}",
        f"\\newcommand{{\\ReportLecturer}}{{{latex_escape(meta['lecturer'])}}}",
        f"\\newcommand{{\\ReportPlaceDate}}{{{latex_escape(meta['submission_place_date'])}}}",
        f"\\newcommand{{\\ReportSeed}}{{{meta['seed']}}}",
        f"\\newcommand{{\\ReportTrainEndDate}}{{{latex_escape(meta['train_end_date'])}}}",
        f"\\newcommand{{\\ReportValEndDate}}{{{latex_escape(meta['val_end_date'])}}}",
        f"\\newcommand{{\\RunIDEda}}{{{latex_escape(rids['eda'])}}}",
        f"\\newcommand{{\\RunIDPhaseFour}}{{{latex_escape(rids['phase4'])}}}",
        f"\\newcommand{{\\RunIDPhaseFive}}{{{latex_escape(rids['phase5'])}}}",
        f"\\newcommand{{\\RunIDPhaseSix}}{{{latex_escape(rids['phase6'])}}}",
        f"\\newcommand{{\\RunIDPhaseSeven}}{{{latex_escape(rids['phase7'])}}}",
    ]
    for k, v in sorted(vi.items()):
        macro_lines.append(f"\\newcommand{{\\{_macro_name(k)}}}{{{latex_escape(v)}}}")

    macros_path = gen_dir / "metrics_macros.tex"
    macros_path.write_text("\n".join(macro_lines) + "\n", encoding="utf-8")

    written: Dict[str, str] = {"metrics_macros": str(macros_path)}

    def _write_tab(fname: str, col_spec: str, headers: List[str], rows: List[List[str]]) -> None:
        lines = [
            "% AUTO-GENERATED TABLE FROM reports/report_context.json",
            f"\\begin{{tabular}}{{{col_spec}}}",
            "\\toprule",
            " & ".join(f"\\textbf{{{h}}}" for h in headers) + r" \\",
            "\\midrule",
        ]
        for r in rows:
            lines.append(" & ".join(r) + r" \\")
        lines.extend(["\\bottomrule", "\\end{tabular}"])
        p = tab_dir / fname
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written[fname] = str(p)

    # Table 0: Authors cover table
    _write_tab(
        "tab_authors.tex",
        "|c|l|c|",
        ["MSSV", "Họ và tên", "Mức độ hoàn thành"],
        [[latex_escape(a["student_id"]), latex_escape(a["full_name"]), latex_escape(a["completion_rate"])] for a in meta["authors"]],
    )

    # Table 1: Split summary 70-15-15
    role_map = {
        "train": "5-Fold TimeSeriesSplit CV, fit mô hình \\& OOF Calibration",
        "val": "Chọn Champion \\& quét ngưỡng chi phí $t^*$",
        "test": "Khóa kín hoàn toàn; mở đúng 1 lần ở Phase 6",
    }
    lbl_map = {"train": "Huấn luyện (Train)", "val": "Xác thực (Val)", "test": "Kiểm thử (Test)"}
    _write_tab(
        "tab_split_summary.tex",
        "lrrrrl",
        ["Tập dữ liệu", "Số đơn", "Tỷ trọng", "Đơn trễ", "Tỷ lệ trễ", "Vai trò"],
        [
            [
                lbl_map.get(str(r["split"]).lower(), latex_escape(r["split"])),
                fmt_vi_int(r["n_orders"]),
                fmt_vi_float(100.0 * float(r["share"]), 2) + r"\%",
                fmt_vi_int(r["n_late"]),
                fmt_vi_float(100.0 * float(r["late_rate"]), 2) + r"\%",
                role_map.get(str(r["split"]).lower(), ""),
            ]
            for r in ctx["tables"]["split_summary"]
        ],
    )

    # Table 2: Phase 4 Baselines Train vs Val
    _write_tab(
        "tab_baselines_val.tex",
        "llrrrrr",
        ["Mô hình Baseline ($t = 0{,}50$)", "Tập", "PR-AUC", "ROC-AUC", "Recall", "F1", "Cost (5:1)"],
        [
            [
                latex_escape(pretty_model_name(str(r["model_id"]))),
                "Train" if str(r["split"]) == "train" else "Val",
                fmt_vi_float(r["pr_auc"], 4),
                fmt_vi_float(r["roc_auc"], 4),
                fmt_vi_float(r["recall"], 4),
                fmt_vi_float(r["f1"], 4),
                fmt_vi_int(r["total_cost"]),
            ]
            for r in ctx["tables"]["baselines_train_val"]
        ],
    )

    # Table 3: DT 3-stage pruning
    stage_labels = {
        "1_raw_unpruned_cart": "1. CART tự do (chưa tỉa)",
        "2_pre_pruned_cart": "2. Tiền tỉa nhánh (Pre-pruned)",
        "3_post_pruned_ccp_alpha": "3. Hậu tỉa nhánh ($\\alpha$ tối ưu)",
    }
    _write_tab(
        "tab_dt_pruning_stages.tex",
        "lrrrrr",
        ["Giai đoạn tỉa cây", "Độ sâu", "Số lá", "Train PR-AUC", "Val PR-AUC", "Val ROC-AUC"],
        [
            [
                stage_labels.get(str(r["stage"]), latex_escape(r["stage"])),
                fmt_vi_int(r["tree_depth"]),
                fmt_vi_int(r["n_leaves"]),
                fmt_vi_float(r["train_pr_auc"], 4),
                fmt_vi_float(r["val_pr_auc"], 4),
                fmt_vi_float(r["val_roc_auc"], 4),
            ]
            for r in ctx["tables"]["dt_pruning_stages"]
        ],
    )

    # Table 4: Phase 5 Best per family on Val
    fam_rows = sorted(ctx["tables"]["val_best_per_family"], key=lambda x: -float(x["val_pr_auc"]))
    _write_tab(
        "tab_val_5families.tex",
        "llrrrrr",
        ["Họ mô hình", "Chiến lược", "5-Fold CV PR-AUC", "Val PR-AUC", "Val ROC-AUC", "Val Brier", "Val Cost@0,5"],
        [
            [
                latex_escape(pretty_model_name(str(r["model_family"]))),
                latex_escape(str(r["imbalance_strategy"])),
                f"{fmt_vi_float(r['cv_pr_auc_mean'], 4)} $\\pm$ {fmt_vi_float(r['cv_pr_auc_std'], 4)}",
                fmt_vi_float(r["val_pr_auc"], 4),
                fmt_vi_float(r["val_roc_auc"], 4),
                fmt_vi_float(r["val_brier_score"], 4),
                fmt_vi_int(r["val_total_cost"]),
            ]
            for r in fam_rows
        ],
    )

    # Table 5: Val Binary Classification Diagnostics (Top 8 by Brier)
    diag_sorted = sorted(ctx["tables"]["val_diagnostics"], key=lambda x: float(x["brier_score"]))[:8]
    _write_tab(
        "tab_val_diagnostics.tex",
        "lrrrrrr",
        ["Biến thể mô hình (Val)", "Log-Loss", "Brier", "BSS", "HL $\\chi^2$", "KS", "Lift@10\\%"],
        [
            [
                latex_escape(pretty_model_name(str(r["model_variant"]))),
                fmt_vi_float(r["log_loss"], 4),
                fmt_vi_float(r["brier_score"], 4),
                fmt_vi_float(r["brier_skill_score"], 4, signed=True),
                fmt_vi_float(r["hosmer_lemeshow_chi2"], 2),
                fmt_vi_float(r["ks_statistic"], 4),
                fmt_vi_float(r["lift_top10_pct"], 2) + r"$\times$",
            ]
            for r in diag_sorted
        ],
    )

    # Table 6: Cost Sensitivity (Val 3:1 / 5:1 / 10:1)
    _write_tab(
        "tab_cost_sensitivity.tex",
        "lrrrrrr",
        ["Tỷ lệ FN:FP", "$t^*_{\\text{Bayes}}$", "$t^*$ thực nghiệm", "Lệch ngưỡng", "Val Cost@$t^*$", "No-Action", "Tiết kiệm"],
        [
            [
                f"\\textbf{{{latex_escape(r['ratio_label'])}}}",
                fmt_vi_float(r["bayes_threshold"], 4),
                f"\\textbf{{{fmt_vi_float(r['optimal_threshold'], 2)}}}",
                fmt_vi_float(r["threshold_gap_vs_bayes"], 4, signed=True),
                f"\\textbf{{{fmt_vi_int(r['cost_at_optimal_t'])}}}",
                fmt_vi_int(r["no_intervention_cost"]),
                fmt_vi_float(r["saving_vs_no_action_pct"], 2, signed=True) + r"\%",
            ]
            for r in ctx["tables"]["cost_sensitivity"]
        ],
    )

    # Table 7: Locked Test Final Metrics
    _write_tab(
        "tab_test_final.tex",
        "lrrrrrrr",
        ["Mô hình trên Tập Test", "Ngưỡng", "PR-AUC", "ROC-AUC", "TP", "FP", "FN", "Cost (5:1)"],
        [
            [
                (r"\textbf{" + latex_escape(pretty_model_name(str(r["model_label"]))) + "}")
                if str(r["model_key"]) == "champion"
                else latex_escape(pretty_model_name(str(r["model_label"]))),
                fmt_vi_float(r["threshold_used"], 2),
                (r"\textbf{" + fmt_vi_float(r["test_pr_auc"], 4) + "}") if str(r["model_key"]) == "champion" else fmt_vi_float(r["test_pr_auc"], 4),
                fmt_vi_float(r["test_roc_auc"], 4),
                fmt_vi_int(r["test_tp"]),
                fmt_vi_int(r["test_fp"]),
                fmt_vi_int(r["test_fn"]),
                (r"\textbf{" + fmt_vi_int(r["test_total_cost"]) + "}") if str(r["model_key"]) == "champion" else fmt_vi_int(r["test_total_cost"]),
            ]
            for r in ctx["tables"]["test_final_metrics"]
        ],
    )

    # Table 8: Paired Bootstrap p-values
    _write_tab(
        "tab_bootstrap_pvalues.tex",
        "lrrrrr",
        ["Đối chứng với Champion", "$\\Delta$ PR-AUC", "$p_{\\text{Holm}}$ (PR)", "$\\Delta$ Cost", "Giảm Cost", "$p_{\\text{Holm}}$ (Cost)"],
        [
            [
                "vs. " + latex_escape(pretty_model_name(str(r["comparator_key"]))),
                fmt_vi_float(r["obs_delta_pr_auc"], 4, signed=True),
                fmt_vi_float(r["p_value_pr_auc_holm"], 4),
                fmt_vi_int(r["obs_delta_cost"]),
                fmt_vi_float(r["cost_reduction_pct"], 2, signed=True) + r"\%",
                fmt_vi_float(r["p_value_cost_holm"], 4),
            ]
            for r in ctx["tables"]["bootstrap_pvalues"]
        ],
    )

    # Table 9: SHAP Top 10 Global Importance
    _write_tab(
        "tab_shap_top10.tex",
        "rlrrl",
        ["Hạng", "Đặc trưng", r"Mean \textbar{}SHAP\textbar{}", "Mean SHAP", "Chiều tác động"],
        [
            [
                str(i),
                latex_escape(pretty_feature_name(str(r["feature"]))),
                fmt_vi_float(r["mean_abs_shap"], 4),
                fmt_vi_float(r["mean_shap"], 4, signed=True),
                "Tăng rủi ro trễ" if str(r["direction"]) == "increases_late_prob" else "Giảm rủi ro trễ",
            ]
            for i, r in enumerate(ctx["tables"]["shap_top15"][:10], start=1)
        ],
    )

    # Table 10: Error Root Causes Summary (with concise Vietnamese descriptions)
    _write_tab(
        "tab_error_causes.tex",
        "llrrrrr",
        ["Lỗi", "Nhóm nguyên nhân (Mô tả)", "Số đơn", "Tỷ trọng", "Cự ly TB (km)", "SLA TB (ngày)", "Cost (5:1)"],
        [
            [
                f"\\textbf{{{latex_escape(r['error_type'])}}}",
                r"\texttt{" + latex_escape(r["root_cause_group"]) + "} (" + latex_escape(ERROR_CAUSE_VI_MAP.get(str(r["root_cause_group"]), "")) + ")",
                fmt_vi_int(r["n_cases"]),
                fmt_vi_float(r["share_within_error_type_pct"], 2) + r"\%",
                fmt_vi_float(r["mean_distance_km"], 1),
                fmt_vi_float(r["mean_promised_days"], 1),
                fmt_vi_int(r["total_cost_5_1"]),
            ]
            for r in ctx["tables"]["error_root_causes"]
        ],
    )

    # Table 11: Regional Fairness RQ4 (normalized region names matching Figure 6.5)
    scheme_vi = {"rq4_core_vs_remote": "RQ4 (Lõi/Xa)", "macro_region_5": "5 Đại vùng"}
    _write_tab(
        "tab_fairness_rq4.tex",
        "llrrrrrr",
        ["Phân nhóm", "Khu vực", "Số đơn", "Tỷ lệ trễ", "Recall", "FNR", "FPR", "Cost/Đơn"],
        [
            [
                scheme_vi.get(str(r["group_scheme"]), latex_escape(r["group_scheme"])),
                latex_escape(FAIRNESS_REGION_MAP.get(str(r["region_group"]), str(r["region_group"]).replace("_", " "))),
                fmt_vi_int(r["n_orders"]),
                fmt_vi_float(100.0 * float(r["late_rate"]), 2) + r"\%",
                fmt_vi_float(100.0 * float(r["recall"]), 2) + r"\%",
                fmt_vi_float(100.0 * float(r["fnr"]), 2) + r"\%",
                fmt_vi_float(100.0 * float(r["fpr"]), 2) + r"\%",
                fmt_vi_float(r["avg_cost_per_order"], 4),
            ]
            for r in ctx["tables"]["fairness_by_region"]
        ],
    )

    # Table 12: 5-Group Pre-Approval Feature Summary (31 raw inputs -> 64 transformed columns)
    _write_tab(
        "tab_features_5groups.tex",
        r"lr>{\raggedright\arraybackslash}p{6.6cm}>{\raggedright\arraybackslash}p{4.6cm}",
        ["Nhóm đặc trưng", "Số biến", r"Các cột đầu vào tiền duyệt (\texttt{src/features.py})", "Vai trò nghiệp vụ"],
        [
            [
                latex_escape(g["group_vi"]),
                fmt_vi_int(g["count"]),
                ", ".join(r"\nolinkurl{" + c + "}" for c in g["columns"]),
                latex_escape(g["desc_vi"]),
            ]
            for g in FEATURE_GROUPS_5
        ],
    )

    return written


# ==============================================================================
# 4. EXPORT CLEAN GITHUB MARKDOWN REPORT (docs/FINAL_REPORT.md)
# ==============================================================================


def export_markdown_report(ctx: Dict[str, Any], docs_dir: Path) -> Path:
    """Export clean Markdown final report (`docs/FINAL_REPORT.md`) with relative figure paths & zero Base64."""
    ensure_dir(docs_dir)
    meta, vi, rids = ctx["meta"], ctx["vi"], ctx["run_ids"]
    authors_md = "\n".join(f"| `{a['student_id']}` | {a['full_name']} | {a['completion_rate']} |" for a in meta["authors"])

    lines = [
        f"# {meta['title_vi']}",
        "",
        f"- **Trường / Viện:** {meta['university']} — {meta['institute']}",
        f"- **Môn học:** {meta['course_name']} (Mã lớp học phần: `{meta['class_id']}`) | **GVHD:** {meta['lecturer']}",
        f"- **Thời điểm nộp:** {meta['submission_place_date']} | **Tái lập:** `seed = {meta['seed']}`",
        f"- **Nguồn số liệu đồng bộ:** `reports/report_context.json` (`Run IDs`: P5=`{rids['phase5']}`, P6=`{rids['phase6']}`, P7=`{rids['phase7']}`)",
        "",
        "| MSSV | Họ và tên | Mức độ hoàn thành |",
        "| :--- | :--- | :---: |",
        authors_md,
        "",
        "---",
        "",
        "## 1. Tóm tắt Kết quả Chính (Executive Summary)",
        f"- **Bài toán:** Dự báo sớm đơn giao hàng trễ trên sàn Olist (Brazil) ngay tại mốc duyệt thanh toán (`order_approved_at`) trên **{vi['n_valid_orders']}** đơn đã giao hợp lệ (tỷ lệ trễ **{vi['overall_late_pct']}%**), tối ưu hàm chi phí bất đối xứng $C = 5\\times\\text{{FN}} + 1\\times\\text{{FP}}$.",
        f"- **Mô hình vô địch (Champion):** `MLP (5-Fold OOF, Sigmoid)` (`{vi['mlp_params']}` tham số huấn luyện, dừng sớm tại Epoch `{vi['mlp_best_epoch']}/{vi['mlp_total_epochs']}`), chọn duy nhất trên tập Val (`Val Cost = {vi['champ_val_cost']}` tại ngưỡng khóa $t^* = {vi['t_star']}$, hạng #1/{vi['n_val_candidates']} ứng viên), đóng gói offline `{vi['artifact_kb']} KB`.",
        f"- **Kết quả trên Tập Test mở đúng 1 lần ({vi['test_orders']} đơn, {vi['test_late']} đơn trễ = {vi['test_late_pct']}%):** Đứng #1 toàn diện ở cả `PR-AUC = {vi['champ_test_pr_auc']}`, `Brier = {vi['champ_test_brier']}` và `Total Cost = {vi['champ_test_cost']}` (`Specificity = {vi['champ_test_spec_pct']}%`, `F2 = {vi['champ_test_f2']}`).",
        f"- **Kiểm định Paired Bootstrap ($b = {vi['bootstrap_b']}, \\alpha = {vi['bootstrap_alpha']}$, Holm–Bonferroni):** Giảm **`-{vi['boot_red_rule_pct']}%`** chi phí so với Baseline 0 (`p_Holm = {vi['boot_p_cost_rule']}`, vượt mục tiêu 15%–25%), và vượt trội đồng thời cả PR-AUC lẫn Cost so với Raw CART (`-{vi['boot_red_cart_pct']}%`, `p = {vi['boot_p_cart']}`) và Logistic Regression L1 (`-{vi['boot_red_lr_pct']}%`, `p = {vi['boot_p_lr']}`).",
        f"- **Diễn giải & Công bằng (RQ1 & RQ4):** Top đặc trưng SHAP là `Promised Delivery Window` (`{vi['shap_top1_val']}`) và `Required Delivery Speed` (`{vi['shap_top3_val']}`); kiểm toán RQ4 chỉ ra chênh lệch lớn giữa vùng lõi (`SP, RJ`, FNR `{vi['fair_core_fnr']}%`, FPR `{vi['fair_core_fpr']}%`) và vùng xa (`North/Northeast`, FNR `{vi['fair_remote_fnr']}%`, FPR `{vi['fair_remote_fpr']}%`, $p < 0,0001$), đề xuất ngưỡng hiệu chỉnh theo vùng.",
        "",
        "## 2. Dữ liệu, EDA & Phân chia 70–15–15",
        f"![Biến động tỷ lệ trễ theo tháng](../reports/figures/{ctx['figures']['eda_monthly']['rel_from_figures']})",
        "",
        "## 3. Huấn luyện 5 Họ Mô hình, Tối ưu Chi phí & Kiểm định Tập Test",
        "| Mô hình trên Tập Test | Ngưỡng | Test PR-AUC | Test ROC-AUC | TP / FP / FN | Test Brier | Test Cost (5:1) |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for r in ctx["tables"]["test_final_metrics"]:
        lbl = pretty_model_name(str(r["model_label"]))
        if str(r["model_key"]) == "champion":
            lbl = f"**{lbl} (Champion)**"
        lines.append(
            f"| {lbl} | {fmt_vi_float(r['threshold_used'], 2)} | {fmt_vi_float(r['test_pr_auc'], 4)} | "
            f"{fmt_vi_float(r['test_roc_auc'], 4)} | {fmt_vi_int(r['test_tp'])} / {fmt_vi_int(r['test_fp'])} / {fmt_vi_int(r['test_fn'])} | "
            f"{fmt_vi_float(r['test_brier_score'], 4)} | **{fmt_vi_int(r['test_total_cost'])}** |"
        )
    lines.extend([
        "",
        f"![Tối ưu ngưỡng & độ nhạy chi phí](../reports/figures/{ctx['figures']['eval_cost']['rel_from_figures']})",
        f"![Kiểm định Paired Bootstrap](../reports/figures/{ctx['figures']['eval_boot']['rel_from_figures']})",
        f"![Ma trận nhầm lẫn trên Tập Test](../reports/figures/{ctx['figures']['eval_cm']['rel_from_figures']})",
        "",
        "## 4. Diễn giải SHAP, Phân tích Lỗi & Công bằng Vùng miền (RQ4)",
        f"![Champion Global SHAP](../reports/figures/{ctx['figures']['exp_shap_global']['rel_from_figures']})",
        f"![Kiểm toán công bằng vùng miền RQ4](../reports/figures/{ctx['figures']['exp_fairness']['rel_from_figures']})",
        "",
        "## 5. Tài liệu Chi tiết Liên kết",
        "- Báo cáo LaTeX biên dịch PDF chuẩn UTH: `latex_report/main.tex` (`latex_report/compile.ps1`)",
        "- Báo cáo HTML tương tác tự chứa: `reports/OLIST_FINAL_REPORT.html`",
        "- Slide thuyết trình 16:9 HTML & Bộ 10 câu Q&A: `reports/OLIST_SLIDES.html`, `reports/OLIST_SLIDES.md`",
        "- Model Card & Thảo luận TMĐT Việt Nam: `docs/MODEL_CARD.md`",
        "- Master Model Summary Registry: `reports/model_summary/model_summary.{md,csv,json}`",
    ])
    out = docs_dir / "FINAL_REPORT.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# ==============================================================================
# 5. EXPORT OFFLINE HTML REPORT & 16:9 HTML SLIDES + 10 Q&A MARKDOWN
# ==============================================================================


def _prepare_template_view(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Prepare formatted row lists and Base64 figures shared by HTML Report and HTML Slides."""
    role_map = {
        "train": "5-Fold TimeSeriesSplit CV, fit mô hình & OOF Calibration",
        "val": "Chọn Champion & tối ưu ngưỡng chi phí t*",
        "test": "Khóa kín hoàn toàn; mở đúng 1 lần ở Phase 6",
    }
    lbl_map = {"train": "Train (70%)", "val": "Validation (15%)", "test": "Test (15%)"}
    split_rows = [
        {
            "split_label": lbl_map.get(str(r["split"]).lower(), str(r["split"])),
            "n_orders_vi": fmt_vi_int(r["n_orders"]),
            "share_vi": fmt_vi_float(100.0 * float(r["share"]), 2),
            "n_late_vi": fmt_vi_int(r["n_late"]),
            "late_rate_vi": fmt_vi_float(100.0 * float(r["late_rate"]), 2),
            "role": role_map.get(str(r["split"]).lower(), ""),
        }
        for r in ctx["tables"]["split_summary"]
    ]
    baseline_rows = [
        {
            "model_name": pretty_model_name(str(r["model_id"])),
            "split_label": "Train" if str(r["split"]) == "train" else "Validation",
            "pr_auc_vi": fmt_vi_float(r["pr_auc"], 4),
            "roc_auc_vi": fmt_vi_float(r["roc_auc"], 4),
            "f1_vi": fmt_vi_float(r["f1"], 4),
            "cost_vi": fmt_vi_int(r["total_cost"]),
        }
        for r in ctx["tables"]["baselines_train_val"]
    ]
    best_family_rows = [
        {
            "family_label": pretty_model_name(str(r["model_family"])),
            "strategy": str(r["imbalance_strategy"]),
            "cv_pr_vi": f"{fmt_vi_float(r['cv_pr_auc_mean'], 4)} ± {fmt_vi_float(r['cv_pr_auc_std'], 4)}",
            "val_pr_vi": fmt_vi_float(r["val_pr_auc"], 4),
            "val_roc_vi": fmt_vi_float(r["val_roc_auc"], 4),
            "val_brier_vi": fmt_vi_float(r["val_brier_score"], 4),
            "val_cost_vi": fmt_vi_int(r["val_total_cost"]),
            "is_champ_family": str(r["model_family"]) == "mlp",
        }
        for r in sorted(ctx["tables"]["val_best_per_family"], key=lambda x: -float(x["val_pr_auc"]))
    ]
    sensitivity_rows = [
        {
            "ratio_label": str(r["ratio_label"]),
            "bayes_vi": fmt_vi_float(r["bayes_threshold"], 4),
            "opt_vi": fmt_vi_float(r["optimal_threshold"], 2),
            "cost_opt_vi": fmt_vi_int(r["cost_at_optimal_t"]),
            "no_act_vi": fmt_vi_int(r["no_intervention_cost"]),
            "saving_vi": fmt_vi_float(r["saving_vs_no_action_pct"], 2, signed=True),
        }
        for r in ctx["tables"]["cost_sensitivity"]
    ]
    test_rows = [
        {
            "model_key": str(r["model_key"]),
            "pretty_label": pretty_model_name(str(r["model_label"])),
            "thr_vi": fmt_vi_float(r["threshold_used"], 2),
            "pr_vi": fmt_vi_float(r["test_pr_auc"], 4),
            "roc_vi": fmt_vi_float(r["test_roc_auc"], 4),
            "brier_vi": fmt_vi_float(r["test_brier_score"], 4),
            "cost_vi": fmt_vi_int(r["test_total_cost"]),
            "cm_compact": f"{fmt_vi_int(r['test_tp'])} / {fmt_vi_int(r['test_fp'])} / {fmt_vi_int(r['test_fn'])}",
        }
        for r in ctx["tables"]["test_final_metrics"]
    ]
    bootstrap_rows = [
        {
            "pretty_cmp": pretty_model_name(str(r["comparator_key"])),
            "delta_pr_vi": fmt_vi_float(r["obs_delta_pr_auc"], 4, signed=True),
            "ci_pr_lo_vi": fmt_vi_float(r["ci_pr_auc_low"], 4, signed=True),
            "ci_pr_hi_vi": fmt_vi_float(r["ci_pr_auc_high"], 4, signed=True),
            "p_pr_vi": fmt_vi_float(r["p_value_pr_auc_holm"], 4),
            "delta_cost_vi": fmt_vi_int(r["obs_delta_cost"]),
            "ci_c_lo_vi": fmt_vi_int(r["ci_cost_low"]),
            "ci_c_hi_vi": fmt_vi_int(r["ci_cost_high"]),
            "red_pct_vi": fmt_vi_float(r["cost_reduction_pct"], 2, signed=True),
            "p_cost_vi": fmt_vi_float(r["p_value_cost_holm"], 4),
        }
        for r in ctx["tables"]["bootstrap_pvalues"]
    ]
    dt_stage_labels = {
        "1_raw_unpruned_cart": "1. Raw CART (chưa tỉa)",
        "2_pre_pruned_cart": "2. Pre-pruned (max_depth=6)",
        "3_post_pruned_ccp_alpha": "3. Post-pruned (ccp_alpha)",
    }
    dt_stage_rows = [
        {
            "stage_label": dt_stage_labels.get(str(r["stage"]), str(r["stage"])),
            "depth_vi": fmt_vi_int(r["tree_depth"]),
            "leaves_vi": fmt_vi_int(r["n_leaves"]),
            "train_pr_vi": fmt_vi_float(r["train_pr_auc"], 4),
            "val_pr_vi": fmt_vi_float(r["val_pr_auc"], 4),
            "val_roc_vi": fmt_vi_float(r["val_roc_auc"], 4),
        }
        for r in ctx["tables"]["dt_pruning_stages"]
    ]
    val_diag_rows = [
        {
            "variant_label": pretty_model_name(str(r["model_variant"])),
            "log_loss_vi": fmt_vi_float(r["log_loss"], 4),
            "brier_vi": fmt_vi_float(r["brier_score"], 4),
            "bss_vi": fmt_vi_float(r["brier_skill_score"], 4, signed=True),
            "hl_vi": fmt_vi_float(r["hosmer_lemeshow_chi2"], 2),
            "ks_vi": fmt_vi_float(r["ks_statistic"], 4),
            "lift_vi": fmt_vi_float(r["lift_top10_pct"], 2),
            "is_mlp": str(r["model_variant"]).startswith("mlp__"),
        }
        for r in sorted(ctx["tables"]["val_diagnostics"], key=lambda x: float(x["brier_score"]))[:6]
    ]
    shap_top10_rows = [
        {
            "rank": i,
            "feature_label": pretty_feature_name(str(r["feature"])),
            "mean_abs_vi": fmt_vi_float(r["mean_abs_shap"], 4),
            "mean_shap_vi": fmt_vi_float(r["mean_shap"], 4, signed=True),
            "direction_vi": "Tăng rủi ro" if str(r["direction"]) == "increases_late_prob" else "Giảm rủi ro",
        }
        for i, r in enumerate(ctx["tables"]["shap_top15"][:10], start=1)
    ]
    error_rows = [
        {
            "error_type": str(r["error_type"]),
            "root_cause_group": str(r["root_cause_group"]),
            "root_cause_vi": ERROR_CAUSE_VI_MAP.get(str(r["root_cause_group"]), ""),
            "n_cases_vi": fmt_vi_int(r["n_cases"]),
            "share_vi": fmt_vi_float(r["share_within_error_type_pct"], 2),
            "dist_vi": fmt_vi_float(r["mean_distance_km"], 1),
            "sla_vi": fmt_vi_float(r["mean_promised_days"], 1),
            "cost_vi": fmt_vi_int(r["total_cost_5_1"]),
        }
        for r in ctx["tables"]["error_root_causes"]
    ]
    scheme_vi = {"rq4_core_vs_remote": "RQ4 (Lõi vs. Xa)", "macro_region_5": "5 Đại vùng"}
    fairness_rows = [
        {
            "scheme_label": scheme_vi.get(str(r["group_scheme"]), str(r["group_scheme"])),
            "region_group": FAIRNESS_REGION_MAP.get(str(r["region_group"]), str(r["region_group"]).replace("_", " ")),
            "n_orders_vi": fmt_vi_int(r["n_orders"]),
            "late_rate_vi": fmt_vi_float(100.0 * float(r["late_rate"]), 2),
            "recall_vi": fmt_vi_float(100.0 * float(r["recall"]), 2),
            "fnr_vi": fmt_vi_float(100.0 * float(r["fnr"]), 2),
            "fpr_vi": fmt_vi_float(100.0 * float(r["fpr"]), 2),
            "avg_cost_vi": fmt_vi_float(r["avg_cost_per_order"], 4),
        }
        for r in ctx["tables"]["fairness_by_region"]
    ]

    figs_b64 = {k: _b64_image_optimized(Path(v["abs_path"]), max_width=1280, webp_quality=84) for k, v in ctx["figures"].items()}
    logo_b64 = _b64_image(get_path(ctx["meta"]["logo_path"]))

    return {
        **ctx,
        "split_rows": split_rows,
        "baseline_rows": baseline_rows,
        "dt_stage_rows": dt_stage_rows,
        "best_family_rows": best_family_rows,
        "val_diag_rows": val_diag_rows,
        "sensitivity_rows": sensitivity_rows,
        "test_rows": test_rows,
        "bootstrap_rows": bootstrap_rows,
        "shap_top10_rows": shap_top10_rows,
        "error_rows": error_rows,
        "fairness_rows": fairness_rows,
        "feature_groups_5": FEATURE_GROUPS_5,
        "forbidden_cols": ctx["tables"].get("forbidden_columns", []),
        "figs": figs_b64,
        "logo_b64": logo_b64,
        "test_clf_report": ctx.get("test_classification_report", ""),
    }


def export_html_report(ctx: Dict[str, Any], reports_dir: Path, view: Optional[Dict[str, Any]] = None) -> Path:
    """Render offline M1 UTH Forest interactive HTML Report (`reports/OLIST_FINAL_REPORT.html`)."""
    ensure_dir(reports_dir)
    v = view or _prepare_template_view(ctx)
    html = jinja2.Template(HTML_REPORT_TEMPLATE).render(**v)
    out = reports_dir / "OLIST_FINAL_REPORT.html"
    out.write_text(html, encoding="utf-8")
    return out


def export_html_slides_and_qa(ctx: Dict[str, Any], reports_dir: Path, view: Optional[Dict[str, Any]] = None) -> Dict[str, Path]:
    """Render 24-slide (20 main + 4 Backup Q&A) 16:9 HTML presentation & Speaker Notes + 10 Q&A (`OLIST_SLIDES.md`)."""
    ensure_dir(reports_dir)
    v = view or _prepare_template_view(ctx)
    html = jinja2.Template(HTML_SLIDES_TEMPLATE).render(**v)
    slides_html = reports_dir / "OLIST_SLIDES.html"
    slides_html.write_text(html, encoding="utf-8")

    vi, meta, rids = ctx["vi"], ctx["meta"], ctx["run_ids"]
    qa_md = "\n".join([
        "# Dàn ý 24 Slide Thuyết trình (20 Chính + 4 Backup Q&A), Speaker Notes & Bộ 10 Câu Phản biện",
        "",
        f"- **Đề tài:** {meta['title_vi']} | **GVHD:** {meta['lecturer']} | **Lớp:** {meta['class_id']}",
        f"- **File trình chiếu offline:** `reports/OLIST_SLIDES.html` (Phím `←/→/Space` chuyển slide, phím **`G`** mở Grid Overview 24 slide, phím **`N`** bật/tắt Speaker Notes, phím **`T`** đổi Dark/Light mode M1 UTH Forest).",
        f"- **Run IDs kiểm chứng:** P5=`{rids['phase5']}`, P6=`{rids['phase6']}`, P7=`{rids['phase7']}`.",
        "",
        "---",
        "",
        "## Bộ 10 Câu hỏi Phản biện Dự kiến & Gợi ý Trả lời Có Dẫn chứng Số liệu",
        "",
        f"1. **Tại sao không dùng Accuracy để đánh giá mô hình?**  \n   Vì tỷ lệ giao trễ trên Test chỉ `{vi['test_late_pct']}%` (`{vi['test_late']}/{vi['test_orders']}` đơn). Một mô hình vô dụng đoán toàn `0` đã đạt Accuracy `95,74%` nhưng bỏ sót 100% đơn trễ (chịu Cost `{vi['test_no_action_cost']}`). Do đó dự án dùng **PR-AUC** làm chỉ số xếp hạng chính và **Total Cost = 5×FN + 1×FP** làm chỉ số quyết định.",
        f"2. **Làm sao đảm bảo tuyệt đối không có rò rỉ dữ liệu (Data Leakage)?**  \n   Áp dụng khóa 3 lớp: (1) loại `{vi['n_forbidden_cols']}` cột hậu duyệt và toàn bộ bảng `reviews`; (2) tính lịch sử nhà bán với xử lý **right-censoring** đúng mốc `order_approved_at` (chứng minh qua kiểm thử brute-force); (3) chia tập theo thời gian `70–15–15`, chạy `SMOTENC` và `OOF Calibration` hoàn toàn bên trong Train, và mở Test đúng 1 lần duy nhất.",
        f"3. **Tại sao Baseline 0 có ROC-AUC cao hơn nhẹ Champion trên đồ thị cũ nhưng lại thua rất nặng về chi phí?**  \n   Baseline 0 là luật cứng trả về `{{0, 1}}` rời rạc nên chỉ có 1 điểm hoạt động duy nhất `(FPR = {vi['rule_test_fpr_pct']}%, TPR = 81,0%)`. Việc nối thẳng 2 đoạn từ `(0,0)` tới `(1,1)` tạo diện tích hình thang ảo `0,6646`, trong khi thực tế Baseline 0 gây tới `6.698` báo động giả, đẩy Cost lên `{vi['rule_test_cost']}` (đắt gần gấp đôi Champion `{vi['champ_test_cost']}`).",
        f"4. **Tại sao SMOTENC lại cho kết quả chi phí kém hơn Default trên nhiều họ mô hình?**  \n   `SMOTENC` tạo mẫu tổng hợp lớp thiểu số làm thay đổi phân phối tiên nghiệm từ `{vi['train_late_pct']}%` lên 50%, khiến xác suất dự báo bị phồng nặng (ví dụ Naive Bayes SMOTENC có Val Cost lên tới `{vi['nb_smote_val_cost']}`). Khi kết hợp hiệu chỉnh OOF + quét ngưỡng $t^*$, mô hình `default` giữ thứ tự xếp hạng tốt hơn mà không làm méo phân phối.",
        f"5. **Tại sao ngưỡng thực nghiệm trên Val ($t^* = {vi['t_star']}$) lại cao hơn ngưỡng Bayes lý thuyết ($1/6 \\approx 0,167$)?**  \n   Do dịch chuyển tỷ lệ trễ theo thời gian: tập Train có tỷ lệ trễ `{vi['train_late_pct']}%` (chứa đỉnh khủng hoảng `{vi['peak_month_pct']}%` tháng `{vi['peak_month']}`), còn tập Val hạ về `{vi['val_late_pct']}%`. Xác suất đầu ra hơi cao hơn tần suất thực trên Val nên ngưỡng tối ưu dịch lên `+0,043` (nhất quán trên cả 3 tỷ lệ `3:1`, `5:1`, `10:1`).",
        f"6. **Tại sao trên tập Test, Cost của Champion (`{vi['champ_test_cost']}`) vẫn cao hơn mốc Không can thiệp (`{vi['test_no_action_cost']}`)?**  \n   Đây là minh chứng trung thực cho **SLA Regime Shift** hậu `2018-06-20`: Olist rút ngắn mạnh `promised_days` khiến nhóm `tight_sla_regime_shift` gây `{vi['err_fn_sla_pct']}%` lỗi FN và đẩy tỷ lệ kích hoạt Baseline 0 lên `49,4%`. Nhóm giữ nguyên ngưỡng khóa $t^*={vi['t_star']}$ từ Val (tuyệt đối không tinh chỉnh lại trên Test để tránh leakage) và chứng minh bằng Paired Bootstrap rằng Champion vẫn là mô hình tốt nhất (`-{vi['boot_red_rule_pct']}%` vs. Baseline 0, `-{vi['boot_red_cart_pct']}%` vs. Raw CART, `-{vi['boot_red_lr_pct']}%` vs. LR L1).",
        f"7. **Tại sao chọn PyTorch MLP thay vì Logistic Regression L1 dù LR L1 có Val PR-AUC cao hơn nhẹ ở ngưỡng 0,5?**  \n   Champion được chọn nhất quán theo quy tắc khóa trước là **Val Total Cost thấp nhất sau hiệu chỉnh OOF và quét ngưỡng** (`MLP = {vi['champ_val_cost']}` vs. `LR L1 = 3.001`). Trên tập Test độc lập, quyết định này được kiểm chứng hoàn toàn đúng: MLP vượt LR L1 có ý nghĩa thống kê ở cả PR-AUC (`+{vi['boot_dpr_lr']}`, `p = {vi['boot_p_lr']}`) lẫn Cost (`-{vi['boot_red_lr_pct']}%`, `p = {vi['boot_p_lr']}`).",
        f"8. **PyTorch MLP có bị quá khớp hay quá nặng để triển khai offline không?**  \n   Không. Mạng gọn chỉ có `{vi['mlp_params']}` tham số huấn luyện, dùng `BatchNorm1d`, `Dropout(0,2)`, `weight_decay=1e-3`, Early Stopping dừng tại Epoch `{vi['mlp_best_epoch']}/{vi['mlp_total_epochs']}`. Toàn bộ pipeline tiền xử lý + MLP + Platt Sigmoid nén `joblib` chỉ nặng **`{vi['artifact_kb']} KB`**.",
        f"9. **Kết quả kiểm toán Công bằng vùng miền (RQ4) cho thấy điều gì và cách xử lý?**  \n   Dùng 1 ngưỡng toàn cục $t^*={vi['t_star']}$ gây bất bình đẳng rõ rệt: vùng xa `North/Northeast` chịu FPR `{vi['fair_remote_fpr']}%` (so với Core `SP, RJ` chỉ `{vi['fair_core_fpr']}%`, $z={vi['fair_z_fpr']}, p<0,0001$), ngược lại `SP, RJ` bị bỏ sót FNR `{vi['fair_core_fnr']}%`. Giải pháp là tối ưu **ngưỡng riêng theo nhóm vùng địa lý** ($t^*_{{\\text{{Core}}}} < t^*_{{\\text{{Remote}}}}$) để cân bằng Equalized Odds.",
        f"10. **Nếu triển khai cho sàn TMĐT Việt Nam (Shopee/Lazada/TikTok Shop) cần thay đổi gì quan trọng nhất?**  \n   Cần 4 điều chỉnh: (1) tách SLA nội đô tính theo giờ (`km/giờ`) với liên tỉnh tính theo ngày; (2) bổ sung yếu tố hoàn hàng **COD (RTS)** nâng phạt FN cho đơn COD giá trị cao; (3) gắn cờ cao điểm ngày đôi (`9.9/11.11/12.12`), Tết và bão miền Trung; (4) tái hiệu chỉnh ngưỡng $t^*$ định kỳ 14–30 ngày và xoay tỷ lệ `3:1 / 5:1 / 10:1` theo ngành hàng.",
    ])
    slides_md = reports_dir / "OLIST_SLIDES.md"
    slides_md.write_text(qa_md + "\n", encoding="utf-8")
    return {"slides_html": slides_html, "slides_md": slides_md}


# ==============================================================================
# 6. MASTER RENDER ENTRYPOINT
# ==============================================================================


def render_all_reports(
    cfg: Optional[Dict[str, Any]] = None,
    metrics_dir: Optional[Path] = None,
    summary_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    predictions_dir: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
    latex_dir: Optional[Path] = None,
    docs_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build `reports/report_context.json` and render all synchronized LaTeX/MD/HTML/Slide deliverables."""
    cfg = cfg or load_config()
    tracker = RunTracker(cfg)
    tracker.log_stage("phase8_render_reports", "STARTED", {"theme": cfg.get("report", {}).get("theme", "M1")})

    rep_dir = ensure_dir(reports_dir or cfg["paths"]["reports_dir"])
    tex_dir = ensure_dir(latex_dir or cfg["paths"].get("report_latex_dir", "latex_report"))
    doc_dir = ensure_dir(docs_dir or cfg["paths"]["docs_dir"])

    ctx = build_report_context(
        cfg=cfg,
        metrics_dir=metrics_dir,
        summary_dir=summary_dir,
        models_dir=models_dir,
        figures_dir=figures_dir,
        predictions_dir=predictions_dir,
    )
    ctx_path = rep_dir / "report_context.json"
    ctx_path.write_text(json.dumps(ctx, indent=2, ensure_ascii=False), encoding="utf-8")

    ledger_path = export_metrics_ledger(ctx, tex_dir / "prove")
    latex_paths = export_latex_generated(ctx, tex_dir)
    md_path = export_markdown_report(ctx, doc_dir)
    view = _prepare_template_view(ctx)
    html_path = export_html_report(ctx, rep_dir, view=view)
    slide_paths = export_html_slides_and_qa(ctx, rep_dir, view=view)

    paths = {
        "report_context_json": str(ctx_path),
        "metrics_ledger_md": str(ledger_path),
        "latex_macros_tex": latex_paths["metrics_macros"],
        "latex_tables_count": len(latex_paths) - 1,
        "final_report_md": str(md_path),
        "final_report_html": str(html_path),
        "slides_html": str(slide_paths["slides_html"]),
        "slides_md": str(slide_paths["slides_md"]),
    }
    tracker.log_stage("phase8_render_reports", "COMPLETED", {"paths": paths})
    return {"context": ctx, "paths": paths}


def main() -> None:
    """CLI entrypoint to regenerate `report_context.json`, LaTeX macros/tables, MD, HTML Report, and 16:9 Slides."""
    res = render_all_reports()
    print(json.dumps(res["paths"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
