# Hướng dẫn Cấu trúc Thư mục & Tệp Dự án (`FILE_GUIDE.md`)

Tài liệu này lập bản đồ toàn bộ thư mục và tệp mã nguồn trong kho lưu trữ `olist-late-delivery-datamining` để thành viên nhóm và giảng viên đánh giá có thể tra cứu nhanh mọi thành phần từ dữ liệu thô, mã nguồn huấn luyện đến báo cáo LaTeX, HTML và Slide 16:9.

---

## 1. Cấu hình & Điểm vào Thực thi Chính

| Đường dẫn | Vai trò |
| :--- | :--- |
| `config.yaml` | Cấu hình trung tâm duy nhất (đường dẫn, mốc chia tập `70–15–15`, danh sách 10 cột cấm, ma trận chi phí `3:1/5:1/10:1`, siêu tham số 5 họ mô hình, thông tin bìa & bảng màu `M1`). |
| `requirements.txt` | Danh sách thư viện Python khóa phiên bản tối thiểu (`scikit-learn`, `torch`, `imbalanced-learn`, `shap`, `jinja2`, `tqdm`, `pytest`...). |
| `scripts/run_pipeline.py` | Lệnh chạy đầu-cuối 1 dòng cho toàn bộ Phase 1 → Phase 8 (hỗ trợ `--from-phase`, `--to-phase`, `--skip-train`, `--smoke`). |
| `scripts/render_report.py` | Lệnh xuất đồng bộ `reports/report_context.json`, macro/bảng LaTeX động (`latex_report/generated/`), sổ kiểm chứng (`latex_report/prove/metrics_ledger.md`), `docs/FINAL_REPORT.md`, `reports/OLIST_FINAL_REPORT.html` và `reports/OLIST_SLIDES.{html,md}`. |

---

## 2. Mã nguồn Python (`src/`)

| Mô-đun | Giai đoạn | Chức năng chính |
| :--- | :---: | :--- |
| `src/utils.py`, `src/tracking.py` | Phase 0 | Nạp `config.yaml`, khóa `random_state=42`, thanh tiến độ `tqdm` an toàn với log, `RunTracker` ghi log/checkpoint/experiment ledger. |
| `src/data_integration.py` | Phase 1 | Tích hợp 8 bảng Olist, loại bỏ `reviews`, chuẩn hóa zip 5 ký tự, lọc tọa độ Brazil, xuất `data/interim/master_orders.parquet`. |
| `src/eda.py` | Phase 2 | Kiểm toán chất lượng, thống kê mô tả, chuỗi tỷ lệ trễ theo tháng, xuất 5 biểu đồ EDA (`reports/figures/eda/*.png`). |
| `src/features.py`, `src/preprocess.py` | Phase 3 | Tạo 22 đặc trưng tiền duyệt, xử lý **right-censoring** lịch sử nhà bán, chia tập 70–15–15 (`train/val/test.parquet`), `make_pipeline()` chống rò rỉ. |
| `src/model/*.py` | Phase 4–5 | 6 mô-đun mô hình chuẩn Scikit-learn: `rule_baseline.py`, `decision_tree.py`, `naive_bayes.py`, `logistic_regression.py`, `mlp.py` (PyTorch thuần 6 bước), `random_forest.py`, `calibration.py` (OOF Platt/Isotonic & `ChampionPipeline`). |
| `src/train.py` | Phase 4–5 | Huấn luyện Baselines (Phase 4) và 5 họ × 3 chiến lược Imbalance trên `TimeSeriesSplit` 5-fold CV + OOF Calibration (Phase 5). |
| `src/evaluate.py` | Phase 6 | Chọn Champion trên Val, quét ngưỡng chi phí & độ nhạy `3:1/5:1/10:1`, đóng gói `champion_calibrated_pipeline.joblib`, Learning Curve, mở Test 1 lần, Paired Bootstrap (`b=10.000`, Holm–Bonferroni), Classification Report & Confusion Matrix. |
| `src/explain_fairness.py` | Phase 7 | Diễn giải 3 lớp (CART 3 tầng, LR Log-Odds Top 15, Champion SHAP `PermutationExplainer`), trích 20 lỗi FN/FP, kiểm toán công bằng RQ4 (`Two-Proportion Z-test`). |
| `src/model_summary.py` | Phase 5–7 | Tổng hợp hồ sơ thống kê toàn bộ 27 thực thể mô hình + chẩn đoán phân lớp nhị phân vào `reports/model_summary/model_summary.{md,csv,json}` (+ `runs/`). |
| `src/visualize.py` | Phase 2–7 | Toàn bộ 23 hàm vẽ biểu đồ 300 DPI chuẩn Tiếng Anh học thuật (tên mô hình/đặc trưng sạch, dấu phẩy hàng nghìn, LaTeX, `(a)/(b)`). |
| `src/pipeline.py`, `src/report.py`, `src/report_templates.py` | Phase 8 | Điều phối pipeline 1 lệnh và bộ kết xuất báo cáo đa định dạng tự động 100% từ dữ liệu thật (`report_context.json`). |

---

## 3. Báo cáo LaTeX, HTML, Slide, Notebooks, Tài liệu & Kiểm thử

| Thư mục / Tệp | Mô tả |
| :--- | :--- |
| `latex_report/` | Báo cáo LaTeX module hóa chuẩn form UTH (`main.tex`, `chapters/00_frontmatter.tex` → `07_tong_ket_phu_luc.tex`, `assets/uth_logo.png`, `generated/metrics_macros.tex`, `generated/tables/*.tex`, `prove/metrics_ledger.md`, `references.bib`, `compile.ps1`, `compile.sh`). |
| `reports/model_summary/` | Bộ 3 file chuẩn `model_summary.{md,csv,json}` và bản lưu theo phiên `runs/`. |
| `reports/figures/` | 23 biểu đồ 300 DPI chia theo 5 thư mục con: `eda/` (5), `baselines/` (2), `training/` (5), `evaluation/` (6), `explainability/` (5). |
| `reports/metrics/` & `reports/predictions/` | Toàn bộ bảng số liệu CSV/JSON gốc của các phiên thực nghiệm, dự báo Test (`test_predictions_latest.csv`) và 20 mẫu lỗi (`error_cases_fn_fp.csv`). |
| `reports/OLIST_FINAL_REPORT.html`, `reports/OLIST_SLIDES.{html,md}` | Báo cáo HTML offline tương tác, bộ 14 Slide 16:9 HTML (theme M1 UTH Forest, Light/Dark, Speaker Notes) và bộ 10 câu Q&A phản biện. |
| `notebooks/` | 4 Jupyter notebooks theo luồng giai đoạn: `01_integration_eda_audit.ipynb` → `04_eval_bootstrap_explain_fairness.ipynb`. |
| `docs/` | Tài liệu từng giai đoạn (`01_...` → `09_Tests_Phase.md`), 6 thẻ họ mô hình, `MODEL_CARD.md`, `DATASHEET.md`, `FINAL_REPORT.md`, `FILE_GUIDE.md`, `EXECUTION_GUIDE.md`, `PROJECT_DESCRIPTION.md`. |
| `tests/` | Bộ kiểm thử tự động `pytest` theo từng giai đoạn: `test_phase0_smoke.py` → `test_phase8_pipeline_report.py`. |
