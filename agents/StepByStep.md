# QUY TRÌNH TRIỂN KHAI 9 PHASE & HỢP ĐỒNG BÀN GIAO (3 THÀNH VIÊN)

## 1. Luồng 9 Phase theo phân công cuốn chiếu (Tuần 3 → Tuần 6)

- **Phase 0 (Cuối Tuần 3 — TV1: Hạnh Nguyên):**
  - Khởi tạo repo GitHub (`main` & `dev`), `.gitignore`, `config.yaml` (đã khóa schema 9 CSV), `requirements.txt`, `src/utils.py`, `src/tracking.py`, `src/data_validator.py`, `src/model/__init__.py` (lazy import), `src/model/base.py`, `tests/test_phase0_smoke.py`.
- **Phase 1 (Ngày 1–2 Tuần 4 — TV3: Anh Khôi):**
  - Tích hợp 8 bảng Olist (`src/data_integration.py`) về đúng **96.470 đơn hợp lệ** (tỷ lệ trễ ngày lịch 6,77%), xử lý đủ 6 bẫy dữ liệu Olist, `assert unique(order_id)`, xuất `data/interim/master_orders.parquet` & `data/processed/sample_1000.csv`, pass `tests/test_phase1_integration_leakage.py`, cập nhật `docs/Data_Integration_Phase.md` & `docs/DATASHEET.md`.
- **Phase 2 (Ngày 2–3 Tuần 4 — TV3: Anh Khôi):**
  - EDA kiểm toán dữ liệu bẩn (`src/eda.py`, phần EDA của `src/visualize.py`, `notebooks/01_integration_eda_audit.ipynb`, `docs/Eda_Phase.md`), xuất ảnh $\ge 300$ DPI (`reports/figures/eda/`) và chốt cứng 2 mốc ngày cắt **Temporal Split 70–15–15** (`train_end_date`, `val_end_date`) vào `config.yaml`.
- **Phase 3 (Ngày 4–5 Tuần 4 — TV3: Anh Khôi):**
  - Thiết kế 5 nhóm đặc trưng + Expanding Seller khử right-censoring (`src/features.py`), xây Train-only `ColumnTransformer` + `SMOTENC` (`src/preprocess.py`), xuất `data/processed/{train,val,test}.parquet` & `data/processed/seller_latest_stats.parquet`, pass `tests/test_phase3_features_right_censoring.py`, cập nhật `docs/Feature_Engineering_Phase.md` & `docs/Preprocessing_Phase.md`.
  - **[SYNC GATE 1 — Handoff Khôi → Nguyên]:** Merge PR `feat/tv3-phase1-3-data-eda-fe` vào `dev`.
- **Phase 4 (Ngày 6–7 Tuần 4 — TV1: Hạnh Nguyên):**
  - Baseline 0 (`src/model/rule_baseline.py`) & Baseline 1 (`src/model/decision_tree.py` raw CART), `notebooks/02_features_baselines.ipynb`, `reports/metrics/baselines_val.csv`, `docs/RuleBasedBaseline.md`.
- **Phase 5 (Ngày 8–11 Tuần 5 — TV1: Hạnh Nguyên):**
  - Huấn luyện & tinh chỉnh 5 họ mô hình Chương 4 trên `TimeSeriesSplit 5-fold CV` (đối chứng `Default` / `Cost-Weighted 5:1` / `SMOTENC`): `decision_tree.py` (Pre/Post-pruning `ccp_alpha`), `naive_bayes.py` (`sample_weight=5`), `logistic_regression.py` (L1/L2), `mlp.py` (PyTorch `pos_weight=5` + EarlyStop), `random_forest.py`.
  - Cài `calibration.py` (OOF 85/15 Train hoặc `ensemble=False`), `src/train.py`, `src/model_summary.py`, `notebooks/03_modeling_calibration.ipynb`, 5 file `docs/*Classification.md`, `docs/Training_Phase.md` & `docs/Model_Summary.md`.
- **Phase 6 (Ngày 12–13 Tuần 5 — TV1: Hạnh Nguyên):**
  - Chọn duy nhất 1 mô hình vô địch (Champion) trên Val, quét ngưỡng $t \in [0.01, 0.95]$ đối chiếu ngưỡng Bayes $1/6$, khảo sát độ nhạy `3:1 / 5:1 / 10:1`, đóng gói `models/champion_calibrated_pipeline.joblib` + `models/training_metadata.json`.
  - Vẽ Learning Curve; mở tập Test đúng 1 lần chạy Paired Bootstrap ($b=10.000, \alpha=0.01$, Holm–Bonferroni); pass `tests/test_phase6_eval_cost_bootstrap.py`; cập nhật `docs/Evaluation_Phase.md` & `docs/Model_Comparison.md`.
- **Phase 7 (Ngày 13–14 Tuần 5 — TV1: Hạnh Nguyên):**
  - Xuất luật cây 3 tầng đầu, Top 15 trọng số LR, SHAP global/local, phân tích 15–20 mẫu lỗi FN/FP, kiểm toán Công bằng vùng miền (`SP, RJ` vs. Bắc/Đông Bắc), `src/explain_fairness.py`, `notebooks/04_eval_bootstrap_explain_fairness.ipynb`, `docs/Explainability_Fairness_Phase.md`, `docs/MODEL_CARD.md`.
  - **[SYNC GATE 2 — Handoff Nguyên → Nhật]:** Merge PR `feat/tv1-phase4-7-modeling-eval-explain` vào `dev`.
- **Phase 8 (Tuần 6 — TV2: Việt Nhật):**
  - Hoàn thiện Demo Streamlit chạy 100% offline (`app/streamlit_app.py`, `app/utils_demo.py`, có chế độ Cold-start) + video dự phòng 60s.
  - Nối hoàn chỉnh `src/pipeline.py`, `src/report.py`, `scripts/run_pipeline.py`, `scripts/render_report.py`.
  - Hoàn thiện Báo cáo tổng kết chuẩn Rubric A5.1 (kèm tiểu mục Thảo luận liên hệ sàn TMĐT Việt Nam), `README.md`, `docs/FINAL_REPORT.md`, `docs/FILE_GUIDE.md`, `docs/EXECUTION_GUIDE.md`, `docs/Inference_Demo_Phase.md`, Slide thuyết trình & bộ 10 câu Q&A.
  - **[SYNC GATE 3 — Code Freeze trước 48h]:** Merge PR `feat/tv2-phase8-demo-report` vào `dev`, kiểm thử chạy offline 100%, gộp `dev` → `main` và diễn tập bấm giờ đủ 3 thành viên.

## 2. Hợp đồng bàn giao giữa các thành viên (Data & Artifact Contract)

1. **Handoff 1 (Anh Khôi → Hạnh Nguyên tại Sync Gate 1):**
   - `data/processed/{train,val,test}.parquet` tách sạch theo thời gian, cột nhãn cố định tên `is_late` (0/1, không NaN), không còn bất kỳ cột cấm nào sau `order_approved_at`.
   - `config.yaml` đã cập nhật 2 mốc ngày `train_end_date` và `val_end_date`.
   - `src/preprocess.py` cung cấp hàm `build_preprocessor(numeric_cols, categorical_cols, cfg)` chưa fit.
   - `data/processed/seller_latest_stats.parquet` và `data/processed/sample_1000.csv` đã tạo sẵn.
2. **Handoff 2 (Hạnh Nguyên → Việt Nhật tại Sync Gate 2):**
   - `models/champion_calibrated_pipeline.joblib` (đã nén `compress=3`, chạy được offline) và `models/training_metadata.json` (ghi rõ tên Champion, ngưỡng tối ưu $t^*$, thứ tự và kiểu dữ liệu các cột đầu vào cho App Demo).
   - Đầy đủ bảng số liệu CSV/JSON trong `reports/metrics/`, dự đoán trong `reports/predictions/`, ảnh $\ge 300$ DPI trong `reports/figures/` và bản hoàn chỉnh `docs/MODEL_CARD.md`.
3. **Quy tắc đường dẫn:** Toàn bộ đường dẫn đọc từ `config.yaml` thông qua `src.utils.get_path()`, tuyệt đối không hard-code đường dẫn máy cá nhân.