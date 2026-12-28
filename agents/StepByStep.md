# QUY TRÌNH TRIỂN KHAI 9 PHASE & HỢP ĐỒNG DỮ LIỆU NHÓM 3 THÀNH VIÊN

## 1. Luồng 9 Phase (Tuần 3 → Tuần 6)

- **Phase 0** (Cuối Tuần 3 — Cả nhóm): Khởi tạo repo, config.yaml (đã xác thực schema 9 CSV), utils.py, tracking.py, data_validator.py, nhánh main & dev.

- **Phase 1** (Ngày 1–2 Tuần 4 — TV1 chính, TV3 hỗ trợ): Tích hợp 8 bảng Olist (src/data_integration.py) về đúng 96.470 đơn hợp lệ (tỷ lệ trễ ngày lịch 6,77%), assert unique(order_id), xuất sample_1000.csv.

- **Phase 2** (Ngày 2–3 Tuần 4 — TV1 chính, TV3 hỗ trợ): EDA kiểm toán dữ liệu bẩn (src/eda.py, 01_integration_eda_audit.ipynb), chốt ngày cắt 70–15–15 vào config.yaml.

- **Phase 3** (Ngày 4–5 Tuần 4 — TV1 chính, TV2/TV3 hỗ trợ): Đặc trưng 5 nhóm + Expanding Seller khử right-censoring (src/features.py), Train-only ColumnTransformer + SMOTENC (src/preprocess.py), xuất train/val/test.parquet & seller_latest_stats.parquet. [SYNC GATE 1]

- **Phase 4** (Ngày 6–7 Tuần 4 — TV3 chính, TV1 hỗ trợ): Baseline 0 (rule_baseline.py) & Baseline 1 (decision_tree.py raw CART), 02_features_baselines.ipynb.

- **Phase **5 (Ngày 8–11 Tuần 5 — Song song):

TV3: decision_tree.py (Pre/Post-pruning ccp_alpha), naive_bayes.py (sample_weight=5), logistic_regression.py (L1/L2).

TV2: mlp.py (PyTorch + pos_weight=5 + EarlyStop), random_forest.py.

TV1: calibration.py (OOF 85/15 Train hoặc ensemble=False), train.py, model_summary.py, rà leakage.

- **Phase 6** (Ngày 12–13 Tuần 5 — TV1 & TV3): Chọn 1 Champion trên Val, quét $t \in [0.01, 0.95]$ đối chiếu Bayes $1/6$, độ nhạy 3:1 / 5:1 / 10:1, mở Test 1 lần + Paired Bootstrap (Holm–Bonferroni), Learning Curve. [SYNC GATE 2]

- **Phase 7** (Ngày 13–14 Tuần 5 — TV2 chính, TV1 hỗ trợ): Luật cây 3 tầng, Top 15 trọng số LR, SHAP global/local, 15–20 lỗi FN/FP, Công bằng vùng miền, MODEL_CARD.md & Thảo luận TMĐT Việt Nam.

- **Phase 8** (Tuần 6): App Demo Streamlit offline (TV2), Báo cáo chuẩn Rubric A5.1 & render_report.py (TV1), Slide & 10 câu Q&A (TV3). [SYNC GATE 3 — Code Freeze trước 48h]

## 2. Hợp đồng dữ liệu (Data Contract)
Mọi mô hình ở Phase 5 phải xuất bảng dự đoán Val chuẩn 3 cột: order_id, y_true, y_prob_calibrated.

Tất cả đường dẫn đọc từ config.yaml, tuyệt đối không hard-code đường dẫn máy cá nhân.