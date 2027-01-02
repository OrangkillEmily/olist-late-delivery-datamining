# Phase 09 (Cập nhật đến Phase 6): Hệ thống Kiểm thử Tự động (Automated Testing Suite)

> **Trạng thái kiểm thử hiện tại:** **48/48 test cases PASSED** (`pytest -v`, 0 lỗi, 0 cảnh báo).

---

## 1. What — Bộ kiểm thử tự động kiểm chứng những gì?
Xác minh tính đúng đắn toán học, tính tái lập (`random_state=42`), quy tắc chống rò rỉ dữ liệu 3 tầng, hợp đồng bàn giao giữa các phase và tính tương thích offline của gói mô hình đóng gói xuyên suốt Phase 0 → Phase 6 (sẽ bổ sung Phase 7 & Phase 8 tiếp theo).

## 2. Why — Tại sao phải duy trì kiểm thử tự động theo từng Phase?
Pipeline Olist có nhiều bẫy dữ liệu tinh vi (UTF-8 BOM, zip mất số 0 đầu, 29 tọa độ ngoài Brazil, right-censoring lịch sử nhà bán, `SMOTENC` đặt sai vị trí sau One-Hot, `DomainCleaner` không tương thích `sklearn.base.clone()`, thay đổi API `LogisticRegression` trên `sklearn 1.10`, lỗi tràn `BatchNorm1d` ở batch 1 mẫu). Nhờ bộ test cuốn chiếu, mọi lỗi này đều được phát hiện và chặn đứng ngay lập tức trước khi chạy thực nghiệm lớn.

## 3. Where — Tổ chức đồng nhất theo chuẩn `tests/test_phase<N>_<chu_de>.py`

| File kiểm thử | Phase | Số test | Phạm vi bảo chứng |
| :--- | :---: | ---: | :--- |
| `tests/test_phase0_smoke.py` | 0 | 6 | `config.yaml`, `set_global_seeds(42)`, Haversine, `MODEL_REGISTRY`, `RunTracker`, schema 9 CSV gốc + BOM + zip 5 ký tự |
| `tests/test_phase1_integration_leakage.py` | 1 | 8 | Nhãn ngày lịch `is_late`, 6 bẫy dữ liệu Olist, 0 cột cấm, `unique(order_id)`, đúng 96.470 đơn & `sample_1000.csv` |
| `tests/test_phase3_features_right_censoring.py` | 3 | 12 | Khử right-censoring khớp brute-force, nút cổ chai đa nhà bán `max(late_rate)`, chia thời gian 70–15–15, `DomainCleaner` tính lại biến dẫn xuất, chặn `SMOTENC` sau One-Hot, giữ tên cột sạch cho SHAP |
| `tests/test_phase4_baselines.py` | 4 | 7 | Học ngưỡng Train-only P90/P10, xử lý `NaN`, xác suất `{0.0, 1.0}`, Raw CART `overrides`, công thức `5×FN+FP`, minh chứng overfitting, hợp đồng cột `baselines_val.csv` |
| `tests/test_phase5_models_calibration.py` | 5 | 9 | Đủ 6 model registry, `GaussianNB` + `sample_weight=5` + ablation, `LR` L1/L2 trên `sklearn 1.10`, 6 bước PyTorch MLP + `validate()` + `.pth` reload parity, DT pruning curves, `TemporalCalibratedClassifier` + `joblib`, smoke test Phase 5 sinh đủ 19 artifact |
| `tests/test_phase6_eval_cost_bootstrap.py` | 6 | 6 | Ngưỡng Bayes (`3:1/5:1/10:1`), sensitivity sweep, chứng minh fast weighted AP khớp `sklearn` tới `1e-12` (gồm điểm trùng), Holm–Bonferroni step-down, Paired Bootstrap (phát hiện tín hiệu thật & null), `CVOOFCalibratedClassifier` + `ChampionPipeline` (`joblib compress=3`), smoke test Phase 6 sinh đủ 14 artifact |

## 4. When — Chạy kiểm thử khi nào?
Bắt buộc chạy `pytest -v` xanh 100% sau mỗi thay đổi mã nguồn và trước khi commit hoặc mở Pull Request vào nhánh `dev` (Quy tắc 5 trong `agents/RULES.md`).

## 5. Which — Nguyên tắc cô lập kiểm thử (Test Isolation)
Mọi smoke test tích hợp đầu–cuối (Phase 5, Phase 6) đều sử dụng fixture `tmp_path` của `pytest` cho `logs_dir`, `progress_dir`, `metrics_dir`, `models_dir`, `predictions_dir`, `figures_dir` — đảm bảo việc chạy `pytest` **không bao giờ ghi đè hay làm bẩn** kết quả thực nghiệm thật của người dùng.

## 6. How — Lệnh chạy kiểm thử
```powershell
# Chạy toàn bộ hệ thống kiểm thử (48 test case, ~56 giây)
.\.venv\Scripts\pytest.exe -v

# Chạy riêng kiểm thử Phase 6
.\.venv\Scripts\pytest.exe tests/test_phase6_eval_cost_bootstrap.py -v
```
