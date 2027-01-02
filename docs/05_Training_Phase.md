# Phase 05: Huấn luyện 5 Họ Mô hình, Xử lý Mất cân bằng & OOF Calibration

> **Run_ID thực nghiệm:** `20270102_123730_0a60a3`
> **Nguồn số liệu:** `reports/metrics/cv_results_train.csv`, `val_model_comparison.csv`, `calibration_comparison.csv`, `reports/model_summary/model_summary.{md,csv,json}`, `models/mlp_training_history.{csv,json}`.

---

## 1. What — Phase 5 giải quyết việc gì? Đầu vào & Đầu ra?
Huấn luyện, tinh chỉnh siêu tham số và đối chứng công bằng **5 họ mô hình Chương 4** (`Decision Tree`, `Gaussian Naive Bayes`, `Logistic Regression`, `PyTorch MLP`, `Random Forest`) kết hợp **3 chiến lược xử lý mất cân bằng** (`default`, `cost_weighted 5:1`, `smotenc`) trên **`TimeSeriesSplit` 5-fold CV** nội bộ tập Train (70%), đồng thời kiểm chứng hiệu chỉnh xác suất **OOF Calibration (85/15 Train, `ensemble=False`)**.
- **Đầu vào:** `data/processed/train.parquet` (`67.502` đơn, tỷ lệ trễ `7,83%`), `data/processed/val.parquet` (`14.405` đơn, tỷ lệ trễ `4,36%`). Tập **`test.parquet` (`14.563` đơn) khóa kín tuyệt đối**.
- **Đầu ra DoD:**
  - `reports/metrics/cv_results_train.csv` (78 cấu hình CV 5-fold `mean ± std`).
  - `reports/metrics/val_model_comparison.csv` (15 tổ hợp 5 họ × 3 chiến lược trên Val).
  - `reports/metrics/calibration_comparison.csv` (15 dòng Uncalibrated vs. Platt vs. Isotonic).
  - `reports/model_summary/model_summary.{md,csv,json}` & `docs/Model_Summary.md` (27 thực thể mô hình + Individual Model Cards).
  - `models/mlp_training_history.{csv,json}` & `models/mlp_best_weights.pth` (đã xác minh load `state_dict` khớp 100%).
  - 5 biểu đồ $\ge 300$ DPI tại `reports/figures/training/01_*.png` → `05_*.png`.

## 2. Why — Tại sao cần Phase 5?
Ở Phase 4, cả Baseline 0 (`Val PR-AUC = 0,0625`, `Cost = 4.730`) lẫn Baseline 1 Raw CART (`depth=37`, `5.315` lá, `Val PR-AUC = 0,0456`, `Cost = 3.947`) đều không đạt yêu cầu nghiệp vụ (đắt hơn cả phương án không can thiệp `3.140`). Phase 5 giải quyết trực diện câu hỏi nghiên cứu **RQ2**: kiểm soát quá khớp, đánh giá đa họ mô hình từ tuyến tính/xác suất đến phi tuyến/mạng nơ-ron/rừng cây, và đo tác động thực tế của 3 cơ chế xử lý mất cân bằng cùng OOF Calibration.

## 3. Where — Cài đặt, cấu hình & lưu trữ ở đâu?
- **Mã nguồn 5 họ + Calibration:** `src/model/{decision_tree,naive_bayes,logistic_regression,mlp,random_forest,calibration}.py` (đăng ký qua `src/model/__init__.py`).
- **Điều phối & Tổng hợp:** `src/train.py` (`run_phase5_modeling()`), `src/model_summary.py` (`build_model_summary()`), `src/evaluate.py`, `src/visualize.py`.
- **Cấu hình:** `config.yaml` (`split.cv_n_splits: 5`, `imbalance`, `calibration`, `models.*`, `cost_matrix`).
- **Notebook & Test:** `notebooks/03_modeling_calibration.ipynb`, `tests/test_phase5_models_calibration.py`.
- **Log:** `logs/run_20270102_123730_0a60a3.log`, `progress_results/progress_20270102_123730_0a60a3.json`, `docs/experiment_logs.csv`.

## 4. When — Chạy khi nào? Điều kiện tiên quyết?
Chạy ngay sau khi hoàn tất Phase 3 (`train/val.parquet`) và Phase 4 (`baselines_val.csv`), trước Phase 6 (chọn Champion duy nhất, tối ưu ngưỡng chi phí $t^*$ và mở Test đúng 1 lần).

## 5. Which — Các lựa chọn kỹ thuật & Đánh đổi (Trade-offs)
1. **Cache ma trận tiền xử lý + `SMOTENC` theo từng fold `TimeSeriesSplit`:** Tính tương đương toán học 100% với việc chạy `ImbPipeline` lặp lại trên từng cấu hình, nhưng chỉ cần chạy `SMOTENC` đúng 5 lần thay vì >70 lần; khi refit cuối trên Train vẫn bọc đầy đủ end-to-end `make_pipeline()`.
2. **Chiến lược mất cân bằng đúng bản chất thuật toán:** `class_weight={0:1, 1:5}` cho DT/LR/RF; `sample_weight=5` cho `GaussianNB`; `BCEWithLogitsLoss(pos_weight=5)` cho PyTorch MLP; `SMOTENC` chạy trước `OneHotEncoder` (kèm `early_stopping_split="stratified"` riêng cho MLP để tránh mẫu tổng hợp dồn cuối mảng).
3. **Phát hiện dịch chuyển phân phối ở OOF Calibration 85/15:** 15% cuối tập Train rơi vào đỉnh khủng hoảng **02–03/2018 (13,6%–19,2%)**, trong khi Val (`04–06/2018`) hạ về `4,36%`. Vì vậy OOF 85/15 giảm Brier mạnh cho các mô hình bị phồng xác suất (`NB`: `0,1563→0,0536`; `DT SMOTENC`: `0,1062→0,0508`; `RF cost_weighted`: `0,0678→0,0462`), nhưng làm tăng nhẹ Brier của `LR default` (`0,0425→0,0495`) và `MLP default` (`0,0414→0,0546`). Phase 6 sẽ mở rộng đối chứng thêm 5-fold OOF trên toàn Train trước khi chốt Champion.

## 6. How — Lệnh chạy & Tổng hợp kết quả thực nghiệm (Val, ngưỡng `t = 0,5`)

```powershell
.\.venv\Scripts\python.exe -m src.train --phase phase5
.\.venv\Scripts\python.exe -m src.model_summary
.\.venv\Scripts\pytest.exe tests/test_phase5_models_calibration.py -v
```

| Họ mô hình | Chiến lược tốt nhất (Val PR-AUC) | Cấu hình tối ưu (CV) | CV PR-AUC (mean±std) | Val PR-AUC | Val ROC-AUC | Val F1@0.5 | Val Cost@0.5 | Val Brier |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | `default` | `L1, C=0.1` | **0,1606 ± 0,0778** | **0,1463** | **0,7721** | 0,0095 | 3.128 | 0,0425 |
| **PyTorch MLP** | `default` | `[64, 32], do=0.2, wd=1e-3` | 0,1282 ± 0,0600 | 0,1393 | 0,7690 | 0,0000 | 3.140 | **0,0414** |
| **Random Forest** | `cost_weighted` | `300 trees, d=14, leaf=10` | 0,1559 ± 0,0915 | 0,1301 | 0,7519 | 0,0984 | **3.085** | 0,0678 |
| **Naive Bayes** | `default` | `var_smoothing=0.1` | 0,1358 ± 0,0775 | 0,0965 | 0,6791 | 0,1485 | 4.753 | 0,1563 |
| **Decision Tree** | `smotenc` | `gini, d=6, leaf=30` | 0,1064 ± 0,0761 | 0,0867 | 0,6407 | 0,1848 | **3.062** | 0,1062 |
| *Baseline 0 (Rule)* | *default* | *P90 km/day OR P10 days* | *—* | *0,0625* | *0,6150* | *0,1440* | *4.730* | *—* |
| *Baseline 1 (Raw CART)* | *default* | *depth=37, 5.315 lá* | *—* | *0,0456* | *0,5174* | *0,0804* | *3.947* | *—* |

- **Dấu hiệu đạt chuẩn:** 42/42 `pytest -v` pass 100%, 0 lỗi rò rỉ, tất cả 5 họ mô hình vượt rõ rệt Baseline 0 và Baseline 1, sẵn sàng chuyển giao sang Phase 6 tối ưu ngưỡng $t^*$ và mở Test 1 lần.
