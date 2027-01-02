# Mô hình 2: Gaussian Naive Bayes (Sample-Weight 5:1 & Kiểm định Đa cộng tuyến)

> **Run_ID đối chiếu:** `20270102_123730_0a60a3` (`reports/metrics/val_model_comparison.csv`, `nb_correlation_ablation.json`).

---

## 1. What — Thuật toán giải quyết việc gì?
`GaussianNB` ước lượng phân phối chuẩn độc lập cho từng đặc trưng (sau khi đã `Winsorize → log1p → StandardScaler` trong `make_pipeline`) và suy diễn hậu nghiệm $P(y=1 \mid x)$ bằng định lý Bayes. Với kịch bản nhạy chi phí `5:1`, trọng số được đưa vào qua `sample_weight = 5.0` cho đơn trễ.

## 2. Why — Tại sao đưa Naive Bayes vào bảng đối chứng?
Naive Bayes đại diện cho họ mô hình xác suất sinh (Generative) siêu nhẹ (chỉ mất `3,0 giây` cho toàn bộ 5-fold CV + Val fit) và giúp kiểm chứng giả thuyết quan trọng trong đề tài: **tác động của hiện tượng vi phạm giả định độc lập có điều kiện** khi bài toán Olist có các cặp biến logistics tương quan mạnh (`distance_km`, `km_per_promised_day`, `total_freight`).

## 3. Where — Cài đặt & Cấu hình
- **Mã nguồn:** `src/model/naive_bayes.py` (`build_naive_bayes()`, `build_cost_sample_weights()`, `analyze_correlated_features_impact()`).
- **Cấu hình:** `config.yaml: models.naive_bayes.var_smoothing` và lưới `[1e-9, 1e-7, 1e-5, 1e-3, 1e-1]` trong `src/train.py`.
- **Đầu ra:** `reports/metrics/nb_correlation_ablation.json`, `val_model_comparison.csv`, `calibration_comparison.csv`.

## 4. When — Khi nào nên và không nên dùng?
- **Nên dùng:** Khi cần mô hình khởi tạo cực nhanh hoặc làm đường cơ sở xác suất sinh để so sánh với mô hình phân biệt (Discriminative) như Logistic Regression.
- **Không nên dùng làm mô hình chính trên Olist:** Do giả định độc lập bị vi phạm nặng trên 64 biến (đặc biệt các cột One-Hot thưa và cặp biến khoảng cách/phí ship), xác suất đầu ra bị cực đoan về sát `0` và `1` (`Brier = 0,1563–0,5008` trước hiệu chỉnh), làm bùng nổ cảnh báo giả `FP` ở ngưỡng `0,5` (`Total Cost = 4.753–9.760`).

## 5. Which — Lựa chọn siêu tham số & Phân tích tương quan
- **Tác động lớn của `var_smoothing = 0,1`:** Cả 3 chiến lược đều chọn `var_smoothing = 0,1` (cao nhất lưới). Trên CV `default`, tăng `var_smoothing` từ `1e-9` lên `0,1` giúp `CV PR-AUC` tăng từ `0,1170` lên **`0,1358`** và giảm `CV Cost` từ `7.904` xuống `4.615`, vì cộng thêm phương sai nền lớn giúp làm dịu nhiễu từ các cột One-Hot hiếm.
- **Kiểm định tương quan mạnh (`nb_correlation_ablation.json`, tại `var_smoothing=1e-9, pos_weight=5`):**
  - `Spearman(distance_km, km_per_promised_day)` = **`+0,9641`**
  - `Spearman(distance_km, total_freight)` = **`+0,5844`**
  - `Spearman(total_price, total_freight)` = **`+0,4799`**
  - Khi loại 3 biến dẫn xuất (`total_freight`, `freight_per_km`, `km_per_promised_day`), `Val PR-AUC` thay đổi từ `0,0779` sang `0,0746` (`Δ = -0,0033`): chứng tỏ dù tương quan rất mạnh làm phồng xác suất, `km_per_promised_day` vẫn mang tín hiệu phi tuyến hữu ích và `var_smoothing=0,1` + OOF Calibration mới là cơ chế hiệu quả nhất để giảm sai số xác suất.
- **Tính chất toán học của `sample_weight=5`:** `default` và `cost_weighted` có **chính xác cùng `Val PR-AUC = 0,096512` và `ROC-AUC = 0,679053`** vì nhân trọng số lớp dương chỉ cộng hằng số $+\ln(5)$ vào log-odds tiên nghiệm (bảo toàn thứ tự xếp hạng), nhưng đẩy `Recall@0.5` từ `47,77%` lên `73,89%` và kéo theo `FP` tăng từ `3.113` lên `6.692`.

## 6. How — Kết quả thực nghiệm & OOF Calibration (`t = 0,5`)

| Chiến lược | `var_smoothing` | CV PR-AUC (mean±std) | Val PR-AUC | Val ROC-AUC | Val Precision | Val Recall | Val F1 | Val Cost@0.5 | Val Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default` | `0.1` | 0,1358 ± 0,0775 | **0,0965** | 0,6791 | **0,0879** | 0,4777 | **0,1485** | **4.753** | **0,1563** |
| `cost_weighted` | `0.1` | 0,1358 ± 0,0775 | **0,0965** | 0,6791 | 0,0648 | 0,7389 | 0,1192 | 7.512 | 0,3372 |
| `smotenc` | `0.1` | **0,1427 ± 0,0855** | 0,0960 | **0,6806** | 0,0531 | **0,8217** | 0,0998 | 9.760 | 0,5008 |

- **OOF Calibration (trên `naive_bayes__default`):** Cải thiện ngoạn mục nhất trong 5 họ — **Val Brier giảm 65,7%** từ `0,1563` xuống **`0,0536`** (`sigmoid`) và `0,0544` (`isotonic`); `ECE` giảm từ `0,2308` xuống `0,0964`.
