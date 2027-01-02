# Mô hình 5: Rừng Ngẫu nhiên (Random Forest Ensemble)

> **Run_ID đối chiếu:** `20270102_123730_0a60a3` (`reports/metrics/val_model_comparison.csv`, `cv_results_train.csv`, `calibration_comparison.csv`).

---

## 1. What — Thuật toán giải quyết việc gì?
`RandomForestClassifier` xây dựng tổ hợp hàng trăm cây quyết định CART độc lập thông qua **Bagging** (lấy mẫu có hoàn lại theo hàng) và **Feature Subsampling** (`max_features="sqrt"` hoặc `"log2"` tại mỗi nút chia), sau đó lấy trung bình xác suất dự báo để giảm mạnh phương sai so với một cây đơn.

## 2. Why — Tại sao cần Random Forest?
Ở Phase 4 và đầu Phase 5, cây đơn CART bị giới hạn bởi phương sai cao (cây tự do chỉ đạt `Val PR-AUC = 0,0456`, cây đã tỉa lên tối đa `0,0867–0,0945`). Random Forest kết hợp cơ chế lấy trung bình tổ hợp 300 cây có giới hạn độ sâu (`max_depth=14, min_samples_leaf=10`), đưa `Val PR-AUC` tăng nhảy vọt lên **`0,1301`** và `Val ROC-AUC` lên **`0,7519`** trong khi vẫn hỗ trợ tốt SHAP TreeExplainer ở Phase 7.

## 3. Where — Cài đặt & Cấu hình
- **Mã nguồn:** `src/model/random_forest.py` (`build_random_forest(cfg, **overrides)`).
- **Cấu hình:** `config.yaml: models.random_forest` (`n_estimators=300`, `max_depth=14`, `min_samples_leaf=10`, `max_features="sqrt"`, `n_jobs=-1`, `random_state=42`) và lưới tinh chỉnh 4 cấu hình trong `src/train.py`.

## 4. When — Khi nào nên và không nên dùng?
- **Nên dùng:** Khi cần mô hình phi tuyến bền vững, ít nhạy cảm với ngoại lai và đa cộng tuyến, thời gian train song song đa nhân nhanh (`~60 giây` cho toàn bộ 4 cấu hình × 5-fold CV + refit trên 12 luồng CPU), và đạt `Val Brier = 0,0406` (`default`) — **thấp nhất toàn bộ bảng Phase 5**!
- **Hạn chế:** Kích thước mô hình khi đóng gói `.joblib` nặng hơn Logistic Regression / MLP, và trên tập Val Olist vẫn kém nhẹ Logistic Regression (`0,1463`) và MLP (`0,1393`) về `PR-AUC`.

## 5. Which — Lựa chọn siêu tham số & So sánh 3 chiến lược
- Trên cả 3 chiến lược (`default`, `cost_weighted`, `smotenc`), cấu hình **`n_estimators=300, max_depth=14, min_samples_leaf=10, max_features="sqrt"`** (khớp chính xác mặc định trong `config.yaml`!) đều chiến thắng trên 5-Fold CV. Tăng sâu hơn (`max_depth=18, leaf=5`) làm giảm CV PR-AUC do bắt đầu quá khớp nhiễu Train.
- **`cost_weighted (5:1)`** đạt cả `CV PR-AUC` (`0,1559`) lẫn `Val PR-AUC` (`0,1301`) và `Val ROC-AUC` (`0,7519`) cao nhất họ RF, đồng thời đưa `Val Cost@0.5` xuống **`3.085`** (tốt hơn mốc không can thiệp `3.140` ngay ở ngưỡng mặc định `0,5`!).

## 6. How — Kết quả thực nghiệm & OOF Calibration (`t = 0,5`)

| Chiến lược | Cấu hình tối ưu (CV) | CV PR-AUC (mean±std) | Val PR-AUC | Val ROC-AUC | Val Precision | Val Recall | Val F1@0.5 | Val Cost@0.5 | Val Brier |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default` | `300 trees, d=14, leaf=10, sqrt` | 0,1519 ± 0,0863 | 0,1292 | 0,7361 | 0,0000 | 0,0000 | 0,0000 | 3.140 | **0,0406** |
| **`cost_weighted`** | **`300 trees, d=14, leaf=10, sqrt`** | **0,1559 ± 0,0915** | **0,1301** | **0,7519** | **0,2162** | 0,0637 | 0,0984 | **3.085** | 0,0678 |
| `smotenc` | `300 trees, d=14, leaf=10, sqrt` | 0,1400 ± 0,0861 | 0,1090 | 0,7283 | 0,1700 | **0,1752** | **0,1725** | 3.127 | 0,1010 |

- **OOF Calibration (trên `random_forest__cost_weighted`):** Giảm **Val Brier 31,8%** từ `0,0678` xuống **`0,0462`** (`sigmoid`) / **`0,0468`** (`isotonic`), giảm `ECE` từ `0,1601` xuống `0,0627`.
