# Mô hình 1: Cây Quyết định (Decision Tree / CART — Pre-Pruning & Post-Pruning)

> **Run_ID đối chiếu:** `20270102_123730_0a60a3` (`reports/metrics/dt_pruning_*.csv`, `val_model_comparison.csv`).

---

## 1. What — Thuật toán giải quyết việc gì?
`DecisionTreeClassifier` (CART) phân hoạch không gian 64 đặc trưng thành các luật `IF–THEN` phân cấp để dự đoán `is_late`. Trong dự án, họ mô hình này đóng hai vai trò: làm **Baseline 1 (Raw CART tự do)** ở Phase 4 để chứng minh quá khớp và làm **mô hình cắt tỉa (Pre-pruning & Post-pruning `ccp_alpha`)** ở Phase 5 để trả lời trực tiếp **RQ2**.

## 2. Why — Tại sao cần cắt tỉa (Pre-pruning & Post-pruning)?
Khi không giới hạn độ sâu (`max_depth=None, min_samples_leaf=1`), CART chia nhỏ đến từng đơn hàng đơn lẻ trên Train (`depth=37`, `5.315` nút lá, `Train PR-AUC = 1,0000`, `Cost = 0`) nhưng sụp đổ trên Val (`Val PR-AUC = 0,0456`, `Val ROC-AUC = 0,5174`). Pre-pruning (`max_depth`, `min_samples_leaf`) và Post-pruning (`ccp_alpha`) loại bỏ các nhánh học nhiễu, khôi phục khả năng tổng quát hóa và giữ tính diễn giải trực quan cho Phase 7.

## 3. Where — Cài đặt & Cấu hình
- **Mã nguồn:** `src/model/decision_tree.py` (`build_decision_tree()`, `inspect_tree_complexity()`, `compute_pruning_curves()`).
- **Cấu hình:** `config.yaml: models.decision_tree` (`criterion`, `max_depth`, `min_samples_leaf`, `ccp_alpha`) và lưới tinh chỉnh trong `src/train.py`.
- **Đầu ra:** `reports/metrics/dt_pruning_{depth_curve,ccp_alpha_curve,stages}.csv`, `reports/figures/training/02_dt_pruning_curves.png`.

## 4. When — Khi nào nên và không nên dùng?
- **Nên dùng:** Khi cần luật quyết định dạng cây dễ giải thích cho đội vận hành logistics (xuất cây 3 tầng đầu ở Phase 7) hoặc minh họa trực quan hiện tượng Bias–Variance.
- **Không nên dùng làm mô hình chính:** Khi cần xác suất mượt và xếp hạng rủi ro đỉnh cao, vì một cây đơn có phương sai cao và xác suất theo từng nút lá bị rời rạc bậc thang (`Val PR-AUC` đạt tối đa `0,0867–0,0945`, thấp hơn Logistic Regression `0,1463` và MLP `0,1393`).

## 5. Which — Lựa chọn phương án & Đánh đổi
- **Gini vs. Entropy:** Trên lưới `max_depth = 2..20`, **Gini** và **Entropy** gần như tương đương ở độ sâu nông (`depth=6`: Gini `Val PR-AUC = 0,0904`, `ROC-AUC = 0,7035` vs. Entropy `0,0894`, `0,6907`), nhưng Gini nhỉnh hơn ở độ sâu lớn và tính toán nhanh hơn.
- **3 giai đoạn cắt tỉa (Raw → Pre-pruned → Post-pruned):**
  - `1_raw_unpruned_cart`: `depth=37`, `5.315` lá → `Train PR-AUC = 1,0000`, `Val PR-AUC = 0,0456`, `Val ROC-AUC = 0,5174`.
  - `2_pre_pruned_cart` (`gini, max_depth=6, min_samples_leaf=30`): chỉ còn **`59` lá** → `Val PR-AUC` tăng gần gấp đôi lên **`0,0904`**, `Val ROC-AUC` nhảy vọt lên **`0,7035`**.
  - `3_post_pruned_ccp_alpha` (`ccp_alpha = 5,92e-5`, `depth=14`, `102` lá): đạt `Val PR-AUC = 0,0945` (`Val ROC-AUC = 0,6750`), chứng minh Post-pruning cắt bỏ >92% nút lá so với cây gốc (`1.297 → 102` lá) mà tăng mạnh hiệu năng.

## 6. How — Kết quả 5-Fold CV, 3 chiến lược Imbalance & Calibration (`t = 0,5`)

| Chiến lược | Cấu hình chọn trên 5-Fold CV | Depth / Lá | CV PR-AUC (mean±std) | Val PR-AUC | Val ROC-AUC | Val F1 | Val Cost@0.5 | Val Brier |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `default` | `entropy, d=8, leaf=30` | `8 / 187` | 0,1218 ± 0,0705 | 0,0827 | **0,6770** | 0,0000 | 3.140 | **0,0430** |
| `cost_weighted` | `gini, d=12, leaf=50, ccp=2e-4` | `12 / 97` | **0,1241 ± 0,0731** | 0,0850 | 0,6669 | 0,0844 | 3.237 | 0,0657 |
| `smotenc` | `gini, d=6, leaf=30` | `6 / 48` | 0,1064 ± 0,0761 | **0,0867** | 0,6407 | **0,1848** | **3.062** | 0,1062 |

- **OOF Calibration (trên `dt__smotenc`):** Giảm **Val Brier** hơn một nửa từ `0,1062` xuống **`0,0508`** (`isotonic`) / **`0,0513`** (`sigmoid`), `ECE` giảm từ `0,2287` xuống `0,0975`.
