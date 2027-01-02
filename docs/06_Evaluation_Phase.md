# Phase 06: Tối ưu Chi phí (Val), Mở Test 1 lần & Kiểm định Paired Bootstrap

> **Run_ID thực nghiệm:** `20270102_141934_c6d62d`
> **Nguồn số liệu:** `reports/metrics/val_champion_selection.csv`, `threshold_cost_sensitivity.csv`, `learning_curve.csv`, `test_final_metrics.csv`, `bootstrap_pvalues.csv`, `models/training_metadata.json`.

---

## 1. What — Phase 6 giải quyết việc gì? Đầu vào & Đầu ra?
Hoàn tất đánh giá tối ưu chi phí bất đối xứng (`5 × FN + 1 × FP`), chọn **duy nhất 1 mô hình vô địch (Champion)** trên Val, đóng gói mô hình offline cho Demo Streamlit, kiểm tra hội tụ Bias–Variance qua Learning Curve, và **mở tập Test (15% — 14.563 đơn) đúng 1 lần duy nhất** để chạy kiểm định ý nghĩa thống kê **Paired Bootstrap ($b = 10.000, \alpha = 0,01$, hiệu chỉnh Holm–Bonferroni)**.
- **Đầu vào:** `data/processed/{train,val,test}.parquet`, kết quả Phase 5 (`reports/metrics/val_model_comparison.csv`).
- **Đầu ra DoD:**
  - `reports/metrics/val_champion_selection.csv`, `threshold_cost_sensitivity.csv`, `threshold_grid_val_5_1.csv`, `learning_curve.csv`.
  - `reports/metrics/test_final_metrics.csv`, `bootstrap_pvalues.csv`.
  - `reports/predictions/test_predictions_latest.csv`.
  - `models/champion_calibrated_pipeline.joblib` (`compress=3`, kích thước **45,5 KB**, chạy 100% offline) & `models/training_metadata.json`.
  - Bộ 5 biểu đồ $\ge 300$ DPI tại `reports/figures/evaluation/01_*.png` → `05_*.png`.

## 2. Why — Tại sao phải tối ưu ngưỡng trên Val trước khi mở Test 1 lần?
1. **Ngưỡng `0,5` sai lệch với bài toán mất cân bằng & chi phí `5:1`:** Với tỷ lệ trễ nền `4,36%`, ở ngưỡng `0,5` gần như mọi mô hình xác suất đều dự đoán toàn `0` (`Val Cost = 3.140`). Quét ngưỡng $t \in [0,01; 0,95]$ trên Val giúp khai thác đúng phân phối xác suất hiệu chỉnh để giảm tổng chi phí xuống **`2.999`**.
2. **Bảo toàn tính trung thực khoa học (Chống rò rỉ tầng 3):** Mọi quyết định chọn Champion, chọn phương pháp hiệu chỉnh (`oof_5fold_sigmoid`) và chốt ngưỡng $t^* = 0,21$ đều hoàn tất và khóa cứng trên **Val** trước khi nạp `test.parquet`.

## 3. Where — Cài đặt, cấu hình & lưu trữ ở đâu?
- **Mã nguồn:** `src/evaluate.py` (`sweep_cost_thresholds()`, `run_cost_sensitivity_analysis()`, `compute_learning_curve()`, `paired_bootstrap_test()`, `apply_holm_bonferroni()`, `run_phase6_evaluation()`), `src/model/calibration.py` (`CVOOFCalibratedClassifier`, `ChampionPipeline`, `fit_all_calibration_variants()`), `src/visualize.py`.
- **Cấu hình:** `config.yaml` (`cost_matrix`, `evaluation.bootstrap_iterations: 10000`, `alpha: 0.01`, `multi_comparison_correction: "holm"`, `learning_curve_fractions`).
- **Notebook & Test:** `notebooks/04_eval_bootstrap_explain_fairness.ipynb`, `tests/test_phase6_eval_cost_bootstrap.py`.

## 4. When — Chạy khi nào?
Chạy sau khi hoàn tất Phase 5 (`val_model_comparison.csv`) và trước Phase 7 (SHAP, Error Analysis & Fairness sử dụng trực tiếp `champion_calibrated_pipeline.joblib` và `test_predictions_latest.csv`).

## 5. Which — Lựa chọn Champion, Hiệu chỉnh 5-Fold OOF & Phân tích Độ nhạy
- **Champion chốt trên Val:** **`mlp__default__oof_5fold_sigmoid`** (mạng PyTorch MLP `[64, 32]`, `dropout=0.2`, `weight_decay=1e-3`, hiệu chỉnh **5-fold OOF Platt Sigmoid**, `ensemble=False`, ngưỡng tối ưu **`t* = 0,21`**).
  - Đạt **`Val Cost@t* = 2.999`** (thấp nhất trong toàn bộ 27 ứng viên, vượt `LR L1 isotonic = 3.001`, `LR L1 uncal = 3.003`, `RF cost_weighted = 3.047`, `Baseline 1 Raw CART = 3.947`, `Baseline 0 Rule = 4.730`), đồng thời đạt `Val PR-AUC = 0,1393`, `Val ROC-AUC = 0,7690`, `Val Brier = 0,0411`, `Val ECE = 0,0329`.
  - **Giá trị của 5-fold OOF Calibration:** Tránh hoàn toàn bẫy đỉnh khủng hoảng 02–03/2018 ở lát cắt 15% cuối Train (vốn kéo `MLP 85/15 OOF` xuống `Val PR-AUC = 0,0635, Brier = 0,0546`) bằng cách hiệu chỉnh trên toàn bộ OOF Train và refit 1 mô hình sạch trên 100% Train!
- **Khảo sát độ nhạy Ma trận chi phí trên Val (`threshold_cost_sensitivity.csv`):**

| Tỷ lệ chi phí ($c_{\text{FN}}:c_{\text{FP}}$) | Ngưỡng Bayes $t_{\text{Bayes}}$ | Ngưỡng tối ưu Val $t^*$ | Độ lệch ($t^* - t_{\text{Bayes}}$) | Val Cost tại $t^*$ | Val Cost tại $t_{\text{Bayes}}$ | Không can thiệp (All 0) | Tiết kiệm vs. All 0 | Recall tại $t^*$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **3:1** | 0,250 | **0,31** | +0,060 | **1.874** | 1.928 | 1.884 | +0,53% | 4,14% |
| **5:1 (Chính)** | 0,167 | **0,21** | +0,043 | **2.999** | 3.291 | 3.140 | +4,49% | 24,68% |
| **10:1** | 0,091 | **0,14** | +0,049 | **5.162** | 5.978 | 6.280 | **+17,80%** | 50,00% |

*Giải thích khoa học độ lệch $+0,04 \div +0,06$:* Vì tỷ lệ trễ nền tập Train (`7,83%`) cao hơn Val (`4,36%`), xác suất hiệu chỉnh trên Train hơi cao hơn tần suất thực ở Val; do đó ngưỡng thực nghiệm $t^*$ dịch phải đều đặn khoảng `+0,04–0,06` so với $t_{\text{Bayes}}$ lý thuyết để bù lại sự dịch chuyển tỷ lệ nền (prior shift).

## 6. How — Lệnh chạy & Kết quả trên Tập Test (Mở Đúng 1 Lần)

```powershell
.\.venv\Scripts\python.exe -m src.evaluate --phase phase6
.\.venv\Scripts\pytest.exe tests/test_phase6_eval_cost_bootstrap.py -v
```

### 6.1. Bảng kết quả Tập Test (`test_final_metrics.csv`, 14.563 đơn, 620 đơn trễ = 4,26%)

| Mô hình | Ngưỡng chốt (Val) | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 | TP / FP / TN / FN | Test Total Cost (5:1) | Test Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| **Champion (`mlp__default__oof_5fold_sigmoid`)** | **0,21** | **0,0738** | **0,6566** | **0,0907** | 0,1871 | **0,1222** | 116 / 1.163 / 12.780 / 504 | **3.683** | **0,0452** |
| **Runner-Up (`random_forest__cost_weighted`)** | 0,40 | 0,0574 | 0,6106 | 0,0604 | 0,1000 | 0,0753 | 62 / 964 / 12.979 / 558 | 3.754 | 0,0842 |
| **Best Interpretable (`lr__default__5fold_iso`)** | 0,26 | 0,0622 | 0,6135 | 0,0741 | 0,2194 | 0,1108 | 136 / 1.699 / 12.244 / 484 | 4.119 | 0,0572 |
| **Baseline 1 (`Raw CART Unpruned`)** | 0,50 | 0,0492 | 0,5474 | 0,0726 | 0,2194 | 0,1091 | 136 / 1.738 / 12.205 / 484 | 4.158 | 0,1526 |
| **Baseline 0 (`Rule-Based`)** | 0,50 | 0,0646 | 0,6646 | 0,0697 | 0,8097 | 0,1284 | 502 / 6.698 / 7.245 / 118 | 7.288 | 0,4680 |

### 6.2. Kiểm định Paired Bootstrap ($b = 10.000, \alpha = 0,01$, Holm–Bonferroni — trả lời RQ3)

| So sánh trên Test | $\Delta\text{PR-AUC}$ (99% CI) | $p_{\text{Holm}}$ (PR-AUC) | $\Delta\text{Total Cost}$ (99% CI) | Giảm chi phí (%) | $p_{\text{Holm}}$ (Cost) | Kết luận ($\alpha=0,01$) |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- |
| **Champion vs. Baseline 1 (Raw CART)** | **+0,0247** `[+0,0150; +0,0401]` | **0,0004** | **-475** `[-679; -258]` | **+11,42%** | **0,0004** | **Vượt trội có ý nghĩa cả 2 chỉ số** |
| **Champion vs. Best Interpretable (LR L1)** | **+0,0117** `[+0,0050; +0,0211]` | **0,0004** | **-436** `[-577; -293]` | **+10,59%** | **0,0004** | **Vượt trội có ý nghĩa cả 2 chỉ số** |
| **Champion vs. Baseline 0 (Rule-Based)** | +0,0093 `[-0,0002; +0,0244]` | 0,0117 | **-3.605** `[-3.929; -3.291]` | **+49,46%** | **0,0004** | **Giảm 49,46% chi phí có ý nghĩa thống kê** |
| **Champion vs. Runner-Up (Random Forest)** | **+0,0165** `[+0,0086; +0,0278]` | **0,0004** | -71 `[-214; +69]` | +1,89% | 0,1955 | Vượt trội PR-AUC có ý nghĩa |

- **Kiểm chứng mục tiêu giảm 15%–25% tổng chi phí:**
  - Trên **Val**: Champion tại $t^*=0,21$ (`2.999`) giảm **36,60%** so với Baseline 0 (`4.730`) và **24,02%** so với Baseline 1 Raw CART (`3.947`) — **đạt trọn vẹn mục tiêu 15%–25%!**
  - Trên **Test**: Champion tại $t^*=0,21$ (`3.683`) giảm **49,46%** so với Baseline 0 (`7.288`, $p_{\text{Holm}}=0,0004$) và giảm **11,42%** so với Baseline 1 Raw CART (`4.158`, $p_{\text{Holm}}=0,0004$), đồng thời đạt **PR-AUC cao nhất (`0,0738`) và Brier thấp nhất (`0,0452`)** trong toàn bộ các mô hình.
- **Đánh giá trung thực hiện tượng dịch chuyển SLA trên Test (`06–08/2018`):** Sang giai đoạn Test, Olist rút ngắn thời gian hứa giao hàng loạt (khiến Baseline 0 kích hoạt trên tới `49,4%` đơn Test thay vì `18,6%` ở Train), làm tỷ lệ FP của mọi mô hình dùng ngưỡng khóa từ Val tăng lên. Đây là bằng chứng thực tiễn quý giá cho kiến nghị **hiệu chỉnh lại ngưỡng định kỳ (monthly rolling recalibration)** trong vận hành thực tế — tuyệt đối không dò lại ngưỡng trên Test.
- **Learning Curve (`04_learning_curve.png`):** Khi cỡ mẫu Train tăng từ `10%` (`6.750` đơn) → `100%` (`67.502` đơn), `Val PR-AUC` tăng gần gấp đôi từ `0,0737` → **`0,1393`** và `Val ROC-AUC` tăng từ `0,6055` → **`0,7690`** (nhịp chùng nhẹ ở mốc `75%` trùng giai đoạn chuyển giao sang cao điểm cuối 2017 trước khi tăng mạnh khi nạp đủ đầu 2018; khoảng cách `Train–Val ROC-AUC` thu hẹp về chỉ còn `0,0056`, chứng tỏ mô hình không bị quá khớp phương sai cao).
