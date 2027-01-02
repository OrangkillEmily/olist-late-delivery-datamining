# So sánh Tổng thể Các Họ Mô hình (Model Comparison — Phase 4 → Phase 6)

> **Run_IDs đối chiếu:** Phase 4 (`20270102_105427_891015`), Phase 5 (`20270102_123730_0a60a3`), Phase 6 (`20270102_141934_c6d62d`).

---

## 1. What — Tài liệu này tổng hợp so sánh gì?
Đối chiếu xuyên suốt **7 đại diện mô hình** (2 Baseline Phase 4 + 5 họ mô hình Chương 4 sau tinh chỉnh & hiệu chỉnh xác suất) trên cả 3 khía cạnh: **(1) Hiệu năng xếp hạng (PR-AUC, ROC-AUC)**, **(2) Độ tin cậy xác suất (Brier Score, ECE)** và **(3) Hiệu quả chi phí nghiệp vụ (`5 × FN + 1 × FP`)** ở ngưỡng mặc định `0,5` lẫn ngưỡng tối ưu $t^*$ trên Val và Test.

## 2. Why — Tại sao phải đối chiếu đa tiêu chí thay vì chỉ nhìn Accuracy/F1?
Với tỷ lệ giao trễ chỉ `4,26%–7,83%`, Accuracy luôn $\ge 92\%$ ngay cả khi mô hình bỏ sót 100% đơn trễ. Hơn nữa, một mô hình có PR-AUC cao trên Val ở ngưỡng `0,5` (`Logistic Regression default`) chưa chắc tổng quát hóa tốt bằng mô hình phi tuyến hiệu chỉnh mượt (`PyTorch MLP 5-fold OOF Sigmoid`) khi chuyển sang tập Test có dịch chuyển phân phối SLA.

## 3. Where — Dữ liệu đối chiếu lấy từ đâu?
Trích xuất 100% từ `reports/metrics/baselines_val.csv`, `val_model_comparison.csv`, `val_champion_selection.csv`, `test_final_metrics.csv`, `bootstrap_pvalues.csv` và `reports/model_summary/model_summary.{md,csv,json}`.

## 4. When — Dùng bảng so sánh này ở đâu?
Dùng trực tiếp cho **Chương 4 (Thực nghiệm & So sánh mô hình)** trong Báo cáo tổng kết Rubric A5.1 và Slide thuyết trình bảo vệ (trả lời RQ2 và RQ3).

## 5. Which — Bảng đối chiếu toàn diện Val (tối ưu $t^*$) & Test (mở 1 lần)

### 5.1. So sánh đại diện tốt nhất từng họ trên tập Val (14.405 đơn, 628 trễ, No-Action = 3.140)

| Họ mô hình | Phiên bản tốt nhất trên Val | $t^*$ (Val) | Val PR-AUC | Val ROC-AUC | Val Brier | Val ECE | Val Cost ($t^*$) | Val Cost ($t=0,5$) | Val F1 ($t^*$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch MLP (Champion)** | `default + oof_5fold_sigmoid` | **0,21** | 0,1393 | 0,7690 | 0,0411 | 0,0329 | **2.999** | 3.140 | 0,2188 |
| **Logistic Regression** | `default (L1, C=0.1) + 5fold_iso` | 0,26 | **0,1422** *(uncal: 0,1463)* | **0,7721** | 0,0430 | 0,0505 | 3.001 | 3.133 | **0,2199** |
| **Random Forest** | `cost_weighted + uncal` *(5fold_sig)* | 0,40 *(0,16)* | 0,1301 | 0,7519 | 0,0678 *(**0,0401**)* | 0,1601 *(**0,0137**)* | 3.047 *(3.053)* | 3.085 | 0,1833 *(0,1896)* |
| **Decision Tree (Pruned)** | `smotenc (d=6, leaf=30) + 5fold_sig` | 0,16 | 0,0867 | 0,6407 | 0,0412 | 0,0210 | 3.062 | 3.140 | 0,1848 |
| **Naive Bayes** | `default (vs=0.1) + 5fold_sig` | 0,20 | 0,0965 | 0,6791 | 0,0423 | 0,0353 | 3.122 | 3.140 | 0,0271 |
| **Baseline 1 (Raw CART)** | `default (depth=37, 5.315 lá)` | 0,50 | 0,0456 | 0,5174 | 0,1207 | 0,1207 | 3.947 | 3.947 | 0,0804 |
| **Baseline 0 (Rule-Based)** | `P90 km/day OR P10 promised_days` | 0,50 | 0,0625 | 0,6150 | 0,2320 | 0,2320 | 4.730 | 4.730 | 0,1440 |

### 5.2. Tổng kết đối chứng trên Tập Test (14.563 đơn, 620 trễ) & Ý nghĩa thống kê (Holm–Bonferroni)
- **Thắng lợi rõ ràng về tính tổng quát hóa của PyTorch MLP (`oof_5fold_sigmoid`):** Trên Val, `MLP` và `Logistic Regression` bám sát nhau (`Cost 2.999 vs 3.001`), nhưng khi chuyển sang tập **Test** (có dịch chuyển mạnh chính sách SLA sau tháng 06/2018), **PyTorch MLP giữ phong độ vượt trội hơn hẳn**:
  - `Test PR-AUC = 0,0738` cao hơn **+0,0247** so với Raw CART ($p_{\text{Holm}}=0,0004$), **+0,0117** so với Logistic Regression ($p_{\text{Holm}}=0,0004$), và **+0,0165** so với Random Forest ($p_{\text{Holm}}=0,0004$).
  - `Test Total Cost = 3.683` thấp nhất toàn bảng — giảm **49,46%** so với Baseline 0 (`7.288`, $p_{\text{Holm}}=0,0004$), giảm **11,42%** so với Raw CART (`4.158`, $p_{\text{Holm}}=0,0004$), và giảm **10,59%** so với Logistic Regression (`4.119`, $p_{\text{Holm}}=0,0004$).
  - `Test Brier = 0,0452` và `Test ECE = 0,0472` — **xác suất đáng tin cậy nhất** trên dữ liệu tương lai.

## 6. How — Đánh đổi giữa Hiệu năng & Diễn giải (Trade-off Recommendation)
- **Triển khai vận hành (Production & Demo Streamlit Phase 8):** Dùng **Champion `mlp__default__oof_5fold_sigmoid`** (`45,5 KB`, inference siêu nhanh vài mili-giây, xác suất hiệu chỉnh tốt nhất và chịu dịch chuyển phân phối tốt nhất trên Test) kết hợp giải thích cục bộ bằng **SHAP** ở Phase 7.
- **Báo cáo chiến lược cho lãnh đạo vận hành:** Dùng song hành **Top 15 Log-Odds của Logistic Regression L1** và **luật cây 3 tầng đầu của Decision Tree đã tỉa** để giải thích trực diện nguyên nhân gốc rễ.
