# BÁO CÁO TỔNG HỢP HỒ SƠ THỐNG KÊ TOÀN BỘ MÔ HÌNH (MASTER MODEL SUMMARY)

- **Run IDs**: Phase 5 = `20270102_123730_0a60a3` | Phase 6 = `20270102_141934_c6d62d` | Phase 7 = `20270102_145251_309f6d` | **Thời điểm kết xuất**: `2027-01-02T15:27:01`
- **Thư mục chuẩn hóa**: `reports/model_summary/model_summary.{md,csv,json}` (kèm bản lưu trữ theo phiên tại `reports/model_summary/runs/`)
- **Thiết bị tính toán**: `cuda (NVIDIA GeForce RTX 3050 6GB Laptop GPU)`
- **Tổng số thực thể mô hình được thống kê**: **27 thực thể** (`2` Phase 4 Baselines + `15` Phase 5 Models [5 họ × 3 chiến lược] + `10` bản OOF Calibrated 85/15)
- **Số cấu hình đã duyệt trên 5-Fold TimeSeriesSplit CV (Train)**: `78` cấu hình

---

## 1. Thông tin Phiên Thực nghiệm & Bộ dữ liệu (Provenance & Dataset Info)

| Tập dữ liệu | Số đơn hợp lệ | Tỷ trọng | Số đơn trễ (`is_late=1`) | Tỷ lệ trễ | Trạng thái sử dụng |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **TRAIN** | 67,502 | 69.97% | 5,286 | 7.83% | Dùng cho 5-Fold TimeSeriesSplit CV, fit mô hình & OOF Calibration |
| **VAL** | 14,405 | 14.93% | 628 | 4.36% | Dùng so sánh mô hình, chọn Champion & tối ưu ngưỡng chi phí $t^*$ |
| **TEST** | 14,563 | 15.10% | 620 | 4.26% | Đã mở **đúng 1 lần duy nhất** ở Phase 6 (ngưỡng $t^*$ khóa từ Val) & kiểm toán Phase 7 |

## 2. Bảng So sánh Tổng hợp Toàn bộ Thực thể Mô hình (Master Comparison Table)

> Mọi chỉ số đánh giá phân lớp ngưỡng cứng (`Precision`, `Recall`, `F1`, `Total Cost = 5 × FN + 1 × FP`) được đo đồng bộ tại ngưỡng mặc định `t = 0.5` trên tập **Val (14.405 đơn, 628 đơn trễ; mốc không can thiệp All-0 = 3.140)**.

| Hạng | Giai đoạn | Họ mô hình | Chiến lược | Hiệu chỉnh | CV PR-AUC (mean±std) | Val PR-AUC | Val ROC-AUC | Val F1 | Val Cost@0.5 | Val Brier | Val ECE |
| ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `phase5_modeling` | **logistic_regression** | `default` | `uncalibrated` | 0.1606 ± 0.0778 | **0.1463** | 0.7721 | 0.0095 | 3,128 | 0.0425 | 0.0490 |
| 2 | `phase5_modeling` | **logistic_regression** | `cost_weighted` | `uncalibrated` | 0.1596 ± 0.0760 | **0.1410** | 0.7675 | 0.2225 | 3,415 | 0.1218 | 0.2585 |
| 3 | `phase5_modeling` | **mlp** | `default` | `uncalibrated` | 0.1282 ± 0.0600 | **0.1393** | 0.7690 | 0.0000 | 3,140 | 0.0414 | 0.0365 |
| 4 | `phase5_modeling` | **mlp** | `cost_weighted` | `uncalibrated` | 0.1296 ± 0.0677 | **0.1343** | 0.7684 | 0.2327 | 3,163 | 0.0986 | 0.2066 |
| 5 | `phase5_modeling` | **random_forest** | `cost_weighted` | `uncalibrated` | 0.1559 ± 0.0915 | **0.1301** | 0.7519 | 0.0984 | 3,085 | 0.0678 | 0.1601 |
| 6 | `phase5_modeling` | **random_forest** | `default` | `uncalibrated` | 0.1519 ± 0.0863 | **0.1292** | 0.7361 | 0.0000 | 3,140 | 0.0406 | 0.0259 |
| 7 | `phase5_calibrated` | **logistic_regression** | `default` | `oof_85_15_sigmoid` | — | **0.1291** | 0.7579 | 0.0298 | 3,124 | 0.0495 | 0.0861 |
| 8 | `phase5_modeling` | **logistic_regression** | `smotenc` | `uncalibrated` | 0.1524 ± 0.0791 | **0.1243** | 0.7469 | 0.1518 | 5,711 | 0.2218 | 0.3842 |
| 9 | `phase5_calibrated` | **logistic_regression** | `default` | `oof_85_15_isotonic` | — | **0.1229** | 0.7568 | 0.0000 | 3,143 | 0.0497 | 0.0848 |
| 10 | `phase5_modeling` | **random_forest** | `smotenc` | `uncalibrated` | 0.1400 ± 0.0861 | **0.1090** | 0.7283 | 0.1725 | 3,127 | 0.1010 | 0.2348 |
| 11 | `phase5_calibrated` | **random_forest** | `cost_weighted` | `oof_85_15_sigmoid` | — | **0.1076** | 0.7164 | 0.0124 | 3,132 | 0.0462 | 0.0636 |
| 12 | `phase5_modeling` | **mlp** | `smotenc` | `uncalibrated` | 0.1298 ± 0.0784 | **0.1044** | 0.7175 | 0.1714 | 3,538 | 0.0897 | 0.1314 |
| 13 | `phase5_calibrated` | **random_forest** | `cost_weighted` | `oof_85_15_isotonic` | — | **0.1008** | 0.7149 | 0.0000 | 3,140 | 0.0468 | 0.0627 |
| 14 | `phase5_modeling` | **naive_bayes** | `default` | `uncalibrated` | 0.1358 ± 0.0775 | **0.0965** | 0.6791 | 0.1485 | 4,753 | 0.1563 | 0.2308 |
| 14 | `phase5_modeling` | **naive_bayes** | `cost_weighted` | `uncalibrated` | 0.1358 ± 0.0775 | **0.0965** | 0.6791 | 0.1192 | 7,512 | 0.3372 | 0.4401 |
| 16 | `phase5_modeling` | **naive_bayes** | `smotenc` | `uncalibrated` | 0.1427 ± 0.0855 | **0.0960** | 0.6806 | 0.0998 | 9,760 | 0.5008 | 0.5878 |
| 17 | `phase5_calibrated` | **naive_bayes** | `default` | `oof_85_15_sigmoid` | — | **0.0897** | 0.6729 | 0.0000 | 3,140 | 0.0536 | 0.0974 |
| 18 | `phase5_calibrated` | **naive_bayes** | `default` | `oof_85_15_isotonic` | — | **0.0869** | 0.6733 | 0.0000 | 3,141 | 0.0544 | 0.0964 |
| 19 | `phase5_modeling` | **decision_tree** | `smotenc` | `uncalibrated` | 0.1064 ± 0.0761 | **0.0867** | 0.6407 | 0.1848 | 3,062 | 0.1062 | 0.2287 |
| 20 | `phase5_modeling` | **decision_tree** | `cost_weighted` | `uncalibrated` | 0.1241 ± 0.0731 | **0.0850** | 0.6669 | 0.0844 | 3,237 | 0.0657 | 0.1295 |
| 21 | `phase5_modeling` | **decision_tree** | `default` | `uncalibrated` | 0.1218 ± 0.0705 | **0.0827** | 0.6770 | 0.0000 | 3,140 | 0.0430 | 0.0150 |
| 22 | `phase5_calibrated` | **decision_tree** | `smotenc` | `oof_85_15_sigmoid` | — | **0.0794** | 0.6135 | 0.0000 | 3,140 | 0.0513 | 0.1002 |
| 23 | `phase5_calibrated` | **decision_tree** | `smotenc` | `oof_85_15_isotonic` | — | **0.0735** | 0.6195 | 0.0000 | 3,140 | 0.0508 | 0.0975 |
| 24 | `phase5_calibrated` | **mlp** | `default` | `oof_85_15_sigmoid` | — | **0.0635** | 0.6099 | 0.0000 | 3,140 | 0.0546 | 0.1053 |
| 25 | `phase4_baseline` | **rule_baseline** | `default` | `none` | — | **0.0625** | 0.6150 | 0.1440 | 4,730 | — | — |
| 26 | `phase5_calibrated` | **mlp** | `default` | `oof_85_15_isotonic` | — | **0.0611** | 0.6077 | 0.0000 | 3,145 | 0.0549 | 0.1047 |
| 27 | `phase4_baseline` | **decision_tree_raw** | `default` | `none` | — | **0.0456** | 0.5174 | 0.0804 | 3,947 | — | — |

## 3. Diễn giải Đa Tiêu chí Tự động (Multi-Criteria Leaders)

- **Tiêu chí 1 — Cao nhất về Val PR-AUC (Chỉ số chính):** **logistic_regression (`default`)** — `Val PR-AUC = 0.1463`, `Val ROC-AUC = 0.7721` (gấp **3.21×** Raw CART và **2.34×** Rule Baseline).
- **Tiêu chí 2 — Cao nhất về Val ROC-AUC:** **logistic_regression (`default`)** — `ROC-AUC = 0.7721`.
- **Tiêu chí 3 — Cao nhất về Val F1 tại ngưỡng `t = 0.5`:** **mlp (`cost_weighted`)** — `F1 = 0.2327` (`Precision = 0.1642`, `Recall = 0.3997`).
- **Tiêu chí 4 — Chi phí thấp nhất tại ngưỡng mặc định `t = 0.5`:** **decision_tree (`smotenc`)** — `Total Cost = 3,062` (giảm so với mốc không can thiệp `3.140` ngay cả khi chưa tối ưu ngưỡng ở Phase 6).
- **Tiêu chí 5 — Ổn định & mạnh nhất trên 5-Fold Train CV:** **logistic_regression (`default`)** — `CV PR-AUC = 0.1606 ± 0.0778`.
- **Tiêu chí 6 — Xác suất hiệu chỉnh tốt nhất (Brier Score thấp nhất trên Val):** **random_forest (`default / uncalibrated`)** — `Brier = 0.0406`, `ECE = 0.0259`.
- **Phát hiện quan trọng về OOF Calibration 85/15:** 15% cuối của Train rơi đúng giai đoạn khủng hoảng trễ giao **02–03/2018 (13,6%–19,2%)**, trong khi Val (`04–06/2018`) hạ nhiệt về **4,36%**. Vì vậy OOF 85/15 giúp giảm cực mạnh Brier cho các mô hình bị phồng xác suất (`Naive Bayes`, `DT SMOTENC`, `RF cost_weighted`), nhưng đẩy nhẹ xác suất trung bình lên ~13% với `LR default`/`MLP default`. Phase 6 sẽ đối chứng cả Uncalibrated, Temporal 85/15 OOF và 5-Fold OOF Calibration kết hợp quét ngưỡng $t^*$ trên Val để chọn Champion tối ưu tuyệt đối.

---

## 4. Hồ sơ Thống kê Chi tiết Từng Họ Mô hình (Individual Statistical Model Cards)

### 4.1. Baseline 0 — Rule-Based Heuristic
```text
Baseline 0: Rule-Based Logistics Heuristic Model Card
==================================================================================
Run ID: 20270102_134708_f54d46 | Phase: Phase 4 Baseline | Strategy: default
Rule  : IF (km_per_promised_day > 49.02 [P90]) OR (promised_days < 15.00 [P10]) THEN is_late=1 ELSE 0
Thresholds (Train-only): km_per_promised_day > 49.0155 (P90) | promised_days < 15.0 (P10)
----------------------------------------------------------------------------------
Train Trigger Rate : 18.60% (12,553/67,502) | Late Rate Triggered=10.52% vs. Non-Triggered=7.22%
Val Trigger Rate   : 22.74% (3,276/14,405) | Late Rate Triggered=8.58% vs. Non-Triggered=3.12%
----------------------------------------------------------------------------------
VAL METRICS (t=0.5): PR-AUC=0.0625 | ROC-AUC=0.6150 | Precision=0.0858 | Recall=0.4475 | F1=0.1440
CONFUSION & COST   : TP=281 | FP=2,995 | TN=10,782 | FN=347 | Total Cost (5xFN+FP)=4,730
==================================================================================
```

### 4.2. Decision Tree (CART — Raw → Pre-Pruning → Post-Pruning `ccp_alpha`)
```text
Decision Tree (CART) — Overfitting Control & Pruning Model Card
==================================================================================
Run ID: 20270102_123730_0a60a3 | Family: decision_tree | Criteria Audited: Gini vs. Entropy
----------------------------------------------------------------------------------
1. 3-STAGE PRUNING PROGRESSION (Raw CART -> Pre-Pruned -> Post-Pruned ccp_alpha):
Stage                      Crit     Depth  Leaves    Tr_PR   Val_PR  Val_ROC  ccp_alpha
----------------------------------------------------------------------------------
1_raw_unpruned_cart        gini        37    5315   1.0000   0.0456   0.5174        0.0
2_pre_pruned_cart          gini         6      59   0.2342   0.0904   0.7035        0.0
3_post_pruned_ccp_alpha    gini        14     102   0.3104   0.0945   0.6750   5.92e-05
----------------------------------------------------------------------------------
2. 5-FOLD CV & VAL PERFORMANCE ACROSS 3 IMBALANCE STRATEGIES (t=0.5):
Strategy           CV PR-AUC (mean±std)   Val PR  Val ROC   Val F1  Cost@0.5    Brier
----------------------------------------------------------------------------------
smotenc                 0.1064 ± 0.0761   0.0867   0.6407   0.1848     3,062   0.1062
cost_weighted           0.1241 ± 0.0731   0.0850   0.6669   0.0844     3,237   0.0657
default                 0.1218 ± 0.0705   0.0827   0.6770   0.0000     3,140   0.0430
----------------------------------------------------------------------------------
3. OOF CALIBRATION (85/15 Train) ON TOP DT STRATEGY:
   [uncalibrated] Val Brier=0.1062 | ECE=0.2287 | Val PR-AUC=0.0867 | Mean Pred=0.2723
   [sigmoid     ] Val Brier=0.0513 | ECE=0.1002 | Val PR-AUC=0.0794 | Mean Pred=0.1438
   [isotonic    ] Val Brier=0.0508 | ECE=0.0975 | Val PR-AUC=0.0735 | Mean Pred=0.1411
----------------------------------------------------------------------------------
4. LAYER-1 EXPLAINABILITY — PRUNED CART TOP-3-LEVEL IF-THEN RULES (Train 5:1):
   |--- customer_state <= 0.375
   |   |--- purchase_month <= -0.658
   |   |   |--- purchase_month <= -1.190
   |   |   |   |--- class: 0
   |   |   |--- purchase_month >  -1.190
   |   |   |   |--- class: 1
   |   |--- purchase_month >  -0.658
   |   |   |--- purchase_month <= 1.205
   |   |   |   |--- class: 0
   |   |   |--- purchase_month >  1.205
   |   |   |   |--- class: 0
   |--- customer_state >  0.375
   |   |--- promised_days <= -0.281
   |   |   |--- km_per_promised_day <= -0.693
   |   |   |   |--- class: 0
   |   |   |--- km_per_promised_day >  -0.693
   |   |   |   |--- class: 0
   |   |--- promised_days >  -0.281
   |   |   |--- total_price <= 2.076
   |   |   |   |--- class: 0
   |   |   |--- total_price >  2.076
   |   |   |   |--- class: 0
==================================================================================
```

### 4.3. Gaussian Naive Bayes (Sample-Weight 5:1 & Collinearity Ablation)
```text
Gaussian Naive Bayes — Collinearity & Sample-Weight Model Card
==================================================================================
Run ID: 20270102_123730_0a60a3 | Family: naive_bayes | Cost Mechanism: sample_weight=5.0
----------------------------------------------------------------------------------
1. 5-FOLD CV & VAL PERFORMANCE ACROSS 3 IMBALANCE STRATEGIES (t=0.5):
Strategy           CV PR-AUC (mean±std)   Val PR  Val ROC   Val F1  Cost@0.5    Brier
----------------------------------------------------------------------------------
default                 0.1358 ± 0.0775   0.0965   0.6791   0.1485     4,753   0.1563
cost_weighted           0.1358 ± 0.0775   0.0965   0.6791   0.1192     7,512   0.3372
smotenc                 0.1427 ± 0.0855   0.0960   0.6806   0.0998     9,760   0.5008
----------------------------------------------------------------------------------
2. CONDITIONAL INDEPENDENCE & CORRELATION ABLATION (Train Spearman):
   spearman_distance_km__vs__total_freight         : +0.5844
   spearman_distance_km__vs__km_per_promised_day   : +0.9641
   spearman_total_freight__vs__freight_per_km      : -0.2320
   spearman_total_price__vs__total_freight         : +0.4799
   Full (64 feats) Val PR-AUC=0.0779 vs. Reduced (61 feats) Val PR-AUC=0.0746 (Delta=-0.0033, var_smoothing=1e-09)
----------------------------------------------------------------------------------
3. OOF CALIBRATION (85/15 Train) ON TOP NB STRATEGY:
   [uncalibrated] Val Brier=0.1563 | ECE=0.2308 | Val PR-AUC=0.0965 | Mean Pred=0.2744
   [sigmoid     ] Val Brier=0.0536 | ECE=0.0974 | Val PR-AUC=0.0897 | Mean Pred=0.1410
   [isotonic    ] Val Brier=0.0544 | ECE=0.0964 | Val PR-AUC=0.0869 | Mean Pred=0.1400
==================================================================================
```

### 4.4. Logistic Regression (L1/L2 Regularization & Top 20 Log-Odds)
```text
Regularized Logistic Regression (L1/L2) — Log-Odds Interpretability Model Card
==================================================================================
Run ID: 20270102_123730_0a60a3 | Family: logistic_regression | Active Non-Zero Features: 37/64 (L1 zeroed: 27)
----------------------------------------------------------------------------------
1. 5-FOLD CV & VAL PERFORMANCE ACROSS 3 IMBALANCE STRATEGIES (t=0.5):
Strategy           CV PR-AUC (mean±std)   Val PR  Val ROC   Val F1  Cost@0.5    Brier
----------------------------------------------------------------------------------
default                 0.1606 ± 0.0778   0.1463   0.7721   0.0095     3,128   0.0425
cost_weighted           0.1596 ± 0.0760   0.1410   0.7675   0.2225     3,415   0.1218
smotenc                 0.1524 ± 0.0791   0.1243   0.7469   0.1518     5,711   0.2218
----------------------------------------------------------------------------------
2. TOP 20 LOG-ODDS COEFFICIENTS & ODDS RATIOS (Best Val LR Model):
Rank Feature                              Log-Odds  OddsRatio Direction           
----------------------------------------------------------------------------------
   1 is_same_state                         -0.6729     0.5102 decreases_late_risk 
   2 promised_days                         -0.6375     0.5286 decreases_late_risk 
   3 customer_region_central_west          -0.5505     0.5766 decreases_late_risk 
   4 product_category_cool_stuff           -0.3964     0.6728 decreases_late_risk 
   5 customer_region_south                 -0.3904     0.6768 decreases_late_risk 
   6 km_per_promised_day                   +0.3374     1.4013 increases_late_risk 
   7 customer_state                        -0.2534     0.7762 decreases_late_risk 
   8 total_freight                         +0.2300     1.2586 increases_late_risk 
   9 seller_past_late_rate                 +0.2072     1.2302 increases_late_risk 
  10 n_items                               -0.1772     0.8376 decreases_late_risk 
  11 n_sellers                             -0.1694     0.8442 decreases_late_risk 
  12 seller_state                          +0.1660     1.1806 increases_late_risk 
  13 seller_past_orders                    +0.1510     1.1629 increases_late_risk 
  14 purchase_month                        -0.1352     0.8735 decreases_late_risk 
  15 product_category_baby                 +0.1309     1.1398 increases_late_risk 
  16 product_category_other                -0.1270     0.8807 decreases_late_risk 
  17 product_category_garden_tools         -0.1076     0.8980 decreases_late_risk 
  18 product_category_bed_bath_table       +0.1057     1.1115 increases_late_risk 
  19 product_category_pet_shop             -0.0953     0.9091 decreases_late_risk 
  20 payment_type_credit_card              +0.0949     1.0996 increases_late_risk 
----------------------------------------------------------------------------------
3. OOF CALIBRATION (85/15 Train) ON TOP LR STRATEGY:
   [uncalibrated] Val Brier=0.0425 | ECE=0.0490 | Val PR-AUC=0.1463 | Mean Pred=0.0925
   [sigmoid     ] Val Brier=0.0495 | ECE=0.0861 | Val PR-AUC=0.1291 | Mean Pred=0.1297
   [isotonic    ] Val Brier=0.0497 | ECE=0.0848 | Val PR-AUC=0.1229 | Mean Pred=0.1284
==================================================================================
```

### 4.5. PyTorch MLP (6-Step Pure PyTorch DNN — Tensor Anatomy & Epoch History)
```text
PyTorch MLP (6-Step Pure PyTorch DNN) — Convergence & Tensor Anatomy Card
==================================================================================
Run ID: 20270102_123730_0a60a3 | Best Strategy: default | Architecture: Input -> 64 -> 32 -> 1
Hyperparams: dropout=0.2 | BatchNorm1d=True | lr=0.001 | wd=0.001 | pos_weight=1.0
Parameters : Trainable=6,465 | Buffers=194 | Best Epoch=17 / 24 | Best Internal-Val Loss=0.379504
----------------------------------------------------------------------------------
1. 5-FOLD CV & VAL PERFORMANCE ACROSS 3 IMBALANCE STRATEGIES (t=0.5):
Strategy           CV PR-AUC (mean±std)   Val PR  Val ROC   Val F1  Cost@0.5    Brier
----------------------------------------------------------------------------------
default                 0.1282 ± 0.0600   0.1393   0.7690   0.0000     3,140   0.0414
cost_weighted           0.1296 ± 0.0677   0.1343   0.7684   0.2327     3,163   0.0986
smotenc                 0.1298 ± 0.0784   0.1044   0.7175   0.1714     3,538   0.0897
----------------------------------------------------------------------------------
2. LAYER-BY-LAYER TENSOR PARAMETER ANATOMY (Extracted from mlp_best_weights.pth):
Layer / Tensor Name              Shape           Params      Mean       Std   L2 Norm
----------------------------------------------------------------------------------
feature_extractor.0.weight       (64, 64)         4,096  +0.00032   0.04600    2.9444
feature_extractor.0.bias         (64,)               64  +0.00000   0.00002    0.0001
feature_extractor.1.weight       (64,)               64  +0.23868   0.07011    1.9901
feature_extractor.1.bias         (64,)               64  -0.07215   0.06283    0.7654
feature_extractor.1.running_mean (64,)               64  +0.00123   0.04813    0.3852
feature_extractor.1.running_var  (64,)               64  +0.08175   0.03424    0.7090
feature_extractor.1.num_batches_tracked ()                   1 +3825.00000   0.00000 3825.0000
feature_extractor.4.weight       (32, 64)         2,048  -0.00593   0.04836    2.2047
feature_extractor.4.bias         (32,)               32  -0.00001   0.00005    0.0003
feature_extractor.5.weight       (32,)               32  +0.43035   0.14026    2.5605
feature_extractor.5.bias         (32,)               32  +0.13336   0.18548    1.2923
feature_extractor.5.running_mean (32,)               32  -0.02660   0.05264    0.3336
feature_extractor.5.running_var  (32,)               32  +0.00630   0.00525    0.0464
feature_extractor.5.num_batches_tracked ()                   1 +3825.00000   0.00000 3825.0000
output_head.weight               (1, 32)             32  -0.20393   0.17245    1.5108
output_head.bias                 (1,)                 1  -0.53641   0.00000    0.5364
----------------------------------------------------------------------------------
3. EPOCH-BY-EPOCH TRAINING & INTERNAL-VAL CONVERGENCE HISTORY:
Epoch   Train Loss     Val Loss   Val PR-AUC  Val ROC-AUC Status              
----------------------------------------------------------------------------------
    1     0.396878     0.397913       0.2438       0.6684                     
    2     0.253394     0.398817       0.2735       0.7029                     
    3     0.244504     0.396266       0.2831       0.7062                     
    4     0.241490     0.394822       0.2852       0.7056                     
    5     0.238133     0.389850       0.2881       0.7085                     
    6     0.234086     0.398925       0.2791       0.7012                     
    7     0.232701     0.399976       0.2775       0.6952                     
    8     0.230545     0.387075       0.3024       0.7161                     
    9     0.228613     0.397461       0.2973       0.7169                     
   10     0.227272     0.390890       0.3061       0.7183                     
   11     0.226041     0.384427       0.3085       0.7189                     
   12     0.223681     0.388640       0.2972       0.7115                     
   13     0.223602     0.389194       0.2993       0.7120                     
   14     0.222024     0.389585       0.3071       0.7228                     
   15     0.221667     0.379639       0.3170       0.7265                     
   16     0.221413     0.397741       0.2887       0.6982                     
   17     0.220900     0.379504       0.3111       0.7261 <-- Best Checkpoint 
   18     0.221320     0.387230       0.3051       0.7155                     
   19     0.219491     0.384992       0.3014       0.7135                     
   20     0.218739     0.383700       0.3042       0.7183                     
   21     0.219684     0.382710       0.3092       0.7252                     
   22     0.219905     0.385159       0.3032       0.7156                     
   23     0.218034     0.386333       0.2996       0.7125                     
   24     0.217617     0.383785       0.3089       0.7212                     
----------------------------------------------------------------------------------
4. OOF CALIBRATION (85/15 Train) ON TOP MLP STRATEGY:
   [uncalibrated] Val Brier=0.0414 | ECE=0.0365 | Val PR-AUC=0.1393 | Mean Pred=0.0801
   [sigmoid     ] Val Brier=0.0546 | ECE=0.1053 | Val PR-AUC=0.0635 | Mean Pred=0.1489
   [isotonic    ] Val Brier=0.0549 | ECE=0.1047 | Val PR-AUC=0.0611 | Mean Pred=0.1483
==================================================================================
```

### 4.6. Random Forest Ensemble
```text
Random Forest Ensemble — Bagging Variance-Reduction Model Card
==================================================================================
Run ID: 20270102_123730_0a60a3 | Family: random_forest | Top Params: {"max_depth": 14, "max_features": "sqrt", "min_samples_leaf": 10, "n_estimators": 300}
----------------------------------------------------------------------------------
1. 5-FOLD CV & VAL PERFORMANCE ACROSS 3 IMBALANCE STRATEGIES (t=0.5):
Strategy           CV PR-AUC (mean±std)   Val PR  Val ROC   Val F1  Cost@0.5    Brier
----------------------------------------------------------------------------------
cost_weighted           0.1559 ± 0.0915   0.1301   0.7519   0.0984     3,085   0.0678
default                 0.1519 ± 0.0863   0.1292   0.7361   0.0000     3,140   0.0406
smotenc                 0.1400 ± 0.0861   0.1090   0.7283   0.1725     3,127   0.1010
----------------------------------------------------------------------------------
2. OOF CALIBRATION (85/15 Train) ON TOP RF STRATEGY:
   [uncalibrated] Val Brier=0.0678 | ECE=0.1601 | Val PR-AUC=0.1301 | Mean Pred=0.2037
   [sigmoid     ] Val Brier=0.0462 | ECE=0.0636 | Val PR-AUC=0.1076 | Mean Pred=0.1072
   [isotonic    ] Val Brier=0.0468 | ECE=0.0627 | Val PR-AUC=0.1008 | Mean Pred=0.1063
==================================================================================
```

---

## 5. Kiểm định Thống kê Chuyên biệt cho Phân lớp Nhị phân (Val Diagnostics)

> Khác với chuỗi thời gian liên tục (`Ljung-Box`, `Jarque-Bera`, `Durbin-Watson`), bài toán phân lớp nhị phân Olist dùng các kiểm định đúng bản chất phân phối Bernoulli: **Log-Loss**, **Brier Skill Score (`BSS > 0` vượt dự báo nền)**, **Hosmer–Lemeshow Goodness-of-Fit (`Chi2`, `p-value`)**, **KS Statistic**, **Lift@Top-10%** và **MCC**.

| Biến thể mô hình (Val) | Log-Loss | Brier | BSS | Hosmer–Lemeshow $\chi^2$ | HL p-value | KS Stat | Lift@Top10% | MCC@0.5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mlp__default__uncalibrated` | 0.1700 | 0.0414 | +0.0060 | 288.46 | 0.0000 | 0.4072 | 3.54× | +0.0000 |
| `logistic_regression__default__uncalibrated` | 0.1767 | 0.0425 | -0.0203 | 450.29 | 0.0000 | 0.4232 | 3.89× | +0.0456 |
| `random_forest__cost_weighted__sigmoid` | 0.1946 | 0.0462 | -0.1090 | 653.28 | 0.0000 | 0.3223 | 2.83× | +0.0337 |
| `random_forest__cost_weighted__isotonic` | 0.1943 | 0.0468 | -0.1215 | 673.75 | 0.0000 | 0.3117 | 2.79× | +0.0000 |
| `logistic_regression__default__sigmoid` | 0.2064 | 0.0495 | -0.1870 | 1017.50 | 0.0000 | 0.3941 | 3.54× | +0.0498 |
| `logistic_regression__default__isotonic` | 0.2063 | 0.0497 | -0.1923 | 1005.50 | 0.0000 | 0.3817 | 3.63× | -0.0031 |
| `decision_tree__smotenc__isotonic` | 0.2244 | 0.0508 | -0.2181 | 1237.06 | 0.0000 | 0.1596 | 2.36× | +0.0000 |
| `decision_tree__smotenc__sigmoid` | 0.2296 | 0.0513 | -0.2303 | 1223.00 | 0.0000 | 0.1716 | 2.63× | +0.0000 |
| `naive_bayes__default__sigmoid` | 0.2260 | 0.0536 | -0.2852 | 1223.66 | 0.0000 | 0.2767 | 2.77× | +0.0000 |
| `naive_bayes__default__isotonic` | 0.2264 | 0.0544 | -0.3037 | 1235.17 | 0.0000 | 0.2737 | 2.60× | -0.0018 |
| `mlp__default__sigmoid` | 0.2360 | 0.0546 | -0.3083 | 1307.33 | 0.0000 | 0.1549 | 1.72× | +0.0000 |
| `mlp__default__isotonic` | 0.2441 | 0.0549 | -0.3178 | 1310.71 | 0.0000 | 0.1467 | 1.82× | -0.0040 |
| `random_forest__cost_weighted__uncalibrated` | 0.2766 | 0.0678 | -0.6255 | 2387.80 | 0.0000 | 0.3864 | 3.60× | +0.0964 |
| `decision_tree__smotenc__uncalibrated` | 0.3700 | 0.1062 | -1.5466 | 4372.94 | 0.0000 | 0.2066 | 2.48× | +0.1483 |
| `naive_bayes__default__uncalibrated` | 0.4801 | 0.1563 | -2.7498 | 10925.69 | 0.0000 | 0.2861 | 2.93× | +0.1209 |

---

## 6. Kết quả Phase 6 — Tối ưu Chi phí, Độ nhạy, Learning Curve, Test (Mở 1 Lần) & Paired Bootstrap

- **Kiểm định thống kê Champion trên Test (`t*`):** `Log-Loss = 0.1897` | `Brier = 0.0452` | `BSS = -0.1101` | `HL Chi2 = 486.21` | `KS = 0.2357` | `Lift@Top10% = 2.11×` | `Specificity = 91.66%` | `FPR = 8.34%` | `FNR = 81.29%` | `F2 = 0.1543` | `MCC@t* = +0.0740`.

### 6.0. Bảng Xếp hạng Chọn Champion trên Tập Val (Top 10 / 27 Ứng viên theo Chi phí tối ưu 5:1)

| Hạng | Ứng viên (`family__strategy__calibration`) | Ngưỡng $t^*$ | Val Cost@$t^*$ | Val Cost@Bayes (1/6) | Val PR-AUC | Val Brier | Val ECE | Trạng thái |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `mlp__default__oof_5fold_sigmoid` | 0.21 | **2,999** | 3,291 | 0.1393 | 0.0411 | 0.0329 | **CHAMPION** |
| 2 | `mlp__default__oof_5fold_isotonic` | 0.21 | **3,000** | 3,250 | 0.1329 | 0.0412 | 0.0331 |  |
| 3 | `logistic_regression__default__oof_5fold_isotonic` | 0.26 | **3,001** | 3,409 | 0.1422 | 0.0430 | 0.0505 |  |
| 4 | `logistic_regression__default__uncalibrated` | 0.24 | **3,003** | 3,393 | 0.1463 | 0.0425 | 0.0490 |  |
| 5 | `mlp__default__uncalibrated` | 0.22 | **3,004** | 3,346 | 0.1393 | 0.0414 | 0.0365 |  |
| 6 | `logistic_regression__default__oof_5fold_sigmoid` | 0.24 | **3,011** | 3,412 | 0.1463 | 0.0426 | 0.0493 |  |
| 7 | `random_forest__cost_weighted__uncalibrated` | 0.40 | **3,047** | 8,609 | 0.1301 | 0.0678 | 0.1601 |  |
| 8 | `random_forest__cost_weighted__oof_5fold_sigmoid` | 0.16 | **3,053** | 3,058 | 0.1301 | 0.0401 | 0.0137 |  |
| 9 | `random_forest__cost_weighted__oof_5fold_isotonic` | 0.18 | **3,053** | 3,072 | 0.1260 | 0.0401 | 0.0128 |  |
| 10 | `logistic_regression__default__oof_85_15_isotonic` | 0.34 | **3,061** | 4,524 | 0.1229 | 0.0497 | 0.0848 |  |

### 6.1. Khảo sát Độ nhạy Ma trận Chi phí trên Val (`3:1` / `5:1` / `10:1` vs. Ngưỡng Bayes)

| Kịch bản Chi phí | Ngưỡng Bayes $t^*_{\text{Bayes}}$ | Ngưỡng thực nghiệm $t^*$ | Chênh lệch ($t^* - t^*_{\text{Bayes}}$) | Val Cost@$t^*$ | Mốc không can thiệp | Tiết kiệm vs. No-Action |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **3:1** | 0.2500 | **0.31** | +0.0600 | **1,874** | 1,884 | +0.53% |
| **5:1** | 0.1667 | **0.21** | +0.0433 | **2,999** | 3,140 | +4.49% |
| **10:1** | 0.0909 | **0.14** | +0.0491 | **5,162** | 6,280 | +17.80% |

### 6.2. Learning Curve (Kiểm tra Hội tụ Bias / Variance từ 10% → 100% tập Train)

| Tỷ lệ Train | Số mẫu Train | Tỷ lệ trễ Train | Train PR-AUC | Val PR-AUC | Chênh lệch PR-AUC | Val ROC-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 6,750 | 4.37% | 0.1117 | **0.0737** | +0.0380 | 0.6055 |
| 25% | 16,876 | 3.66% | 0.1415 | **0.0904** | +0.0511 | 0.6687 |
| 50% | 33,751 | 3.86% | 0.1292 | **0.1135** | +0.0156 | 0.7233 |
| 75% | 50,626 | 5.63% | 0.1187 | **0.0852** | +0.0335 | 0.6787 |
| 100% | 67,502 | 7.83% | 0.2466 | **0.1393** | +0.1072 | 0.7690 |

### 6.3. Đánh giá Khóa trên Tập Test (14.563 đơn, 620 đơn trễ = 4.26%) & Paired Bootstrap ($b=10.000, \alpha=0,01$)

| Mô hình (Test) | Ngưỡng | Test PR-AUC | Test ROC-AUC | TP | FP | FN | F1 | Test Cost (5:1) | Test Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Champion: mlp__default__oof_5fold_sigmoid** | 0.21 | **0.0738** | 0.6566 | 116 | 1,163 | 504 | 0.1222 | **3,683** | 0.0452 |
| **Baseline 0: Rule-Based (t=0.5)** | 0.50 | **0.0646** | 0.6646 | 502 | 6,698 | 118 | 0.1284 | **7,288** | 0.4680 |
| **Baseline 1: Raw CART Unpruned (t=0.5)** | 0.50 | **0.0492** | 0.5474 | 136 | 1,738 | 484 | 0.1091 | **4,158** | 0.1526 |
| **Best Interpretable: logistic_regression__default__oof_5fold_isotonic** | 0.26 | **0.0622** | 0.6135 | 136 | 1,699 | 484 | 0.1108 | **4,119** | 0.0572 |
| **Runner-Up: random_forest__cost_weighted__uncalibrated** | 0.40 | **0.0574** | 0.6106 | 62 | 964 | 558 | 0.0753 | **3,754** | 0.0842 |

**Classification Report đầy đủ (Champion trên Test tại $t^*$, kèm Support 2 lớp):**
```text
precision    recall  f1-score   support

 On-time (0)     0.9621    0.9166    0.9388     13943
    Late (1)     0.0907    0.1871    0.1222       620

    accuracy                         0.8855     14563
   macro avg     0.5264    0.5518    0.5305     14563
weighted avg     0.9250    0.8855    0.9040     14563
```

| Đối chứng Paired Bootstrap ($b=10.000, \alpha=0,01$, Holm–Bonferroni) | $\Delta$ PR-AUC (99% CI) | $p_{\text{Holm}}$ (PR) | $\Delta$ Cost (99% CI) | Giảm Cost (%) | $p_{\text{Holm}}$ (Cost) |
| :--- | :--- | ---: | :--- | ---: | ---: |
| Champion vs. `baseline0_rule` | +0.0093 `[-0.0002, +0.0244]` | 0.0117 | -3,605 `[-3,929, -3,291]` | +49.46% | 0.0004 |
| Champion vs. `baseline1_raw_cart` | +0.0247 `[+0.0150, +0.0401]` | 0.0004 | -475 `[-679, -258]` | +11.42% | 0.0004 |
| Champion vs. `interpretable_logistic_regression` | +0.0117 `[+0.0050, +0.0211]` | 0.0004 | -436 `[-577, -293]` | +10.59% | 0.0004 |
| Champion vs. `runner_up_random_forest` | +0.0165 `[+0.0086, +0.0278]` | 0.0004 | -71 `[-214, +69]` | +1.89% | 0.1955 |

---

## 7. Kết quả Phase 7 — Diễn giải SHAP, Phân tích Lỗi FN/FP & Kiểm toán Công bằng Vùng miền (RQ4)

### 7.1. Top 15 Đặc trưng Ảnh hưởng Mạnh nhất (Champion Global SHAP — `PermutationExplainer`)

| Hạng | Đặc trưng | Mean \|SHAP\| | Mean Signed SHAP | Chiều tác động trung bình |
| ---: | :--- | ---: | ---: | :--- |
| 1 | `promised_days` | **0.061078** | +0.052257 | `increases_late_prob` |
| 2 | `purchase_month` | **0.038150** | -0.038099 | `decreases_late_prob` |
| 3 | `km_per_promised_day` | **0.021813** | +0.005121 | `increases_late_prob` |
| 4 | `customer_state` | **0.017993** | -0.000957 | `decreases_late_prob` |
| 5 | `seller_past_late_rate` | **0.016311** | +0.009956 | `increases_late_prob` |
| 6 | `is_same_state` | **0.016028** | -0.001081 | `decreases_late_prob` |
| 7 | `total_weight_g` | **0.015307** | +0.002663 | `increases_late_prob` |
| 8 | `seller_past_orders` | **0.011763** | +0.004204 | `increases_late_prob` |
| 9 | `seller_state` | **0.011676** | -0.000351 | `decreases_late_prob` |
| 10 | `total_freight` | **0.010454** | +0.001907 | `increases_late_prob` |
| 11 | `volume_cm3` | **0.010250** | -0.000554 | `decreases_late_prob` |
| 12 | `approval_delay_hours` | **0.008670** | +0.000085 | `increases_late_prob` |
| 13 | `shipping_limit_days` | **0.007803** | +0.004226 | `increases_late_prob` |
| 14 | `density` | **0.006462** | -0.002145 | `decreases_late_prob` |
| 15 | `customer_region_northeast` | **0.005526** | +0.000752 | `increases_late_prob` |

### 7.2. Phân nhóm Nguyên nhân Lỗi Định tính trên Tập Test (504 FN & 1.163 FP)

| Loại lỗi | Nhóm nguyên nhân | Số đơn | Tỷ trọng trong nhóm lỗi | P(late) TB | Khoảng cách TB (km) | SLA TB (ngày) | Tổng Cost (5:1) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FN** | `tight_sla_regime_shift` | 309 | 61.31% | 0.0987 | 133.0 | 7.2 | 1,545 |
| **FN** | `unobserved_post_approval_disruption` | 74 | 14.68% | 0.0705 | 488.1 | 20.8 | 370 |
| **FN** | `cold_start_seller` | 68 | 13.49% | 0.0898 | 291.3 | 10.0 | 340 |
| **FN** | `long_interstate_corridor` | 35 | 6.94% | 0.1365 | 1,709.9 | 24.8 | 175 |
| **FN** | `heavy_or_bulky_parcel` | 18 | 3.57% | 0.1098 | 376.8 | 23.1 | 90 |
| **FP** | `long_interstate_corridor` | 484 | 41.62% | 0.2713 | 1,780.4 | 21.8 | 484 |
| **FP** | `tight_sla_regime_shift` | 439 | 37.75% | 0.2701 | 524.0 | 10.1 | 439 |
| **FP** | `unobserved_post_approval_disruption` | 107 | 9.20% | 0.2472 | 573.4 | 17.1 | 107 |
| **FP** | `high_risk_seller_delivered_ontime` | 68 | 5.85% | 0.2439 | 607.8 | 18.8 | 68 |
| **FP** | `cold_start_seller` | 44 | 3.78% | 0.2585 | 1,083.0 | 14.5 | 44 |
| **FP** | `heavy_or_bulky_parcel` | 21 | 1.81% | 0.2361 | 521.9 | 19.0 | 21 |

### 7.3. Kiểm toán Công bằng Vùng miền — RQ4 (Core `SP, RJ` vs. Remote `North/Northeast` & 5 Đại vùng)

- **Kiểm định Two-Proportion Z-test (Remote vs. Core):** $\Delta\text{FNR} = -46.51\text{pp}$ ($z = -8.94, p = 0.0000$) | $\Delta\text{FPR} = +28.87\text{pp}$ ($z = 37.43, p = 0.0000$). Chênh lệch có ý nghĩa thống kê rất cao do dùng 1 ngưỡng toàn cục $t^*=0{,}21$ kết hợp trọng số địa lý từ Train → **khuyến nghị áp dụng hiệu chỉnh ngưỡng theo vùng (`group-specific thresholds`)** khi vận hành.

| Phân nhóm | Vùng / Nhóm bang | Số đơn | Tỷ lệ trễ | Tỷ lệ cảnh báo | Recall | FNR (Bỏ sót) | FPR (Báo giả) | PR-AUC | Cost (5:1) | Cost/Đơn |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rq4_core_vs_remote` | **Core_Hubs (SP, RJ)** | 8,426 | 5.35% | 3.94% | 12.86% | **87.14%** | **3.44%** | 0.1170 | 2,239 | 0.2657 |
| `rq4_core_vs_remote` | **Other_States (South/CW/MG/ES)** | 4,643 | 2.26% | 9.63% | 19.05% | **80.95%** | **9.41%** | 0.0354 | 852 | 0.1835 |
| `rq4_core_vs_remote` | **Remote (North & Northeast)** | 1,494 | 4.28% | 33.47% | 59.38% | **40.62%** | **32.31%** | 0.0899 | 592 | 0.3963 |
| `macro_region_5` | **central_west** | 838 | 3.82% | 7.40% | 28.12% | **71.88%** | **6.58%** | 0.1280 | 168 | 0.2005 |
| `macro_region_5` | **north** | 227 | 2.64% | 11.45% | 50.00% | **50.00%** | **10.41%** | 0.1937 | 38 | 0.1674 |
| `macro_region_5` | **northeast** | 1,267 | 4.58% | 37.41% | 60.34% | **39.66%** | **36.31%** | 0.0895 | 554 | 0.4373 |
| `macro_region_5` | **south** | 1,936 | 2.27% | 9.14% | 13.64% | **86.36%** | **9.04%** | 0.0311 | 361 | 0.1865 |
| `macro_region_5` | **southeast** | 10,295 | 4.66% | 5.25% | 13.12% | **86.88%** | **4.86%** | 0.0870 | 2,562 | 0.2489 |
