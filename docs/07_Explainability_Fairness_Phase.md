# Phase 7: Diễn giải Mô hình 3 Lớp, Phân tích Lỗi Định tính & Kiểm toán Công bằng Vùng miền (RQ4)

- **Phiên thực thi (Run ID):** `20270102_145251_309f6d` (kế thừa Champion & dự báo Test từ Phase 6 `20270102_141934_c6d62d`)
- **Champion được giải thích:** `mlp__default__oof_5fold_sigmoid` (PyTorch MLP `64 → 32 → 1`, `BatchNorm1d`, `Dropout=0.2`, hiệu chỉnh 5-Fold OOF Platt Sigmoid, khóa ngưỡng $t^* = 0{,}21$ từ Val)
- **Mã nguồn thực thi:** [src/explain_fairness.py](file:///d:/olist-late-delivery-datamining/src/explain_fairness.py), [src/visualize.py](file:///d:/olist-late-delivery-datamining/src/visualize.py)
- **Notebook minh chứng:** [notebooks/04_eval_bootstrap_explain_fairness.ipynb](file:///d:/olist-late-delivery-datamining/notebooks/04_eval_bootstrap_explain_fairness.ipynb)
- **Kiểm thử tự động:** [tests/test_phase7_explain_fairness.py](file:///d:/olist-late-delivery-datamining/tests/test_phase7_explain_fairness.py)

---

## 1. Kiến trúc Diễn giải 3 Lớp (3-Layer Explainability)

Để vừa đảm bảo khả năng vận hành minh bạch cho đội CSKH/Logistics, vừa giải thích chính xác mô hình phi tuyến vô địch (PyTorch MLP), Phase 7 triển khai cấu trúc diễn giải 3 lớp bổ trợ lẫn nhau:

### 1.1. Lớp 1 — Luật Quyết định `IF–THEN` từ 3 Tầng đầu Cây CART Đã Tỉa

Cây CART đã tỉa (`max_depth=6`, `min_samples_leaf=50`, `class_weight={0: 1, 1: 5}`) huấn luyện trên tập Train (67.502 đơn) chiết xuất trực tiếp các điều kiện phân nhánh dễ đọc thành SOP vận hành (nguồn: [dt_top3_levels_rules.txt](file:///d:/olist-late-delivery-datamining/reports/metrics/dt_top3_levels_rules.txt) và [01_dt_top3_rules.png](file:///d:/olist-late-delivery-datamining/reports/figures/explainability/01_dt_top3_rules.png)):

- **Nhánh gốc (`depth=0`):** Phân tách ngay theo `customer_state` (trạng thái mã hóa địa lý bang người nhận), xác nhận yếu tố địa lý hạ tầng giao vận là đường phân chia rủi ro mạnh nhất ở tầng trên cùng.
- **Nhánh trái (`customer_state <= 0.375`, 59.7% mẫu Train):** Phân tách tiếp theo `purchase_month`, bắt chính xác giai đoạn cao điểm đứt gãy logistics **tháng 02–03/2018** (`samples=15.7%`, phân phối trọng số `[0.48, 0.52] → class=Late`).
- **Nhánh phải (`customer_state > 0.375`, 40.3% mẫu Train):** Phân tách theo `promised_days` (thời gian cam kết SLA) và tiếp tục theo `km_per_promised_day` (áp lực quãng đường/ngày) hoặc `total_price`.

### 1.2. Lớp 2 — Top 15 Trọng số Log-Odds & Odds Ratios của Logistic Regression L1

Từ mô hình tuyến tính diễn giải mạnh nhất ở Phase 5 (`Logistic Regression L1`, `C=0.1`, giữ lại `37/64` đặc trưng khác 0; nguồn: [lr_top15_log_odds.csv](file:///d:/olist-late-delivery-datamining/reports/metrics/lr_top15_log_odds.csv) và [02_lr_top15_log_odds.png](file:///d:/olist-late-delivery-datamining/reports/figures/explainability/02_lr_top15_log_odds.png)):

| Hạng | Đặc trưng | Log-Odds ($\beta$) | Odds Ratio ($\exp(\beta)$) | Chiều tác động nghiệp vụ |
| ---: | :--- | ---: | ---: | :--- |
| 1 | `is_same_state` | **-0.6729** | 0.5102 | Giao nội bang giảm gần **49%** odds giao trễ |
| 2 | `promised_days` | **-0.6375** | 0.5286 | Thời gian cam kết rộng hơn giúp giảm mạnh rủi ro trễ |
| 3 | `customer_region_central_west` | -0.5505 | 0.5766 | Giảm rủi ro trễ tương đối so với nhóm chuẩn |
| 4 | `product_category_cool_stuff` | -0.3964 | 0.6728 | Ngành hàng đóng gói gọn, ít trễ hơn trung bình |
| 5 | `customer_region_south` | -0.3904 | 0.6768 | Hạ tầng miền Nam ổn định hơn vùng Bắc/Đông Bắc |
| 6 | `km_per_promised_day` | **+0.3374** | **1.4013** | Mỗi $+1\sigma$ áp lực km/ngày tăng **+40.1%** odds trễ |
| 7 | `customer_state` | -0.2534 | 0.7762 | Tín hiệu hiệu ứng địa lý bang nhận |
| 8 | `total_freight` | **+0.2300** | **1.2586** | Cước vận chuyển cao phản ánh tuyến khó/kiện cồng kềnh |
| 9 | `seller_past_late_rate` | **+0.2072** | **1.2302** | Nhà bán có lịch sử trễ (m-estimate chống rò rỉ) tăng **+23.0%** odds trễ |
| 10 | `n_items` | -0.1772 | 0.8376 | Đơn nhiều sản phẩm thường được nhà bán lớn xử lý quy củ hơn |
| 11 | `n_sellers` | -0.1694 | 0.8442 | Giảm nhẹ rủi ro khi đã kiểm soát khoảng cách & cước |
| 12 | `seller_state` | +0.1660 | 1.1806 | Hiệu ứng bang nguồn phát hàng |
| 13 | `seller_past_orders` | +0.1510 | 1.1629 | Nhà bán quá tải đơn lượng cao dễ dồn ứ đóng gói |
| 14 | `purchase_month` | -0.1352 | 0.8735 | Hiệu ứng mùa vụ theo tháng đặt hàng |
| 15 | `product_category_baby` | +0.1309 | 1.1398 | Hàng trẻ em cồng kềnh có rủi ro trễ cao hơn trung bình |

### 1.3. Lớp 3 — Champion Global SHAP & Local SHAP Waterfall (`PermutationExplainer`)

Để giải thích trực tiếp Champion phi tuyến `mlp__default__oof_5fold_sigmoid` trên xác suất đã hiệu chỉnh, hệ thống dùng `shap.PermutationExplainer` với `shap.maskers.Independent` trên mẫu nền Train (bảo toàn chính xác tính cộng Shapley $\mathbb{E}[f(x)] + \sum_j \phi_j = f(x)$, không suy biến trên biến one-hot).

#### A. Toàn cục — Top 15 Đặc trưng Ảnh hưởng Mạnh nhất (nguồn: [shap_global_importance.csv](file:///d:/olist-late-delivery-datamining/reports/metrics/shap_global_importance.csv), [03_shap_summary_global.png](file:///d:/olist-late-delivery-datamining/reports/figures/explainability/03_shap_summary_global.png))

| Hạng | Đặc trưng | Mean \|SHAP\| | Mean Signed SHAP | Diễn giải vật lý / Logistics trên Beeswarm |
| ---: | :--- | ---: | ---: | :--- |
| 1 | `promised_days` | **0.061078** | +0.052257 | SLA cam kết ngắn (chấm xanh) đẩy mạnh xác suất trễ lên $+0.05\text{ đến }+0.21$ |
| 2 | `purchase_month` | **0.038150** | -0.038099 | Phản ánh dịch chuyển mùa vụ giữa tập Train (cao điểm 02–03) và tập Test (07–08) |
| 3 | `km_per_promised_day` | **0.021813** | +0.005121 | Áp lực km/ngày cao (chấm đỏ) đẩy mạnh xác suất giao trễ |
| 4 | `customer_state` | 0.017993 | -0.000957 | Phân hóa hạ tầng giao nhận theo bang đích |
| 5 | `seller_past_late_rate` | 0.016311 | +0.009956 | Nhà bán có tỷ lệ trễ lịch sử cao (chấm đỏ) cộng tới $+0.09$ vào xác suất trễ |
| 6 | `is_same_state` | 0.016028 | -0.001081 | Đơn liên bang (`0`, chấm xanh) tăng rủi ro; nội bang (`1`, chấm đỏ) giảm rủi ro |
| 7 | `total_weight_g` | 0.015307 | +0.002663 | Tương tác phi tuyến giữa khối lượng kiện hàng và cước/SLA |
| 8 | `seller_past_orders` | 0.011763 | +0.004204 | Khối lượng đơn lũy kế cao tăng rủi ro quá tải xử lý của shop |
| 9 | `seller_state` | 0.011676 | -0.000351 | Hiệu ứng bang nguồn phát hàng |
| 10 | `total_freight` | 0.010454 | +0.001907 | Phí vận chuyển cao tương ứng tuyến khó hoặc kiện nặng |
| 11 | `volume_cm3` | 0.010250 | -0.000554 | Thể tích kiện hàng ảnh hưởng phân luồng kho vận |
| 12 | `approval_delay_hours` | 0.008670 | +0.000085 | Duyệt thanh toán chậm (đặc biệt Boleto) rút ngắn quỹ thời gian giao thực tế |
| 13 | `shipping_limit_days` | 0.007803 | +0.004226 | Hạn bàn giao nhà bán kéo dài thu hẹp biên độ an toàn cho hãng vận chuyển |
| 14 | `density` | 0.006462 | -0.002145 | Tỷ trọng khối lượng/thể tích |
| 15 | `customer_region_northeast` | 0.005526 | +0.000752 | Vùng Đông Bắc Brazil (chấm đỏ) cộng thẳng rủi ro hệ thống $+0.03\text{ đến }+0.06$ |

#### B. Cục bộ — 3 Đơn hàng Điển hình (`TP`, `FN`, `FP`) (nguồn: [04_shap_waterfall_local.png](file:///d:/olist-late-delivery-datamining/reports/figures/explainability/04_shap_waterfall_local.png))

1. **True Positive (`95149a14..`, tuyến `SP → SP`, $y=1$, $\hat{p}=0.391 \ge t^*=0.21$, base $=0.070$):** Dù là đơn nội bang SP (`is_same_state: -0.0160`), mô hình vẫn bắt trúng nhờ `promised_days` quá ngắn (`+0.1921`), `km_per_promised_day` cao (`+0.0594`), `seller_past_late_rate` xấu (`+0.0515`), và `approval_delay_hours` cao (`+0.0184`).
2. **False Negative (`67a41e5f..`, tuyến `SP → SP`, $y=1$, $\hat{p}=0.011 < 0.21$):** Shop có lịch sử rất tốt (`seller_past_late_rate = 1.78%`, 34 đơn quá khứ), SLA rộng (`21 ngày`), nội bang SP nên mô hình đánh giá cực kỳ an toàn (`purchase_month: -0.0292`, `customer_state: -0.0165`, `is_same_state: -0.0116`, `seller_past_late_rate: -0.0110`). Việc đơn vẫn trễ thuộc nhóm **sự cố hậu duyệt không quan sát được** (bất khả kháng của bưu cục/nhà vận chuyển sau thời điểm $T_{\text{approved}}$).
3. **False Positive (`67ad45f6..`, tuyến `SP → PE` Đông Bắc, $y=0$, $\hat{p}=0.396 \ge 0.21$):** Khoảng cách **1.902,5 km** nhưng Olist chỉ cam kết **11 ngày** (`173.0 km/ngày`), cộng với `customer_region_northeast` (`+0.0379`) và shop từng có tỷ lệ trễ `11.1%` (`+0.0238`). Về mặt quản trị rủi ro, đây là **cảnh báo dự phòng hoàn toàn hợp lý** (đơn thực tế đã về kịp sát nút nhờ tuyến nhanh bất thường).

---

## 2. Phân tích Lỗi Định tính FN & FP trên Tập Test

Toàn bộ `1,667` trường hợp sai lệch trên Test (`504 FN` chịu phạt `2,520` điểm chi phí và `1,163 FP` chịu phạt `1,163` điểm chi phí) đã được phân nhóm nguyên nhân nghiệp vụ trong [error_root_causes_summary.csv](file:///d:/olist-late-delivery-datamining/reports/metrics/error_root_causes_summary.csv) và trích 20 trường hợp tiêu biểu nhất (`10 FN` + `10 FP`) ra [error_cases_fn_fp.csv](file:///d:/olist-late-delivery-datamining/reports/predictions/error_cases_fn_fp.csv):

| Loại lỗi | Nhóm nguyên nhân | Số đơn | Tỷ trọng trong nhóm lỗi | $\hat{p}_{\text{late}}$ TB | Khoảng cách TB (km) | SLA TB (ngày) | Tổng Cost (5:1) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FN** | `tight_sla_regime_shift` | **309** | **61.31%** | 0.0987 | 133.0 | **7.2** | **1,545** |
| **FN** | `unobserved_post_approval_disruption` | 74 | 14.68% | 0.0705 | 488.1 | 20.8 | 370 |
| **FN** | `cold_start_seller` (< 5 đơn quá khứ) | 68 | 13.49% | 0.0898 | 291.3 | 10.0 | 340 |
| **FN** | `long_interstate_corridor` | 35 | 6.94% | 0.1365 | 1,709.9 | 24.8 | 175 |
| **FN** | `heavy_or_bulky_parcel` ($\ge 5$ kg) | 18 | 3.57% | 0.1098 | 376.8 | 23.1 | 90 |
| **FP** | `long_interstate_corridor` | **484** | **41.62%** | 0.2713 | **1,780.4** | 21.8 | 484 |
| **FP** | `tight_sla_regime_shift` | **439** | **37.75%** | 0.2701 | 524.0 | **10.1** | 439 |
| **FP** | `unobserved_post_approval_disruption` | 107 | 9.20% | 0.2472 | 573.4 | 17.1 | 107 |
| **FP** | `high_risk_seller_delivered_ontime` | 68 | 5.85% | 0.2439 | 607.8 | 18.8 | 68 |
| **FP** | `cold_start_seller` | 44 | 3.78% | 0.2585 | 1,083.0 | 14.5 | 44 |
| **FP** | `heavy_or_bulky_parcel` | 21 | 1.81% | 0.2361 | 521.9 | 19.0 | 21 |

**Ba phát hiện cốt lõi từ Error Analysis:**
1. **`tight_sla_regime_shift` chiếm tới 61.31% tổng lỗi FN (`1,545` điểm chi phí) và 37.75% lỗi FP:** Do giai đoạn hậu `2018-06-20`, Olist rút ngắn mạnh `promised_days` xuống trung bình **7.2 ngày** trên các đơn nội bang cự ly ngắn (TB 133 km). Vì mô hình được học trên chế độ SLA rộng hơn ở Train, các đơn nội bang có SLA 7–10 ngày nhận xác suất ~0.10 (dưới ngưỡng `0.21`) dẫn đến bỏ sót hàng loạt.
2. **`long_interstate_corridor` chiếm 41.62% tổng lỗi FP:** 484 đơn chạy tuyến liên bang cực dài (TB **1,780.4 km**, chủ yếu `SP → PE/PI/RN/PB/SE`) bị đánh cờ đỏ nhưng thực tế đã về kịp sau khi đình công vận tải tháng 05/2018 kết thúc.
3. **`cold_start_seller` chiếm 13.49% lỗi FN (68 đơn, 340 điểm chi phí):** Nhà bán mới có ít hơn 5 đơn quá khứ nên tỷ lệ trễ làm mượt `m-estimate` bị kéo sát về tỷ lệ nền toàn sàn, chưa đủ tín hiệu để cảnh báo sớm.

---

## 3. Kiểm toán Công bằng Vùng miền — Trả lời Câu hỏi Nghiên cứu RQ4

Nguồn dữ liệu: [fairness_by_region.csv](file:///d:/olist-late-delivery-datamining/reports/metrics/fairness_by_region.csv), [fairness_disparity_tests.json](file:///d:/olist-late-delivery-datamining/reports/metrics/fairness_disparity_tests.json) và [05_fairness_by_region.png](file:///d:/olist-late-delivery-datamining/reports/figures/explainability/05_fairness_by_region.png).

| Phân nhóm | Vùng / Nhóm bang | Số đơn | Tỷ lệ trễ | Tỷ lệ cờ đỏ | Recall | **FNR (Bỏ sót)** | **FPR (Báo giả)** | PR-AUC | Cost (5:1) | Cost / Đơn |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RQ4 Core vs. Remote** | **Core_Hubs (`SP, RJ`)** | 8,426 | 5.35% | 3.94% | 12.86% | **87.14%** | **3.44%** | 0.1170 | 2,239 | 0.2657 |
| RQ4 Core vs. Remote | Other_States (South/CW/MG/ES) | 4,643 | 2.26% | 9.63% | 19.05% | 80.95% | 9.41% | 0.0354 | 852 | 0.1835 |
| **RQ4 Core vs. Remote** | **Remote (`North & Northeast`)** | 1,494 | 4.28% | 33.47% | 59.38% | **40.63%** | **32.31%** | 0.0899 | 592 | **0.3963** |
| 5 Đại vùng Brazil | `southeast` | 10,295 | 4.66% | 5.25% | 13.13% | 86.88% | 4.86% | 0.0870 | 2,562 | 0.2489 |
| 5 Đại vùng Brazil | `south` | 1,936 | 2.27% | 9.14% | 13.64% | 86.36% | 9.04% | 0.0311 | 361 | 0.1865 |
| 5 Đại vùng Brazil | `central_west` | 838 | 3.82% | 7.40% | 28.13% | 71.88% | 6.58% | 0.1280 | 168 | 0.2005 |
| 5 Đại vùng Brazil | `north` | 227 | 2.64% | 11.45% | 50.00% | 50.00% | 10.41% | 0.1937 | 38 | 0.1674 |
| 5 Đại vùng Brazil | `northeast` | 1,267 | 4.58% | 37.41% | 60.34% | 39.66% | **36.31%** | 0.0895 | 554 | **0.4373** |

**Kiểm định thống kê Two-Proportion Z-test (Remote vs. Core):**
- **Chênh lệch FNR ($\Delta\text{FNR}_{\text{Remote} - \text{Core}}$):** **$-46.51\text{ điểm phần trăm}$** ($40.63\%$ vs. $87.14\%$, $z = -8.94$, $p < 0.0001$).
- **Chênh lệch FPR ($\Delta\text{FPR}_{\text{Remote} - \text{Core}}$):** **$+28.87\text{ điểm phần trăm}$** ($32.31\%$ vs. $3.44\%$, $z = +37.43$, $p < 0.0001$).

**Trả lời trực tiếp RQ4 & Giải pháp khắc phục công bằng:**
- **Có tồn tại bất bình đẳng hiệu năng nghiêm trọng** giữa vùng lõi (`SP, RJ`) và vùng xa (`North / Northeast`), nhưng **ngược chiều với lo ngại bỏ sót vùng xa truyền thống**: mô hình áp dụng 1 ngưỡng toàn cục duy nhất ($t^* = 0.21$) kết hợp trọng số lịch sử từ tập Train (nơi Đông Bắc từng trễ rất nặng) dẫn đến:
  1. **Cảnh báo quá mức ở vùng xa (`Northeast`):** Tỷ lệ cờ đỏ lên tới `37.41%`, gây **FPR = 36.31%** và đẩy chi phí vận hành/đơn lên `0.4373` (cao hơn **+64.6%** so với `SP, RJ`), gây phiền hà thông báo giả cho khách hàng Đông Bắc.
  2. **Bỏ sót nặng ở vùng lõi (`SP, RJ`):** Dù `SP, RJ` có tỷ lệ trễ thực tế trên Test (`5.35%`) còn cao hơn vùng xa (`4.28%`) do bị siết SLA 7–10 ngày, mô hình chỉ gắn cờ `3.94%` đơn, dẫn tới **FNR = 87.14%** (`393` đơn trễ bị bỏ lọt).
- **Khuyến nghị kỹ thuật (Equalized-Odds / Group-Calibrated Thresholds):** Không dùng 1 ngưỡng cứng $t^*$ chung cho toàn quốc mà tối ưu **ngưỡng riêng theo nhóm vùng địa lý** ($t^*_{\text{Core}} < t^*_{\text{global}} < t^*_{\text{Remote}}$) kết hợp tái hiệu chỉnh ngưỡng theo cửa sổ trượt hàng tháng để đồng thời hạ FNR tại `SP, RJ` và cắt giảm FPR quá mức tại `Northeast`.
