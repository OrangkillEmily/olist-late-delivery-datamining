# MODEL CARD — Olist Early Late-Delivery Prediction Champion

> Tuân thủ cấu trúc **Model Cards for Model Reporting** (Mitchell et al., 2019), tích hợp số liệu thực nghiệm kiểm chứng từ `reports/metrics/` & `reports/model_summary/` và thảo luận chuyên sâu liên hệ sàn Thương mại Điện tử Việt Nam.

---

## 1. Thông tin Mô hình (Model Details)

- **Tên mô hình vô địch (Champion):** `mlp__default__oof_5fold_sigmoid`
- **Kiến trúc gốc:** Mạng nơ-ron đa tầng PyTorch thuần 6 bước (`OlistTabularMLP`: `Input(64) → Linear(64) → BatchNorm1d → ReLU → Dropout(0.2) → Linear(32) → BatchNorm1d → ReLU → Dropout(0.2) → Linear(1)`), `6,465` tham số huấn luyện (`194` buffers `BatchNorm1d`), khởi tạo Kaiming He, tối ưu `AdamW(lr=1e-3, weight_decay=1e-3)`, `BCEWithLogitsLoss`, Early Stopping (`patience=7`, hội tụ tại Epoch `17/24`).
- **Tầng hiệu chỉnh xác suất (Calibration):** 5-Fold Out-of-Fold Platt Sigmoid (`CVOOFCalibratedClassifier`, `ensemble=False`, fit trên xác suất OOF của `TimeSeriesSplit` 5-fold bên trong tập Train, refit mô hình gốc trên 100% Train).
- **Ngưỡng quyết định tối ưu (khóa từ tập Val):** $t^* = 0{,}21$ (tối ưu ma trận chi phí chính $C = 5 \times \text{FN} + 1 \times \text{FP}$).
- **Gói triển khai offline:** [models/champion_calibrated_pipeline.joblib](file:///d:/olist-late-delivery-datamining/models/champion_calibrated_pipeline.joblib) (`45.5 KB`, nén `compress=3`), siêu dữ liệu tại [models/training_metadata.json](file:///d:/olist-late-delivery-datamining/models/training_metadata.json).
- **Phiên bản & Khả năng tái lập:** `v0.2.0` | `random_state = 42` | Phase 5 Run `20270102_123730_0a60a3` | Phase 6 Run `20270102_141934_c6d62d` | Phase 7 Run `20270102_145251_309f6d`.

---

## 2. Mục đích Sử dụng & Phạm vi Ngoài Mục đích (Intended Use & Out-of-Scope)

### 2.1. Mục đích Sử dụng Dự kiến (Intended Use)
- **Thời điểm dự báo:** Ngay sau mốc duyệt thanh toán `order_approved_at` ($T_{\text{approved}}$), trước khi đơn được bàn giao cho đơn vị vận chuyển.
- **Đối tượng sử dụng:** Đội vận hành Logistics & Chăm sóc Khách hàng (CSKH) sàn thương mại điện tử.
- **Quy trình can thiệp phân tầng 3 mức rủi ro (Traffic-Light SOP):**
  - **Xanh (`P(late) < 0.14`):** Quy trình giao chuẩn, không can thiệp.
  - **Vàng (`0.14 <= P(late) < 0.21`):** Theo dõi thụ động, tự động nhắc nhà bán nếu sát `shipping_limit_date`.
  - **Đỏ (`P(late) >= 0.21`):** Can thiệp chủ động — ưu tiên điều phối tuyến, gửi thông báo chủ động tới khách hoặc cấp voucher xin lỗi sớm để giảm tổn thất đánh giá 1 sao / rời bỏ (chi phí FN = 5× FP).

### 2.2. Phạm vi Ngoài Mục đích (Out-of-Scope)
- **Không dùng để xử phạt tự động (auto-penalty / khóa gian hàng) nhà bán** khi chưa có xác nhận trễ thực tế (do FPR vùng Đông Bắc đạt `36.3%` và `cold_start_seller` chưa đủ dữ liệu lịch sử).
- **Không dự báo trễ động theo thời gian thực trên hành trình (in-transit tracking):** Mô hình cố ý loại bỏ hoàn toàn các mốc hậu duyệt (`order_delivered_carrier_date`, trạng thái bưu cục) để dự báo sớm từ $T_{\text{approved}}$.
- **Không áp dụng trực tiếp không tái huấn luyện** cho thị trường mới hoặc khi chính sách SLA `promised_days` thay đổi mạnh mà chưa tái hiệu chỉnh ngưỡng $t^*$.

---

## 3. Dữ liệu Huấn luyện, Kiểm soát Rò rỉ & Đặc trưng (Data & Leakage Controls)

- **Nguồn dữ liệu:** 8 bảng giao dịch công khai **Brazilian E-Commerce Public Dataset by Olist** (`96,470` đơn đã giao hợp lệ sau khi loại đơn hủy/chưa giao và lọc ngoại lai tọa độ địa lý Brazil; bảng `reviews` bị loại bỏ hoàn toàn).
- **Chia tập theo thời gian khóa chặt (Temporal 70–15–15):**
  - **Train (69.97%):** `67,502` đơn ($\le$ `2018-04-15`), `5,286` đơn trễ (**7.83%**).
  - **Val (14.93%):** `14,405` đơn (`2018-04-16` → `2018-06-20`), `628` đơn trễ (**4.36%**).
  - **Test (15.10%):** `14,563` đơn ($>$ `2018-06-20`), `620` đơn trễ (**4.26%**) — **khóa kín toàn bộ Phase 1–5, chỉ mở đúng 1 lần ở Phase 6**.
- **22 đặc trưng miền nghiệp vụ (`64` cột sau tiền xử lý):** Khoảng cách địa lý Haversine (`distance_km`), áp lực giao hàng (`km_per_promised_day`), cam kết SLA (`promised_days`, `shipping_limit_days`), độ trễ duyệt đơn (`approval_delay_hours`), thông số vật lý kiện hàng (`total_weight_g`, `volume_cm3`, `density`), giá/cước (`total_price`, `total_freight`, `freight_ratio`, `freight_per_km`), lịch sử nhà bán chống rò rỉ đúng thời điểm (`seller_past_orders`, `seller_past_late_rate` với xử lý **right-censoring** và làm mượt Bayesian $m=10$), thông tin địa lý & thời gian đặt hàng.

---

## 4. Kết quả Đánh giá Định lượng & Kiểm định Thống kê (Metrics & Statistical Rigor)

### 4.1. Hiệu năng trên Tập Val (chọn Champion từ 27 ứng viên) & Tập Test (mở 1 lần)

| Tập dữ liệu & Mô hình | Ngưỡng | PR-AUC | ROC-AUC | Brier | ECE | KS Stat | Lift@Top10% | Total Cost (5:1) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Val — Champion (`mlp__default__oof_5fold_sigmoid`)** | **0.21** | 0.1393 | 0.7690 | 0.0411 | 0.0329 | 0.4072 | 3.54× | **2,999** (#1 / 27) |
| **Test — Champion (`mlp__default__oof_5fold_sigmoid`)** | **0.21** | **0.0738** (#1) | 0.6566 | **0.0452** (#1) | **0.0472** (#1) | **0.2357** | **2.11×** | **3,683** (#1) |
| Test — Baseline 0: Rule-Based (`P90 km/day OR P10 SLA`) | 0.50 | 0.0646 | 0.6646 | 0.4680 | 0.4680 | — | — | 7,288 |
| Test — Baseline 1: Raw CART Unpruned | 0.50 | 0.0492 | 0.5474 | 0.1526 | 0.1526 | — | — | 4,158 |
| Test — Best Interpretable (`LR L1 + OOF Isotonic`) | 0.26 | 0.0622 | 0.6135 | 0.0572 | 0.0917 | — | — | 4,119 |
| Test — Runner-Up (`RF Cost-Weighted`) | 0.40 | 0.0574 | 0.6106 | 0.0842 | 0.1909 | — | — | 3,754 |

### 4.2. Kiểm định Paired Bootstrap trên Test ($b = 10.000$, $\alpha = 0{,}01$, hiệu chỉnh Holm–Bonferroni)
- **vs. Baseline 0 Rule-Based:** Giảm **$-3.605$ điểm chi phí (`-49.46%`)**, $p_{\text{Holm}} = 0.0004$ (vượt xa mục tiêu đề ra `15%–25%`).
- **vs. Baseline 1 Raw CART:** Vượt trội đồng thời và có ý nghĩa thống kê rất cao trên cả PR-AUC (`+0.0247`, $p_{\text{Holm}} = 0.0004$) lẫn Tổng chi phí (`-475` / `-11.42%`, $p_{\text{Holm}} = 0.0004$).
- **vs. Best Interpretable LR L1:** Vượt trội đồng thời cả PR-AUC (`+0.0117`, $p_{\text{Holm}} = 0.0004$) lẫn Tổng chi phí (`-436` / `-10.59%`, $p_{\text{Holm}} = 0.0004$).

---

## 5. Công bằng Vùng miền, Hạn chế & Rủi ro Đạo đức (Fairness & Limitations)

1. **Chênh lệch Công bằng Vùng miền (RQ4 — Two-Proportion Z-test):**
   - Với 1 ngưỡng toàn cục $t^* = 0.21$, vùng xa **Remote (`North & Northeast`)** có `FPR = 32.31%` (riêng `Northeast = 36.31%`) so với **Core (`SP, RJ`)** chỉ `3.44%` ($\Delta\text{FPR} = +28.87\text{pp}, z = +37.43, p < 0.0001$); ngược lại vùng lõi `SP, RJ` chịu `FNR = 87.14%` so với vùng xa `40.63%` ($\Delta\text{FNR} = -46.51\text{pp}, z = -8.94, p < 0.0001$).
   - **Biện pháp giảm thiểu:** Triển khai **ngưỡng riêng theo nhóm vùng địa lý** ($t^*_{\text{Core}} < t^*_{\text{Remote}}$) để cân bằng `Equalized Odds` giữa trung tâm và vùng xa.
2. **Nhạy cảm với dịch chuyển chính sách SLA (`tight_sla_regime_shift`):** Sau `2018-06-20`, Olist siết ngắn `promised_days` khiến nhóm này gây tới **61.31% lỗi FN** (`309/504`) và **37.75% lỗi FP** (`439/1,163`). Cần **giám sát phân phối `promised_days` & tái hiệu chỉnh ngưỡng $t^*$ định kỳ theo tháng**.
3. **Nhà bán mới (`cold_start_seller`):** Chiếm `13.49%` lỗi FN (`68/504`) do chưa có lịch sử trễ (`< 5` đơn quá khứ).
4. **Sự cố hậu duyệt không quan sát được (`unobserved_post_approval_disruption`):** Chiếm `14.68%` lỗi FN (đình công, thiên tai, quá tải cục bộ tại bưu cục sau $T_{\text{approved}}$) — là trần Bayes tự nhiên của bài toán dự báo sớm tại mốc duyệt đơn.

---

## 6. Thảo luận Liên hệ Triển khai trên Sàn TMĐT Việt Nam (Shopee / Lazada / Tiki / TikTok Shop)

Mặc dù mô hình được huấn luyện trên dữ liệu Olist (Brazil), các động lực vật lý và cơ chế tối ưu nhạy chi phí rút ra từ 3 lớp diễn giải (SHAP, Log-Odds, CART) mang tính khái quát cao khi ánh xạ sang bối cảnh Thương mại Điện tử Việt Nam — nhưng bắt buộc phải điều chỉnh theo **4 đặc thù địa phương cốt lõi**:

### 6.1. Cấu trúc Địa lý & Thang đo SLA: Nội đô tính theo Giờ vs. Liên tỉnh tính theo Ngày
- **Khác biệt so với Brazil:** Trên Olist, `promised_days` trung bình 15–25 ngày trên quy mô lục địa; tại Việt Nam, hành lang giao vận chia 2 chế độ cực đoan dọc trục Bắc–Nam (hình chữ S, ~1.700 km):
  - **Nội đô Hà Nội / TP.HCM (Shopee Express Hỏa tốc / TikiNOW / GrabExpress):** Cam kết SLA **2 giờ – 24 giờ** (`promised_hours` thay vì `promised_days`), rủi ro trễ phụ thuộc khung giờ cắt chuyến (cut-off time 11:00 / 16:00), kẹt xe giờ cao điểm và mưa ngập đô thị.
  - **Liên tỉnh / Tuyến miền núi – hải đảo (Tây Bắc, Tây Nguyên, ĐBSCL, Phú Quốc):** Cam kết 3–6 ngày, tương đồng trực tiếp với nhóm `long_interstate_corridor` và `Remote (North/Northeast)` trên Olist.
- **Chuyển giao kỹ thuật:** Tách đặc trưng `km_per_promised_day` thành `km_per_promised_hour` kết hợp cờ `is_same_city_hub` (HN/HCM) và áp dụng **ngưỡng riêng theo 2 chế độ Nội đô vs. Liên tỉnh** (rút trực tiếp từ bài học bất bình đẳng RQ4 trên Olist).

### 6.2. Rủi ro Hoàn hàng / Bom hàng Thanh toán Khi Nhận Hàng (COD)
- Trên Olist, thanh toán chủ yếu là `credit_card` (~74%) và `boleto` (~20%, trả trước trước khi duyệt đơn) nên không có chi phí hoàn hàng COD.
- Tại Việt Nam, tỷ trọng **COD** vẫn chiếm tỷ lệ lớn ở khu vực tỉnh lẻ và kênh bán hàng qua livestream (TikTok Shop). Khi giao trễ quá hạn cam kết, xác suất khách **từ chối nhận hàng (RTS — Return to Seller)** tăng vọt: sàn và nhà bán không chỉ mất uy tín/đánh giá 1 sao mà còn gánh thêm **cước vận chuyển 2 chiều + chi phí lưu kho hoàn + rủi ro hư hỏng hàng**. Do đó, cần bổ sung đặc trưng `is_cod`, `customer_past_rts_rate` (chống rò rỉ theo thời gian) và nâng hệ số phạt $\text{FN}$ cho đơn COD giá trị cao.

### 6.3. Biến động Mùa vụ Đột biến: Ngày đôi (Mega Sales), Tết Nguyên Đán & Mùa Mưa Bão
- Tương tự hiện tượng cao điểm Black Friday / đình công vận tải 02–05/2018 làm dịch chuyển mạnh `purchase_month` (đặc trưng SHAP hạng #2 trên Olist), sàn TMĐT Việt Nam chịu **3 cú sốc tải lượng tuần hoàn**:
  1. **Siêu sale ngày đôi (`9.9`, `10.10`, `11.11`, `12.12`) & ngày lương về (`15`, `25` hàng tháng):** Lượng đơn tăng gấp 3–10× trong 24 giờ, gây dồn ứ ngay tại khâu đóng gói của shop (`seller_past_orders` & `seller_daily_backlog_7d`).
  2. **Cao điểm cận Tết Nguyên Đán (2–3 tuần trước Tết):** Thiếu hụt tài xế giao hàng và cắt tuyến liên tỉnh sớm.
  3. **Mùa mưa bão miền Trung (tháng 9–11):** Chia cắt quốc lộ 1A / đường sắt Bắc–Nam, tương đương cú sốc ngoại sinh hậu duyệt.
- **Chuyển giao kỹ thuật:** Bổ sung cờ `is_mega_sale_window`, `days_to_tet`, chỉ số tải lượng thời gian thực của kho trung chuyển (`hub_backlog_ratio_24h`), và **tái hiệu chỉnh ngưỡng $t^*$ theo cửa sổ trượt 14–30 ngày** thay vì giữ ngưỡng tĩnh nhiều tháng.

### 6.4. Bảng Xoay Tỷ lệ Chi phí (`3:1` / `5:1` / `10:1`) Theo Phân khúc TMĐT Việt Nam

Dựa trên kết quả khảo sát độ nhạy thực nghiệm trên tập Val của Champion (`mlp__default__oof_5fold_sigmoid`), doanh nghiệp TMĐT Việt Nam có thể xoay trực tiếp tỷ lệ chi phí `C(FN) : C(FP)` theo biên lợi nhuận và độ nhạy cảm của từng ngành hàng mà **không cần huấn luyện lại mô hình** (chỉ dịch chuyển ngưỡng $t^*$ trên xác suất đã hiệu chỉnh):

| Tỷ lệ Chi phí `FN : FP` | Ngưỡng Bayes $t^*_{\text{Bayes}}$ | Ngưỡng thực nghiệm Olist ($t^*$) | Mức tiết kiệm trên Val (vs. No-Action) | Ứng dụng Khuyến nghị cho Sàn TMĐT Việt Nam |
| :---: | :---: | :---: | :---: | :--- |
| **`3 : 1`** | `0.2500` | **`0.31`** | `+0.53%` (cờ đỏ rất chọn lọc: `0.65%` đơn) | **Hàng tiêu dùng phổ thông, giá trị thấp (< 150k VNĐ, trả trước):** Ngân sách CSKH hạn hẹp, chỉ can thiệp tự động bằng tin nhắn/thông báo ứng dụng cho nhóm rủi ro cực cao để tránh loãng chi phí FP. |
| **`5 : 1`** *(Chuẩn chính)* | `0.1667` | **`0.21`** | `+4.49%` (cờ đỏ cân bằng: `5.48%` đơn) | **Đơn hàng sàn TMĐT tiêu chuẩn (thời trang, mỹ phẩm, gia dụng 200k–1tr VNĐ, COD phổ thông):** Cân bằng giữa chi phí gọi điện/voucher xin lỗi sớm và tổn thất hủy đơn / hoàn hàng COD / đánh giá 1 sao. |
| **`10 : 1`** | `0.0909` | **`0.14`** | **`+17.80%`** (cờ đỏ phủ rộng: `16.22%` đơn, bắt `50%` tổng đơn trễ) | **Khách hàng VIP / Mall chính hãng / Hàng giá trị cao (điện tử, đồ tươi sống, quà tặng cận Tết) hoặc COD liên tỉnh có rủi ro bom hàng lớn:** Chi phí mất khách hoặc hoàn hàng 2 chiều cực lớn, ưu tiên phủ sớm và điều phối hãng vận chuyển dự phòng ngay khi duyệt đơn. |
