# Mô hình 3: Hồi quy Logistic Chính quy hóa L1/L2 (Logistic Regression)

> **Run_ID đối chiếu:** `20270102_123730_0a60a3` (`reports/metrics/val_model_comparison.csv`, `lr_log_odds_coefficients.csv`).

---

## 1. What — Thuật toán giải quyết việc gì?
`LogisticRegression` mô hình hóa trực tiếp log-odds của sự kiện giao trễ $\ln\frac{P(y=1\mid x)}{1-P(y=1\mid x)} = \beta_0 + \beta^\top x$ trên 64 đặc trưng đã chuẩn hóa (`Winsorize → log1p → StandardScaler → OneHot`), kết hợp chính quy hóa **L1 (Lasso)** hoặc **L2 (Ridge)** để kiểm soát đa cộng tuyến và tự động lọc đặc trưng nhiễu.

## 2. Why — Tại sao Logistic Regression lại dẫn đầu toàn bộ Phase 5?
Trên dữ liệu bảng logistics Olist có dịch chuyển phân phối theo thời gian (`Train 7,83% → Val 4,36%`), các mô hình cây/mạng phức tạp dễ học bám theo các đợt đột biến cục bộ ở Train (Black Friday 11/2017, đỉnh 02–03/2018). Ngược lại, **Logistic Regression L1 (`C = 0,1`)** có độ lệch thấp (low variance), giữ được các tín hiệu cấu trúc bền vững (cùng bang, số ngày hứa giao, áp lực km/ngày, phí vận chuyển, tỷ lệ trễ lịch sử nhà bán) và triệt tiêu **26/64 biến nhiễu về đúng `0,0`**!

## 3. Where — Cài đặt & Cấu hình
- **Mã nguồn:** `src/model/logistic_regression.py` (`build_logistic_regression()` tương thích cả `scikit-learn 1.4–1.9` lẫn `1.10+` dùng `alpha = 1/C`, `l1_ratio`, `solver="newton-cd"`; và `extract_log_odds_coefficients()`).
- **Cấu hình:** `config.yaml: models.logistic_regression`, lưới `(penalty, C)` trong `src/train.py`.
- **Đầu ra:** `reports/metrics/lr_log_odds_coefficients.csv`, `val_model_comparison.csv`, `reports/figures/training/04_calibration_curves.png`.

## 4. When — Khi nào nên và không nên dùng?
- **Nên dùng:** Khi cần mô hình vừa đạt **hiệu năng xếp hạng cao nhất (`PR-AUC = 0,1463`, `ROC-AUC = 0,7721`)**, vừa **diễn giải minh bạch 100% qua hệ số Log-Odds & Odds Ratio** cho quản lý vận hành và kiểm toán công bằng vùng miền.
- **Hạn chế:** Không tự học được tương tác phi tuyến bậc cao nếu chưa thiết kế đặc trưng tương tác trước (nhờ Phase 3 đã tạo sẵn `km_per_promised_day`, `freight_ratio`, `freight_per_km`, `density` nên hạn chế này được khắc phục rất tốt!).

## 5. Which — Lựa chọn siêu tham số & Top hệ số Log-Odds diễn giải
- **L1 vs. L2:** Trên cả `default` và `cost_weighted`, **`L1, C = 0,1`** đều đánh bại toàn bộ cấu hình L2 về `CV PR-AUC` (`0,1606` vs. tốt nhất L2 `0,1593`) đồng thời loại bỏ **26/64 đặc trưng dư thừa** (giữ lại đúng **38 biến** có hệ số khác 0 — đáng chú ý L1 tự nén `distance_km` về `0,0` vì `km_per_promised_day` và `is_same_state` đã nắm trọn thông tin khoảng cách!).
- **Top 10 hệ số Log-Odds lớn nhất (`lr_log_odds_coefficients.csv`):**

| Hạng | Đặc trưng | Log-Odds ($\beta$) | Odds Ratio ($e^\beta$) | Ý nghĩa nghiệp vụ Olist |
| ---: | :--- | ---: | ---: | :--- |
| 1 | `is_same_state` | **-0,6729** | 0,5102 | Giao nội bang giảm gần **49%** odds giao trễ |
| 2 | `promised_days` | **-0,6375** | 0,5286 | Hứa giao càng rộng (+1 SD) giảm **47%** odds trễ |
| 3 | `customer_region_central_west` | -0,5505 | 0,5766 | Vùng Trung-Tây có biên hứa giao an toàn hơn |
| 4 | `product_category_cool_stuff` | -0,3964 | 0,6728 | Ngành hàng ít gặp tắc nghẽn giao vận |
| 5 | `customer_region_south` | -0,3904 | 0,6768 | Khu vực miền Nam có hạ tầng giao vận ổn định |
| 6 | `km_per_promised_day` | **+0,3374** | **1,4013** | Áp lực km/ngày tăng +1 SD đẩy odds trễ lên **+40%** |
| 7 | `customer_state` (freq) | -0,2534 | 0,7762 | Bang khách hàng lớn (nhiều đơn, như SP) ít trễ hơn |
| 8 | `total_freight` | **+0,2300** | **1,2586** | Cước vận chuyển cao (+1 SD) tăng **+26%** odds trễ |
| 9 | `seller_past_late_rate` | **+0,2072** | **1,2302** | Nhà bán có lịch sử trễ cao tăng **+23%** odds trễ |
| 10 | `n_items` | -0,1772 | 0,8376 | Đơn nhiều món thường được sàn cộng thêm ngày hứa giao |

## 6. How — Kết quả thực nghiệm & OOF Calibration (`t = 0,5`)

| Chiến lược | Cấu hình tối ưu (CV) | CV PR-AUC (mean±std) | Val PR-AUC | Val ROC-AUC | Val F1@0.5 | Val Cost@0.5 | Val Brier | Val ECE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`default`** | **`L1, C=0.1`** | **0,1606 ± 0,0778** | **0,1463** | **0,7721** | 0,0095 | **3.128** | **0,0425** | **0,0490** |
| `cost_weighted` | `L1, C=0.1` | 0,1596 ± 0,0760 | 0,1410 | 0,7675 | **0,2225** | 3.415 | 0,1218 | 0,2585 |
| `smotenc` | `L2, C=0.01` | 0,1524 ± 0,0791 | 0,1243 | 0,7469 | 0,1518 | 5.711 | 0,2218 | 0,3842 |

- **Ghi nhận Calibration:** `LR default` chưa hiệu chỉnh (fit 100% Train) đã đạt `Brier = 0,0425, ECE = 0,0490` tốt hơn OOF 85/15 (`Brier = 0,0495`, do 15% cuối Train rơi vào đỉnh 02–03/2018). Ở ngưỡng mặc định `0,5`, mô hình chỉ cảnh báo 6 đơn vì phân phối xác suất tập trung dưới `0,4` → hứa hẹn giảm sâu chi phí khi quét ngưỡng $t^*$ ở Phase 6!
