# Phase 3a: Kỹ thuật đặc trưng và khử Right-Censoring

Chạy: `python -m src.features` (sau Phase 1 và 2). Kiểm thử: `pytest tests/test_phase3_features_right_censoring.py -v`.

## 5 nhóm đặc trưng (`FEATURES` trong `src/features.py`)
1. **Không gian (8 biến):** `distance_km`, `distance_missing`, `is_same_state`, `is_same_city` (chuẩn hóa bỏ dấu tiếng Bồ Đào Nha), `seller_region`, `customer_region` (5 vùng vĩ mô Brazil), `seller_state`, `customer_state`.
2. **Thời gian (8 biến):** `promised_days`, `approval_delay_hours`, `shipping_limit_days`, `purchase_month`, `purchase_dayofweek`, `purchase_hour`, `is_weekend`, `is_approved_at_missing`.
3. **Vật lý & Kinh tế (11 biến):** `total_price`, `total_freight`, `freight_ratio`, `total_weight_g`, `volume_cm3`, `density`, `n_items`, `n_sellers`, `max_installments`, `product_category`, `payment_type`.
4. **Lịch sử nhà bán khử Right-Censoring & nút cổ chai (2 biến):** `seller_past_orders`, `seller_past_late_rate`.
5. **Tương tác (2 biến):** `km_per_promised_day = distance_km / max(promised_days, 1)`, `freight_per_km = total_freight / max(distance_km, 1)`.

## Cơ chế khử Right-Censoring & Nút cổ chai đa nhà bán
Tại thời điểm duyệt $T_0$ của đơn hiện tại, với từng nhà bán $s$ tham gia đơn đó, chỉ đếm các đơn trước đó của $s$ đã biết chắc nhãn tại $T_0$:
- **Đơn đúng hạn (`is_late = 0`):** `order_delivered_customer_date < T0`.
- **Đơn trễ (`is_late = 1`):** `date(T0) > date(order_estimated_delivery_date)` (tức từ `00:00` ngày sau ngày hứa giao, kể cả khi đơn vẫn đang trên đường giao).
- Không bao giờ tự đếm chính đơn hiện tại.
- Làm mượt Bayesian/Laplace: `seller_past_late_rate = (n_late + m * prior) / (n_known + m)` với `m = 10.0` (`config.yaml: features.seller_smoothing_m`) và `prior = 0.078309` (trung bình `is_late` tính **chỉ trên Train**).
- Với 1,32% đơn nhiều nhà bán, áp dụng nguyên tắc nút cổ chai `max(seller_past_late_rate)` trên các nhà bán của đơn.

## Đầu ra Data Contract Freeze (Handoff 1)
- `data/processed/train.parquet`: `(67.502, 35)`
- `data/processed/val.parquet`: `(14.405, 35)`
- `data/processed/test.parquet`: `(14.563, 35)`
  - Cột meta: `order_id`, `main_seller_id`, `prediction_time`, **`is_late`**.
  - 31 cột đặc trưng trong `FEATURES`, 0 cột cấm, tách chặt theo thời gian (`train.max < val.min` và `val.max < test.min`).
- `data/processed/seller_latest_stats.parquet`: trạng thái cuối tập dữ liệu theo từng `seller_id` (chỉ dùng cho Demo Streamlit ở Phase 8).

## Xử lý giá trị phi logic từ kiểm toán Phase 2
- **4 sản phẩm `product_weight_g == 0` (ảnh hưởng 6 đơn ở Test):** Trong `src/data_integration.py` (`translate_products`) và phòng thủ thêm trong `DomainCleaner`, các giá trị `product_weight_g <= 0` được chuyển về `NaN` (thay vì giữ `0` gây `density == 0`) để Imputer Train-only điền theo trung vị `product_category`, bật cờ `weight_missing = 1` và tính lại `density = total_weight_g / volume_cm3`.

