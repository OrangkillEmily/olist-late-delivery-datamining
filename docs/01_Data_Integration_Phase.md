# Phase 1: Tích hợp 8 bảng dữ liệu và chặn rò rỉ tầng 1

Chạy: `python -m src.data_integration`, kiểm thử: `pytest tests/test_phase1_integration_leakage.py -v`.

## Thời điểm dự đoán ($T_0$)
- $T_0 =$ `order_approved_at` (thời điểm duyệt thanh toán).
- 14 đơn hợp lệ bị thiếu `order_approved_at` được điền bằng `order_purchase_timestamp` và đánh cờ `is_approved_at_missing = 1`.

## Xử lý 6 bẫy dữ liệu Olist
1. **UTF-8 BOM:** Đọc toàn bộ CSV với `encoding="utf-8-sig"` theo `config.yaml` (`product_category_name_translation.csv` chứa BOM).
2. **Mã bưu chính có số 0 đầu:** Đọc các cột `*_zip_code_prefix` với `dtype=str` và chuẩn hóa `zfill(5)` để giữ nguyên mã 5 ký tự (ví dụ vùng São Paulo `01xxx`).
3. **Tọa độ ngoại lai & thiếu zip:** Lọc `olist_geolocation_dataset.csv` trong khung lãnh thổ Brazil (`lat [-35, 6]`, `lng [-75, -30]`) loại 29 điểm ngoại lai trước khi lấy `Median(lat, lng)` theo `geolocation_zip_code_prefix` (tránh nhân bản dòng khi nối bảng). Các đơn thiếu tọa độ zip (477 đơn) giữ `NaN` ở `distance_km` kèm cờ `distance_missing = 1` để Imputer ở Phase 3 xử lý chỉ trên Train.
4. **Chính tả cột & khối lượng thiếu/bằng 0:** Giữ đúng schema `product_name_lenght`, `product_description_lenght`; chuyển 4 sản phẩm có `product_weight_g <= 0` thành `NaN` trong `translate_products()` và dùng `sum(min_count=1)` khi tổng hợp để giữ nguyên `NaN` cho Imputer Train-only (22 đơn thiếu `total_weight_g` — gồm 16 đơn thiếu gốc + 6 đơn có sản phẩm 0 g — và 16 đơn thiếu `total_volume_cm3`).
5. **Ngành hàng thiếu dịch & thiếu payment:** Áp dụng `category_fallback_map` trong `config.yaml` (`pc_gamer` và `portateis_cozinha_e_preparadores_de_alimentos`); Left Join `order_payments` và điền 1 đơn thiếu thanh toán bằng `total_price + total_freight`.
6. **Đơn nhiều nhà bán (1,32%):** Chọn `main_seller_id`, `seller_state`, `product_category` theo tổng `price` lớn nhất; áp dụng nguyên tắc nút cổ chai `max(distance_km)` và `max(shipping_limit_days)`.

## Chặn rò rỉ & định nghĩa nhãn `is_late`
- Lọc `order_status == "delivered"`, loại 8 đơn thiếu `order_delivered_customer_date`: còn **96.470** đơn hợp lệ.
- Nhãn `is_late = 1` nếu `date(order_delivered_customer_date) > date(order_estimated_delivery_date)` (so theo ngày lịch), tỷ lệ trễ **6,77%** (6.534 / 96.470).
- Loại hoàn toàn `olist_order_reviews_dataset.csv`, `order_delivered_carrier_date`, `actual_delivery_days`, `delivery_delay_days`.
- Kiểm tra `assert df["order_id"].is_unique` sau mọi phép nối.

## Đầu ra
- `data/interim/master_orders.parquet`: 96.470 dòng × 23 cột (không chứa cột cấm).
- `data/interim/order_outcomes.parquet`: ngày giao và ngày hứa, tách riêng cho Phase 3 tính lịch sử người bán.
- `data/interim/order_seller_pairs.parquet`: cặp `(order_id, seller_id)` duy nhất phục vụ nguyên tắc nút cổ chai `max(seller_past_late_rate)` ở Phase 3.
- `data/processed/sample_1000.csv`: mẫu 1.000 dòng (`random_state=42`).
