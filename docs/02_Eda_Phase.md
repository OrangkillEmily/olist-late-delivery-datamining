# Phase 2: Kiểm toán dữ liệu bẩn (EDA) và chốt mốc chia 70–15–15

Chạy: `python -m src.eda` (sau Phase 1).

## Mốc chia Temporal Split 70–15–15 (đã khóa vào `config.yaml`)
- `split.train_end_date`: **`2018-04-15`** (Train: `prediction_time < 2018-04-16`)
- `split.val_end_date`: **`2018-06-20`** (Val: `2018-04-16` đến hết `2018-06-20`; Test: từ `2018-06-21`)

| Tập | Khoảng `prediction_time` | Số đơn | Tỷ lệ chia | Số đơn trễ | Tỷ lệ trễ (`is_late=1`) |
|---|---|---:|---:|---:|---:|
| Train | trước `2018-04-16` | 67.502 | 69,97% | 5.286 | 7,83% |
| Val | `2018-04-16` – `2018-06-20` | 14.405 | 14,93% | 628 | 4,36% |
| Test | từ `2018-06-21` | 14.563 | 15,10% | 620 | 4,26% |

## Tóm tắt kiểm toán dữ liệu bẩn (`eda_data_quality_audit.csv`)
- `geolocation`: 29 điểm ngoài khung Brazil (`lat [-35, 6]`, `lng [-75, -30]`) và 261.831 dòng trùng lặp chính xác.
- `customers` / `sellers`: 279 mã zip khách hàng và 7 mã zip nhà bán không có trong bảng `geolocation` → tạo 477 đơn thiếu `distance_km` (0,4945%) trong `master_orders`.
- `products`: 610 sản phẩm thiếu danh mục/kích thước văn bản, 2 sản phẩm thiếu khối lượng/kích thước vật lý (16 đơn thiếu `total_volume_cm3` trong `master_orders`), 4 sản phẩm có `product_weight_g == 0` (ảnh hưởng 6 đơn, đã được quy về `NaN` ở Phase 1 → tổng 22 đơn thiếu `total_weight_g` trong `master_orders`, khớp với `eda_data_quality_audit.csv`).
- Bất thường thời gian/giá trị: 1.350 đơn có `delivered_carrier < approved`, 23 đơn có `delivered_customer < delivered_carrier`, 114 đơn có `shipping_limit_days < 0`, 6 đơn có `estimated_days <= 0`. Các bản ghi này được giữ nguyên trong dữ liệu lịch sử (kèm kiểm toán minh bạch) để không làm méo phân phối thực tế.

## Phát hiện chính từ EDA (tính trên Train / toàn cục không nhìn trộm Val–Test)
- Tỷ lệ trễ theo tháng duyệt đạt đỉnh ở **11/2017** (12,23% — Black Friday) và **02–03/2018** (13,62% và 19,20%); tháng **05/2018** ghi nhận nhịp tăng cục bộ (6,54%) liên quan đình công tài xế tải Brazil cuối tháng 05/2018.
- Tỷ lệ trễ nền ở Train (7,83%) cao gần gấp đôi Val (4,36%) và Test (4,26%), cho thấy phân phối dịch chuyển theo thời gian — cần hiệu chỉnh xác suất (calibration) và tối ưu ngưỡng chi phí trên Val.
- Khoảng cách Haversine trung vị của đơn trễ (559 km) lớn hơn đơn đúng hạn (440 km); các tuyến liên bang tới vùng xa (như RJ, BA) có tỷ lệ trễ cao trên heatmap Train.
- `total_price` và `total_payment` có tương quan Spearman rất cao (0,99) — lưu ý đa cộng tuyến cho Naive Bayes / Logistic Regression ở Phase 5.

## Đầu ra
- `reports/metrics/eda_data_quality_audit.csv`, `eda_descriptive_statistics.csv`, `eda_monthly_late_rate.csv`, `eda_split_summary.csv` (đều gắn `run_id`).
- 5 biểu đồ $\ge 300$ DPI tại `reports/figures/eda/01_*.png` đến `05_*.png`.
