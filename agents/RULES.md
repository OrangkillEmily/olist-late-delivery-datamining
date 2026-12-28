# QUY TẮC LẬP TRÌNH, CHỐNG RÒ RỈ VÀ TEAM RULES
## QUY TẮC 1: CHỐNG RÒ RỈ DỰ LIỆU 3 TẦNG (TUYỆT ĐỐI KO VI PHẠM)
- Tầng biến: Cấm tuyệt đối order_delivered_carrier_date, order_delivered_customer_date (sau khi tạo nhãn $y$), actual_delivery_days, review_score và toàn bộ bảng olist_order_reviews.

- Tầng thời gian: Chia cố định Temporal Split 70–15–15 trước mọi phép fit. Mọi Imputer, Encoder, Winsorizer, Scaler, SMOTENC và OOF Calibration chỉ được fit bên trong Train (70%).

- Tầng kiểm định: Tập Test (15%) khóa kín hoàn toàn — chỉ mở đúng 1 lần duy nhất cho mô hình vô địch đã chốt trên Val. Cấm dò siêu tham số hay chọn ngưỡng trên Test.

## Quy tắc 2: 6 Bẫy dữ liệu Olist đã kiểm toán (Phải xử lý đúng trong Phase 1–3)

- UTF-8 BOM: Luôn đọc CSV với encoding="utf-8-sig" vì product_category_name_translation.csv chứa BOM (\\ufeff).

- Mã bưu chính có số 0 đầu: Luôn đọc các cột *_zip_code_prefix với dtype=str (đủ 5 ký tự) để không bị mất số 0 đầu của bang São Paulo.

- Tọa độ ngoại lai & thiếu zip: olist_geolocation_dataset.csv có 29 điểm nằm ngoài khung lãnh thổ Brazil (lat [-35, 6], lng [-75, -30]) và thiếu 278 zip khách hàng / 7 zip seller — phải lọc khung Brazil trước khi lấy Median(lat, lng) và fallback theo trung vị bang/Imputer kèm cờ thiếu.

- Chính tả cột gốc: olist_products_dataset.csv dùng tên gốc product_name_lenght, product_description_lenght và có 4 sản phẩm product_weight_g == 0 + 2 sản phẩm thiếu kích thước/khối lượng.

- 2 ngành hàng chưa dịch & 1 đơn thiếu payment: Ánh xạ bổ sung pc_gamer và portateis_cozinha_e_preparadores_de_alimentos từ config.yaml; Left Join payments và điền 1 đơn thiếu payment bằng price + freight.

- 1.275 đơn nhiều nhà bán (1,32%): Áp nguyên tắc nút cổ chai max(distance_km), max(shipping_limit_days), max(seller_past_late_rate).

## Quy tắc 3: Cấu trúc mô-đun & Docstring 5W1H

- Không lặp lại logic dài giữa notebooks/ và src/. Notebook chỉ gọi hàm từ src/ và hiển thị bảng/biểu đồ.

- Mỗi thuật toán nằm gọn trong src/model/<thuat_toan>.py và đăng ký tại src/model/__init__.py.

- Mọi hàm public trong src/ phải có docstring ngắn gọn theo cấu trúc 5W1H (What, Why, Input, Output, How).

## Quy tắc 4: Tái lập & Trung thực thực nghiệm

- Cố định random_state = 42 qua src.utils.set_global_seeds(42) từ config.yaml.

- Không tự điền/bịa số liệu: mọi bảng trong reports/metrics/ và biểu đồ $\ge 300$ DPI trong reports/figures/ phải sinh trực tiếp từ code chạy trên dữ liệu thật và gắn Run_ID.

## Quy tắc 5: Quy trình Git nhóm 3 người
- Cấm push trực tiếp vào main.

- Mọi nhánh tính năng tách từ dev mới nhất (feat/tv1-..., feat/tv2-..., feat/tv3-...) và gộp qua Pull Request có tối thiểu 1 thành viên review.

- Luôn chạy pytest -v xanh 100% trước khi mở Pull Request.
""")
