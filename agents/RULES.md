# QUY TẮC LẬP TRÌNH, CHỐNG RÒ RỈ VÀ QUẢN TRỊ CHẤT LƯỢNG (TEAM RULES)

## Quy tắc 1: Chống rò rỉ dữ liệu 3 tầng (Tuyệt đối không vi phạm)
1. **Tầng biến:** Cấm tuyệt đối `order_delivered_carrier_date`, `order_delivered_customer_date` (sau khi tạo nhãn $y$ và tính lịch sử seller), `actual_delivery_days`, `review_score` và toàn bộ bảng `olist_order_reviews_dataset.csv`.
2. **Tầng thời gian:** Chia cố định **Temporal Split 70–15–15** trước mọi phép fit. Mọi Imputer, Encoder, Winsorizer, Scaler, `SMOTENC` và `OOF Calibration` chỉ được fit bên trong **Train (70%)**.
3. **Tầng kiểm định:** Tập **Test (15%)** khóa kín hoàn toàn — chỉ mở **đúng 1 lần duy nhất** cho mô hình vô địch đã chốt trên Val. Cấm dò siêu tham số hay chọn ngưỡng trên Test.

## Quy tắc 2: 6 Bẫy dữ liệu Olist đã kiểm toán (Bắt buộc xử lý ở Phase 1–3)
1. **UTF-8 BOM:** Luôn đọc CSV với `encoding="utf-8-sig"` vì `product_category_name_translation.csv` chứa BOM (`\ufeff`).
2. **Mã bưu chính có số 0 đầu:** Luôn đọc các cột `*_zip_code_prefix` với `dtype=str` (đủ 5 ký tự) để không mất số 0 đầu của bang São Paulo.
3. **Tọa độ ngoại lai & thiếu zip:** `olist_geolocation_dataset.csv` có 29 điểm nằm ngoài khung lãnh thổ Brazil (`lat [-35, 6]`, `lng [-75, -30]`) và thiếu 278 zip khách hàng / 7 zip seller — phải lọc khung Brazil trước khi lấy `Median(lat, lng)` và fallback theo trung vị bang/Imputer kèm cờ thiếu.
4. **Chính tả cột gốc:** `olist_products_dataset.csv` dùng tên gốc `product_name_lenght`, `product_description_lenght` và có 4 sản phẩm `product_weight_g == 0` + 2 sản phẩm thiếu kích thước/khối lượng.
5. **2 ngành hàng chưa dịch & 1 đơn thiếu payment:** Ánh xạ bổ sung `pc_gamer` và `portateis_cozinha_e_preparadores_de_alimentos` từ `config.yaml`; Left Join `payments` và điền 1 đơn thiếu payment bằng `price + freight`.
6. **1.275 đơn nhiều nhà bán (1,32%):** Áp nguyên tắc nút cổ chai `max(distance_km)`, `max(shipping_limit_days)`, `max(seller_past_late_rate)`.

## Quy tắc 3: Cấu trúc mô-đun & Docstring 5W1H
- Không lặp lại logic dài giữa `notebooks/` và `src/`. Notebook chỉ gọi hàm từ `src/` và hiển thị bảng/biểu đồ.
- Mỗi thuật toán nằm gọn trong `src/model/<thuat_toan>.py` và đăng ký qua lazy import tại `src/model/__init__.py`.
- Mọi hàm public trong `src/` phải có docstring ngắn gọn theo cấu trúc **5W1H** (`What`, `Why`, `Input`, `Output`, `How`).

## Quy tắc 4: Tái lập & Trung thực thực nghiệm
- Cố định `random_state = 42` qua `src.utils.set_global_seeds(42)` từ `config.yaml`.
- Không tự điền/bịa số liệu: mọi bảng trong `reports/metrics/` và biểu đồ $\ge 300$ DPI trong `reports/figures/` phải sinh trực tiếp từ code chạy trên dữ liệu thật và gắn `Run_ID`.

## Quy tắc 5: Quy trình Git & Bàn giao cuốn chiếu
- Cấm push trực tiếp vào `main`. Mọi thay đổi đều đi qua Pull Request vào `dev` và có tối thiểu 1 thành viên (người nhận bàn giao kế tiếp) review trước khi merge:
  - **Phase 0 (TV1 — Hạnh Nguyên):** Khởi tạo `main` & `dev`.
  - **Phase 1–3 (TV3 — Anh Khôi):** Tách nhánh `feat/tv3-phase1-3-data-eda-fe` → PR vào `dev` (Hạnh Nguyên review Sync Gate 1).
  - **Phase 4–7 (TV1 — Hạnh Nguyên):** Tách nhánh `feat/tv1-phase4-7-modeling-eval-explain` → PR vào `dev` (Việt Nhật review Sync Gate 2).
  - **Phase 8 (TV2 — Việt Nhật):** Tách nhánh `feat/tv2-phase8-demo-report` → PR vào `dev` (Hạnh Nguyên review Sync Gate 3 trước khi merge `dev` → `main`).
- Luôn chạy `pytest -v` xanh 100% trước khi mở Pull Request.