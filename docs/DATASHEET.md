# Datasheet: Bộ dữ liệu Olist sau tích hợp

- **Nguồn:** Brazilian E-Commerce Public Dataset by Olist (Kaggle `olistbr/brazilian-ecommerce`, giai đoạn 09/2016–08/2018, ID đã băm ẩn danh).
- **Giấy phép:** CC BY-NC-SA 4.0 (chỉ dùng cho mục đích học thuật, ghi rõ nguồn, không dùng thương mại).
- **Đơn vị quan sát:** 1 đơn hàng đã giao (`order_status == "delivered"` và có `order_delivered_customer_date`), tổng cộng **96.470 đơn**.
- **Thời điểm dự đoán ($T_0$):** `order_approved_at` (fallback `order_purchase_timestamp` cho 14 đơn thiếu).
- **Biến mục tiêu (`is_late`):** Nhị phân `0/1`, bằng `1` khi `date(order_delivered_customer_date) > date(order_estimated_delivery_date)` (tỷ lệ trễ toàn cục **6,77%**).
- **Bảng tham gia tích hợp (8 bảng):** `orders`, `customers`, `geolocation`, `order_items`, `order_payments`, `products`, `sellers`, `category_translation`. Bảng `olist_order_reviews_dataset.csv` bị loại hoàn toàn để tránh target leakage.
- **Chất lượng & hạn chế đã kiểm toán:**
  - Chỉ giữ đơn đã giao nên các đơn thất lạc/hủy chưa giao không nằm trong mẫu đánh giá.
  - Có sự dịch chuyển phân phối theo thời gian (đỉnh trễ 11/2017 Black Friday và 02–03/2018; đình công tài xế tải 05/2018).
  - Tọa độ tính theo trung vị `zip_code_prefix` trong khung Brazil; khoảng cách là đường chim bay (Haversine), 477 đơn thiếu zip trong bảng geolocation được đánh cờ `distance_missing = 1`.
- **Phạm vi sử dụng:** Bài tập học phần Khai thác dữ liệu; không dùng để đánh giá hay xử phạt cá nhân người bán.
