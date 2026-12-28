# MÔ TẢ DỰ ÁN: DỰ ĐOÁN SỚM GIAO HÀNG TRỄ TRÊN SÀN OLIST BẰNG PHÂN LỚP TỐI ƯU CHI PHÍ 
Học phần: Khai thác dữ liệu — Lớp 115

Giảng viên hướng dẫn: TS. Tăng Lê Ngọc Gia Huy

Phương án đã chốt: Phương án 1 — Tập trung toàn lực trên bộ dữ liệu đa bảng Olist (~96.470 đơn, 8 bảng quan hệ), đồng thời xây dựng tiểu mục Thảo luận liên hệ thực tiễn vận hành và ma trận chi phí sang bối cảnh sàn TMĐT Việt Nam (Shopee, TikTok Shop, Lazada, Tiki).

## 1. Phát biểu bài toán
- **Mốc dự đoán:** order_approved_at (ngay khi đơn hàng được duyệt thanh toán).
- **Biến mục tiêu ($y$): ** $y = 1$ nếu date(order_delivered_customer_date) > date(order_estimated_delivery_date) (theo ngày lịch), $y = 0$ nếu giao đúng hoặc sớm hẹn.

-  **Hàm chi phí nghiệp vụ: ** $\text{Total Cost} = 5 \times \text{FN} + 1 \times \text{FP}$ (kèm khảo sát độ nhạy $3:1$ và $10:1$).

## 2. Hệ thống câu hỏi nghiên cứu (RQ1–RQ4)

-  **RQ1 (Dữ liệu & đặc trưng):** Tích hợp 8 bảng và thiết kế đặc trưng (Haversine, áp lực km/ngày, tỷ lệ trễ lịch sử nhà bán khử right-censoring) cải thiện PR-AUC và Tổng chi phí bao nhiêu so với dữ liệu thô bảng đơn hàng?

-  **RQ2 (Overfitting & mô hình):** Pre-pruning và Post-pruning (ccp_alpha) kiểm soát quá khớp Decision Tree ra sao; giữa 5 họ mô hình Chương 4 (DT, NB, LR, PyTorch MLP, RF) và Rule Baseline, mô hình nào tối ưu nhất?

-  **RQ3 (Ý nghĩa thống kê & chi phí):** Mô hình vô địch (chọn trên Val) có vượt trội có ý nghĩa thống kê ($p < 0.01$, Paired Bootstrap $b=10.000$, hiệu chỉnh Holm–Bonferroni) so với CART mặc định và mô hình diễn giải mạnh nhất trên Test hay không?

-  **RQ4 (Công bằng vùng miền – Fairness):** FNR và FPR có chênh lệch đáng kể giữa nhóm bang trung tâm (SP, RJ) và vùng xa (Bắc/Đông Bắc Brazil) không?""")