# Mô tả Tổng quan Dự án (`PROJECT_DESCRIPTION.md`)

- **Tên đề tài:** Dự đoán sớm giao hàng trễ trên sàn Olist bằng phân lớp tối ưu chi phí (*Early Late-Delivery Prediction on Olist via Cost-Sensitive Classification*)
- **Đơn vị:** Viện Công nghệ Thông tin và Điện – Điện tử, Trường Đại học Giao thông Vận tải TP. Hồ Chí Minh (UTH)
- **Học phần:** Khai phá dữ liệu — Mã lớp học phần `115`
- **Giảng viên hướng dẫn:** TS. Tăng Lê Ngọc Gia Huy
- **Nhóm sinh viên thực hiện:** Trần Thị Hạnh Nguyên (`075306005389`), Nguyễn Trần Việt Nhật (`064206001079`), Nguyễn Anh Khôi (`079206037500`)

---

## 1. Mục tiêu Bài toán

Xây dựng hệ thống học máy dự báo sớm đơn hàng có nguy cơ giao trễ ngay tại thời điểm duyệt thanh toán (`order_approved_at`) trên dữ liệu giao dịch đa bảng của Olist (Brazil), nhằm hỗ trợ đội ngũ CSKH/Logistics can thiệp chủ động trước khi đơn rời kho. Trọng tâm phương pháp gồm:

1. **Chống rò rỉ dữ liệu 3 lớp:** Loại bỏ tuyệt đối 10 cột hậu duyệt và bảng `reviews`; tính lịch sử nhà bán với xử lý **right-censoring** đúng thời điểm; chia tập thời gian khóa chặt `70–15–15` (`train <= 2018-04-15 < val <= 2018-06-20 < test`).
2. **Tối ưu chi phí bất đối xứng (`5 × FN + 1 × FP`):** Đối chứng 2 mốc Baseline và 5 họ mô hình Chương 4 (`Decision Tree`, `Gaussian Naive Bayes`, `Logistic Regression L1/L2`, `PyTorch MLP 6 bước`, `Random Forest`) $\times$ 3 chiến lược mất cân bằng (`default`, `cost_weighted`, `smotenc`), kết hợp hiệu chỉnh xác suất OOF (Platt Sigmoid / Isotonic) và quét ngưỡng tối ưu $t^*$ đối chiếu ngưỡng Bayes $1/6$ cùng khảo sát độ nhạy `3:1 / 5:1 / 10:1`.
3. **Kiểm định thống kê chặt chẽ:** Mở tập Test đúng 1 lần duy nhất, chạy **Paired Bootstrap** ($b = 10.000, \alpha = 0,01$, hiệu chỉnh **Holm–Bonferroni**) và kiểm định **Two-Proportion Z-test** cho công bằng vùng miền (RQ4).
4. **Diễn giải minh bạch & Chuyển giao thực tiễn:** Diễn giải 3 lớp (luật cây CART, trọng số Log-Odds LR L1, Global & Local SHAP `PermutationExplainer`), phân tích lỗi FN/FP, Model Card 6 mục và khung 4 điều chỉnh chuyển giao sang sàn TMĐT Việt Nam (Shopee, Lazada, Tiki, TikTok Shop).

---

## 2. Khả năng Tái lập & Báo cáo Động 100%

Toàn bộ dự án khóa hạt giống `random_state = 42`, theo dõi bằng `RunTracker`, kiểm chứng tự động bằng bộ kiểm thử `pytest`, và xuất đồng bộ báo cáo LaTeX PDF (`latex_report/OLIST_FINAL_REPORT.pdf`), HTML tương tác (`reports/OLIST_FINAL_REPORT.html`), Markdown (`docs/FINAL_REPORT.md`) và Slide 16:9 (`reports/OLIST_SLIDES.html`) trực tiếp từ một nguồn dữ liệu thực nghiệm duy nhất (`reports/report_context.json`).
