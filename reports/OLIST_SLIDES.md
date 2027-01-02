# Dàn ý 24 Slide Thuyết trình (20 Chính + 4 Backup Q&A), Speaker Notes & Bộ 10 Câu Phản biện

- **Đề tài:** DỰ ĐOÁN SỚM GIAO HÀNG TRỄ TRÊN SÀN OLIST BẰNG PHÂN LỚP TỐI ƯU CHI PHÍ | **GVHD:** TS. Tăng Lê Ngọc Gia Huy | **Lớp:** 115
- **File trình chiếu offline:** `reports/OLIST_SLIDES.html` (Phím `←/→/Space` chuyển slide, phím **`G`** mở Grid Overview 24 slide, phím **`N`** bật/tắt Speaker Notes, phím **`T`** đổi Dark/Light mode M1 UTH Forest).
- **Run IDs kiểm chứng:** P5=`20270102_123730_0a60a3`, P6=`20270102_141934_c6d62d`, P7=`20270102_145251_309f6d`.

---

## Bộ 10 Câu hỏi Phản biện Dự kiến & Gợi ý Trả lời Có Dẫn chứng Số liệu

1. **Tại sao không dùng Accuracy để đánh giá mô hình?**  
   Vì tỷ lệ giao trễ trên Test chỉ `4,26%` (`620/14.563` đơn). Một mô hình vô dụng đoán toàn `0` đã đạt Accuracy `95,74%` nhưng bỏ sót 100% đơn trễ (chịu Cost `3.100`). Do đó dự án dùng **PR-AUC** làm chỉ số xếp hạng chính và **Total Cost = 5×FN + 1×FP** làm chỉ số quyết định.
2. **Làm sao đảm bảo tuyệt đối không có rò rỉ dữ liệu (Data Leakage)?**  
   Áp dụng khóa 3 lớp: (1) loại `10` cột hậu duyệt và toàn bộ bảng `reviews`; (2) tính lịch sử nhà bán với xử lý **right-censoring** đúng mốc `order_approved_at` (chứng minh qua kiểm thử brute-force); (3) chia tập theo thời gian `70–15–15`, chạy `SMOTENC` và `OOF Calibration` hoàn toàn bên trong Train, và mở Test đúng 1 lần duy nhất.
3. **Tại sao Baseline 0 có ROC-AUC cao hơn nhẹ Champion trên đồ thị cũ nhưng lại thua rất nặng về chi phí?**  
   Baseline 0 là luật cứng trả về `{0, 1}` rời rạc nên chỉ có 1 điểm hoạt động duy nhất `(FPR = 48,04%, TPR = 81,0%)`. Việc nối thẳng 2 đoạn từ `(0,0)` tới `(1,1)` tạo diện tích hình thang ảo `0,6646`, trong khi thực tế Baseline 0 gây tới `6.698` báo động giả, đẩy Cost lên `7.288` (đắt gần gấp đôi Champion `3.683`).
4. **Tại sao SMOTENC lại cho kết quả chi phí kém hơn Default trên nhiều họ mô hình?**  
   `SMOTENC` tạo mẫu tổng hợp lớp thiểu số làm thay đổi phân phối tiên nghiệm từ `7,83%` lên 50%, khiến xác suất dự báo bị phồng nặng (ví dụ Naive Bayes SMOTENC có Val Cost lên tới `9.760`). Khi kết hợp hiệu chỉnh OOF + quét ngưỡng $t^*$, mô hình `default` giữ thứ tự xếp hạng tốt hơn mà không làm méo phân phối.
5. **Tại sao ngưỡng thực nghiệm trên Val ($t^* = 0,21$) lại cao hơn ngưỡng Bayes lý thuyết ($1/6 \approx 0,167$)?**  
   Do dịch chuyển tỷ lệ trễ theo thời gian: tập Train có tỷ lệ trễ `7,83%` (chứa đỉnh khủng hoảng `19,20%` tháng `2018-03`), còn tập Val hạ về `4,36%`. Xác suất đầu ra hơi cao hơn tần suất thực trên Val nên ngưỡng tối ưu dịch lên `+0,043` (nhất quán trên cả 3 tỷ lệ `3:1`, `5:1`, `10:1`).
6. **Tại sao trên tập Test, Cost của Champion (`3.683`) vẫn cao hơn mốc Không can thiệp (`3.100`)?**  
   Đây là minh chứng trung thực cho **SLA Regime Shift** hậu `2018-06-20`: Olist rút ngắn mạnh `promised_days` khiến nhóm `tight_sla_regime_shift` gây `61,31%` lỗi FN và đẩy tỷ lệ kích hoạt Baseline 0 lên `49,4%`. Nhóm giữ nguyên ngưỡng khóa $t^*=0,21$ từ Val (tuyệt đối không tinh chỉnh lại trên Test để tránh leakage) và chứng minh bằng Paired Bootstrap rằng Champion vẫn là mô hình tốt nhất (`-49,46%` vs. Baseline 0, `-11,42%` vs. Raw CART, `-10,59%` vs. LR L1).
7. **Tại sao chọn PyTorch MLP thay vì Logistic Regression L1 dù LR L1 có Val PR-AUC cao hơn nhẹ ở ngưỡng 0,5?**  
   Champion được chọn nhất quán theo quy tắc khóa trước là **Val Total Cost thấp nhất sau hiệu chỉnh OOF và quét ngưỡng** (`MLP = 2.999` vs. `LR L1 = 3.001`). Trên tập Test độc lập, quyết định này được kiểm chứng hoàn toàn đúng: MLP vượt LR L1 có ý nghĩa thống kê ở cả PR-AUC (`+0,0117`, `p = 0,0004`) lẫn Cost (`-10,59%`, `p = 0,0004`).
8. **PyTorch MLP có bị quá khớp hay quá nặng để triển khai offline không?**  
   Không. Mạng gọn chỉ có `6.465` tham số huấn luyện, dùng `BatchNorm1d`, `Dropout(0,2)`, `weight_decay=1e-3`, Early Stopping dừng tại Epoch `17/24`. Toàn bộ pipeline tiền xử lý + MLP + Platt Sigmoid nén `joblib` chỉ nặng **`44,5 KB`**.
9. **Kết quả kiểm toán Công bằng vùng miền (RQ4) cho thấy điều gì và cách xử lý?**  
   Dùng 1 ngưỡng toàn cục $t^*=0,21$ gây bất bình đẳng rõ rệt: vùng xa `North/Northeast` chịu FPR `32,31%` (so với Core `SP, RJ` chỉ `3,44%`, $z=37,43, p<0,0001$), ngược lại `SP, RJ` bị bỏ sót FNR `87,14%`. Giải pháp là tối ưu **ngưỡng riêng theo nhóm vùng địa lý** ($t^*_{\text{Core}} < t^*_{\text{Remote}}$) để cân bằng Equalized Odds.
10. **Nếu triển khai cho sàn TMĐT Việt Nam (Shopee/Lazada/TikTok Shop) cần thay đổi gì quan trọng nhất?**  
   Cần 4 điều chỉnh: (1) tách SLA nội đô tính theo giờ (`km/giờ`) với liên tỉnh tính theo ngày; (2) bổ sung yếu tố hoàn hàng **COD (RTS)** nâng phạt FN cho đơn COD giá trị cao; (3) gắn cờ cao điểm ngày đôi (`9.9/11.11/12.12`), Tết và bão miền Trung; (4) tái hiệu chỉnh ngưỡng $t^*$ định kỳ 14–30 ngày và xoay tỷ lệ `3:1 / 5:1 / 10:1` theo ngành hàng.
