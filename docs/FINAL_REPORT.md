# DỰ ĐOÁN SỚM GIAO HÀNG TRỄ TRÊN SÀN OLIST BẰNG PHÂN LỚP TỐI ƯU CHI PHÍ

- **Trường / Viện:** TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI TP.HCM — VIỆN CÔNG NGHỆ THÔNG TIN VÀ ĐIỆN – ĐIỆN TỬ
- **Môn học:** Khai phá dữ liệu (Mã lớp học phần: `115`) | **GVHD:** TS. Tăng Lê Ngọc Gia Huy
- **Thời điểm nộp:** TP. Hồ Chí Minh, ngày 5 tháng 1 năm 2027 | **Tái lập:** `seed = 42`
- **Nguồn số liệu đồng bộ:** `reports/report_context.json` (`Run IDs`: P5=`20270102_123730_0a60a3`, P6=`20270102_141934_c6d62d`, P7=`20270102_145251_309f6d`)

| MSSV | Họ và tên | Mức độ hoàn thành |
| :--- | :--- | :---: |
| `075306005389` | Trần Thị Hạnh Nguyên | 100% |
| `064206001079` | Nguyễn Trần Việt Nhật | 100% |
| `079206037500` | Nguyễn Anh Khôi | 100% |

---

## 1. Tóm tắt Kết quả Chính (Executive Summary)
- **Bài toán:** Dự báo sớm đơn giao hàng trễ trên sàn Olist (Brazil) ngay tại mốc duyệt thanh toán (`order_approved_at`) trên **96.470** đơn đã giao hợp lệ (tỷ lệ trễ **6,77%**), tối ưu hàm chi phí bất đối xứng $C = 5\times\text{FN} + 1\times\text{FP}$.
- **Mô hình vô địch (Champion):** `MLP (5-Fold OOF, Sigmoid)` (`6.465` tham số huấn luyện, dừng sớm tại Epoch `17/24`), chọn duy nhất trên tập Val (`Val Cost = 2.999` tại ngưỡng khóa $t^* = 0,21$, hạng #1/27 ứng viên), đóng gói offline `44,5 KB`.
- **Kết quả trên Tập Test mở đúng 1 lần (14.563 đơn, 620 đơn trễ = 4,26%):** Đứng #1 toàn diện ở cả `PR-AUC = 0,0738`, `Brier = 0,0452` và `Total Cost = 3.683` (`Specificity = 91,66%`, `F2 = 0,1543`).
- **Kiểm định Paired Bootstrap ($b = 10.000, \alpha = 0,01$, Holm–Bonferroni):** Giảm **`-49,46%`** chi phí so với Baseline 0 (`p_Holm = 0,0004`, vượt mục tiêu 15%–25%), và vượt trội đồng thời cả PR-AUC lẫn Cost so với Raw CART (`-11,42%`, `p = 0,0004`) và Logistic Regression L1 (`-10,59%`, `p = 0,0004`).
- **Diễn giải & Công bằng (RQ1 & RQ4):** Top đặc trưng SHAP là `Promised Delivery Window` (`0,0611`) và `Required Delivery Speed` (`0,0218`); kiểm toán RQ4 chỉ ra chênh lệch lớn giữa vùng lõi (`SP, RJ`, FNR `87,14%`, FPR `3,44%`) và vùng xa (`North/Northeast`, FNR `40,62%`, FPR `32,31%`, $p < 0,0001$), đề xuất ngưỡng hiệu chỉnh theo vùng.

## 2. Dữ liệu, EDA & Phân chia 70–15–15
![Biến động tỷ lệ trễ theo tháng](../reports/figures/eda/02_monthly_late_rate.png)

## 3. Huấn luyện 5 Họ Mô hình, Tối ưu Chi phí & Kiểm định Tập Test
| Mô hình trên Tập Test | Ngưỡng | Test PR-AUC | Test ROC-AUC | TP / FP / FN | Test Brier | Test Cost (5:1) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| **Champion: MLP (5-Fold OOF, Sigmoid) (Champion)** | 0,21 | 0,0738 | 0,6566 | 116 / 1.163 / 504 | 0,0452 | **3.683** |
| Baseline 0: Rule-Based Heuristic | 0,50 | 0,0646 | 0,6646 | 502 / 6.698 / 118 | 0,4680 | **7.288** |
| Baseline 1: Unpruned CART | 0,50 | 0,0492 | 0,5474 | 136 / 1.738 / 484 | 0,1526 | **4.158** |
| Best Interpretable: Logistic Regression (L1, 5-Fold OOF, Isotonic) | 0,26 | 0,0622 | 0,6135 | 136 / 1.699 / 484 | 0,0572 | **4.119** |
| Runner-Up: Random Forest (Cost-Weighted 5:1) | 0,40 | 0,0574 | 0,6106 | 62 / 964 / 558 | 0,0842 | **3.754** |

![Tối ưu ngưỡng & độ nhạy chi phí](../reports/figures/evaluation/03_cost_vs_threshold_val.png)
![Kiểm định Paired Bootstrap](../reports/figures/evaluation/05_bootstrap_ci_test.png)
![Ma trận nhầm lẫn trên Tập Test](../reports/figures/evaluation/06_confusion_matrix_test.png)

## 4. Diễn giải SHAP, Phân tích Lỗi & Công bằng Vùng miền (RQ4)
![Champion Global SHAP](../reports/figures/explainability/03_shap_summary_global.png)
![Kiểm toán công bằng vùng miền RQ4](../reports/figures/explainability/05_fairness_by_region.png)

## 5. Tài liệu Chi tiết Liên kết
- Báo cáo LaTeX biên dịch PDF chuẩn UTH: `latex_report/main.tex` (`latex_report/compile.ps1`)
- Báo cáo HTML tương tác tự chứa: `reports/OLIST_FINAL_REPORT.html`
- Slide thuyết trình 16:9 HTML & Bộ 10 câu Q&A: `reports/OLIST_SLIDES.html`, `reports/OLIST_SLIDES.md`
- Model Card & Thảo luận TMĐT Việt Nam: `docs/MODEL_CARD.md`
- Master Model Summary Registry: `reports/model_summary/model_summary.{md,csv,json}`
