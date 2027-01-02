# Hướng dẫn Cài đặt & Thực thi Tái lập (`EXECUTION_GUIDE.md`)

Tài liệu này cung cấp bộ lệnh chuẩn trên **Windows PowerShell** để tái lập toàn bộ dự án (`seed = 42`), xuất báo cáo đa định dạng (LaTeX PDF, HTML, Markdown, 16:9 HTML Slides) và chạy kiểm thử tự động.

---

## 1. Thiết lập Môi trường (Lần đầu)

```powershell
# 1. Tạo và kích hoạt môi trường ảo Python
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt toàn bộ thư viện
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Điều kiện dữ liệu đầu vào:** Đặt 8 file CSV gốc của bộ dữ liệu Olist vào thư mục `data/raw/` (xem danh sách schema trong `config.yaml` và `data/raw/README_DATA.md`).

---

## 2. Chạy Pipeline 1 Lệnh Đầu-Cuối (`scripts/run_pipeline.py`)

```powershell
# Chạy trọn bộ từ Phase 1 đến Phase 8 (tích hợp -> EDA -> đặc trưng -> huấn luyện -> Test/Bootstrap -> SHAP/Fairness -> xuất báo cáo)
.\.venv\Scripts\python.exe scripts\run_pipeline.py

# Hoặc chạy từng đoạn khi chỉ muốn tái tạo báo cáo từ artifacts đã có (nhanh ~2 giây)
.\.venv\Scripts\python.exe scripts\run_pipeline.py --from-phase 8

# Hoặc chạy chế độ smoke nhanh để kiểm tra luồng đầu-cuối (Phase 5–8)
.\.venv\Scripts\python.exe scripts\run_pipeline.py --from-phase 5 --to-phase 8 --smoke
```

---

## 3. Xuất Đồng bộ Báo cáo HTML, Markdown, Slide 16:9 & Biên dịch PDF LaTeX

### Bước 3.1 — Đặt Logo UTH (tùy chọn thay ảnh)
- Đường dẫn logo bìa chuẩn của dự án: **`latex_report/assets/uth_logo.png`** (hệ thống đã cắt gọn sẵn logo UTH tại vị trí này; bạn có thể ghi đè bằng file ảnh khác cùng tên nếu muốn).

### Bước 3.2 — Trích xuất động `report_context.json` + Sinh LaTeX macros/tables + HTML Report + 16:9 Slides
```powershell
.\.venv\Scripts\python.exe scripts\render_report.py
```
Lệnh này tự động tạo đồng bộ (không gán cứng bất kỳ con số nào):
- `reports/report_context.json` (nguồn sự thật duy nhất)
- `latex_report/prove/metrics_ledger.md` (sổ đối chiếu số liệu → tệp nguồn & Run ID)
- `latex_report/generated/metrics_macros.tex` & `latex_report/generated/tables/*.tex` (12 bảng `booktabs`)
- `docs/FINAL_REPORT.md`
- `reports/OLIST_FINAL_REPORT.html` (mở trực tiếp trên trình duyệt; có nút **Light/Dark** và **In / Lưu PDF**)
- `reports/OLIST_SLIDES.html` (14 slide 16:9: phím `←/→/Space` chuyển slide, phím `N` mở Speaker Notes) & `reports/OLIST_SLIDES.md` (kèm bộ 10 câu Q&A phản biện).

### Bước 3.3 — Biên dịch Báo cáo LaTeX chuẩn form UTH sang PDF (`XeLaTeX`, font Times New Roman)
```powershell
powershell -ExecutionPolicy Bypass -File latex_report\compile.ps1
```
Đầu ra hoàn chỉnh: **`latex_report/OLIST_FINAL_REPORT.pdf`**.

---

## 4. Chạy Từng Phase Riêng lẻ (Khi Cần Debug)

```powershell
.\.venv\Scripts\python.exe -m src.data_integration
.\.venv\Scripts\python.exe -m src.eda
.\.venv\Scripts\python.exe -m src.features
.\.venv\Scripts\python.exe -m src.train --phase baselines
.\.venv\Scripts\python.exe -m src.train --phase phase5
.\.venv\Scripts\python.exe -m src.evaluate --phase phase6
.\.venv\Scripts\python.exe -m src.explain_fairness
.\.venv\Scripts\python.exe -m src.model_summary
```

---

## 5. Chạy Bộ Kiểm thử Tự động (`pytest`) & Thực thi Notebooks

```powershell
# Chạy toàn bộ unit & integration tests (Phase 0 -> Phase 8)
.\.venv\Scripts\pytest.exe -v

# Tái thực thi 4 Jupyter notebooks (tùy chọn)
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\01_integration_eda_audit.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\02_features_baselines.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\03_modeling_calibration.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\04_eval_bootstrap_explain_fairness.ipynb
```
