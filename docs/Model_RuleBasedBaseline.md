# Baseline 0: Mô hình Luật Nghiệp vụ (Rule-Based Baseline) & Đối chứng Phase 4

> **Phạm vi:** Phase 4 — Thiết lập mốc chuẩn Baseline 0 (Rule-Based) và Baseline 1 (Raw CART chưa tỉa).
> **Run_ID đối chiếu:** `20270102_105427_891015` (mọi số liệu bên dưới trích xuất trực tiếp từ `reports/metrics/baselines_val.csv`, `reports/metrics/baselines_train_val.csv` và `reports/metrics/rule_baseline_thresholds.json`).

---

## 1. What — Baseline 0 là gì? Đầu vào và đầu ra cụ thể?

**Baseline 0 (`RuleBasedBaseline`)** là bộ phân lớp phi học máy dựa trên hai luật nghiệp vụ logistics đơn giản, rút ngưỡng phân vị hoàn toàn từ EDA trên tập **Train (67.502 đơn)** tại thời điểm duyệt thanh toán ($T_0 =$ `order_approved_at`):

$$\hat{y} = 1 \iff \big(\texttt{km\_per\_promised\_day} > P_{90}^{\text{Train}}\big) \;\lor\; \big(\texttt{promised\_days} < P_{10}^{\text{Train}}\big)$$

Trên dữ liệu Olist thực tế (`train.parquet`), hai ngưỡng rút được là:
- **`km_per_promised_day > 49,02 km/ngày`** ($P_{90}$ chính xác: `49.0155` km/ngày) — đại diện cho các đơn có *áp lực tốc độ vận chuyển quá cao* (quãng đường xa nhưng thời gian hứa giao chặt).
- **`promised_days < 15,0 ngày`** ($P_{10}$ chính xác: `15.0` ngày) — đại diện cho các đơn có *thời gian hứa giao ngắn bất thường*, biên độ dự phòng rủi ro rất mỏng.

**Đầu vào & Đầu ra:**
- **Đầu vào:** `pd.DataFrame` chứa đặc trưng đầu ra Phase 3 (`train.parquet`, `val.parquet` — riêng `test.parquet` giữ khóa kín), sử dụng 2 cột nghiệp vụ gốc `km_per_promised_day` và `promised_days`.
- **Đầu ra của mô hình:**
  - `predict(X)`: nhãn nhị phân $\{0, 1\}$.
  - `predict_proba(X)`: ma trận xác suất nhị phân thuần $\{0.0, 1.0\}$ kích thước $(n, 2)$ để đo đồng bộ `PR-AUC`, `ROC-AUC`, `Precision`, `Recall`, `F1` và `Total Cost` ($5 \times \text{FN} + 1 \times \text{FP}$) ở ngưỡng `0,5`.
- **Đầu ra nghiệm thu Phase 4:**
  - `reports/metrics/baselines_val.csv`: bảng mốc chuẩn trên tập Val để mọi mô hình ở Phase 5 đối chứng.
  - `reports/metrics/baselines_train_val.csv`: bảng đối chứng Train vs. Val (minh chứng quá khớp Raw CART).
  - `reports/metrics/rule_baseline_thresholds.json`: ngưỡng học được và phân rã tần suất kích hoạt từng luật.
  - `reports/figures/baselines/01_rule_baseline_thresholds.png` & `02_baselines_train_vs_val_overfitting.png` (300 DPI).

---

## 2. Why — Tại sao cần Baseline 0 (và đối chứng cùng Baseline 1 Raw CART)?

1. **Thiết lập sàn kiểm chứng giá trị của Học máy:** Nếu một mô hình học máy phức tạp ở Phase 5 không vượt qua được một luật `IF–OR–THEN` hai biến đơn giản về `PR-AUC` và `Total Cost`, thì việc triển khai mô hình phức tạp là vô nghĩa về mặt kỹ thuật lẫn vận hành.
2. **Bảo chứng tính chống rò rỉ (Zero Leakage):** Ngưỡng $P_{90}$ và $P_{10}$ được ước lượng **duy nhất trên Train** rồi đóng băng áp dụng sang Val. Điều này kiểm tra xem luật cứng đơn giản chịu tác động thế nào khi phân phối thời gian hứa giao dịch chuyển theo thời gian (concept/covariate shift sang quý 2/2018).
3. **Đặt nền cho câu hỏi nghiên cứu RQ2 (Overfitting):** Đặt Baseline 0 cạnh **Baseline 1 (Raw CART mặc định, chưa tỉa)** cho thấy rõ nghịch lý: một cây quyết định không kiểm soát độ phức tạp (`tree_depth = 37`, `5.315` nút lá) đạt điểm hoàn hảo `1,0000` trên Train nhưng lại thua cả luật cứng 2 biến trên Val về `PR-AUC`, `ROC-AUC`, `Recall` và `F1`.

---

## 3. Where — Cài đặt, cấu hình và lưu trữ ở đâu?

| Thành phần | Đường dẫn | Vai trò |
| :--- | :--- | :--- |
| **Mã nguồn Baseline 0** | `src/model/rule_baseline.py` | Lớp `RuleBasedBaseline(BaseEstimator, ClassifierMixin)` và factory `build_rule_baseline(cfg)` |
| **Mã nguồn Baseline 1** | `src/model/decision_tree.py` | Factory `build_decision_tree(cfg, **overrides)` và `inspect_tree_complexity()` |
| **Đăng ký Registry** | `src/model/__init__.py` | Lazy import qua `build_model("rule_baseline", cfg)` và `build_model("decision_tree", cfg)` |
| **Hàm đo lường chung** | `src/evaluate.py` | `compute_total_cost()` và `evaluate_binary_predictions()` dùng chung cho Phase 4–6 |
| **Pipeline thực thi** | `src/train.py` | `load_train_val_splits()` và `run_phase4_baselines()` |
| **Trực quan hóa** | `src/visualize.py` | `baseline_rule_thresholds()` và `baseline_overfitting_comparison()` |
| **Cấu hình trung tâm** | `config.yaml` | `models.rule_baseline`, `models.decision_tree`, `cost_matrix` (`primary_fn_cost: 5.0`, `primary_fp_cost: 1.0`), `project.random_state: 42` |
| **Notebook tường thuật** | `notebooks/02_features_baselines.ipynb` | Gọi hàm từ `src/`, hiển thị bảng và 2 biểu đồ Phase 4 |
| **Log & Tracking** | `logs/run_<run_id>.log`, `progress_results/progress_<run_id>.json`, `docs/experiment_logs.csv` | Nhật ký kiểm toán đầy đủ qua `RunTracker` |
| **Kiểm thử tự động** | `tests/test_phase4_baselines.py` | Unit test & contract test cho Baseline 0, Baseline 1, hàm chi phí và `baselines_val.csv` |

---

## 4. When — Chạy khi nào? Khi nào nên và không nên dùng Rule-Based?

- **Thời điểm trong pipeline:** Chạy ngay ở **Phase 4**, sau khi Phase 3 đã xuất xong `data/processed/{train,val,test}.parquet` và trước Phase 5 (huấn luyện 5 họ mô hình có kiểm soát độ phức tạp).
- **Điều kiện tiên quyết:** Đã chạy `python -m src.data_integration` và `python -m src.features`; các cột `km_per_promised_day`, `promised_days` và nhãn `is_late` tồn tại và không chứa cột cấm.
- **Khi nào nên dùng Rule-Based:** Phù hợp làm hệ thống cảnh báo khởi điểm (day-0 heuristic) khi chưa có hạ tầng ML, hoặc làm chốt chặn minh bạch dễ giải thích ngay cho đội vận hành logistics.
- **Khi nào không nên dùng làm mô hình chính:** Khi bài toán có chi phí bất đối xứng (`5:1`) và phân phối dịch chuyển theo thời gian. Luật nhị phân cứng không tạo được xác suất liên tục để hiệu chỉnh (calibration) hay quét ngưỡng chi phí tối ưu $t^*$, dẫn đến bùng nổ cảnh báo giả (`FP`) khi sàn thay đổi chính sách hứa giao.

---

## 5. Which — Các lựa chọn thiết kế & Đánh đổi (Trade-offs)

1. **Chạy trên đặc trưng gốc chưa chuẩn hóa (`km_per_promised_day`, `promised_days`):**
   - *Lựa chọn:* `RuleBasedBaseline` đọc trực tiếp cột gốc thay vì đi qua `StandardScaler` của `make_pipeline()`.
   - *Đánh đổi:* Ngưỡng `49,02 km/ngày` và `15,0 ngày` giữ nguyên đơn vị vật lý dễ hiểu cho nghiệp vụ; đánh đổi là phải tự xử lý an toàn `NaN` (`np.nanquantile` lúc fit; tại lúc dự đoán, `km_per_promised_day = NaN` không kích hoạt luật 1 nhưng vẫn kiểm tra luật 2 — ảnh hưởng 344 đơn Train và 74 đơn Val thiếu tọa độ zip).
2. **Xác suất nhị phân thuần `{0.0, 1.0}` trong `predict_proba()`:**
   - *Lựa chọn:* Xuất đúng `{0.0, 1.0}` thay vì tự đặt trọng số chủ quan (ví dụ `{0.0, 0.6, 0.9}`).
   - *Đánh đổi:* Giữ trung thực 100% bản chất luật cứng `OR` (không giả lập xếp hạng học máy), tại ngưỡng `0,5` ra kết quả phân lớp trùng khớp tuyệt đối với luật cứng; đánh đổi là đường cong PR/ROC của Baseline 0 chỉ gồm một điểm gãy bậc thang thay vì đường cong trơn.
3. **Ngưỡng nghiêm ngặt `>` và `<` (`km_per_promised_day > P90` OR `promised_days < P10`):**
   - *Lựa chọn:* Dùng bất đẳng thức nghiêm ngặt (`< 15.0`, tức $\le 14$ ngày vì `promised_days` là số nguyên) thay vì `<= 15.0` để tránh việc số lượng lớn đơn nằm đúng mốc 15 ngày làm phình tỷ lệ cảnh báo lên quá cao.

---

## 6. How — Cơ chế hoạt động, lệnh chạy và kết quả thực nghiệm kiểm chứng

### 6.1. Lệnh chạy và kiểm thử
```bash
# 1. Chạy thực nghiệm Phase 4 (xuất CSV, JSON, biểu đồ 300 DPI và ghi RunTracker)
python -m src.train --phase baselines

# 2. Kiểm thử toàn bộ unit test (bao gồm Phase 0–4)
pytest -v
```

### 6.2. Phân rã kích hoạt luật Baseline 0 (Run_ID: `20270102_105427_891015`)

| Tập | Tổng đơn | Luật 1 (`> 49,02 km/ngày`) | Luật 2 (`< 15 ngày`) | Trùng cả 2 luật | Tổng kích hoạt (`OR`) | Tỷ lệ trễ chung | Tỷ lệ trễ nhóm kích hoạt | Tỷ lệ trễ nhóm không kích hoạt |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 67.502 | 6.716 (9,95%) | 5.856 (8,68%) | 19 | 12.553 (18,60%) | 7,83% | **10,52%** | 7,22% |
| **Val** | 14.405 | 1.339 (9,30%) | 1.948 (13,52%) | 11 | 3.276 (22,74%) | 4,36% | **8,58%** | 3,12% |

*Nhận xét đáng chú ý:* Nhóm đơn kích hoạt Baseline 0 trên tập Val có tỷ lệ trễ thực tế cao gấp **2,75 lần** nhóm không kích hoạt (`8,58%` so với `3,12%`). Tuy nhiên, sang giai đoạn Val (`04–06/2018`), tỷ lệ đơn có `promised_days < 15` tăng mạnh từ `8,68%` lên `13,52%`, kéo tổng tỷ lệ cảnh báo từ `18,60%` lên `22,74%` và tạo ra `2.995` cảnh báo giả (`FP`).

### 6.3. Bảng mốc chuẩn Phase 4 & Minh chứng Quá khớp Raw CART (ngưỡng `t = 0,5`, chi phí `5 × FN + FP`)

| Mô hình | Tập | PR-AUC | ROC-AUC | Precision | Recall | F1 | TP | FP | TN | FN | Total Cost (`5×FN+FP`) | Độ sâu / Số lá |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Baseline 0 (Rule-Based)** | Train | 0,0850 | 0,5346 | 0,1052 | 0,2497 | 0,1480 | 1.320 | 11.233 | 50.983 | 3.966 | 31.063 | Luật 2 biến |
| **Baseline 0 (Rule-Based)** | **Val** | **0,0625** | **0,6150** | **0,0858** | **0,4475** | **0,1440** | **281** | **2.995** | **10.782** | **347** | **4.730** | Luật 2 biến |
| **Baseline 1 (Raw CART)** | Train | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 5.286 | 0 | 62.216 | 0 | 0 | `depth=37`, `5.315` lá |
| **Baseline 1 (Raw CART)** | **Val** | **0,0456** | **0,5174** | **0,0602** | **0,1210** | **0,0804** | **76** | **1.187** | **12.590** | **552** | **3.947** | `depth=37`, `5.315` lá |
| *Tham chiếu: Không can thiệp (All 0)* | *Val* | *0,0436* | *0,5000* | *0,0000* | *0,0000* | *0,0000* | *0* | *0* | *13.777* | *628* | *3.140* | *—* |

### 6.4. Dấu hiệu đạt chuẩn & Kết luận chuyển tiếp Phase 5
- **Đạt chuẩn nghiệm thu (DoD):** `reports/metrics/baselines_val.csv` đã được xuất đầy đủ, khớp `Total Cost = 5 × FN + 1 × FP` từng đơn vị, gắn `Run_ID = 20270102_105427_891015`, và `pytest -v` pass toàn bộ.
- **Kết luận khoa học:**
  1. **Raw CART quá khớp cực đoan:** Học thuộc 100% tập Train (`5.315` lá, `Total Cost = 0`), nhưng rơi tự do trên Val xuống `PR-AUC = 0,0456` (gần bằng tỷ lệ nền ngẫu nhiên `0,0436`) và `F1 = 0,0804`, kém cả luật cứng 2 biến (`PR-AUC = 0,0625`, `F1 = 0,1440`).
  2. **Bài học chi phí nghiệp vụ:** Cả Baseline 0 (`4.730`) và Baseline 1 (`3.947`) ở ngưỡng `0,5` đều đắt hơn phương án không can thiệp (`3.140`). Phase 5–6 cần giải quyết đồng thời hai nút thắt: **(a) kiểm soát quá khớp** (Pruning `max_depth`/`min_samples_leaf`/`ccp_alpha`, Regularization, Ensemble) và **(b) hiệu chỉnh xác suất + tối ưu ngưỡng chi phí $t^*$** theo tỷ lệ `5:1` trên Val.
