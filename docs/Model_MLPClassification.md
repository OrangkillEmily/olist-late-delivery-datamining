# Mô hình 4: Mạng Nơ-ron Đa tầng PyTorch Thuần (PyTorch MLP — 6 Bước Chuẩn)

> **Run_ID đối chiếu:** `20270102_123730_0a60a3` (`models/mlp_training_history.{csv,json}`, `models/mlp_best_weights.pth`, `val_model_comparison.csv`).

---

## 1. What — Thuật toán & Kiến trúc mạng?
`OlistTabularMLP` là mạng nơ-ron truyền thẳng (Feed-Forward DNN) viết bằng **PyTorch thuần 100%** theo đúng cấu trúc 6 bước (`Device → OlistTabularDataset/DataLoader → nn.Module → Loss/Optimizer → 6-step Training Loop → validate() → torch.save/load state_dict`), bọc trong vỏ `PyTorchMLPClassifier(BaseEstimator, ClassifierMixin)` để tương thích hoàn chỉnh với `make_pipeline()`, `SMOTENC` và Calibration.
- **Khối tầng ẩn:** `Linear → BatchNorm1d → ReLU → Dropout` (khởi tạo **Kaiming Normal** cho `ReLU`, **Xavier Uniform** cho lớp logit đầu ra).
- **Cấu hình tốt nhất trên CV/Val (`default`):** `64 → 64 → 32 → 1` (`dropout = 0,2`, `weight_decay = 1e-3`, `lr = 1e-3`, tổng **6.465 tham số khả huấn luyện** + `194` buffer `BatchNorm1d`), dừng sớm tại **Epoch 17 / 24** (`best_val_loss = 0,379504`).

## 2. Why — Tại sao triển khai PyTorch MLP cho dữ liệu bảng Olist?
MLP đại diện cho họ học sâu phi tuyến trong Chương 4, có khả năng kết hợp đồng thời các đặc trưng không gian, kinh tế và hành vi nhà bán thông qua biểu diễn ẩn phi tuyến. Ngoài ra, `BCEWithLogitsLoss(pos_weight=5.0)` cho phép nhúng trực tiếp tỷ lệ phạt bất đối xứng `5:1` vào hàm mục tiêu vi phân.

## 3. Where — Cài đặt & Đầu ra
- **Mã nguồn:** `src/model/mlp.py` (`OlistTabularDataset`, `OlistTabularMLP`, `validate()`, `PyTorchMLPClassifier`, `save_mlp_weights()`, `load_and_verify_mlp_weights()`, `save_mlp_training_history()`).
- **Cấu hình:** `config.yaml: models.mlp` (`hidden_dims`, `dropout`, `lr`, `weight_decay`, `batch_size=256`, `max_epochs=50`, `patience=7`).
- **Đầu ra:** `models/mlp_training_history.{csv,json}`, `models/mlp_best_weights.pth` (đã xác minh `load_state_dict` khớp dự đoán `atol=1e-5`), `reports/figures/training/03_mlp_loss_curve.png`.

## 4. When — Khi nào nên và không nên dùng?
- **Nên dùng:** Khi dữ liệu đủ lớn (`>50k` mẫu) đã chuẩn hóa tốt, cần xác suất liên tục mượt (`MLP default` đạt **`Val Brier = 0,0414`**, **`ECE = 0,0365`** — tốt nhất trong nhóm mô hình hàng đầu!) hoặc cần điểm F1 cao ngay ở ngưỡng `0,5` (`MLP cost_weighted` đạt **`Val F1 = 0,2327`** cao nhất toàn bảng!).
- **Đánh đổi:** Thời gian huấn luyện CPU lâu nhất trong 5 họ (đặc biệt khi đi kèm `SMOTENC`: `1.449s` cho 3 cấu hình × 5-fold CV + refit), kém diễn giải trực tiếp hơn Logistic Regression và nhạy cảm khi bị cắt hẹp chuỗi thời gian Train (như khi cắt thêm 15% cho OOF Calibration 85/15).

## 5. Which — Lựa chọn kiến trúc & Chống bẫy kỹ thuật
- **3 kiến trúc tinh chỉnh trên 5-Fold CV:** `[64, 32]` (`wd=1e-3`, `6.465` params) thắng trên `default` (`Val PR-AUC = 0,1393`, `ROC-AUC = 0,7690`); `[128, 64]` (`17.025` params) thắng trên `cost_weighted` (`Val PR-AUC = 0,1343`, `Val F1@0.5 = 0,2327` cao nhất bảng!); `[128, 64, 32]` (`19.137` params) thắng trên `smotenc` nhưng giảm hiệu năng trên Val (`0,1044`) do dữ liệu tổng hợp.
- **Chống bẫy Early Stopping nội bộ:** Tách 15% validation nội bộ **ngay trong Train** (không bao giờ chạm `val.parquet`): dùng tách `temporal` cho `default`/`cost_weighted` và `stratified` cho `smotenc` (vì `SMOTENC` nối toàn bộ mẫu tổng hợp vào cuối mảng).
- **An toàn `BatchNorm1d`:** Tự động bật `drop_last=True` khi `len(train) % batch_size == 1` và dùng `np.array(..., copy=True)` tránh cảnh báo read-only tensor từ pandas 3.x.

## 6. How — Kết quả thực nghiệm & Hội tụ (`t = 0,5`)

| Chiến lược | Kiến trúc tối ưu | CV PR-AUC (mean±std) | Val PR-AUC | Val ROC-AUC | Val Precision | Val Recall | Val F1@0.5 | Val Cost@0.5 | Val Brier |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`default`** | **`[64, 32], do=0.2, wd=1e-3`** | 0,1282 ± 0,0600 | **0,1393** | **0,7690** | 0,0000 | 0,0000 | 0,0000 | **3.140** | **0,0414** |
| **`cost_weighted`** | **`[128, 64], pos_w=5.0`** | 0,1296 ± 0,0677 | 0,1343 | 0,7684 | **0,1642** | **0,3997** | **0,2327** | 3.163 | 0,0986 |
| `smotenc` | `[128, 64, 32], do=0.3` | **0,1298 ± 0,0784** | 0,1044 | 0,7175 | 0,1220 | 0,2882 | 0,1714 | 3.538 | 0,0897 |

- **Đường cong hội tụ (`03_mlp_loss_curve.png`):** `train_loss` giảm mượt từ `0,3969` (Epoch 1) xuống `0,2209` (Epoch 17), `internal_val_loss` đạt đáy **`0,3795`** tại Epoch 17 (`internal_val_pr_auc = 0,3111`, `roc_auc = 0,7261`) trước khi dừng sớm an toàn ở Epoch 24 (`patience = 7`).
