# Phase 3b: Tiền xử lý sạch chỉ fit trên Train

## Hợp đồng bàn giao (Handoff 1)
`src/preprocess.py` cung cấp hàm `build_preprocessor(numeric_cols, categorical_cols, cfg)` chưa fit để dùng trực tiếp với `src.model.base.wrap_with_preprocessor(preprocessor, estimator, sampler=...)` ở Phase 4–8:

```python
from src.features import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.model.base import wrap_with_preprocessor
from src.preprocess import build_preprocessor
from src.utils import load_config

cfg = load_config()
pre = build_preprocessor(NUMERIC_FEATURES + BINARY_FEATURES, CATEGORICAL_FEATURES, cfg)
pipe = wrap_with_preprocessor(pre, estimator)
```

Ngoài ra, `make_pipeline(model=None, use_smote=False, ...)` đặt `SMOTENC` bên trong `imblearn.Pipeline` **trước** `OneHotEncoder` để không sinh giá trị phân loại phân số.

## Thứ tự biến đổi (mọi tham số chỉ fit trên Train)
1. **`DomainCleaner`:**
   - Tạo cờ thiếu `weight_missing` (và `distance_missing` nếu chưa có).
   - Điền khuyết `distance_km` theo trung vị tuyến `(seller_state, customer_state)` trên Train, fallback theo trung vị `product_category` rồi trung vị toàn cục Train; các biến vật lý/tương tác khác điền theo trung vị `product_category` → trung vị toàn cục Train.
   - Gom `product_category` về Top 20 (`features.top_categories: 20`) + `"other"`.
   - Mã hóa tần suất (`value_counts(normalize=True)` trên Train) cho `seller_state`, `customer_state` (bang lạ map về `0.0`).
2. **`ColumnTransformer`:**
   - Nhóm số lệch phải: `Winsorizer(0.99)` → `log1p` → `StandardScaler`.
   - Nhóm số còn lại: `Winsorizer(0.99)` → `StandardScaler`.
   - Nhóm mã hóa tần suất bang: `StandardScaler`.
   - Nhóm nhị phân & cờ thiếu: `passthrough`.
   - Nhóm phân loại thấp chiều (`product_category`, `payment_type`, `seller_region`, `customer_region`): `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

## Lưu ý cho Phase 4–7
- Khi chạy CV trên Train, luôn dùng `TimeSeriesSplit(n_splits=5)` (không xáo trộn) bọc pipeline chưa fit để tránh rò rỉ thống kê giữa các fold.
- Giữ `data/processed/test.parquet` khóa kín tới bước đánh giá cuối cùng ở Phase 6.
