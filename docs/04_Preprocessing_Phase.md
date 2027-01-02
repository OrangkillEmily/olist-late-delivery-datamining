# Phase 3b: Tiền xử lý sạch chỉ fit trên Train

## Chuẩn thống nhất cho Phase 4–5 (`src/train.py`)
Toàn bộ vòng huấn luyện ở Phase 4–5 (cả 3 chiến lược `default`, `cost_weighted`, `smotenc`) **gọi thống nhất** `make_pipeline()` từ `src/preprocess.py`:

```python
from src.features import FEATURES
from src.preprocess import get_make_pipeline_feature_names, make_pipeline
from src.utils import load_config

cfg = load_config()
pipe = make_pipeline(
    model=estimator,
    use_smote=(strategy == "smotenc"),
    cfg=cfg,
)
pipe.fit(train[FEATURES], train["is_late"])
p = pipe.predict_proba(val[FEATURES])[:, 1]
feature_names = get_make_pipeline_feature_names(pipe)  # Dùng cho SHAP / trọng số LR ở Phase 7
```

- **Chặn lỗi dùng nhầm `SMOTENC`:** `build_preprocessor(numeric_cols, categorical_cols, cfg)` (tương thích `src.model.base.wrap_with_preprocessor` cho pipeline không dùng SMOTE) đã áp dụng `OneHotEncoder` ở bước cuối. Vì vậy `wrap_with_preprocessor()` sẽ chủ động báo `ValueError` nếu nhận `SMOTENC` đi kèm preprocessor đã One-Hot; khi dùng `SMOTENC` bắt buộc đi qua `make_pipeline(..., use_smote=True)` để `SMOTENC` chạy **trước** `OneHotEncoder`.
- **Giữ tên đặc trưng gốc cho SHAP (Phase 7):** `make_pipeline()` bật `set_output(transform="pandas")` xuyên suốt và truyền thẳng cột phân loại sang `SMOTENC` trước khi One-Hot, nên `get_make_pipeline_feature_names(pipe)` và `pipe[:-1].get_feature_names_out()` trả về đúng tên đọc được (`distance_km`, `product_category_bed_bath_table`, `payment_type_credit_card`, ...) thay vì `oh__x25_1.0` / `remainder__x0`.

## Thứ tự biến đổi (mọi tham số chỉ fit trên Train)
1. **`DomainCleaner`:**
   - Chuyển `total_weight_g <= 0` về `NaN` (xử lý 4 sản phẩm nặng 0 g) và tạo cờ `weight_missing` (cùng `distance_missing`).
   - Điền khuyết `distance_km` theo trung vị tuyến `(seller_state, customer_state)` trên Train → trung vị `product_category` → trung vị toàn cục Train; các biến vật lý gốc khác điền theo trung vị `product_category` → trung vị toàn cục Train.
   - **Tính lại biến tương tác sau khi điền khuyết:** với các dòng bị thiếu `distance_km`, `total_weight_g` hoặc `volume_cm3`, tính lại `km_per_promised_day = distance_km / promised_days.clip(lower=1)`, `freight_per_km = total_freight / distance_km.clip(lower=1)` và `density = total_weight_g / volume_cm3` để đảm bảo nhất quán vật lý.
   - Gom `product_category` về Top 20 (`features.top_categories: 20`) + `"other"`.
   - Mã hóa tần suất (`value_counts(normalize=True)` trên Train) cho `seller_state`, `customer_state` (bang lạ map về `0.0`).
2. **`ColumnTransformer`:**
   - Nhóm số lệch phải: `Winsorizer(0.99)` → `log1p` → `StandardScaler`.
   - Nhóm số còn lại: `Winsorizer(0.99)` → `StandardScaler`.
   - Nhóm mã hóa tần suất bang: `StandardScaler`.
   - Nhóm nhị phân & cờ thiếu: `passthrough`.
   - (`SMOTENC` nếu `use_smote=True`, chạy ngay trước bước One-Hot trên cột `flag` + `cat` dạng rời rạc).
   - Nhóm phân loại thấp chiều (`product_category`, `payment_type`, `seller_region`, `customer_region`): `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

## Lưu ý cho Phase 4–7
- Khi chạy CV trên Train, luôn dùng `TimeSeriesSplit(n_splits=5)` (không xáo trộn) bọc pipeline chưa fit để tránh rò rỉ thống kê giữa các fold.
- Giữ `data/processed/test.parquet` khóa kín tới bước đánh giá cuối cùng ở Phase 6.
