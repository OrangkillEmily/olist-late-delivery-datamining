# Olist Raw Dataset — Verified Inventory 

Copy all 9 Kaggle CSV files into this directory (`data/raw/`). Raw CSV files (~120.36 MB uncompressed) are excluded from Git via `.gitignore`.

- **Source:** https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce (`CC BY-NC-SA 4.0`)
- **Verification command:** `python scripts/run_pipeline.py --stage smoke`

| # | Filename | Size (MB) | Rows | Cols | Role & Verified Quirks |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | `olist_orders_dataset.csv` | 16.84 | 99,441 | 8 | Central table: 96,478 `delivered` → drop 8 missing `delivered_customer_date` = **96,470** valid orders (14 missing `approved_at`). |
| 2 | `olist_customers_dataset.csv` | 8.62 | 99,441 | 5 | 0 nulls; 5-char `customer_zip_code_prefix` (`dtype=str`); 278 zips absent from geolocation. |
| 3 | `olist_geolocation_dataset.csv` | 58.44 | 1,000,163 | 5 | 19,015 unique zip prefixes; **29 extreme coords outside Brazil** — filter bounds then groupby Median. |
| 4 | `olist_order_items_dataset.csv` | 14.72 | 112,650 | 7 | 0 nulls; covers 100% of 96,470 valid orders; **1,275 multi-seller orders (1.32%)**. |
| 5 | `olist_order_payments_dataset.csv` | 5.51 | 103,886 | 5 | 0 nulls; **1 valid delivered order missing payment** → Left Join + impute with `price + freight`. |
| 6 | `olist_products_dataset.csv` | 2.27 | 32,951 | 9 | Original typos `product_name_lenght`, `product_description_lenght`; 610 missing category; 2 missing dimensions; 4 with `weight_g == 0`. |
| 7 | `olist_sellers_dataset.csv` | 0.17 | 3,095 | 4 | 0 nulls; 5-char `seller_zip_code_prefix` (`dtype=str`); 7 zips absent from geolocation. |
| 8 | `product_category_name_translation.csv` | <0.01 | 71 | 2 | **Has UTF-8 BOM (`\ufeff`)** → read with `encoding="utf-8-sig"`; missing 2 categories (`pc_gamer`, `portateis_cozinha_e_preparadores_de_alimentos`). |
| 9 | `olist_order_reviews_dataset.csv` | 13.78 | 99,224 | 7 | **STRICTLY EXCLUDED** from all modeling to prevent post-delivery target leakage. |
