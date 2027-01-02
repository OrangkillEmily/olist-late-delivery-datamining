# SỔ KIỂM CHỨNG SỐ LIỆU BÁO CÁO (METRICS PROVENANCE LEDGER)

- **Thời điểm đối chiếu:** `2027-01-02T17:48:47` | **Nguồn gốc:** `reports/report_context.json`
- **Nguyên tắc:** Mọi con số xuất hiện trong LaTeX (`latex_report/generated/metrics_macros.tex`), HTML Report, Markdown và 16:9 Slides đều được sinh tự động từ các tệp nguồn dưới đây.

| Chỉ số kiểm chứng | Giá trị thực tế (Định dạng VN) | Tệp nguồn (Single Source of Truth) | Run ID |
| :--- | :--- | :--- | :--- |
| Tổng số đơn gốc (`olist_orders_dataset`) | **99.441** | `reports/metrics/eda_data_quality_audit.csv` | `20270102_134640_eb4612` |
| Tổng đơn đã giao hợp lệ | **96.470** | `reports/metrics/eda_split_summary.csv` | `20270102_134640_eb4612` |
| Tỷ lệ giao trễ toàn tập (%) | **6,77% (6.534 đơn)** | `reports/metrics/eda_split_summary.csv` | `20270102_134640_eb4612` |
| Train / Val / Test (số đơn) | **67.502 / 14.405 / 14.563** | `reports/metrics/eda_split_summary.csv` | `20270102_134640_eb4612` |
| Tỷ lệ trễ Train / Val / Test (%) | **7,83% / 4,36% / 4,26%** | `reports/metrics/eda_split_summary.csv` | `20270102_134640_eb4612` |
| Đỉnh tỷ lệ trễ theo tháng | **19,20% (2018-03)** | `reports/metrics/eda_monthly_late_rate.csv` | `20270102_134640_eb4612` |
| Baseline 0 Rule cutoffs (P90 km/day, P10 SLA) | **> 49,02 km/ngày OR < 15,0 ngày** | `reports/metrics/rule_baseline_thresholds.json` | `20270102_134708_f54d46` |
| Baseline 0 Val PR-AUC / Cost@0,5 | **0,0625 / 4.730** | `reports/metrics/baselines_val.csv` | `20270102_134708_f54d46` |
| Baseline 1 Raw CART Depth / Leaves / Val Cost | **37 tầng / 5.315 lá / 3.947** | `reports/metrics/baselines_train_val.csv` | `20270102_134708_f54d46` |
| Tương quan Spearman Train (distance vs. freight / km_per_day) | **0,5844 / 0,9641** | `reports/metrics/nb_correlation_ablation.json` | `20270102_123730_0a60a3` |
| Số cấu hình 5-Fold TimeSeriesSplit CV | **78** | `reports/metrics/cv_results_train.csv` | `20270102_123730_0a60a3` |
| PyTorch MLP Tham số huấn luyện / Best Epoch | **6.465 / Epoch 17/24** | `reports/model_summary/model_summary.json` | `20270102_123730_0a60a3` |
| Champion Val Cost@t* / Ngưỡng khóa t* | **2.999 / t* = 0,21** | `reports/metrics/val_champion_selection.csv` | `20270102_141934_c6d62d` |
| Độ nhạy 10:1 Val Cost / Tiết kiệm vs. No-Action | **5.162 (-17,80%)** | `reports/metrics/threshold_cost_sensitivity.csv` | `20270102_141934_c6d62d` |
| Champion Test PR-AUC / ROC-AUC / Brier | **0,0738 / 0,6566 / 0,0452** | `reports/metrics/test_final_metrics.csv` | `20270102_141934_c6d62d` |
| Champion Test Cost (5:1) / TP / FP / FN | **3.683 (116 / 1.163 / 504)** | `reports/metrics/test_final_metrics.csv` | `20270102_141934_c6d62d` |
| Champion Test Specificity / FPR / FNR / F2 | **91,66% / 8,34% / 81,29% / 0,1543** | `reports/model_summary/model_summary.json` | `20270102_141934_c6d62d` |
| Paired Bootstrap vs. Baseline 0 (Cost % / p_Holm) | **-49,46% / p = 0,0004** | `reports/metrics/bootstrap_pvalues.csv` | `20270102_141934_c6d62d` |
| Paired Bootstrap vs. Raw CART (ΔPR / Cost % / p) | **+0,0247 / -11,42% / p = 0,0004** | `reports/metrics/bootstrap_pvalues.csv` | `20270102_141934_c6d62d` |
| Paired Bootstrap vs. LR L1 (ΔPR / Cost % / p) | **+0,0117 / -10,59% / p = 0,0004** | `reports/metrics/bootstrap_pvalues.csv` | `20270102_141934_c6d62d` |
| Kích thước gói Champion offline (.joblib) | **44,5 KB** | `models/training_metadata.json` | `20270102_141934_c6d62d` |
| Global SHAP #1 Promised Days / #3 km/day | **0,0611 / 0,0218** | `reports/metrics/shap_global_importance.csv` | `20270102_145251_309f6d` |
| Nguyên nhân FN #1 (`tight_sla_regime_shift`) | **309 đơn (61,31%)** | `reports/metrics/error_root_causes_summary.csv` | `20270102_145251_309f6d` |
| RQ4 Fairness Core vs. Remote FNR (ΔFNR / z) | **87,14% vs. 40,62% (-46,51 pp, z=-8,94)** | `reports/metrics/fairness_disparity_tests.json` | `20270102_145251_309f6d` |
| RQ4 Fairness Core vs. Remote FPR (ΔFPR / z) | **3,44% vs. 32,31% (+28,87 pp, z=37,43)** | `reports/metrics/fairness_disparity_tests.json` | `20270102_145251_309f6d` |
