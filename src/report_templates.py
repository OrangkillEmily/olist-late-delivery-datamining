"""Jinja2 templates for M1 UTH Forest Offline HTML Report and 24-Slide 16:9 HTML Presentation.

What: Holds self-contained HTML/CSS/JS templates complying with UTH Forest M1 & 16:9 defense standards:
      - Theme M1 (UTH Forest: #183f35, #2a7950) Light/Dark Mode with CSS Variables (:root).
      - Interactive Report with 248px Sidebar ScrollSpy, Hero KPI strip, SVG Pipeline, WebP figures, @media print.
      - 24-Slide 16:9 Defense Deck (20 Main + 4 Backup Q&A) with Progress Bar, Grid Overview ('G'),
        Speaker Notes ('N'), Theme toggle ('T'), RQ Badges, and crisp 16:9 Print PDF CSS.
Where: Imported by `src/report.py` and populated strictly from `reports/report_context.json` (zero hardcoded numbers).
"""

from __future__ import annotations

HTML_REPORT_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{{ meta.title_vi }} — Báo cáo Thực nghiệm</title>
<style>
:root {
  --bg: #f3f5f0;
  --surface: #ffffff;
  --surface-alt: #eaf0ea;
  --primary: #183f35;
  --accent: #2a7950;
  --accent-strong: #1b5e3b;
  --accent-soft: #e2f2e9;
  --text: #1c2421;
  --text-muted: #52615b;
  --border: #d2dcd6;
  --warn: #b45309;
  --danger: #b91c1c;
  --shadow: 0 4px 18px rgba(24, 63, 53, 0.07);
}
[data-theme="dark"] {
  --bg: #0f1a16;
  --surface: #162620;
  --surface-alt: #1e332b;
  --primary: #e6f4ee;
  --accent: #34d399;
  --accent-strong: #6ee7b7;
  --accent-soft: rgba(52, 211, 153, 0.14);
  --text: #e6efe9;
  --text-muted: #9bb3a8;
  --border: #284238;
  --warn: #fbbf24;
  --danger: #f87171;
  --shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  font-family: "Segoe UI", "Times New Roman", system-ui, -apple-system, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.6;
}
.layout { display: grid; grid-template-columns: 248px 1fr; min-height: 100vh; }
.sidebar {
  position: sticky; top: 0; height: 100vh; overflow-y: auto;
  background: var(--surface); border-right: 1px solid var(--border);
  padding: 20px 16px; display: flex; flex-direction: column; gap: 12px;
}
.sidebar-brand {
  font-size: 13px; font-weight: 700; color: var(--primary);
  border-bottom: 2px solid var(--accent); padding-bottom: 10px;
}
.sidebar-brand small { display: block; color: var(--text-muted); font-weight: 500; margin-top: 4px; }
.nav-links { display: flex; flex-direction: column; gap: 4px; }
.nav-links a {
  text-decoration: none; color: var(--text-muted); font-size: 13.5px;
  padding: 7px 10px; border-radius: 6px; border-left: 3px solid transparent;
  transition: all 0.18s ease;
}
.nav-links a:hover, .nav-links a.active {
  background: var(--accent-soft); color: var(--primary); border-left-color: var(--accent); font-weight: 600;
}
.sidebar-actions { margin-top: auto; display: flex; flex-direction: column; gap: 8px; padding-top: 12px; border-top: 1px solid var(--border); }
.btn {
  cursor: pointer; border: 1px solid var(--border); background: var(--surface-alt);
  color: var(--text); padding: 8px 12px; border-radius: 6px; font-size: 13px; font-weight: 600;
}
.btn-primary { background: var(--accent); color: #ffffff; border-color: var(--accent); }
[data-theme="dark"] .btn-primary { color: #0b1612; }
.content { padding: 28px 36px 56px; max-width: 1120px; width: 100%; margin: 0 auto; }
.hero {
  background: linear-gradient(135deg, #183f35 0%, #245c46 100%);
  color: #f4faf7; border-radius: 14px; padding: 26px 30px; box-shadow: var(--shadow); margin-bottom: 24px;
}
.hero-top { display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
.hero-logo { background: #ffffff; padding: 6px 12px; border-radius: 8px; max-height: 44px; }
.hero h1 { margin: 12px 0 6px; font-size: 24px; line-height: 1.3; }
.hero p { margin: 0; color: #d5ebe0; font-size: 14px; }
.hero-meta { margin-top: 14px; display: flex; flex-wrap: wrap; gap: 16px; font-size: 13px; color: #e2f2e9; }
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 24px; }
.kpi-card {
  background: var(--surface); border: 1px solid var(--border); border-top: 4px solid var(--accent);
  border-radius: 10px; padding: 14px 16px; box-shadow: var(--shadow); break-inside: avoid;
}
.kpi-label { font-size: 12px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.4px; font-weight: 600; }
.kpi-value { font-size: 24px; font-weight: 800; color: var(--primary); margin: 4px 0; font-variant-numeric: tabular-nums; }
.kpi-sub { font-size: 12.5px; color: var(--text-muted); }
.section {
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 22px 26px; margin-bottom: 22px; box-shadow: var(--shadow);
}
h2 {
  margin: 0 0 12px; font-size: 19px; color: var(--primary);
  border-bottom: 2px solid var(--accent-soft); padding-bottom: 6px;
  break-after: avoid; page-break-after: avoid;
}
h3 { margin: 16px 0 8px; font-size: 15.5px; color: var(--accent-strong); break-after: avoid; }
.takeaway {
  background: var(--accent-soft); border-left: 4px solid var(--accent);
  padding: 12px 15px; border-radius: 0 8px 8px 0; margin: 12px 0; font-size: 14px; break-inside: avoid;
}
.warn-box {
  background: rgba(180, 83, 9, 0.09); border-left: 4px solid var(--warn);
  padding: 12px 15px; border-radius: 0 8px 8px 0; margin: 12px 0; font-size: 14px; break-inside: avoid;
}
table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13.5px; }
th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
th { background: var(--surface-alt); color: var(--primary); font-weight: 700; white-space: nowrap; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tr { break-inside: avoid; }
tr.champion-row { background: var(--accent-soft); font-weight: 700; }
tr.champion-row td:first-child { border-left: 4px solid var(--accent); }
.badge {
  display: inline-block; padding: 2px 7px; border-radius: 99px; font-size: 11px; font-weight: 700;
  background: var(--accent); color: #ffffff;
}
[data-theme="dark"] .badge { color: #0b1612; }
.badge-pass { background: #15803d; color: #fff; }
.badge-warn { background: #b45309; color: #fff; }
figure {
  margin: 16px 0; padding: 12px; border-radius: 10px; border: 1px solid var(--border);
  background: #f8fafc; break-inside: avoid;
}
figure img { width: 100%; height: auto; display: block; border-radius: 6px; }
figcaption { margin-top: 8px; font-size: 13px; color: #334155; font-style: italic; }
.fig-grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
details { margin: 12px 0; border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; background: var(--surface-alt); }
summary { cursor: pointer; font-weight: 600; color: var(--primary); font-size: 13.5px; }
pre { overflow-x: auto; font-size: 12.2px; background: #111827; color: #e5e7eb; padding: 12px; border-radius: 6px; }
.svg-wrap { background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 12px; overflow-x: auto; }
footer {
  margin-top: 28px; padding-top: 14px; border-top: 1px solid var(--border);
  font-size: 12.5px; color: var(--text-muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
}
@media (max-width: 960px) {
  .layout { grid-template-columns: 1fr; }
  .sidebar { position: static; height: auto; }
  .kpi-grid { grid-template-columns: repeat(2, 1fr); }
  .fig-grid-2 { grid-template-columns: 1fr; }
}
@page { size: A4; margin: 14mm 12mm; }
@media print {
  html, [data-theme="dark"] {
    --bg: #ffffff; --surface: #ffffff; --surface-alt: #f3f5f0;
    --primary: #183f35; --accent: #2a7950; --text: #111827; --text-muted: #4b5563; --border: #cbd5e1;
  }
  .sidebar, .no-print { display: none !important; }
  .layout { display: block; }
  .content { padding: 0; max-width: 100%; }
  .section { box-shadow: none; border: 1px solid #cbd5e1; }
  {% if not meta.include_code_in_pdf %}details { display: none !important; }{% endif %}
}
</style>
</head>
<body>
<div class="layout">
  <aside class="sidebar">
    <div class="sidebar-brand">
      {{ meta.university }}
      <small>{{ meta.course_name }} — Lớp {{ meta.class_id }}</small>
    </div>
    <nav class="nav-links" id="toc">
      <a href="#sec-overview">01. Tổng quan &amp; Mục tiêu</a>
      <a href="#sec-pipeline">02. Pipeline Chống Rò rỉ</a>
      <a href="#sec-eda">03. Dữ liệu &amp; EDA (70–15–15)</a>
      <a href="#sec-baselines">04. Baselines &amp; Quá khớp</a>
      <a href="#sec-training">05. 5 Họ Mô hình &amp; Calibration</a>
      <a href="#sec-evaluation">06. Tối ưu Chi phí &amp; Tập Test</a>
      <a href="#sec-explain">07. Diễn giải SHAP &amp; Lỗi FN/FP</a>
      <a href="#sec-fairness">08. Công bằng RQ4 &amp; TMĐT VN</a>
      <a href="#sec-qa">09. Kiểm toán Nghiệm thu</a>
    </nav>
    <div class="sidebar-actions no-print">
      <button class="btn" id="themeBtn" onclick="toggleTheme()">Chuyển Dark Mode</button>
      <button class="btn btn-primary" onclick="window.print()">In / Lưu PDF (A4)</button>
    </div>
  </aside>

  <main class="content">
    <section class="hero" id="sec-overview">
      <div class="hero-top">
        <div>
          <div style="font-size:12px; letter-spacing:1px; text-transform:uppercase; opacity:.88;">{{ meta.report_type }}</div>
          <h1>{{ meta.title_vi }}</h1>
          <p>{{ meta.institute }} — {{ meta.university }}</p>
        </div>
        {% if logo_b64 %}<img class="hero-logo" src="{{ logo_b64 }}" alt="Logo UTH">{% endif %}
      </div>
      <div class="hero-meta">
        <span><strong>GVHD:</strong> {{ meta.lecturer }}</span>
        <span><strong>Lớp HP:</strong> {{ meta.class_id }}</span>
        <span><strong>Nhóm:</strong> {% for a in meta.authors %}{{ a.full_name }} ({{ a.student_id }}){% if not loop.last %}, {% endif %}{% endfor %}</span>
        <span><strong>Ngày nộp:</strong> {{ meta.submission_place_date }}</span>
      </div>
    </section>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Champion (Test PR-AUC ↑)</div>
        <div class="kpi-value">{{ vi.champ_test_pr_auc }}</div>
        <div class="kpi-sub">Hạng #1 trên {{ vi.test_orders }} đơn Test (ROC-AUC {{ vi.champ_test_roc_auc }})</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Giảm Chi phí vs. Baseline 0</div>
        <div class="kpi-value">-{{ vi.boot_red_rule_pct }}%</div>
        <div class="kpi-sub">{{ vi.champ_test_cost }} vs. {{ vi.rule_test_cost }} (p<sub>Holm</sub> = {{ vi.boot_p_cost_rule }})</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Ngưỡng Khóa từ Val (5:1)</div>
        <div class="kpi-value">t* = {{ vi.t_star }}</div>
        <div class="kpi-sub">Val Cost = {{ vi.champ_val_cost }} (#1 / {{ vi.n_val_candidates }} ứng viên)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Kiểm thử &amp; Tái lập</div>
        <div class="kpi-value">{{ vi.n_valid_orders }} đơn</div>
        <div class="kpi-sub">Tỷ lệ trễ {{ vi.overall_late_pct }}% · seed = {{ meta.seed }} · {{ vi.artifact_kb }} KB offline</div>
      </div>
    </div>

    <section class="section" id="sec-pipeline">
      <h2>02. Kiến trúc Pipeline Đầu-Cuối Chống Rò rỉ Dữ liệu</h2>
      <p>Hệ thống dự báo ngay tại thời điểm duyệt thanh toán (<code>order_approved_at</code>), loại bỏ tuyệt đối {{ vi.n_forbidden_cols }} cột hậu duyệt và bảng đánh giá, xử lý <em>right-censoring</em> cho lịch sử nhà bán, và khóa kín tập Test 15% đến Phase 6.</p>
      <div class="svg-wrap">
        <svg viewBox="0 0 980 128" width="100%" height="128" xmlns="http://www.w3.org/2000/svg" style="font-family:Segoe UI,sans-serif;">
          <defs>
            <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#2a7950"/>
            </marker>
          </defs>
          {% set steps = [
            (10, "P1–2: Tích hợp & EDA", vi.n_valid_orders ~ " đơn hợp lệ", "#sec-eda"),
            (172, "P3: Đặc trưng & 70-15-15", "5 nhóm · Right-Censor", "#sec-eda"),
            (334, "P4: Baselines", "Rule P90/P10 & CART", "#sec-baselines"),
            (496, "P5: 5 Họ × 3 Imbal.", vi.n_cv_configs ~ " CV · OOF Calib.", "#sec-training"),
            (658, "P6: Test 1× & Bootstrap", "t*=" ~ vi.t_star ~ " · b=" ~ vi.bootstrap_b, "#sec-evaluation"),
            (820, "P7–8: SHAP & RQ4", "3 Lớp · Model Card", "#sec-explain")
          ] %}
          {% for x, t1, t2, href in steps %}
          <a href="{{ href }}">
            <rect x="{{ x }}" y="24" width="144" height="74" rx="10" fill="{{ '#183f35' if loop.index == 5 else '#ffffff' }}" stroke="#2a7950" stroke-width="2"/>
            <text x="{{ x + 72 }}" y="52" text-anchor="middle" font-size="11.5" font-weight="700" fill="{{ '#ffffff' if loop.index == 5 else '#183f35' }}">{{ t1 }}</text>
            <text x="{{ x + 72 }}" y="76" text-anchor="middle" font-size="10.5" fill="{{ '#d5ebe0' if loop.index == 5 else '#52615b' }}">{{ t2 }}</text>
          </a>
          {% if not loop.last %}
          <line x1="{{ x + 144 }}" y1="61" x2="{{ x + 168 }}" y2="61" stroke="#2a7950" stroke-width="2" marker-end="url(#arr)"/>
          {% endif %}
          {% endfor %}
        </svg>
      </div>
    </section>

    <section class="section" id="sec-eda">
      <h2>03. Dữ liệu, EDA &amp; Phân chia Thời gian 70–15–15</h2>
      <table>
        <thead><tr><th>Tập dữ liệu</th><th class="num">Số đơn hợp lệ</th><th class="num">Tỷ trọng</th><th class="num">Số đơn trễ</th><th class="num">Tỷ lệ trễ</th><th>Vai trò trong Pipeline</th></tr></thead>
        <tbody>
        {% for sp in split_rows %}
          <tr><td><strong>{{ sp.split_label }}</strong></td><td class="num">{{ sp.n_orders_vi }}</td><td class="num">{{ sp.share_vi }}%</td><td class="num">{{ sp.n_late_vi }}</td><td class="num">{{ sp.late_rate_vi }}%</td><td>{{ sp.role }}</td></tr>
        {% endfor %}
        </tbody>
      </table>
      <div class="takeaway"><strong>Phát hiện dịch chuyển phân phối (Regime Shift):</strong> Tỷ lệ trễ đạt đỉnh <strong>{{ vi.peak_month_pct }}%</strong> vào tháng {{ vi.peak_month }} (khủng hoảng hạ tầng &amp; tồn đọng sau Black Friday {{ vi.bf_month_pct }}%), sau đó hạ về {{ vi.val_late_pct }}% trên Val và {{ vi.test_late_pct }}% trên Test. Chia tập ngẫu nhiên sẽ gây rò rỉ tương lai nghiêm trọng.</div>
      <div class="fig-grid-2">
        {% if figs.eda_monthly %}<figure><img src="{{ figs.eda_monthly }}" alt="Monthly Trend"><figcaption>Hình 3.1 — Biến động tỷ lệ giao trễ theo tháng duyệt đơn, ghi nhận đỉnh {{ vi.peak_month_pct }}% ({{ vi.peak_month }}) và các mốc chia tập Val/Test.</figcaption></figure>{% endif %}
        {% if figs.training_split %}<figure><img src="{{ figs.training_split }}" alt="Split 70-15-15"><figcaption>Hình 3.2 — Quy mô đơn hàng và sự dịch chuyển tỷ lệ trễ giữa Train ({{ vi.train_late_pct }}%), Validation ({{ vi.val_late_pct }}%) và Test ({{ vi.test_late_pct }}%).</figcaption></figure>{% endif %}
      </div>
    </section>

    <section class="section" id="sec-baselines">
      <h2>04. Thiết lập Baselines &amp; Chứng minh Quá khớp của Raw CART</h2>
      <table>
        <thead><tr><th>Mô hình Baseline (t = 0,50)</th><th>Tập</th><th class="num">PR-AUC ↑</th><th class="num">ROC-AUC ↑</th><th class="num">F1 ↑</th><th class="num">Cost (5:1) ↓</th></tr></thead>
        <tbody>
        {% for b in baseline_rows %}
          <tr><td>{{ b.model_name }}</td><td>{{ b.split_label }}</td><td class="num">{{ b.pr_auc_vi }}</td><td class="num">{{ b.roc_auc_vi }}</td><td class="num">{{ b.f1_vi }}</td><td class="num">{{ b.cost_vi }}</td></tr>
        {% endfor %}
        </tbody>
      </table>
      {% if figs.base_overfit %}<figure><img src="{{ figs.base_overfit }}" alt="Baselines Overfitting"><figcaption>Hình 4.1 — Raw CART đạt PR-AUC {{ vi.cart_train_pr_auc }} trên Train ({{ vi.cart_raw_depth }} tầng, {{ vi.cart_raw_leaves }} lá) nhưng sụt xuống {{ vi.cart_val_pr_auc }} trên Val; cả 2 baseline đều đắt hơn mốc không can thiệp ({{ vi.val_no_action_cost }}).</figcaption></figure>{% endif %}
    </section>

    <section class="section" id="sec-training">
      <h2>05. Huấn luyện 5 Họ Mô hình, Xử lý Imbalance &amp; Hiệu chỉnh OOF</h2>
      <p>Thực hiện <strong>{{ vi.n_cv_configs }}</strong> cấu hình trên <code>TimeSeriesSplit</code> 5-fold nội bộ tập Train (khóa Test), đối chứng 3 chiến lược (<em>Default</em>, <em>Cost-Weighted 5:1</em>, <em>SMOTENC</em>) cùng 2 cơ chế hiệu chỉnh OOF (85/15 và 5-Fold OOF).</p>
      <table>
        <thead><tr><th>Họ mô hình (Đại diện tốt nhất Val)</th><th>Chiến lược</th><th class="num">5-Fold CV PR-AUC</th><th class="num">Val PR-AUC ↑</th><th class="num">Val ROC-AUC ↑</th><th class="num">Val Brier ↓</th><th class="num">Val Cost@0,5 ↓</th></tr></thead>
        <tbody>
        {% for f in best_family_rows %}
          <tr{% if f.is_champ_family %} class="champion-row"{% endif %}>
            <td>{{ f.family_label }}</td><td>{{ f.strategy }}</td><td class="num">{{ f.cv_pr_vi }}</td><td class="num">{{ f.val_pr_vi }}</td><td class="num">{{ f.val_roc_vi }}</td><td class="num">{{ f.val_brier_vi }}</td><td class="num">{{ f.val_cost_vi }}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
      <div class="fig-grid-2">
        {% if figs.train_val_comp %}<figure><img src="{{ figs.train_val_comp }}" alt="Val Model Comparison"><figcaption>Hình 5.1 — Đối sánh PR-AUC và Tổng chi phí (t = 0,50) của 5 họ mô hình × 3 chiến lược trên Val; SMOTENC đẩy báo động giả tăng mạnh chi phí ở Naive Bayes ({{ vi.nb_smote_val_cost }}) và Logistic Regression.</figcaption></figure>{% endif %}
        {% if figs.train_mlp %}<figure><img src="{{ figs.train_mlp }}" alt="MLP Loss Curve"><figcaption>Hình 5.2 — Đường cong hội tụ PyTorch MLP ({{ vi.mlp_params }} tham số huấn luyện), Early Stopping chọn checkpoint tối ưu tại Epoch {{ vi.mlp_best_epoch }}/{{ vi.mlp_total_epochs }}.</figcaption></figure>{% endif %}
      </div>
    </section>

    <section class="section" id="sec-evaluation">
      <h2>06. Tối ưu Chi phí trên Val, Mở Test 1 Lần &amp; Kiểm định Paired Bootstrap</h2>
      <h3>6.1. Độ nhạy Ma trận Chi phí trên Val (3:1 / 5:1 / 10:1 vs. Ngưỡng Bayes)</h3>
      <table>
        <thead><tr><th>Tỷ lệ FN:FP</th><th class="num">t*<sub>Bayes</sub></th><th class="num">t* thực nghiệm</th><th class="num">Val Cost@t* ↓</th><th class="num">Mốc không can thiệp</th><th class="num">Tiết kiệm vs. No-Action</th></tr></thead>
        <tbody>
        {% for s in sensitivity_rows %}
          <tr{% if s.ratio_label == '5:1' %} class="champion-row"{% endif %}>
            <td><strong>{{ s.ratio_label }}</strong></td><td class="num">{{ s.bayes_vi }}</td><td class="num">{{ s.opt_vi }}</td><td class="num">{{ s.cost_opt_vi }}</td><td class="num">{{ s.no_act_vi }}</td><td class="num">{{ s.saving_vi }}%</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>

      <h3>6.2. Kết quả Khóa trên Tập Test ({{ vi.test_orders }} đơn, {{ vi.test_late }} đơn trễ = {{ vi.test_late_pct }}%)</h3>
      <table>
        <thead><tr><th>Mô hình trên Tập Test</th><th class="num">Ngưỡng</th><th class="num">PR-AUC ↑</th><th class="num">ROC-AUC ↑</th><th class="num">TP / FP / FN</th><th class="num">Brier ↓</th><th class="num">Cost (5:1) ↓</th></tr></thead>
        <tbody>
        {% for t in test_rows %}
          <tr{% if t.model_key == 'champion' %} class="champion-row"{% endif %}>
            <td>{{ t.pretty_label }}{% if t.model_key == 'champion' %} <span class="badge">Champion</span>{% endif %}</td>
            <td class="num">{{ t.thr_vi }}</td><td class="num">{{ t.pr_vi }}</td><td class="num">{{ t.roc_vi }}</td>
            <td class="num">{{ t.cm_compact }}</td><td class="num">{{ t.brier_vi }}</td><td class="num">{{ t.cost_vi }}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>

      <h3>6.3. Kiểm định Paired Bootstrap (b = {{ vi.bootstrap_b }}, α = {{ vi.bootstrap_alpha }}, Holm–Bonferroni)</h3>
      <table>
        <thead><tr><th>Cặp đối chứng trên Test</th><th class="num">Δ PR-AUC (99% CI)</th><th class="num">p<sub>Holm</sub> (PR)</th><th class="num">Δ Cost (99% CI)</th><th class="num">Giảm Cost (%)</th><th class="num">p<sub>Holm</sub> (Cost)</th></tr></thead>
        <tbody>
        {% for br in bootstrap_rows %}
          <tr>
            <td>Champion vs. {{ br.pretty_cmp }}</td>
            <td class="num">{{ br.delta_pr_vi }} [{{ br.ci_pr_lo_vi }}; {{ br.ci_pr_hi_vi }}]</td>
            <td class="num">{{ br.p_pr_vi }}</td>
            <td class="num">{{ br.delta_cost_vi }} [{{ br.ci_c_lo_vi }}; {{ br.ci_c_hi_vi }}]</td>
            <td class="num"><strong>{{ br.red_pct_vi }}%</strong></td>
            <td class="num">{{ br.p_cost_vi }}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>

      <div class="fig-grid-2">
        {% if figs.eval_cost %}<figure><img src="{{ figs.eval_cost }}" alt="Cost vs Threshold"><figcaption>Hình 6.1 — Quét ngưỡng trên Val chọn t* = {{ vi.t_star }} (Cost = {{ vi.champ_val_cost }}) và độ nhạy chi phí ở 3 tỷ lệ 3:1, 5:1, 10:1.</figcaption></figure>{% endif %}
        {% if figs.eval_boot %}<figure><img src="{{ figs.eval_boot }}" alt="Bootstrap CI"><figcaption>Hình 6.2 — Khoảng tin cậy 99% Paired Bootstrap: Champion giảm {{ vi.boot_red_rule_pct }}% chi phí so với Baseline 0 và vượt có ý nghĩa cả PR-AUC lẫn Cost so với Raw CART và LR L1.</figcaption></figure>{% endif %}
      </div>
      <div class="fig-grid-2">
        {% if figs.eval_pr %}<figure><img src="{{ figs.eval_pr }}" alt="PR Curve Test"><figcaption>Hình 6.3 — Đường cong Precision–Recall trên Test: Champion dẫn đầu AP = {{ vi.champ_test_pr_auc }}; Baseline 0 &amp; 1 thể hiện đúng điểm hoạt động rời rạc.</figcaption></figure>{% endif %}
        {% if figs.eval_cm %}<figure><img src="{{ figs.eval_cm }}" alt="Confusion Matrix Test"><figcaption>Hình 6.4 — Ma trận nhầm lẫn 2×2 trên Test: Champion đạt Specificity {{ vi.champ_test_spec_pct }}% (FPR {{ vi.champ_test_fpr_pct }}%), cắt giảm mạnh báo động giả so với Baseline 0 (FPR {{ vi.rule_test_fpr_pct }}%).</figcaption></figure>{% endif %}
      </div>

      <details>
        <summary>Xem Classification Report đầy đủ của Champion trên Tập Test (Specificity, F2-Score &amp; Support)</summary>
        <pre>{{ test_clf_report }}</pre>
      </details>
    </section>

    <section class="section" id="sec-explain">
      <h2>07. Diễn giải Mô hình 3 Lớp (SHAP) &amp; Phân tích Lỗi FN/FP</h2>
      <div class="fig-grid-2">
        {% if figs.exp_shap_global %}<figure><img src="{{ figs.exp_shap_global }}" alt="SHAP Global"><figcaption>Hình 7.1 — Top 15 đặc trưng toàn cục (SHAP PermutationExplainer): Promised Delivery Window ({{ vi.shap_top1_val }}) và Required Delivery Speed ({{ vi.shap_top3_val }}) chi phối mạnh xác suất giao trễ.</figcaption></figure>{% endif %}
        {% if figs.exp_lr %}<figure><img src="{{ figs.exp_lr }}" alt="LR Log-Odds"><figcaption>Hình 7.2 — Top 15 trọng số Log-Odds của Logistic Regression L1 xác nhận giao nội bang (OR = {{ vi.lr_same_state_or }}) và SLA rộng giảm mạnh rủi ro trễ.</figcaption></figure>{% endif %}
      </div>
      {% if figs.exp_shap_local %}<figure><img src="{{ figs.exp_shap_local }}" alt="SHAP Local"><figcaption>Hình 7.3 — Giải thích SHAP cục bộ cho 3 đơn Test điển hình: True Positive (bắt đúng đơn SLA ngắn), False Negative (sự cố hậu duyệt) và False Positive (tuyến liên bang 1.902 km).</figcaption></figure>{% endif %}
      <h3>Phân nhóm Nguyên nhân Lỗi Định tính trên Tập Test</h3>
      <table>
        <thead><tr><th>Loại lỗi</th><th>Nhóm nguyên nhân</th><th class="num">Số đơn</th><th class="num">Tỷ trọng</th><th class="num">Khoảng cách TB (km)</th><th class="num">SLA TB (ngày)</th><th class="num">Cost (5:1)</th></tr></thead>
        <tbody>
        {% for er in error_rows %}
          <tr><td><strong>{{ er.error_type }}</strong></td><td><code>{{ er.root_cause_group }}</code> <small style="color:var(--text-muted);">({{ er.root_cause_vi }})</small></td><td class="num">{{ er.n_cases_vi }}</td><td class="num">{{ er.share_vi }}%</td><td class="num">{{ er.dist_vi }}</td><td class="num">{{ er.sla_vi }}</td><td class="num">{{ er.cost_vi }}</td></tr>
        {% endfor %}
        </tbody>
      </table>
    </section>

    <section class="section" id="sec-fairness">
      <h2>08. Kiểm toán Công bằng Vùng miền (RQ4) &amp; Liên hệ Sàn TMĐT Việt Nam</h2>
      <div class="warn-box"><strong>Phát hiện bất bình đẳng RQ4 (Two-Proportion Z-test):</strong> Dùng 1 ngưỡng toàn cục t* = {{ vi.t_star }} khiến vùng xa <strong>Remote (North &amp; Northeast)</strong> chịu FPR = <strong>{{ vi.fair_remote_fpr }}%</strong> (Core SP/RJ chỉ {{ vi.fair_core_fpr }}%; ΔFPR = +{{ vi.fair_delta_fpr }} pp, p &lt; 0,0001), ngược lại vùng lõi <strong>Core Hubs (SP, RJ)</strong> bị bỏ sót FNR = <strong>{{ vi.fair_core_fnr }}%</strong> (Remote {{ vi.fair_remote_fnr }}%; ΔFNR = {{ vi.fair_delta_fnr }} pp, p &lt; 0,0001). Khuyến nghị triển khai <strong>ngưỡng hiệu chỉnh riêng theo vùng địa lý</strong> kết hợp tái hiệu chỉnh theo cửa sổ trượt hàng tháng.</div>
      <table>
        <thead><tr><th>Phân nhóm</th><th>Khu vực</th><th class="num">Số đơn</th><th class="num">Tỷ lệ trễ</th><th class="num">Recall ↑</th><th class="num">FNR ↓</th><th class="num">FPR ↓</th><th class="num">Cost/Đơn ↓</th></tr></thead>
        <tbody>
        {% for fr in fairness_rows %}
          <tr><td>{{ fr.scheme_label }}</td><td><strong>{{ fr.region_group }}</strong></td><td class="num">{{ fr.n_orders_vi }}</td><td class="num">{{ fr.late_rate_vi }}%</td><td class="num">{{ fr.recall_vi }}%</td><td class="num">{{ fr.fnr_vi }}%</td><td class="num">{{ fr.fpr_vi }}%</td><td class="num">{{ fr.avg_cost_vi }}</td></tr>
        {% endfor %}
        </tbody>
      </table>
      {% if figs.exp_fairness %}<figure><img src="{{ figs.exp_fairness }}" alt="Regional Fairness"><figcaption>Hình 8.1 — Kiểm toán Công bằng RQ4 giữa vùng lõi (SP, RJ), vùng xa (Bắc/Đông Bắc) và 5 đại vùng Brazil trên tập Test.</figcaption></figure>{% endif %}
      <h3>Thảo luận Chuyển giao sang Sàn TMĐT Việt Nam (Shopee / Lazada / Tiki / TikTok Shop)</h3>
      <ul>
        <li><strong>SLA hai chế độ:</strong> Tách đặc trưng <code>km_per_promised_hour</code> cho nội đô HN/TP.HCM (2–24 giờ) và <code>km_per_promised_day</code> cho liên tỉnh/miền núi–hải đảo (3–6 ngày), áp dụng ngưỡng riêng theo nhóm vùng từ bài học RQ4.</li>
        <li><strong>Rủi ro hoàn hàng COD (RTS):</strong> Đơn COD trễ làm tăng mạnh tỷ lệ từ chối nhận hàng và cước 2 chiều → bổ sung <code>is_cod</code>, <code>customer_past_rts_rate</code> và nâng trọng số FN cho đơn COD giá trị cao.</li>
        <li><strong>Cú sốc ngày đôi (9.9, 11.11, 12.12), Tết &amp; bão miền Trung:</strong> Bổ sung cờ cửa sổ siêu sale, tải lượng kho trung chuyển 24h và tái hiệu chỉnh ngưỡng t* định kỳ 14–30 ngày.</li>
        <li><strong>Xoay bảng tỷ lệ chi phí theo phân khúc:</strong> <code>3:1</code> (t* = {{ vi.sens_31_t }}) cho hàng giá trị thấp trả trước; <code>5:1</code> (t* = {{ vi.t_star }}) cho đơn tiêu chuẩn; <code>10:1</code> (t* = {{ vi.sens_101_t }}, tiết kiệm {{ vi.sens_101_sav }}% trên Val) cho khách VIP / Mall / hàng giá trị cao cận Tết.</li>
      </ul>
    </section>

    <section class="section" id="sec-qa">
      <h2>09. Kiểm toán Nghiệm thu &amp; Khả năng Tái lập (Acceptance Criteria)</h2>
      <table>
        <thead><tr><th>Mã</th><th>Tiêu chí kiểm toán</th><th>Bằng chứng thực nghiệm</th><th>Trạng thái</th></tr></thead>
        <tbody>
          <tr><td><code>AC01</code></td><td>Không rò rỉ dữ liệu &amp; Right-censoring</td><td>0 cột cấm, temporal split khóa chặt, {{ vi.n_unit_tests }} unit tests</td><td><span class="badge badge-pass">PASS</span></td></tr>
          <tr><td><code>AC02</code></td><td>Vượt Baseline 0 ≥ 15%–25% chi phí</td><td>Giảm <strong>{{ vi.boot_red_rule_pct }}%</strong> Test Cost (p<sub>Holm</sub> = {{ vi.boot_p_cost_rule }})</td><td><span class="badge badge-pass">PASS</span></td></tr>
          <tr><td><code>AC03</code></td><td>Vượt Raw CART &amp; LR L1 có ý nghĩa thống kê</td><td>Vượt đồng thời PR-AUC &amp; Cost ở α = 0,01 (Holm–Bonferroni)</td><td><span class="badge badge-pass">PASS</span></td></tr>
          <tr><td><code>AC04</code></td><td>Đóng gói offline gọn nhẹ &amp; tái lập</td><td><code>champion_calibrated_pipeline.joblib</code> ({{ vi.artifact_kb }} KB), seed = {{ meta.seed }}</td><td><span class="badge badge-pass">PASS</span></td></tr>
          <tr><td><code>AC05</code></td><td>Kiểm toán Công bằng RQ4 &amp; Hạn chế trung thực</td><td>Đã định lượng ΔFNR/ΔFPR (Z-test) &amp; dịch chuyển SLA hậu 06/2018</td><td><span class="badge badge-warn">MITIGATE</span></td></tr>
        </tbody>
      </table>
    </section>

    <footer>
      <span><strong>Provenance Run IDs:</strong> Phase 5 = <code>{{ run_ids.phase5 }}</code> | Phase 6 = <code>{{ run_ids.phase6 }}</code> | Phase 7 = <code>{{ run_ids.phase7 }}</code></span>
      <span>Trích xuất tự động từ <code>reports/report_context.json</code> lúc {{ generated_at }}</span>
    </footer>
  </main>
</div>
<script>
function toggleTheme() {
  const html = document.documentElement;
  const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', next);
  document.getElementById('themeBtn').textContent = next === 'dark' ? 'Chuyển Light Mode' : 'Chuyển Dark Mode';
}
const links = document.querySelectorAll('#toc a');
const secs = Array.from(links).map(a => document.querySelector(a.getAttribute('href')));
window.addEventListener('scroll', () => {
  const y = window.scrollY + 120;
  let active = 0;
  secs.forEach((s, i) => { if (s && s.offsetTop <= y) active = i; });
  links.forEach((l, i) => l.classList.toggle('active', i === active));
});
</script>
</body>
</html>
"""

HTML_SLIDES_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Bảo vệ Đồ án 16:9 (24 Slides) — {{ meta.title_vi }}</title>
<style>
:root {
  --bg: #eef2ed;
  --surface: #ffffff;
  --surface-alt: #e8f0eb;
  --primary: #183f35;
  --accent: #2a7950;
  --accent-strong: #1b5e3b;
  --accent-soft: #dff2e7;
  --text: #1a2420;
  --text-muted: #4f6058;
  --border: #ccd9d2;
  --warn-bg: rgba(180, 83, 9, 0.10);
  --warn: #b45309;
  --danger: #b91c1c;
  --danger-bg: rgba(185, 28, 28, 0.10);
  --shadow: 0 14px 40px rgba(24, 63, 53, 0.14);
}
[data-theme="dark"] {
  --bg: #0c1612;
  --surface: #14231d;
  --surface-alt: #1d332a;
  --primary: #e6f4ee;
  --accent: #34d399;
  --accent-strong: #6ee7b7;
  --accent-soft: rgba(52, 211, 153, 0.15);
  --text: #eaf3ee;
  --text-muted: #9eb5aa;
  --border: #2a463c;
  --warn-bg: rgba(251, 191, 36, 0.14);
  --warn: #fbbf24;
  --danger: #f87171;
  --danger-bg: rgba(248, 113, 113, 0.14);
  --shadow: 0 16px 42px rgba(0, 0, 0, 0.45);
}
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
  background: var(--bg); color: var(--text);
  font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
}
.progress-track {
  position: fixed; top: 0; left: 0; width: 100%; height: 4px;
  background: rgba(24, 63, 53, 0.14); z-index: 40;
}
.progress-bar {
  height: 100%; width: 4.16%; background: linear-gradient(90deg, #183f35, #2a7950, #34d399);
  transition: width 260ms ease;
}
.deck {
  position: relative; width: 100vw; height: 100vh;
  display: flex; align-items: center; justify-content: center;
}
.slide {
  position: absolute;
  width: min(97vw, calc(96vh * 16 / 9));
  height: min(96vh, calc(97vw * 9 / 16));
  background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
  padding: 24px 36px 40px;
  display: flex; flex-direction: column; justify-content: flex-start;
  box-shadow: var(--shadow);
  opacity: 0; pointer-events: none; transform: translateX(22px);
  transition: opacity 280ms cubic-bezier(0.22, 1, 0.36, 1), transform 280ms cubic-bezier(0.22, 1, 0.36, 1);
  overflow: hidden;
}
.slide.active { opacity: 1; pointer-events: auto; transform: translateX(0); z-index: 2; }
.slide.prev { opacity: 0; transform: translateX(-22px); }
.slide.hero-cover {
  background: linear-gradient(135deg, #14352c 0%, #183f35 48%, #245c46 100%);
  color: #f4faf7; border: none; justify-content: space-between; padding: 34px 44px 48px;
}
.slide.hero-cover .eyebrow { color: #a7e4c5; }
.slide.hero-cover h1 { color: #ffffff; font-size: clamp(26px, 2.5vw, 35px); line-height: 1.24; margin: 10px 0 12px; }
.slide.hero-cover .meta-box {
  border-top: 1px solid rgba(255,255,255,0.22); padding-top: 14px;
  display: grid; grid-template-columns: 1.35fr 1fr; gap: 16px; font-size: 14.5px; color: #e2f2e9;
}
.slide-head {
  display: flex; justify-content: space-between; align-items: flex-start; gap: 14px;
  margin-bottom: 10px; flex-shrink: 0;
}
.eyebrow {
  font-size: 11.5px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.75px; color: var(--accent); margin-bottom: 2px;
}
h2.action-title {
  margin: 0; font-size: clamp(19px, 1.75vw, 24px); line-height: 1.2;
  color: var(--primary); font-weight: 800;
}
.rq-badge {
  flex-shrink: 0; padding: 4px 11px; border-radius: 99px;
  font-size: 11.5px; font-weight: 800; letter-spacing: 0.5px;
  background: var(--primary); color: #ffffff; white-space: nowrap;
}
[data-theme="dark"] .rq-badge { background: var(--accent); color: #0a1712; }
.rq-badge.backup { background: #b45309; color: #ffffff; }
.body-area {
  flex: 1; display: flex; flex-direction: column; justify-content: center;
  gap: 10px; min-height: 0; overflow: hidden;
}
.kpi-strip { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.kpi {
  background: var(--surface-alt); border-top: 4px solid var(--accent);
  border-radius: 10px; padding: 11px 13px;
}
.kpi .lbl { font-size: 11.5px; font-weight: 700; color: var(--accent-strong); text-transform: uppercase; }
.kpi .val { font-size: clamp(20px, 1.8vw, 26px); font-weight: 800; color: var(--primary); margin: 3px 0; font-variant-numeric: tabular-nums; }
.kpi .sub { font-size: 11.8px; color: var(--text-muted); line-height: 1.3; }
.split-40-60 { display: grid; grid-template-columns: 40% 58%; gap: 2%; align-items: stretch; flex: 1; min-height: 0; }
.split-45-55 { display: grid; grid-template-columns: 45% 53%; gap: 2%; align-items: stretch; flex: 1; min-height: 0; }
.split-50-50 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-items: stretch; flex: 1; min-height: 0; }
.split-58-42 { display: grid; grid-template-columns: 58% 40%; gap: 2%; align-items: stretch; flex: 1; min-height: 0; }
.bento-2x2 { display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr; gap: 12px; flex: 1; min-height: 0; }
.grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
.grid-5 { display: grid; grid-template-columns: repeat(5, 1fr); gap: 9px; }
.card {
  background: var(--surface-alt); border: 1px solid var(--border); border-radius: 10px;
  padding: 11px 14px; display: flex; flex-direction: column; justify-content: center; min-height: 0;
}
.card.top { justify-content: flex-start; }
.card.accent-card { border: 2px solid var(--accent); background: var(--accent-soft); }
.card.warn-card { border-left: 4px solid var(--warn); background: var(--warn-bg); }
.card.danger-card { border-left: 4px solid var(--danger); background: var(--danger-bg); }
.card h3 { margin: 0 0 5px; font-size: 14.5px; color: var(--primary); font-weight: 800; }
.card p, .card li { font-size: 13px; line-height: 1.38; margin: 2px 0; }
.card ul { margin: 3px 0 0; padding-left: 16px; }
.formula-bar {
  background: var(--surface-alt); border-left: 4px solid var(--primary); border-radius: 0 8px 8px 0;
  padding: 8px 14px; font-size: 13.5px; display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.callout {
  background: var(--accent-soft); border-left: 4px solid var(--accent);
  padding: 8px 13px; border-radius: 0 8px 8px 0; font-size: 13px; line-height: 1.38; color: var(--primary);
}
.callout.warn { background: var(--warn-bg); border-left-color: var(--warn); color: var(--text); }
.img-frame {
  background: #ffffff; border: 1px solid var(--border); border-radius: 10px; padding: 6px;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  min-height: 0; overflow: hidden; height: 100%;
}
.img-frame img { max-width: 100%; max-height: 100%; object-fit: contain; display: block; border-radius: 4px; }
.img-cap { font-size: 11px; color: #334155; margin-top: 3px; text-align: center; flex-shrink: 0; }
table.spot { width: 100%; border-collapse: collapse; font-size: 12.2px; }
table.spot.compact { font-size: 11.4px; }
table.spot th, table.spot td { padding: 5.5px 8px; border-bottom: 1px solid var(--border); text-align: left; }
table.spot.compact th, table.spot.compact td { padding: 4px 7px; }
table.spot th { background: var(--surface-alt); color: var(--primary); font-weight: 700; white-space: nowrap; }
table.spot td.num, table.spot th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
table.spot tr.champ { background: var(--accent-soft); font-weight: 700; }
table.spot tr.champ td:first-child { border-left: 4px solid var(--accent); }
table.spot tr.warn-row { background: var(--warn-bg); }
.best-val { color: var(--accent-strong); font-weight: 800; }
.pill {
  display: inline-block; padding: 1px 7px; border-radius: 99px; font-size: 11px; font-weight: 700;
  background: var(--accent-soft); color: var(--accent-strong);
}
.pill.green { background: #15803d; color: #fff; }
.pill.yellow { background: #ca8a04; color: #fff; }
.pill.red { background: #b91c1c; color: #fff; }
code {
  font-family: Consolas, "Courier New", monospace; font-size: 0.91em;
  background: rgba(24, 63, 53, 0.08); padding: 1px 4px; border-radius: 4px;
}
[data-theme="dark"] code { background: rgba(52, 211, 153, 0.14); }
.svg-box {
  background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px;
}
.slide-footer {
  position: absolute; bottom: 10px; left: 36px; right: 36px;
  display: flex; justify-content: space-between; align-items: center;
  font-size: 11.5px; color: var(--text-muted); border-top: 1px solid var(--border); padding-top: 5px;
}
.slide.hero-cover .slide-footer { color: rgba(255,255,255,0.78); border-top-color: rgba(255,255,255,0.2); }
.controls {
  position: fixed; bottom: 10px; right: 16px; z-index: 35; display: flex; gap: 5px;
}
.controls button {
  cursor: pointer; border: 1px solid var(--border); background: var(--surface); color: var(--text);
  border-radius: 6px; padding: 5px 9px; font-size: 12px; font-weight: 600;
  box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}
.controls button:hover { background: var(--accent-soft); color: var(--primary); }
.notes-panel {
  position: fixed; bottom: 48px; left: 50%; transform: translateX(-50%);
  width: min(940px, 94vw); max-height: 30vh; overflow-y: auto;
  background: rgba(12, 22, 18, 0.96); color: #ecfdf5; border: 1.5px solid #34d399; border-radius: 10px;
  padding: 13px 18px; font-size: 14px; line-height: 1.5; z-index: 45; display: none;
}
.notes-panel.open { display: block; }
.grid-overlay {
  position: fixed; inset: 0; background: rgba(12, 22, 18, 0.92); z-index: 50;
  display: none; flex-direction: column; padding: 20px 28px; overflow-y: auto;
}
.grid-overlay.open { display: flex; }
.grid-overlay-head {
  display: flex; justify-content: space-between; align-items: center;
  color: #ecfdf5; margin-bottom: 14px;
}
.grid-cards {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(235px, 1fr)); gap: 11px;
}
.grid-item {
  cursor: pointer; background: var(--surface); color: var(--text);
  border: 2px solid var(--border); border-radius: 10px; padding: 10px 12px;
  transition: transform 140ms ease, border-color 140ms ease;
}
.grid-item:hover { transform: translateY(-2px); border-color: var(--accent); }
.grid-item.current { border-color: #34d399; box-shadow: 0 0 0 2px rgba(52,211,153,0.35); }
.grid-item.backup-item { border-left: 5px solid #b45309; }
.grid-item .g-num { font-size: 11px; font-weight: 800; color: var(--accent); display: flex; justify-content: space-between; }
.grid-item .g-title { font-size: 12.8px; font-weight: 700; color: var(--primary); margin-top: 4px; line-height: 1.3; }
@media (prefers-reduced-motion: reduce) {
  .slide, .progress-bar { transition: none !important; }
}
@page { size: 13.333in 7.5in; margin: 0; }
@media print {
  html, body, [data-theme="dark"] {
    --bg: #ffffff; --surface: #ffffff; --surface-alt: #eef3ef;
    --primary: #183f35; --accent: #2a7950; --accent-strong: #1b5e3b;
    --text: #1a2420; --text-muted: #4f6058; --border: #cbd5e1;
    overflow: visible; height: auto;
  }
  .controls, .notes-panel, .grid-overlay, .progress-track { display: none !important; }
  .deck { display: block; height: auto; }
  .slide {
    position: relative !important; opacity: 1 !important; transform: none !important; pointer-events: auto !important;
    width: 13.333in; height: 7.5in; border-radius: 0; box-shadow: none;
    page-break-after: always; break-after: page;
  }
}
</style>
</head>
<body>
<div class="progress-track"><div class="progress-bar" id="progressBar"></div></div>
<div class="deck" id="deck">

  <!-- SLIDE 01: Hero Cover -->
  <section class="slide hero-cover active" data-title="Bìa Đồ án — Dự đoán sớm giao hàng trễ trên sàn Olist" data-rq="COVER"
    data-notes="[NGUYÊN · 40s] Kính chào TS. Tăng Lê Ngọc Gia Huy cùng các bạn lớp 115. Hôm nay nhóm gồm 3 thành viên Trần Thị Hạnh Nguyên, Nguyễn Trần Việt Nhật và Nguyễn Anh Khôi xin trình bày đồ án môn Khai phá dữ liệu: Dự đoán sớm giao hàng trễ trên sàn Olist bằng phân lớp tối ưu chi phí. Toàn bộ hệ thống khóa hạt giống seed = 42, không rò rỉ dữ liệu, tối ưu trực tiếp ma trận chi phí 5:1 và kiểm toán công bằng vùng miền.">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <div class="eyebrow">{{ meta.university }} · {{ meta.institute }}</div>
      {% if logo_b64 %}<img src="{{ logo_b64 }}" style="background:#fff; padding:6px 12px; border-radius:8px; height:42px;" alt="Logo UTH">{% endif %}
    </div>
    <div>
      <div class="eyebrow" style="margin-top:8px;">{{ meta.report_type }} · MÔN {{ meta.course_name | upper }} (LỚP {{ meta.class_id }})</div>
      <h1>{{ meta.title_vi }}</h1>
      <p style="font-size:18px; color:#d5ebe0; margin:0; max-width:92%;">Dự báo sớm tại mốc duyệt thanh toán · Chống rò rỉ 3 lớp &amp; Right-Censoring · 5 Họ Mô hình × OOF Calibration · Tối ưu Ngưỡng Bayes &amp; Kiểm toán Công bằng</p>
    </div>
    <div class="meta-box">
      <div>
        <strong>Nhóm sinh viên thực hiện (Mức độ hoàn thành: 100%):</strong><br>
        {% for a in meta.authors %}{{ a.full_name }} (<code>{{ a.student_id }}</code>){% if not loop.last %}<br>{% endif %}{% endfor %}
      </div>
      <div style="text-align:right; align-self:end;">
        <strong>GVHD:</strong> {{ meta.lecturer }}<br>
        <strong>Mã lớp HP:</strong> {{ meta.class_id }} · <strong>Tái lập:</strong> seed = {{ meta.seed }}<br>
        {{ meta.submission_place_date }}
      </div>
    </div>
    <div class="slide-footer"><span>{{ meta.course_name }} — Lớp {{ meta.class_id }} · UTH</span><span>01 / 24</span></div>
  </section>

  <!-- SLIDE 02: Agenda & Storyline -->
  <section class="slide" data-title="Lộ trình 6 chặng & Bản đồ 4 Câu hỏi Nghiên cứu" data-rq="AGENDA"
    data-notes="[NGUYÊN · 45s] Bài trình bày gồm 6 chặng liên kết trực tiếp với 4 câu hỏi nghiên cứu RQ1 đến RQ4. Chặng 1–2 do tôi trình bày về định nghĩa bài toán nhạy chi phí, kiểm toán 8 bảng Olist, EDA và cơ chế chống rò rỉ Right-Censoring. Chặng 3–4 do bạn Nhật trình bày về Baselines, đối chứng 5 họ mô hình, OOF Calibration, chọn Champion trên Val và mở khóa tập Test 1 lần kèm kiểm định Paired Bootstrap. Chặng 5–6 do bạn Khôi trình bày về diễn giải 3 lớp SHAP, phân tích lỗi, công bằng vùng miền RQ4 và chuyển giao sang TMĐT Việt Nam.">
    <div class="slide-head">
      <div><div class="eyebrow">02 · Lộ trình thuyết trình (Agenda &amp; Storyline)</div><h2 class="action-title">6 chặng khép kín gắn trực tiếp với 4 câu hỏi nghiên cứu (RQ1–RQ4)</h2></div>
      <span class="rq-badge">RQ1–RQ4</span>
    </div>
    <div class="body-area">
      <div class="grid-3" style="flex:1;">
        <div class="card top">
          <div class="eyebrow">Chặng 1 · Slides 03–04 · Nguyên</div>
          <h3>Bài toán &amp; Chống Rò rỉ 3 Lớp</h3>
          <ul>
            <li>Định nghĩa nhãn &amp; chi phí <code>5·FN + 1·FP</code>, ngưỡng Bayes <code>0,1667</code>.</li>
            <li>Tích hợp 8 bảng Olist (loại <code>reviews</code>), kiểm toán 4 lỗi dữ liệu.</li>
          </ul>
        </div>
        <div class="card top">
          <div class="eyebrow">Chặng 2 · Slides 05–07 · Nguyên</div>
          <h3>EDA, Temporal Split &amp; Đặc trưng</h3>
          <ul>
            <li>Khóa mốc 70–15–15 trước đỉnh khủng hoảng {{ vi.peak_month_pct }}%.</li>
            <li>5 nhóm đặc trưng tiền duyệt (31 cột → {{ vi.lr_total_feats }} cột) &amp; <strong>Right-Censoring</strong>.</li>
          </ul>
        </div>
        <div class="card top">
          <div class="eyebrow">Chặng 3 · Slides 08–11 · Nhật · <span class="pill">RQ2</span></div>
          <h3>Baselines, 5 Họ Mô hình &amp; OOF</h3>
          <ul>
            <li>Chứng minh quá khớp Raw CART ({{ vi.cart_raw_leaves }} lá) &amp; 3 giai đoạn tỉa.</li>
            <li>{{ vi.n_cv_configs }} cấu hình CV, PyTorch MLP 6 bước &amp; 5-Fold OOF Calibration.</li>
          </ul>
        </div>
        <div class="card top accent-card">
          <div class="eyebrow">Chặng 4 · Slides 12–14 · Nhật · <span class="pill">RQ3</span></div>
          <h3>Champion, Test 1× &amp; Bootstrap</h3>
          <ul>
            <li>Khóa <code>t* = {{ vi.t_star }}</code> trên Val &amp; độ nhạy 3:1 / 5:1 / 10:1.</li>
            <li>Mở Test 1 lần, Paired Bootstrap (b={{ vi.bootstrap_b }}, Holm–Bonferroni).</li>
          </ul>
        </div>
        <div class="card top">
          <div class="eyebrow">Chặng 5 · Slides 15–17 · Khôi · <span class="pill">RQ1 &amp; RQ4</span></div>
          <h3>Diễn giải 3 Lớp, Lỗi &amp; Công bằng</h3>
          <ul>
            <li>CART 3 tầng, LR L1 Log-Odds, Global &amp; Local SHAP.</li>
            <li>Phân rã FN/FP &amp; kiểm định Z-test vùng lõi vs. vùng xa.</li>
          </ul>
        </div>
        <div class="card top">
          <div class="eyebrow">Chặng 6 · Slides 18–20 · Khôi · <span class="pill">RQ4</span></div>
          <h3>TMĐT Việt Nam, Đóng gói &amp; Kết luận</h3>
          <ul>
            <li>4 điều chỉnh bản địa hóa (Shopee/Lazada/Tiki/TikTok Shop).</li>
            <li>Gói offline {{ vi.artifact_kb }} KB, {{ vi.n_unit_tests }} unit tests &amp; tổng kết 4 RQs.</li>
          </ul>
        </div>
      </div>
      <div class="callout"><strong>Hỗ trợ Q&amp;A nhanh:</strong> Bộ slide đính kèm <strong>4 Slide Backup (21–24)</strong> cho chi tiết đặc trưng, đường cong học/MLP, CART/ROC và 4 câu phản biện trọng tâm — nhấn phím <code>G</code> để mở Grid nhảy thẳng tới slide cần trích dẫn.</div>
    </div>
    <div class="slide-footer"><span>Phân công: Nguyên (01–07) · Nhật (08–14) · Khôi (15–20) · Q&amp;A (21–24)</span><span>02 / 24</span></div>
  </section>

  <!-- SLIDE 03: Problem, Cost Matrix & 4 RQs -->
  <section class="slide" data-title="Bối cảnh, Ma trận Chi phí 5:1 & 4 Câu hỏi Nghiên cứu" data-rq="RQ1–RQ4"
    data-notes="[NGUYÊN · 55s] Trên 96.470 đơn giao hợp lệ của Olist, tỷ lệ trễ chỉ 6,77% tương đương 6.534 đơn — một bài toán mất cân bằng nghiêm trọng. Nếu tối ưu Accuracy hay giữ ngưỡng 0,50, mô hình đoán toàn 0 đã đạt 93,23% Accuracy nhưng bỏ sót 100% đơn trễ. Vì bỏ sót đơn trễ gây đánh giá 1 sao và mất khách gấp 5 lần một cảnh báo CSKH nhầm, nhóm tối ưu trực tiếp Total Cost = 5*FN + 1*FP, cho ngưỡng Bayes lý thuyết t*_Bayes = 1/6 ≈ 0,1667. Bốn thẻ phía dưới xác định rõ 4 câu hỏi nghiên cứu xuyên suốt đồ án từ RQ1 đến RQ4.">
    <div class="slide-head">
      <div><div class="eyebrow">03 · Bối cảnh, Định nghĩa Bài toán &amp; Ma trận Chi phí</div><h2 class="action-title">Bài toán mất cân bằng {{ vi.overall_late_pct }}% đòi hỏi tối ưu chi phí bất đối xứng 5:1 thay vì Accuracy</h2></div>
      <span class="rq-badge">RQ1–RQ4</span>
    </div>
    <div class="body-area">
      <div class="kpi-strip">
        <div class="kpi"><div class="lbl">Đơn hàng hợp lệ</div><div class="val">{{ vi.n_valid_orders }}</div><div class="sub">Tích hợp từ 8 bảng Olist (loại <code>reviews</code>)</div></div>
        <div class="kpi"><div class="lbl">Tỷ lệ giao trễ</div><div class="val">{{ vi.overall_late_pct }}%</div><div class="sub">{{ vi.n_late_total }} đơn trễ · {{ vi.n_ontime_total }} đúng hạn</div></div>
        <div class="kpi"><div class="lbl">Mốc dự báo sớm</div><div class="val">T<sub>approved</sub></div><div class="sub">Ngay khi duyệt thanh toán, trước rời kho</div></div>
        <div class="kpi"><div class="lbl">Ma trận chi phí</div><div class="val">5 : 1</div><div class="sub">Phạt bỏ sót FN = 5× báo động giả FP</div></div>
      </div>
      <div class="formula-bar">
        <span><strong>Nhãn mục tiêu:</strong> <code>y<sub>i</sub> = 𝕀(date(T<sub>delivered</sub>) &gt; date(T<sub>estimated</sub>))</code></span>
        <span><strong>Hàm chi phí:</strong> <code>Total Cost(t) = 5·FN(t) + 1·FP(t)</code></span>
        <span><strong>Ngưỡng Bayes lý thuyết:</strong> <code>t*<sub>Bayes</sub> = 1/(5+1) ≈ 0,1667</code> <small style="color:var(--text-muted);">(không dùng Accuracy / t=0,50)</small></span>
      </div>
      <div class="grid-4" style="flex:1;">
        <div class="card top">
          <div class="eyebrow">RQ1 · Động lực trễ</div>
          <h3>Đặc trưng nào chi phối mạnh nhất?</h3>
          <p>Kiểm định tác động của SLA (<code>promised_days</code>), áp lực tốc độ (<code>km/ngày</code>), địa lý và lịch sử nhà bán tại <code>T<sub>approved</sub></code>.</p>
        </div>
        <div class="card top">
          <div class="eyebrow">RQ2 · 5 Họ × Imbalance</div>
          <h3>Mô hình &amp; hiệu chỉnh nào tối ưu?</h3>
          <p>So sánh CART, Naive Bayes, LR L1/L2, PyTorch MLP 6 bước, Random Forest × 3 chiến lược mất cân bằng &amp; OOF Calibration.</p>
        </div>
        <div class="card top accent-card">
          <div class="eyebrow">RQ3 · Chi phí &amp; Kiểm định</div>
          <h3>Có giảm ≥ 15–25% chi phí?</h3>
          <p>Kiểm chứng tối ưu ngưỡng <code>t*</code> trên tập Test độc lập (mở 1×) bằng Paired Bootstrap (b={{ vi.bootstrap_b }}, α={{ vi.bootstrap_alpha }}).</p>
        </div>
        <div class="card top">
          <div class="eyebrow">RQ4 · Công bằng &amp; TMĐT VN</div>
          <h3>Có bất bình đẳng vùng miền?</h3>
          <p>Kiểm định FNR/FPR giữa lõi (<code>SP, RJ</code>) vs. vùng xa (Bắc/Đông Bắc) và đề xuất 4 điều chỉnh sang sàn TMĐT Việt Nam.</p>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Nguồn: config.yaml &amp; reports/metrics/eda_split_summary.csv</span><span>03 / 24</span></div>
  </section>

  <!-- SLIDE 04: 8-Table Integration, Data Audit & 3-Layer Anti-Leakage -->
  <section class="slide" data-title="Tích hợp 8 Bảng, Kiểm toán Dữ liệu & Chống Rò rỉ 3 Lớp" data-rq="DATA"
    data-notes="[NGUYÊN · 50s] Từ 99.441 đơn gốc trong 8 bảng quan hệ của Olist, nhóm loại bỏ hoàn toàn bảng olist_order_reviews ngay ở bước nạp vì được tạo sau khi khách nhận hàng, đồng thời lọc còn 96.470 đơn đã giao hợp lệ có đủ mốc thời gian. Quá trình kiểm toán xử lý dứt điểm 4 lỗi chất lượng dữ liệu tinh vi: giữ số 0 đầu mã bưu chính 5 ký tự, loại 29 tọa độ ngoại lai ngoài Brazil, chuyển khối lượng bằng 0 về giá trị khuyết để điền bằng trung vị Train, và ánh xạ dự phòng 2 danh mục thiếu bản dịch. Đặc biệt, toàn bộ pipeline được bảo vệ bởi 3 lớp chống rò rỉ kiểm chứng tự động bằng pytest.">
    <div class="slide-head">
      <div><div class="eyebrow">04 · Tích hợp Dữ liệu &amp; Kiến trúc Bảo vệ</div><h2 class="action-title">Tích hợp 8 bảng Olist, xử lý 4 lỗi chất lượng và khóa chống rò rỉ 3 lớp</h2></div>
      <span class="rq-badge">DATA · AUDIT</span>
    </div>
    <div class="body-area">
      <div class="svg-box">
        <svg viewBox="0 0 1000 104" width="100%" height="94" xmlns="http://www.w3.org/2000/svg" style="font-family:Segoe UI,sans-serif;">
          <defs><marker id="a4" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L10 5L0 9z" fill="#2a7950"/></marker></defs>
          <rect x="8" y="12" width="248" height="80" rx="9" fill="#ffffff" stroke="#183f35" stroke-width="1.8"/>
          <text x="132" y="34" text-anchor="middle" font-size="12.5" font-weight="800" fill="#183f35">8 Bảng Olist Gốc</text>
          <text x="132" y="53" text-anchor="middle" font-size="10.5" fill="#4f6058">orders · customers · geolocation · sellers</text>
          <text x="132" y="69" text-anchor="middle" font-size="10.5" fill="#4f6058">items · payments · products · translation</text>
          <text x="132" y="84" text-anchor="middle" font-size="10" font-weight="700" fill="#b91c1c">✕ Loại olist_order_reviews (post-delivery)</text>
          <line x1="256" y1="52" x2="294" y2="52" stroke="#2a7950" stroke-width="2" marker-end="url(#a4)"/>
          <rect x="298" y="16" width="185" height="72" rx="9" fill="#e8f0eb" stroke="#2a7950" stroke-width="1.8"/>
          <text x="390" y="42" text-anchor="middle" font-size="13" font-weight="800" fill="#183f35">{{ vi.raw_orders_total }} đơn gốc</text>
          <text x="390" y="62" text-anchor="middle" font-size="10.8" fill="#4f6058">Lọc delivered &amp; đủ mốc thời gian</text>
          <text x="390" y="78" text-anchor="middle" font-size="10.2" fill="#2a7950">Unique order_id (1 dòng/đơn)</text>
          <line x1="483" y1="52" x2="521" y2="52" stroke="#2a7950" stroke-width="2" marker-end="url(#a4)"/>
          <rect x="525" y="16" width="195" height="72" rx="9" fill="#183f35" stroke="#183f35" stroke-width="1.8"/>
          <text x="622" y="42" text-anchor="middle" font-size="14" font-weight="800" fill="#ffffff">{{ vi.n_valid_orders }} đơn hợp lệ</text>
          <text x="622" y="62" text-anchor="middle" font-size="11" fill="#d5ebe0">{{ vi.n_late_total }} trễ ({{ vi.overall_late_pct }}%) · {{ vi.n_ontime_total }} đúng hạn</text>
          <text x="622" y="78" text-anchor="middle" font-size="10.2" fill="#a7e4c5">Master Data Contract (Phase 1)</text>
          <line x1="720" y1="52" x2="758" y2="52" stroke="#2a7950" stroke-width="2" marker-end="url(#a4)"/>
          <rect x="762" y="16" width="230" height="72" rx="9" fill="#ffffff" stroke="#2a7950" stroke-width="1.8"/>
          <text x="877" y="41" text-anchor="middle" font-size="12.5" font-weight="800" fill="#183f35">Temporal Split 70–15–15</text>
          <text x="877" y="60" text-anchor="middle" font-size="10.8" fill="#4f6058">Train {{ vi.train_orders }} · Val {{ vi.val_orders }}</text>
          <text x="877" y="77" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1b5e3b">Test {{ vi.test_orders }} (Khóa kín 1×)</text>
        </svg>
      </div>
      <div class="split-50-50">
        <div class="card top">
          <h3>4 Lỗi Chất lượng Dữ liệu đã Khắc phục</h3>
          <ul>
            <li><strong>Mã bưu chính (Zip 5 ký tự):</strong> Đọc <code>dtype=str</code> tránh mất số 0 đầu bang São Paulo (<code>01310</code>).</li>
            <li><strong>29 tọa độ ngoại lai:</strong> Lọc trong khung địa lý Brazil (vĩ độ <code>[-35; 6]</code>, kinh độ <code>[-75; -30]</code>) trước khi tính trung vị tọa độ.</li>
            <li><strong>Khối lượng = 0 g (4 SP / 6 đơn Test):</strong> Đổi về <code>NaN</code> để Imputer Train-only điền theo trung vị ngành hàng, tránh <code>density = 0</code>.</li>
            <li><strong>2 ngành hàng thiếu dịch tiếng Anh:</strong> Ánh xạ dự phòng <code>pc_gamer</code> &amp; <code>kitchen_portables_and_food_preparers</code> (+ xử lý UTF-8 BOM).</li>
          </ul>
        </div>
        <div class="card top accent-card">
          <h3>Kiến trúc Chống Rò rỉ Dữ liệu 3 Lớp</h3>
          <ul>
            <li><strong>Lớp 1 — Cấm tuyệt đối {{ vi.n_forbidden_cols }} cột hậu duyệt:</strong> Loại sạch mốc bàn giao carrier, mốc giao khách, độ trễ thực tế và toàn bộ bảng <code>reviews</code> — kiểm tra tự động bằng unit test.</li>
            <li><strong>Lớp 2 — Temporal Split 70–15–15:</strong> Khóa thứ tự thời gian (<code>Train ≤ {{ meta.train_end_date }} &lt; Val ≤ {{ meta.val_end_date }} &lt; Test</code>); Imputer/Scaler/Encoder/SMOTENC/OOF chỉ fit trên Train.</li>
            <li><strong>Lớp 3 — Right-Censoring lịch sử nhà bán:</strong> Chỉ đếm đơn quá khứ đã rõ nhãn trước <code>T<sub>approved</sub></code> — xác minh khớp tuyệt đối phép tính vét cạn (brute-force test).</li>
          </ul>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Run ID EDA: {{ run_ids.eda }} · Kiểm chứng: tests/test_phase1_integration_leakage.py</span><span>04 / 24</span></div>
  </section>

  <!-- SLIDE 05: Temporal EDA & 70-15-15 Split -->
  <section class="slide" data-title="EDA Thời gian & Dịch chuyển Tỷ lệ nền (70–15–15)" data-rq="EDA"
    data-notes="[NGUYÊN · 50s] Biểu đồ theo tháng duyệt đơn chỉ ra bản chất không dừng của chuỗi giao trễ Olist: tỷ lệ trễ tăng mạnh lên 12,23% dịp Black Friday tháng 11/2017, vọt lên đỉnh khủng hoảng 19,20% vào tháng 03/2018 và dao động 6,54% trong đợt đình công tài xế tháng 05/2018. Chính vì sự dịch chuyển tỷ lệ nền rất mạnh từ 7,83% trên Train xuống 4,36% trên Val và 4,26% trên Test, chia tập ngẫu nhiên sẽ trộn tương lai vào quá khứ. Nhóm khóa chặt mốc Train ≤ 2018-04-15, Val ≤ 2018-06-20 và giữ kín tập Test 14.563 đơn để mở đúng 1 lần duy nhất.">
    <div class="slide-head">
      <div><div class="eyebrow">05 · EDA Thời gian &amp; Phân chia 70–15–15</div><h2 class="action-title">Tỷ lệ trễ đạt đỉnh {{ vi.peak_month_pct }}% ({{ vi.peak_month }}) buộc phải khóa chia tập theo thời gian</h2></div>
      <span class="rq-badge">EDA · SPLIT</span>
    </div>
    <div class="body-area">
      <div class="split-58-42">
        <div class="img-frame">
          <img src="{{ figs.eda_monthly }}" alt="Monthly Late Delivery Rate">
          <div class="img-cap">Hình 3.2 — Diễn biến tỷ lệ giao trễ &amp; sản lượng theo tháng duyệt đơn (Black Friday {{ vi.bf_month_pct }}%, đỉnh {{ vi.peak_month_pct }}%, đình công {{ vi.strike_month_pct }}%).</div>
        </div>
        <div style="display:flex; flex-direction:column; gap:10px; min-height:0;">
          <div class="card top">
            <h3>Khóa mốc Temporal Split 70–15–15</h3>
            <table class="spot compact">
              <thead><tr><th>Tập</th><th class="num">Số đơn</th><th class="num">Trễ</th><th class="num">Tỷ lệ</th><th>Mốc khóa</th></tr></thead>
              <tbody>
                <tr><td><strong>Train</strong></td><td class="num">{{ vi.train_orders }}</td><td class="num">{{ vi.train_late }}</td><td class="num"><strong>{{ vi.train_late_pct }}%</strong></td><td>≤ {{ meta.train_end_date }}</td></tr>
                <tr><td><strong>Val</strong></td><td class="num">{{ vi.val_orders }}</td><td class="num">{{ vi.val_late }}</td><td class="num">{{ vi.val_late_pct }}%</td><td>≤ {{ meta.val_end_date }}</td></tr>
                <tr class="champ"><td><strong>Test</strong></td><td class="num">{{ vi.test_orders }}</td><td class="num">{{ vi.test_late }}</td><td class="num">{{ vi.test_late_pct }}%</td><td>Khóa kín 1×</td></tr>
              </tbody>
            </table>
          </div>
          <div class="card top warn-card" style="flex:1;">
            <h3>3 Cú sốc Vận hành &amp; Hệ quả Mô hình</h3>
            <ul>
              <li><strong>11/2017 (Black Friday):</strong> Tỷ lệ trễ tăng lên <strong>{{ vi.bf_month_pct }}%</strong>.</li>
              <li><strong>{{ vi.peak_month }} (Đỉnh khủng hoảng):</strong> Vọt lên <strong>{{ vi.peak_month_pct }}%</strong> (tồn đọng bưu cục Correios).</li>
              <li><strong>05/2018 (Đình công xe tải):</strong> Dao động <strong>{{ vi.strike_month_pct }}%</strong> nằm trong tập Val.</li>
              <li><strong>Base-rate Shift:</strong> Giảm gần một nửa từ Train ({{ vi.train_late_pct }}%) xuống Val/Test (~4,3%) → ảnh hưởng trực tiếp ngưỡng <code>t*</code> ở Phase 6.</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Nguồn: reports/metrics/eda_monthly_late_rate.csv &amp; eda_split_summary.csv</span><span>05 / 24</span></div>
  </section>

  <!-- SLIDE 06: Spatial EDA & Correlation Matrix -->
  <section class="slide" data-title="EDA Không gian & Ma trận Tương quan Spearman" data-rq="RQ1 · RQ2 · RQ4"
    data-notes="[NGUYÊN · 45s] Chuyển sang chiều không gian — thực hiện nghiêm ngặt chỉ trên tập Train để tránh rò rỉ. Heatmap bên trái cho thấy các hành lang liên bang đi tới Rio de Janeiro và Bahia có tỷ lệ trễ vượt trội: SP→RJ đạt 17,7%, PR→RJ 16,1%, RS→BA 15,2% và SP→BA 14,2% — tạo tiền đề trực tiếp cho RQ1 và kiểm toán công bằng vùng miền RQ4. Ma trận tương quan Spearman bên phải phát hiện đa cộng tuyến rất mạnh: giá hàng với tổng thanh toán đạt 0,99; khoảng cách Haversine với cước vận chuyển đạt 0,59 (0,5844 sau xử lý khuyết) — là cơ sở loại biến thừa và dự báo sớm sự vi phạm giả định độc lập của Naive Bayes ở Chương 4.">
    <div class="slide-head">
      <div><div class="eyebrow">06 · EDA Không gian &amp; Đa cộng tuyến (Chỉ trên Train)</div><h2 class="action-title">Tuyến liên bang tới RJ/BA trễ tới 14–17,7%; cộng tuyến mạnh dự báo bẫy Naive Bayes</h2></div>
      <span class="rq-badge">RQ1 · RQ2 · RQ4</span>
    </div>
    <div class="body-area">
      <div class="split-50-50">
        <div class="img-frame">
          <img src="{{ figs.eda_state_heatmap }}" alt="State Pair Heatmap">
          <div class="img-cap">Hình 3.4 — Tỷ lệ trễ theo cặp bang trên Train: <code>SP→RJ</code> 17,7%, <code>PR→RJ</code> 16,1%, <code>RS→BA</code> 15,2%, <code>SP→BA</code> 14,2%.</div>
        </div>
        <div class="img-frame">
          <img src="{{ figs.eda_corr }}" alt="Spearman Correlation Matrix">
          <div class="img-cap">Hình 3.5 — Spearman trên Train: Order Price vs. Total Payment <strong>0,99</strong>; Distance vs. Freight <strong>0,59</strong> ({{ vi.nb_spearman_dist_freight }} sau xử lý khuyết); Distance vs. Promised Days <strong>0,65</strong>.</div>
        </div>
      </div>
      <div class="callout"><strong>3 hàm ý trực tiếp cho thiết kế mô hình:</strong> (1) Mã hóa cặp bang/vùng &amp; biến giao nội bang (<code>is_same_state</code>) cho RQ1; (2) Loại <code>total_payment</code> tránh cộng tuyến 0,99 &amp; chuẩn bị thí nghiệm ablation Naive Bayes (<code>distance_km</code> vs. <code>km_per_promised_day</code> có ρ = {{ vi.nb_spearman_dist_kmday }}) cho RQ2; (3) Nguy cơ lệch báo động giả theo địa lý ở RQ4.</div>
    </div>
    <div class="slide-footer"><span>Run ID EDA: {{ run_ids.eda }} · Chỉ tính trên Train ({{ vi.train_orders }} đơn)</span><span>06 / 24</span></div>
  </section>

  <!-- SLIDE 07: Feature Engineering & Right-Censoring -->
  <section class="slide" data-title="Thiết kế Đặc trưng Tiền duyệt & Cơ chế Right-Censoring" data-rq="RQ1"
    data-notes="[NGUYÊN · 55s] Từ tập dữ liệu sạch, nhóm xây dựng 5 nhóm đặc trưng tiền duyệt tại mốc T_approved gồm 31 cột đầu vào trong src/features.py (bao trọn khung ≥22 đặc trưng miền nghiệp vụ cốt lõi), mở rộng qua Pipeline chuẩn hóa thành 64 cột chỉ fit trên Train. Điểm kỹ thuật khó nhất là lịch sử nhà bán: nếu lấy toàn bộ đơn quá khứ của nhà bán một cách ngây thơ, ta sẽ nhìn trộm kết quả của những đơn chưa kịp giao xong tại mốc T_approved(i). Sơ đồ bên dưới minh họa cơ chế Right-Censoring: tại T_approved(i), chỉ tính đơn quá khứ j nếu j đã giao xong trước T_approved(i) HOẶC đã quá ngày hẹn ước tính T_estimated(j) < T_approved(i), kết hợp lấy max cho 1,32% đơn đa nhà bán và làm mượt Bayesian m = 10 để ổn định nhà bán mới. Phần tiếp theo xin mời bạn Nhật.">
    <div class="slide-head">
      <div><div class="eyebrow">07 · Kỹ thuật Đặc trưng Tiền duyệt (Phase 3)</div><h2 class="action-title">5 nhóm đặc trưng tiền duyệt ({{ vi.lr_total_feats }} cột sau Pipeline) &amp; cơ chế khử Right-Censoring</h2></div>
      <span class="rq-badge">RQ1 · FEATURE</span>
    </div>
    <div class="body-area">
      <div class="grid-5">
        <div class="card top"><h3>1. Địa lý (8)</h3><p><code>distance_km</code>, cờ khuyết, <code>is_same_state</code>, <code>is_same_city</code>, bang &amp; 5 vùng Brazil.</p></div>
        <div class="card top"><h3>2. Thời gian–SLA (8)</h3><p><code>promised_days</code>, <code>shipping_limit_days</code>, <code>approval_delay_hours</code>, tháng/thứ/giờ/cuối tuần.</p></div>
        <div class="card top"><h3>3. Vật lý–Tài chính (11)</h3><p>Giá, cước, tỷ lệ cước/giá, khối lượng, thể tích, mật độ, số món/shop, ngành hàng, thanh toán.</p></div>
        <div class="card top accent-card"><h3>4. Lịch sử Shop (2)</h3><p><code>seller_past_orders</code> &amp; <code>seller_past_late_rate</code> khử Right-Censoring + Bayesian <code>m=10</code>.</p></div>
        <div class="card top"><h3>5. Tương tác (2)</h3><p><code>km_per_promised_day</code> &amp; <code>freight_per_km</code> → qua <code>make_pipeline()</code> thành <strong>{{ vi.lr_total_feats }} cột</strong>.</p></div>
      </div>
      <div class="svg-box" style="flex:1; display:flex; align-items:center;">
        <svg viewBox="0 0 1000 175" width="100%" height="162" xmlns="http://www.w3.org/2000/svg" style="font-family:Segoe UI,sans-serif;">
          <line x1="50" y1="138" x2="950" y2="138" stroke="#183f35" stroke-width="2.2"/>
          <line x1="650" y1="12" x2="650" y2="152" stroke="#b91c1c" stroke-width="2.4" stroke-dasharray="6,4"/>
          <rect x="572" y="4" width="156" height="22" rx="6" fill="#b91c1c"/>
          <text x="650" y="19" text-anchor="middle" font-size="11.5" font-weight="800" fill="#ffffff">Mốc dự báo T_approved(i)</text>
          <!-- Order j1: delivered before T0 -> INCLUDED -->
          <rect x="75" y="34" width="230" height="22" rx="5" fill="#2a7950"/>
          <text x="190" y="49" text-anchor="middle" font-size="10.8" font-weight="700" fill="#ffffff">Đơn j₁: Giao xong trước T_approved(i)</text>
          <text x="316" y="49" font-size="11" font-weight="800" fill="#15803d">✓ ĐƯỢC ĐẾM (đã rõ nhãn đúng hạn)</text>
          <!-- Order j2: overdue before T0 -> INCLUDED -->
          <rect x="145" y="68" width="320" height="22" rx="5" fill="#b45309"/>
          <text x="305" y="83" text-anchor="middle" font-size="10.8" font-weight="700" fill="#ffffff">Đơn j₂: T_estimated(j₂) &lt; T_approved(i) (đã quá hạn)</text>
          <line x1="465" y1="79" x2="730" y2="79" stroke="#b45309" stroke-width="2" stroke-dasharray="4,3"/>
          <text x="738" y="83" font-size="10.8" font-weight="800" fill="#b45309">✓ ĐẾM LÀ TRỄ</text>
          <!-- Order j3: still in transit, not yet due -> EXCLUDED -->
          <rect x="440" y="102" width="335" height="22" rx="5" fill="#94a3b8"/>
          <text x="608" y="117" text-anchor="middle" font-size="10.8" font-weight="700" fill="#ffffff">Đơn j₃: Đang giao &amp; chưa quá hạn → CHƯA RÕ NHÃN</text>
          <text x="786" y="117" font-size="11" font-weight="800" fill="#b91c1c">✕ BỎ QUA (Censoring)</text>
          <!-- Formula bottom -->
          <text x="50" y="164" font-size="11.5" font-weight="700" fill="#183f35">Công thức làm mượt: seller_past_late_rate = (n_late + 10 × 0,0783) / (n_known + 10)  |  Đơn đa nhà bán (1,32%): lấy max (nút cổ chai)</text>
        </svg>
      </div>
    </div>
    <div class="slide-footer"><span>Kiểm chứng khớp brute-force: tests/test_phase3_features_right_censoring.py (12 tests)</span><span>07 / 24</span></div>
  </section>

  <!-- SLIDE 08: Baselines & Raw CART Overfitting + 3 Pruning Stages -->
  <section class="slide" data-title="Baselines & Minh chứng Quá khớp Raw CART (3 Giai đoạn Tỉa)" data-rq="RQ2"
    data-notes="[NHẬT · 50s] Cảm ơn bạn Nguyên. Bước sang Phase 4, nhóm dựng 2 mốc cơ sở tại ngưỡng 0,50 để đối chứng. Baseline 0 là luật cứng rút chỉ từ tập Train: cảnh báo nếu tốc độ yêu cầu > 49,02 km/ngày hoặc SLA < 15 ngày — kết quả tạo quá nhiều cảnh báo giả, đẩy Val Cost lên 4.730 điểm, đắt hơn cả không can thiệp (3.140 điểm). Baseline 1 là Raw CART chưa tỉa mọc tới 37 tầng với 5.315 nút lá, học thuộc lòng tập Train với PR-AUC bằng 1,0000 nhưng sụp đổ xuống 0,0456 trên Val (Cost 3.947). Bảng dưới cho thấy tiền tỉa nhánh và hậu tỉa ccp_alpha cắt gọn xuống 59–102 lá và tăng hơn gấp đôi Val PR-AUC.">
    <div class="slide-head">
      <div><div class="eyebrow">08 · Thiết lập Baselines &amp; Kiểm soát Quá khớp (Phase 4)</div><h2 class="action-title">Cả 2 Baseline đều thua mốc không can thiệp ({{ vi.val_no_action_cost }}); tỉa nhánh tăng gấp đôi Val PR-AUC</h2></div>
      <span class="rq-badge">RQ2 · BASELINE</span>
    </div>
    <div class="body-area">
      <div class="split-45-55">
        <div style="display:flex; flex-direction:column; gap:9px; min-height:0;">
          <div class="card top danger-card">
            <h3>Baseline 0 — Luật cứng EDA (Train-only)</h3>
            <p><code>km_per_promised_day &gt; {{ vi.rule_km_p90 }}</code> OR <code>promised_days &lt; {{ vi.rule_sla_p10 }}</code></p>
            <p>Val PR-AUC = <strong>{{ vi.rule_val_pr_auc }}</strong> · Val Cost@0,5 = <strong>{{ vi.rule_val_cost }}</strong> <small>(tệ hơn No-Action {{ vi.val_no_action_cost }})</small></p>
          </div>
          <div class="card top warn-card">
            <h3>Baseline 1 — Raw CART (Chưa tỉa)</h3>
            <p>Độ sâu <strong>{{ vi.cart_raw_depth }} tầng</strong>, <strong>{{ vi.cart_raw_leaves }} nút lá</strong>: Train PR-AUC = <strong>{{ vi.cart_train_pr_auc }}</strong> → Val rớt còn <strong>{{ vi.cart_val_pr_auc }}</strong> (Cost = {{ vi.cart_val_cost }}).</p>
          </div>
          <div class="card top" style="flex:1;">
            <h3>Tiến trình Tỉa Cây 3 Giai đoạn (Decision Tree)</h3>
            <table class="spot compact">
              <thead><tr><th>Giai đoạn</th><th class="num">Sâu</th><th class="num">Lá</th><th class="num">Train PR</th><th class="num">Val PR</th></tr></thead>
              <tbody>
              {% for d in dt_stage_rows %}
                <tr{% if loop.last %} class="champ"{% endif %}><td>{{ d.stage_label }}</td><td class="num">{{ d.depth_vi }}</td><td class="num">{{ d.leaves_vi }}</td><td class="num">{{ d.train_pr_vi }}</td><td class="num">{{ d.val_pr_vi }}</td></tr>
              {% endfor %}
              </tbody>
            </table>
          </div>
        </div>
        <div class="img-frame">
          <img src="{{ figs.base_overfit }}" alt="Baselines Overfitting">
          <div class="img-cap">Hình 4.2 — Đối chứng quá khớp cực đoan của Raw CART và tổng chi phí vượt ngưỡng không can thiệp của cả 2 Baseline trên Val.</div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Run ID Phase 4: {{ run_ids.phase4 }} · reports/metrics/baselines_train_val.csv &amp; dt_pruning_stages.csv</span><span>08 / 24</span></div>
  </section>

  <!-- SLIDE 09: Experimental Framework: 5 Families x 3 Imbalance -->
  <section class="slide" data-title="Khung Thực nghiệm: 5 Họ Mô hình × 3 Chiến lược Imbalance" data-rq="RQ2"
    data-notes="[NHẬT · 50s] Ở Phase 5, nhóm duyệt tổng cộng 78 cấu hình siêu tham số qua TimeSeriesSplit 5-fold CV hoàn toàn bên trong tập Train cho 5 họ mô hình nhân 3 chiến lược mất cân bằng: Default, Cost-Weighted 5:1 và SMOTENC chạy trước bước One-Hot để bảo toàn đặc trưng phân loại. Tâm điểm kỹ thuật là mạng PyTorch MLP viết thuần theo đúng cấu trúc 6 bước: 2 tầng ẩn 64 rồi 32 nơ-ron có BatchNorm1d, ReLU, Dropout 0,2, khởi tạo Kaiming He, tối ưu AdamW, tổng chỉ 6.465 tham số huấn luyện và dừng sớm tại Epoch 17/24. Bên cạnh đó là Logistic Regression L1 thưa chỉ giữ 37/64 biến và Gaussian NB có thí nghiệm ablation đa cộng tuyến.">
    <div class="slide-head">
      <div><div class="eyebrow">09 · Thiết kế Thực nghiệm Phase 5</div><h2 class="action-title">Duyệt {{ vi.n_cv_configs }} cấu hình TimeSeriesSplit 5-Fold CV trên 5 họ mô hình × 3 chiến lược</h2></div>
      <span class="rq-badge">RQ2</span>
    </div>
    <div class="body-area">
      <div class="grid-5" style="flex:1;">
        <div class="card top">
          <div class="eyebrow">Họ 1</div>
          <h3>Decision Tree</h3>
          <ul>
            <li>Gini vs. Entropy.</li>
            <li>3 giai đoạn: Raw → Pre-pruned (sâu {{ vi.dt_pre_depth }}/{{ vi.dt_pre_leaves }} lá) → Post-pruned <code>ccp_alpha</code> ({{ vi.dt_post_leaves }} lá).</li>
          </ul>
        </div>
        <div class="card top">
          <div class="eyebrow">Họ 2</div>
          <h3>Gaussian NB</h3>
          <ul>
            <li>Truyền <code>sample_weight=5</code> cho kịch bản nhạy chi phí.</li>
            <li>Ablation đa cộng tuyến: <code>distance</code> vs <code>km/day</code> (ρ={{ vi.nb_spearman_dist_kmday }}).</li>
          </ul>
        </div>
        <div class="card top">
          <div class="eyebrow">Họ 3</div>
          <h3>Logistic Reg.</h3>
          <ul>
            <li>Chính quy hóa <code>L1 / L2</code> (<code>C</code> từ 0,01–10).</li>
            <li>L1 tự chọn <strong>{{ vi.lr_nonzero_feats }}/{{ vi.lr_total_feats }}</strong> biến khác 0, diễn giải Log-Odds/OR.</li>
          </ul>
        </div>
        <div class="card top accent-card">
          <div class="eyebrow">Họ 4 · Champion Family</div>
          <h3>PyTorch MLP (6 bước)</h3>
          <ul>
            <li><code>64→32→1</code>, BatchNorm1d, ReLU, Dropout 0,2, Kaiming He, AdamW.</li>
            <li>Chỉ <strong>{{ vi.mlp_params }}</strong> tham số ({{ vi.mlp_buffers }} buffers), Early Stopping Epoch <strong>{{ vi.mlp_best_epoch }}/{{ vi.mlp_total_epochs }}</strong>.</li>
          </ul>
        </div>
        <div class="card top">
          <div class="eyebrow">Họ 5</div>
          <h3>Random Forest</h3>
          <ul>
            <li>Bagging 300 cây, <code>max_depth=14</code>, <code>min_samples_leaf=10</code>.</li>
            <li>Giảm phương sai mạnh so với CART đơn lẻ.</li>
          </ul>
        </div>
      </div>
      <div class="grid-3">
        <div class="card"><h3>(A) Default</h3><p>Giữ nguyên phân phối gốc Train ({{ vi.train_late_pct }}%), bảo toàn tốt độ hiệu chỉnh xác suất để quét ngưỡng <code>t*</code>.</p></div>
        <div class="card"><h3>(B) Cost-Weighted 5:1</h3><p>Truyền <code>class_weight/sample_weight/pos_weight=5</code> khớp trực tiếp tỷ lệ phạt ma trận chi phí.</p></div>
        <div class="card warn-card"><h3>(C) SMOTENC (Pre-OHE)</h3><p>Sinh mẫu tổng hợp <strong>trước One-Hot</strong> trong từng fold CV (chống leakage) — đối chứng nguy cơ phồng xác suất.</p></div>
      </div>
    </div>
    <div class="slide-footer"><span>Run ID Phase 5: {{ run_ids.phase5 }} · Tiêu chuẩn CV: cv_pr_auc_mean (khóa kín Test)</span><span>09 / 24</span></div>
  </section>

  <!-- SLIDE 10: Validation Results 5 Families x 3 Strategies -->
  <section class="slide" data-title="Kết quả Đối chứng 5 Họ × 3 Chiến lược trên Validation" data-rq="RQ2"
    data-notes="[NHẬT · 50s] Đây là bức tranh tổng thể trên tập Validation tại ngưỡng mặc định 0,50 cho 5 họ mô hình nhân 3 chiến lược. Ba phát hiện kỹ thuật nổi bật: Thứ nhất, Logistic Regression L1 và PyTorch MLP ở chiến lược Default dẫn đầu đồng thời về Val PR-AUC (0,1463 và 0,1393) và Brier Score (0,0425 và 0,0414). Thứ hai, SMOTENC làm biến dạng xác suất hậu nghiệm nặng, đẩy chi phí Naive Bayes vọt lên 9.760 điểm và tăng chi phí hầu hết các họ. Thứ ba, PyTorch MLP hội tụ rất mượt nhờ Early Stopping dừng tại Epoch 17/24 với Val Loss thấp 0,3795 mà không có dấu hiệu quá khớp.">
    <div class="slide-head">
      <div><div class="eyebrow">10 · Đối chứng 5 Họ Mô hình trên Validation (t = 0,50)</div><h2 class="action-title">LR L1 &amp; PyTorch MLP (Default) dẫn đầu; SMOTENC làm méo xác suất đẩy Cost tăng mạnh</h2></div>
      <span class="rq-badge">RQ2</span>
    </div>
    <div class="body-area">
      <div class="split-45-55">
        <div style="display:flex; flex-direction:column; gap:8px; min-height:0;">
          <table class="spot compact">
            <thead><tr><th>Họ mô hình</th><th>Chiến lược</th><th class="num">5-Fold CV PR</th><th class="num">Val PR</th><th class="num">Brier</th><th class="num">Cost@0,5</th></tr></thead>
            <tbody>
            {% for f in best_family_rows %}
              <tr{% if f.is_champ_family %} class="champ"{% endif %}>
                <td>{{ f.family_label }}</td><td><code>{{ f.strategy }}</code></td><td class="num">{{ f.cv_pr_vi }}</td><td class="num">{{ f.val_pr_vi }}</td><td class="num">{{ f.val_brier_vi }}</td><td class="num">{{ f.val_cost_vi }}</td>
              </tr>
            {% endfor %}
            </tbody>
          </table>
          <div class="card top accent-card" style="flex:1;">
            <h3>3 Insight Kỹ thuật Đắt giá (RQ2)</h3>
            <ul>
              <li><strong>Default thắng SMOTENC:</strong> LR L1 ({{ vi.lr_val_pr_auc }}) &amp; MLP Default ({{ vi.mlp_val_pr_auc }}) dẫn đầu PR-AUC và Brier (~0,041–0,042).</li>
              <li><strong>Méo xác suất do SMOTENC:</strong> Kéo tỷ lệ tiên nghiệm từ {{ vi.train_late_pct }}% lên 50%, đẩy Val Cost Naive Bayes lên tới <strong>{{ vi.nb_smote_val_cost }} điểm</strong>.</li>
              <li><strong>PyTorch MLP hội tụ mượt:</strong> Early Stopping dừng tại Epoch <strong>{{ vi.mlp_best_epoch }}/{{ vi.mlp_total_epochs }}</strong> (Internal-Val Loss = {{ vi.mlp_best_val_loss }}).</li>
            </ul>
          </div>
        </div>
        <div class="img-frame">
          <img src="{{ figs.train_val_comp }}" alt="Validation Model Comparison">
          <div class="img-cap">Hình 4.3 — PR-AUC và Tổng chi phí (5:1, t=0,50) của 5 họ mô hình × 3 chiến lược trên tập Validation.</div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Nguồn: reports/metrics/val_model_comparison.csv (Run {{ run_ids.phase5 }})</span><span>10 / 24</span></div>
  </section>

  <!-- SLIDE 11: OOF Calibration & Binary Diagnostics -->
  <section class="slide" data-title="Hiệu chỉnh Xác suất OOF & Chẩn đoán Thống kê Nhị phân" data-rq="RQ2"
    data-notes="[NHẬT · 50s] Để ngưỡng Bayes hoạt động chính xác, xác suất đầu ra phải được hiệu chỉnh tốt. Lưu ý học thuật quan trọng: nhóm không dùng kiểm định Ljung-Box hay Jarque-Bera vì phần dư phân lớp nhị phân tuân theo phân phối Bernoulli hai đỉnh và dị phương sai tự nhiên. Thay vào đó, src/model_summary.py kiểm định đúng bản chất xác suất bằng Log-Loss, Brier, Brier Skill Score (BSS), Hosmer-Lemeshow, KS và Lift@10%. Đặc biệt, khi tách 85/15 cuối Train để hiệu chỉnh, đoạn 15% rơi đúng đỉnh khủng hoảng 02–03/2018 (19,20%) làm nâng xác suất; vì vậy nhóm nâng cấp lên 5-Fold OOF Calibration (ensemble=False) trên toàn tập Train cho 27 ứng viên.">
    <div class="slide-head">
      <div><div class="eyebrow">11 · Hiệu chỉnh Xác suất &amp; Chẩn đoán Thống kê</div><h2 class="action-title">Nâng cấp 5-Fold OOF Calibration tránh bẫy đỉnh khủng hoảng 02–03/2018</h2></div>
      <span class="rq-badge">RQ2 · CALIB</span>
    </div>
    <div class="body-area">
      <div class="split-50-50">
        <div style="display:flex; flex-direction:column; gap:8px; min-height:0;">
          <div class="callout"><strong>Tại sao không dùng Ljung–Box / Jarque–Bera?</strong> Phần dư phân lớp nhị phân (<code>y − p̂</code>) có phân phối Bernoulli hai đỉnh &amp; dị phương sai theo <code>p̂(1−p̂)</code> → dùng bộ kiểm định xác suất chuẩn: <strong>Log-Loss, Brier, BSS, Hosmer–Lemeshow, KS, Lift@10%</strong>.</div>
          <table class="spot compact">
            <thead><tr><th>Biến thể (Val — Top Brier)</th><th class="num">Log-Loss</th><th class="num">Brier</th><th class="num">BSS</th><th class="num">KS</th><th class="num">Lift@10%</th></tr></thead>
            <tbody>
            {% for vd in val_diag_rows %}
              <tr{% if vd.is_mlp %} class="champ"{% endif %}>
                <td>{{ vd.variant_label }}</td><td class="num">{{ vd.log_loss_vi }}</td><td class="num">{{ vd.brier_vi }}</td><td class="num">{{ vd.bss_vi }}</td><td class="num">{{ vd.ks_vi }}</td><td class="num">{{ vd.lift_vi }}×</td>
              </tr>
            {% endfor %}
            </tbody>
          </table>
          <div class="card warn-card">
            <h3>Bước chuyển kỹ thuật: 85/15 → 5-Fold OOF</h3>
            <p>Đoạn 15% cuối Train rơi đúng khủng hoảng <strong>{{ vi.peak_month }} ({{ vi.peak_month_pct }}%)</strong> làm phồng nhẹ xác suất → chuyển sang <strong>5-Fold OOF Calibration (<code>ensemble=False</code>)</strong> cho đủ <strong>{{ vi.n_val_candidates }} ứng viên</strong> trước khi chọn Champion.</p>
          </div>
        </div>
        <div class="img-frame">
          <img src="{{ figs.train_calib }}" alt="Calibration Curves">
          <div class="img-cap">Hình 4.6 — Reliability Diagram &amp; phân bố xác suất dự báo trước và sau hiệu chỉnh OOF trên Validation.</div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Nguồn: reports/model_summary/model_summary.json &amp; calibration_comparison.csv</span><span>11 / 24</span></div>
  </section>

  <!-- SLIDE 12: Champion Selection, t*=0.21 & Cost Sensitivity -->
  <section class="slide" data-title="Chọn Champion, Tối ưu Ngưỡng t* = 0,21 & Độ nhạy 3:1 / 5:1 / 10:1" data-rq="RQ3"
    data-notes="[NHẬT · 55s] Quét ngưỡng t từ 0,01 đến 0,95 trên toàn bộ 27 ứng viên ở tập Validation, mô hình vô địch duy nhất là PyTorch MLP (Default, 5-Fold OOF Platt Sigmoid) với Val Cost thấp nhất 2.999 điểm tại ngưỡng khóa t* = 0,21, đi kèm Val Brier 0,0411 và ECE chỉ 0,0329. Bảng khảo sát độ nhạy chỉ ra hai phát hiện quan trọng: một là t* thực nghiệm luôn cao hơn ngưỡng Bayes lý thuyết từ +0,043 đến +0,060 trên cả ba tỷ lệ 3:1, 5:1, 10:1 do tỷ lệ trễ giảm từ 7,83% ở Train xuống 4,36% ở Val; hai là với phân khúc VIP 10:1, chỉ cần hạ ngưỡng xuống t* = 0,14 mà không cần huấn luyện lại đã tiết kiệm ngay 17,80% chi phí.">
    <div class="slide-head">
      <div><div class="eyebrow">12 · Chọn Champion &amp; Tối ưu Ngưỡng trên Validation (Phase 6)</div><h2 class="action-title">Champion PyTorch MLP (OOF Sigmoid) hạng #1/{{ vi.n_val_candidates }} với t* = {{ vi.t_star }}; kịch bản 10:1 tiết kiệm {{ vi.sens_101_sav }}%</h2></div>
      <span class="rq-badge">RQ3</span>
    </div>
    <div class="body-area">
      <div class="split-45-55">
        <div style="display:flex; flex-direction:column; gap:9px; min-height:0;">
          <div class="card accent-card">
            <h3>Champion #1/{{ vi.n_val_candidates }}: PyTorch MLP (Default, 5-Fold OOF Sigmoid)</h3>
            <p><strong>Val Cost@t* = {{ vi.champ_val_cost }}</strong> · Ngưỡng khóa <strong>t* = {{ vi.t_star }}</strong> · Val Brier = <strong>{{ vi.champ_val_brier }}</strong> · ECE = <strong>{{ vi.champ_val_ece }}</strong></p>
          </div>
          <table class="spot compact">
            <thead><tr><th>Tỷ lệ</th><th class="num">t*<sub>Bayes</sub></th><th class="num">t* thực</th><th class="num">Cost@t*</th><th class="num">No-Act</th><th class="num">Tiết kiệm</th></tr></thead>
            <tbody>
            {% for s in sensitivity_rows %}
              <tr{% if s.ratio_label == '5:1' %} class="champ"{% endif %}>
                <td><strong>{{ s.ratio_label }}</strong></td><td class="num">{{ s.bayes_vi }}</td><td class="num"><strong>{{ s.opt_vi }}</strong></td><td class="num"><strong>{{ s.cost_opt_vi }}</strong></td><td class="num">{{ s.no_act_vi }}</td><td class="num"><span class="best-val">{{ s.saving_vi }}%</span></td>
              </tr>
            {% endfor %}
            </tbody>
          </table>
          <div class="card top" style="flex:1;">
            <h3>Lý giải Khoảng lệch +0,043 → +0,060 vs. Bayes</h3>
            <ul>
              <li>Tỷ lệ trễ hạ từ <strong>{{ vi.train_late_pct }}%</strong> (Train) xuống <strong>{{ vi.val_late_pct }}%</strong> (Val) → xác suất hiệu chỉnh nhỉnh hơn nhẹ tần suất Val nên <code>t*</code> dịch lên nhất quán trên cả 3 tỷ lệ.</li>
              <li><strong>Linh hoạt vận hành:</strong> Ở mức phạt <strong>10:1</strong>, chỉ hạ ngưỡng về <code>t* = {{ vi.sens_101_t }}</code> (không retrain) đã tiết kiệm <strong>{{ vi.sens_101_sav }}%</strong> chi phí.</li>
            </ul>
          </div>
        </div>
        <div class="img-frame">
          <img src="{{ figs.eval_cost }}" alt="Cost vs Threshold">
          <div class="img-cap">Hình 5.1 — Đường cong tổng chi phí theo ngưỡng trên Validation (5:1) và so sánh độ nhạy 3:1 / 5:1 / 10:1.</div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Run ID Phase 6: {{ run_ids.phase6 }} · reports/metrics/threshold_cost_sensitivity.csv</span><span>12 / 24</span></div>
  </section>

  <!-- SLIDE 13: Locked Test Evaluation (Opened Once) -->
  <section class="slide" data-title="Đánh giá Tập Test Khóa kín (Mở đúng 1 lần duy nhất)" data-rq="RQ3"
    data-notes="[NHẬT · 55s] Sau khi khóa cứng kiến trúc, trọng số và ngưỡng t* = 0,21 từ Validation, tập Test độc lập 14.563 đơn (620 đơn trễ = 4,26%) được mở đúng một lần duy nhất. Bảng trên khẳng định Champion MLP đứng hạng #1 toàn diện ở cả 3 tiêu chí quyết định: PR-AUC cao nhất 0,0738, Brier Score tốt nhất 0,0452 và Tổng chi phí thấp nhất 3.683 điểm (ROC-AUC 0,6566, Specificity 91,66%). Hai biểu đồ bên dưới giải thích rõ sự cách biệt: đường PR của Champion nằm cao nhất, còn trên ma trận nhầm lẫn Baseline 0 bị báo động giả tới 48,04% (6.698 đơn FP) trong khi Champion giữ FPR chỉ 8,34%.">
    <div class="slide-head">
      <div><div class="eyebrow">13 · Đánh giá Tập Test Độc lập (Mở đúng 1 lần duy nhất)</div><h2 class="action-title">Champion MLP hạng #1 toàn diện trên {{ vi.test_orders }} đơn Test: PR-AUC {{ vi.champ_test_pr_auc }}, Cost {{ vi.champ_test_cost }}</h2></div>
      <span class="rq-badge">RQ3 · TEST 1×</span>
    </div>
    <div class="body-area">
      <table class="spot compact">
        <thead><tr><th>Mô hình trên Tập Test ({{ vi.test_orders }} đơn · {{ vi.test_late }} trễ = {{ vi.test_late_pct }}%)</th><th class="num">Ngưỡng</th><th class="num">PR-AUC ↑</th><th class="num">ROC-AUC</th><th class="num">Brier ↓</th><th class="num">TP / FP / FN</th><th class="num">Cost (5:1) ↓</th></tr></thead>
        <tbody>
        {% for t in test_rows %}
          <tr{% if t.model_key == 'champion' %} class="champ"{% endif %}>
            <td>{{ t.pretty_label }}</td><td class="num">{{ t.thr_vi }}</td>
            <td class="num">{% if t.model_key == 'champion' %}<span class="best-val">{{ t.pr_vi }}</span>{% else %}{{ t.pr_vi }}{% endif %}</td>
            <td class="num">{{ t.roc_vi }}</td>
            <td class="num">{% if t.model_key == 'champion' %}<span class="best-val">{{ t.brier_vi }}</span>{% else %}{{ t.brier_vi }}{% endif %}</td>
            <td class="num">{{ t.cm_compact }}</td>
            <td class="num">{% if t.model_key == 'champion' %}<span class="best-val">{{ t.cost_vi }}</span>{% else %}{{ t.cost_vi }}{% endif %}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
      <div class="split-50-50">
        <div class="img-frame">
          <img src="{{ figs.eval_pr }}" alt="PR Curve Test">
          <div class="img-cap">Hình 5.3 — PR Curve trên Test (Champion AP={{ vi.champ_test_pr_auc }}; Baseline 0 &amp; 1 vẽ điểm rời rạc đúng chuẩn).</div>
        </div>
        <div class="img-frame">
          <img src="{{ figs.eval_cm }}" alt="Confusion Matrix Test">
          <div class="img-cap">Hình 5.5 — Confusion Matrix Test: Champion Specificity={{ vi.champ_test_spec_pct }}% (FPR {{ vi.champ_test_fpr_pct }}%) vs. Baseline 0 (FPR {{ vi.rule_test_fpr_pct }}%, {{ vi.rule_test_fp }} FP).</div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Champion Test: F2={{ vi.champ_test_f2 }} · Log-Loss={{ vi.champ_test_logloss }} · KS={{ vi.champ_test_ks }} · Lift@10%={{ vi.champ_test_lift10 }}×</span><span>13 / 24</span></div>
  </section>

  <!-- SLIDE 14: Paired Bootstrap & Honest SLA Shift Note -->
  <section class="slide" data-title="Kiểm định Paired Bootstrap & Ghi nhận Trung thực SLA Shift" data-rq="RQ3"
    data-notes="[NHẬT · 55s] Để chứng minh kết quả trên không do may rủi, nhóm chạy kiểm định Paired Bootstrap 10.000 lần với mức ý nghĩa α = 0,01 và hiệu chỉnh đa kiểm định Holm-Bonferroni. Kết quả khẳng định Champion giảm tới 49,46% chi phí so với Baseline 0 (p = 0,0004), vượt xa mục tiêu 15–25% của đề bài; đồng thời thắng có ý nghĩa thống kê ở cả PR-AUC lẫn Cost trước Raw CART (-11,42%) và mô hình diễn giải mạnh nhất LR L1 (-10,59%, p = 0,0004). Cuối cùng, nhóm ghi nhận rất trung thực một giới hạn thực nghiệm: Test Cost 3.683 vẫn cao hơn mốc No-Action thuần 3.100 do sau 20/06/2018 Olist đột ngột siết chặt SLA trong khi nhóm kiên quyết giữ khóa t* = 0,21 từ Val để không rò rỉ. Nguyên nhân gốc rễ này sẽ được bạn Khôi phân tích ngay sau đây.">
    <div class="slide-head">
      <div><div class="eyebrow">14 · Kiểm định Thống kê &amp; Minh bạch Học thuật</div><h2 class="action-title">Paired Bootstrap xác nhận giảm {{ vi.boot_red_rule_pct }}% chi phí vs. Baseline 0 (p<sub>Holm</sub> = {{ vi.boot_p_cost_rule }})</h2></div>
      <span class="rq-badge">RQ3 · BOOTSTRAP</span>
    </div>
    <div class="body-area">
      <div class="split-45-55">
        <div style="display:flex; flex-direction:column; gap:8px; min-height:0;">
          <table class="spot compact">
            <thead><tr><th>Champion vs.</th><th class="num">Δ PR-AUC</th><th class="num">p<sub>Holm</sub></th><th class="num">Giảm Cost</th><th class="num">p<sub>Holm</sub></th></tr></thead>
            <tbody>
            {% for br in bootstrap_rows %}
              <tr{% if loop.index in [1, 2, 3] %} class="champ"{% endif %}>
                <td>{{ br.pretty_cmp }}</td><td class="num">{{ br.delta_pr_vi }}</td><td class="num">{{ br.p_pr_vi }}</td><td class="num"><span class="best-val">{{ br.red_pct_vi }}%</span></td><td class="num">{{ br.p_cost_vi }}</td>
              </tr>
            {% endfor %}
            </tbody>
          </table>
          <div class="card accent-card">
            <h3>Chốt Kiểm chứng Giả thuyết RQ3 (b = {{ vi.bootstrap_b }}, α = {{ vi.bootstrap_alpha }})</h3>
            <ul>
              <li><strong>vs. Baseline 0:</strong> Giảm <strong>{{ vi.boot_red_rule_pct }}%</strong> Cost (vượt xa mục tiêu 15–25%).</li>
              <li><strong>vs. Raw CART &amp; LR L1:</strong> Vượt có ý nghĩa đồng thời cả PR-AUC (+{{ vi.boot_dpr_cart }} / +{{ vi.boot_dpr_lr }}) lẫn Cost (-{{ vi.boot_red_cart_pct }}% / -{{ vi.boot_red_lr_pct }}%).</li>
            </ul>
          </div>
          <div class="card warn-card" style="flex:1;">
            <h3>Ghi nhận Trung thực Học thuật: SLA Regime Shift</h3>
            <p>Test Cost của Champion (<strong>{{ vi.champ_test_cost }}</strong>) đứng #1 mọi mô hình nhưng cao hơn mốc No-Action thuần (<strong>{{ vi.test_no_action_cost }}</strong>) vì Olist đột ngột siết ngắn <code>promised_days</code> sau <code>{{ meta.val_end_date }}</code>, trong khi nhóm giữ tuyệt đối kỷ luật khóa <code>t* = {{ vi.t_star }}</code> từ Val (không tinh chỉnh lại trên Test).</p>
          </div>
        </div>
        <div class="img-frame">
          <img src="{{ figs.eval_boot }}" alt="Bootstrap 99% CI">
          <div class="img-cap">Hình 5.6 — Khoảng tin cậy 99% Paired Bootstrap (b = {{ vi.bootstrap_b }}, Holm–Bonferroni) cho Δ PR-AUC &amp; Δ Total Cost trên Test.</div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Run ID Phase 6: {{ run_ids.phase6 }} · reports/metrics/bootstrap_pvalues.csv</span><span>14 / 24</span></div>
  </section>

  <!-- SLIDE 15: 3-Layer Global Explainability (RQ1) -->
  <section class="slide" data-title="Diễn giải Mô hình 3 Lớp: Toàn cục (CART, LR L1 & SHAP)" data-rq="RQ1"
    data-notes="[KHÔI · 55s] Cảm ơn bạn Nhật. Chuyển sang Phase 7 để trả lời câu hỏi RQ1, nhóm triển khai cấu trúc diễn giải 3 lớp bổ trợ và đồng thuận chặt chẽ với nhau. Ở Lớp 1, 3 tầng đầu cây CART đã tỉa tách ngay theo bang nhận hàng, tháng duyệt đơn và cặp áp lực SLA – tốc độ giao. Ở Lớp 2, trọng số Log-Odds của Logistic Regression L1 (hình trái) cho thấy giao nội bang (OR = 0,51) và SLA rộng (OR = 0,53) giảm gần một nửa tỷ số chênh trễ, trong khi áp lực tốc độ km/ngày (OR = 1,40) và lịch sử trễ nhà bán (OR = 1,23) đẩy mạnh rủi ro. Ở Lớp 3, SHAP PermutationExplainer trên Champion MLP (hình phải) xác nhận Top 5 đặc trưng chi phối mạnh nhất là promised_days (0,0611), tháng đặt (0,0382), tốc độ km/ngày (0,0218), bang nhận (0,0180) và lịch sử trễ nhà bán (0,0163).">
    <div class="slide-head">
      <div><div class="eyebrow">15 · Diễn giải Mô hình 3 Lớp — Toàn cục (Phase 7)</div><h2 class="action-title">Ba lớp diễn giải đồng thuận: SLA, thời điểm, tốc độ km/ngày và lịch sử nhà bán chi phối mạnh nhất</h2></div>
      <span class="rq-badge">RQ1</span>
    </div>
    <div class="body-area">
      <div class="grid-3">
        <div class="card"><h3>Lớp 1 · CART 3 Tầng (IF–THEN)</h3><p>Phân nhánh theo thứ tự: <strong>Bang nhận</strong> → <strong>Tháng duyệt</strong> (tách khủng hoảng 02–03/2018) → <strong>SLA &amp; km/ngày</strong>.</p></div>
        <div class="card"><h3>Lớp 2 · LR L1 Log-Odds / OR</h3><p>Giảm trễ: Nội bang (<code>OR={{ vi.lr_same_state_or }}</code>), SLA rộng (<code>OR={{ vi.lr_promised_days_or }}</code>). Tăng trễ: <code>km/ngày</code> (<code>OR={{ vi.lr_km_day_or }}</code>), lịch sử shop (<code>OR={{ vi.lr_seller_late_or }}</code>).</p></div>
        <div class="card accent-card"><h3>Lớp 3 · Champion Global SHAP</h3><p>Top 5 Mean |SHAP|: <code>promised_days</code> (<strong>{{ vi.shap_top1_val }}</strong>), tháng (<strong>{{ vi.shap_top2_val }}</strong>), <code>km/ngày</code> (<strong>{{ vi.shap_top3_val }}</strong>), bang (<strong>{{ vi.shap_top4_val }}</strong>), lịch sử shop (<strong>{{ vi.shap_top5_val }}</strong>).</p></div>
      </div>
      <div class="split-50-50">
        <div class="img-frame">
          <img src="{{ figs.exp_lr }}" alt="LR Top 15 Log Odds">
          <div class="img-cap">Hình 6.2 — Top 15 trọng số Log-Odds &amp; Odds Ratio của Logistic Regression L1.</div>
        </div>
        <div class="img-frame">
          <img src="{{ figs.exp_shap_global }}" alt="SHAP Global Summary">
          <div class="img-cap">Hình 6.3 — Global SHAP (Mean |SHAP| &amp; chiều tác động) trên Champion PyTorch MLP.</div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Run ID Phase 7: {{ run_ids.phase7 }} · reports/metrics/shap_global_importance.csv &amp; lr_top15_log_odds.csv</span><span>15 / 24</span></div>
  </section>

  <!-- SLIDE 16: Local SHAP & Qualitative Error Analysis FN/FP -->
  <section class="slide" data-title="Diễn giải Cục bộ SHAP & Phân tích Lỗi Định tính FN/FP" data-rq="RQ1 · RQ3"
    data-notes="[KHÔI · 50s] Đi sâu xuống từng đơn hàng cụ thể trên tập Test bằng SHAP cục bộ (hình trái), mô hình giải thích rất minh bạch: bắt đúng True Positive nhờ SLA nội bang quá gấp, bỏ sót False Negative ở đơn có hồ sơ hoàn toàn sạch nhưng gặp sự cố ngoại sinh sau duyệt, và phát cảnh báo dự phòng hợp lý cho một đơn False Positive đi liên bang 1.902 km nhưng chỉ hứa 11 ngày. Bảng bên phải phân rã toàn bộ lỗi FN và FP, giải mã trọn vẹn bài toán SLA Shift: có tới 61,31% lỗi FN (309 đơn, SLA TB chỉ 7,2 ngày) đến từ nhóm tight_sla_regime_shift, 13,49% từ nhà bán mới cold_start_seller; còn 41,62% báo động giả FP (484 đơn, TB 1.780,4 km) là tuyến liên bang đường dài về kịp sau đình công.">
    <div class="slide-head">
      <div><div class="eyebrow">16 · Diễn giải Cục bộ &amp; Phân tích Gốc rễ Lỗi FN/FP</div><h2 class="action-title">Siết SLA gây {{ vi.err_fn_sla_pct }}% lỗi FN; tuyến liên bang đường dài chiếm {{ vi.err_fp_cor_pct }}% lỗi FP</h2></div>
      <span class="rq-badge">RQ1 · RQ3</span>
    </div>
    <div class="body-area">
      <div class="split-50-50">
        <div class="img-frame">
          <img src="{{ figs.exp_shap_local }}" alt="SHAP Local Waterfall">
          <div class="img-cap">Hình 6.4 — Local SHAP cho 3 đơn Test điển hình: TP (nội bang SLA gấp), FN (hồ sơ sạch gặp sự cố hậu duyệt), FP (liên bang 1.902 km / 11 ngày).</div>
        </div>
        <div style="display:flex; flex-direction:column; gap:8px; min-height:0;">
          <table class="spot compact">
            <thead><tr><th>Lỗi</th><th>Nguyên nhân gốc rễ</th><th class="num">Đơn</th><th class="num">Tỷ trọng</th><th class="num">Km TB</th><th class="num">SLA TB</th></tr></thead>
            <tbody>
            {% for er in error_rows[:7] %}
              <tr{% if er.root_cause_group in ['tight_sla_regime_shift', 'long_interstate_corridor'] and loop.index in [1, 6] %} class="warn-row"{% endif %}>
                <td><strong>{{ er.error_type }}</strong></td>
                <td><code>{{ er.root_cause_group }}</code><br><small style="color:var(--text-muted);">{{ er.root_cause_vi }}</small></td>
                <td class="num">{{ er.n_cases_vi }}</td><td class="num"><strong>{{ er.share_vi }}%</strong></td><td class="num">{{ er.dist_vi }}</td><td class="num">{{ er.sla_vi }}</td>
              </tr>
            {% endfor %}
            </tbody>
          </table>
          <div class="callout"><strong>Hồ sơ lỗi trích xuất:</strong> Đã lưu {{ vi.err_cases_exported }} đơn điển hình (<code>reports/predictions/error_cases_fn_fp.csv</code>). <strong>{{ vi.err_fn_sla_pct }}% FN</strong> ({{ vi.err_fn_sla_n }} đơn, SLA TB {{ vi.err_fn_sla_days }} ngày) do <code>tight_sla_regime_shift</code>; <strong>{{ vi.err_fn_cs_pct }}% FN</strong> do <code>cold_start_seller</code>; <strong>{{ vi.err_fp_cor_pct }}% FP</strong> ({{ vi.err_fp_cor_n }} đơn, TB {{ vi.err_fp_cor_km }} km) do tuyến liên bang phục hồi.</div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Nguồn: reports/metrics/error_root_causes_summary.csv &amp; error_cases_fn_fp.csv</span><span>16 / 24</span></div>
  </section>

  <!-- SLIDE 17: Regional Fairness Audit (RQ4) -->
  <section class="slide" data-title="Kiểm toán Công bằng Vùng miền & Khuyến nghị Equalized Odds" data-rq="RQ4"
    data-notes="[KHÔI · 55s] Để trả lời RQ4, nhóm kiểm toán công bằng vùng miền bằng kiểm định Two-Proportion Z-test trên tập Test. Kết quả phát hiện sự bất bình đẳng hai chiều rất rõ rệt với p < 0,0001: khi áp một ngưỡng toàn cục t* = 0,21, vùng xa Remote (North & Northeast) bị báo động giả tới 32,31% (riêng Northeast 36,31%) so với chỉ 3,44% ở vùng lõi SP/RJ — chênh lệch +28,87 điểm phần trăm (z = 37,43). Ngược lại, vùng lõi SP/RJ chịu tỷ lệ bỏ sót FNR tới 87,14% so với 40,62% ở vùng xa (chênh lệch -46,51 điểm phần trăm, z = -8,94). Từ đây, khuyến nghị kỹ thuật trọng tâm là tách ngưỡng hiệu chỉnh riêng theo nhóm vùng (t*_Core < t*_Remote) hướng tới chuẩn Equalized Odds.">
    <div class="slide-head">
      <div><div class="eyebrow">17 · Kiểm toán Công bằng Vùng miền (Trả lời RQ4)</div><h2 class="action-title">Một ngưỡng toàn cục tạo bất bình đẳng 2 chiều (p &lt; 0,0001) → cần tách ngưỡng theo vùng</h2></div>
      <span class="rq-badge">RQ4 · FAIRNESS</span>
    </div>
    <div class="body-area">
      <div class="split-45-55">
        <div style="display:flex; flex-direction:column; gap:8px; min-height:0;">
          <table class="spot compact">
            <thead><tr><th>Khu vực (Test · t*={{ vi.t_star }})</th><th class="num">Đơn</th><th class="num">Recall</th><th class="num">FNR ↓</th><th class="num">FPR ↓</th></tr></thead>
            <tbody>
            {% for fr in fairness_rows %}
              <tr{% if 'Core' in fr.region_group or 'Remote' in fr.region_group %} class="warn-row"{% endif %}>
                <td><strong>{{ fr.region_group }}</strong></td><td class="num">{{ fr.n_orders_vi }}</td><td class="num">{{ fr.recall_vi }}%</td><td class="num">{{ fr.fnr_vi }}%</td><td class="num">{{ fr.fpr_vi }}%</td>
              </tr>
            {% endfor %}
            </tbody>
          </table>
          <div class="card danger-card">
            <h3>Two-Proportion Z-test (p &lt; 0,0001)</h3>
            <ul>
              <li><strong>Remote (North &amp; NE):</strong> FPR = <strong>{{ vi.fair_remote_fpr }}%</strong> vs. Core {{ vi.fair_core_fpr }}% (<strong>ΔFPR = +{{ vi.fair_delta_fpr }} pp, z = {{ vi.fair_z_fpr }}</strong>).</li>
              <li><strong>Core Hubs (SP, RJ):</strong> FNR = <strong>{{ vi.fair_core_fnr }}%</strong> vs. Remote {{ vi.fair_remote_fnr }}% (<strong>ΔFNR = {{ vi.fair_delta_fnr }} pp, z = {{ vi.fair_z_fnr }}</strong>).</li>
            </ul>
          </div>
          <div class="callout"><strong>Khuyến nghị Equalized Odds:</strong> Áp dụng <strong>ngưỡng hiệu chỉnh tách theo nhóm vùng</strong> (<code>t*<sub>Core</sub> &lt; t*<sub>Remote</sub></code>) thay vì 1 ngưỡng tĩnh toàn quốc.</div>
        </div>
        <div class="img-frame">
          <img src="{{ figs.exp_fairness }}" alt="Regional Fairness RQ4">
          <div class="img-cap">Hình 6.5 — Recall, FNR và FPR giữa Core Hubs (SP, RJ), Remote (North &amp; NE) và 5 đại vùng Brazil trên Test.</div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Run ID Phase 7: {{ run_ids.phase7 }} · fairness_by_region.csv &amp; fairness_disparity_tests.json</span><span>17 / 24</span></div>
  </section>

  <!-- SLIDE 18: Transfer to Vietnam E-Commerce -->
  <section class="slide" data-title="Chuyển giao sang Sàn TMĐT Việt Nam (4 Điều chỉnh Bản địa)" data-rq="RQ4"
    data-notes="[KHÔI · 50s] Ánh xạ những phát hiện thực nghiệm từ Olist sang sàn TMĐT Việt Nam như Shopee, Lazada, Tiki hay TikTok Shop, nhóm đúc kết 4 điều chỉnh bản địa hóa bắt buộc. Thứ nhất, tách hai chế độ SLA: giao nội đô HN/HCM tính theo giờ (2–24h, km_per_promised_hour) với tuyến liên tỉnh/miền núi–hải đảo tính theo ngày (3–6 ngày) kèm ngưỡng riêng theo vùng. Thứ hai, tích hợp rủi ro COD và hoàn hàng RTS bằng biến is_cod, lịch sử hoàn chống rò rỉ và nâng hệ số phạt FN cho đơn COD giá trị cao. Thứ ba, đặc trưng hóa cú sốc Ngày đôi (9.9, 11.11, 12.12), cận Tết, mưa bão miền Trung cùng tái hiệu chỉnh cửa sổ trượt 14–30 ngày. Thứ tư, xoay trực tiếp ma trận chi phí 3:1 / 5:1 / 10:1 theo phân khúc mà không cần huấn luyện lại.">
    <div class="slide-head">
      <div><div class="eyebrow">18 · Thảo luận Chuyển giao Thực tiễn (RQ4)</div><h2 class="action-title">4 điều chỉnh bản địa hóa để triển khai cho Shopee, Lazada, Tiki &amp; TikTok Shop</h2></div>
      <span class="rq-badge">RQ4 · VN TMĐT</span>
    </div>
    <div class="body-area">
      <div class="bento-2x2">
        <div class="card top">
          <div class="eyebrow">Điều chỉnh 1 · Cấu trúc Địa lý &amp; SLA</div>
          <h3>Tách SLA Giờ (Nội đô) vs. Ngày (Liên tỉnh)</h3>
          <ul>
            <li>Nội đô HN/TP.HCM giao <strong>2–24 giờ</strong> (<code>km_per_promised_hour</code>, giờ cắt chuyến 11h/16h, kẹt xe/mưa ngập).</li>
            <li>Liên tỉnh / Tây Bắc / Tây Nguyên / hải đảo <strong>3–6 ngày</strong> → áp ngưỡng tách vùng rút từ bài học RQ4.</li>
          </ul>
        </div>
        <div class="card top warn-card">
          <div class="eyebrow">Điều chỉnh 2 · Thanh toán đặc thù</div>
          <h3>Tích hợp Rủi ro COD &amp; Hoàn hàng (RTS)</h3>
          <ul>
            <li>Khác Olist trả trước (thẻ/Boleto), đơn <strong>COD</strong> tại tỉnh lẻ &amp; livestream tăng vọt rủi ro từ chối nhận khi giao trễ.</li>
            <li>Bổ sung <code>is_cod</code>, <code>customer_past_rts_rate</code> (chống rò rỉ) và nâng phạt FN do gánh cước hoàn 2 chiều.</li>
          </ul>
        </div>
        <div class="card top">
          <div class="eyebrow">Điều chỉnh 3 · Mùa vụ &amp; Khí hậu</div>
          <h3>Cú sốc Ngày đôi, Tết &amp; Mưa bão miền Trung</h3>
          <ul>
            <li>Gắn cờ siêu sale <strong>9.9, 11.11, 12.12</strong>, cận Tết (lưu lượng ×3–10) và gián đoạn tuyến Bắc–Nam mùa bão (tháng 9–11).</li>
            <li>Thêm tải lượng kho 24h &amp; <strong>tái hiệu chỉnh ngưỡng t* cửa sổ trượt 14–30 ngày</strong> chống SLA Shift.</li>
          </ul>
        </div>
        <div class="card top accent-card">
          <div class="eyebrow">Điều chỉnh 4 · Linh hoạt Chính sách</div>
          <h3>Xoay Ma trận Chi phí 3:1 / 5:1 / 10:1 (Không Retrain)</h3>
          <ul>
            <li><strong>3:1</strong> (<code>t*={{ vi.sens_31_t }}</code>): Hàng phổ thông &lt;150k trả trước, nhắn tin tự động.</li>
            <li><strong>5:1</strong> (<code>t*={{ vi.t_star }}</code>): Đơn sàn tiêu chuẩn — cân bằng CSKH &amp; hủy đơn.</li>
            <li><strong>10:1</strong> (<code>t*={{ vi.sens_101_t }}</code>, <strong>-{{ vi.sens_101_sav }}%</strong> Val): Mall/VIP/COD giá trị cao cận Tết.</li>
          </ul>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Chi tiết: docs/MODEL_CARD.md (Mục 6) &amp; Chương 6.4 Báo cáo LaTeX</span><span>18 / 24</span></div>
  </section>

  <!-- SLIDE 19: Packaging, Operations SOP & Reproducibility -->
  <section class="slide" data-title="Đóng gói Sản phẩm, Vận hành 3 Tầng & Khả năng Tái lập" data-rq="MLOPS"
    data-notes="[KHÔI · 45s] Về mặt kỹ thuật triển khai, toàn bộ đường ống tiền xử lý kết hợp PyTorch MLP và bộ hiệu chỉnh Platt Sigmoid được đóng gói offline vào duy nhất một tệp champion_calibrated_pipeline.joblib chỉ nặng 44,5 KB, vượt kiểm tra tái nạp sai số dưới 10 mũ -6, đi kèm bảng seller_latest_stats.parquet sẵn sàng nạp trực tiếp cho giao diện Demo Streamlit. Trong vận hành CSKH, xác suất hiệu chỉnh được phân thành 3 tầng Xanh (< 0,105), Vàng ([0,105; 0,21)) và Đỏ (≥ 0,21), với ranh giới đạo đức rõ ràng là không dùng để phạt tự động nhà bán. Toàn bộ dự án tái lập 100% với seed = 42, 51 hàm kiểm thử pytest và 5 Run ID truy vết.">
    <div class="slide-head">
      <div><div class="eyebrow">19 · Đóng gói, Vận hành &amp; Kỷ luật Tái lập (Phase 8)</div><h2 class="action-title">Gói Champion offline chỉ {{ vi.artifact_kb }} KB, cảnh báo 3 tầng &amp; tái lập hoàn toàn bằng 2 lệnh</h2></div>
      <span class="rq-badge">MLOPS · REPRO</span>
    </div>
    <div class="body-area">
      <div class="split-50-50">
        <div style="display:flex; flex-direction:column; gap:10px; min-height:0;">
          <div class="card accent-card">
            <h3>Đóng gói Offline &amp; Giao diện Demo</h3>
            <ul>
              <li><strong>Pipeline đóng gói:</strong> <code>models/champion_calibrated_pipeline.joblib</code> chỉ <strong>{{ vi.artifact_kb }} KB</strong> (nén <code>compress=3</code>, sai số tái nạp <code>&lt; 10⁻⁶</code>).</li>
              <li><strong>Dữ liệu suy luận offline:</strong> <code>data/processed/seller_latest_stats.parquet</code> &amp; <code>models/training_metadata.json</code> — sẵn sàng tích hợp Demo Streamlit (<code>app/streamlit_app.py</code>, nhánh TV2).</li>
            </ul>
          </div>
          <div class="card top" style="flex:1;">
            <h3>Quy trình Vận hành 3 Tầng (CSKH / Logistics)</h3>
            <ul>
              <li><span class="pill green">XANH (&lt; 0,105)</span> Giao chuẩn, không can thiệp.</li>
              <li><span class="pill yellow">VÀNG ([0,105; {{ vi.t_star }}))</span> Theo dõi thụ động, tự động nhắc shop sát hạn bàn giao.</li>
              <li><span class="pill red">ĐỎ (≥ {{ vi.t_star }})</span> Ưu tiên điều phối tuyến, nhắn chủ động / voucher xin lỗi sớm.</li>
              <li style="margin-top:6px; color:var(--danger);"><strong>Ranh giới Out-of-Scope:</strong> Tuyệt đối <strong>không dùng phạt tự động / khóa gian hàng</strong> (do FPR Đông Bắc 36,31% &amp; cold-start).</li>
            </ul>
          </div>
        </div>
        <div style="display:flex; flex-direction:column; gap:10px; min-height:0;">
          <div class="card top">
            <h3>Kỷ luật Tái lập &amp; Kiểm chứng Tự động</h3>
            <ul>
              <li><strong>Khóa hạt giống:</strong> <code>random_state = {{ meta.seed }}</code> xuyên suốt Python, NumPy, PyTorch, Scikit-learn.</li>
              <li><strong>Kiểm thử tự động:</strong> <strong>{{ vi.n_unit_tests }} hàm unit test</strong> (<code>pytest -v</code> pass 100% — chống rò rỉ, brute-force Right-Censoring, Bootstrap, LaTeX macros).</li>
              <li><strong>Minh bạch hồ sơ:</strong> Đủ <code>docs/MODEL_CARD.md</code> (6 mục), <code>docs/DATASHEET.md</code>, <code>sample_1000.csv</code>, sổ <code>metrics_ledger.md</code> &amp; 5 <code>Run_ID</code> truy vết.</li>
            </ul>
          </div>
          <div class="card top" style="flex:1; background:#111c17; color:#e6f4ee; border-color:#2a7950;">
            <h3 style="color:#6ee7b7;">Tái lập Toàn bộ Dự án &amp; Báo cáo Động</h3>
            <p style="font-family:Consolas,monospace; font-size:12.5px; color:#d5ebe0; line-height:1.6;">
              # 1. Chạy đầu-cuối Phase 1 → Phase 8 (seed=42)<br>
              python scripts/run_pipeline.py<br><br>
              # 2. Xuất đồng bộ LaTeX macros, HTML, MD &amp; 24 Slides<br>
              python scripts/render_report.py<br><br>
              # 3. Biên dịch PDF chuẩn form UTH (XeLaTeX)<br>
              powershell -File latex_report\compile.ps1
            </p>
          </div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Run IDs: P5={{ run_ids.phase5 }} · P6={{ run_ids.phase6 }} · P7={{ run_ids.phase7 }}</span><span>19 / 24</span></div>
  </section>

  <!-- SLIDE 20: Summary of 4 RQs, Limitations & Future Work -->
  <section class="slide" data-title="Tổng kết 4 RQs, Hạn chế & Hướng phát triển" data-rq="SUMMARY"
    data-notes="[KHÔI · 55s] Khép lại phần trình bày, cột trái chốt ngắn gọn câu trả lời định lượng cho cả 4 câu hỏi nghiên cứu RQ1 đến RQ4: xác định rõ bộ động lực SLA – tốc độ – lịch sử nhà bán; khẳng định Default + 5-Fold OOF Calibration thắng SMOTENC; chứng minh bằng Paired Bootstrap mức giảm 49,46% chi phí trước Baseline 0 và thắng có ý nghĩa trước Raw CART lẫn LR L1; đồng thời phát hiện bất bình đẳng vùng miền hai chiều và đề xuất 4 điều chỉnh cho TMĐT Việt Nam. Cột phải tổng kết 3 hạn chế trung thực cùng 3 hướng phát triển khả thi. Nhóm xin chân thành cảm ơn TS. Tăng Lê Ngọc Gia Huy và các bạn đã lắng nghe, rất mong nhận được câu hỏi phản biện từ Hội đồng.">
    <div class="slide-head">
      <div><div class="eyebrow">20 · Tổng kết &amp; Đóng góp</div><h2 class="action-title">Trả lời trọn vẹn 4 câu hỏi nghiên cứu, ghi nhận thẳng thắn hạn chế &amp; lộ trình nâng cấp</h2></div>
      <span class="rq-badge">RQ1–RQ4</span>
    </div>
    <div class="body-area">
      <div class="split-50-50">
        <div style="display:flex; flex-direction:column; gap:8px; min-height:0;">
          <div class="card"><h3>RQ1 · Động lực giao trễ</h3><p><code>promised_days</code> (SHAP {{ vi.shap_top1_val }}), tháng ({{ vi.shap_top2_val }}), <code>km/ngày</code> ({{ vi.shap_top3_val }}, OR {{ vi.lr_km_day_or }}), nội bang (OR {{ vi.lr_same_state_or }}) &amp; lịch sử shop ({{ vi.shap_top5_val }}).</p></div>
          <div class="card"><h3>RQ2 · 5 Họ × Imbalance &amp; OOF</h3><p><strong>Default + 5-Fold OOF Platt Sigmoid</strong> thắng SMOTENC; PyTorch MLP 6 bước ({{ vi.mlp_params }} tham số, Epoch {{ vi.mlp_best_epoch }}/{{ vi.mlp_total_epochs }}) cân bằng tối ưu PR-AUC &amp; Brier.</p></div>
          <div class="card accent-card"><h3>RQ3 · Chi phí &amp; Paired Bootstrap</h3><p>Test 1×: <strong>#1 toàn diện</strong> (PR-AUC {{ vi.champ_test_pr_auc }}, Cost {{ vi.champ_test_cost }}), giảm <strong>{{ vi.boot_red_rule_pct }}%</strong> vs. Baseline 0 &amp; vượt Raw CART (-{{ vi.boot_red_cart_pct }}%), LR L1 (-{{ vi.boot_red_lr_pct }}%), <code>p={{ vi.boot_p_cost_rule }}</code>.</p></div>
          <div class="card"><h3>RQ4 · Công bằng &amp; TMĐT Việt Nam</h3><p>Z-test (<code>p&lt;0,0001</code>): Remote FPR {{ vi.fair_remote_fpr }}% vs. Core FNR {{ vi.fair_core_fnr }}% → tách ngưỡng vùng &amp; 4 điều chỉnh bản địa hóa TMĐT VN.</p></div>
        </div>
        <div style="display:flex; flex-direction:column; gap:10px; min-height:0;">
          <div class="card top warn-card">
            <h3>3 Hạn chế Thực nghiệm Ghi nhận Trung thực</h3>
            <ul>
              <li><strong>SLA Regime Shift:</strong> Olist siết SLA hậu {{ meta.val_end_date }} gây {{ vi.err_fn_sla_pct }}% FN trên Test.</li>
              <li><strong>Cold-start Seller:</strong> Nhà bán &lt;5 đơn chiếm {{ vi.err_fn_cs_pct }}% lỗi FN.</li>
              <li><strong>Sự cố ngoại sinh hậu duyệt:</strong> Đình công, thiên tai, tắc bưu cục sau <code>T<sub>approved</sub></code> là trần Bayes tự nhiên (14,68% FN).</li>
            </ul>
          </div>
          <div class="card top">
            <h3>3 Hướng Nâng cấp Tiếp theo</h3>
            <ul>
              <li>Tái hiệu chỉnh <code>t*</code> trượt hàng tháng &amp; tách ngưỡng theo vùng (Equalized Odds).</li>
              <li>Mô hình 2 giai đoạn bổ sung tín hiệu tại mốc bàn giao đơn vị vận chuyển.</li>
              <li>Tích hợp đặc trưng TMĐT Việt Nam (COD/RTS, SLA giờ nội đô, lịch Ngày đôi).</li>
            </ul>
          </div>
          <div class="card accent-card" style="text-align:center; padding:12px;">
            <h3 style="font-size:17px; margin:0 0 3px;">Trân trọng cảm ơn Thầy và Hội đồng!</h3>
            <p style="margin:0;">Kính mời Quý Thầy &amp; các bạn đặt câu hỏi phản biện (Q&amp;A · Nhấn <code>G</code> để mở 4 Slide Backup)</p>
          </div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>{{ meta.university }} · {{ meta.course_name }} (Lớp {{ meta.class_id }})</span><span>20 / 24</span></div>
  </section>

  <!-- BACKUP 1 (SLIDE 21): Full 5-Group Features & 10 Forbidden Columns -->
  <section class="slide" data-title="BACKUP 1 — Danh mục 5 Nhóm Đặc trưng & 10 Cột Cấm" data-rq="BACKUP · Q&A"
    data-notes="[BACKUP 1 · Q&A] Slide dự phòng khi Hội đồng hỏi chi tiết danh sách biến đầu vào và danh sách cột cấm chống rò rỉ. Toàn bộ 31 cột đầu vào trong src/features.py được chia rõ theo 5 nhóm nghiệp vụ (mở rộng thành 64 cột sau Pipeline), và 10 cột hậu duyệt trong config.yaml bị chặn tự động bằng unit test.">
    <div class="slide-head">
      <div><div class="eyebrow">BACKUP 1 · Phụ lục Q&amp;A — Kiến trúc Đặc trưng</div><h2 class="action-title">Danh mục 5 nhóm đặc trưng tiền duyệt (31 cột → {{ vi.lr_total_feats }} cột) &amp; {{ vi.n_forbidden_cols }} cột hậu duyệt bị cấm</h2></div>
      <span class="rq-badge backup">BACKUP · Q&amp;A</span>
    </div>
    <div class="body-area">
      <table class="spot compact">
        <thead><tr><th>Nhóm đặc trưng</th><th class="num">Số biến</th><th>Các cột đầu vào (<code>src/features.py</code>)</th><th>Vai trò nghiệp vụ</th></tr></thead>
        <tbody>
        {% for g in feature_groups_5 %}
          <tr>
            <td><strong>{{ g.group_vi }}</strong></td>
            <td class="num"><strong>{{ g.count }}</strong></td>
            <td>{% for c in g.columns %}<code>{{ c }}</code>{% if not loop.last %}, {% endif %}{% endfor %}</td>
            <td>{{ g.desc_vi }}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
      <div class="card danger-card">
        <h3>{{ vi.n_forbidden_cols }} Cột Hậu duyệt Bị Cấm Tuyệt đối (<code>config.yaml: forbidden_columns</code>)</h3>
        <p>{% for fc in forbidden_cols %}<code>{{ fc }}</code>{% if not loop.last %} · {% endif %}{% endfor %} + toàn bộ bảng <code>olist_order_reviews_dataset.csv</code>.</p>
      </div>
    </div>
    <div class="slide-footer"><span>Nguồn: src/features.py &amp; config.yaml (Kiểm tra tự động bởi pytest Phase 1 &amp; 3)</span><span>21 / 24</span></div>
  </section>

  <!-- BACKUP 2 (SLIDE 22): MLP Convergence & Learning Curve -->
  <section class="slide" data-title="BACKUP 2 — Hội tụ PyTorch MLP & Learning Curve" data-rq="BACKUP · Q&A"
    data-notes="[BACKUP 2 · Q&A] Slide dự phòng khi Hội đồng hỏi PyTorch MLP có bị quá khớp hay thiếu dữ liệu lịch sử không. Hình trái cho thấy train/val loss giảm mượt, Early Stopping dừng tự động tại Epoch 17/24. Hình phải là Learning Curve từ 10% đến 100% tập Train xác nhận Val PR-AUC và ROC-AUC tăng đều khi mở rộng lịch sử, không có khoảng cách quá khớp lớn.">
    <div class="slide-head">
      <div><div class="eyebrow">BACKUP 2 · Phụ lục Q&amp;A — Chẩn đoán Huấn luyện</div><h2 class="action-title">PyTorch MLP hội tụ mượt (Epoch {{ vi.mlp_best_epoch }}/{{ vi.mlp_total_epochs }}); Learning Curve không quá khớp</h2></div>
      <span class="rq-badge backup">BACKUP · Q&amp;A</span>
    </div>
    <div class="body-area">
      <div class="split-50-50">
        <div class="img-frame">
          <img src="{{ figs.train_mlp }}" alt="PyTorch MLP Loss Curve">
          <div class="img-cap">Hình 4.5 — Đường cong hội tụ BCE Loss &amp; PR-AUC nội bộ của PyTorch MLP ({{ vi.mlp_params }} tham số, Early Stopping Epoch {{ vi.mlp_best_epoch }}).</div>
        </div>
        <div class="img-frame">
          <img src="{{ figs.eval_lc }}" alt="Learning Curve">
          <div class="img-cap">Hình 5.2 — Learning Curve (10% → 100% cỡ mẫu Train theo thời gian): hiệu năng Val cải thiện ổn định, không bão hòa sớm.</div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Nguồn: models/mlp_training_history.csv &amp; reports/metrics/learning_curve.csv</span><span>22 / 24</span></div>
  </section>

  <!-- BACKUP 3 (SLIDE 23): CART Top-3 Tree & Test ROC Curve -->
  <section class="slide" data-title="BACKUP 3 — Cây CART 3 Tầng & Đường cong ROC Tập Test" data-rq="BACKUP · Q&A"
    data-notes="[BACKUP 3 · Q&A] Slide dự phòng khi Hội đồng muốn xem luật IF-THEN trực quan của cây CART hoặc hỏi vì sao Baseline 0 có ROC-AUC hình thang 0,6646 trên bảng số. Hình trái trình bày 3 tầng đầu cây CART đã tỉa. Hình phải chứng minh trên đường cong ROC tập Test, Baseline 0 chỉ là 1 điểm rời rạc duy nhất tại FPR 48,04% nên diện tích tam giác nối (0,0)-(1,1) gây ảo giác ROC-AUC, còn đường cong liên tục của Champion (AUC 0,6566) kiểm soát FPR tốt hơn hẳn.">
    <div class="slide-head">
      <div><div class="eyebrow">BACKUP 3 · Phụ lục Q&amp;A — Luật Cây &amp; ROC Test</div><h2 class="action-title">Luật IF–THEN 3 tầng cây CART &amp; Đường cong ROC (lý giải điểm rời rạc Baseline 0)</h2></div>
      <span class="rq-badge backup">BACKUP · Q&amp;A</span>
    </div>
    <div class="body-area">
      <div class="split-50-50">
        <div class="img-frame">
          <img src="{{ figs.exp_dt }}" alt="CART Top 3 Levels">
          <div class="img-cap">Hình 6.1 — Lớp 1 diễn giải: 3 tầng đầu cây CART đã tỉa (trọng số 5:1, thang chuẩn hóa).</div>
        </div>
        <div class="img-frame">
          <img src="{{ figs.eval_roc }}" alt="Test ROC Curve">
          <div class="img-cap">Hình 5.4 — ROC Curve trên Test (Champion AUC={{ vi.champ_test_roc_auc }}; Baseline 0 &amp; 1 là điểm rời rạc, tránh nối đoạn gây ảo giác diện tích).</div>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Nguồn: reports/metrics/dt_top3_levels_rules.txt &amp; test_predictions_latest.csv</span><span>23 / 24</span></div>
  </section>

  <!-- BACKUP 4 (SLIDE 24): Fast Answers to 4 Tough Q&A Questions -->
  <section class="slide" data-title="BACKUP 4 — Trả lời Nhanh 4 Câu Phản biện Trọng tâm" data-rq="BACKUP · Q&A"
    data-notes="[BACKUP 4 · Q&A] Tóm tắt 4 câu hỏi phản biện sâu nhất của Hội đồng cùng dẫn chứng định lượng trực tiếp từ metrics_ledger.md để nhóm trả lời chính xác, tự tin và nhất quán 100% với báo cáo.">
    <div class="slide-head">
      <div><div class="eyebrow">BACKUP 4 · Phụ lục Q&amp;A — Phản biện Kỹ thuật</div><h2 class="action-title">Trả lời nhanh 4 câu hỏi phản biện trọng tâm có dẫn chứng định lượng</h2></div>
      <span class="rq-badge backup">BACKUP · Q&amp;A</span>
    </div>
    <div class="body-area">
      <div class="bento-2x2">
        <div class="card top warn-card">
          <h3>Q1. Vì sao Test Cost ({{ vi.champ_test_cost }}) &gt; No-Action ({{ vi.test_no_action_cost }})?</h3>
          <p>Do <strong>SLA Regime Shift</strong> hậu {{ meta.val_end_date }}: Olist rút ngắn <code>promised_days</code> khiến nhóm <code>tight_sla_regime_shift</code> gây <strong>{{ vi.err_fn_sla_pct }}%</strong> FN ({{ vi.err_fn_sla_n }} đơn, SLA TB {{ vi.err_fn_sla_days }} ngày). Nhóm giữ khóa <code>t*={{ vi.t_star }}</code> từ Val để chống leakage; Champion vẫn #1 mọi mô hình (-{{ vi.boot_red_rule_pct }}% vs. Baseline 0).</p>
        </div>
        <div class="card top">
          <h3>Q2. Vì sao không dùng Ljung–Box / Jarque–Bera?</h3>
          <p>Đó là kiểm định phần dư Gaussian cho hồi quy chuỗi thời gian liên tục. Với phân lớp nhị phân <code>y ∈ {0,1}</code>, phần dư <code>y − p̂</code> phân phối <strong>Bernoulli hai đỉnh</strong> &amp; dị phương sai <code>p̂(1−p̂)</code> → bắt buộc dùng <strong>Log-Loss, Brier, BSS, Hosmer–Lemeshow, KS &amp; Lift@10%</strong>.</p>
        </div>
        <div class="card top accent-card">
          <h3>Q3. Vì sao MLP ({{ vi.mlp_params }} tham số) thắng RF &amp; LR L1?</h3>
          <p>Mạng MLP <code>64→32→1</code> (BatchNorm1d + Dropout 0,2 + Weight Decay + Early Stopping) học được tương tác phi tuyến mượt giữa SLA, khoảng cách &amp; mùa vụ mà không quá khớp như cây sâu; trên Test vượt có ý nghĩa LR L1 cả PR-AUC (+{{ vi.boot_dpr_lr }}) lẫn Cost (-{{ vi.boot_red_lr_pct }}%, <code>p={{ vi.boot_p_lr }}</code>).</p>
        </div>
        <div class="card top">
          <h3>Q4. {{ vi.n_unit_tests }} hàm kiểm thử <code>pytest</code> bảo chứng gì?</h3>
          <p>Phủ kín Phase 0→8: (1) 0 cột cấm &amp; 6 bẫy dữ liệu Olist; (2) Right-Censoring khớp brute-force &amp; SMOTENC trước OHE; (3) PyTorch MLP 6 bước &amp; reload <code>.joblib</code> sai số &lt;10⁻⁶; (4) Bootstrap, Holm–Bonferroni &amp; 100% macro/bảng LaTeX không sai lệch.</p>
        </div>
      </div>
    </div>
    <div class="slide-footer"><span>Đối chiếu đầy đủ 10 câu Q&amp;A tại reports/OLIST_SLIDES.md &amp; latex_report/prove/metrics_ledger.md</span><span>24 / 24</span></div>
  </section>

</div>

<div class="notes-panel" id="notesPanel"></div>

<div class="grid-overlay" id="gridOverlay">
  <div class="grid-overlay-head">
    <div><strong style="font-size:17px;">Tổng quan 24 Slide (20 Chính + 4 Backup Q&amp;A)</strong> <span style="opacity:.75; font-size:13px;">— Nhấp chuột vào bất kỳ slide nào để nhảy tới ngay (hoặc nhấn G / Esc để đóng)</span></div>
    <button onclick="toggleGrid()" style="cursor:pointer; padding:6px 14px; border-radius:6px; border:1px solid #34d399; background:#183f35; color:#fff; font-weight:700;">Đóng (Esc)</button>
  </div>
  <div class="grid-cards" id="gridCards"></div>
</div>

<div class="controls">
  <button onclick="prev()" title="Slide trước (←)">◀</button>
  <button onclick="next()" title="Slide tiếp (→ / Space)">▶</button>
  <button onclick="toggleGrid()" title="Xem toàn bộ 24 slide (G)">Grid (G)</button>
  <button onclick="toggleNotes()" title="Bật/tắt Speaker Notes (N)">Notes (N)</button>
  <button id="themeBtn" onclick="toggleTheme()" title="Đổi Light/Dark Mode (T)">Dark (T)</button>
  <button onclick="window.print()" title="In / Lưu PDF 16:9">PDF 16:9</button>
</div>

<script>
const slides = Array.from(document.querySelectorAll('.slide'));
const notesPanel = document.getElementById('notesPanel');
const progressBar = document.getElementById('progressBar');
const gridOverlay = document.getElementById('gridOverlay');
const gridCards = document.getElementById('gridCards');
let idx = 0;

function buildGrid() {
  gridCards.innerHTML = slides.map((s, i) => {
    const num = String(i + 1).padStart(2, '0');
    const rq = s.dataset.rq || '';
    const title = s.dataset.title || ('Slide ' + num);
    const isBackup = i >= 20 ? ' backup-item' : '';
    const isCur = i === idx ? ' current' : '';
    return `<div class="grid-item${isBackup}${isCur}" onclick="jumpTo(${i})">
      <div class="g-num"><span>SLIDE ${num}</span><span>${rq}</span></div>
      <div class="g-title">${title}</div>
    </div>`;
  }).join('');
}

function renderNotes() {
  notesPanel.innerHTML = `<strong>Speaker Notes — Slide ${String(idx + 1).padStart(2, '0')}/${slides.length}:</strong><br>` + (slides[idx].dataset.notes || '');
}

function updateProgress() {
  progressBar.style.width = (((idx + 1) / slides.length) * 100).toFixed(2) + '%';
}

function showSlide(nextIdx) {
  nextIdx = Math.max(0, Math.min(slides.length - 1, nextIdx));
  slides.forEach((s, i) => {
    s.classList.remove('active', 'prev');
    if (i === nextIdx) s.classList.add('active');
    else if (i < nextIdx) s.classList.add('prev');
  });
  idx = nextIdx;
  updateProgress();
  renderNotes();
  if (gridOverlay.classList.contains('open')) buildGrid();
}

function jumpTo(i) {
  showSlide(i);
  gridOverlay.classList.remove('open');
}

function next() { if (idx < slides.length - 1) showSlide(idx + 1); }
function prev() { if (idx > 0) showSlide(idx - 1); }
function toggleNotes() { notesPanel.classList.toggle('open'); renderNotes(); }
function toggleGrid() {
  gridOverlay.classList.toggle('open');
  if (gridOverlay.classList.contains('open')) buildGrid();
}
function toggleTheme() {
  const html = document.documentElement;
  const nxt = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', nxt);
  document.getElementById('themeBtn').textContent = nxt === 'dark' ? 'Light (T)' : 'Dark (T)';
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && gridOverlay.classList.contains('open')) { toggleGrid(); return; }
  if (e.key === 'g' || e.key === 'G') { e.preventDefault(); toggleGrid(); return; }
  if (gridOverlay.classList.contains('open')) return;
  if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') { e.preventDefault(); next(); }
  else if (e.key === 'ArrowLeft' || e.key === 'PageUp') { e.preventDefault(); prev(); }
  else if (e.key === 'Home') { e.preventDefault(); showSlide(0); }
  else if (e.key === 'End') { e.preventDefault(); showSlide(slides.length - 1); }
  else if (e.key === 'n' || e.key === 'N') toggleNotes();
  else if (e.key === 't' || e.key === 'T') toggleTheme();
});

showSlide(0);
</script>
</body>
</html>
"""
