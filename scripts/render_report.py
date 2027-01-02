"""Single-command CLI entrypoint to render all synchronized Phase 8 reports and 16:9 HTML slides.

Reads 100% real project artifacts into `reports/report_context.json` and generates:
  - latex_report/prove/metrics_ledger.md
  - latex_report/generated/metrics_macros.tex & latex_report/generated/tables/*.tex
  - docs/FINAL_REPORT.md
  - reports/OLIST_FINAL_REPORT.html
  - reports/OLIST_SLIDES.html & reports/OLIST_SLIDES.md

Usage:
    python scripts/render_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.report import main


if __name__ == "__main__":
    main()
