"""Single-command CLI entrypoint for the Olist Early Late-Delivery Prediction pipeline (Phases 1–8).

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --from-phase 8
    python scripts/run_pipeline.py --skip-train
    python scripts/run_pipeline.py --from-phase 5 --to-phase 8 --smoke
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import main


if __name__ == "__main__":
    main()
