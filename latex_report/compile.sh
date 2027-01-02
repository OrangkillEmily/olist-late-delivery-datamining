#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$REPO_ROOT"
python scripts/render_report.py

cd "$SCRIPT_DIR"
xelatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
cp -f main.pdf OLIST_FINAL_REPORT.pdf
echo "Compiled -> $SCRIPT_DIR/OLIST_FINAL_REPORT.pdf"
