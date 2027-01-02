# Compile modular UTH LaTeX report into latex_report/OLIST_FINAL_REPORT.pdf using XeLaTeX + BibTeX
$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir

Push-Location $RepoRoot
try {
    Write-Host "[1/5] Generating dynamic LaTeX macros, tables, HTML report, and 16:9 slides from project artifacts..."
    & .\.venv\Scripts\python.exe scripts\render_report.py
    if ($LASTEXITCODE -ne 0) { throw "scripts/render_report.py failed!" }
} finally {
    Pop-Location
}

Push-Location $ScriptDir
try {
    Write-Host "[2/5] Running XeLaTeX pass 1..."
    & xelatex -interaction=nonstopmode -halt-on-error main.tex
    if ($LASTEXITCODE -ne 0) { throw "XeLaTeX pass 1 failed!" }

    Write-Host "[3/5] Running BibTeX (APA references)..."
    & bibtex main
    if ($LASTEXITCODE -ne 0) { throw "BibTeX failed!" }

    Write-Host "[4/5] Running XeLaTeX pass 2..."
    & xelatex -interaction=nonstopmode -halt-on-error main.tex
    if ($LASTEXITCODE -ne 0) { throw "XeLaTeX pass 2 failed!" }

    Write-Host "[5/5] Running XeLaTeX pass 3 (final cross-references & TOC)..."
    & xelatex -interaction=nonstopmode -halt-on-error main.tex
    if ($LASTEXITCODE -ne 0) { throw "XeLaTeX pass 3 failed!" }

    Copy-Item -Force main.pdf OLIST_FINAL_REPORT.pdf
    Write-Host "SUCCESS! Compiled PDF report -> $ScriptDir\OLIST_FINAL_REPORT.pdf"
} finally {
    Pop-Location
}
