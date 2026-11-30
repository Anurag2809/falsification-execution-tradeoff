#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "[1/4] Running strict module-isolation and zero-leakage unit tests..."
.venv/bin/pytest -q

echo "[2/4] Regenerating collision-free vector PDF & PNG figures from live traces..."
.venv/bin/python manuscript/generate_figures.py

echo "[3/4] Generating double-blind anonymous LaTeX source..."
.venv/bin/python - <<'PY'
import re
from pathlib import Path

src = Path("manuscript/main.tex").read_text(encoding="utf-8")
anon = re.sub(
    r"\\author\{.*?\n\\date\{\}",
    r"\\author{Anonymous Author(s)\\\nUnder Double-Blind Review}\n\n\\date{}",
    src,
    count=1,
    flags=re.DOTALL,
)
anon = anon.replace(
    r'S.~A. Sajja, ``Epistemic Question Expansion in Small Language Models: Counterfactual Dilution Between Finding and Using Evidence,',
    r'Prior Diagnostic Work, ``Epistemic Question Expansion in Small Language Models: Counterfactual Dilution Between Finding and Using Evidence,',
)
anon = re.sub(r"https://github\.com/Anurag2809/[A-Za-z0-9_-]+", "https://anonymous.4open.science/r/anonymized-repo", anon)
Path("manuscript/main_anonymous.tex").write_text(anon, encoding="utf-8")
PY

echo "[4/4] Compiling camera-ready and anonymous PDFs via tectonic..."
cd manuscript
tectonic -X compile main.tex
tectonic -X compile main_anonymous.tex
tar -czf arxiv_submission.tar.gz main.tex figures/*.pdf
echo "Done: manuscript/main.pdf, manuscript/main_anonymous.pdf, and manuscript/arxiv_submission.tar.gz ready."
