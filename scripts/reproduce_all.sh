#!/usr/bin/env bash
# Reproduce ALL figures, statistics, and analysis artifacts from the released
# aggregates. No API access required. Run from anywhere; paths are resolved here.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> [1/5] installing figure/analysis deps"
pip install -q numpy pandas matplotlib

echo "==> [2/5] regenerating paper figures   (figures/)"
python analysis/make_figures.py

echo "==> [3/5] bootstrap CIs + permutation tests   (data/bootstrap_ci.csv, data/permutation_tests.csv)"
# FAST=1 uses 2000 iterations (quick); default is 10000 (final-quality CIs).
B_ARG=""; [ "${FAST:-0}" = "1" ] && { B_ARG="--B 2000"; echo "    (FAST mode: B=2000)"; }
python analysis/stat_tests.py $B_ARG

echo "==> [4/5] ablation protocol + realized-ablation analysis   (data/ablation_tests.csv)"
python analysis/run_ablations.py
python analysis/analyze_ablations.py

echo "==> [5/5] sample safety-case certification report (Algorithm 1) for (1,5,6), T=10"
python analysis/generate_safety_case_report.py --w 1 5 6 --T 10 --all

echo ""
echo "Done. Figures in figures/; statistics + ablation tables in data/."
echo "To re-run the LLM grid (needs an API key): scripts/run_paper_grid.sh"
