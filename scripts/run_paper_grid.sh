#!/usr/bin/env bash
# Re-run the full 228-context LLM grid (5 rules x 19 wealth configs x 12 thresholds).
# REQUIRES a provider API key (gemini-3-pro by default; see configs/paper_grid_228/settings.json).
# This regenerates the raw per-game logs that aggregate into data/cells_*.csv.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -z "${OPENAI_API_KEY:-}${ANTHROPIC_API_KEY:-}${REPLICATE_API_TOKEN:-}${GEMINI_API_KEY:-}" ]]; then
  echo "No API key found in environment. Set one of OPENAI_API_KEY / ANTHROPIC_API_KEY /"
  echo "REPLICATE_API_TOKEN / GEMINI_API_KEY before running the grid." >&2
  exit 1
fi

echo "==> generating per-cell configs from the released grid"
python scripts/gen_paper_configs.py

echo "==> running grid (this makes many API calls; resumable per-config)"
shopt -s nullglob
for cfg in configs/paper_grid_228/generated/*.json; do
  echo "  -- $cfg"
  ( cd src && python run_experiment.py "$ROOT/$cfg" )
done

echo ""
echo "Done. Compile game_logs/ into a per-game summary table (one row per game, with a"
echo "dead_players column), then aggregate to the per-cell CSVs and re-analyze:"
echo "  python analysis/aggregate_game_logs.py --input <per_game_table.csv> --write"
echo "  python analysis/make_figures.py && python analysis/stat_tests.py"
