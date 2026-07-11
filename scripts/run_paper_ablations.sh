#!/usr/bin/env bash
# Build + run the new-run ablations (neutral_wording, anonymization, frame_swap).
# REQUIRES a provider API key. incidence_swap and model_size are already realized
# by the released data (see data/ablation_protocol.csv) and need no new runs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python analysis/run_ablations.py --launch
echo ""
echo "After runs, aggregate logs into data/ablation_results.csv (cols: ablation,condition,regime,exploitation,survivors),"
echo "then: python analysis/analyze_ablations.py"
