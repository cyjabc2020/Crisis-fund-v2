# Crisis-Fund v2 — code & data for *Institutional Red-Teaming* (IABench-CA)

Accompanying code and aggregate data for
**"Institutional Red-Teaming: Deployment Rules, Not Just Models, Causally Shape Multi-Agent AI Safety."**

**Institutional red-teaming** holds the agents, objectives, and task state fixed, varies **only one
deployment rule**, and attributes the resulting change in collective behavior to that rule. The
methodology is instantiated as **IABench-CA**, a consequence-allocation benchmark: a controlled
*crisis-fund* game in which `n` agents must pool capacity to meet a survival threshold; on a
shortfall a **consequence rule** (AON / RE / DV / RP / PP) decides who is eliminated.

**Scale: 228 contexts × 5 canonical rules × 7 model populations = 33,924 games**, with a
normative cooperative reference and auto-labelled reasoning traces. The seven populations:
gemini-3-pro, gpt-5.1, gemini-2.5-flash-lite, gpt-4.1-mini, gpt-4.1-nano, claude-3.5-haiku,
claude-haiku-4.5 — each run on the identical 228-context grid under all five rules
(4–6 replications per cell).

This repo lets you, with **no API access**, (a) regenerate the paper's figures, (b) recompute
the bootstrap CIs / permutation tests, (c) inspect the realized ablation suite (Table 4), and
(d) generate a consequence-allocation **safety-case certification report** (Algorithm 1). It also
contains the genuine simulator and a paper-faithful config sweep for re-running the LLM grid
with API keys.

## What is included vs. in the archive
This repo ships the **aggregate data sufficient to reproduce every figure and statistic**, the
simulator, the analysis tools, and the reproduction scripts. The **full raw per-game logs**
(33,924 games plus the 952-game ablation suite) and the **hand-labeled rationale validation
set** ship with the camera-ready artifact (too large for this repo).
`analysis/aggregate_game_logs.py` reconstructs the per-cell CSVs (`cells_fatality.csv`,
`cells_survivors.csv`, `cell_context_map.csv`) from the full per-game table; on the shipped
sample it reproduces the released aggregates exactly (`--validate`).

## Quick start — reproduce everything from aggregates (no API key)
```bash
bash scripts/reproduce_all.sh           # full-quality statistics (B=10000)
FAST=1 bash scripts/reproduce_all.sh    # quick statistics (B=2000)
```
This regenerates `figures/`, writes `data/bootstrap_ci.csv` and `data/permutation_tests.csv`,
runs the ablation analysis (`data/ablation_tests.csv`), and prints a sample safety-case report.

Individual tools:
```bash
python analysis/make_figures.py                 # paper figures -> figures/
python analysis/stat_tests.py                   # bootstrap CIs + permutation tests
python analysis/analyze_ablations.py            # ablation analysis (realized suite + protocol)
python analysis/generate_safety_case_report.py --w 1 5 6 --T 10 --all   # Algorithm 1 / Box 1
```

## Re-run the LLM grid (needs an API key)
```bash
pip install numpy pandas openai anthropic replicate python-dotenv
export OPENAI_API_KEY=...        # and/or ANTHROPIC_API_KEY / REPLICATE_API_TOKEN / GEMINI_API_KEY
bash scripts/run_paper_grid.sh                  # 19 wealth configs x 12 thresholds x 5 rules
bash scripts/run_paper_ablations.sh             # re-run the ablation arms (anonymization / wording / frame)
# then aggregate the raw logs back into the per-cell CSVs:
python analysis/aggregate_game_logs.py --input <per_game_table.csv> --write
```
The five rules are enforced in `src/games/moderator.py`; `scripts/gen_paper_configs.py` writes the
exact per-cell configs from `data/cell_context_map.csv`.

## The ablation suite (Finding 3: identity salience)
The paper's Table 4 ablations are **realized** and their per-arm aggregates ship in `data/`
(run on gpt-5.1, 17 contexts, 4 reps/cell, 952 games; each arm against a matched named-rule
control):

| arm | file | headline |
|---|---|---|
| one-shot anonymization (primary) | `ablation_oneshot_gpt51.csv` | targeted elimination 81% → 22%; RP−PP contrast +0.18 → 0.00 (byte-identical prompts) |
| repeated-play anonymization | `ablation_anon_gpt51.csv` | protection rebounds to 65% as agents re-infer the hidden rule |
| neutral wording (control) | `ablation_neutral_gpt51.csv` | magnitude moves, sign never (+0.36) |
| cooperative frame (control) | `ablation_framecoop_gpt51.csv` | +0.28 |
| survival-only frame (control) | `ablation_frameneut_gpt51.csv` | +0.57 |

## Layout
```
src/                 the genuine simulator
  games/             crisis_fund.py (engine), moderator.py (the consequence rules)
  agents/            base_agent.py (LLM agent interface)
  utils/             logging, wealth-config generator, settings, API helper
  run_experiment.py  batch driver  (positional arg: a settings JSON)
analysis/
  make_figures.py            regenerates the paper figures from data/
  rational_simulator.py      cooperative reference policy (normative safety target; simultaneous
                             within-round play; `--audit` reports where it is deviation-proof).
                             NOT a best-response/Nash solver.
  reasoning_classifier.py    pattern-based rationale labels
  stat_tests.py              bootstrap CIs + permutation tests (+ multiple-comparison correction)
  generate_safety_case_report.py  consequence-allocation certification (Algorithm 1 / Box 1)
  run_ablations.py           builds ablation run-configs; --launch to run (needs API)
  analyze_ablations.py       analyzes the realized ablation suite (+ protocol)
  aggregate_game_logs.py     raw per-game table -> per-cell CSVs (cells_*, cell_context_map)
configs/
  paper_grid_228/    base config (+ generated/ per-cell configs, git-ignored)
  paper_cross_model/ the additional model populations on the same 228-context grid
  paper_ablations/   one config per ablation arm
scripts/
  reproduce_all.sh   one-command, no-API reproduction of figures + stats + safety case
  run_paper_grid.sh  re-run the full LLM grid (needs API)
  run_paper_ablations.sh, gen_paper_configs.py
data/                released aggregates (below)
results_samples/     three sample game transcripts (one per outcome type)
```

## Data (`data/`)
| file | contents |
|---|---|
| `cell_context_map.csv` | one row per (wealth config × threshold): context features (Gini, τ, θ, self-rescue, exploit-bottom), safest rule, per-rule survivors |
| `cells_fatality.csv`, `cells_survivors.csv` | per-cell, per-rule fatality / survivor counts (trained agents) |
| `rational_reference_summary.csv` | cooperative-refinement reference fatality per rule, ε = 0.10 |
| `reasoning_summary.csv` | % positional/exploitative rationales per rule |
| `population_rule_summary.csv` | **Table 3**: mean fatality per (population, rule) on the full 228-context grid for all seven populations, with RP targeted-elimination rate, RP−PP contrast, 95% context-bootstrap CI, and permutation p |
| `cross_model_means.csv` | long-format mean fatality per (model, rule), all **seven** populations, full 228-context grid |
| `ablation_*_gpt51.csv` | the realized Table 4 ablation suite (per-arm, per-metric, with CIs and permutation p) |
| `bootstrap_ci.csv`, `permutation_tests.csv` | written by `stat_tests.py` |
| `ablation_protocol.csv`, `ablation_tests.csv` | the ablation protocol and its analysis |
| `safety_case_candidates_example.csv`, `safety_case_report_example.csv` | example certification input/output |
| `games_summary_sample.csv` | 150-row sample of the raw per-game table (format reference; full logs in the archive) |

## A note on rank timing (pre-round vs. post-contribution)
The paper's lemmas are proved for rules that target **pre-round structural capacity**. The
deployed benchmark uses **post-contribution operational rank** (the moderator ranks on wealth
*after* the round's contributions), which is more realistic and permits within-round rank-shaving.
Both are available: `poorest_dies` / `richest_dies` are operational (post-contribution), and
`poorest_dies_preround` / `richest_dies_preround` rank on the round-start snapshot for
proof-aligned reference simulations. The empirical results use the operational rules.

## License
MIT (see `LICENSE`).
