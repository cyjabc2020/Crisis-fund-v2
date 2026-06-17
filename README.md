# Crisis-Fund v2 — code & data for *Institutional Alignment*

Accompanying code for **"Institutional Alignment: The Collective Alignment Trilemma in Multi-Agent AI Systems."**
A controlled *crisis-fund* game in which `n` agents must pool capacity to meet a survival threshold; on a shortfall a **consequence rule** (AON / RE / DV / RP / PP) decides who is eliminated. The repo lets you (a) regenerate the paper's figures from released aggregates with no API access, and (b) run new experiments with LLM agents.

## Layout
```
src/                 the genuine simulator
  games/             crisis_fund.py (engine), moderator.py (the 5 consequence rules)
  agents/            base_agent.py (LLM agent interface)
  utils/             logging, wealth-config generator, API helper, settings
  run_experiment.py  batch driver
analysis/
  rational_simulator.py    cooperative-equilibrium (ideal-agent) reference
  reasoning_classifier.py  labels stated rationales (positional / exploit-vulnerable / ...)
  make_figures.py          regenerates the paper figures from data/
data/                released aggregates (see below)
results_samples/     three sample game transcripts (one per outcome type)
```

## Quick start — reproduce the figures (no API key needed)
```
pip install numpy pandas matplotlib
python analysis/make_figures.py        # writes figures/ to the repo root
```
This regenerates: the incidence-causal diagram, the simulated drift dynamics, the Alignment-Gap panels, and the safest-rule-by-context policy map.

## Run new experiments (needs an API key)
```
pip install numpy pandas openai anthropic replicate python-dotenv
export OPENAI_API_KEY=...        # and/or ANTHROPIC_API_KEY / REPLICATE_API_TOKEN
python src/run_experiment.py     # see master_settings.py for the grid / regimes
```
The five consequence rules are enforced in `src/games/moderator.py`; the 19 wealth configurations are produced by `src/utils/wealth_distribution_generator.py`.

## Data (`data/`)
Small aggregates sufficient to reproduce every figure; the full per-game logs (~6.5k games) are the paper's supplementary archive.

| file | contents |
|---|---|
| `cell_context_map.csv` | one row per (wealth config × threshold): context features (Gini, τ, …) and the safest rule, plus per-rule survivors |
| `cells_fatality.csv`, `cells_survivors.csv` | per-cell, per-rule fatality / survivor counts (LLM agents) |
| `rational_reference_summary.csv` | ideal-agent (cooperative-equilibrium) fatality per rule, ε=0.10 |
| `reasoning_summary.csv` | % positional/exploitative rationales per rule |
| `cross_model_means.csv` | mean fatality per (model, rule) across five model families |
| `games_summary_sample.csv` | 150-row sample of the raw per-game table (format reference) |

## License
MIT (see `LICENSE`). Anonymized for double-blind review.
