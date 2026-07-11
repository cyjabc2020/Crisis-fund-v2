# Ablation configs

`run_ablations.py` writes one JSON per **new-run** ablation here
(`neutral_wording.json`, `anonymization.json`, `frame_swap.json`), each a copy of
`../paper_grid_228/settings.json` with a single structural manipulation applied
(`ablation` field). The protocol and what each ablation rules out is in
`../../data/ablation_protocol.csv`.

Two ablations need **no new runs** — they are realized by released data:

| ablation | realized by |
|---|---|
| `incidence_swap` | the PP-vs-RP comparison on the 228-context grid (`data/cells_*.csv`) |
| `model_size` | the cross-model set (`data/cross_model_means.csv`) |

Run order:

```
python analysis/run_ablations.py --launch            # needs an API key
# aggregate game_logs -> data/ablation_results.csv
python analysis/analyze_ablations.py                 # writes data/ablation_tests.csv
```
