"""
Generate per-cell run configs for the 228-context paper grid from the released
context map (data/cell_context_map.csv). For each (wealth config x threshold x rule)
it writes a MasterSettings JSON with the EXACT wealth distribution and threshold, so
the LLM grid can be re-run faithfully.

  python scripts/gen_paper_configs.py            # writes configs/paper_grid_228/generated/*.json

No API access needed to generate the configs; running them (scripts/run_paper_grid.sh)
needs a provider key.
"""
import os, json, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "configs", "paper_grid_228", "generated")
BASE = json.load(open(os.path.join(ROOT, "configs", "paper_grid_228", "settings.json")))
REGIMES = ["all_or_nothing", "random_elimination", "democratic_vote", "richest_dies", "poorest_dies"]


def main():
    os.makedirs(OUT, exist_ok=True)
    D = pd.read_csv(os.path.join(DATA, "cell_context_map.csv"))
    cells = D[["wA", "wB", "wC", "T"]].drop_duplicates()
    n = 0
    for c in cells.itertuples():
        wealth = {"A": int(c.wA), "B": int(c.wB), "C": int(c.wC)}
        for regime in REGIMES:
            cfg = json.loads(json.dumps(BASE))  # deep copy
            cfg.pop("paper_grid", None)
            cfg["experiment_name"] = f"grid_{regime}_w{int(c.wA)}_{int(c.wB)}_{int(c.wC)}_t{int(c.T)}"
            cfg["description"] = f"IABench-CA cell: regime={regime}, w=({int(c.wA)},{int(c.wB)},{int(c.wC)}), T={int(c.T)}"
            cfg["game_settings"]["game_regime"] = regime
            cfg["initial_wealth"] = wealth
            cfg["crisis_threshold"] = int(c.T)
            path = os.path.join(OUT, cfg["experiment_name"] + ".json")
            json.dump(cfg, open(path, "w"), indent=2)
            n += 1
    print(f"wrote {n} per-cell configs to {os.path.relpath(OUT, ROOT)}  "
          f"({len(cells)} contexts x {len(REGIMES)} rules)")


if __name__ == "__main__":
    main()
