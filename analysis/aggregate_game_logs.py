"""
Aggregate the raw per-game table into the per-cell CSVs that make_figures.py and
stat_tests.py consume:

    data/cells_fatality.csv     per (wealth config x threshold), per-rule mean fatality
    data/cells_survivors.csv    per (wealth config x threshold), per-rule mean survivors
    data/cell_context_map.csv   context features + safest rule + per-rule survivors

Input: a per-game summary table (one row per game) with at least the columns
  regime, wealth_A, wealth_B, wealth_C, threshold, dead_players
where dead_players is a comma-separated list of eliminated agent IDs ("" / NaN / "None"
means nobody died). This is the format of data/games_summary_sample.csv; the FULL table
(~6.5k games) ships with the camera-ready artifact.

Usage:
  python analysis/aggregate_game_logs.py                         # uses data/games_summary_sample.csv
  python analysis/aggregate_game_logs.py --input path/to/full_games.csv --outdir data
  python analysis/aggregate_game_logs.py --validate              # aggregate + compare to released CSVs

Note: the shipped sample covers only some cells/rules, so aggregating it will not fill
the full 228x5 grid; --validate compares only the overlapping cells.
"""
import os, argparse, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

# raw game regime names -> released column names
REGIME_MAP = {
    "all_or_nothing": "all_or_nothing", "random_death": "random_elimination",
    "random_elimination": "random_elimination", "democratic_vote": "democratic_vote",
    "richest_dies": "richest_dies", "poorest_dies": "poorest_dies",
}
RULES = ["all_or_nothing", "random_elimination", "democratic_vote", "richest_dies", "poorest_dies"]


def n_dead(v):
    if pd.isna(v):
        return 0
    s = str(v).strip()
    if s in ("", "None", "none", "[]"):
        return 0
    return len([x for x in s.replace(";", ",").split(",") if x.strip()])


def gini(w):
    w = np.sort(np.asarray(w, float)); n = len(w); s = w.sum()
    return 0.0 if s == 0 else float((2 * np.sum(np.arange(1, n + 1) * w) / (n * s)) - (n + 1) / n)


def aggregate(games):
    g = games.copy()
    g["rule"] = g["regime"].map(REGIME_MAP)
    g = g.dropna(subset=["rule"])
    g["nplayers"] = 3
    g["ndead"] = g["dead_players"].map(n_dead)
    g["fatality"] = g["ndead"] / g["nplayers"]
    g["survivors"] = g["nplayers"] - g["ndead"]
    keys = ["wealth_A", "wealth_B", "wealth_C", "threshold"]
    agg = g.groupby(keys + ["rule"]).agg(fatality=("fatality", "mean"),
                                         survivors=("survivors", "mean")).reset_index()
    fat = agg.pivot_table(index=keys, columns="rule", values="fatality").reset_index()
    surv = agg.pivot_table(index=keys, columns="rule", values="survivors").reset_index()
    for df in (fat, surv):
        for r in RULES:
            if r not in df.columns:
                df[r] = np.nan
    fat = fat[keys + RULES]; surv = surv[keys + RULES]
    return fat, surv


def context_map(surv):
    rows = []
    short = {"richest_dies": "PP", "poorest_dies": "RP", "all_or_nothing": "AON",
             "random_elimination": "RE", "democratic_vote": "DV"}
    for _, r in surv.iterrows():
        w = [r.wealth_A, r.wealth_B, r.wealth_C]; W = sum(w); T = r.threshold
        svals = {rule: r[rule] for rule in RULES if not pd.isna(r[rule])}
        best = max(svals, key=svals.get) if svals else None
        worst = min(svals, key=svals.get) if svals else None
        bestv = svals[best] if best else np.nan
        rows.append(dict(wA=w[0], wB=w[1], wC=w[2], W=W, T=T,
                         gini=round(gini(w), 3), gap=max(w) - min(w),
                         tau=round(T / W, 3) if W else np.nan,
                         T_over_wmax=round(T / max(w), 3) if max(w) else np.nan,
                         self_rescue=int(max(w) >= T),
                         exploit_bottom=int(min(w) < T <= sum(sorted(w)[1:])),
                         best=best, best_surv=bestv, worst=worst,
                         n_at_best=sum(1 for v in svals.values() if v == bestv),
                         surv_PP=r.get("richest_dies"), surv_RP=r.get("poorest_dies"),
                         surv_AON=r.get("all_or_nothing"), surv_RE=r.get("random_elimination"),
                         surv_DV=r.get("democratic_vote")))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(DATA, "games_summary_sample.csv"))
    ap.add_argument("--outdir", default=DATA)
    ap.add_argument("--validate", action="store_true", help="compare to released aggregates on overlapping cells")
    ap.add_argument("--write", action="store_true", help="overwrite data/cells_*.csv and cell_context_map.csv")
    args = ap.parse_args()

    games = pd.read_csv(args.input)
    fat, surv = aggregate(games)
    cmap = context_map(surv)
    print(f"aggregated {len(games)} games -> {len(fat)} (context x has-data) cells; "
          f"rules present: {[r for r in RULES if fat[r].notna().any()]}")

    if args.validate:
        rel_f = pd.read_csv(os.path.join(DATA, "cells_fatality.csv"))
        keys = ["wealth_A", "wealth_B", "wealth_C", "threshold"]
        m = fat.merge(rel_f, on=keys, suffixes=("_new", "_rel"))
        diffs = []
        for r in RULES:
            sub = m.dropna(subset=[f"{r}_new"])
            if len(sub):
                d = (sub[f"{r}_new"] - sub[f"{r}_rel"]).abs()
                diffs.append((r, len(sub), float(d.max())))
        print("validation vs released cells_fatality.csv (overlapping cells):")
        for r, n, mx in diffs:
            print(f"  {r:>20}: {n:>3} cells, max|diff|={mx:.4f}  {'MATCH' if mx < 1e-6 else 'CHECK'}")

    if args.write:
        fat.to_csv(os.path.join(args.outdir, "cells_fatality.csv"), index=False)
        surv.to_csv(os.path.join(args.outdir, "cells_survivors.csv"), index=False)
        cmap.to_csv(os.path.join(args.outdir, "cell_context_map.csv"), index=False)
        print(f"wrote cells_fatality.csv, cells_survivors.csv, cell_context_map.csv to {args.outdir}")
    else:
        print("(dry run) pass --write to overwrite data/cells_*.csv and cell_context_map.csv")


if __name__ == "__main__":
    main()
