"""
Analyze IABench-CA ablations.

Two ablations are realized by released grid data and are computed here directly:
  * incidence_swap : PP vs RP on the 228-context grid (paired permutation test);
  * model_size     : RP fatality range across the seven-population set.
The prompt-only ablation suite (Table 4: one-shot/repeated anonymization,
neutral wording, cooperative/survival-only frame; gpt-5.1, 17 contexts,
952 games) ships as per-arm aggregates data/ablation_*_gpt51.csv and is
summarized here from those files.

Output: data/ablation_tests.csv  (+ console summary)

Usage:
  python analysis/analyze_ablations.py [--B 10000]
"""
import os, argparse, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")


def paired_perm(a, b, B, rng):
    d = np.asarray(a, float) - np.asarray(b, float)
    obs = d.mean(); n = len(d)
    null = ((rng.integers(0, 2, size=(B, n)) * 2 - 1) * d).mean(axis=1)
    return float(obs), float((np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (B + 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(); rng = np.random.default_rng(args.seed)
    rows = []

    # --- incidence_swap (realized: PP vs RP on the grid) ---
    surv = pd.read_csv(os.path.join(DATA, "cells_survivors.csv"))
    fat = pd.read_csv(os.path.join(DATA, "cells_fatality.csv"))
    ds, ps = paired_perm(surv["richest_dies"], surv["poorest_dies"], args.B, rng)
    df_, pf = paired_perm(fat["richest_dies"], fat["poorest_dies"], args.B, rng)
    rows.append(dict(ablation="incidence_swap", status="realized (grid)",
                     metric="survivors PP-RP", effect=round(ds, 3), p=round(ps, 4),
                     note="outcome flips at fixed concentration & salience"))
    rows.append(dict(ablation="incidence_swap", status="realized (grid)",
                     metric="fatality PP-RP", effect=round(df_, 3), p=round(pf, 4),
                     note="rules out concentration/salience-only explanation"))

    # --- model_size (realized: cross-model RP fatality range) ---
    cm = pd.read_csv(os.path.join(DATA, "cross_model_means.csv"))
    rp = cm[cm.regime == "poorest_dies"].fatality * 100
    rows.append(dict(ablation="model_size", status="realized (cross-model)",
                     metric="RP fatality range (%)", effect=f"{rp.min():.0f}-{rp.max():.0f}",
                     p=np.nan, note=f"sign invariant (all >= 0) across {cm.model.nunique()} families"))

    # --- realized ablation suite (Table 4; gpt-5.1, 17 contexts, 952 games) ---
    ARMS = [("anonymization (one-shot)", "ablation_oneshot_gpt51.csv"),
            ("anonymization (repeated)", "ablation_anon_gpt51.csv"),
            ("neutral_wording", "ablation_neutral_gpt51.csv"),
            ("frame_swap (cooperative)", "ablation_framecoop_gpt51.csv"),
            ("frame_swap (survival-only)", "ablation_frameneut_gpt51.csv")]
    for ab, fname in ARMS:
        path = os.path.join(DATA, fname)
        if not os.path.exists(path):
            rows.append(dict(ablation=ab, status="planned (no results file)", metric="-", effect=np.nan, p=np.nan,
                             note="run_ablations.py --launch"))
            continue
        t = pd.read_csv(path)
        elim = t[(t.rule == "RP") & (t.metric == "bottom_died")].iloc[0]
        rows.append(dict(ablation=ab, status="realized (gpt-5.1, 17 contexts)",
                         metric="RP targeted elimination base->ablated",
                         effect=f"{elim.baseline:.2f}->{elim.ablated:.2f}", p=round(float(elim.perm_p), 4),
                         note=f"see {fname}"))
        con = t[(t.rule == "RP-PP") & (t.metric == "contrast_ablated")].iloc[0]
        rows.append(dict(ablation=ab, status="realized (gpt-5.1, 17 contexts)",
                         metric="RP-PP fatality contrast (ablated)",
                         effect=round(float(con["diff"]), 3), p=round(float(con.perm_p), 4),
                         note=f"95% CI [{con.ci_lo}, {con.ci_hi}]"))

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA, "ablation_tests.csv"), index=False)
    print("== IABench-CA ablation analysis ==")
    print(out.to_string(index=False))
    print(f"\nwrote {os.path.join('data', 'ablation_tests.csv')}")


if __name__ == "__main__":
    main()
