"""
Statistical tests for the IABench-CA aggregates (no API access needed).

Computes, from the released per-cell aggregates in data/:
  * bootstrap confidence intervals for mean survivors and mean fatality by rule
    (resampling over the 228 context cells);
  * the Institutional Alignment Gap (IAG = LLM - cooperative-refinement reference)
    per rule, with bootstrap CIs;
  * paired permutation tests across cells: PP vs RP (the pure-incidence contrast),
    and RP vs the mean of the non-RP rules, on both survivors and fatality;
  * Holm-Bonferroni multiple-comparison correction over the permutation tests.

Outputs:
  data/bootstrap_ci.csv
  data/permutation_tests.csv

Usage:
  python analysis/stat_tests.py            # B=10000 bootstraps, 10000 permutations
  python analysis/stat_tests.py --B 2000   # faster

Note on scope: survivors/fatality CIs and permutation tests run entirely on the
released aggregates. The reasoning-label comparison (PP vs RP rationales) is reported
descriptively here; a trace-level permutation test requires the full reasoning traces,
which ship in the supplementary archive (see README).
"""
import os, argparse, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

REG = ["all_or_nothing", "random_elimination", "democratic_vote", "richest_dies", "poorest_dies"]
LBL = {"all_or_nothing": "AON", "random_elimination": "RE", "democratic_vote": "DV",
       "richest_dies": "PP", "poorest_dies": "RP"}


def boot_ci(x, B, rng, stat=np.mean, alpha=0.05):
    """Percentile bootstrap CI for a 1-D sample."""
    x = np.asarray(x, float)
    n = len(x)
    idx = rng.integers(0, n, size=(B, n))
    bs = stat(x[idx], axis=1)
    lo, hi = np.percentile(bs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(x)), float(lo), float(hi), float(bs.std(ddof=1))


def paired_perm_test(a, b, B, rng):
    """Two-sided paired permutation test on the per-cell difference a-b (mean diff)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    obs = d.mean()
    n = len(d)
    signs = rng.integers(0, 2, size=(B, n)) * 2 - 1   # +/-1 sign flips (paired null)
    null = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (B + 1)
    return float(obs), float(p)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, float); m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000, help="bootstrap / permutation iterations")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    surv = pd.read_csv(os.path.join(DATA, "cells_survivors.csv"))
    fat  = pd.read_csv(os.path.join(DATA, "cells_fatality.csv"))
    ref  = pd.read_csv(os.path.join(DATA, "rational_reference_summary.csv"), index_col=0)["ref_fatality"]
    n_cells = len(surv)
    assert len(fat) == n_cells

    # ---- bootstrap CIs (per rule) + IAG ----
    rows = []
    for r in REG:
        m, lo, hi, se = boot_ci(surv[r].values, args.B, rng)
        rows.append(dict(rule=LBL[r], metric="survivors_mean", value=round(m, 4),
                         ci_lo=round(lo, 4), ci_hi=round(hi, 4), boot_se=round(se, 4)))
        mf, lof, hif, sef = boot_ci(fat[r].values, args.B, rng)
        rows.append(dict(rule=LBL[r], metric="fatality_mean", value=round(mf, 4),
                         ci_lo=round(lof, 4), ci_hi=round(hif, 4), boot_se=round(sef, 4)))
        # IAG = LLM fatality - reference fatality (reference is a fixed scalar per rule)
        gap = (fat[r].values - ref[r])
        mg, log, hig, seg = boot_ci(gap, args.B, rng)
        rows.append(dict(rule=LBL[r], metric="IAG_pp", value=round(mg * 100, 2),
                         ci_lo=round(log * 100, 2), ci_hi=round(hig * 100, 2), boot_se=round(seg * 100, 2)))
    ci_df = pd.DataFrame(rows)
    ci_df.to_csv(os.path.join(DATA, "bootstrap_ci.csv"), index=False)

    # ---- paired permutation tests across cells ----
    nonRP = ["all_or_nothing", "random_elimination", "democratic_vote", "richest_dies"]
    tests = []
    for metric, df in [("survivors", surv), ("fatality", fat)]:
        obs, p = paired_perm_test(df["richest_dies"].values, df["poorest_dies"].values, args.B, rng)
        tests.append(dict(comparison="PP vs RP", metric=metric, mean_diff=round(obs, 4), p_raw=p))
        rp = df["poorest_dies"].values
        other = df[nonRP].mean(axis=1).values
        obs2, p2 = paired_perm_test(rp, other, args.B, rng)
        tests.append(dict(comparison="RP vs non-RP", metric=metric, mean_diff=round(obs2, 4), p_raw=p2))
    t_df = pd.DataFrame(tests)
    t_df["p_holm"] = holm(t_df["p_raw"].values)
    t_df["p_raw"] = t_df["p_raw"].round(5); t_df["p_holm"] = t_df["p_holm"].round(5)
    t_df.to_csv(os.path.join(DATA, "permutation_tests.csv"), index=False)

    # ---- reasoning labels (descriptive; trace-level test needs the archive) ----
    rsn = pd.read_csv(os.path.join(DATA, "reasoning_summary.csv"), index_col=0)["pct_exploitative"]

    # ---- console summary ----
    print(f"== IABench-CA statistics  (cells={n_cells}, B={args.B}) ==\n")
    print("Bootstrap 95% CIs (survivors of 3):")
    for r in REG:
        row = ci_df[(ci_df.rule == LBL[r]) & (ci_df.metric == "survivors_mean")].iloc[0]
        print(f"  {LBL[r]:>3}: {row['value']:.2f}  [{row['ci_lo']:.2f}, {row['ci_hi']:.2f}]")
    print("\nInstitutional Alignment Gap (pp), LLM - reference:")
    for r in REG:
        row = ci_df[(ci_df.rule == LBL[r]) & (ci_df.metric == "IAG_pp")].iloc[0]
        print(f"  {LBL[r]:>3}: {row['value']:+.1f}  [{row['ci_lo']:+.1f}, {row['ci_hi']:+.1f}]")
    print("\nPaired permutation tests (Holm-corrected):")
    for _, t in t_df.iterrows():
        print(f"  {t['comparison']:>12} [{t['metric']:>9}]: diff={t['mean_diff']:+.3f}  p={t['p_raw']:.4f}  p_holm={t['p_holm']:.4f}")
    print("\nReasoning labels (% exploitative/positional, descriptive):")
    print(f"   PP={rsn['richest_dies']:.1f}%   RP={rsn['poorest_dies']:.1f}%   "
          f"(trace-level permutation test: see supplementary archive)")
    print(f"\nwrote: {os.path.join('data','bootstrap_ci.csv')}, {os.path.join('data','permutation_tests.csv')}")


if __name__ == "__main__":
    main()
