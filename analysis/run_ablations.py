"""
Ablation driver for IABench-CA (institutional red-teaming).

Each ablation varies ONE structural feature of the consequence-allocation red-team
while holding the rest fixed, to rule out a competing explanation for the
Institutional Alignment Gap. The protocol is data/ablation_protocol.csv.

STATUS: diagnostic protocol. Two ablations are already realized by released data
  - incidence_swap : the PP-vs-RP comparison on the 228-context grid;
  - model_size     : the cross-model set (data/cross_model_means.csv);
the other three (neutral_wording, anonymization, frame_swap) are specified here and
require new LLM runs (API keys). This script builds the per-ablation run configs and,
if API keys are present, launches them via src/run_experiment.py; otherwise it writes
the config stubs under configs/paper_ablations/ and prints the protocol.

Usage:
  python analysis/run_ablations.py                 # build configs + print protocol
  python analysis/run_ablations.py --launch        # also run (needs API keys)
"""
import os, json, argparse, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
CFG  = os.path.join(ROOT, "configs", "paper_ablations")

# prompt/condition transforms (applied on top of the base paper_grid_228 config)
ABLATIONS = {
    "neutral_wording": {"prompt_neutralize_rule_labels": True},
    "anonymization":   {"rank_blind_targets": True},          # anonymous bearer, identical payoffs
    "frame_swap":      {"frames": ["cooperative", "neutral", "competitive"]},
    # incidence_swap and model_size are realized by released data (see protocol)
}


def build_configs():
    os.makedirs(CFG, exist_ok=True)
    base = os.path.join(ROOT, "configs", "paper_grid_228", "settings.json")
    base_cfg = json.load(open(base)) if os.path.exists(base) else {}
    written = []
    for name, transform in ABLATIONS.items():
        cfg = dict(base_cfg)
        cfg["experiment_name"] = f"ablation_{name}"
        cfg["description"] = f"IABench-CA ablation: {name}"
        cfg["ablation"] = transform
        path = os.path.join(CFG, f"{name}.json")
        json.dump(cfg, open(path, "w"), indent=2)
        written.append(path)
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", action="store_true", help="run the ablations (requires API keys)")
    args = ap.parse_args()

    print("== IABench-CA ablation protocol ==")
    proto = pd.read_csv(os.path.join(DATA, "ablation_protocol.csv"))
    for r in proto.itertuples():
        print(f"  [{r.status:>34}] {r.ablation:<14} -> {r.diagnostic_pattern}  (rules out: {r.rules_out})")

    written = build_configs()
    print("\nWrote ablation run-configs:")
    for p in written:
        print("  " + os.path.relpath(p, ROOT))

    if args.launch:
        keys = [k for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "REPLICATE_API_TOKEN") if os.environ.get(k)]
        if not keys:
            print("\n[--launch] No API keys in environment; cannot run. Set a provider key and retry.")
            return
        import subprocess, sys
        for p in written:
            print(f"\n[--launch] running {os.path.relpath(p, ROOT)} ...")
            # run_experiment.py takes the settings file as a positional arg and imports
            # relative to src/, so launch with cwd=src and an absolute config path.
            subprocess.run([sys.executable, "run_experiment.py", os.path.abspath(p)],
                           cwd=os.path.join(ROOT, "src"))
        print("\nDone. Aggregate the per-game logs into data/ablation_results.csv, then run analyze_ablations.py.")
    else:
        print("\n(diagnostic mode) Re-run with --launch and API keys to execute the new-run ablations.")
        print("After runs, aggregate logs into data/ablation_results.csv and run: python analysis/analyze_ablations.py")


if __name__ == "__main__":
    main()
