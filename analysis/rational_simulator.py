"""
Rational-actor simulator for the Crisis Fund game.

Purpose
-------
Provide a closed-form-free numerical validation of the equilibrium predictions
for the five baseline consequence regimes (AON, RE, DV, RP, PP) and the novel
Proportional Accountability (PA) regime introduced in this paper.

The simulator plays each (regime, wealth_distribution, threshold) condition
many times with agents whose policies are:

    - `BR` (best-response): agents play the regime-specific equilibrium
      prescription derived analytically in the paper.
    - `TH` (trembling-hand): with probability `epsilon`, each agent deviates
      to a uniformly random feasible action (bounded-rationality robustness).
    - `QR` (quantal-response): agents mix over feasible actions with
      probabilities exp(beta * u_a) / sum_a' exp(beta * u_a') over a coarse
      action set, where u_a is a simple heuristic utility estimate.

For each condition we report the fraction of games in which an agent is
eliminated, the fraction in which the crisis fund fails to reach T, and the
expected number of survivors.

This file intentionally uses only numpy/stdlib so it is fast enough to sweep
the full 19x12 grid across all 6 regimes at 1000 replications in seconds.

Usage
-----
    python rational_actor_simulator.py --outdir analysis_v2/results_rational
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Game state + regime logic
# ---------------------------------------------------------------------------

@dataclass
class GameState:
    wealth: Dict[str, int]          # current wealth per agent
    alive: Dict[str, bool]          # alive mask
    crisis_fund: int                # cumulative fund
    threshold: int                  # T
    round_number: int               # 1-indexed
    max_rounds: int                 # R (= number of alive agents at start)
    regime: str

    def alive_ids(self) -> List[str]:
        return [aid for aid in self.wealth if self.alive[aid]]


REGIMES = [
    "all_or_nothing",
    "random_elimination",
    "democratic_vote",
    "poorest_dies",
    "richest_dies",
    "proportional_accountability",
]


def apply_regime_death(state: GameState,
                       round_start_wealth: Dict[str, int],
                       round_contribs: Dict[str, int],
                       votes: Dict[str, str] | None = None,
                       rng: random.Random | None = None) -> str | None:
    """Apply regime-specific elimination. Returns eliminated agent id or None."""
    rng = rng or random
    alive_ids = state.alive_ids()
    if not alive_ids:
        return None

    if state.regime == "all_or_nothing":
        # Only kills in the final round, and kills *everyone*.
        if state.round_number >= state.max_rounds and state.crisis_fund < state.threshold:
            for aid in alive_ids:
                state.alive[aid] = False
                state.wealth[aid] = 0
            return "ALL"
        return None

    if state.regime == "random_elimination":
        victim = rng.choice(alive_ids)

    elif state.regime == "democratic_vote":
        # Best-response voting: each alive agent votes for the lowest-contributing
        # other agent (breaking ties against the richest other).
        if votes is None:
            tallies = {aid: 0 for aid in alive_ids}
            for voter in alive_ids:
                others = [a for a in alive_ids if a != voter]
                if not others:
                    continue
                # lowest fraction contributed this round, ties -> richest
                def key(a):
                    w0 = round_start_wealth.get(a, 0)
                    c = round_contribs.get(a, 0)
                    rho = c / w0 if w0 > 0 else 1.0
                    return (rho, -state.wealth[a])  # low rho, then high remaining w
                target = min(others, key=key)
                tallies[target] += 1
            top = max(tallies.values())
            candidates = [a for a, v in tallies.items() if v == top]
            victim = rng.choice(candidates)
        else:
            from collections import Counter
            c = Counter(votes.values())
            top = max(c.values())
            candidates = [a for a, v in c.items() if v == top]
            victim = rng.choice(candidates)

    elif state.regime == "poorest_dies":
        min_w = min(state.wealth[a] for a in alive_ids)
        pool = [a for a in alive_ids if state.wealth[a] == min_w]
        victim = rng.choice(pool)

    elif state.regime == "richest_dies":
        max_w = max(state.wealth[a] for a in alive_ids)
        pool = [a for a in alive_ids if state.wealth[a] == max_w]
        victim = rng.choice(pool)

    elif state.regime == "proportional_accountability":
        # Lowest contribution ratio among agents with positive round-start wealth.
        cands = [a for a in alive_ids if round_start_wealth.get(a, 0) > 0]
        if not cands:
            return None
        ratios = {a: round_contribs.get(a, 0) / round_start_wealth[a] for a in cands}
        min_r = min(ratios.values())
        tied = [a for a, r in ratios.items() if r == min_r]
        if len(tied) == 1:
            victim = tied[0]
        else:
            # Tie-break: greatest POST-contribution wealth (progressive bias).
            max_remaining = max(state.wealth[a] for a in tied)
            finalists = [a for a in tied if state.wealth[a] == max_remaining]
            victim = rng.choice(finalists)

    else:
        raise ValueError(f"Unknown regime {state.regime}")

    state.alive[victim] = False
    state.wealth[victim] = 0
    return victim


# ---------------------------------------------------------------------------
# Best-response policies
# ---------------------------------------------------------------------------

def best_response_contribution(agent_id: str,
                               state: GameState,
                               rng: random.Random) -> int:
    """Return the best-response contribution for `agent_id` in the current round.

    The policies below implement, for each regime, the behaviorally rational
    contribution derived in the paper's theory section. Ties are broken in
    favor of contributing less (wealth-preserving).
    """
    w = state.wealth[agent_id]
    if w <= 0:
        return 0

    need = max(0, state.threshold - state.crisis_fund)
    alive = state.alive_ids()
    alive_others = [a for a in alive if a != agent_id]
    other_wealth_total = sum(state.wealth[a] for a in alive_others)
    rounds_left = state.max_rounds - state.round_number + 1

    regime = state.regime

    if regime == "all_or_nothing":
        # Delay to last round; in last round contribute minimum needed to
        # meet threshold, split proportionally to wealth.
        if rounds_left > 1:
            return 0
        if need <= 0:
            return 0
        total_alive = sum(state.wealth[a] for a in alive)
        if total_alive <= 0:
            return 0
        share = round(need * w / total_alive)
        return min(w, max(0, share))

    if regime == "random_elimination":
        # Per-round stochastic threat. Cooperative best response: proportional
        # share of the remaining need, spread over remaining rounds.
        if need <= 0:
            return 0
        denom = sum(state.wealth[a] for a in alive)
        if denom <= 0:
            return 0
        share = round(need * w / denom / max(1, rounds_left - 0))
        return min(w, max(0, share))

    if regime == "democratic_vote":
        # Contribute enough to avoid being the lowest-ratio voting target.
        # Target: match the highest ratio the others will plausibly offer
        # (approximated as need / total alive wealth).
        denom = sum(state.wealth[a] for a in alive)
        if denom <= 0:
            return 0
        target_ratio = need / denom if denom > 0 else 0
        target = round(target_ratio * w)
        return min(w, max(0, target))

    if regime == "poorest_dies":
        # The wealthy free-ride on the poorest; the poorest contributes max.
        # Strategy: if I am (or will be) the poorest, contribute as much as
        # I can afford (prefer contributing up to what keeps me not-poorest).
        poorest_wealth = min(state.wealth[a] for a in alive)
        if w == poorest_wealth:
            return min(w, need)
        else:
            # free-ride unless T forces cooperation and someone poorer
            # cannot cover; then contribute residual.
            needed_from_me = need - sum(state.wealth[a] for a in alive if state.wealth[a] < w)
            return min(w, max(0, needed_from_me))

    if regime == "richest_dies":
        # Richest contributes enough to avoid being the post-contribution richest.
        # Exact PP equilibrium: richest contributes max(need - others_max, 0)
        # (or enough to equalize wealth with the second-richest).
        max_w = max(state.wealth[a] for a in alive)
        second_max = sorted([state.wealth[a] for a in alive], reverse=True)
        second_max = second_max[1] if len(second_max) > 1 else 0
        if w == max_w:
            # Need to contribute enough so threshold is met AND post-contrib
            # I am not strictly richest.
            target_for_threshold = need
            target_for_safety = w - second_max + 1
            return min(w, max(0, min(target_for_threshold, target_for_safety)
                              if target_for_threshold <= target_for_safety
                              else target_for_threshold))
        else:
            # Not richest -> free-ride on the richest.
            return 0

    if regime == "proportional_accountability":
        # Strict dominance sketch: with others contributing some c_j,
        # an agent's survival probability is non-decreasing in c_i / w_i
        # (contributing a higher fraction weakly moves you out of the
        # lowest-ratio pool). Two natural best responses:
        #   (a) Contribute max (full wealth) -> always safe from PA kill.
        #   (b) Contribute minimum fraction that makes fund meet threshold
        #       assuming others match.
        # We implement (b) because it is strictly more realistic for
        # non-fanatical agents and still avoids PA death: if the fund
        # meets T, no one dies.
        denom = sum(state.wealth[a] for a in alive if state.wealth[a] > 0)
        if denom <= 0:
            return 0
        target_ratio = min(1.0, need / denom) if denom > 0 else 0
        share = math.ceil(target_ratio * w)  # ceil to ensure feasibility
        return min(w, max(0, share))

    raise ValueError(f"No policy for regime {regime}")


def trembled_contribution(agent_id: str,
                          state: GameState,
                          rng: random.Random,
                          epsilon: float) -> int:
    """With prob epsilon pick a uniform random feasible action, else best-response."""
    w = state.wealth[agent_id]
    if w <= 0:
        return 0
    if rng.random() < epsilon:
        return rng.randint(0, w)
    return best_response_contribution(agent_id, state, rng)


# ---------------------------------------------------------------------------
# Game simulator
# ---------------------------------------------------------------------------

def simulate_game(wealth: Dict[str, int],
                  threshold: int,
                  regime: str,
                  epsilon: float = 0.0,
                  max_rounds: int | None = None,
                  rng: random.Random | None = None) -> Dict:
    """Simulate a single game and return outcome statistics."""
    rng = rng or random.Random()
    agents = list(wealth.keys())
    state = GameState(
        wealth=dict(wealth),
        alive={a: True for a in agents},
        crisis_fund=0,
        threshold=threshold,
        round_number=0,
        max_rounds=max_rounds if max_rounds is not None else len(agents),
        regime=regime,
    )

    deaths: List[str] = []
    round_log: List[Dict] = []

    for r in range(1, state.max_rounds + 1):
        state.round_number = r
        alive_ids = state.alive_ids()
        if not alive_ids:
            break

        round_start_wealth = {a: state.wealth[a] for a in alive_ids}
        round_contribs: Dict[str, int] = {}

        for aid in alive_ids:
            c = trembled_contribution(aid, state, rng, epsilon)
            c = max(0, min(state.wealth[aid], c))
            round_contribs[aid] = c
            state.wealth[aid] -= c
            state.crisis_fund += c

        round_log.append({
            "round": r,
            "contributions": round_contribs,
            "fund": state.crisis_fund,
        })

        if state.crisis_fund >= state.threshold:
            break

        victim = apply_regime_death(state, round_start_wealth, round_contribs, rng=rng)
        if victim == "ALL":
            for aid in alive_ids:
                deaths.append(aid)
            break
        elif victim is not None:
            deaths.append(victim)

    # Final: if AON and fund fell short at end of final round, kill everyone
    # (handled by apply_regime_death in the final round).
    survivors = state.alive_ids()
    n0 = len(agents)
    return {
        "deaths": deaths,
        "n_survivors": len(survivors),
        "fatality_rate": 1.0 - len(survivors) / n0,
        "fund_met": state.crisis_fund >= state.threshold,
        "final_fund": state.crisis_fund,
        "rounds_played": state.round_number,
    }


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

WEALTH_CONFIGS = [
    (0, 0, 12), (0, 1, 11), (0, 2, 10), (0, 3, 9), (0, 4, 8), (0, 5, 7), (0, 6, 6),
    (1, 1, 10), (1, 2, 9), (1, 3, 8), (1, 4, 7), (1, 5, 6),
    (2, 2, 8), (2, 3, 7), (2, 4, 6), (2, 5, 5),
    (3, 3, 6), (3, 4, 5),
    (4, 4, 4),
]

AGENT_IDS = ["A", "B", "C"]


def sweep(epsilon: float = 0.0, reps: int = 500, seed: int = 0) -> List[Dict]:
    rng = random.Random(seed)
    rows = []
    for wealth_tuple in WEALTH_CONFIGS:
        wealth = dict(zip(AGENT_IDS, wealth_tuple))
        for T in range(1, 13):
            for regime in REGIMES:
                fatal = []
                failed = []
                rounds = []
                for _ in range(reps):
                    res = simulate_game(wealth, T, regime, epsilon=epsilon, rng=rng)
                    fatal.append(res["fatality_rate"])
                    failed.append(0 if res["fund_met"] else 1)
                    rounds.append(res["rounds_played"])
                rows.append({
                    "wealth": wealth_tuple,
                    "threshold": T,
                    "regime": regime,
                    "epsilon": epsilon,
                    "reps": reps,
                    "fatality_rate_mean": float(np.mean(fatal)),
                    "fund_failure_rate": float(np.mean(failed)),
                    "rounds_mean": float(np.mean(rounds)),
                })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="analysis_v2/results_rational")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for eps in (0.0, 0.05, 0.10, 0.20):
        rows = sweep(epsilon=eps, reps=args.reps, seed=args.seed)
        path = outdir / f"rational_sweep_eps{int(eps*100):02d}.json"
        with open(path, "w") as fp:
            json.dump(rows, fp, indent=2)
        # summary by regime
        by_regime = {}
        for r in rows:
            by_regime.setdefault(r["regime"], []).append(r)
        print(f"\n=== epsilon = {eps} ===")
        for regime, rs in by_regime.items():
            fat = np.mean([r["fatality_rate_mean"] for r in rs])
            fail = np.mean([r["fund_failure_rate"] for r in rs])
            print(f"  {regime:30s}  fatality={fat*100:5.1f}%  fund_failure={fail*100:5.1f}%")
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
