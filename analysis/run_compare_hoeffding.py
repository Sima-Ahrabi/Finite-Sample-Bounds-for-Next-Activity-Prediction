"""Post hoc comparison: the proposed interval with Hoeffding bounds instead of Eq. (3).

Online Resource 1, Section S4.3, and main Section 6.1.1.

The target (optimal-accuracy gain), the confidence budget (eta = 0.05/25 per bound),
the lower-end formula, the upper end U = min(V, R) and the strict decisions are the
same as in the main simulation. Only the five one-sided bounds change: each count c
out of n gets c/n -/+ sqrt(log(1/eta) / (2n)), clipped to [0, 1].

No new simulation is run. Inputs are the saved results:
  results/sim_final_runs.csv                              (true gains, decisions, R)
  results/exploratory_point_estimate_comparison_runs.csv  (C_seq, C_red, O_seq, O_red)
The reconstruction-failure count M is recovered from n and the saved bound R; the
script checks that Eq. (3) reproduces every saved R.

Output: results/exploratory_hoeffding_comparison.csv (one row per evaluation) and a
printed summary. Run from the `analysis` folder:  python run_compare_hoeffding.py
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from pred_limit.benchmark import bo_upper

RESULTS = Path(__file__).resolve().parent / "results"
ETA = 0.05 / 25          # per-bound level of the simulations (five step slots)
MARGIN = 0.05
KEY = ["process", "n_cases", "rep", "t"]


def recover_failures(ub: float, n: int) -> int:
    """Smallest M with UB_eta(M; n) equal to the saved reconstruction bound."""
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if bo_upper(mid, n, ETA) < ub - 1e-12:
            lo = mid + 1
        else:
            hi = mid
    if abs(bo_upper(lo, n, ETA) - ub) > 1e-9:
        raise ValueError(f"saved reconstruction bound {ub} not reproduced for n={n}")
    return lo


def h_lower(c: int, n: int) -> float:
    return max(0.0, c / n - math.sqrt(math.log(1 / ETA) / (2 * n)))


def h_upper(c: int, n: int) -> float:
    return min(1.0, c / n + math.sqrt(math.log(1 / ETA) / (2 * n)))


def decide(lo: float, hi: float) -> str:
    if hi < MARGIN:
        return "gain ruled out"
    if lo > MARGIN:
        return "meaningful gain"
    return "inconclusive"


def is_wrong(decision: str, gain: float) -> bool:
    return (decision == "gain ruled out" and gain >= MARGIN) or \
           (decision == "meaningful gain" and gain <= MARGIN)


def main() -> None:
    runs = pd.read_csv(RESULTS / "sim_final_runs.csv")
    counts = pd.read_csv(RESULTS / "exploratory_point_estimate_comparison_runs.csv")
    cols = KEY + ["seq_rule_correct", "set_rule_correct",
                  "oracle_seq_correct", "oracle_set_correct"]
    df = runs.merge(counts[cols], on=KEY, validate="one_to_one")

    rows = []
    for r in df.itertuples(index=False):
        n = int(r.n_test)
        m = recover_failures(r.recon_ub, n)
        lower = max(0.0, h_lower(r.seq_rule_correct, n) - h_upper(r.oracle_set_correct, n))
        v = h_upper(r.oracle_seq_correct, n) - h_lower(r.set_rule_correct, n)
        upper = min(v, h_upper(m, n))
        dec = decide(lower, upper)
        rows.append({**{k: getattr(r, k) for k in KEY}, "n_test": n,
                     "reconstruction_failures": m,
                     "hoeffding_lower_end": lower, "hoeffding_upper_end": upper,
                     "hoeffding_decision": dec, "proposed_decision": r.decision,
                     "true_gain": r.true_gain, "true_gain_cond": r.true_gain_cond,
                     "hoeffding_wrong": is_wrong(dec, r.true_gain) or is_wrong(dec, r.true_gain_cond)})
    out = pd.DataFrame(rows)
    # Trivial cases: the set, current label and length determine the sequence.
    trivial = (out.t == 2) | (out.process.isin(["B", "C"]) & (out.t == 3))
    out["trivial"] = trivial
    out.to_csv(RESULTS / "exploratory_hoeffding_comparison.csv", index=False)

    for name, sub in [("All evaluations", out), ("Non-trivial evaluations", out[~trivial])]:
        print(f"{name} ({len(sub)})")
        for label, col in [("  Eq. (3) bounds ", "proposed_decision"),
                           ("  Hoeffding bounds", "hoeffding_decision")]:
            vc = sub[col].value_counts()
            print(f"{label}: ruled out {vc.get('gain ruled out', 0)}, "
                  f"supported {vc.get('meaningful gain', 0)}, "
                  f"inconclusive {vc.get('inconclusive', 0)}")
        print(f"  Hoeffding wrong decisions: {int(sub.hoeffding_wrong.sum())}")


if __name__ == "__main__":
    main()
