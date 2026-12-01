"""EXPLORATORY: decisions from thresholding two point estimates of the gain, in the simulation.
Not part of any pre-specified analysis.

    python run_compare_point_estimates.py        # about 2 minutes

Regenerates the same 240 simulated logs as run_sim_final.py (same seeds, 50/50 split by case,
VLMC sequence rule and set + length majority rule) and computes, for every log and step,
  fitted gap      d   = (correct by the fitted sequence rule - correct by the fitted set rule) / n
  oracle difference d_O = (empirical sequence oracle - empirical set + length oracle) / n.
Each estimate is thresholded at the five-point margin: an estimate of at least 0.05 claims a gain
("keep the full history"), a smaller estimate rules it out ("simplify"). The reference is the exact
population gain (true_gain); no true gain equals the margin in these runs. The interval's own
decision is taken from results/sim_final_runs.csv and uses its strict endpoint inequalities.

Checks before writing: the fitted gaps equal the saved `fitted_gap` values of
results/exploratory_naive_wald_comparison_runs.csv, and the recomputed interval ends equal the
saved ends in results/sim_final_runs.csv.

Writes results/exploratory_point_estimate_comparison_runs.csv and
results/exploratory_point_estimate_comparison_summary.csv.
"""
from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import run_sim_final as S
from pred_limit.benchmark import (CHAINS, REPS, Majority, bo_lower, bo_upper, oracle_successes,
                                  reconstruction_errors, successes)
from pred_limit.bounds import point_examples
from pred_limit.data import split_cases
from pred_limit.generators import BOS
from pred_limit.vlmc import VLMC

MARGIN = S.MARGIN
KEYS = ["process", "t", "n_cases", "rep"]


def outcome(estimate_claims_gain: bool, true_gain: float) -> str:
    """'correct', 'wrong_simplify' (a gain >= margin exists but is ruled out) or
    'wrong_keep' (a gain is claimed although the true gain is below the margin)."""
    if estimate_claims_gain:
        return "correct" if true_gain >= MARGIN else "wrong_keep"
    return "wrong_simplify" if true_gain >= MARGIN else "correct"


def interval_outcome(decision: str, true_gain: float) -> str:
    if decision == "inconclusive":
        return "inconclusive"
    if decision == "gain ruled out":
        return "wrong_simplify" if true_gain >= MARGIN else "correct"
    return "wrong_keep" if true_gain <= MARGIN else "correct"


def run(args):
    proc, n_cases, rep = args
    gen = S.PROCESSES[proc]()
    rng = np.random.default_rng([7, list(S.PROCESSES).index(proc), n_cases, rep])   # as run_sim_final.run
    traces = gen.sample(n_cases, rng)
    train, test = split_cases(traces, 0.5, rng)
    vlmc = VLMC().fit(train)
    seq = lambda p: vlmc.predict((BOS,) + p)
    rows = []
    for t in S.POINTS_OF[proc]:
        tr = [(i, p, y) for i, (p, y) in enumerate(point_examples(train, t))]
        te = [(i, p, y) for i, (p, y) in enumerate(point_examples(test, t))]
        n = len(te)
        set_rule = Majority(CHAINS["set_cur_len"]).fit(tr).predict
        s_seq, s_set = successes(seq, te), successes(set_rule, te)
        o_seq, o_set = oracle_successes(te, REPS["sequence"]), oracle_successes(te, REPS["set_cur_len"])
        lo = max(0.0, bo_lower(s_seq, n, S.A_RUN) - bo_upper(o_set, n, S.A_RUN))
        hi = min(bo_upper(o_seq, n, S.A_RUN) - bo_lower(s_set, n, S.A_RUN),
                 bo_upper(reconstruction_errors(tr, te, REPS["set_cur_len"], REPS["sequence"]), n, S.A_RUN))
        rows.append({"process": proc, "n_cases": n_cases, "rep": rep, "t": t, "n_test": n,
                     "seq_rule_correct": s_seq, "set_rule_correct": s_set,
                     "oracle_seq_correct": o_seq, "oracle_set_correct": o_set,
                     "fitted_gap": (s_seq - s_set) / n, "oracle_difference": (o_seq - o_set) / n,
                     "check_lower_end": lo, "check_upper_end": hi})
    return rows


def main():
    for p in S.PROCESSES:
        for t in S.POINTS_OF[p]:
            S.truth(p, t)
    jobs = [(p, n, r) for p in S.PROCESSES for n in S.SIZES for r in range(S.REPS_N)]
    t0, rows = time.time(), []
    with Pool(4) as pool:
        for rr in pool.imap_unordered(run, jobs):
            rows.extend(rr)
    df = pd.DataFrame(rows).sort_values(KEYS).reset_index(drop=True)

    ref = pd.read_csv("results/sim_final_runs.csv").sort_values(KEYS).reset_index(drop=True)
    wald = pd.read_csv("results/exploratory_naive_wald_comparison_runs.csv").sort_values(KEYS).reset_index(drop=True)
    if not (df[KEYS].equals(ref[KEYS]) and df[KEYS].equals(wald[KEYS])):
        raise RuntimeError("the regenerated runs do not match the archived runs")
    if not (np.allclose(df.check_lower_end, ref.lower_end, rtol=0, atol=1e-12)
            and np.allclose(df.check_upper_end, ref.upper_end, rtol=0, atol=1e-12)):
        raise RuntimeError("recomputed interval ends differ from results/sim_final_runs.csv")
    if not np.allclose(df.fitted_gap, wald.fitted_gap, rtol=0, atol=1e-12):
        raise RuntimeError("fitted gaps differ from results/exploratory_naive_wald_comparison_runs.csv")
    df = df.drop(columns=["check_lower_end", "check_upper_end"])

    df["true_gain"] = ref.true_gain
    df["interval_lower_end"], df["interval_upper_end"] = ref.lower_end, ref.upper_end
    df["interval_decision"] = ref.decision
    df["interval_outcome"] = [interval_outcome(d, g) for d, g in zip(df.interval_decision, df.true_gain)]
    df["fitted_gap_outcome"] = [outcome(e >= MARGIN, g) for e, g in zip(df.fitted_gap, df.true_gain)]
    df["oracle_difference_outcome"] = [outcome(e >= MARGIN, g) for e, g in zip(df.oracle_difference, df.true_gain)]
    df.to_csv("results/exploratory_point_estimate_comparison_runs.csv", index=False)

    out = []
    for keys, g in df.groupby(["process", "t", "n_cases"]):
        r = dict(zip(["process", "t", "n_cases"], keys), runs=len(g), true_gain_pts=round(100 * g.true_gain.iloc[0], 1))
        for m in ("interval", "fitted_gap", "oracle_difference"):
            c = g[f"{m}_outcome"].value_counts()
            for k in ("correct", "wrong_simplify", "wrong_keep", "inconclusive"):
                r[f"{m}_{k}"] = int(c.get(k, 0))
        out.append(r)
    s = pd.DataFrame(out)
    for m in ("fitted_gap", "oracle_difference"):
        s = s.drop(columns=f"{m}_inconclusive")
    s.to_csv("results/exploratory_point_estimate_comparison_summary.csv", index=False)

    inc = df[df.interval_outcome == "inconclusive"]
    print(s.to_string(index=False))
    for m in ("interval", "fitted_gap", "oracle_difference"):
        print(m, df[f"{m}_outcome"].value_counts().to_dict())
    print("among the", len(inc), "inconclusive interval evaluations: fitted gap correct",
          int((inc.fitted_gap_outcome == "correct").sum()), "| oracle difference correct",
          int((inc.oracle_difference_outcome == "correct").sum()), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
