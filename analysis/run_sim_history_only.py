"""Post hoc: which simulated decisions need outcome labels?

    python run_sim_history_only.py

Regenerates exactly the logs of run_sim_final.py (same seeds), computes for each run and
step the history-only bound H on the test histories, and compares three decision rules
at the 5-point margin:
  * simple: gain ruled out if min(U0, H) < 5 (no outcome-based interval);
  * full:   the registered procedure (from results/sim_final_runs.csv);
  * only the full procedure can support a gain above 5 (lower end > 5).
Also records the most negative raw fixed-history gain before the float correction.
Writes results/sim_history_only_runs.csv and results/sim_history_only_summary.csv.
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd

from pred_limit.benchmark import REPS
from pred_limit.bounds import point_examples
from pred_limit.data import split_cases
from run_posthoc_review import history_only
from run_sim_final import MARGIN, POINTS_OF, PROCESSES, SIZES, REPS_N


def raw_conditional_gain(gen, te):
    A = {}
    for name in ("sequence", "set_cur_len"):
        f, Q = REPS[name], {}
        for _, p, _ in te:
            q = Q.setdefault(f(p), {})
            for a, pa in gen.next_dist(p).items():
                q[a] = q.get(a, 0.0) + pa
        A[name] = sum(max(v.values()) for v in Q.values()) / len(te)
    return A["sequence"] - A["set_cur_len"]


def run(args):
    proc, n_cases, rep = args
    gen = PROCESSES[proc]()
    rng = np.random.default_rng([7, list(PROCESSES).index(proc), n_cases, rep])
    traces = gen.sample(n_cases, rng)
    _, test = split_cases(traces, 0.5, rng)
    rows = []
    for t in POINTS_OF[proc]:
        te = [(i, p, y) for i, (p, y) in enumerate(point_examples(test, t))]
        h = history_only(te, REPS["set_cur_len"])
        rows.append({"process": proc, "n_cases": n_cases, "rep": rep, "t": t, "n_test_h": len(te),
                     "history_only": h["bound"], "raw_gain_cond": raw_conditional_gain(gen, te)})
    return rows


def main():
    jobs = [(p, n, r) for p in PROCESSES for n in SIZES for r in range(REPS_N)]
    rows = []
    with Pool(2) as pool:
        for rr in pool.imap_unordered(run, jobs):
            rows.extend(rr)
    h = pd.DataFrame(rows)
    full = pd.read_csv("results/sim_final_runs.csv")
    df = full.merge(h, on=["process", "n_cases", "rep", "t"], validate="one_to_one")
    assert (df.n_test == df.n_test_h).all()
    # simple bounds for the fixed cohort: ceiling-only U0, reconstruction R and history-only H
    # (version of 26 Nov 2026 used min(U0, H) only; kept as a separate column for traceability)
    df["simple_ruled_out_U0_H"] = np.minimum(df.ceiling_only, df.history_only) < MARGIN
    simple_out = np.minimum(np.minimum(df.ceiling_only, df.recon_ub), df.history_only) < MARGIN
    df["simple_ruled_out"] = simple_out
    df["full_ruled_out"] = df.decision == "gain ruled out"
    df["full_meaningful"] = df.decision == "meaningful gain"
    df.to_csv("results/sim_history_only_runs.csv", index=False)
    s = df.groupby(["process", "t", "n_cases"]).agg(
        true_gain_pts=("true_gain", lambda x: round(100 * x.iloc[0], 1)),
        full_ruled_out=("full_ruled_out", "sum"), simple_ruled_out=("simple_ruled_out", "sum"),
        only_full_rules_out=("full_ruled_out", lambda x: int((x & ~df.loc[x.index, "simple_ruled_out"]).sum())),
        only_simple_rules_out=("simple_ruled_out", lambda x: int((x & ~df.loc[x.index, "full_ruled_out"]).sum())),
        only_full_vs_U0_H=("full_ruled_out", lambda x: int((x & ~df.loc[x.index, "simple_ruled_out_U0_H"]).sum())),
        full_meaningful=("full_meaningful", "sum"),
        mean_history_only_pts=("history_only", lambda x: round(100 * x.mean(), 1))).reset_index()
    s.to_csv("results/sim_history_only_summary.csv", index=False)
    print(s.to_string(index=False))
    print("runs:", len(df), "| full rules out:", int(df.full_ruled_out.sum()), "| simple rules out:",
          int(df.simple_ruled_out.sum()), "| only full:", int((df.full_ruled_out & ~df.simple_ruled_out).sum()),
          "| only simple:", int((df.simple_ruled_out & ~df.full_ruled_out).sum()),
          "| meaningful (full only):", int(df.full_meaningful.sum()))
    print("most negative raw fixed-history gain:", df.raw_gain_cond.min(),
          "| runs with a negative raw value:", int((df.raw_gain_cond < 0).sum()))
    logs = df.groupby(["process", "n_cases", "rep"]).covered_cond.all()
    print("logs with all steps covered (fixed-history truth):", int(logs.sum()), "of", len(logs))


if __name__ == "__main__":
    main()
