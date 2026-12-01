"""Simulation with the FINAL method (same encodings, bounds and interval as the
benchmark study), on processes with exact truth.

    python run_sim_final.py        # about 2 minutes

Processes: A (random VLMC, order matters at some steps), C (checklist: order
never matters), B (designed: order matters at t = 4, exact gain 13.3 points).
Point = after t events (t = 2..6; for B t = 2..5, as its cases have 5 events). Primary comparison:
sequence vs set + current + length. 50/50 split by case; all bounds on the
test half; family-wise 95% per run over the 5 points (5 intervals x 5 bounds).
"""
from __future__ import annotations

import math
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

from pred_limit.benchmark import (CHAINS, REPS, Majority, bo_lower, bo_upper, oracle_successes,
                                  reconstruction_errors, successes)
from pred_limit.bounds import point_examples
from pred_limit.data import split_cases
from pred_limit.exact import exact_limit_for
from pred_limit.generators import BOS, ChecklistGenerator, OrderGenerator, VLMCGenerator
from pred_limit.vlmc import VLMC

# B is appended last so that the seeds (and results) of A and C do not change
PROCESSES = {"A": VLMCGenerator, "C": ChecklistGenerator, "B": OrderGenerator}
POINTS_OF = {"A": [2, 3, 4, 5, 6], "C": [2, 3, 4, 5, 6], "B": [2, 3, 4, 5]}
POINTS, SIZES, REPS_N = [2, 3, 4, 5, 6], [1000, 3000, 10000, 30000], 20
A_RUN = 0.05 / (5 * 5)
MARGIN = 0.05
_T = {}


def conditional_gain_with_correction(gen, test_examples):
    """Exact gain for THIS run's test histories (the fixed-cohort estimand of Section 4).

    Computed per simple state s as the regret
        r_s = sum over full sequences x in s of max_a n_x P(a | x)  -  max_a sum_x n_x P(a | x),
    which is >= 0 for any numbers (a maximum is subadditive); D = sum_s r_s / n.
    Exact summation (math.fsum) is used; a per-state value below zero can only be float
    rounding: values within 1e-9 are set to 0 and the largest such correction is returned,
    anything more negative stops the run."""
    by_state = {}
    for _, p, _ in test_examples:
        s, x = REPS["set_cur_len"](p), REPS["sequence"](p)
        by_state.setdefault(s, Counter())[x] += 1
    regrets, correction = [], 0.0
    for s, seqs in by_state.items():
        dists = {x: gen.next_dist(x) for x in seqs}
        labels = set().union(*dists.values())
        rich = math.fsum(n_x * max(dists[x].values()) for x, n_x in seqs.items())
        simple = max(math.fsum(n_x * dists[x].get(a, 0.0) for x, n_x in seqs.items()) for a in labels)
        r = rich - simple
        if r < -1e-9:
            raise ValueError(f"negative regret {r:.3e} in state {s}: check the representations")
        if r < 0:
            correction = min(correction, r)
            r = 0.0
        regrets.append(r)
    return math.fsum(regrets) / len(test_examples), correction


def conditional_gain(gen, test_examples):
    return conditional_gain_with_correction(gen, test_examples)[0]


def truth(proc, t):
    if (proc, t) not in _T:
        g = PROCESSES[proc]()
        _T[(proc, t)] = exact_limit_for(g, t, REPS["sequence"]) - exact_limit_for(g, t, REPS["set_cur_len"])
    return _T[(proc, t)]


def run(args):
    proc, n_cases, rep = args
    gen = PROCESSES[proc]()
    rng = np.random.default_rng([7, list(PROCESSES).index(proc), n_cases, rep])
    traces = gen.sample(n_cases, rng)
    train, test = split_cases(traces, 0.5, rng)
    vlmc = VLMC().fit(train)
    seq = lambda p: vlmc.predict((BOS,) + p)
    rows = []
    for t in POINTS_OF[proc]:
        tr = [(i, p, y) for i, (p, y) in enumerate(point_examples(train, t))]
        te = [(i, p, y) for i, (p, y) in enumerate(point_examples(test, t))]
        n = len(te)
        set_rule = Majority(CHAINS["set_cur_len"]).fit(tr).predict
        ub_seq = bo_upper(oracle_successes(te, REPS["sequence"]), n, A_RUN)
        lb_seq = bo_lower(successes(seq, te), n, A_RUN)
        ub_set = bo_upper(oracle_successes(te, REPS["set_cur_len"]), n, A_RUN)
        lb_set = bo_lower(successes(set_rule, te), n, A_RUN)
        rec = bo_upper(reconstruction_errors(tr, te, REPS["set_cur_len"], REPS["sequence"]), n, A_RUN)
        lo, hi_int = max(0.0, lb_seq - ub_set), ub_seq - lb_set
        hi = min(hi_int, rec)
        d = truth(proc, t)
        dc, corr = conditional_gain_with_correction(gen, te)
        dec = "gain ruled out" if hi < MARGIN else "meaningful gain" if lo > MARGIN else "inconclusive"
        rows.append({"process": proc, "n_cases": n_cases, "rep": rep, "t": t, "n_test": n, "true_gain": d,
                     "lower_end": lo, "upper_end": hi, "upper_interval_only": hi_int, "ceiling_only": 1 - lb_set,
                     "decision": dec, "covered": lo <= d <= hi,
                     "wrong": (dec == "gain ruled out" and d >= MARGIN) or (dec == "meaningful gain" and d <= MARGIN),
                     "true_gain_cond": dc, "cond_float_correction": corr, "covered_cond": lo <= dc <= hi,
                     "wrong_cond": (dec == "gain ruled out" and dc >= MARGIN) or (dec == "meaningful gain" and dc <= MARGIN),
                     "recon_ub": rec,
                     "recon_decided": dec == "gain ruled out" and hi_int >= MARGIN,
                     "beats_ceiling": hi < (1 - lb_set) - 1e-12})
    return rows


def main():
    for p in PROCESSES:
        for t in POINTS_OF[p]:
            truth(p, t)
    jobs = [(p, n, r) for p in PROCESSES for n in SIZES for r in range(REPS_N)]
    t0, rows = time.time(), []
    with Pool(2) as pool:
        for rr in pool.imap_unordered(run, jobs):
            rows.extend(rr)
    df = pd.DataFrame(rows).sort_values(["process", "t", "n_cases", "rep"])
    df.to_csv("results/sim_final_runs.csv", index=False)
    s = df.groupby(["process", "t", "n_cases"]).agg(
        true_gain_pts=("true_gain", lambda x: round(100 * x.iloc[0], 1)),
        ruled_out=("decision", lambda x: int((x == "gain ruled out").sum())),
        meaningful_gain=("decision", lambda x: int((x == "meaningful gain").sum())),
        above_zero=("lower_end", lambda x: int((x > 0).sum())),
        coverage=("covered", "mean"), wrong=("wrong", "sum"),
        coverage_cond=("covered_cond", "mean"), wrong_cond=("wrong_cond", "sum"),
        cond_gain_min_pts=("true_gain_cond", lambda x: round(100 * x.min(), 1)),
        cond_gain_max_pts=("true_gain_cond", lambda x: round(100 * x.max(), 1)),
        recon_decided=("recon_decided", "sum"),
        mean_lower_pts=("lower_end", lambda x: round(100 * x.mean(), 1)),
        mean_upper_pts=("upper_end", lambda x: round(100 * x.mean(), 1)),
        mean_ceiling_only_pts=("ceiling_only", lambda x: round(100 * x.mean(), 1))).reset_index()
    s.to_csv("results/sim_final_summary.csv", index=False)
    logs = df.groupby(["process", "n_cases", "rep"]).agg(steps=("t", "size"), all_covered=("covered", "all"),
                                                         all_covered_cond=("covered_cond", "all")).reset_index()
    logs.to_csv("results/sim_final_logs.csv", index=False)
    print(f"logs: {len(logs)}; all steps covered: {int(logs.all_covered.sum())} (population truth), "
          f"{int(logs.all_covered_cond.sum())} (fixed-history truth); "
          f"largest float correction: {df.cond_float_correction.min():.1e}")
    print(s.to_string(index=False))
    print("all intervals:", len(df), "coverage", df.covered.mean(), "wrong", int(df.wrong.sum()),
          "| fixed-history gain: coverage", df.covered_cond.mean(), "wrong", int(df.wrong_cond.sum()),
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
