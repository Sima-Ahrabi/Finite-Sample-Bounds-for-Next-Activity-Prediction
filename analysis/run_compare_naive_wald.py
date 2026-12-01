"""EXPLORATORY: naive Wald intervals for trained-rule accuracy differences.
Not part of any pre-specified analysis or Stage D. Not an implementation of Williamson et al.

    python run_compare_naive_wald.py

Same 240 simulated logs, splits, fitted rules and numerical calculation as the archived script.
The paired hold-out interval targets the conditional accuracy gap of two fixed trained rules,
not the difference of optimal accuracies. The pooled two-fold variant is a heuristic: its naive
standard error ignores dependence induced by overlapping training/evaluation roles. Neither
variant establishes coverage for the optimal gap. Degenerate intervals can occur.
Nominal two-sided 99% per comparison (five-point Bonferroni budget); no finite-sample guarantee.
Coverage and wrong-decision columns explicitly refer to the OPTIMAL gain, not the fitted gap.
"""
from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import norm

import run_sim_final as S
from pred_limit.benchmark import CHAINS, REPS, Majority, bo_lower, bo_upper, oracle_successes, reconstruction_errors, successes
from pred_limit.bounds import point_examples
from pred_limit.data import split_cases
from pred_limit.generators import BOS
from pred_limit.vlmc import VLMC

Z = float(norm.ppf(1 - 0.05 / (2 * 5)))
MARGIN = S.MARGIN


def decide(lo, hi):
    return "gain ruled out" if hi < MARGIN else "meaningful gain" if lo > MARGIN else "inconclusive"


def diffs(train_traces, test_traces, t, vlmc):
    """Per-example 1{seq right} - 1{set right} on test_traces, rules trained on train_traces."""
    tr = [(i, p, y) for i, (p, y) in enumerate(point_examples(train_traces, t))]
    te = [(i, p, y) for i, (p, y) in enumerate(point_examples(test_traces, t))]
    set_rule = Majority(CHAINS["set_cur_len"]).fit(tr).predict
    seq = lambda p: vlmc.predict((BOS,) + p)
    return np.array([int(seq(p) == y) - int(set_rule(p) == y) for _, p, y in te], dtype=float), tr, te, seq, set_rule


def wald(d):
    est = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("inf")
    return est - Z * se, est + Z * se


def run(args):
    proc, n_cases, rep = args
    gen = S.PROCESSES[proc]()
    rng = np.random.default_rng([7, list(S.PROCESSES).index(proc), n_cases, rep])   # as run_sim_final.run
    traces = gen.sample(n_cases, rng)
    train, test = split_cases(traces, 0.5, rng)
    vlmc_tr, vlmc_te = VLMC().fit(train), VLMC().fit(test)
    rows = []
    for t in S.POINTS_OF[proc]:
        d_te, tr, te, seq, set_rule = diffs(train, test, t, vlmc_tr)
        d_tr, *_ = diffs(test, train, t, vlmc_te)
        n = len(te)
        # the planned interval, exactly as in run_sim_final.run
        lo = max(0.0, bo_lower(successes(seq, te), n, S.A_RUN) - bo_upper(oracle_successes(te, REPS["set_cur_len"]), n, S.A_RUN))
        hi = min(bo_upper(oracle_successes(te, REPS["sequence"]), n, S.A_RUN) - bo_lower(successes(set_rule, te), n, S.A_RUN),
                 bo_upper(reconstruction_errors(tr, te, REPS["set_cur_len"], REPS["sequence"]), n, S.A_RUN))
        truth = S.truth(proc, t)
        row = {"process": proc, "n_cases": n_cases, "rep": rep, "t": t, "n_test": n, "true_gain": truth,
               "fitted_gap": float(d_te.mean())}
        for name, (a, b) in (("planned", (lo, hi)), ("naive_wald_paired", wald(d_te)), ("naive_wald_pooled_cf", wald(np.concatenate([d_te, d_tr])))):
            dec = decide(a, b)
            row.update({f"{name}_lo": a, f"{name}_hi": b, f"{name}_decision": dec,
                        f"{name}_covers_optimal_gain": a <= truth <= b,
                        f"{name}_wrong_vs_optimal_gain": (dec == "gain ruled out" and truth >= MARGIN) or (dec == "meaningful gain" and truth <= MARGIN)})
        rows.append(row)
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
    df = pd.DataFrame(rows).sort_values(["process", "t", "n_cases", "rep"]).reset_index(drop=True)
    # check: the planned interval is the one reported in the paper's simulation
    ref = pd.read_csv("results/sim_final_runs.csv").sort_values(["process", "t", "n_cases", "rep"]).reset_index(drop=True)
    assert np.allclose(df["planned_hi"], ref["upper_end"]) and np.allclose(df["planned_lo"], ref["lower_end"])
    df.to_csv("results/exploratory_naive_wald_comparison_runs.csv", index=False)
    out = []
    for keys, g in df.groupby(["process", "t", "n_cases"]):
        r = dict(zip(["process", "t", "n_cases"], keys), true_gain_pts=round(100 * g.true_gain.iloc[0], 1),
                 mean_fitted_gap_pts=round(100 * g.fitted_gap.mean(), 1))
        for m in ("planned", "naive_wald_paired", "naive_wald_pooled_cf"):
            r[f"{m}_covers_optimal_gain"] = int(g[f"{m}_covers_optimal_gain"].sum())
            r[f"{m}_wrong_vs_optimal_gain"] = int(g[f"{m}_wrong_vs_optimal_gain"].sum())
            r[f"{m}_ruled_out"] = int((g[f"{m}_decision"] == "gain ruled out").sum())
            r[f"{m}_supported"] = int((g[f"{m}_decision"] == "meaningful gain").sum())
            r[f"{m}_width_pts"] = round(100 * (g[f"{m}_hi"] - g[f"{m}_lo"]).mean(), 1)
        out.append(r)
    s = pd.DataFrame(out)
    s.to_csv("results/exploratory_naive_wald_comparison_summary.csv", index=False)
    tot = {m: {"covered": int(df[f"{m}_covers_optimal_gain"].sum()), "wrong": int(df[f"{m}_wrong_vs_optimal_gain"].sum()),
               "ruled_out": int((df[f"{m}_decision"] == "gain ruled out").sum()),
               "supported": int((df[f"{m}_decision"] == "meaningful gain").sum())} for m in ("planned", "naive_wald_paired", "naive_wald_pooled_cf")}
    pd.set_option("display.width", 250)
    print(s.to_string(index=False))
    print(f"{len(df)} intervals:", tot, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
