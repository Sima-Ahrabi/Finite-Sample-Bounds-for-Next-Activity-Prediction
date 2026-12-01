"""EXPLORATORY: the interval at every candidate step of the held-out logs (Supplementary Section S5).
Designed after the confirmatory held-out result; it reuses the held-out test units.

    python -X utf8 run_all_steps_heldout.py        # about 1-2 minutes

Uses the frozen Stage D v5 functions unchanged (run_stageD_v5.py): the saved random assignment,
the development-only duration filter, the three event orders (file order and two keyed random
orders of tied events), one example per test unit, and the interval() calculation.

Family, fixed from development data alone: every step with at least MIN_DEV development examples
(all development-fit and development-validation examples of the step, file order) in the logs with
development units (BPI 2013 Incidents, BPI 2018, RTFM). A family step with fewer than 300 test
units in file order is not analysed but keeps its share of the budget:
    per-bound level = 0.05 / (5 x 3 x size of the family).
No learner selection: prefix majority (sequence) and the set + length majority rule, both refitted
on all development examples of the step. A decision is confirmed only if all three orders agree.

Writes results/exploratory_all_steps_heldout_per_order.csv and
results/exploratory_all_steps_heldout_per_step.csv. The events folder must hold the files listed in
PREREGISTRATION_stageD_v5.md; their hashes are checked first.
"""
from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

import pandas as pd

import run_stageD_v5 as d
from pred_limit.benchmark import all_point_examples, r_seq, r_set

ROOT = Path(__file__).resolve().parent
LOGS = ["BPI13i", "BPI18", "RTFM"]      # Sepsis has fewer than 300 units assigned to testing
MIN_DEV = 400


def ambiguity(test_ex):
    """Share of test units whose set + length state holds more than one observed sequence."""
    seqs = defaultdict(set)
    for _, p, _ in test_ex:
        seqs[r_set(p)].add(r_seq(p))
    return sum(len(seqs[r_set(p)]) > 1 for _, p, _ in test_ex) / len(test_ex)


def family_of(log, sp):
    ex_tr = all_point_examples(sp["train"])
    return {x: len(v) for x, v in ex_tr.items() if len(v) >= MIN_DEV}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--events-dir", default=str(ROOT.parent / "stageD_events"))
    args = ap.parse_args()
    os.chdir(ROOT)
    d.check_plan(args.events_dir, d.LOGS)          # frozen plan, assignment and input files
    t0 = time.time()

    loaded, family = {}, []
    for log in LOGS:                                # 1) family from development data, file order
        unit_of = d.unit_map(log, args.events_dir)
        df, info, _ = d.load(log, args.events_dir, d.LOGS, unit_of, d.load_roles(d.ASSIGNMENT, log))
        loaded[log] = (df, unit_of)
        if df.empty:
            print(f"{log}: no case left after the filters", flush=True)
            continue
        sp = d.prepare(df, "file", unit_of)
        if sp["infeasible"]:
            print(f"{log}: {sp['infeasible']}", flush=True)
            continue
        for step, n_dev in sorted(family_of(log, sp).items()):
            family.append({"log": log, "step": step, "n_dev": n_dev})
    k = len(family)
    a = d.ALPHA / (5 * len(d.ORDERS) * k)
    print(f"family: {k} steps; per-bound level 0.05/(5 x 3 x {k}) = {a:.6g}", flush=True)

    rows = []
    for log in LOGS:                                # 2) feasibility in file order, then three orders
        mine = [f for f in family if f["log"] == log]
        if not mine:
            continue
        df, unit_of = loaded[log]
        analysed = {}
        for order in d.ORDERS:
            sp = d.prepare(df, order, unit_of)
            ex_tr, ex_te = all_point_examples(sp["train"]), all_point_examples(sp["test"])
            for f in mine:
                test_ex = d.one_per_unit(ex_te.get(f["step"], []), unit_of)
                base = {**f, "order": str(order), "alpha_per_bound": a, "n": len(test_ex)}
                if order == "file":
                    analysed[f["step"]] = len(test_ex) >= d.MIN_TEST
                if not analysed[f["step"]]:
                    if order == "file":
                        rows.append({**base, "decision": f"not analysed (fewer than {d.MIN_TEST} test units)"})
                    continue
                train_ex = d.strip(ex_tr.get(f["step"], []))
                r = d.interval(train_ex, test_ex, d.seq_predictor("prefix_majority", train_ex, None),
                               d.set_predictor("set_cur_len", train_ex), a)
                rows.append({**base, **r,
                             "oracle_difference": (r["oracle_seq_correct"] - r["oracle_set_correct"]) / r["n"],
                             "median_prefix_length": median(len(p) for _, p, _ in test_ex),
                             "ambiguity": ambiguity(test_ex)})
                print(f"{log:6s} {f['step'][:38]:38s} {order!s:4s} n={r['n']:5d} L={100 * r['lower_end']:6.2f} "
                      f"U={100 * r['upper_end']:6.2f} -> {r['decision']}", flush=True)
    per_order = pd.DataFrame(rows)
    per_order.to_csv("results/exploratory_all_steps_heldout_per_order.csv", index=False)

    summary = []
    for (log, step), g in per_order.groupby(["log", "step"], sort=False):
        g = g.set_index("order")
        if "lower_end" not in g or g["lower_end"].isna().all():
            summary.append({"log": log, "step": step, "n": int(g.loc["file", "n"]), "analysed": False,
                            "confirmed_decision": g.loc["file", "decision"]})
            continue
        f = g.loc["file"]
        decisions = [g.loc[str(o), "decision"] for o in d.ORDERS]
        all_orders = lambda col, how: getattr(g[col], how)() < d.MARGIN
        summary.append({
            "log": log, "step": step, "n": int(f["n"]), "analysed": True,
            "median_prefix_length": f["median_prefix_length"], "ambiguity_file_pct": 100 * f["ambiguity"],
            "min_lower_pts": 100 * g["lower_end"].min(), "max_upper_pts": 100 * g["upper_end"].max(),
            "max_ceiling_U0_pts": 100 * g["ceiling_only"].max(), "max_recon_R_pts": 100 * g["recon_ub"].max(),
            "max_history_H_pts": 100 * g["history_only"].max(),
            "max_interval_only_V_pts": 100 * g["upper_end_interval_only"].max(),
            "fitted_gap_file_pts": 100 * f["fitted_gap"], "oracle_difference_file_pts": 100 * f["oracle_difference"],
            "decisions_by_order": "/".join(decisions), "confirmed_decision": d.confirmed(decisions),
            # which bound rules out a gain under all three orders
            "U0_rules_out_all_orders": all_orders("ceiling_only", "max"),
            "R_rules_out_all_orders": all_orders("recon_ub", "max"),
            "V_rules_out_all_orders": all_orders("upper_end_interval_only", "max"),
            "H_rules_out_all_orders": all_orders("history_only", "max"),
            "min_U0_R_rules_out_all_orders": bool((g[["ceiling_only", "recon_ub"]].min(axis=1) < d.MARGIN).all()),
            "min_U0_R_H_rules_out_all_orders": bool((g[["ceiling_only", "recon_ub", "history_only"]].min(axis=1) < d.MARGIN).all()),
            "min_V_H_rules_out_all_orders": bool((g[["upper_end_interval_only", "history_only"]].min(axis=1) < d.MARGIN).all()),
        })
    s = pd.DataFrame(summary)
    s.to_csv("results/exploratory_all_steps_heldout_per_step.csv", index=False)
    done = s[s.analysed]
    pd.set_option("display.width", 250)
    print(done[["log", "step", "n", "median_prefix_length", "ambiguity_file_pct", "min_lower_pts", "max_upper_pts",
                "max_ceiling_U0_pts", "max_recon_R_pts", "max_history_H_pts", "confirmed_decision"]].round(2).to_string(index=False))
    print(f"family {k}; analysed {len(done)}; not analysed {int((~s.analysed).sum())}; decisions:",
          done.confirmed_decision.value_counts().to_dict(), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
