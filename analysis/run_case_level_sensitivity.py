"""EXPLORATORY: BPI 2018 with cases instead of applicants as units (held-out validation).

    python -X utf8 run_case_level_sensitivity.py

In the held-out validation a BPI 2018 unit is an applicant with all of their cases, and one example
per applicant is kept at each step. This script checks how many retained cases each held-out
applicant has after the development-only duration filter, and recomputes the selected step of the
held-out validation (results/local_validation/FROZEN_SELECTION.md) with every case as its own unit,
under the three event orders and at the same per-bound level. If every held-out applicant has
exactly one retained case, both analyses use the same examples and give the same bounds.

Writes results/exploratory_case_level_sensitivity.csv.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

import run_stageD_v5 as d
from pred_limit.benchmark import all_point_examples

ROOT = Path(__file__).resolve().parent
LOG = "BPI18"
COUNTS = ["n", "seq_rule_correct", "set_rule_correct", "oracle_seq_correct", "oracle_set_correct",
          "recon_errors", "history_mismatches"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--events-dir", default=str(ROOT.parent / "stageD_events"))
    args = ap.parse_args()
    os.chdir(ROOT)
    d.check_plan(args.events_dir, d.LOGS)

    steps = [s for s in d.read_plan_b("results/local_validation/FROZEN_SELECTION.md") if s["log"] == LOG]
    k_all = len(d.read_plan_b("results/local_validation/FROZEN_SELECTION.md"))
    a = d.per_bound_level(k_all)
    planned = pd.read_csv("results/local_validation/confirmation.csv")

    unit_of = d.unit_map(LOG, args.events_dir)
    roles = d.load_roles(d.ASSIGNMENT, LOG)
    df, info, _ = d.load(LOG, args.events_dir, d.LOGS, unit_of, roles)
    test_cases = df.loc[df["role"] == "test", "case"].unique()
    per_applicant = pd.Series([unit_of[c] for c in test_cases]).value_counts()
    print(f"held-out applicants with a retained case: {len(per_applicant)}; "
          f"retained cases per applicant: min {per_applicant.min()}, max {per_applicant.max()}")

    rows = []
    for order in d.ORDERS:
        sp = d.prepare(df, order, None)                 # every case is its own unit
        ex_tr, ex_te = all_point_examples(sp["train"]), all_point_examples(sp["test"])
        vlmc = d.fit_vlmc(sp["train"]) if any(s["seq_learner"] == "vlmc" for s in steps) else None
        for s in steps:
            train_ex = d.strip(ex_tr.get(s["step"], []))
            test_ex = d.one_per_unit(ex_te.get(s["step"], []), None)
            r = d.interval(train_ex, test_ex, d.seq_predictor(s["seq_learner"], train_ex, vlmc),
                           d.set_predictor(s["set_learner"], train_ex), a)
            ref = planned[(planned.step == s["step"]) & (planned.order.astype(str) == str(order))].iloc[0]
            same = all(int(r[c]) == int(ref[c]) for c in COUNTS) and abs(r["lower_end"] - ref["lower_end"]) < 1e-12 \
                and abs(r["upper_end"] - ref["upper_end"]) < 1e-12
            rows.append({"log": LOG, "step": s["step"], "order": str(order), "unit": "case",
                         "held_out_applicants_with_retained_case": len(per_applicant),
                         "max_retained_cases_per_applicant": int(per_applicant.max()),
                         **{c: r[c] for c in COUNTS}, "lower_end": r["lower_end"], "upper_end": r["upper_end"],
                         "decision": r["decision"], "same_as_applicant_level": same})
            print(order, s["step"], r["n"], f"L={100 * r['lower_end']:.2f}", r["decision"],
                  "same as applicant level" if same else "DIFFERENT from applicant level")
    pd.DataFrame(rows).to_csv("results/exploratory_case_level_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
