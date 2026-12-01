"""Stage C (pre-registered and frozen): BPI 2019 with one line per purchase order.

    python run_stageC.py --events-dir ../bpi_events

Follows PREREGISTRATION_v2_stageC.md exactly; the script stops if any of the
three plan files changed after freezing.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from pred_limit.benchmark import (CHAINS, REPS, Majority, bo_lower, bo_upper, oracle_successes,
                                  reconstruction_errors, successes, window)
from run_benchmark import A_PRIMARY, MARGIN, check_frozen, prepare, read_stage_b
from run_exploratory import seq_predictor

PLAN = "PREREGISTRATION_v2_stageC.md"
SEED = 20261126
POINTS = ["Record Goods Receipt", "Vendor creates debit memo"]  # j = 0, 1
COMPARISONS = [("primary_seq_vs_set", "set_cur_len"), ("secondary_order_seq_vs_multiset", "multiset_cur")]


def purchase_order(case_id: str) -> str:
    """BPI 2019 case ids are '<purchase order>_<line item>'."""
    if "_" not in case_id:
        raise ValueError(f"case id {case_id!r} has no '_': cannot read the purchase order")
    return case_id.split("_")[0]


def split_by_order(train_ex, test_ex, j):
    """One line per test order (frozen seed) and training without any line of a test order."""
    pick, test_orders = one_line_per_order(test_ex, j)
    train = [e for e in train_ex if purchase_order(e[0]) not in test_orders]
    if {purchase_order(e[0]) for e in train} & test_orders:
        raise RuntimeError("a test purchase order is still in the training data")
    return pick, test_orders, train


def one_line_per_order(test_ex, j):
    """Orders sorted by id; one line per order drawn with the frozen seed."""
    by_po = defaultdict(list)
    for e in test_ex:
        by_po[purchase_order(e[0])].append(e)
    rng = np.random.default_rng([SEED, j])
    pick = [lines[int(rng.integers(len(lines)))] for _, lines in sorted(by_po.items())]
    return pick, set(by_po)


def interval(train, test, seq_predict, simple, a):
    n = len(test)
    rule = Majority(CHAINS[simple]).fit(train).predict
    k_rule, k_seq = successes(rule, test), successes(seq_predict, test)
    ub_seq = bo_upper(oracle_successes(test, REPS["sequence"]), n, a)
    lb_seq = bo_lower(k_seq, n, a)
    ub_simple = bo_upper(oracle_successes(test, REPS[simple]), n, a)
    lb_simple = bo_lower(k_rule, n, a)
    rec = bo_upper(reconstruction_errors(train, test, REPS[simple], REPS["sequence"]), n, a)
    lo, hi = max(0.0, lb_seq - ub_simple), min(ub_seq - lb_simple, rec)
    decision = "gain ruled out" if hi < MARGIN else "meaningful gain" if lo > MARGIN else "inconclusive"
    return {"n_orders_tested": n, "lower_end": lo, "upper_end": hi, "upper_end_interval_only": ub_seq - lb_simple,
            "recon_ub": rec, "ceiling_only": 1 - lb_simple, "decision": decision,
            "acc_sequence": k_seq / n, "acc_simple": k_rule / n, "ub_sequence": ub_seq, "lb_sequence": lb_seq,
            "ub_simple": ub_simple, "lb_simple": lb_simple}


def main(events_dir):
    for f in ("PREREGISTRATION_v2_stageA.md", "PREREGISTRATION_v2_stageB.md", PLAN):
        check_frozen(f)
    learners = {p[1]: p[2] for p in read_stage_b() if p[0] == "BPI19"}
    if sorted(learners) != sorted(POINTS):
        raise RuntimeError(f"Stage B points for BPI19 differ from the Stage C plan: {learners}")
    traces, ex, cut, _, info = prepare("BPI19", events_dir)
    rows = []
    for j, point in enumerate(POINTS):
        learner = learners[point]
        # prefix-majority trains only on this point's examples, so removing test orders is complete;
        # a VLMC would train on whole traces and would need its own order exclusion
        if learner != "prefix_majority":
            raise NotImplementedError(f"Stage C order exclusion is only implemented for prefix_majority, got {learner}")
        tr, te = window(ex[point], hi=cut), window(ex[point], lo=cut)
        pick, test_orders, train = split_by_order(tr, te, j)
        seq = seq_predictor(learner, traces, cut, train)
        for comp, simple in COMPARISONS:
            rows.append({"point": point, "comparison": comp, "simple_encoding": simple, "learner": learner,
                         "test_lines": len(te), "test_orders": len(test_orders), "train_examples": len(train),
                         "a_one_sided": A_PRIMARY, **interval(train, pick, seq, simple, A_PRIMARY)})
    res = pd.DataFrame(rows)
    res.to_csv("results/stageC.csv", index=False)
    json.dump({"info": info, "seed": SEED, "a_one_sided": A_PRIMARY, "margin": MARGIN}, open("results/stageC_info.json", "w"),
              indent=2, default=str)
    show = res[["point", "comparison", "test_lines", "test_orders", "lower_end", "upper_end", "ceiling_only", "decision"]].copy()
    for c in ("lower_end", "upper_end", "ceiling_only"):
        show[c] = (100 * show[c]).round(2)
    print(show.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-dir", default="../bpi_events")
    main(ap.parse_args().events_dir)
