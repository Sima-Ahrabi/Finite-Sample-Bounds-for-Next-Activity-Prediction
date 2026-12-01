"""Exploratory check (not pre-registered): BPI 2019 Record Goods Receipt with ALL
test lines (line weights kept) and a bound that allows lines of the same purchase
order to depend on each other.

    python run_line_weighted_check.py --events-dir ../bpi_events

Each purchase order j contributes c_j correct lines out of n_j (0 <= c_j <= n_j).
If orders are independent (given the same conditioning as in Section 4 of the
paper), Hoeffding's inequality gives the one-sided slack
    sqrt( sum_j n_j^2 * ln(1/a) / 2 ) / N,   N = sum_j n_j,
for every line-weighted success rate. Orders are split as in Stage C: every line
of every test order is removed from training.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter

from pred_limit.benchmark import (CHAINS, REPS, Majority, oracle_successes, reconstruction_errors, successes,
                                  window)
from run_benchmark import A_PRIMARY, MARGIN, prepare
from run_exploratory import seq_predictor
from run_stageC import purchase_order

POINT = "Record Goods Receipt"


def main(events_dir):
    traces, ex, cut, _, _ = prepare("BPI19", events_dir)
    tr, te = window(ex[POINT], hi=cut), window(ex[POINT], lo=cut)
    sizes = Counter(purchase_order(c) for c, _, _ in te)
    train = [e for e in tr if purchase_order(e[0]) not in sizes]
    seq = seq_predictor("prefix_majority", traces, cut, train)
    set_rule = Majority(CHAINS["set_cur_len"]).fit(train).predict
    n = len(te)
    sum_sq = sum(v * v for v in sizes.values())
    slack = math.sqrt(sum_sq * math.log(1 / A_PRIMARY) / 2) / n
    rate = {"oracle_sequence": oracle_successes(te, REPS["sequence"]) / n,
            "oracle_set": oracle_successes(te, REPS["set_cur_len"]) / n,
            "acc_sequence": successes(seq, te) / n,
            "acc_set": successes(set_rule, te) / n,
            "recon_error": reconstruction_errors(train, te, REPS["set_cur_len"], REPS["sequence"]) / n}
    lower = max(0.0, (rate["acc_sequence"] - slack) - min(1.0, rate["oracle_set"] + slack))
    upper_int = min(1.0, rate["oracle_sequence"] + slack) - (rate["acc_set"] - slack)
    recon = min(1.0, rate["recon_error"] + slack)
    upper = min(upper_int, recon)
    out = {"point": POINT, "test_lines": n, "test_orders": len(sizes), "sum_n_squared": sum_sq,
           "min_possible_sum_n_squared": n * n / len(sizes), "a_one_sided": A_PRIMARY,
           "slack_per_bound": slack, **rate, "lower_end": lower, "upper_end_interval_only": upper_int,
           "recon_ub": recon, "upper_end": upper,
           "decision": "gain ruled out" if upper < MARGIN else "meaningful gain" if lower > MARGIN else "inconclusive"}
    json.dump(out, open("results/line_weighted_hoeffding.json", "w"), indent=2)
    for k, v in out.items():
        print(f"{k:28s} {100 * v:.2f}" if isinstance(v, float) and v <= 1 and k != "a_one_sided" else f"{k:28s} {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-dir", default="../bpi_events")
    main(ap.parse_args().events_dir)
