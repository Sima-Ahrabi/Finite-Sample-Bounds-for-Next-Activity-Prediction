"""Exploratory analyses after the pre-registered confirmation (not confirmatory).

    python run_exploratory.py --events-dir ../bpi_events

1. Ceiling-only baseline: 1 - LB(set + length) vs our upper end, per point.
2. BPI 2019 per purchase order: one random line per order in the test cohort,
   all lines of those orders removed from training; plus 50 random draws.
3. Process explanations: the best one-activity rule (learned on training data)
   at each certified step, and its test accuracy.
4. Fitted-model gaps (secondary evidence): sequence rule minus set rule on the
   test cohort, 95% bootstrap interval over the sampling unit (case; for
   BPI 2019 the purchase order); also with the set rule replaced by its
   length-only fallback when that was better on development data.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from pred_limit.benchmark import (CHAINS, COMPARISONS, REPS, Majority, accuracy, bo_lower, bo_upper,
                                  oracle_successes, reconstruction_errors, successes, training_pairs, window)
from pred_limit.generators import BOS
from pred_limit.vlmc import VLMC
from run_benchmark import A_PRIMARY, MARGIN, prepare, read_stage_b

SEED = 2026


def seq_predictor(learner, traces, cut, train_ex):
    if learner == "vlmc":
        v = VLMC(max_depth=6, alpha=0.05, min_count=2).fit_pairs(training_pairs(traces, cut))
        return lambda p: v.predict((BOS,) + p)
    return Majority(CHAINS["seq_prefix_majority"]).fit(train_ex).predict


def interval(train_ex, test_ex, seq_predict, a):
    n = len(test_ex)
    set_rule = Majority(CHAINS["set_cur_len"]).fit(train_ex).predict
    ub_seq = bo_upper(oracle_successes(test_ex, REPS["sequence"]), n, a)
    lb_seq = bo_lower(successes(seq_predict, test_ex), n, a)
    ub_set = bo_upper(oracle_successes(test_ex, REPS["set_cur_len"]), n, a)
    lb_set = bo_lower(successes(set_rule, test_ex), n, a)
    err = reconstruction_errors(train_ex, test_ex, REPS["set_cur_len"], REPS["sequence"])
    rec = bo_upper(err, n, a)
    hi_int = ub_seq - lb_set
    return {"n": n, "lower_end": max(0.0, lb_seq - ub_set), "upper_end": min(hi_int, rec),
            "upper_end_interval_only": hi_int, "recon_ub": rec, "ceiling_only": 1 - lb_set,
            "acc_set": successes(set_rule, test_ex) / n, "acc_seq": successes(seq_predict, test_ex) / n}


def one_activity_rule(train_ex, test_ex):
    acts = sorted({a for _, p, _ in train_ex for a in p})
    best = None
    for a in acts:
        g = defaultdict(Counter)
        for _, p, y in train_ex:
            g[a in p][y] += 1
        lab = {k: c.most_common(1)[0][0] for k, c in g.items()}
        acc = sum(c[lab[k]] for k, c in g.items()) / len(train_ex)
        if best is None or acc > best[0]:
            best = (acc, a, lab)
    acc, a, lab = best
    default = Counter(y for _, _, y in train_ex).most_common(1)[0][0]
    pred = lambda p: lab.get(a in p, default)
    return {"activity": a, "if_present": lab.get(True), "if_absent": lab.get(False),
            "train_acc": acc, "test_correct": successes(pred, test_ex), "test_n": len(test_ex)}


def paired_gap(test_ex, pa, pb, unit, rng, n_boot=2000):
    d = np.array([(pa(p) == y) - (pb(p) == y) for _, p, y in test_ex], dtype=float)
    units = np.array([unit(c) for c, _, _ in test_ex])
    uniq, inv = np.unique(units, return_inverse=True)
    s = np.bincount(inv, weights=d)
    m = np.bincount(inv).astype(float)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = s[idx].sum(1) / m[idx].sum(1)
    return float(d.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975)), int(len(uniq))


def main(events_dir):
    plan = read_stage_b()
    conf = pd.read_csv("results/v2b_confirmation.csv")
    out = {"ceiling": [], "bpi19_per_order": [], "explanations": [], "fitted_gaps": []}
    rng = np.random.default_rng(SEED)
    for log in dict.fromkeys(p[0] for p in plan):
        traces, ex, cut, cut_dev, _ = prepare(log, events_dir)
        for _, point, learner in [p for p in plan if p[0] == log]:
            tr, te = window(ex[point], hi=cut), window(ex[point], lo=cut)
            c = conf[(conf.log == log) & (conf.point == point) & (conf.comparison == "primary_seq_vs_set")].iloc[0]
            out["ceiling"].append({"log": log, "point": point, "upper_end": c.upper_end,
                                   "ceiling_only": 1 - c.lb_set_cur_len, "decision": c.decision})
            seq = seq_predictor(learner, traces, cut, tr)
            set_rule = Majority(CHAINS["set_cur_len"]).fit(tr).predict
            # set rule or its length fallback, chosen on development data
            dfit, dval = window(ex[point], hi=cut_dev), window(ex[point], lo=cut_dev, hi=cut)
            a_set = accuracy(Majority(CHAINS["set_cur_len"]).fit(dfit).predict, dval)
            a_len = accuracy(Majority(CHAINS["length_only"]).fit(dfit).predict, dval)
            chosen = "set_cur_len" if a_set >= a_len else "length_only"
            set_or_len = Majority(CHAINS[chosen]).fit(tr).predict
            unit = (lambda cid: cid.split("_")[0]) if log == "BPI19" else (lambda cid: cid)
            g1 = paired_gap(te, seq, set_rule, unit, rng)
            g2 = paired_gap(te, seq, set_or_len, unit, rng)
            out["fitted_gaps"].append({"log": log, "point": point, "units": g1[3],
                                       "gap_vs_set": g1[0], "ci_lo": g1[1], "ci_hi": g1[2],
                                       "set_side_chosen_on_dev": chosen,
                                       "gap_vs_set_or_length": g2[0], "ci2_lo": g2[1], "ci2_hi": g2[2]})
            if c.decision == "gain ruled out":
                out["explanations"].append({"log": log, "point": point, **one_activity_rule(tr, te)})
            if log == "BPI19":
                po = lambda cid: cid.split("_")[0]
                by_po = defaultdict(list)
                for e in te:
                    by_po[po(e[0])].append(e)
                draws = []
                for k in range(51):  # draw 0 = the reported one, 1..50 = sensitivity
                    r = np.random.default_rng([SEED, k])
                    pick = [v[int(r.integers(len(v)))] for _, v in sorted(by_po.items())]
                    test_pos = {po(e[0]) for e in pick}
                    tr_k = [e for e in tr if po(e[0]) not in test_pos]
                    seq_k = seq_predictor(learner, traces, cut, tr_k)
                    draws.append(interval(tr_k, pick, seq_k, A_PRIMARY))
                d0 = draws[0]
                ups = np.array([d["upper_end"] for d in draws[1:]])
                out["bpi19_per_order"].append({
                    "point": point, "test_lines": len(te), "orders": len(by_po),
                    "train_examples_after_removal": len([e for e in tr if po(e[0]) not in by_po]),
                    **{k: d0[k] for k in d0},
                    "sens_upper_median": float(np.median(ups)), "sens_upper_min": float(ups.min()),
                    "sens_upper_max": float(ups.max()), "sens_share_below_margin": float((ups < MARGIN).mean())})
        print(log, "done", flush=True)
    json.dump(out, open("results/exploratory.json", "w"), indent=2, default=float)
    for k, v in out.items():
        print("==", k)
        print(pd.DataFrame(v).round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-dir", default="../bpi_events")
    main(ap.parse_args().events_dir)
