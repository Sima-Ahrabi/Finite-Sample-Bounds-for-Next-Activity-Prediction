"""Post hoc analyses (none of them is pre-specified in the frozen plans).

    python run_posthoc_review.py --events-dir ../bpi_events

Writes results/posthoc_review.json and prints the tables used in the paper.

1. History-only bound (no labels needed). For the fixed cohort of test histories,
       D <= 1 - sum_s max_r n(s, r) / n,
   where s runs over simple states and r over full sequences seen with that state.
   Computed for the 10 primary steps, the Stage C draws and the descriptive PTC step.
2. Same-timestamp ties: test examples whose step event and next event share a timestamp.
3. Tie-order sensitivity: events with equal (case, timestamp) are put in a seeded random
   order (seeds 1 and 2) instead of file order; the frozen learners are refitted and the
   primary interval, the fitted-model gap and the history-only bound are recomputed.
4. Population reading: the primary interval with case-disjoint training (every training
   example from a case that has a test example at the step is removed).
5. Secondary comparisons (order, repetitions) as registered, read from the confirmation file.
6. Overlap of Prepaid Travel Costs (PTC) with Travel Permit Data (TPD) under three counting rules.
7. Exact gains of checklist process C at t = 7 and 8 (beyond the tested positions).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from pred_limit.benchmark import (BOS, CHAINS, REPS, Majority, all_point_examples, build_traces,
                                  history_only_bound, load_benchmark_log, nep_cut, oracle_successes, r_seq,
                                  reconstruction_errors, successes, training_pairs, window)
from pred_limit.exact import exact_limit_for
from pred_limit.generators import EOS, ChecklistGenerator
from pred_limit.vlmc import VLMC
from run_benchmark import A_PRIMARY, DESCRIPTIVE, MARGIN, analyse, read_stage_b
from run_stageC import one_line_per_order, purchase_order


def history_only(test_ex, f_simple, f_rich=r_seq):
    """Mismatches of the best simple-state -> rich-state map on the observed histories."""
    mismatches, n = history_only_bound(test_ex, f_simple, f_rich)
    return {"mismatches": int(mismatches), "n": n, "bound": mismatches / n}


def counts(train_ex, test_ex, seq_predict):
    """Integer counts behind the primary bounds (so every rate can be traced)."""
    set_rule = Majority(CHAINS["set_cur_len"]).fit(train_ex).predict
    return {"n": len(test_ex),
            "oracle_sequence_correct": oracle_successes(test_ex, REPS["sequence"]),
            "oracle_set_correct": oracle_successes(test_ex, REPS["set_cur_len"]),
            "sequence_rule_correct": successes(seq_predict, test_ex),
            "set_rule_correct": successes(set_rule, test_ex),
            "reconstruction_errors_frozen_map": reconstruction_errors(train_ex, test_ex, REPS["set_cur_len"],
                                                                      REPS["sequence"])}


def ties(traces, test_ex_with_case_and_k):
    n_tie = 0
    for case, k, target in test_ex_with_case_and_k:
        ts = traces[case][1]
        if target != EOS and ts[k] == ts[k - 1]:
            n_tie += 1
    return n_tie


def step_positions(traces, point, cut):
    """(case, k, target) for the first occurrence of `point` with target time after the cut."""
    cut64 = np.datetime64(cut.tz_localize(None))
    out = []
    for case, (lab, ts) in traces.items():
        if point not in lab:
            continue
        k = lab.index(point) + 1
        t = ts[k] if k < len(lab) else ts[k - 1]
        if np.datetime64(pd.Timestamp(t).tz_localize(None)) > cut64:
            out.append((case, k, lab[k] if k < len(lab) else EOS))
    return out


def seq_rule(learner, traces, cut, train_ex, exclude_cases=None):
    if learner == "vlmc":
        if exclude_cases:
            traces = {c: v for c, v in traces.items() if c not in exclude_cases}
        v = VLMC(max_depth=6, alpha=0.05, min_count=2).fit_pairs(training_pairs(traces, cut))
        return lambda p: v.predict((BOS,) + p)
    return Majority(CHAINS["seq_prefix_majority"]).fit(train_ex).predict


def primary(train_ex, test_ex, seq_predict):
    b, out, _ = analyse(train_ex, test_ex, seq_predict, A_PRIMARY)
    o = out["primary_seq_vs_set"]
    return {"n": len(test_ex), "lower_end": o["lower_end"], "upper_end": o["upper_end"],
            "ceiling_only": 1 - b["set_cur_len"]["lb"], "decision": o["decision"],
            "fitted_gap": b["sequence"]["acc"] - b["set_cur_len"]["acc"],
            "recon_ub": o["recon_ub"], "upper_end_interval_only": o["upper_end_interval_only"]}


def prepare_frame(df):
    traces = build_traces(df)
    ex = all_point_examples(traces)
    cut = nep_cut(df["ts"], 0.2)
    return traces, ex, cut


def main(events_dir):
    plan = [(log, point, learner) for log, point, learner in read_stage_b()]
    plan_desc = [(log, pt, "vlmc") for log, pt in DESCRIPTIVE.items()]
    out = {"primary": [], "tie_sensitivity": [], "stage_c_history_only": [], "descriptive": []}
    for log in dict.fromkeys(p[0] for p in plan + plan_desc):
        base = load_benchmark_log(log, events_dir)
        traces, ex, cut = prepare_frame(base)
        for _, point, learner in [p for p in plan + plan_desc if p[0] == log]:
            confirmatory = (log, point, learner) in plan
            tr, te = window(ex[point], hi=cut), window(ex[point], lo=cut)
            pos = step_positions(traces, point, cut)
            assert len(pos) == len(te), (log, point, len(pos), len(te))
            h = history_only(te, REPS["set_cur_len"])
            h_order = history_only(te, REPS["multiset_cur"])
            row = {"log": log, "point": point, "learner": learner, "n_test": len(te),
                   "counts": counts(tr, te, seq_rule(learner, traces, cut, tr)),
                   "history_only": h["bound"], "history_only_mismatches": h["mismatches"],
                   "history_only_order": h_order["bound"], "ties": ties(traces, pos)}
            # population reading: case-disjoint training
            test_cases = {c for c, _, _ in te}
            tr_disjoint = [e for e in tr if e[0] not in test_cases]
            disj = primary(tr_disjoint, te, seq_rule(learner, traces, cut, tr_disjoint, test_cases))
            row.update({f"disjoint_{k}": v for k, v in disj.items()})
            row["disjoint_train_removed"] = len(tr) - len(tr_disjoint)
            (out["primary"] if confirmatory else out["descriptive"]).append(row)
            if log == "BPI19":
                for j, pt in enumerate(["Record Goods Receipt", "Vendor creates debit memo"]):
                    if pt == point:
                        pick, _ = one_line_per_order(te, j)
                        hc = history_only(pick, REPS["set_cur_len"])
                        out["stage_c_history_only"].append({"point": point, **hc})
            # tie-order sensitivity (all steps)
            for seed in (1, 2):
                df = base.copy()
                df["tie"] = np.random.default_rng(seed).random(len(df))
                df = df.sort_values(["case", "ts", "tie"], kind="stable").reset_index(drop=True)
                t2, ex2, cut2 = prepare_frame(df)
                if point not in ex2:
                    continue
                tr2, te2 = window(ex2[point], hi=cut2), window(ex2[point], lo=cut2)
                res = primary(tr2, te2, seq_rule(learner, t2, cut2, tr2))
                res["history_only"] = history_only(te2, REPS["set_cur_len"])["bound"]
                out["tie_sensitivity"].append({"log": log, "point": point, "seed": seed, **res})
        print(log, "done", flush=True)

    conf = pd.read_csv("results/v2b_confirmation.csv")
    sec = conf[conf.level == "secondary_per_log"][["log", "point", "comparison", "lower_end", "upper_end",
                                                    "upper_end_interval_only", "recon_ub", "decision"]]
    out["secondary"] = sec.to_dict(orient="records")

    # PTC / TPD overlap
    raw = {k: pd.read_csv(f"{events_dir}/{f}.csv.gz", dtype=str, keep_default_na=False)
           for k, f in (("ptc", "bpi2020_ptc"), ("tpd", "bpi2020_tpd"))}
    key = lambda d: list(zip(d["activity"], d["timestamp"], d["resource"]))
    ptc_keys, tpd_keys = key(raw["ptc"]), key(raw["tpd"])
    tpd_set, tpd_count = set(tpd_keys), Counter(tpd_keys)
    ptc_distinct = set(ptc_keys)
    ptc_count = Counter(ptc_keys)
    out["ptc_overlap"] = {
        "key": "(activity, timestamp, resource) in the raw converted logs",
        "distinct_ptc_signatures": len(ptc_distinct),
        "distinct_found_in_tpd": sum(k in tpd_set for k in ptc_distinct),
        "ptc_rows": len(ptc_keys),
        "rows_with_signature_in_tpd": sum(k in tpd_set for k in ptc_keys),
        "rows_matched_one_to_one": sum(min(c, tpd_count[k]) for k, c in ptc_count.items()),
    }

    g = ChecklistGenerator()
    out["checklist_gain_beyond_tested"] = {
        t: exact_limit_for(g, t, REPS["multiset_cur"]) - exact_limit_for(g, t, REPS["set_cur_len"])
        for t in (6, 7, 8)}
    out["checklist_gain_seq_vs_set"] = {
        t: exact_limit_for(g, t, REPS["sequence"]) - exact_limit_for(g, t, REPS["set_cur_len"]) for t in (6, 7, 8)}

    json.dump(out, open("results/posthoc_review.json", "w"), indent=2, default=float)
    pct = lambda x: round(100 * x, 2)
    print(pd.DataFrame(out["primary"]).assign(
        history_only=lambda d: d.history_only.map(pct), disjoint_upper_end=lambda d: d.disjoint_upper_end.map(pct),
        disjoint_ceiling_only=lambda d: d.disjoint_ceiling_only.map(pct))[
        ["log", "point", "n_test", "history_only_mismatches", "history_only", "ties", "disjoint_train_removed",
         "disjoint_upper_end", "disjoint_ceiling_only", "disjoint_decision"]].to_string(index=False))
    print(pd.DataFrame(out["tie_sensitivity"]).assign(
        upper_end=lambda d: d.upper_end.map(pct), fitted_gap=lambda d: d.fitted_gap.map(pct),
        history_only=lambda d: d.history_only.map(pct))[
        ["log", "point", "seed", "n", "fitted_gap", "upper_end", "history_only", "decision"]].to_string(index=False))
    for k in ("stage_c_history_only", "descriptive", "ptc_overlap", "checklist_gain_beyond_tested",
              "checklist_gain_seq_vs_set"):
        print("==", k, out[k])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-dir", default="../bpi_events")
    main(ap.parse_args().events_dir)
