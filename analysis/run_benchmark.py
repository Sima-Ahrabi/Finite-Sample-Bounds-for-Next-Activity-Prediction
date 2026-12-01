"""Benchmark-aligned study v2 (PREREGISTRATION_v2_stageA.md).

    python run_benchmark.py screen  --events-dir ../bpi_events   # development scores + test-period counts
    python run_benchmark.py confirm --events-dir ../bpi_events   # test cohorts (needs frozen Stage B)

`screen` writes results/v2b_screening.csv and a CANDIDATE Stage B plan in
results/stageB_candidate/; it compares the candidate with the frozen
PREREGISTRATION_v2_stageB.md and never overwrites it. Selection uses development
accuracies (targets before the cut) and, as the plan allows, the number of test-period
examples at each step (eligibility threshold and tie-break; no test labels).
`confirm` refuses to run unless both plan files match their frozen hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from pred_limit.benchmark import (CHAINS, COMPARISONS, REPS, Majority, accuracy, all_point_examples,
                                  bo_lower, bo_upper, build_traces, load_benchmark_log, nep_cut,
                                  oracle_successes, r_set, reconstruction_errors, successes,
                                  training_pairs, window)
from pred_limit.generators import BOS
from pred_limit.vlmc import VLMC

CONFIRMATORY = ["BPI12", "BPI15", "BPI17", "BPI19", "BPI20TravelPermitData", "BPI20RequestForPayment"]
DESCRIPTIVE = {"BPI20PrepaidTravelCosts": "Request For Payment APPROVED by ADMINISTRATION"}
EXCLUDED = {"BPI17": {"A_Complete_complete", "A_Validating_complete"}}
EXCLUDED_PREFIX = {"BPI20TravelPermitData": "Request For Payment"}
MIN_DEVFIT, MIN_DEVVAL, MIN_TEST = 200, 200, 300
MIN_GAIN, MAX_POINTS = 0.10, 2
ALPHA, MARGIN = 0.05, 0.05
A_PRIMARY = ALPHA / (12 * 5)   # study-wide: 12 primary intervals x 5 bounds
A_SECONDARY = ALPHA / (4 * 5)  # per log: <= 4 secondary intervals x 5 bounds


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check_frozen(path):
    """Content check only: a local hash cannot show WHEN a plan was written."""
    frozen = open(path.replace(".md", ".sha256")).read().split()[0]
    if sha(path) != frozen:
        raise RuntimeError(f"{path} changed after freezing (hash mismatch)")


def prepare(log, events_dir):
    df = load_benchmark_log(log, events_dir)
    cut = nep_cut(df["ts"], 0.2)
    cut_dev = nep_cut(df.loc[df["ts"] <= cut, "ts"], 0.1)
    traces = build_traces(df)
    ex = all_point_examples(traces)
    info = {"log": log, "cases": len(traces), "events": len(df), "cut": str(cut), "cut_dev": str(cut_dev)}
    return traces, ex, cut, cut_dev, info


def fit_rules(train_ex):
    return {name: Majority(chain).fit(train_ex) for name, chain in CHAINS.items()}


# ------------------------------------------------------------------ screening
def screen(events_dir):
    check_frozen("PREREGISTRATION_v2_stageA.md")
    rows, infos = [], []
    for log in CONFIRMATORY:
        t0 = time.time()
        traces, ex, cut, cut_dev, info = prepare(log, events_dir)
        vlmc = VLMC(max_depth=6, alpha=0.05, min_count=2).fit_pairs(training_pairs(traces, cut_dev))
        for x, e in ex.items():
            if x in EXCLUDED.get(log, set()) or (log in EXCLUDED_PREFIX and x.startswith(EXCLUDED_PREFIX[log])):
                continue
            fit_ex, val_ex = window(e, hi=cut_dev), window(e, lo=cut_dev, hi=cut)
            n_test = len(window(e, lo=cut))  # count only
            if len(fit_ex) < MIN_DEVFIT or len(val_ex) < MIN_DEVVAL or n_test < MIN_TEST:
                continue
            rules = fit_rules(fit_ex)
            acc = {k: accuracy(r.predict, val_ex) for k, r in rules.items()}
            acc["seq_vlmc"] = accuracy(lambda p: vlmc.predict((BOS,) + p), val_ex)
            hist = {k: acc[k] for k in ("set_cur_len", "multiset_cur", "seq_prefix_majority", "seq_vlmc")}
            gain = max(hist.values()) - acc["length_only"]
            rows.append({"log": log, "point": x, "n_devfit": len(fit_ex), "n_devval": len(val_ex),
                         "n_test": n_test, **{f"acc_{k}": v for k, v in acc.items()},
                         "gain_over_length": gain, "qualifies": gain >= MIN_GAIN,
                         "seq_learner": "vlmc" if acc["seq_vlmc"] >= acc["seq_prefix_majority"] else "prefix_majority"})
        info["seconds"] = round(time.time() - t0, 1)
        infos.append(info)
        print(info, flush=True)
    s = pd.DataFrame(rows)
    s["selected"] = False
    for log, g in s.groupby("log"):
        q = g[g.qualifies].sort_values(["gain_over_length", "n_test"], ascending=[False, False])
        s.loc[q.index[:MAX_POINTS], "selected"] = True
    s.to_csv("results/v2b_screening.csv", index=False)
    json.dump(infos, open("results/v2b_screening_info.json", "w"), indent=2, default=str)

    sel = s[s.selected]
    lines = ["# Pre-registration v2 — Stage B (selected points)", "",
             f"Produced by the frozen Stage A rule (`PREREGISTRATION_v2_stageA.md`, SHA-256 {sha('PREREGISTRATION_v2_stageA.md')}).",
             "Only development data were used (targets at or before the training cut). Frozen before any test-cohort outcome.", "",
             "| Log | Point (first occurrence) | Dev gain over length-only | Sequence learner | Test-cohort examples |",
             "|---|---|---|---|---|"]
    for r in sel.itertuples():
        lines.append(f"| {r.log} | `{r.point}` | {100 * r.gain_over_length:.1f} pts | {r.seq_learner} | {r.n_test} |")
    no_point = sorted(set(CONFIRMATORY) - set(sel.log))
    lines += ["", f"Logs with no qualifying point: {', '.join(no_point) if no_point else 'none'}.",
              "", "Descriptive only (not confirmatory): BPI20 Prepaid Travel Costs, pilot point "
              f"`{DESCRIPTIVE['BPI20PrepaidTravelCosts']}`, sequence learner: VLMC (as in the pilot)."]
    os.makedirs("results/stageB_candidate", exist_ok=True)
    cand = "results/stageB_candidate/PREREGISTRATION_v2_stageB.md"
    open(cand, "w").write("\n".join(lines) + "\n")
    if os.path.exists("PREREGISTRATION_v2_stageB.sha256"):
        frozen = open("PREREGISTRATION_v2_stageB.sha256").read().split()[0]
        status = "MATCHES" if sha(cand) == frozen else "DIFFERS FROM"
        print(f"candidate Stage B {status} the frozen plan ({frozen[:12]}...)")
    else:
        print("no frozen Stage B found; to freeze, copy the candidate and write its hash deliberately")
    print(sel[["log", "point", "gain_over_length", "seq_learner", "n_test"]].to_string(index=False))
    print("no qualifying point:", no_point)


# ------------------------------------------------------------------ confirmation
LEARNERS = {"vlmc", "prefix_majority"}


def read_stage_b(path="PREREGISTRATION_v2_stageB.md"):
    """Selected points and learners, read from the FROZEN (hash-checked) Stage B file."""
    out = []
    for line in open(path, encoding="utf-8"):
        if not line.startswith("| BPI"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 5 or cells[0] not in CONFIRMATORY:
            raise ValueError(f"malformed Stage B row: {line.strip()}")
        if cells[3] not in LEARNERS:
            raise ValueError(f"unknown learner {cells[3]!r} in Stage B row: {line.strip()}")
        if not cells[4].isdigit() or int(cells[4]) <= 0:
            raise ValueError(f"bad test count in Stage B row: {line.strip()}")
        out.append((cells[0], cells[1].strip("`"), cells[3]))
    if not out:
        raise ValueError(f"no selected points found in {path}")
    if len(set((l, p) for l, p, _ in out)) != len(out):
        raise ValueError(f"duplicate points in {path}")
    return out


def analyse(train_ex, test_ex, seq_predict, a):
    rules = fit_rules(train_ex)
    pred = {"sequence": seq_predict, "multiset_cur": rules["multiset_cur"].predict,
            "set_cur_len": rules["set_cur_len"].predict}
    n = len(test_ex)
    b = {}
    for name, f in REPS.items():
        o, s = oracle_successes(test_ex, f), successes(pred[name], test_ex)
        b[name] = {"ub": bo_upper(o, n, a), "lb": bo_lower(s, n, a), "oracle": o / n, "acc": s / n}
    out = {}
    for comp, (rich, simple) in COMPARISONS.items():
        err = reconstruction_errors(train_ex, test_ex, REPS[simple], REPS[rich])
        rec = bo_upper(err, n, a)
        lo = max(0.0, b[rich]["lb"] - b[simple]["ub"])
        hi_int = b[rich]["ub"] - b[simple]["lb"]
        hi = min(hi_int, rec)
        out[comp] = {"lower_end": lo, "upper_end": hi, "upper_end_interval_only": hi_int,
                     "recon_error_rate": err / n, "recon_ub": rec,
                     "decision": "gain ruled out" if hi < MARGIN else "meaningful gain" if lo > MARGIN else "inconclusive",
                     "gain_above_zero": lo > 0}
    baselines = {k: accuracy(rules[k].predict, test_ex) for k in ("current_only", "length_only")}
    return b, out, baselines


def confirm(events_dir):
    check_frozen("PREREGISTRATION_v2_stageA.md")
    check_frozen("PREREGISTRATION_v2_stageB.md")
    plan = [(log, point, learner, True) for log, point, learner in read_stage_b()]
    plan += [(log, pt, "vlmc", False) for log, pt in DESCRIPTIVE.items()]
    rows = []
    for log in dict.fromkeys(p[0] for p in plan):
        traces, ex, cut, _, info = prepare(log, events_dir)
        vlmc = None
        for _, point, learner, confirmatory in [p for p in plan if p[0] == log]:
            tr, te = window(ex[point], hi=cut), window(ex[point], lo=cut)
            if learner == "vlmc":
                vlmc = vlmc or VLMC(max_depth=6, alpha=0.05, min_count=2).fit_pairs(training_pairs(traces, cut))
                seq_predict = lambda p, v=vlmc: v.predict((BOS,) + p)
            else:
                seq_predict = Majority(CHAINS["seq_prefix_majority"]).fit(tr).predict
            for level, a in (("primary_studywide", A_PRIMARY), ("secondary_per_log", A_SECONDARY)):
                b, out, base = analyse(tr, te, seq_predict, a)
                comps = ["primary_seq_vs_set"] if level.startswith("primary") else ["order", "repetitions"]
                for comp in comps:
                    rows.append({"log": log, "point": point, "confirmatory": confirmatory, "level": level,
                                 "a_one_sided": a, "comparison": comp, "seq_learner": learner,
                                 "n_train": len(tr), "n_test": len(te), **out[comp],
                                 **{f"acc_{k}": v["acc"] for k, v in b.items()},
                                 **{f"oracle_{k}": v["oracle"] for k, v in b.items()},
                                 **{f"ub_{k}": v["ub"] for k, v in b.items()},
                                 **{f"lb_{k}": v["lb"] for k, v in b.items()},
                                 **{f"acc_{k}": v for k, v in base.items()}})
        print(log, "done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv("results/v2b_confirmation.csv", index=False)
    json.dump({"stageA_sha256": sha("PREREGISTRATION_v2_stageA.md"),
               "stageB_sha256": sha("PREREGISTRATION_v2_stageB.md"),
               "a_primary": A_PRIMARY, "a_secondary": A_SECONDARY},
              open("results/v2b_confirmation_info.json", "w"), indent=2)
    print(res[["log", "point", "comparison", "n_test", "lower_end", "upper_end", "decision"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["screen", "confirm"])
    ap.add_argument("--events-dir", default="../bpi_events")
    args = ap.parse_args()
    screen(args.events_dir) if args.mode == "screen" else confirm(args.events_dir)
