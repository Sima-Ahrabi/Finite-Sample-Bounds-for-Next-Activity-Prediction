"""EXPLORATORY: where the BPI 2018 gain at `revoke decision_complete` comes from (main Table 10).

    python -X utf8 run_revoke_example.py

Uses the held-out validation as frozen (results/local_validation/FROZEN_SELECTION.md): the same
units, roles, filters and examples, in file order. For the selected step it reports

- the next activity after each activity just before the step, for development examples (all
  examples of development units, as used for fitting) and for held-out test applicants (one
  example per applicant): main Table 10;
- the test accuracy of a development-fitted rule that uses only the activity just before the
  step (a majority rule on the last two labels, which at this step are the previous activity
  and the step itself), next to prefix majority;
- descriptive counts quoted in main Section 6.4: distinct prefixes, set + length states, test
  histories that contain both `decide` and `finish editing`, and steps that share their time
  stamp with the next event.

As a safety check the script refits prefix majority and stops unless its test count and the
number of test applicants equal those in results/local_validation/confirmation.csv.

Writes results/exploratory_revoke_example.csv (main Table 10) and
results/exploratory_revoke_example.json (the other counts). This analysis was designed after the
confirmatory held-out result and is exploratory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

import run_stageD_v5 as d
from pred_limit.benchmark import Majority, all_point_examples, r_set, successes

ROOT = Path(__file__).resolve().parent
LOG, STEP, ORDER = "BPI18", "revoke decision_complete", "file"
NAMED = ("decide_complete", "finish editing_complete")     # the two activities shown on their own


def previous_activity(prefix):
    """Activity just before the step (the prefix ends with the step itself)."""
    return prefix[-2] if len(prefix) >= 2 else None


def previous_activity_rule(train_ex):
    """Development-fitted majority rule on (previous activity, step); unseen -> overall majority."""
    return Majority([lambda p: tuple(p[-2:])]).fit(train_ex)


def group_of(prefix):
    a = previous_activity(prefix)
    return a if a in NAMED else "other"


def table_rows(train_ex, test_ex):
    """Rows of main Table 10: n and most frequent next label (with its share) by group."""
    rows = []
    for group in (*NAMED, "other"):
        row = {"activity_before_step": group}
        for part, ex in (("dev", train_ex), ("test", test_ex)):
            labels = Counter(y for _, p, y in ex if group_of(p) == group)
            n = sum(labels.values())
            top = min(labels.items(), key=lambda kv: (-kv[1], str(kv[0])))[0] if n else ""
            row.update({f"{part}_n": n, f"{part}_most_frequent_next": top,
                        f"{part}_most_frequent_next_pct": 100 * labels[top] / n if n else float("nan")})
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--events-dir", default=str(ROOT.parent / "stageD_events"))
    args = ap.parse_args()
    os.chdir(ROOT)
    d.check_plan(args.events_dir, d.LOGS)

    steps = [s for s in d.read_plan_b("results/local_validation/FROZEN_SELECTION.md")
             if s["log"] == LOG and s["step"] == STEP]
    if len(steps) != 1:
        sys.exit(f"{STEP} is not the selected {LOG} step of the frozen selection")
    planned = pd.read_csv("results/local_validation/confirmation.csv")
    ref = planned[(planned.step == STEP) & (planned.order.astype(str) == ORDER)].iloc[0]

    unit_of = d.unit_map(LOG, args.events_dir)
    df, _, _ = d.load(LOG, args.events_dir, d.LOGS, unit_of, d.load_roles(d.ASSIGNMENT, LOG))
    sp = d.prepare(df, ORDER, unit_of)
    ex_tr, ex_te = all_point_examples(sp["train"]), all_point_examples(sp["test"])
    train_ex = d.strip(ex_tr.get(STEP, []))
    test_ex = d.one_per_unit(ex_te.get(STEP, []), unit_of)

    n = len(test_ex)
    prefix_majority = successes(d.seq_predictor("prefix_majority", train_ex, None), test_ex)
    if steps[0]["seq_learner"] != "prefix_majority" or n != int(ref.n) or prefix_majority != int(ref.seq_rule_correct):
        sys.exit(f"examples differ from the held-out validation: n={n} (expected {int(ref.n)}), "
                 f"prefix majority {prefix_majority} (expected {int(ref.seq_rule_correct)})")
    previous_rule = successes(previous_activity_rule(train_ex).predict, test_ex)

    # time stamps of the step and of the next event, for the test examples kept
    ties = 0
    for case, p, _ in test_ex:
        ts = sp["test"][case][1]
        k = len(p)
        ties += int(k < len(ts) and ts[k - 1] == ts[k])
    other_dev = sorted({previous_activity(p) for _, p, _ in train_ex} - set(NAMED) - {None})
    other_test = sorted({previous_activity(p) for _, p, _ in test_ex} - set(NAMED) - {None})

    rows = table_rows(train_ex, test_ex)
    summary = {"log": LOG, "step": STEP, "order": ORDER, "test_applicants": n,
               "development_examples": len(train_ex),
               "previous_activity_rule_correct": previous_rule,
               "prefix_majority_correct": prefix_majority,
               "distinct_test_prefixes": len({p for _, p, _ in test_ex}),
               "set_length_states": len({r_set(p) for _, p, _ in test_ex}),
               "test_histories_with_decide_and_finish_editing":
                   sum(all(a in p for a in NAMED) for _, p, _ in test_ex),
               "test_steps_sharing_time_stamp_with_next_event": ties,
               "other_previous_activities_development": other_dev,
               "other_previous_activities_test": other_test}
    pd.DataFrame(rows).to_csv("results/exploratory_revoke_example.csv", index=False)
    with open("results/exploratory_revoke_example.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(pd.DataFrame(rows).to_string(index=False))
    print(f"previous-activity rule: {previous_rule} of {n} correct ({100 * previous_rule / n:.1f}%); "
          f"prefix majority: {prefix_majority}")
    for k in ("distinct_test_prefixes", "set_length_states", "test_histories_with_decide_and_finish_editing",
              "test_steps_sharing_time_stamp_with_next_event"):
        print(f"{k}: {summary[k]}")
    print(f"other previous activities: {len(other_dev)} in development, {len(other_test)} in test")


if __name__ == "__main__":
    main()
