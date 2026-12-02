"""Explore one binary history feature at the selected BPI 2018 step."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path


def previous(prefix):
    return prefix[-2] if len(prefix) >= 2 else "<no previous activity>"


def most_common(labels):
    return min(labels, key=lambda a: (-labels[a], a))


def train_bit(rows, candidate):
    counts = [Counter(), Counter()]
    for _, prefix, label in rows:
        counts[int(previous(prefix) == candidate)][label] += 1
    default = most_common(counts[0] + counts[1])
    return [most_common(group) if group else default for group in counts]


def bit_score(rows, candidate, outputs):
    return sum(
        outputs[int(previous(prefix) == candidate)] == label
        for _, prefix, label in rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    analysis = args.repo.resolve() / "analysis"
    events, out = args.events.resolve(), args.out.resolve()
    sys.path.insert(0, str(analysis))
    os.chdir(analysis)
    import run_stageD_v5 as d
    from pred_limit.benchmark import all_point_examples, r_set, r_seq, oracle_successes

    d.check_plan(str(events), d.LOGS)
    log, step = "BPI18", "revoke decision_complete"
    units = d.unit_map(log, str(events))
    frame, _, _ = d.load(
        log, str(events), d.LOGS, units, d.load_roles(d.ASSIGNMENT, log)
    )
    local = frame.sort_values(["case", "file_order"], kind="stable").copy()
    local["file_order"] = local.groupby("case", sort=False).cumcount()
    eta = (
        0.05 / 15
    )  # as a descriptive sensitivity at the paper's original endpoint level
    results = []
    chosen = None
    for name, dataset, order in [
        ("file", frame, "file"),
        ("archived seed 1", frame, 1),
        ("archived seed 2", frame, 2),
        ("within-case seed 1", local, 1),
        ("within-case seed 2", local, 2),
    ]:
        split = d.prepare(dataset, order, units)
        extract = lambda part: all_point_examples(split[part])[step]
        training = d.strip(extract("train"))
        test = d.one_per_unit(extract("test"), units)
        if chosen is None:
            fit = d.strip(extract("devfit"))
            val = d.one_per_unit(extract("devval"), units)
            candidates = sorted({previous(p) for _, p, _ in fit})
            scores = {a: bit_score(val, a, train_bit(fit, a)) for a in candidates}
            chosen = min(candidates, key=lambda a: (-scores[a], a))
            setup = {
                "n_devfit": len(fit),
                "n_devvalidation": len(val),
                "candidate_validation_scores": scores,
                "chosen": chosen,
            }
        outputs = train_bit(training, chosen)
        seq = d.seq_predictor("prefix_majority", training, None)
        n = len(test)
        agree, seq_wins, bit_wins, both_wrong = 0, 0, 0, 0
        for _, p, y in test:
            bit_right, seq_right = outputs[int(previous(p) == chosen)] == y, seq(p) == y
            if bit_right and seq_right:
                agree += 1
            elif bit_right:
                bit_wins += 1
            elif seq_right:
                seq_wins += 1
            else:
                both_wrong += 1
        correct = agree + bit_wins
        oracle = oracle_successes(test, r_set)
        lower_bit = d.bo_lower(correct, n, eta)
        upper_red = d.bo_upper(oracle, n, eta)
        results.append(
            {
                "ordering": name,
                "n": n,
                "chosen_previous_activity": chosen,
                "outputs_false_true": outputs,
                "correct_bit": correct,
                "correct_sequence": agree + seq_wins,
                "empirical_set_correct": oracle,
                "set_states": len({r_set(p) for _, p, _ in test}),
                "sequence_states": len({r_seq(p) for _, p, _ in test}),
                "both_right": agree,
                "bit_only_right": bit_wins,
                "seq_only_right": seq_wins,
                "both_wrong": both_wrong,
                "exploratory_L_vs_set_points": 100 * (lower_bit - upper_red),
                "exploratory_ceiling_for_full_minus_bit_points": 100 * (1 - lower_bit),
            }
        )
    out.write_text(
        json.dumps({"development_selection": setup, "evaluations": results}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
