"""Change only the rich rule at process C, t=6, using the original 80 simulation splits."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    analysis, out = args.repo.resolve() / "analysis", args.out.resolve()
    sys.path.insert(0, str(analysis))
    os.chdir(analysis)
    import run_sim_final as s
    from pred_limit.benchmark import (
        CHAINS,
        Majority,
        r_set,
        oracle_successes,
        successes,
        bo_lower,
        bo_upper,
    )
    from pred_limit.bounds import point_examples
    from pred_limit.data import split_cases

    archive = pd.read_csv("results/exploratory_point_estimate_comparison_runs.csv")
    archive = archive.loc[(archive.process == "C") & (archive.t == 6)].set_index(
        ["n_cases", "rep"]
    )
    rows = []
    for (n_cases, rep), ref in archive.iterrows():
        gen = s.PROCESSES["C"]()
        rng = np.random.default_rng([7, list(s.PROCESSES).index("C"), n_cases, rep])
        train, test = split_cases(gen.sample(n_cases, rng), 0.5, rng)
        tr = [(i, p, y) for i, (p, y) in enumerate(point_examples(train, 6))]
        te = [(i, p, y) for i, (p, y) in enumerate(point_examples(test, 6))]
        n = len(te)
        o = oracle_successes(te, r_set)
        if n != int(ref.n_test) or o != int(ref.oracle_set_correct):
            raise ValueError(f"Split mismatch at {n_cases}, {rep}")
        model = Majority(CHAINS["multiset_cur"]).fit(tr).predict
        correct = {
            "paper_VLMC": int(ref.seq_rule_correct),
            "learned_multiset": successes(model, te),
            "known_generator_Bayes": successes(gen.true_argmax, te),
        }
        upper_red = bo_upper(o, n, s.A_RUN)
        for learner, count in correct.items():
            lower = max(0.0, bo_lower(count, n, s.A_RUN) - upper_red)
            if learner == "paper_VLMC" and abs(lower - ref.interval_lower_end) > 1e-12:
                raise ValueError("Original lower bound disagrees")
            rows.append(
                {
                    "n_cases": n_cases,
                    "rep": rep,
                    "n_test": n,
                    "learner": learner,
                    "correct": count,
                    "reduced_empirical_limit": o,
                    "lower_points": 100 * lower,
                    "supports_five": bool(lower > s.MARGIN),
                    "count_contrast_points": 100 * (count - o) / n,
                    "original_point_gap_points": 100 * ref.fitted_gap,
                }
            )
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
