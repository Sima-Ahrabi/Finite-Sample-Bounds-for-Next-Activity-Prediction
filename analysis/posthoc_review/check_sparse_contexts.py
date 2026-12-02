"""One fixed prediction step. Vary only the number of possible reduced histories."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def draw(rng, n, groups):
    # The group identifies a uniform four-subset of document types. Its four labels
    # appear in canonical order, followed by the two review activities and the step.
    group = rng.integers(groups, size=n)
    route = rng.integers(2, size=n)  # two equiprobable orderings of the two reviews
    y = route ^ (rng.random(n) >= 0.9)
    return group, route, y


def counts(group, route, y, groups):
    return np.bincount(4 * group + 2 * route + y, minlength=4 * groups).reshape(
        groups, 2, 2
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve() / "analysis"))
    from pred_limit.benchmark import bo_lower, bo_upper

    n = 1000
    eta = 0.05 / 5  # one interval at one specified step in each log
    margin = 0.05
    rows = []
    for vocabulary in (8, 12, 16, 24):
        groups = math.comb(vocabulary, 4)
        for rep in range(200):
            rng = np.random.default_rng([20261202, vocabulary, rep])
            tr_group, tr_route, tr_y = draw(rng, n, groups)
            te_group, te_route, te_y = draw(rng, n, groups)
            train = counts(tr_group, tr_route, tr_y, groups)
            test = counts(te_group, te_route, te_y, groups)
            # Both fitted rules use only development data. Ties use the smaller index.
            seq_model = train.sum(axis=0).argmax(axis=1)
            red_model = train.sum(axis=1).argmax(axis=1)
            unseen = train.sum(axis=(1, 2)) == 0
            red_model[unseen] = train.sum(axis=(0, 1)).argmax()
            rec_map = train.sum(axis=2).argmax(axis=1)
            c_seq = int((seq_model[te_route] == te_y).sum())
            c_red = int((red_model[te_group] == te_y).sum())
            o_seq = int(test.max(axis=2).sum())
            o_red = int(test.sum(axis=1).max(axis=1).sum())
            m = int((unseen[te_group] | (rec_map[te_group] != te_route)).sum())
            lower = max(0.0, bo_lower(c_seq, n, eta) - bo_upper(o_red, n, eta))
            upper = min(
                bo_upper(o_seq, n, eta) - bo_lower(c_red, n, eta), bo_upper(m, n, eta)
            )
            decision = (
                "simplify"
                if upper < margin
                else "keep"
                if lower > margin
                else "inconclusive"
            )
            # Within a group the rich rule is 0.8 better on the minority route.
            history_bound = test.sum(axis=2).min(axis=1).sum() / n
            sample_gain = 0.8 * history_bound
            d_oracle = (o_seq - o_red) / n
            rows.append(
                {
                    "document_types": vocabulary,
                    "possible_reduced_states": groups,
                    "rep": rep,
                    "population_gain": 0.4,
                    "sample_gain": sample_gain,
                    "history_bound_H": history_bound,
                    "empirical_gap": d_oracle,
                    "point_decision": "keep"
                    if 20 * (o_seq - o_red) >= n
                    else "simplify",
                    "interval_decision": decision,
                    "fitted_gap": (c_seq - c_red) / n,
                    "L": lower,
                    "U": upper,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    for groups, rows in df.groupby("possible_reduced_states"):
        print(
            groups,
            "empirical simplify",
            (rows.point_decision == "simplify").sum(),
            "interval",
            rows.interval_decision.value_counts().to_dict(),
            "median contrasts",
            rows[["sample_gain", "empirical_gap"]].median().to_dict(),
            "population coverage",
            ((rows.L <= 0.4) & (rows.U >= 0.4)).sum(),
        )


if __name__ == "__main__":
    main()
