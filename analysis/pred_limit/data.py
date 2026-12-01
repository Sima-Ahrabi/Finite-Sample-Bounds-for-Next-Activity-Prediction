"""Turn traces into next-activity prediction examples, and split by case.

For a trace (a1, ..., an) we make n examples, as in Weytjens & Weber (2026):
    prefix (a1)          -> target a2
    prefix (a1, a2)      -> target a3
    ...
    prefix (a1, ..., an) -> target EOS   (case completion is also predicted)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .generators import BOS, EOS


@dataclass
class Examples:
    case: np.ndarray            # case index of each example (for case bootstrap)
    prefix: list[tuple]         # activities seen so far (no BOS)
    target: list[str]           # next activity or EOS

    def __len__(self):
        return len(self.target)

    def histories(self):
        """Prefix with BOS in front (what context models look at)."""
        return [(BOS,) + p for p in self.prefix]


def make_examples(traces: list[tuple[str, ...]]) -> Examples:
    case, prefix, target = [], [], []
    for i, tr in enumerate(traces):
        for k in range(1, len(tr) + 1):
            case.append(i)
            prefix.append(tr[:k])
            target.append(tr[k] if k < len(tr) else EOS)
    return Examples(np.asarray(case, dtype=int), prefix, target)


def split_cases(traces, test_frac: float, rng: np.random.Generator):
    """Random split by case (fine for simulated, i.i.d. cases).

    For real logs, use the time-based split of the benchmark you compare with.
    """
    idx = rng.permutation(len(traces))
    n_test = max(1, int(round(test_frac * len(traces))))
    test = [traces[i] for i in idx[:n_test]]
    train = [traces[i] for i in idx[n_test:]]
    return train, test


def load_csv_log(path: str, case_col="case:concept:name", act_col="concept:name",
                 time_col="time:timestamp") -> list[tuple[str, ...]]:
    """Load a real event log from CSV into a list of traces (sorted by time).

    Not used in the simulation pilot; here for week 2 (BPI logs).
    """
    import pandas as pd

    df = pd.read_csv(path)
    df[time_col] = pd.to_datetime(df[time_col], utc=True, format="mixed")
    df = df.sort_values([case_col, time_col], kind="stable")
    return [tuple(g[act_col].astype(str)) for _, g in df.groupby(case_col, sort=False)]
