"""Exact (finite-sample) bounds at a fixed prediction point.

Setting: independent cases from one population; one prediction per eligible
case (cases that reach the point); prediction point and abstraction fixed in
advance.

UPPER bound on the limit A_R (pooled, uses ALL cases)
    The test-set oracle for abstraction R predicts, for each state, the label
    most frequent among these same cases. On these cases it is correct at least
    as often as the best possible rule (the Bayes rule for R), whose number of
    successes is Binomial(n, A_R). Clopper-Pearson upper bound on the oracle's
    successes is therefore a valid (conservative) upper bound on A_R.

LOWER bound on the limit A_R (held-out)
    A rule trained on the training cases, using only R, has accuracy <= A_R.
    Its successes on independent test cases are Binomial(n_test, acc).
    Clopper-Pearson lower bound.

Interval for the difference D = A_rich - A_simple (rich keeps more information)
    lower end = LB(A_rich) - UB(A_simple), upper end = UB(A_rich) - LB(A_simple).
    Four one-sided bounds, each at level a; by the union bound the interval
    holds with probability >= 1 - 4a, even though the bounds share cases.
    D >= 0 always (the simple abstraction is a function of the rich one), so
    the lower end is cut at 0.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from scipy.stats import beta

from .abstractions import ABSTRACTIONS, CHAINS
from .generators import EOS


def cp_upper(x: int, n: int, a: float) -> float:
    return 1.0 if x >= n else float(beta.ppf(1 - a, x + 1, n - x))


def cp_lower(x: int, n: int, a: float) -> float:
    return 0.0 if x <= 0 else float(beta.ppf(a, x, n - x + 1))


def point_examples(traces, t):
    """One example per case that reaches the point: (prefix of length t, next)."""
    return [(tr[:t], tr[t] if t < len(tr) else EOS) for tr in traces if len(tr) >= t]


def oracle_successes(examples, abstraction: str) -> int:
    f = ABSTRACTIONS[abstraction]
    groups: dict = defaultdict(Counter)
    for p, y in examples:
        groups[f(p)][y] += 1
    return sum(max(c.values()) for c in groups.values())


def _top(counter: Counter) -> str:
    return min(counter.items(), key=lambda kv: (-kv[1], kv[0]))[0]


class MajorityRule:
    """Most frequent next symbol per state of the abstraction, with back-off
    along CHAINS[abstraction] and finally to the overall most frequent symbol."""

    def __init__(self, abstraction: str):
        self.chain = CHAINS[abstraction]

    def fit(self, examples):
        self.tables = []
        for name in self.chain:
            f = ABSTRACTIONS[name]
            tab: dict = defaultdict(Counter)
            for p, y in examples:
                tab[f(p)][y] += 1
            self.tables.append((f, {s: _top(c) for s, c in tab.items()}))
        overall = Counter(y for _, y in examples)
        self.default = _top(overall) if overall else EOS
        return self

    def predict(self, prefix):
        for f, tab in self.tables:
            s = f(prefix)
            if s in tab:
                return tab[s]
        return self.default


def limit_bounds(all_ex, train_ex, test_ex, abstraction: str, a: float, predict=None):
    """Upper bound (pooled oracle) and lower bound (held-out rule) on A_R.

    `predict` (optional): a predictor fixed in advance and trained only on
    training cases, that uses no more information than the abstraction
    (e.g. a VLMC on the sequence). Default: MajorityRule(abstraction).
    """
    ub = cp_upper(oracle_successes(all_ex, abstraction), len(all_ex), a)
    if predict is None:
        predict = MajorityRule(abstraction).fit(train_ex).predict
    s = sum(predict(p) == y for p, y in test_ex)
    lb = cp_lower(s, len(test_ex), a)
    return {"ub": ub, "lb": lb, "heldout_acc": s / max(len(test_ex), 1)}


def difference_interval(bounds_rich, bounds_simple):
    lo = max(0.0, bounds_rich["lb"] - bounds_simple["ub"])
    hi = bounds_rich["ub"] - bounds_simple["lb"]
    return lo, hi


def decide(lo: float, hi: float, margin: float = 0.05) -> str:
    if hi < margin:
        return "gain ruled out"
    if lo > margin:
        return "meaningful gain"
    return "inconclusive"
