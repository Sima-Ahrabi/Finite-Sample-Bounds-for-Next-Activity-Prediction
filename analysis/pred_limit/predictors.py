"""Simple next-activity predictors.

All predictors look only at the control flow: the history (BOS, a1, ..., ak).

* NGramBackoff(order=k)   : use the last k symbols; if that context was never
                            seen in training, back off to k-1, ..., 0.
* NGramBackoff(order=None): use the FULL prefix, backing off to shorter
                            suffixes when the full prefix is unseen
                            ("prefix-argmax with back-off").
* VLMC                    : see vlmc.py

Every predictor has: fit(traces), predict(history) -> symbol,
and proba(history) -> dict symbol -> probability.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from .generators import BOS, EOS


def _argmax(counter: Counter) -> str:
    # deterministic tie-break: highest count, then alphabetical
    return min(counter.items(), key=lambda kv: (-kv[1], kv[0]))[0]


def iter_training_pairs(traces):
    """Yield (history, target) for every prediction example in the traces."""
    for tr in traces:
        hist = (BOS,) + tr
        for k in range(1, len(tr) + 1):
            yield hist[: k + 1], (tr[k] if k < len(tr) else EOS)


class NGramBackoff:
    def __init__(self, order: int | None):
        self.order = order
        self.name = "prefix_argmax" if order is None else f"ngram_{order}"

    def fit(self, traces):
        counts: dict[tuple, Counter] = defaultdict(Counter)
        for hist, tgt in iter_training_pairs(traces):
            max_j = len(hist) if self.order is None else min(self.order, len(hist))
            for j in range(0, max_j + 1):
                counts[hist[len(hist) - j:]][tgt] += 1
        self.counts = dict(counts)
        self.symbols = sorted({s for c in counts.values() for s in c})
        return self

    def _context(self, hist):
        max_j = len(hist) if self.order is None else min(self.order, len(hist))
        for j in range(max_j, -1, -1):
            ctx = hist[len(hist) - j:]
            if ctx in self.counts:
                return ctx
        return ()

    def predict(self, hist):
        return _argmax(self.counts[self._context(hist)])

    def proba(self, hist):
        c = self.counts[self._context(hist)]
        n = sum(c.values())
        return {s: v / n for s, v in c.items()}
