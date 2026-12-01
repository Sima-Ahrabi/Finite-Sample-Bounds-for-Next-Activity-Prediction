"""Variable-length Markov chain (VLMC) fitted with the Context algorithm.

Standard method (Rissanen 1983; Buhlmann & Wyner 1999):
1. Count next symbols for every context (suffix of the history) up to
   `max_depth`, keeping contexts seen at least `min_count` times.
2. Prune the tree from the leaves: a context c = (s, ...parent) is kept if
   one of its children is kept, or if
       Delta(c) = sum_a n(c, a) * log( P(a | c) / P(a | parent) )  >=  K,
   with K = 0.5 * chi2_{m-1}(1 - alpha), m = number of possible next symbols.
3. To predict, use the longest kept context that matches the history.

Probabilities use the Krichevsky-Trofimov estimator (add 1/2).

If you prefer your own VLMC implementation (e.g. the one in REMEMBER),
any object with fit / predict / proba / context methods can replace this one.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy.stats import chi2

from .predictors import _argmax, iter_training_pairs


class VLMC:
    def __init__(self, max_depth: int = 6, alpha: float = 0.05, min_count: int = 2, kt: float = 0.5):
        self.max_depth = max_depth
        self.alpha = alpha
        self.min_count = min_count
        self.kt = kt
        self.name = "vlmc"

    # ------------------------------------------------------------------
    def fit(self, traces):
        return self.fit_pairs(iter_training_pairs(traces))

    def fit_pairs(self, pairs):
        """Fit from explicit (history with BOS, target) pairs."""
        counts: dict[tuple, Counter] = defaultdict(Counter)
        for hist, tgt in pairs:
            for j in range(0, min(self.max_depth, len(hist)) + 1):
                counts[hist[len(hist) - j:]][tgt] += 1
        self.symbols = sorted({s for c in counts.values() for s in c})
        m = len(self.symbols)
        self.K = 0.5 * chi2.ppf(1 - self.alpha, df=max(m - 1, 1))

        totals = {c: sum(v.values()) for c, v in counts.items()}
        candidates = {c for c, n in totals.items() if n >= self.min_count or c == ()}

        def log_p(ctx):
            c = counts[ctx]
            n = totals[ctx]
            return {s: np.log((c.get(s, 0) + self.kt) / (n + self.kt * m)) for s in self.symbols}

        kept = {()}
        has_kept_child: set[tuple] = set()
        # leaves first: longest contexts first
        for ctx in sorted(candidates, key=len, reverse=True):
            if ctx == ():
                continue
            keep = ctx in has_kept_child
            if not keep:
                lp_c, lp_p = log_p(ctx), log_p(ctx[1:])
                delta = sum(n_a * (lp_c[s] - lp_p[s]) for s, n_a in counts[ctx].items())
                keep = delta >= self.K
            if keep:
                kept.add(ctx)
                has_kept_child.add(ctx[1:])

        self.counts = {c: counts[c] for c in kept}
        self.totals = {c: totals[c] for c in kept}
        self.kept = kept
        self.depth = max(len(c) for c in kept)
        return self

    # ------------------------------------------------------------------
    def context(self, hist):
        node: tuple = ()
        while len(node) < len(hist) and len(node) < self.max_depth:
            child = hist[len(hist) - len(node) - 1:]
            if child in self.kept:
                node = child
            else:
                break
        return node

    def proba(self, hist):
        ctx = self.context(hist)
        c, n, m = self.counts[ctx], self.totals[ctx], len(self.symbols)
        return {s: (c.get(s, 0) + self.kt) / (n + self.kt * m) for s in self.symbols}

    def predict(self, hist):
        return _argmax(self.counts[self.context(hist)])

    def max_proba(self, hist):
        ctx = self.context(hist)
        c, n, m = self.counts[ctx], self.totals[ctx], len(self.symbols)
        return (max(c.values()) + self.kt) / (n + self.kt * m)
