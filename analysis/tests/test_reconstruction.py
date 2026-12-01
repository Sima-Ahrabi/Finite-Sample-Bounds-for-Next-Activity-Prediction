"""Tests of the reconstruction bound and of the majority and oracle helpers."""
from collections import Counter, defaultdict

import numpy as np
import pytest

from pred_limit.exact import exact_limit_for, exact_reconstruction_error
from pred_limit.generators import ChecklistGenerator, VLMCGenerator
from pred_limit.benchmark import (COMPARISONS, REPS, Majority, CHAINS, oracle_successes,
                                  reconstruction_errors)

rep_multiset_cur, rep_set_cur_len = REPS["multiset_cur"], REPS["set_cur_len"]


@pytest.mark.parametrize("gen,t", [(VLMCGenerator(), 2), (VLMCGenerator(), 3), (VLMCGenerator(), 4),
                                   (ChecklistGenerator(), 5), (ChecklistGenerator(), 6)])
@pytest.mark.parametrize("comp", ["order", "repetitions"])
def test_reconstruction_error_bounds_the_gain_exactly(gen, t, comp):
    """Delta = A(rich) - A(simple) <= P(g(simple) != rich) for ANY fixed map g."""
    rich, simple = COMPARISONS[comp]
    f_rich, f_simple = REPS[rich], REPS[simple]
    traces = gen.sample(3000, np.random.default_rng(t))
    tab = defaultdict(Counter)
    for tr in traces:
        if len(tr) >= t:
            tab[f_simple(tr[:t])][f_rich(tr[:t])] += 1
    g = {s: c.most_common(1)[0][0] for s, c in tab.items()}
    delta = exact_limit_for(gen, t, f_rich) - exact_limit_for(gen, t, f_simple)
    err = exact_reconstruction_error(gen, t, g, f_simple, f_rich)
    assert -1e-12 <= delta <= err + 1e-12


def test_set_with_length_determines_counts_for_two_events():
    # at exactly two events, set + length determines the multiset -> repetitions value is 0
    for p in [("a", "a"), ("a", "b"), ("b", "a")]:
        s = rep_set_cur_len(p)
        candidates = {rep_multiset_cur(q) for q in [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]
                      if rep_set_cur_len(q) == s}
        assert len(candidates) == 1


def test_majority_backoff_uses_only_its_representation():
    ex = [(0, ("a", "b", "c"), "x"), (1, ("b", "a", "c"), "y"), (2, ("b", "a", "c"), "y")]
    rule = Majority(CHAINS["multiset_cur"]).fit(ex)
    # same multiset and current activity -> same prediction, whatever the order
    assert rule.predict(("a", "b", "c")) == rule.predict(("b", "a", "c"))


def test_reconstruction_errors_counts_unseen_states_as_errors():
    train = [(0, ("a", "b"), "x")]
    test = [(1, ("a", "b"), "x"), (2, ("c", "c"), "y")]
    assert reconstruction_errors(train, test, REPS["multiset_cur"], REPS["sequence"]) == 1


def test_oracle_on_examples_with_case_ids():
    ex = [(0, ("a",), "x"), (1, ("a",), "x"), (2, ("a",), "y")]
    assert oracle_successes(ex, REPS["sequence"]) == 2
