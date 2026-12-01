"""Sanity tests for the revised pilot (v2). Run with:  python -m pytest -q"""
import numpy as np

from pred_limit.abstractions import multiset, sequence
from pred_limit.bounds import (MajorityRule, cp_lower, cp_upper, difference_interval,
                               oracle_successes, point_examples)
from pred_limit.exact import exact_limits
from pred_limit.generators import ChecklistGenerator, VLMCGenerator


def test_checklist_order_has_zero_value_and_repetitions_matter_at_t6():
    gen = ChecklistGenerator()
    for t in range(2, 7):
        r = exact_limits(gen, t)
        assert abs(r["sequence"] - r["multiset"]) < 1e-12
    assert exact_limits(gen, 6)["multiset"] - exact_limits(gen, 6)["set"] > 0.05


def test_exact_truth_matches_monte_carlo():
    gen, t = VLMCGenerator(), 3
    exact = exact_limits(gen, t)["sequence"]
    traces = gen.sample(60_000, np.random.default_rng(0))
    ex = point_examples(traces, t)
    mc = np.mean([gen.true_max_prob(p) for p, _ in ex])
    assert abs(exact - mc) < 0.01


def test_oracle_never_below_bayes_rule_on_same_cases():
    gen, t = VLMCGenerator(), 4
    ex = point_examples(gen.sample(3000, np.random.default_rng(1)), t)
    bayes = sum(gen.true_argmax(p) == y for p, y in ex)
    assert oracle_successes(ex, "sequence") >= bayes


def test_clopper_pearson_brackets_the_proportion():
    for x, n in [(0, 10), (3, 10), (10, 10), (512, 1000)]:
        assert cp_lower(x, n, 0.01) <= x / n <= cp_upper(x, n, 0.01)


def test_multiset_rule_ignores_order():
    train = [(("a", "b"), "x"), (("b", "a"), "x"), (("a", "b"), "y")]
    rule = MajorityRule("multiset").fit(train)
    assert rule.predict(("a", "b")) == rule.predict(("b", "a"))
    assert multiset(("a", "b")) == multiset(("b", "a")) and sequence(("a", "b")) != sequence(("b", "a"))


def test_difference_interval_is_ordered_and_non_negative():
    lo, hi = difference_interval({"lb": 0.70, "ub": 0.80}, {"lb": 0.65, "ub": 0.75})
    assert 0 <= lo <= hi
