"""Unit tests for the helper functions of the exploratory and summary scripts."""
import pytest

from run_all_steps_heldout import ambiguity
from run_compare_point_estimates import interval_outcome, outcome
from run_simulation_summary import r1


def test_threshold_outcomes():
    assert outcome(True, 0.10) == "correct"
    assert outcome(True, 0.01) == "wrong_keep"
    assert outcome(False, 0.064) == "wrong_simplify"
    assert outcome(False, 0.0) == "correct"


def test_interval_outcomes_use_the_decision():
    assert interval_outcome("inconclusive", 0.2) == "inconclusive"
    assert interval_outcome("gain ruled out", 0.133) == "wrong_simplify"
    assert interval_outcome("gain ruled out", 0.0) == "correct"
    assert interval_outcome("meaningful gain", 0.133) == "correct"
    assert interval_outcome("meaningful gain", 0.0) == "wrong_keep"


def test_ambiguity_counts_units_in_states_with_several_sequences():
    # ('a','b','c') and ('b','a','c') share set {a,b,c}, current c and length 3; ('a','c') is alone
    ex = [(1, ("a", "b", "c"), "x"), (2, ("b", "a", "c"), "y"), (3, ("a", "b", "c"), "x"), (4, ("a", "c"), "x")]
    assert ambiguity(ex) == pytest.approx(3 / 4)
    assert ambiguity([(1, ("a", "c"), "x"), (2, ("a", "c"), "y")]) == 0.0


def test_half_up_rounding():
    assert r1(44.85) == 44.9 and r1(0.04) == 0.0 and r1(7.149) == 7.1 and r1(-1.25) == -1.3


def test_hoeffding_comparison_helpers():
    from run_compare_hoeffding import ETA, decide, h_lower, h_upper, is_wrong, recover_failures
    from pred_limit.benchmark import bo_upper
    assert h_lower(0, 100) == 0.0 and h_upper(100, 100) == 1.0
    assert h_lower(50, 100) < 0.5 < h_upper(50, 100)
    for m, n in ((0, 436), (4, 436), (37, 1000)):
        assert recover_failures(bo_upper(m, n, ETA), n) == m
    assert decide(0.0, 0.049) == "gain ruled out" and decide(0.051, 0.2) == "meaningful gain"
    assert decide(0.0, 0.05) == "inconclusive" and decide(0.05, 0.2) == "inconclusive"
    assert is_wrong("gain ruled out", 0.064) and not is_wrong("gain ruled out", 0.0)
    assert is_wrong("meaningful gain", 0.0) and not is_wrong("meaningful gain", 0.133)


def test_revoke_example_previous_activity_rule():
    from run_revoke_example import previous_activity, previous_activity_rule, table_rows
    R = "revoke decision_complete"
    dev = [(1, ("x", "decide_complete", R), "calculate_complete"),
           (2, ("decide_complete", R), "calculate_complete"),
           (3, ("y", "finish editing_complete", R), "decide_complete"),
           (4, ("z", R), "calculate_complete"),
           (5, ("z", R), "begin payment_complete")]
    rule = previous_activity_rule(dev)
    assert rule.predict(("a", "decide_complete", R)) == "calculate_complete"
    assert rule.predict(("finish editing_complete", R)) == "decide_complete"
    assert rule.predict(("never seen", R)) == "calculate_complete"     # overall majority
    assert previous_activity((R,)) is None
    rows = {r["activity_before_step"]: r for r in table_rows(dev, dev[:3])}
    assert rows["decide_complete"]["dev_n"] == 2 and rows["other"]["dev_n"] == 2
    assert rows["other"]["test_n"] == 0
    assert rows["finish editing_complete"]["test_most_frequent_next_pct"] == 100.0
