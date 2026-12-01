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
