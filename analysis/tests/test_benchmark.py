"""Tests for the benchmark-aligned study (bounds, filters, windows)."""
import itertools

import numpy as np
import pandas as pd

from pred_limit.benchmark import (EOS, all_point_examples, bo_lower, bo_upper, nep_cut,
                                  training_pairs, window)
from pred_limit.bounds import cp_lower


def poisson_binomial_pmf(ps):
    pmf = np.array([1.0])
    for p in ps:
        pmf = np.convolve(pmf, [1 - p, p])
    return pmf


def test_buehler_optimal_bounds_are_valid_for_non_identical_trials():
    n, a = 4, 0.1
    grid = [0.0, 0.05, 0.103, 0.3, 0.5, 0.8, 0.95, 1.0]
    for ps in itertools.product(grid, repeat=n):
        pmf, pbar = poisson_binomial_pmf(ps), float(np.mean(ps))
        cov_lo = sum(pmf[k] for k in range(n + 1) if bo_lower(k, n, a) <= pbar + 1e-12)
        cov_hi = sum(pmf[k] for k in range(n + 1) if bo_upper(k, n, a) >= pbar - 1e-12)
        assert cov_lo >= 1 - a - 1e-9 and cov_hi >= 1 - a - 1e-9


def test_clopper_pearson_can_fail_for_the_average_but_bo_does_not():
    # p = (0.103, 0, 0, 0): average 0.02575; Clopper-Pearson lower bound at k=1 (0.0260) is above it
    n, a, ps = 4, 0.1, (0.103, 0.0, 0.0, 0.0)
    pbar = np.mean(ps)
    assert cp_lower(1, n, a) > pbar          # CP misses whenever k = 1 (prob 0.103 > 0.1)
    assert bo_lower(1, n, a) <= pbar          # BO: a/n = 0.025 <= 0.02575


def test_bo_equals_clopper_pearson_away_from_the_edges():
    for k in (5, 50, 500):
        assert abs(bo_lower(k, 1000, 0.001) - cp_lower(k, 1000, 0.001)) < 1e-12
    assert abs(bo_lower(1, 100, 0.01) - 0.01 / 100) < 1e-12
    assert abs(bo_upper(99, 100, 0.01) - (1 - 0.01 / 100)) < 1e-12


def _toy_traces():
    t = lambda d: np.datetime64(f"2020-01-{d:02d}T00:00:00")
    return {"c1": (("a", "b", "c"), np.array([t(1), t(2), t(10)])),
            "c2": (("a", "c"), np.array([t(3), t(4)]))}


def test_examples_target_time_and_eos():
    ex = all_point_examples(_toy_traces())
    assert ("c1", ("a",), "b") == ex["a"][0][:3]
    eos = [e for e in ex["c"] if e[0] == "c2"][0]
    assert eos[2] == EOS and pd.Timestamp(eos[3]) == pd.Timestamp("2020-01-04")


def test_window_masks_targets_like_the_benchmark():
    ex = all_point_examples(_toy_traces())["b"]            # target c at day 10
    cut = pd.Timestamp("2020-01-05", tz="UTC")
    assert window(ex, hi=cut) == []                         # target after the cut: not in training
    assert len(window(ex, lo=cut)) == 1                     # but in the test cohort


def test_training_pairs_have_no_eos_for_cases_still_running_at_the_cut():
    cut = pd.Timestamp("2020-01-05", tz="UTC")
    pairs = list(training_pairs(_toy_traces(), cut))
    targets = [y for _, y in pairs]
    assert ("^", "a", "b", "c") not in [h for h, _ in pairs]    # c1 ends after the cut
    assert targets.count(EOS) == 1                                # only c2 ended before the cut


def test_nep_cut_is_80_percent_point():
    s = pd.Series(pd.date_range("2020-01-01", periods=10, freq="D", tz="UTC"))
    assert nep_cut(s, 0.2) == s.iloc[8]
