"""Regression tests for input checks, bound arguments and the history-only bound."""
import numpy as np
import pandas as pd
import pytest

from pred_limit.benchmark import (REPS, all_point_examples, bo_lower, bo_upper, build_traces, history_only_bound,
                                  r_set)


def _ex(prefixes):
    return [(f"c{i}", p, "y") for i, p in enumerate(prefixes)]


def test_history_only_one_to_one_is_zero():
    test = _ex([("a", "b", "c"), ("a", "c", "b"), ("b", "c")])
    assert history_only_bound(test, r_set) == (0, 3)


def test_history_only_two_sequences_in_one_simple_state():
    # (a, b, c) and (b, a, c) share the set {a, b, c}, current c and length 3
    test = _ex([("a", "b", "c")] * 3 + [("b", "a", "c")])
    assert history_only_bound(test, r_set) == (1, 4)


def test_history_only_bound_dominates_the_true_fixed_history_gain():
    from run_sim_final import conditional_gain
    from pred_limit.bounds import point_examples
    from pred_limit.generators import OrderGenerator
    g = OrderGenerator()
    traces = g.sample(300, np.random.default_rng(5))
    te = [(i, p, y) for i, (p, y) in enumerate(point_examples(traces, 4))]
    mism, n = history_only_bound(te, REPS["set_cur_len"])
    assert conditional_gain(g, te) <= mism / n + 1e-12


def test_tied_timestamps_can_change_the_target():
    # one case: x at t1, then y and z at the same time t2; file order decides what follows x
    rows = [("c", "x", 1, 0), ("c", "y", 2, 1), ("c", "z", 2, 2)]
    df = pd.DataFrame(rows, columns=["case", "label", "t", "file_order"])
    df["ts"] = pd.to_datetime(df["t"], unit="D", utc=True)
    a = all_point_examples(build_traces(df.sort_values(["case", "ts", "file_order"])))
    b = all_point_examples(build_traces(df.sort_values(["case", "ts", "file_order"], ascending=[True, True, False])))
    assert a["x"][0][2] == "y" and b["x"][0][2] == "z"


def test_split_by_order_is_disjoint():
    from run_stageC import split_by_order
    tr = [("1_a", ("s",), "y"), ("2_a", ("s",), "y"), ("3_a", ("s",), "y")]
    te = [("2_b", ("s",), "y"), ("2_c", ("s",), "y"), ("4_a", ("s",), "y")]
    pick, orders, train = split_by_order(tr, te, 0)
    assert orders == {"2", "4"} and len(pick) == 2
    assert [e[0] for e in train] == ["1_a", "3_a"]


def test_purchase_order_rejects_unexpected_ids():
    from run_stageC import purchase_order
    with pytest.raises(ValueError):
        purchase_order("4507000017")


def test_bounds_reject_invalid_counts():
    with pytest.raises(ValueError):
        bo_lower(5, 4, 0.05)
    with pytest.raises(ValueError):
        bo_upper(1, 4, 1.5)
    assert bo_lower(0, 0, 0.05) == 0.0 and bo_upper(0, 0, 0.05) == 1.0


def test_stage_c_interval_agrees_with_confirmation_analysis():
    """The two runners build the same primary interval from the same inputs."""
    from run_benchmark import A_PRIMARY, analyse
    from run_stageC import interval
    from pred_limit.benchmark import CHAINS, Majority
    rng = np.random.default_rng(11)
    acts = list("abcd")
    def sample(m, off):
        out = []
        for i in range(m):
            p = tuple(rng.choice(acts, size=3))
            y = "u" if (p[0] == "a") ^ (rng.random() < 0.2) else "v"
            out.append((f"{off}{i}_1", p, y))
        return out
    tr, te = sample(400, "t"), sample(300, "s")
    seq = Majority(CHAINS["seq_prefix_majority"]).fit(tr).predict
    _, out, _ = analyse(tr, te, seq, A_PRIMARY)
    r = interval(tr, te, seq, "set_cur_len", A_PRIMARY)
    assert out["primary_seq_vs_set"]["upper_end"] == pytest.approx(r["upper_end"], abs=1e-15)
    assert out["primary_seq_vs_set"]["lower_end"] == pytest.approx(r["lower_end"], abs=1e-15)


def test_check_frozen_raises():
    import os
    import tempfile
    from run_benchmark import check_frozen
    d = tempfile.mkdtemp()
    md, sh = os.path.join(d, "plan.md"), os.path.join(d, "plan.sha256")
    open(md, "w").write("x")
    open(sh, "w").write("0" * 64 + "  plan.md\n")
    with pytest.raises(RuntimeError):
        check_frozen(md)
