import hashlib

import numpy as np

from pred_limit.benchmark import REPS
from pred_limit.exact import exact_limit_for
from pred_limit.generators import EOS, OrderGenerator
from run_stageC import one_line_per_order, purchase_order


def test_order_generator_exact_gain():
    for p in (0.6, 0.9):
        g = OrderGenerator(p_strong=p)
        gain = exact_limit_for(g, 4, REPS["sequence"]) - exact_limit_for(g, 4, REPS["set_cur_len"])
        assert abs(gain - (2 * p - 1) / 6) < 1e-12
        for t in (2, 3, 5):
            assert abs(exact_limit_for(g, t, REPS["sequence"]) - exact_limit_for(g, t, REPS["set_cur_len"])) < 1e-12


def test_order_generator_traces():
    traces = OrderGenerator().sample(200, np.random.default_rng(0))
    for tr in traces:
        assert len(tr) == 5 and tr[0] == "register" and sorted(tr[1:4]) == ["inspect", "price", "review"]
        assert tr[4] in ("accept", "reject") and EOS not in tr


def test_one_line_per_order_is_deterministic_and_complete():
    te = [(f"{po}_{line:05d}", ("a",), "b") for po in (3, 1, 2) for line in range(po)]
    pick1, orders1 = one_line_per_order(te, 0)
    pick2, _ = one_line_per_order(te, 0)
    assert pick1 == pick2
    assert orders1 == {"1", "2", "3"}
    assert [purchase_order(e[0]) for e in pick1] == ["1", "2", "3"]


def test_stageC_plan_is_frozen():
    frozen = open("PREREGISTRATION_v2_stageC.sha256").read().split()[0]
    assert hashlib.sha256(open("PREREGISTRATION_v2_stageC.md", "rb").read()).hexdigest() == frozen


def test_conditional_gain_on_balanced_histories_equals_population_gain():
    from itertools import permutations

    from run_sim_final import conditional_gain
    g = OrderGenerator(p_strong=0.9)
    te = [(i, ("register",) + perm, None) for i, perm in enumerate(permutations(OrderGenerator.TASKS))]
    assert abs(conditional_gain(g, te) - 0.8 / 6) < 1e-12
    assert conditional_gain(g, te[:1]) == 0.0  # one history: set and sequence see the same


def test_conditional_gain_matches_direct_formula_and_is_nonnegative():
    import run_sim_final
    from pred_limit.generators import VLMCGenerator
    g = VLMCGenerator()
    traces = g.sample(400, np.random.default_rng(3))
    from pred_limit.bounds import point_examples
    for t in (3, 4):
        te = [(i, p, y) for i, (p, y) in enumerate(point_examples(traces, t))]
        A = {}
        for name in ("sequence", "set_cur_len"):
            Q = {}
            for _, p, _ in te:
                q = Q.setdefault(REPS[name](p), {})
                for a, pa in g.next_dist(p).items():
                    q[a] = q.get(a, 0.0) + pa
            A[name] = sum(max(v.values()) for v in Q.values()) / len(te)
        d, corr = run_sim_final.conditional_gain_with_correction(g, te)
        assert d >= 0 and corr <= 0
        assert abs(d - max(A["sequence"] - A["set_cur_len"], 0.0)) < 1e-12


def test_order_generator_rejects_invalid_parameter():
    import pytest
    with pytest.raises(ValueError):
        OrderGenerator(p_strong=0.4)
