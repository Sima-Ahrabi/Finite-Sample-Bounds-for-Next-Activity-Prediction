"""EXACT accuracy limit at a fixed prediction point, for each abstraction.

Enumerates every prefix of length t with its probability (DFS over the
generator), then for an abstraction R:

    A_R(t) = sum_s max_a Q(s, a) / sum_s sum_a Q(s, a),
    Q(s, a) = sum over prefixes p with R(p) = s of P(p) * P(a | p).

This is the best possible accuracy for a predictor that sees only R(prefix),
over cases that reach the point (length >= t).
"""
from collections import defaultdict

from .abstractions import ABSTRACTIONS
from .generators import EOS


def enumerate_point(gen, t, min_prob=0.0):
    """List of (prefix, probability of the prefix, next-symbol distribution)."""
    out = []
    stack = [((), 1.0)]
    while stack:
        prefix, p = stack.pop()
        if len(prefix) == t:
            out.append((prefix, p, gen.next_dist(prefix)))
            continue
        for a, q in gen.next_dist(prefix).items():
            if a == EOS or q <= 0 or p * q <= min_prob:
                continue
            stack.append((prefix + (a,), p * q))
    return out


def exact_limits(gen, t):
    pts = enumerate_point(gen, t)
    res = {"p_eligible": sum(p for _, p, _ in pts)}
    for name, f in ABSTRACTIONS.items():
        Q = defaultdict(lambda: defaultdict(float))
        for prefix, p, d in pts:
            s = f(prefix)
            for a, q in d.items():
                Q[s][a] += p * q
        res[name] = sum(max(v.values()) for v in Q.values()) / res["p_eligible"]
        res[f"n_states_{name}"] = len(Q)
    return res


def exact_limit_for(gen, t, f):
    """Exact best accuracy at fixed position t for any representation f(prefix)."""
    pts = enumerate_point(gen, t)
    Q = defaultdict(lambda: defaultdict(float))
    tot = 0.0
    for prefix, p, d in pts:
        tot += p
        for a, q in d.items():
            Q[f(prefix)][a] += p * q
    return sum(max(v.values()) for v in Q.values()) / tot


def exact_reconstruction_error(gen, t, g, f_simple, f_rich):
    """Exact P(g(f_simple(prefix)) != f_rich(prefix)) at fixed position t."""
    pts = enumerate_point(gen, t)
    tot = sum(p for _, p, _ in pts)
    return sum(p for prefix, p, _ in pts if g.get(f_simple(prefix)) != f_rich(prefix)) / tot
