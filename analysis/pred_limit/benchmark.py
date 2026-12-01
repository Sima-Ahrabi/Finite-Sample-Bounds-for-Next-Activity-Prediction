"""Benchmark-aligned study (PREREGISTRATION_v2_stageA.md).

Preprocessing and temporal split follow the public code of Weytjens & Weber
(2026), github.com/hansweytjens/DavidGoliath, ppm/data_preparation
(re-implemented; parameters copied from their BENCHMARK_PARAMS).
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.stats import beta

from .abstractions import multiset, set_
from .generators import BOS, EOS

# ------------------------------------------------------------------ parameters
BENCHMARK_PARAMS = {  # copied from DavidGoliath ppm/data_preparation/data_preparation.py
    "BPI12": {"start_date": None, "end_date": "2012-02", "max_days": 32.28, "test_size": 0.2},
    "BPI15": {"start_date": "2010-10", "end_date": "2015-03", "max_days": 308.82, "test_size": 0.2},
    "BPI17": {"start_date": None, "end_date": "2017-01", "max_days": 47.81, "test_size": 0.2},
    "BPI19": {"start_date": "2018-01", "end_date": "2019-02", "max_days": 143.33, "test_size": 0.2},
    "BPI20PrepaidTravelCosts": {"start_date": None, "end_date": "2019-01", "max_days": 114.26, "test_size": 0.2},
    "BPI20TravelPermitData": {"start_date": None, "end_date": "2019-10", "max_days": 258.81, "test_size": 0.2},
    "BPI20RequestForPayment": {"start_date": None, "end_date": "2018-12", "max_days": 28.86, "test_size": 0.2},
}
VAL_SIZE = 0.1
LOG_FILES = {
    "BPI12": ["bpi2012"],
    "BPI15": [f"bpi2015_m{i}" for i in range(1, 6)],
    "BPI17": ["bpi2017"],
    "BPI19": ["bpi2019"],
    "BPI20PrepaidTravelCosts": ["bpi2020_ptc"],
    "BPI20TravelPermitData": ["bpi2020_tpd"],
    "BPI20RequestForPayment": ["bpi2020_rfp"],
}


# ------------------------------------------------------------------ bounds
def bo_lower(k: int, n: int, a: float) -> float:
    """Buehler-optimal lower bound for the AVERAGE success probability of n
    independent, non-identical Bernoulli trials with k successes
    (Mattner & Tasto 2015; closed form: Bancal & Sekatski 2022, Eq. 5 / Corollary 1).
    Valid for any 0 < a < 1; Buehler-optimal among monotone bounds based on k (the
    optimality statement covers a <= 1/4, which includes every level used here).
    An empty cohort (n = 0) gives the trivial bound 0: the accuracy itself is undefined."""
    _check_count(k, n, a)
    if n == 0 or k == 0:
        return 0.0
    a_star = float(beta.cdf((k - 1) / n, k, n - k + 1))
    if a <= a_star:
        return float(beta.ppf(a, k, n - k + 1))  # Clopper-Pearson branch
    return k / n - (1 - a) / (n * (1 - a_star))


def bo_upper(k: int, n: int, a: float) -> float:
    """Upper bound from the complementary count (n - k failures). n = 0 gives the trivial bound 1."""
    _check_count(k, n, a)
    if n == 0:
        return 1.0
    return 1.0 - bo_lower(n - k, n, a)


def _check_count(k, n, a):
    if not (0 <= k <= n):
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if not (0 < a < 1):
        raise ValueError(f"need 0 < a < 1, got a={a}")


# ------------------------------------------------------------------ data
def load_benchmark_log(log: str, events_dir: str) -> pd.DataFrame:
    frames = []
    files = LOG_FILES[log]
    for i, f in enumerate(files):
        d = pd.read_csv(f"{events_dir}/{f}.csv.gz", dtype=str, keep_default_na=False)
        if len(files) > 1:
            d["case"] = f"m{i + 1}_" + d["case"]  # documented deviation (2 BPI15 ids repeat)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    for col in ("case", "activity", "timestamp"):
        if (df[col] == "").any():
            raise ValueError(f"{log}: {int((df[col] == '').sum())} events have an empty '{col}'")
    has_lc = (df["lifecycle"] != "").any()
    df["label"] = df["activity"] + ("_" + df["lifecycle"] if has_lc else "")
    df["ts"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    df["file_order"] = df["file_order"].astype(int)
    p = BENCHMARK_PARAMS[log]
    # (1) more than 2 events
    size = df.groupby("case").size()
    df = df[df["case"].isin(size[size > 2].index)]
    df = df.sort_values(["case", "ts", "file_order"], kind="stable")
    # (2) date filters
    g = df.groupby("case")["ts"]
    if p["start_date"]:
        st = g.min().dt.tz_localize(None).dt.to_period("M").astype(str)
        df = df[df["case"].isin(st[st >= p["start_date"]].index)]
    if p["end_date"]:
        en = df.groupby("case")["ts"].max().dt.tz_localize(None).dt.to_period("M").astype(str)
        df = df[df["case"].isin(en[en <= p["end_date"]].index)]
    df = df.drop_duplicates(subset=["case", "label", "ts", "resource"])
    # (3) duration filter (outliers + right-censoring)
    agg = df.groupby("case")["ts"].agg(["min", "max"])
    dur = (agg["max"] - agg["min"]).dt.total_seconds() / 86400
    short = agg.index[np.isclose(dur, p["max_days"]) | (dur < p["max_days"])]
    df = df[df["case"].isin(short)]
    latest_start = df["ts"].max() - pd.Timedelta(p["max_days"], unit="D")
    smin = df.groupby("case")["ts"].min()
    df = df[df["case"].isin(smin[smin <= latest_start].index)]
    return df.reset_index(drop=True)


def nep_cut(ts: pd.Series, size: float):
    s = np.sort(ts.values)  # numpy datetime64, UTC
    return pd.Timestamp(s[int(len(s) * (1 - size))]).tz_localize("UTC")


def build_traces(df: pd.DataFrame):
    """case -> (labels tuple, timestamps array)."""
    out = {}
    for case, g in df.groupby("case", sort=False):
        out[case] = (tuple(g["label"]), g["ts"].values)
    return out


def all_point_examples(traces):
    """label -> list of (case, prefix up to first occurrence, target, target_time)."""
    res = defaultdict(list)
    for case, (lab, ts) in traces.items():
        seen = set()
        for i, x in enumerate(lab):
            if x in seen:
                continue
            seen.add(x)
            k = i + 1
            if k < len(lab):
                res[x].append((case, lab[:k], lab[k], ts[k]))
            else:
                res[x].append((case, lab[:k], EOS, ts[k - 1]))
    return res


def window(examples, lo=None, hi=None):
    """Examples whose target time t satisfies lo < t <= hi (None = open)."""
    lo = None if lo is None else np.datetime64(lo.tz_localize(None))
    hi = None if hi is None else np.datetime64(hi.tz_localize(None))
    out = []
    for c, p, y, t in examples:
        t = np.datetime64(pd.Timestamp(t).tz_localize(None)) if not isinstance(t, np.datetime64) else t
        if (lo is None or t > lo) and (hi is None or t <= hi):
            out.append((c, p, y))
    return out


def training_pairs(traces, hi):
    """(history with BOS, target) for every position whose target time <= hi."""
    hi = np.datetime64(hi.tz_localize(None))
    for lab, ts in traces.values():
        n = len(lab)
        tsn = ts.astype("datetime64[ns]")
        for j in range(1, n + 1):
            tt = tsn[j] if j < n else tsn[n - 1]
            if tt <= hi:
                yield (BOS,) + lab[:j], (lab[j] if j < n else EOS)


# ------------------------------------------------------------------ representations
def r_seq(p): return tuple(p)
def r_ms(p): return (multiset(p), p[-1])
def r_set(p): return (set_(p), p[-1], len(p))
def r_setc(p): return (set_(p), p[-1])
def r_len(p): return (p[-1], len(p))
def r_cur(p): return (p[-1],)


REPS = {"sequence": r_seq, "multiset_cur": r_ms, "set_cur_len": r_set}
CHAINS = {
    "current_only": [r_cur],
    "length_only": [r_len],
    "set_cur_len": [r_set, r_setc],
    "multiset_cur": [r_ms, r_set, r_setc],
    "seq_prefix_majority": [r_seq] + [(lambda k: (lambda p: tuple(p[-k:])))(k) for k in (5, 4, 3, 2, 1)],
}
COMPARISONS = {  # name: (rich, simple, reconstruction from simple to rich)
    "primary_seq_vs_set": ("sequence", "set_cur_len"),
    "order": ("sequence", "multiset_cur"),
    "repetitions": ("multiset_cur", "set_cur_len"),
}


def _top(c: Counter):
    return min(c.items(), key=lambda kv: (-kv[1], str(kv[0])))[0]


class Majority:
    def __init__(self, chain):
        self.chain = chain

    def fit(self, ex):
        self.tables = []
        for f in self.chain:
            tab = defaultdict(Counter)
            for _, p, y in ex:
                tab[f(p)][y] += 1
            self.tables.append((f, {s: _top(c) for s, c in tab.items()}))
        self.default = _top(Counter(y for _, _, y in ex)) if ex else EOS
        return self

    def predict(self, p):
        for f, tab in self.tables:
            s = f(p)
            if s in tab:
                return tab[s]
        return self.default


def accuracy(predict, ex):
    return float(np.mean([predict(p) == y for _, p, y in ex])) if ex else float("nan")


def successes(predict, ex):
    return int(sum(predict(p) == y for _, p, y in ex))


def oracle_successes(ex, f):
    g = defaultdict(Counter)
    for _, p, y in ex:
        g[f(p)][y] += 1
    return sum(max(c.values()) for c in g.values())


def reconstruction_errors(train, test, f_simple, f_rich):
    tab = defaultdict(Counter)
    for _, p, _ in train:
        tab[f_simple(p)][f_rich(p)] += 1
    m = {s: _top(c) for s, c in tab.items()}
    return int(sum(m.get(f_simple(p)) != f_rich(p) for _, p, _ in test))


def history_only_bound(test, f_simple, f_rich=r_seq):
    """Post-hoc comparator (added after the second technical review; not part of the frozen plan).

    For the FIXED cohort of observed test histories, the gain of the rich encoding over the
    simple one is at most the share of histories that differ from the most frequent rich
    history in their simple state:  D <= 1 - sum_s max_r n(s, r) / n.
    It needs no labels, no independence and no confidence correction, but it says nothing
    about new cases (their histories and frequencies are unknown).
    Returns (mismatches, n)."""
    counts = defaultdict(Counter)
    for _, p, _ in test:
        counts[f_simple(p)][f_rich(p)] += 1
    n = len(test)
    return n - sum(max(c.values()) for c in counts.values()), n
