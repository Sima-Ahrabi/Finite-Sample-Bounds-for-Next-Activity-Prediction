"""Simulated processes with KNOWN next-activity probabilities.

Each generator gives, for any prefix (sequence of activities seen so far),
the exact probability of every possible next symbol (an activity or EOS).
Because the truth is known, we can compute the true accuracy limit
(Bayes accuracy) and check every estimator against it.

Two generators:

* VLMCGenerator  - a random variable-length Markov chain (context depth <= 3).
                   This is a FAVOURABLE case for a VLMC-based estimator.
* LongRangeGenerator - a loan-like process where the case "type" is decided
                   by the FIRST activity, and it decides the outcome many
                   steps later, after a loop of random length. Short-memory
                   models cannot see this. This is a HARD case.
"""
from __future__ import annotations

import numpy as np

BOS = "^"  # start of trace (only used inside histories / contexts)
EOS = "$"  # end of trace (a possible prediction target)

MAX_TRACE_LEN = 500  # safety limit; never reached in practice


class Generator:
    """Base class: subclasses implement `next_dist(prefix)`."""

    name: str = "generator"
    activities: list[str]

    def next_dist(self, prefix: tuple[str, ...]) -> dict[str, float]:
        raise NotImplementedError

    # --- sampling -------------------------------------------------------
    def _cum(self, prefix):
        d = self.next_dist(prefix)
        syms = list(d.keys())
        cum = np.cumsum([d[s] for s in syms])
        cum[-1] = 1.0
        return syms, cum

    def sample(self, n_cases: int, rng: np.random.Generator) -> list[tuple[str, ...]]:
        traces = []
        for _ in range(n_cases):
            prefix: tuple[str, ...] = ()
            while True:
                syms, cum = self._cum(prefix)
                s = syms[int(np.searchsorted(cum, rng.random(), side="right"))]
                if s == EOS:
                    break
                prefix = prefix + (s,)
                if len(prefix) > MAX_TRACE_LEN:
                    raise RuntimeError("trace too long - check generator")
            traces.append(prefix)
        return traces

    # --- truth ------------------------------------------------------------
    def true_max_prob(self, prefix: tuple[str, ...]) -> float:
        return max(self.next_dist(prefix).values())

    def true_argmax(self, prefix: tuple[str, ...]) -> str:
        d = self.next_dist(prefix)
        return max(sorted(d), key=lambda s: d[s])


class VLMCGenerator(Generator):
    """Random variable-length Markov chain over `n_activities` activities.

    Contexts are suffixes of the history (BOS, a1, ..., ak), written
    oldest -> newest. The tree has depth <= max_depth. Each node has its own
    next-symbol distribution (Dirichlet over activities + an EOS probability).
    The context (BOS,) is the empty prefix: there EOS has probability 0, so
    every trace has at least one activity.

    Like real processes, cases usually end after some "closing" activities:
    contexts that end with one of the `n_end_activities` last activities get a
    high EOS probability; all other contexts get a small one.
    """

    def __init__(
        self,
        n_activities: int = 8,
        max_depth: int = 3,
        p_split: tuple[float, ...] = (1.0, 0.7, 0.5),
        dirichlet_alpha: float = 0.15,
        n_end_activities: int = 2,
        eos_end: tuple[float, float] = (0.6, 0.9),
        eos_other: tuple[float, float] = (0.02, 0.06),
        seed: int = 3,
    ):
        self.name = "vlmc_depth3"
        rng = np.random.default_rng(seed)
        self.activities = [chr(ord("A") + i) for i in range(n_activities)]
        self.end_activities = self.activities[-n_end_activities:]
        self.out_symbols = self.activities + [EOS]
        self.max_depth = max_depth
        self.tree: dict[tuple[str, ...], dict[str, float]] = {}

        def make_dist(ctx):
            p_act = rng.dirichlet([dirichlet_alpha] * n_activities)
            if ctx == (BOS,):
                eos = 0.0
            elif ctx and ctx[-1] in self.end_activities:
                eos = rng.uniform(*eos_end)
            else:
                eos = rng.uniform(*eos_other)
            d = {a: (1 - eos) * p for a, p in zip(self.activities, p_act)}
            d[EOS] = eos
            return d

        self.tree[()] = make_dist(())
        frontier = [()]
        while frontier:
            ctx = frontier.pop()
            depth = len(ctx)
            if depth >= max_depth or (ctx and ctx[0] == BOS):
                continue  # nothing can precede BOS
            if rng.random() > p_split[depth]:
                continue
            cands = self.activities + [BOS]
            size = int(rng.integers(2, len(cands) + 1))
            chosen = list(rng.choice(cands, size=size, replace=False))
            if depth == 0:
                # always model the first activity and the closing activities
                for must in [BOS, *self.end_activities]:
                    if must not in chosen:
                        chosen.append(must)
            for s in chosen:
                child = (s,) + ctx
                self.tree[child] = make_dist(child)
                frontier.append(child)

    def context_of(self, prefix: tuple[str, ...]) -> tuple[str, ...]:
        hist = (BOS,) + prefix
        node: tuple[str, ...] = ()
        while len(node) < len(hist):
            child = hist[-(len(node) + 1):]
            if child in self.tree:
                node = child
            else:
                break
        return node

    def next_dist(self, prefix):
        return self.tree[self.context_of(prefix)]

    def _cum(self, prefix):  # cached version for speed
        ctx = self.context_of(prefix)
        if not hasattr(self, "_cache"):
            self._cache = {}
        if ctx not in self._cache:
            d = self.tree[ctx]
            syms = list(d.keys())
            cum = np.cumsum([d[s] for s in syms])
            cum[-1] = 1.0
            self._cache[ctx] = (syms, cum)
        return self._cache[ctx]


class LongRangeGenerator(Generator):
    """Loan-like process with a long-range dependency.

    submit_online | submit_branch   (the case type, 50/50)
    register
    loop of random length: check_docs, request_info, receive_info, call_customer
        (local first-order structure; leave the loop with prob. `p_exit` per step)
    assess
    decide_fast | decide_standard   (depends on the TYPE: 0.9 / 0.1)
    notify_email | notify_letter    (depends on the TYPE: 0.9 / 0.1)
    archive (optional, 0.4)
    EOS

    The type is only visible in the first activity, many steps back.
    """

    LOOP = ("check_docs", "request_info", "receive_info", "call_customer")
    LOOP_T = {
        "register": {"check_docs": 0.6, "call_customer": 0.2, "request_info": 0.2},
        "check_docs": {"request_info": 0.5, "call_customer": 0.3, "check_docs": 0.2},
        "request_info": {"receive_info": 0.8, "call_customer": 0.2},
        "receive_info": {"check_docs": 0.6, "call_customer": 0.2, "request_info": 0.2},
        "call_customer": {"check_docs": 0.5, "request_info": 0.3, "call_customer": 0.2},
    }

    def __init__(self, p_online: float = 0.5, p_exit: float = 0.25, p_match: float = 0.9):
        self.name = "long_range"
        self.p_online = p_online
        self.p_exit = p_exit
        self.p_match = p_match
        self.activities = [
            "submit_online", "submit_branch", "register", *self.LOOP, "assess",
            "decide_fast", "decide_standard", "notify_email", "notify_letter", "archive",
        ]
        self.out_symbols = self.activities + [EOS]

    def next_dist(self, prefix):
        if not prefix:
            return {"submit_online": self.p_online, "submit_branch": 1 - self.p_online}
        online = prefix[0] == "submit_online"
        q = self.p_match if online else 1 - self.p_match
        last = prefix[-1]
        if last.startswith("submit"):
            return {"register": 1.0}
        if last == "register" or last in self.LOOP:
            d = {a: (1 - self.p_exit) * p for a, p in self.LOOP_T[last].items()}
            d["assess"] = self.p_exit
            return d
        if last == "assess":
            return {"decide_fast": q, "decide_standard": 1 - q}
        if last.startswith("decide"):
            return {"notify_email": q, "notify_letter": 1 - q}
        if last.startswith("notify"):
            return {EOS: 0.6, "archive": 0.4}
        if last == "archive":
            return {EOS: 1.0}
        raise ValueError(f"unknown activity {last!r}")


class OrderGenerator(Generator):
    """Process B: a designed case where ORDER matters at one step.

    register
    three tasks (review, inspect, price), each exactly once, in a uniformly random order
    decision: reject with prob. `p_strong` if inspect came before review,
              otherwise accept with prob. `p_strong`
    EOS

    At the decision step (t = 4) the set + current activity + length tells the
    order only when the last task is review or inspect (2 of 3 cases). So the
    exact gain of the full sequence there is (2 p_strong - 1) / 6 for
    0.5 <= p_strong <= 1 (13.3 points for p_strong = 0.9). At t = 2, 3 and 5 the gain is 0.
    """

    TASKS = ("review", "inspect", "price")

    def __init__(self, p_strong: float = 0.9):
        if not 0.5 <= p_strong <= 1:
            raise ValueError("p_strong must be in [0.5, 1] (below 0.5 the roles of accept/reject swap)")
        self.name = "order"
        self.p_strong = p_strong
        self.activities = ["register", *self.TASKS, "accept", "reject"]
        self.out_symbols = self.activities + [EOS]

    def next_dist(self, prefix):
        if not prefix:
            return {"register": 1.0}
        if prefix[-1] in ("accept", "reject"):
            return {EOS: 1.0}
        remaining = [a for a in self.TASKS if a not in prefix]
        if remaining:
            return {a: 1.0 / len(remaining) for a in remaining}
        if prefix.index("inspect") < prefix.index("review"):
            return {"reject": self.p_strong, "accept": 1 - self.p_strong}
        return {"accept": self.p_strong, "reject": 1 - self.p_strong}


class ChecklistGenerator(Generator):
    """Process C: a checklist where ORDER never matters, but REPETITIONS do.

    open
    four checks in any order (next new check chosen by fixed weights among the
        checks not yet done); after the first check, with prob. `p_redo` a check
        already done is repeated (chosen uniformly among the done checks)
    when all four checks are done: decision
        escalate with prob. 0.85 if check_income was repeated, else approve 0.85
    EOS

    The next activity depends only on the MULTISET of past activities, so the
    order of past activities has exactly zero predictive value. Among the tested
    positions t = 2..6, repetitions change the best accuracy only at t = 6
    (6.4 points); the generator allows more repeats, and exact enumeration gives
    8.4 points at t = 7 and 6.3 points at t = 8.
    """

    CHECKS = ("check_id", "check_income", "check_debt", "check_assets")
    WEIGHTS = {"check_id": 0.4, "check_income": 0.3, "check_debt": 0.2, "check_assets": 0.1}

    def __init__(self, p_redo: float = 0.3, p_strong: float = 0.85):
        self.name = "checklist"
        self.p_redo = p_redo
        self.p_strong = p_strong
        self.activities = ["open", *self.CHECKS, "approve", "escalate"]
        self.out_symbols = self.activities + [EOS]

    def next_dist(self, prefix):
        if not prefix:
            return {"open": 1.0}
        last = prefix[-1]
        if last in ("approve", "escalate"):
            return {EOS: 1.0}
        done = sorted(set(prefix) & set(self.CHECKS))
        remaining = [c for c in self.CHECKS if c not in done]
        if not remaining:
            if prefix.count("check_income") >= 2:
                return {"escalate": self.p_strong, "approve": 1 - self.p_strong}
            return {"approve": self.p_strong, "escalate": 1 - self.p_strong}
        d: dict[str, float] = {}
        p_new = 1.0 if not done else 1 - self.p_redo
        w = sum(self.WEIGHTS[c] for c in remaining)
        for c in remaining:
            d[c] = p_new * self.WEIGHTS[c] / w
        for c in done:
            d[c] = d.get(c, 0.0) + self.p_redo / len(done)
        return d
