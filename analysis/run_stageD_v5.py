"""Stage D, version 5: a fresh pre-registered confirmation on four public logs not used before
(PREREGISTRATION_stageD_v5.md). Versions 3 and 4 (run_stageD.py, run_stageD_v4.py and their
plans) are kept unchanged as development history; none was deposited or run on these logs.

    python run_stageD_v5.py assign  --events-dir ../stageD_events   # once, before the plan is frozen
    python run_stageD_v5.py dryrun  --events-dir ../bpi_events      # code check on BPI 2012 only (an old log)
    python run_stageD_v5.py screen  --events-dir ../stageD_events   # development units only -> Stage D-B
    python run_stageD_v5.py confirm --events-dir ../stageD_events   # test units, three tie orders

Design (plan, Sections 4-9):
- `assign` makes an explicit random assignment of whole units (a case; an applicant in
  BPI 2018), saved in a fixed file: it reads only unit identifiers, draws a 128-bit seed from
  the operating system's random source, and gives each unit two uniform numbers from
  numpy.random.default_rng(seed): test if the first < 0.20; else development-validation if
  the second < 0.10; else development-fit. It refuses to overwrite an existing assignment.
- A log with fewer than 300 units assigned to testing is infeasible; this uses the
  assignment file only (no event, no filter, no step).
- Fixed per-unit rules (more than two events, exact duplicates) are applied to every unit.
  The learned rules (duration limit and end of recording) use development units only and are
  then applied to every unit on its own.
- Screening fits and scores on development units only and freezes the chosen steps.
- Confirmation refits on all development units and computes the interval on the test units
  under three event orders, with per-bound level 0.05 / (5 x 3 x k).
`screen` and `confirm` refuse to run unless (1) the plan matches its frozen hash, (2) every
code file, the assignment file and every input file that the run reads from --events-dir is
listed in the plan and matches its SHA-256 (for .gz files: of the decompressed content), and
(3) DEPOSIT_stageD_v5.txt records the registration identifier and date. The dry run writes to
results/stageD_v5_dryrun/ (with its own assignment of BPI 2012 units) and refuses to read a
folder that holds any Stage D log.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import secrets
import time

import numpy as np
import pandas as pd

from pred_limit.benchmark import (CHAINS, Majority, accuracy, all_point_examples, bo_lower, bo_upper,
                                  build_traces, history_only_bound, oracle_successes, r_seq, r_set,
                                  reconstruction_errors, successes, training_pairs)
from pred_limit.generators import BOS
from pred_limit.vlmc import VLMC

PLAN = "PREREGISTRATION_stageD_v5.md"
PLAN_B = "PREREGISTRATION_stageD_v5_B.md"
DEPOSIT = "DEPOSIT_stageD_v5.txt"
ASSIGNMENT = "stageD_v5_assignment.csv.gz"     # project file, listed in the plan with its hash
OUT = "results/stageD_v5"
OUT_DRY = "results/stageD_v5_dryrun"
EVENTS_PREFIX = "events/"               # in the plan: a file inside --events-dir
LOGS = {"BPI13i": "bpi2013i", "BPI18": "bpi2018", "RTFM": "rtfm", "Sepsis": "sepsis"}
UNIT_FILES = {"BPI18": ("bpi2018_applicants.csv", "applicant")}
DRYRUN_LOGS = {"BPI12dry": "bpi2012"}
TIE_KEY = "pred-limit stage D v5"       # key of the tie-order hash (Section 6 of the plan)
TEST_SHARE, VAL_SHARE = 0.20, 0.10      # test units; development-validation share of the rest
ORDERS = ("file", 1, 2)                 # file order, then two keyed random orders of tied events
MIN_DEVFIT, MIN_DEVVAL = 200, 200       # screening (development data only)
MIN_TEST = 300                          # feasibility: units assigned to testing per log; test units per step
MIN_HIST_GAIN = 0.10                    # family R: history beats length-only by >= 10 points
MIN_CEILING_GAP = 0.10                  # family R: set learner below 90% on development data
MARGIN = 0.05
ALPHA = 0.05
Q_GRID = np.round(np.arange(0.950, 1.0000001, 0.001), 3)   # at most 5% of the longest development cases removed
FAR_FUTURE = pd.Timestamp("2262-01-01", tz="UTC")           # VLMC: use every position of the given cases


# ------------------------------------------------------------------ integrity checks
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def content_sha(path):
    """SHA-256 of a file; for .gz files, of the decompressed content (gzip stores a time
    stamp, so the same CSV converted twice gives different .gz bytes but the same content)."""
    if not str(path).endswith(".gz"):
        return sha(path)
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def input_files(files):
    """Every file the run reads from --events-dir: the converted logs and the unit tables."""
    names = [f"{name}.csv.gz" for name in files.values()]
    names += [UNIT_FILES[log][0] for log in files if log in UNIT_FILES]
    return names


def check_plan(events_dir, files):
    """The plan must match its frozen hash; every file it lists must match its hash. Files
    listed as `events/<name>` are checked inside events_dir, i.e. the exact files this run
    reads, and every input file of the run must be listed."""
    if not os.path.exists(PLAN + ".sha256"):
        raise RuntimeError(f"{PLAN} is not frozen (no {PLAN}.sha256)")
    frozen = open(PLAN + ".sha256").read().split()[0]
    if sha(PLAN) != frozen:
        raise RuntimeError(f"{PLAN} does not match its frozen hash")
    listed = re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|", open(PLAN).read(), flags=re.M)
    if not listed:
        raise RuntimeError("the plan lists no file hashes")
    data = {path[len(EVENTS_PREFIX):] for path, _ in listed if path.startswith(EVENTS_PREFIX)}
    missing = [n for n in input_files(files) if n not in data]
    if missing:
        raise RuntimeError(f"input files not listed in the plan: {missing}")
    if ASSIGNMENT not in {path for path, _ in listed}:
        raise RuntimeError(f"the assignment file {ASSIGNMENT} is not listed in the plan")
    for path, digest in listed:
        real = os.path.join(events_dir, path[len(EVENTS_PREFIX):]) if path.startswith(EVENTS_PREFIX) else path
        if not os.path.exists(real):
            raise RuntimeError(f"file listed in the plan is missing: {real}")
        if content_sha(real) != digest:
            raise RuntimeError(f"file differs from the hash in the plan: {real}")
    return frozen


def check_deposit(path=DEPOSIT):
    """Screening starts only after an independent deposit. The file must hold a line
    'identifier: <DOI or URL>' and a line 'date: YYYY-MM-DD' (not in the future)."""
    if not os.path.exists(path):
        raise RuntimeError(f"{path} is missing: deposit the plan first (plan, Section 0)")
    text = open(path).read()
    ident = re.search(r"^identifier:\s*(\S+)\s*$", text, flags=re.M)
    date = re.search(r"^date:\s*(\d{4}-\d{2}-\d{2})\s*$", text, flags=re.M)
    if not ident or not re.match(r"^(10\.\d{4,9}/\S+|https://\S+)$", ident.group(1)):
        raise RuntimeError(f"{path}: no valid 'identifier:' line (a DOI or an https URL)")
    if not date:
        raise RuntimeError(f"{path}: no valid 'date: YYYY-MM-DD' line")
    if pd.Timestamp(date.group(1)) > pd.Timestamp.now().normalize():
        raise RuntimeError(f"{path}: the deposit date {date.group(1)} is in the future")
    return ident.group(1), date.group(1)


# ------------------------------------------------------------------ random assignment (plan, Section 5, rule 6)
def units_of_log(events_dir, name, unit_file=None):
    """Unit identifiers only: the `case` column of the converted log; for a log with a unit
    table, the units of its cases. No other column is read."""
    cases = pd.unique(pd.read_csv(f"{events_dir}/{name}.csv.gz", usecols=["case"], dtype=str,
                                  keep_default_na=False)["case"])
    if unit_file is None:
        return sorted(cases)
    f, col = unit_file
    m = pd.read_csv(f"{events_dir}/{f}", usecols=["case", col], dtype=str, keep_default_na=False)
    if m["case"].duplicated().any() or (m[col] == "").any():
        raise ValueError(f"{f}: duplicate cases or empty {col}")
    missing = set(cases) - set(m["case"])
    if missing:
        raise ValueError(f"{len(missing)} cases of {name} are not in {f}")
    return sorted(pd.unique(m.loc[m["case"].isin(set(cases)), col]))


def make_assignment(units_by_log, seed):
    """Two uniform numbers per unit, from one generator, logs and units in sorted order:
    test if u1 < TEST_SHARE; else development-validation if u2 < VAL_SHARE; else development-fit."""
    rng = np.random.default_rng(seed)
    parts = []
    for log in sorted(units_by_log):
        units = list(units_by_log[log])
        u = rng.random((len(units), 2))
        role = np.where(u[:, 0] < TEST_SHARE, "test", np.where(u[:, 1] < VAL_SHARE, "devval", "devfit"))
        parts.append(pd.DataFrame({"log": log, "unit": units, "role": role}))
    return pd.concat(parts, ignore_index=True)


def write_assignment(events_dir, files, path, seed=None):
    """Draw the assignment once and save it. Refuses to overwrite an existing file."""
    if os.path.exists(path):
        raise RuntimeError(f"{path} exists: the assignment is drawn once and never redrawn")
    seed = secrets.randbits(128) if seed is None else int(seed)
    units = {log: units_of_log(events_dir, name, UNIT_FILES.get(log)) for log, name in files.items()}
    a = make_assignment(units, seed)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(a.to_csv(index=False).encode())
    counts = a.groupby(["log", "role"]).size().unstack(fill_value=0).to_dict(orient="index")
    info = {"file": os.path.basename(path), "seed": str(seed), "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "test_share": TEST_SHARE, "val_share_of_rest": VAL_SHARE, "units": counts,
            "content_sha256": content_sha(path)}
    json.dump(info, open(path.replace(".csv.gz", "_info.json"), "w"), indent=2)
    return a, info


def load_roles(path, log):
    a = pd.read_csv(path, dtype=str, keep_default_na=False)
    a = a[a["log"] == log]
    if a.empty:
        raise ValueError(f"{path}: no assignment for {log}")
    if a["unit"].duplicated().any() or not a["role"].isin(["test", "devval", "devfit"]).all():
        raise ValueError(f"{path}: duplicate units or unknown roles for {log}")
    return dict(zip(a["unit"], a["role"]))


def assigned_test_units(roles):
    return sum(r == "test" for r in roles.values())


def tie_key(*parts):
    """A number in [0, 1) from the keyed SHA-256 of the given parts (tie order only)."""
    h = hashlib.sha256("|".join([TIE_KEY, *map(str, parts)]).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def unit_of_case(case, unit_of):
    return case if unit_of is None else unit_of[case]


# ------------------------------------------------------------------ data
def read_log(name, events_dir, unit_of=None, roles=None, development_only=False):
    """Converted CSV -> events with coded labels; fixed per-case rules (more than two events,
    exact duplicates)."""
    path = f"{events_dir}/{name}.csv.gz"
    if development_only:
        # Stream the file, discard test rows by identifier before interpreting any event fields.
        chunks = []
        for chunk in pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=100_000):
            units = chunk["case"] if unit_of is None else chunk["case"].map(unit_of)
            role = units.map(roles)
            if role.isna().any():
                raise ValueError("events belong to units missing from the assignment or unit table")
            chunks.append(chunk.loc[role != "test"])
        d = pd.concat(chunks, ignore_index=True)
    else:
        d = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in ("case", "activity", "timestamp"):
        if (d[col] == "").any():
            raise ValueError(f"{name}: {int((d[col] == '').sum())} events have an empty '{col}'")
    # All four named logs have lifecycle values (fixed structural knowledge, plan §5).
    # The old BPI12 dry-run also has lifecycle values. Never infer this flag from test rows.
    d["label"] = d["activity"] + "_" + d["lifecycle"]
    d["ts"] = pd.to_datetime(d["timestamp"], utc=True, format="mixed")
    d["file_order"] = d["file_order"].astype(int)
    size = d.groupby("case").size()
    d = d[d["case"].isin(size[size > 2].index)]                       # (1) more than two events
    d = d.sort_values(["case", "ts", "file_order"], kind="stable")
    d = d.drop_duplicates(subset=["case", "label", "ts", "resource"])  # exact duplicate events
    return d.reset_index(drop=True)


def add_roles(df, unit_of, roles):
    """Role of every event, from the saved assignment of its unit."""
    units = df["case"] if unit_of is None else df["case"].map(unit_of)
    if units.isna().any():
        raise ValueError("cases without a unit in the unit table")
    role = units.map(roles)
    if role.isna().any():
        raise ValueError(f"{int(role.isna().sum())} events belong to units missing from the assignment")
    return df.assign(unit=units.values, role=role.values)


def _case_spans(df):
    codes, uniq = pd.factorize(df["case"])
    ts = df["ts"].values.astype("datetime64[ns]").astype(np.int64)
    start = np.full(len(uniq), np.iinfo(np.int64).max)
    end = np.full(len(uniq), np.iinfo(np.int64).min)
    np.minimum.at(start, codes, ts)
    np.maximum.at(end, codes, ts)
    return uniq, start, end


def choose_max_days(dev):
    """Duration limit from development cases only (plan, Section 5, rule 7). The end of the
    recording T is the last time stamp of the development cases. For each candidate limit d
    (development-case duration quantiles 0.950, ..., 1.000), a case is kept if it lasts at
    most d and starts at or before T - d. Take the limit that keeps the most development
    cases; ties go to the larger limit."""
    _, start, end = _case_spans(dev)
    t_end = int(end.max())
    dur = (end - start) / 86400e9
    day = 86400e9
    rows = []
    for q in Q_GRID[::-1]:                                           # larger limits first
        d = float(np.quantile(dur, q))
        keep = (np.isclose(dur, d) | (dur < d)) & (start <= t_end - d * day)
        rows.append((q, d, int(keep.sum())))
    tab = pd.DataFrame(rows, columns=["quantile", "max_days", "development_cases_kept"])
    best = tab.iloc[int(np.argmax(tab["development_cases_kept"].values))]   # first maximum = larger limit
    return float(best["max_days"]), float(best["quantile"]), tab, pd.Timestamp(t_end, tz="UTC")


def duration_filter(df, max_days, t_end):
    """Apply the development-chosen limit and end of recording to every case."""
    uniq, start, end = _case_spans(df)
    dur = (end - start) / 86400e9
    latest = int(t_end.value) - max_days * 86400e9
    keep = (np.isclose(dur, max_days) | (dur < max_days)) & (start <= latest)
    return df[df["case"].isin(set(uniq[keep]))].reset_index(drop=True)


def apply_order(df, order):
    """Order of events inside a case. 'file': (time stamp, position in the file).
    An integer seed: (time stamp, keyed hash of (seed, case, position in the file)), so only
    events with the same time stamp move, and a case's order depends on nothing else."""
    base = df.sort_values(["case", "ts", "file_order"], kind="stable").reset_index(drop=True)
    if order == "file":
        return base
    tied = np.flatnonzero(base.duplicated(["case", "ts"], keep=False).values)
    key = np.zeros(len(base))
    cases, pos = base["case"].values, base["file_order"].values
    key[tied] = [tie_key("tie", order, cases[i], pos[i]) for i in tied]
    base["tie"] = key
    return base.sort_values(["case", "ts", "tie"], kind="stable").reset_index(drop=True)


def unit_map(log, events_dir):
    if log not in UNIT_FILES:
        return None
    f, col = UNIT_FILES[log]
    m = pd.read_csv(f"{events_dir}/{f}", dtype=str, keep_default_na=False)
    if m["case"].duplicated().any() or (m[col] == "").any():
        raise ValueError(f"{f}: duplicate cases or empty {col}")
    return dict(zip(m["case"], m[col]))


def load(log, events_dir, files, unit_of, roles, development_only=False):
    """Read, attach the saved roles, choose the duration rule on development units, apply it
    to every unit on its own."""
    df0 = add_roles(read_log(files[log], events_dir, unit_of, roles, development_only), unit_of, roles)
    if df0.empty and development_only:
        return df0, {"log": log, "cases_before_duration_filter": 0, "max_days": None,
                     "quantile": None, "end_of_recording": None, "cases": 0, "events": 0,
                     "infeasible": "no development units"}, pd.DataFrame()
    if df0.empty:
        raise ValueError(f"{log}: no case with more than two events")
    dev = df0[df0["role"] != "test"]
    info = {"log": log, "cases_before_duration_filter": int(df0["case"].nunique())}
    if dev.empty:
        info.update(max_days=None, quantile=None, end_of_recording=None, cases=0, events=0,
                    infeasible="no development units")
        return df0.iloc[0:0], info, pd.DataFrame()
    max_days, q, tab, t_end = choose_max_days(dev)
    df = duration_filter(df0, max_days, t_end)
    info.update(max_days=max_days, quantile=q, end_of_recording=str(t_end),
                cases=int(df["case"].nunique()), events=len(df), infeasible=None)
    return df, info, tab


def prepare(df, order, unit_of):
    """Event order -> traces -> roles. Roles come from the unit identifiers, so they are the
    same under every order. 'infeasible' gives the reason when a log cannot be used."""
    df = apply_order(df, order)
    traces = build_traces(df)
    role = df.groupby("case", sort=False)["role"].first().to_dict()
    sp = {r: {c: v for c, v in traces.items() if role[c] == r} for r in ("devfit", "devval", "test")}
    sp["train"] = {**sp["devfit"], **sp["devval"]}
    units = {r: {unit_of_case(c, unit_of) for c in sp[r]} for r in ("devfit", "devval", "test")}
    assert not (units["test"] & (units["devfit"] | units["devval"])) and not (units["devfit"] & units["devval"])
    sp["units"] = {r: len(u) for r, u in units.items()}
    sp["infeasible"] = ("no development units after the filters" if not sp["train"] else
                        "no development-fit units after the filters" if not sp["devfit"] else None)
    return sp


def strip(examples_t):
    return [(c, p, y) for c, p, y, _ in examples_t]


def one_per_unit(examples_t, unit_of):
    """Keep one example per unit (e.g. applicant): the earliest target time, then the
    smallest case id. Without a unit map every case is its own unit."""
    if unit_of is None:
        return [(c, p, y) for c, p, y, _ in examples_t]
    best = {}
    for c, p, y, t in examples_t:
        u = unit_of[c]
        if u not in best or (t, c) < (best[u][3], best[u][0]):
            best[u] = (c, p, y, t)
    return [(c, p, y) for c, p, y, _ in sorted(best.values(), key=lambda e: (e[3], e[0]))]


# ------------------------------------------------------------------ learners
def fit_vlmc(traces):
    """VLMC on every position of the given (development) cases."""
    return VLMC(max_depth=6, alpha=0.05, min_count=2).fit_pairs(training_pairs(traces, FAR_FUTURE))


def seq_predictor(learner, train_ex, vlmc):
    if learner == "vlmc":
        return lambda p: vlmc.predict((BOS,) + p)
    if learner == "prefix_majority":
        return Majority(CHAINS["seq_prefix_majority"]).fit(train_ex).predict
    raise ValueError(f"unknown sequence learner {learner!r}")


def set_predictor(learner, train_ex):
    if learner not in ("set_cur_len", "length_only"):
        raise ValueError(f"unknown set learner {learner!r}")
    return Majority(CHAINS[learner]).fit(train_ex).predict


# ------------------------------------------------------------------ screening (development units only)
def screen_log(log, df, unit_of):
    sp = prepare(df[df["role"] != "test"], "file", unit_of)
    split = {"devfit_units": sp["units"]["devfit"], "devval_units": sp["units"]["devval"],
             "infeasible": sp["infeasible"]}
    if sp["infeasible"]:
        return [], split
    vlmc = fit_vlmc(sp["devfit"])
    ex_fit, ex_val = all_point_examples(sp["devfit"]), all_point_examples(sp["devval"])
    rows = []
    for x in sorted(set(ex_fit) | set(ex_val)):
        fit_ex = strip(ex_fit.get(x, []))
        val_ex = one_per_unit(ex_val.get(x, []), unit_of)
        if len(fit_ex) < MIN_DEVFIT or len(val_ex) < MIN_DEVVAL:
            continue
        a_pm = accuracy(seq_predictor("prefix_majority", fit_ex, None), val_ex)
        a_vl = accuracy(seq_predictor("vlmc", fit_ex, vlmc), val_ex)
        a_sc = accuracy(set_predictor("set_cur_len", fit_ex), val_ex)
        a_len = accuracy(set_predictor("length_only", fit_ex), val_ex)
        n = len(val_ex)
        rows.append({"log": log, "step": x, "n_devfit": len(fit_ex), "n_devval": n,
                     "acc_prefix_majority": a_pm, "acc_vlmc": a_vl, "acc_set_cur_len": a_sc, "acc_length_only": a_len,
                     "oracle_seq": oracle_successes(val_ex, r_seq) / n, "oracle_set": oracle_successes(val_ex, r_set) / n})
    return rows, split


def select_steps(s):
    """Two families per log, at most one step each (plan, Section 8)."""
    s = s.copy()
    s["seq_learner"] = np.where(s["acc_vlmc"] >= s["acc_prefix_majority"], "vlmc", "prefix_majority")
    s["set_learner"] = np.where(s["acc_set_cur_len"] >= s["acc_length_only"], "set_cur_len", "length_only")
    s["a_seq"] = s[["acc_vlmc", "acc_prefix_majority"]].max(axis=1)
    s["a_set"] = s[["acc_set_cur_len", "acc_length_only"]].max(axis=1)
    s["g_lower"] = s["a_seq"] - s["oracle_set"]          # development proxy for the lower end
    s["g_upper"] = s["oracle_seq"] - s["a_set"]          # development proxy for the upper end
    s["hist_gain"] = s[["a_seq", "a_set"]].max(axis=1) - s["acc_length_only"]
    s["family_G"] = s["g_lower"] >= MARGIN
    s["family_R"] = (s["hist_gain"] >= MIN_HIST_GAIN) & (1 - s["a_set"] >= MIN_CEILING_GAP) & (s["g_upper"] < MARGIN)
    s["selected"] = ""
    for log, g in s.groupby("log", sort=False):
        G = g[g.family_G].sort_values(["g_lower", "n_devval", "step"], ascending=[False, False, True])
        R = g[g.family_R].sort_values(["g_upper", "n_devval", "step"], ascending=[True, False, True])
        if len(G):
            s.loc[G.index[0], "selected"] = "G"
        if len(R):
            s.loc[R.index[0], "selected"] = "R"
    return s


def per_bound_level(k):
    return ALPHA / (5 * len(ORDERS) * max(k, 1))


def write_plan_b(sel, infos, plan_hash):
    k = len(sel)
    lines = ["# Stage D-B (version 5): chosen steps (written by `run_stageD_v5.py screen`)", "",
             f"Produced by the frozen Stage D rules (`{PLAN}`, SHA-256 {plan_hash}).",
             "Roles come from the saved random assignment. Only development units were used to",
             "set the duration limit and the end of the recording, fit learners, score",
             "candidates and choose steps. Frozen by the code before any test unit is examined.", "",
             (f"Primary intervals: k = {k}; three event orders; per-bound level 0.05/(5 x 3 x k) = {per_bound_level(k):.6g}."
              if k else "No step was chosen: nothing to confirm."),
             f"Feasibility check at confirmation: at least {MIN_TEST} test units at the step (file order); no replacement.", "",
             "| Log | Family | Step (coded label) | Sequence learner | Set learner | Dev lower-end proxy | Dev upper-end proxy | Dev-val units |",
             "|---|---|---|---|---|---|---|---|"]
    for r in sel.itertuples():
        lines.append(f"| {r.log} | {r.selected} | `{r.step}` | {r.seq_learner} | {r.set_learner} | "
                     f"{100 * r.g_lower:.1f} | {100 * r.g_upper:.1f} | {r.n_devval} |")
    lines += ["", "Duration limits chosen on development units by the plan's rule:", ""]
    for i in infos:
        rule = (f"max_days = {i['max_days']:.2f} (quantile {i['quantile']:.3f}), end of recording {i['end_of_recording']}; "
                f"{i['cases']} development cases, {i['events']} development events after the filters" if i.get("max_days") is not None else "no rule")
        lines.append(f"- {i['log']}: {rule}" + (f"; infeasible: {i['infeasible']}" if i.get("infeasible") else ""))
    return "\n".join(lines) + "\n"


def screen(events_dir, files, outdir, plan_b, plan_hash, assignment):
    os.makedirs(outdir, exist_ok=True)
    rows, infos = [], []
    for log in files:
        t0 = time.time()
        roles = load_roles(assignment, log)
        m = assigned_test_units(roles)
        if m < MIN_TEST:                 # from the assignment file only: no event is read
            info = {"log": log, "units_assigned_to_testing": m, "max_days": None,
                    "infeasible": f"fewer than {MIN_TEST} units assigned to testing", "seconds": 0.0}
            infos.append(info)
            print(info, flush=True)
            continue
        unit_of = unit_map(log, events_dir)
        df, info, tab = load(log, events_dir, files, unit_of, roles, development_only=True)
        info["units_assigned_to_testing"] = m
        tab.to_csv(f"{outdir}/duration_rule_{log}.csv", index=False)
        if info["infeasible"] is None:
            r, split = screen_log(log, df, unit_of)
            rows += r
            info.update(split)
        info["seconds"] = round(time.time() - t0, 1)
        infos.append(info)
        print(info, flush=True)
    cols = ["log", "step", "n_devfit", "n_devval", "acc_prefix_majority", "acc_vlmc",
            "acc_set_cur_len", "acc_length_only", "oracle_seq", "oracle_set"]
    s = select_steps(pd.DataFrame(rows, columns=cols))
    s.to_csv(f"{outdir}/screening.csv", index=False)
    json.dump(infos, open(f"{outdir}/screening_info.json", "w"), indent=2, default=str)
    sel = s[s.selected != ""]
    text = write_plan_b(sel, infos, plan_hash)
    if os.path.exists(plan_b):
        if open(plan_b).read() != text:
            raise RuntimeError(f"{plan_b} exists and differs from the new screening; not overwritten")
        print(f"{plan_b} already frozen and identical")
    else:
        open(plan_b, "w").write(text)
        open(plan_b + ".sha256", "w").write(f"{sha(plan_b)}  {os.path.basename(plan_b)}\n")
        print(f"froze {plan_b}")
    print(sel[["log", "selected", "step", "seq_learner", "set_learner", "g_lower", "g_upper", "n_devval"]].to_string(index=False))


# ------------------------------------------------------------------ confirmation
def read_plan_b(path):
    if sha(path) != open(path + ".sha256").read().split()[0]:
        raise RuntimeError(f"{path} does not match its frozen hash")
    rows = []
    for line in open(path):
        m = re.match(r"^\| (\S+) \| ([GR]) \| `(.+)` \| (vlmc|prefix_majority) \| (set_cur_len|length_only) \|.* \| (\d+) \|$", line.strip())
        if m:
            rows.append({"log": m.group(1), "family": m.group(2), "step": m.group(3), "seq_learner": m.group(4),
                         "set_learner": m.group(5), "n_devval": int(m.group(6))})
    keys = [(r["log"], r["step"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate steps in Stage D-B")
    return rows


def decide(lo, hi):
    return "ruled out" if hi < MARGIN else "supported" if lo > MARGIN else "inconclusive"


def interval(train_ex, test_ex, seq_predict, set_predict, a):
    n = len(test_ex)
    o_seq, o_set = oracle_successes(test_ex, r_seq), oracle_successes(test_ex, r_set)
    s_seq, s_set = successes(seq_predict, test_ex), successes(set_predict, test_ex)
    err = reconstruction_errors(train_ex, test_ex, r_set, r_seq)
    lo = max(0.0, bo_lower(s_seq, n, a) - bo_upper(o_set, n, a))
    hi_int = bo_upper(o_seq, n, a) - bo_lower(s_set, n, a)
    rec = bo_upper(err, n, a)
    hi = min(hi_int, rec)
    mism, _ = history_only_bound(test_ex, r_set)
    u0 = 1 - bo_lower(s_set, n, a)
    h = mism / n if n else 1.0
    return {"n": n, "oracle_seq_correct": o_seq, "oracle_set_correct": o_set, "seq_rule_correct": s_seq,
            "set_rule_correct": s_set, "recon_errors": err, "history_mismatches": mism,
            "lower_end": lo, "upper_end": hi, "upper_end_interval_only": hi_int, "recon_ub": rec,
            "ceiling_only": u0, "history_only": h, "decision": decide(lo, hi),
            # simple bounds that apply: new units min(U0, R); fixed cohort min(U0, R, H)
            "new_cases_simple_decision": "ruled out" if min(u0, rec) < MARGIN else "inconclusive",
            "fixed_cohort_simple_decision": "ruled out" if min(u0, rec, h) < MARGIN else "inconclusive",
            "fitted_gap": (s_seq - s_set) / n if n else float("nan")}


def confirmed(decisions):
    d = set(decisions)
    return d.pop() + " (confirmed)" if len(decisions) == len(ORDERS) and len(d) == 1 and decisions[0] in ("ruled out", "supported") else "not confirmed"


def added_value(rows, column):
    """Pre-specified: a confirmed 'ruled out' adds value if the simple comparator does not rule
    out under at least one order; a confirmed 'supported' always adds value."""
    final = rows[0]["confirmed_decision"]
    if final == "supported (confirmed)":
        return True
    if final == "ruled out (confirmed)":
        return any(r[column] != "ruled out" for r in rows)
    return False


def confirm(events_dir, files, outdir, plan_b, assignment):
    steps = read_plan_b(plan_b)
    k = len(steps)
    if k == 0:
        os.makedirs(outdir, exist_ok=True)
        pd.DataFrame(columns=["log", "step", "family", "order", "decision", "confirmed_decision"]).to_csv(f"{outdir}/confirmation.csv", index=False)
        pd.DataFrame(columns=["log", "step", "family", "confirmed_decision", "adds_value_new_cases", "adds_value_fixed_cohort"]).to_csv(f"{outdir}/confirmation_summary.csv", index=False)
        print("Stage D-B lists no step: nothing to confirm")
        return
    a = per_bound_level(k)               # k fixed by Stage D-B, before any test unit is examined
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for log in files:
        mine = [s for s in steps if s["log"] == log]
        if not mine:
            continue
        unit_of = unit_map(log, events_dir)
        df, info, _ = load(log, events_dir, files, unit_of, load_roles(assignment, log))
        feasible = {}
        for order in ORDERS:
            sp = prepare(df, order, unit_of)
            if sp["infeasible"]:            # cannot happen for a step chosen in screening
                for s in mine:
                    rows.append({**s, "order": str(order), "alpha_per_bound": a, "n": 0,
                                 "decision": f"not analysed ({sp['infeasible']})"})
                break
            ex_tr, ex_te = all_point_examples(sp["train"]), all_point_examples(sp["test"])
            if order == "file":         # feasibility, once, before any test outcome is computed
                for s in mine:
                    n = len(one_per_unit(ex_te.get(s["step"], []), unit_of))
                    feasible[s["step"]] = n >= MIN_TEST
                    if not feasible[s["step"]]:
                        rows.append({**s, "order": "file", "alpha_per_bound": a, "n": n,
                                     "decision": f"not analysed (fewer than {MIN_TEST} test units)"})
                        print(log, s["step"], f"not analysed: {n} test units", flush=True)
            todo = [s for s in mine if feasible[s["step"]]]
            if not todo:
                break
            vlmc = fit_vlmc(sp["train"]) if any(s["seq_learner"] == "vlmc" for s in todo) else None
            for s in todo:
                train_ex = strip(ex_tr.get(s["step"], []))
                test_ex = one_per_unit(ex_te.get(s["step"], []), unit_of)
                r = interval(train_ex, test_ex, seq_predictor(s["seq_learner"], train_ex, vlmc),
                             set_predictor(s["set_learner"], train_ex), a)
                rows.append({**s, "order": str(order), "alpha_per_bound": a, **r})
                print(log, s["step"], order, r["n"], f"L={100 * r['lower_end']:.2f} U={100 * r['upper_end']:.2f} "
                      f"U0={100 * r['ceiling_only']:.2f} R={100 * r['recon_ub']:.2f} H={100 * r['history_only']:.2f}"
                      f" -> {r['decision']}", flush=True)
    out = pd.DataFrame(rows)
    done = out[out["decision"].isin(["ruled out", "supported", "inconclusive"])]
    final = (done.groupby(["log", "step"], sort=False)["decision"].apply(lambda d: confirmed(list(d)))
             .rename("confirmed_decision").reset_index())
    out = out.merge(final, on=["log", "step"], how="left")
    out["confirmed_decision"] = out["confirmed_decision"].fillna(out["decision"])
    summary = []
    for (log, step), g in out.groupby(["log", "step"], sort=False):
        recs = g.to_dict("records")
        summary.append({"log": log, "step": step, "family": recs[0]["family"],
                        "confirmed_decision": recs[0]["confirmed_decision"],
                        "adds_value_new_cases": added_value(recs, "new_cases_simple_decision") if "new_cases_simple_decision" in g else False,
                        "adds_value_fixed_cohort": added_value(recs, "fixed_cohort_simple_decision") if "fixed_cohort_simple_decision" in g else False})
    out.to_csv(f"{outdir}/confirmation.csv", index=False)
    pd.DataFrame(summary).to_csv(f"{outdir}/confirmation_summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


# ------------------------------------------------------------------ main
def refuse_stage_d_folder(events_dir):
    """The dry run must never read a Stage D log."""
    found = [n for n in input_files(LOGS) if os.path.exists(os.path.join(events_dir, n))]
    if found:
        raise RuntimeError(f"the dry run must not read the Stage D logs; found {found} in {events_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["assign", "dryrun", "screen", "confirm"])
    ap.add_argument("--events-dir", required=True)
    args = ap.parse_args()
    if args.mode == "assign":
        _, info = write_assignment(args.events_dir, LOGS, ASSIGNMENT)
        print(json.dumps(info, indent=2))
        return
    if args.mode == "dryrun":
        refuse_stage_d_folder(args.events_dir)
        dry_assignment = f"{OUT_DRY}/assignment_BPI12dry.csv.gz"
        if not os.path.exists(dry_assignment):     # drawn once for the dry run, then reused
            write_assignment(args.events_dir, DRYRUN_LOGS, dry_assignment)
        plan_b = f"{OUT_DRY}/PLAN_B_dryrun.md"
        for f in (plan_b, plan_b + ".sha256"):
            if os.path.exists(f):
                os.remove(f)
        screen(args.events_dir, DRYRUN_LOGS, OUT_DRY, plan_b, "dry-run", dry_assignment)
        confirm(args.events_dir, DRYRUN_LOGS, OUT_DRY, plan_b, dry_assignment)
        return
    plan_hash = check_plan(args.events_dir, LOGS)
    check_deposit()
    if args.mode == "screen":
        if os.path.exists(PLAN_B) or os.path.exists(PLAN_B + ".sha256"):
            raise RuntimeError("Stage D-B already exists; preserve the frozen selection and use confirm")
        screen(args.events_dir, LOGS, OUT, PLAN_B, plan_hash, ASSIGNMENT)
    else:
        if not os.path.exists(PLAN_B) or f"SHA-256 {plan_hash})." not in open(PLAN_B).read():
            raise RuntimeError("Stage D-B missing or not linked to the current frozen plan")
        if any(os.path.exists(f"{OUT}/{name}") for name in ("confirmation.csv", "confirmation_summary.csv")):
            raise RuntimeError("Confirmation outputs already exist; do not overwrite registered results")
        steps = read_plan_b(PLAN_B)
        if any(x["log"] not in LOGS for x in steps):
            raise RuntimeError("Unknown log in Stage D-B")
        confirm(args.events_dir, LOGS, OUT, PLAN_B, ASSIGNMENT)


if __name__ == "__main__":
    main()
