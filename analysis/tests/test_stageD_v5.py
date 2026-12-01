"""Tests for run_stageD_v5.py (synthetic data only; the Stage D logs are never read here)."""
import gzip
import json

import numpy as np
import pandas as pd
import pytest

import run_stageD_v5 as D


def _log(spec, start="2020-01-01"):
    """spec: case -> list of (label, day offset). Returns a frame like read_log() output."""
    rows, k = [], 0
    for case, evs in spec.items():
        for lab, day in evs:
            rows.append((case, lab, "r", pd.Timestamp(start, tz="UTC") + pd.Timedelta(days=day), k))
            k += 1
    return pd.DataFrame(rows, columns=["case", "label", "resource", "ts", "file_order"])


def _write_assignment(path, rows):
    """rows: list of (log, unit, role); written like the real assignment file."""
    p = path / "assign.csv.gz"
    with gzip.GzipFile(p, "wb", mtime=0) as f:
        f.write(pd.DataFrame(rows, columns=["log", "unit", "role"]).to_csv(index=False).encode())
    return str(p)


def _roles(units, seed=7):
    return D.make_assignment({"L": sorted(units)}, seed).set_index("unit")["role"].to_dict()


# ------------------------------------------------------------------ random assignment (plan, Section 5, rule 6)
def test_assignment_shares_whole_units_and_reproducibility():
    units = [f"case{i}" for i in range(20000)]
    a = D.make_assignment({"L": units}, seed=123)
    share = a["role"].value_counts(normalize=True)
    assert abs(share["test"] - 0.20) < 0.01 and abs(share["devval"] - 0.08) < 0.01
    assert a.equals(D.make_assignment({"L": units}, seed=123))                  # same seed, same file
    assert not a["role"].equals(D.make_assignment({"L": units}, seed=124)["role"])
    spec = {f"c{i:04d}": [("a", i % 300), ("b", i % 300 + 1), ("c", i % 300 + 2)] for i in range(600)}
    unit_of = {f"c{i:04d}": f"u{i // 3}" for i in range(600)}
    df = D.add_roles(_log(spec), unit_of, _roles(set(unit_of.values())))
    assert (df.groupby("unit")["role"].nunique() == 1).all()                    # one role per unit


def test_assignment_reads_identifiers_only_and_is_never_redrawn(tmp_path):
    for sub, acts in (("a", ["s", "a", "b"]), ("b", ["x", "y", "z", "w"])):  # same cases, other events
        d = tmp_path / sub
        d.mkdir()
        rows = [(f"c{i}", act, "complete", "r", f"2020-01-0{j + 1}T00:00:00+00:00", 10 * i + j)
                for i in range(50) for j, act in enumerate(acts)]
        pd.DataFrame(rows, columns=["case", "activity", "lifecycle", "resource", "timestamp", "file_order"]) \
            .to_csv(d / "log.csv.gz", index=False)
    a1, info = D.write_assignment(str(tmp_path / "a"), {"L": "log"}, str(tmp_path / "a" / "as.csv.gz"), seed=5)
    a2, _ = D.write_assignment(str(tmp_path / "b"), {"L": "log"}, str(tmp_path / "b" / "as.csv.gz"), seed=5)
    assert a1.equals(a2) and info["seed"] == "5"
    assert info["content_sha256"] == D.content_sha(tmp_path / "a" / "as.csv.gz")
    assert sum(info["units"]["L"].values()) == 50
    with pytest.raises(RuntimeError, match="never redrawn"):
        D.write_assignment(str(tmp_path / "a"), {"L": "log"}, str(tmp_path / "a" / "as.csv.gz"))
    roles = D.load_roles(str(tmp_path / "a" / "as.csv.gz"), "L")
    assert roles == a1.set_index("unit")["role"].to_dict()


def test_units_missing_from_the_assignment_stop_the_run():
    df = _log({"c1": [("a", 0), ("b", 1), ("c", 2)], "c2": [("a", 0), ("b", 1), ("c", 2)]})
    with pytest.raises(ValueError, match="missing from the assignment"):
        D.add_roles(df, None, {"c1": "test"})


def test_per_bound_level_covers_three_orders():
    assert D.per_bound_level(4) == pytest.approx(0.05 / 60)
    assert D.per_bound_level(1) == pytest.approx(0.05 / 15)


# ------------------------------------------------------------------ duration rule (rule 7)
DUR_ROLES = _roles([f"c{i:04d}" for i in range(800)])


def _duration_log(seed=0, long_test=False):
    rng = np.random.default_rng(seed)
    spec = {}
    for i in range(800):
        case = f"c{i:04d}"
        s = float(rng.uniform(0, 300))
        d = float(rng.exponential(10)) + (200 if i < 20 else 0)       # a few very long cases
        if long_test and DUR_ROLES[case] == "test":
            d += 500                                                    # change only test cases
        spec[case] = [("a", s), ("b", s + d / 2), ("c", s + d)]
    return D.add_roles(_log(spec), None, DUR_ROLES)


def test_duration_rule_uses_development_cases_only_and_matches_filter():
    df = _duration_log()
    dev = df[df.role != "test"]
    max_days, q, tab, t_end = D.choose_max_days(dev)
    assert 0.95 <= q <= 1.0 and t_end == dev["ts"].max()
    dur = dev.groupby("case")["ts"].agg(lambda t: (t.max() - t.min()).total_seconds() / 86400)
    assert (dur > max_days + 1e-9).mean() <= 0.05 + 1e-12              # at most 5% removed by duration
    kept = D.duration_filter(df, max_days, t_end)
    kept_dev = kept[kept.role != "test"]["case"].nunique()
    assert kept_dev == tab.loc[tab["quantile"] == q, "development_cases_kept"].iloc[0]
    assert kept_dev == tab["development_cases_kept"].max()
    # making every test case much longer does not change the rule
    df2 = _duration_log(long_test=True)
    m2, q2, _, t2 = D.choose_max_days(df2[df2.role != "test"])
    assert (m2, q2, t2) == (max_days, q, t_end)
    # the same rule is applied to every case, test cases included: the long test cases are removed
    k2 = D.duration_filter(df2, m2, t2)
    assert (k2.groupby("case")["ts"].agg(lambda t: (t.max() - t.min()).total_seconds() / 86400) <= m2 + 1e-9).all()
    assert k2.query("role == 'test'")["case"].nunique() < df2.query("role == 'test'")["case"].nunique()
    assert k2.query("role != 'test'")["case"].nunique() == kept_dev


# ------------------------------------------------------------------ tie orders (plan, Section 6)
def test_apply_order_moves_only_tied_events_and_ignores_other_cases():
    df = _log({"x": [("a", 0), ("b", 1), ("c", 1), ("d", 1), ("e", 2)], "y": [("a", 0), ("b", 0), ("c", 3)]})
    f = D.apply_order(df, "file")
    assert list(f[f.case == "x"].label) == list("abcde")
    for seed in (1, 2):
        r1, r2 = D.apply_order(df, seed), D.apply_order(df, seed)
        assert list(r1.label) == list(r2.label)                       # deterministic
        x = list(r1[r1.case == "x"].label)
        assert x[0] == "a" and x[-1] == "e" and sorted(x[1:4]) == list("bcd")
        assert list(r1[r1.case == "y"].label)[-1] == "c"
        alone = D.apply_order(df[df.case == "x"], seed)              # without case y
        assert list(alone.label) == x
    orders = {tuple(D.apply_order(_log({f"c{i}": [("a", 0), ("b", 1), ("c", 1), ("d", 1)]}), s).label)
              for i in range(30) for s in (1, 2)}
    assert len(orders) > 1                                            # the keys really vary


# ------------------------------------------------------------------ selection and decisions (as v3)
def _screen_row(log, step, pm, vl, sc, ln, oseq, oset, n_devval=300):
    return {"log": log, "step": step, "n_devfit": 300, "n_devval": n_devval,
            "acc_prefix_majority": pm, "acc_vlmc": vl, "acc_set_cur_len": sc, "acc_length_only": ln,
            "oracle_seq": oseq, "oracle_set": oset}


def test_select_steps_families():
    rows = [
        _screen_row("L", "g1", 0.80, 0.82, 0.60, 0.55, 0.90, 0.70),   # G: lower proxy 12
        _screen_row("L", "g2", 0.80, 0.70, 0.60, 0.55, 0.90, 0.72),   # G: lower proxy 8
        _screen_row("L", "r1", 0.75, 0.74, 0.74, 0.60, 0.77, 0.76),   # R: hist 15, ceiling 26, upper 3
        _screen_row("L", "r2", 0.75, 0.74, 0.74, 0.60, 0.78, 0.76),   # R: upper 4
        _screen_row("L", "c1", 0.97, 0.96, 0.96, 0.80, 0.98, 0.97),   # ceiling would decide: not R
        _screen_row("L", "h1", 0.75, 0.74, 0.74, 0.70, 0.77, 0.76),   # history adds < 10: not R
    ]
    s = D.select_steps(pd.DataFrame(rows)).set_index("step")
    assert s.loc["g1", "selected"] == "G" and s.loc["r1", "selected"] == "R"
    assert (s.selected != "").sum() == 2
    assert not s.loc["c1", "family_R"] and not s.loc["h1", "family_R"]
    assert not (s.family_G & s.family_R).any()


def test_confirmed_requires_agreement_of_all_orders():
    assert D.confirmed(["ruled out"] * 3) == "ruled out (confirmed)"
    assert D.confirmed(["supported"] * 3) == "supported (confirmed)"
    assert D.confirmed(["ruled out", "ruled out", "inconclusive"]) == "not confirmed"
    assert D.confirmed(["inconclusive"] * 3) == "not confirmed"


def test_interval_matches_confirmation_analysis():
    from run_benchmark import A_PRIMARY, analyse
    from pred_limit.benchmark import CHAINS, Majority
    rng = np.random.default_rng(4)
    def sample(m, off):
        out = []
        for i in range(m):
            p = tuple(rng.choice(list("abcd"), size=3))
            out.append((f"{off}{i}", p, "u" if (p[0] == "a") ^ (rng.random() < 0.2) else "v"))
        return out
    tr, te = sample(400, "t"), sample(300, "s")
    seq = Majority(CHAINS["seq_prefix_majority"]).fit(tr).predict
    _, out, _ = analyse(tr, te, seq, A_PRIMARY)
    r = D.interval(tr, te, seq, D.set_predictor("set_cur_len", tr), A_PRIMARY)
    assert r["upper_end"] == pytest.approx(out["primary_seq_vs_set"]["upper_end"], abs=1e-15)
    assert r["lower_end"] == pytest.approx(out["primary_seq_vs_set"]["lower_end"], abs=1e-15)


# ------------------------------------------------------------------ integrity checks (as v3)
def test_check_plan_checks_the_files_this_run_reads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(D, "UNIT_FILES", {"L": ("units.csv", "applicant")})
    (tmp_path / "code.py").write_text("x = 1\n")
    ev, other = tmp_path / "events", tmp_path / "other"
    ev.mkdir(); other.mkdir()
    for d, content in ((ev, "case,applicant\nc1,u1\n"), (other, "case,applicant\nc1,u2\n")):
        (d / "log.csv.gz").write_bytes(gzip.compress(b"case,activity\n"))
        (d / "units.csv").write_text(content)
    def freeze(rows):
        (tmp_path / D.PLAN).write_text("# plan\n\n" + "".join(f"| `{p}` | `{h}` |\n" for p, h in rows))
        (tmp_path / (D.PLAN + ".sha256")).write_text(f"{D.sha(tmp_path / D.PLAN)}  {D.PLAN}\n")
    _write_assignment(tmp_path, [("L", "u1", "test")])
    (tmp_path / "assign.csv.gz").rename(tmp_path / D.ASSIGNMENT)
    rows = [("code.py", D.sha(tmp_path / "code.py")),
            ("events/log.csv.gz", D.content_sha(ev / "log.csv.gz")),
            ("events/units.csv", D.sha(ev / "units.csv")),
            (D.ASSIGNMENT, D.content_sha(tmp_path / D.ASSIGNMENT))]
    freeze(rows)
    files = {"L": "log"}
    assert D.check_plan(str(ev), files) == D.sha(tmp_path / D.PLAN)
    with pytest.raises(RuntimeError, match="differs"):
        D.check_plan(str(other), files)
    freeze(rows[:2] + rows[3:])
    with pytest.raises(RuntimeError, match="not listed"):
        D.check_plan(str(ev), files)
    freeze(rows)
    (tmp_path / "code.py").write_text("x = 2\n")
    with pytest.raises(RuntimeError, match="differs"):
        D.check_plan(str(ev), files)


def test_check_deposit(tmp_path):
    p = tmp_path / D.DEPOSIT
    with pytest.raises(RuntimeError, match="missing"):
        D.check_deposit(str(p))
    p.write_text("identifier: \ndate: 2026-11-27\n")
    with pytest.raises(RuntimeError, match="identifier"):
        D.check_deposit(str(p))
    p.write_text("identifier: https://osf.io/abcde\ndate: 2999-01-01\n")
    with pytest.raises(RuntimeError, match="future"):
        D.check_deposit(str(p))
    p.write_text("identifier: 10.17605/OSF.IO/ABCDE\ndate: 2026-11-27\n")
    assert D.check_deposit(str(p)) == ("10.17605/OSF.IO/ABCDE", "2026-11-27")


def test_read_plan_b_round_trip(tmp_path):
    sel = pd.DataFrame([{"log": "L", "selected": "G", "step": "A_x complete", "seq_learner": "vlmc",
                         "set_learner": "length_only", "g_lower": 0.12, "g_upper": 0.3, "n_devval": 456}])
    p = tmp_path / "b.md"
    p.write_text(D.write_plan_b(sel, [], "h"))
    (tmp_path / "b.md.sha256").write_text(D.sha(p) + "  b.md\n")
    assert D.read_plan_b(str(p)) == [{"log": "L", "family": "G", "step": "A_x complete", "seq_learner": "vlmc",
                                      "set_learner": "length_only", "n_devval": 456}]
    assert "0.05/(5 x 3 x k) = 0.00333333" in p.read_text()


def test_dry_run_refuses_a_folder_with_stage_d_logs(tmp_path):
    D.refuse_stage_d_folder(str(tmp_path))                            # empty folder: fine
    (tmp_path / "rtfm.csv.gz").write_bytes(gzip.compress(b"x\n"))
    with pytest.raises(RuntimeError, match="must not read"):
        D.refuse_stage_d_folder(str(tmp_path))


# ------------------------------------------------------------------ end to end on a synthetic log
def _synthetic_csv(path, n_cases=1200, seed=0, relabel=None, stretch=None, name="syn"):
    """Converter-format log. Cases: s, then a and b in random order, then x if a came first
    (else y), then e. Two cases per applicant. relabel / stretch: change the labels / the
    time stamps of every case of the given applicants."""
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for i in range(n_cases):
        u = f"u{i // 2}"
        t0 = pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=float(rng.uniform(0, 300)))
        mid = ["a", "b"] if rng.random() < 0.5 else ["b", "a"]
        acts = ["s"] + mid + ["x" if mid[0] == "a" else "y", "e"]
        for j, act in enumerate(acts):
            if relabel is not None and u in relabel:
                act = act + "Z"
            hours = 6 * j * (7 if stretch is not None and u in stretch else 1)
            ts = t0 + pd.Timedelta(hours=hours + float(rng.uniform(0, 1)))
            rows.append((f"c{i:04d}", act, "complete", "r", ts.isoformat(), k))
            k += 1
    pd.DataFrame(rows, columns=["case", "activity", "lifecycle", "resource", "timestamp", "file_order"]) \
        .to_csv(path / f"{name}.csv.gz", index=False)
    pd.DataFrame({"case": [f"c{i:04d}" for i in range(n_cases)], "applicant": [f"u{i // 2}" for i in range(n_cases)]}) \
        .to_csv(path / f"{name}_units.csv", index=False)


def _units(path, name="syn"):
    return pd.read_csv(path / f"{name}_units.csv").set_index("case")["applicant"].to_dict()


def _syn_assignment(path, extra=()):
    """Assignment of the synthetic applicants (fixed seed), plus extra (log, unit, role) rows."""
    a = D.make_assignment({"SYN": sorted({f"u{i // 2}" for i in range(1200)})}, seed=11)
    return _write_assignment(path, list(a.itertuples(index=False, name=None)) + list(extra))


def _run_confirm(tmp_path, monkeypatch, min_test):
    _synthetic_csv(tmp_path)
    monkeypatch.setattr(D, "UNIT_FILES", {"SYN": ("syn_units.csv", "applicant")})
    monkeypatch.setattr(D, "MIN_TEST", min_test)
    seen = {"vlmc": [], "train": [], "test": []}
    real_fit, real_interval = D.fit_vlmc, D.interval
    def fit_spy(traces):
        seen["vlmc"].append(set(traces))
        return real_fit(traces)
    def interval_spy(train_ex, test_ex, *args):
        seen["train"].append({c for c, _, _ in train_ex})
        seen["test"].append({c for c, _, _ in test_ex})
        return real_interval(train_ex, test_ex, *args)
    monkeypatch.setattr(D, "fit_vlmc", fit_spy)
    monkeypatch.setattr(D, "interval", interval_spy)
    sel = pd.DataFrame([{"log": "SYN", "selected": "G", "step": "b_complete", "seq_learner": "vlmc",
                         "set_learner": "set_cur_len", "g_lower": 0.2, "g_upper": 0.3, "n_devval": 250}])
    plan_b = tmp_path / "B.md"
    plan_b.write_text(D.write_plan_b(sel, [], "h"))
    (tmp_path / "B.md.sha256").write_text(D.sha(plan_b) + "  B.md\n")
    D.confirm(str(tmp_path), {"SYN": "syn"}, str(tmp_path / "out"), str(plan_b), _syn_assignment(tmp_path))
    return seen, _units(tmp_path), pd.read_csv(tmp_path / "out" / "confirmation.csv")


def test_confirm_never_trains_on_test_units_and_uses_the_three_order_budget(tmp_path, monkeypatch):
    seen, units, out = _run_confirm(tmp_path, monkeypatch, min_test=10)
    assert len(seen["test"]) == 3 and len(seen["vlmc"]) == 3          # three orders
    for vl, tr, te in zip(seen["vlmc"], seen["train"], seen["test"]):
        test_units = {units[c] for c in te}
        assert te and tr
        roles = D.load_roles(str(tmp_path / "assign.csv.gz"), "SYN")
        assert all(roles[u] == "test" for u in test_units)
        assert not ({units[c] for c in vl} & test_units)              # data passed to the VLMC
        assert not ({units[c] for c in tr} & test_units)              # data passed to the step rules
        assert len(test_units) == len(te)                             # one example per applicant
    assert set(out["order"].astype(str)) == {"file", "1", "2"}
    assert np.allclose(out["alpha_per_bound"], 0.05 / 15)              # k = 1, three orders


def test_feasibility_check_drops_step_without_replacement(tmp_path, monkeypatch):
    seen, _, out = _run_confirm(tmp_path, monkeypatch, min_test=10 ** 6)
    assert seen["test"] == [] and seen["vlmc"] == []
    assert len(out) == 1 and out["decision"].iloc[0].startswith("not analysed")


def test_screening_reads_development_units_only(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "MIN_DEVFIT", 20)       # the synthetic log is small
    monkeypatch.setattr(D, "MIN_DEVVAL", 20)
    monkeypatch.setattr(D, "MIN_TEST", 0)          # the log-level rule is tested elsewhere
    _synthetic_csv(tmp_path)
    units = _units(tmp_path)
    roles = D.load_roles(_syn_assignment(tmp_path), "SYN")
    df, info, _ = D.load("SYN", str(tmp_path), {"SYN": "syn"}, units, roles)
    test_units = {u for u, r in roles.items() if r == "test"}
    rows_a, split_a = D.screen_log("SYN", df, units)
    assert len(rows_a) > 0 and split_a["infeasible"] is None
    for kw in ({"relabel": test_units}, {"stretch": test_units}):     # other labels; other time stamps
        other = tmp_path / ("other_" + next(iter(kw)))
        other.mkdir()
        _synthetic_csv(other, **kw)
        df_b, info_b, _ = D.load("SYN", str(other), {"SYN": "syn"}, units, roles)
        rows_b, split_b = D.screen_log("SYN", df_b, units)
        assert rows_a == rows_b
        assert (info_b["max_days"], info_b["end_of_recording"]) == (info["max_days"], info["end_of_recording"])
        assert split_b["devfit_units"] == split_a["devfit_units"] and split_b["devval_units"] == split_a["devval_units"]
        if "stretch" in kw:                                            # the rule still applies to test units
            assert "test_units" not in split_b and "test_units" not in split_a


def test_log_level_feasibility_uses_the_assignment_only(tmp_path, monkeypatch):
    """SMALL has fewer than MIN_TEST units assigned to testing: it is infeasible without
    reading any event (its log file does not even exist). ALLTEST has only test units: no
    development units. SYN has enough assigned test units even though every test unit is
    removed by the duration rule: the log-level rule does not look at filters."""
    monkeypatch.setattr(D, "UNIT_FILES", {"SYN": ("syn_units.csv", "applicant")})
    monkeypatch.setattr(D, "MIN_DEVFIT", 20)
    monkeypatch.setattr(D, "MIN_DEVVAL", 20)
    monkeypatch.setattr(D, "MIN_TEST", 50)
    rows, k = [], 0
    for i in range(80):
        for j, lab in enumerate(("s", "a", "b", "e")):
            ts = pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=j)
            rows.append((f"t{i}", lab, "complete", "r", ts.isoformat(), k)); k += 1
    pd.DataFrame(rows, columns=["case", "activity", "lifecycle", "resource", "timestamp", "file_order"]) \
        .to_csv(tmp_path / "alltest.csv.gz", index=False)
    syn = D.make_assignment({"SYN": sorted({f"u{i // 2}" for i in range(1200)})}, seed=11)
    test_syn = set(syn.loc[syn.role == "test", "unit"])
    _synthetic_csv(tmp_path, stretch=test_syn)                         # every test unit becomes very long
    extra = [("ALLTEST", f"t{i}", "test") for i in range(80)] + \
            [("SMALL", f"s{i}", "test" if i < 49 else "devfit") for i in range(500)]
    assignment = _write_assignment(tmp_path, list(syn.itertuples(index=False, name=None)) + extra)
    out, plan_b = tmp_path / "out", tmp_path / "B.md"
    D.screen(str(tmp_path), {"ALLTEST": "alltest", "SMALL": "small", "SYN": "syn"}, str(out), str(plan_b), "h", assignment)
    info = {i["log"]: i for i in json.load(open(out / "screening_info.json"))}
    assert info["SMALL"]["infeasible"] == "fewer than 50 units assigned to testing"
    assert info["SMALL"]["units_assigned_to_testing"] == 49
    assert info["ALLTEST"]["infeasible"] == "no development units"
    assert info["SYN"]["infeasible"] is None and info["SYN"]["units_assigned_to_testing"] >= 50
    assert "test_units" not in info["SYN"]                            # no test-derived screening count
    assert set(pd.read_csv(out / "screening.csv")["log"]) <= {"SYN"}
    text = plan_b.read_text()
    assert "infeasible: fewer than 50 units assigned to testing" in text and "Only development units were" in text


def test_check_plan_requires_the_assignment_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "code.py").write_text("x = 1\n")
    ev = tmp_path / "events"
    ev.mkdir()
    (ev / "log.csv.gz").write_bytes(gzip.compress(b"case,activity\n"))
    def freeze(rows):
        (tmp_path / D.PLAN).write_text("# plan\n\n" + "".join(f"| `{p}` | `{h}` |\n" for p, h in rows))
        (tmp_path / (D.PLAN + ".sha256")).write_text(f"{D.sha(tmp_path / D.PLAN)}  {D.PLAN}\n")
    rows = [("code.py", D.sha(tmp_path / "code.py")), ("events/log.csv.gz", D.content_sha(ev / "log.csv.gz"))]
    freeze(rows)
    with pytest.raises(RuntimeError, match="assignment file"):
        D.check_plan(str(ev), {"L": "log"})
    _write_assignment(tmp_path, [("L", "c1", "test")])
    (tmp_path / "assign.csv.gz").rename(tmp_path / D.ASSIGNMENT)
    freeze(rows + [(D.ASSIGNMENT, D.content_sha(tmp_path / D.ASSIGNMENT))])
    assert D.check_plan(str(ev), {"L": "log"})


def test_screening_discards_test_fields_before_preprocessing(tmp_path):
    _synthetic_csv(tmp_path)
    units = _units(tmp_path)
    roles = D.load_roles(_syn_assignment(tmp_path), "SYN")
    path = tmp_path / "syn.csv.gz"
    original = pd.read_csv(path, dtype=str, keep_default_na=False)
    test = original["case"].map(units).map(roles) == "test"
    a, ia, ta = D.load("SYN", str(tmp_path), {"SYN": "syn"}, units, roles, development_only=True)
    original.loc[test, ["activity", "timestamp", "lifecycle", "file_order"]] = "INVALID"
    original.to_csv(path, index=False)
    b, ib, tb = D.load("SYN", str(tmp_path), {"SYN": "syn"}, units, roles, development_only=True)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(ta, tb)
    assert ia == ib and set(b.role) <= {"devfit", "devval"}


def test_confirmation_requires_three_orders():
    assert D.confirmed(["supported"]) == "not confirmed"
    assert D.confirmed(["ruled out"] * 2) == "not confirmed"
    assert D.confirmed([]) == "not confirmed"


def test_no_selected_steps_writes_empty_results(tmp_path):
    p = tmp_path / "B.md"
    p.write_text(D.write_plan_b(pd.DataFrame(), [], "h"))
    (tmp_path / "B.md.sha256").write_text(D.sha(p) + "  B.md\n")
    D.confirm(str(tmp_path), {}, str(tmp_path / "out"), str(p), "unused")
    assert pd.read_csv(tmp_path / "out" / "confirmation_summary.csv").empty
    assert pd.read_csv(tmp_path / "out" / "confirmation.csv").empty
