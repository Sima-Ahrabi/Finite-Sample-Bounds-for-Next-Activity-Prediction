"""Check every number reported in the paper against the result files (no new analysis).

    python verify_reported_counts.py

Run the scripts listed in README.md first; this script only reads results/. Each check prints
OK or FAIL with the expected (published) and the recomputed value; the exit code is 1 if any check
fails. Values in percentage points or percent are compared after rounding to the printed digits
(halves rounded away from zero).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

from pred_limit.benchmark import bo_lower, bo_upper

R = Path(__file__).resolve().parent / "results"
MARGIN = 0.05
FAILS: list[str] = []
N_CHECKS = 0


def rnd(x, digits):
    return float(round(x + math.copysign(1e-9, x), digits))


def check(name, expected, got, digits=None):
    """Compare a published value with a recomputed one (rounded to `digits` if given)."""
    global N_CHECKS
    N_CHECKS += 1
    value = rnd(got, digits) if digits is not None else got
    ok = (abs(value - expected) < 1e-9) if isinstance(expected, float) else (value == expected)
    if not ok:
        FAILS.append(name)
    print(f"{'OK  ' if ok else 'FAIL'} {name}: published {expected!r}, recomputed {value!r}")


pts = lambda x: 100 * x

# ---------------------------------------------------------------- published tables
TABLE_6 = {('A', 2): ('20/20/20/20', '0/0/0/0', 0.3, 27.4, 0.0),
 ('A', 3): ('0/0/11/20', '0/0/0/0', 5.0, 25.9, 6.3),
 ('A', 4): ('0/0/0/8', '0/0/0/0', 9.4, 31.2, 18.6),
 ('A', 5): ('0/0/0/0', '0/0/0/0', 12.9, 30.3, 28.7),
 ('A', 6): ('0/0/0/0', '0/0/0/0', 16.5, 30.3, 34.8),
 ('B', 2): ('20/20/20/20', '0/0/0/0', 0.1, 52.3, 0.0),
 ('B', 3): ('20/20/20/20', '0/0/0/0', 0.1, 0.1, 0.0),
 ('B', 4): ('0/0/0/0', '0/20/20/20', 16.3, 25.1, 49.0),
 ('B', 5): ('20/20/20/20', '0/0/0/0', 0.1, 0.1, 69.1),
 ('C', 2): ('20/20/20/20', '0/0/0/0', 0.1, 65.9, 0.0),
 ('C', 3): ('20/20/20/20', '0/0/0/0', 0.1, 57.2, 0.0),
 ('C', 4): ('0/0/20/20', '0/0/0/0', 4.5, 44.2, 42.7),
 ('C', 5): ('0/0/16/20', '0/0/0/0', 4.7, 31.9, 74.0),
 ('C', 6): ('0/0/0/0', '0/0/0/0', 12.2, 25.3, 87.2)}

TABLE_7 = [('O_SELECTED_COMPLETE', 507, 73.4, 100.0, 100.0, 1.39, 3.16, 9.2, 1.39, 'ruled out'),
 ('W_Nabellen offertes_COMPLETE', 752, 85.1, 99.6, 99.6, 1.76, 44.81, 57.62, 1.73, 'ruled out'),
 ('01_HOOFD_200_complete', 660, 26.5, 27.7, 62.0, 77.57, 47.27, 96.7, 74.72, 'inconclusive'),
 ('09_AH_I_010_complete', 665, 71.1, 28.3, 93.7, 77.04, 44.51, 97.29, 76.98, 'inconclusive'),
 ('W_Validate application_ate_abort', 3804, 57.4, 83.6, 94.6, 18.34, 16.61, 70.65, 18.07, 'inconclusive'),
 ('O_Refused_complete', 844, 34.1, 47.2, 80.8, 58.26, 8.18, 83.24, 58.26, 'inconclusive'),
 ('Record Goods Receipt', 28871, 74.3, 89.2, 91.7, 11.34, 4.16, 9.09, 4.35, 'ruled out'),
 ('Vendor creates debit memo', 523, 34.4, 69.4, 71.5, 37.25, 14.34, 51.52, 30.2, 'inconclusive'),
 ('Declaration APPROVED by ADMINISTRATION', 1254, 77.0, 89.5, 86.6, 13.51, 23.52, 35.18, 9.23, 'inconclusive'),
 ('Payment Handled', 1401, 80.9, 93.8, 94.9, 8.5, 22.48, 35.43, 7.91, 'inconclusive')]

TABLE_S3 = [('O_SELECTED_COMPLETE', 213, 1.39, 1.39, 1.39, 3.16, 3.55, 3.55),
 ('W_Nabellen offertes_COMPLETE', 0, 1.73, 1.73, 1.73, 44.81, 46.41, 44.28),
 ('01_HOOFD_200_complete', 660, 74.72, 99.78, 99.94, 47.27, 3.64, 4.39),
 ('09_AH_I_010_complete', 664, 76.98, 97.63, 97.84, 44.51, 2.25, 2.1),
 ('W_Validate application_ate_abort', 0, 18.07, 18.07, 18.07, 16.61, 16.61, 16.61),
 ('O_Refused_complete', 0, 58.26, 58.26, 58.26, 8.18, 8.18, 8.18),
 ('Record Goods Receipt', 204, 4.35, 4.38, 4.48, 4.16, 5.26, 5.46),
 ('Vendor creates debit memo', 104, 30.2, 33.15, 33.12, 14.34, 14.31, 15.43),
 ('Declaration APPROVED by ADMINISTRATION', 0, 9.23, 9.23, 9.3, 23.52, 25.68, 25.2),
 ('Payment Handled', 0, 7.91, 8.13, 8.13, 22.48, 24.48, 23.98)]

TABLE_S6 = [('BPI18', 'remove document_complete', 406, 64.0, 51.7, 0.0, 37.73, 37.73, 100.0, 33.99, 'inconclusive'),
 ('BPI18', 'finish payment_complete', 2889, 46.0, 91.1, 0.0, 48.55, 48.92, 99.89, 82.83, 'inconclusive'),
 ('BPI18', 'check_complete', 1220, 11.0, 91.5, 0.0, 28.99, 40.72, 98.12, 80.49, 'inconclusive'),
 ('BPI18', 'insert document_complete', 1897, 11.0, 91.6, 0.0, 7.44, 7.5, 97.67, 80.34, 'inconclusive'),
 ('BPI18', 'calculate_complete', 2889, 18.0, 95.3, 0.0, 40.62, 44.15, 99.5, 89.51, 'inconclusive'),
 ('BPI18', 'save_complete', 2508, 11.0, 95.9, 0.0, 36.88, 61.27, 96.71, 86.8, 'inconclusive'),
 ('BPI18', 'performed_complete', 2889, 11.0, 97.9, 0.0, 39.58, 46.38, 97.58, 90.31, 'inconclusive'),
 ('BPI18', 'finish editing_complete', 2889, 5.0, 99.8, 0.0, 17.97, 49.34, 53.69, 49.98, 'inconclusive'),
 ('BPI18', 'begin editing_complete', 2889, 4.0, 99.9, 0.0, 7.45, 38.99, 22.09, 19.18, 'inconclusive'),
 ('BPI18', 'initialize_complete', 2889, 3.0, 99.9, 0.0, 7.77, 40.12, 20.01, 16.89, 'inconclusive'),
 ('BPI18', 'mail income_complete', 2889, 1.0, 0.0, 0.0, 0.48, 7.17, 0.48, 0.0, 'ruled out'),
 ('BPI18', 'mail valid_complete', 2889, 2.0, 0.0, 0.0, 0.41, 39.59, 0.41, 0.0, 'ruled out'),
 ('BPI18', 'begin payment_complete', 2889, 42.0, 91.4, 0.0, 1.46, 1.46, 99.88, 83.18, 'ruled out'),
 ('BPI18', 'abort payment_complete', 2878, 43.0, 91.7, 0.0, 1.42, 1.42, 99.87, 83.43, 'ruled out'),
 ('BPI18', 'decide_complete', 2889, 36.0, 94.6, 0.0, 2.91, 2.91, 99.94, 88.51, 'ruled out'),
 ('BPI18', 'revoke decision_complete', 1180, 41.0, 90.8, 7.38, 27.86, 27.86, 99.98, 82.46, 'supported'),
 ('RTFM', 'Insert Date Appeal to Prefecture_complete', 640, 4.0, 0.0, 0.0, 7.35, 20.13, 7.35, 3.44, 'inconclusive'),
 ('RTFM', 'Send Appeal to Prefecture_complete', 630, 6.0, 94.6, 0.0, 11.67, 23.81, 25.04, 18.25, 'inconclusive'),
 ('RTFM', 'Create Fine_complete', 14256, 1.0, 0.0, 0.0, 0.77, 1.93, 0.81, 0.52, 'ruled out'),
 ('RTFM', 'Send Fine_complete', 14253, 2.0, 0.0, 0.0, 0.97, 6.22, 0.97, 0.6, 'ruled out'),
 ('RTFM', 'Insert Fine Notification_complete', 13551, 3.0, 0.4, 0.0, 1.13, 11.74, 1.13, 0.79, 'ruled out'),
 ('RTFM', 'Payment_complete', 4229, 5.0, 3.2, 0.0, 4.88, 25.88, 5.05, 3.74, 'ruled out'),
 ('RTFM', 'Send for Credit Collection_complete', 9908, 5.0, 4.3, 0.0, 0.09, 0.09, 5.12, 4.31, 'ruled out'),
 ('RTFM', 'Add penalty_complete', 13551, 4.0, 9.7, 0.0, 2.74, 22.45, 4.12, 3.49, 'ruled out')]



def simulation():
    print("\n== Simulations (main Sections 6.1 and 6.1.1, Tables 6 and 11, Figs. 3 and 4; Section S4.3, Table S7, Fig. S1)")
    s = pd.read_csv(R / "sim_final_runs.csv")
    h = pd.read_csv(R / "sim_history_only_runs.csv")
    keys = ["process", "t", "n_cases", "rep"]
    s = s.merge(h[keys + ["history_only"]], on=keys, validate="1:1")
    logs = pd.read_csv(R / "sim_final_logs.csv")
    check("evaluations", 1120, len(s))
    check("logs", 240, len(logs))
    check("intervals covering the population gain", 1120, int(s.covered.sum()))
    check("intervals covering the observed-history gain", 1120, int(s.covered_cond.sum()))
    check("logs with joint coverage (both targets)", 240, int((logs.all_covered & logs.all_covered_cond).sum()))
    ro, sg = s.decision == "gain ruled out", s.decision == "meaningful gain"
    check("rule-outs", 595, int(ro.sum()))
    check("supported gains", 60, int(sg.sum()))
    check("inconclusive", 465, int((s.decision == "inconclusive").sum()))
    check("wrong decisions (population)", 0, int(s.wrong.sum()))
    check("wrong decisions (observed histories)", 0, int(s.wrong_cond.sum()))
    structural = s.apply(lambda r: (r.process, r.t) in {("A", 2), ("B", 2), ("B", 3), ("C", 2), ("C", 3)}, axis=1)
    check("structural-check evaluations", 400, int(structural.sum()))
    check("structural checks all ruled out", 400, int((structural & ro).sum()))
    check("other evaluations decided", 255, int((~structural & (ro | sg)).sum()))
    check("other evaluations ruled out", 195, int((~structural & ro).sum()))
    u0, rr, v, hh = s.ceiling_only < MARGIN, s.recon_ub < MARGIN, s.upper_interval_only < MARGIN, s.history_only < MARGIN
    check("rule-outs by U0", 160, int(u0.sum()))
    check("rule-outs by R", 400, int(rr.sum()))
    check("rule-outs by R in structural checks", 400, int((rr & structural).sum()))
    check("R decided where V did not", 173, int((rr & ~v).sum()))
    check("rule-outs by V", 422, int(v.sum()))
    check("best simple bound, population min(U0,R)", 480, int((u0 | rr).sum()))
    check("best simple bound, observed min(U0,R,H)", 484, int((u0 | rr | hh).sum()))
    check("interval rule-outs not given by U0, R or H", 115, int((ro & ~(u0 | rr | hh)).sum()))
    check("H rule-outs missed by the interval", 4, int((hh & ~ro).sum()))
    check("rule-outs by min(V,H)", 599, int((v | hh).sum()))
    for (p, t), (ro_s, sg_s, u10, u010, h10) in TABLE_6.items():
        g = s[(s.process == p) & (s.t == t)]
        by = lambda m: "/".join(str(int(m[g.n_cases == n].sum())) for n in (1000, 3000, 10000, 30000))
        check(f"Table 6 {p} t={t} ruled out", ro_s, by(g.decision == "gain ruled out"))
        check(f"Table 6 {p} t={t} supported", sg_s, by(g.decision == "meaningful gain"))
        k = g[g.n_cases == 10000]
        check(f"Table 6 {p} t={t} mean U (10k)", u10, pts(k.upper_end.mean()), 1)
        check(f"Table 6 {p} t={t} mean U0 (10k)", u010, pts(k.ceiling_only.mean()), 1)
        check(f"Table 6 {p} t={t} mean H (10k)", h10, pts(k.history_only.mean()), 1)
    b4 = s[(s.process == "B") & (s.t == 4)]
    for n, lo in zip((1000, 3000, 10000, 30000), (3.0, 7.1, 10.1, 11.4)):
        check(f"B t=4 mean lower end, {n} cases", lo, pts(b4[b4.n_cases == n].lower_end.mean()), 1)
    c6 = s[(s.process == "C") & (s.t == 6)]
    check("C t=6 supported gains", 0, int((c6.decision == "meaningful gain").sum()))
    check("C t=6 mean lower end, 30,000 cases", 1.8, pts(c6[c6.n_cases == 30000].lower_end.mean()), 1)

    pe = pd.read_csv(R / "exploratory_point_estimate_comparison_runs.csv")
    check("fitted gap: wrongly simplify", 80, int((pe.fitted_gap_outcome == "wrong_simplify").sum()))
    check("fitted gap: wrong simplify at C t=6", 80, int(((pe.fitted_gap_outcome == "wrong_simplify") & (pe.process == "C") & (pe.t == 6)).sum()))
    check("fitted gap: wrongly keep (process A)", 106, int(((pe.fitted_gap_outcome == "wrong_keep") & (pe.process == "A")).sum()))
    check("fitted gap: all errors", 186, int((pe.fitted_gap_outcome != "correct").sum()))
    check("difference of accuracy limits: wrongly simplify", 0, int((pe.oracle_difference_outcome == "wrong_simplify").sum()))
    check("difference of accuracy limits: wrongly keep", 34, int((pe.oracle_difference_outcome == "wrong_keep").sum()))
    inc = pe[pe.interval_outcome == "inconclusive"]
    check("errors of either estimate outside inconclusive evaluations", 0,
          int(((pe.interval_outcome != "inconclusive") & ((pe.fitted_gap_outcome != "correct") | (pe.oracle_difference_outcome != "correct"))).sum()))
    check("inconclusive: fitted gap correct", 279, int((inc.fitted_gap_outcome == "correct").sum()))
    check("inconclusive: difference of accuracy limits correct", 431, int((inc.oracle_difference_outcome == "correct").sum()))
    w = pd.read_csv(R / "exploratory_naive_wald_comparison_runs.csv")
    check("paired Wald intervals containing the exact gain", 667, int(w.naive_wald_paired_covers_optimal_gain.sum()))
    check("pooled cross-fitted Wald intervals containing the exact gain", 594, int(w.naive_wald_pooled_cf_covers_optimal_gain.sum()))
    check("proposed intervals containing the exact gain", 1120, int(w.planned_covers_optimal_gain.sum()))
    for m, exp in (("naive_wald_paired", (868, 78, 23, 151)), ("naive_wald_pooled_cf", (893, 80, 51, 96))):
        d, g = w[f"{m}_decision"], w.true_gain
        ws, wk = int(((d == "gain ruled out") & (g >= MARGIN)).sum()), int(((d == "meaningful gain") & (g <= MARGIN)).sum())
        inc = int((d == "inconclusive").sum())
        check(f"Fig. 4 {m}: correct / wrong simplify / wrong keep / inconclusive", exp, (len(w) - ws - wk - inc, ws, wk, inc))

    # point estimates: an estimate of at least five points claims a gain (main Section 6.1.1, Section S7)
    at_margin = (pe.oracle_seq_correct - pe.oracle_set_correct) * 20 == pe.n_test
    check("differences of accuracy limits exactly at the margin", 1, int(at_margin.sum()))
    row = pe[at_margin].iloc[0]
    check("that difference: 25 of 500 test examples", (25, 500),
          (int(row.oracle_seq_correct - row.oracle_set_correct), int(row.n_test)))
    strict_wrong = ((pe.oracle_difference > MARGIN) & (pe.true_gain <= MARGIN)) | ((pe.oracle_difference <= MARGIN) & (pe.true_gain >= MARGIN))
    check("difference of accuracy limits: errors with a strict threshold", 33, int(strict_wrong.sum()))
    check("non-trivial evaluations decided (%)", 35.4, 100 * 255 / 720, 1)

    # Hoeffding bounds at the same target and budget (main Section 6.1.1, Section S4.3)
    hf = R / "exploratory_hoeffding_comparison.csv"
    if hf.exists():
        hc = pd.read_csv(hf)
        for name, sub, exp in (("all", hc, (408, 40, 672)), ("non-trivial", hc[~hc.trivial], (120, 40, 560))):
            vc = sub.hoeffding_decision.value_counts()
            check(f"Hoeffding version, {name}: ruled out / supported / inconclusive", exp,
                  (int(vc.get("gain ruled out", 0)), int(vc.get("meaningful gain", 0)), int(vc.get("inconclusive", 0))))
        check("Hoeffding version: wrong decisions", 0, int(hc.hoeffding_wrong.sum()))
        both = hc.merge(s[["process", "n_cases", "rep", "t", "decision"]], on=["process", "n_cases", "rep", "t"],
                        validate="1:1")
        check("Hoeffding version: same 1,120 runs as the proposed interval", 1120,
              int((both.proposed_decision == both.decision).sum()))
    else:
        FAILS.append("missing exploratory_hoeffding_comparison.csv")
        print("FAIL run run_compare_hoeffding.py first")

    # Fig. 3: illustrative sample sizes at eta = 0.05/25 (main Section 4.4)
    eta = 0.05 / 25

    def first_n(cond):
        return next(n for n in range(100, 20001, 10) if cond(n))
    n_v = first_n(lambda n: bo_upper(round(0.8 * n), n, eta) - bo_lower(round(0.8 * n), n, eta) < MARGIN)
    n_l = first_n(lambda n: bo_lower(round(0.9 * n), n, eta) - bo_upper(round(0.8 * n), n, eta) > MARGIN)
    check("Fig. 3: test units to rule out a gain at 80% accuracy (about)", 2200, int(round(n_v, -2)))
    check("Fig. 3: test units to support a gain from 80 to 90% (about)", 1700, int(round(n_l, -2)))

    # Fig. S1: decisions at other margins (strict inequalities), and no wrong decision at any margin
    steps = pd.read_csv(R / "exploratory_all_steps_heldout_per_step.csv")
    steps = steps[steps.analysed]
    for m, sim_exp, expl_exp in ((2, (462, 80, 578), (8, 1, 15)), (10, (733, 32, 355), (15, 0, 9))):
        a = m / 100
        r_o, s_g = s.upper_end < a, s.lower_end > a
        check(f"Fig. S1 simulations at {m} points", sim_exp, (int(r_o.sum()), int(s_g.sum()), int((~r_o & ~s_g).sum())))
        e_o, e_g = steps.max_upper_pts < m, steps.min_lower_pts > m
        check(f"Fig. S1 exploratory steps at {m} points", expl_exp, (int(e_o.sum()), int(e_g.sum()), int((~e_o & ~e_g).sum())))
    wrong_any = 0
    for m in [x / 100 for x in range(100, 1001, 5)]:
        a = m / 100
        for g in (s.true_gain, s.true_gain_cond):
            wrong_any += int((((s.upper_end < a) & (g >= a)) | ((s.lower_end > a) & (g <= a))).sum())
    check("Fig. S1: wrong decisions at margins from 1 to 10 points", 0, wrong_any)


def benchmark():
    print("\n== Initial benchmark (main Sections 6.2-6.3, Table 7; Supplementary S1-S3, Table S10)")
    c = pd.read_csv(R / "v2b_confirmation.csv")
    c = c[c.confirmatory.astype(bool)]            # the ten selected steps; PTC is descriptive
    p = c[c.comparison == "primary_seq_vs_set"].set_index("point")
    check("selected benchmark steps", 10, len(p))
    post = json.load(open(R / "posthoc_review.json"))
    prim = {r["point"]: r for r in post["primary"]}
    dec = {"gain ruled out": "ruled out", "inconclusive": "inconclusive", "meaningful gain": "supported"}
    for step, n, a_len, a_set, a_seq, u0, h, rec, u, d in TABLE_7:
        r, q = p.loc[step], prim[step]
        cnt = q["counts"]
        check(f"Table 7 {step}: n", n, int(r.n_test))
        check(f"Table 7 {step}: length-only accuracy", a_len, pts(r.acc_length_only), 1)
        check(f"Table 7 {step}: set + length accuracy", a_set, pts(r.acc_set_cur_len), 1)
        check(f"Table 7 {step}: sequence accuracy", a_seq, pts(r.acc_sequence), 1)
        check(f"Table 7 {step}: U0", u0, pts(1 - bo_lower(cnt["set_rule_correct"], cnt["n"], r.a_one_sided)), 2)
        check(f"Table 7 {step}: H", h, pts(q["history_only"]), 2)
        check(f"Table 7 {step}: R", rec, pts(r.recon_ub), 2)
        check(f"Table 7 {step}: U", u, pts(r.upper_end), 2)
        check(f"Table 7 {step}: lower end", 0.0, pts(r.lower_end), 2)
        check(f"Table 7 {step}: decision", d, dec[r.decision])
    check("benchmark rule-outs", 3, int((p.decision == "gain ruled out").sum()))
    sec = c[c.comparison != "primary_seq_vs_set"].set_index(["point", "comparison"])
    for step, o, k in (("O_SELECTED_COMPLETE", 1.17, 1.17), ("W_Nabellen offertes_COMPLETE", 1.54, 1.54),
                       ("Record Goods Receipt", 4.19, 4.17)):
        check(f"order-only upper end, {step}", o, pts(sec.loc[(step, "order")].upper_end), 2)
        check(f"counts-only upper end, {step}", k, pts(sec.loc[(step, "repetitions")].upper_end), 2)
    check("secondary classifications equal the primary ones", True,
          all((sec.xs(cmp, level="comparison").decision == p.decision.reindex(sec.xs(cmp, level="comparison").index)).all()
              for cmp in ("order", "repetitions")))
    ptc = {r["comparison"]: r for r in post["secondary"] if r["log"].startswith("BPI20P")}
    check("PTC counts-only upper end", 4.90, pts(ptc["repetitions"]["upper_end"]), 2)
    check("PTC order-only upper end", 7.91, pts(ptc["order"]["upper_end"]), 2)
    pc = pd.read_csv(R / "primary_counts.csv").set_index("point")
    for step, dd, do in (("01_HOOFD_200_complete", 34.24, 4.39), ("09_AH_I_010_complete", 65.41, 0.45),
                         ("W_Validate application_ate_abort", 10.99, 0.45), ("O_Refused_complete", 33.65, 2.13)):
        q = pc.loc[step]
        check(f"Table S10 {step}: fitted gap d", dd, pts((q.sequence_rule_correct - q.set_rule_correct) / q.n), 2)
        check(f"Table S10 {step}: difference of accuracy limits d_O", do, pts((q.oracle_sequence_correct - q.oracle_set_correct) / q.n), 2)
    st = pd.read_csv(R / "stageC.csv").set_index(["point", "comparison"])
    rgr = st.loc[("Record Goods Receipt", "primary_seq_vs_set")]
    check("Stage C: test orders", 9705, int(rgr.test_orders))
    check("Stage C: U", 4.75, pts(rgr.upper_end), 2)
    check("Stage C: U0", 15.2, pts(rgr.ceiling_only), 1)
    check("Stage C: R", 8.75, pts(rgr.recon_ub), 2)
    check("Stage C: order-only upper end", 4.74, pts(st.loc[("Record Goods Receipt", "secondary_order_seq_vs_multiset")].upper_end), 2)
    hc = {r["point"]: r for r in post["stage_c_history_only"]}
    check("Stage C: H", 4.31, pts(hc["Record Goods Receipt"]["bound"]), 2)
    lw = json.load(open(R / "line_weighted_hoeffding.json"))
    check("line-weighted Hoeffding upper end", 12.8, pts(lw["upper_end"]), 1)
    ties = {(r["point"], r["seed"]): r for r in post["tie_sensitivity"]}
    for step, same, u_f, u1, u2, h_f, h1, h2 in TABLE_S3:
        check(f"Table S3 {step}: same-time examples", same, int(prim[step]["ties"]))
        check(f"Table S3 {step}: U file", u_f, pts(p.loc[step].upper_end), 2)
        check(f"Table S3 {step}: H file", h_f, pts(prim[step]["history_only"]), 2)
        for seed, uu, hh in ((1, u1, h1), (2, u2, h2)):
            check(f"Table S3 {step}: U seed {seed}", uu, pts(ties[(step, seed)]["upper_end"]), 2)
            check(f"Table S3 {step}: H seed {seed}", hh, pts(ties[(step, seed)]["history_only"]), 2)
    for (step, seed), g in (((("01_HOOFD_200_complete", 1)), 3.0), ((("01_HOOFD_200_complete", 2)), 3.6),
                            ((("09_AH_I_010_complete", 1)), -1.2), ((("09_AH_I_010_complete", 2)), 0.8)):
        check(f"tie order {seed}, {step}: fitted gap", g, pts(ties[(step, seed)]["fitted_gap"]), 1)
    for seed, rec, u0 in ((1, 10.00, 11.19), (2, 10.12, 11.33)):
        check(f"tie order {seed}, Record Goods Receipt: R", rec, pts(ties[("Record Goods Receipt", seed)]["recon_ub"]), 2)
        check(f"tie order {seed}, Record Goods Receipt: U0", u0, pts(ties[("Record Goods Receipt", seed)]["ceiling_only"]), 2)


def heldout():
    print("\n== Held-out validation (main Section 6.4, Tables 8, 9 and 10)")
    lv = R / "local_validation"
    flow = pd.read_csv(lv / "dataset_flow.csv").set_index("log")
    for log, tu, cand, sel in (("BPI13i", 1528, 0, 0), ("BPI18", 3205, 15, 1), ("RTFM", 30168, 8, 0), ("Sepsis", 204, 0, 0)):
        check(f"Table 8 {log}: assigned test units", tu, int(flow.loc[log].units_assigned_to_testing))
        check(f"Table 8 {log}: candidates", cand, int(flow.loc[log].eligible_screening_candidates))
        check(f"Table 8 {log}: selected", sel, int(flow.loc[log].selected_steps))
    check("BPI 2013 development cases before the duration filter", 6017, int(flow.loc["BPI13i"].cases_before_duration_filter))
    check("BPI 2013 development cases kept", 164, int(flow.loc["BPI13i"].cases))
    check("BPI 2018 retained development cases", 11543, int(flow.loc["BPI18"].cases))
    check("BPI 2018 duration limit (days)", 973, int(flow.loc["BPI18"].max_days))
    scr = pd.read_csv(lv / "screening.csv")
    sel = scr[scr.selected.fillna("") != ""]
    check("selected step", "revoke decision_complete", sel.step.iloc[0])
    check("selected step: development-validation applicants", 485, int(sel.n_devval.iloc[0]))
    check("selected step: g_L", 8.7, pts(sel.g_lower.iloc[0]), 1)
    check("selected step: g_U", 24.5, pts(sel.g_upper.iloc[0]), 1)
    conf = pd.read_csv(lv / "confirmation.csv")
    conf["order"] = conf.order.astype(str)
    conf = conf.set_index("order")
    a = 0.05 / 15
    check("per-bound level 0.05/15", a, float(conf.alpha_per_bound.iloc[0]))
    exp = {"file": (1146, 20.17, 95.53, 9.00, 91.78, 73.81), "1": (1148, 20.34, 95.74, 9.21, 99.95, 82.12),
           "2": (1147, 20.25, 95.63, 9.10, 99.95, 82.46)}
    for o, (cs, dd, lbs, lo, rec, h) in exp.items():
        r = conf.loc[o]
        n = int(r.n)
        check(f"Table 9 {o}: n", 1180, n)
        check(f"Table 9 {o}: C_seq", cs, int(r.seq_rule_correct))
        check(f"Table 9 {o}: C_red", 908, int(r.set_rule_correct))
        check(f"Table 9 {o}: O_seq", 1180, int(r.oracle_seq_correct))
        check(f"Table 9 {o}: O_red", 988, int(r.oracle_set_correct))
        check(f"Table 9 {o}: fitted gap", dd, pts(r.fitted_gap), 2)
        check(f"Table 9 {o}: lower bound on fitted sequence accuracy", lbs, pts(bo_lower(cs, n, a)), 2)
        check(f"Table 9 {o}: upper bound on best set + length accuracy", 86.53, pts(bo_upper(988, n, a)), 2)
        check(f"Table 9 {o}: L", lo, pts(r.lower_end), 2)
        check(f"Table 9 {o}: U = V = U0", 26.54, pts(r.upper_end), 2)
        check(f"Table 9 {o}: V", 26.54, pts(r.upper_end_interval_only), 2)
        check(f"Table 9 {o}: U0", 26.54, pts(r.ceiling_only), 2)
        check(f"Table 9 {o}: R", rec, pts(r.recon_ub), 2)
        check(f"Table 9 {o}: H", h, pts(r.history_only), 2)
        check(f"Table 9 {o}: decision", "supported", r.decision)
        eps = math.sqrt(math.log(1 / a) / (2 * n))
        hoeff = {"file": 3.56, "1": 3.73, "2": 3.64}[o]
        check(f"Hoeffding comparator {o}", hoeff, pts(max(0.0, (r.seq_rule_correct - r.oracle_set_correct) / n - 2 * eps)), 2)
    summ = pd.read_csv(lv / "confirmation_summary.csv")
    check("confirmed decision", "supported (confirmed)", summ.confirmed_decision.iloc[0])
    cl = R / "exploratory_case_level_sensitivity.csv"
    if cl.exists():
        c = pd.read_csv(cl)
        check("case-level: held-out applicants with a retained case", 2889, int(c.held_out_applicants_with_retained_case.iloc[0]))
        check("case-level: retained cases per applicant (max)", 1, int(c.max_retained_cases_per_applicant.iloc[0]))
        check("case-level: same results as applicant level, all orders", True, bool(c.same_as_applicant_level.all()))
    else:
        FAILS.append("missing exploratory_case_level_sensitivity.csv")
        print("FAIL run run_case_level_sensitivity.py first")

    # where the gain comes from (main Table 10 and Section 6.4; exploratory)
    rv_csv, rv_json = R / "exploratory_revoke_example.csv", R / "exploratory_revoke_example.json"
    if rv_csv.exists() and rv_json.exists():
        tab = pd.read_csv(rv_csv).set_index("activity_before_step")
        for act, dn, dnext, dpct, tn, tnext, tpct in (
                ("decide_complete", 3451, "calculate_complete", 97.4, 853, "calculate_complete", 97.0),
                ("finish editing_complete", 1070, "decide_complete", 99.6, 282, "decide_complete", 100.0),
                ("other", 236, "calculate_complete", 74.2, 45, "calculate_complete", 66.7)):
            r = tab.loc[act]
            check(f"Table 10 {act}: development n", dn, int(r.dev_n))
            check(f"Table 10 {act}: development most frequent next", dnext, r.dev_most_frequent_next)
            check(f"Table 10 {act}: development share", dpct, float(r.dev_most_frequent_next_pct), 1)
            check(f"Table 10 {act}: test n", tn, int(r.test_n))
            check(f"Table 10 {act}: test most frequent next", tnext, r.test_most_frequent_next)
            check(f"Table 10 {act}: test share", tpct, float(r.test_most_frequent_next_pct), 1)
        with open(rv_json, encoding="utf-8") as fh:
            rv = json.load(fh)
        check("previous-activity rule: test applicants", 1180, rv["test_applicants"])
        check("previous-activity rule: correct", 1140, rv["previous_activity_rule_correct"])
        check("previous-activity rule: accuracy (%)", 96.6, 100 * rv["previous_activity_rule_correct"] / rv["test_applicants"], 1)
        check("previous-activity rule: fewer correct than prefix majority", 6,
              rv["prefix_majority_correct"] - rv["previous_activity_rule_correct"])
        check("revoke decision: distinct test prefixes", 1004, rv["distinct_test_prefixes"])
        check("revoke decision: set + length states", 198, rv["set_length_states"])
        check("revoke decision: test histories with decide and finish editing", 1180,
              rv["test_histories_with_decide_and_finish_editing"])
        check("revoke decision: steps sharing the time stamp of the next event", 0,
              rv["test_steps_sharing_time_stamp_with_next_event"])
    else:
        FAILS.append("missing exploratory_revoke_example.csv/.json")
        print("FAIL run run_revoke_example.py first")


def all_steps():
    print("\n== Exploratory analysis of all candidate steps (main Section 6.5, Table 11, Fig. 5; Tables S6 and S10)")
    f = R / "exploratory_all_steps_heldout_per_step.csv"
    if not f.exists():
        FAILS.append("missing exploratory_all_steps_heldout_per_step.csv")
        print("FAIL run run_all_steps_heldout.py first")
        return
    s = pd.read_csv(f)
    done = s[s.analysed]
    check("family size", 33, len(s))
    check("analysed steps", 24, len(done))
    check("not analysed (fewer than 300 test units)", 9, int((~s.analysed).sum()))
    dc = done.confirmed_decision.value_counts()
    check("confirmed rule-outs", 11, int(dc.get("ruled out (confirmed)", 0)))
    check("confirmed supported gains", 1, int(dc.get("supported (confirmed)", 0)))
    check("not confirmed", 12, int(dc.get("not confirmed", 0)))
    ro = done[done.confirmed_decision == "ruled out (confirmed)"]
    check("rule-outs given by U0 under all orders", 5, int(ro.U0_rules_out_all_orders.sum()))
    check("rule-outs given by R under all orders", 6, int(ro.R_rules_out_all_orders.sum()))
    check("rule-outs given by V under all orders", 10, int(ro.V_rules_out_all_orders.sum()))
    check("rule-outs given by min(U0,R)", 10, int(ro.min_U0_R_rules_out_all_orders.sum()))
    check("steps where H rules out under all orders", 9, int(done.H_rules_out_all_orders.sum()))
    check("steps where min(U0,R,H) rules out", 12, int(done.min_U0_R_H_rules_out_all_orders.sum()))
    check("steps where min(V,H) rules out under all orders", 12, int(done.min_V_H_rules_out_all_orders.sum()))
    small_h, ceiling = done.max_history_H_pts < 5, (done.max_history_H_pts >= 5) & (done.max_ceiling_U0_pts < 5)
    check("Fig. 5: small reconstruction loss (H < 5)", 9, int(small_h.sum()))
    check("Fig. 5: of which ruled out", 8, int((small_h & (done.confirmed_decision == "ruled out (confirmed)")).sum()))
    check("Fig. 5: reduced rule near the ceiling (U0 < 5 <= H)", 3, int(ceiling.sum()))
    check("Fig. 5: of which ruled out", 3, int((ceiling & (done.confirmed_decision == "ruled out (confirmed)")).sum()))
    idx = done.set_index("step")
    dec = {"ruled out": "ruled out (confirmed)", "supported": "supported (confirmed)", "inconclusive": "not confirmed"}
    for log, step, n, length, amb, lo, u, u0, rec, h, d in TABLE_S6:
        r = idx.loc[step]
        check(f"Table S6 {step}: n", n, int(r.n))
        check(f"Table S6 {step}: median prefix length", length, float(r.median_prefix_length))
        check(f"Table S6 {step}: ambiguity", amb, float(r.ambiguity_file_pct), 1)
        check(f"Table S6 {step}: L", lo, float(r.min_lower_pts), 2)
        check(f"Table S6 {step}: U", u, float(r.max_upper_pts), 2)
        check(f"Table S6 {step}: U0", u0, float(r.max_ceiling_U0_pts), 2)
        check(f"Table S6 {step}: R", rec, float(r.max_recon_R_pts), 2)
        check(f"Table S6 {step}: H", h, float(r.max_history_H_pts), 2)
        check(f"Table S6 {step}: decision", dec[d], r.confirmed_decision)
    for step, dd, do in (("calculate_complete", 4.12, 26.24), ("check_complete", 0.57, 6.97),
                         ("finish payment_complete", 0.97, 30.60), ("remove document_complete", 1.72, 10.59),
                         ("save_complete", 4.63, 10.65)):
        check(f"Table S10 {step}: fitted gap d", dd, float(idx.loc[step].fitted_gap_file_pts), 2)
        check(f"Table S10 {step}: difference of accuracy limits d_O", do, float(idx.loc[step].oracle_difference_file_pts), 2)
    dis = done[(done.fitted_gap_file_pts - 5) * (done.oracle_difference_file_pts - 5) < 0]
    check("steps where d and d_O fall on opposite sides of the margin", 5, len(dis))


def main():
    simulation()
    benchmark()
    heldout()
    all_steps()
    print(f"\n{N_CHECKS - len(FAILS)} of {N_CHECKS} checks passed.")
    if FAILS:
        print("FAILED:", *FAILS, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
