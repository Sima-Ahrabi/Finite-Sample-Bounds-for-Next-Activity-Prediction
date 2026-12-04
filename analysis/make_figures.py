"""Data figures of the paper, drawn from Eq. (3) and the result files (vector PDF).

    python make_figures.py

Fig. 3:  illustrative number of test units for a decision at the five-point margin, from the
         bounds of main Eq. (3) alone (no result file is read).
Fig. 4:  decisions at the five-point margin in the 1,120 simulated evaluations, for the proposed
         interval, the two thresholded point estimates and the two naive Wald intervals
         (results/exploratory_point_estimate_comparison_runs.csv,
          results/exploratory_naive_wald_comparison_runs.csv).
Fig. 5:  the 24 analysed steps of the held-out logs, placed by the maxima of H and U0 over the
         three event orders (results/exploratory_all_steps_heldout_per_step.csv).
Fig. S1: decisions of the interval for margins from 1 to 10 points, in the simulations
         (results/sim_final_runs.csv) and in the exploratory analysis of all candidate steps
         (results/exploratory_all_steps_heldout_per_step.csv).
Figures 1 and 2 of the paper are schematic diagrams and are not drawn from data.

Writes results/figures/Fig3.pdf, Fig4.pdf, Fig5.pdf and FigS1.pdf. Text is typeset with LaTeX
(pgf backend, Latin Modern fonts) when a LaTeX installation is found, otherwise with matplotlib's
built-in Computer Modern fonts; the content is the same.
"""
from __future__ import annotations

import os
import shutil

import matplotlib

USE_PGF = shutil.which("pdflatex") is not None
if USE_PGF:
    matplotlib.use("pgf")
    matplotlib.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
                                "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}"})
else:
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                                "axes.formatter.use_mathtext": True, "pdf.fonttype": 42})
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from pred_limit.benchmark import bo_lower, bo_upper

OUT = "results/figures"
MARGIN = 0.05
ETA_FIG3 = 0.05 / 25          # one-sided level per bound for a family of five intervals
INK, GREY_TEXT = "#1a1a1a", "#6b6b6b"
SLATE, RED, AMBER, LIGHT = "#4b5869", "#e0383e", "#f2a20c", "#d9d9d9"
BLUE, ORANGE, GREY, SHADE = "#1f77d0", "#e8692a", "#4d4d4d", "#e8f0fb"
ACC_COLORS = {0.6: "#9ecae1", 0.7: "#4292c6", 0.8: "#08519c", 0.9: "#08306b"}
PCT = r"\%" if USE_PGF else "%"
matplotlib.rcParams.update({"font.size": 9, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                            "ytick.major.width": 0.6, "axes.edgecolor": GREY_TEXT})


def _clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


# ---------------------------------------------------------------- Fig. 3
def upper_end_equal(p: float, n: int, eta: float = ETA_FIG3) -> float:
    """V when both encodings have accuracy p and the accuracy limits equal it (true gain 0)."""
    c = round(p * n)
    return bo_upper(c, n, eta) - bo_lower(c, n, eta)


def lower_end_gain(p: float, n: int, gain: float = 0.10, eta: float = ETA_FIG3) -> float:
    """L when the fitted sequence rule reaches p + gain and the reduced accuracy limit equals p."""
    return max(0.0, bo_lower(round((p + gain) * n), n, eta) - bo_upper(round(p * n), n, eta))


def first_n(condition, p: float, grid) -> int | None:
    """Smallest number of test units in the grid at which the condition holds."""
    for n in grid:
        if condition(p, int(n)):
            return int(n)
    return None


def fig3():
    # multiples of 10, so that every assumed accuracy gives a whole number of correct predictions
    grid = np.unique(10 * np.round(np.logspace(np.log10(100), np.log10(20000), 300) / 10).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(453.543 / 72, 190 / 72), sharey=True)
    panels = [(axes[0], "(a) Simpler history sufficient: upper end $V$", [0.6, 0.7, 0.8, 0.9],
               lambda p, n: 100 * upper_end_equal(p, n), lambda p, n: upper_end_equal(p, n) < MARGIN,
               lambda p: f"{round(100 * p)}{PCT}"),
              (axes[1], "(b) Relevant loss supported: lower end $L$", [0.6, 0.7, 0.8],
               lambda p, n: 100 * lower_end_gain(p, n), lambda p, n: lower_end_gain(p, n) > MARGIN,
               lambda p: f"{round(100 * p) + 10} to {round(100 * p)}{PCT}")]
    crossings = {}
    for ax, title, accs, curve, cond, label in panels:
        for p in accs:
            ax.plot(grid, [curve(p, int(n)) for n in grid], color=ACC_COLORS[p], lw=1.3, label=label(p))
            n_star = first_n(cond, p, range(100, 20001, 10))
            crossings[(title[:3], p)] = n_star
            if n_star is not None:
                ax.plot([n_star], [5], marker="o", ms=3.5, color=ACC_COLORS[p], mec="white", mew=0.5, zorder=4)
        ax.axhline(5, color=GREY, lw=0.7, ls=(0, (4, 3)))
        ax.set_xscale("log")
        ax.set_xlim(100, 20000)
        ax.set_ylim(0, 30)
        ax.set_xticks([100, 300, 1000, 3000, 10000])
        ax.set_xticklabels(["100", "300", "1,000", "3,000", "10,000"])
        ax.minorticks_off()
        ax.set_xlabel("Test units")
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        ax.legend(title="Accuracy", title_fontsize=8, fontsize=8, frameon=False, loc="upper right",
                  handlelength=1.4)
        _clean(ax)
    axes[0].set_ylabel("Bound on the loss (points)")
    axes[0].text(105, 5.6, "margin", fontsize=7.5, color=GREY_TEXT)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(f"{OUT}/Fig3.pdf")
    plt.close(fig)
    return crossings


# ---------------------------------------------------------------- Fig. 4
def outcomes(decision_claims_gain, decided, true_gain):
    """Counts of correct / wrong-simplify / wrong-keep / inconclusive decisions."""
    big = true_gain >= MARGIN
    wrong_simplify = decided & ~decision_claims_gain & big
    wrong_keep = decided & decision_claims_gain & (true_gain <= MARGIN)
    inconclusive = ~decided
    correct = ~(wrong_simplify | wrong_keep | inconclusive)
    return [int(correct.sum()), int(wrong_simplify.sum()), int(wrong_keep.sum()), int(inconclusive.sum())]


def fig4():
    pe = pd.read_csv("results/exploratory_point_estimate_comparison_runs.csv")
    w = pd.read_csv("results/exploratory_naive_wald_comparison_runs.csv")
    g_pe, g_w = pe.true_gain.to_numpy(), w.true_gain.to_numpy()
    all_decided = np.ones(len(pe), dtype=bool)

    def from_decisions(dec, g):
        dec = np.asarray(dec)
        return outcomes(dec == "meaningful gain", dec != "inconclusive", g)

    # a point estimate of at least five points claims a gain
    rows = [("Fitted accuracy gap $d$", outcomes(pe.fitted_gap.to_numpy() >= MARGIN, all_decided, g_pe)),
            ("Difference of accuracy limits $d_O$", outcomes(pe.oracle_difference.to_numpy() >= MARGIN, all_decided, g_pe)),
            ("Naive paired Wald", from_decisions(w.naive_wald_paired_decision, g_w)),
            ("Naive pooled cross-fitted Wald", from_decisions(w.naive_wald_pooled_cf_decision, g_w)),
            ("Proposed interval", from_decisions(pe.interval_decision, g_pe))]
    colors = [SLATE, RED, AMBER, LIGHT]
    names = ["Correct", "Wrong: simplify", "Wrong: keep", "Inconclusive"]
    fig, ax = plt.subplots(figsize=(453.543 / 72, 209.764 / 72))
    total = sum(rows[0][1])
    for i, (label, counts) in enumerate(rows):
        y, left = len(rows) - 1 - i, 0
        for c, col in zip(counts, colors):
            if c:
                ax.barh(y, c, left=left, color=col, height=0.62, edgecolor="white", linewidth=0.8)
                txt = f"{c:,}"
                if c >= 60:
                    ax.text(left + c / 2, y, txt, ha="center", va="center", fontsize=9,
                            color="white" if col in (SLATE, RED) else INK)
                else:
                    ax.text(left + c / 2, y + 0.42, txt, ha="center", va="bottom", fontsize=9, color=INK)
            left += c
        decided = counts[0] + counts[1] + counts[2]
        rate = 100 * (counts[1] + counts[2]) / decided if decided else 0.0
        ax.text(total * 1.015, y, f"{rate:.1f}{PCT}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.text(total * 1.015, len(rows) - 0.55, "Observed error\nrate among\ndecisions", fontsize=8,
            color=GREY_TEXT, va="bottom", linespacing=1.2)
    ax.set_xlim(0, total)
    ax.set_xlabel("Simulated evaluations at the five-point margin", color=GREY_TEXT)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(handles, names, loc="lower left", bbox_to_anchor=(-0.50, 1.12), ncol=4, frameon=False,
              handlelength=1.2, columnspacing=1.4, fontsize=8.5)
    fig.subplots_adjust(left=0.335, right=0.86, top=0.80, bottom=0.17)
    fig.savefig(f"{OUT}/Fig4.pdf")
    plt.close(fig)
    return rows


# ---------------------------------------------------------------- Fig. 5
def fig5():
    s = pd.read_csv("results/exploratory_all_steps_heldout_per_step.csv")
    s = s[s.analysed].copy()
    f = np.sqrt
    small_h = s.max_history_H_pts < 5
    ceiling = (s.max_history_H_pts >= 5) & (s.max_ceiling_U0_pts < 5)
    neither = ~(small_h | ceiling)
    ro = s.confirmed_decision == "ruled out (confirmed)"
    sg = s.confirmed_decision == "supported (confirmed)"
    fig, ax = plt.subplots(figsize=(430.866 / 72, 272.126 / 72))
    ax.set_xlim(-0.25, f(100))
    ax.set_ylim(-0.25, f(100))
    ax.axvspan(-0.25, f(5), color=SHADE, zorder=0, lw=0)
    ax.axhspan(-0.25, f(5), color=SHADE, zorder=0, lw=0)
    ax.axvline(f(5), color=GREY, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.axhline(f(5), color=GREY, lw=0.7, ls=(0, (4, 3)), zorder=1)
    x, y = f(s.max_history_H_pts), f(s.max_ceiling_U0_pts)
    ax.scatter(x[ro], y[ro], s=22, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    ax.scatter(x[sg], y[sg], s=46, marker="^", color=ORANGE, edgecolor="white", linewidth=0.6, zorder=4)
    other = ~(ro | sg)
    ax.scatter(x[other], y[other], s=26, facecolor="white", edgecolor=GREY, linewidth=0.9, zorder=3)
    for _, r in s[sg].iterrows():
        ax.annotate(f"{r.step.replace('_complete', '')} ({'BPI 2018' if r.log == 'BPI18' else r.log})",
                    xy=(f(r.max_history_H_pts), f(r.max_ceiling_U0_pts)), xytext=(f(19), f(19)), fontsize=8,
                    ha="left", va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6, shrinkA=2, shrinkB=4))
    lt = "$<$" if USE_PGF else "<"
    le = r"$\leq$"
    ax.text(f(1.3), f(97), f"Few\nreconstruction\nfailures ($H${lt}5):\n{int(small_h.sum())} steps,\n"
            f"{int((small_h & ro).sum())} sufficient", ha="center", va="top", fontsize=8, linespacing=1.2)
    ax.text(f(42), f(2.0), f"Reduced rule close to 100{PCT} accuracy\n($U_0${lt}5{le}$H$): {int(ceiling.sum())} steps, "
            f"{int((ceiling & ro).sum())} sufficient", ha="center", va="center", fontsize=8, linespacing=1.25)
    ax.text(f(40), f(92), f"Neither: {int(neither.sum())} steps, {int((neither & sg).sum())} relevant loss, "
            f"{int((neither & other).sum())} not confirmed", ha="center", va="center", fontsize=8)
    ticks = [0, 1, 5, 10, 20, 50, 100]
    ax.set_xticks([f(v) for v in ticks]); ax.set_xticklabels([str(v) for v in ticks])
    ax.set_yticks([f(v) for v in ticks]); ax.set_yticklabels([str(v) for v in ticks])
    ax.set_xlabel("History-only bound $H$, maximum over three orderings (points)")
    ax.set_ylabel("Ceiling bound $U_0$, maximum over\nthree orderings (points)")
    _clean(ax)
    handles = [Line2D([], [], ls="", marker="o", ms=5, color=BLUE, mec="white", label="Simpler history sufficient"),
               Line2D([], [], ls="", marker="^", ms=6, color=ORANGE, mec="white", label="Relevant loss supported"),
               Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=GREY, label="No confirmed decision")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False,
              handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2, fontsize=8.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/Fig5.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Fig. S1
def decisions_by_margin(lower, upper, margins):
    """Rule-outs, supported gains and inconclusive results at each margin (strict inequalities).
    `lower` and `upper` are in points; for the exploratory steps they are the minimum lower end and
    the maximum upper end over the three orders, so a decision holds under all orders."""
    lower, upper = np.asarray(lower), np.asarray(upper)
    out = []
    for m in margins:
        ro, sg = upper < m, lower > m
        out.append((int(ro.sum()), int(sg.sum()), int((~ro & ~sg).sum())))
    return np.array(out)


def figS1():
    margins = np.round(np.arange(1.0, 10.0001, 0.05), 2)
    sim = pd.read_csv("results/sim_final_runs.csv")
    steps = pd.read_csv("results/exploratory_all_steps_heldout_per_step.csv")
    steps = steps[steps.analysed]
    data = [("(a) Simulations (1,120 evaluations)", decisions_by_margin(100 * sim.lower_end, 100 * sim.upper_end, margins)),
            ("(b) Exploratory analysis (24 steps, three orderings)",
             decisions_by_margin(steps.min_lower_pts, steps.max_upper_pts, margins))]
    fig, axes = plt.subplots(1, 2, figsize=(453.543 / 72, 180 / 72))
    for ax, (title, d) in zip(axes, data):
        for k, (name, col) in enumerate([("Simpler history sufficient", BLUE), ("Relevant loss supported", ORANGE), ("Inconclusive", GREY)]):
            ax.step(margins, d[:, k], where="post", color=col, lw=1.3, label=name)
        ax.axvline(5, color=GREY, lw=0.7, ls=(0, (1, 2)))
        ax.set_xlim(1, 10)
        ax.set_xticks(range(1, 11))
        ax.set_ylim(0, None)
        ax.set_xlabel(r"Margin $\delta$ (points)")
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        _clean(ax)
    axes[0].set_ylabel("Number of evaluations")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8.5, frameon=False, handlelength=1.6,
               columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, w_pad=1.5, rect=(0, 0, 1, 0.9))
    fig.savefig(f"{OUT}/FigS1.pdf")
    plt.close(fig)
    return {m: (data[0][1][i].tolist(), data[1][1][i].tolist()) for i, m in enumerate(margins) if m in (2.0, 5.0, 10.0)}


def main():
    os.makedirs(OUT, exist_ok=True)
    crossings = fig3()
    for (panel, p), n in crossings.items():
        print(f"Fig. 3  {panel} accuracy {p:.0%}: margin crossed at {n} test units")
    rows = fig4()
    for label, counts in rows:
        print(f"Fig. 4  {label:40s} correct/wrong simplify/wrong keep/inconclusive = {counts}")
    fig5()
    for m, (s, e) in figS1().items():
        print(f"Fig. S1 margin {m:4.1f}: simulations ruled out/supported/inconclusive = {s}; exploratory = {e}")
    print(f"wrote {OUT}/Fig3.pdf, Fig4.pdf, Fig5.pdf and FigS1.pdf "
          f"({'LaTeX fonts' if USE_PGF else 'built-in fonts'})")


if __name__ == "__main__":
    main()
