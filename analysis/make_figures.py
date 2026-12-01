"""Data figures of the paper, drawn from the result files (vector PDF).

    python make_figures.py

Fig. 3: decisions at the five-point margin in the 1,120 simulated evaluations, for the proposed
        interval, the two thresholded point estimates and the two naive Wald intervals
        (results/exploratory_point_estimate_comparison_runs.csv,
         results/exploratory_naive_wald_comparison_runs.csv).
Fig. 4: the 24 analysed steps of the held-out logs, placed by the maxima of H and U0 over the
        three event orders (results/exploratory_all_steps_heldout_per_step.csv).
Figures 1 and 2 of the paper are schematic diagrams and are not drawn from data.

Writes results/figures/Fig3.pdf and results/figures/Fig4.pdf. Text is typeset with LaTeX (pgf
backend, Latin Modern fonts) when a LaTeX installation is found, otherwise with matplotlib's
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

OUT = "results/figures"
MARGIN = 0.05
INK, GREY_TEXT = "#1a1a1a", "#6b6b6b"
SLATE, RED, AMBER, LIGHT = "#4b5869", "#e0383e", "#f2a20c", "#d9d9d9"
BLUE, ORANGE, GREY, SHADE = "#1f77d0", "#e8692a", "#4d4d4d", "#e8f0fb"
matplotlib.rcParams.update({"font.size": 9, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                            "ytick.major.width": 0.6, "axes.edgecolor": GREY_TEXT})


def outcomes(decision_claims_gain, decided, true_gain):
    """Counts of correct / wrong-simplify / wrong-keep / inconclusive decisions."""
    big = true_gain >= MARGIN
    wrong_simplify = decided & ~decision_claims_gain & big
    wrong_keep = decided & decision_claims_gain & (true_gain <= MARGIN)
    inconclusive = ~decided
    correct = ~(wrong_simplify | wrong_keep | inconclusive)
    return [int(correct.sum()), int(wrong_simplify.sum()), int(wrong_keep.sum()), int(inconclusive.sum())]


def fig3():
    pe = pd.read_csv("results/exploratory_point_estimate_comparison_runs.csv")
    w = pd.read_csv("results/exploratory_naive_wald_comparison_runs.csv")
    g_pe, g_w = pe.true_gain.to_numpy(), w.true_gain.to_numpy()
    all_decided = np.ones(len(pe), dtype=bool)

    def from_decisions(dec, g):
        dec = np.asarray(dec)
        return outcomes(dec == "meaningful gain", dec != "inconclusive", g)

    rows = [("Fitted gap $d$", outcomes(pe.fitted_gap.to_numpy() >= MARGIN, all_decided, g_pe)),
            ("Oracle difference $d_O$", outcomes(pe.oracle_difference.to_numpy() >= MARGIN, all_decided, g_pe)),
            ("Naive paired Wald", from_decisions(w.naive_wald_paired_decision, g_w)),
            ("Naive pooled cross-fitted Wald", from_decisions(w.naive_wald_pooled_cf_decision, g_w)),
            ("Proposed interval", from_decisions(pe.interval_decision, g_pe))]
    colors = [SLATE, RED, AMBER, LIGHT]
    names = ["Correct", "Wrong: simplify", "Wrong: keep", "Inconclusive"]
    fig, ax = plt.subplots(figsize=(453.543 / 72, 209.764 / 72))
    total = sum(rows[0][1])
    for i, (label, counts) in enumerate(rows):
        y, left = len(rows) - 1 - i, 0
        for k, (c, col) in enumerate(zip(counts, colors)):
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
        ax.text(total * 1.015, y, f"{rate:.1f}\\%" if USE_PGF else f"{rate:.1f}%", va="center", fontsize=9, color=INK)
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
    ax.legend(handles, names, loc="lower left", bbox_to_anchor=(-0.42, 1.12), ncol=4, frameon=False,
              handlelength=1.2, columnspacing=1.4, fontsize=8.5)
    fig.subplots_adjust(left=0.29, right=0.86, top=0.80, bottom=0.17)
    fig.savefig(f"{OUT}/Fig3.pdf")
    plt.close(fig)
    return rows


def fig4():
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
    le = r"$\leq$" if USE_PGF else r"$\leq$"
    ax.text(f(1.3), f(97), f"Small\nreconstruction\nloss ($H${lt}5):\n{int(small_h.sum())} steps,\n"
            f"{int((small_h & ro).sum())} ruled out", ha="center", va="top", fontsize=8, linespacing=1.2)
    ax.text(f(42), f(2.0), f"Reduced rule near the accuracy ceiling\n($U_0${lt}5{le}$H$): {int(ceiling.sum())} steps, "
            f"{int((ceiling & ro).sum())} ruled out", ha="center", va="center", fontsize=8, linespacing=1.25)
    ax.text(f(40), f(92), f"Neither: {int(neither.sum())} steps, {int((neither & sg).sum())} gain supported, "
            f"{int((neither & other).sum())} inconclusive", ha="center", va="center", fontsize=8)
    ticks = [0, 1, 5, 10, 20, 50, 100]
    ax.set_xticks([f(v) for v in ticks]); ax.set_xticklabels([str(v) for v in ticks])
    ax.set_yticks([f(v) for v in ticks]); ax.set_yticklabels([str(v) for v in ticks])
    ax.set_xlabel("History-only bound $H$, maximum over three orders (points)")
    ax.set_ylabel("Ceiling bound $U_0$, maximum over\nthree orders (points)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = [Line2D([], [], ls="", marker="o", ms=5, color=BLUE, mec="white", label="Gain ruled out"),
               Line2D([], [], ls="", marker="^", ms=6, color=ORANGE, mec="white", label="Gain supported"),
               Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=GREY, label="Inconclusive (not confirmed)")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False,
              handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2, fontsize=8.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/Fig4.pdf")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = fig3()
    for label, counts in rows:
        print(f"Fig. 3  {label:32s} correct/wrong simplify/wrong keep/inconclusive = {counts}")
    fig4()
    print(f"wrote {OUT}/Fig3.pdf and {OUT}/Fig4.pdf ({'LaTeX fonts' if USE_PGF else 'built-in fonts'})")


if __name__ == "__main__":
    main()
