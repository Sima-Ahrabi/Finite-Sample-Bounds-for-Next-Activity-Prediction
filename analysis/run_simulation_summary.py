"""Simulation results by process, step and log size (Supplementary Table S7). No new runs.

    python run_simulation_summary.py

Reads results/sim_final_runs.csv and results/exploratory_point_estimate_comparison_runs.csv
(run run_compare_point_estimates.py first) and writes results/simulation_summary_by_setting.csv.
One row per process, step t and number of cases (20 runs each). Gains, bounds and widths are in
percentage points; accuracies in percent. `mean_lower_pts` and `mean_upper_pts` are means over the
20 runs, while the decision counts are per run, so a row whose mean upper end is above five
points can still contain rule-outs.
"""
from __future__ import annotations

import pandas as pd

KEYS = ["process", "t", "n_cases", "rep"]


def r1(x):
    """Round to one decimal, halves away from zero (44.85 -> 44.9), robust to float error."""
    return float(round(x + (1e-9 if x >= 0 else -1e-9), 1))


def main():
    sim = pd.read_csv("results/sim_final_runs.csv")
    pe = pd.read_csv("results/exploratory_point_estimate_comparison_runs.csv")
    df = sim.merge(pe[KEYS + ["seq_rule_correct", "set_rule_correct", "oracle_seq_correct", "oracle_set_correct",
                              "fitted_gap_outcome", "oracle_difference_outcome"]], on=KEYS, how="inner", validate="1:1")
    if len(df) != len(sim):
        raise RuntimeError("the two result files do not describe the same runs")
    rows = []
    for (proc, t, n_cases), g in df.groupby(["process", "t", "n_cases"]):
        pct = lambda col: r1(100 * (g[col] / g.n_test).mean())
        r = {"process": proc, "t": t, "n_cases": n_cases, "runs": len(g),
             "population_gain_pts": r1(100 * g.true_gain.iloc[0]),
             "mean_observed_history_gain_pts": r1(100 * g.true_gain_cond.mean()),
             "covered_population": int(g.covered.sum()), "covered_observed_histories": int(g.covered_cond.sum()),
             "seq_rule_accuracy_pct": pct("seq_rule_correct"), "set_rule_accuracy_pct": pct("set_rule_correct"),
             "seq_oracle_accuracy_pct": pct("oracle_seq_correct"), "set_oracle_accuracy_pct": pct("oracle_set_correct"),
             "mean_lower_pts": r1(100 * g.lower_end.mean()), "mean_upper_pts": r1(100 * g.upper_end.mean()),
             "mean_width_pts": r1(100 * (g.upper_end - g.lower_end).mean()),
             "ruled_out": int((g.decision == "gain ruled out").sum()),
             "supported": int((g.decision == "meaningful gain").sum()),
             "inconclusive": int((g.decision == "inconclusive").sum())}
        for m, col in (("fitted_gap", "fitted_gap_outcome"), ("oracle_difference", "oracle_difference_outcome")):
            r[f"{m}_wrong_simplify"] = int((g[col] == "wrong_simplify").sum())
            r[f"{m}_wrong_keep"] = int((g[col] == "wrong_keep").sum())
        rows.append(r)
    out = pd.DataFrame(rows)
    order = {"A": 0, "B": 1, "C": 2}
    out = out.sort_values(["process", "t", "n_cases"], key=lambda c: c.map(order) if c.name == "process" else c)
    out.to_csv("results/simulation_summary_by_setting.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))
    print("coverage:", int(out.covered_population.sum()), "and", int(out.covered_observed_histories.sum()),
          "of", int(out.runs.sum()))


if __name__ == "__main__":
    main()
