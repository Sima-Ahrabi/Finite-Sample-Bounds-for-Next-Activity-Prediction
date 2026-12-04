# Analysis stages, deviations and post hoc additions

The plans are local records identified by SHA-256 hashes. A hash shows that a file has not changed
since the hash was computed; it does not show when the file was written. No plan was publicly
registered.

## Stages

| Stage | Record | What it fixes |
|---|---|---|
| A | `PREREGISTRATION_v2_stageA.md` (SHA-256 file states 2026-11-26 09:10 UTC) | analysis rules of the initial temporal benchmark |
| B | `PREREGISTRATION_v2_stageB.md` (2026-11-26 09:14 UTC) | the ten selected benchmark steps and learners |
| C | `PREREGISTRATION_v2_stageC.md` (2026-11-26 10:15 UTC) | sensitivity analysis with one line per BPI 2019 purchase order |
| - | `CLARIFICATION_2026-11-26.md` | corrections to the wording of Stages A and B (no number changed) |
| D | `PREREGISTRATION_stageD_v5.md`, `stageD_v5_assignment.csv.gz` (assignment drawn 2026-11-30 11:33 UTC) | design of the held-out validation on four further logs |
| - | `LOCAL_PROTOCOL.md`, `LOCAL_FILES.sha256` | local, unregistered execution of the Stage D design |
| - | `results/local_validation/` (run 2026-11-30, 14:57-14:58 UTC) | outputs of the held-out validation, with `RESULT_FILES.sha256` |

`SUBMISSION_DECISION_RULE.md` is an editorial rule written before the held-out analysis. It is not
a statistical criterion. It is kept because the Stage D plan lists its hash and the local runner
copies it into its output bundle.

Earlier development work is not part of this archive: a first simulation study, a real-log pilot
on BPI 2017 and BPI 2020 Prepaid Travel Costs (both logs were later excluded from confirmation for
that reason), Stage D plan versions 1-4 and their code checks on BPI 2012. None of them computed
any outcome on the four held-out logs.

## Deviations and clarifications

- Stage B describes its selection as based on development data only. The ranking used development
  accuracies, but eligibility and tie-breaking used test-period example counts (no test labels).
  Population coverage for the initial benchmark is therefore not claimed.
- Stage A equates the current-only rule with the argmax baseline of Weytjens and Weber. The rule
  used here is trained at first occurrences, whereas that baseline counts transitions at all
  occurrences.
- Stage A required both a useful held-out result and a material added value of the reconstruction
  bound before a full paper was pursued. The second part was not met; both are reported.
- The benchmark script first read the selected steps from an unchecked results file. It was changed
  to read the hashed Stage B plan; a rerun gave byte-identical outputs.
- Stage C was planned after the primary and exploratory results were known, before it was run.
- Process B was added to the simulation as a positive control after an internal review, without
  changing the seeds or results of processes A and C.
- The observed-history gain in the simulation was changed from a difference of sums (with tiny
  negative floating-point values set to zero) to a sum of non-negative terms per state. Values
  changed by at most 3e-14; no interval, coverage indicator or decision changed.
- The Stage D plan was executed locally instead of being registered first (`LOCAL_PROTOCOL.md`).
  The statistical design, assignment, families, tie orders, budget and no-replacement rule were not
  changed.

## Code changes that did not change results

- Input checks: the bound functions check 0 <= k <= n and 0 < alpha < 1; the XES converter writes a
  temporary file and checks case, activity and timestamp; the Stage B parser checks columns,
  learner names, duplicates and test counts; Stage C checks the order-id format.
- `run_benchmark.py screen` writes a candidate plan to `results/stageB_candidate/` and compares it
  with the frozen hash; it never overwrites the frozen plan.
- `run_sim_final.py` also stores the reconstruction bound of every run (`recon_ub`);
  `run_sim_history_only.py` compares the interval with min(U0, R, H); `run_posthoc_review.py`
  also reports R and the interval-only upper end. All earlier values stayed the same.

## Post hoc analyses (exploratory)

The history-only bound H, the tie-order sensitivity, the integer counts behind the primary bounds,
the line-weighted Hoeffding check, the naive Wald comparison, the thresholded point estimates, the
analysis of all candidate steps of the held-out logs and the BPI 2018 case-level check were added
after the planned analyses. None of them changes a planned result. The analysis of all candidate
steps reuses the held-out test units; its family was fixed from development data alone.

## Preparation of this archive (1 December 2026)

- Superseded code, plans, dry runs, figures of an earlier manuscript draft and the manuscript
  itself were removed. The code folder was renamed from `predictability-pilot` to `analysis`.
- `tests/test_review_fixes.py` was renamed `tests/test_regression.py`. `tests/test_reallog.py`
  was renamed `tests/test_reconstruction.py` and now tests the functions of
  `pred_limit/benchmark.py` instead of the removed pilot module. The first docstring line of
  `run_posthoc_review.py`, `run_sim_history_only.py` and `tests/test_regression.py` was reworded.
  No frozen file was changed.
- `run_compare_point_estimates.py`, `run_simulation_summary.py`, `run_all_steps_heldout.py`,
  `run_case_level_sensitivity.py`, `make_figures.py`, `verify_reported_counts.py` and
  `tests/test_reproduction_scripts.py` were written for this archive, using the frozen functions
  for every calculation. Their outputs reproduce every value reported for these analyses in the
  paper; `verify_reported_counts.py` checks 635 published numbers against the result files.
- The held-out validation was rerun from scratch on Linux (Python 3.13.18 with the audited library
  versions). Screening, frozen selection and decisions were identical; only run times and the last
  two or three digits of 16-digit floating-point values differed from the archived Windows run.

## Update after an expert review (December 2026)

This update brings the archive into line with the submitted manuscript and Online Resource 1. No
planned analysis was rerun and no frozen file was changed.

- `make_figures.py` now draws every data figure with the paper's current numbering: Fig. 3
  (illustrative sample sizes, from Eq. (3) alone), Fig. 4 (decisions in the simulations; formerly
  Fig. 3), Fig. 5 (all candidate held-out steps; formerly Fig. 4) and Fig. S1 (decisions at margins
  from 1 to 10 points). Labels use the paper's terms (fitted accuracy gap, difference of accuracy
  limits). The plotted counts are unchanged.
- `run_compare_hoeffding.py` (new, post hoc) repeats the simulation decisions with Hoeffding bounds
  in place of Eq. (3), with the same target, budget and decision rule. It reads saved results only
  and writes `results/exploratory_hoeffding_comparison.csv`.
- `run_revoke_example.py` (new, exploratory) computes main Table 10 and the counts quoted with it
  for `revoke decision_complete`, using the frozen held-out examples in file order. It stops unless
  prefix majority reproduces the archived test count. It writes
  `results/exploratory_revoke_example.csv` and `.json`.
- `verify_reported_counts.py` uses the current table and figure numbers and also checks the
  Hoeffding comparison, the threshold convention for point estimates (an estimate of at least five
  points claims a gain; a strict threshold would give 33 instead of 34 errors for the difference of
  accuracy limits), Fig. 3, Fig. S1 and main Table 10: 676 checks in total.
- `README.md` uses the current numbering. Two tests were added for the new scripts (76 tests).

## Post hoc checks before submission (December 2026)

No planned analysis was rerun and no frozen file was changed.

- Held-out tie order. `scripts/convert_xes.py` numbers events across the whole source file, and
  `apply_order` in `run_stageD_v5.py` computes each tie key from the seed, the case identifier and
  this file position. A case's tie order can therefore change when earlier cases in the file change.
  The docstring of `apply_order` ("a case's order depends on nothing else") and the earlier
  description in the paper were too strong. The test
  `test_apply_order_moves_only_tied_events_and_ignores_other_cases` removes the other case after
  the positions are assigned, so it does not detect this. The frozen code is kept as the record of
  the planned analysis, and the paper now describes what it does. `posthoc_review/check_case_order.py`
  repeats the held-out study and the analysis of all candidate steps with positions counted within
  each case: every decision was unchanged (Online Resource 1, Section S11.1).
- `posthoc_review/check_sparse_contexts.py`: simulation with rare reduced histories (Section S11.2).
- `posthoc_review/check_count_learner.py`: process C with other sequence rules (Section S11.3).
- `posthoc_review/check_binary_history.py`: one-question rule at `revoke decision_complete`
  (Section S11.4).
- `results/exploratory_revoke_example.csv` and `.json`, written by `run_revoke_example.py`, were
  missing from the public repository and are restored. With them, `verify_reported_counts.py`
  passes 676 of 676 checks. It does not cover the post hoc checks above; their outputs are in
  `results/posthoc_review/`.

## Readability revision of the paper (December 2026)

No analysis was rerun and no frozen file was changed. All plotted numbers are unchanged.

- The paper now calls the quantity $D$ the *accuracy loss* caused by simplifying the history
  (earlier: the *gain* of keeping the sequence). The code, the result files and their column names
  keep the word *gain*; both words mean the same quantity.
- `make_figures.py`: only text labels changed. Decisions are labelled "Simpler history sufficient",
  "Relevant loss supported" and "Inconclusive" (Fig. 5: "No confirmed decision"); "three orders"
  became "three orderings"; Fig. 5 says "Few reconstruction failures" and "Reduced rule close to
  100% accuracy"; the y-axis of Fig. S1 is "Number of evaluations". `results/figures/` holds the
  regenerated PDFs.
- `figures/src/Fig1.tex` and `figures/src/Fig2.tex` (new): TikZ sources of the schematic Figs. 1
  and 2, which were missing from the repository. They were rebuilt from the published PDFs with the
  same layout and the new labels (for example, "empirical accuracy limit" instead of "empirical
  oracle").
- `README.md` uses the paper's current section and table numbers.
