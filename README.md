# When is a simpler process history enough? Code and results

This repository contains the code, the frozen analysis plans and all result files for the paper
*"When Is a Simpler Process History Enough? Finite-Sample Bounds for Next-Activity Prediction"*.

The study asks how much optimal next-activity accuracy is lost when the history at a process step
is reduced from the full sequence of activities to the set of distinct activities, the current
activity and the number of events. The code computes finite-sample confidence bounds for this
accuracy loss and, at a margin of five percentage points, decides whether the simpler history is
sufficient (a relevant loss is ruled out), a relevant loss is supported, or the evidence is
inconclusive. The code and the result files use the earlier word *gain* (of keeping the sequence)
for this loss. It covers three evaluations: simulations with known losses, an initial temporal
benchmark on BPI Challenge logs, and a held-out validation on four further public logs.

## Contents

```
analysis/                 code, frozen plans and results; run every command from this folder
  pred_limit/             library: encodings, learners, confidence bounds, simulation generators
  scripts/                conversion of the public XES logs to CSV
  tests/                  unit tests (pytest)
  results/                every result file used in the paper (see the table below)
  run_*.py                analysis entry points
  make_figures.py         data figures of the paper (Figs. 3-5 and Fig. S1)
  figures/src/            TikZ sources of the schematic Figs. 1 and 2 (compile with pdflatex)
  verify_reported_counts.py   checks the main published numbers against the result files
  posthoc_review/         the four post hoc checks of Online Resource 1, Section S11 (see its README)
  PREREGISTRATION_*.md    frozen analysis plans, each with its SHA-256 file
  LOCAL_PROTOCOL.md, LOCAL_FILES.sha256, SUBMISSION_DECISION_RULE.md, CLARIFICATION_2026-11-26.md
                          protocol records of the held-out validation and of the benchmark
  stageD_v5_assignment.*  the saved random assignment of units to roles (held-out validation)
docs/DATA.md              data sources, file names, DOIs and hashes
docs/PROTOCOL_HISTORY.md  analysis stages, deviations and post hoc additions
bpi_events/               place for the converted benchmark logs (not included)
stageD_events/            place for the converted held-out logs (not included)
```

## Requirements

Python 3.13 and one of two pinned environments:

| File | Versions | Used for |
|---|---|---|
| `analysis/requirements.txt` | numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, matplotlib 3.11.2, pytest 9.1.1 | benchmark, simulations, exploratory analyses, figures |
| `analysis/requirements-audited.txt` | numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, matplotlib 3.10.8, pytest 9.0.2 | held-out validation (`run_local_validation.py`); this file is frozen by the plan hash |

```bash
cd analysis
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # or requirements-audited.txt
.venv/bin/python -m pytest -q                     # 76 tests
```

All tests pass in both environments. On Windows use `.venv\Scripts\python -X utf8 ...`.
`make_figures.py` uses LaTeX (pdflatex with the Latin Modern fonts) when it is available, as in
the paper; without LaTeX it uses built-in fonts.

## Data

The event logs are public but are not included here; their own terms apply. Download the XES files
listed in [`docs/DATA.md`](docs/DATA.md) from 4TU.ResearchData, check their hashes, and convert them
from the `analysis` folder:

```bash
python -I scripts/convert_xes.py <XES file> ../bpi_events/<name>.csv.gz       # 11 benchmark files
python -I scripts/convert_xes.py <XES file> ../stageD_events/<name>.csv.gz    # bpi2013i, bpi2018, rtfm, sepsis
python -I scripts/extract_trace_attribute.py "BPI Challenge 2018.xes.gz" ../stageD_events/bpi2018_applicants.csv applicant year
```

The held-out scripts check the content hash of every Stage D input file against the frozen plan
before they run.

## Reproducing the results

Run from `analysis/`, in this order. Times were measured on two CPU cores.

| Analysis | Command | Output in `results/` | Paper | Time |
|---|---|---|---|---|
| Benchmark: selection check | `python run_benchmark.py screen` | `stageB_candidate/` (compared with the frozen Stage B plan) | Section 6.1.1, Table 6 | 1.3 min |
| Benchmark: primary and secondary intervals | `python run_benchmark.py confirm` | `v2b_confirmation.csv`, `v2b_confirmation_info.json` | Table 7, Table S1 | 0.7 min |
| One line per purchase order (Stage C) | `python run_stageC.py` | `stageC.csv`, `stageC_info.json` | Section 6.3.1, Table S2 | 0.4 min |
| Exploratory benchmark checks | `python run_exploratory.py` | `exploratory.json` | Section 6.3.1 | 1.1 min |
| Line-weighted Hoeffding check | `python run_line_weighted_check.py` | `line_weighted_hoeffding.json` | Section 6.3.1, Section S2 | 0.3 min |
| Tie orders, counts, history-only bound, PTC overlap | `python run_posthoc_review.py` | `posthoc_review.json`, `primary_counts.csv` | Sections 6.1.2 and 6.3.1, Table S3 | 2.3 min |
| Simulation | `python run_sim_final.py` | `sim_final_runs.csv`, `sim_final_summary.csv`, `sim_final_logs.csv` | Section 5.2, Table 5 | 1.2 min |
| History-only bound in the simulation | `python run_sim_history_only.py` | `sim_history_only_*.csv` | Table 5, Table S11 | 0.9 min |
| Naive Wald intervals (simulation) | `python run_compare_naive_wald.py` | `exploratory_naive_wald_comparison_*.csv` | Section 5.3, Fig. 4 | 1.6 min |
| Thresholded point estimates (simulation) | `python run_compare_point_estimates.py` | `exploratory_point_estimate_comparison_*.csv` | Section 5.3, Fig. 4 | 1.3 min |
| Hoeffding bounds instead of Eq. (3) (simulation) | `python run_compare_hoeffding.py` | `exploratory_hoeffding_comparison.csv` | Section 5.3, Section S4.3 | 3 s |
| Simulation results by setting | `python run_simulation_summary.py` | `simulation_summary_by_setting.csv` | Table S7 | 2 s |
| Held-out validation | `python -X utf8 run_local_validation.py` | `local_validation/` | Section 6.2, Tables 8-9 | 1.1 min |
| All candidate steps of the held-out logs | `python -X utf8 run_all_steps_heldout.py` | `exploratory_all_steps_heldout_per_order.csv`, `..._per_step.csv` | Section 6.3.3, Fig. 5, Tables S6, S10 and S11 | 1.1 min |
| BPI 2018 with cases as units | `python -X utf8 run_case_level_sensitivity.py` | `exploratory_case_level_sensitivity.csv` | Section 6.2.2 | 0.5 min |
| Where the BPI 2018 loss comes from | `python -X utf8 run_revoke_example.py` | `exploratory_revoke_example.csv`, `exploratory_revoke_example.json` | Section 6.3.2, Table 10 | not timed |
| Figures 3, 4, 5 and S1 | `python make_figures.py` | `figures/Fig3.pdf`, `Fig4.pdf`, `Fig5.pdf`, `FigS1.pdf` | Figs. 3-5, Fig. S1 | 10 s |
| Check of the main published numbers | `python verify_reported_counts.py` | printed report (676 checks) | all of the above | 5 s |
| Four post hoc checks | scripts in `posthoc_review/` (see its README) | `posthoc_review/` | Section S11 | not timed |

The benchmark scripts read `../bpi_events` and the held-out scripts read `../stageD_events`
(`--events-dir` changes the first). Figures 1 and 2 of the paper are schematic diagrams and are not
drawn from data; their TikZ sources are in `analysis/figures/src/`. `run_compare_point_estimates.py` must run before `run_simulation_summary.py`, and
`run_compare_hoeffding.py` reads its output.

## Checking integrity

- `python -X utf8 run_local_validation.py --verify-only` checks the hash of the held-out plan, of
  every file it lists (code, assignment and input data) and of the files in `LOCAL_FILES.sha256`,
  without computing any outcome. `run_benchmark.py` and `run_stageC.py` check the hashes of the
  Stage A, B and C plans before they run.
- `cd results/local_validation && sha256sum -c RESULT_FILES.sha256` checks the 18 archived output
  files of the held-out validation.
- `python verify_reported_counts.py` checks the main reported numbers against the result files. It does
  not refit the models and does not cover the post hoc checks of Section S11.

**Frozen files.** The following files are listed with their SHA-256 hash in
`PREREGISTRATION_stageD_v5.md` or `LOCAL_FILES.sha256` and must not be edited, not even their
comments: `run_stageD_v5.py`, `run_local_validation.py`, `local_evidence.py`,
`pred_limit/__init__.py`, `abstractions.py`, `benchmark.py`, `generators.py`, `predictors.py`,
`vlmc.py`, `scripts/convert_xes.py`, `scripts/extract_trace_attribute.py`,
`requirements-audited.txt`, `SUBMISSION_DECISION_RULE.md`, `LOCAL_PROTOCOL.md`,
`stageD_v5_assignment.csv.gz`, `stageD_v5_assignment_info.json`, `tests/test_local_resume.py`,
`results/sim_final_runs.csv`, `results/exploratory_naive_wald_comparison_runs.csv` and
`results/primary_counts.csv`. If one of them changes, the held-out scripts stop. The frozen
records keep their original wording; it refers to the earlier name of the `analysis` folder
(`predictability-pilot`) and to a registration workflow that was replaced by local execution
(see `LOCAL_PROTOCOL.md`).

**Held-out runner.** `run_local_validation.py` writes to `results/local_validation/` and keeps its
progress in `checkpoints.sqlite` in that folder, so that an interrupted run can resume. The
repository holds the outputs of the original run without the checkpoint database. Running the
script again recomputes and replaces these files; apart from run times and the last digits of
floating-point numbers, the results are identical. The runner also writes `SEND_TO_REVIEW.zip`, a
copy of its outputs and protocol files. All other scripts reproduce the archived result files byte
for byte, except the recorded run times.

## Licence

The code is released under the MIT licence (see `LICENSE`). The event logs are not part of this
repository and keep the terms of their original publishers.

## Citation

If you use this code, please cite the accompanying paper.
