# Post hoc checks (Online Resource 1, Section S11)

These four checks were designed after the planned and exploratory analyses. They change no planned
result and are not confirmations. They read the frozen code, plans and saved results of this
repository; they do not change any frozen file. Their outputs are in `../results/posthoc_review/`.

| Script | Section | What it does | Output in `analysis/results/posthoc_review/` |
|---|---|---|---|
| `check_case_order.py` | S11.1 | Repeats the held-out study and the analysis of all candidate steps with tie keys computed from event positions counted within each case. Also counts the set + length states that mix the two previous activities at `revoke decision_complete` (main Section 6.3.2). | `case_relative_per_order.csv`, `case_relative_selected_step.csv`, `case_relative_by_step.csv`, `prev_activity_mixed_states.json` |
| `check_sparse_contexts.py` | S11.2 | Simulation with rare reduced histories (800 logs, 40-point population gain). | `sparse_contexts.csv` |
| `check_count_learner.py` | S11.3 | Process C at prefix length six: replaces only the sequence rule used for the lower end, on the original 80 splits. Stops if a split differs from the archive. | `count_learner.csv` |
| `check_binary_history.py` | S11.4 | One-question rule at `revoke decision_complete`, selected on development data. | `binary_history.json` |

## How to run

Run from the repository root. `--repo .` is the repository root. `--events` is the folder with the
converted held-out logs (see `../../stageD_events/README.md` and `../../docs/DATA.md`).

```sh
python analysis/posthoc_review/check_sparse_contexts.py --repo . --out analysis/results/posthoc_review/sparse_contexts.csv
python analysis/posthoc_review/check_count_learner.py   --repo . --out analysis/results/posthoc_review/count_learner.csv
python analysis/posthoc_review/check_case_order.py      --repo . --events stageD_events --out analysis/results/posthoc_review
python analysis/posthoc_review/check_binary_history.py  --repo . --events stageD_events --out analysis/results/posthoc_review/binary_history.json
```

The first two scripts need no event data and reproduce the saved outputs exactly. The last two
need the converted held-out logs. `verify_reported_counts.py` does not cover these checks.
