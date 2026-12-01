# Local held-out validation — review summary

**Unregistered analysis.** Fixed design and saved assignment; development-only selection; independent test partition under the assumptions. No public preregistration is claimed.

- Logs listed: 4; selected steps: 1; recorded step/order rows: 3.
- Confirmed supported gains: 1; confirmed rule-outs: 0; other selected steps: 0.
- Added-value steps beyond applicable population baselines: 1.
- Reconstruction R rules out under all three orders while U0 fails in at least one: 0.

**Editorial policy:** strong interval-added-value evidence; consider Process Science.

## How to interpret the tables

- `confirmation_summary.csv` uses the original three-order agreement and added-value rules. `defence_per_step.csv` makes baseline comparisons explicit.
- `defence_per_order.csv` reports integer counts, accuracy percentages, and bound endpoints in percentage points. A negative fitted gap is possible; it is not the optimal gain.
- H is deterministic for the observed cohort, not a new-case population bound. `fixed_cohort_upper_including_H_pp` is descriptive for that separate target only.
- The oracle headroom equals U0 minus the interval-only upper bound (before taking the minimum with R). Small headroom explains why the oracle may add little beyond U0.
- All tie orders define potentially different targets; agreement is a robustness rule, not evidence that one order is true.
- All population guarantees remain conditional on independent, common-population units and the specified eligibility rules. Random assignment does not establish those assumptions.
- Archived simulation comparisons are exploratory and evaluate inclusion of the **optimal** gain. Naive Wald intervals target trained-rule differences, not the optimal gain; the pooled cross-fitted interval is heuristic. No claim about Williamson et al. is made.
- The archived simulations and primary diagnostics are summaries of previous saved outputs, not new runs. They were not used to select any test steps here.

