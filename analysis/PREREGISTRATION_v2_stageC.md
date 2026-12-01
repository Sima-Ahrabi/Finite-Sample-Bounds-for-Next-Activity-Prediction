# Pre-registration v2 — Stage C (BPI 2019, one line per purchase order)

Written on 2026-11-26, after the Stage B confirmation and after the exploratory
analyses were known. Frozen (hash below) before `run_stageC.py` was written or run.

## What this is, and what it is not

- It is a **pre-specified sensitivity analysis** of the BPI 2019 results.
- It uses **data we have already seen**. No unseen BPI 2019 data exist. So it is
  **not** a fresh confirmation.
- Known before freezing: the exploratory analysis (seed 2026) gave an upper end
  of 4.77 points at `Record Goods Receipt`, and 4.63–4.88 over 50 other draws.

## Why

In the confirmation, the test cases at a BPI 2019 step are order lines. Lines of
the same purchase order may depend on each other. The bounds need independent
test cases. Here the unit is the **purchase order**.

## Design

1. **Points.** The two BPI 2019 points frozen in Stage B:
   `Record Goods Receipt` (j = 0) and `Vendor creates debit memo` (j = 1).
   Same preprocessing, same time cut, same learners as Stage B
   (sequence: prefix-majority; set side: majority on set + current activity + length,
   with the Stage A back-off chains).
2. **Purchase order.** The part of the case id before the first `_`.
3. **Test orders.** Every purchase order with at least one line whose target
   (the next activity after the step) is after the cut.
4. **One line per test order.** Orders sorted by id (as strings). For each order,
   its test lines in the order `window()` returns them. One line is drawn with
   `numpy.random.default_rng([20261126, j]).integers(number of lines)`, using one
   generator per point, in the sorted order. This seed was never used before.
5. **Training.** All examples of that point with target at or before the cut,
   **minus every line of every test order**. So each purchase order is entirely
   on one side of the split.
6. **What is measured.** For encoding e, A(e) = the best average probability,
   over the selected test lines and given their histories, that one rule using e
   predicts the next activity. Each test order counts once.
7. **Bounds.** Exact one-sided bounds for the average success probability of
   independent, non-identical trials (Mattner & Tasto 2015; Bancal & Sekatski 2022),
   each at level **0.05 / 60** (the same as the study-wide primary level).
   - L = max(0, LB(sequence rule) − UB(set oracle))
   - U = min(UB(sequence oracle) − LB(set rule), R), with R the reconstruction bound
     (set + current + length → sequence, learned on the training examples above).
8. **Decision** at a 5-point margin: gain ruled out if U < 5; meaningful gain if
   L > 5; otherwise inconclusive.
9. **Also reported** (not decisions): the ceiling-only bound 100% − LB(set rule);
   and, as a secondary comparison at the same level, sequence vs multiset + current
   activity (order only).

## Assumptions

- Purchase orders are independent, given their histories. Lines inside one order
  may depend on each other; only one line per order is used.
- The targets of the selected lines are after the cut and are never used for
  training.

## Reporting

The result is reported as it comes out, whatever the decision. Only the frozen
seed is used for the decision. The 50 exploratory draws stay as context.
