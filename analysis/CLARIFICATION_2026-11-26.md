# Clarification to the frozen analysis plans (26 November 2026)

This note corrects and adds to the text of the frozen plans. It does **not** change
them: the files `PREREGISTRATION_v2_stageA.md`, `PREREGISTRATION_v2_stageB.md`,
`PREREGISTRATION_v2_stageC.md` and their `.sha256` files are kept byte for byte.
Nothing below changes a confirmatory number or decision.

## 1. What "development data only" means in Stage B

Stage B line 4 and the README heading say the screening used only development data.
That is not fully accurate.

- The **accuracies** used to rank the steps came only from development data
  (targets at or before the training cut).
- The **eligibility rule** (at least 300 test-cohort examples) and the
  **tie-break** used the number of test-cohort examples at each step, that is,
  counts of cases after the cut.
- No test-cohort *labels* or *outcomes* were used. Only counts were used, as the
  Stage A plan allows ("a count only; no labels are looked at").

Correct wording: "Development scores and cohort counts." Figure 2 of the paper and
the README now use this wording.

## 2. The current-only baseline is not the benchmark argmax

Stage A (line 31) says that the current-activity-only rule "equals the count-based
argmax baseline of Weytjens & Weber 2026 at that step". This is wrong.

- Our current-only rule is trained on the **first occurrence** of the step in each
  case, so at a fixed step it is simply the most frequent next activity there.
- The benchmark argmax counts transitions over **all occurrences** of an activity in
  the whole log.

The two rules give different predictions, so our current-only accuracies are not the
benchmark's scores. The paper says this explicitly.

## 3. The Stage A commitment criterion was not fully met

Stage A, Section 6 (lines 148–153) says:

> The full paper is pursued if fresh test data confirm a useful result at a point
> where activity history adds value beyond length, **and** the reconstruction bound
> materially improves the conclusion.

- The first part was met: on fresh test data, the planned analysis ruled out a
  gain of five points at three steps where history adds value beyond length.
- The second part was **not** met: the reconstruction bound changed no
  confirmatory decision.

We continued with the paper because the first part gives an informative result. The
paper now reports the criterion, and that only its first part was met.

## 4. Timing evidence

The SHA-256 files show that a plan has not changed since its hash was computed. A
local hash cannot show **when** the plan was written. We have no independent
timestamp (for example a public deposit or a version-control history) for the
Stage A, B and C plans. The paper therefore says "frozen before any test-cohort
outcome of the v2 analysis" and discloses that the author had seen the earlier pilot
results on BPI 2017 and BPI 2020 Prepaid Travel Costs. These two sources were
excluded from confirmation for that reason.

For any future stage, the plan will be deposited with an independent timestamp (for
example on OSF or Zenodo) before the test data are opened.

## 5. Code changes after the review

The changes listed in `README.md` ("Changes after the second review") do not change
any number in the confirmatory, Stage C, exploratory or line-weighted results; all
these files were regenerated and are byte-identical. In the simulation, the
fixed-history gain is now computed per simple state with exact summation; its values
moved by at most 3 × 10⁻¹⁴ and no coverage or decision changed.
