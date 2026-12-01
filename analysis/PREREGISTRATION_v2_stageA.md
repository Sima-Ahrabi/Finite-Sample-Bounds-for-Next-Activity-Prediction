# Pre-registration v2 — Stage A (point screening and confirmation rules)

**Frozen on 2026-11-26, before any next-activity outcome on these logs was
computed in this study.** The SHA-256 is in `PREREGISTRATION_v2_stageA.sha256`.

Stage B will list the points chosen by the screening below. It will be
frozen **before** any test-period outcome is computed.

**What was looked at before freezing** (input side only):
- case and event counts of all logs;
- lifecycle values;
- whether BPI 2015 case ids repeat across municipalities;
- event overlap between the BPI 2020 files.

The pilot (PREREGISTRATION.md) used BPI 2017 and BPI 2020 Prepaid Travel Costs
(PTC); see section 7.

## 1. Questions

**Primary.** At a named process step, can the **full sequence** be replaced by
the **set of activities + history length** while losing less than **5 accuracy
points**? Quantity: D = A(sequence) − A(set + current + length), where A is the
best possible accuracy for the cohort described in section 3.

**Secondary.**
- order: A(sequence) − A(multiset + current);
- repetitions: A(multiset + current) − A(set + current + length).

**Reported separately:** whether a gain above zero is supported, and the held-out
accuracies of these rules:
- current activity only (this equals the count-based argmax baseline of
  Weytjens & Weber 2026 at that step);
- length only;
- set + length;
- multiset;
- sequence.

## 2. Data and preprocessing (aligned with Weytjens & Weber 2026)

Logs: BPI 2012, BPI 2015 (all five municipalities joined), BPI 2017,
BPI 2019, and the BPI 2020 logs PTC, Travel Permit Data (TPD) and
Request For Payment (RfP).

The preprocessing re-implements the logic of their public code
(github.com/hansweytjens/DavidGoliath, `ppm/data_preparation`):

1. **Label:** `concept:name` + `_` + `lifecycle:transition` when a lifecycle
   attribute exists (BPI 2012, 2015, 2017). Otherwise `concept:name`.
2. Keep cases with more than 2 events. Sort by case and time; ties keep the
   file order.
3. **Date filters per log:**
   - case start month ≥ start_date;
   - case end month ≤ end_date;
   - then exact duplicate rows (case, label, time, resource) are dropped.
4. **Duration filter:**
   - remove cases longer than max_days;
   - then remove cases starting after (last timestamp − max_days).

   The remaining cases are treated as **complete**: their last event is a
   confirmed case end (EOS).
5. **Temporal split:** the cut is the timestamp below which 80% of the events
   lie. Training data = targets at or before the cut. Test cohort = targets
   after the cut, from cases ending after the cut.
6. **Development split** (inside the training data, as their `--val_split prefix
   --val_size .1`): a second cut at 90% of the training events. Development-fit
   = targets before the second cut; development-validation = targets between
   the two cuts.

Parameters (start_date, end_date, max_days) are copied from their
`BENCHMARK_PARAMS`.

**One deviation from the benchmark:** BPI 2015 case ids get a municipality
prefix, because 2 ids repeat across municipalities. The benchmark would merge
those 2 cases.

**Example definition.** One example per case: the history up to and including
the first occurrence of the point activity → the next label (or EOS). The time
of the target is the time of the next event, or the case's last event for EOS.
An example belongs to a window if its target time is inside the window. This is
the same masking that the benchmark applies.

## 3. Target population and independence

Claims refer to the **test cohort** of each log: all examples at the point
whose target falls after the cut. Cases are assumed independent. They are
**not** assumed identically distributed: the bounds below are valid for the
**average** over the cohort's cases (Mattner & Tasto 2015). Shared resources,
batching or policy changes could still violate independence. This is stated as
a limitation.

## 4. Screening of points (development data only)

- **Candidates:** every label X, except the exclusions in section 7, such that:
  - ≥ 200 development-fit examples;
  - ≥ 200 development-validation examples;
  - ≥ 300 test-cohort examples (a count only; no labels are looked at).
- **Rules trained on development-fit, accuracy measured on development-validation:**
  - **length only:** majority per (current, length), back-off to overall;
  - **current only:** majority per current activity, i.e. overall at the point;
  - **set + current + length:** back-off (set, current, length) → (set, current) → overall;
  - **multiset + current:** back-off (multiset, current) → (set, current, length) → (set, current) → overall;
  - **sequence, VLMC:** max depth 6, alpha 0.05, min count 2, trained on all
    positions whose target is in development-fit;
  - **sequence, prefix-majority:** majority per full prefix, back-off to the
    last 5, 4, 3, 2, 1 events, then overall.
- **Qualifies** if the best history-aware rule (the last four rules) beats
  length-only by **≥ 10 points**.
- **Selection:** up to **2 points per log**, the largest gains first (ties: more
  test-cohort examples).
- **Sequence learner for confirmation:** the better of the two sequence rules on
  development-validation, at that point.
- **If no point qualifies in a log,** that is reported.

## 5. Confirmation (test cohort)

- **Training data:** all rules, reconstruction maps and the VLMC are refitted on
  all training data (targets at or before the cut).
- **Upper bound on A(R):** one-sided bound on the test-set oracle's successes for
  R on the test cohort.
- **Lower bound on A(R):** one-sided bound on the successes of the frozen rule
  for R on the test cohort.
- **Reconstruction bound:** on the test cohort, the error rate of the map
  "simpler state → most common richer state in the training data", using an
  upper one-sided bound. An unseen state counts as an error. The pairs are:
  - primary: set + current + length → sequence;
  - order: multiset + current → sequence;
  - repetitions: set + current + length → multiset + current.
- **Interval:**
  - lower end = max(0, LB(rich) − UB(simple));
  - upper end = min(UB(rich) − LB(simple), reconstruction bound).
- **Bounds:** the Buehler-optimal one-sided bounds for the **average** success
  probability of independent, non-identical Bernoulli trials (Mattner & Tasto
  2015; closed form in Bancal & Sekatski 2022). At our confidence levels they
  equal Clopper–Pearson except at the edge counts.
- **Confidence budget:**
  - **primary:** family-wise 95% for the **whole study**. Its size is fixed in
    advance at 12 primary intervals (2 points × 6 confirmatory logs) with 5
    bounds each, so each one-sided bound uses 0.05 / 60, whatever the screening
    selects;
  - **secondary:** family-wise 95% per log (≤ 4 intervals × 5 bounds), so each
    bound uses 0.0025.
- **Decisions (margin 5 points):**
  - gain ruled out: upper end < 5;
  - meaningful gain: lower end > 5;
  - otherwise inconclusive;
  - "gain > 0" is reported separately.

## 6. Commitment criterion (from the review)

The full paper is pursued if fresh test data confirm a useful result at a
point where activity history adds value beyond length, **and** the
reconstruction bound materially improves the conclusion. Any other outcome is
reported as it is.

## 7. Exclusions and overlap

- **PTC:** not confirmatory. The pilot used almost all of its usable cases.
  - Its pilot point (first `Request For Payment APPROVED by ADMINISTRATION`)
    is re-analysed on the benchmark split as a **descriptive replication only**.
- **TPD:** 92.7% of PTC events also appear in TPD.
  - Labels starting with `Request For Payment` are excluded as TPD candidates,
    because they overlap the PTC pilot.
  - TPD and RfP findings are counted as one workflow family (TU/e travel).
- **BPI 2017:** the pilot points (`A_Complete`, `A_Validating`) are excluded
  as candidates.
- **Confirmatory logs (6):** BPI 2012, 2015, 2017, 2019, TPD, RfP.

## 8. References

- Weytjens, Weber (2026). David vs. Goliath in next activity prediction. BPM 2026 Forum; arXiv:2606.15868; code: github.com/hansweytjens/DavidGoliath.
- Mattner, Tasto (2015). Confidence intervals for average success probabilities. Probability and Mathematical Statistics 35(2), 301–312.
- Bancal, Sekatski (2022). Simple Buehler-optimal confidence intervals on the average success probability of independent Bernoulli trials. arXiv:2212.12558.
- Leontjeva et al. (2015). Complex symbolic sequence encodings for predictive monitoring of business processes. BPM 2015.
