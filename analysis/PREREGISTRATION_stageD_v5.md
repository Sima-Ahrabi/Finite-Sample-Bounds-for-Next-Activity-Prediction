# Pre-registration — Stage D, version 5: fresh confirmation on four public logs

Author: Sima Sarv Ahrabi (Sant'Anna School of Advanced Studies, Pisa).
Project: "Bounding the accuracy gained from activity order and counts at a process step".

**Version 5, 30 November 2026 — final pre-deposit audit revision.** The previous
v5 plan (SHA-256 `199e727b7791c4aab3bb4438888da9912b19c2909078e2f1237a3fa1effda392`)
and code are preserved in `history/v5_before_final_audit/`. No step-level outcome from the four
Stage D logs was examined in the final audit. Assignment, hypotheses, thresholds, tie orders,
learners, candidate selection, eligibility and statistical budget remain unchanged. The audit
made screening strictly development-only after identifier filtering, fixed lifecycle coding
from the already known schema, required three completed orders for confirmation, added empty
result tables and CLI integrity guards, and included missing imported modules in the hash list.
See `AUDIT_REPORT.md` for details. The separate `SUBMISSION_DECISION_RULE.md` is a manuscript
positioning policy, not a change to the statistical success criteria. Version 5 replaces version 4 (30 November 2026, SHA-256
`6ebdc0bbf6b057d2be6c30e1274fdece0e881415c5caf3eab278a45139089625`, files
`PREREGISTRATION_stageD_v4.md` and `run_stageD_v4.py`) and version 3 (27 November 2026,
SHA-256 `151df7dfb347e201f1aab72413fbad55993bed4d6bc3f343c07114b80c6a6cba`, files
`PREREGISTRATION_stageD.md` and `run_stageD.py`). Versions 3 and 4, and all their dry-run
outputs, are kept unchanged as development history. Versions 1 to 4 were never deposited and
never run on the four logs. Versions 4 and 5 follow external reviews, before any deposit and
before any step-level number was computed on the four logs. An earlier text of version 5
(SHA-256 `9f5d1e9d6daeaf4beea27557547a2e8030e63845adce0efbb3deb4fe46b67c16`) differed only in
the wording of Sections 4 and 9, corrected after a review before any deposit; at that earlier revision, the code, the
assignment and the analysis were the same.

## Changes from version 4, and why

1. **An explicit random assignment, saved in a fixed file** (Section 5, rule 6). Version 4 gave
   each unit its role from a keyed hash of its identifier. A hash is deterministic: it avoids
   explicit use of event histories, but "it uses only identifiers" does not by itself show that
   roles are independent of outcomes. In version 5, the roles are random draws, made once from
   a seed taken from the operating system's random source, before any outcome was examined, and
   saved in `stageD_v5_assignment.csv.gz` with its hash (Section 15).
2. **The log-level rule uses the assignment file only** (Section 8). In version 4, a log was
   infeasible if it had fewer than 300 test units *after the filters*; that count depends on
   the test units' events. In version 5, a log is infeasible if fewer than 300 units are
   *assigned to testing*, counted in the assignment file before any event, filter or step is
   read. Section 4 explains why this count does not change the sampling of the test units.
3. **The target population is stated conditional on the rules learned from development data**
   (Section 4), and the assumptions are stated apart from the assignment mechanism: random
   assignment does not establish them.
4. **Wording of the BPI 2012 dry runs** (Section 3): the change in the chosen steps is
   consistent with an effect of the split; we did not examine its cause.
5. **A map from each condition of the proof to the code and the test that implement it**
   (Section 17).

Changes made in version 4 and kept: whole units assigned at random instead of a time-based
split; the duration limit and the end of the recording chosen on development units only and
then applied to every unit; new eligible units of the recorded period as the target, not later
periods; per-bound level 0.05/(5 × 3 × k) over the three tie orders; tie keys per event; new
file names so earlier versions stay unchanged.

Unchanged from version 3: the question, the logs and converted files, coded labels, steps,
learners, families, margin, the 300-unit check at each step, the decision rules, the simpler
bounds and the rule for added value.

## 0. Status and order of work

1. The assignment file was drawn once (Section 5, rule 6). It is never redrawn.
2. This plan and the code it names are frozen together: the plan lists the SHA-256 of every
   code and data file and of the assignment file (Section 15), and the code refuses to run on
   these logs if any of them differs.
3. The author deposits this plan (with its `.sha256` file, the assignment file and its
   information file, `SUBMISSION_DECISION_RULE.md`, and a code archive that also holds versions 3 and 4 and all dry-run
   outputs, marked as development history) in a public registry with an independent date
   (OSF Registries or Zenodo), and writes the identifier and date in `DEPOSIT_stageD_v5.txt`,
   as two lines: `identifier: <DOI or https URL>` and `date: YYYY-MM-DD`. The code checks the
   format and date, not the existence or contents of the external deposit. The author must
   verify the public registration and its files before running screening.
4. Only after that deposit: `run_stageD_v5.py screen` writes and freezes the list of chosen
   steps (Stage D-B, Section 8). The choice is mechanical; there is no human choice between
   screening and confirmation.
5. Then `run_stageD_v5.py confirm` computes the test results.

## 1. Question

At a named process step, does keeping only *which activities occurred, the current activity
and the number of events* (set + length) lose at least 5 accuracy points of the best
achievable next-activity accuracy, compared with the full sequence of activities?

The earlier study (Stages A–C) found that, for the observed test cases and under the original
event order, simpler bounds gave the same decisions as the planned interval at all ten steps.
Stage D asks, on logs we have not used before, whether the planned interval gives decisions
that the simpler bounds cannot give:
(a) a gain above 5 points (only the lower end can show this), and
(b) a gain ruled out for new units at steps where the simple bounds that apply to new units
(the ceiling-only bound U0 and the reconstruction bound R) do not decide.

## 2. Data

Four public logs from 4TU.ResearchData, none used in Stages A–C:

| Log | Short name | DOI | Original file |
|---|---|---|---|
| BPI Challenge 2013, incidents | BPI13i | 10.4121/uuid:500573e6-accc-4b0c-9576-aa5468b10cee | `BPI_Challenge_2013_incidents.xes.gz` |
| BPI Challenge 2018 | BPI18 | 10.4121/uuid:3301445f-95e8-4ff0-98a4-901f1f204972 | `BPI Challenge 2018.xes.gz` |
| Road Traffic Fine Management Process | RTFM | 10.4121/uuid:270fd440-1057-4fb9-89a9-b699b47990f5 | `Road_Traffic_Fine_Management_Process.xes.gz` |
| Sepsis Cases | Sepsis | 10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460 | `Sepsis Cases - Event Log.xes.gz` |

SHA-256 of the original files (for checking a download; not checked by the code):

- BPI13i: `6ec2136c607648608655802486df97a866f351668751b7ecbca51e1f8715d522`
- BPI18: `7055a5310de67abb888cee26f537cde519e1ed905b0b468a314b6c319c2b30a9`
- RTFM: `dc9e0e65c964c8ce2a720687ecf17d8204a5cced5db2267c717ed39ada665da8`
- Sepsis: `709c52340306415952811b9b9c5dc6bcc8f8d47d583eba39df9a538459dc543a`

Each file was converted with `scripts/convert_xes.py` (case, activity, lifecycle, resource,
time stamp, position in the file). For BPI18, `scripts/extract_trace_attribute.py` wrote the
case-to-applicant table (`bpi2018_applicants.csv`, keys `applicant` and `year`). The
converted files are the same as for versions 3 and 4 (same hashes, Section 15).

## 3. What we looked at before freezing

- **Structure only:** numbers of cases, events and activities; lifecycle values; time ranges;
  the share of consecutive events of a case with the same time stamp; case durations; cases
  per start year; for BPI18, the number of cases per applicant. No next-activity statistic,
  no accuracy and no step-level count was computed on these logs. Summary: BPI13i 7,554
  cases, no equal time stamps; BPI18 43,809 cases, 8% equal time stamps, 15,938 applicants
  (most with one case per year, 2015–2017); RTFM 150,370 cases, dates only, 3% equal time
  stamps, 44% of cases with at most two events; Sepsis 1,050 cases, 31% equal time stamps,
  time stamps shifted at random per case by the publisher.
- **The assignment** (Section 5, rule 6), drawn once on 30 November 2026 (11:33 UTC). To make
  it, the code read only unit identifiers: the `case` column of each converted log, and the
  case and applicant columns of the BPI18 table. Units assigned to testing: BPI13i 1,528 of
  7,554; BPI18 3,205 of 15,938 applicants; RTFM 30,168 of 150,370; Sepsis 204 of 1,050.
  So Sepsis is infeasible by the rule of Section 8.
- **Dry runs of the code on BPI 2012** (an old log, already used in Stage B), to check the
  whole pipeline. We saw their results:
  - code of versions 1 to 3 (time-based split): one step (`A_CANCELLED_COMPLETE`, family G),
    lower ends from 8.95 to 10.77 points, the same decision under all three orders;
  - code of version 4 (hash-based roles) and of version 5 (its own random assignment of the
    BPI 2012 cases, `results/stageD_v5_dryrun/assignment_BPI12dry.csv.gz`): screening chose no
    step. `A_CANCELLED_COMPLETE` had fewer than 200 development-validation examples. The change
    in the chosen steps is consistent with an effect of the split; we did not examine its cause;
  - to check the confirmation code, we ran it once with each of these versions on a step
    **chosen by hand, not by the rules**: version 4 on `W_Valideren aanvraag_START`
    (inconclusive under all three orders; upper end about 42 points); version 5 on
    `A_ACCEPTED_COMPLETE` (ruled out under all three orders; upper end 4.50 points, set by the
    reconstruction bound; the ceiling-only bound about 49 to 51 points).
  No rule was changed because of the dry runs. They are not part of the evidence of Stage D.
- **Prior knowledge:** the author and the AI assistant know these logs from the literature
  (for example published process models of RTFM and Sepsis).

## 4. Targets, assumptions and why the interval covers the targets

**Mechanism (a property of how the assignment file was made, not an assumption about the
data).** M: the roles are random numbers generated by `numpy.random.default_rng(seed)` from a
seed taken from the operating system's random source, independently of the event data, and the
data were recorded before the draw. So the vector of roles is independent of every unit's
events, identifiers aside.

**Assumptions (not established by the random assignment).**
- A1 (common population, independent units): within each log, the units are independent
  draws from one population of units: the process during the recorded period. Cases may share
  resources, customers and periods, so this is an assumption.
- A2 (for the observed-units reading only): given the conditioning information, the next
  labels of the test units are independent. Under A1 and M this follows.

**Rules learned from development data.** Let 𝒟 be the data of the development units. From
𝒟 the code computes the duration limit d and the end of the recording T (Section 5, rule 7),
the chosen steps and learner types (Section 8), and, at confirmation, the refitted learners,
the reconstruction map and the VLMC (Section 9). Given 𝒟, all of these are fixed.

**Eligible case (given 𝒟).** Given the development data, a case is eligible if it contains
more than two events before duplicate removal and, after preprocessing, satisfies the
development-derived duration and start-time limits: it lasts at most d and starts at or before
T − d. Duration comparisons use the numerical tolerance implemented in the code
(`numpy.isclose`: a duration equal to d up to rounding counts as at most d). Each rule is
applied separately to each case. For BPI 2018, an applicant contributes examples only from
eligible cases; a unit with no eligible case gives no example.

**Primary target: new eligible units, given 𝒟.** At a chosen step and for a tie order o,
D_P = A_P(sequence) − A_P(set + length), where A_P(e) is the best accuracy of a rule that sees
only encoding e, on a new unit drawn from the same population (A1) that satisfies the same
eligibility rules (the same d and T) and reaches the step in an eligible case. Each tie order defines its own D_P.
**Not a target:** units of a later period, or units that do not satisfy these rules.

**Secondary reading: the observed test units** (fixed cohort), as in the paper. We report the
history-only bound H for this reading only; H does not apply to new units.

**Why the interval covers the targets.**
(i) Under A1 and M, given the roles, the test units and the development units are independent
sets of independent draws from the population. Selecting units by a role that is independent
of their data does not change the distribution of their data.
(ii) 𝒟 is a function of the development units only. So, given 𝒟 and the roles, the test units
are still independent draws from the population, and d, T, the steps, the learners, the map and
the VLMC are fixed.
(iii) The eligibility rules and the rule "one example per unit at the step" (Section 7) are
fixed functions of each unit's own data, given 𝒟. Let n be the number of eligible test units
that reach the step. Given 𝒟, the roles and n, their examples are n independent draws of
(history, next label) from the eligible population at the step. This is the population that
defines D_P.
(iv) **Feasibility rules.** The log-level rule (fewer than 300 units assigned to testing) is a
function of the roles only, so by M it is independent of every unit's data; conditioning on it
does not change (i)–(iii). The step-level rule (at least 300 test units at the step) is a
function of n, on which (iii) already conditions. The number k of chosen steps is a function
of 𝒟 and of the log-level rule, so it is fixed before any test outcome is computed, and steps
dropped by the step-level rule still count in k. No part of the budget moves because of any
test-derived count.
(v) **Each one-sided bound at level η** (the argument of the paper, Appendix A, for the
population target). Upper bound on A_P(e): the population-optimal rule f* for e is fixed; its
number of correct answers is binomial with mean n·A_P(e); the test-set oracle has at least as
many correct answers on every outcome, and the upper bound grows with the count, so
UB(oracle) ≥ A_P(e) with probability at least 1 − η. Lower bound: a rule fitted on 𝒟 is fixed;
its number of correct answers is binomial with mean at most n·A_P(e), so LB ≤ A_P(e) with
probability at least 1 − η; this also gives U0, since D_P ≤ 1 − A_P(set + length).
Reconstruction bound: the map m from set + length state to sequence is fixed given 𝒟. Let g be
the population-optimal sequence rule and h(s) = g(m(s)); h makes the same prediction as g on
every unit whose sequence equals m(s), and loses at most one correct answer elsewhere (unseen
states count as errors). So D_P ≤ ε_P, the probability that the sequence differs from m(s),
and the upper bound on the observed errors is at least ε_P with probability at least 1 − η.
(vi) **Together.** Each interval uses five one-sided bounds (U0 and R included). With
η = 0.05/(5 × 3 × k), the union bound over 5 bounds, 3 orders and k steps gives: given 𝒟 and
the roles, all reported intervals among the 3k planned step–order combinations, with their U0
and R, hold together with probability at least 95%. Because this holds for every 𝒟 and every
assignment, it also holds without conditioning. This simultaneous guarantee concerns the
population targets. The observed-history interpretation uses the separate conditional argument
in (vii); we do not claim 95% joint coverage of both target families.
(vii) **Observed test units.** The conditional argument of the paper (Appendix A) applies
under A2. H needs no independence.

What the proof does not give: it does not show A1, and it says nothing about units of later
periods or units outside the eligibility rules. The recorded ordering marks (identifiers and
file positions) enter the tie rule. The population argument requires that the resulting
unit-level examples, including these marks, satisfy the common-population and independence
assumption under each fixed order. Global file positions are not newly sampled independent
random numbers; dependence caused by recording conventions is a limitation, not removed by
random assignment.

## 5. Preprocessing

1. Coded label = activity name, joined with the lifecycle value (`activity_lifecycle`). All
   four logs have lifecycle values, as established in the structural inspection. This coding
   is fixed for the named logs, not inferred from held-out events.
2. Remove cases with at most two events.
3. Sort each case by (time stamp, position in the file).
4. Drop exact duplicate events (same case, label, time stamp and resource).
5. No start or end month filter.
6. **Roles (random assignment, saved).** The units of a log are its case identifiers (for
   BPI18, the applicants of its cases), read from the converted files before any rule.
   `run_stageD_v5.py assign` took a 128-bit seed from the operating system's random source and,
   with `numpy.random.default_rng(seed)`, drew two uniform numbers u1 and u2 for each unit,
   going through the logs and then the units in sorted order. A unit is a **test unit** if
   u1 < 0.20; otherwise a **development-validation unit** if u2 < 0.10; otherwise a
   **development-fit unit**. Development units are development-fit and development-validation
   units together. All cases of a unit have its role. The roles, the seed and the counts are
   saved in `stageD_v5_assignment.csv.gz` and `stageD_v5_assignment_info.json`. The code
   stops if a unit of a log is missing from the file.
7. **Duration limit and end of the recording (development units only).** T is the last time
   stamp of the development cases (after rules 1–4). The candidates d are the quantiles
   0.950, 0.951, …, 1.000 of the durations of development cases. A case is kept if it lasts
   at most d and starts at or before T − d. We choose the d that keeps the most development
   cases (ties go to the larger d), so at most 5% of the longest development cases are removed
   by duration. Then d and T are applied to every case on its own, test cases included. This
   follows the rule of Weytjens & De Weerdt (2022); in version 3 the choice maximised the
   training cases before a separation time, which no longer exists.
8. **Steps and examples.** A step is the first occurrence of a coded label in a case; the
   target is the next coded label, or the end of the case (EOS) after the last event.
   Development-fit examples: all examples of development-fit cases. Development-validation
   and test examples: one example per unit at each step (Section 7).

## 6. Events with equal time stamps

Three event orders are fixed in advance:
- **file**: (time stamp, position in the file);
- **seed 1** and **seed 2**: (time stamp, key). The key of an event that shares its case and
  time stamp with another event is the number formed by the first 8 bytes of the SHA-256 of
  the text `pred-limit stage D v5|tie|<seed>|<case>|<position in the file>` (UTF-8), read as an
  unsigned integer and divided by 2^64. Only events with the same time stamp change places,
  and the order inside one case depends on nothing else. The tie rule is part of the
  definition of a history under that order; it plays no part in the assignment.

Screening uses the file order only. The confirmation analysis is run under all three orders
(examples rebuilt, learners refitted, same step and learner types). Roles do not change with
the order.

## 7. Units

- BPI13i, RTFM, Sepsis: the case.
- BPI18: the **applicant**, with all its cases. In development-validation and in the test
  units, we keep one example per applicant at each step: the one with the earliest target
  time (then the smallest case identifier).

## 8. Screening and choice of steps (Stage D-B)

**What screening uses.** Development units only: they set the duration limit and the end of
the recording (Section 5, rule 7), fit the learners, give the candidate scores and choose the
steps. Input integrity hashing and streaming the converted CSV to identify roles are allowed;
rows assigned to test are discarded before interpreting event fields or calculating any
post-filter count. Only development counts appear in the screening reports.

**Infeasible logs.**
- A log with fewer than 300 units **assigned to testing** in the assignment file is
  infeasible. This is decided from the assignment file alone, before any event of the log is
  read; by this rule Sepsis (204 units assigned to testing) is infeasible.
- A log with no development units, or no development-fit units, after the filters is
  infeasible (a count of development units only).
No step is chosen from an infeasible log, and the other logs continue.

**Candidates.** Steps with at least 200 development-fit examples and 200 development-validation
examples (file order).

**Learners**, fitted on development-fit units, scored on development-validation units:
- sequence: variable-length Markov chain (depth 6, fitted on every position of the
  development-fit cases) and prefix-majority with back-off; the better one is used (ties: VLMC);
- set + length: the set + length majority rule with back-off, and the length-only rule (a
  function of the same encoding); the better one is used (ties: set + length).

**Development measures** (accuracies on development-validation):
- a_seq, a_set: accuracy of the chosen sequence and set + length learners; a_len: length-only;
- o_seq, o_set: accuracy of the sequence and set + length oracles on development-validation;
- lower-end proxy g_L = a_seq − o_set; upper-end proxy g_U = o_seq − a_set.

**Two families, at most one step each per log:**
- **Family G (gain candidates):** g_L ≥ 5 points. Choose the largest g_L (then more
  development-validation units, then label order).
- **Family R (rule-out candidates):** history beats length-only by at least 10 points
  (max(a_seq, a_set) − a_len ≥ 10), the set + length learner is below 90% (1 − a_set ≥ 10
  points, so the ceiling bound is not expected to decide), and g_U < 5 points. Choose the
  smallest g_U (then more development-validation units, then label order).

A step cannot be in both families. A log may give zero, one or two steps.
`run_stageD_v5.py screen` writes the list to `PREREGISTRATION_stageD_v5_B.md` and freezes it.

**Feasibility check, after Stage D-B is frozen.** At confirmation, before any test outcome is
computed, each chosen step needs at least 300 test units at the step (file order). A step with
fewer is reported as "not analysed", is **not replaced**, and still counts in k.

## 9. Confirmation analysis

For each chosen step and each of the three orders:
- training examples: all examples of all development units. The learners of the types chosen
  in screening are refitted on them (the VLMC on every position of the development cases),
  and the reconstruction map is learned on them;
- test examples: one example per eligible test unit at the step (Section 7);
- **interval** (as in the paper):
  L = max(0, LB(sequence rule) − UB(set + length oracle)),
  U = min(UB(sequence oracle) − LB(set + length rule), R),
  with R the reconstruction bound (map from set + length state to the most common sequence,
  learned on the training examples; unseen states count as errors);
- one-sided bounds of Mattner & Tasto (2015) in the closed form of Bancal & Sekatski (2022);
- **confidence:** each one-sided bound uses η = 0.05 / (5 × 3 × k), where k is the number of
  steps in Stage D-B, fixed before any test unit is examined. Under A1 and M, all reported
  intervals among the 3k planned step–order combinations (with their U0 and R) hold together
  with probability at least 95% for the population targets (Section 4, (vi)).

**Decision per order** (margin 5 points): ruled out if U < 5; supported if L > 5; otherwise
inconclusive (so U = 5 or L = 5 is inconclusive).

**Confirmed decision:** a step is "ruled out (confirmed)" or "supported (confirmed)" only if
the same decision holds under all three orders; otherwise it is "not confirmed". A confirmed
decision is a claim about the gain under each of the three orders.

## 10. Simpler bounds and descriptive results (reported; not part of the decision)

For each step and order: the ceiling-only bound U0 = 1 − LB(set + length rule) at the same
level; the reconstruction bound R on its own (it uses the test histories and a map fitted on
development data, no next-activity labels); the history-only bound H (observed test units
only); the integer counts behind every bound; the trained-model difference (sequence rule
minus set + length rule).

**Added value, defined in advance.** The planned interval gets credit only when it beats every
simple bound that applies:
- for new units, the comparator is min(U0, R): a confirmed "ruled out" adds value if
  min(U0, R) ≥ 5 points under at least one order;
- for the observed test units, the comparator is min(U0, R, H), with the same rule;
- a confirmed "supported" always adds value (no simple bound can show a gain).

## 11. Expected limits

- Sepsis is infeasible (Section 8; fixed by the assignment file). It is reported as such.
- In BPI18 most cases last over a year; the duration rule may keep mainly the earliest
  application year. This is reported, not changed.
- RTFM has dates only (no times of day), and 44% of its cases have at most two events (they
  are removed by rule 2).
- Because of the three-order budget, the intervals are slightly wider than in version 3.

## 12. Reporting

All logs and all chosen steps are reported, whatever the results, in a new section of the
paper and in `results/stageD_v5/`. No other log, step, learner, margin or order is added to
the analysis of Stage D. Anything else is labelled exploratory.

## 13. Deviations

Any deviation from this plan (for example a code error found after the deposit) is reported
with its reason and its effect on the results. If code must be fixed, the fix, its date and a
rerun with both versions are reported; the frozen plan is not edited. The assignment is never
redrawn.

## 14. Independent date

Screening starts only after the deposit of Section 0. The identifier and date of the deposit
are written in `DEPOSIT_stageD_v5.txt` and reported in the paper.

## 15. Files checked by the code (SHA-256; for .gz files, of the decompressed content)

Paths are relative to the project folder. A path `events/<name>` means the file `<name>`
inside the folder given by `--events-dir`: the code hashes the exact files it will read, and
it stops if any input file of the run (the four converted logs and the BPI18 unit table) or
the assignment file is not listed here.

| File | SHA-256 |
|---|---|
| `run_stageD_v5.py` | `93a580168bd53a9a27c7254bf3eef9bbcdc690a9b0df0042624dfa3549b26ab1` |
| `pred_limit/benchmark.py` | `0c8f2e6de98c6c801d1c5914f135ad3684c77e1f27baed5f5382c1a0db68e714` |
| `pred_limit/vlmc.py` | `87efe1608b42aeb64262e2f021764cf1cd9f7091f564f18b205d71dd07594572` |
| `pred_limit/generators.py` | `bca9c79f7553f08c1db63a7b92026408dc9edaa5bcd225c622ebde83073675a8` |
| `pred_limit/abstractions.py` | `1bf7c8d9404d0a2d1790e491727c1b8c1086e96c7aa7310bce3e4447e9a34821` |
| `pred_limit/predictors.py` | `98b16f6b77f23aec6a71d8c482a20614b164fd9f0f76edff77e70f9b148fa745` |
| `pred_limit/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `requirements-audited.txt` | `2aeff0621d3dd925aea6b3745c3d331ebcb2dfd5377c51ad092a41ea84b61f10` |
| `SUBMISSION_DECISION_RULE.md` | `022ded5c881d7c4242e636e1a41f659d5685d1c5288e5a161681438cc17166ba` |
| `scripts/convert_xes.py` | `602eb8694350d2b8186b46ffb55336230f43e42149e7b82ec46a47f850aab402` |
| `scripts/extract_trace_attribute.py` | `0a8b51db94dfe9dce68c7885ab1cfec82f8aa104ee491406c3df790324fb27f2` |
| `stageD_v5_assignment.csv.gz` | `2c47d86cdb1d643742ac1d8262d1a086bbce50c55f8521b81fe368dd8f54b202` |
| `stageD_v5_assignment_info.json` | `621f10777fbc26fd1ba8b2dce1ed274dea10462fda2318a77075056837041cd2` |
| `events/bpi2013i.csv.gz` | `9c832178c53493b1daf2450ab43454add90aed1afcab00925645cd54e3f4ceae` |
| `events/bpi2018.csv.gz` | `68ba92cdb2ca7f0e84d4ca0ce2b05454bfc29369d04afb97c748ed591767148e` |
| `events/rtfm.csv.gz` | `c44c84402542c08d66de1427fe6ec49042417dd459a7ccd96206a645bfc6503b` |
| `events/sepsis.csv.gz` | `e61431a67d8a9f0b88d3779c45a82fc047ea05beb201067e7ecd9b586a15f76a` |
| `events/bpi2018_applicants.csv` | `6c1fd05ae3abc10956a5967cc2608c5299262249a4e91b06594386fbbe832ea7` |

Software originally recorded: Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 (`requirements.txt`).
The final audit ran under Python 3.13.5 with the pinned versions in `requirements-audited.txt`;
use that tested environment for confirmation where feasible and record the actual versions.

## 16. Commands

```bash
python -I scripts/convert_xes.py <XES file> ../stageD_events/<name>.csv.gz        # bpi2013i, bpi2018, rtfm, sepsis
python -I scripts/extract_trace_attribute.py "BPI Challenge 2018.xes.gz" ../stageD_events/bpi2018_applicants.csv applicant year
python run_stageD_v5.py assign  --events-dir ../stageD_events   # done once (30 November 2026); refuses to redraw
python run_stageD_v5.py dryrun  --events-dir ../bpi_events      # code check on BPI 2012 only
python run_stageD_v5.py screen  --events-dir ../stageD_events   # after the deposit
python run_stageD_v5.py confirm --events-dir ../stageD_events
```

## 17. Where each condition of Section 4 is implemented

Tests check that the code does what the plan says; they cannot prove the population result,
which rests on Section 4 and on A1. Code: `run_stageD_v5.py`; tests: `tests/test_stageD_v5.py`.

| Condition | Code | Test |
|---|---|---|
| Roles drawn at random once, saved, whole units, never redrawn (M) | `make_assignment`, `write_assignment`, `load_roles`, `add_roles` | `test_assignment_shares_whole_units_and_reproducibility`, `test_assignment_reads_identifiers_only_and_is_never_redrawn`, `test_units_missing_from_the_assignment_stop_the_run` |
| Log-level rule from the assignment file only (iv) | `screen`, `assigned_test_units` | `test_log_level_feasibility_uses_the_assignment_only` |
| d and T from development units; applied to each unit on its own (ii, iii) | `choose_max_days`, `duration_filter`, `load` | `test_duration_rule_uses_development_cases_only_and_matches_filter` |
| Screening uses development units only (ii) | `prepare`, `screen_log`, `select_steps` | `test_screening_reads_development_units_only`, `test_select_steps_families` |
| Learners, map and VLMC fitted without test units (ii, v) | `confirm`, `fit_vlmc`, `interval` | `test_confirm_never_trains_on_test_units_and_uses_the_three_order_budget` |
| One example per unit at the step (iii) | `one_per_unit` | same test (one example per applicant) |
| Tie orders fixed per event (Section 6) | `apply_order`, `tie_key` | `test_apply_order_moves_only_tied_events_and_ignores_other_cases` |
| η = 0.05/(5 × 3 × k), k fixed before test units (vi) | `per_bound_level`, `read_plan_b`, `confirm` | `test_per_bound_level_covers_three_orders`, `test_read_plan_b_round_trip`, the confirm test above |
| Step-level rule, no replacement, still in k (iv) | `confirm` | `test_feasibility_check_drops_step_without_replacement` |
| Interval as in the paper (v) | `interval` | `test_interval_matches_confirmation_analysis` |
| Decisions and agreement of the three orders | `decide`, `confirmed` | `test_confirmed_requires_agreement_of_all_orders` |
| Frozen plan, code, data and assignment; deposit first | `check_plan`, `check_deposit` | `test_check_plan_checks_the_files_this_run_reads`, `test_check_plan_requires_the_assignment_file`, `test_check_deposit` |
| The dry run never reads the Stage D logs | `refuse_stage_d_folder` | `test_dry_run_refuses_a_folder_with_stage_d_logs` |

## References

Bancal J-D, Sekatski P (2022) Simple Buehler-optimal confidence intervals on the average
success probability of independent Bernoulli trials. arXiv:2212.12558.
Mattner L, Tasto C (2015) Confidence intervals for average success probabilities.
Probability and Mathematical Statistics 35(2):301–312.
Weytjens H, De Weerdt J (2022) Creating unbiased public benchmark datasets with data
leakage prevention for predictive process monitoring. In: BPM 2021 Workshops, LNBIP 436,
pp 18–29. doi:10.1007/978-3-030-94343-1_2.
