# Stage D-B (version 5): chosen steps (written by the local runner)

Produced by the frozen Stage D rules (`PREREGISTRATION_stageD_v5.md`, SHA-256 bc360a0eab5337508a231ac12054b482ace9a80bc289107bf68abb2a9cfdc31b).
Roles come from the saved random assignment. Only development units were used to
set the duration limit and the end of the recording, fit learners, score
candidates and choose steps. Frozen by the code before any test unit is examined.

Primary intervals: k = 1; three event orders; per-bound level 0.05/(5 x 3 x k) = 0.00333333.
Feasibility check at confirmation: at least 300 test units at the step (file order); no replacement.

| Log | Family | Step (coded label) | Sequence learner | Set learner | Dev lower-end proxy | Dev upper-end proxy | Dev-val units |
|---|---|---|---|---|---|---|---|
| BPI18 | G | `revoke decision_complete` | prefix_majority | set_cur_len | 8.7 | 24.5 | 485 |

Duration limits chosen on development units by the plan's rule:

- BPI13i: max_days = 35.76 (quantile 0.950), end of recording 2012-05-22 23:22:25+00:00; 164 development cases, 2772 development events after the filters
- BPI18: max_days = 973.44 (quantile 0.994), end of recording 2018-01-19 12:03:02+00:00; 11543 development cases, 669140 development events after the filters
- RTFM: max_days = 1045.00 (quantile 0.955), end of recording 2013-06-13 22:00:00+00:00; 57059 development cases, 291139 development events after the filters
- Sepsis: no rule; infeasible: fewer than 300 units assigned to testing

Local unregistered execution; see LOCAL_PROTOCOL.md.
