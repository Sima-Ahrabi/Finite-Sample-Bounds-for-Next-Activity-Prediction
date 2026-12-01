# Pre-registration v2 — Stage B (selected points)

Produced by the frozen Stage A rule (`PREREGISTRATION_v2_stageA.md`, SHA-256 0594357df0dfff54b98ffa7b0c80d169d3cb06b727f36ed55289f0a037bf907f).
Only development data were used (targets at or before the training cut). Frozen before any test-cohort outcome.

| Log | Point (first occurrence) | Dev gain over length-only | Sequence learner | Test-cohort examples |
|---|---|---|---|---|
| BPI12 | `O_SELECTED_COMPLETE` | 25.3 pts | vlmc | 507 |
| BPI12 | `W_Nabellen offertes_COMPLETE` | 18.9 pts | prefix_majority | 752 |
| BPI15 | `01_HOOFD_200_complete` | 56.2 pts | prefix_majority | 660 |
| BPI15 | `09_AH_I_010_complete` | 42.2 pts | prefix_majority | 665 |
| BPI17 | `W_Validate application_ate_abort` | 40.9 pts | prefix_majority | 3804 |
| BPI17 | `O_Refused_complete` | 47.9 pts | prefix_majority | 844 |
| BPI19 | `Record Goods Receipt` | 24.9 pts | prefix_majority | 28871 |
| BPI19 | `Vendor creates debit memo` | 28.7 pts | prefix_majority | 523 |
| BPI20TravelPermitData | `Declaration APPROVED by ADMINISTRATION` | 13.1 pts | prefix_majority | 1254 |
| BPI20TravelPermitData | `Payment Handled` | 22.6 pts | prefix_majority | 1401 |

Logs with no qualifying point: BPI20RequestForPayment.

Descriptive only (not confirmatory): BPI20 Prepaid Travel Costs, pilot point `Request For Payment APPROVED by ADMINISTRATION`, sequence learner: VLMC (as in the pilot).
