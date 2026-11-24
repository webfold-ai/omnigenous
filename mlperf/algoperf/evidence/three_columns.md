| arm | quality: best validation accuracy (target 0.97) | speed: time to the target (s) | speed: time to its own best (s) |
|---|---|---|---|
| ours (the arm) — `closed_form_fold` | 0.8012 | never | 30.08 |
| ours — the solved lift — `closed_form_fold_lift_spectral` | 0.7918 | never | 50.31 |
| ours — REG-4 reservoir floor — `closed_form_fold_lift_random` | 0.7784 | never | 59.96 |
| ours — no lift (control) — `closed_form_fold_lift_none` | 0.7740 | never | 50.15 |
| incumbent (the harness's own) — `adamw` | 0.9314 | never | 19.4 |
| incumbent (the harness's own) — `momentum` | 0.2356 | never | 9.752 |
| incumbent (the harness's own) — `nesterov` | 0.1932 | never | 9.761 |
| incumbent (the harness's own) — `nadamw` | 0.9335 | never | 48.43 |
| incumbent (the harness's own) — `sam` | 0.8995 | never | 29.16 |

The harness's own time-to-target table (`scoring_results/time_to_targets.csv`):

```
submission,mnist
momentum,inf
nesterov,inf
closed_form_fold_lift_random,inf
closed_form_fold,inf
sam,inf
adamw,inf
closed_form_fold_lift_none,inf
closed_form_fold_lift_spectral,inf
nadamw,inf
```

The harness's own performance-profile step (`scores.csv`) could not be produced: `scoring/performance_profile.py` indexes the nine *base* workloads, and MNIST is not one of them (`KeyError: "None of [Index([...criteo1tb...wmt])] are in the [columns]"`). The per-arm summaries above are the harness's own output and do not depend on that step.
