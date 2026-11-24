# The AlgoPerf re-measurement, on apeiron: what is done, what is left, and the exact commands

## Done, measured on the box

| item | result |
|---|---|
| `cargo build -p apeiron-arm --release` | `exit 0` |
| `cargo test -p apeiron-arm` | `2 passed; 0 failed` - the read solves the folded Gram (residual 1 LSB vs the Gram's scale 829), and the cone is a fraction |
| `mlperf/apeiron_arm/smoke.py` (the arm through the binary) | `cone=0.625021`, `resid=0`, and a singular batch **refused** - `exit 0` |
| the arm's own numbers | one Gram over `[X|Y]` (`gram_fold_i8`), `top_eigh` for the cone, one `chol_solve` for the read |

## Left, and the exact order

1. **Centering and the ridge, on the apeiron side.** The harness's arm (`closed_form_fold/fold.py`)
   carries `sx`, `sy` and solves the **centered** read with a ridge `lambda`
   (`solve_ridge_centered`). `apeiron-arm` currently folds the raw codes and solves `G w = b` with
   no centering and no ridge, so it is **not yet the same arm** - it would be a different measurement,
   which is the failure this whole exercise exists to prevent.
   - The grid is `[-127, 127]` with step `16/nmax`, so the codes fit `i8` exactly.
   - Centering can be done exactly **before** the fold (subtract the column's integer mean from the
     codes), which keeps apeiron's own scale untouched.
   - The ridge must be added in apeiron's scale for `G`. **The scale of `gram_fold_i8`'s output has
     to be read** (Q32.32 fixed point or raw counts) before the ridge constant can be written; it is
     a fact to establish, not to guess.
2. **The submission boundary.** `closed_form_fold/submission.py` imports `.fold` and calls
   `_solve_and_write`; the apeiron arm replaces that call with
   `apeiron_submission.solve_read(...)` (already written) and keeps everything else - the hook that
   captures `X`, `_encode_targets` for `Y`, `_write_head` for the solved weights.
3. **The harness on the box.** `repos/algoperf` (the official `mlcommons/algorithmic-efficiency`
   checkout at the recorded rev), a venv with the harness's own requirements, and the MNIST corpus
   fetched by the harness's own `dataset/dataset_setup.py`.
4. **The run**: the harness's own `submission_runner.py`, `--workload=mnist
   --tuning_ruleset=external --num_tuning_trials=1`, our arm only, then the harness's own scorer.
5. **The row**: the harness's own score, our arm's cone, the reference arms' scores from the same
   run, and the old Python-port row relabelled as the Python port.

## Commands

```bash
# the box, once steps 1 and 2 are done
bash tests/run_algoperf.sh                 # harness, our arm, the references the repo ships
ARMS=webfold-fold bash tests/run_algoperf.sh   # our arm only
```

## What is NOT claimed

No AlgoPerf number has been produced with the apeiron arm. The `~0.80` versus `~0.93`, `+1.3`
lift and 15 % grid gap in `mlperf/REPORT.md` are the **Python port of a hand-rolled shard** and stay
labelled as such until step 4 re-measures them on apeiron.
