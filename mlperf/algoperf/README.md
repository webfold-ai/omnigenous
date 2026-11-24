# The AlgoPerf arm

The closed-form fold, as an official AlgoPerf submission. The contract — what the harness must
call, what it must change, and every boundary — is in [`../README.md`](../README.md).

## What it is

`closed_form_fold/` is a submission in the layout the harness's own
`algorithms/submission_checker.py` checks:

```
closed_form_fold/
├── __init__.py
├── fold.py                    the fold itself (a port of webtrainer_core::GramShard)
├── submission.py              the AlgoPerf submission API
├── requirements.txt
├── tuning_search_space.json               the arm's own search space
├── tuning_search_space_spectral.json      the lift ablation: the solved lift
├── tuning_search_space_random.json        the lift ablation: the REG-4 reservoir floor
└── tuning_search_space_none.json          the lift ablation: the harness's own initialization
```

## The three moves

| move | what it does | where |
|---|---|---|
| the lift | the model's own first linear layer is set in closed form: the top-`r` generalized eigenvectors of `(XᵀX, XᵀY)` | `submission.py::_apply_spectral_lift`, `fold.py::spectral_directions` |
| the fold | the batch's features and targets are folded into `(G, B, rows)` — the exact integer-grid Gram, or the continuous `G = XᵀX` | `fold.py::IntGridFold`, `fold.py::FloatGramFold` |
| the read | one Cholesky of `(G/rows + λI)`, written into the model's output parameters | `submission.py::_solve_and_write` |

No gradient is ever formed. The arm's `update_params` computes a forward pass (which is how the
head's input is read), folds, and solves.

## Why the Python fold is *our* fold and not a lookalike

`tests/test_fold_equivalence.py` reads the fixture that `cargo run --release --example
fold_fixture` produced and requires:

* the integer Gram `G` to be **identical** (not close — identical),
* the integer cross moment `B` to be identical,
* the row count to be identical,
* the solved ridge weights to agree to 1e-12 relative.

It also states the law that makes the integer grid meaningful — the integer fold *is* the continuous
fold applied to the quantized codes — and measures what the grid costs against the continuous read
on the fixture.

The laws themselves are properties on the Rust side, in `webtrainer-core/tests/fold_laws.rs`
(proptest): the fold is the exact Gram of the quantized codes; the merge is order-free; `unfold`
is the exact retraction; the solve is the ridge minimizer, checked against an independent Gaussian
elimination.

## Running it

See [`../README.md` §1.2](../README.md) for the exact command. The short version, from the
AlgoPerf checkout:

```sh
python3 submission_runner.py \
  --submission_path=algorithms/closed_form_fold/submission.py \
  --tuning_search_space=algorithms/closed_form_fold/tuning_search_space.json \
  --workload=mnist --framework=pytorch --tuning_ruleset=external --num_tuning_trials=5 \
  --experiment_dir="$ABS_RUNS" --experiment_name=closed_form_fold \
  --data_dir="$ABS_DATA" --overwrite --save_checkpoints=false --torch_compile=false
```
