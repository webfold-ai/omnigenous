# QSA summary-field harness

A training-free, offline measuring instrument for the Qwen4 sparse-attention (QSA) layers. It
captures the attention inputs per layer and position, scores three bounded readouts against the
exact softmax, and writes raw rows. Nothing is trained, merged or served, and the hook costs one
relaxed atomic load per attention layer when the harness is off.

## Arms

All arms share the same readout path (same query, same output gate, same `o_proj`).

| arm | readout |
|---|---|
| `full` | softmax over every captured key. The ground truth. |
| `field` | the exact last `window` tokens plus `budget` mass-weighted centroid wells built pre-RoPE, each attended with the additive bias `log M` and rotated to one fixed frame position (`p - window`, clamped). Spill adds exact pairs for gate-flagged tokens the native indexer selected, behind the window. |
| `linear` | the exact window plus `S_t q_t` with `S_t = sum_i gamma^(t-i) v_i k_i^T`, injected as one extra softmax term with logit `log sum gamma^(t-i)` and value `S_t q_t / mass`. |

## Spill gates (arm `field` only)

`none`, `residual` (rank-`residual_rank` truncation of the key second-moment matrix, flagged by
orthogonal residual), `surprisal` (the model's own next-token log-probability) and `random` at the
same spill rate.

## Measures

Per layer and length: mean cosine divergence `1 - cos(arm, full)` and RMS divergence over query
heads and measured positions. The `full_vs_model` column is the ground-truth check. Memory is
reported per position: window bytes, well bytes, linear-state bytes, and the spill store
separately (never folded into the resident bytes). Every length is its own row; the end-to-end
recall table keeps class `K` and class `S` apart.

## Run

```sh
cargo run --release -p peregrine --example qsa_field -- <manifest.json> <out-dir>
```

`manifest.example.json` is the frozen 35B definition. The run writes `manifest.json`,
`rows.csv`, `rows.json`, `summary.json` and `results.md` into the output directory.

## Checkpoint status

The Qwen4-35B-A3B UD-Q4_K_M checkpoint was **not present on the build box at run time** (searched
by name and by the two recorded shard sizes; the model directory was empty). The owner's rule is
that Qwen3.6-35B-A3B is a different model and is never substituted for Qwen4, so **no 35B row is
claimed here**. What follows validates the harness on the repository's own tiny Qwen4 QSA test
fixture (one QSA layer, block 3, tensors `blk.3.indexer.{q,k}_proj.weight` and
`blk.3.indexer.{q,k}_norm.weight`). Every number below is a fixture number.

## Frozen smoke run

Seed `123`, length `96` tokens, window `8`, well budgets `[2, 4]`, gammas `[1.0, 0.999]`, gates
`none/residual/surprisal/random`, spill rate `0.1`, residual rank `4`, measured every `8`
positions. Token-stream hash `9128618410087071917`.
Manifest digest: QSA path `5610758476327671321`, dense path `13875209818701147917`.
Peak RSS `20056 kB`, wall `0.2 s` (dense path: `20056 kB`, `0.2 s`).

### Dense path: the ground-truth check

The model runs its dense attention walk, so `full` must reproduce its own readout.

| length | layer | arm | wells | gate | cos div | RMS div | full vs model | window B | well B | state B | spill B |
|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 96 | 3 | field | 2 | none | 0.0263 | 0.00262 | 0 | 2048 | 528 | 0 | 0 |
| 96 | 3 | field | 2 | random | 0.0211 | 0.00216 | 0 | 2048 | 528 | 0 | 2304 |
| 96 | 3 | field | 2 | residual | 0.0224 | 0.00222 | 0 | 2048 | 528 | 0 | 2304 |
| 96 | 3 | field | 2 | surprisal | 0.0243 | 0.00233 | 0 | 2048 | 528 | 0 | 2304 |
| 96 | 3 | field | 4 | none | 0.0263 | 0.00262 | 0 | 2048 | 1056 | 0 | 0 |
| 96 | 3 | field | 4 | random | 0.0211 | 0.00216 | 0 | 2048 | 1056 | 0 | 2304 |
| 96 | 3 | field | 4 | residual | 0.0224 | 0.00222 | 0 | 2048 | 1056 | 0 | 2304 |
| 96 | 3 | field | 4 | surprisal | 0.0243 | 0.00233 | 0 | 2048 | 1056 | 0 | 2304 |
| 96 | 3 | full | 0 | - | 0 | 0 | **0 exactly** | 24576 | 0 | 0 | 0 |
| 96 | 3 | linear | 0 | - | 0.2005 | 0.00908 | 0 | 2048 | 0 | 2056 | 0 |
| 96 | 3 | linear | 0 | - | 0.2052 | 0.00911 | 0 | 2048 | 0 | 2056 | 0 |

### QSA path: the sparse-vs-dense gap

The model attends only its indexer selection while `full` attends every key, so `full vs model`
here is the gap, not a precision check: `1.825e-2` on this fixture. The `field` rows of this path
are the ones whose spill uses the native indexer's selection.

| length | layer | arm | wells | gate | cos div | RMS div | full vs model | window B | well B | state B | spill B |
|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 96 | 3 | field | 2 | none | 0.0263 | 0.00262 | 1.825e-2 | 2048 | 528 | 0 | 0 |
| 96 | 3 | field | 2 | residual | 0.0261 | 0.00258 | 1.825e-2 | 2048 | 528 | 0 | 256 |
| 96 | 3 | field | 2 | surprisal | 0.0264 | 0.00262 | 1.825e-2 | 2048 | 528 | 0 | 256 |
| 96 | 3 | field | 4 | none | 0.0263 | 0.00262 | 1.825e-2 | 2048 | 1056 | 0 | 0 |
| 96 | 3 | linear | 0 | - | 0.2052 | 0.00911 | 1.825e-2 | 2048 | 0 | 2056 | 0 |

The full tables are `smoke-dense-rows.csv` and `smoke-qsa-rows.csv`.

## Verdicts

- **(a) class S recall below class K under `field` without spill** - undecided: end-to-end recall
  was not measured (no tokenizer-bearing Qwen4 checkpoint in this run).
- **(b) the residual gate recovers K better than S; surprisal narrows the gap** - undecided: same
  reason.
- **(c) `linear` diverges more than `field` at every layer** - on the fixture, linear > field for
  every layer/budget pair. This is a toy-architecture observation, not evidence for the 35B claim.

## Left to do

Stage the Qwen4-35B-A3B checkpoint on the build box and run `manifest.example.json` at 8K, 16K
and 32K. The harness then fills the per-length table and the class-separated recall columns.
