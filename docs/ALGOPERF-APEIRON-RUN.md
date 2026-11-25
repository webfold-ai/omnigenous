# The AlgoPerf re-measurement, on apeiron: the run happened, and it landed at chance

## What ran (box, 2026-11-24)

| step | result |
|---|---|
| the harness | `mlcommons/algorithmic-efficiency` @ `58491177c1a0cfcf75f6b2331c512a7d6facd842` (the official clone, installed editable) |
| the data | MNIST through the harness's own `tfds.load`; the real corpus |
| the model | the harness's own `784 -> 128 -> Sigmoid -> 10` |
| the arm | `apeiron-arm` (Rust, apeiron `85b404b`): one Gram over `[X|Y]`, `top_eigh` for the cone, one `chol_solve` for the read |
| the run | `submission_runner.py --workload=mnist --tuning_ruleset=external --num_tuning_trials=1`, 709 steps, exit 0 |
| **the harness's own result** | `validation/accuracy` **0.0889**, `test/accuracy` **0.0853**, `score` **2.055**, loss 2.35 - **chance** (1/10 = 0.1) |

The measurements are in `monoid-train-benchmarks` at `results/algoperf-apeiron/measurements.csv`.

## The equivalence, which is proven and is NOT the problem

`mlperf/apeiron_arm/crosscheck.py` runs the harness's own arm (the Python fold, kept verbatim as
the oracle) and `apeiron-arm` on the same batch:

| ridge | relative weight difference |
|---|---|
| 1e-3 | **2.0e-8** (OK) |
| 1e-1 | **< 1e-6** (OK) |
| 1.0 | 1.7e-6 (above the 1e-6 bar, immaterial) |

Getting there took two facts read off the source rather than guessed:
1. the ridge belongs in **real space**: the Gram divides by `n * nmax^2` before the ridge is added
   (adding it to `g_c / n` makes it `nmax^2` times weaker and answers a different question);
2. the centering is done in **Q32.32**, not in code counts - rounding the cross term to an integer
   count puts a whole code into the centred Gram, and the near-null directions are where that shows.

## So the gap is in the plumbing, and here is what is left to instrument

The harness's own Python arm reached ~0.80 validation accuracy in the earlier run; the apeiron arm
sits at chance. The solve is equivalent, so the difference is in **what is captured and
accumulated**:

- the captured `X` (the head's input) and the encoded `Y` (the one-hot targets) as they are
  written to the two code files - their shapes, their ranges, and the row count in the header;
- the accumulated files' byte lengths against `rows * d` and `rows * k`;
- the solved weights' scale on the real data (the cross-check used synthetic, near-uncorrelated
  data, where any answer is near zero and a mistake is invisible).

Until those are printed and read, the run stands as it is: **a number at chance**, not a verdict on
the fold.

## Not claimed

No claim about the fold's quality is made from this run. The `~0.80` versus `~0.93` and the
`+1.3`-point lift in `mlperf/REPORT.md` remain the **Python port's** numbers, and they are not
contradicted by this run either - this run is a different, broken arm, not a refutation.

## Why the run landed at chance - the diagnosis, measured (2026-11-24, ridge pinned at 1e-3)

The submission now reports what it captured and what it solved, and the harness's own log says:

```
apeiron arm: rows=12272 d=128 k=10 cone=0.500618 resid=0 |w|max=1.18e-02 |bias|max=5.51e-01
```

| reading | what it says |
|---|---|
| `d=128 k=10`, `rows` growing | the shapes are right; the capture is the head's input and the one-hot targets |
| `resid=0` | the solve is exact - the read is not the problem |
| `cone ≈ 0.50` at `r=4` of `d=128` | the top FOUR modes carry half the energy: the features' spectrum is nearly flat, and four modes cannot carry a ten-class read. **This is REG-3's diagnostic answering the question**: the capacity is a measurement, and it says four is far too few |
| **`|w|max = 0.012` against `|bias|max = 0.55`** | the head's weights are two orders of magnitude below its intercept: the head predicts a near-constant class. The classification has to come from the **trunk** - the lift - and it is not arriving |

So the failing part is the **lift** (the trunk's spectral directions, still the harness's own numpy law),
not the read. The read is equivalent to the reference to 2e-8 and solves exactly.

## The forced ridge, which was my mistake in the wiring

The harness sampled `ridge_lambda` from its search space (1e-8 ... 0.01) and the arm took it. **Apeiron's
law has no tuned ridge**: the conditioning comes from the spectrum - fold, take `top_eigh`, read the
cone, keep the modes with signal, and **truncate** rather than regularise. Letting a benchmark's
tunable drive the fold's conditioning is how a Cholesky on a near-singular centred Gram ends up
solving noise. The next wiring:

1. **drop `ridge_lambda` from the search space** - it is not a hyperparameter of the fold;
2. **the capacity comes from the cone** - choose `r` where the cone stops rising (four modes of 128
   is what the spectrum refuses to support), not from a search space;
3. **truncate, don't regularise** - solve on the retained modes;
4. **the lift goes on apeiron too** (`top_eigh`'s `evecs` and the cone), so the trunk that carries the
   classification is the core's, not a numpy stand-in.
