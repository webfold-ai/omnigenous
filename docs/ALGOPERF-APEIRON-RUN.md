# The AlgoPerf re-measurement, on apeiron: what ran, and the one thing still open

## Measured on the box (2026-11-24)

| step | result |
|---|---|
| `cargo build -p apeiron-arm --release` | exit 0 |
| `cargo test -p apeiron-arm` | 2 passed, 0 failed - the read solves the folded Gram (residual 1 LSB vs the Gram's scale 829); the cone is a fraction |
| `mlperf/apeiron_arm/smoke.py` through the binary | `cone=0.625021`, `resid=0`, a singular batch **refused** |
| the centered arm | builds; the law is the harness's own: `g_c = G - sx sxᵀ/n`, `b_c = B - sx syᵀ/n`, `a = g_c/n + λI`, `b = b_c/n`, `w = solve(a, b)`, `bias_model = (my - mx·w)·16/nmax` |

## OPEN: the equivalence to the harness's arm is not established

`mlperf/apeiron_arm/crosscheck.py` runs the harness's own arm (the Python fold, kept verbatim as
`pyref/pyref_fold.py`) and `apeiron-arm` on the same batch and compares. They do **not** agree:

| ridge | `max|w|` (Python) | `max|Δw|` | relative |
|---|---|---|---|
| 1e-3 | 1.382e-01 | 3.889e-02 | 2.8e-01 |
| 1e-1 | 6.536e-03 | 1.680e-01 | 2.6e+01 |
| 1.0 | 6.772e-04 | 1.713e-01 | 2.5e+02 |
| 10.0 | 6.797e-05 | 1.500e-01 | 2.2e+03 |

The diagnosis is already narrow, and it is **not** a ridge-scale effect: as the ridge grows the
Python's weights shrink like `1/λ` while the **difference stays flat** (0.039, 0.168, 0.171,
0.150). A flat difference against a shrinking signal is a **different constant term**, not
conditioning.

Candidate causes, to be separated by measurement, not by argument:

1. **The centering.** `mx`, `my` and the centred `g_c`, `b_c` differ between the two arms - dump
   `g_c` and `b_c` from both and compare entry-wise. If they differ, the fault is in the fold's
   bookkeeping, not in the solve.
2. **The solve's convention.** apeiron's `chol_solve` takes Q32.32 inputs; the arm passes
   `(g_c/n)·2^32` and `(b_c/n)·2^32`, which presumes the convention "inputs are Q32.32, the answer
   is Q32.32". Check it against `chol.rs` rather than against the doc: solve a 1x1 and a 2x2 by
   hand and compare with the arm's output.
3. **The ridge's units.** If the arm's effective ridge is `n·λ` (the centred Gram's own scale), the
   two arms differ exactly in the direction the difference points - a near-null direction of a
   centred Gram. Test: solve the **uncentered** system on both sides (no `mx`, `my`, no
   centring). If the uncentered arms agree to 1e-6, the fault is in the centering; if they disagree
   too, it is in the solve's convention.

Until one of those three is settled by a measurement, **no AlgoPerf number may be re-reported**: the
harness's arm and the apeiron arm are, for now, different measurements, and running the harness
with the apeiron arm would produce a number that means neither the old row nor the new one.

## The commands

```bash
bash mlperf/apeiron_arm/run_crosscheck.sh 1e-3     # the equivalence, at a chosen ridge
bash mlperf/apeiron_arm/run_crosscheck.sh 0.1
```
