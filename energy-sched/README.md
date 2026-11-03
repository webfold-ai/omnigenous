# energy-sched

Energy scheduling and accounting algorithms from four papers, as pure deterministic Rust functions over `cost_estimate` types. Standalone crate
(own empty `[workspace]`), std plus the sibling `cost-estimate`. Apache-2.0 only: parts are Rust ports, modified, of Apache-2.0 code (see `NOTICE`:
ml-energy/lowtime, ml-energy/zeus, ml-energy/benchmark).

| Module | Source | What it does |
|---|---|---|
| `maxflow`, `dag`, `profile`, `pd`, `pipeline` | Perseus, SOSP 2024, arXiv:2312.06902; lowtime (port) | time-energy Pareto frontier of one pipeline-parallel iteration by iterated minimum cuts (Phillips-Dessouky); exponential cost model; 1F1B and GPipe instruction order; frequency plan for a target or straggler iteration time; intrinsic and extrinsic bloat report (Eq. 3, Eq. 4) |
| `carbon` | Chase, arXiv:2303.02508 (written from the equations, no public code) | next-window carbon-intensity forecaster (linear model) and the power-limit controller, Eq. 1 to 6 |
| `inference` | ML.ENERGY Benchmark, arXiv:2505.06371 | energy per request and per token, steady-state window accounting, throughput per watt, time-energy recommendation |
| `diagnose` | "Where Do the Joules Go?", arXiv:2601.22076 | latent-metric fit over a configuration sweep and a verdict on what limits it |
| `bridge`, `input`, `cli` | ours | results as `cost_estimate::{Energy, EnergyRecord, Band}`; JSON input; the command line |

## Use

```
energy-sched example <frontier|carbon|inference>        print a sample input
energy-sched frontier  <file.json> [--straggler SECONDS] [--json]
energy-sched carbon    <file.json> [--json]
energy-sched inference <file.json> [--latency-target SECONDS] [--json]
energy-sched diagnose  <file.json> [--latency-target SECONDS] [--json]
```

Every command is pure: the same file gives the same bytes. Output is a table, or canonical JSON with `--json`. No I/O, clock, randomness or threads in the
library.

```
CARGO_TARGET_DIR=/home/user/wt-target cargo test --manifest-path energy-sched/Cargo.toml
cargo clippy --all-targets -- -D warnings && cargo fmt --check
```

## Verified, and not

Verified by tests: the 1F1B order against Perseus Figures 1a and 6; the min-cut and frontier code against exhaustive and property tests; the Chase
equations and MAPE metric against the paper's definitions; the inference accounting against the ML.ENERGY definitions. Golden tests cite their
source in comments (`tests/golden.rs`).

UNVERIFIED (also marked in the source):

* The Chase result (13.6 percent less carbon for 2.5 percent more time) cannot be reproduced: the power profile and WattTime trace are not published.
  The paper's best forecaster, SVR (MAPE 0.94 percent), is not implemented; the linear one (1.57 percent in the paper) is.
* The cost-model fit is deterministic and recovers exact exponentials, but its coefficients are not bit-identical to scipy's on noisy data.
* `EarlyRecomputation1F1B` is not ported (its dependency rules are not in the lowtime repository). The Perseus client and server are not ported:
  profiling and frequency locking belong to `energy-meter`.
* `diagnose` thresholds and its functional form are ours: the paper gives structure, not numbers.
* Nothing here has been run against a real GPU profile or a real inference sweep.
