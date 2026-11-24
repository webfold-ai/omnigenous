# The cost stack

Nine standalone Rust crates in this repository estimate, price, plan, run, meter and tune the cost of a training or inference job. Each has its own
empty `[workspace]` (none is a member of the root workspace, so none needs solana, libtorch or iroh). Money is integer minor units. Unknown stays
`None`. Everything is deterministic and offline in tests. Research behind them: [research/README.md](research/README.md).

## How they compose

```
 llm-perf-model ----\                                   (analytic step time and memory: Calculon port)
                     >-- webtrainer-estimator::reconcile --> cost_estimate::Estimate (bands, provenance, fidelity)
 webtrainer-estimator-/    (learned per-operator and collective models: DTE port)
                                         |
                                         v
        compute-catalog (price rows, rank, confidence/age gate; reads tcofold)
                                         |
                                         v
        placement (task DAG, cost or time optimiser, recovery, autostop)      webtrainer-harness plan
                                         |                                             |
                                         +-----------> webtrainer-harness run <--------+
                                                        (spec, budget guard, saga envelope, record)
                                                                 |
                                       energy-meter (NVML, AMD SMI, RAPL; energy-bracket prints PTYK_ENERGY {json})
                                                                 |
                                   harness record + calibrate (signed error per substrate x hardware cell)
                                                                 |
                              zeus-opt (power limit, batch-size bandit)   energy-sched (Perseus frontier, Chase, ML.ENERGY)
                                                                 |
                                         decisions fed back as the next plan's inputs
```

1. **Predict.** `llm-perf-model` (analytic) and `webtrainer-estimator` (learned operator and NCCL models) each implement the `cost_estimate::Estimator`
   trait. `webtrainer-estimator::reconcile` combines estimates into one `Estimate` that keeps both bands and says which method produced what.
2. **Price.** `compute-catalog` holds price rows with a confidence (`high`, `medium`, `low`, `unverified`) and a date. Its gate refuses `low` or
   `unverified` rates unless `--allow-unverified`, and any rate older than `--max-price-age-days`, whatever the flag. It ranks substrates, using `tcofold`
   (Ptyktos/ai-gateway) for the owned-hardware closed-form TCO.
3. **Optimise.** `placement` is a SkyPilot-style optimiser over a task DAG and the catalog's candidates: exact branch and bound (tested against
   exhaustive search), egress, FAILOVER and EAGER_NEXT_REGION recovery, autostop.
4. **Plan and run.** `webtrainer-harness plan` estimates and applies the budget guard; `run` executes arms (local, ssh) and writes a sealed record; its
   envelope follows the saga wire contract (a saga worker does not yet accept it: no compute-job `ProviderKind`).
5. **Measure.** `energy-meter` reads the device counters and `energy-bracket CMD` prints one `PTYK_ENERGY {json}` line next to the arm's
   `PTYK_METRICS {...}`. The line parses into a `cost_estimate::EnergyRecord` (measured basis, as against modelled).
6. **Calibrate.** `webtrainer-harness calibrate DIR` summarises prediction error per (substrate, hardware) cell with tcofold's rule. Every estimate stays
   `uncalibrated` until paid or metered runs exist.
7. **Decide.** `zeus-opt` chooses a power limit and a batch size for recurring jobs (Zeus, NSDI'23). `energy-sched` chooses frequency plans for pipeline
   jobs (Perseus), power limits against carbon intensity (Chase), and diagnoses inference sweeps (ML.ENERGY).

## Status (tests measured 2026-10-25 with `cargo test`, shared target dir)

| Crate | Role | Licence | Tests (all passed) | Needs private git deps |
|---|---|---|---|---|
| `cost-estimate` | `Estimate`, `Band`, `Money`, `Provenance`, `EnergyRecord`, `Estimator`, canonical JSON and digest | Apache-2.0 | 32 | hashtrinity |
| `compute-catalog` | price catalog, rank, gate | Apache-2.0 | 38 | hashtrinity, tcofold |
| `webtrainer-harness` | spec, budget guard, plan, run, record, calibrate, saga envelope | Apache-2.0 | 80 (73 unit, 4 CLI, 3 job-file) | hashtrinity, tcofold |
| `llm-perf-model` | Calculon port: analytic step time and memory, search | Apache-2.0 | 69 (38 unit, 5 closed-form, 8 golden, 15 invariants, 3 systems) | hashtrinity |
| `webtrainer-estimator` | DTE port: learned operator and collective models, reconcile | Apache-2.0 | 59 (52 unit, 3 bin, 4 parity) | hashtrinity |
| `energy-meter` | NVML and AMD SMI via dlopen, RAPL, `energy-bracket` | Apache-2.0 | 83 (81 unit, 2 end-to-end) | hashtrinity |
| `zeus-opt` | Zeus: cost metric, power-limit selection, bandit, recurring-job state machine | Apache-2.0 | 73 (64 unit, 9 paper-behaviour) | hashtrinity |
| `energy-sched` | Perseus frontier, Chase controller, ML.ENERGY accounting and diagnosis | Apache-2.0 | 103 (95 unit, 5 golden, 3 property) | hashtrinity |
| `placement` | SkyPilot-style optimiser, recovery, autostop, price refresh | Apache-2.0 | 68 (61 unit, 7 CLI) | hashtrinity, tcofold (via compute-catalog) |

Total 605. The three tcofold crates were tested with `--config 'patch."https://github.com/Ptyktos/ai-gateway".tcofold.path="/home/user/ai-gateway/tcofold"'`
(checkout at the pinned rev 9c4c5cc). `webtrainer-harness` was being edited by another change while this was measured; re-measure before quoting its count.
Every crate is Apache-2.0. The crates that port upstream code carry a `NOTICE` for it: `webtrainer-estimator` ports MIT-licensed code, and `llm-perf-model`, `energy-meter`, `zeus-opt`, `energy-sched` and `placement` port Apache-2.0 code.

## Verified and not

Verified (by tests that cite the source of each number):

* `llm-perf-model` against arXiv 2205.05198 (Calculon): Table 5 batch time mean error 3.65 percent, max 8.87 percent (530B seqsel); Figure 1 activations max
  8.74 percent. Parameters plus optimiser come out 5.6 to 10.8 percent low; Figure 7 selective-only about 15 percent low and full-recompute 10 to 30 percent
  high. An upstream bug (running prefix sum in the recompute accumulators) was not copied.
* `webtrainer-estimator`: Table IV presets, Eq. 3 to 7, ZeRO Table 1 rows and Korthikanti Eq. 1/2/4/5 read from the arXiv PDFs and used as vectors.
  Llemma-7B 4-2-2: 9.409 s here against upstream 9.465 s and the paper's measured minimum 9.57 s (one in-distribution configuration).
* `energy-sched`: Perseus Figure 1a and Figure 6 schedules, equations of Chase and ML.ENERGY (see its README).
* `zeus-opt`: behaviours the paper describes, on a synthetic workload, plus two real Zeus JIT profiles embedded as data. No test asserts the paper's
  15.3 to 75.8 percent energy saving.
* `compute-catalog`, `webtrainer-harness`: the gate, the budget guard (with hand-run mutation checks), the saga signature against an independent TypeScript vector.

UNVERIFIED:

* No cost figure is calibrated. All estimates are `uncalibrated` until a metered, invoiced run exists. Prices in `jobs/prices.example.yaml` are placeholders
  marked `unverified`; Verda and Lambda prices were not fetched.
* No upstream was executed. Calculon's SC'23 body (ACM 403) was not read: the "+-10 percent" is secondhand via arXiv 2506.15006.
* WAN sync policies (local SGD, Distro) and the vocabulary terms in `llm-perf-model` use our own constants. No real Peregrine run was compared.
* `webtrainer-estimator`: GPU datasheet numbers (compute, bandwidth, capacity), interconnect presets, the alpha-beta communication prior, interleaved
  1F1B, the optimizer-time prior (fitted to one upstream row) and FSDP communication volume. Prior spreads are guesses.
* `energy-meter`: the AMD SMI backend has never run on hardware (no AMD GPU or `libamd_smi` was available). The RAPL wrap and the
  CVE-driven permission hint are general knowledge, not from the Zeus docs.
* `energy-sched`: see its README (Chase result, SVR, scipy parity, `EarlyRecomputation1F1B`, the diagnosis thresholds).
* `zeus-opt`: no real training run, no real GPU.
* `placement`: pools, runtimes and HA-controller behaviour of SkyPilot were left out as unverified; the recovery strategies beyond FAILOVER and
  EAGER_NEXT_REGION are not invented.
* The `ssh` runner against a real host, any real fold or gradient arm, Modal.

## Continuous integration

`.github/workflows/cost-stack.yml` runs `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test` per crate. It needs the
repository secret `CARGO_SUBSTRATE_TOKEN`: hashtrinity and ai-gateway are private repositories of another organisation (Ptyktos), the default
`GITHUB_TOKEN` cannot read them, and no vendored copy exists. Without the secret the jobs are skipped with a visible warning, so a green run without the
token verifies nothing. `apeiron`, which hashtrinity's manifest pulls, is served from the `apeiron` branch of hashtrinity; the recorded lockfile rev
`a2b5093` may need that patch (see `webtrainer-harness/README.md`, "Building"); not confirmed in CI.

## Open items

1. Wire the stack end to end: the harness depends only on `cost-estimate`, `compute-catalog` (and, in progress, `energy-meter`). `llm-perf-model`,
   `webtrainer-estimator` (no `perf:` hook), `placement`, `zeus-opt` and `energy-sched` are reachable only through their own CLIs and APIs.
2. Run one paid, metered job and reconcile it with an invoice: the first calibration data.
3. A saga worker must accept the compute-job envelope (`ProviderKind` variant; `PROVIDER_KIND` is a placeholder).
4. Run `energy-meter` on NVIDIA, AMD and RAPL hardware; verify the AMD backend.
5. Real power-limit and frequency profiles for `zeus-opt` and `energy-sched`; a real carbon-intensity trace for Chase.
6. Not done in the performance model: MoE, inference and KV cache, FSDP.
7. Fetcher job and live provider clients for price refresh; nix flake check and devShell entry.
8. CI: provision `CARGO_SUBSTRATE_TOKEN`, or publish the private dependencies somewhere CI can read, and confirm the lockfile resolves.
9. hashtrinity findings recorded in the harness README: raw control characters in its JSON writer; `Table::insert_with` argument order.
10. Check the GPU datasheet table against vendor documents (H100 989 TFLOPS dense bf16, B200 1800, L4 60).
