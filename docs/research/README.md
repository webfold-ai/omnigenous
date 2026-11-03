# Cost and compute research

What to adopt, lift, recreate or skip from four upstream projects, against the cost model in `webtrainer-harness`
and the ledger and wallet in `margin`. Read-only research: no upstream code was executed, and anything marked
unverified in a report is unverified.

| Report | Upstream | Licence |
|---|---|---|
| [skypilot.md](skypilot.md) | skypilot-org/skypilot | Apache-2.0 (its separate price catalog has no licence; do not copy it) |
| [calculon.md](calculon.md) | calculon-ai/calculon | Apache-2.0 |
| [distributed-training-estimator.md](distributed-training-estimator.md) | ICICLE-ai/distributed_training_estimator_of_LLM | MIT |
| [zeus.md](zeus.md) | ml-energy/zeus | Apache-2.0 |

Original proposed order: shared `Estimate` type, price catalog, performance model and estimator, energy meter, calibration
loop, then the compute-job saga kind with preemption recovery.

## Platform review (what already exists)

| Report | Covers |
|---|---|
| [platform-docs.md](platform-docs.md) | Tasmanian Cloud RFCs and docs, hosting-runtime: RFC 0030, residency, metering, placement |
| [orchestration-layer.md](orchestration-layer.md) | saga, lore-runner, Galvanize and the compute-job runner plan |
| [fleet-and-planes.md](fleet-and-planes.md) | fleet, service planes, autoscaling, idle shutdown, budgets |

These supersede the build order in the four upstream reports where they disagree. The cost model builds on `tcofold`
(Ptyktos/ai-gateway), not beside it.

## Final status (2026-10-25)

Four more sources were added by instruction (arXiv 2303.02508 Chase, 2312.06902 Perseus, 2505.06371 ML.ENERGY, 2601.22076 "Where Do the Joules Go?",
plus the NSDI'23 Zeus paper), overriding the Perseus SKIP in zeus.md. All are implemented as standalone crates; see [../COST-STACK.md](../COST-STACK.md)
for composition, measured test counts (605 across nine crates), licences, verified and unverified items, and open items.

| Upstream | Crate | Status |
|---|---|---|
| calculon | `llm-perf-model` | implemented (no FSDP, MoE, inference, harness hook); report section 7 |
| distributed_training_estimator_of_LLM | `webtrainer-estimator` | implemented with reconcile; report section 6 |
| skypilot | `compute-catalog`, `placement` | implemented; report section 7 |
| zeus (NSDI'23, zeusd) | `zeus-opt`, `energy-meter` | implemented; no hardware run |
| Perseus, Chase, ML.ENERGY, Joules | `energy-sched` | implemented; Chase has no public code, SVR forecaster not implemented |

Nothing is calibrated and no upstream was executed. CI (`.github/workflows/cost-stack.yml`) needs the secret `CARGO_SUBSTRATE_TOKEN` and is skipped,
with a warning, without it.
