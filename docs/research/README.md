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

Proposed order: shared `Estimate` type, price catalog, performance model and estimator, energy meter, calibration
loop, then the compute-job saga kind with preemption recovery.
