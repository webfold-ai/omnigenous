# webtrainer

![webtrainer: distributed transformer training in Rust (research preview)](assets/social-card.png)

A Rust codebase for training transformer models across many machines, forked from Psyche Foundation's nousnet, with added cost and energy accounting, exact-integer training primitives and a Rust inference node.

## Status

Research preview, private repository. Not published on crates.io (`publish = false`). The workspace version is `0.2.0`. A clean-clone `cargo build` has not been verified: the workspace needs sibling crates and native dependencies. No end-to-end training run is claimed. Cost and energy figures in `docs/` are model outputs, not measurements, unless a document names the machine it measured.

## What it does

The distributed-training design comes from nousnet: a coordinator drives a fleet of training clients. This fork keeps that design and adds four things.

- `webtrainer-core`: exact integer accumulation of gradients and curvature, quantisation, and mergeable shards of a syrk accumulator (type `GramShard`). They merge by integer addition in any order. It also has a client for an iotaDB ledger. This is a set of building blocks, not a full trainer.
- Cost and energy accounting: `cost-estimate`, `energy-meter`, `energy-sched` and `compute-catalog` estimate what a run costs in money and energy. `llm-perf-model` is an analytical training-speed model adapted from Calculon.
- A Rust inference node and gateway in `architectures/inference-only/inference-node`, next to the coordinating server in `architectures/centralized/server`.
- Proofs and substrate notes in `proof/` and [docs/substrates.md](docs/substrates.md).

Layout and design notes: [docs/ECOSYSTEM.md](docs/ECOSYSTEM.md), [docs/COST-STACK.md](docs/COST-STACK.md), [docs/EVAL-INCUMBENTS.md](docs/EVAL-INCUMBENTS.md).

## Quick start

```sh
git clone https://github.com/webfold-ai/webtrainer.git
cd webtrainer
cargo build --release
```

Not verified. Nix configuration is in `flake.nix`. Container images are described under `docker/`. The cost-stack crates have their own workspaces; build steps are in [docs/COST-STACK.md](docs/COST-STACK.md).

## Scope and non-goals

- Not a hosted training service. Nothing here rents compute.
- Not the general inference product. Its link to this repository's training code is not established here.
- Does not replace the nousnet design. This fork changes the training path, the accounting and the serving side.
- Performance claims must be measured against named tools on the same workload and host. The process is in [docs/EVAL-INCUMBENTS.md](docs/EVAL-INCUMBENTS.md). This README gives no numbers.

## Licence

Apache-2.0. See [LICENSE](LICENSE).

## Attribution

This is a hard fork of [PsycheFoundation/nousnet](https://github.com/PsycheFoundation/nousnet) (Apache-2.0). It is not a GitHub fork, so GitHub does not show the link. The upstream licence is kept in `LICENSE`. The integer primitives, the accounting and the Rust inference node are Webfold work. There is no ATTRIBUTION.md.

### Serving crates (`serving/peregrine/crates/`)

Hard forks of two upstream serving engines. Each keeps its upstream licence file unchanged beside it, every copied source file keeps its upstream SPDX header, and each `Cargo.toml` was rewritten to stand alone. Provenance table: [`serving/peregrine/crates/UPSTREAM.md`](serving/peregrine/crates/UPSTREAM.md).

- **NVIDIA Dynamo** - <https://github.com/ai-dynamo/dynamo>, Apache-2.0, Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES, upstream commit `c3b7504607b1e138807bbdf71cb47e52c868471e`, licence kept as `LICENSE.dynamo`. `pgn-tokens` (fork of `dynamo-tokens`), `pgn-kv-hashing` (fork of `dynamo-kv-hashing`), `pgn-kv-score` (fork of `dynamo-kv-router`'s scheduling selector, overlap scores and protocols), `pgn-mocker` (fork of `dynamo-mocker`'s core, whose engine is the separately published `aisimulate-core`).
- **uzu** - <https://github.com/trymirai/uzu>, MIT, Copyright (c) 2025 Mirai Tech Inc., upstream commit `c8b1acda666bf4fed15c3b0efe3e55d0fd3af074`, licence kept as `LICENSE.uzu`. `pgn-uzu-macros` (fork of `uzu-engine-macros`: the kernel variant DSL and the config and test macros).

### Cost, energy and placement crates

Rust ports and reimplementations of published work. Each crate carries its own `NOTICE` naming the upstream files it ports, the commit or paper it was read at, and what was taken.

- **Zeus / zeusd** - <https://github.com/ml-energy/zeus>, Apache-2.0, Copyright the Zeus authors (ml-energy). `energy-meter` (the zeusd device layer: NVML `dlopen`, AMD SMI, RAPL, wrap-safe counters, windows, lease-scoped tenant reads, the energy-bracket binary) and `zeus-opt` (the NSDI'23 cost metric, the JIT power-limit optimiser, the batch-size Thompson-sampling bandit). Paper: You, Chung, Chowdhury, "Zeus: Understanding and Optimizing GPU Energy Consumption of DNN Training", USENIX NSDI 2023. See `energy-meter/NOTICE` and `zeus-opt/NOTICE`.
- **SkyPilot** - <https://github.com/skypilot-org/skypilot>, Apache-2.0, read at commit `f73b735cb1c062f2d95531d9327803362a5ca084`. `placement`: the chain DP recurrence and the cost/time model of the ILP, the egress edges and the 1 hour default runtime from `sky/optimizer.py`, plus the AWS and GCP egress tier constants - reimplemented in Rust, no Python source copied. See `placement/NOTICE`.
- **ICICLE distributed-training estimator** - <https://github.com/ICICLE-ai/distributed_training_estimator_of_LLM>, Apache-2.0, commit `712a46fe8b1071b0a56b3e655379a3ad80f6aa5a`. `webtrainer-estimator`: the regression and heuristic estimator, with the operator, NCCL and per-operator fixtures copied unmodified from upstream `Estimator/regressors/Perlmutter/*` and `Estimator/results/`. It also follows the method of Zhang et al., "Efficient Fine-Grained GPU Performance Modeling for Distributed Deep Learning of LLM" (arXiv:2509.22832, CC BY 4.0). See `webtrainer-estimator/NOTICE`.
- **Calculon** - `llm-perf-model` is an analytical training-speed model adapted from Calculon.

Their integration into our training, inference and serving path is Webfold work and is described in [docs/EVAL-INCUMBENTS.md](docs/EVAL-INCUMBENTS.md), [docs/OVERLAP-INDEX.md](docs/OVERLAP-INDEX.md) and [docs/COST-STACK.md](docs/COST-STACK.md).

## Security contact

There is no `SECURITY.md`. Report vulnerabilities privately through GitHub private vulnerability reporting on this repository. Do not open a public issue.
