# `webtrainer`

> Distributed training of transformer models — with the fold-native path, the cost accounting and the Rust serving node.

`webtrainer` is a hard fork of [PsycheFoundation/nousnet](https://github.com/PsycheFoundation/nousnet), independent
of the upstream fork relationship: the upstream project is the distributed-training design, and this repository is
where the Webfold AI work on top of it lives.

What the fork adds, and why it is here:

- **the fold-native training path** — the Gram/RidgeFold shards, the fold-native corpus and the sealed
  checkpoints the inference node serves;
- **the cost and energy accounting** (`cost-estimate`, `energy-meter`, `energy-sched`, `compute-catalog`) — what a
  training run costs, what it costs in energy, and what a given schedule buys on a given substrate;
- **the Rust serving node** (`architectures/inference-only/inference-node`) — a worker that serves from a folded
  shard, next to the coordinating server in `architectures/centralized/server`;
- **the proofs and the substrates** (`proof/`, `docs/substrates.md`) — what the algebra claims and which hardware
  and model substrate it is defined against.

## The layout

| path | what it is |
|---|---|
| `webtrainer-core/` | The training core: the fold-native path, the shard format and the training loop |
| `shared/` | The crates every architecture shares — the coordinator, the core types and the transport |
| `architectures/centralized/` | The coordinating server: one process drives the fleet |
| `architectures/decentralized/` | The decentralised architectures, including the Solana client and its tooling |
| `architectures/inference-only/` | Serving from a folded shard, without training: `inference-node` and its neighbours |
| `tools/rust-tools/` | The Rust tooling the architectures use |
| `cost-estimate/`, `energy-meter/`, `energy-sched/`, `compute-catalog/` | What a run costs, in money, in energy and in catalogue entries |
| `llm-perf-model/` | The performance model for inference |
| `config/`, `docker/`, `placement/`, `flake.nix` | Configuration, images, placement and the Nix build |
| `docs/` | The cost stack, the ecosystem map, the substrates and the research notes |
| `proof/` | The formal side |

## Build and run

```sh
git clone https://github.com/webfold-ai/webtrainer.git
cd webtrainer
cargo build --release
```

The workspace builds with Nix (`flake.nix`) and the images are described under `docker/`. The layouts are
explained in [`docs/ECOSYSTEM.md`](./docs/ECOSYSTEM.md); the substrates in
[`docs/substrates.md`](./docs/substrates.md); the cost accounting in
[`docs/COST-STACK.md`](./docs/COST-STACK.md).

## What this repository does not do

- It is not a hosted training service. The cost and energy numbers are what a run costs *on your own
  hardware*; nothing here rents capacity for you.
- It is not the inference product. The serving node in this repository serves a **folded shard**; the general
  inference engine is `webfold-ai/peregrine-ng`, and the gateway in front of it is `webfold-ai/ai-gateway`.
- It does not replace the upstream design. The distributed-training architecture is nousnet's; this fork changes
  the training path, the accounting and the serving side.

## State

- The workspace is versioned `0.2.0` and builds with the pinned toolchain in `rust-toolchain.toml`.
- The cost and energy figures in `docs/` are **model outputs**, not measurements of a run that was performed;
  the model is in `llm-perf-model/` and `cost-estimate/`. Where a number is a measurement, the document says so
  and names the machine.
- No end-to-end training run is claimed here. The proofs in `proof/` and the research notes in `docs/research/`
  are the record of what has been established.

## Part of the stack

This repository is one part of the Webfold AI stack. The parts you need are **not** here:

| what | where |
|---|---|
| **the evals** — one binary, closed-form scoring, no model calls in the judging path | [`webfold-ai/agent-evals`](https://github.com/webfold-ai/agent-evals) |
| **the gates** — the caretakers that refuse work (policy, provenance, scope) | [`webfold-ai/caretaker`](https://github.com/webfold-ai/caretaker) |
| **the store** — the substrate; new storage code belongs here | [`webfold-ai/iotadb`](https://github.com/webfold-ai/iotadb) |
| **the training** — this repository | [`webfold-ai/webtrainer`](https://github.com/webfold-ai/webtrainer) |
| **the models** — the model crates and the checkpoint format | [`webfold-ai/modelfold`](https://github.com/webfold-ai/modelfold), [`webfold-ai/seed-format`](https://github.com/webfold-ai/seed-format) |
| **the serving** — the engine, the gateway and the admission guard | [`webfold-ai/peregrine-ng`](https://github.com/webfold-ai/peregrine-ng), [`webfold-ai/ai-gateway`](https://github.com/webfold-ai/ai-gateway), [`webfold-ai/guardfold`](https://github.com/webfold-ai/guardfold) |
| **the statistics** — the monoid, the Gram, the significance tests | [`webfold-ai/statfold`](https://github.com/webfold-ai/statfold) |
| **the product** — the extraction engine | [`webfold-ai/webfold`](https://github.com/webfold-ai/webfold) |
| **the HTTP substrate** — the small crates the API is composed of | [`Ptyktos/servelet`](https://github.com/Ptyktos/servelet) |

**The evals are the gate.** A change is measured by `agent-evals` (or by the benchmark harness in this
repository), never by a private script:

```sh
git clone https://github.com/webfold-ai/agent-evals && cd agent-evals
cargo build --release
./target/release/agent_evals list                    # every benchmark it knows
./target/release/agent_evals run <bench> --dataset=<file>.jsonl
```

## Attribution

A hard fork of [PsycheFoundation/nousnet](https://github.com/PsycheFoundation/nousnet) (Apache-2.0); the upstream
authors are credited in `LICENSE` and `NOTICE`. The fold-native training path, the cost and energy accounting and
the Rust serving node are Webfold AI work.

## License

[Apache-2.0](./LICENSE) · [`SECURITY.md`](./SECURITY.md) if present in this repository.

## Part of

**Webfold AI** — an Australian AI lab based in Tasmania, Australia. <https://webfold.ai>
