# `webtrainer`

> Distributed training of transformer models — with the fold-native path, the cost accounting and the Rust serving node.

`webtrainer` is a hard fork of [PeregrineFoundation/nousnet](https://github.com/PeregrineFoundation/nousnet), independent
of the upstream fork relationship: the upstream project is the distributed-training design, and this repository is
where the Webfold AI work on top of it lives.

What the fork adds, and why it is here:

- **the fold-native primitives** (`webtrainer-core`) — integer-grid gradient/Hessian accumulation,
  Lloyd quantization, `GramShard` merging and an iotaDB RESP ledger; these are not an end-to-end trainer;
- **the cost and energy accounting** (`cost-estimate`, `energy-meter`, `energy-sched`, `compute-catalog`) — what a
  training run costs, what it costs in energy, and what a given schedule buys on a given substrate;
- **the Rust serving node** (`architectures/inference-only/inference-node`) — inference-node and gateway
  binaries, alongside the coordinating server in `architectures/centralized/server`;
- **the proofs and the substrates** (`proof/`, `docs/substrates.md`) — what the algebra claims and which hardware
  and model substrate it is defined against.

## Measuring

Performance claims are made against named incumbents (GuideLLM, AIPerf, inference-perf, vLLM bench, LLMPerf, sgl-eval) on the same workload and host. The process, the licences and the runner scripts are in [`docs/EVAL-INCUMBENTS.md`](docs/EVAL-INCUMBENTS.md) and `bench/incumbents/`.

## The layout

| path | what it is |
|---|---|
| `webtrainer-core/` | Integer-grid exchange, quantization, Gram shards and the iotaDB ledger client |
| `shared/` | The crates every architecture shares — the coordinator, the core types and the transport |
| `architectures/centralized/` | The coordinating server: one process drives the fleet |
| `architectures/decentralized/` | The decentralised architectures, including the Solana client and its tooling |
| `architectures/inference-only/` | The inference node and gateway binaries |
| `tools/rust-tools/` | The Rust tooling the architectures use |
| `cost-estimate/`, `energy-meter/`, `energy-sched/`, `compute-catalog/` | What a run costs, in money, in energy and in catalogue entries |
| `llm-perf-model/` | Analytical training-performance model, adapted from Calculon |
| `config/`, `docker/`, `placement/`, `flake.nix` | Configuration, images, placement and the Nix build |
| `docs/` | The cost stack, the ecosystem map, the substrates and the research notes |
| `proof/` | The formal side |

## Build and run

```sh
git clone https://github.com/webfold-ai/webtrainer.git
cd webtrainer
cargo build --release
```

The root workspace requires its referenced sibling/path crates and native dependencies; the command above
is not a verified clean-clone build. Nix configuration lives in `flake.nix`, and images are described under
`docker/`. The standalone cost-stack crates have separate workspaces; see their build instructions in
[`docs/COST-STACK.md`](./docs/COST-STACK.md). The layouts are
explained in [`docs/ECOSYSTEM.md`](./docs/ECOSYSTEM.md); the substrates in
[`docs/substrates.md`](./docs/substrates.md); the cost accounting in
[`docs/COST-STACK.md`](./docs/COST-STACK.md).

## What this repository does not do

- It is not a hosted training service. The cost and energy numbers are what a run costs *on your own
  hardware*; nothing here rents capacity for you.
- It is not the general inference product. That engine is `webfold-ai/peregrine`, and the gateway in front
  of it is `webfold-ai/ai-gateway`; integration with this repository's training primitives is not established here.
- It does not replace the upstream design. The distributed-training architecture is nousnet's; this fork changes
  the training path, the accounting and the serving side.

## State

- The root workspace declares version `0.2.0`; `webtrainer-core` declares `0.1.0`. Nix inputs are locked in
  `flake.lock`; there is no root `rust-toolchain.toml`.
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
| **the serving** — the engine, the gateway and the admission guard | [`webfold-ai/peregrine`](https://github.com/webfold-ai/peregrine), [`webfold-ai/ai-gateway`](https://github.com/webfold-ai/ai-gateway), [`webfold-ai/guardfold`](https://github.com/webfold-ai/guardfold) |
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

A hard fork of [PeregrineFoundation/nousnet](https://github.com/PeregrineFoundation/nousnet) (Apache-2.0); the upstream
license is retained in `LICENSE`; adapted cost-stack crates carry their own `NOTICE` files. The fold-native primitives, the cost and energy accounting and
the Rust serving node are Webfold AI work.

## License

[Apache-2.0](./LICENSE). There is currently no root `SECURITY.md`.

## Part of

**Webfold AI** — an Australian AI lab based in Tasmania, Australia. <https://webfold.ai>
