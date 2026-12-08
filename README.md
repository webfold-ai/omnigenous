# omnigenous

![omnigenous: training and inference in Rust (research preview)](assets/social-card.png)

A Rust codebase with two halves: building blocks for training transformer models across many
machines, with cost and energy accounting, and a serving stack, peregrine, that runs large
mixture-of-experts models on one machine with VRAM, RAM and SSD used as one pool. The kernels
come from [apeiron](https://github.com/webfold-ai/apeiron), where their word-level arithmetic is
extracted to Lean 4 and proved. The repository was named `webtrainer` until December 2026; some
crate names and documents still carry that name.

## Status (8 December 2026)

Research preview, public repository, not published on crates.io (`publish = false`). The
workspace version is `0.2.0`. What each part does, what was run and what was not is in
[docs/STATE.md](docs/STATE.md); every number below links to its receipt there.

| part | on `main` | in open pull requests |
|---|---|---|
| `webtrainer-core`: exact-integer gradients and curvature, mergeable `GramShard` | checks from a clean clone; no end-to-end training run is claimed | |
| cost and energy accounting (`cost-estimate`, `energy-meter`, `energy-sched`, `placement`, `llm-perf-model`) | separate workspaces, not checked for this README; its figures are model outputs unless a document names the machine it measured | |
| inference node and gateway (`architectures/inference-only/`) | not checked from a clean clone | |
| `serving/peregrine`: one machine, models larger than its RAM | checks from a clean clone, with and without the `gpu` feature; lib tests 210 passed, 1 failed, 3 ignored; Qwen4-35B-A3B (36 GB of weights) loads and runs from the file's own bytes since #33 and #34 were merged on 8 December 2026 | the GPU hot-expert pool, the parallel disk fetch and the route tally: [#37](https://github.com/webfold-ai/omnigenous/pull/37); the HTTP server example: [#38](https://github.com/webfold-ai/omnigenous/pull/38) |
| kernels and their proofs | consumed from apeiron | planner, Lloyd codebook and chunked DeltaNet laws proved in Lean: [apeiron #46](https://github.com/webfold-ai/apeiron/pull/46) |

**Build, from a clean clone at `b689499d` on the build box** (receipt: [`clean-clone-main-b689499d.log`](bench/results/clean-clone-main-b689499d.log); the earlier receipt at `88a1484e` beside it has the detail of the workspace's other failures):

- `cargo check -p webtrainer-core`, `-p peregrine` and `-p peregrine --features gpu`: exit 0.
- `cargo check --workspace --locked`: exit 101 at the build script of `torch-sys`, which needs a libtorch install. Three members pull it in (`expand-distro`, `peregrine-decentralized-testing`, `peregrine-sidecar`); at `88a1484e`, with them excluded, `yeslogic-fontconfig-sys` needed fontconfig's pkg-config and `shared/eval` did not compile without its `legacy-hf` feature. Neither was retried with those present.
- `cargo test -p peregrine --lib`: 210 passed, 1 failed, 3 ignored. The failure is `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`, on the modelfold side.

## What Qwen4-35B-A3B does on our stack (our runs, no llama.cpp)

The model is the 36 GB UD-Q4_K_XL pair. Every number is from a receipt under
[`bench/results/qwen4-35b-a3b/`](bench/results/qwen4-35b-a3b/). The code of #33 and #34 is on `main`
since 8 December 2026; the GPU pool and the server example are on #37 and #38.

| machine | where the experts are | generation | resident | receipt |
|---|---|---:|---:|---|
| build box: 8 cores, 71 GB RAM, CPU only | all in RAM, from their own Q4_K bytes | 5.7 to 6.4 tok/s over four prompts | 23.17 GiB | [`box-fourprompts-native.log`](bench/results/qwen4-35b-a3b/box-fourprompts-native.log) |
| build box, same | all in RAM, dequantised to f16 | 1.1 to 1.6 tok/s | 37.08 GiB | [`box-fourprompts-dequant.log`](bench/results/qwen4-35b-a3b/box-fourprompts-dequant.log) |
| desktop: Ryzen 9 9950X3D, 14.9 GB RAM, RTX 3060 12 GB, NVMe | on NVMe, 2 GiB cached in RAM; GPU pool off | 2.6 to 2.9 tok/s, 256 tokens, four prompts; about 800 expert reads a second from NVMe | 5.2 GiB | [`desktop/SUMMARY.md`](bench/results/qwen4-35b-a3b/desktop/SUMMARY.md) |
| desktop, GPU hot-expert pool on, 7 to 8 GiB of device memory | on NVMe, 2 GiB cached in RAM; 37 % of routed uses served from the pool | 1.5 to 1.6 tok/s | | same receipt |
| desktop, the HTTP server example `qwen4_serve` (branch `peewee/serve-desktop`) | on NVMe, 2 GiB cached in RAM; GPU pool off | 2.4 to 2.9 tok/s over 60 requests of 39 to 48 tokens | 8.4 GiB at peak | [`server/SUMMARY.md`](bench/results/qwen4-35b-a3b/server/SUMMARY.md) |

- The four prompts: "What is the capital of France?" answers Paris; "def add(a, b):" answers
  `return a + b` and goes on to `subtract` and `multiply`; "Johann Sebastian Bach was born in"
  answers 1685 in Eisenach; the bare "The capital of France is" continues " Paris." and then a
  non-sequitur about Lyon. The receipts carry the full text.
- The per-layer embedding table (11.5 GB, the second file) stays file-backed and is never
  resident.
- With the experts on NVMe, decode is bound by the drive: about 290 of the 320 experts each token
  needs are not cached, about 540 MB a token. Eight parallel reads hold about 1.6 GB/s and took
  this machine from 1.9 to 2.4 tok/s to 2.6 to 2.9.
- The GPU pool for hot experts loses as it stands: 1.5 to 1.6 tok/s with it on. About 63 % of
  the experts it tries to place are refused for the device, because the Q6_K down projection has
  no exact device chart yet, and each hit pays a longer chain than a warm read from NVMe. The
  grid, the reasons and what a profiled placement could reach are in `docs/STATE.md`.
- Against llama.cpp on the same machine there is no receipt yet. llama.cpp is the baseline this
  stack is measured against, never its inference path.

## Run the server

The OpenAI-shaped server is the example `qwen4_serve`, on the branch `peewee/serve-desktop`, with the model's first file as its argument. As it ran on the desktop on 8 December 2026 (the full recipe and its receipt are in [`bench/results/qwen4-35b-a3b/server/SUMMARY.md`](bench/results/qwen4-35b-a3b/server/SUMMARY.md)):

```sh
cargo build --release -p peregrine --features gpu --example qwen4_serve
SERVEFOLD_MOE_TIERS=52428800 SERVEFOLD_MOE_TIER0_BYTES=0 SERVEFOLD_VRAM_POOL=0 \
  ./target/release/examples/qwen4_serve /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 0.0.0.0:8090 q4
curl -s http://127.0.0.1:8090/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"servefold-q4","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":48,"temperature":0}'
```

`SERVEFOLD_MOE_TIERS` is the RAM tier for experts, per layer (50 MiB a layer is about 2 GiB); the other experts are read from the file when a token needs them. Do not set `MALLOC_ARENA_MAX` for it: that cap cost a factor of 2.5 in our run. The server keeps 8.2 to 8.4 GiB resident in this shape; start it inside a memory limit suited to the machine.

## What it does

The distributed-training design comes from nousnet: a coordinator drives a fleet of training
clients. This fork keeps that design and adds five things.

- `webtrainer-core`: exact integer accumulation of gradients and curvature, quantisation, and mergeable shards of a syrk accumulator (type `GramShard`). They merge by integer addition in any order. It also has a client for an iotaDB ledger. This is a set of building blocks, not a full trainer.
- Cost and energy accounting: `cost-estimate`, `energy-meter`, `energy-sched` and `compute-catalog` estimate what a run costs in money and energy. `llm-perf-model` is an analytical training-speed model adapted from Calculon.
- A Rust inference node and gateway in `architectures/inference-only/inference-node`, next to the coordinating server in `architectures/centralized/server`.
- `serving/peregrine`: GGUF loading, the forward pass, a tiered home for mixture-of-experts weights (resident rows, a fetch cache, the file for the rest, an optional GPU pool for hot experts), chunked prefill, and an OpenAI-shaped HTTP server example. Its row kernels are apeiron's; none is copied here.
- Proofs and substrate notes in `proof/` and [docs/substrates.md](docs/substrates.md).

Layout and design notes: [docs/ECOSYSTEM.md](docs/ECOSYSTEM.md), [docs/COST-STACK.md](docs/COST-STACK.md), [docs/EVAL-INCUMBENTS.md](docs/EVAL-INCUMBENTS.md), [docs/STATE.md](docs/STATE.md).

## Quick start

```sh
git clone https://github.com/webfold-ai/omnigenous.git
cd omnigenous
cargo check -p peregrine
cargo test -p peregrine --lib
```

Those commands ran in that order from a clean clone on the build box, on a machine without libtorch and without fontconfig's pkg-config; the rest of the workspace does not check there, as the build lines under Status say.

The cost-stack crates have their own workspaces; build steps are in [docs/COST-STACK.md](docs/COST-STACK.md). Nix configuration is in `flake.nix`. Container images are described under `docker/`. The GPU pool of `peregrine` is behind its `gpu` feature and needs a Vulkan driver.

## Scope and non-goals

- Not a hosted training service. Nothing here rents compute.
- llama.cpp is the baseline, never the inference path. No model is served through it here.
- Does not replace the nousnet design. This fork changes the training path, the accounting and the serving side.
- Performance claims are measured against named tools on the same workload and host, and carry their receipt. The process is in [docs/EVAL-INCUMBENTS.md](docs/EVAL-INCUMBENTS.md). The numbers in this README are our runs only.

## Licence

Apache-2.0. See [LICENSE](LICENSE).

## Attribution



### Serving crates (`serving/peregrine/crates/`)

Hard forks of two upstream serving engines. Each keeps its upstream licence file unchanged beside it, every copied source file keeps its upstream SPDX header, and each `Cargo.toml` was rewritten to stand alone. Provenance table: [`serving/peregrine/crates/UPSTREAM.md`](serving/peregrine/crates/UPSTREAM.md).

- **NVIDIA Dynamo** - <https://github.com/ai-dynamo/dynamo>, Apache-2.0, Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES, upstream commit `c3b7504607b1e138807bbdf71cb47e52c868471e`, licence kept as `LICENSE.dynamo`. `pgn-tokens` (fork of `dynamo-tokens`), `pgn-kv-hashing` (fork of `dynamo-kv-hashing`), `pgn-kv-score` (fork of `dynamo-kv-router`'s scheduling selector, overlap scores and protocols), `pgn-mocker` (fork of `dynamo-mocker`'s core, whose engine is the separately published `aisimulate-core`).
- **uzu** - <https://github.com/trymirai/uzu>, MIT, Copyright (c) 2025 Mirai Tech Inc., upstream commit `c8b1acda666bf4fed15c3b0efe3e55d0fd3af074`, licence kept as `LICENSE.uzu`. `pgn-uzu-macros` (fork of `uzu-engine-macros`: the kernel variant DSL and the config and test macros).
- **nousenet** [PsycheFoundation/nousnet](https://github.com/PsycheFoundation/nousnet) (Apache-2.0). It is not a GitHub fork, so GitHub does not show the link. The upstream licence is kept in `LICENSE`. Adapted cost-stack crates carry their own `NOTICE` files. The integer primitives, the accounting and the Rust inference node are Webfold work.

### Cost, energy and placement crates

Rust ports and reimplementations of published work. Each crate carries its own `NOTICE` naming the upstream files it ports, the commit or paper it was read at, and what was taken.

- **Zeus / zeusd** - <https://github.com/ml-energy/zeus>, Apache-2.0, Copyright the Zeus authors (ml-energy). `energy-meter` (the zeusd device layer: NVML `dlopen`, AMD SMI, RAPL, wrap-safe counters, windows, lease-scoped tenant reads, the energy-bracket binary) and `zeus-opt` (the NSDI'23 cost metric, the JIT power-limit optimiser, the batch-size Thompson-sampling bandit). Paper: You, Chung, Chowdhury, "Zeus: Understanding and Optimizing GPU Energy Consumption of DNN Training", USENIX NSDI 2023. See `energy-meter/NOTICE` and `zeus-opt/NOTICE`.
- **SkyPilot** - <https://github.com/skypilot-org/skypilot>, Apache-2.0, read at commit `f73b735cb1c062f2d95531d9327803362a5ca084`. `placement`: the chain DP recurrence and the cost/time model of the ILP, the egress edges and the 1 hour default runtime from `sky/optimizer.py`, plus the AWS and GCP egress tier constants - reimplemented in Rust, no Python source copied. See `placement/NOTICE`.
- **ICICLE distributed-training estimator** - <https://github.com/ICICLE-ai/distributed_training_estimator_of_LLM>, Apache-2.0, commit `712a46fe8b1071b0a56b3e655379a3ad80f6aa5a`. `webtrainer-estimator`: the regression and heuristic estimator, with the operator, NCCL and per-operator fixtures copied unmodified from upstream `Estimator/regressors/Perlmutter/*` and `Estimator/results/`. It also follows the method of Zhang et al., "Efficient Fine-Grained GPU Performance Modeling for Distributed Deep Learning of LLM" (arXiv:2509.22832, CC BY 4.0). See `webtrainer-estimator/NOTICE`.
- **Calculon** - `llm-perf-model` is an analytical training-speed model adapted from Calculon.

Their integration into our training, inference and serving path is Webfold work and is described in [docs/EVAL-INCUMBENTS.md](docs/EVAL-INCUMBENTS.md), [docs/OVERLAP-INDEX.md](docs/OVERLAP-INDEX.md) and [docs/COST-STACK.md](docs/COST-STACK.md).

## Security contact

There is no `SECURITY.md`. Report vulnerabilities privately through GitHub private vulnerability reporting on this repository. Do not open a public issue.
