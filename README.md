# omnigenous

![omnigenous: training and inference in Rust (research preview)](assets/social-card.png)

A Rust codebase with two halves: building blocks for training transformer models across many
machines, with cost and energy accounting, and a serving stack, peregrine, that runs large
mixture-of-experts models on one machine with VRAM, RAM and SSD used as one pool. The kernels
come from [apeiron](https://github.com/webfold-ai/apeiron), where their word-level arithmetic is
extracted to Lean 4 and proved. The repository was named `webtrainer` until December 2026; some
crate names and documents still carry that name.

## Status (9 December 2026)

Research preview, public repository, not published on crates.io (`publish = false`). The
workspace version is `0.2.0`. `main` is at `543f4a76`. What each part does, what was run and
what was not is in [docs/STATE.md](docs/STATE.md); every number below links to its receipt there.

| part | on `main` | in open pull requests |
|---|---|---|
| `webtrainer-core`: exact-integer gradients and curvature, mergeable `GramShard` | checks from a clean clone; no end-to-end training run is claimed | |
| cost and energy accounting (`cost-estimate`, `energy-meter`, `energy-sched`, `placement`, `llm-perf-model`) | separate workspaces, not checked for this README; its figures are model outputs unless a document names the machine it measured | |
| inference node and gateway (`architectures/inference-only/`) | not checked from a clean clone | |
| `serving/peregrine`: one machine, models larger than its RAM | checks from a clean clone, with and without the `gpu` feature (lib tests 228 passed, 1 failed, 3 ignored at `543f4a76`, [receipt](bench/results/clean-clone-main-543f4a76.log)); at this head, 231 passed, 1 failed, 3 ignored with the flags of [#60](https://github.com/webfold-ai/omnigenous/pull/60)'s evidence; Qwen4-35B-A3B (36 GB of weights) served from the file's own bytes, with the tiered expert residency (the load releasing its page-cache copies), the GPU hot-expert pool and device chain (with the native Q6_K device face and the device-only-face release), the route trace, the layer-ahead prefetch and the native rows through apeiron's bounded-error family | [#56](https://github.com/webfold-ai/omnigenous/pull/56) adds the algebra-lane receipt on Qwen4; [#58](https://github.com/webfold-ai/omnigenous/pull/58) is a dependabot bump; [#60](https://github.com/webfold-ai/omnigenous/pull/60) is this head |
| kernels and their proofs | consumed from apeiron, pinned at `23b133b` (apeiron [#58](https://github.com/webfold-ai/apeiron/pull/58), the bounded-error AVX2 row family beside the exact plan); the pin is not on apeiron's `main` | apeiron's own state: [its docs/STATE.md](https://github.com/webfold-ai/apeiron/blob/main/docs/STATE.md) |
| two-layer QGAT/GATv2 correction models (item 120, `experiments/spinor-qgat`) | a separate Cargo workspace on `main`; evaluation pending: no corrected PubMed fit executed | [#27](https://github.com/webfold-ai/omnigenous/pull/27) |

**Build, from a clean clone at `543f4a76` on the build box** (rustc 1.96.0, offline; receipt:
[`clean-clone-main-543f4a76.log`](bench/results/clean-clone-main-543f4a76.log), 9 December 2026):

- `cargo check -p peregrine`, `-p peregrine --features gpu`, `-p webtrainer-core`, `-p webtrainer-curate`: exit 0.
- `cargo test -p peregrine --lib`: 228 passed, 1 failed, 3 ignored. The failure is
  `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`, on the
  modelfold side; it failed at `88a1484e` too.
- `cargo check --workspace --locked`: exit 101, the committed `Cargo.lock` is out of date with the manifests.
- `cargo check --workspace`: exit 101; the recorded failure is `torch-sys`'s custom build command,
  which needs a libtorch install the box does not have.

At this head (`bea91553`, [#60](https://github.com/webfold-ai/omnigenous/pull/60)), with its
evidence's flags (`RUSTFLAGS=-C target-cpu=x86-64-v3`, offline): `cargo fmt --all -- --check` and
`cargo clippy -p peregrine --all-targets -D warnings` exit 0 with and without the `gpu` feature;
`cargo test -p peregrine --lib` gives 231 passed, 1 failed, 3 ignored — 232 passed, 1 failed,
6 ignored with `--features gpu`, run serially; the failure is the same countlm test (evidence:
[#60](https://github.com/webfold-ai/omnigenous/pull/60)'s description).

## What Qwen4-35B-A3B does on our stack (our runs, no llama.cpp)

The serving path for the model is on `main` as of 9 December 2026. The model is the 36 GB
UD-Q4_K_XL pair. Every number is from a receipt under
[`bench/results/qwen4-35b-a3b/`](bench/results/qwen4-35b-a3b/), taken on 7-8 December builds of
the branches that merged into `main`; no model was run at `543f4a76` itself, and the desktop that
produced the NVMe rows has been unreachable since about 00:00 +1100 on 9 December.

| machine | where the experts are | generation | resident | receipt |
|---|---|---:|---:|---|
| build box: 8 cores, 71 GB RAM, CPU only | all in RAM, from their own Q4_K bytes | 5.7 to 6.4 tok/s over four prompts | 23.17 GiB | [`box-fourprompts-native.log`](bench/results/qwen4-35b-a3b/box-fourprompts-native.log) |
| build box, same | all in RAM, dequantised to f16 | 1.1 to 1.6 tok/s | 37.08 GiB | [`box-fourprompts-dequant.log`](bench/results/qwen4-35b-a3b/box-fourprompts-dequant.log) |
| desktop: Ryzen 9 9950X3D, 14.9 GB RAM, RTX 3060 12 GB, NVMe | on NVMe, 2 GiB cached in RAM; GPU pool off | 2.6 to 2.9 tok/s, 256 tokens, four prompts; about 800 expert reads a second from NVMe | 5.2 GiB | [`desktop/SUMMARY.md`](bench/results/qwen4-35b-a3b/desktop/SUMMARY.md) |
| desktop, GPU hot-expert pool on, 7 to 8 GiB of device memory | on NVMe, 2 GiB cached in RAM; 37 % of routed uses served from the pool | 1.5 to 1.6 tok/s | | same receipt |

- The four prompts: "What is the capital of France?" answers Paris; "def add(a, b):" answers
  `return a + b` and goes on to `subtract` and `multiply`; "Johann Sebastian Bach was born in"
  answers 1685 in Eisenach; the bare "The capital of France is" continues " Paris." and then a
  non-sequitur about Lyon. The receipts carry the full text.
- The per-layer embedding table (11.5 GB, the second file) stays file-backed and is never
  resident.
- With the experts on NVMe, decode is bound by the drive: about 290 of the 320 experts each token
  needs are not cached, about 540 MB a token. Eight parallel reads hold about 1.6 GB/s and took
  this machine from 1.9 to 2.4 tok/s to 2.6 to 2.9.
- The route trace says what a cache buys (desktop, 8 December,
  [#42](https://github.com/webfold-ai/omnigenous/pull/42)): at 26 experts a layer a per-layer LRU
  misses 243 MB a token against a drive that reads at 1.6 GB/s; the layer-ahead predictor takes
  demand misses to within a few percent of Belady's optimum, and in the decode path
  ([#43](https://github.com/webfold-ai/omnigenous/pull/43)) it cut demand misses by a third on the
  same desktop while decode moved 3.2 to 3.3 tok/s.
- The device chain on the build box is measured on a 4-trunk-layer fixture at the real shapes,
  not the model ([its receipt](serving/peregrine/bench/results/qwen4-35b-a3b/box-gpu-profile/README.md)):
  the shared expert rides the pool's batches
  ([#57](https://github.com/webfold-ai/omnigenous/pull/57)) and a token goes from 121 submits to
  81 on the 40-layer path; the native Q6_K device face is on this head
  ([#60](https://github.com/webfold-ai/omnigenous/pull/60)); #57's 35.0 tok/s is a projection from
  that fixture, not a measurement of the model.
- The GPU pool on the desktop lost as it stood there on 8 December: 1.5 to 1.6 tok/s with it on.
  About 63 % of the experts it tried to place were refused for the device — those rows were
  measured without the native Q6_K device face, which this head holds through
  [#60](https://github.com/webfold-ai/omnigenous/pull/60) — and each hit paid a longer chain than
  a warm read from NVMe. The grid, the reasons and what a profiled placement could reach are in
  `docs/STATE.md`.
- Against llama.cpp on the same machine there is no receipt yet. llama.cpp is the baseline this
  stack is measured against, never its inference path.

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
