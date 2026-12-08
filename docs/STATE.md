# State of the repository, 8 December 2026

What exists, where it is, what was run and where, and what was not run. `main` is at `88a1484e`.
Every number links to a receipt in this repository or to the description of the pull request that
holds it.

## How to read this page

- "Our run" means measured by us, on the named machine, at the named commit.
- Hosted CI has not run on the branches named here: the account has no CI minutes. The gates run
  on the build box (Linux, x86-64, 8 cores, 71 GB RAM) and their output is in the pull requests.
- A branch named without an owner is in this repository. `apeiron <branch>` is in
  [webfold-ai/apeiron](https://github.com/webfold-ai/apeiron).

## 1. Training half, on `main`

| crate | what it is | evidence |
|---|---|---|
| `webtrainer-core` | exact-integer accumulation of gradients and curvature, quantisation, mergeable `GramShard` shards of a syrk accumulator, a client for an iotaDB ledger | unit tests in the crate; no end-to-end training run has been made |
| `webtrainer-curate`, `webtrainer-estimator`, `webtrainer-harness` | curation, the training-time estimator, the harness that prices a run | [#26](https://github.com/webfold-ai/omnigenous/pull/26) records `cargo check` exit 0 and 12 tests for `webtrainer-curate` |

Cost and energy accounting: `cost-estimate`, `energy-meter`, `energy-sched`, `placement`,
`compute-catalog`, `llm-perf-model`, `zeus-opt`. Their figures in `docs/` are model outputs unless
a document names the machine it measured.

## 2. Serving, `serving/peregrine`

### On `main`

`main` at `b689499d` holds the Qwen4-35B-A3B line, #33 and #34, merged on 8 December 2026. From a
clean clone on the build box (receipt: [`clean-clone-main-b689499d.log`](../bench/results/clean-clone-main-b689499d.log);
the earlier one at `88a1484e` beside it): `cargo check -p peregrine`, `-p peregrine --features gpu`
and `-p webtrainer-core` exit 0; `cargo test -p peregrine --lib` gives 210 passed, 1 failed, 3
ignored, the failure being `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`
on the modelfold side. The three prefill exactness tests that failed at `88a1484e` pass.

The whole workspace does not check from a clean clone: `cargo check --workspace --locked` exits
101 at the build script of `torch-sys`, which needs a libtorch install; three members pull it in
(`expand-distro`, `peregrine-decentralized-testing`, `peregrine-sidecar`). At `88a1484e`, with
them excluded, `yeslogic-fontconfig-sys` needed fontconfig's pkg-config and `shared/eval` did not
compile without its `legacy-hf` feature. Neither was retried with those present.

### On branches: Qwen4-35B-A3B from the file's own bytes

#33 and #34 were merged into `main` on 8 December 2026 (the first four rows are on `main`); the
GPU pool and the server example are in #37 and #38.

| piece | branch, head | pull request | evidence |
|---|---|---|---|
| apeiron's wave-1 kernels wired in: the tier planner, the codebook carrier, chunked prefill, tiered expert residency with a GGUF tier source and an expert cache (128-token half-life) | `peewee/wire-planner`, `ccd2a22f` | #33, merged | the kernel tests are in apeiron #46; the wiring is exercised by the rows below |
| the Qwen4-35B-A3B loader and forward: 30 gated DeltaNet blocks and 10 attention blocks, hyper-connections, the indexer, per-layer embeddings, the head; the pre-tokenizer | `peewee/qwen4-real`, `6bff6eb4` | in #34 | four prompts through `generate`, dequantised experts: [`box-fourprompts-dequant.log`](../bench/results/qwen4-35b-a3b/box-fourprompts-dequant.log) |
| the serving path repaired (the shared expert's gate was read as absent on row-chart weights) and face dispatch (an unservable weight is refused by name instead of indexed) | `peewee/face-dispatch`, `b5c1e904` | in #34 | a regression test that fails before and passes after |
| native rows: Q8_0, Q4_K, Q5_K and Q6_K tensors computed from their own block bytes through apeiron's row kernels (`apeiron::engine::chart_native`, apeiron `peewee/q5k-export` `c4632984`, pinned in `serving/peregrine/Cargo.toml`) | `peewee/native-faces`, `d71a9fba` | #34, merged | four prompts through `generate`, native rows: [`box-fourprompts-native.log`](../bench/results/qwen4-35b-a3b/box-fourprompts-native.log); the native-rows exactness test |
| the GPU hot-expert pool (Vulkan), parallel fetch of a layer's disk misses, the per-run route tally and its oracle coverage (`examples/route_oracle.rs`) | `peewee/vram-pool`, `45fdffbc` | [#37](https://github.com/webfold-ai/omnigenous/pull/37) | the desktop rows below |
| an OpenAI-shaped HTTP server example, `qwen4_serve` (from `twn-lloyd/qwen4-serve-real` `7fa79c6b`), the speed slice above merged in, a clean exit | `peewee/serve-desktop`, `d0d10339` | [#38](https://github.com/webfold-ai/omnigenous/pull/38), stacked on #37 | on the build box with the 36 GB model: `cargo fmt --all -- --check`, `cargo clippy -p peregrine --all-targets --features gpu -- -D warnings` and the release build of the example exit 0. On the desktop, 30 minutes of requests: [`server/SUMMARY.md`](../bench/results/qwen4-35b-a3b/server/SUMMARY.md), with the start recipe |

### Measurements (our runs, no llama.cpp)

The model is Qwen4-35B-A3B, the 36 GB UD-Q4_K_XL pair (two GGUF files; the second holds the
11.5 GB per-layer embedding table). Receipts are in [`bench/results/qwen4-35b-a3b/`](../bench/results/qwen4-35b-a3b/).

| machine | experts | generation | resident | load | receipt |
|---|---|---:|---:|---:|---|
| build box: 8 cores, 71 GB RAM, CPU only | all in RAM, computed from their own Q4_K bytes | 5.7 to 6.4 tok/s, 32 tokens each, four prompts | 23.17 GiB | 29.7 s | [`box-fourprompts-native.log`](../bench/results/qwen4-35b-a3b/box-fourprompts-native.log) |
| build box | all in RAM, dequantised to f16 | 1.1 to 1.6 tok/s | 37.08 GiB | 150 to 196 s | [`box-fourprompts-dequant.log`](../bench/results/qwen4-35b-a3b/box-fourprompts-dequant.log) |
| desktop: Ryzen 9 9950X3D, 14.9 GB RAM, RTX 3060 12 GB, NVMe | on NVMe; 2 GiB cached in RAM; GPU pool off | 2.8 / 2.7 / 2.9 / 2.6 tok/s, 256 tokens, four prompts; about 795 expert reads a second from NVMe | 5.2 GiB | [`desktop/SUMMARY.md`](../bench/results/qwen4-35b-a3b/desktop/SUMMARY.md), arm `t2-off` |
| desktop | on NVMe; 2 GiB cached in RAM; GPU pool on | 1.6 / 1.6 / 1.6 / 1.5 tok/s; 36.9 % of routed uses served from the pool; 7.2 to 7.9 GiB of device memory | | same receipt, arm `t2-on` |
| desktop | on NVMe; 4 GiB cached in RAM; GPU pool off | 2.7 / 1.8 / 2.3 / 2.6 tok/s; about 660 reads a second | | same receipt, arm `t4-off` |
| desktop | on NVMe; 4 GiB cached in RAM; GPU pool on | 1.5 / 1.5 / 1.5 / 1.6 tok/s; about 37 % served from the pool | up to 10.5 GiB | same receipt, arm `t4-on` |
| desktop | on NVMe; 2 GiB cached in RAM; GPU pool on; 1024 tokens, one prompt | 1.7 tok/s; 39.1 % served from the pool at the end; 9.3 GiB of device memory | | same receipt, arm `long` |
| desktop, the HTTP server (`qwen4_serve`, `/v1/chat/completions`) | on NVMe; 2 GiB cached in RAM; GPU pool off | 2.43 to 2.89 tok/s a request, mean 2.65, over 60 requests of 39 to 48 tokens; none failed | 8.16 to 8.37 GiB steady, 8.39 GiB at peak; swap 0 | 6.8 to 7.2 s | [`server/SUMMARY.md`](../bench/results/qwen4-35b-a3b/server/SUMMARY.md), `server/loop.csv` |

What the four prompts gave, native rows, on the build box:

| prompt | continuation (32 tokens) |
|---|---|
| What is the capital of France? | The capital of France is Paris. It serves as the country's primary political, cultural, and economic center and is one of the most prominent cities in Europe |
| def add(a, b): | return a + b; then `def subtract(a, b): return a - b` and `def multiply(a, b): return a * b` |
| Johann Sebastian Bach was born in | 1685 in Eisenach, Germany, into a large musical family. What was the significance of this family background for his musical development, and how |
| The capital of France is | Paris. The capital of France is not Lyon. Therefore, Paris is not Lyon. (a non-sequitur after the answer) |

### Tests on the serving branches

On the build box, at `peewee/vram-pool` `45fdffbc`: `cargo test --release -p peregrine --lib`
gives 216 passed, 1 failed, 3 ignored; the failure is
`countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`, on the modelfold
side and older than this work. `cargo fmt --all --check` exits 0. `cargo clippy -p peregrine
--all-targets -- -D warnings` exits 0 without the `gpu` feature; with it there are 26 warnings,
none in the files of the pool slice. The run's log is on the build box and not in this repository.

### Limits, stated plainly

- The GPU hot-expert pool, the parallel disk fetch and the HTTP server example are on #37 and #38, not on `main`.
- With the experts on NVMe, decode is bound by the drive: about 290 of the 320 experts each token
  routes to are not cached, about 540 MB a token.
- The GPU pool on `peewee/vram-pool` loses as it stands: 1.5 to 1.6 tok/s with it on, 2.6 to
  2.9 with it off, on the same prompts. About 63 % of the experts it tries to place are refused
  for the device, because the Q6_K down projection has no exact device chart, and each hit pays
  a submit-and-readback chain of about 2 to 3 ms against about 1 ms for a warm read from NVMe.
  From the long run's route tally, a profiled placement of the best 64 experts a layer (about
  5.5 GiB) would cover 82.49 % of routed uses, against the pool's 39 %
  ([`desktop/SUMMARY.md`](../bench/results/qwen4-35b-a3b/desktop/SUMMARY.md)).
- The integer kernels quantise activations to 8 bits. On the bare France prompt the Paris logit
  is 17.16 on native rows against 16.90 on the dequantised path, and the continuation differs.
- There is no receipt of a run against llama.cpp on the same machine. llama.cpp is the baseline,
  never the inference path.
- The Qwen4 decode has no cold, disk-backed or GPU form of its state yet: the dials refuse on that
  stack (`fresh_decode_state`, the `hc > 1` branch) and serve the plain state. Its KV is the dense
  int8 KV, 41,600 bytes a token, 0.17 GB at the default cap of 4096 tokens. The cold decode state
  peregrine has (`DecodeState::HybridCold`, `ColdDecode`) and the KV tier of apeiron #49
  (`SsdKvTier`) reach the dense and the qwen3.5 stacks only. Wiring the hyper-connection state
  into them is the next piece of work.

## 3. Kernels and proofs, in apeiron

The row kernels, the planner and the codebook are in
[webfold-ai/apeiron](https://github.com/webfold-ai/apeiron); their state is the first section of
its README and its `docs/STATE.md`. In short: planner, codebook and chunked DeltaNet laws are
proved in Lean 4 from the extracted Rust (five modules, 137 theorems, on `apeiron
peewee/lean-proofs`); the MoE planner is on apeiron #46 (merged on 8 December 2026) and the SSD cold tier on apeiron #49 (merged into
`peewee/main-primitives`, not into apeiron's `main`).

## 4. Reproduce a receipt

The box runs: on the build box, in a worktree at the head named in the description of #34, with
the model's first file as the path:

```sh
/usr/bin/time -v cargo run --release -p peregrine --example generate -- \
  /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf "What is the capital of France?"
```

The example decodes 32 tokens (`SERVEFOLD_GEN_TOKENS` overrides that) and prints the text, the
prompt and generation speed, and what is resident. The desktop rows come from the scripts beside
the receipts in `bench/results/qwen4-35b-a3b/`.
