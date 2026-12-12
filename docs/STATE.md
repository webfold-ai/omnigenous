# State of the repository, 9 December 2026

What exists, where it is, what was run and where, and what was not run. `main` is at `543f4a76`.
Every number links to a receipt in this repository or to the description of the pull request that
holds it.

## How to read this page

- "Our run" means measured by us, on the named machine, at the named commit.
- Hosted CI has not run on the branches named here: the account has no CI minutes. The gates run
  on the build box (Linux, x86-64, 8 cores, 71 GB RAM) and their output is in the pull requests
  and in [`bench/results/clean-clone-main-543f4a76.log`](../bench/results/clean-clone-main-543f4a76.log).
- A branch named without an owner is in this repository. `apeiron <branch>` is in
  [webfold-ai/apeiron](https://github.com/webfold-ai/apeiron).

## 1. What landed on `main` on 9 December 2026

Between 00:17:52 and 00:20:57 UTC on 9 December 2026 the account yokoszn merged into `main`
(`main`'s commit list and the pull requests, read 9 December 2026):

| merge | what it brought | where the description is |
|---|---|---|
| `b5b4e036` | [#57](https://github.com/webfold-ai/omnigenous/pull/57), the Qwen4 serving mainline: 47 commits, `peewee/vram-pool` through `peewee/shared-batch`, merged into `peewee/gpu-fold-2` at 00:17:52 | [#57](https://github.com/webfold-ai/omnigenous/pull/57) |
| `039bdac2` | `peewee/gpu-fold-2` merged into `main` directly, no pull request, at 00:18:19 | the merge commit |
| `1d99e7fe` | [#42](https://github.com/webfold-ai/omnigenous/pull/42): the route trace logger, the cache simulator, the layer-ahead predictor and the queue probe, at 00:19:03 | [#42](https://github.com/webfold-ai/omnigenous/pull/42) |
| `75b068e7` | [#43](https://github.com/webfold-ai/omnigenous/pull/43): the layer-ahead expert predictor in the decode path (`SERVEFOLD_ROUTE_HEADS`), at 00:19:09 | [#43](https://github.com/webfold-ai/omnigenous/pull/43) |
| `d03603ad` | [#52](https://github.com/webfold-ai/omnigenous/pull/52): the native rows served through apeiron's bounded-error row family; the apeiron pin moves from `c4632984` to `23b133b`, at 00:19:14 | [#52](https://github.com/webfold-ai/omnigenous/pull/52) |
| `543f4a76` | [#27](https://github.com/webfold-ai/omnigenous/pull/27): the native two-layer QGAT/GATv2 correction models of item 120, in `experiments/spinor-qgat`, at 00:20:57 | [#27](https://github.com/webfold-ai/omnigenous/pull/27) |
| after these | [#60](https://github.com/webfold-ai/omnigenous/pull/60), open: `peewee/main-all` brings the four serving slices the mainline had left off back onto `main`, from `peewee/serve-all` `eabbd715` — the merge `121a9d7d` (no textual conflict; `main`'s `Cargo.lock` kept) and `bea91553` (clippy fixes and `required-features = ["gpu"]` on three examples). This page is written on that head | [#60](https://github.com/webfold-ai/omnigenous/pull/60) |

## 2. Training half, on `main`

| crate | what it is | evidence |
|---|---|---|
| `webtrainer-core` | exact-integer accumulation of gradients and curvature, quantisation, mergeable `GramShard` shards of a syrk accumulator, a client for an iotaDB ledger | unit tests in the crate; no end-to-end training run has been made |
| `webtrainer-curate`, `webtrainer-estimator`, `webtrainer-harness` | curation, the training-time estimator, the harness that prices a run | [#26](https://github.com/webfold-ai/omnigenous/pull/26) records `cargo check` exit 0 and 12 tests for `webtrainer-curate` |
| `experiments/spinor-qgat` | an independent Cargo workspace holding the item-120 models: the corrective native two-layer full-graph QGAT/GATv2 (hidden per-head channels, complete second-hop VJPs, replayable dropout, AdamW/cosine) beside the superseded one-layer pilot | [#27](https://github.com/webfold-ai/omnigenous/pull/27): whole-model logits, loss, all-parameter and input gradients and one AdamW update match an independent PennyLane/PyG reference in f64 (largest QGAT gradient error `4.44e-16`), 14 native Rust tests pass; **the PubMed study is paused: no corrected PubMed fit has been executed** |

Cost and energy accounting: `cost-estimate`, `energy-meter`, `energy-sched`, `placement`,
`compute-catalog`, `llm-perf-model`, `zeus-opt`. Their figures in `docs/` are model outputs unless
a document names the machine it measured.

## 3. Serving, `serving/peregrine`

### On `main`

The crate builds from a clean clone: on the build box (rustc 1.96.0, offline, 9 December 2026)
`cargo test -p peregrine --lib` compiles it and gives **228 passed, 1 failed, 3 ignored**
(receipt: [`clean-clone-main-543f4a76.log`](../bench/results/clean-clone-main-543f4a76.log)). The
failure is `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`, on the
modelfold side; it failed at `88a1484e` and on the serving branches since.
`cargo check -p peregrine`, `-p peregrine --features gpu`, `-p webtrainer-core` and
`-p webtrainer-curate` each exit 0. Same receipt.

At this head (`bea91553`), with the flags of [#60](https://github.com/webfold-ai/omnigenous/pull/60)'s
evidence (`RUSTFLAGS=-C target-cpu=x86-64-v3`, offline): `cargo fmt --all -- --check` and
`cargo clippy -p peregrine --all-targets -D warnings` exit 0 with and without the `gpu` feature;
`cargo test -p peregrine --lib` gives **231 passed, 1 failed, 3 ignored** — 232 passed, 1 failed,
6 ignored with `--features gpu`, run serially. The failure is the same countlm test; the three
tests over the clean clone's 228 are the lazy-tier pin test and two AVX2 timing tests the
target-cpu flag compiles in. On the box's RTX 3060: 7 `qwen4_device_tests` pass (7 again under
`SERVEFOLD_GPU_ONLY=1`); the `qwen4_device_tests vram_pool q6k` group with `--include-ignored`
gives 22 passed and `tiers` gives 32 passed. Evidence:
[#60](https://github.com/webfold-ai/omnigenous/pull/60)'s description.

The whole workspace still does not check from a clean clone. `cargo check --workspace --locked`
exits 101: the committed `Cargo.lock` is out of date with the manifests. `cargo check --workspace`
exits 101: the recorded failure is `torch-sys`'s custom build command, which needs a libtorch
install the box does not have. Same receipt.

What `main` serves: the Qwen4-35B-A3B loader and forward (arch `qwen4exp`; 30 gated DeltaNet
blocks and 10 attention blocks, hyper-connections, the indexer, per-layer embeddings, the head;
the MTP draft block skipped), tiered expert residency with a GGUF tier source
(`SERVEFOLD_MOE_TIERS`), the GPU hot-expert pool and its device chain (`SERVEFOLD_VRAM_POOL`,
feature `gpu`), the route trace (`SERVEFOLD_ROUTE_TRACE_FILE`, one 1,086-byte binary record per
routed use) and the layer-ahead expert prefetch (`SERVEFOLD_ROUTE_HEADS`), and the native rows:
Q5_K, Q6_K, Q8_0 and Q2_K tensors computed from their own block bytes and served through apeiron's
bounded-error `row_dot_fast`, with `SERVEFOLD_ROWS` choosing `fast` (the default where AVX2 is
compiled in) or `exact` (the older exact path). Each piece's evidence is below or in its merged
pull request. At this head it also serves with the native Q6_K device face (the pool admits
native Q6_K experts and gathers a layer's hits), the tier load releasing each GGUF byte's
page-cache copy (`posix_fadvise` `DONTNEED` in `gguf::read_at`), and, on the qwen4 device chain,
`SERVEFOLD_GPU_ONLY=1` releasing the CPU-side copies of the faces only the device reads — the
four slices brought back by [#60](https://github.com/webfold-ai/omnigenous/pull/60).

### The 9-11 December serving line, landing on `main` (12 December 2026)

Six branches merged only into each other over 9-11 December — five serving slices and the
segment-accuracy example — land on `main` through one branch, `peewee/land-serving`, cut from
`main` `3fa594d7` (merge commits `a01d6ed1` and `8b3ba9f9`, owner identity, each carrying the
item line; the pull request to `main` is opened from it):

| branch | pull request | the slice in one sentence |
|---|---|---|
| `peewee/seam-prefetch` `007a928b` | [#63](https://github.com/webfold-ai/omnigenous/pull/63) | the next layer's reads are issued from the seam, and the misses compute their swiglu on the fetch threads |
| `peewee/joint-placement` `877f86f5` | [#64](https://github.com/webfold-ai/omnigenous/pull/64) | the pool's static placement runs once per layer, and tier 1 holds the ranks the pool does not |
| `peewee/cut-bind` `7ea88793` | [#66](https://github.com/webfold-ai/omnigenous/pull/66) | the indexer's cut scan binds its own six storage buffers, and the branch pick above the crossover is fixed with an under-bind guard |
| `peewee/prefill-head-last` `45905b65` | [#68](https://github.com/webfold-ai/omnigenous/pull/68) | the prefill asks the device chain for the head at the LAST prompt row only — exact where no interior reader is armed (`SERVEFOLD_PREFILL_HEAD_LAST=0` restores it) |
| `peewee/pool-after-release` `5fb6c02b` | [#73](https://github.com/webfold-ai/omnigenous/pull/73) | the GPU-only release keeps the shared pair's served face, so the pool's ride serves the first routed request instead of panicking |
| `peewee/device-segments` `76dbd009` | [#67](https://github.com/webfold-ai/omnigenous/pull/67) | the segment-accuracy example: per-segment device-vs-CPU diet on the box fixture, anchored to the served chain |

Three content conflicts against `main`'s #69 (the tiered fold-profile capture and the parallel
fetch's `read_slice` clamp) resolved keeping both sides' behaviour and both sides' tests; the
table is in [`bench/results/qwen4-35b-a3b/box-gpu-profile/README.md`](../bench/results/qwen4-35b-a3b/box-gpu-profile/README.md),
"The landing on `main`". Five further commits on the branch repair what the landing exposed:
the segacc walk's call to `step_qwen4`'s post-head-last signature (`98feb866`); `fold_profile_tests`
gated exactly like its sibling — on `main` that module does not compile under `--features gpu`,
which blocked clippy `--all-targets` and the whole gpu test build there (`878e2f69`); the stack's
own unused-mut lint the same unblocking exposed (`6bdbc335`); and two test-only state resets —
the profiled placement's memoized tally table and the process route tally — after which one
test's left-behind state no longer plans another test's model in the serialized suite
(`4129e081`, `4ba95103`). None of the five touches a served code path (the first is the
example's own call site; the rest are `#[cfg(test)]` or receipt files).

Finding carried from the parked gpu-prefill work (its brief's RESULT header, 11 December): the
per-layer embeddings chain one prompt row to the row before it — row r's layer 0 reads row r−1's
post-mix vectors at layers 37, 34 and 31 (40 layers, kernel 4, ngram 3) — so rows are serial
with a nine-layer skew, and NO batched or layer-major prefill schedule is exact.

Gate, on the build box (12 December 2026, private targets, `RUSTFLAGS="-C target-cpu=x86-64-v3"`,
`--offline`, `--test-threads=1`, from `serving/peregrine`): `cargo fmt --check`, `cargo clippy
--lib --features gpu --offline -- -D warnings` and `cargo check --features gpu --offline` are
clean on `main`, on the stack's tip and on the landing head. Clippy `--all-targets --features gpu`
fails on ALL THREE: on `main` with compile errors (`fold_profile_tests` importing the
gpu-excluded `chunk_prefill_tests::SCHEDULE_LOCK`, and its `Engine` initializer missing the
gpu-gated fields), on the stack's tip with its own `unused mut` (gpu.rs:9315, fixed on the
landing), on the landing head with `main`'s own `useless vec` (fold_prune.rs:720, named, not
fixed). The gpu test suite does not compile on `main` at all (0 tests ran); on the stack's tip
`5fb6c02b` it is 236 passed, 5 failed, 7 ignored; on the landing head it is 248 passed, 1
failed, 7 ignored — the four extra failures of the stack's tip were its own test-only state
leaks (fixed above), and the one remaining failure is
`countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`, the failure
this page already records for a clean clone of `main`. The chain proofs stand on the landing
head: the profile example's 50 logits hashes identical to `peewee/pool-after-release`'s own
runs, pool off and pool on, and the 550-token server A/B is byte-identical at both pool states
("The landing on `main`" in the receipt above).

On the real model (desktop, 12 December 2026; the server built from `ebdf6c23` for that machine,
`qwen4_serve-ebdf6c23`; RTX 3060 12 GB, 14.9 GB of RAM, NVMe; 26 experts a layer in RAM, KV
capacity 49,152; the machine idle, no other build or lane on it):

| lane | prompt | result | prefill | decode | resident, device memory |
|---|---|---|---|---|---|
| pool off | 586 tokens (France; the needle at 550) | France right, the needle found | 2.23 tok/s (262 s) | 316.6 ms for the first token after the prompt | 6.84 GiB, 3,310 MiB |
| pool off | 2,266 tokens (France; the needle at 2,154) | France right, the needle found | 1.44 tok/s (1,569 s) | 581.4 ms for the first token after the prompt; 47 generated tokens in 6.53 s | 6.76 GiB, 3,310 MiB |
| pool on, 6 GiB | France, then the 550 needle | France right; **the server panicked at the 550 request**, `vkAllocateMemory` failing with the card at 12,034 of 12,288 MiB | none | none | 9.84 GiB |

So the device chain is right on the landed head with the pool off, at both lengths. Prefill is
read-bound: 718.97 GiB left the drive in the 2,266-token lane, the RAM tier's hit rate was 0.0
percent (680,726 fetches), and of a 684.8 ms prefill token near position 2,200 the host experts
took 451.8 ms. **The pool does not fit as budgeted**: the weights on the device (3.32 GB), a
6 GiB pool, the KV at this capacity and the faces and staging fill the card before the first
request's working memory is asked for. The budget is not sized against what the card has left,
and the failure is a panic, not a refusal.

### Measurements (our runs, no llama.cpp)

The model is Qwen4-35B-A3B, the 36 GB UD-Q4_K_XL pair (two GGUF files; the second holds the
11.5 GB per-layer embedding table). Receipts are in
[`bench/results/qwen4-35b-a3b/`](../bench/results/qwen4-35b-a3b/). Every run below is of a
7-8 December build of a branch that merged into `main`; no model was run at `543f4a76` itself,
and the desktop that produced the NVMe rows has been unreachable since about 00:00 +1100 on
9 December.

| machine | experts | generation | resident | load | receipt |
|---|---|---:|---:|---:|---|
| build box: 8 cores, 71 GB RAM, CPU only | all in RAM, computed from their own Q4_K bytes | 5.7 to 6.4 tok/s, 32 tokens each, four prompts | 23.17 GiB | 29.7 s | [`box-fourprompts-native.log`](../bench/results/qwen4-35b-a3b/box-fourprompts-native.log) |
| build box | all in RAM, dequantised to f16 | 1.1 to 1.6 tok/s | 37.08 GiB | 150 to 196 s | [`box-fourprompts-dequant.log`](../bench/results/qwen4-35b-a3b/box-fourprompts-dequant.log) |
| desktop: Ryzen 9 9950X3D, 14.9 GB RAM, RTX 3060 12 GB, NVMe | on NVMe; 2 GiB cached in RAM; GPU pool off | 2.8 / 2.7 / 2.9 / 2.6 tok/s, 256 tokens, four prompts; about 795 expert reads a second from NVMe | 5.2 GiB | | [`desktop/SUMMARY.md`](../bench/results/qwen4-35b-a3b/desktop/SUMMARY.md), arm `t2-off` |
| desktop | on NVMe; 2 GiB cached in RAM; GPU pool on | 1.6 / 1.6 / 1.6 / 1.5 tok/s; 36.9 % of routed uses served from the pool; 7.2 to 7.9 GiB of device memory | | | same receipt, arm `t2-on` |
| desktop | on NVMe; 4 GiB cached in RAM; GPU pool off | 2.7 / 1.8 / 2.3 / 2.6 tok/s; about 660 reads a second | | | same receipt, arm `t4-off` |
| desktop | on NVMe; 4 GiB cached in RAM; GPU pool on | 1.5 / 1.5 / 1.5 / 1.6 tok/s; about 37 % served from the pool | up to 10.5 GiB | | same receipt, arm `t4-on` |
| desktop | on NVMe; 2 GiB cached in RAM; GPU pool on; 1024 tokens, one prompt | 1.7 tok/s; 39.1 % served from the pool at the end; 9.3 GiB of device memory | | | same receipt, arm `long` |

What the four prompts gave, native rows, on the build box:

| prompt | continuation (32 tokens) |
|---|---|
| What is the capital of France? | The capital of France is Paris. It serves as the country's primary political, cultural, and economic center and is one of the most prominent cities in Europe |
| def add(a, b): | return a + b; then `def subtract(a, b): return a - b` and `def multiply(a, b): return a * b` |
| Johann Sebastian Bach was born in | 1685 in Eisenach, Germany, into a large musical family. What was the significance of this family background for his musical development, and how |
| The capital of France is | Paris. The capital of France is not Lyon. Therefore, Paris is not Lyon. (a non-sequitur after the answer) |

### The device chain on the build box (a 4-trunk-layer fixture, not the model)

The GPU work that merged is measured against a fixture at the real shapes (hidden 2048, dff 512,
256 experts, vocab 248320) on the box's RTX 3060 — **not the 35B model and not the desktop**; the
receipt states this in its first lines
([`box-gpu-profile/README.md`](../serving/peregrine/bench/results/qwen4-35b-a3b/box-gpu-profile/README.md)).
Its sections carry, one fix at a time: the per-segment profile, the seam count and floor (121
submits and about 6.26 MiB of read-back a token at 40 layers; the submit-and-drain floor 56.7
microseconds), the mixer read-back reduced to one row, fold 2 (the shared expert's gate/up and the
attention qkv folded into their consumers), and the shared expert riding the pool's batches
([#57](https://github.com/webfold-ai/omnigenous/pull/57)): on the 40-layer path a token goes from
121 submits to 81, and the fixture's FFN segment goes 3.9 to 0.0 ms at position 550. At this head
the chain runs with the native Q6_K device face ([#60](https://github.com/webfold-ai/omnigenous/pull/60)):
its device tests pass on the box's card (the counts are in section 3's first part). The accuracy
line holds throughout (worst maxabs 3.658e-4, worst relative 9.053e-3, inside the 5 percent
bound; [#57](https://github.com/webfold-ai/omnigenous/pull/57)). The 35.0 tok/s of
[#57](https://github.com/webfold-ai/omnigenous/pull/57) is a **projection** from that fixture, not
a measurement of the model.

### The route trace and the layer-ahead prefetch (desktop, 8 December 2026)

One chat prompt, 1,405 tokens, 449,600 routed uses traced on the real model
([#42](https://github.com/webfold-ai/omnigenous/pull/42); tables and commands in
[`tools/route-sim/REAL-TRACE.md`](../tools/route-sim/REAL-TRACE.md)): a per-layer LRU of 26
experts a layer misses 243 MB a token against a drive that reads at 1.6 GB/s (a 6.6 tok/s
ceiling), 64 experts miss 102 MB, 120 miss 36 MB; Belady's optimum hits 78.2 / 91.9 / 97.0
percent at those sizes. A ridge head on a layer's 256 router logits recalls 59.8 percent of the
next layer's eight picks at top 8. In the server ([#43](https://github.com/webfold-ai/omnigenous/pull/43),
same desktop): decode 3.2 to 3.3 tok/s, demand misses 91.9 to 59.5 a token for 108.5 reads issued
ahead, the exported heads recalling 71.8 percent at top 8 on 474 held-out tokens. The heads are
fitted on chat traces only
([#43](https://github.com/webfold-ai/omnigenous/pull/43)). The simulator's tests: 23 passed
([#42](https://github.com/webfold-ai/omnigenous/pull/42)).

### The native rows (build box, 8 December 2026)

Through the real dispatch, one Q5_K down row per 1024 weights: 246.76 ns exact against 85.74 ns
through `row_dot_fast` — 2.7 times
([#52](https://github.com/webfold-ai/omnigenous/pull/52), receipt
[`cpu-expert-matvec/README.md`](../serving/peregrine/bench/results/cpu-expert-matvec/README.md)).
A layer's 8 experts: 2.859 ms exact, 1.539 ms fast. The checksum sits at 2.550e-3 against a bound
of 4.050e-2, and with `SERVEFOLD_ROWS=exact` the result is bit-identical to the old path
([#52](https://github.com/webfold-ai/omnigenous/pull/52)).

### Limits, stated plainly

- No model was run, no benchmark and no device run at `543f4a76` itself: the fresh receipt of this
  page is the clean-clone check and test; every serving number above is from a 7-8 December receipt.
- The GPU fixture numbers are the 4-trunk-layer fixture's; the 35.0 tok/s is a projection. No
  tok/s figure for the model on the GPU device chain exists.
- The desktop receipts stop on 8 December (the grid, the route-trace runs, the prefetch A/B); the
  desktop has been unreachable since about 00:00 +1100 on 9 December, so those rows are the latest
  of their kind.
- With the experts on NVMe, decode is bound by the drive: about 290 of the 320 experts each token
  routes to are not cached, about 540 MB a token (desktop, 8 December).
- The GPU pool on the desktop still lost as it stood there: 1.5 to 1.6 tok/s with it on against
  2.6 to 2.9 off, and about 63 percent of placement attempts were refused for the device — those
  rows were measured **without** the native Q6_K device face, which is on this head through
  [#60](https://github.com/webfold-ai/omnigenous/pull/60); no desktop number exists with the face
  in. On the desktop each hit also paid a submit-and-readback chain of about 2 to 3 ms against
  about 1 ms for a warm read from NVMe.
- The pool's eight 8 KiB read-backs a layer are still summed on the host on `main`; the one-row
  reduce is on `peewee/pool-reduce` (section 5).
- The integer kernels quantise activations to 8 bits. On the bare France prompt the Paris logit
  is 17.16 on native rows against 16.90 on the dequantised path, and the continuation differs
  (the two build-box receipts).
- The Qwen4 decode has no cold or disk-backed form of its state: `fresh_decode_state` says so and
  serves the plain state when a cold read is asked for (the cold forms reach the dense and
  qwen3.5 stacks only). Its GPU form is the device chain, `Gpu4` behind `SERVEFOLD_GPU`. What a
  token of state costs is not one number. The CPU reference (`Qwen4State` over `HybridState`)
  keeps K and V as f64, 8,192 bytes an attention layer, and the indexer's raw key as f64, 1,024:
  92,160 bytes a token over the ten attention layers of the forty. The device chain allocates,
  an attention layer and a token, K as int8 with an f32 scale a head (520 bytes), V as f16
  (1,024), the indexer's raw key as f32 (512) and one pooled key a pool of four (128): 2,184
  bytes, so 21,840 a token by the allocation (`new_qwen4`, `gpu.rs`). Measured on the real model
  on 12 December by the difference between two capacities: 3,310 MiB of video memory in use at
  the capacity 49,152 against 2,450 at 8,192, which is 22,015 bytes a token. (An earlier line
  here, "the dense int8 KV, 41,600 bytes a token", counted all forty layers at one byte a value,
  and is withdrawn.)
- There is no receipt of a run against llama.cpp on the same machine. llama.cpp is the baseline,
  never the inference path.
- The queue-depth probe of [#42](https://github.com/webfold-ai/omnigenous/pull/42)
  (`examples/nvme_queue.rs`, on `main`) has not been run, by that description.

## 4. Kernels and proofs, in apeiron

The row kernels, the planner and the codebook are in
[webfold-ai/apeiron](https://github.com/webfold-ai/apeiron); their state is the first section of
its [`docs/STATE.md`](https://github.com/webfold-ai/apeiron/blob/main/docs/STATE.md). This
repository pins apeiron at `23b133b5` (`serving/peregrine/Cargo.toml`): apeiron
[#58](https://github.com/webfold-ai/apeiron/pull/58), the bounded-error AVX2 row family beside
the exact plan, which apeiron merged into its `peewee/q5k-export` branch on 9 December 2026 at
00:02 UTC. **The pin is not on apeiron's `main`** (`85f0c38c`, compared 12 December 2026): that
lineage, the fast rows of Q8_0, Q2_K, Q5_K and Q6_K and the native row facade, was merged only
into `peewee/q5k-export` (apeiron #58 and #60). It is landing as apeiron
[#73](https://github.com/webfold-ai/apeiron/pull/73) (`peewee/land-q5k`, 12 December: the box gate
clean against `main`, 858 library tests against 838); after that merges the pin here moves to an
apeiron `main` commit, and the proof artefact is regenerated with the Lean corpus of apeiron #64
carried onto it, because the landing changes the definitions the artefact holds. On 12 December
apeiron's `main` holds every other pull request of this line and the regenerated artefact of its
#71.

## 5. On branches, not merged into `main`

| branch, head | what it holds | evidence |
|---|---|---|
| `peewee/pool-reduce`, `a8a98649` | the expert pool's eight 8 KiB read-backs a layer become one 8 KiB row: the misses' CPU rows and the hits' device rows meet in one buffer, one reduce dispatch, one read-back; the 49-step hash stays bit-identical and the accuracy line carries | the "pool reduce" section of the receipt on that branch ([`box-gpu-profile/README.md` at `a8a98649`](https://github.com/webfold-ai/omnigenous/blob/a8a98649/serving/peregrine/bench/results/qwen4-35b-a3b/box-gpu-profile/README.md)). No pull request exists from the branch, and it is not merged into `main` (diverged: ahead 2, behind 40; checked 9 December 2026) |
| `peewee/serve-all`, `eabbd715` | the GPU lines merged onto one head on the build box; its four slices are on `main` since [#60](https://github.com/webfold-ai/omnigenous/pull/60) merged on 9 December, and so on this head | the branch has no pull request of its own (checked 12 December 2026) |

## 6. What is not done

- No model was run at `543f4a76` or at `main`'s own head `3fa594d7`: for those the fresh receipt
  is the clean-clone check and test only (section 3), and
  [#60](https://github.com/webfold-ai/omnigenous/pull/60)'s description states no model was run on
  its head either. The landing head `ebdf6c23` ran on the real model (the table above).
- The whole workspace does not check from a clean clone: `--locked` exits 101 on the stale
  `Cargo.lock`, unlocked exits 101 on `torch-sys` (the fresh receipt).
- The 35.0 tok/s of the device chain is a projection from the 4-layer fixture
  ([#57](https://github.com/webfold-ai/omnigenous/pull/57)), not a measurement of the model. The
  model's own numbers with the pool off are in the table above: prefill 1.4 to 2.2 tok/s, and
  316 to 581 ms for the first token after the prompt.
- `peewee/pool-reduce` (`a8a98649`) has no pull request and is not merged (checked 9 December
  2026): the pool's read-back is still eight rows a layer on `main`.
- The apeiron pin `23b133b5` is not on apeiron's `main` (`85f0c38c`) until apeiron
  [#73](https://github.com/webfold-ai/apeiron/pull/73) merges. The proof artefact is stale on that
  branch by construction, and its regeneration (about 75 minutes, 25 to 28 GB of memory) has not
  run: the build box had 11 GB available on 12 December.
- The Qwen4 decode has no cold or disk-backed form of its state
  ([#41](https://github.com/webfold-ai/omnigenous/pull/41), `peewee/cold-hc`, was closed unmerged);
  its GPU form is the device chain of section 3.
- The expert pool does not fit on the 12 GB card at a 6 GiB budget with the KV capacity at
  49,152: the server panics on the request after the pool arms (section 3). No measurement of
  the pool on the real model exists beyond one correct France answer.
- No receipt of a run against llama.cpp exists; llama.cpp is the baseline, never the inference path.
- The queue-depth probe (`examples/nvme_queue.rs`) has not been run; the route heads are fitted on
  chat traces only and the 64-experts-a-layer desktop rows were never obtained
  ([#42](https://github.com/webfold-ai/omnigenous/pull/42),
  [#43](https://github.com/webfold-ai/omnigenous/pull/43)).
- No corrected PubMed fit of the item-120 models has been executed
  ([#27](https://github.com/webfold-ai/omnigenous/pull/27)).
- Open pull requests: the landing, [#76](https://github.com/webfold-ai/omnigenous/pull/76) (which
  closes #67, #68 and #73 when it merges), and
  [#58](https://github.com/webfold-ai/omnigenous/pull/58) (dependabot: torch 2.7.1+cpu to
  2.12.1+cpu in `experiments/spinor-qgat/controls`).

## 7. Reproduce a receipt

The checks: on the build box, from a clean clone at the head named above:

```sh
cargo check -p peregrine
cargo test -p peregrine --lib
```

Those commands ran in that order on the box on 9 December 2026
([`clean-clone-main-543f4a76.log`](../bench/results/clean-clone-main-543f4a76.log)); the machine
has no libtorch and no fontconfig's pkg-config, and the rest of the workspace does not check
there, as the log shows.

A model run, CPU tier, as the merged mainline serves it:

```sh
/usr/bin/time -v cargo run --release -p peregrine --example generate -- \
  /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf "What is the capital of France?"
```

The example decodes 32 tokens (`SERVEFOLD_GEN_TOKENS` overrides that) and prints the text, the
prompt and generation speed, and what is resident. The desktop rows come from the scripts beside
the receipts in `bench/results/qwen4-35b-a3b/`; the device-chain rows come from the fixture and
example named in [`box-gpu-profile/README.md`](../serving/peregrine/bench/results/qwen4-35b-a3b/box-gpu-profile/README.md).
