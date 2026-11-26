# Upstream apeiron vs the rev we pin: what is actually different

Measured 2026-11-24 against `webfold-ai/apeiron`.

| | |
|---|---|
| what every crate here pins | `85b404b` - "Merge pull request #7 from webfold-ai/yokoszn/port-dense" |
| upstream `origin/main` | `09aa02b` - "Merge pull request #26 from webfold-ai/yokoszn/iotadb-purge-apeiron" |
| distance | **40 commits**, 26 files, **+3,204 / -8** |

**Almost all of it is additive.** The core moved by about sixteen lines: `src/gpu/vulkan.rs` (+12/-1,
a KHR/EXT proc-addr fallback) and one Lean proof file (`Substrate/StationaryPhase/SpinorLoop.lean`,
4 lines). Everything else is documentation, a rename, and benchmarks.

## What the 40 commits contain, by kind

**Naming and documentation (~20).** `sangdb -> iotadb` across files, identifiers, docs and deps
(`6c18171`); "the public names - iotadb, not sangdb; webfold-ai everywhere" (`f624749`); the stack
table and stack pointers; the consumable README with owner attribution; "we operate from Launceston,
Tasmania"; pointers at the Peregrine and fold flagship packages.

**`docs/ATLAS-PATTERN.md` arrives in these 40** (`c32a1e2`, plus two line-citation fixes in
`409fc67`). Our pinned rev predates the document this portfolio operates by - it is cited in
`~/projects/AGENTS.md` and in the overlap index, and the rev we compile against does not contain it.

**Benchmarks and examples (~12).** `examples/` moves to the reproduction package (`87a1407`);
`mlperf_gpu_h2h` gains SSM/Mamba-2, DLRM-DCNv2, R-GAT GNN, LoRA/Wanda and power telemetry
(`d656307`), a like-for-like v6.1 C4 study on Llama 3.1 8B and GPT-OSS 20B (`d907137`), and §8
"bidirectional SGD <-> Monoid <-> SGD round-trip & O(1) poison unlearn" (`b4571cc`); then
`mlperf_a17b_fleet` (`1390ef8`), `mlcommons_universal_atlas` covering all twelve suites and a six-stage
frontier pipeline (`e9120cf`), and `altar1_tasmania_showcase` (`f666cdb`).

**The checkpoint round-trip (6 commits, and this is the one that matters).** `2917327` measures the
PyTorch -> our stack -> PyTorch round-trip on a real checkpoint; `ed7e437` asks whether the model still
runs well after it; `6a1139e` reads **any** PyTorch checkpoint directly and fixes the lift orientation;
`c3a24b7` **"the scaled exact path must not rescale its solution, and the calibration ha…"**;
`fca9f92` the whole model, "and the model is not frozen"; `4e6f816` the receipt: **169 matrices,
493,961,216 parameters, worst error 4.206e-6**.

**`examples/harness_adapter_model.rs`** (523 lines, `a610227`) - "the fold-native harness adapter for a
real readout - **built, NOT evaluated**".

## What that means for the work in this repo

1. **`c3a24b7` is the bug I spent this session rediscovering.** In the MLPerf arm I scaled the Gram by a
   power of two and then multiplied the solution back - wrong, because scaling both sides of a
   homogeneous system leaves the solution alone. Upstream had already fixed exactly that in the
   round-trip path, six commits before the rev we pin. Working from the old pin is why.
2. **`harness_adapter_model.rs` is the adapter I hand-wrote as `mlperf/apeiron_arm`** - and upstream's
   version is marked "built, NOT evaluated", which is the honest state mine is in too. One of the two
   should go; upstream's is the core's own.
3. **`chol_factor` is genuinely new.** `git grep chol_factor origin/main` returns nothing, so the export
   added on `yokoszn/no-bpe-in-core` (`30b8948`) is not duplicate work - it is a candidate upstream PR.
4. **`src/format/bpe.rs` still exists upstream.** Deleting it here is a local decision, not upstream's,
   so it needs either an upstream PR or a stated divergence. A tokenizer inside the core is still the
   tokenizer repo's job, and upstream has not decided that yet.
5. **`src/gpu/simt/{dp4a,gemv,mod,superblock}.rs` still exist upstream**, unchanged in these 40 - so
   modelfold's fork was a fork of those, and replacing it with a re-export is correct and current.
6. **The `sangdb -> iotadb` rename does not touch us**: no `sangdb` reference remains in any
   `Cargo.toml` here.

## The one action this implies

**Bump the pin.** Every crate here points at `85b404b`; upstream is 40 commits ahead, and the atlas
guide, the round-trip fix and the harness adapter all live past it. The bump is a real change (it
carries the `sangdb` rename and the new examples), so it is a PR with the workspace gates, not a
sed - and `yokoszn/no-bpe-in-core` should land first or rebase on it, since that branch is the only
thing here that is not already upstream.

---

# Two remotes, diverged: `sanguinehost/apeiron` vs `webfold-ai/apeiron`

Measured 2026-11-24. There is not one upstream. There are two active remotes with **divergent
histories**, and we pin one of them.

| | |
|---|---|
| merge base | `56b7943` - "lint(tests): as_chunks, assert_eq!/assert_ne!, f64::midpoint, consts before statements" |
| `sanguinehost/apeiron` `main` | `000baf5c` - "Merge remote-tracking branch 'github-ssh/main'" |
| `webfold-ai/apeiron` `main` | `09aa02b0` - "Merge pull request #26 … iotadb-purge-apeiron" |
| commits in sanguine only | **82** |
| commits in webfold only | **73** |
| content diff | **858 files, +78,672 / -145,388** |
| our pin `85b404b` | **in webfold: yes. in sanguine: no.** |

## What each lineage actually carries

**sanguine = the engine.** Its 82 commits are the CPU port's performance line, and they are not in
webfold at all: `engine/nq: fold every activation column inside one weight-row read`;
`engine/nq: assemble the eight-column tile once per column group`; `engine/nq: fold eight activation
columns per pooled weight read`; `nq: fold two activation columns per weight read; default block 8`;
`engine/kern/nq: the activation pack is a column-band dispatch`; `engine/attn: tile the F32 prefill
read with llama.cpp's flash_attn_ext_tiled shape`; `engine/attn: fold the i8 prefill read through the
same 64-position tile`; `engine/step: scale the prefill block with the pool`;
`engine/chart: probe quant_act's per-element cost`. Plus the README/introduction/CONTRIBUTING rewrite
and "agents: write the llama.cpp CPU port mechanism".

**webfold = the naming, the documentation and the benches.** Its 73 commits are `sangdb -> iotadb`,
"the public names", the stack table and pointers, `docs/ATLAS-PATTERN.md`, examples moved to the
reproduction package, the checkpoint round-trip (169 matrices, worst error 4.206e-6),
`harness_adapter_model.rs`, and the MLPerf suite work.

**By directory, what differs is 561 `bench/` files, 109 `src/`, 55 `tests/`, 30 `proof/`, 29 `tools/`,
14 `examples/`, 12 `book/`, 9 `demo/`** - sanguine is the larger tree; webfold carries 145,388 fewer
lines.

## What this means, stated plainly

1. **The engine we compile against is the lineage without the engine optimisation.** The `nq`
   column-folding, the tiled prefill attention and the block scaling are all in the *other* remote,
   past a merge base our pin does not include.
2. **That is the real explanation for "the core already has it"** - not just staleness against one
   remote, but two lineages that each hold work the other lacks. Fixing the pin only fixes half of it.
3. **The decision this forces** (and it is a portfolio decision, not this repo's): which lineage is
   upstream. If it is sanguine, the naming/atlas/round-trip work needs to be carried across the merge
   base to it; if it is webfold, the engine work does. Both directions are a merge, not a bump.

## The measure so this is never assumed again

`ci/check-core-pins.sh` in this repo: for every `git = ..., rev = ...` pin it resolves the remote's
`main` and answers three questions - is the pin `main`, is it an ancestor of `main`, and how far
behind. It **fails** when a pin is not an ancestor of `main` (the divergent-fork case) and when a pin
is more than `MAX_BEHIND` commits behind. Reporting the distance even when it passes is the point: "40
behind" is the number I did not have when I started rebuilding what upstream already had.

---

# The recorded results, in three tables that are never mixed

The mistake in my first write-up was putting a **one-time conversion cost**, an **inference throughput**
and a **training update** in one narrative. They are three different measurements and they belong in
three different tables.

## Table 1 - the checkpoint conversion (one-time, per checkpoint)

`bench-results/roundtrip_whole_model_report.json`, **Qwen2.5-0.5B-Instruct**, 169 tensors,
493,961,216 parameters, real HF safetensors.

| quantity | value |
|---|---|
| worst reconstruction error | 4.205853e-6 (Q32.32 floor 2.33e-10) |
| unlearn bit-exact, every tensor | yes |
| **lift per tensor** (`embed_tokens`) | 267,161.5 ms |
| **solve per tensor** (`embed_tokens`) | 420,931.3 ms |
| fold + unlearn (`embed_tokens`) | 907.4 ms |
| wall, whole model | 6,753.7 s |

This is **conversion**: you pay it once per checkpoint and never again. It must not be quoted next to a
tok/s figure. And the split says where the time is: **lift 267 s + solve 421 s against fold/unlearn
0.9 s** - the *monoid* part is already free, the *lift* is what costs.

## Table 2 - inference throughput (per run, per host)

Same weights, `bench-results/engine_profile_qwen2.5-0.5b.md`: Qwen2.5-0.5B-Instruct q8_0.

| host | code | apeiron pp | llama.cpp pp | ratio | tg ratio |
|---|---|---:|---:|---:|---:|
| Ryzen 7 5700X, 8 cores, pp 200 | **our old engine** (webfold) | 32.14 | 421.62 | **0.07x** | **0.06x** |
| i9-14900KF, 32 CPUs, pp 512 | **our new engine** (sanguine, `engine/nq`) | 1627.29 | 1064.36 | **1.56x** | **1.55x** |

and the same new engine on two more checkpoints (i9, pp 512): Qwen 1.5B **1.91x pp / 1.19x tg**;
Qwen3.5-0.8B **2.45x pp / 1.68x tg** (and a second round on the same weights, **2.17x / 1.76x**).

## Table 3 - training and unlearning (per shard, per update)

| quantity | value | where |
|---|---|---|
| fold + unlearn, one tensor intending 136 M params | 907.4 ms | round-trip report |
| unlearn bit-exact | yes, all 169 tensors | round-trip report |
| the fold's monoid merge | exact `i64` addition, order-free | `gram_fold_i8` + `GramShard::merge` |
| the read | one Cholesky | `chol_solve` |

# Which of the two throughput numbers is true? Both. Neither answers your question.

**Set A is our OLD engine on host A. Set B is our NEW engine on host B.** They are two different
programs on two different machines, so:

- each ratio is valid **for its own host** - on the Ryzen, the old engine was 14x behind llama.cpp; on
  the i9, the new engine is 1.56x ahead of it;
- **neither says "we are faster than llama.cpp" in general**, and **neither measures the improvement**,
  because the improvement is *new-engine-minus-old-engine* **on one host** - and that measurement has
  never been run.

So the honest statement is: *the engine we pin is 14x behind llama.cpp; the engine in the other lineage
is 1.5-2.5x ahead of it on a much larger host.* What is missing is the **paired** run, which is exactly
what sanguine's own mechanism note demands ("measure paired. Same host, same model class, same prompt
and token counts, both binaries interleaved"). Without it the *size* of the nq improvement is unknown;
only its sign is suggested.

## The paired run, done (2026-11-26, box 10.0.63.10, 8 cores)

Both lineages' `examples/engine_profile` - the repo's own harness (interleaved protocol, quiet gate,
JSON + Markdown receipts) - on the **same host, the same weights, the same prompt, pp 512 / tg 64,
3 reps**, `--llama` omitted so the comparison is our-old against our-new and nothing else:

| metric (tok/s), median (min-max) | **old engine** (webfold) | **new engine** (sanguine `engine/nq`) | ratio |
|---|---:|---:|---:|
| **prefill (pp)** | **18.41** (10.82-22.28) | **62.26** (32.92-64.61) | **3.38x** |
| **decode (tg)** | **0.74** (0.37-1.21) | **1.22** (0.36-1.24) | **1.65x** |

Weights: `/home/ctown-admin/models/q05b-q8_0.gguf` (Qwen2.5-0.5B-Instruct Q8_0, 644 MB, downloaded
for this run). Receipts: `/home/ctown-admin/results/paired/{old-engine,new-engine}/*.json|md`.

**So the answer to "which one is true" is now measured, not argued: on one host, the new engine is
3.4x the prefill and 1.65x the decode of the old one.** The earlier two receipts compared different
code on different hosts; this one compares different code on one host, which is the comparison that
was missing.

## The same protocol on the RTX 3060 (box 10.0.63.10), `--features gpu`

The engine dispatches to the device when the problem is big enough
(`src/engine/kern/limb.rs:276`: `if crate::gpu::limb::takes(rows, rows, n)`), so the CPU runs above were
CPU because **the feature was off**, not because there is no GPU path. With `--features gpu` on the same
box, same weights, same prompt, pp 512 / tg 64, 3 reps:

| arm | prefill pp (tok/s) | decode tg (tok/s) |
|---|---:|---:|
| old engine, CPU | 18.41 | 0.74 |
| new engine (`engine/nq`), CPU | 62.26 | 1.22 |
| **new engine (`engine/nq`), GPU - RTX 3060 8 GiB, driver 580.178.04** | **125.34** | **51.24** |

- **new-GPU vs new-CPU: 2.01x prefill, 42.0x decode.**
- **new-GPU vs old-CPU: 6.8x prefill, 69x decode.**

**The device genuinely engaged, and the receipt says so**: the dispatch count falls from **15,552 to
388**, and `pool.wait` - the overlay that was **96.0%** of the CPU run - falls to **17.5%**. The 3060 is
reachable because `nvidia_icd.json` is installed (driver 580.178.04); an earlier `ls | head -4` of the
ICD directory truncated the list and made it look absent, which is the kind of shortcut that turns into
a wrong claim.

## The post-solve result, which I had not shown

The conversion's *output* was measured for quality in PyTorch on the round-tripped matrices
(`bench-results/behaviour_roundtrip_qwen2.5-0.5b.txt`, original vs round-tripped, 3 prompts):

| quantity | value |
|---|---|
| **mean NLL, fixed reference text** | original **3.99543142** -> round-tripped **3.99710560**; **+1.674e-03 nats/token, 0.041902% of the original** |
| max / mean '|dlogit|' at the last position | 0.122 / 0.0197 |
| top-1 | **identical** (16 vs 16, 315 vs 315, 2014 vs 2014) |
| top-10 overlap | **10/10 on every prompt** |
| greedy 16 tokens | **identical on every prompt** |

**What is still missing, and it is the one the question actually asks for**: the engine numbers above are
on a **third-party Q8_0 GGUF**, not on the export *after* our lift and solve. The post-solve model has
been measured for **quality** (0.042% NLL drift) but not for **throughput** - that needs the round-trip's
safetensors export served by the engine, which is a full conversion run (1 h 52 m on this box) before the
profile can even start.

**Three caveats that belong with those numbers, not after them.**

1. **The two arms were run in two calls, not interleaved** with each other. The harness interleaves our
   arms against `llama-bench` *within* a run; it does not interleave my run A against my run B. So the
   ratio carries whatever drift happened between the two.
2. **This box is slower today than the box was for the recorded receipt**: the old engine measured
   **18.41** pp here against **32.14** pp in `bench-results/engine_profile_qwen2.5-0.5b.md`, on the
   same machine and the same weights, with only 3.5-3.8 of 8 cores busy. Absolute numbers move
   run to run on a shared host; the paired ratio is the part that transfers.
3. **Decode's low end did not improve** (min 0.37 -> 0.36) while its median did, and the new engine's
   own attribution still reports **`pool.wait` 94.9%** - the pool is still idle most of the time. So
   the nq win is real and it is not the end of the headroom.

# The lift should be sharded, and it is the piece that is shaped exactly right for it

The round-trip's lift is `G = Xᵀ X` over the calibration rows of one tensor. That is the **monoid**, and
it is not sharded today - it is the 267 s per tensor in Table 1. It should be:

- **split the calibration rows across shards**, each shard folds its own `(G, B, rows)` with
  `apeiron::learn::gram::gram_fold_i8` - exact `i64`, no float, no ordering;
- **merge with `GramShard::merge`**, which is componentwise `i64` addition: order-free, so the shards
  can finish in any order, on any peer, and the answer is bit-identical (`webtrainer-core`'s own test
  `merge_is_order_free` asserts it, and `retraction_is_exact` asserts the inverse);
- **the solve stays one Cholesky** (`chol_solve`) - it is not shardable and does not need to be: it is
  `d x d` with `d` a few thousand at most.

That is what the webtrainer sharding was for, and nothing about the round-trip invalidates it: the
state is `(G, B, rows)`, the merge is exact, and the retraction is exact, so a lift across N shards is
N times fewer rows per shard and *the same numbers*. The 421 s solve is the price of the tensor, not of
the shard count.

---

# The sharded lift, measured - and it does not pay (2026-11-26)

I claimed the lift was "where the sharding pays". Measured, it is not. `webtrainer-core/examples/shard_bench.rs`,
the round-trip's own calibration shape (1024 rows x 896 features, 1.8 M codes), real `std::thread`
shards, merged with `GramShard::merge`:

| shards | wall | speedup | state identical to 1 shard |
|---|---:|---:|---|
| 1 | 0.921 s | - | - |
| 2 | 0.910 s | **1.01x** | G, B, rows: yes |
| 4 | 1.223 s | **0.75x** | yes |
| 8 | 1.856 s | **0.50x** | yes |

**The state is bit-identical at every shard count** - the monoid law holds (`sharded_fold_equals_the_single_fold`
asserts it for 2, 3, 7, 16 and 97 shards in the unit tests). **But more shards is slower.**

The reason is `wsyrk`'s own contract: *"The output-block rows are split across the engine pool, one chunk
per `width_global()` participant."* The primitive is **already parallel inside**; row-sharding stacks a
second parallel split on top of it and pays the contention.

## So where does the round-trip's 267 s per tensor actually go?

Not to a missing shard. `embed_tokens` is `1024 x 896` against **k = 151936** output columns:

```
1024 x 896 x 151936  =  1.39e11 multiply-adds
```

At the 1-shard rate measured here (1.8 M codes in 0.92 s) that is the right order for the recorded
267 s - the cost is **the output width**, not the shard count.

**The two routes that could actually move it**: the device (`gpu::limb` already dispatches `wsyrk`-shaped
products, and the engine's own GPU path took decode from 1.22 to 51.24 tok/s on the 3060), or fewer
output columns per accumulate. Row sharding is neither, and this measurement is the reason not to build
it into the round-trip.
