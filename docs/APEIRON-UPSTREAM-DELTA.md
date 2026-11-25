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

# The recorded performance results, and on which weights

Two receipt sets, two lineages, and they measure **different things**.

## webfold (the lineage we pin): the round-trip, and a slow engine

**Accuracy - `bench-results/roundtrip_whole_model_report.json`, Qwen2.5-0.5B-Instruct**
(real HF safetensors -> GGUF q8_0 -> lift `(G_prior, R_prior = G_prior·W)` -> fold/unlearn -> solve ->
safetensors):

| | |
|---|---|
| tensors | **169 selected, 0 skipped** |
| parameters | 493,961,216 |
| worst reconstruction error | **4.205853e-6** (Q32.32 floor 2.33e-10, so ~1.8e4 x the floor) |
| unlearn bit-exact | **true for every tensor** |
| wall | 6,753.7 s (1 h 52 m), calib 1024 rows, seed 7, 4 threads |
| where the time goes (`model.embed_tokens.weight`) | read 730.7 ms, **lift 267,161.5 ms, solve 420,931.3 ms**, fold+unlearn 907.4 ms |

So the round-trip is accurate and the fold/unlearn is cheap; the **lift and the solve are the cost**
(688 s of the 689 s on the embedding).

**Speed - `bench-results/engine_profile_qwen2.5-0.5b.md`**, Qwen2.5-0.5B-Instruct q8_0, host
Ryzen 7 5700X (8 cores), pp 200 / tg 64, 3 rounds, read ceiling 36.1 GB/s, llama.cpp `af6528e`:

| metric | apeiron | llama.cpp | ratio |
|---|---:|---:|---:|
| pp (tok/s) | 32.14 | 421.62 | **0.07x** |
| tg (tok/s) | 1.42 | 24.88 | **0.06x** |

**Flagged**: "at least one round timed out" on the quiet gate, so this profile is weak evidence.

## sanguine (the lineage with the engine): beating llama.cpp on its own host

**`bench/cpu/w7-*` and `w6e-vs-llama-r3`**, Q8_0 GGUF, host **i9-14900KF (32 CPUs)**, pp 512 / tg 64,
5 rounds, **quiet gate passed every round**, read ceiling 77.9 / 82.6 / 83.1 GB/s, llama.cpp
`0324696b8` / `af6528e`:

| weights (sha256 prefix) | apeiron pp | llama.cpp pp | ratio | tg ratio |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B Q8_0 (`62394c3a…`) | 1627.29 | 1064.36 | **1.56x** | **1.55x** |
| Qwen 1.5B Q8_0 (`bcbdf6b4…`) | 584.23 | 305.22 | **1.91x** | **1.19x** |
| Qwen3.5-0.8B Q8_0 (`37ae482d…`) | 1188.65 | 453.90 | **2.45x** | **1.68x** |
| Qwen3.5-0.8B Q8_0 (`37ae482d…`, w6e r3) | 1227.43 | 560.39 | **2.17x** | **1.76x** |

## The comparison that matters, and its limits

**The hosts differ, so the honest comparison is the ratio to llama.cpp on the same host**: webfold
sits at **0.07x prefill / 0.06x decode**, sanguine at **1.56-2.45x / 1.19-1.76x**. The `engine/nq`
column-band work moved the engine from about **14x behind** llama.cpp to **1.5-2.5x ahead** of it.

What cannot be compared directly: different CPUs (8-core Ryzen vs 32-CPU i9), different prompt lengths
(pp 200 vs pp 512), different llama.cpp revs, and webfold's own profile carries a flagged quiet gate.
Any claim that one absolute tok/s beats the other across these two receipts would be false - only the
per-host ratio transfers.
