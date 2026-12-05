# Upstream provenance

The crates in this directory are hard forks of code from NVIDIA Dynamo, used under the Apache License 2.0
(`LICENSE.dynamo`, the upstream LICENSE file unchanged).

| Here | Upstream path | Upstream commit |
|---|---|---|
| `pgn-tokens` | `lib/tokens` (crate `dynamo-tokens`) | `c3b7504607b1e138807bbdf71cb47e52c868471e` |
| `pgn-kv-hashing` | `lib/kv-hashing` (crate `dynamo-kv-hashing`) | `c3b7504607b1e138807bbdf71cb47e52c868471e` |
| `pgn-kv-score` | `lib/kv-router/src/scheduling/selector/reference.rs`, `scheduling/overlap.rs`, `protocols.rs` (`SharedCacheHits`, `OverlapScores`), `scheduling/config.rs` (defaults) of crate `dynamo-kv-router` | `c3b7504607b1e138807bbdf71cb47e52c868471e` |
| `pgn-mocker` | core algorithm of `lib/mocker` (crate `dynamo-mocker`), whose engine is the separately published crate `aisimulate-core` (Apache-2.0, github.com/ai-dynamo/aisimulate): `engine/common/perf_model.rs`, `engine/scheduler/vllm/core.rs`, `engine/cache/vllm_block_pool.rs` | dynamo `c3b7504607b1e138807bbdf71cb47e52c868471e`; aisimulate-core `0.13.0-dev.202610160000000073` from crates.io (no git commit available) |

Upstream: https://github.com/ai-dynamo/dynamo , Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
Every copied source file keeps its SPDX header.

## Changes from upstream

1. Crates renamed `dynamo-tokens` to `pgn-tokens` and `dynamo-kv-hashing` to `pgn-kv-hashing`; every reference in sources,
   tests, benches and docs renamed to match (`dynamo_tokens` to `pgn_tokens`, and so on). No logic changed.
2. Each crate's `Cargo.toml` rewritten to stand alone: workspace-inherited fields replaced by their values, workspace
   dependencies replaced by the versions upstream's root manifest pins, and an empty `[workspace]` table added so each
   builds and tests without peregrine-ng's private git dependencies. Dependency set otherwise identical.
3. Added, not from upstream: `pgn-tokens/proof/KvIdentity.lean` (Lean proofs about the hash chain and the router's
   overlap score), `pgn-tokens/proof/IndexerCutoff.lean` (ordered delivery, gap recovery and prefix-closed removal; a model of
   upstream's indexer read from source, not linked to the Rust code), and `pgn-tokens/tests/kv_identity_laws.rs` (differential tests
   tying the identity proofs to the Rust code).
4. Behaviour changes in `pgn-tokens/src/lib.rs`, each found by review of the first fork PR and covered by
   `pgn-tokens/tests/fork_fixes.rs`:
   - `PositionalLineageHash` deserialization rejects mode 3 (upstream accepted any 16 bytes, after which `position()`
     and formatting hit `unreachable!`). The wire format of valid values is unchanged.
   - `TokenBlockSequence::extend` walks a slice instead of returning the leftover tokens as a new `Vec` per block
     (quadratic in batch size). Output is identical; `PartialTokenBlock::push_tokens` is now test-only.
   - `extend_with_mm` stores the caller's token ids at placeholder slots, as `new_with_mm` does, instead of zeros.
     Hashes are unchanged; stored token streams now agree between the two constructors. `push_mm_run` still writes
     zero sentinels, since it has no ids to store.

Known limitation, left as upstream (changing it would change every block hash): the block size is in neither the salt
nor the PLH, and the 4-byte text encoding and 13-byte multimodal encoding can produce identical buffers across block
sizes (a 13-token text block `[1, 0, ...]` and a 4-slot multimodal block `[0, 0, 0, 0]` with one placeholder at
offset 0, `mm_hash` 0). An index that mixes block sizes must put the block size in the salt; the test
`text_and_mm_blocks_collide_across_block_sizes_unless_salted` shows both the collision and the salted fix.

Upstream's own tests pass unchanged in the fork: 57 in `pgn-tokens` (plus 4 fork regression tests and 4 identity-law tests), 20 in `pgn-kv-hashing` (17 integration, 3 serde).

## Where the fork goes next

See `ROADMAP.md`. Changes to upstream-derived files should be listed here, so a later merge from upstream knows what
diverged.

## Tier 1b: `pgn-kv-score` and `pgn-mocker`

Both are standalone crates with an empty `[workspace]` and an `exclude` entry in the root `Cargo.toml`. `pgn-kv-score` has no
dependencies at all; `pgn-mocker` depends only on `pgn-kv-score` by path. Neither uses tokio, serde, a network crate or a hash map
(maps are sorted vectors). Unlike `pgn-tokens`, these are mostly rewritten around upstream's algorithm, not copied file by file.
Nothing was run against upstream's own test suites (they need upstream's workspace and its async runtime); upstream's tests were
read and the applicable ones re-expressed here with the same numbers.

### `pgn-kv-score`

Copied (logic and arithmetic unchanged, tracing and typed input rows removed, f64 evaluation order kept):
`worker_logit` and `worker_cost` (`reference.rs`), `softmax_sample_index` (copied; the reusable probability buffer became a local
`Vec`), `SharedCacheHits` (`from_ranges`, `from_hits`, `hits_beyond`), `cache_hit_estimate` (one worker's slice of
`cache_hit_estimates_from_tiered_matches`), the weight resolution of `selection_weights`, the scoring-field defaults of `KvRouterConfig`
(credit 1.0, decay 0.0, prefill scale 1.0, active-request weight 0.0, host weight 0.75, disk weight 0.25, temperature 0.0).

Rewritten:
- `select_worker` follows `pick_default_worker` (pinned worker, argmin with reservoir tie-breaking, softmax above temperature 0) but takes
  randomness from a `TieSource` argument instead of `fastrand`, and always visits candidates in ascending `(worker_id, dp_rank)` order
  (upstream does that only on its seeded test path). `LowestKey` is a deterministic mode upstream does not have. `SplitMix64` is not
  upstream's `fastrand` stream, so upstream's pinned seeded sequences are not reproduced.
- `leading_overlap`: the semantics of the indexer's `find_matches` (the number of leading blocks each worker holds) computed from
  per-position owner lists instead of walking a radix tree. `OverlapScores` is a sorted vector, not an `FxHashMap`, and has no `frequencies`.
- The request, load and candidate structs are plain data (`WorkloadRequest`, `WorkerLoad`, `Candidate`), not `SchedulingRequest`.
- `WorkerRole` replaces the `worker_type == "decode"` string comparison.

Left out: eligibility and filtering (allowed ids, required and negative taints, LoRA, overload rejection, affinity targets), the policy
queue, DRR and deadlines, the plugin traits and custom policies, KV-transfer candidates, session lineage, runtime config updates,
tracing, and resolving taints to the preferred-taint multiplier (the caller supplies the resolved multiplier). The queue/admission and
indexer-tree code is where upstream's async and network dependencies live.

Behaviour differences to know about: an empty candidate set, a zero block size, a negative or non-finite weight and an absent pinned worker
return `ScoreError` (upstream returns `None` or panics through its error types); the `Decode` role is selected by argument.
A found property of the upstream formula, covered by `tests/laws.rs`: the cost is monotone in overlap only when cached tokens do not
exceed the prompt (effective overlap at most the request blocks). With a host or disk weight above 1 it is not.

Tests: 18 in `tests/upstream_ported.rs` (ports of upstream's tests that exercise the cost function and overlap aggregation, with
upstream's numbers; each tier-weight, shared-cache, decay, override, clamp and decode-role case) and 10 in `tests/laws.rs`
(not from upstream: determinism, candidate-order independence, monotone in overlap at equal load, monotone in load at equal overlap,
winner stays winner, loser stays loser, tie-breaking, empty-set behaviour, softmax shape, overlap aggregation against a direct definition).
`proof/Scoring.lean` models the selection and proves the same laws (see its header for what it does not prove).

### `pgn-mocker`

Upstream's mocker crate is a thin adapter: the engine, scheduler, block pool and timing live in `aisimulate-core` (about 196k lines
including the Python bindings, performance database and replay), and the adapter adds tokio, zmq, a router and indexer integration.
None of that was copied wholesale. What is here:

- Copied: the two polynomial timing models and their constants and floors (`polynomial_prefill_time`, `polynomial_decode_time`) and the
  shape of the `FixedTimingModel`.
- Rewritten from reading `engine/scheduler/vllm/core.rs`: the per-pass scheduling (token budget, running before waiting, FIFO admission
  that blocks instead of skipping, chunked prefill, a prefix hit leaves at least one token to compute, recompute preemption of the most
  recently admitted request, no admission in a pass that preempted, pass time equals prefill batch time plus decode step time, one token
  per ready request at the end of the pass).
- Rewritten from `engine/cache/vllm_block_pool.rs`: reference-counted cached blocks, an inactive LRU evicted head first, tail-first
  release so a shared prefix is evicted last, reactivated inactive hits consume capacity.
- New, not upstream: `Cluster` (an event loop that routes a request stream over several engines with round robin, least loaded or the
  `pgn-kv-score` cost function) and `SimReport` (per-request TTFT, ITL, finish time, cached tokens; aggregates and hit rate).

Left out, and why: SGLang's radix-cache scheduler and TRT-LLM's no-evict policy (separate algorithms, not needed for a vLLM-style
baseline), host-memory and disk offload tiers and G3 transfers, grouped and state-space KV pools, speculative decoding and MTP, KDA state
alignment, prefill/decode disaggregation and handoff, DP-group scheduling, the AIC and FPM performance-model providers, the interpolated
performance database (numpy `.npy` data), the Python bindings, KV event publishing over zmq, the replay and loadgen modules and trace
formats, the Belady oracle, `speedup_ratio` scaling, and all tokio/async plumbing. Without a performance database the timing is the
generic polynomial, which is a fit to one setup: absolute times are illustrative, relative comparisons between routing policies under
the same model are what the harness is for.

Simplifications that change results against upstream: the router sees each engine's cache as of the instant of routing (zero event lag
and no indexer, which upstream's replay can model); preempted requests recompute prior output tokens without charging prefill time for
them; the load the router sees (`active_prefill_tokens`, `active_decode_blocks`, `additional_active_blocks`, `active_requests`) is
computed directly from engine state, not from upstream's sequence tracker; block hashes are caller-supplied u64 chain hashes
(use `pgn-tokens` sequence hashes in a real harness). The simulator was not compared against upstream's outputs on any trace.

Tests: 11 in `tests/engine.rs` (exact timing under the fixed model, formula check under the polynomial model, prefix hit and its cap,
LRU and suffix-first eviction, preemption, chunking, FIFO blocking, concurrency limit, rejections) and 10 in `tests/cluster.rs`
(determinism and input-order independence, invariants under random workloads for every policy, no block leaks, rejection exactness,
policy behaviour, KV-aware versus round robin hit rate and TTFT on a shared-prefix workload, empty stream).


## uzu

The crates in this directory are hard forks of code from trymirai/uzu, used under the MIT License
(`LICENSE.uzu`, the upstream LICENSE file unchanged).

| Here | Upstream path | Upstream commit |
|---|---|---|
| `pgn-uzu-macros` | `crates/uzu-engine-macros` (crate `uzu-engine-macros`): `src/dsl.rs`, `src/lib.rs`, `src/uzu_config.rs`, `src/uzu_test.rs` | `c8b1acda666bf4fed15c3b0efe3e55d0fd3af074` |

Upstream: https://github.com/trymirai/uzu , MIT License, Copyright (c) 2025 Mirai Tech Inc.
The upstream licence file is kept unchanged beside the crates as `LICENSE.uzu`. Every copied source
file carries an SPDX header (upstream's own files carry none).

### `pgn-uzu-config` — the model-configuration algebra

| Here | Upstream path | Upstream commit |
|---|---|---|
| `pgn-uzu-config` | `crates/uzu-engine/src/config/**`, `src/data_type.rs`, `src/utils/strict_serde.rs`, `src/backends/mod.rs`, `src/backends/common/**` | `c8b1acda666bf4fed15c3b0efe3e55d0fd3af074` |

Changes from upstream:

1. **The module tree keeps its original paths.** `crate::config`, `crate::data_type`, `crate::utils::strict_serde`
   and `crate::backends::*` are re-declared in `src/lib.rs` exactly as upstream had them, so the copied sources
   needed no path rewrites.
2. **Not taken, and why.** `config/token_codec/**` imports uzu's unpublished `shoji` workspace crate.
   `config/model/**` reaches into `crate::engine` and `crate::encodable_block`, which are the next fork, not this
   one. `backends/{metal,vulkan,webgpu,cpu}` and their kernels, the Slang/Metal/WGSL shader sources and the shader
   build generators are not taken: our substrate is apeiron's Vulkan/SPIR-V path. `backends/common/gpu_types/moe.rs`
   is not taken because its device-side MoE types need the full `Backend` trait surface (`GlobalGpuBuffer`) that
   lives with those backend implementations - it comes with the encodable-block fork.
3. **The macro crate is renamed.** Upstream's `#[uzu_config]`/`#[uzu_config_abstract]` expansions emit paths
   naming `uzu_engine_macros`; our fork of that crate is `pgn-uzu-macros`, so `src/lib.rs` carries
   `extern crate pgn_uzu_macros as uzu_engine_macros;` and every macro use site stays byte-identical to upstream.
   No upstream file's logic was edited for this.
4. **Crate renamed** `uzu-engine` → `pgn-uzu-config`, description "(fork of uzu-engine's config module)",
   `publish = false`, and its `Cargo.toml` written to stand alone with exactly the dependencies the copied modules
   use.
5. **SPDX headers added** to every copied file; upstream's carry none.
6. **Measured**: `cargo check` on the build box (10.0.63.10, rustc 1.96.1) is green for the crate, one dead-code
   warning (`config/clipping.rs::into_pair` unused). Nothing in it is wired into our serving path yet.

### `pgn-uzu-macros` — Changes from upstream

1. **The per-variant expansion is now conditional** (`src/dsl.rs`). Upstream ALWAYS includes the
   per-variant file its own build script wrote into `OUT_DIR`. That build script
   (`uzu-engine/build`) also drives the Metal, Slang, Slang-Vulkan and WebGPU shader backends, which
   we do not take, so a fork that hard-requires it is a macro that cannot expand for us. The fork
   includes the variant file when the consumer's build script has written it (upstream's behaviour
   exactly) and otherwise leaves the kernel body standing — the single-variant case our SPIR-V
   builders consume first. No other semantic change.
2. **SPDX headers added to every copied file**: `Copyright (c) 2025 Mirai Tech Inc.`,
   `SPDX-License-Identifier: MIT`, plus the upstream path and commit.
3. **Crate renamed** `uzu-engine-macros` → `pgn-uzu-macros`, description "(fork of
   uzu-engine-macros)". Its `Cargo.toml` was rewritten to stand alone, in the same shape as the
   Dynamo forks: workspace-inherited fields replaced by their values, workspace dependencies
   replaced by the versions upstream's root manifest pins (`quote` 1.0.47, `syn` 3.0.10 with
   `full`, `fold`, `visit-mut`, `extra-traits`), and an empty `[workspace]` table so the crate
   builds and tests on its own without peregrine's private git dependencies.
4. **Added, not from upstream**: `pgn-uzu-macros/tests/variant_expansion.rs` — the fork's own test,
   which pins the conditional expansion (a kernel body with no variant file still compiles and
   runs).

### Not taken from uzu, and why

| Upstream | Why not |
|---|---|
| `crates/uzu-engine`'s GPU backends (`metal/`, `slang/`, `vulkan/` via Slang, `webgpu/`), the clang-ast Metal codegen, the `.slang` kernels | our substrate is Vulkan/SPIR-V over apeiron's own hand-built SPIR-V builders; Slang is a queued correspondence milestone, not the release path |
| `crates/uzu-engine/build`'s shader compilers and its traitgen | same reason: they exist to emit the shader sources we refuse |
| `crates/legacy` (the bindings/ABI layer: napi/pyo3/wasm/uniffi), the apps, the dependency chain (shoji et al.) | no engine value for us; we fork the crates we need, not their tree |
| `crates/uzu-engine`'s `encodable_block` / MoE / weaver CODE | **our own MoE work stays authoritative**: `apeiron::src/gpu/nn/moe.rs` (`gemv_dp4a_moe`, `moe_topk_module`, `silu_mul_q_slot_module`), `apeiron::src/engine/ops/moe.rs`, and webtrainer's served MoE dialect (`src/serve/model/moe.rs`). uzu's structure was READ on the build box and is recorded in `docs/OVERLAP-INDEX.md`; taking its code would add a second, Slang-bound implementation and retire nothing |

### Where the fork goes next

The generator that writes the per-variant files is OURS (upstream's lives in the build script we
refuse). It will emit apeiron's SPIR-V builder calls for the GPU variant and the CPU reference for
the other, which is the fusion problem `apeiron::src/gpu/decode/model.rs` states.
