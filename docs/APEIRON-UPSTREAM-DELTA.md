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
