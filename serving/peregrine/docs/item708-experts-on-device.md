# Item 708 - the routed experts on device, through the coopmat int8 GEMM

Operately: `orca-item-708-the-35b-the-8GDIsybudilKKFjeSGUYN` (Orca item 708).
Base: `199909246cd831421b883260ae876005dbd2f326`. Apeiron: developed against main
`f0db1509cb8e3c7bec1c81dfe8104f09dbd91336` by a local `[patch]` override (not committed; the
chain re-pin to the post-split `nous` member is its own PR - see
`item708-nous-migration.patch`). Nothing here is redefined after a run.

## The measured gap

The full-chain 35B UD-Q4_K_M prefill reads 9.3-13.2 tok/s on the RTX 3060, against llama.cpp
397-470 on the same card and file (items 578/659/688). The device chain is not the bound: on the
item-578 receipt a 64-row chunk spent 1.80 s on device submits and 2.88 s in the host seams, of
which the routed experts were 1.18 s (`docs/pr95-body.md:123`). The routed experts are folded on
the host because the 8 GB card cannot hold the 40 layers x 256 experts. The batched fastrow made
that fold 100.9 ms per row from 137.8 (`docs/pr95-body.md:60`), and the fastrow still reads the
file's native faces per row (`matvec.rs::cpu_matmat_f32_into` falls to `cpu_matvec` for a native
face, `docs/item523-dequant-audit.md:49`).

## Where the routed-expert time goes (the stage table)

Instruments: `examples/prompt_stage_peaks.rs` (`[stage]` per prompt chunk: wall, VmHWM,
`dev_peak_MiB` from `Vk::allocation_peak_bytes`), and the `[chunk]` placement line
(`gpu_chunk.rs`, `ChunkPlacement`), which splits each chunk into device submits and host seams
and names the routed-expert share.

| stage | instrument | placement |
|---|---|---|
| router + top-k | `[chunk]` host seams `router` | host, per row (`moe.rs::route_topk`) |
| routed-expert fold | `[chunk]` host seams `routed experts ... over N rows on the device` | host (the fastrow, `gpu_chunk.rs`) or the pool's per-row device chain |
| gather/scatter | `[chunk]` routed-expert share | host readback of each expert's down row |
| host<->device copies | `[stage]` `dev_peak_MiB` beside `[chunk]` device submits | the pool's per-expert chart upload |
| shared pair, delta-net, attention | `[chunk]` device submits | device (batched, `gpu_chunk.rs::batch_gemm`) |

(The measured rows are in the PR body; the table above is the placement, stated per row.)

## The design

**One expert set at a time, on device.** For a prefill chunk of `C` rows, each layer's router
(`moe.rs::route_topk`) produces `C` top-k selections. The distinct experts of the layer are
processed in first-seen order. For each expert `e` with `R(e)` rows:

1. **Residency.** The VRAM pool (`vram_pool.rs`: budget from `VramPool::new_checked`, the
   device clamp `pool_budget_ceiling`, refusal by name, the FILL latch) is asked for `e`
   (`route`), and a miss is admitted through the existing `PoolGpu::admit_expert`
   (`gpu_pool.rs`), which converts the expert's chart from the stored blocks on the host
   (`proj_chart_host`: `q4k_gpu_chart`, `native_gpu_chart`, `q6k_gpu_chart` - exact codes, no
   value formed), prices the bytes it will allocate (~2.5 MB an expert), pre-checks them against
   the budget and the live device level, and lets the policy evict. A refusal by name leaves
   that expert on the host path; it never serves a placeholder.
2. **The activation chart.** `R(e)` rows of `h2` are quantised into one token-major window
   (`PoolGpu::quantize_h2`'s convention: per-32 absmax/127, round-half-away int8, the `dpw`
   deinterleave of the weight carrier, one true-f32 sum and one scale stream), padded to the
   kernel's 64-token tile.
3. **The gate/up GEMM.** `coopmat_gemm_swiglu_module(2*dff, hidden, gu_carrier, dn_dpw,
   scoff, smoff)` (`nous/src/gpu/nn/coopmat_gemm.rs`): bindings `W, XQ, O, DM, XS, SX`; the
   tile is 128x64x2 blocks; the epilogue folds `acc += ((d*q)*sx + lo*xs)` per 32-block in
   block order and writes the down projection's activation chart into `O` (words at 0, sums at
   float `smoff`, scales at `scoff`).
4. **The down GEMM.** `coopmat_gemm_chart_bytes(hidden, dff, dn_carrier, scoff, smoff)` with
   `XQ = XS = SX = O` and the output row `R(e) x hidden`.
5. **The fold.** The output rows are copied to the gather window and folded on the host in
   routed order with the router weight, exactly as `run_hits` folds its per-row down rows.

**As stored.** The weight chart the GEMM reads is the chart the pool already uploads: Q4_K
passthrough -> Q4 carrier (the file's nibbles, the f16 `(d, lo)` folds); native Q5_K/Q8_0 -> Q8
carrier (the file's codes re-based unsigned, `(d, lo)` in `dm`); native Q6_K -> the per-16 chart
with the file's `(d, s0, s1)` word. The coopmat kernel's Q6/IQ4_XS/IQ4_NL specializations read
those same layouts. No weight value is formed on this path; the activation is the only thing
quantised, and it is quantised from `h2`, not from a weight.

**Placement per stage.** Router: host. Expert chart conversion: host, at admission only. Chart
upload: H2D, once per admitted expert. Gate/up, SwiGLU epilogue, down: device (coopmat). Row
fold and gather readback: host. Shared pair, delta-net, attention: device, unchanged.

**The fallback.** Every expert the pool refuses or cannot hold runs the existing host batched
fastrow for its rows; the device path is an addition, never a substitution, so a chunk is always
correctly summed and the refusal is named once.

## The item 710 measurement (the v0.5.0 basis), and the item 831 constraint

The item 710 tag-gate pass measured the UD-Q4_K_M 2K prefill at the v0.5.0 basis in the
serving build: **8.5-8.9 s per 64-token chunk**, 21-25 % of it on the device, the routed
experts **4.3-4.7 s on the host** (the host expert loop through the IQ4 carrier and the
as-stored Q5_K and Q8_0 paths); prefill **3.24 tok/s**, decode **5.03 tok/s** at 2K. File
sha256 `d37d19099ff3` and `419b93856e79`, receipt README sha256 `b96466201a79`. These are
item 710's rows, not this branch's: the lane waits on the 710 merge.

**Item 831 (binding on this item's device expert path):** the device upload re-charts Q5_K
and Q8_0 to the Q8 chart (lossy, the item 727 class), and the device chain disagrees with
the as-stored host chain on the first token of this file. The expert path here must serve
Q5_K and Q8_0 experts through the DP4A carriers **as stored**, never that Q8 chart
conversion. At the committed v0.4.2 pin the DP4A batch kernel refuses the two-plane Q5
carrier by name (apeiron `simt/superblock.rs:644-651`: only the cooperative-matrix chart
GEMM decodes Q3/Q5), so the as-stored Q5_K expert path is part of the 710 rebase, not of
this pin. The batch seam here takes whatever as-stored carrier the rebased basis offers and
leaves an expert on the host fastrow when it offers none - it never substitutes a re-chart.

## What this branch delivers now, and what is blocked

**Implemented and pinned (the tiny qwen4 fixture, RTX 3060):** the batched device expert
path in `gpu_pool.rs` (`vram_routed_batch`, `BatchSteps`, `BatchScratch`, `quantize_rows`,
`record_expert_batch`) and its seam in `gpu_chunk.rs` (`SERVEFOLD_EXPERT_BATCH`, default on
in the chunk prefill). For every distinct expert of a layer the pool holds, the rows that
routed to it run the int8 batch GEMM of the gate/up projection, the batched SwiGLU, the
batched activation quantise and the int8 batch GEMM of the down projection, then fold on the
host with the router weight. Every expert the pool refuses keeps the host fastrow. The
kernel is `gemv_dp4a_batch_rt_bytes` today; the coopmat kernel is the same six bindings and
the same chart, so the swap is one builder call when the post-split pin lands.

**Measured on the fixture** (`tiny-qwen4`, 128-512 tokens, chunk 64, one 3060 under the item
lease): the batched path served **256 expert-rows per chunk on device** (all routed rows of
all 4 layers), the host routed-expert share fell to **0.1 ms**; the boundary logits against
the host fold (CPU step) differ by **2.06e-4 of an 8.53e-3 row scale (2.4 %)**; the first
greedy id is the host fold's; the same prompt twice through the batch path is **2.34e-5**
apart in one process (the chain's session carry is not fully reset between runs), while a
fresh-process repeat is **bit-identical (0.0)**. The fixture is 4 MB with 2 experts and
dff 32, so these are correctness pins, not a speed claim.

**Blocked: the real 35B rows.** The f0db1509 override cannot be consumed by this base. Base
19990924 pins apeiron v0.4.2, where the GPU stack is `apeiron::gpu`; f0db1509 is post-split,
the GPU stack in the `nous` member with no `gpu` feature on `apeiron`. The mechanical import
migration is `item708-nous-migration.patch` (54 files, 213 insertions, 210 deletions), but
the split also changed the API: 62 call sites in peregrine no longer resolve (`swiglu_batch`,
the deltanet kernel builders, `chart_native`, `idx_*`, `ssbo_set_checked`, ...). That is the
chain re-pin, seated as its own PR by another lane; until it lands the 35B file cannot load
at this pin (its IQ4_XS experts are the pre-106 refusal case) and the 3060 / 3090 Ti rows
are not run. The 2K x3 and 8K x1 rows, beside llama.cpp, with sha, load, co-tenants and the
quality column, are the remaining work of this item.

**Counts on this tree** (3060, fixture): `serve::gpu_chunk::tests` **7 passed / 0 failed /
1 ignored** (the ignored one is the batch pin above, run alone: it passes);
`qwen4_device_tests` **10 passed / 0 failed / 2 ignored**; the full gpu-feature lib suite
**310 passed / 3 failed / 12 ignored** - the three are the repo's pre-existing failures
(two `serve::server` chat-template framing tests, one `serve::countlm_serve` `.seed`
read), the same three the item 578/659 records name; `cargo fmt -p peregrine -- --check`
clean; `cargo clippy --lib --features gpu --offline -- -D warnings -A too_many_arguments`
clean.

## The target and the reading

Pre-registered: the 35B prefill within 2x of llama.cpp on the 3060 (>= ~235 tok/s beside its
470 at the same load), at or ahead on the 3090 Ti; decode never slower than the current 8-10
tok/s by more than the load band. If the gap remains, it is named with its mechanism: the
weight stream is 40 layers x 256 experts x ~2.5 MB = ~25 GB a chunk against a ~12 GB/s PCIe
link, so a chunk's expert upload is the floor unless the pool's hit rate keeps most of them
resident across chunks.
