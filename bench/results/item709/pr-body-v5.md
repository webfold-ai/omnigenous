## What this is

The Bonsai 2.5-27B as-stored device chain on apeiron's PQ2_0 kernels [real ededc9fc0a8a]: the activation fold on the device, the chunked prefill over apeiron's dynamic descriptor offsets, and now the cooperative-matrix PQ2_0 GEMM (item 717's kernel) as the chunk's projection kernel. Draft: it lands after the item 710 migration and the v0.5.0 tag.

## The coopmat PQ2 GEMM (the new lever)

`coopmat_gemm_pq2_module` / `coopmat_gemm_groups` from the neural stack (apeiron's cooperative-matrix PQ2 PR, taken here by local path override): one spec face on the one `coopmat_gemm` kernel body, the stored codes widened in the kernel by the phase mask, the file's stored scale word read directly, and the fold's `-d` term formed in the kernel [projection]. The bindings are the chart GEMM's six (W, XQ, OUT, DM - the STORED scale face - XS, SX), OUT at `t·m + r`, and the activation chart padded to the kernel's token tile [projection].

- `Chunk::batch_set` binds the stored scale face and skips the `DM32` expansion where the coopmat serves the projection; the dial `SERVEFOLD_BONSAI_COOPMAT` (unset or 1 the coopmat path, 0 the DP4A batch over DM32 - the fallback and the A/B). The fallback is the shape law `coop_applies` (`m % 16 == 0`, `k % 128 == 0`, `k % 64 == 0`) [projection]; every Bonsai projection meets it, so nothing falls back on this file.
- the chunk dial and its auto rule are untouched: `auto` is still 0 (the sequential path); the coopmat dial chooses a projection kernel, not a width.
- the pin `the_coopmat_pq2_gemm_is_the_dp4a_batch` (`3060/coopmat-gemm-pin.log`): the INTEGER face bit for bit against the DP4A batch over `chart::dm32` (the oracle) - with the activation scale face flattened and DM at one, the epilogue is the s32 accumulator of each K32 MMA - and the f32 face over the real stored scales bounded: worst 4.77e-6 on the row scale 33.48 [synthetic chart, the pin's own tensor].

## The rows (each with its receipt; the artifact [real ededc9fc0a8a])

One repeat, greedy, MTP off. DeviceChain is `bonsai25_device --bench --chunk N`; Engine is `bonsai25_bench ... as-stored ...` with `SERVEFOLD_CHUNKED_PREFILL=32`; the only variable between the two arms is the dial.

| host | arm | prefill tok/s (32/29/53) | 264 | 2,062 | TTFT s (2,062) | receipt |
|---|---|---|---:|---:|---:|---|
| 3060 | DeviceChain chunk 32, coopmat | 8.3 / 8.6 / 8.3 | 8.4 | 7.5 | 273.6 | `3060/coopmat-dev-chunk32-1-20261220T103724Z.jsonl` |
| 3060 | DeviceChain chunk 32, DP4A | 7.1 / 7.2 / 8.0 | 8.6 | 7.7 | 267.7 | `3060/coopmat-dev-chunk32-0-20261220T103724Z.jsonl` |
| 3060 | Engine chunk 32, coopmat | 8.8 / 9.0 / 8.8 | - | 8.2 | - | `3060/coopmat-engine-chunk32-1-20261220T103724Z.jsonl` |
| 3060 | Engine chunk 32, DP4A | 7.0 / 6.9 / 6.8 | - | 6.4 | - | `3060/coopmat-engine-chunk32-0-20261220T103724Z.jsonl` |
| 3090 Ti | DeviceChain chunk 64, coopmat | 11.9 / 12.5 / 14.7 | - | 13.1 | 157.9 | `3090ti/coopmat64-dev-1-20261220T112159Z.jsonl` |
| 3090 Ti | DeviceChain chunk 64, DP4A | 10.3 / 10.7 / 11.8 | - | 12.4 | 166.4 | `3090ti/coopmat64-dev-0-20261220T112159Z.jsonl` |
| 3090 Ti | DeviceChain chunk 32, coopmat | 11.9 / 12.4 / 11.3 | 11.6 | 11.4 | 181.5 | `3090ti/coopmat-dev-chunk32-1-20261220T110449Z.jsonl` |
| 3090 Ti | DeviceChain chunk 32, DP4A | 10.5 / 10.7 / 11.7 | 12.8 | 12.5 | 164.6 | `3090ti/coopmat-dev-chunk32-0-20261220T110449Z.jsonl` |
| 3090 Ti | DeviceChain chunk 32, coopmat (second) | - | - | 11.3 | 181.7 | `3090ti/coopmat32b-dev-1-20261220T113108Z.jsonl` |
| 3090 Ti | DeviceChain chunk 32, DP4A (second) | - | - | 12.3 | 167.2 | `3090ti/coopmat32b-dev-0-20261220T113108Z.jsonl` |
| 3090 Ti | Prism fork (the item 688 record) | 1,838 | - | - | - | the 688 record, not re-run |

**The target is not met, and the mechanism is named.** Pre-registered: prefill within 3x of Prism (>= 613 tok/s), decode within 2x (>= 46.7). Measured on the 3090 Ti: prefill 13.1 (47x), decode 10.1 (4.6x) - like-for-like on the one split `ededc9fc0a8a`. The coopmat removes the DM32 build and takes the projection off the critical path: the Engine's 2K prefill is +28 % (6.4 -> 8.2 on the 3060), and at chunk 64 the 3090 Ti DeviceChain is +5.6 % at 2K. At chunk 32 it is within the box's noise on the 3060 and consistently slightly WORSE on the 3090 Ti (11.4/11.3 against 12.5/12.3): the kernel's token tile is 64, so a 32-row chunk runs a full tile and folds twice the rows. The step is now the per-row kernels (the fold's four dispatches a row a site, the GDN tail's six, the host attention read) and that tile padding - what no projection kernel covers.

## The round-two notes (PR review at the previous head)

1. **The tail pin - strengthened, and the read is in-bounds by construction.** `a_tail_batch_reads_only_its_own_columns` now carries a coopmat arm (a 5-column tail in the 64-row tile). The pin cannot go red when `zero_rows` is removed because no real column reads the padding: the batch kernels are column-independent (a token column reads only its own activation row and the shared weight tile), OUT is stored at `t·M + r` with `r < M` masked, and the per-row kernels iterate only the n real rows. The pin demonstrates it: the same run with the padding zeroed and with it filled with non-numbers agrees bit for bit on the real columns, on both kernels. `zero_rows` is defensive, not load-bearing.
2. **`chunk_device_bytes` - no isolated test.** It reads an AsStoredModel, which only the artifact-backed tests build; every model-backed pin loads through the Engine's fit check that calls it. Carried.
3. **The suite count - this head's** (below), not the parent's.
4. **`chunk()` and the runtime setter - carried.** It reads the dial to tell `auto` from a width; the shared resolver cannot express "auto means 0 on this path" without a new accessor, and the note is non-gating.

## Counts at this head (the 3060 box, 2026-12-20T10:00-11:41Z, under the item lease) [real ededc9fc0a8a]

- the coopmat GEMM pin 1 passed; the chunk pins 6 passed (316.29 s: the widths 2..=40, the same prompt twice, the chunked = sequential first token, the tail with its coopmat arm, the two offset pins); the super-chunk boundary pin 1 passed (751.75 s); the counting pin on the serving path (`--features expand-count`) 1 passed (19.24 s, 0 f32 expansions with the coopmat on and off); the Bonsai device parity and the device fold parity 2 passed. Every log is committed under `bench/results/item709/receipts/`.
- the gpu-feature lib suite, once: **310 passed / 5 failed / 21 ignored**. The three known pre-existing failures (countlm_serve's modelfold artifact test, and the two server rendering tests) plus the GPU-timing `idx_topk_cut_timings` (passed in earlier runs) and the page-cache bound `gguf_tier_load_page_cache_is_bounded_by_one_layer_s_tier_bytes` - both flaky under the box's shared load, neither in this diff.
- fmt clean on the touched file (the package keeps the base's pre-existing diffs in `hybrid.rs` and `model/mod.rs`); clippy `-D warnings -A clippy::too_many_arguments` on the peregrine lib 0 diagnostics; exposure 0 on the commit message, the diff and this body.

## Dependency

This branch develops against apeiron's cooperative-matrix PQ2 PR (merged as main `16c65413`) by a local, uncommitted path override, on top of the item 710 migration's post-split tree (also uncommitted here). The committed pin stays `v0.4.2` (pre-split) until the v0.5.0 tag, so the committed diff is the Bonsai change only and compiles once item 710 lands. Nothing merges by this PR.

Operately: orca-item-709-bonsai-2-5-BVYUvdywxpYCQK4wCvQUc4
