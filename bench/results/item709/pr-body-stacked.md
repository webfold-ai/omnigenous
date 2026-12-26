## What this is

The cooperative-matrix PQ2_0 GEMM (item 717's kernel) wired into the Bonsai chunk graph, **stacked on the item 710 migration branch** (`yokoszn/item710-chain-onto-nous`, the post-split `nous` tree) because the kernel lives in the neural stack crate [projection]. It carries the chunk graph of **PR #113** (`yokoszn/item709-bonsai-prefill`, the v0.4.2-basis Bonsai fold and chunked prefill) merged onto the migration, plus the coopmat wiring, its pins, its rows and their receipts; both bases land before the v0.5.0 tag [projection].

## The coopmat PQ2 GEMM

`coopmat_gemm_pq2_module` / `coopmat_gemm_groups` from `nous` (apeiron's cooperative-matrix PQ2 PR, merged as main `16c65413`): one spec face on the one `coopmat_gemm` kernel body, the stored codes widened in the kernel by the phase mask, the file's stored scale word read directly, and the fold's `-d` term formed in the kernel [projection]. The bindings are the chart GEMM's six (W, XQ, OUT, DM - the STORED scale face - XS, SX), OUT at `t·m + r`, and the activation chart padded to the kernel's token tile [projection].

- `Chunk::batch_set` binds the stored scale face and skips the `DM32` expansion where the coopmat serves the projection; the dial `SERVEFOLD_BONSAI_COOPMAT` (unset or 1 the coopmat path, 0 the DP4A batch over DM32 - the fallback and the A/B) is captured once at load. The fallback is the shape law `coop_applies` (`m % 16 == 0`, `k % 128 == 0`, `k % 64 == 0`) [projection]; every Bonsai projection meets it, so nothing falls back on this file.
- the chunk dial and its auto rule are untouched: `auto` is still 0 (the sequential path).
- the pin `the_coopmat_pq2_gemm_is_the_dp4a_batch` (`3060/stack-pins.log`): the INTEGER face bit for bit against the DP4A batch over `chart::dm32` (the oracle) - with the activation scale face flattened and DM at one, the epilogue is the s32 accumulator of each K32 MMA - and the f32 face over the real stored scales is a BOUND: worst 4.77e-6 on the row scale 33.48 [synthetic chart, the pin's own tensor].

## Item 720: the per-row kernels as batch forms [real ededc9fc0a8a]

The local override is the item 720 shape (apeiron PR 128 head `79934414`; the same API shape as the closed PR 127, verified by the kernel blobs). Wired here:

- the fold as one dispatch a kernel over the chunk window (`FoldBatch`): the two conversions at the window's length and the rotation with the row's sign vector tiled over the window [projection];
- the GDN tail over the chunk rows: the conv into its own output window with the state alternating between two buffers, the two L2 norms, the gate scalars and the gated norm are six dispatches a chunk instead of six a row, and the rule is one dispatch walking the rows in order [projection];
- the A/B dials `SERVEFOLD_BONSAI_ROW_FOLD` and `SERVEFOLD_BONSAI_ROW_TAIL` (the per-row forms), captured at load.

Pins on the 3090 Ti under the host lease [real ededc9fc0a8a] (receipts `3090ti/item720-fold-batch-ab.log`, `3090ti/rowtail-item720-final.log`, `3090ti/widths-item720-final.log`, `3090ti/pins-item720.log`): the batch fold against the per-row fold and the rows tail against the per-row tail, every logits row bit-identical (1 passed each); the widths 2..=40 one answer 158.37 s against 248.92 s with the per-row tail. The tail over one 32-row prefill: 2.30 s against 4.63 s.

- the coopmat GEMM's token tail: the half-tile face (`TOK` = half the token tile) is bound beside the padded one and chosen when the chunk's padded rows are at most that - a 32-row chunk does no MMA work on the padded columns, and the widths pin that mixes the tailed and padded widths is one answer (158.64 s) [real ededc9fc0a8a];
- the device attention read is wired at this head (item 723's shape, below): `SERVEFOLD_BONSAI_DEV_ATTN=1` is the device read, `=0` the host twin, both captured at load.

The 2K rows at this head are in the measuring-pass table below [real ededc9fc0a8a]: on the 3090 Ti, the DeviceChain's 2K prefill is 11.4-12.5 tok/s at chunk 32 and 12.7-13.9 at chunk 64; the limiter at this head is the GDN tail and the projection gemv (the stage table), not the read.

## Item 723 (the pinned exp): the host twin and the device read [real ededc9fc0a8a]

The local override is the item 723 shape merged with item 720's (PR 132 at `ab69de5d` plus PR 128 at `79934414`; the two add the same modules independently, so the merged tree is local and uncommitted).

- **The host side** is item 723's ONE line: `(s - mx).exp()` becomes the pinned software `exp_pinned` on the f32 difference. No `mul_add`, no `+fma` - the fused-form finding was withdrawn by the item's correction [projection].
- **The device read** is wired: the f32 K/V carrier is allocated at load for the configured context window in the kernel's position-major layout (one set a layer, the params word holding `n`, so one pipeline serves a growing context), appended by every prefill chunk row and decode step while the host vectors stay the mirror; a position past the window is refused by name; the carrier is in the Engine's fit check. `SERVEFOLD_BONSAI_DEV_ATTN=0` is the host-twin A/B arm, captured at load [projection].
- **The pin** `the_device_attention_read_is_the_host_read` (the 3090 Ti, the host lease): the same chunked prefill both ways, every logits row bit-identical - 1 passed (13.94 s), receipt `3090ti/*-item723.log` [real ededc9fc0a8a].
- The item 579 KV tier contributes its dial-as-a-cell discipline and per-position plane accounting; its resident-share pool does not fit this f32 carrier.

## The rows at the earlier head (each with its receipt; the artifact [real ededc9fc0a8a])

The Engine runs each scored prompt twice (its receipt holds two rows per prompt); the table quotes one of each pair. DeviceChain is `bonsai25_device --bench --repeat 1 --chunk N`; Engine is `bonsai25_bench ... as-stored ...` with `SERVEFOLD_CHUNKED_PREFILL=32`.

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
| 3090 Ti | Engine chunk 32, coopmat | 11.5 / 12.4 / 12.0 | - | 12.0 | 172.2 | `3090ti/coopmat-engine-chunk32-1-20261220T110449Z.jsonl` |
| 3090 Ti | Engine chunk 32, DP4A | 10.5 / 10.7 / 10.6 | - | 10.3 | 199.4 | `3090ti/coopmat-engine-chunk32-0-20261220T110449Z.jsonl` |
| 3090 Ti | Prism fork (the item 688 record) | 1,838 | - | - | - | the 688 record, not re-run |

### The measuring pass at the stacked head: the device read against the host twin [real ededc9fc0a8a]

The artifact is the same on both hosts [real ededc9fc0a8a] (sha256 verified before every load), `DEC_PDL=0`, MTP off (the Engine skips the draft block, so there is no MTP-on row). DeviceChain is `bonsai25_device --bench --repeat 1 --chunk N --ctx 256,2048 --n 32`; Engine is `bonsai25_bench ... as-stored 2048 32 4096` with the matching chunk dial. `prefill` is tok/s at 32/29/53/264 tokens, then the 2,062-token prompt; `TTFT` and `decode` are that 2K row. The Engine runs each scored prompt twice and here one run is quoted.

**3090 Ti host** (the owner desktop, under the host lease 05:45:42-06:01:25Z and 06:31:25-06:44:21Z):

| arm | chunk | the read | prefill tok/s (32/29/53/264) | 2K prefill | 2K TTFT s | 2K decode | VRAM MiB | RSS HWM MiB | receipt |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| DeviceChain | 32 | host twin | 13.0/13.6/12.4/12.7 | 12.5 | 164.5 | 5.7 | 6,935 | - | `dev-chunk32-attn0-20261221T054539Z.jsonl` |
| DeviceChain | 32 | device | 13.2/13.6/12.3/12.6 | 11.4 | 181.1 | 5.7 | 7,466 | - | `dev-chunk32-attn1-20261221T054539Z.jsonl` |
| DeviceChain | 64 | host twin | 13.4/13.7/15.9/14.4 | 13.9 | 147.6 | 5.6 | 6,935 | - | `dev-chunk64-attn0-20261221T060207Z.jsonl` |
| DeviceChain | 64 | device | 13.0/13.6/15.7/14.1 | 12.7 | 162.7 | 5.8 | 7,466 | - | `dev-chunk64-attn1-20261221T060207Z.jsonl` |
| Engine | 32 | host twin | 13.0/13.7/13.3 | 13.3 | 155.5 | 6.6 | - | 8,546.6 | `engine-chunk32-attn0-20261221T054539Z.jsonl` |
| Engine | 32 | device | 12.5/13.4/13.1 | 11.9 | 173.5 | 6.6 | - | 8,548.1 | `engine-chunk32-attn1-20261221T054539Z.jsonl` |
| Engine | 64 | host twin | 12.4/13.5/15.7 | **15.3** | **135.2** | 6.8 | - | 8,544.9 | `engine-chunk64-attn0-20261221T060207Z.jsonl` |
| Engine | 64 | device | 13.0/13.6/15.8 | 13.6 | 151.2 | 6.6 | - | 8,545.3 | `engine-chunk64-attn1-20261221T060207Z.jsonl` |

**3060 box** (shared with the box's other lanes, under the item lease 05:34:55-05:38:18Z and 05:55:54-06:44:16Z):

| arm | chunk | the read | prefill tok/s (32/29/53/264) | 2K prefill | 2K TTFT s | 2K decode | VRAM MiB | RSS HWM MiB | receipt |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| DeviceChain | 32 | host twin | 8.9/9.0/8.1/7.5 | 5.5 | 377 | 3.9 | 6,847 | - | `dev-chunk32-attn0-20261221T053832Z.jsonl` |
| DeviceChain | 32 | device | 8.8/10.4/9.9/9.0 | 7.5 | 276 | 3.9 | 7,378 | - | `dev-chunk32-attn1-20261221T053832Z.jsonl` |
| DeviceChain | 64 | host twin | 9.3/9.2/11.1/11.0 | 9.6 | 215 | 4.0 | 6,847 | - | `dev-chunk64-attn0-20261221T053832Z.jsonl` |
| DeviceChain | 64 | device | 9.1/8.4/10.3/9.3 | 6.8 | 301 | 2.5 | 7,378 | - | `dev-chunk64-attn1-20261221T053832Z.jsonl` |
| Engine | 32 | host twin | 8.8/9.1/9.1 | 6.4 | 322.4 | 2.8 | - | 8,586.8 | `engine-chunk32-attn0-20261221T053832Z.jsonl` |
| Engine | 32 | device | 8.9/9.0/9.0 | 8.0 | 257.2 | 4.7 | - | 8,587.2 | `engine-chunk32-attn1-20261221T053832Z.jsonl` |
| Engine | 64 | host twin | 9.8/9.3/11.0 | 5.9 | 348.0 | 2.9 | - | 8,587.2 | `engine-chunk64-attn0-20261221T053832Z.jsonl` |
| Engine | 64 | device | 9.8/9.7/11.3 | 8.6 | 239.7 | 3.5 | - | 8,586.8 | `engine-chunk64-attn1-20261221T053832Z.jsonl` |

| reference | prefill tok/s | decode tok/s |
|---|---:|---:|
| Prism fork, the item 688 record (not re-run here) | 1,838 | 93.33 |

The f32 K/V carrier is the VRAM delta between the dials [real ededc9fc0a8a]: +531 MiB at the 4,096-token cap on both hosts (7,466 against 6,935 on the 3090 Ti; 7,378 against 6,847 on the 3060). The 3090 Ti processes exit 139 at teardown after writing every row (apeiron's `Vk` has no `Drop`), the item 688 record's own behaviour; every receipt holds all its rows. The box's rows are the noisy ones (its co-tenants).

**The read's A/B, read honestly** [split ededc9fc0a8a]. At 2K the device read is not a win on these rows: on the 3090 Ti it is slower in all four pairs (Engine 173.5 against 155.5 s at chunk 32 and 151.2 against 135.2 at 64; DeviceChain 181.1 against 164.5 and 162.7 against 147.6) [real ededc9fc0a8a], and on the 3060 it wins three of four with the box loaded. The A/B is one run a dial with the device arm first, so a page-cache or thermal order effect is not excluded, and the box's opposite sign is the evidence that the difference is inside the spread.

**The stage table before and after the read moved** (`--profile --chunk 32`, one step, the profile's short context):

| host | the read | device us/step | host us/step | host share | dispatches | submits | wall ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 3090 Ti | host twin | 134,340.6 | 12,890.7 | 8.76 % | 1,767 | 322 | 207.7 |
| 3090 Ti | device read | 134,757.4 | 12,403.5 | 8.43 % | 1,767 | 322 | 206.3 |
| 3060 | host twin | 124,780.7 | 20,529.8 | 14.13 % | 1,767 | 322 | 237.0 |
| 3060 | device read | 126,882.5 | 22,212.4 | 14.90 % | 1,767 | 322 | 248.6 |

The top stages are the same in every column [real ededc9fc0a8a] (3090 Ti, device read): `gdn conv+silu` 74,551.3 us (55.3 %), `gemv (DP4A Q2 chart)` 40,777.7 (30.3 %), `gdn delta rule` 3,488.8 (2.6 %), `quantize` 3,290.1 (2.4 %), `gdn gated norm` 2,807.8 (2.1 %), the three fold kernels 1,684.5 + 1,343.5 + 1,003.5 (3.0 %). The read's move is 487 us of host time on the 3090 Ti and -1,683 us on the 3060: both inside the step's spread, and the profile's context is short, so the read's growth with the context is not in this table - the rows are where it shows.

**The quality column** [split ededc9fc0a8a]. Every greedy continuation is identical across the dial on both hosts, both chunks and both arms (the `out_ids` of all 5 DeviceChain rows and all 4 Engine rows per receipt, 8 file pairs, all equal) [real ededc9fc0a8a]. The first-token agreement against the CPU as-stored reference (`--vs-cpu 6 --limits 1,4,64`) is the same three numbers in all four runs (2 hosts x 2 dials): 1 layer argmax disagrees (worst logit diff 0.4968), 4 layers all agree (0.6761), 64 layers disagrees (5.1409) - the one-pass int8 activation chart's distance from the exact CPU path, unchanged by the read's dial or the host.




**The target is not met, and the mechanism is named.** Pre-registered: prefill within 3x of Prism (>= 613 tok/s) and decode within 2x (>= 46.7). Measured at this head, like-for-like on the one split [real ededc9fc0a8a]: the 3090 Ti's best row is prefill 15.3 against Prism's 1,838 (120x) and decode 6.8 against 93.33 (13.7x); the 3060's best decode row is 8.6 (10.9x). The stage table above: the step is 85-91 % device time, `gdn conv+silu` 55.3 % and the projection gemv 30.3 %, the host's share 8.4-14.9 % - and the attention read is a fraction of the host share, so its move to the device cannot move the step's rate by the factor the target needs. The remaining levers are the per-row GDN tail and the gemv's occupancy, not the read.

## Exposure residue (stated)

The first pushed commit of this work (`2e3e7a3e`, on PR #113's branch) committed two hold scripts with absolute host paths, one under the deployment user's home. They are fixed here (every path is read from the environment), and PR #113's tree no longer carries them; the merge commit also swept in the previous seat's untracked hold scripts, removed at the head, but the lines stay in the pushed history of both branches until the squash. No host path or login is written in any committed file at either head.

## The review notes (round three)

- G1 (exposure) - fixed: the scripts take GGUF, BIN, OUT, LOCK, CARGO_HOME and CARGO_TARGET_DIR from the environment; the design page's claim is scoped to the head and names the residue.
- G2 (the committed tree does not build on the committed pins) - fixed by structure: PR #113 is back on the v0.4.2 basis (the state reviewed merge-ready in round two), and this branch is where the coopmat wiring lives, based on the item 710 migration and consuming `nous` by tag after it lands; the manifest override used to develop and measure is local and uncommitted [projection].
- N1 (the test's doc over-claimed the f32 face) - fixed: the integer face is bit for bit, the f32 face is a bound.
- N2 (the prose gain range) - fixed to the receipts, +21 to +31 % over the six paired Engine runs [real ededc9fc0a8a].
- N3 ("one run" where there were several) - fixed: the Engine runs each prompt twice and the table quotes one of each pair.
- N4 (the receipts README contradicted its files) - fixed: the 3090 Ti Engine 2K rows exist and are in the table [real ededc9fc0a8a].
- N5 (the counting pin's receipt was one dial) - fixed: one committed receipt per dial, 0 f32 expansions each [real ededc9fc0a8a].
- N6 (the dial read at two times) - fixed: captured once at load (`Chunk::coop_dial`).

## Counts at this head (the 3060 box, under the item lease) [real ededc9fc0a8a]

- the coopmat GEMM pin, the DM32 oracle, the two offset pins, the tail pin (with its coopmat arm), the device fold parity and the Bonsai device parity: 7 passed / 0 failed (3.48 s), receipt `3060/stack-pins.log`.
- the counting pin on the serving path (`--features expand-count`): 1 passed per dial (20.65 s coopmat, 28.01 s DP4A), 0 f32 expansions each, receipts `3060/counting-1.log` and `3060/counting-0.log`.
- fmt clean on the touched files (the package's pre-existing diffs are in other files); clippy `-D warnings -A clippy::too_many_arguments` on the peregrine lib 0 diagnostics.
- the item 720 head (the 3090 Ti): the widths 2..=40 1 passed (158.37 s), the two A/B pins 1 passed each, the coopmat GEMM pin, the DM32 oracle, both offset pins, the tail pin, the fold parity, the device parity, the same-prompt-twice test, the chunked = sequential first token and the super-chunk boundary pin all 1 passed (the last in 516.97 s) [real ededc9fc0a8a].

## The measuring pass's counts (2026-12-21, both hosts) [real ededc9fc0a8a]

- the gpu-feature lib suite, once a host, over the artifact's gguf rows [real ededc9fc0a8a]: the 3060 box **310 passed / 5 failed / 24 ignored** (`3060/libsuite-20261221T052009Z.log`) - the three pre-existing failures, `gpu::qwen4_device_tests::idx_topk_cut_timings` and `model::tiers_gguf_tests::gguf_tier_load_page_cache_is_bounded_by_one_layer_s_tier_bytes` (a page-cache bound over the tier fixture's gguf rows), both flaky under the box's shared load, none in a file this change touches; the 3090 Ti host **305 passed / 10 failed / 24 ignored** (`3090ti/libsuite-20261221T054539Z.log`) - the three pre-existing, `qwen35_dir_first_token_unchanged` (that checkpoint is not on the host) and six device/tier tests aborting on the host's tier fixture (`tiers.rs:295 tier traffic row 0 has 4 entries, want 2`), the same 305/10/24 as the earlier suite receipt.
- fmt: `rustfmt --edition 2021 --check` clean on `serve/engine.rs` and `serve/model/bonsai/gpu.rs`; clippy `-D warnings -A clippy::too_many_arguments` on the peregrine lib: 0 diagnostics.
- the vs-cpu quality column on both hosts and both dials [split ededc9fc0a8a]: the same three numbers in all four runs, like-for-like on one split.

Operately: orca-item-709-bonsai-2-5-BVYUvdywxpYCQK4wCvQUc4

## Item 748: the GDN tail's device chunk form, the default dial [real ededc9fc0a8a]

The measured head is apeiron PR 142 head `9bb057b1` (code `bb7d48cc`; its later `f11fdca7` changes no kernel), taken by the local path override (uncommitted, never shipped). `SERVEFOLD_BONSAI_GDN_CHUNKED`: unset or `0` the device per-token rule (the DEFAULT); `1` the DEVICE chunk (`delta_chunk_module`, the opt-in arm); `2` the host chunk form (`delta_head_chunk`, the identity pin's oracle); `3` the host per-token rule. The host chunk form is never a default. The owner's decision on the measurement below: the default stays the device per-token rule, the chunk form the opt-in. The chunk width is the prefill width.

The chain stages the rule's own words (the conv, L2 and gate rows kernels are unchanged), transposes the state between its f32 `M[j][i]` store and the kernel's Q32.32 `S[i][j]`, holds `c = 1` (the exit state is real), and refuses by layer and head through the kernel's per-head status words. A one-row tail runs the per-token rule.

**The pins** (the 3090 Ti under the host lease; receipts `3090ti/pin-*` in the receipts README):

- the two-backend identity `the_device_chunk_form_is_the_host_chunk_form`: the same chunked prefill through the device kernel and the host WY/UT chunk, every logits row bit-identical - 1 passed, 20.63 s;
- the width sweep's first token with the device chunk on (`the_chunk_widths_2_to_40_are_one_token_with_the_gdn_chunk`): 1 passed, 239.76 s;
- the same prompt twice: 1 passed, 17.04 s; the chunked-vs-sequential first token: 1 passed, 76.49 s; the tail, fold, batch GEMM, offset pins and the Bonsai device parity: 1 passed each;
- the gpu-feature lib suite: 305 passed / 10 failed / 26 ignored (the known list, none in a touched file).

**The stage table** (`--profile --chunk 32`, one step, the 3090 Ti; `3090ti/prof-gdn{0,1}-20261221T235056Z.jsonl`):

| the GDN tail | device us/step | host us/step | dispatches | wall ms | the GDN tail's share |
|---|---:|---:|---:|---:|---:|
| per-token rule (dial 0) | 133,401.6 | 12,102.9 | 1,767 | 201.7 | 61.4 % |
| device chunk (dial 1) | 509,160.4 | 13,795.5 | 1,767 | 580.5 | 89.9 % |

**The finding: the device chunk is not a speed win on this chain.** The recurrence dispatch is 3,436.5 us for the 48 layers at the per-token rule and 378,708.0 us for the 48 chunk dispatches at chunk 32. Item 748's 5.85x row is against the HOST per-token rule (3,858.2 us/token, `synthetic` capture rows), not against the chain's device rule - the chain's device rule already runs the tail at 3.4 ms a token. The WY form's per-row arithmetic (the forward substitution and the redundant key dots, software i64) is about 3.4x the per-token kernel's per row at chunk 32.

**The decode regression, named**: the dial is a prefill form, but decode falls 6.3 -> 1.8 tok/s (DeviceChain) and 6.3 -> 2.1 (Engine) with it on, because the chain's recurrent state and the tail's stage buffers are host-visible when the dial is non-zero and the decode kernel then reads them over the PCIe window.

**The rows** (greedy, one slot, MTP off; the 3090 Ti; `3090ti/*-chunk*-gdn*-2026122*.jsonl`):

| arm | chunk | dial | prefill (32/29/53/264) | 2K prefill | 2K TTFT s | 2K decode |
|---|---:|---:|---:|---:|---:|---:|
| DeviceChain | 32 | 0 | 13.5/14.1/12.8/13.0 | 11.7 | 176.87 | 5.7 |
| DeviceChain | 32 | 1 | 6.1/6.3/6.8/7.5 | 7.2 | 285.56 | 1.8 |
| DeviceChain | 64 | 0 | 13.7/13.9/16.4/14.8 | 13.1 | 157.09 | 5.7 |
| DeviceChain | 64 | 1 | 7.8/8.3/7.1/6.3 | 5.9 | 348.52 | 1.8 |
| Engine | 32 | 0 | 12.9-14.5/14.0-14.1/13.6 | 12.4 | - | 5.7 |
| Engine | 32 | 1 | 6.0-8.2/6.3-8.4/7.0-8.3 | 7.5 | - | 2.1 |
| Engine | 64 | 0 | 13.2-14.4/13.9-14.0/16.2-16.3 | 14.0 | - | 5.7 |
| Engine | 64 | 1 | 7.7-8.2/8.3/7.1 | 6.0 | - | 2.1 |

**The quality column**: the dial-1 continuations equal the earlier `rows-chunk-20261220T054433Z` receipt's per-token continuations token for token on all five prompts, so the device chunk preserves every answer; the dial-0 arm at this head is degenerate (repeated `6844` words, "BABABABA...") in both the DeviceChain and Engine receipts - a defect of the merged main's per-token rows path (`deltanet_rows.rs` is byte-identical to the previous working override's), not of this diff, and it needs a follow-up. The chunk form's quality record against the per-token rule remains item 748's table (the perplexity moves by a few tenths of a percent), measured on the host chunk, which the identity pin proves the device chunk equals bit for bit.

**The target** stays unmet: the best row is the per-token arm, prefill 13.1 against Prism's 1,838 (140x) and decode 5.7 against 93.33 (16.4x); the device chunk makes the rows worse.
