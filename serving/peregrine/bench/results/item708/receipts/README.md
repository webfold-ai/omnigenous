# Item 708 - the routed experts on device, AS STORED, through the carriers the basis serves their types with

Operately: `orca-item-708-the-8GDIsybudilKKFjeSGUYN` (Orca item 708).
Branch `yokoszn/item708-experts-on-device` (draft PR 111), standing on main `3c11335c` through two
merges of main into the branch - `4de3ce62` (the item 710 merge: apeiron and nous both by tag
`v0.5.0`), then `3c11335c` (the item 710 receipts docs; the one `.rs` line that merge changes is a
doc comment, so the code the pins and rows measured is the code at the head) - a literal rebase
would need a force push, which the harness refuses. The branch's first head stood on
`19990924` (apeiron `v0.4.2`) with the nous migration recorded as a patch; that patch is dropped
here (its content is on main). Nothing merges by this lane.

**Every number in this README is read from a committed receipt under
`serving/peregrine/bench/results/item708/receipts/`, and `check_readme_numbers.py` (committed, its
run in `check-output.txt`) finds each one there.** The rows are the bench's own JSON (`rows-3060/`,
`rows-3090ti/`), the pool's and the chunk placement's stderr lines beside them, the device tests'
logs under `gate/`, and the item 710 reference rows quoted from that item's receipts under
`item710-merge-gate/`.

## The measured gap this item answers

The item 710 merge gate measured the UD-Q4_K_M 2K prefill on the RTX 3060 at **5.5647 tok/s**
through the device chain with the routed experts on the host (the host expert loop through the IQ4
carrier and the as-stored Q5_K and Q8_0 paths), against llama.cpp b13171 at **336.0 tok/s** prompt
rate on the same card and file [receipt: `item710-merge-gate/ud-pin-2k.rows.jsonl`,
`item710-merge-gate/llama-b13171-2k` - the item's own README names 4.3-4.7 s of every 8.5-8.9 s
chunk as the routed experts]. The routed experts are the host seam the chunk prefill pays for every
chunk; the 8 GB card cannot hold the 41 layers x 256 experts, so the pool serves what it holds and
the rest stays on the host. This branch moves the pooled experts onto the device through the
carriers that serve their types **as stored** (owner law, item 523: the stored block is the carrier
and nothing dequantizes on the serving path), one expert set at a time.

## The as-stored device entries at the tag (read from `v0.5.0` before the code)

The entry per type is the basis's own at `v0.5.0` (`nous/src/gpu/simt/dp4a.rs`,
`nous/src/gpu/nn/coopmat_gemm.rs`, `nous/src/gpu/decode/pack.rs`):

| type | the chart (the basis's packer) | the carrier | read by (batch) | read by (row) |
|---|---|---|---|---|
| Q4_K (the passthrough face) | `q4k_gpu_chart` (peregrine's, the host passthrough's own `(d, lo)` folds) | `Q4` | the batch-tiled DP4A GEMM, the coopmat GEMM | the row DP4A kernel |
| Q8_0 | `pack_q8_0_raw`: the signed codes re-based by one XOR, `dm = f16(d) \| f16(-128·d)` exact | `Q8` | both | the row DP4A kernel |
| Q5_K | `pack_q5_k_raw` (PR 136): the six-word as-stored chart, `(f16 d, f16 dmin)` | `Q5K` | **none** - `gemv_dp4a_batch` refuses it by name (`refuse_q5_k`), the coopmat GEMM refuses it | the row DP4A decode kernel (`gemv_dp4a_dyn`) |
| IQ4_XS | `pack_iq4_xs_raw`: the nibble plane over the fixed `IQ4_NL` lattice, `f16(d) \| sub<<16 \| sub<<24` | `IQ4_XS` | the coopmat GEMM (`SPEC_IQ4XS`; the batch DP4A refuses every lattice carrier by name) | the row DP4A decode kernel's lattice arm |
| IQ4_NL | `pack_iq4_nl_raw`: the same nibble plane, unit sub-scale | `IQ4_NL` | the coopmat GEMM (`SPEC_IQ4NL`) | the row kernel's lattice arm |
| IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS / IQ3_S / IQ1_M | their `pack_iq*_raw` | the lattice carriers | none | the row kernel's lattice arm |
| Q6_K | the per-16 chart of `gpu_q6` (the file's `f16 d` and int8 scales carried raw) | `Q8` packing, `q6` face | none | `gpu_q6`'s per-16 gemv |
| anything else | - | - | refused BY NAME: the expert stays on the host fastrow, the line names the type | |

Confirmed at the tag: the item 708 lane's reading at `v0.4.2` (the batch DP4A kernel refusing the
Q5 carrier by name) holds - `gemv_dp4a_batch_module` asserts `!carrier.is_lattice()` and calls
`refuse_q5_k` before emitting. The `Q5_K`-to-`Q8` re-chart (`native_gpu_chart`) and the `Q6_K`
dequant fallback are no longer an expert path (`proj_chart_host` routes the native faces through
the table above); `native_gpu_chart` itself is untouched - item 831 owns it for the dense faces.

## The UD-Q4_K_M file's expert types (from the header, `gguf-types-by-family.py`)

| family | layers | type |
|---|---|---|
| `ffn_gate_exps` / `ffn_up_exps` | 24 | Q4_K |
| | 9 | Q5_K |
| | 8 | IQ4_XS |
| `ffn_down_exps` | 33 | Q5_K |
| | 8 | Q6_K |

So no expert of this file has a down projection a batch kernel reads: the batch path serves the
gate/up of every layer on the device and the down projection per routed row through the row
kernel (Q5_K as stored) or the per-16 gemv (Q6_K), the down chart copied row by row from the batch
scratch behind transfer/compute barriers.

## The design

**`proj_chart_host`** (`gpu_pool.rs`) builds every native face as stored (the table above); the
refusal is by name and the expert stays on the host fastrow.

**`batch_steps`** picks the entry per projection: `BatchKind::{Dp4a, Coopmat, Rows}`. A plain
Q8/Q4/Q2 chart rides the batch-tiled DP4A GEMM; the IQ4 pair the cooperative-matrix GEMM with its
fused SwiGLU epilogue (when the device carries the int8 16x16x32 shape - `Vk::has_coopmat` - and
the shapes fit its tiles: `2·dff % 128 == 0`, `dff % 64 == 0`, `hidden % 64 == 0`); a chart no
batch kernel reads rides the expert's own row gemv once per routed row, its activation or down
chart copied from the batch scratch into the pool's per-row windows (`xs_words`/`xs_sum`/
`xs_scale`, `xsq_words` for the per-16 Q6_K gateup, `slot_words`/`slot_sx`/`slot_xs` for the
down) behind transfer/compute barriers. Every path is as stored: the activation is the only thing
quantised, from the rows (`quantize_rows`, the convention `quantize_h2` established).

**`vram_routed_batch`** (`gpu_pool.rs`) and the seam in `gpu_chunk.rs` (`SERVEFOLD_EXPERT_BATCH`,
default on): every distinct expert of a layer is offered to the pool; the ones it holds run their
rows through the path above and are folded into the chunk's `routed_out` with the router weight;
the returned ids are the experts the host fastrow skips. Residency is the existing policy (FILL,
the sampled trickle, eviction inside `admit`, refusal by name).

**`SERVEFOLD_VRAM_POOL_ROWS=0`** keeps the per-ROW pool chain (the decode step's expert seam and
the shared pair's ride with it) on the host while the chunk prefill's batch path keeps the pool -
the serving configuration this item recommends for the 8 GB card (the rows below say why). The
default keeps the item 659 behaviour.

## The pins at the head

| pin | result | receipt |
|---|---|---|
| `batched_device_experts_pin_the_host_fold` (the tiny qwen4 fixture, RTX 3060) | **PASSED**: boundary max \|device-cpu\| **1.587e-4 of scale 8.529e-3** (the chain's own chunked number: the batched experts add nothing), first id device 9 cpu 9, determinism maxabs 0.0 | `gate/device-20261224T020506Z/` |
| the seven `gpu_chunk` pins (fixture) | **7 passed / 0 failed** | `gate/device-20261224T020506Z/` |
| the pool's device chain pins (`vram_pool_device_chain_weighted_sum_and_eviction`, `vram_pool_zz_static_placement_rows_match_the_resident_home_bit_for_bit`) | **2 passed / 0 failed**; `vram_pool_q6k_device_chain_and_gather_readback` and `vram_pool_chain_timing_per_hit_vs_batched` are `ignored` by their own gate ("needs a Vulkan device (desktop); the build box skips") | `gate/device-20261224T051808Z/` |
| `same_prompt_twice_is_bit_identical_on_the_real_checkpoint` (UD-Q4_K_M, 32 tokens, tmax 4096) | **PASSED**: 0 of 248320 boundary logits differ | `gate/device-20261224T051808Z/` |
| **the real-file seam pin** `device_experts_reproduce_the_host_expert_seam_on_the_real_file` (UD-Q4_K_M, the 32-token arithmetic prompt, chunk 64, the device expert seam against the host expert seam on the same device chain, the gate asserted armed) | **PASSED with the pool armed** (the chunk line: 954 rows on the device): the first greedy id equal, **14 of 16** ids agree (device [..., 283, 220] against host [..., 13, 561] - the chain's own arm-to-arm band on this prompt: C-seq against C-auto reads the same two ids); boundary max \|device - host\| 5.642e0 of a 2.004e1 row scale (28.16 %); the host chain's first id 4754 beside the device chain's 760, printed and not asserted | `gate/device-20261224T070052Z/` |
| the serial gpu-feature lib suite | dies with the teardown SIGSEGV at `serve::gpu_chunk::tests::a_second_width_in_one_context` on main too (the item 710 merge gate's `suite.out`); the device tests are run one process each, as that gate ran them | `gate/serial-lib-suite.log` |

The seam pin's first version compared two host seams: the decode steps after the prefill opened the
pool gate on the first run with the pool env unset (`Gate::Closed` forever), so the second run
served 0 rows on the device (`gate/device-20261224T051808Z/`, the chunk line's "0 rows on the
device"). The committed pin keeps the per-row chain off for both runs (`SERVEFOLD_VRAM_POOL_ROWS=0`)
and asserts the gate armed after the device run (`gpu_pool::pool_armed`).

## The rows - the RTX 3060 (the build box)

The bench's own rows (`qwen4_e3a_bench`, the gpu feature, the serving build at this branch's
library - `gate/bench-binary.sha256`). **B** = the pool armed (`SERVEFOLD_VRAM_POOL=1`,
5,000,000,000 B requested, clamped to the device's ceiling of 5,439,166,944 B) with the batch path
on and the per-row chain on; **B2** = B with `SERVEFOLD_VRAM_POOL_ROWS=0` (the per-row chain off:
the decode step's expert seam on the host, the batch path on); **C** = the item 710 device chain
(the experts on the host, `SERVEFOLD_EXPERT_BATCH=0`, the pool off); **HOST** = the as-stored host
chain (no device). The file's sha256 `d37d19099ff3` / `419b93856e79` on every run [receipt: the
`load` rows' `gguf` and the SHA256SUMS in `rows-3060/summary.log`]; split 9b4490db3a8a where the pin
applies; the prompts are the bench's own texts (`rows-3060/prompts-*.json`). `seq` is the
per-token prefill (the decode step's seam - with the pool on, the per-row chain), `64` the chunked
prefill at 64 (the batch path's arm), `auto` the dial's own 64. "16" is the row's first 16 greedy
ids against C's row on the same prompt and arm family.

| pass | prompt | arm | TTFT ms | prefill tok/s | decode tok/s | VRAM used max MiB | first16 against C | load1 before |
|---|---|---|---|---|---|---|---|---|
| HOST | arithmetic~32 | seq | 8786 | 3.642 | 3.7371 | 2275 | [4754, 8944, 763, 220, 19, 17, 92, 248046, 198, 248044, 33, 923, 9655, 2786, 29, 248046] - `{"answer": 42}` | 5.00 |
| HOST | arithmetic~32 (the driver's second run) | seq | 12048 | 2.6561 | 3.1311 | 2275 | the same 16 | 10.28 |
| C | arithmetic~32 | seq | 4997 | 6.4032 | 5.3931 | 2281 | [760, 1156, 369, 9859, 264, 4145, 33633, 3296, 25, 220, 16, 478, 220, 16, 283, 220] | 8.35 |
| C | arithmetic~32 | auto | 4730 | 6.7653 | 5.1335 | 2281 | [760, 1156, 369, 9859, 264, 4145, 33633, 3296, 25, 220, 16, 478, 220, 16, 13, 561] - the chain's own two arms read 14 of 16 | 8.35 |
| B | arithmetic~32 | seq | 3710 | 8.6265 | 3.896 | 7178 | 0 of 16 - [90, 328, 8944, 763, ...]: the per-row chain flips the first token | 1.04 |
| B | arithmetic~32 | 64 | 5292 | 6.0469 | 3.6505 | 7178 | C-seq's 16, 16 of 16 | 1.04 |
| B | arithmetic~32 | auto | 3733 | 8.5711 | 4.5403 | 7178 | C-seq's 16, 16 of 16 | 1.04 |
| B2 | arithmetic~32 | seq | 7036 | 4.5481 | 5.0945 | 7190 | C-seq's 16, 16 of 16 | 7.55 |
| B2 | arithmetic~32 | 64 | 26855 | 1.1916 | 1.8534 | 7190 | C-seq's 16, 16 of 16 | 7.55 |
| B2 | arithmetic~32 | auto | 6181 | 5.1772 | 1.6396 | 7190 | C-seq's 16, 16 of 16 | 7.55 |
| C | arithmetic~256 | seq | 87092 | 3.0313 | 3.6654 | 2289 | the reference | 6.81 |
| C | arithmetic~256 | 64 | 46564 | 5.6697 | 4.1925 | 2289 | C-seq 4 of 16 (index 4) - the chain's own arms at 256 | 8.69 |
| C | arithmetic~256 | auto | 43510 | 6.0676 | 4.6854 | 2289 | C-seq 4 of 16 - the chain's own arms | 7.73 |
| B2 | arithmetic~256 | seq | 79322 | 3.3282 | 4.3601 | 7199 | C-seq's 16, 16 of 16 | 5.03 |
| B2 | arithmetic~256 | 64 | 43208 | 6.1099 | 3.4232 | 7199 | 1 of 16 at index 1 - [40, 628, 914, 1831, ...] | 7.72 |
| B2 | arithmetic~256 | auto | 49823 | 5.2987 | 1.8338 | 7199 | 1 of 16 - the same ids as the 64 arm | 8.92 |
| HOST | arithmetic~2048 | seq | 634441 | 3.2501 | 3.0009 | 2275 | [4754, 8944, 763, 220, 19, 17, 92, 248046, ...] - `{"answer": 42}` | 84.59 |
| C | arithmetic~2048 | seq | 377265 | 5.4657 | 5.1302 | 2275 | [760, 3296, 16561, 364, 279, 2542, 314, 220, 16, 22, 321, 220, 18, 19, 11, 864] | 1.26 |
| C | arithmetic~2048 | auto (item 710's row) | 262104 | 7.8671 | 5.6098 | - | the same 16 | - |
| B | arithmetic~2048 | seq | 382526 | 5.3905 | 4.2067 | 7169 | C-seq's 16, 16 of 16 | 6.02 |
| B2 | arithmetic~2048 | seq | 569555 | 3.6204 | 4.7521 | 2275 | C-seq's 16, 16 of 16 | 12.81 |
| B2 | arithmetic~2048 | 64 | 244283 | **8.441** | 4.2379 | 7201 | C-seq's 16, 16 of 16 | 8.01 |
| C | format~2048 | seq (item 710's row) | 374034 | 5.5049 | 5.2997 | - | [760, 1156, 579, 9640, 369, 264, 2612, 314, 26548, 8240, 369, 25, 18773, 1, 198, 92] | - |
| B | format~2048 | seq | 326489 | 6.3065 | 6.2531 | 7169 | 2 of 16 - [760, 1156, 369, 9859, 364, 264, 1965, 421, ...]: the chain's sensitive prompt | 8.24 |
| C | coding~2048 | seq (item 710's row) | 369093 | 5.565 | 5.0262 | - | [71093, 12305, 198, 727, 884, 2784, 11, 292, 1590, 198, 262, 460, 264, 478, 292, 198] | - |
| B | coding~2048 | seq | 322644 | 6.3662 | 3.4441 | 7169 | 16 of 16 | 8.48 |
| B | arithmetic~8192 | seq | 1598872 | 5.1349 | 4.0796 | 7341 | [760, 3296, 369, 9859, 364, 279, 2542, 314, 220, 16, 22, 321, 220, 18, 19, 11] - 2 of 16 with C's 2K row (no C row at 8K) | 4.29 |
| B2 | arithmetic~8192 | 64 | 1340249 | **6.1257** | 2.2717 | 7374 | [760, 3296, 16561, 364, 264, 2542, 11, 748, ...] - 4 of 16 with C's 2K row (no C row at 8K) | 1.71 |

[receipts: `rows-3060/HOST-32.rows.jsonl`, `rows-3060/C-32.rows.jsonl`, `rows-3060/B-32.rows.jsonl`,
`rows-3060/B2-32.rows.jsonl`,
`rows-3060/C-256.rows.jsonl`, `rows-3060/B2-256.rows.jsonl`, the `C-256`/`B2-256` `.vram` samplers and `prompts-256.json` beside them, `rows-3060/HOST-2k.rows.jsonl`, `rows-3060/C-2k-seq.rows.jsonl`,
`rows-3060/B-2k-seq.rows.jsonl`, `rows-3060/B2-2k-seq.rows.jsonl`, `rows-3060/B2-2k-64.rows.jsonl`,
`rows-3060/B-2k-format.rows.jsonl`, `rows-3060/B-2k-coding.rows.jsonl`,
`rows-3060/B-8k-seq.rows.jsonl`, `rows-3060/B2-8k-64.rows.jsonl`, the `*.vram` samplers beside them; the rows marked "item 710's"
are that item's merge gate's own (`item710-merge-gate/ud-2k-seq-format.rows.jsonl`,
`item710-merge-gate/ud-2k-seq-coding.rows.jsonl`, `item710-merge-gate/ud-2k-auto-arithmetic.rows.jsonl`).]

llama.cpp b13171 beside the chain on the same card, file and prompt texts (the item 710 CUDA build
in the box's tmpfs, `llama-cli` 3699fec9f6212d40, `-ngl 10`, temp 0, 32 new tokens): at 2K
**prompt 238.2 t/s, generation 8.3 t/s**, the answer `{"answer": 42}`; at 8K **prompt 402.1 t/s,
generation 8.9 t/s**, the same answer; VRAM used max 6749 and 6759 MiB [receipts:
`rows-3060/llama-b13171-2k.out`, `rows-3060/llama-b13171-8k.out`, `rows-3060/llama-2k.vram`,
`rows-3060/llama-8k.vram`]. The 2K rate is below the item 710 merge gate's 336.0 (that hold read load
2.33; this one ran at load 9.32 beside two other lanes' builds). The item 710 gate's own 32-token
row, 27.1 prompt and 8.9 generation, stands as the 32-token reference [receipt:
`item710-merge-gate/llama-b13171-greedy-32`].

**The pool on the 3060** (`rows-3060/B-2k-format.rows.err`): armed at a 5,000,000,000 B budget
against a 5,439,166,944 B ceiling (the chain's dense face 2,334,975,520 B, the margin
1,073,741,824 B); FILL admitted **1,975 experts (4,853,850,112 B)** within the prompt's first
layer-calls and then **refused by name** ("a fresh expert set is 3088384 B; the pool holds
4998160448 B of a 5000000000 B budget and the device has 441006496 B left"), with **0 evictions**
for the rest of the prompt; the hit rate rose to **66.3 %** by step 87296 (462,965 hits / 235,403
misses) and stayed there. The chunk placement line of the 32-token chunk with the batch path
(`rows-3060/B-32.rows.err`): wall 3702.4 ms, device submits 390 (849.3 ms), host seams 2816.5 ms,
of which the routed experts 631.9 ms over 579 rows on the device, the router 40.2 ms, the PLE
63.9 ms. The steady 2K chunks with the batch path (`rows-3060/B2-2k-64.rows.err`, 33 chunk lines):
the first 29,132.8 ms (the FILL), then 5,624.5 to 7,584.8 ms a 64-row chunk, 1,600.6 to 2,376.0 ms
of device submits, 3,912.3 to 5,104.3 ms of host seams, of which the routed experts 1,020.7 to
1,888.7 ms.

**The co-tenants.** Every row names them (`beside_before`/`beside_after` in its JSON). The B2-32
and B2-2k-seq rows ran beside two other lanes' `rustc` builds at load1 7.55 to 12.81 - the B2-32
`64` arm's 26,855 ms TTFT and its `64`/`auto` decode rates (1.85 and 1.64 against C's 5.13 to
5.39) are that load's: the decode step's expert seam was on the host in B2 and the host was
saturated.

## The rows - the RTX 3090 Ti (the desktop host)

The desktop host has 14.9 GB of RAM against the model's 23.7 GB resident size, so its rows run
through `SERVEFOLD_MOE_TIERS=100000000` (50 experts a layer resident on the host, the rest read
from disk at 3.8 ms an expert - `rows-3090ti/B-32.rows.err`) with the pool's budget at
18,000,000,000 B (its ceiling 22,348,503,520 B); the lease is the host's shared
`<desktop-home>/gpu.lock` behind the 12,000 MiB `MemAvailable` gate and a 14,000 MiB VRAM-free floor
(`rows-3090ti/summary.log` names every reading). The bench is the same source built on the host
(8f653d6e0d90694d); the llama.cpp reference is the 3060's own b13171 CUDA build streamed to the
host (`rows-3090ti/summary.log`).

| pass | prompt | arm | TTFT ms | prefill tok/s | decode tok/s | VRAM used max MiB | first16 against C |
|---|---|---|---|---|---|---|---|
| HOST | arithmetic~32 | seq | 10223 | 3.1301 | 3.127 | 2349 | [4754, 8944, 763, 220, 19, 17, 92, 248046, ...] - `{"answer": 42}` |
| C | arithmetic~32 | seq | 14911 | 2.1461 | 3.757 | 2349 | [760, 1156, 369, 9859, 264, 4145, 33633, 3296, 25, 220, 16, 478, 220, 16, 283, 220] |
| B | arithmetic~32 | seq | 28797 | 1.1112 | 4.1493 | 16702 | 14 of 16 ([..., 13, 561]) |
| B2 | arithmetic~32 | seq | 15954 | 2.0058 | 3.1384 | 10805 | 16 of 16 |
| B2 | arithmetic~32 | 64 (the first chunk: the FILL) | 28610 | 1.1185 | 4.5843 | 10805 | 16 of 16 |
| B2 | arithmetic~32 | auto (the pool already full) | 2003 | **15.9755** | 5.3715 | 10805 | 16 of 16 |
| C | arithmetic~2048 | seq | 279056 | 7.3892 | 4.3002 | 2349 | [760, 3296, 16561, 364, 279, 2542, 314, 220, 16, 22, 321, 220, 18, 19, 11, 864] |
| B2 | arithmetic~2048 | 64 | 170921 | **12.064** | 3.1801 | 18114 | 14 of 16 ([..., 17, 18, 11, 864]) |
| B2 | format~2048 | 64 | 166427 | **12.3718** | 3.8699 | 17663 | 8 of 16 with C's seq row (the chain's sensitive prompt) |
| B2 | coding~2048 | 64 | 174634 | **11.7618** | 3.4656 | 19330 | 16 of 16 |

[receipts: `rows-3090ti/HOST-32.rows.jsonl`, `rows-3090ti/C-32.rows.jsonl`,
`rows-3090ti/B-32.rows.jsonl`, `rows-3090ti/B2-32.rows.jsonl`, `rows-3090ti/C-2k-seq.rows.jsonl`,
`rows-3090ti/B2-2k-64.rows.jsonl`, `rows-3090ti/B2-2k-format.rows.jsonl`,
`rows-3090ti/B2-2k-coding.rows.jsonl`, the `*.vram` samplers beside them. The host's 8K row ran (`B2-8k-64`, chunk 64) but its receipt files stayed on the host when it went dark, so the row is removed here until a receipt can be fetched - the 3060's 8K rows above are the receipted 8K.] **The host's RAM is the
3090 Ti row's bound:** the pool's FILL phase takes the process from 7,259.8 MiB RSS after the load
to an 11,530.5 MiB high-water mark and `MemAvailable` from 13,684 to 1,447 MiB, where the bench's
4,000 MiB floor stops the run before the next arm (`rows-3090ti/B-32.rows.jsonl`: the `floor`
row); the C and HOST rows at 32 stopped the same way before their `auto` arms (2,631 MiB).

llama.cpp b13171 beside the 3090 Ti rows: **NOT RUN** - the desktop host went dark before the
hold (the lane's script is committed at `rows-3090ti/desktop-09d-llama.sh`, the 3060's own b13171
CUDA build streamed to the host); the 3060's llama rows above stand as the reference.

## The reading

**What the seam does to the tokens.** On the real file the batched device experts reproduce the
host expert seam's first 16 greedy ids exactly where the chain itself is stable: at 32 tokens
(C-seq's 16 on both chunked arms, on both hosts) and on the arithmetic and coding prompts at 2K
(16 of 16); on the format prompt - the chain's sensitive one, where the item 710 merge gate
measured 11 of 16 between its own arms - the two seams agree on 2 of 16 at 2K on the 3060 (the
per-row path) and 8 of 16 on the 3090 Ti (the batch path); at 2K on the 3090 Ti the arithmetic row
reads 14 of 16. The chain's own two arms read 14 of 16 on arithmetic~32 (C-seq [..., 283, 220]
against C-auto [..., 13, 561]), and the real-file seam pin asserts exactly that band: the first
token equal and 14 of 16 [receipt: `gate/` - the latest `device-*` directory's `seam-pin` lines].
The int8 activation chart the device path quantises the rows into is the whole distance: the host
seam folds the exact as-stored dots of an f64 activation; the pin's boundary max |device - host|
reads 5.642e0 of a 2.004e1 row scale (28.16 %) - one logit of 248,320 after 40 layers, with the
first token and 14 of the 16 ids unchanged, and the quality column unmoved (the teacher-forced
read 9.1304 bits/token through B against 9.161 through C and HOST). **The chain's first token is
not the host chain's (760 against 4754) and that is not this seam's doing:** the device chain
with the experts on the host reads 760 too (every C row), the host chain and llama.cpp b13171
both answer `{"answer": 42}`, and the dense Q5_K faces are item 831's - as the item 710 rebase
note says. The per-ROW chain (the `seq` arm with the pool on) is a different matter: on the 3060
it flips the first token of arithmetic~32 (90 against 760), on the 3090 Ti it reads 14 of 16 -
another reason the dial defaults the serving configuration to `ROWS=0`.

**The 256-token rows** (the merged tree, the dispatch's TTFT-at-256 ask): the chunk width still
carries the arm - C's seq reads 3.0313 and its `auto` 6.0676 tok/s, B2's `64` 6.1099
against C's 5.6697 on the same arm - and the seam's boundary reading sits in the chain's unstable band
at that width: the chain's own two arms read 4 of 16 on this prompt (C-seq against C-64, index 4), the
seam's chunked arms 1 of 16 (the first token equal, 40), and the seq arms - both seams on the host
at `ROWS=0` - 16 of 16. The 32-token arithmetic prompt is the stable one; the sensitivity the item 710
merge gate measured on the format prompt at 2K is the same class.

**What the seam does to the time - like-for-like on the arm.** The chunk width is a lever of its
own on this chain: with the experts on the host, the arithmetic 2K prompt reads 5.5647 tok/s
through the per-token `seq` arm and 7.8671 through the `auto` arm at 64 on the 3060 (the item 710
merge gate's rows). So the batch path is read against C on the SAME arm:

- **The 3060, 2K, the arithmetic prompt, chunk 64, the pool warm after its first chunks: 8.441
  (B2) against 7.8671 (C, item 710) - +7.3 %**, with the pool holding 1,975 of the file's 10,240
  experts (the 5 GB budget against 19.7 GB of expert charts) at a 66.3 % hit rate.
- **The 3060, 32 tokens (one chunk), the `auto` arm at 64 with the pool warm from the arm before
  it: 8.5711 against 6.7653 - +26.7 %**; the first chunked arm, which pays the FILL (the
  host-side chart conversion and upload of the experts it routes to) inside its wall: 6.0469
  against 6.7653, -10.6 %.
- The 3060's format and coding 2K rows of B are `seq` rows (the per-row chain): 6.3065 against
  5.5049 and 6.3662 against 5.565, +14.6 % and +14.4 % on that arm - and decode slower on three of
  four rows with that chain on (3.6505 to 4.5403 at 32 and 4.2067 at 2K against 5.1335 to 5.3931
  with the pool off; 6.2531 on the format prompt the one exception): eight experts a layer a
  token through the row kernels against the host's one weight pass over the eight.
- **The 3090 Ti, 2K, chunk 64, the batch path with `ROWS=0`: 12.064 (arithmetic), 12.3718 (format)
  and 11.7618 (coding) tok/s** against C's `seq` row 7.3892 on the arithmetic prompt (no C row at
  64 on this host: the RAM floor stopped it) - the 3060's own seq-to-64 ratio would put C at about
  10.4 on the 64 arm, so the seam's share is roughly +16 % and the arm's the rest. **The
  warm-pool 32-token `auto` arm reads 15.9755 tok/s** on the 3090 Ti - the pool full, every routed
  expert a hit - against 6.7653 for C on the 3060.

**The mechanisms of the remaining gap to llama.cpp** (336.0 tok/s at 2K on the same card; the
item's target of within 2x is not met - the batch path reads 8.441 on the 3060 and 12.064 on the
3090 Ti):

1. **The weight stream and the pool's budget.** On the 3060 the 5 GB ceiling holds 19 % of the
   experts; the first ~600 layer-calls upload 4,853,850,112 B (the chart conversion on the host,
   then the staged upload), and after FILL the pool is **frozen**: a new admission needs a fresh
   allocation (no free set of that byte shape exists until an eviction, and the item 659 fresh-set
   guard refuses before the policy can evict), so the resident set is the first 1,975 experts the
   prompt routed to and the hit rate plateaus at 66.3 % with 0 evictions - the sampled trickle
   never reaches `admit`. On a card that holds most of the experts the stream is paid once: the
   3090 Ti's warm-pool `auto` arm reads 15.9755 tok/s at 32 tokens and its 2K chunked rows 12.064
   to 12.3718.
2. **The per-row down projection.** No batch kernel at the tag reads Q5_K as stored (33 of the
   file's 41 down projections) or the per-16 Q6_K chart (the other 8): every routed row's down
   chart is copied into the pool's per-row windows and folded by the row gemv, one dispatch pair a
   row. The steady 3060 chunk shows the experts at 1,020.7 to 1,888.7 ms of a 5,624.5 to 7,584.8 ms
   chunk - no longer the chunk's largest term.
3. **The dense path's host seams.** 3,912.3 to 5,104.3 ms of that chunk is host seams other than
   the experts (the router, the PLE, the delta-net recurrent kernels' and the attention segment
   replays' host sides) against 1,600.6 to 2,376.0 ms of device submits: the chunk prefill is
   host-seam bound once the experts move, which is the item 709/720 programme's seam, not this
   item's.
4. **The desktop host's RAM.** The 3090 Ti rows that would show the design's payoff with the pool
   warm from the first chunk (the 32-token `auto` arm did: 15.9755) are bounded by the host's
   14.9 GB: the FILL phase's host-side working set takes `MemAvailable` to 1,447 MiB and the
   bench's floor stops the run before the next arm.

**What is left.** Item 831's dense faces before the device chain's first token can equal the host
chain's; a batch kernel for Q5_K as stored at the basis (the per-row down dispatches are the
expert path's own remaining cost); the pool's post-FILL freeze (an evict-then-reuse admission of a
same-shape resident) for the 8 GB card; the 3090 Ti's 8K row re-taken with its receipt fetched (the
row ran but its files stayed on the dark host) and llama.cpp beside the 3090 Ti rows on a host
with the RAM for the FILL's working set.
