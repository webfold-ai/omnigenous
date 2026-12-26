# Item 708 - the routed experts on device, AS STORED, through the carriers the basis serves their types with

Operately: `orca-item-708-the-8GDIsybudilKKFjeSGUYN` (Orca item 708).
Branch `yokoszn/item708-experts-on-device` (draft PR 111), standing on main `3c11335c` through two
merges of main into the branch (`4de3ce62`, then `3c11335c` - the item 710 receipts docs; the one
`.rs` line the second merge changes is a doc comment) - a literal rebase would need a force push,
which the harness refuses. The branch's first head stood on
`19990924` (apeiron `v0.4.2`) with the nous migration recorded as a patch; that patch is dropped
(it is on main). Nothing merges by this lane.

**The measured rows, the pins and the reading are the receipts README**,
`serving/peregrine/bench/results/item708/receipts/README.md` - every number in it is read from a
committed receipt under that directory and `check_readme_numbers.py` finds each one there. This
page is the design.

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

## The UD-Q4_K_M file's expert types

The header's families (`gguf-types-by-family.py`, committed beside the receipts): `ffn_gate_exps` /
`ffn_up_exps` are Q4_K in 24 layers, Q5_K in 9 and IQ4_XS in 8; `ffn_down_exps` are Q5_K in 33
layers and Q6_K in 8. So no expert of this file has a down projection a batch kernel reads: the
batch path serves the gate/up of every layer on the device and the down projection per routed row
through the row kernel (Q5_K as stored) or the per-16 gemv (Q6_K), the down chart copied row by
row from the batch scratch behind transfer/compute barriers.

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
the serving configuration this item recommends (the receipts README's rows say why). The default
keeps the item 659 behaviour.

## The pins

- `batched_device_experts_pin_the_host_fold` (the tiny qwen4 fixture): the batched path against
  the host fold, the first id and the determinism.
- `device_experts_reproduce_the_host_expert_seam_on_the_real_file` (the real checkpoint,
  `PEREGRINE_REAL_QWEN4_GGUF` and `PEREGRINE_REAL_PROMPT_FILE`): the chunk prefill at 64 over the
  same prompt with the experts on the host (the per-row as-stored loop) and on the device (the
  pool armed, the batch path) - the first greedy id equal and at least 14 of the first 16, the
  chain's own arm-to-arm band on the prompt; the gate asserted armed after the device run. The
  host CHAIN's first id is printed beside and not asserted: the device chain's dense faces are
  item 831's.
