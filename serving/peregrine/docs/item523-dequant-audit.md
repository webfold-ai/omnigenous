# The dequantization audit of the qwen4exp serving path (Orca item 523)

Owner law (item 523): ternary and quantized weights are never loaded into another quantization and
there is no dequantizing step anywhere on the serving path — the stored block is the carrier, the
kernel is the signed fold over activations. This page reads every weight read on `main` 737258d4
line by line and records what the path does. It does not claim the law holds: the qwen4exp serving
path violates it in three places today, named below and OPEN until each as-stored form exists.
Line numbers are main's. Every row's type is read from the tensor directory of the two shards of
the Qwen4-35B-A3B UD-Q4_K_M GGUF (the header of each file, per tensor name), never inferred: the
trunk is layers 0–39, block 40 the MTP draft the loader skips.

## The violations, plainly

1. **The IQ4_XS gate/up experts of layers 0–7 (16 tensors, 2.28 GB) are dequantized to f32 and
   re-charted at Q4 at load** (`loaders.rs`, the expert loop's chart branch: `dequant_range` then
   `pack_proj_f32`). Quantized weights are loaded into another quantization, through a dequantizing
   step. apeiron v0.4.2 has no IQ4_XS form (`chart_native` serves Q8_0/Q4_K/Q5_K/Q6_K only).
   OPEN. **This PR ends the re-chart: the loader refuses IQ4_XS by name** — the file is refused
   whole before a tensor byte is read, and the release build has no IQ4_XS dequantizer. The
   UD-Q4_K_M file does not load at this head until the basis carries the IQ4_XS carrier (the
   IQ4_NL lattice lookup as the carrier value, the signed fold over activations — the research
   chat's item; this chain re-pins on its tag).
2. **The device chain re-charts the BF16 indexer projections to Q8 at upload** (`gpu.rs:6323-6331`,
   `device_face`: f16 rows → f32 → `pack_proj_f32(Carrier::Q8)`; 13 MB on this file). The chain
   quantizes activations for one pack, and apeiron's `Carrier::F16`/`F32` gemvs would need an
   unquantized activation binding in the segment. OPEN.
3. **The embedding (Q5_K) and the PLE table (IQ4_NL) rows are read through this crate's f32
   decoders** (`gguf::dequant_raw` → the Q5_K super-block decoder; `gguf::dequant_iq4_nl`), one
   row per token on the host, on both chains. A gather's output is the activation itself — there
   is nothing to fold against — and no copy of either tensor exists (raw bytes resident; the PLE
   table on disk). The basis form is `apeiron::engine::dequant_row_fixed` (Q32.32), which has no
   Q5_K and no IQ4_NL arm at v0.4.2. OPEN until those arms exist and the two reads go through them.
   On the instrumented fixture chain the embedding gather is 0.0 ms of a ~37 ms token.

Everything else on this file's path is as stored, and the whole Bonsai PQ2_0 path is as stored
(PR 84's compile-time lock intact: the dequantizer and the un-fold are `cfg(test)`).

## The table — every weight read on the qwen4exp path

"Value formed" = a weight dequantized to f32/f16 outside the kernel's fold or the native face.
Types are the UD-Q4_K_M file's. "Host" is the CPU chain and the device chain's host seams; "device"
is the qwen4 device chain (`SERVEFOLD_GPU=1`, `gpu.rs::new_qwen4`/`step_qwen4`).

| read (tensor) | stored type | load (`loaders.rs`, `load_model_qwen4exp_gguf_with_profile`) | serve — host | serve — device | value formed? |
|---|---|---|---|---|---|
| `token_embd.weight` | Q5_K | raw bytes resident as `RawRows` (`:3202-3213`), no mirror, no chart | the model's `embed_row` (`types.rs:891-907`) → `RawRows::row_into` (`types.rs:655-671`) → `gguf::dequant_raw` → the Q5_K super-block decoder (`gguf.rs:827`, f32) — `hybrid.rs:264,387,611,675` | the host seam `gpu.rs:8038-8053` (`er.row_into`, the same function), and per row of a chunk `gpu_chunk.rs:861-875` | **yes — violation 3** |
| `per_layer_token_embd.weight` (PLE table, shard 2) | IQ4_NL | never resident: `PleTable::open` (`:3216-3233`) keeps the file handle | `ple_step` (`qwen4.rs:360-383`) → `PleTable::gather` (`types.rs:617-637`) → `gguf::dequant_iq4_nl`, ≤16 rows of 128 per token | the host seam `gpu.rs:8077` runs the same `ple_step` | **yes — violation 3** |
| `attn_qkv_gate` (qkv and z), `ssm_beta_alpha` (beta, alpha), `ssm_out`; `attn_q/k/v`, `attn_output`; `ffn_{gate,up,down}_shexp`; `hc_{attn,ffn}_{up,down_inject}`; `output_hc_*`; `output.weight` (lm head); `indexer.{q,k}_proj` in the fixture | Q8_0 | native face: `pack_serve` (`:2558-2583`) → `raw_range` → `native_face_proj` (`quant.rs:1243`), file bytes verbatim. Before this PR every one was ALSO dequantized to f32 first and the result dropped (`deq(&g, …)` at every call site); the lm head chunk-wise (`:3262`) | `cpu_matvec_f32_with` → `native_row_dot` (`matvec.rs:713-730`) → `apeiron::engine::chart_native::row_dot_fast` (Q8_0, exact i128, the fold inside the kernel); the lm head through the same dispatch | `device_face` (`gpu.rs:6291-6338`) → `native_gpu_chart` (`quant.rs:1357`, Q8_0 arm: bytes XOR 0x80, `lo = −128·d` exact) → apeiron DP4A gemv at `Carrier::Q8` | **no** (after this PR also not at load) |
| `ffn_{gate,up}_exps` (layers 32–39), `ffn_down_exps` (layers 0–31) | Q5_K | native face per expert slab (`:2921-2952`, `:2958-2976`), file bytes verbatim | `cpu_expert_swiglu` (`moe.rs:956`) → the native dispatch; the chunked prefill's batched fastrow does NOT batch native faces (`matvec.rs::cpu_matmat_f32_into` falls to per-row `cpu_matvec`) | host seam (`gpu.rs:8269-8270`); with the VRAM pool, `proj_chart_host` → `native_gpu_chart` Q5_K arm (two f16 scale folds, the same folds the passthrough makes) | **no** |
| `ffn_down_exps` (layers 32–39) | Q6_K | native face, file bytes verbatim | apeiron `chart_native` Q6_K row kernel | host seam; with the VRAM pool, `gpu_q6::q6k_gpu_chart` + the per-16 gemv (`gpu_pool.rs:460-476`) | **no** |
| `ffn_{gate,up}_exps` (layers 8–31) | Q4_K | `q4k_passthrough` (`quant.rs:1144`): the file's nibbles 1:1 into the row-chart faces; `dfr = f16(d·sc)`, `lofr = f16(−dmin·mn)` per 32 — two f16 scale folds at load, no weight formed | `row_dot` over the codes (this crate's AVX2/portable kernels, `rowdot.rs`), the scale fold applied per block | host seam; with the VRAM pool, `q4k_gpu_chart` (`quant.rs:1300`) → DP4A at `Carrier::Q4` | **no weight value**; the fold's scale factors are formed outside the kernel (f16). apeiron's `chart_native` serves Q4_K rows natively and is not used here — a basis gap, not a dequantization |
| `ffn_{gate,up}_exps` (layers 0–7) | IQ4_XS | main: **dequantized to f32 (`dequant_range`, per expert slab) and re-charted at Q4** (`pack_proj_f32`, `:2960-2968`) — about 9 % weight RMS on the file's weights (the loader's own 7 Dec measurement). **This PR: REFUSED by name before any tensor is read** | — | — | **on main: yes — violation 1. At this head: the file is not served** |
| `indexer.{q,k}_proj` (10 attention layers) | BF16 | `f16_row_proj` (f16 rows; BF16→F16 exact) | `row_dot_f16` | `device_face` (`gpu.rs:6323-6331`): f16 → f32 → `pack_proj_f32(Carrier::Q8)` — re-charted at Q8 at upload | host: no (a float narrowing); **device: yes — violation 2** |
| `ffn_gate_inp`, `ffn_gate_inp_shexp` (router), `ple_{key,value}` (BF16), norms, `ssm_conv1d`, `ssm_dt.bias`, `ssm_a`, `ssm_norm`, `ple_norm_*`, `ple_conv1d` (F16), `attn_q_norm` (BF16) | F32 / BF16 / F16 | read as stored (`deq`): F32 kept; BF16/F16 projections on the f16 row chart (`finer_than_chart`, `:2585-2645`) | `row_dot_f16` / f32 | host seams (`hc_mix`, `route_topk`, `ple_step`) | **no** — float tensors; no quantized weight is involved |
| a Q4_K `ffn_down_exps` (the tiny fixture's; none in this file) | Q4_K | the passthrough is gate/up only: a Q4_K down slab took the role chart (dequant → `pack_proj_f32`) | the chart's `row_dot` | host seam | **yes on the fixture path — the passthrough should cover it; apeiron's native Q4_K face is the as-stored form. OPEN** |
| the MTP block (`blk.40.nextn.*`, `blk.40.*`) | Q5_K | skipped (`layers = blocks − nextn`) | — | — | — |

## The Bonsai path (as stored, PR 84's lock, PR 89, PR 102)

| read | stored type | path | value formed? |
|---|---|---|---|
| every folded projection (`Pq2AsStored`) | PQ2_0 | `load_model_qwen35_as_stored` (`loaders.rs:2126-2270`): the tensor's own 34-byte blocks verbatim (`ternary_gemv.rs:170`), refused by name if not PQ2_0 / not 128-wide / not folded | **no**: the activation is folded (`HadamardFold::fold_activation`, apeiron `fwht_fixed`, `hadamard.rs:595`) and the dot is apeiron's `chart_fold_pq2_row` over the blocks (`ternary_gemv.rs:242-330`); on the device, apeiron's `gemv_dp4a_pq2_module` over `pq2_0_chart_layout` (`bonsai/gpu.rs:7-8,302`) |
| `token_embd.weight` | PQ2_0 in the rotated basis | raw bytes (`bonsai/stored.rs:204`); the lookup applies the fold's inverse as the signed fold `inverse_lookup_stored` (`:233-246`; the pq2 arm of the model's `embed_row`, `types.rs:893-900`) | **no** — `e = s ⊙ (H·e′)`, no `(q−1)·d` is formed |
| the small float tensors (norms, conv taps, GDN beta/alpha) | F32 | read as stored, asserted F32 by name (`loaders.rs:2135-2143`) | no |
| the PQ2_0 dequantizer and the un-fold | — | `gguf.rs:844-849` and `hadamard.rs:204-636`: `#[cfg(test)]`; a release build refuses PQ2_0 by name | never on the serving build |

## REFUSED_AS_STORED — every packed weight type the basis cannot serve as stored (Orca item 700)

The list is DERIVED, not typed by hand: `GGUF_PACKED_WEIGHT_TYPES` minus `BASIS_AS_STORED` (the
`chart_native` families at apeiron v0.4.2 served by ANY of its as-stored entries: the exact
`row_dot_native` face Q8_0, Q4_K, Q5_K, Q6_K and the bounded-error `row_dot_fast` face Q8_0, Q2_K,
Q5_K, Q6_K), and `qwen4_load_tests::refused_as_stored_is_derived_from_the_basis` probes EACH
entry with the pinned apeiron so a new tag that adds a native form fails the test until the list
shrinks. The loader refuses every type below by name before any tensor byte is read (the file and
its splits, `loaders.rs::refused_as_stored`), `refuse_rechart` is the same refusal at the chart
branches, and a serving build's dequant entries refuse them too (`dequant_raw`,
`dequant_super_block`); the super-block family's decoders are `cfg(any(test, feature = "oracle"))`
and no serving rlib carries them. `IQ4_NL` is the one exception, and it is by ROLE: its decoder
stays in a serving build because the two row-gather tables read through it (the owner's
disposition of OPEN violation 3, below), while every packed `IQ4_NL` tensor is refused.

"Decoded at 9683e2e8" is the base this PR is cut from (PR 105 merged), before the refusal.

| type | decoded at 9683e2e8 | refusal site at this head | carrier item |
|---|---|---|---|
| Q3_K | `gguf.rs:888` → `gguf.rs:1412` | the same three | no carrier item yet |
| IQ2_XXS | no decoder: `gguf.rs:889` (the fall-through error) | `loaders.rs::refused_as_stored`; `gguf.rs::dequant_raw` | no carrier item yet |
| IQ2_XS | no decoder: `gguf.rs:889` | the same two | no carrier item yet |
| IQ3_XXS | `gguf.rs:888` → `gguf.rs:1416` | `loaders.rs::refused_as_stored`; `gguf.rs::dequant_raw`; `gguf.rs::dequant_super_block` | no carrier item yet |
| IQ1_S | no decoder: `gguf.rs:889` | `loaders.rs::refused_as_stored`; `gguf.rs::dequant_raw` | no carrier item yet |
| IQ4_NL | `gguf.rs:955` (`dequant_raw`) and `types.rs:633` (the PLE gather) | `loaders.rs::refused_as_stored` for every packed tensor, `refuse_rechart` at the chart branches; `token_embd.weight` and `per_layer_token_embd.weight` are exempt BY ROLE and logged | **the research chat's item 676** (the IQ4_NL lattice lookup). The gather exemption is the owner-dispositioned OPEN violation 3, NOT a carrier: the decoder stays in serving builds for those two tables |
| IQ3_S | `gguf.rs:888` → `gguf.rs:1417` | the same three | no carrier item yet |
| IQ2_S | `gguf.rs:888` → `gguf.rs:1418` | the same three | no carrier item yet |
| IQ4_XS | `gguf.rs:883` (`dequant_raw`) → `gguf.rs:1420` | the same three | **the research chat's item 676** (the IQ4_NL lattice lookup as the carrier value, the signed fold over activations) |
| IQ1_M | `gguf.rs:888` → `gguf.rs:1427` | the same three | no carrier item yet |

**Q2_K is NOT refused**: apeiron v0.4.2's `row_dot_fast` serves it from stored blocks
(`fast_family_table`), and that is the entry the chain's native row dot calls (`matvec.rs:723`).
No as-stored entry needs a Q2_K DECODER, so its decoder arms stay
`cfg(any(test, feature = "oracle"))`; the chain does not route Q2_K onto the fast face yet, so a
serving build's dequant entry still refuses it by name
(`tests/refused_as_stored_release_lock.rs::q2_k_is_basis_served_but_has_no_serving_dequantizer`).

## Git archaeology of the embedding's raw-row read

- `git log -S RawRows -- serving/peregrine/src`: 698d6fc3 (6 Dec, the GGUF reader), **f1387235
  (7 Dec, "load Qwen4-35B-A3B (architecture qwen4exp) from its GGUF file")**, 8b4df4d1, a7de3384,
  c4f95ffd, 449e13d7. `git log -L` on `RawRows::row_into`: f1387235 then a26ad150 (7 Dec, the
  loader taking the real-file lane's form). The function body is unchanged since.
- `git log -S embed_raw`: f1387235 … e669aaac (PR 95). PR 95 (e669aaac) added the chunked
  prefill's per-row gather (`gpu_chunk.rs:861-875`) — the same `row_into` — it did not add the
  dequantizer.
- PR 83's head is 71975b9a. There `gpu.rs:7792-7800` reads `m.embed_raw … er.row_into(tok, &mut
  row)` and `types.rs:658-671` is the same `row_into`. The 617 lane's own logs on the benchmark
  host print `[qwen4-load] embed-raw-rows` for both its PR-head build and its main-based build.
- `dequant_raw` (`gguf.rs:827`): `git log -S 'pub fn dequant_raw'` → 698d6fc3 (6 Dec).

So the embedding's row read was introduced 7 Dec, nine days before PR 83; it is on the CPU chain
and the device chain; PR 83's binary has it. It is violation 3 above, and it is not new since PR 83.

## What PR 104 changed (main 338bc4fc) — and what the forward PR corrects

**The dead f32, recomputed from the file (PR 104 said "about 115 GB"; that was wrong).** The
loader dequantized to f32 and then discarded, per 35B load: every trunk Q8_0 tensor (2,401,189,888 B
÷ 34 B per 32-weight block × 32 = 2,259,943,424 elements → 9.04 GB of f32, the lm head included);
the Q4_K gate/up experts of layers 8–31 (48 tensors, 7,247,757,312 B ÷ 144 × 256 = 12,884,901,888
elements → 51.54 GB); the Q5_K gate/up experts of layers 32–39 (16 tensors, 16 × 268,435,456 =
4,294,967,296 elements → 17.18 GB). **Dead: 77.8 GB.** The IQ4_XS gate/up of layers 0–7 (16
tensors, 4,294,967,296 elements → 17.18 GB of f32) was formed and CONSUMED by the re-chart on
main, not dead; with it the f32 formed at a main load was 94.9 GB — about 95 GB.
`pack_serve` now takes each part as the file names it (tensor, element offset, element count); the
native branch reads `raw_range` alone, the f16/chart branch dequantizes its own parts when it runs,
the expert loop dequantizes a slab only in the branch that re-charts it. No served byte changes:
the faces were always cut from `raw_range`. The reference load (`mirror = true`) still dequantizes
every packed tensor once — the oracle it must serve.

**IQ4_XS is refused by name.** `REFUSED_AS_STORED` lists it; `refused_as_stored` scans the file's
and its splits' tensor directories before any tensor byte is read and the loader returns `Err`
naming the tensor, the type and the reason. `refuse_rechart` is the same refusal at the one place
the loader forms a weight value (`pack_serve`'s f16/chart branch and the expert loop's chart
branch), in any build. The decoder itself is behind the compile-time lock: `gguf::dequant_iq4_xs_block`
exists only under the tests and the `oracle` feature, `dequant_super_block`'s IQ4_XS arm likewise,
and in a serving build both `dequant_raw` and `dequant_super_block` refuse IQ4_XS by name
(`tests/iq4_xs_release_lock.rs` pins it in a release-shaped build of the library; the release-lib
symbol check finds no IQ4_XS decode symbol). **At f5a5258c this was false**: the lock sat at the
`dequant_raw` dispatch alone and the public `dequant_super_block` still decoded IQ4_XS in a
release build — the forward PR moves it to the dequantizer. The list loses the entry when the basis
tag carries the carrier; the re-pin is not this PR.

Pinned by name:
- `tests/iq4_xs_release_lock.rs` (the forward PR) — in a release-shaped build of the library
  (no `cfg(test)`, no `oracle` feature) `dequant_raw` and `dequant_super_block` refuse IQ4_XS by
  name and the Q8_0 decoder still decodes; `dequant_iq4_xs_block` cannot be named there at all.
- `qwen4_load_tests::iq4_xs_tensors_are_refused_by_name` — a copy of the fixture whose
  `blk.0.ffn_gate_exps.weight` directory entry is retyped IQ4_XS (one `u32` in the header, the
  bytes never read) is refused by the loader with the tensor and the type in the error, by the
  directory scan alone, by the reference load too, and by `refuse_rechart`; the untouched fixture
  refuses nothing.
- `qwen4_load_tests::native_faces_dequantize_nothing_at_load` — a serving load of the fixture
  forms no Q8_0/Q5_K/Q6_K element, no IQ4_NL element (the raw rows), none of the Q4_K gate/up
  experts (the passthrough), and exactly the elements of the tensors that take a chart or an f16
  row, each once, whole; the reference load forms every packed tensor once. The tally is a
  `cfg(test)` counter in `gguf::dequant_raw`; the serving build carries none.

## What remains OPEN, and the forms that are missing in apeiron (v0.4.2)

1. **IQ4_XS** (violation 1): refused at this head; the as-stored carrier is the research chat's
   basis item — the IQ4_NL lattice lookup as the carrier value, the signed fold
   `y_r = Σ_b d_b·(ls_b − 32)·(Σ_j kv[q_{b,j}]·xq_j)` over the activations, CPU + Vulkan, Lean
   first. This chain re-pins on its tag and drops the refusal.
2. **The embedding (Q5_K) and the PLE table (IQ4_NL) row reads** (violation 3): apeiron
   `dequant_row_fixed` arms for Q5_K and IQ4_NL, then `RawRows::row_into` and `PleTable::gather`
   read through apeiron.
3. **The device chain's `device_face`** (violation 2 and its other arms, `gpu.rs:6291-6365`): the
   f16-row → Q8 re-chart (the BF16 indexer projections on this file), the Q6_K → f32 → Q8 fallback
   (not reached by this file; `gpu_q6::q6k_gpu_chart` is the exact form), the sub-Q8 chart → Q8
   walk. An unquantized activation binding (`Carrier::F16`/`F32`) is the missing form for the first.
4. **Q4_K onto the native face**: the gate/up experts' passthrough (two f16 scale folds formed at
   load, this crate's `row_dot` kernels) and a Q4_K down slab's role chart both have apeiron's
   `chart_native` Q4_K row kernel as the as-stored form; moving the face changes the serving
   arithmetic (f16-folded scales → exact) and needs its own measurement beside the batched fastrow,
   which today batches only the chart faces.
