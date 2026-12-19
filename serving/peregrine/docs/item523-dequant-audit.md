# The serving path's weight reads — the dequantization audit (Orca item 523)

Owner law (item 523, 18 Dec): ternary and quantized weights are never loaded into another
quantization and there is no dequantizing step anywhere on the serving path — the stored block is
the carrier, the kernel is the signed fold over activations. This page reads every weight read on
`main` 737258d4 line by line and states, per read, the stored type, the code path and whether a
weight VALUE is formed outside the kernel's fold or the native face. Line numbers are that
revision's. The file the rows are typed against is the Qwen4-35B-A3B UD-Q4_K_M GGUF (two shards;
the tensor types are read from the headers): the trunk is layers 0–39, block 40 is the MTP draft
the loader skips.

## Verdict in one paragraph

The claim that `main` routes the qwen4exp embedding through a raw-row dequantizer that PR 83's
head did not have is not what the tree says. The embedding's raw-row read (`RawRows::row_into`)
was introduced by f1387235 on 7 Dec 2026 in the first qwen4exp loader, restated by a26ad150 the
same day, and is byte-identical at PR 83's head (71975b9a, `gpu.rs:7800`) and on `main`
(`gpu.rs:8046`): it is on BOTH chains (the CPU forward through the model's `embed_row`, the device
chain's host seam) and PR 83's binary has it. What the audit does find on this file's serving
path: (1) the IQ4_XS gate/up experts of layers 0–7 are dequantized to f32 and re-charted at Q4 at
load — the one place quantized weights are loaded into another quantization — and apeiron v0.4.2
has no IQ4_XS kernel to serve them as stored; (2) the loader dequantized every Q5_K/Q6_K/Q8_0
tensor to f32 and threw the result away (the native face is cut from the file bytes) — about
115 GB of f32 formed and discarded per 35B load: fixed in this PR; (3) on the device chain the
BF16 indexer projections are re-charted at Q8 at upload (13 MB) and the embedding and PLE rows
are read by this crate's own f32 decoders, for which apeiron's row-reader form (`dequant_row_fixed`)
lacks Q5_K and IQ4_NL. Everything else is as stored: Q8_0 dense, Q5_K/Q6_K experts, the Q8_0 lm
head (apeiron `chart_native` on the host, re-based bytes under DP4A on the device), the Q4_K
gate/up experts through the passthrough chart, and the whole Bonsai PQ2_0 path.

## The table — every weight read on the qwen4exp path

"Value formed" = a weight dequantized to f32/f16 outside the kernel's fold or the native face.
Types are the UD-Q4_K_M file's. "Host" is the CPU chain and the device chain's host seams; "device"
is the qwen4 device chain (`SERVEFOLD_GPU=1`, `gpu.rs::new_qwen4`/`step_qwen4`).

| read (tensor) | stored type | load (`loaders.rs`, `load_model_qwen4exp_gguf_with_profile`) | serve — host | serve — device | value formed? |
|---|---|---|---|---|---|
| `token_embd.weight` | Q5_K | raw bytes resident as `RawRows` (`:3202-3213`), no mirror, no chart | the model's `embed_row` (`types.rs:891-907`) → `RawRows::row_into` (`types.rs:655-671`) → `gguf::dequant_raw` → the Q5_K super-block decoder (`gguf.rs:827`, f32) — `hybrid.rs:264,387,611,675` | the host seam `gpu.rs:8038-8053` (`er.row_into`, the same function), and per row of a chunk `gpu_chunk.rs:861-875` | **yes — the looked-up row, per token, on the host, by this crate's decoder**. The output is the activation itself (there is no activation to fold against); the block is the carrier (no copy exists). apeiron's row reader (`engine::dequant_row_fixed`) has no Q5_K arm at v0.4.2. Timed 0.0 ms of a ~37 ms token on the fixture chain (`bench/results/qwen4-35b-a3b/box-gpu-profile`). |
| `per_layer_token_embd.weight` (PLE table, shard 2) | IQ4_NL | never resident: `PleTable::open` (`:3216-3233`) keeps the file handle | `ple_step` (`qwen4.rs:360-383`) → `PleTable::gather` (`types.rs:617-637`) → `gguf::dequant_iq4_nl`, ≤16 rows of 128 per token | the host seam `gpu.rs:8077` runs the same `ple_step` | **yes — the gathered rows, per token, on the host, by this crate's decoder**; same class as the embedding (the output is an activation). apeiron has no IQ4_NL row reader. |
| `attn_qkv_gate` (qkv and z), `ssm_beta_alpha` (beta, alpha), `ssm_out`; `attn_q/k/v`, `attn_output`; `ffn_{gate,up,down}_shexp`; `hc_{attn,ffn}_{up,down_inject}`; `output_hc_*`; `output.weight` (lm head); `indexer.{q,k}_proj` in the fixture | Q8_0 | native face: `pack_serve` (`:2558-2583`) → `raw_range` → `native_face_proj` (`quant.rs:1243`), file bytes verbatim. Before this PR every one was ALSO dequantized to f32 first and the result dropped (`deq(&g, …)` at every call site); the lm head chunk-wise (`:3262`) | `cpu_matvec_f32_with` → `native_row_dot` (`matvec.rs:713-730`) → `apeiron::engine::chart_native::row_dot_fast` (Q8_0, exact i128, the fold inside the kernel); the lm head through the same dispatch | `device_face` (`gpu.rs:6291-6338`) → `native_gpu_chart` (`quant.rs:1357`, Q8_0 arm: bytes XOR 0x80, `lo = −128·d` exact) → apeiron DP4A gemv at `Carrier::Q8` | **no** (after this PR also not at load). |
| `ffn_down_exps` (layers 0–31, 39), `ffn_{gate,up}_exps` (layers 32–39) | Q5_K | native face per expert slab (`:2921-2952`, `:2958-2976`), file bytes verbatim | `cpu_expert_swiglu` (`moe.rs:956`) → the native dispatch; the chunked prefill's batched fastrow does NOT batch native faces (`matvec.rs::cpu_matmat_f32_into` falls to per-row `cpu_matvec`) | host seam (`gpu.rs:8269-8270`); with the VRAM pool, `proj_chart_host` → `native_gpu_chart` Q5_K arm (two f16 scale folds, the same folds the passthrough makes) | **no**. |
| `ffn_down_exps` (layers 32–38) | Q6_K | native face, file bytes verbatim | apeiron `chart_native` Q6_K row kernel | host seam; with the VRAM pool, `gpu_q6::q6k_gpu_chart` + the per-16 gemv (`gpu_pool.rs:460-476`) | **no**. |
| `ffn_{gate,up}_exps` (layers 8–31) | Q4_K | `q4k_passthrough` (`quant.rs:1144`): the file's nibbles 1:1 into the row-chart faces; `dfr = f16(d·sc)`, `lofr = f16(−dmin·mn)` per 32 — two f16 scale folds at load, no weight formed | `row_dot` over the codes (this crate's AVX2/portable kernels, `rowdot.rs`), the scale fold applied per block | host seam; with the VRAM pool, `q4k_gpu_chart` (`quant.rs:1300`) → DP4A at `Carrier::Q4` | **no weight value**; the fold's scale factors are formed outside the kernel (f16). apeiron's `chart_native` serves Q4_K rows natively and is not used here — a basis gap, not a dequantization (named below). |
| `ffn_{gate,up}_exps` (layers 0–7) | IQ4_XS | **dequantized to f32 (`dequant_range`, per expert slab) and re-charted at Q4** (`pack_proj_f32`, `:2960-2968`): ~9 % weight RMS on the file's weights (the loader's own 7 Dec measurement) | the Q4 chart's `row_dot` | host seam; with the VRAM pool, `q4k_gpu_chart` | **YES — at load, into another quantization.** The law's one violation on this file. apeiron v0.4.2 has no IQ4_XS form (`chart_native` serves Q8_0/Q4_K/Q5_K/Q6_K; `format::quant` carries no IQ geometry). |
| `indexer.{q,k}_proj` (10 attention layers) | BF16 | `f16_row_proj` (f16 rows; BF16→F16 exact) | `row_dot_f16` | `device_face` (`gpu.rs:6323-6331`): f16 → f32 → `pack_proj_f32(Carrier::Q8)` — re-charted at Q8 at upload | host: no (a float narrowing); **device: yes — requantized at Q8** (13 MB). The chain quantizes activations for one pack; apeiron has `Carrier::F16`/`F32` gemvs but the segment would need an unquantized activation binding. |
| `ffn_gate_inp`, `ffn_gate_inp_shexp` (router), `ple_{key,value}` (BF16), norms, `ssm_conv1d`, `ssm_dt.bias`, `ssm_a`, `ssm_norm`, `ple_norm_*`, `ple_conv1d` (F16), `attn_q_norm` (BF16) | F32 / BF16 / F16 | read as stored (`deq`): F32 kept; BF16/F16 projections on the f16 row chart (`finer_than_chart`, `:2585-2645`) | `row_dot_f16` / f32 | host seams (`hc_mix`, `route_topk`, `ple_step`) | **no** — these are float tensors; no quantized weight is involved. |
| the MTP block (`blk.40.nextn.*`, `blk.40.*`) | Q5_K | skipped (`layers = blocks − nextn`) | — | — | — |

## The Bonsai path (as stored, PR 84's lock, PR 89, PR 102)

| read | stored type | path | value formed? |
|---|---|---|---|
| every folded projection (`Pq2AsStored`) | PQ2_0 | `load_model_qwen35_as_stored` (`loaders.rs:2126-2270`): the tensor's own 34-byte blocks verbatim (`ternary_gemv.rs:170`), refused by name if not PQ2_0 / not 128-wide / not folded | **no**: the activation is folded (`HadamardFold::fold_activation`, apeiron `fwht_fixed`, `hadamard.rs:595`) and the dot is apeiron's `chart_fold_pq2_row` over the blocks (`ternary_gemv.rs:242-330`); on the device, apeiron's `gemv_dp4a_pq2_module` over `pq2_0_chart_layout` (`bonsai/gpu.rs:7-8,302`) |
| `token_embd.weight` | PQ2_0 in the rotated basis | raw bytes (`bonsai/stored.rs:204`); the lookup applies the fold's inverse as the signed fold `inverse_lookup_stored` (`:233-246`; the pq2 arm of the model's `embed_row`, `types.rs:893-900`) | **no** — `e = s ⊙ (H·e′)`, no `(q−1)·d` is formed |
| the small float tensors (norms, conv taps, GDN beta/alpha) | F32 | read as stored, asserted F32 by name (`loaders.rs:2135-2143`) | no |
| the PQ2_0 dequantizer and the un-fold | — | `gguf.rs:844-849` and `hadamard.rs:204-636`: `#[cfg(test)]`; a release build refuses PQ2_0 by name | never on the serving build |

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

So: introduced 7 Dec, before PR 83 by nine days; on the CPU chain and the device chain; present
in PR 83's binary. Whatever the 617 lane observed on 18 Dec, it was not a dequantizer that `main`
added after PR 83.

## What this PR changes

**The loader dequantizes only what it serves.** `pack_serve` now takes each part as the file
names it — `(tensor, element offset, element count)` — and the native branch reads `raw_range`
alone; the f16/chart branch dequantizes its own parts when it runs. The expert loop dequantizes a
slab only in the branch that re-charts it. The lm head's 8192-row chunks are dequantized only when
the head is not native-able. The reference load (`mirror = true`) still dequantizes everything
once: the oracle it must serve. On the 35B this removes about 115 GB of f32 formed and discarded
per load (Q8_0 2.4 GB, Q5_K 9.8 GB, Q6_K 1.8 GB of native-face weights, each widened to 4 B) with
no change to any served byte — the faces were always cut from `raw_range`.

Pinned by name: `qwen4_load_tests::native_faces_dequantize_nothing_at_load` — a serving load of
the fixture forms no Q8_0, Q6_K or IQ4_NL element (the native faces and the raw rows) and exactly
the elements of the non-native tensors once, whole; the reference load forms every packed tensor
once. The tally is a `cfg(test)` counter in `gguf::dequant_raw`; the serving build carries none.

## What remains, and the kernel forms that are missing in apeiron (v0.4.2)

1. **IQ4_XS experts, layers 0–7 (16 tensors, 2.28 GB): dequantized and re-charted at Q4 at
   load.** The as-stored form is an apeiron kernel: the signed fold
   `y_r = Σ_b d_b·(ls_b − 32)·(Σ_j kv[q_{b,j}]·xq_j)` per 32-block, with `kv` the IQ4_NL lattice
   (16 non-uniform levels) and `d·(ls−32)` exact in Q32.32 — a `chart_native` row
   (`q8act_iq4_xs_row_fast`), and on the device a kernel that indexes the lattice per nibble
   (DP4A cannot: the codes are not a uniform grid). An exact re-encode with no new kernel also
   exists — the nibble through the lattice bijection into a Q8_0 native face (one f16 fold of the
   scale, +2.0 GB resident) — but it produces Q8_0 blocks, which the law reads as another
   quantization; it is recorded here as the option, not taken.
2. **The embedding (Q5_K) and the PLE table (IQ4_NL) row reads** are this crate's f32 decoders
   over the stored bytes. The basis form is `apeiron::engine::dequant_row_fixed` (port-map row 1,
   Q32.32), which refuses Q5_K (`UnsupportedEmbeddingQuant`) and has no IQ4_NL arm at v0.4.2: an
   apeiron PR adding `dequant_q5_k_row` and `dequant_iq4_nl_row` lets `RawRows::row_into` and
   `PleTable::gather` read through apeiron with no lane-written decoder on the path. The read
   itself forms the activation — a gather has nothing to fold against — and costs 0.0 ms per
   token on the instrumented chain.
3. **Q4_K gate/up experts (24 layers, 7.25 GB)** ride the passthrough chart with two f16 scale
   folds formed at load and this crate's `row_dot` kernels. apeiron's `chart_native` serves Q4_K
   natively (`q8act_q4_k_row_fast`, the fold inside the kernel, exact); moving the face is a
   serving-arithmetic change (f16-folded scales → exact) that needs its own measurement beside
   the batched fastrow, which today batches only the chart faces.
4. **Device chain, `device_face`** (`gpu.rs:6291-6365`): the f16-row → Q8, Q6_K → f32 → Q8 and
   sub-Q8 chart → f32 → Q8 re-charts. On this file only the first fires (the BF16 indexer
   projections). `gpu_q6::q6k_gpu_chart` is the exact Q6_K form the dense chain could use; the
   f16 case needs an unquantized activation binding in the segment.
