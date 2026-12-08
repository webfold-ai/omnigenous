# Qwen4Debug — file-precision serving on Qwen4-35B-A3B (2026-12-08)

## The finding

The qwen4exp decode forward was never wrong. An independent float reference read
straight from the GGUF (dequant cross-checked bit-for-bit against the reader's
own decoders) matches the real run's layer-0 stage taps to 1e-6 and, fed the
exact file weights, answers "The capital of France is" with ` known` and
` Paris` at rank 2. Through the served charts the same prompt yields a newline
at rank 1. The loader re-quantized every projection into the min/max 4-bit row
chart whatever the file carried; the chart measures ~9% weight RMS on this file
against sources that carry 0.3–1.5%, and the MoE top-8 routing over 256 experts
amplifies the difference discontinuously.

Commit `bf7e1687` serves each projection at (at least) its file-level precision:
`pack_serve` puts every ggml type finer than 4-bit (F32/F16/BF16/Q8_0/Q6_K,
plus Q5_K since the follow-up) on the f16 `rowh` face, and `q4k_passthrough`
repacks the Q4_K expert gate/up slabs 1:1 into the row-chart faces (the file's
own codes and scales — zero added error). Pinned on the toy fixture by
`qwen4_q4k_expert_passthrough_matches_the_file`.

## Family bytes: file vs resident as served (commit `bf7e1687` accounting)

The real file is 36.23 GB across both splits. The PLE table (11.52 GB) never
resides — it stays file-backed and streams 16 rows a token. Resident at
23.33 GiB (peak RSS 23.92 GiB, load 236–331 s):

| family            | file type | file GB | served face      | resident GB |
|-------------------|-----------|---------|------------------|-------------|
| experts gate/up   | Q4_K      | 13.52   | Q4_K passthrough | 20.13 (with down, chart) |
| experts down      | Q5_K      |  8.42   | **chart ~+8%** / f16 (OOM, see below) | — |
| delta-net         | Q8_0+F32  |  1.28   | f16 + f32 vectors | 2.03 |
| lm head           | Q6_K      |  0.41   | f16              | 1.02 |
| hc-mixers         | F32       |  0.37   | f16              | 0.68 |
| dn/attn qkv       | Q8_0      |  1.02   | f16              | 0.38 |
| attn-out / dn-out | Q8_0      |  0.36   | f16              | 0.17 |
| embed (IQ4_NL)    | IQ4_NL    |  0.29   | RawRows (exact)  | 0.29 |
| shared-expert     | Q8_0      |  0.14   | f16              | 0.25 |
| ple module        | BF16      |  0.04   | f16              | 0.04 |
| router            | F32       |  0.09   | f16              | 0.04 |
| indexer           | BF16      |  0.03   | f16              | 0.03 |
| head-hc           | F32       |  0.03   | f16              | 0.01 |

Face error against exact dequantisation (measured): min/max 4-bit chart
**4.7–9.4%** weight RMS per family; f16 face **0.021%** (blk.0.ssm_out);
Q4_K passthrough ≈ file (two f16 scale folds, ~0.05%); file-native 0%.

## What is still broken, and why

The 2026-12-08 run with everything else at file precision still returned a
newline (Paris rank 953): the Q5_K `ffn_down_exps` (8.42 GB of file, the
experts' output stage) was still re-quantized at ~+8%. Serving it f16 costs
+12.6 GB resident (≈38–39 GiB peak) and was **OOM-killed** on the shared box
(aeneas backends held ~39 GB; 14 GB available at the time). The kernel that
removes both problems is the missing piece below.

## Path to native faces (zero added error, at file size)

Serve a projection by dotting the activation against the FILE's own blocks
inside `cpu_matvec_f32_with` — exactly what llama.cpp's `vec_dot_q5_K_q8_K` /
`vec_dot_q6_K_q8_K` do, and the pattern apeiron's row kernels already
implement:

* **Q4_K — done** (`q4k_passthrough`): the file's nibbles and (sc, mn) scales
  repacked into `rowq` + f16 `dfr`/`lofr`; the existing `row_dot_q4_avx2` is
  the kernel. apeiron equivalents: `q8act_q4_k_row_fast`,
  `q4_k_row_kcols_avx2` (`engine/chart/kcols.rs`).
* **Q6_K — kernel exists**: apeiron `q8act_q6_k_row_fast` /
  `q6_k_half_dots` (kcols.rs). Adopting it as a peregrine serving face makes
  the lm head 0.41 GB resident at file precision instead of 1.02 GB f16
  (−0.61 GB) — and the same face covers any future Q6_K tensor.
* **Q5_K — the one to write** (this unblocks down_exps without the OOM): a
  row face holding the file's ql nibbles + qh bit-planes + per-32
  (d·sc, −dmin·mn), dotted like llama.cpp's `vec_dot_q5_K_q8_K`
  (`d·sc·q − dmin·mn` against the int8-quantized activation, the same affine
  split the q4 kernel already applies). Resident: 8.42 GB at file precision
  instead of 12.05 GB f16 (−3.6 GB) or 10.1 GB chart (+8% error). Work:
  parse the 176-byte block (d, dmin, scales[12] via the same
  `get_scale_min_k4` walk gguf.rs already has, ql[128], qh[32]), pack a
  face layout the kernel can stream, write the AVX2 twin against the
  portable scalar the way `row_dot_q4_avx2` is gated.
* **Q8_0 — optional**: a row face of the file's i8 codes + f16 per-32 d saves
  ~1.3 GB across dn/attn qkv + outs vs f16; lowest priority (f16 error is
  already 0.02%).
* **IQ4_NL — nothing to do**: the embedding gathers file rows exactly
  (`RawRows`), and the PLE table is file-backed gathers. No matvec faces.

Native-everything lands ≈ 26.5 GB resident (vs 31.9 GB all-f16, which does not
fit beside the aeneas tenants) with ZERO added weight error anywhere: the
served model becomes numerically the file model. The remaining distance to
llama.cpp is then only the file's own quantization (0.3–1.5% per family),
which is the same thing llama.cpp serves.

## Run records (factory/)

`qwen4-fix-run.log` (f16 fine types, chart down_exps: Paris rank 981, load
331 s, 23.3 GiB), `qwen4-fix2-run.log` (gate/up passthrough too: Paris 953,
load 236 s, 23.3 GiB), `qwen4-fourprompts.log` (f16 down_exps attempt: the
rank load was OOM-killed at block 24 with ~24 GB resident against ~14 GB
available; script and generate process killed). Reference and taps:
`factory/qwen4-ref/` (`qwen4ref.py`, `servedcmp.py`, `decisive_*.log`,
`taps4/`).
