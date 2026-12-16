# Bonsai 2.5-27B served AS STORED (PrismML PQ2_0) — the law, the path on apeiron, the controls, the rows

Orca item 523 (Operately `benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y`), under owner orders
e14373/e14414/e14423/e14429, the compile-time lock of PR #84 (Orca item 557), the third-pass order
e14693 (the re-base onto apeiron) and the fit blocker's answer (apeiron PR #79, Orca item 562; the
remaining kernels under Orca item 573). The checkpoint is the official
`Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (7,492,338,944 B, sha256
`ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23`), verified before every load.
Heavy work runs one job at a time under `scripts/item523-lease.sh`; every host path comes from
the environment.

## The law (binding)

The ternary PQ2_0 weights are served AS STORED, end to end. No code on the serving path forms a
weight value `w = (q − 1)·d` in any precision — not at load, not in the kernel, not block by
block, not for a control. The stored block (34 bytes: fp16 `d`, 32 bytes of 2-bit codes, weight
`4m + l` at bits `2l..2l+2` of byte `m`) is the carrier; the kernel is the signed fold over the
ACTIVATIONS, `y[r] = Σ_b d_b·(Σ_plus x − Σ_minus x)`; the PrismML rotation (grouped gather, sign
vector, FWHT-1024) is applied to the activation vector before the kernel; the embedding inverse
is applied to the looked-up stored row. Un-fold, the float transforms and dequantization exist
only under `cfg(test)` as the oracle the parity controls run against; the release build carries
none of them. One script re-expressed PQ2_0 as Q8_0 with the reference quantizer —
`scripts/item523-bonsai-requant.sh` — for the single A/B that isolated the reader bug (the native
runbook's step 2); it is retired by owner order e14423 and runs no more.

## The dependency

apeiron at **the caretaker tag `v0.3.0`** — the annotated tag `ba6cf1d2`, dereferencing to
`b111363732f3c5361dad07cfc26bf1057d14b68c`, the release commit on apeiron's main (`release(apeiron):
bump 0.2.0 → 0.3.0`), which contains `1560b88d7690d4157cfd048169bc96908d2194ea` — PR #79 (Orca
item 562), merged at 00:43Z after its independent review, carrying PR #58 whole — as its ancestor
(PR #80 is not in it); crate version 0.3.0 — in `serving/peregrine/Cargo.toml` and
`mlperf/apeiron_arm/Cargo.toml` as `tag = "v0.3.0"` (owner order e14696: consumption by semver tag,
never a commit pin; the branch was developed at the `1560b88d` pin and re-pinned to the tag). The
tags before it: v0.1.0 (71bafb5), v0.2.0 (e98d525 = d2d6cf0e + the version bump), neither carrying
PR #58.

| function | where in apeiron (at v0.3.0 = `b1113637`; the kernels are `1560b88d`'s — the bump commit touches `Cargo.toml`, `Cargo.lock`, `CHANGELOG.md` and `evidence.jsonl`, nothing under `src/`) | used for |
|---|---|---|
| `engine::fwht_fixed(x: &mut [i64], signs: Option<&[i8]>, block)` | `src/engine/ops/hadamard.rs`, re-exported at the engine root | THE fold — the exact integer rotation (signs, integer Walsh-Hadamard per 1024-block, `C[10] = 2^27`, the documented round-to-nearest `>> 32`): on every activation of the CPU path, on the stored embedding row's inverse, and (on the host, per block across the thread pool) on the device chain's activations |
| `engine::pq2_0_block(raw, block) -> (i64 scale Q32.32, [u8; 32] codes)` | `src/engine/num/dequant_lowbit.rs`, re-exported | the block reader, inside `chart_fold_pq2_row` |
| `engine::chart_fold_pq2_row(row, x: &[i64], k) -> i64` | same | **the CPU path's serving matmul**: per 128-weight scale group, the Q32.32 scale times the signed code sum of the group's activations — no weight value formed; called per group, the group terms summed in `i128` |
| `engine::pq2_0_chart_layout(raw, m, groups)` | same | the device chart: a pure permutation of the file's bytes (codes k-packed, one f16 `d` per group and row, two rows per word) |
| `gpu::simt::dp4a::gemv_dp4a_pq2_module(m, k, local)` | `src/gpu/simt/dp4a.rs` | the device gemv over the 128-weight scale group: `d·(Σ q·x) − d·(Σ x)` as four 32-wide DP4A sub-sums; 2.125 bpw, the chart that fits the 8 GB card |
| `gpu::nn::{rmsnorm_add_seg, quantize_vec, silu_mul, add_inplace}`, `gpu::nn::deltanet::{conv_silu, l2_heads, gk, rule, gate_norm}` | `src/gpu/nn/` | the device norms, the int8 activation chart, the SwiGLU, the residual add, the GDN recurrence |
| `engine::fwht_int`, `gpu::simt::hadamard::{fwht_fixed_module, pack_signs}` | `src/engine/ops/hadamard.rs`, `src/gpu/simt/hadamard.rs` | on the branch, not yet called: the device fold needs f32↔Q32.32 glue kernels apeiron does not carry (item 573) |

The CPU matmul's fixed-point: apeiron's fold is a `ZMod (2^64)` identity (the Q32.32 scale times
the signed code sum), so `Pq2AsStored::chart_fold_rows` gives the activation `s` fractional bits
per call — the largest in `8..=24` for which every group's bound `|d|·2·Σ|x|` stays under `2^62`
in `32 + s` fractional bits — and refuses by name a face whose activation range leaves no such
`s`; the result is the `i128` sum of the group terms over `2^(32+s)`, as f32.

## The path

| piece | where | what |
|---|---|---|
| the face | `src/serve/model/ternary_gemv.rs` (`Pq2AsStored`, `chart_fold_rows`, `chart_fold_matvec`), `types.rs` (`Proj::pq2`) | a folded tensor as its own 34-byte blocks with the fold's contract; `cpu_matvec` folds the ACTIVATION and runs apeiron's chart fold per group. Fused projections are the constituents' bytes back to back. PR #84's `pq2_gemv` is `#[cfg(test)]`: the single-layer parity control's harness. |
| the loader | `loaders.rs` (`load_model_qwen35_as_stored_gguf`, by name; `load_model_qwen35_as_stored`) | requires the fold contract and PQ2_0 folded tensors, refuses anything else by name; nothing dequantized, requantized or re-packed. |
| the fold | `hadamard.rs` (`fold_activation`, `inverse_lookup_stored`, `fwht_fixed_row`) | the Q32.32 image of the activation through apeiron's `fwht_fixed`, one call per block across the thread pool; the grouped `ssm_out` gather is a permutation in front; the embedding inverse rotates the signed indicator of each sub-block's codes the same way. |
| the carrier | `serve/mod.rs` (`Precision::AsStored`), `engine.rs` | selected by name; refused on a hybrid directory, a qwen4exp GGUF, an unrotated GGUF; the plain loaders refuse a folded GGUF under every other carrier. |
| the device chart | `bonsai/chart.rs` | `apeiron::engine::pq2_0_chart_layout` verbatim: 6,484.6 MiB for the trunk. |
| the device chain | `bonsai/gpu.rs`, `examples/bonsai25_device.rs` | every kernel apeiron's; the folds on the host (`fwht_fixed`); the GDN's two 48-row F32 projections on the host; the attention read on the host over the K/V cache; the layer bisect (`--vs-cpu`) against the CPU path. |

## Controls (all under `cfg(test)`, on the official file, `BONSAI_GGUF` set)

`cargo test --release -p peregrine --lib -- hadamard ternary_gemv asstored pq2_0 as_stored_refuses a_folded_gguf`
(CPU), `cargo test --release -p peregrine --lib --features gpu -- --ignored device_parity` (device).

| control | what it pins | measured |
|---|---|---|
| PR #84's single-layer parity (`pq2_gemv`, the harness) | `blk.0.attn_qkv` 10240×5120 vs the un-fold oracle, bound 1e-3 | max_abs_diff 2.729e-7 |
| the forward's own control (`forward_control_against_the_unfold_oracle`) | every folded projection of block 0 (GDN) and block 3 (attention), the head, the embedding rows, and the whole two-block forward's logits vs the oracle model — argmax AND logits asserted (1e-4) — all through apeiron's chart fold | worst projection **1.374e-7** (bound 1e-3; blk.0 attn_qkv 8.139e-8, attn_gate 7.633e-8, ssm_out 8.363e-8, ffn_gate+up 6.986e-8, ffn_down 1.374e-7; blk.3 attn_q+k+v 1.035e-7, attn_output 1.072e-7, ffn_gate+up 6.187e-8, ffn_down 1.254e-7; head 1.175e-7); embedding rows 0.0; logits within 3.624e-5 over the vocab, argmax identical at every step |
| the stored-row inverse (`inverse_lookup_stored_is_the_float_inverse`) | `inverse_lookup_stored` == the float-row inverse | 1.19e-7 |
| the refusals by name (three controls) | `as-stored` on a hybrid directory, on a synthetic unrotated qwen35 GGUF; a folded GGUF under `q4` | all refused with the file's name and the reason |
| the device parity (`device_parity_on_the_official_file`, gpu, ignored) | the chain's step per projection — host `fwht_fixed` fold → apeiron's int8 chart → `gemv_dp4a_pq2_module` — against the CPU path (`Pq2AsStored::chart_fold_rows`, apeiron's chart fold), against PR #84's `pq2_rows` kernel (the harness), against the kernel's own arithmetic (`chart::AsStored::dot_kernel`) and against the oracle. **Asserted:** the device argmax equals the CPU path's on every projection, and the device is within 1e-3 of the oracle's rms of `dot_kernel`; the oracle distance is stated, not asserted | worst **1.826e-2** against the oracle and the CPU path alike, identical to the digit, argmax agreeing on 12/12 projections (blk.0 attn_qkv 1.331e-2, attn_gate 1.135e-2, ssm_out 1.826e-2, ffn_gate 8.072e-3, ffn_up 7.969e-3, ffn_down 1.483e-2; blk.3 attn_q 1.138e-2, attn_k 1.019e-2, attn_v 1.208e-2, attn_output 1.183e-2, ffn_down 1.570e-2; head 1.610e-2): the int8 activation chart's distance, 2–3 % relative; PR #84's 1e-3 bound is NOT met by the int8 chart and is stated. The kernel's own arithmetic reproduced to 9.4e-7 at worst (1.3e-6 of the rms); receipt `fix1-20261216T073618Z/gpu/` |
| the chain bisect (`bonsai25_device --vs-cpu 6 --limits 1,2,3,4,8,64`) | the device chain's logits against the CPU path at every stack depth, 6 steps of the first scored prompt | 1 block 0.50 worst logit, 2 blocks 0.77, 3 blocks 0.82, 4 blocks 0.68, 8 blocks 0.88, **64 blocks 5.18**, argmax differing at some steps — the one-pass int8 chart compounds through the stack (the removed two-pass form held 3.2e-4; apeiron carries none yet — item 573) |

Whole lib suite with `BONSAI_GGUF` set: 283 passed / 3 failed / 4 ignored at the PR head `e15ce25d`
(the three the pre-existing countlm artifact-load test and the two server chat-template tests); the
merged tree (`main` 3af2adaf + this branch) adds main's #90/#91 tests, and its counts are in the PR
body's Checks, with the receipts of that round under the run directory (`fix1-20261216T073618Z/`).

## Fit and rows

The device chain FITS the 8 GB card on apeiron's per-128 chart: 6,799,564,800 B = 6,484.6 MiB on
the device, 1,134 MiB free after the load, load 17–21 s, host RSS 1,078 MiB (1.05 GiB) after the
load (the first re-base's per-32 `Carrier::Q2` chart was 9,154 MiB and was refused by the fit
test).

One host (RTX 3060 8 GB), one file, greedy, the scored prompts and the two context fixtures;
medians over the repeats (ours: ctx256 ×3, the others ×1; llama.cpp: every row ×3). Ours is
`bonsai25_device --bench --profile --repeat 3 --ctx 256,2048 --n 128` — apeiron's per-128 DP4A
gemv and chart, apeiron::gpu::nn for every other kernel, the folds on the host (apeiron's
`fwht_fixed`, one call per block across the thread pool), a token-at-a-time prefill, MTP not
wired. The reference is the pinned PrismML llama.cpp server through
`scripts/item523-bonsai-refserver.sh` (a renamed copy of `llama-server` on a loopback port, the
backends found through `GGML_BACKEND_PATH`), `-c 2560 -t 8`, MTP off and `draft-mtp` (depth 2).
Measured on a quiet box (no other job; the 1-minute load during ours ran 1.5–5.5, our own host
fold on 8 CPUs): receipt `rows-20261216T023052Z` (ours), `refserver-20261216T024454Z-off` and
`refserver-20261216T024537Z-draft-mtp` (the reference) under the item's run directory. The rows
job's own reference legs did not run (`rowsCLEAN2-chain.log`: the script was not executable in
that checkout, rc 126); the reference rows are the next lease job's (02:44:54Z, the same quiet
box, the same build). The bisect fixture (01:24Z) and these rows (02:30Z) were measured before
the pin commit `da369042` (02:48Z) at the `c070f6db` pin — the same apeiron tree as `1560b88d`
(squash of the same PR #79 head), so content-identical.

**The rates, defined once.** Ours: `prefill_tok_s = prompt_tokens / prefill_s` and
`decode_tok_s = (out_tokens − 1) / decode_s`, the example's own fields. The first output token is
the argmax of the last prompt step's logits — the TTFT, not a decoded token — so `out_tokens − 1`
decode steps produced tokens 2..n, and `decode_s` spans the first token's arrival to the last's
(138.9 ms median inter-token at 7.2 tok/s). The server: its own `predicted_n / predicted_ms` and
`prompt_n / prompt_ms`. The table prints the receipts' fields, nothing faster.

| row | prompt tok ours / ref | out tok ours / ref | ours prefill tok/s | ours TTFT s | ours decode tok/s | llama.cpp MTP off: prefill tok/s | TTFT s | decode tok/s | llama.cpp MTP on: prefill tok/s | TTFT s | decode tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| arithmetic | 32 / 31 | 8 / 9 | 7.4 | 4.327 | 7.2 | 86.0 | 0.713 | 22.3 | 49.1 | 0.992 | 23.0 |
| format | 29 / 28 | 13 / 14 | 7.3 | 3.965 | 7.3 | 81.0 | 0.557 | 21.3 | 50.0 | 0.781 | 28.1 |
| coding | 53 / 52 | 23 / 29 | 7.4 | 7.210 | 7.2 | 177.3 | 0.477 | 20.6 | 111.0 | 0.667 | 30.0 |
| ctx256 | 264 / 263 | 8 / 13 | 7.1 | 37.012 | 6.9 | 387.9 | 0.865 | 21.2 | 285.9 | 1.109 | 33.7 |
| ctx2048 | 2062 / 2061 | 8 / 13 | 5.5 | 376.273 | 4.3 | 485.6 | 4.476 | 20.3 | 384.4 | 5.593 | 32.2 |

(ctx256 is the median of three repeats: prefill 7.2 / 7.1 / 6.0, decode 7.0 / 6.9 / 6.9.) Memory:
ours VRAM peak 6,779 MiB (6,484.6 MiB of chart on the device), host RSS 1,761 MiB (1.72 GiB),
load 20.57 s; the server VRAM peak 6,929 / 6,939 MiB (MTP off / on). The answers are the same
objects on every row (all three scored rows pass strict): the server's text carries two leading
newline tokens, a `json` code fence on the coding row and pretty-printed objects on the context
rows, ours the bare compact JSON. Our prompt count is the post-template id count the prompt step
consumed (BOS included); the server's `prompt_n` is its own.

Per-stage device time, one decode step, every dispatch timed alone under device timestamps (81
submits would be the device-fold form; here 322 submits, 1,140 dispatches; device total 68.5 ms;
`host_us_last_step` 62.3 ms; the uninstrumented step 136–146 ms at ≤256 context, 236 ms at 2048):

| stage | µs / step | share | dispatches × µs |
|---|---|---|---|
| gemv (apeiron's DP4A PQ2_0, per-128 group) | 48,594 | 70.9 % | 401 × 121 |
| gdn delta rule | 8,804 | 12.9 % | 48 × 183 |
| quantize (int8 chart) | 2,880 | 4.2 % | 257 × 11 |
| gdn gated norm | 2,700 | 3.9 % | 48 × 56 |
| rmsnorm (+residual) | 1,715 | 2.5 % | 127 × 14 |
| gdn l2 norm | 1,601 | 2.3 % | 96 × 17 |
| first/final rmsnorm | 1,390 | 2.0 % | 2 × 695 |
| silu·up, conv+silu, gk, add | 814 | 1.2 % | 161 × 2–6 |

The host side: `host_us_last_step` (62.3 ms, 46 % of the step) is the 257 folds through apeiron's
`fwht_fixed` (timed alone: 64 µs at 5120, 83 µs at 6144 grouped, 132 µs at 17408 — about 20 ms of
arithmetic per step) plus the two small GDN projections per GDN block and the attention read over
the K/V cache, in one figure; by the 20 ms arithmetic figure most of it is not the fold's own
arithmetic but the round trips and the small host projections. (Before the fold's input rows
moved to host-cached memory, reading an uncached mapping cost 615 ms per step — the 1.0 tok/s of
the first clean pass — a measurement worth keeping.)

What the rows say: against the owner's acceptance band (decode in the reference's 13–17 tok/s
class, prefill in the hundreds, TTFT under a second at ~256) this chain decodes at 6.9–7.3 tok/s
at ≤256 context (4.3 at 2K; the reference 20–22 MTP off, 23–34 on), prefills token-at-a-time at
7.1–7.4 tok/s (5.5 at 2K; the reference 81–486), and reaches TTFT 37 s at ~256 (the reference
0.87 s). The gemv runs at 121 µs per projection (apeiron's `gemv_dp4a_pq2_module`: one thread per
row, by its own doc — `⌈M/128⌉` workgroups of 128 rows at m = 1024–17408); what is left on the step
is the host side (46 %, item 573's device fold), the gemv's remaining share, and the prefill form
(batched prefill, the parked lever 2). Parity beside it: 1.826e-2 per projection, 5.18 full stack
— the one-pass int8 chart's distance, stated for the owner's acceptance.

## What is left (item 573, then the owner's acceptance band)

- The device fold: `apeiron::gpu::simt::hadamard::fwht_fixed_module` works on i64 words; the
  chain's activations are f32 and apeiron carries no f32→Q32.32 / Q32→f32 glue kernel, so the
  fold runs on the host today (its cost is in the rows). Two trivial glue kernels in
  `gpu::nn::glue` and the host round trips go.
- The two-pass int8 chart (the 7e-5 per-projection form that held 3.2e-4 full-stack) is a
  residual-quantize kernel apeiron does not carry; its device test must reproduce the 3.2e-4
  class on the 64-block fixture recorded under the run directory (`vs-cpu-*/bisect.jsonl`).
- The gemv's schedule: `gemv_dp4a_pq2_module` is one thread per row (dispatch `⌈M/local⌉`
  workgroups of `local` rows); at m = 1024–17408 rows it measured 121 µs per projection on the
  quiet box (the 1.3 ms of the contended first pass was the same kernel beside another job's
  load) against the 108 µs the warp-per-row schedule measured on the per-32 chart — the decode
  rate above is this kernel's.
