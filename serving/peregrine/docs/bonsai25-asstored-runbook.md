# Bonsai 2.5-27B served AS STORED (PrismML PQ2_0) — the law, the path on apeiron, the controls, the rows

Orca item 523 (Operately `benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y`), under owner orders
e14373/e14414/e14423/e14429 and the third-pass order e14693 (the re-base onto apeiron), beside the
compile-time lock of PR #84 (Orca item 557). The checkpoint is the official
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
is applied to the looked-up stored row. Un-fold and dequantization exist only under `cfg(test)`
as the oracle the parity controls run against; the release build has no PQ2_0 dequantizer.

## The dependency

apeiron at the rev omnigenous pins, `23b133b5e19c0744d3e95f31c567f2d87e9d0ccd` (the head of
apeiron PR #58, whose `engine::chart_native` peregrine uses; the tags are v0.1.0 and v0.2.0 =
d2d6cf0e + the version bump, which do not carry PR #58). What the path calls from it, by path:

| function | where in apeiron | used for |
|---|---|---|
| `engine::fwht_fixed(x: &mut [i64], signs: Option<&[i8]>, block)` | `src/engine/ops/hadamard.rs`, re-exported at the engine root | THE fold: the exact integer rotation (signs, integer Walsh-Hadamard per 1024-block, `C[k] = 2^27`, round-to-nearest `>> 32`); on the CPU forward for every activation, and on the host for the device chain's activations |
| `gpu::simt::dp4a::gemv_dp4a_module(m, k, local, segments, Carrier::Q2)`, dynamic-activation-scale form | `src/gpu/simt/dp4a.rs` | the device chart fold `d·(Σ q·x) + lo·(Σ x)` per 32-block over the stored blocks |
| `gpu::nn::{rmsnorm_add_seg_bytes, quantize_vec_bytes, silu_mul_bytes, add_inplace_bytes}` | `src/gpu/nn/glue.rs` | the device norms, the int8 activation chart, the SwiGLU, the residual add |
| `gpu::nn::deltanet::{conv_silu, l2_heads, gk, rule, gate_norm}` | `src/gpu/nn/deltanet.rs` | the GDN recurrence on the device |

Not yet apeiron's, by the order, and why: the CPU matmul stays PR #84's `pq2_gemv` as the parity
harness, because apeiron's CPU Q2 chart fold is unreachable (`engine::num::dequant_lowbit::pq2_0_block`
exists at every ref but is private in a `pub(crate)` module, and `engine::chart::matvec_q8act` is
`pub(crate)`); there is no device Walsh-Hadamard in apeiron at any ref, so the device chain's
folds run on the host through `fwht_fixed` (the cost is in the rows). Both are item 562's: the
exports, a device fold with an extraction root, and a tag carrying PR #58 and d2d6cf0e.

## The path

| piece | where | what |
|---|---|---|
| the face | `src/serve/model/ternary_gemv.rs` (`Pq2AsStored`, `pq2_matvec`, `pq2_rows`), `types.rs` (`Proj::pq2`) | a folded tensor as its own 34-byte blocks with the fold's contract; `cpu_matvec` on such a `Proj` folds the ACTIVATION and runs the kernel. Fused projections are the constituents' bytes back to back. |
| the loader | `loaders.rs` (`load_model_qwen35_as_stored`) | every folded tensor read as bytes, the small float tensors as the plain loader reads them; nothing dequantized, requantized or re-packed. |
| the fold | `hadamard.rs` (`fold_activation`, `inverse_lookup_stored`) | the Q32.32 image of the activation (round-to-nearest at 2^-32) through apeiron's `fwht_fixed`; the grouped `ssm_out` gather is a permutation in front of it; the embedding inverse rotates the signed indicator of each sub-block's codes (−1/+1/+2 as whole Q32.32 units) the same way. |
| the kernel (CPU, the harness) | `ternary_gemv.rs` (`pq2_gemv`) | PR #84's pinned kernel. |
| the carrier | `serve/mod.rs` (`Precision::AsStored`, `as-stored`) | `Engine::load(path, Precision::AsStored, ..)` serves a folded GGUF; the carrier argument builds nothing. |
| the device chart | `bonsai/chart.rs` | the file's code bytes permuted into apeiron's k-packed `W[c·M + r]` (16 codes per word) and apeiron's `f16(d) ‖ f16(−d)` word per (32-block, row) — the sign flip of the file's own f16 bits; 2.5 bpw. |
| the device chain | `bonsai/gpu.rs`, `examples/bonsai25_device.rs` | every kernel apeiron's; the folds and the two small GDN projections on the host between the submits; the attention read on the host over the K/V cache; the layer bisect (`--vs-cpu`) against the CPU forward. |

## Controls (all under `cfg(test)`, on the official file, `BONSAI_GGUF` set)

`cargo test --release -p peregrine --lib -- hadamard ternary_gemv asstored pq2_0` (CPU),
`cargo test --release -p peregrine --lib --features gpu -- --ignored device_parity` (device).

| control | what it pins | measured |
|---|---|---|
| PR #84's single-layer parity (`single_layer_parity_against_the_unfold_oracle`) | `blk.0.attn_qkv` 10240×5120 through the kernel vs the un-fold oracle, bound 1e-3 | max_abs_diff 4.24e-7 |
| the forward's own control (`forward_control_against_the_unfold_oracle`) | every folded projection of block 0 (GDN) and block 3 (attention), the head, the embedding row, and the whole two-block forward's logits vs the oracle model | worst projection 2.312e-7 (bound 1e-3); embedding rows 0.0; logits within 3.624e-5 over the vocab, argmax identical at every step |
| the stored-row inverse (`inverse_lookup_stored_is_the_float_inverse`) | `inverse_lookup_stored` == `inverse_lookup` on the dequantized row | 1.19e-7 |
| the device parity (`device_parity_on_the_official_file`, gpu, ignored) | the chain's step per projection — host `fwht_fixed` fold → apeiron's int8 chart → apeiron's Q2 gemv — against the CPU kernel, and the oracle's 1e-3 bound stated | worst 1.826e-2 against the CPU kernel, 1.826e-2 against the oracle — identical to the digit, argmax agreeing on every projection (attn_qkv 1.331e-2, attn_gate 1.135e-2, ssm_out 1.826e-2, ffn_gate 8.072e-3, ffn_up 7.969e-3, ffn_down 1.483e-2; blk.3: attn_q 1.138e-2, attn_k 1.019e-2, attn_v 1.208e-2, attn_output 1.183e-2, ffn_down 1.570e-2; head 1.610e-2): the whole distance is the int8 activation chart's, 2–3 % relative; PR #84's 1e-3 bound is not met by the int8 chart and is stated |
| the chain bisect (`bonsai25_device --vs-cpu 6 [--limits 1,2,3,4,8,64]`) | the device chain's logits against the CPU as-stored forward at every stack depth | not runnable on this host: apeiron's Q2 chart (9,154 MiB) does not fit the 8 GB card (see the rows) |

## Rows

One host (RTX 3060 12 GB), one file, greedy, the scored prompts and the two context fixtures;
medians over the repeats. Ours is `bonsai25_device --bench --profile --repeat 3 --ctx 256,2048
--n 128` — apeiron's kernels, the folds on the host, a token-at-a-time prefill, MTP not wired.
The reference is the pinned PrismML llama.cpp server through `scripts/item523-bonsai-refserver.sh`
(a renamed copy of `llama-server` on a loopback port, the backends found through
`GGML_BACKEND_PATH`), `-c 2560 -t 8`, MTP off and `draft-mtp` (depth 2).

The rows below are the PREVIOUS basis — the lane's device chain (its own kernels: the DP4A
gemv with one scale per 128 weights, 6,484 MiB on the card, the two-pass int8 activation), which
the re-base replaces. The re-based chain on apeiron's kernels cannot run end to end on this host:
apeiron's `Carrier::Q2` carries one f16-packed `(d, lo)` word per 32-block and row — 2.5 bpw —
so the 27B trunk's chart is 9,154 MiB against the 8 GB card's 7,839 free (the bench's fit test
refuses it: `FIT-REFUSED`, need 9,218 + 650 margin). The per-projection parity above is what
could be measured; the rows wait for apeiron's per-128 scale group (item 562), a 12 GB+ card,
or the owner's acceptance of the two-level 8-bit scale face.

| row | prompt tok | out tok ours / ref | ours prefill tok/s | ours TTFT s | ours decode tok/s | llama.cpp MTP off: prefill tok/s | TTFT s | decode tok/s | llama.cpp MTP on: prefill tok/s | TTFT s | decode tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| arithmetic | 31 | 8 / 9 | 8.3 | 3.736 | 9.8 | 86.9 | 0.677 | 22.3 | 48.0 | 0.990 | 21.5 |
| format | 28 | 13 / 14 | 8.3 | 3.376 | 9.3 | 80.8 | 0.546 | 21.7 | 46.4 | 0.790 | 29.7 |
| coding | 52 | 28 / 29 | 8.4 | 6.185 | 8.8 | 189.2 | 0.469 | 20.8 | 115.6 | 0.661 | 30.9 |
| ctx256 | 263 | 12 / 13 | 8.3 | 31.536 | 8.9 | 382.4 | 0.874 | 21.3 | 273.1 | 1.165 | 33.6 |
| ctx2048 | 2061 | 12 / 13 | 6.4 | 321.229 | 5.6 | 483.5 | 4.491 | 20.6 | 385.1 | 5.590 | 32.5 |

Memory on that basis: ours VRAM peak 6,960 MiB, host RSS 1,806 MiB, load 11.8 s; the server
VRAM peak 6,929 / 6,939 MiB (MTP off / on), RSS at listening 1,280 / 1,975 MiB. The scored
answers are identical on every row (the server's continuations carry one leading newline token
from its template). Decode step 116–123 ms at ≤256 context, 191 ms at 2048 (the attention read
is on the host); llama.cpp 48–52 ms per token with MTP off, about 90 ms per emitted step with
MTP (two drafts usually accepted).

The re-based chain's host passes per step (apeiron's `fwht_fixed` on five widths per block and the
two small GDN projections) are timed into the receipt (`host_us_last_step`) and are not yet
measured end to end, for the reason above.

Per-stage device time on the previous basis, one decode step (2,552 dispatches, 81 submits; device
total 110.67 ms; the uninstrumented step 117 ms): gemv (DP4A PQ2_0) 86.5 ms (78.1 %); fwht + signs
7.0 ms (6.4 %); residual quantize 2.7; delta rule 2.7; rmsnorm(+residual) 2.1; int8 quantize 1.7;
beta/alpha 1.7; l2 norm 1.6; add 1.5; first/final norm 1.4; gated norm 1.2; the rest < 0.7. On the
re-based chain the fold leaves the device (it was 6.4 % there) and the step carries 322 submits
instead of 81 — the host round trips' cost is the number the rows will state once they can run.

The gemv reads the stored weights every step; with the host fold and the two small projections
added, the step is ~117 ms of device time on the previous basis (the DP4A gemv at ~55 GB/s, about a fifth of the
card's bandwidth — the next lever), plus the host fold and the submit overhead on the re-based
chain..
