# Bonsai 2.5-27B served AS STORED (PrismML PQ2_0) — the law, the path, the controls, the rows

Orca item 523 (Operately `benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y`), under owner orders
e14373/e14414/e14423/e14429 and the compile-time lock of PR #84 (Orca item 557). The checkpoint is
the official `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (7,492,338,944 B, sha256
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

## The path

| piece | where | what |
|---|---|---|
| the face | `src/serve/model/ternary_gemv.rs` (`Pq2AsStored`, `pq2_matvec`, `pq2_rows`), `types.rs` (`Proj::pq2`) | a folded tensor as its own 34-byte blocks with the fold's contract (`names`, `Arc<HadamardFold>`, the grouped shape); the forward's `cpu_matvec` dispatch folds the ACTIVATION and runs `pq2_gemv`. Fused projections are the constituents' bytes back to back (`ffn_gate`++`ffn_up`, `attn_q`++`attn_k`++`attn_v`). |
| the loader | `loaders.rs` (`load_model_qwen35_gguf_as_stored`) | replaces PR #84's refusal: every folded tensor is read as bytes (`Pq2AsStored::from_gguf`), the small float tensors (norms, the GDN's conv/decay/dt/norm, the F32 `ssm_beta`/`ssm_alpha`) as the plain loader reads them; `token_embd` is the inverse-listed tensor; `output.weight` the untied head. Nothing dequantized, requantized or re-packed. |
| the embedding row | `types.rs` (`embed_row` on the model), `hadamard.rs` (`inverse_lookup_stored`) | `e = s ⊙ (H·e')` on the STORED row, evaluated as the signed fold over the transform's rows: per rotation block `s ⊙ Σ_sub d_sub·FWHT(χ_sub)`, `χ` the signed indicator of the sub-block's codes — no `(q−1)·d` is formed (`inverse_lookup` on a float row stays the test oracle's twin). |
| the kernel (CPU) | `ternary_gemv.rs` (`pq2_gemv`) | PR #84's pinned kernel; the inner loop reads the codes through a 256-entry SIGN table (code signs, no scale) so the compiler keeps four lanes — same law, same bound. |
| the carrier | `serve/mod.rs` (`Precision::AsStored`, `as-stored`) | `Engine::load(path, Precision::AsStored, ..)` serves a folded GGUF; the carrier argument builds nothing. |
| the device kernels | `vendor/modelfold/src/simt/dp4a.rs` (the scale-group DP4A PQ2_0 gemv), `simt_nn/hadamard.rs` (FWHT + signs + grouped gather), `simt_nn/pq2.rs` (the float-form gemv, the residual quantizer, the two-pass add) | three gemv forms over the same file bytes: `Int8` (one pass, 8-bit activation), `Int8Hl` (the int8 chart of `x` and of its residual `x − sx·xq`, two gemvs summed — 16 effective bits), `F32` (the folded activation as it stands, the CPU kernel's arithmetic). Taken from the stopped lane's branch with its SPIR-V defects fixed (see below). |
| the device chain | `src/serve/model/bonsai/{chart,stored,gpu}.rs`, `examples/bonsai25_device.rs` | the whole forward on the device: FWHT → quantize(s) → gemv(s) → add, per projection; GDN blocks one submit each; attention blocks two (QK norms, RoPE and the read on the host, v1); the head one submit. |

## Controls (all under `cfg(test)`, on the official file, `BONSAI_GGUF` set)

`cargo test --release -p peregrine --lib -- hadamard ternary_gemv asstored pq2_0` (CPU),
`cargo test --release -p peregrine --lib --features gpu -- --ignored device_parity` (device).

| control | what it pins | measured |
|---|---|---|
| PR #84's single-layer parity (`single_layer_parity_against_the_unfold_oracle`) | `blk.0.attn_qkv` 10240×5120 through the direct kernel vs the un-fold oracle, bound 1e-3 | max_abs_diff 4.24e-7 |
| the forward's own control (`forward_control_against_the_unfold_oracle`) | every folded projection of block 0 (GDN) and block 3 (attention), the head, the embedding row, and the whole two-block forward's logits vs the oracle model | worst projection 3.1e-7 (bound 1e-3); embedding rows 0.0; logits within 3.6e-5 over the vocab, argmax identical at every step |
| the stored-row inverse (`inverse_lookup_stored_is_the_float_inverse`) | `inverse_lookup_stored` on blocks == `inverse_lookup` on the dequantized row, and the activation fold undoes it | 1.2e-7 |
| the device parity (`device_parity_on_the_official_file`, gpu, ignored) | the device `[fold → quantize(s) → gemv(s)]` per projection of block 0 vs the oracle's f64 product, the same 1e-3 bound | F32 worst 5.7e-7; Int8Hl worst 7.0e-5 (5.3e-5 … 7.0e-5 … 4.1e-5 … 2.2e-5); one-pass Int8 FAILS the bound (1.3e-2, 1.1e-2, 1.8e-2, 8.1e-3, 8.0e-3) and is not used |
| the chain bisect (`bonsai25_device --vs-cpu 6 [--limits 1,2,3,4,8,64]`) | the device chain's logits against the CPU as-stored forward (the verified path), the same weights and tokens, at every stack depth (`limit` = the CPU's `HYBRID_LAYERS=n`) | over the full 64-block stack, 6 steps: worst logit max_abs_diff 3.2e-4, argmax identical at every step (1 block 1.2e-4, 4 blocks 1.0e-4, 8 blocks 1.4e-4) |
| the FWHT kernel (`examples/fwht_selftest`) | the device fold vs the host fold at 5120 / 6144 (grouped) / 17408 | rel 0.0 (bit-identical) |
| the DP4A gemv (`examples/pq2_gpu_selftest`, oracle feature) | the kernel vs the kernel-arithmetic reference and vs the exact product | 2.8e-7 vs its arithmetic; 0.68 % vs exact (the int8 activation) |
| the three forms (`examples/pq2_f32_selftest --probe 20`) | synthetic 1024×5120 vs the CPU kernel | float 7.2e-7, int8 one pass 9.4e-3, int8 two pass 7.0e-5 |

## The stopped lane's kernels, as taken

`vendor/modelfold/src/simt/dp4a.rs`, `simt_nn/hadamard.rs` and the `bonsai/` seam come from the
branch `yokoszn/item523-bonsai25-device` (commits 4a2865aa, 85a61186, 7f19ce2e, 794d546e,
6e476f8a, bc747694, ee2f6a02), copied with attribution. The packed-f16 scale face of the DP4A
gemv had never run: it emitted `OpSNegate` (126) for `OpFNegate` (127), defined one result id
twice (`spirv-val`: "Id 66 is defined more than once"), and gave `OpFNegate` five words for four.
Fixed here; every module of the path now passes `spirv-val`, and the driver compiles them.

The chain's GLUE had never run end to end either (its first rows produced token 220 forever).
The bisect above, with `BONSAI_DEVICE_DEBUG=1` (the named scratch buffers become host-visible and
`DeviceChain::debug_read` copies them out), found four faults, none in the kernels:

1. the GDN's `ssm_beta`/`ssm_alpha` ran through the chart family's column-major
   one-thread-per-row gemv at (48 × 5120), which is wrong at that shape — max_abs_diff 4.5 against
   the CPU on the file's own vector; replaced by `gemv_f32rows` (row-major, one warp per row;
   4.3e-7 on the same vector, and 1.5 % of the step instead of 56 %);
2. `attn_q` emits `[q(hd), gate(hd)]` INTERLEAVED per head (`attn_gate`); the chain read only `q`
   into a half-size buffer and never applied the gate — now split, and the sigmoid gate multiplies
   the attention output before `attn_output`;
3. the LAST block's FFN output never joined the residual stream before the final norm (every other
   block's `d` is folded in by the NEXT block's first norm) — one `add` dispatch before `s_final`;
4. rotary was applied over the whole head; the model rotates `rope_dims` of each head (the CPU
   forward's `rope_partial`) — the error grew with position, 8e-5 at step 0 to 1.1e-1 at step 5.

## Rows

One host (RTX 3060 12 GB), one file (the official GGUF above), greedy, the scored prompts and
the two context fixtures; medians over the repeats (ours: `ctx256` ×3, the others ×1; llama.cpp:
every row ×3). Ours is `bonsai25_device --bench --profile --repeat 3 --ctx 256,2048 --n 128`
with Int8Hl activations, a token-at-a-time prefill (no batching), MTP not wired. The reference is
the pinned PrismML llama.cpp server (`llama-prism-b12368-cefef7c`) through
`scripts/item523-bonsai-refserver.sh` (a renamed copy of `llama-server` on a loopback port, the
backends found through `GGML_BACKEND_PATH` — the copy's own directory has none and ggml will not
look elsewhere), `-c 2560 -t 8`, MTP off and `draft-mtp` (depth 2).

| row | prompt tok | out tok ours / ref | ours prefill tok/s | ours TTFT s | ours decode tok/s | llama.cpp MTP off: prefill tok/s | TTFT s | decode tok/s | llama.cpp MTP on: prefill tok/s | TTFT s | decode tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| arithmetic | 31 | 8 / 9 | 8.3 | 3.736 | 9.8 | 86.9 | 0.677 | 22.3 | 48.0 | 0.990 | 21.5 |
| format | 28 | 13 / 14 | 8.3 | 3.376 | 9.3 | 80.8 | 0.546 | 21.7 | 46.4 | 0.790 | 29.7 |
| coding | 52 | 28 / 29 | 8.4 | 6.185 | 8.8 | 189.2 | 0.469 | 20.8 | 115.6 | 0.661 | 30.9 |
| ctx256 | 263 | 12 / 13 | 8.3 | 31.536 | 8.9 | 382.4 | 0.874 | 21.3 | 273.1 | 1.165 | 33.6 |
| ctx2048 | 2061 | 12 / 13 | 6.4 | 321.229 | 5.6 | 483.5 | 4.491 | 20.6 | 385.1 | 5.590 | 32.5 |

The prompt counts exclude BOS on both sides; the server's continuations carry one leading
newline token from its template that ours do not — the scored answers are identical on every
row. Decode step: ours 116–123 ms at ≤256 context, 191 ms at 2048 (the attention runs on the
host over the KV cache); llama.cpp 48–52 ms per token with MTP off, about 90 ms per emitted step
with MTP (two drafts usually accepted: 30–34 tok/s). Prefill is where the token-at-a-time chain
cannot follow a batched runtime: 8.3 tok/s against 87 (31 tokens) to 484 tok/s (2061).

Memory: ours VRAM peak 6,960 MiB (6,800 MiB of weights on the device), host RSS 1,806 MiB, load
11.8 s; the server VRAM peak 6,929 MiB (MTP off) / 6,939 MiB (MTP on), RSS at listening 1,280 /
1,975 MiB.

Per-stage device time, one decode step, Int8Hl, every dispatch timed alone under device
timestamps (81 submits, 2,552 dispatches; device total 110.67 ms; the uninstrumented step is
117 ms):

| stage | µs / step | share | dispatches × µs |
|---|---|---|---|
| gemv (DP4A PQ2_0) | 86,467 | 78.1 % | 802 × 107.8 |
| fwht + signs | 7,042 | 6.4 % | 257 × 27.4 |
| quantize (residual chart) | 2,663 | 2.4 % | 257 × 10.4 |
| gdn delta rule | 2,659 | 2.4 % | 48 × 55.4 |
| rmsnorm (+residual) | 2,095 | 1.9 % | 127 × 16.5 |
| quantize (int8 chart) | 1,703 | 1.5 % | 257 × 6.6 |
| beta/alpha (f32 gemv) | 1,664 | 1.5 % | 96 × 17.3 |
| gdn l2 norm | 1,604 | 1.5 % | 257 × 16.7 |
| add (two-pass sum) | 1,464 | 1.3 % | 402 × 3.6 |
| first/final rmsnorm | 1,392 | 1.3 % | 2 × 696 |
| gdn gated norm | 1,248 | 1.1 % | 48 × 26.0 |
| conv+silu, silu·up, gk | 668 | 0.6 % | 160 × 2–6 |

The gemv reads the 6.5 GB of stored weights every step: ~55 GB/s, about a fifth of the card's
bandwidth — the next lever is that kernel's occupancy, not the glue.
