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
| the device parity (`device_parity_on_the_official_file`, gpu, ignored) | the device `[fold → quantize(s) → gemv(s)]` per projection vs the oracle's f64 product, the same 1e-3 bound | see the rows section |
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

## Rows

See the completion report (worker_done) and the PR body: the device rows beside the PrismML
llama.cpp reference on the same host and file, and the CPU scored prompts' text parity against
the reference's greedy continuations.
