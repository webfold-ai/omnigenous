# Bonsai 2.5-27B served AS STORED (PrismML PQ2_0) — the law, the path on apeiron, the controls

Orca item 523 (Operately `benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y`), under owner orders
e14373/e14414/e14423/e14429, the compile-time lock of PR #84 (Orca item 557) and the third-pass
order e14693 (the re-base onto apeiron). The checkpoint is the official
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

apeiron at the rev omnigenous pins, `23b133b5e19c0744d3e95f31c567f2d87e9d0ccd` (the head of
apeiron PR #58, whose `engine::chart_native` peregrine uses; the tags are v0.1.0 and v0.2.0 =
d2d6cf0e + the version bump, which do not carry PR #58). What the CPU path calls from it:

| function | where in apeiron | used for |
|---|---|---|
| `engine::fwht_fixed(x: &mut [i64], signs: Option<&[i8]>, block)` | `src/engine/ops/hadamard.rs`, re-exported at the engine root (`src/engine/mod.rs`) | THE fold: the exact integer rotation — the signs, the integer Walsh-Hadamard per 1024-block, `C[10] = 2^27`, the documented round-to-nearest `>> 32`, an exact isometry at k = 10 — on every activation and on the stored embedding row's inverse |

Not yet apeiron's, by the order: the matmul is PR #84's `pq2_gemv` — **the serving matmul of
this path, pending item 562's export of apeiron's CPU Q2 chart fold** (`engine::num::dequant_lowbit::pq2_0_block`
exists at every ref but is private in a `pub(crate)` module; `engine::chart::matvec_q8act` is
`pub(crate)`); the interim is the owner's to accept under e14693. The Q32.32 image of the
activation follows apeiron's `engine::f32_to_fixed` law (round-to-nearest at 2^-32; out of range
refused), restated in peregrine because that function's `F32` boundary type is crate-private in
apeiron at this revision.

## The path

| piece | where | what |
|---|---|---|
| the face | `src/serve/model/ternary_gemv.rs` (`Pq2AsStored`, `pq2_matvec`, `pq2_rows`), `types.rs` (`Proj::pq2`) | a folded tensor as its own 34-byte blocks with the fold's contract (`names`, `Arc<HadamardFold>`, the grouped shape); `cpu_matvec` on such a `Proj` folds the ACTIVATION and runs `pq2_gemv`. Fused projections are the constituents' bytes back to back (`ffn_gate`++`ffn_up`, attention `q`++`k`++`v`). |
| the loader | `loaders.rs` (`load_model_qwen35_as_stored_gguf`, the by-name entry; `load_model_qwen35_as_stored`) | requires the fold contract and PQ2_0 folded tensors, refuses anything else by name; every folded tensor read as bytes, the small float tensors as the plain loader reads them. Nothing dequantized, requantized or re-packed. |
| the fold | `hadamard.rs` (`fold_activation`, `inverse_lookup_stored`, `fwht_fixed_row`) | the Q32.32 image of the activation through apeiron's `fwht_fixed`; the grouped `ssm_out` gather is a permutation in front; the embedding inverse rotates the signed indicator of each sub-block's codes (−1/+1/+2 as whole Q32.32 units) the same way. |
| the carrier | `serve/mod.rs` (`Precision::AsStored`, `as-stored`), `engine.rs` | selected by name: the hybrid arm of `Engine::load` sends it to `load_model_qwen35_as_stored_gguf`, and it is refused on a hybrid directory or a qwen4exp GGUF; `load_qwen4_with_profile` refuses it. The plain loaders refuse a folded GGUF under every other carrier. |
| the bench | `examples/bonsai25_bench.rs` (`as-stored`) | load accounting, scored generation, determinism, the reference parity file, the prefill/decode rows. |

## The refusals, by name (the compile-time lock of PR #84, from both sides)

- `--carrier as-stored` on a hybrid directory: "carrier `as-stored` serves a PrismML-folded qwen35
  GGUF (prism.hadamard.*) only: … is a hybrid directory, not a GGUF".
- `--carrier as-stored` on an unrotated qwen35/qwen35moe GGUF: "… carries no prism.hadamard
  contract"; on a qwen4exp GGUF: "… is a qwen4exp GGUF"; on a checkpoint that is not hybrid at all:
  the engine's own by-name refusal.
- A folded GGUF under any other carrier: "… is a PrismML-folded GGUF (prism.hadamard 1): it is
  served as stored under the `as-stored` carrier, never as …" — in `load_model_qwen35_gguf` and,
  for qwen4exp, in `load_model_qwen4exp_gguf_with_profile`.
- A folded tensor that is not PQ2_0: `Pq2AsStored::from_gguf` refuses it with its name.

Controls: `as_stored_refuses_a_hybrid_directory_by_name`,
`as_stored_refuses_an_unrotated_qwen35_gguf_by_name` (a synthetic one-KV GGUF),
`a_folded_gguf_is_refused_under_every_other_carrier_by_name` (the official file, `BONSAI_GGUF`).

## Controls (all under `cfg(test)`, on the official file, `BONSAI_GGUF` set)

`cargo test --release -p peregrine --lib -- hadamard ternary_gemv asstored pq2_0`.

| control | what it pins | measured |
|---|---|---|
| PR #84's single-layer parity (`single_layer_parity_against_the_unfold_oracle`) | `blk.0.attn_qkv` 10240×5120 through the kernel vs the un-fold oracle, bound 1e-3 | max_abs_diff 2.729e-7 |
| the forward's own control (`forward_control_against_the_unfold_oracle`) | every folded projection of block 0 (GDN: attn_qkv 1.947e-7, attn_gate 2.067e-7, the grouped ssm_out 1.955e-7, ffn_gate+up 1.515e-7, ffn_down 2.312e-7) and block 3 (attention: attn_q+k+v 1.847e-7, attn_output 1.805e-7, ffn_gate+up 1.367e-7, ffn_down 2.149e-7), the head 1.577e-7, the embedding rows, and the whole two-block forward's logits vs the oracle model — argmax AND logits asserted (1e-4) | worst projection 2.312e-7 (bound 1e-3); embedding rows 0.0; logits within 3.624e-5 over the vocab, argmax identical at every step |
| the stored-row inverse (`inverse_lookup_stored_is_the_float_inverse`) | `inverse_lookup_stored` == the float-row inverse on the dequantized row | 1.19e-7 |
| the end-to-end control (`bonsai25_bench <official.gguf> as-stored 0 128 2560 --parity …`, then the PrismML reference runtime's completion tool, greedy, MTP off) | the scored prompts' text against the reference runtime | identical text on 3 of 3 prompts (arithmetic, format, coding) |

Whole lib suite with `BONSAI_GGUF` set: 283 passed / 3 failed / 3 ignored at the merged head, the
three the pre-existing countlm artifact-load test and the two server chat-template tests.

## The device chain (status — on the stacked branch, not here)

Complete and parity-measured per projection on apeiron's kernels (`apeiron::gpu::simt::dp4a::gemv_dp4a_module`
at `Carrier::Q2`, `apeiron::gpu::nn` for every other kernel, the folds on `engine::fwht_fixed` at
the host): worst 1.826e-2 against the CPU kernel and against the oracle, identical to the digit —
the int8 activation chart's distance, PR #84's 1e-3 bound stated. Fit-blocked on the 8 GB card:
apeiron's Q2 chart is 2.5 bpw (9,154 MiB for the trunk against 7,839 MiB free). The rows measured
on the previous basis (the lane's own kernels, 6,484 MiB) are recorded there, marked as such; the
rows on apeiron's kernels wait on the owner's choice (the per-128 scale group in apeiron is the
recommended way, item 562).
