Operately `benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y` (Orca item 523). Base: main 338bc4fc (PR 104, merged by hand at 03:56:42Z before its review verdict landed). This is FIX ROUND 1 of 2 of PR 104's post-merge review (verdict: NOT MERGE-READY at f5a5258c), forwarded as a new branch — no history rewrite. Audit page: `serving/peregrine/docs/item523-dequant-audit.md`.

**Two statements of PR 104 were wrong and are corrected here.** (1) Its "about 115 GB of dead f32" was about 95 GB: recomputed from the real file's packed tensor sizes, the f32 formed and DISCARDED at a 35B load was 77.8 GB, and 94.9 GB (about 95 GB) in total when the IQ4_XS re-chart's share — formed and consumed, not dead — is counted. (2) Its "a release build has no IQ4_XS dequantizer" was false at f5a5258c: the lock sat at the `dequant_raw` dispatch alone, and the public `dequant_super_block` still decoded IQ4_XS in a release build. At this head it is true.

The violations stand as the audit page states them — the qwen4exp serving path dequantized the IQ4_XS gate/up experts of layers 0-7 (refused by name since PR 104), re-charts the BF16 indexer projections to Q8 on the device chain, and reads the embedding (Q5_K) and PLE (IQ4_NL) rows through this crate's f32 decoders — each OPEN until its as-stored form exists. Nothing here claims the law holds.

## Disposition per finding

**G1 (gating) — the IQ4_XS lock moved to the dequantizer.** Every public decode entry now refuses IQ4_XS in a serving build, and the decode itself is not compiled there:
- `gguf::dequant_iq4_xs_block` is `#[cfg(any(test, feature = "oracle"))]` — the tests and the `oracle` feature are the only doors (the oracle for the as-stored carrier the basis is building).
- `dequant_super_block`'s IQ4_XS arm is the same `cfg`, and in a serving build the arm is a refusal by name (`panic!`, "this build has no IQ4_XS decoder").
- `dequant_raw`'s two arms take the same `cfg(any(test, feature = "oracle"))` / `cfg(not(...))` pair (was `cfg(test)`), so the door is one feature, not two.
- `Gguf::dequant`, `dequant_prefix`, `dequant_range` all route through `dequant_raw` — covered. No other IQ4_XS decode entry exists (`IQ4_XS_BLOCK_BYTES`, `ggml_type_name`, `block_geom`, `super_block_bytes` are geometry and naming, not decoders). No non-test serving caller needs the decode (the loader refuses the type before any tensor is read); had one existed it would have been a violation named here.
- Pin in a RELEASE-SHAPED build of the library: `tests/iq4_xs_release_lock.rs` — an integration test links `peregrine` compiled without `cfg(test)` and without `oracle`, exactly as the serving binary does: `dequant_raw_refuses_iq4_xs_by_name_in_a_release_shaped_build`, `dequant_super_block_refuses_iq4_xs_by_name_in_a_release_shaped_build`, `the_other_super_block_decoders_still_decode_in_a_release_shaped_build` (the lock is IQ4_XS alone; Q8_0 still decodes). `dequant_iq4_xs_block` cannot be named in that build at all. The build-level form of the pin — the release-lib symbol check: the release rlib of the gpu-feature build carries 0 IQ4_XS-named symbols under `nm -C` and no `dequant_iq4_xs_block`; the oracle-feature build carries `dequant_iq4_xs_block` (1 symbol) — the one door..

**N1 — the audit page's layer-39 rows.** The header of the real UD-Q4_K_M file: `ffn_down_exps` is Q5_K on layers 0-31 and Q6_K on layers 32-39 (8 layers); `ffn_{gate,up}_exps` is IQ4_XS on 0-7, Q4_K on 8-31, Q5_K on 32-39. The page had "down Q5_K (0-31, 39)" and "down Q6_K (32-38)" — wrong on both; corrected, and the page now states that every row's type is read from the tensor directory of the two shards, never inferred.

**N2 — the dead-f32 figure.** The formula, from the packed tensor sizes: Q8_0 dense (every trunk Q8_0 tensor, the lm head included) 2,401,189,888 B ÷ 34 B per 32-weight block × 32 = 2,259,943,424 elements → 9.04 GB; Q4_K gate/up layers 8-31 (48 tensors) 7,247,757,312 B ÷ 144 × 256 = 12,884,901,888 elements → 51.54 GB; Q5_K gate/up layers 32-39 (16 tensors) 16 × 268,435,456 = 4,294,967,296 elements → 17.18 GB. Dead: 77.8 GB. IQ4_XS gate/up layers 0-7 (16 tensors, 4,294,967,296 elements → 17.18 GB) was formed and consumed by the re-chart on main: the f32 formed at a main load was 94.9 GB — about 95 GB. Stated in the title, here, in the commit subject and on the audit page.

## Counts at this head

- `qwen4_load_tests` filter: 13 passed / 0 failed (both pins included).
- full lib suite (gpu feature), forward tree: 290 passed / 4 failed / 10 ignored — the three pre-existing failures the item 578 record names (two chat-template framing tests in `serve::server`, one `.seed` read in `serve::countlm_serve`) plus `gpu::qwen4_device_tests::idx_topk_cut_timings`, a GPU timing test under the contended card (load average 55 at the start; the item 579 sweep holds the lease). The same-source control, clean main 338bc4fc, under the same card: 290 passed / 4 failed / 10 ignored — the identical four. Nothing new from the patch.
- the release-shaped integration pin `tests/iq4_xs_release_lock.rs`: 3 passed / 0 failed.
- the release-lib symbol check: `nm -C` over the gpu-feature release rlib finds 0 IQ4_XS-named symbols and no `dequant_iq4_xs_block`; the oracle-feature build of the same lib finds `dequant_iq4_xs_block` (the one door).
- rustfmt 0 diffs in the changed files (PR 83's five files remain unformatted on main); clippy `-D warnings` over lib and tests: 0 findings in the changed files; the lib clean with PR 83's `too_many_arguments` allowed.

## Still owed on this PR

The fixture device pins under the item lease on a free card: the 16-token pin under `PREFILL_MATCH_DECODE=1` on the three prompts, and the same-prompt-twice determinism test. The 35B pin cannot run at this head — the UD-Q4_K_M file is refused (IQ4_XS) — and nothing is substituted for it.
