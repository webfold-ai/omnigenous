Operately `benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y` (Orca item 523). Base: main 737258d4.
Audit page: `serving/peregrine/docs/item523-dequant-audit.md` (every weight read, file:line, value formed or not).

## The violation, stated

The qwen4exp serving path dequantizes weights. On the Qwen4-35B-A3B UD-Q4_K_M file:

1. **The IQ4_XS gate/up experts of layers 0-7 (16 tensors, 2.28 GB) are dequantized to f32 and re-charted at Q4 at load** (the expert loop's chart branch: `dequant_range` then `pack_proj_f32`; about 9 % weight RMS on the file's weights). Quantized weights loaded into another quantization, through a dequantizing step. apeiron v0.4.2 has no IQ4_XS form.
2. **The device chain re-charts the BF16 indexer projections to Q8 at upload** (`device_face`, f16 rows → f32 → a Q8 chart; 13 MB on this file).
3. **The embedding (Q5_K) and the PLE table (IQ4_NL) rows are read through this crate's f32 decoders**, one row per token on the host, on both chains. A gather's output is the activation itself and no copy of either tensor exists, but the read is not the basis's: `apeiron::engine::dequant_row_fixed` has no Q5_K and no IQ4_NL arm at v0.4.2.

Each is OPEN until its as-stored form exists. Nothing in this PR claims otherwise.

The embedding claim that prompted the audit is settled by the tree: `RawRows::row_into` was introduced by f1387235 on 7 Dec (the first qwen4exp loader), is byte-identical at PR 83's head 71975b9a (`gpu.rs:7800`) and on `main` (`gpu.rs:8046`), and is on both chains — PR 83's binary has it. It is item 3, and it is not new since PR 83.

Everything else on this file's path is as stored: the Q8_0 dense projections, the Q5_K/Q6_K experts and the Q8_0 lm head (apeiron `chart_native` on the host; re-based bytes under DP4A on the device), the Q4_K gate/up experts through the passthrough chart (the file's nibbles, two f16 scale folds), and the whole Bonsai PQ2_0 path (PR 84's compile-time lock intact).

## What this PR does

**115 GB of dead f32 removed from the load.** `pack_serve` took an f32 dequant of every part and the native branch (Q5_K/Q6_K/Q8_0) dropped it on the floor — about 115 GB formed and discarded per 35B load for the ~14 GB of native-face weights, the lm head's chunks included. `pack_serve` now takes each part as the file names it (tensor, element offset, element count); the native branch reads `raw_range` alone; the f16/chart branch dequantizes its own parts when it runs; the expert loop dequantizes a slab only in the branch that re-charts it. No served byte changes: the faces were always cut from `raw_range`. The reference load (`mirror = true`) still dequantizes every packed tensor once — the verbatim oracle it must serve.

**The IQ4_XS violation is named, and the loader refuses what it cannot serve as stored.** `REFUSED_AS_STORED` lists IQ4_XS; `refused_as_stored` scans the file's and its splits' tensor directories before any tensor byte is read and the loader returns `Err` naming the tensor, the type and the reason. `refuse_rechart` is the same refusal at the one place the loader forms a weight value, in any build. `gguf::dequant_raw` decodes IQ4_XS under `cfg(test)` only: a release build has no IQ4_XS dequantizer (the compile-time lock of PR 84's form). **Consequence: the UD-Q4_K_M file does not load at this head** — the 16 tensors are refused, not served through a re-chart. The IQ4_XS as-stored carrier (the IQ4_NL lattice lookup as the carrier value, the signed fold over activations; CPU + Vulkan, Lean first) is the research chat's basis item; this chain re-pins on its tag and drops the refusal — not in this PR.

## Tests

- `qwen4_load_tests::iq4_xs_tensors_are_refused_by_name` — a copy of the fixture whose `blk.0.ffn_gate_exps.weight` directory entry is retyped IQ4_XS (one `u32` in the header; the bytes never read) is refused by the loader with the tensor and the type in the error, by the directory scan alone, by the reference load too, and by `refuse_rechart`; the untouched fixture refuses nothing.
- `qwen4_load_tests::native_faces_dequantize_nothing_at_load` — a serving load of the fixture forms no Q8_0/Q5_K/Q6_K element, no IQ4_NL element (the raw rows), none of the Q4_K gate/up experts (the passthrough), and exactly the elements of the tensors that take a chart or an f16 row, each once, whole; the reference load forms every packed tensor once. The tally is a `cfg(test)` counter in `gguf::dequant_raw`.
- Counts on the benchmark host (haswell, `gpu` feature): - the `qwen4_load_tests` tests: 13 passed / 0 failed (both pins above included), in every run of the suite on this tree.
- the full lib suite on the final tree: 289 passed / 5 failed / 10 ignored — the three pre-existing failures the item 578 record names (two chat-template framing tests in `serve::server`, one `.seed` read in `serve::countlm_serve`) plus two environment-sensitive tests that fail under the loaded card (the item 579 sweep holds it under the lease while these ran): `gpu::qwen4_device_tests::idx_topk_cut_timings`, a GPU timing test, and `tiers_gguf_tests::gguf_tier_load_page_cache_is_bounded_by_one_layer_s_tier_bytes`, a page-cache measurement that depends on what else the test process holds; each passed in one of the two earlier full runs of this same tree.
- the same-source control, clean main 737258d4, full suite under the same full card: 268 passed / 24 failed / 10 ignored — the device tests fail wholesale when the card is full, which is the card's state, not the patch's.
- rustfmt 0 diffs in the changed files (PR 83's five files remain unformatted on main); clippy `-D warnings` over lib and tests: 0 findings in the changed files; the lib clean with PR 83's `too_many_arguments` allowed.
- the device tests on a free card, under the item lease: to follow on this PR (the queue holds them).

## Open after this PR

The four items of the audit page's last section: the IQ4_XS carrier (refused here until the basis tag), the Q5_K / IQ4_NL row readers for `dequant_row_fixed`, `device_face`'s re-chart arms (an unquantized activation binding), and the Q4_K native face (a serving-arithmetic change with its own measurement).
