# Item 710 receipts - the chain onto apeiron v0.5.0

Operately `orca-item-710-the-chain-GqJueXbebLvAZeNCBHbuYU` (Orca item 710).
Follow-up branch `yokoszn/item710-tag-gate`. PR 112 was merged by the owner by hand (merge commit
`6968a4ddbe119ea69586850797aba946cd19e983`, merged 2026-12-21T08:16:15Z, zero reviews) [receipt:
`rows/pr112-merge.json`]; the owner ruling is that the merge stands as the review and the gate runs
post-merge at the merge result, fixes forward. **PR 117 is MERGED as main
`4de3ce6294401ff54404e678d1cf102cb803ea49` (2026-12-23T17:40:02Z, the reviewed head `881025ae`, three
reviews) [receipt: `merge-gate/merge-read.json`]; the owner rung gate at the merge result is the
section below, its receipts under `merge-gate/` on the branch `yokoszn/item710-rebase-note` (PR 118,
the draft for the coordinator) beside the rebase note `serving/peregrine/docs/item710-rebase-note.md`.**
This branch is NOT the PR 113 slot.

**Every number in this README is read from a committed receipt file under this directory, and
`check_readme_numbers.py` (committed, its run in `check-output.txt`) finds each one there.** Fix
round 1 (the round-2 review's G2) rewrote the file on that rule: rows whose numbers had no committed
receipt are marked NOT RUN below, and the second serving-build pass's rows and stderr - the pass the
UD row's text described - are committed as their own files (`rows/ud-device-rows-pass2.*`).

## The merge result, and this branch

A clean checkout of main `9252200b` (the merge result plus two documentation commits) does not
compile the serving lib with the `gpu` feature: **4 errors** [receipt:
`gate/merge-result-cargo-check.log`, a `cargo check --features gpu --lib` at that commit] -
`qkv_rope_batch_bytes` takes 12 arguments but 11 were supplied, `attn_prefill_tiled_bytes` takes 11
but 10 were, and two non-exhaustive `Carrier` matches (the tag has 18 variants; `Q5K`, `IQ2_XXS`,
`IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ3_XXS`, `IQ3_S`, `IQ1_M` were not covered). This branch fixes exactly
those four: the two `subgroup` arguments (now the named constant `PREFILL_SUBGROUP`, value 1) and
the eight carrier arms in both matches. Every count below is at this branch's head, which is main
plus that fix.

## The pin

| what | value |
|---|---|
| tag | `v0.5.0`, tag object `fd7b8d6d2fcee5fa336989c5570e5606369f5c67`, deref `5d25d4a80f22a7bba73f602add258a0f2e3a908b` |
| `apeiron` | `git+https://github.com/webfold-ai/apeiron?tag=v0.5.0#5d25d4a8` (was `?tag=v0.4.2#f7ae7ead`) |
| `nous` | `0.1.0` from the same tag source, `default-features = false, features = ["engine"]` |
| feature | `gpu = ["nous/gpu"]` (was `apeiron/gpu`) |

`nous` has no release target of its own - `.caretaker/release-targets.toml` lists only
`apeiron-derive` and `apeiron` - so it is consumed through the apeiron workspace by the apeiron tag.
The lock diff names the tag.

## The derived as-stored list at the tag (split: the basis, the peregrine chain)

`refused_as_stored_is_derived_from_the_basis` probes every as-stored serving entry
(`row_dot_native`, `row_dot_fast`) of the tag's `chart_native` face. Measured:

| type | row_dot_native | row_dot_fast | basis serves |
|---|---|---|---|
| Q2_K | no | yes | yes |
| Q3_K | no | no | no |
| Q4_K | yes | no | yes |
| Q5_K | yes | yes | yes |
| Q6_K | yes | yes | yes |
| Q8_0 | yes | yes | yes |
| IQ2_XXS | no | no | no |
| IQ2_XS | no | no | no |
| IQ3_XXS | no | no | no |
| IQ1_S | no | no | no |
| IQ4_NL | no | no | no |
| IQ3_S | no | no | no |
| IQ2_S | no | no | no |
| IQ4_XS | no | no | no |
| IQ1_M | no | no | no |

`BASIS_AS_STORED` = {Q2_K, Q4_K, Q5_K, Q6_K, Q8_0}; `REFUSED_AS_STORED` = the other ten; the two
partition the fifteen packed types. The UD-Q4_K_M splits carry only Q4_K/Q5_K/Q6_K/Q8_0 and the
GSQ-RCO shard is read at the row below - the table is recorded as measured.

**Correction after the first row pass (the derivation fix).** The table above read only
`chart_native`. The test now probes four entries by type id - the CPU chart's `row_dot_native` and
`row_dot_fast`, the DP4A table (`Carrier::lattice_of_ggml_type`) and the IQ4 carrier
(`lattice_rows`) - and a type served by any of them is served. Measured at the tag: **`Q3_K` alone
is refused**; the chart serves `Q2_K`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`, and the DP4A table and the IQ4
carrier serve `IQ4_XS`/`IQ4_NL`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ1_S`/`IQ3_XXS`/`IQ3_S`/`IQ1_M`.
`BASIS_AS_STORED` is the 14, `REFUSED_AS_STORED` is {`Q3_K`}.

**Second correction, after the serving-build pass (this head).** "Served" there is the BASIS's
verdict - the device chain's lattice carriers. The HOST loader (`load_model_qwen4exp_gguf`) serves
natively only what `chain_native_able` names - `Q5_K`/`Q6_K`/`Q8_0` - and every other expert type
takes the role-chart path, which dequantizes; in a serving build the dequantizer refuses the IQ
family by name (`gguf.rs`, `refused_at_dequantizer`, `#[cfg(not(any(test, feature = "oracle")))]`).
In the TEST build the oracle decoder exists, so a test loads such a file by dequantizing its IQ
experts into the chart. That was the UD-Q4_K_M row at `53ea093d`; at this head the host expert loop
serves the two IQ4 types as stored through the carrier (the section below) and the row is the
serving-build load. The derivation test's
"BASIS_AS_STORED is the 14" stands as a statement about the basis; it is not a statement that the
host loader serves the nine IQ types as stored.

**The Q8_0 and Q5_K grouping.** In the tag's device chain a `Q8_0` tensor is served only as stored,
in the `Q8` chart (`nous/src/gpu/decode/upload.rs:150`), and the as-stored `Q5_K` branch of
`pack_group` consults its own header (`nous/src/gpu/decode/state.rs:218`); `pack_group` refuses a
mixed group by name, so the lossy Q8_0 re-chart the item 727 audit found is never taken.

## The merge gate at main `4de3ce62` - the owner rung (receipts under `merge-gate/`)

On a clean checkout of main `4de3ce62` (the branch `yokoszn/item710-rebase-note` created at
`origin/main` before any file was added; the merge changed 87 serving files) [receipt:
`merge-gate/gate-run.log`, `merge-gate/merge-changed-files.txt`]:

| gate | result |
|---|---|
| `basis_identity`, the shared names, at the v0.5.0 basis [synthetic] | **18 rows, 4 DIFF** - `quantize_vec_bytes` fork 3280 / nous 3372, `fused_rope_kv_bytes` 6108 / 4724, `pool_fill_bytes` 3244 / 17204, `pool_alloc_bytes` 4936 / 5232 [receipt: `merge-gate/basis_identity.log`, `merge-gate/basis_identity-diff-rows.txt`] |
| `basis_identity`, `APEIRON_FORK_FORMS=1` [synthetic] | **43 rows, 12 DIFF** - the four above and `attn_qgate_split(+segs=1)` 1436 / 1464, `silu_mul_q(+segs=1)` 3520 / 3612, `silu_mul_q_slot(+segs=1)` 3748 / 3820, `attn_qgate_split(+segs=4)` 2448 / 2476, `silu_mul_q(+segs=4)` 4184 / 4276, `silu_mul_q_slot(+segs=4)` 4412 / 4500, `idx_pool_build` 3820 / 3892, `idx_q_prepare` 3484 / 3536 [receipt: `merge-gate/basis_identity-fork-forms.log`, `merge-gate/basis_identity-diff-rows.txt`] - the table the first lane recorded at the tag, now receipted at the merge result |
| the chain pin `every_width_pins_the_sequential_greedy_tokens` | **passed**, 5.82 s [receipt: `merge-gate/every_width_pins_the_sequential_greedy_tokens.log`] |
| the pool device test `vram_pool_device_chain_weighted_sum_and_eviction` | **passed**, 0.42 s [receipt: `merge-gate/vram_pool_device_chain_weighted_sum_and_eviction.log`] |
| the same-prompt-twice test, `same_prompt_twice_is_bit_identical_on_the_real_checkpoint` | **passed on the fixture pair** (tiny-qwen4, a 31-id prompt; the first attempt with a real-tokenizer prompt file refused at the embedding, `raw row 785 past 32 rows` - the wrong prompt file, kept as the record) [receipt: `merge-gate/same-prompt-twice-fixture.log`, `merge-gate/same-prompt-twice-fixture-first-attempt.log`] and **passed on the UD-Q4_K_M checkpoint** (the arithmetic prompt's 32 ids, 78.45 s) [receipt: `merge-gate/same-prompt-twice-ud.log`, `merge-gate/pass-a-same-prompt.log`] |
| the gpu-feature lib suite, once, serial, under the lease | **75 passed, 1 FAILED, 3 ignored**, then the known teardown SIGSEGV (signal 11 during `gpu_chunk::tests::a_second_width_in_one_context`, which passes alone, 0.80 s) [receipt: `merge-gate/lib-suite.log`, `merge-gate/a_second_width_in_one_context.log`] - the scrubbed suite log is byte-identical to the fix head's `gate/lib-suite-fix.log`, the suite aborting before any timing line, so two runs differ in nothing; the FAILED test is `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`, the item 578 pre-existing class (`bad magic (not a HTCLM01 .seed)`), FAILED alone too [receipt: `merge-gate/modelfold_written_artifact_loads_and_scores_identically.log`]; the 3 split tests passed [receipt: `merge-gate/a_*.log`] |
| rustfmt `--check --edition 2021` over the serving crate | **273 diff blocks in 52 of the 298 crate files**, pre-existing at main, named by file, not fixed [receipt: `merge-gate/rustfmt-crate.txt`, `merge-gate/rustfmt-crate-by-file.txt`, `merge-gate/crate-rs-files.txt`] |
| clippy `-D warnings -A clippy::too_many_arguments` on the serving crate | `--lib` clean and `--examples` clean [receipt: `merge-gate/clippy-lib.log`, `merge-gate/clippy-examples.log`]; `--tests` **12 pre-existing lints** at main, named, not fixed - 4 `useless use of vec!`, 2 `the loop variable r is used to index rows`, 1 each of `very complex type`, `useless use of format!`, `the loop variable i is used to index r`, `... to index lg`, `manual RangeInclusive::contains` [receipt: `merge-gate/clippy-tests.log`, `merge-gate/clippy-tests-by-lint.txt`] |
| the exposure scan over the crate's tracked files changed by the merge | **0 hits over 87 files** [receipt: `merge-gate/exposure-merge.out`, `merge-gate/merge-changed-files.txt`] |

**The UD-Q4_K_M pair restored.** The pair had left the box with the item 578 cache; it was
re-downloaded from the publisher's Hugging Face repository (`unsloth/Qwen4-35B-A3B-GGUF`, the
`UD-Q4_K_M` directory; the LFS oids the tree API names are the receipts' digests) - part 1
23,664,328,800 B, part 2 11,520,258,240 B - and verified: **both sha256 digests are the receipts'**
(d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433 and
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4) [receipt:
`merge-gate/restore-ud.log`, `merge-gate/restore-ud-run1.log`]; the volume read 19,756 MB free
after it.

**The UD-Q4_K_M row at the merge result** [real: the UD-Q4_K_M parts, same shas; split 9b4490db3a8a
where the pin applies], the serving build (the bench `a60e448b4cfd7e6a`, the same digest as the fix
head's build - the trees are identical), the device chain, under the lease (MemAvailable 40,992 MiB and
root 11,797 MB at the take, the box load 11.68 / 6.85 / 5.55 - other lanes beside; the bench's swap
floor set to 0 for the pass, SwapFree 0 before the 2K row) [receipt: `merge-gate/pass-b-ud-rows.log`]:
the load 76.72 s, RSS 23,702.9 MiB, high-water 24,154.5; **the 32-token rows**, one run each
[receipt: `merge-gate/ud-device-32.rows.jsonl`]: arithmetic (32 prompt tokens) seq TTFT 20,720 ms,
prefill 1.5444 tok/s, decode 1.1082 tok/s; auto (chunk 64) 13,643 ms / 2.3456 / 4.3493; format (58)
seq 20,325 / 2.8537 / 2.087, auto 17,849 / 3.2495 / 3.0264; coding (53) seq 18,336 / 2.8904 / 2.3873,
auto 15,796 / 3.3553 / 2.2829 - slower than the earlier passes' rows beside that load, recorded as
measured; the first 16 greedy tokens per prompt are the earlier passes' (the chain is deterministic:
seq/auto agree 14 of 16 at index 14, 11 of 16 at index 11, 16 of 16) [receipt:
`merge-gate/ud-first16-compare.log`]; **the 2K row** (2,062 prompt tokens, arithmetic, seq): **TTFT
691,983 ms, prefill 2.9798 tok/s, decode 5.2245 tok/s**, the same first 16 as the earlier pass
[receipt: `merge-gate/ud-device-2k.rows.jsonl`]; **the quality column** (`--nll`): arithmetic
**9.161 bits/token** (perplexity 572.458; 32 tokens; 15.26 s), format **9.3429** (649.386; 29; 15.81
s), coding **6.148** (70.913; 53; 40.12 s) - the bits/token identical to both earlier passes
[receipt: `merge-gate/ud-device-32.rows.jsonl`]; the chunk instrument on the three auto arms: device
submits 20.2 to 21.5 percent of the wall, the routed experts 7,803.9 to 10,615.5 ms on the host over 0
rows on the device [receipt: `merge-gate/ud-chunk-ranges.log`, by `chunk_ranges.py` over `merge-gate/ud-device-32.rows.err`]. The 2K auto row and the other 2K
prompts were not taken in that hold; they are in the second evening's rows below.

**The device-against-host first-token agreement, recorded as measured** (no lease - the host chain
uses no device) [receipt: `merge-gate/pass-d-ud-host.log`, `merge-gate/ud-first-token-compare.log`]:
the as-stored HOST chain at 32 prompt tokens (load 61.53 s, RSS 23,234.0 MiB): TTFT 8,903 ms, prefill
3.5944 tok/s, decode 2.6695 tok/s, first 16 `[4754, 8944, 763, 220, 19, 17, 92, 248046, …]`; the
device chain's seq row `[760, 1156, 369, 9859, 264, 4145, …]`: **the first token DISAGREES (760 against
4754), 0 of 16 agree** - the same two arrays the earlier pass measured, reproduced at the merge result;
**item 831 carries the fix** (the device path's Q5_K-to-Q8 re-chart class), not explained away here.

**The first attempt at the pin, refused.** The 16-token pin under `PREFILL_MATCH_DECODE=1` at
32 prompt tokens: the lease wrapper's admission REFUSED the hold at 19:47Z - root 3,955 MB free
against the 8,000 MB floor at the take (MemAvailable 38,157 MiB, the box load 6.72 / 10.95 / 10.47)
[receipt: `merge-gate/pass-c-ud-pin.log`]; two further attempts at 20:17Z and 20:26Z were refused on
the 42,000 MiB memory gate and on the root floor again (5,859 MB) [receipt:
`merge-gate/pass2-1-refused.log`, `merge-gate/pass2-1-refused2.log`].

**The second evening's holds - the root floor per pass.** On the coordinator's decision the five
LOG-ONLY holds of the second evening (kilobytes of rows and logs; no build, no target dir, no tmpfs
growth) ran at a **4,000 MB root floor** with the MemAvailable gate at 32,000 MiB, a hard stop if the
root fell under 3,000 MB mid-pass, and both readings written on each pass's readings file; anything
that writes more than logs keeps the 8,000 MB floor. Each pass names its floor in its readings file.
Two instruments, for the reader: the bench rows carry the binary's own default floor field
(`floor_mib` 8,000), a property of the bench and not of these holds - the readings files are the
record of the floor each hold ran at (the round-3 review's N-4, recorded here, not changed).

| the second evening's holds | result |
|---|---|
| the 16-token pin under `PREFILL_MATCH_DECODE=1` at 32 prompt tokens, the arithmetic prompt, every arm | **5 of 5 arms agree** with the seq arm on the first 16 greedy tokens - and on every generated id (`equal_all_ids` true on each pin row); the dial-on load 65.74 s, RSS 23,700.5 MiB; seq TTFT 11,935 ms, prefill 2.6811 tok/s, decode 3.2568 tok/s; 16: 9,204 ms / 3.4768 / 2.7194; 32: 5,802 / 5.5158 / 2.5435; 64: 5,448 / 5.8741 / 2.2392; auto: 10,935 / 2.9263 / 2.1692 - the box quieter than the first pass (load 2.96 at the take, root 5,859 MB over the 4,000 MB floor, MemAvailable 43,277 MiB) [real: the UD-Q4_K_M parts per the SHA256SUMS; split 9b4490db3a8a where the pin applies] [receipt: `merge-gate/ud-pin-32.rows.jsonl`, `merge-gate/pass2-1-pin-32.log`, `merge-gate/pass2-1-pin-32.readings`] |
| the 2K pin row under `PREFILL_MATCH_DECODE=1` - the arithmetic prompt at 2,062 prompt tokens, the seq arm (the dial-on prefill), 16 new tokens | **run**: load 55.65 s, RSS 23,702.8 MiB; **TTFT 370,547 ms, prefill 5.5647 tok/s, decode 5.2339 tok/s**; the first 16 greedy tokens `[760, 3296, 16561, 364, 279, 2542, 314, 220, …]` are the dial-off 2K seq row's (the row above) - the dial-on and dial-off 2K prefills agree on the first 16 [real: the UD-Q4_K_M parts per the SHA256SUMS; split 9b4490db3a8a where the pin applies, like-for-like on one split] - the box quiet (load 1.05 at the take, root 5,844 MB over the 4,000 MB floor, MemAvailable 44,827 MiB) [receipt: `merge-gate/ud-pin-2k.rows.jsonl`, `merge-gate/pass2-3-pin-2k.log`, `merge-gate/pass2-3-pin-2k.readings`] |
| the 2K auto row - the arithmetic prompt at 2,062 prompt tokens, the auto arm (chunk 64), and the format prompt's 2K seq row | **run**, one hold, dial-off: the auto row **TTFT 262,104 ms, prefill 7.8671 tok/s, decode 5.6098 tok/s** (load 55.84 s, RSS 23,702.8 MiB), its first 16 the seq rows' `[760, 3296, 16561, 364, 279, 2542, 314, 220, …]` - at 2K the two arms agree where the 32-token prompts do not; 33 chunk lines, the 32 from position 64 on reading wall 1,901.5 to 8,878.4 ms, device submits 22.1 to 29.3 percent of the wall, the routed experts 890.0 to 4,495.4 ms on the host over 0 rows on the device (the box quiet: load 1.09 at the take, root 5,832 MB over the 4,000 MB floor, MemAvailable 44,820 MiB); format~2048 seq **TTFT 374,034 ms, prefill 5.5049 tok/s, decode 5.2997 tok/s** (load 56.2 s), first 16 `[760, 1156, 579, 9640, 369, 264, 2612, 314, …]` [real: the UD-Q4_K_M parts per the SHA256SUMS; split 9b4490db3a8a where the pin applies, like-for-like on one split] [receipt: `merge-gate/ud-2k-auto-arithmetic.rows.jsonl`, `merge-gate/ud-2k-seq-format.rows.jsonl`, `merge-gate/ud-2k-chunk-ranges.log`, `merge-gate/pass2-4-2k-a.log`, `merge-gate/pass2-4-2k-a.readings`] |
| the coding prompt's 2K seq row | **run**, one hold, dial-off: coding~2048 seq **TTFT 369,093 ms, prefill 5.565 tok/s, decode 5.0262 tok/s** (load 56.77 s, RSS 23,702.8 MiB), first 16 `[71093, 12305, 198, 727, 884, 2784, 11, 292, …]` - the 32-token coding row's own opening (load 1.22 at the take, root 5,820 MB over the 4,000 MB floor, MemAvailable 44,833 MiB) [real: the UD-Q4_K_M parts per the SHA256SUMS; split 9b4490db3a8a where the pin applies, like-for-like on one split] [receipt: `merge-gate/ud-2k-seq-coding.rows.jsonl`, `merge-gate/pass2-5-2k-b.log`, `merge-gate/pass2-5-2k-b.readings`] |
| llama.cpp b13171 beside the chain on the same file and prompts - the CUDA backend, 10 of the 41 layers on the card (`-ngl 10`), the pre-templated prompt text fed verbatim through a passthrough jinja template under `-st`, greedy, 32 new tokens | **run**, one hold (its first attempt refused `--no-cnv`, a flag this build no longer has [receipt: `merge-gate/pass2-2-llama-round1.log`, `merge-gate/llama-b13171-round1-greedy-32.out`]; the build `b1-88405c1`, `llama-cli` 3699fec9f6212d40 [receipt: `merge-gate/llama-b13171-build.log`]): at 32 prompt tokens **prompt 27.1 t/s, generation 8.9 t/s**, the answer `{"answer": 42}` [receipt: `merge-gate/llama-b13171-greedy-32.out`]; at 2K **prompt 336.0 t/s, generation 9.6 t/s**, the same answer [receipt: `merge-gate/llama-b13171-greedy-2k.out`] (load 2.33 at the take, root 5,860 MB over the 4,000 MB floor, MemAvailable 44,826 MiB [receipt: `merge-gate/pass2-2-llama.readings`]). **The reference runtime sides with the as-stored host chain**: the host chain's visible answer at 32 is `{"answer": 42}<|im_end|>` in 16 tokens with EOS [receipt: `merge-gate/ud-host-32.rows.jsonl`] and llama.cpp's is `{"answer": 42}`; the device chain's visible text is degenerate - at 32 `The user is asking a simple arithmetic question: 1 + 1 = 2. ...` and at 2K `... 17 + 34 = 73. ... The answer is 47. ...`, 128 tokens and no EOS [receipt: `merge-gate/ud-device-32.rows.jsonl`, `merge-gate/ud-device-2k.rows.jsonl`, `merge-gate/ud-2k-auto-arithmetic.rows.jsonl`]. Beside it on the same card: our 2K prefill reads 5.5647 tok/s (seq) and 7.8671 (auto) against llama.cpp's 336.0; our 32-token prefill 2.6811 (the pin's seq, quiet box) against 27.1; our decode 5.2 to 5.6 against 8.9 to 9.6 [other_checkpoint llama.cpp b13171; real: the UD-Q4_K_M parts per the SHA256SUMS; split 9b4490db3a8a where the pin applies, like-for-like on one split]. The prompts are the bench's own texts [receipt: `merge-gate/llama-prompt-32.txt`, `merge-gate/llama-prompt-2k.txt`]. |

## basis_identity at the tag (split: the chain's builders, the vendored fork) - run at the merge result

The per-builder SPIR-V byte-length table the first lane measured at the tag was recorded only in that
lane's review logs and was withdrawn from this README in fix round 1; the merge gate at main
`4de3ce62` ran the example in both modes and the table is in the merge-gate section above, every DIFF
row named [receipt: `merge-gate/basis_identity.log`, `merge-gate/basis_identity-fork-forms.log`].
The method stands - the chain's builders beside the vendored fork's on fixed synthetic shapes, byte
lengths compared.

## The loader fix: the split KVs are advisory (Orca item 710, this branch)

`Gguf::open` decided a split set by the filename suffix and refused a missing sibling outright, so
the GSQ-RCO IQ2_S file (named as part one of two) could not load, and the detection arms that
route by `Gguf::open(path).is_ok()` misread it. Now:

- a named sibling that is not on disk is recorded in `Gguf::missing_splits` and the load goes on
  with the parts that exist; a sibling on disk that does not parse is still a hard error naming it;
  a path the naming pattern cannot read names no sibling and is not an error; a tensor named in two
  parts is a corrupt set, refused by name (fix round 1);
- the load succeeds if and only if every tensor the architecture needs is in the loaded parts:
  `Gguf::require_tensors` refuses by name, listing the absent tensors and the missing path, and
  every lazy `no tensor` refusal carries the missing paths too;
- the qwen4exp loader runs the check before any tensor byte is read, over its own read sites
  family for family (the hc mixers, the recurrent or the attention family per layer, the indexer,
  the PLE module and its table, the router and the experts, the shared expert, the head; the lm
  head only when present - the forward ties to the embedding otherwise); the nextn/MTP block is
  never listed.

**Fix round 1 - the presence gates when a part is missing.** The round-2 review named the hole:
with every part loaded a presence gate (the indexer behind `indexer.q_proj`, the PLE module behind
`ple_key`, the shared expert behind `ffn_gate_shexp`, the lm head behind `output.weight`) IS the
file's own word, but with a declared part missing the marker may be in that part, and its absence
then dropped the whole family silently - the PLE block skipped, the head tied, the shared expert
gone: a wrong model, not a refusal. The rule is now `qwen4exp_split_preflight` (kept apart from the
loader so it is testable on a synthetic GGUF alone):

- the split metadata is accounted first (`Gguf::split_account`): with a part missing, a header that
  names no `split.tensors.count` refuses, and parts holding more tensors than it names refuse;
- with a part missing, every presence-gated family is required by the HEADER'S OWN DECLARATION
  instead of its marker - the PLE module on every layer `ple.layers` names and its table, the
  indexer on every attention layer when `attention.indexer.head_count` is above zero, the shared
  expert unless `expert_shared_feed_forward_length` declares none, the lm head unless
  `tie_word_embeddings` declares it tied - and an undeclared family's absent marker is itself
  required, so its absence refuses by name with the missing path;
- a deficit - tensors the metadata names that are in no loaded part - is admitted only once every
  tensor the loader reads is present, which leaves the skip list (`SPLIT_SKIP_LIST_INFIX =
  ".nextn."`, the nextn/MTP block the loader never reads, BY NAME) as the only family that can be
  absent; the admission is printed with its count.

Tests on synthetic GGUFs (header-only writes, no fixture) [synthetic]: a file named with the
`-00001-of-00002` suffix carrying two-part metadata but a complete tensor set opens and passes the
needed set under the missing part; the same with one needed tensor absent refuses by name with the
missing path, and a lazy read of it refuses the same way; a present but corrupt sibling is still an
error - **3 passed / 0 failed** at `53ea093d` [receipt: `rows/newtests.log`]. Fix round 1, at the
fix head: part two holding the PLE table refuses by name (`per_layer_token_embd.weight` and the
missing path); part two holding the PLE module's marker refuses by name (`blk.1.ple_key.weight`,
`blk.1.ple_conv1d.weight`, the table); part two holding only a nextn tensor loads (the deficit of
one admitted under the skip list); the skip list names the GSQ shard's six and the toy fixture's
three nextn tensors and no trunk, head or PLE tensor; a missing part with no tensor count refuses;
a tensor in two parts refuses by name - **6 passed / 0 failed** [receipt: `gate/<test name>.log`].
The IQ2_S shard re-read on the release bench at the fix head (the bench `a60e448b4cfd7e6a`, built
at `fec4b56a`) refuses by name: `1 needed tensor(s) in no loaded part: per_layer_token_embd.weight
— the split set names a part that is not on disk: …-00002-of-00002.gguf` [receipt:
`rows/gsq-rco-refusal-r1.log`].

## The item 720 builders' subgroup width: explicit, never a default (Orca item 710)

`qkv_rope_batch_bytes` and `attn_prefill_tiled_bytes` take the device's subgroup width as their
last argument, and it selects the reduction form: `1` is the portable form (the row's shared tree
for the absmax, the non-online attention walk), exact on every device at some cost; the device's
own width (32 on the 3060) selects the `subgroupMax` forms, exact only where the width is the
device's. The chain built for the literal `1` at both call sites; at `53ea093d` the value is the
named constant `PREFILL_SUBGROUP` (`serving/peregrine/src/serve/gpu.rs`) with its reason, and the
two call sites name it. It is not `attn_tile_shape`'s `kp` (the K-slab dim-chunk count, also 1), a
different parameter. The pin that catches a wrong value is the row below.

## The IQ4 carriers in a serving build (Orca item 710, this branch)

The coordinator's decision on the correction above, under the owner law - the stored block is the
carrier and there is no dequantizing step on the serving path: in a serving build the two IQ4
types, `IQ4_XS` and `IQ4_NL`, are served by the nous iq4 carrier's row dot [receipt:
`gate/an_iq4_row_through_the_loop_is_the_carrier_row_dot.log`] (`nous/src/engine/iq4_carrier.rs`
at the tag: `Q8Activation::quantize` over the Q32.32 activation, `iq4_rows` folding every stored
block against the int8 chart, exactly, in Q32.32) AS STORED - never by the test-build oracle decoder
and never by an f32 expansion. Wired (`471783d3`, `cb96fc0e`, `e03fef67`):

- `chain_native_able` - the ONE function the dense pack, the expert loop and the tier fetch share -
  names `IQ4_XS` and `IQ4_NL` beside `Q5_K`/`Q6_K`/`Q8_0`, and `iq4_carrier_type` names the two
  the carrier serves; `native_face_proj` packs their blocks VERBATIM into `Proj::rown` as it does
  the K-quants';
- the native face's activation plan is an enum - the chart families' `ActPlan`, or the carrier's
  `Q8Activation` built from the same Q32.32 vector under the same pre-shift - so BOTH matvec routes
  (the sequential matvec and the rows subset) fold an IQ4 row through
  `nous::engine::iq4_carrier::iq4_rows` and finish with the one division to f32. The derivation
  test still holds `chain_native_able` inside the basis (the two are `iq4_carrier`-served there).

Tests [synthetic]: **`an_iq4_row_through_the_loop_is_the_carrier_row_dot`** - an IQ4_XS weights row (four IQ4_XS blocks of 256) and an IQ4_NL weights row (four IQ4_NL blocks of 32), gguf-shaped, through the three CPU routes the loop runs [receipt: `gate/an_iq4_row_through_the_loop_is_the_carrier_row_dot.log`]
(the sequential matvec, forced portable, the rows subset) equal `iq4_rows` on the same bytes
and the same Q32.32 activation bit for bit, and sit within the activation quantization bound of the
f64 reference over the oracle dequant (the decoder a serving build does not carry): **passed** at
`e03fef67` [receipt: `gate/an_iq4_row_through_the_loop_is_the_carrier_row_dot.log`].

The release lock, run: **`the_release_rlib_has_no_iq4_xs_decoder_and_references_the_iq4_carrier`**
(`tests/refused_as_stored_release_lock.rs` - the `nm` check the file had documented and never run):
`nm -C` over the `libperegrine` rlib the test links finds **0 `IQ4_XS` decoder symbols and the iq4
carrier row dot referenced** - in the dev profile's rlib and in the RELEASE rlib
(`libperegrine-bbd3ba340b25cfbd.rlib`, built `--release --features gpu` at `e03fef67`), 6 passed /
0 failed both times [receipt: `gate/release-lock-dev.log`, `gate/release-lock-release.log`].

The e3a bench gained `--nll` (the quality column: each scored prompt's own text teacher-forced
through the served read, `Engine::bits_per_token`, and its perplexity) and a per-pass swap floor
(`ITEM578_SWAP_FLOOR_MIB`, default unchanged at 2,000 MiB) at `8e617b0a`.

## The gate at the fix head (`fec4b56a`; the lib code head is `decb4c70`, the tests' `fadb3796`)

| gate | result |
|---|---|
| lib suite, `--features gpu`, serial | **75 passed, 1 FAILED, 3 ignored**, then the known teardown SIGSEGV (exit 101, signal 11 during `gpu_chunk::tests::a_second_width_in_one_context`) [receipt: `gate/lib-suite-fix.log`] - the count is of the tests that ran before the abort, the six new split tests among them; the tests after it in alphabetical order are run by name below, as at every head of this branch |
| the FAILED test | `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically` - pre-existing on the modelfold side (item 578 class: `bad magic (not a HTCLM01 .seed)` at `countlm_serve.rs:1241`), the same panic the reviewer recorded at `d7e2bfe8`; FAILED alone too [receipt: `gate/modelfold_written_artifact_loads_and_scores_identically-fix.log`] |
| the named tests the abort cuts off | `a_second_width_in_one_context` **passed** (0.79 s), `every_width_pins_the_sequential_greedy_tokens` **passed** (5.69 s), `vram_pool_device_chain_weighted_sum_and_eviction` **passed** (0.40 s) [receipt: `gate/<name>-fix.log`]; `refused_as_stored_is_derived_from_the_basis`, `qwen4_fixture_loads_by_architecture`, `an_iq4_row_through_the_loop_is_the_carrier_row_dot` **passed** [receipt: `gate/<name>.log`] |
| the release lock, dev profile and RELEASE profile | **6 passed / 0 failed** both; `nm -C` on the rlib: 0 `IQ4_XS` decoder symbols, the iq4 carrier row dot referenced (the dev rlib `libperegrine-20b6f026e922db9c.rlib`, the RELEASE rlib `libperegrine-bbd3ba340b25cfbd.rlib`) [receipt: `gate/release-lock-dev.log`, `gate/release-lock-release.log`] |
| the split tests (named) | **9 passed / 0 failed** - the three of the first pass and the six of fix round 1 [receipt: `gate/a_*.log`, `gate/the_skip_list_names_the_nextn_block_and_nothing_else.log`]; each also ran in the suite before the abort |
| clippy `--lib -D warnings -A clippy::too_many_arguments`, and `--examples` | clean [receipt: `gate/clippy-fix-lib.log`, `gate/clippy-examples-fix.log`]; the release bench rebuilt at this head (`qwen4_e3a_bench` `a60e448b4cfd7e6a`) [receipt: `gate/build-release-bench-fix.log`] |
| rustfmt `--check --edition 2021` on every touched file | 0 lines of diff on `gguf.rs` and `loaders.rs` [receipt: `gate/rustfmt-fix.txt`] and on the bench [receipt: `gate/rustfmt-bench-fix.txt`] |

The previous head's gate (`14932939`, the receipts README of the last pass) read 69 passed, 3
ignored, 1 FAILED then the known teardown SIGSEGV (exit 101, signal 11 during
`gpu_chunk::tests::a_second_width_in_one_context`) [receipt: `gate/lib-suite.log`]; the named tests
alone passed (`a_second_width_in_one_context` 1.29 s, `every_width_pins_the_sequential_greedy_tokens`
11.96 s, `vram_pool_device_chain_weighted_sum_and_eviction` 0.50 s), the release lock 6 passed /
0 failed in both profiles, clippy `--lib` and `--examples` clean at `14932939` [receipt:
`gate/clippy-lib.log`, `gate/clippy-examples-1493.log`], rustfmt 0 lines of diff [receipt:
`gate/rustfmt-*.txt`]; `--tests` carries 12 pre-existing lints outside this change (`zaya/tests.rs`,
`asstored_tests.rs`, `qwen4_load_tests.rs`, `fold_prune.rs`, `hadamard.rs`). The lib suite log is
from that head; the fix head's suite is the row above.

## The rows

| row | where | result |
|---|---|---|
| GSQ-RCO IQ2_S at 32 and 2K through the chain, llama.cpp b13171 beside it on the same file | the 8 GiB card | **not runnable - refused BY NAME at the load** [other_checkpoint GSQ-RCO-IQ2_S, split d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11, like-for-like on one split]: `load_model_qwen4exp_gguf: …-00001-of-00002.gguf: 1 needed tensor(s) in no loaded part: per_layer_token_embd.weight — the split set names a part that is not on disk: …-00002-of-00002.gguf`, at `14932939` [receipt: `rows/gsq-rco-refusal.log`] and again at the fix head on the rebuilt release bench [receipt: `rows/gsq-rco-refusal-r1.log`]. **The previous head's reading is corrected by this measurement**: the header (metadata only) carries the whole nextn block (6 tensors on `blk.40`) and the PLE module on block 1 (`qwen4exp.ple.layers = [1]`, 6 tensors), and NOT `per_layer_token_embd.weight` - the 912th tensor is the PLE table, which the forward needs (`qwen4.rs`: "a PLE block without the per-layer table" panics). Part 1 alone is not a whole model; the download of part 2 is the blocker. |
| llama.cpp b13171 on the same file, by its suffixed name and through a symlink without the suffix | the 8 GiB card | **refused both ways** [other_checkpoint GSQ-RCO-IQ2_S]: by the suffixed name, `failed to open GGUF file '…-00002-of-00002.gguf' (No such file or directory)' then `failed to load GGUF split`; through the symlink, `invalid split file name` [receipt: `rows/llama-b13171-verdicts.log`]. The reference runtime names the missing file; ours names the missing tensor. |
| **UD-Q4_K_M in the SERVING build** - the device chain at 32 and 2K | the 8 GiB card | **the pair LOADS** [real: the UD-Q4_K_M parts, sha256 d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433 and 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4; split 9b4490db3a8a where the pin applies]: the first serving-build load of this pair at any head (before this branch the IQ4_XS experts were refused at the dequantizer). Two passes, both stopped by a word rather than finished - **pass 1** (the first serving-build pass; load 64.0 s, RSS 23,716.4 MiB, high-water 24,156.3; stopped at the bench's own swap floor, SwapFree 726 MiB while MemAvailable read 30,952 MiB after the load) [receipt: `rows/ud-device-rows.jsonl`, `rows/ud-device-rows.err`] and **pass 2** (at `8e617b0a`, the bench binary `1812d2441a7a656e`, the swap floor set to 0 for the pass; load 35.91 s, RSS 23,704.2 MiB, high-water 24,156.3, MemAvailable 35,504 MiB after the load; stopped by the owner's word after the 2K seq row) [receipt: `rows/ud-pass-H1.log`, `rows/ud-device-rows-pass2.jsonl`, `rows/ud-device-rows-pass2.err`]. **The 32-token rows of pass 2**, one run each [receipt: `rows/ud-device-rows-pass2.jsonl`]: arithmetic (32 prompt tokens) seq TTFT 7,671 ms, prefill 4.1717 tok/s, decode 3.6623 tok/s; auto (chunk 64) 7,441 ms / 4.3007 / 3.3321; format (58) seq 11,780 / 4.9236 / 5.5443, auto 11,171 / 5.1919 / 3.8235; coding (53) seq 15,441 / 3.4325 / 3.4098, auto 11,268 / 4.7037 / 4.05. **The seq and auto arms do NOT agree on the first 16 greedy tokens on two of the three prompts** [receipt: `rows/ud-first16-compare.log`, by `first16_compare.py` over the rows' `first16`]: arithmetic 14 of 16 agree (first differing index 14), format 11 of 16 (index 11), coding 16 of 16 - and pass 1's one pair, arithmetic, read the same 14 of 16 at the same index. **The 2K row** (2,062 prompt tokens, arithmetic, seq): **TTFT 636,832 ms, prefill 3.2379 tok/s, decode 5.0322 tok/s over 128 tokens in 25.2 s** [receipt: `rows/ud-device-rows-pass2.jsonl`]; the auto 2K row and the other 2K prompts are NOT RUN - the pass was stopped by the owner's word, and the pair has since left the box, so the rows were not re-taken. |
| the quality column, the device chain | the 8 GiB card | each scored prompt's own text teacher-forced through the served read (`--nll`, `Engine::bits_per_token`), pass 2 [real: the UD-Q4_K_M parts, same shas; split 9b4490db3a8a where the pin applies]: arithmetic **9.161 bits/token** (perplexity 572.458; 32 tokens; 8.93 s), format **9.3429** (649.386; 29; 8.05 s), coding **6.148** (70.913; 53; 12.2 s) [receipt: `rows/ud-device-rows-pass2.jsonl`]; pass 1 read the same three bits/token with its own timings (7.02 / 6.86 / 12.79 s) [receipt: `rows/ud-device-rows.jsonl`]. |
| where the 2K prefill goes - the bench's chunk instrument over the 2K seq row | the 8 GiB card | over the 15 chunk lines the pass wrote (positions 64 to 1,024, 64 rows each): **wall 7,779.9 to 9,207.2 ms per chunk; device submits 1,725.5 to 2,322.4 ms = 20.2 to 26.6 percent of the wall; host seams 5,998.1 to 7,152.1 ms; the routed experts 3,943.5 to 4,941.5 ms over 0 rows on the device** [receipt: `rows/ud-chunk-ranges.log`, by `chunk_ranges.py` over `rows/ud-device-rows-pass2.err`]. The device path is host-bound: the GPU works a fifth to a quarter of the prefill and waits on the host's expert matvecs; the next change is the routed experts onto the device carriers. |
| the CPU reference and the first-token agreement | the 8 GiB card's host (the CPU chain, no device; the box at load 13 to 22, two other lanes' test builds beside) | the arithmetic prompt at 32 prompt tokens on the CPU chain: TTFT 17,929 ms, prefill 1.78 tok/s, decode 1.45 tok/s (16 tokens out, EOS at the 8th) [real: the UD-Q4_K_M parts, sha256 d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433 and 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4; split 9b4490db3a8a where the pin applies] [receipt: `rows/ud-cpu-rows.jsonl`, `rows/ud-final-hold.log`]. **THE FIRST TOKEN DISAGREES with the device chain's seq row** - CPU `[4754, 8944, 763, 220, 19, 17, 92, 248046, …]` against device `[760, 1156, 369, 9859, 264, 4145, …]`: **0 of 1 agree** [receipt: `rows/ud-first-token-compare.log`]. The two chains serve the same file through different faces - on the host the exact native Q5_K/Q6_K/Q8_0 rows and the iq4 carrier; on the device Q8 charts (the Q5_K-to-Q8 conversion, the Q6_K dequant fallback) beside the same host expert seam - and this pass does not establish which chain's answer is the reference one; the quality column above was taken on the device chain. The 2,062-token CPU row was NOT run: the CPU chain's 2K prefill reads 1.3 to 2.5 tok/s on this model (the item 578 rows), the whole lease cap alone. |
| the 16-token pin under `PREFILL_MATCH_DECODE=1`, the arithmetic prompt, every arm | the 8 GiB card (the box at load 19 to 22) | **at 32 prompt tokens: 5 of 5 arms agree** with the seq arm on the first 16 greedy tokens (seq, 16, 32, 64 and auto all `[760, 1156, 369, 9859, …]`); the dial-on load 88.82 s [real: the UD-Q4_K_M parts, same shas; split 9b4490db3a8a where the pin applies] [receipt: `rows/ud-pin-rows.jsonl`]. The pass was stopped before the 2K rows: the 2,062-token seq prefill read about 1.4 tok/s at that load and could not finish inside the lease cap (the bench's `pin` rows are written at a run's end, so none was written; the agreement above is read from the rows' `first16`). The dial-on rows read 3 to 4 times slower than the dial-off rows of the main pass (seq at 32: TTFT 21,852 ms against 7,671; prefill 1.4644 against 4.1717 tok/s; decode 1.0176 against 3.6623) beside a box load of 19 to 22 against 3 to 6 - the dial and the co-tenants are confounded in this pass and not separated. |
| the counting pin: `iq4_xs_layers0_7_gateup_through_the_chain_loader_expand_nothing` at the tag, the features `gpu,expand-count`, re-run in the last head's hold | the 8 GiB card | **passed**: **1 passed / 0 failed** in 15.08 s, its own workspace build (a local clone of the cargo checkout at `5d25d4a8`, a release target in tmpfs) - layers 0-7 gate/up through the chain loader - 16 IQ4_XS tensors (the weight format IQ4_XS, the file's own gguf rows), stored GGUF bytes 2,281,701,376 (0.53125 B/w), carrier 2,684,354,560 B (0.625 B/w: the nibble plane plus dm), **f32 expansions 0**; the CPU carrier `iq4_rows` 262,144 rows x 2048 in 0.22 s, f32 expansions 0; device `NVIDIA GeForce RTX 3060`; shard 1 sha256 d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433 [other_checkpoint UD-Q4_K_M, like-for-like on one split] [receipt: `rows/counting-pin.log`]. The pin lives in apeiron's `nous` at the tag; this branch's change is in peregrine. |
| Bonsai dial-zero at 32 and 2K: the PQ2_0 weights of the mtp file as stored (the file's own gguf rows), the device decode, `SERVEFOLD_CHUNKED_PREFILL` unset, one run per n_prompt | the 8 GiB card | **run** [other_checkpoint Bonsai 2.5-27B, split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split] [receipt: `rows/bonsai-dial-zero-rows.jsonl`]: the ctx rows - 32 prompt tokens: TTFT 5,047 ms, prefill 6.3 tok/s, decode 7.1 tok/s (decode step median 158.8 ms); 2,062 prompt tokens: TTFT 410,011 ms, prefill 5.0 tok/s, decode 5.0 tok/s (step median 236.0 ms); the scored prompts (strict pass 6 of 6, the two runs of each identical 3 of 3) - arithmetic (32 tokens) TTFT 5,427 / 5,233 ms, prefill 5.9 / 6.1 tok/s, decode 7.1 / 6.5; format (29) TTFT 4,785 / 4,660 ms, 6.1 / 6.2, 7.0 / 6.8; coding (53) TTFT 8,588 / 8,553 ms, 6.2 / 6.2, 6.5 / 6.6; the load 30.77 s, RSS 8,038.5 MiB (high-water 8,584.8), 1,134 MiB of 8,192 free on the card after the load [receipt: `rows/bonsai-dial-zero.log`]. The `--info` load's device-face column read 0 in this build (`gpu_asked` false on that load), so the fit gate passed on that reading; the residency is read from the card. |
| the subgroup pin: the device chain's first token against the host run's at 8 / 128 / 2,062, and the sub-32 mutation | the 8 GiB card | **the first-token oracle does not separate subgroup 1 from 32 on the 3060** [other_checkpoint Bonsai 2.5-27B, split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split]: the sub-32 mutation agrees with the subgroup-1 run on all six rows (the three scored prompts and ctx 32 / 148 / 2,062; first token and every generated id; TTFT 5,175 / 4,442 / 8,209 / 4,897 / 23,513 / 400,358 ms against 5,570 / 4,538 / 7,951 / 4,958 / 22,936 / 381,164 ms at 1, one run each) [receipt: `rows/subgroup-pin-mutation-compare.log`]; on a 32-lane device both reduction forms are exact maxima, as the builders' sources say. The host twin agrees with the subgroup-1 run on the first token and every id of the two prompts it completed before the 1,800 s lease cap (arithmetic, 32 prompt tokens: TTFT 149,745 ms host / 5,570 ms device; format, 29: 160,593 / 4,538 ms) [receipt: `rows/subgroup-pin-compare.log`, `rows/subgroup-pin-runs.log`]; the host as-stored prefill reads 0.21 tok/s, so the two host rows at 128 and 2,062 prompt tokens - and the run that separates the two subgroups - belong to the owner's desktop host (the RTX 3090 Ti, the item 709 lane's lease); not run here, by the coordinator's word. |

## Decisions

- **The GSQ-RCO IQ2_S file is NOT a whole model named as part one of two** [other_checkpoint GSQ-RCO-IQ2_S]: the
  previous head read its header (GGUF v3, 911 tensors in part 1, `split.no=0`, `split.count=2`,
  `split.tensors.count=912`) and inferred that the absent tensor was in the nextn block [receipt:
  `rows/gsq-rco-refusal.log`]. Measured at `14932939`, by the loader's own refusal and a second
  header read, and again at the fix head [receipt: `rows/gsq-rco-refusal-r1.log`]: the nextn block
  is complete (6 tensors) and the absent 912th tensor is `per_layer_token_embd.weight`, the PLE
  table. The `Gguf::open` fix (the section above) loads the present parts and refuses this file by
  name with the missing path - which is the rule working, and the row is its receipt on the real
  file. Part 2 is the download the coordinator takes.
- **The UD-Q4_K_M pair loads in a serving build at this head** [other_checkpoint UD-Q4_K_M]: the
  coordinator's decision under the owner law - the stored block is the carrier, no dequantizing
  step on the serving path - is wired (the IQ4 carriers section): the host expert loop serves the
  IQ4_XS and IQ4_NL rows through the nous iq4 carrier's row dot, as stored. The device upload
  refuses an IQ4 native face BY NAME (`None` out of `new_qwen4`, an `Err` in the VRAM pool's shared
  pair) - the Q5_K-to-Q8-chart conversion on that path is the lossy re-chart class the item 727
  audit named, recorded, not fixed here. THE MEASURED BOTTLENECK (the chunk instrument on the 2K
  row, the row above) [receipt: `rows/ud-chunk-ranges.log`]: per 64-token chunk 7,779.9 to 9,207.2
  ms of wall, 20.2 to 26.6 percent on the device, the routed experts 3,943.5 to 4,941.5 ms on the
  host over 0 rows on the device - the device path is host-bound; moving the routed experts onto
  the device carriers (which the counting pin proves bit-exact) is the next change.
- **The PR 115 chunk arm is dropped at this re-pin.** apeiron PR 142 (the GDN chunk form) is not in
  `v0.5.0`; the owner leans to not use it (item 748). Nothing is changed here for it.
- PR 142's absence also means the chain's chunked-prefill arm stays on the tag's own chunk form.
- **The seq/auto agreement claim is reduced to what the receipts show** (fix round 1) [receipt:
  `rows/ud-first16-compare.log`]: the first 16 greedy tokens agree on one of the three 32-token
  prompts (coding, 16 of 16) and disagree on two (arithmetic 14 of 16 at index 14, format 11 of 16
  at index 11), in pass 2 and in pass 1's one pair. The earlier README's "agree on all three
  prompts" was wrong; a chunked prefill that changes the greedy ids is a finding for the next
  pass, not a pass.
- **The device chain's answer is the defect, and the reference runtime says so** (the merge gate,
  the second evening's holds): on the same file and the same prompt text, llama.cpp b13171 and the
  as-stored host chain both answer `{"answer": 42}` and stop, where the device chain rambles
  arithmetic nonsense for 128 tokens without EOS [receipt: `merge-gate/llama-b13171-greedy-32.out`,
  `merge-gate/ud-host-32.rows.jsonl`, `merge-gate/ud-device-32.rows.jsonl`]. That visible-answer
  agreement is the merge gate's finding, not item 831's definition: item 831's own done-means is the
  device upload serving `Q5_K` and `Q8_0` through the nous DP4A carriers as stored (no Q8 chart
  conversion, no dequant fallback on a served path), the by-name refusal of what it cannot serve as
  stored, and the pin on the UD file - the first-token agreement of the device chain against the
  as-stored host chain at 32 and at 2K on the 3060 and the 3090 Ti - with the UD device row
  re-measured beside the host row (the rebase note, section 6). The quality column above was taken
  on the device chain and carries its defect.
