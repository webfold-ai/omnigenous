# Item 710 receipts - the chain onto apeiron v0.5.0

Operately `orca-item-710-the-chain-GqJueXbebLvAZeNCBHbuYU` (Orca item 710).
Follow-up branch `yokoszn/item710-tag-gate`. PR 112 was merged by the owner by hand at `9e727ed2`
(merge commit `6968a4dd`, zero reviews); the owner ruling is that the merge stands as the review
and the gate runs post-merge at the merge result, fixes forward. This branch is NOT the PR 113 slot.

## The merge result, and this branch

A clean checkout of main `9252200b` (the merge result plus two documentation commits) does not
compile the serving lib with the `gpu` feature: **4 errors** [receipt: the cargo check log] -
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
experts into the chart. The UD-Q4_K_M row below is that measurement. The derivation test's
"BASIS_AS_STORED is the 14" stands as a statement about the basis; it is not a statement that the
host loader serves the nine IQ types as stored.

**The Q8_0 and Q5_K grouping.** In the tag's device chain a `Q8_0` tensor is served only as stored,
in the `Q8` chart (`nous/src/gpu/decode/upload.rs:150`), and the as-stored `Q5_K` branch of
`pack_group` consults its own header (`nous/src/gpu/decode/state.rs:218`); `pack_group` refuses a
mixed group by name, so the lossy Q8_0 re-chart the item 727 audit found is never taken.

## basis_identity at the tag (split: the chain's builders, the vendored fork) [synthetic]

At the tag, on the chain's shapes, no `gpu` feature needed. These are SPIR-V builder byte lengths
at fixed synthetic shapes, not model output:

- shared names: **14 of 18** byte-identical. DIFF rows (fork / nous bytes):
  `quantize_vec_bytes` 3280 / 3372, `fused_rope_kv_bytes` 6108 / 4724,
  `pool_fill_bytes` 3244 / 17204, `pool_alloc_bytes` 4936 / 5232.
- `APEIRON_FORK_FORMS=1`: **31 of 43** byte-identical. The 12 DIFF rows are the four above plus
  `attn_qgate_split` 1436 / 1464 (segs 1) and 2448 / 2476 (segs 4),
  `silu_mul_q` 3520 / 3612 (1) and 4184 / 4276 (4),
  `silu_mul_q_slot` 3748 / 3820 (1) and 4412 / 4500 (4),
  `idx_pool_build` 3820 / 3892, `idx_q_prepare` 3484 / 3536.

The recorded table at v0.4.2 was 33 of 44 with 11 DIFF rows; the `flash_partial` row is retired
(item 703), which is the 44 -> 43.

## The loader fix: the split KVs are advisory (Orca item 710, this branch)

`Gguf::open` decided a split set by the filename suffix and refused a missing sibling outright, so
the GSQ-RCO IQ2_S file (named as part one of two) could not load, and the detection arms that
route by `Gguf::open(path).is_ok()` misread it. Now:

- a named sibling that is not on disk is recorded in `Gguf::missing_splits` and the load goes on
  with the parts that exist; a sibling on disk that does not parse is still a hard error naming it;
  a path the naming pattern cannot read names no sibling and is not an error;
- the load succeeds if and only if every tensor the architecture needs is in the loaded parts:
  `Gguf::require_tensors` refuses by name, listing the absent tensors and the missing path, and
  every lazy `no tensor` refusal carries the missing paths too;
- the qwen4exp loader runs the check before any tensor byte is read, over its own read sites
  family for family (the hc mixers, the recurrent or the attention family per layer, the indexer
  behind its own gate, the PLE module and its table, the router and the experts, the shared expert
  behind its gate, the head; the lm head only when present - the forward ties to the embedding
  otherwise); the nextn/MTP block is never listed. Presence-gated families follow the loader's own
  gate, so the pre-flight refuses no load the loader would complete and passes none it would panic
  on; the one shape it cannot see is a family whose MARKER tensor is the absent one, which is also
  the shape the loader reads as "that family is not in this file".

Tests on synthetic GGUFs (header-only writes, no fixture) [synthetic]: a file named with the
`-00001-of-00002` suffix carrying two-part metadata but a complete tensor set opens and passes the
needed set under the missing part; the same with one needed tensor absent refuses by name with the
missing path, and a lazy read of it refuses the same way; a present but corrupt sibling is still an
error. **3 passed / 0 failed** at `53ea093d` [receipt: `rows/newtests.log`].

## The item 720 builders' subgroup width: explicit, never a default (Orca item 710)

`qkv_rope_batch_bytes` and `attn_prefill_tiled_bytes` take the device's subgroup width as their
last argument, and it selects the reduction form: `1` is the portable form (the row's shared tree
for the absmax, the non-online attention walk), exact on every device at some cost; the device's
own width (32 on the 3060) selects the `subgroupMax` forms, exact only where the width is the
device's. The chain built for the literal `1` at both call sites; at `53ea093d` the value is the
named constant `PREFILL_SUBGROUP` (`serving/peregrine/src/serve/gpu.rs`) with its reason, and the
two call sites name it. It is not `attn_tile_shape`'s `kp` (the K-slab dim-chunk count, also 1), a
different parameter. The pin that catches a wrong value is the row below.

## The gate at this branch's head (`53ea093d`, the code head; the commits after it are receipts)

| gate | result |
|---|---|
| lib suite, `--features gpu`, serial | **69 passed, 3 ignored, 1 FAILED**, then the known teardown SIGSEGV (exit 101, signal 11 during `gpu_chunk::tests::a_second_width_in_one_context`) [receipt: `gate/lib-suite.log`] |
| the FAILED test | `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically` - pre-existing on the modelfold side (item 578 class: `bad magic (not a HTCLM01 .seed)` at `countlm_serve.rs:1241`, the same panic the reviewer recorded at `d7e2bfe8`) |
| the 3 new split tests (named) | **3 passed** (`a_split_named_file_with_a_complete_tensor_set_loads`, `a_split_named_file_short_a_needed_tensor_refuses_by_name`, `a_present_but_corrupt_sibling_is_still_an_error`) [receipt: `gate/*.log`] |
| `a_second_width_in_one_context` alone | **passed** (1.23 s) - the suite's SIGSEGV is the teardown class, not this test [receipt: `gate/a_second_width_in_one_context.log`] |
| `every_width_pins_the_sequential_greedy_tokens` | **passed** (11.80 s) [receipt: `gate/every_width_pins_the_sequential_greedy_tokens.log`] |
| `vram_pool_device_chain_weighted_sum_and_eviction` | **passed** (0.48 s) [receipt: `gate/vram_pool_device_chain_weighted_sum_and_eviction.log`] |
| clippy `--lib -D warnings -A clippy::too_many_arguments` | clean at `881f2fa7` [receipt: `gate/clippy.log`]; the `53ea093d` change is the constant at two call sites |
| rustfmt `--check --edition 2021` on the touched files (`gguf.rs`, `loaders.rs`, `gpu.rs`) | 0 lines of diff at `53ea093d` [receipt: `gate/rustfmt-check.log`] |

The suite count moved from the previous head's 66 to 69 by the three new tests; the FAILED test and
the SIGSEGV class are the ones the previous head recorded.

## The rows

| row | where | result |
|---|---|---|
| GSQ-RCO IQ2_S at 32 and 2K through the chain at the fix head, llama.cpp b13171 beside it on the same file | the 8 GiB card | **not runnable - refused BY NAME at the load** [other_checkpoint GSQ-RCO-IQ2_S, split d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11, like-for-like on one split]: `load_model_qwen4exp_gguf: …-00001-of-00002.gguf: 1 needed tensor(s) in no loaded part: per_layer_token_embd.weight — the split set names a part that is not on disk: …-00002-of-00002.gguf` [receipt: `rows/gsq-rco-refusal.log`]. **The previous head's reading is corrected by this measurement**: the header (metadata only) carries the whole nextn block (6 tensors on `blk.40`) and the PLE module on block 1 (`qwen4exp.ple.layers = [1]`, 6 tensors), and NOT `per_layer_token_embd.weight` - the 912th tensor is the PLE table, which the forward needs (`qwen4.rs`: "a PLE block without the per-layer table" panics). Part 1 alone is not a whole model; the download of part 2 is the blocker. |
| llama.cpp b13171 on the same file, by its suffixed name and through a symlink without the suffix | the 8 GiB card | **refused both ways** [other_checkpoint GSQ-RCO-IQ2_S]: by the suffixed name, `failed to open GGUF file '…-00002-of-00002.gguf' (No such file or directory)` then `failed to load GGUF split`; through the symlink, `invalid split file name` [receipt: `rows/llama-b13171-verdicts.log`]. The reference runtime names the missing file; ours names the missing tensor. |
| the 16-token pin under `PREFILL_MATCH_DECODE=1` on the 35B (the UD-Q4_K_M pass the previous head named) | the 8 GiB card | **not runnable in a serving build - refused by name at the dequantizer** [other_checkpoint UD-Q4_K_M]: `IQ4_XS is served AS STORED or not at all: this build has no IQ4_XS decoder (Orca item 523)`, in the expert loop of `Engine::load` on the release bench binary (`--features gpu`) [receipt: `rows/ud-q4_k_m-serving-refusal.log`]. **The previous head's "the file LOADS with its IQ4_XS experts served as stored" is corrected**: that load ran in the TEST binary, where the oracle decoder exists and the IQ4_XS experts are dequantized into the Q4 role chart (the second correction above). By the same code path the GSQ shard's IQ2_S experts would take the chart path too (unmeasured: the pre-flight refuses that file first). |
| Bonsai dial-zero at 32 and 2K: the PQ2_0-mtp weights as stored, the device decode, `SERVEFOLD_CHUNKED_PREFILL` unset, one run per n_prompt | the 8 GiB card | **run** [other_checkpoint Bonsai 2.5-27B, split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split] [receipt: `rows/bonsai-dial-zero-rows.jsonl`]: the ctx rows - 32 prompt tokens: TTFT 5,047 ms, prefill 6.3 tok/s, decode 7.1 tok/s (decode step median 158.8 ms); 2,062 prompt tokens: TTFT 410,011 ms, prefill 5.0 tok/s, decode 5.0 tok/s (step median 236.0 ms); the scored prompts (strict pass 6 of 6, the two runs of each identical 3 of 3) - arithmetic (32 tokens) TTFT 5,427 / 5,233 ms, prefill 5.9 / 6.1 tok/s, decode 7.1 / 6.5; format (29) TTFT 4,785 / 4,660 ms, 6.1 / 6.2, 7.0 / 6.8; coding (53) TTFT 8,588 / 8,553 ms, 6.2 / 6.2, 6.5 / 6.6; the load 30.77 s, RSS 8,038.5 MiB (high-water 8,584.8), 1,134 MiB of 8,192 free on the card after the load [receipt: `rows/bonsai-dial-zero.log`]. The `--info` load's device-face column read 0 in this build (`gpu_asked` false on that load), so the fit gate passed on that reading; the residency is read from the card. |
| the subgroup pin: the device chain's first token against the host run's at 8 / 128 / 2,062 positions, and the sub-32 mutation | the 8 GiB card | **the host twin, measured at the short prompts only** [other_checkpoint Bonsai 2.5-27B, split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split; the rows' prompt texts sha256 48fe321f0511 (arithmetic) and aebf50585cad (format)]: the host run (as stored, no device) and the device run (`SERVEFOLD_GPU=1`, `PREFILL_SUBGROUP = 1`) agree on the first token AND on every generated id of the two prompts the host completed before the 1,800 s lease cap - arithmetic (32 prompt tokens; TTFT 149,745 ms host / 5,570 ms device) and format (29; 160,593 / 4,538 ms) [receipt: `rows/subgroup-pin-compare.log`, `rows/subgroup-pin-runs.log`]. The host rows at 128 and 2,062 prompt tokens did NOT run: the host as-stored prefill reads 0.21 tok/s at 32 tokens (149.7 s), so a 2,062-token host prefill is hours and cannot fit the cap; the device rows at those lengths stand alone (ctx 148 tokens: TTFT 22,936 ms, prefill 6.5 tok/s; ctx 2,062: 381,164 ms, 5.4 tok/s; all three device rows start `[4754, 8944, 763]`). **The sub-32 mutation** (a scratch build with `PREFILL_SUBGROUP = 32`, never committed) on the same six rows agrees with the subgroup-1 run on the first token AND every generated id - 6 of 6 (the three scored prompts and ctx 32 / 148 / 2,062; TTFT 5,175 / 4,442 / 8,209 / 4,897 / 23,513 / 400,358 ms against 5,570 / 4,538 / 7,951 / 4,958 / 22,936 / 381,164 ms at 1, one run each) [other_checkpoint Bonsai 2.5-27B, split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split] [receipt: `rows/subgroup-pin-mutation-compare.log`]. So on the 3060 the first-token pin does NOT separate 1 from 32 - on a 32-lane device both reduction forms are exact maxima, as the builders' sources say; the pin catches a value that is not the device's width (the builders' own comment names lavapipe at 8) and the builders refuse 0 by name ("a subgroup holds at least one lane"); neither of those two was measured here. |
| the counting pin: `iq4_xs_layers0_7_gateup_through_the_chain_loader_expand_nothing` at the tag, the features `gpu,expand-count` | the 8 GiB card | **passed** on the card: `iq4_xs_layers0_7_gateup_through_the_chain_loader_expand_nothing` at the tag (the features `gpu,expand-count`, its own workspace build - a local clone of the cargo checkout at `5d25d4a8`, a release target in tmpfs), **1 passed / 0 failed** in 15.67 s: layers 0-7 gate/up through the chain loader - 16 IQ4_XS tensors (the weight format IQ4_XS, the file's own gguf rows), stored GGUF bytes 2,281,701,376 (0.53125 B/w), carrier 2,684,354,560 B (0.625 B/w: the nibble plane plus dm), **f32 expansions 0**; the CPU carrier `iq4_rows` 262,144 rows x 2048 in 0.20 s, f32 expansions 0; device `NVIDIA GeForce RTX 3060`; shard 1 sha256 d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433 [other_checkpoint UD-Q4_K_M, like-for-like on one split] [receipt: `rows/counting-pin.log`]. |

## Decisions

- **The GSQ-RCO IQ2_S file is NOT a whole model named as part one of two** [other_checkpoint GSQ-RCO-IQ2_S]: the
  previous head read its header (GGUF v3 with 68 KVs, 911 tensors, `split.no=0`, `split.count=2`,
  `split.tensors.count=912`; the header ends at 11,006,722 B and the data starts at 11,006,752 B;
  the last tensor `blk.40.nextn.hnorm.weight` ends exactly at EOF) and inferred that the absent
  tensor was in the nextn block. Measured at this head, by the loader's own refusal and a second
  header read: the nextn block is complete (6 tensors) and the absent 912th tensor is
  `per_layer_token_embd.weight`, the PLE table. The `Gguf::open` fix (the section above) loads the
  present parts and refuses this file by name with the missing path - which is the rule working,
  and the row is its receipt on the real file. Part 2 is the download the coordinator takes.
- **The UD-Q4_K_M pair does not load in a serving build at this head** [other_checkpoint UD-Q4_K_M]: the
  IQ4_XS experts are refused at the dequantizer by name; the test build's oracle decoder is what
  loaded it before. Whether the host expert loop gains an as-stored IQ path, or the load defers the
  IQ experts to the device carrier, is a design decision for the coordinator (the owner law of item
  523 forbids the chart path these experts take in the test build).
- **The PR 115 chunk arm is dropped at this re-pin.** apeiron PR 142 (the GDN chunk form) is not in
  `v0.5.0`; the owner leans to not use it (item 748). Nothing is changed here for it.
- PR 142's absence also means the chain's chunked-prefill arm stays on the tag's own chunk form.
