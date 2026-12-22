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
those four: the two `subgroup` arguments (value 1, the number the chain's own `attn_tile_shape`
already assumes) and the eight carrier arms in both matches. Every count below is at this branch's
head, which is main plus that fix.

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
`BASIS_AS_STORED` is the 14, `REFUSED_AS_STORED` is {`Q3_K`}. The UD-Q4_K_M row below was taken
before this fix and is superseded: with `IQ4_XS` served the file loads, and the same-prompt-twice
pin passed on it at this head.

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

## The gate at this branch's head

| gate | result |
|---|---|
| lib suite, `--features gpu`, serial | **66 passed, 3 ignored, 1 FAILED**, then the known teardown SIGSEGV (exit 139 during `gpu_chunk::tests::a_second_width_in_one_context`) |
| the FAILED test | `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically` - pre-existing on the modelfold side (item 578 class) |
| `qwen4_device_tests` | **10 passed, 0 failed, 2 ignored** |
| `every_width_pins_the_sequential_greedy_tokens` | **passed** (13.3 s) |
| `vram_pool_device_chain_weighted_sum_and_eviction` | **passed** |
| `a_second_width_in_one_context` alone | **passed** - the suite's SIGSEGV is the teardown class, not this test |
| clippy `--lib -D warnings` (too_many_arguments allowed) | clean |
| rustfmt on the touched files | clean |

## The rows

| row | where | result |
|---|---|---|
| UD-Q4_K_M 35B, the same-prompt-twice pin on the real checkpoint | the 8 GiB card | **passed** [other_checkpoint UD-Q4_K_M]: 1 passed / 0 failed, 111.08 s - the file LOADS with its `IQ4_XS` experts served as stored |
| UD-Q4_K_M prefill/decode at the short and long contexts, first-token agreement against the CPU reference, the quality column | the 8 GiB card | **not run** [other_checkpoint UD-Q4_K_M]: the bench binary needs a rebuild and another lease pass; the load itself is proven above |
| GSQ-RCO at the short and long contexts, llama.cpp b13171 beside it | the 8 GiB card | **not runnable** [other_checkpoint GSQ-RCO-IQ2_S]: part 2 of 2 was never downloaded (part 1 only, sha256 `d7d93422aa6c...`); not retried, the coordinator takes it |
| Bonsai dial-zero at the short and long contexts for PR 115 | the 8 GiB card | **not run** [other_checkpoint Bonsai 2.5-27B]: the weights are located (`ededc9fc0a8a...`) but no lease pass was spent on them |
| same-prompt-twice pin (fixture) | the 8 GiB card | **passed**: 1 passed / 0 failed, 0.96 s |
| 16-token pin under `PREFILL_MATCH_DECODE=1` | - | **not run**: needs a bench pass |
| counting pin | - | **not run**: needs the `expand-count` feature of the `nous` member and its own workspace build |

The lease was taken for the UD load pass and released; the hold stayed under its cap. At this
head the UD-Q4_K_M checkpoint loads and serves (the pin above), so the earlier refusal row is
superseded.

## Decisions

- **The GSQ-RCO IQ2_S file is a whole model named as part one of two** [other_checkpoint GSQ-RCO-IQ2_S]: its
  header (read only, no model load) is GGUF v3 with 68 KVs, 911 tensors, `split.no=0`,
  `split.count=2`, `split.tensors.count=912`; the header ends at 11,006,722 B and the data starts
  at 11,006,752 B, and the last tensor (`blk.40.nextn.hnorm.weight`, F32, 8192) ends at
  13,375,385,088 B - exactly the file size 13,386,391,840 B minus the data start, with 0 trailing
  bytes. The split KVs are advisory and the one absent tensor is in the nextn/MTP block the
  loader skips; the `Gguf::open` fix that loads the present parts under this rule, with its two
  synthetic tests, is not written yet.
- **The PR 115 chunk arm is dropped at this re-pin.** apeiron PR 142 (the GDN chunk form) is not in
  `v0.5.0`; the owner leans to not use it (item 748). Nothing is changed here for it.
- PR 142's absence also means the chain's chunked-prefill arm stays on the tag's own chunk form.
