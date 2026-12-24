## What this is

The Bonsai 2.5-27B as-stored device chain's next levers on the v0.5.0 basis, stacked on the rebased PR #113 (`yokoszn/item709-bonsai-prefill`): the cooperative-matrix PQ2 GEMM in the chunk (item 717 - the stored scale face bound, the DM32 expansion skipped), item 720's per-row kernels as batch forms (the fold as one dispatch over the chunk window, the GDN tail over the chunk rows) and the half-tile token tail, item 723's host twin and the device attention read with the pinned exp, and the dial-zero fix. **The GDN dial's chunk arms are dropped** at the tag: apeiron PR 142 (the chunk affine monoid) is not in `v0.5.0` and the owner leans not to use it (item 748); the dial is `0` the device per-token rule (the default) and `3` the host per-token rule (the oracle).

## The rebase (what changed)

- The merge of the rebased PR 113 took main's side on five files (`serve/gguf.rs`, `serve/gpu.rs`, `model/matvec.rs`, `model/pack.rs`, `model/qwen4_load_tests.rs`): this branch's two adaptations there (a literal subgroup argument, wildcard Carrier arms) are what main did properly later (the named constant, the eight enumerated arms).
- The chunk arms removed forward (commit `ea53f588`): the device chunk form and its per-head Q32.32 carrier, the host ChunkAffine and WY/UT chunk arms, their two pins, the `bonsai25_gdn_quality` example and their receipts. The dial refuses `1` and `2` by name.
- The pins and the lock are the tag's: `apeiron` and `nous` at `v0.5.0` (`5d25d4a8`), no override.

## The pins, the suites, fmt and clippy at the tag

**the 3060 box, under the item lease**, each in its own process: the Bonsai device parity 1.56 s; the DM32 oracle 0.36 s; the device fold parity 0.37 s; the zero-offset identity 0.40 s; the row chunk through offsets 0.39 s; the tail pin 0.56 s; the GEMM pin (the coopmat PQ2 GEMM against the DP4A batch) 0.56 s; the fold pin (item 720's batch fold against the per-row list) 27.10 s; the tail pin (item 720's row-batched GDN tail against the per-row form) 68.19 s; the two-backend identity (the device attention read against the host twin) 26.65 s; the same-prompt test 27.42 s; the chunked-equals-sequential first token 49.07 s; the width sweep 220.01 s; the super-chunk boundary 696.97 s; the dial-zero continuation 23.82 s [real ededc9fc0a8a].

**the 3090 Ti host, under the shared lease**, each in its own process: the Bonsai device parity 0.51 s; the DM32 oracle 0.13 s; the device fold parity 0.13 s; the zero-offset identity 0.18 s; the row chunk through offsets 0.13 s; the tail pin 0.18 s; the GEMM pin (the coopmat PQ2 GEMM against the DP4A batch) 0.20 s; the fold pin (item 720's batch fold against the per-row list) 12.79 s; the tail pin (item 720's row-batched GDN tail against the per-row form) 48.00 s; the two-backend identity (the device attention read against the host twin) 14.11 s; the same-prompt test 14.27 s; the chunked-equals-sequential first token 33.03 s; the width sweep 157.16 s; the super-chunk boundary 525.67 s; the dial-zero continuation 11.82 s [real ededc9fc0a8a].

The gpu-feature lib suite, the 3060 box: **CUT - no result line, 63 tests ran**; the failures are `modelfold_written_artifact_loads_and_scores_identically` - the item 578 pre-existing test, the item 710 merge gate's host classes (a missing checkpoint, the tier fixture) and the flaky GPU timing tests; none is in a file this branch touches.

The gpu-feature lib suite, the 3090 Ti host: **307 passed / 9 failed / 25 ignored in 16.18 s**; the failures are `qwen35_dir_first_token_unchanged`, `modelfold_written_artifact_loads_and_scores_identically`, `tiers_profile_placement_ties_take_the_lower_index`, `tiers_profile_placement_hot_first_within_the_budget`, `tiers_profile_short_tally_plans_its_tail_uniform`, `llama3_and_chatml_render_their_own_framing_and_do_not_leak_into_each_other`, `nothink_prefix_is_the_qwen3_form_and_off_is_a_byte_identity`, `qwen4_device_chain_serves_a_tiered_model`, `vram_pool_zz_static_placement_rows_match_the_resident_home_bit_for_bit` - the item 578 pre-existing test, the item 710 merge gate's host classes (a missing checkpoint, the tier fixture) and the flaky GPU timing tests; none is in a file this branch touches.

The f32-expansion counting pin (`expand-count`), the 3060 box: coopmat dial 0: 1 passed / 0 failed (22.65 s); coopmat dial 1: 1 passed / 0 failed (25.13 s).

The f32-expansion counting pin (`expand-count`), the 3090 Ti: coopmat dial 0: 1 passed / 0 failed (12.82 s); coopmat dial 1: 1 passed / 0 failed (12.96 s).

rustfmt `--check` on the eight touched files: 24 diffs, the identical set at main `3c11335c`, all in five files the touched files declare and none in a touched file; clippy on the lib and the two examples: this function has too many arguments (10/7); this function has too many arguments (8/7) in `qsa_hook.rs`, pre-existing at main. Exposure: the diff, the commit messages and this body scanned, 0 hits.

## The rows at the tag [real ededc9fc0a8a]

Like-for-like on one split (split=ededc9fc0a8a): the same artifact and the same prompts as the item 688 record. Every row has its receipt under `bench/results/item709/receipts/rebase-v0.5.0-coopmat/` (the README maps them).

| host | path | chunk | dev-attn | prefill tok/s 32 / 29 / 53 / 264 | 2K prefill tok/s | 2K TTFT s | decode tok/s short / 2K | VRAM MiB | receipt |
|---|---|---:|---:|---|---:|---:|---|---:|---|
| 3090 Ti | DeviceChain | 32 | 0 | 13.0 / 14.0 / 12.7 / 13.0 | 12.5 | 165.424 | 6.3-6.4 / 5.7 | 10,349 | `rebase-v0.5.0-coopmat/3090ti/rows32-20261224T015930Z/dev-chunk32-attn0.jsonl` |
| 3090 Ti | DeviceChain | 32 | 1 | 13.1 / 13.8 / 12.5 / 12.7 | 11.5 | 179.852 | 6.2-6.3 / 5.8 | 10,880 | `rebase-v0.5.0-coopmat/3090ti/rows32-20261224T015930Z/dev-chunk32-attn1.jsonl` |
| 3090 Ti | Engine | 32 | 0 | 13.4-14.4 / 14.0 / 13.6-13.7 / - | 13.3 | - | 6.7 | - | `rebase-v0.5.0-coopmat/3090ti/rows32-20261224T015930Z/engine-chunk32-attn0.jsonl` |
| 3090 Ti | Engine | 32 | 1 | 13.0-14.3 / 13.8 / 13.4-13.5 / - | 12.2 | - | 6.7 | - | `rebase-v0.5.0-coopmat/3090ti/rows32-20261224T015930Z/engine-chunk32-attn1.jsonl` |
| 3090 Ti | DeviceChain | 64 | 0 | 13.3 / 14.1 / 16.4 / 14.8 | 14.1 | 145.932 | 6.3-6.4 / 5.7 | 6,935 | `rebase-v0.5.0-coopmat/3090ti/rows64-20261224T024500Z/dev-chunk64-attn0.jsonl` |
| 3090 Ti | DeviceChain | 64 | 1 | 13.1 / 13.8 / 16.1 / 14.5 | 12.9 | 159.659 | 6.3-6.4 / 5.9 | 7,466 | `rebase-v0.5.0-coopmat/3090ti/rows64-20261224T024500Z/dev-chunk64-attn1.jsonl` |
| 3090 Ti | Engine | 64 | 0 | 13.0-14.4 / 14.0 / 16.2 / - | 15.2 | - | 6.7 | - | `rebase-v0.5.0-coopmat/3090ti/rows64-20261224T024500Z/engine-chunk64-attn0.jsonl` |
| 3090 Ti | Engine | 64 | 1 | 13.0-14.4 / 13.9-14.0 / 16.2 / - | 13.8 | - | 6.7 | - | `rebase-v0.5.0-coopmat/3090ti/rows64-20261224T024500Z/engine-chunk64-attn1.jsonl` |

The Prism fork row (`1,838` prefill, `93.33` decode) is the item 688 record's, not re-run here.

The stage table (`--profile --chunk N`, one step, the 3090 Ti): chunk 32 attn 0: device 134,112.3 us, host 10,823.9 us, 1,767 dispatches; chunk 32 attn 1: device 134,772.7 us, host 11,144.7 us, 1,767 dispatches; chunk 64 attn 0: device 133,949.4 us, host 11,779.2 us, 1,767 dispatches; chunk 64 attn 1: device 133,911.6 us, host 11,154.5 us, 1,767 dispatches.

## The target

Not met, with the mechanism named: the step is the per-row GDN tail's surrounding small kernels and the host-visible state round trips, and the gemv - the chain's per-token GDN rule is already cheap on the device, and the device attention read is exact but not a 2K win. The next lever is fusion and device-local state (item 773).

## Dependency

Stacked on PR #113; this PR's base is `yokoszn/item709-bonsai-prefill`. Nothing merges by this PR; the draft is kept until the coordinator seats the review.

Operately: orca-item-709-bonsai-2-5-BVYUvdywxpYCQK4wCvQUc4
