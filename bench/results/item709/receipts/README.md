# The item 709 receipts

Every performance row in the PR body and in the design page maps to a file here, all on one
artifact [real ededc9fc0a8a]: the official `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`, sha256
beginning `ededc9fc0a8a`, verified on each host before its load. Every comparison is
like-for-like on that one artifact and the same prompt. Paths are elided (`<checkpoint>`,
`<models>`, `<target>`, `<tmp>`): no host, login, address or path is in these files.

<!-- rebase-v0.5.0:start -->
## The v0.5.0 rebase (main `3c11335c` merged as `1e397156`, 2026-12-24; the receipts under `rebase-v0.5.0/`)

The branch stands on the committed pins - `apeiron` and `nous` both at tag `v0.5.0` (`5d25d4a8`), no override -
and every `apeiron::gpu` and `apeiron::engine` path it names is `nous::gpu` and `nous::engine` on this basis.
The committed tree builds on both hosts (the lib with the `gpu` feature, the two Bonsai examples and the lib test
binary: `rebase-v0.5.0/3060/build.log`, `rebase-v0.5.0/3090ti/build.log`). The same artifact [real ededc9fc0a8a]
on both hosts; every comparison below is like-for-like on that one split (split=ededc9fc0a8a).

### The pins (the 3060 box, one hold under the item lease; each pin in its own process)

The hold's readings and binaries: `rebase-v0.5.0/3060/pins-20261224T004412Z/host.txt`.

| pin | result | s | receipt |
|---|---|---:|---|
| `asstored_device_tests::device_parity_on_the_official_file` | 1 passed / 0 failed | 1.47 | `rebase-v0.5.0/3060/pins-20261224T004412Z/asstored_device_tests__device_parity_on_the_official_file.log` |
| `chunk_tests::a_row_chunk_through_offsets_is_the_copied_chunk` | 1 passed / 0 failed | 0.41 | `rebase-v0.5.0/3060/pins-20261224T004412Z/chunk_tests__a_row_chunk_through_offsets_is_the_copied_chunk.log` |
| `chunk_tests::a_tail_batch_reads_only_its_own_columns` | 1 passed / 0 failed | 0.36 | `rebase-v0.5.0/3060/pins-20261224T004412Z/chunk_tests__a_tail_batch_reads_only_its_own_columns.log` |
| `chunk_tests::the_chunk_widths_2_to_40_are_one_answer` | 1 passed / 0 failed | 203.51 | `rebase-v0.5.0/3060/pins-20261224T004412Z/chunk_tests__the_chunk_widths_2_to_40_are_one_answer.log` |
| `chunk_tests::the_chunked_prefill_is_the_sequential_prefill` | 1 passed / 0 failed | 45.45 | `rebase-v0.5.0/3060/pins-20261224T004412Z/chunk_tests__the_chunked_prefill_is_the_sequential_prefill.log` |
| `chunk_tests::the_same_prompt_twice_is_bit_identical` | 1 passed / 0 failed | 25.16 | `rebase-v0.5.0/3060/pins-20261224T004412Z/chunk_tests__the_same_prompt_twice_is_bit_identical.log` |
| `chunk_tests::the_super_chunk_boundary_is_the_sequential_prefill` | 1 passed / 0 failed | 664.26 | `rebase-v0.5.0/3060/pins-20261224T004412Z/chunk_tests__the_super_chunk_boundary_is_the_sequential_prefill.log` |
| `chunk_tests::zero_offset_is_the_static_bind` | 1 passed / 0 failed | 0.60 | `rebase-v0.5.0/3060/pins-20261224T004412Z/chunk_tests__zero_offset_is_the_static_bind.log` |
| `tests::the_batch_gemm_over_the_pq2_chart_is_the_decode_gemv` | 1 passed / 0 failed | 0.40 | `rebase-v0.5.0/3060/pins-20261224T004412Z/tests__the_batch_gemm_over_the_pq2_chart_is_the_decode_gemv.log` |
| `tests::the_device_fold_is_the_host_fold` | 1 passed / 0 failed | 0.38 | `rebase-v0.5.0/3060/pins-20261224T004412Z/tests__the_device_fold_is_the_host_fold.log` |

The gpu-feature lib suite in that hold was CUT at the 1,800 s cap after 63 tests under the box's shared load (`rebase-v0.5.0/3060/pins-20261224T004412Z/libsuite-cut-at-the-cap.log`); it has its own hold below.

### The gpu-feature lib suite (the 3060 box, its own hold under the item lease)

**312 passed / 4 failed / 20 ignored in 31.95 s** (`rebase-v0.5.0/3060/suite-20261224T042038Z/libsuite.log`). The failures, named: `serve::countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically` - the item 578 pre-existing failure in an untouched file; `serve::model::tiers_gguf_tests::gguf_tier_load_page_cache_is_bounded_by_one_layer_s_tier_bytes` - a page-cache bound flaky under the box's load, an untouched file; `serve::server::tests::llama3_and_chatml_render_their_own_framing_and_do_not_leak_into_each_other` - pre-existing at main, an untouched file; `serve::server::tests::nothink_prefix_is_the_qwen3_form_and_off_is_a_byte_identity` - pre-existing at main, an untouched file. None is in a file this branch touches.

### rustfmt and clippy (the 3060 box)

rustfmt `--check` on the eight touched files reports 24 diffs, the identical set at main `3c11335c` (`rebase-v0.5.0/3060/fmt.out`, `rebase-v0.5.0/3060/fmt-main-3c11335c.out`), all in five files the touched files declare - `hybrid.rs`, `mod.rs`, `qsa_field.rs`, `qsa_hook.rs`, `qwen4.rs` - and none in a touched file.
clippy on the serving lib and the two Bonsai examples (`rebase-v0.5.0/3060/clippy.out`): this function has too many arguments (10/7); this function has too many arguments (8/7), both in `qsa_hook.rs` - pre-existing at main, none in a touched file.

### The rows

Greedy, one slot, a fresh state, MTP off, `DEC_PDL=0`. DeviceChain `--bench --repeat 1 --chunk N --ctx 256,2048 --n 32`; Engine `as-stored 2048 32 4096` with `SERVEFOLD_CHUNKED_PREFILL=N` (two runs a prompt). Decode: the short prompts' range, then the 2K row's. The 3090 Ti processes exit 139 at teardown after writing every row (apeiron's `Vk` has no `Drop`), the item 688 record's own behaviour.

| host | path | chunk | prefill tok/s 32 / 29 / 53 / 264 | 2K prefill tok/s | 2K TTFT s | decode tok/s short / 2K | VRAM MiB | RSS HWM MiB | receipt |
|---|---|---:|---|---:|---:|---|---:|---:|---|
| 3090 Ti | DeviceChain | 0 | 11.2 / 12.3 / 12.3 / 12.1 | 11.0 | 187.247 | 12.0-12.3 / 9.9 | 10,350 | 1863.8515625 | `rebase-v0.5.0/3090ti/rows-20261224T010011Z/dev-chunk0.jsonl` |
| 3090 Ti | Engine | 0 | 11.3-12.1 / 12.1 / 12.0-12.1 / - | 10.9 | - | 11.6 | - | 8812.1 | `rebase-v0.5.0/3090ti/rows-20261224T010011Z/engine-chunk0.jsonl` |
| 3090 Ti | DeviceChain | 32 | 10.4 / 10.9 / 11.8 / 13.0 | 12.5 | 165.271 | 11.9-12.2 / 10.0 | 10,350 | 1858.203125 | `rebase-v0.5.0/3090ti/rows-20261224T010011Z/dev-chunk32.jsonl` |
| 3090 Ti | Engine | 32 | 10.3-11.2 / 10.8 / 10.6-10.7 / - | 10.5 | - | 11.8 | - | 8816.3 | `rebase-v0.5.0/3090ti/rows-20261224T010011Z/engine-chunk32.jsonl` |
| 3060 | DeviceChain | 0 | 8.2 / 8.6 / 8.5 / 8.3 | 6.0 | 342.0 | 8.2-8.5 / 5.3 | 6,848 | 1964.59375 | `rebase-v0.5.0/3060/rows-seq-20261224T011422Z/dev-chunk0.jsonl` |
| 3060 | Engine | 0 | 7.9-8.4 / 8.6-8.7 / 8.6-8.8 / - | 5.4 | - | 6.7 | - | 8906.7 | `rebase-v0.5.0/3060/rows-seq-20261224T011422Z/engine-chunk0.jsonl` |
| 3060 | DeviceChain | 32 | 7.4 / 7.3 / 8.3 / 8.7 | 7.9 | 261.611 | 8.5-8.8 / 5.8 | 6,848 | 1963.24609375 | `rebase-v0.5.0/3060/rows-chunk-20261224T015954Z/dev-chunk32.jsonl` |
| 3060 | Engine | 32 | 7.4-7.8 / 7.3-7.5 / 7.2-7.3 / - | 6.7 | - | 6.9 | - | 8918.3 | `rebase-v0.5.0/3060/rows-chunk-20261224T015954Z/engine-chunk32.jsonl` |

The Prism fork row (`1,838` prefill, `93.33` decode) is the item 688 record's, not re-run here: its binary is on that host and it has no receipt in this tree.

**The first-token agreement against the CPU as-stored reference** (`--vs-cpu 6 --limits 1,4,64`): sequential (dial 0): 1 layer argmax agreement false (worst logit diff 0.4975177049636841); 4 layers argmax agreement true (worst logit diff 0.679578423500061); 64 layers argmax agreement false (worst logit diff 5.175856113433838) (`rebase-v0.5.0/3060/rows-seq-20261224T011422Z/vscpu-chunk0.jsonl`); chunk 32: 1 layer argmax agreement false (worst logit diff 0.4967231750488281); 4 layers argmax agreement true (worst logit diff 0.673709511756897); 64 layers argmax agreement false (worst logit diff 5.093355655670166) (`rebase-v0.5.0/3060/rows-chunk-20261224T015954Z/vscpu-chunk32.jsonl`).

**The lease records**: the box's hold log is `rebase-v0.5.0/3060/lease-rebase-20261224.log`; the 3090 Ti's is `rebase-v0.5.0/3090ti/lease-20261224.log`. One deviation recorded there: the first 3090 Ti rows hold (taken 00:44:33Z) was ended by its script being overwritten while it ran, so it wrote no release line, and the re-run took the lease 35 s after its processes ended instead of after the 1,800 s window; the 12,000 MiB gate was read before that load and passed. The re-run (01:00:15-01:15:32Z) is the record above; the first hold's files were not committed.
<!-- rebase-v0.5.0:end -->

<!-- rebase-v0.5.0-coopmat:start -->
## The v0.5.0 rebase of the stacked branch (main `3c11335c` through the rebased PR 113, merged as `56f494bb`; the GDN chunk arms dropped at `ea53f588`; 2026-12-24; the receipts under `rebase-v0.5.0-coopmat/`)

The branch stands on the committed pins - `apeiron` and `nous` both at tag `v0.5.0` (`5d25d4a8`), no override - on top of the rebased PR 113. The merge took main's side whole on five files (`serve/gguf.rs`, `serve/gpu.rs`, `model/matvec.rs`, `model/pack.rs`, `model/qwen4_load_tests.rs`) and kept this branch's item 720 batch forms for the fold's two conversions. The GDN dial's chunk arms (the device chunk form, the host chunk forms) are dropped forward: apeiron PR 142 is not in the tag and the owner leans not to use it (item 748); the dial is `0` the device per-token rule (the default) and `3` the host per-token rule (the oracle), and refuses `1` and `2` by name. The code measured is `ea53f588`; the head adds rustfmt's line breaks only (`git diff -w` shows no token change).

The same artifact [real ededc9fc0a8a] on both hosts; every comparison is like-for-like on that one split (split=ededc9fc0a8a). Dials: the coopmat PQ2 GEMM on (the default), the device attention read `1` against the host twin `0`, `DEC_PDL=0`, MTP off, the GDN dial `0`.

### The pins (each in its own process)

**the 3060 box, under the item lease** (`rebase-v0.5.0-coopmat/3060/pins-20261224T024309Z/`): the Bonsai device parity 1.56 s; the DM32 oracle 0.36 s; the device fold parity 0.37 s; the zero-offset identity 0.40 s; the row chunk through offsets 0.39 s; the tail pin 0.56 s; the GEMM pin (the coopmat PQ2 GEMM against the DP4A batch) 0.56 s; the fold pin (item 720's batch fold against the per-row list) 27.10 s; the tail pin (item 720's row-batched GDN tail against the per-row form) 68.19 s; the two-backend identity (the device attention read against the host twin) 26.65 s; the same-prompt test 27.42 s; the chunked-equals-sequential first token 49.07 s; the width sweep 220.01 s; the super-chunk boundary 696.97 s; the dial-zero continuation 23.82 s.

**the 3090 Ti host, under the shared lease with the 12,000 MiB gate** (`rebase-v0.5.0-coopmat/3090ti/pins-20261224T011532Z/`): the Bonsai device parity 0.51 s; the DM32 oracle 0.13 s; the device fold parity 0.13 s; the zero-offset identity 0.18 s; the row chunk through offsets 0.13 s; the tail pin 0.18 s; the GEMM pin (the coopmat PQ2 GEMM against the DP4A batch) 0.20 s; the fold pin (item 720's batch fold against the per-row list) 12.79 s; the tail pin (item 720's row-batched GDN tail against the per-row form) 48.00 s; the two-backend identity (the device attention read against the host twin) 14.11 s; the same-prompt test 14.27 s; the chunked-equals-sequential first token 33.03 s; the width sweep 157.16 s; the super-chunk boundary 525.67 s; the dial-zero continuation 11.82 s.

**The gpu-feature lib suite, the 3060 box**: 311 passed / 5 failed / 25 ignored in 32.67 s (`rebase-v0.5.0-coopmat/3060/115-suite-20261224T052027Z/libsuite.log`) (the pins hold's own suite run was cut at the 1,800 s cap: `rebase-v0.5.0-coopmat/3060/pins-20261224T024309Z/libsuite-cut-at-the-cap.log`); the failures named: `modelfold_written_artifact_loads_and_scores_identically` - the item 578 pre-existing failure in an untouched file; `idx_topk_cut_timings` - a GPU timing assertion flaky under load, an untouched file; `gguf_tier_load_page_cache_is_bounded_by_one_layer_s_tier_bytes` - a page-cache bound flaky under load, an untouched file; `llama3_and_chatml_render_their_own_framing_and_do_not_leak_into_each_other` - pre-existing at main, an untouched file; `nothink_prefix_is_the_qwen3_form_and_off_is_a_byte_identity` - pre-existing at main, an untouched file.

**The gpu-feature lib suite, the 3090 Ti host**: 307 passed / 9 failed / 25 ignored in 16.18 s (`rebase-v0.5.0-coopmat/3090ti/pins-20261224T011532Z/libsuite.log`); the failures named: `qwen35_dir_first_token_unchanged` - the checkpoint missing on that host (the item 710 merge gate's class), an untouched file; `modelfold_written_artifact_loads_and_scores_identically` - the item 578 pre-existing failure in an untouched file; `tiers_profile_placement_ties_take_the_lower_index` - the host's tier fixture (the item 710 merge gate's class), an untouched file; `tiers_profile_placement_hot_first_within_the_budget` - the host's tier fixture (the item 710 merge gate's class), an untouched file; `tiers_profile_short_tally_plans_its_tail_uniform` - the host's tier fixture (the item 710 merge gate's class), an untouched file; `llama3_and_chatml_render_their_own_framing_and_do_not_leak_into_each_other` - pre-existing at main, an untouched file; `nothink_prefix_is_the_qwen3_form_and_off_is_a_byte_identity` - pre-existing at main, an untouched file; `qwen4_device_chain_serves_a_tiered_model` - the host's tier fixture (the item 710 merge gate's class), an untouched file; `vram_pool_zz_static_placement_rows_match_the_resident_home_bit_for_bit` - the host's tier fixture (the item 710 merge gate's class), an untouched file.

**The f32-expansion counting pin** (`the_serving_path_forms_no_f32_weights`, the `expand-count` feature), the 3060 box: coopmat dial 0: 1 passed / 0 failed (22.65 s) (`rebase-v0.5.0-coopmat/3060/count-20261224T043457Z/counting-0.log`); coopmat dial 1: 1 passed / 0 failed (25.13 s) (`rebase-v0.5.0-coopmat/3060/count-20261224T043457Z/counting-1.log`).

**The f32-expansion counting pin** (`the_serving_path_forms_no_f32_weights`, the `expand-count` feature), the 3090 Ti: coopmat dial 0: 1 passed / 0 failed (12.82 s) (`rebase-v0.5.0-coopmat/3090ti/count-20261224T040342Z/counting-0.log`); coopmat dial 1: 1 passed / 0 failed (12.96 s) (`rebase-v0.5.0-coopmat/3090ti/count-20261224T040342Z/counting-1.log`).

### rustfmt and clippy (the 3060 box)

rustfmt `--check` on the eight touched files: 24 diffs, the identical set at main `3c11335c` (`rebase-v0.5.0-coopmat/3060/fmt.out`, `fmt-main-3c11335c.out`), all in five files the touched files declare - `hybrid.rs`, `mod.rs`, `qsa_field.rs`, `qsa_hook.rs`, `qwen4.rs` - and none in a touched file. clippy on the serving lib and the two Bonsai examples (`rebase-v0.5.0-coopmat/3060/clippy.out`): this function has too many arguments (10/7); this function has too many arguments (8/7) in `qsa_hook.rs`, pre-existing at main, none in a touched file.

### The rows

Greedy, one slot, a fresh state, MTP off, `DEC_PDL=0`. DeviceChain `--bench --repeat 1 --chunk N --ctx 256,2048 --n 32`; Engine `as-stored 2048 32 4096` with `SERVEFOLD_CHUNKED_PREFILL=N` (two runs a prompt); decode: the short prompts' range, then the 2K row's. The 3090 Ti processes exit 139 at teardown after writing every row (apeiron's `Vk` has no `Drop`), the item 688 record's own behaviour. The 3090 Ti host has one desktop owner; the 3060 box is shared with the other lanes through every hold this day (the item 708 lane's bench beside these), so its rows - the decode rates above all - are noisy and the 3090 Ti's are the reference.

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
| 3060 | DeviceChain | 32 | 1 | 9.7 / 10.1 / 9.2 / 9.2 | 7.8 | 263.695 | 5.6-5.7 / 4.3 | 7,378 | `rebase-v0.5.0-coopmat/3060/rows32a-20261224T053836Z/dev-chunk32-attn1.jsonl` |
| 3060 | Engine | 32 | 1 | 9.6-10.0 / 10.1-10.2 / 9.6-9.7 / - | 7.2 | - | 5.1 | - | `rebase-v0.5.0-coopmat/3060/rows32a-20261224T053836Z/engine-chunk32-attn1.jsonl` |
| 3060 | DeviceChain | 32 | 0 | 9.8 / 9.8 / 9.1 / 8.8 | 7.7 | 268.71 | 4.5-5.8 / 3.5 | 6,847 | `rebase-v0.5.0-coopmat/3060/rows32b-20261224T060627Z/dev-chunk32-attn0.jsonl` |
| 3060 | Engine | 32 | 0 | 10.0-10.1 / 9.3 / 9.1-9.4 / - | 7.5 | - | 2.9 | - | `rebase-v0.5.0-coopmat/3060/rows32b-20261224T060627Z/engine-chunk32-attn0.jsonl` |

The Prism fork row (`1,838` prefill, `93.33` decode) is the item 688 record's, not re-run here.

**The stage table** (`--profile --chunk N`, one step):

| host | chunk | dev-attn | device us/step | host us/step | dispatches | wall ms | top stages | receipt |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 3090 Ti | 32 | 0 | 134,112.3 | 10,823.9 | 1,767 | 202.8 | gdn conv+silu 55.4 %, gemv (DP4A Q2 chart) 30.4 %, gdn delta rule 2.6 % | `rebase-v0.5.0-coopmat/3090ti/rows32-20261224T015930Z/prof-chunk32-attn0.jsonl` |
| 3090 Ti | 32 | 1 | 134,772.7 | 11,144.7 | 1,767 | 208.6 | gdn conv+silu 55.2 %, gemv (DP4A Q2 chart) 30.4 %, gdn delta rule 2.6 % | `rebase-v0.5.0-coopmat/3090ti/rows32-20261224T015930Z/prof-chunk32-attn1.jsonl` |
| 3090 Ti | 64 | 0 | 133,949.4 | 11,779.2 | 1,767 | 207.1 | gdn conv+silu 55.5 %, gemv (DP4A Q2 chart) 30.2 %, gdn delta rule 2.6 % | `rebase-v0.5.0-coopmat/3090ti/rows64-20261224T024500Z/prof-chunk64-attn0.jsonl` |
| 3090 Ti | 64 | 1 | 133,911.6 | 11,154.5 | 1,767 | 201.7 | gdn conv+silu 55.4 %, gemv (DP4A Q2 chart) 30.4 %, gdn delta rule 2.6 % | `rebase-v0.5.0-coopmat/3090ti/rows64-20261224T024500Z/prof-chunk64-attn1.jsonl` |
| 3060 | 32 | 1 | 124,523.6 | 24,597.3 | 1,767 | 250.7 | gdn conv+silu 42.8 %, gemv (DP4A Q2 chart) 38.9 %, gdn delta rule 7.1 % | `rebase-v0.5.0-coopmat/3060/rows32a-20261224T053836Z/prof-chunk32-attn1.jsonl` |
| 3060 | 32 | 0 | 131,907.2 | 25,570.5 | 1,767 | 265.9 | gdn conv+silu 45.8 %, gemv (DP4A Q2 chart) 36.7 %, gdn delta rule 6.7 % | `rebase-v0.5.0-coopmat/3060/rows32b-20261224T060627Z/prof-chunk32-attn0.jsonl` |

**The first-token agreement against the CPU as-stored reference** (`--vs-cpu 6 --limits 1,4,64`, worst logit diff): 3090 Ti chunk 32 attn 0: 1 layer false (0.4967942237854004); 4 layers true (0.6761102676391602); 64 layers false (5.140923023223877) (`rebase-v0.5.0-coopmat/3090ti/rows32-20261224T015930Z/vscpu-chunk32-attn0.jsonl`); 3090 Ti chunk 32 attn 1: 1 layer false (0.4967942237854004); 4 layers true (0.6761102676391602); 64 layers false (5.140923023223877) (`rebase-v0.5.0-coopmat/3090ti/rows32-20261224T015930Z/vscpu-chunk32-attn1.jsonl`); 3090 Ti chunk 64 attn 0: 1 layer false (0.4967942237854004); 4 layers true (0.6761102676391602); 64 layers false (5.140923023223877) (`rebase-v0.5.0-coopmat/3090ti/rows64-20261224T024500Z/vscpu-chunk64-attn0.jsonl`); 3090 Ti chunk 64 attn 1: 1 layer false (0.4967942237854004); 4 layers true (0.6761102676391602); 64 layers false (5.140923023223877) (`rebase-v0.5.0-coopmat/3090ti/rows64-20261224T024500Z/vscpu-chunk64-attn1.jsonl`); 3060 chunk 32 attn 1: 1 layer false (0.4967942237854004); 4 layers true (0.6761102676391602); 64 layers false (5.140923023223877) (`rebase-v0.5.0-coopmat/3060/rows32a-20261224T053836Z/vscpu-chunk32-attn1.jsonl`); 3060 chunk 32 attn 0: 1 layer false (0.4967942237854004); 4 layers true (0.6761102676391602); 64 layers false (5.140923023223877) (`rebase-v0.5.0-coopmat/3060/rows32b-20261224T060627Z/vscpu-chunk32-attn0.jsonl`).

**The lease records**: `rebase-v0.5.0-coopmat/3060/lease-20261224.log` (the box's item lease) and `rebase-v0.5.0-coopmat/3090ti/lease-20261224.log` (the host's shared lease): the 1,800 s free window between holds, the 1,800 s cap, the 12,000 MiB gate on the host, every release logged.
<!-- rebase-v0.5.0-coopmat:end -->

## The 3060 box, 2026-12-20T05:05:51Z, under the item lease (05:06:00-05:41:39Z)

Device NVIDIA GeForce RTX 3060, 8,192 MiB (7,839 MiB free at the start); host RAM 72,760 MiB.
Co-tenants: the box's other lanes, load average 40-60 through these runs.

| row | receipt |
|---|---|
| DeviceChain sequential: 32 / 29 / 53 / 264 / 2,062 tok | `3060/rows-seq-20261220T050551Z.jsonl` |
| DeviceChain chunk 32: the same five | `3060/rows-chunk-20261220T050551Z.jsonl` |
| Engine sequential: the scored prompts, 264, 2,062 | `3060/engine-seq-20261220T050551Z.jsonl` |
| Engine chunk 32: the same | `3060/engine-chunk-20261220T050551Z.jsonl` |
| the first-token agreement against the CPU reference, chunked | `3060/vs-cpu-chunk-20261220T050551Z.jsonl` |
| zero-offset and chunk-vs-copied pins | `3060/pins-20261220T050551Z.log` |
| widths 2..=40 | `3060/widths-20261220T050551Z.log` |
| the same prompt twice | `3060/twice-20261220T050551Z.log` |
| chunked = sequential first token, five prompts | `3060/seqchunk-20261220T050551Z.log` |
| the DM32 oracle | `3060/dm32-20261220T050551Z.log` |
| the Bonsai device parity | `3060/devparity-20261220T050551Z.log` |
| the device fold parity | `3060/foldparity-20261220T050551Z.log` |
| the gpu-feature lib suite (310 passed / 4 failed / 18 ignored) | `3060/libsuite-20261220T050551Z.log` |

## The 3090 Ti host, 2026-12-20T05:44:33Z, under the host lease (05:44:37-06:00:22Z)

Device NVIDIA GeForce RTX 3090 Ti (24,212 MiB free at the load, `3090ti/rows-seq-20261220T054433Z.err`);
one desktop owner, no other GPU lane.

| row | receipt |
|---|---|
| DeviceChain sequential: 32 / 29 / 53 / 264 / 2,062 tok | `3090ti/rows-seq-20261220T054433Z.jsonl` |
| DeviceChain chunk 32: the same five | `3090ti/rows-chunk-20261220T054433Z.jsonl` |
| Engine sequential: the scored prompts, 264, 2,062 | `3090ti/engine-seq-20261220T054433Z.jsonl` |
| Engine chunk 32: the same | `3090ti/engine-chunk-20261220T054433Z.jsonl` |

The Prism fork row (`1,838` prefill, `93.33` decode) is the item 688 record's, not re-run here:
its binary is on that host and it has no receipt in this tree.

## The earlier holds (2026-12-19 to 2026-12-20)

`runs/` and `runs-3090/` are the previous seat's raw outputs at the earlier heads - the stage
table (host fold against the device fold), the paired A/B and the rows before the chunk. The
current body does not cite them; they are kept so the page's stage table stays auditable.

## The coopmat PQ2 round (2026-12-20T10:03-11:41Z)

The same artifact [real ededc9fc0a8a] on both hosts. **3060 box** (under the item lease,
10:03-11:41Z): `3060/coopmat-gemm-pin.log` (the coopmat PQ2 GEMM against the DP4A batch over
DM32, the integer face bit for bit), `3060/chunkpins.log` (the widths 2..=40, the same prompt
twice, the chunked = sequential first token, the tail pin with its coopmat arm, the two offset
pins: 6 passed, 316.29 s), `3060/boundary.log` (the super-chunk boundary pin, 1 passed, 751.75 s),
`3060/counting-pin.log` (the f32-expansion counting pin, 1 passed, 19.24 s), `3060/parity.log` (the
Bonsai device parity and the device fold parity), `3060/libsuite-coopmat.log` (the gpu-feature lib
suite: 310 passed / 5 failed / 21 ignored), `3060/clippy.log` and `3060/fmt.log` (the touched file
clean; the package's base diffs in hybrid.rs and model/mod.rs), and the rows
`3060/coopmat-dev-chunk32-{0,1}-20261220T103724Z.jsonl`,
`3060/coopmat-engine-chunk32-{0,1}-20261220T103724Z.jsonl` (dial 0 = the DP4A batch, dial 1 = the
coopmat) and `3060/coopmat-vs-cpu-20261220T103724Z.jsonl` (the chunked first-token agreement
against the CPU reference).

**3090 Ti host** (under the host lease, 11:04-11:37Z): `3090ti/coopmat-dev-chunk32-{0,1}-20261220T110449Z.jsonl`,
`3090ti/coopmat-engine-chunk32-{0,1}-20261220T110449Z.jsonl` (the Engine's 2K request finished:
ctx2048 prefill 12.0 tok/s, TTFT 172174 ms with the coopmat and 10.3 tok/s, TTFT 199383 ms with the
DP4A batch), `3090ti/coopmat64-dev-{0,1}-20261220T112159Z.jsonl` (chunk 64) and
`3090ti/coopmat32b-dev-{0,1}-20261220T113108Z.jsonl` (chunk 32, the second pair). The 3090 Ti
processes exit 139 at teardown after writing every row (apeiron's `Vk` has no `Drop`), the item 688
record's own teardown behaviour.

## The measuring pass at the stacked head 8098ce1f (2026-12-21, the code head measured)

The same artifact [real ededc9fc0a8a] on both hosts, the local apeiron override of the item 723 +
item 720 merge (uncommitted). The dials: the device attention read (dial 1) against the host twin
(dial 0), the chunk width 32 and 64, `DEC_PDL=0`, MTP off.

**The lease windows** (the hosts' own lease logs, quoted here):
`3060/lease-20261221.log` - the suite hold 05:34:55-05:38:18Z, the rows hold 05:55:54-06:44:16Z
(under the box's shared bench lock, with the 900 s gap); `3090ti/lease-20261221.log` - the first
hold 05:45:42-06:01:25Z, the second 06:31:25-06:44:21Z (the 1,800 s cap and the 1,800 s lease-free
window).

**The gpu-feature lib suite** (once a host): `3060/libsuite-20261221T052009Z.log` (310 passed /
5 failed / 24 ignored; the known list in the design page 1f), `3090ti/libsuite-20261221T054539Z.log`
(305 passed / 10 failed / 24 ignored; the same 305/10/24 as the earlier receipt [real ededc9fc0a8a],
the host's environment failures named in 1f).

**The rows** (DeviceChain `--ctx 256,2048 --n 32`, Engine `as-stored 2048 32 4096`):
`3060/dev-chunk{32,64}-attn{1,0}-20261221T053832Z.jsonl`,
`3060/engine-chunk{32,64}-attn{1,0}-20261221T053832Z.jsonl`,
`3090ti/dev-chunk{32,64}-attn{1,0}-20261221T{054539Z,060207Z}.jsonl`,
`3090ti/engine-chunk{32,64}-attn{1,0}-20261221T{054539Z,060207Z}.jsonl`
(32 in the first hold, 64 in the second). The 3090 Ti runs exit 139 at teardown after writing
every row; every receipt holds all its rows.

**The stage table** (`--profile --chunk 32`, both dials): `3060/prof-attn{0,1}-20261221T052009Z.jsonl`,
`3090ti/prof-attn{0,1}-20261221T054539Z.jsonl`.

**The first-token agreement against the CPU reference** [real ededc9fc0a8a]: `3060/vscpu-attn{1,0}-20261221T052009Z.jsonl` and `3090ti/vscpu-attn{1,0}-20261221T054539Z.jsonl`, the same three figures in all four runs, the chunk receipt's own (1 layer 0.4967942237854004 / 4 layers 0.6761102676391602 / 64 layers 5.140923023223877).

## The GDN device chunk round (the 3090 Ti under the host lease, 2026-12-21T23:50Z-2026-12-22T01:49Z; the 3060 box attempted and starved) - the chunk arms dropped at the v0.5.0 tag

The head measured: apeiron PR 142 head `9bb057b1` (code `bb7d48cc`; its later `f11fdca7` changes no kernel), taken by the local path override (uncommitted, never shipped). The dial `SERVEFOLD_BONSAI_GDN_CHUNKED`: unset or `0` the device per-token rule, `1` the device chunk, `2` the host chunk form, `3` the host per-token rule. The artifact [real ededc9fc0a8a].

**At the v0.5.0 rebase (2026-12-24) the chunk arms were dropped** - apeiron PR 142 is open and not in the tag, and the owner leans not to use the form (item 748): the device chunk form, the host chunk forms, their two pins and their receipts (the `gdn-chunked/` directory, the dial-1 rows and profiles, the dial-1 pin log, the chunk round's cut suite log on the box) are removed from the branch forward, never rewritten. The records that remain are the dial-0 (the per-token rule, the default) rows and profiles of that round and the dial-zero fix round below.

Every comparison in this section is like-for-like on one split, `split=ededc9fc0a8a`.

**The 3090 Ti host** (the owner desktop, the ONE shared lease `gpu.lock`, never forced):

| row | receipt |
|---|---|
| the gpu-feature lib suite at that head (305 passed / 10 failed / 26 ignored) | `3090ti/libsuite-20261221T235056Z.log` |
| the pins that remain on the branch: the width sweep first token, the same prompt twice, the chunked-vs-sequential first token, the tail, the fold, the batch GEMM, the two offset pins, the device parity | `3090ti/pin-<test name>-20261221T235056Z.log` |
| the stage table, the per-token rule (dial 0) | `3090ti/prof-gdn0-20261221T235056Z.jsonl` |
| the rows: chunk 32, dial 0 | `3090ti/dev-chunk32-gdn0-20261221T235836Z.jsonl`, `3090ti/engine-chunk32-gdn0-20261221T235836Z.jsonl` |
| the rows: chunk 64, dial 0 (the second hold) | `3090ti/dev-chunk64-gdn0-20261222T010127Z.jsonl`, `3090ti/engine-chunk64-gdn0-20261222T010127Z.jsonl` |
| the host lease log | `3090ti/lease-gdnchunk.log` |

The 3090 Ti processes exit 139 at teardown after writing every row (apeiron's `Vk` has no `Drop`), the item 688 record's own behaviour; every receipt holds all its rows. The two rows holds are 23:58:39-00:57:58Z (cut at the 1,800 s cap after the chunk-64 device rows) and 01:01:27-01:49:45Z.

**The 3060 box**: the item lease was held by other lanes through every attempt (two `flock -w 900` NOT-RUNs), then a hold at 00:20:51Z ran the gpu-feature lib suite and the 1,800 s cap cut it under the box's shared load (load average 40-60). No pin or row completed at this head on the box. The lease log of those holds: `3060/lease-gdnchunk.log`.

## The dial-zero fix round (the 3090 Ti under the host lease, 11:44:55-11:50:43Z, one hold)

The fix `5ff1a6ea` (the gate-norm rows dispatch back on the dial-zero arm after `deltanet_rule_rows`), its parent `665df33e`. The binary is the chain at each commit against the 9bb057b1 override. Every comparison is like-for-like on one split, split=ededc9fc0a8a [real ededc9fc0a8a].

| row | receipt |
|---|---|
| the pin at the parent `665df33e`: **RED** (arithmetic `[6844, 6844, ...]`) [real ededc9fc0a8a] | `bisect-dial0/fix/pin-parent-665df33e.jsonl` |
| the pin at the fix `5ff1a6ea`: **GREEN** (arithmetic `[4754, 8944, 763, 220, ...]`) [real ededc9fc0a8a] | `bisect-dial0/fix/pin-fix-5ff1a6ea.jsonl` |
| the dial-zero stage table at the fix head [real ededc9fc0a8a] | `bisect-dial0/fix/prof-gdn0-fix.jsonl` |
| the dial-zero rows at the fix head (32/29/53/264/2,062 tok) [real ededc9fc0a8a] | `bisect-dial0/fix/rows-gdn0-fix.jsonl` |

The rows at the fix head, the DeviceChain, chunk 32, dial 0 (the per-token rule, the default) on this host [real ededc9fc0a8a]:
- dial 0: prefill 13.2/13.7/12.4/12.6 tok/s at 32/29/53/264, the 2K prefill 11.4 tok/s, TTFT 181.49 s, decode 5.7 tok/s [real ededc9fc0a8a]. (The dial-1 row of that round was removed with the chunk arm at the v0.5.0 rebase.)
- the dial-zero stage table at the fix head: device total 133,468.2 us a step, host 11,667.6 us, 1,767 dispatches, wall 201.9 ms; `gdn conv+silu` 55.4 %, the gemv 30.4 %, the delta rule 3,446.8 us (2.6 %), the gated norm 2,566.1 us (1.9 %) [real ededc9fc0a8a].
