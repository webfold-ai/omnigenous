## What this is

The Bonsai 2.5-27B as-stored device chain on apeiron's PQ2_0 kernels [real ededc9fc0a8a]: the activation fold on the device, and the chunked prefill over apeiron's dynamic descriptor offsets. Draft: it lands after the item 710 migration and the v0.5.0 tag.

## The fix round's dispositions (the review on this PR)

1. **Receipts - fixed.** The raw bench outputs are committed under `bench/results/item709/receipts/` (the README maps every row to its file; the sha, the load, the co-tenants and the timestamps are in it). The rows below are the receipts' values. The earlier 3090 Ti sequential row was the previous receipt's; it is corrected to this run's.
2. **The bt mechanism figure - withdrawn.** No committed receipt supported it. The mechanism is stated from the kernel arithmetic instead: `gemv_dp4a_batch_module` loads a weight word once and dots it against `bt` columns, so the weight traffic falls by `bt` while the SUDOT count per column is the decode gemv's - the kernel is bounded by that arithmetic, and the measured gain is what the bound leaves.
3. **Tail columns - fixed.** The padding rows of the activation windows are zeroed before every fold, so the batch's padded chart columns are zeros, never the previous chunk's words. The pins: `a_tail_batch_reads_only_its_own_columns` (the same batch with the padding zeroed and with it filled with non-numbers agrees bit for bit on the real columns) and `the_super_chunk_boundary_is_the_sequential_prefill` [real ededc9fc0a8a].
4. **The chunk windows and the fit - fixed.** They are allocated at load because the per-layer dynamic descriptor sets bind the layer buffers once and cannot be rebuilt later (documented at `chunk_skeleton`); their bytes are now in the Engine's fit check (`chunk_device_bytes` beside `chart_device_bytes`), so a card that cannot hold the chart AND the chunk is refused by name with the figures.
5. **Dial semantics - documented.** Zero is NO chunking (the per-token loop, unchanged); `1..=64` chunks at that width; the device fold is this PR's default on every Bonsai step, and `SERVEFOLD_BONSAI_HOST_FOLD=1` is the way back to the pre-PR host fold (and the A/B arm); `auto` is zero on this path.
6. **The auto rule - defined.** `serve::model::bonsai::chunk`: `auto` is ZERO for Bonsai until a break-even is measured (the rows lose at 256 tokens and win at 2K); the shared Qwen4 auto rule is not applied.
7. **The boundary pin - committed.** `the_super_chunk_boundary_is_the_sequential_prefill`: a 2,056-token prompt, just over the 2,048-row super-chunk, on [real ededc9fc0a8a] - the chunked first token equals the sequential one, 1 passed (663.68 s).

## The rows (each with its receipt; the artifact [real ededc9fc0a8a])

| host | arm | prefill tok/s (scored / 264 / 2,062) | TTFT s (2,062) | decode tok/s (2,062) | receipt |
|---|---|---|---:|---:|---|
| 3090 Ti | DeviceChain sequential | 11.6-12.1 / 12.0 / 11.2 | 183.6 | 10.6 | `3090ti/rows-seq-20261220T054433Z.jsonl` |
| 3090 Ti | DeviceChain chunk 32 | 10.7-11.7 / 12.7 / 12.3 | 167.5 | 10.0 | `3090ti/rows-chunk-20261220T054433Z.jsonl` |
| 3090 Ti | Engine sequential | 11.0-12.1 / 11.9 / 10.7 | - | 11.2 | `3090ti/engine-seq-20261220T054433Z.jsonl` |
| 3090 Ti | Engine chunk 32 | 11.0-12.0 / 11.9 / 10.7 | - | 11.2 | `3090ti/engine-chunk-20261220T054433Z.jsonl` |
| 3060 | DeviceChain sequential | 8.6-9.5 / 9.2 / 6.5 | 315.1 | 5.8 | `3060/rows-seq-20261220T050551Z.jsonl` |
| 3060 | DeviceChain chunk 32 | 7.0-7.9 / 8.7 / 7.7 | 266.3 | 5.3 | `3060/rows-chunk-20261220T050551Z.jsonl` |
| 3060 | Engine sequential | 7.0-7.4 / 7.2 / 4.5 | - | 4.4 | `3060/engine-seq-20261220T050551Z.jsonl` |
| 3060 | Engine chunk 32 | 7.1-7.4 / 7.0 / 5.5 | - | 4.7 | `3060/engine-chunk-20261220T050551Z.jsonl` |
| 3090 Ti | Prism fork (the item 688 record) | 1,838 | - | 93.33 | the 688 record, not re-run |

The chunk wins on the long prompt and loses on short ones (the fixed DM32 build). **The pre-registered target is not met**, like-for-like on the same file: prefill 12.3 against Prism's 1,838, decode 10.0 against 93.33. The remaining gap is the per-row kernels no batch kernel at this pin covers, plus the DP4A bound above; the next levers are batched fold dispatches, a device attention read and a wider-arithmetic batch kernel - an apeiron change, not this PR.

## Counts at the new head (the 3060 box, 2026-12-20T07:04Z, under the item lease, release profile) [real ededc9fc0a8a]

- the offset pins 2 passed; the tail pin 1 passed; the super-chunk boundary pin 1 passed (663.68 s); the widths 2..=40 1 passed (201.33 s); the same prompt twice 1 passed (28.23 s); the chunked = sequential first-token pin 1 passed (50.94 s); the DM32 oracle, the Bonsai device parity and the device fold parity 1 passed each.
- the gpu-feature lib suite, once: **310 passed / 4 failed / 20 ignored**. The three known pre-existing failures (`serve::countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`, `serve::server::tests::llama3_and_chatml_render_their_own_framing_and_do_not_leak_into_each_other`, `serve::server::tests::nothink_prefix_is_the_qwen3_form_and_off_is_a_byte_identity`) plus `serve::model::tiers_gguf_tests::gguf_tier_load_page_cache_is_bounded_by_one_layer_s_tier_bytes`, which passed on re-run (flaky page-cache bound, not in this diff). `qwen4_load_tests` and `idx_topk_cut_timings` passed.
- fmt clean on the changed files (the workspace's pre-existing diffs are in other files); clippy `-D warnings -A clippy::too_many_arguments` on the peregrine lib 0 diagnostics; exposure 0 on the commit messages, the diff and this body.

## Dependency

This branch develops against apeiron PR 123 (merged as apeiron main `c705a095`) by a local, uncommitted path override; the committed pin stays `v0.4.2` (pre-split) until the v0.5.0 tag, which the item 710 migration consumes. Nothing merges by this PR.

Operately: orca-item-709-bonsai-2-5-BVYUvdywxpYCQK4wCvQUc4
