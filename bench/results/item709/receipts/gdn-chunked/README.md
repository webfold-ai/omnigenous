# The item 748 quality row: the chunked GDN form against the per-token rule

Operately: `orca-item-748-the-bonsai-HqIQYLrMAckowEof07XYG9`. The code head measured: `9fca0698c2addba449205e35fe69ec9e6cc51396` (this receipts commit follows it).

One artifact and one split, like-for-like: the official `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`, sha256 beginning `ededc9fc0a8a` [real ededc9fc0a8a]. The prompts are the template's own scored prompts plus the 2K fixture the item 709 bench builds (the same tokenizer and template).

## The arms

The Bonsai chunk path's GDN tail, `SERVEFOLD_BONSAI_GDN_CHUNKED` captured at load: unset is the device per-token rule (the chain's default, unchanged); `2` is the host chunked form (`delta_head_chunk` per chunk) over the same host-visible `q|k|v`, beta and decay buffers the device rule reads; `3` is the host per-token rule (`delta_head_chunk` at C = 1, exact against `delta_head_step_ref`); `1` is the same chunk whose state transition is apeiron's exact `ChunkAffine` monoid (`delta_chunk_pair` + `delta_chunk_apply`).

The conv, the L2 norms and the two gate scalars stay the chain's device kernels, so the arms differ only in the recurrence's carrier.

## The table

Receipt `quality-20261221T150036Z.log` [real ededc9fc0a8a]. The per-token arm is the chain's device f32 rule; the chunked arm is the host Q32.32 form. The last column is the host Q32.32 per-token arm where it completed.

| prompt | tokens | per-token ppl | chunked ppl | rel | argmax flips | chain chunking flips | host per-token ppl |
|---|---:|---:|---:|---:|---:|---:|---:|
| arithmetic | 32 | 115.494227 | 115.700318 | +0.1784 % | 1 | 32 | 113.994795 | [real ededc9fc0a8a]
| format | 29 | 95.167717 | 94.898632 | -0.2827 % | 1 | 29 | 95.381112 | [real ededc9fc0a8a]
| coding | 53 | 13.948786 | 13.895476 | -0.3822 % | 2 | 53 | Overflow, layer 46 head 18 token 12 | [real ededc9fc0a8a]
| ctx2048 | 2062 | 1.708258 | 1.717097 | +0.5175 % | 40 | 2062 | Overflow, layer 46 head 18 token 4 | [real ededc9fc0a8a]

Every cell of the table is [real ededc9fc0a8a]. The greedy continuations: arithmetic and format agree exactly between the arms, coding and ctx2048 diverge after the first token [real ededc9fc0a8a].

## The verdict against the proposed bound

The proposed bound: the perplexity change within plus or minus 0.1 percent, and no logits-row argmax flip beyond the prefill-chunking flips the chain already carries [projection].

**NOT MET.** All four relative changes are outside plus or minus 0.1 percent [real ededc9fc0a8a]. Against the host Q32.32 per-token arm (the same carrier) the two prompts it completed read +1.496 % and -0.506 %, also outside the bound [real ededc9fc0a8a].

Two readings the owner needs beside that verdict:

- **The carrier is a confound:** the chain's per-token arm is f32 on the device, the chunked arm Q32.32 on the host, and the host Q32.32 per-token arm itself reads 1.3 % away from the device's on arithmetic (113.99 against 115.49) [real ededc9fc0a8a].
- **The chain's own chunking flips are every row** (32/32, 29/29, 53/53, 2062/2062): the sequential decode arm against the chunked prefill differs in argmax at every position, which is not a GDN effect and is most likely the decode path's host attention read (it panics on this chain's head geometry at some positions; the continuations catch it), so the "flips beyond the chain's" clause cannot be applied until that read is fixed [real ededc9fc0a8a].

## What was also run, and what was not

- **The exact monoid on the short prompt: NOT RUN.** The hold timed out after the 2K row; `ChunkAffine`'s `dk + 1` pair runs per chunk did not finish. The one-layer smoke run read 0 argmax flips between the chunk and the monoid on a 32-token prefix [real ededc9fc0a8a].
- **The dial-off pins: NOT RUN (the model-backed ones).** The pins hold ran the two non-model pins (`the_device_fold_is_the_host_fold`, `the_batch_gemm_over_the_pq2_chart_is_the_decode_gemv`, 2 passed) and the filter matched no model-backed pin (337 filtered out), so the first-token agreement, the same-prompt-twice and the chunked-equals-sequential first token were not re-run [real ededc9fc0a8a].
- **The gpu-feature lib suite: 310 passed / 5 failed / 24 ignored** (receipt `libsuite-20261221T164159Z.log`), the five failures the known list: `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`, `gpu::qwen4_device_tests::idx_topk_cut_timings`, `tiers_gguf_tests::gguf_tier_load_page_cache_is_bounded_by_one_layer_s_tier_bytes`, `server::tests::llama3_and_chatml_render_their_own_framing_and_do_not_leak_into_each_other`, `server::tests::nothink_prefix_is_the_qwen3_form_and_off_is_a_byte_identity` [real ededc9fc0a8a].

## The lease

The item lease, one hold per run, never forced: the quality rows 2026-12-21T15:01:49Z to 16:11:50Z (the hold's timeout; every row above printed before it), the pins and the lib suite 16:41:59Z to 16:43:13Z, earlier holds 10:08:57-10:09:07Z, 10:56:17-11:00:04Z, 11:33:57-11:34:36Z, 12:09:00-12:12:47Z, 13:15:06-13:45:07Z [real ededc9fc0a8a]. One attempt was refused by `vkAllocateMemory` with a co-tenant resident; the lease was released and the run repeated [real ededc9fc0a8a].
