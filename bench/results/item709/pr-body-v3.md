## What this is

The Bonsai 2.5-27B as-stored device chain (`DeviceChain`, every kernel apeiron's over the file's own PQ2_0 blocks): the activation fold moved onto the device, and the chunked prefill built on apeiron's dynamic descriptor offsets. Draft: it lands after the item 710 migration and the v0.5.0 tag.

## The fold on the device

`f32_to_q32_module`, `fwht_fixed_module` and `q32_to_f32_module` are the same three steps the host fold performs (`to_fixed -> fwht_fixed -> from_fixed`), so the folded activation is the host's bit for bit - the parity test asserts `max |device - host| == 0.0`. apeiron's status word is the refusal channel. The grouped `ssm_out` gather stays on the host (no gather kernel at the pin). `SERVEFOLD_BONSAI_HOST_FOLD=1` forces the host fold, the A/B arm.

## The chunk graph over the dynamic offsets

`DeviceChain::prefill_prompt` folds a prompt in chunks. Every projection runs the batch-tiled DP4A GEMM over the PQ2_0 chart, and every per-row kernel (norm, fold, quantize, the GDN tail, SiLU) binds the C-row windows at its row's byte offset through Vulkan DYNAMIC storage-buffer descriptors (apeiron PR 123: `pipeline_offset`, `bind_ranges`, `run_offsets`, `storage_offset_alignment`). One descriptor set per kernel, written once, rebound per dispatch - no row-to-batch copy. Layer-major over a 2,048-row super-chunk, so the batch `DM32` scratch is an expansion of the file's stored scale words (`chart::dm32`), built once per projection per layer, never a second chart of the weights. The dial is `SERVEFOLD_CHUNKED_PREFILL` (0 = the per-token path, unchanged); the partial tail is the same code at `len % C`.

## The rows (where measured: [real ededc9fc0a8a], the official PQ2_0 file)

| host | arm | prefill tok/s (2,062 tok) | TTFT s | decode tok/s |
|---|---|---:|---:|---:|
| 3090 Ti | DeviceChain, sequential | 11.2 | 183.6 | 10.6 |
| 3090 Ti | DeviceChain, chunk 32 | **12.3** | **167.5** | 10.0 |
| 3090 Ti | Engine, sequential / chunk | 10.7 / 10.7 | - | 11.2 |
| 3060 | DeviceChain, sequential | 6.5 | 315.1 | 5.8 |
| 3060 | DeviceChain, chunk 32 | **7.7** | **266.3** | 5.3 |
| 3060 | Engine, sequential / chunk | 4.5 / **5.5** | - | 4.4 / 4.7 |
| 3090 Ti | Prism fork, the item 688 record | 1,838 | - | 93.33 |

The chunk wins on the long prompt and loses on short ones (the fixed `DM32` build). **The pre-registered target is not met**, like-for-like on the same file: prefill 12.3 against Prism's 1,838, decode 10.0 against 93.33. The batch GEMM is about 2x the decode gemv, not 4x (`bt = 8` measured the same as `bt = 4`), so it is bounded by its DP4A arithmetic rather than weight traffic; the rest of the step is the per-row kernels, which no batch kernel at this pin covers. The next levers are batched fold dispatches, a device attention read and a wider-arithmetic batch kernel - an apeiron change, not this PR.

## The pins

Zero offset is the static bind on all five families; a row chunk through offsets is the same chunk copied; the widths 2..=40 are one answer bit for bit; the same prompt twice is bit-identical; the chunked prefill's first greedy token is the sequential prefill's on all five scored prompts. The DM32 oracle, the Bonsai device parity and the device fold parity pass. The gpu-feature lib suite (release) is 310 passed / 4 failed / 18 ignored: the three known pre-existing failures plus a page-cache bound test that passed on re-run (flaky, not in this diff).

## Dependency

This branch develops against apeiron PR 123 by a local, uncommitted path override; the committed pin stays `v0.4.2` (pre-split) until the v0.5.0 tag, which the item 710 migration consumes. Nothing merges by this PR.

Operately: orca-item-709-bonsai-2-5-BVYUvdywxpYCQK4wCvQUc4
