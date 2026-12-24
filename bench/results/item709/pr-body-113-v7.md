## What this is

The Bonsai 2.5-27B as-stored device chain on the PQ2_0 kernels: the activation fold on the device (bit-identical to the host fold) and the chunked prefill over dynamic descriptor offsets, now on the **v0.5.0 basis** - main `3c11335c` merged as `1e397156`: `apeiron` and `nous` both by tag `v0.5.0`, every `apeiron::gpu` / `apeiron::engine` path moved to `nous::gpu` / `nous::engine`, no override. The state reviewed merge-ready in round two, re-measured at the tag. The cooperative-matrix PQ2 GEMM, item 720's batch forms and the device attention read are the stacked **PR #115** (`yokoszn/item709-coopmat`), rebased on this branch.

## The rebase (what changed in the merge)

- One conflict, the import block of `serving/peregrine/src/serve/model/bonsai/gpu.rs`: main's rename of every gpu and engine path to the `nous` crate against this branch's two added imports (`runtime::DispatchOffset`, `simt::hadamard::pack_signs`); resolved as main's names plus the two, and the same rename applied to every path the branch adds. `apeiron::map::hashtrinity` stays apeiron's.
- The offset pins the branch developed against a local override stand on the tag: PR 123 (the dynamic offsets) is in `v0.5.0`.
- The lock is main's (the `nous` entry at `5d25d4a8`); the manifest's `gpu` feature is `nous/gpu`.

## The pins, the suite, fmt and clippy at the tag (the 3060 box, under the item lease)

The ten pins, each in its own process, every one 1 passed / 0 failed: the Bonsai device parity on the official file 1.47 s; the row chunk through offsets is the copied chunk 0.41 s; the tail batch reads only its own columns 0.36 s; the chunk widths 2..=40 are one answer 203.51 s; the chunked prefill is the sequential prefill (the first token, five prompts) 45.45 s; the same prompt twice is bit-identical 25.16 s; the super-chunk boundary is the sequential prefill 664.26 s; zero offset is the static bind 0.60 s; the DM32 oracle (the batch GEMM over the PQ2 chart is the decode gemv) 0.40 s; the device fold is the host fold 0.38 s [real ededc9fc0a8a].

The gpu-feature lib suite, once: **312 passed / 4 failed / 20 ignored in 31.95 s**; the failures are `modelfold_written_artifact_loads_and_scores_identically`, `gguf_tier_load_page_cache_is_bounded_by_one_layer_s_tier_bytes`, `llama3_and_chatml_render_their_own_framing_and_do_not_leak_into_each_other`, `nothink_prefix_is_the_qwen3_form_and_off_is_a_byte_identity` - named with their class in the receipts README; none is in a file this branch touches.

rustfmt `--check` on the eight touched files: 24 diffs, the identical set at main `3c11335c`, all in five files the touched files declare and none in a touched file; clippy on the lib and the two examples: two `too_many_arguments` warnings in `qsa_hook.rs`, pre-existing at main. Exposure: the diff, the commit messages and this body scanned, 0 hits.

## The rows at the tag [real ededc9fc0a8a]

Greedy, one slot, a fresh state, MTP off, `DEC_PDL=0`; the comparison is like-for-like on one split (split=ededc9fc0a8a): the same artifact and the same prompts as the item 688 record. Every row has its receipt under `bench/results/item709/receipts/rebase-v0.5.0/` (the README maps them; `check_readme_numbers.py` passes).

| host | path | chunk | prefill tok/s 32 / 29 / 53 / 264 | 2K prefill tok/s | 2K TTFT s | decode tok/s short / 2K | receipt |
|---|---|---:|---|---:|---:|---|---|
| 3090 Ti | DeviceChain | 0 | 11.2 / 12.3 / 12.3 / 12.1 | 11.0 | 187.247 | 12.0-12.3 / 9.9 | `rebase-v0.5.0/3090ti/rows-20261224T010011Z/dev-chunk0.jsonl` |
| 3090 Ti | DeviceChain | 32 | 10.4 / 10.9 / 11.8 / 13.0 | 12.5 | 165.271 | 11.9-12.2 / 10.0 | `rebase-v0.5.0/3090ti/rows-20261224T010011Z/dev-chunk32.jsonl` |
| 3090 Ti | Engine | 0 | 11.3-12.1 / 12.1 / 12.0-12.1 / - | 10.9 | - | 11.6 | `rebase-v0.5.0/3090ti/rows-20261224T010011Z/engine-chunk0.jsonl` |
| 3090 Ti | Engine | 32 | 10.3-11.2 / 10.8 / 10.6-10.7 / - | 10.5 | - | 11.8 | `rebase-v0.5.0/3090ti/rows-20261224T010011Z/engine-chunk32.jsonl` |
| 3060 | DeviceChain | 0 | 8.2 / 8.6 / 8.5 / 8.3 | 6.0 | 342.0 | 8.2-8.5 / 5.3 | `rebase-v0.5.0/3060/rows-seq-20261224T011422Z/dev-chunk0.jsonl` |
| 3060 | DeviceChain | 32 | 7.4 / 7.3 / 8.3 / 8.7 | 7.9 | 261.611 | 8.5-8.8 / 5.8 | `rebase-v0.5.0/3060/rows-chunk-20261224T015954Z/dev-chunk32.jsonl` |
| 3060 | Engine | 0 | 7.9-8.4 / 8.6-8.7 / 8.6-8.8 / - | 5.4 | - | 6.7 | `rebase-v0.5.0/3060/rows-seq-20261224T011422Z/engine-chunk0.jsonl` |
| 3060 | Engine | 32 | 7.4-7.8 / 7.3-7.5 / 7.2-7.3 / - | 6.7 | - | 6.9 | `rebase-v0.5.0/3060/rows-chunk-20261224T015954Z/engine-chunk32.jsonl` |

The Prism fork row (`1,838` prefill, `93.33` decode) is the item 688 record's, not re-run here.

## The target

Not met, as measured against Prism on the one split: the best 2K prefill at this head is the 3090 Ti DeviceChain at chunk 32, 12.5 tok/s, and the best 2K decode 11.6 tok/s (the 3090 Ti Engine) against the Prism fork's `1,838` and `93.33` [projection: the ratios of the quoted record to the measured rows]. The mechanism, named: the chunk graph is bounded by its DP4A batch GEMM and by the per-row kernels no batch kernel covers - the GDN tail and the attention read (the design page, section 1b). The next levers are in PR #115 (the cooperative-matrix PQ2 GEMM, item 717; the item 720 batch forms and the half-tile tail; the item 723 device attention read).

## Dependency

**The first-token agreement against the CPU as-stored reference** (`--vs-cpu 6 --limits 1,4,64`, worst logit diff): sequential (dial 0): 1 layer argmax agreement false (worst logit diff 0.4975177049636841); 4 layers argmax agreement true (worst logit diff 0.679578423500061); 64 layers argmax agreement false (worst logit diff 5.175856113433838); chunk 32: 1 layer argmax agreement false (worst logit diff 0.4967231750488281); 4 layers argmax agreement true (worst logit diff 0.673709511756897); 64 layers argmax agreement false (worst logit diff 5.093355655670166) - the one-pass int8 activation chart's distance from the exact CPU path, the same class the v0.4.2 record carries; the chunk adds nothing to it.

Stacked below PR #115, which is rebased on this branch; nothing merges by this PR. The review rounds one to three are on the record at the v0.4.2 heads; the code delta at the tag is the merge commit (the later commits are receipts and docs).

Operately: orca-item-709-bonsai-2-5-BVYUvdywxpYCQK4wCvQUc4
