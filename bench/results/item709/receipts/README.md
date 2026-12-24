# The item 709 receipts

Every performance row in the PR body and in the design page maps to a file here, all on one
artifact [real ededc9fc0a8a]: the official `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`, sha256
beginning `ededc9fc0a8a`, verified on each host before its load. Every comparison is
like-for-like on that one artifact and the same prompt. Paths are elided (`<checkpoint>`,
`<models>`, `<target>`, `<tmp>`): no host, login, address or path is in these files.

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
