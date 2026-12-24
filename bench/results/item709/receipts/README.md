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

Device NVIDIA GeForce RTX 3090 Ti, 24,564 MiB (24,212 MiB free); host RAM 14,889 MiB; one
desktop owner, no other GPU lane.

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
ctx2048 prefill 12.0 tok/s, TTFT 172.2 s with the coopmat and 10.3 tok/s, TTFT 199.4 s with the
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

**The first-token agreement against the CPU reference** [real ededc9fc0a8a]: `3060/vscpu-attn{1,0}-20261221T052009Z.jsonl` and `3090ti/vscpu-attn{1,0}-20261221T054539Z.jsonl`, the same three numbers in all four runs (1 layer 0.4968 / 4 layers 0.6761 / 64 layers 5.1409).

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

The 3090 Ti processes exit 139 at teardown after writing every row (apeiron's `Vk` has no `Drop`), the item 688 record's own behaviour; every receipt holds all its rows. The two rows holds are 23:58:39-00:57:58Z (cut at the 1,800 s cap after the chunk-64 device rows) and 01:01:27-01:49:45Z (1,307 s).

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
