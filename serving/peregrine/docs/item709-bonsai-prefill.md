# Bonsai 2.5-27B as stored: the batch prefill and the fold on device (Orca item 709)

Operately `orca-item-709-bonsai-2-5-BVYUvdywxpYCQK4wCvQUc4`. Owner order (19 Dec, verbatim):
"we can still implement this an order of magnitude faster / more efficiently".

Base `main` 199909246cd8 (PR 109 wired the `Bonsai DeviceChain` into the serving Engine; PR 110
added the fit refusal). The checkpoint is the official
`Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (7,492,338,944 B, sha256 `ededc9fc...`). Nothing in this
document is a weight value: every projection is read through the file's 34-byte PQ2_0 blocks.


<!-- rebase-v0.5.0:start -->
## The v0.5.0 rebase (2026-12-24): main `3c11335c` merged as `1e397156`

The branch stands on the item 710 basis: `apeiron` and `nous` both by tag `v0.5.0` (`5d25d4a8`),
the `gpu` feature is `nous/gpu`, and every kernel path this page names as `apeiron::gpu` or
`apeiron::engine` is `nous::gpu` or `nous::engine` on this basis (the tag's crate split). No override:
the committed tree builds on the committed pins on both hosts - the lib with the `gpu` feature, the
two Bonsai examples and the lib test binary. The receipts are committed under
`bench/results/item709/receipts/rebase-v0.5.0/` and mapped in that directory's README; item 710's
number-to-receipt check (`check_readme_numbers.py`, reused) passes on it.

**The pins, each in its own process (the 3060 box, one hold under the item lease), every one
1 passed / 0 failed at the tag** - the offset pins this branch developed against a local override
stand on the tag: the Bonsai device parity on the official file 1.47 s; the row chunk through offsets is the copied chunk 0.41 s; the tail batch reads only its own columns 0.36 s; the chunk widths 2..=40 are one answer 203.51 s; the chunked prefill is the sequential prefill (the first token, five prompts) 45.45 s; the same prompt twice is bit-identical 25.16 s; the super-chunk boundary is the sequential prefill 664.26 s; zero offset is the static bind 0.60 s; the DM32 oracle (the batch GEMM over the PQ2 chart is the decode gemv) 0.40 s; the device fold is the host fold 0.38 s.

**The gpu-feature lib suite** (the 3060 box, its own hold): **312 passed / 4 failed / 20 ignored in 31.95 s**; the failures
named in the README - the item 578 pre-existing test, the teardown class and the flaky GPU
timing tests are main's; none is in a file this branch touches.

**rustfmt** `--check` on the eight touched files: 24 diffs, the identical set at main
`3c11335c`, all in five files the touched files declare, none in a touched file; **clippy** on the
lib and the two examples: two `too_many_arguments` warnings in `qsa_hook.rs`, pre-existing.

**The rows at the tag** (the same artifact [real ededc9fc0a8a]; the comparison is like-for-like
on one split, split=ededc9fc0a8a; DeviceChain `--bench --repeat 1 --chunk N --ctx 256,2048 --n 32`,
Engine `as-stored 2048 32 4096`):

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

**The target** stays unmet with the mechanism named: the chunk graph is bounded by its DP4A batch
GEMM and by the per-row kernels no batch kernel covers (section 1b), and the Prism fork's `1,838`
prefill / `93.33` decode are the item 688 record's rows, quoted. The next levers - the
cooperative-matrix PQ2 GEMM (item 717), the item 720 batch forms and the device attention read
(item 723) - are the stacked PR 115 on this branch.
<!-- rebase-v0.5.0:end -->

<!-- rebase-v0.5.0-coopmat:start -->
## The v0.5.0 rebase of the stacked branch (2026-12-24): main `3c11335c` through the rebased PR 113, the GDN chunk arms dropped

This branch stands on the committed pins (`apeiron` and `nous` at tag `v0.5.0`, `5d25d4a8`; no override) on
top of the rebased PR 113. The merge took main's side on five files and kept this branch's item 720 batch
forms; the GDN dial's chunk arms are dropped forward (section 1g): apeiron PR 142 is not in the tag and the
owner leans not to use it (item 748). The receipts are under
`bench/results/item709/receipts/rebase-v0.5.0-coopmat/` and mapped in that directory's README, which passes
item 710's number-to-receipt check. The code measured is `ea53f588`; the head adds rustfmt's line
breaks only.

**The pins, the 3060 box, under the item lease, each in its own process**: the Bonsai device parity 1.56 s; the DM32 oracle 0.36 s; the device fold parity 0.37 s; the zero-offset identity 0.40 s; the row chunk through offsets 0.39 s; the tail pin 0.56 s; the GEMM pin (the coopmat PQ2 GEMM against the DP4A batch) 0.56 s; the fold pin (item 720's batch fold against the per-row list) 27.10 s; the tail pin (item 720's row-batched GDN tail against the per-row form) 68.19 s; the two-backend identity (the device attention read against the host twin) 26.65 s; the same-prompt test 27.42 s; the chunked-equals-sequential first token 49.07 s; the width sweep 220.01 s; the super-chunk boundary 696.97 s; the dial-zero continuation 23.82 s [real ededc9fc0a8a].

**The pins, the 3090 Ti host, under the shared lease with the 12,000 MiB gate, each in its own process**: the Bonsai device parity 0.51 s; the DM32 oracle 0.13 s; the device fold parity 0.13 s; the zero-offset identity 0.18 s; the row chunk through offsets 0.13 s; the tail pin 0.18 s; the GEMM pin (the coopmat PQ2 GEMM against the DP4A batch) 0.20 s; the fold pin (item 720's batch fold against the per-row list) 12.79 s; the tail pin (item 720's row-batched GDN tail against the per-row form) 48.00 s; the two-backend identity (the device attention read against the host twin) 14.11 s; the same-prompt test 14.27 s; the chunked-equals-sequential first token 33.03 s; the width sweep 157.16 s; the super-chunk boundary 525.67 s; the dial-zero continuation 11.82 s [real ededc9fc0a8a].

**The gpu-feature lib suite, the 3060 box**: 311 passed / 5 failed / 25 ignored in 32.67 s - the failures named in the README with their class, none in a file this branch touches.

**The gpu-feature lib suite, the 3090 Ti host**: 307 passed / 9 failed / 25 ignored in 16.18 s - the failures named in the README with their class, none in a file this branch touches.

**rustfmt** `--check` on the eight touched files: 24 diffs, the identical set at main, none in a touched file; **clippy** on the lib and the two examples: two `too_many_arguments` warnings in `qsa_hook.rs`, pre-existing.

**The rows at the tag** (the same artifact [real ededc9fc0a8a]; like-for-like on one split, split=ededc9fc0a8a;
the dials: the coopmat on, the device attention read `1` against the host twin `0`, the GDN dial `0`):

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

**The stage table** (`--profile --chunk N`, one step):

- 3090 Ti, chunk 32, dev-attn 0: device 134,112.3 us a step, host 10,823.9 us, 1,767 dispatches, wall 202.8 ms; gdn conv+silu 55.4 %, gemv (DP4A Q2 chart) 30.4 %, gdn delta rule 2.6 % (`rebase-v0.5.0-coopmat/3090ti/rows32-20261224T015930Z/prof-chunk32-attn0.jsonl`).
- 3090 Ti, chunk 32, dev-attn 1: device 134,772.7 us a step, host 11,144.7 us, 1,767 dispatches, wall 208.6 ms; gdn conv+silu 55.2 %, gemv (DP4A Q2 chart) 30.4 %, gdn delta rule 2.6 % (`rebase-v0.5.0-coopmat/3090ti/rows32-20261224T015930Z/prof-chunk32-attn1.jsonl`).
- 3090 Ti, chunk 64, dev-attn 0: device 133,949.4 us a step, host 11,779.2 us, 1,767 dispatches, wall 207.1 ms; gdn conv+silu 55.5 %, gemv (DP4A Q2 chart) 30.2 %, gdn delta rule 2.6 % (`rebase-v0.5.0-coopmat/3090ti/rows64-20261224T024500Z/prof-chunk64-attn0.jsonl`).
- 3090 Ti, chunk 64, dev-attn 1: device 133,911.6 us a step, host 11,154.5 us, 1,767 dispatches, wall 201.7 ms; gdn conv+silu 55.4 %, gemv (DP4A Q2 chart) 30.4 %, gdn delta rule 2.6 % (`rebase-v0.5.0-coopmat/3090ti/rows64-20261224T024500Z/prof-chunk64-attn1.jsonl`).
- 3060, chunk 32, dev-attn 1: device 124,523.6 us a step, host 24,597.3 us, 1,767 dispatches, wall 250.7 ms; gdn conv+silu 42.8 %, gemv (DP4A Q2 chart) 38.9 %, gdn delta rule 7.1 % (`rebase-v0.5.0-coopmat/3060/rows32a-20261224T053836Z/prof-chunk32-attn1.jsonl`).
- 3060, chunk 32, dev-attn 0: device 131,907.2 us a step, host 25,570.5 us, 1,767 dispatches, wall 265.9 ms; gdn conv+silu 45.8 %, gemv (DP4A Q2 chart) 36.7 %, gdn delta rule 6.7 % (`rebase-v0.5.0-coopmat/3060/rows32b-20261224T060627Z/prof-chunk32-attn0.jsonl`).

**The target** stays unmet with the mechanism named: the step is the GDN tail's surrounding small kernels and the
host-visible state round trips, and the gemv - the chain's per-token GDN rule is already cheap on the device, and the
device attention read is exact but not a 2K win. The Prism fork's `1,838` prefill / `93.33` decode are the item 688
record's rows, quoted. The best 2K prefill at this head is 15.2 tok/s and the best 2K decode 6.7 tok/s (`rebase-v0.5.0-coopmat/3090ti/rows64-20261224T024500Z/engine-chunk64-attn0.jsonl`, `rebase-v0.5.0-coopmat/3090ti/rows32-20261224T015930Z/engine-chunk32-attn0.jsonl`). The next lever is fusion and device-local state (item 773).
<!-- rebase-v0.5.0-coopmat:end -->

## The stage table of the current step (the before column)

`bonsai25_device --profile` is the run: `bonsai25_device <file> --profile`, one
GPU, the 3060 box, under the item lease, 2026-12-19T20:41Z. It loads the 6,484.6 MiB chart
(14.1 s), runs the first scored prompt token by token, then profiles one step with every
dispatch timed alone.

| stage | dispatches | device us | share | us/dispatch |
|---|---:|---:|---:|---:|
| gemv (DP4A Q2 chart) | 401 | 48,626.4 | 70.8 % | 121.3 |
| gdn delta rule | 48 | 8,773.8 | 12.8 % | 182.8 |
| gdn gated norm | 48 | 2,919.4 | 4.2 % | 60.8 |
| quantize (int8 chart) | 257 | 2,889.1 | 4.2 % | 11.2 |
| rmsnorm (+residual) | 127 | 1,703.6 | 2.5 % | 13.4 |
| gdn l2 norm | 96 | 1,594.0 | 2.3 % | 16.6 |
| rmsnorm | 2 | 1,387.5 | 2.0 % | 693.8 |
| silu·up | 64 | 376.0 | 0.5 % | 5.9 |
| gdn conv+silu | 48 | 260.5 | 0.4 % | 5.4 |
| gdn gk | 48 | 179.6 | 0.3 % | 3.7 |
| add (residual) | 1 | 4.1 | 0.0 % | 4.1 |
| **device total** | **1,140** | **68,714.1** | | |
| **host fold + the two small projections** | | **61,092.3** | **47.1 % of device + host** | |

322 submits, instrumented wall 247.6 ms (profile mode submits each dispatch alone; the serving
step is shorter). The host fold is 47.1 % of the accounted work, the item 523 "46 percent"
read again on this box - the fold runs on the CPU between submits, so it is serial with the
device. The prefill is the SAME step per prompt token (`DecodeState::batches()` is false for
`Bonsai`), which is why its rate is the decode rate: the shape is token-at-a-time.



## The fold on the device: the measured stage table (the after column)

The same command on the same file, the same box, under the lease, 2026-12-19T21:13Z, with the
device fold (apeiron's `f32_to_q32_module`, `fwht_fixed_module`, `q32_to_f32_module`):

| stage | dispatches | device us | share |
|---|---:|---:|---:|
| gemv (DP4A Q2 chart) | 401 | 48,736.4 | 67.5 % |
| gdn delta rule | 48 | 8,868.5 | 12.3 % |
| quantize (int8 chart) | 257 | 2,939.2 | 4.1 % |
| gdn gated norm | 48 | 2,867.2 | 4.0 % |
| rmsnorm (+residual) | 127 | 1,725.6 | 2.4 % |
| gdn l2 norm | 96 | 1,598.7 | 2.2 % |
| rmsnorm | 2 | 1,393.7 | 1.9 % |
| fold: fwht_fixed | 209 | 1,319.4 | 1.8 % |
| fold: f32->Q32.32 | 209 | 1,127.6 | 1.6 % |
| fold: Q32.32->f32 | 209 | 825.6 | 1.1 % |
| silu·up | 64 | 384.1 | 0.5 % |
| gdn conv+silu | 48 | 257.3 | 0.4 % |
| gdn gk | 48 | 173.1 | 0.2 % |
| add (residual) | 1 | 3.5 | 0.0 % |
| **device total** | **1,767** | **72,219.8** | |

| | before | after | delta |
|---|---:|---:|---:|
| host fold + small projections (us/step) | 61,092.3 | 21,538.7 | **-39,553.6 (-64.7 %)** |
| device dispatches/step | 1,140 | 1,767 | +627 |
| device us/step | 68,714.1 | 72,219.8 | +3,505.7 |
| the fold kernels themselves | 0 | 3,272.6 | +3,272.6 |

The 209 device folds are every site but the grouped `ssm_out` gather (48 GDN layers), which
stays the host seam: 21.5 ms of host time. The net per step is the host saving less the device
fold's own time, about 36 ms, before the barrier cost of the 627 extra dispatches (measured in
the instrumented wall only; the serving rows are the clock).




### The paired A/B (the same binary, the same hold, alternating)

`SERVEFOLD_BONSAI_HOST_FOLD=1` forces the host fold, so one binary measures both arms. The
3060 box under the lease, 2026-12-19T23:01Z, the order host, dev, dev, host (a minute-scale
load swing cannot pick the arm):

| arm | decode tok/s (arithmetic, format, coding) | prefill tok/s |
|---|---|---|
| host fold | 7.3, 7.3, 7.3 | 7.0, 7.3, 7.2 |
| device fold | 9.2, 9.3, 9.0 | 9.0, 8.9, 9.1 |
| host fold (second) | 6.9, 7.0, 6.8 | 6.7, 6.9, 6.9 |
| device fold (second) | 9.4, 9.4, 8.8 | 8.5, 9.5, 9.2 |

The same hold's profile readings: host fold arm 64,046 us host / 68,807 us device; device fold
arm 21,502 us host / 71,693 us device. The device fold is about +30 % on the step, the host
saving less the fold's own device time and the barriers of the 627 extra dispatches.

## The exactness controls

- **The fold itself is bit-identical.** `serve::model::bonsai::gpu::tests::the_device_fold_is_the_host_fold`
  (`--features gpu -- --ignored`): a 4096-wide row, the fold's own block 1024, mixed signs, a
  wide dynamic range. The device path (f32->Q32.32, `fwht_fixed`, Q32.32->f32) against
  `HadamardFold::fold_activation`: `max |device - host| == 0.0` asserted, and apeiron's status
  word 0. 1 passed, 0 failed, 0.51 s, 2026-12-19T21:50Z under the lease.
- **The greedy continuation is equal before and after.** On the same file and prompts, the
  four runs' `out_ids` are identical with the host fold and with the device fold (arithmetic,
  format, coding, the ~256 fixture), on the `bonsai25_device` rows and on the Engine rows. The
  fold changes no token.
- **The first-token agreement against the CPU as-stored reference** (`--vs-cpu 6 --limits
  1,4,64`): 1 layer argmax agrees on 4/6 steps (worst logit diff 0.50), 4 layers 6/6 (0.68),
  64 layers 5/6 (5.18). This is the one-pass int8 activation chart's distance from the exact CPU
  path, the same class the runbook records for the chain bisect; the fold is bit-exact, so it
  adds nothing to it. The remaining distance is the chart's, not the fold's.

## The remaining gap, named

- **Prefill is the token-at-a-time shape** (`src/serve/generate.rs`, the sequential loop over
  `prompt[base..]`; `DecodeState::batches()` is false for `Bonsai`, `src/serve/mod.rs`). Every
  prompt token runs the whole decode step, so prefill and decode have the same rate.
- **The projection gemv is 67.5 % of the device time**: 401 dispatches, 121.5 us each, 48.7 ms.
  The chart is 6.80 GB, so the step streams it at about 140 GB/s - the kernel is doing one row
  of dots per weight word, and a batch of C rows would read each word once for C rows.
- **The batch fold is designed** (above): apeiron's `gemv_dp4a_batch_module` at the pin, the
  `DM32` scratch, the chunk dial. What it still needs is the chunk graph's plumbing: the
  per-row kernels (`rmsnorm`, `quantize_vec`, the GDN tail, the attention read) bind whole
  buffers with no offset, so a C-row chunk needs a copy of each row into its batch stride and a
  copy back out of the batched projection outputs. That is the next mechanism, and it is why
  this PR lands the fold and not yet the chunk.
- **The grouped `ssm_out` gather** is the one fold still on the host (48 per step, 21.5 ms with
  the device fold on the others): it is a permutation in front of the rotation and apeiron has
  no gather kernel at the pin. A gather kernel is an apeiron change (not this item's).



## Counts (the 3060 box, 2026-12-19T23:33Z, under the item lease)

- **the gpu-feature lib suite** (carries `qwen4_load_tests` and the Bonsai device tests), at the
  final head: **310 passed / 4 failed / 13 ignored**. Three are the pre-existing failures in
  files this change never touches:
  `serve::countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`,
  `serve::server::tests::llama3_and_chatml_render_their_own_framing_and_do_not_leak_into_each_other`,
  `serve::server::tests::nothink_prefix_is_the_qwen3_form_and_off_is_a_byte_identity`. The fourth,
  `serve::gpu::qwen4_device_tests::idx_topk_cut_timings`, is a GPU timing assertion
  (`serve/gpu.rs:9332`) that PASSED in the earlier run on the same tree and failed in this one
  under the shared card - flaky, and not in this diff.
- **the ignored Bonsai device parity** on the official file
  (`device_parity_on_the_official_file`): **1 passed / 0 failed**.
- **the device fold parity** (`the_device_fold_is_the_host_fold`): **1 passed / 0 failed**.
- **the batch GEMM parity** (`the_batch_gemm_over_the_pq2_chart_is_the_decode_gemv`): **1 passed**,
  and its pure half (`the_batch_dm_is_the_stored_scale_expanded_with_its_negation`) passed.
- **fmt**: the touched file is clean; the workspace at base 199909246cd8 has 24 pre-existing
  diffs in `hybrid.rs`, `model/mod.rs` and `qsa_field.rs` (this rustfmt).
- **clippy** `-D warnings -A clippy::too_many_arguments`: the peregrine **lib 0 diagnostics**.
  `--all-targets` fails on pre-existing items outside this diff (two examples with a `GpuCtx`
  initializer missing `publish_level`, and pedantic lints in `zaya/tests.rs`, `asstored_tests.rs`,
  `qwen4_load_tests.rs`, `fold_prune.rs`, `hadamard.rs`).
- **exposure**: 0. The diff, the commit message and this document were scanned for addresses,
  host names, logins, paths and guest ids.

## Counts of the chunk (the 3060 box, 2026-12-20T05:05Z, under the item lease, release profile)

The chunk's device windows are allocated at load whether or not the dial is on: the per-layer
dynamic descriptor sets bind the layer buffers once and cannot be rebuilt without the host state
they were made from. Their bytes are now part of the Engine's fit check (`chunk_device_bytes`
beside `chart_device_bytes`), so a card that cannot hold the chart AND the chunk is refused by
name with the figures instead of running short later.

The fix-round hold (the 3060 box, 2026-12-20T07:04Z, under the item lease, release profile) at
the head that adds the tail and boundary pins: `a_tail_batch_reads_only_its_own_columns` 1 passed
(0.33 s, the same batch with the padding zeroed and with it filled with non-numbers agrees bit
for bit on the real columns), `the_super_chunk_boundary_is_the_sequential_prefill` 1 passed
(663.68 s, a 2,056-token prompt - just over the 2,048-row super-chunk - the chunked first token
equals the sequential one), the widths 2..=40 1 passed (201.33 s), the same prompt twice 1
passed (28.23 s), the chunked = sequential first-token pin 1 passed (50.94 s), the offset pins 2
passed, and the gpu-feature lib suite **310 passed / 4 failed / 20 ignored** - the same three
pre-existing failures plus the flaky page-cache bound (which passed on re-run), with
`idx_topk_cut_timings` passing. The receipts are committed under `bench/results/item709/receipts/`
(their README maps every row to its file).

- **the offset pins**: `zero_offset_is_the_static_bind` and
  `a_row_chunk_through_offsets_is_the_copied_chunk` - 2 passed / 0 failed (0.61 s). The five
  families (PQ2 gemv, batch, FWHT, f32->Q32.32, Q32.32->f32) at zero offset are their static binds
  bit for bit, and the row chunk bound through offsets is the same rows copied.
- **the widths pin on the PQ2_0 path**: `the_chunk_widths_2_to_40_are_one_answer` - 1 passed /
  0 failed (209 s): every width 2..=40 folds the same 40-token prompt to the same last logits,
  bit for bit.
- **the determinism pin**: `the_same_prompt_twice_is_bit_identical` - 1 passed (28 s), every row.
- **the sequential pin**: `the_chunked_prefill_is_the_sequential_prefill` - 1 passed (43 s), the
  first greedy token equal on all five scored prompts.
- **the DM32 oracle**: `the_batch_gemm_over_the_pq2_chart_is_the_decode_gemv` - 1 passed (0.30 s).
- **the Bonsai device parity** on the official file and **the device fold parity**: 1 passed each.
- **the gpu-feature lib suite (release)**: **310 passed / 4 failed / 18 ignored**. Three are the
  pre-existing failures in untouched files (`serve::countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`,
  `serve::server::tests::llama3_and_chatml_render_their_own_framing_and_do_not_leak_into_each_other`,
  `serve::server::tests::nothink_prefix_is_the_qwen3_form_and_off_is_a_byte_identity`); the fourth,
  `serve::model::tiers_gguf_tests::gguf_tier_load_page_cache_is_bounded_by_one_layer_s_tier_bytes`,
  is a page-cache bound sensitive to the box's shared load and PASSED on re-run (1 passed, 1.27 s) -
  flaky, not in this diff. `serve::gpu::qwen4_device_tests::idx_topk_cut_timings` passed in this run.
- **the first-token agreement against the CPU as-stored reference** (the chunk, `--vs-cpu 6
  --limits 1,4,64`): 1 layer argmax agreement false (worst logit diff 0.497), 4 layers true
  (0.674), 64 layers false (5.093) - the one-pass int8 activation chart's distance from the exact
  CPU path, the same class the per-token rows record; the chunk adds nothing to it.
- **fmt** clean on the changed files; **clippy** `-D warnings -A clippy::too_many_arguments` on the
  peregrine lib: 0 diagnostics; **exposure** 0 (the diff and the commit messages scanned).

## The rows

Every row: greedy, one slot, a fresh state, MTP OFF (the Engine skips the MTP draft block; MTP on
is not served by this path, so there is no MTP-on row to report). VRAM is the process's
allocator peak / the card reading; RSS is the host high-water mark. The 3090 Ti host has one
desktop owner, the 3060 box is shared - its co-tenants are the box's other lanes (load average
40-60 through these runs), which is why its rows are marked noisy.

| host | path | prompt tok | prefill tok/s | TTFT s | decode tok/s | VRAM MiB | RSS HWM MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 3090 Ti | DeviceChain (fold on device) | 32 / 29 / 53 / 264 / 2062 | 11.7-12.2 | 2.4-4.3 / 22.1 / 190.5 | 9.7-12.1 | 6,796 | 1,519 |
| 3090 Ti | Engine (fold on device) | 32 / 29 / 53 / 2062 | 10.7-12.0 | 2.4-4.4 / 192.9 | 11.9-14.0 | 6,796 | 8,560 |
| 3090 Ti | Engine, item 688 record (before) | 32 / 29 / 53 / 525 / 2062 | 8.9-9.6 | 3.04-5.55 / 56.1 / 232.4 | 9.3-11.1 | 6,793 | 8,546 |
| 3090 Ti | Prism fork, item 688 record | the same PQ2_0 file | 1,838 | - | 93.33 | - | - |
| 3060 | DeviceChain, host fold arm | 32 / 29 / 53 | 6.7-7.3 | - | 6.8-7.3 | 6,707 | 1,559 |
| 3060 | DeviceChain, device fold arm | 32 / 29 / 53 | 8.5-9.5 | - | 8.8-9.4 | 6,708 | 1,562 |
| 3060 | Engine (fold on device) | 32 / 29 / 53 / 2062 | 5.4-7.5 | 3.9-7.2 / 384.3 | 4.6-8.7 | 6,707 | 8,586 |
| 3090 Ti | DeviceChain, chunk 32 | 32 / 29 / 53 / 264 / 2062 | 10.7-11.7 / 12.7 / 12.3 | 3.0-4.5 / 20.7 / 167.5 | 12.0-12.1 / 10.0 | 6,936 | 1,897 |
| 3090 Ti | Engine, chunk 32 | 32 / 29 / 53 / 264 / 2062 | 11.0-12.0 / 11.9 / 10.7 | - | 14.0 / 11.2 | 6,936 | 8,551 |
| 3060 | DeviceChain, chunk 32 | 32 / 29 / 53 / 264 / 2062 | 7.1 / 7.0 / 7.9 / 8.7 / 7.7 | 4.5 / 4.1 / 6.7 / 30.3 / 266.3 | 9.5 / 9.1 / 5.3 | 6,850 | 1,953 |
| 3060 | Engine, chunk 32 | 32 / 29 / 53 / 264 / 2062 | 7.1-7.3 / 7.0 / 5.5 | - | 8.7 / 8.0 / 4.7 | 6,850 | 8,586 |

The Prism row is the item 688 record's and is not re-run here (the binary is on that host; the
same record carries the Engine row that is the "before" column). The 3090 Ti artifact was
verified before the first load (sha256 `ededc9fc0a8a...`). The 3090 Ti processes exit 139 at
teardown after writing every row (apeiron's `Vk` has no `Drop`), the item 688 record's own
teardown behaviour. The as-stored target is not met: prefill 10.7-12.2 tok/s against Prism's
1,838 is a 150-170x gap, named in the section above.

## The measured gap

Item 688, the 3090 Ti, the Engine at omnigenous 88fa8afb on apeiron v0.4.2: decode 9.3-11.1 tok/s
against the Prism fork's 93.33 on the same PQ2_0 file; prefill 8.9 against 1,838. The limiters
named on item 523: the host fold at 46 percent of the step, gemv occupancy, token-at-a-time
prefill. The stage table of the current step is in the PR body (the `bonsai25_device --profile`
rows and the `[stage]` lines); the 46 percent is the sum of the `host fold` entries.

## The path as it is (file:line)

- `serving/peregrine/src/serve/model/bonsai/gpu.rs` `DeviceChain::step` - one token: per layer,
  `norm -> [host fold] -> quantize -> gemv` submitted as several command buffers per layer, the
  GDN recurrence and the attention read on the host between them; the fold is
  `Quant::push` -> `HadamardFold::fold_activation` (the CPU FWHT over the thread pool).
- `serving/peregrine/src/serve/generate.rs` - the prefill loop falls through to the per-token
  `advance_h` for `DecodeState::Bonsai` (`DecodeState::batches()` is false for it, `serve/mod.rs`),
  so prefill runs at decode speed. This is the token-at-a-time shape.
- `examples/prompt_stage_peaks.rs` refuses a hybrid stack by name (`c.hc > 0`), so the Engine
  instrument does not yet have a Bonsai arm.

## The design

### 1. The batch prefill over the PQ2_0 chart (the chunk dial)

apeiron's `gpu::simt::dp4a::gemv_dp4a_batch_module(m, k, local, carrier, bt)` is the batch-tiled
integer-dot GEMM: a weight word `W[c*M + r]` is loaded once and dotted against `bt` activation
columns, so the weight traffic falls by `bt` while the arithmetic is unchanged. It walks the
same W/XQ/XS/SX layout as the decode gemv. The ONE face that differs is `DM`:

- the batch kernel reads `DM[bb*M + r]` - one f16 pair `(d, lo)` per 32-block and row;
- the PQ2_0 chart stores `DM[g*ceil(M/2) + r/2]` - one f16 `d` per 128-group and two rows.

**Measured:** `the_batch_gemm_over_the_pq2_chart_is_the_decode_gemv` (gpu, ignored) runs
`chart::dm32`'s face through `gemv_dp4a_batch_module(m, k, local, Carrier::Q2, 1)` and the
as-stored `gemv_dp4a_pq2_module` on the same synthetic PQ2_0 tensor and activation chart, and the
per-row outputs agree to the asserted bound (`<= 1e-5` of the row scale). 1 passed, 0.35 s, under
the 3060 item lease, 2026-12-20T00:05Z. So the batch kernel with the `DM32` face IS the as-stored
kernel, not an approximation of it.

The batch kernel's epilogue is `acc += d*float(sum q*xq)*sx + lo*XS` (apeiron
`gpu/simt/dp4a.rs`, the block epilogue). With `lo = -d` it is exactly the PQ2_0 law
`d*(sum q*x) - d*(sum x)`, because the PQ2_0 decode kernel is the same expression summed over the
four 32-sub-blocks of a 128-group (`gemv_dp4a_pq2_module`'s own doc: the code sum scaled by each
sub-block's `sx`, less `d*(sum x)` with the true activation sums). So a `DM` scratch laid out as
`DM32[(4g + j)*M + r] = f16(d) | f16(-d) << 16` makes the batch kernel arithmetically the
as-stored kernel. The scratch is ONE projection at a time: `m*k/8` bytes, 11.1 MiB for the
largest projection on this file (`ffn_down` 17408x5120), built from the file's own scale words
before that projection's GEMM and reused after. Cached for every projection it would be 3.24 GiB
(the chart is 6.48 GiB), which is a 3090 Ti decision and not an 8 GB one; the per-projection
scratch is the 8 GB form. It is never a weight value and never a second copy of the chart.

The chunk: `C` rows at a time (the dial `SERVEFOLD_BONSAI_CHUNK`, `1..=CHUNK_MAX`, default 32).
For each layer, in row order:

1. per row: `norm` into the row window, fold (device, below), `quantize` into the row chart, then
   a copy of the three faces into the C-row chart at the row's stride;
2. one batch GEMM per projection over the C rows (qkv/gate, then the projection out, then the FFN
   gate/up and down);
3. per row, in order: the GDN recurrence (`conv`, `l2`, `gk`, `rule`, `gate_norm`) on the row's
   slice of the GEMM output, or the attention read; the carry advances exactly as C per-token
   steps would.

The partial-chunk tail is the same code at `C' = n % C` (the kernel pads to its batch tile, and a
zero activation row folds to zero, so the padded rows are discardable and never read back).

### 1a. The chunk graph over the dynamic offsets (apeiron PR 123) - implemented

The chunk's projections are the batch-tiled DP4A GEMM of section 1, and every per-row kernel
around them binds the C-row windows at its row's byte offset: Vulkan DYNAMIC storage-buffer
descriptors, whose byte offset is a `vkCmdBindDescriptorSets` argument. The SPIR-V is unchanged
(apeiron PR 123 touches no kernel body), the descriptor set is written once at load and rebound
per dispatch. The API (`nous::gpu::runtime`, the pre-split `apeiron::gpu::runtime` this branch
pins): `Gpu::pipeline_offset(spv, n_bindings)`, `Gpu::bind_ranges(&pipe, &[(&Buffer, u64)])`,
`Gpu::run_offsets(&[DispatchOffset { pipe, dset, groups, offsets }])`,
`Gpu::storage_offset_alignment()` (16 on the 3060; every offset below is a multiple).

The offsets this graph uses, per module (units BYTES, one per binding, in binding order; `r` the
row in the chunk, `m`/`k` the module shape, `blocks = k/32`):

| module | geometry | offsets |
|---|---|---|
| `gemv_dp4a_batch` | `(m/local, n/bt)` | W 0, XQ 0, OUT 0, DM32 0, XS 0, SX 0 - the C-row chart is column-major by construction: column `i` is at `i·k/4` words, exactly where the per-row quantizer writes it |
| `gemv_dp4a_pq2` (head) | `(vocab/local, 1)` | W 0, XQ i·k/4·4, OUT 0, DM 0, XS i·blocks·4, SX i·blocks·4 |
| `quantize_vec` | `(1, 1)` | X i·k·4, XQ i·k/4·4, SX i·k/32·4, XS i·k/32·4 |
| `fwht_fixed` | `(k/block, 1)` | X i·k·8, SIGNS 0, STATUS 0 |
| `f32_to_q32` | `(ceil(k/local), 1)` | X i·k·4, OUT i·k·8, STATUS 0 |
| `q32_to_f32` | `(ceil(k/local), 1)` | X i·k·8, OUT i·k·4 |
| `rmsnorm` / `rmsnorm_add_seg` | `(1, 1)` | every f32 face at its row's `i·k·4`, the gains at 0 |
| the GDN tail (`conv`, `l2`, `gk`, `rule`, `gn`) | as the decode step | the projection output at its row, the per-row scalars at `i·n_v_heads·4`, the carried state at 0 |
| `silu_mul` / `add_inplace` | as the decode step | every face at its row |

The order is LAYER-MAJOR over a super-chunk of 2,048 rows: every row of one layer, then the next
layer, `C` rows per batch GEMM (the dial). That order is what makes the batch `DM32` scratch
affordable: it is rebuilt once per projection per layer per super-chunk, not once per C-row
chunk, and one slot per projection of the layer (six for a GDN block, seven for attention) holds
them all. The residual stream of the super-chunk is `2,048·hidden·4` = 40 MiB, independent of the
prompt length; every other window is C rows. `DM32` is `chart::dm32` of the file's own scale
words (the stored `DM` face, 0.78 GiB of host words), uploaded per projection: never a weight
value, never a second chart.

The partial-chunk tail is the same code at `n = len % C`; the kernel pads to its batch tile
(`bt = 4`), and the chain ZEROES the padding rows of the activation windows before each fold, so
the padded chart columns are zeros, not the previous chunk's words (pinned by
`a_tail_batch_reads_only_its_own_columns`).

**The dial's semantics, stated.** `SERVEFOLD_CHUNKED_PREFILL=0` (unset) is NO CHUNKING: the
Engine takes the per-token `step` loop, unchanged. `1..=64` chunks at that width. The device fold
is this PR's default on every Bonsai step (chunked or not); the pre-PR HOST fold is still there
behind `SERVEFOLD_BONSAI_HOST_FOLD=1`, which is the way back and the A/B arm. `auto` is ZERO on
this path: the shared auto rule is sized for a `Model` and answers 1 with none in hand, which
would turn the chunk on at the worst width. There is no Bonsai auto rule yet - the rows lose at
256 tokens and win at 2K - so `auto` stays the sequential path until one is measured
(`serve::model::bonsai::chunk`).

### 1b. What the chunk measured

The dial is `SERVEFOLD_CHUNKED_PREFILL` (0 = the per-token path, unchanged); the DeviceChain rows
are `bonsai25_device --chunk N`, the Engine rows the same dial through `bonsai25_bench`. MTP is
off in both (the Engine skips the draft block), so there is no MTP-on row to report.

| host | arm | prefill tok/s (32/29/53/264/2062) | TTFT s (2,062) | decode tok/s (2,062) |
|---|---|---|---:|---:|
| 3090 Ti | DeviceChain, sequential | 11.6 / 12.0 / 12.1 / 12.0 / 11.2 | 183.6 | 10.6 |
| 3090 Ti | DeviceChain, chunk 32 | 10.7 / 10.9 / 11.7 / 12.7 / **12.3** | **167.5** | 10.0 |
| 3090 Ti | Engine, sequential | 11.0-12.1 / 11.9 / 10.7 | - | 11.2 |
| 3090 Ti | Engine, chunk 32 | 11.0-12.0 / 11.9 / 10.7 | - | 11.2 |
| 3060 | DeviceChain, sequential | 8.6 / 9.5 / 9.4 / 9.2 / 6.5 | 315.1 | 5.8 |
| 3060 | DeviceChain, chunk 32 | 7.1 / 7.0 / 7.9 / 8.7 / **7.7** | **266.3** | 5.3 |
| 3060 | Engine, sequential | 7.0-7.4 / 7.2 / 4.5 | - | 4.4 |
| 3060 | Engine, chunk 32 | 7.1-7.4 / 7.0 / **5.5** | - | 4.7 |
| 3090 Ti | Prism fork, item 688 record | 1,838 | - | 93.33 |

The chunk wins on the long prompt (+18 % on the 3060, +10 % on the 3090 Ti DeviceChain; +22 % on
the 3060 Engine) and loses on short ones (the `DM32` build is a fixed ~0.8 s per prompt, so a
32-token prompt pays it against 3.7 s of work). The 3090 Ti Engine 2K row is flat - there the
per-row seam, not the projection, is the limit.

The quality column is unchanged: the chunk's first greedy token is the sequential prefill's on
all five scored prompts (the pin), and the full greedy continuations of the arithmetic, format
and coding rows are identical id for id. The 3060's co-tenants are the box's other lanes (load
average 40-60 through these runs); the 3090 Ti host's single desktop owner. The artifact was
verified before every load (sha256 begins `ededc9fc`).

**The target is not met, and the mechanism is named.** Pre-registered: prefill within 3x of
Prism (>= 613 tok/s), decode within 2x (>= 46.7). Measured: prefill 12.3 (149x), decode 10.0
(9.3x) on the 3090 Ti. The mechanism, read off the kernel's own arithmetic
(`nous::gpu::simt::dp4a::gemv_dp4a_batch_module`): a weight word is loaded once and dotted against
`bt` activation columns, so the weight traffic falls by `bt` while the SUDOT count per column is
exactly the decode gemv's. The kernel therefore cannot be faster than its arithmetic per column
allows, and the measured chunk gain is what that bound leaves; the remaining step is the per-row
kernels (the fold, the GDN tail, the norms, the host attention read), which no batch kernel at
this pin covers. (An earlier draft quoted a `bt = 8` measurement; it had no committed receipt
and is withdrawn - the arithmetic reading above is the support.)

## 1c. The cooperative-matrix PQ2 GEMM (the new lever, item 717)

Item 717's kernel (apeiron PR 124 at `6c19edf3`, taken here by the LOCAL path override - the chain
consumes it by tag after `v0.5.0` or the next patch tag) is the PQ2_0 carrier through the
cooperative-matrix int8 GEMM: one spec face on the one `coopmat_gemm` kernel body, the 2-bit codes
widened in the kernel by the phase mask (the raw code, no table, no weight value), the file's
stored f16 `d` read from the 128-group's row-pair scale word, and `lo = -d` formed in the kernel -
`gemv_dp4a_pq2_module`'s law, the `-1` of `w = d·(q-1)` riding the `xs` stream. The s32
accumulator of each K32 MMA is the DP4A gemv's `Σ q·xq` bit for bit. Its API:
`nous::gpu::nn::coopmat_gemm_pq2_module(m, k)` (bytes: `coopmat_gemm_pq2_bytes`) and the grid
`coopmat_gemm_groups(m, tokens)`; the bindings are the chart GEMM's six - W, XQ, OUT, DM (the
STORED scale face), XS, SX - with OUT at `t·m + r` and the activation chart padded to `TILE_BN`
(64) token rows.

**The wiring** (`serve::model::bonsai::gpu`). `Chunk::batch_set` builds the cooperative-matrix
pipeline per `(m, k)` and binds the file's stored scale face where the DP4A batch bound the
`DM32` scratch. The dial is `SERVEFOLD_BONSAI_COOPMAT`: unset or `1` is the coopmat path, `0` the
DP4A batch over `DM32` - the fallback and the A/B arm. The fallback is the shape law
`coop_applies`: `m % 16 == 0`, `k % 128 == 0` (the stored 128-weight group) and `k % 64 == 0`
(the kernel's K32 stage). Every Bonsai projection is a PQ2_0 tensor of the file, so no Bonsai
projection falls back; a chart that did not meet the law would be served by the DP4A batch
unchanged. The chunk dial and its auto rule are untouched: `auto` is still 0 (the sequential
path); the coopmat dial chooses a projection kernel, not a width.

On the coopmat path the `DM32` scratch is not built (the loop skips a projection it serves): the
~0.8 s per-prompt expansion is gone and the stored scale face is the only DM read. The chart and
OUT padding is `TILE_BN` = 64 rows, so a chunk narrower than 64 runs the kernel once over a full
64-token tile and folds the padding rows too.

**The pin** (`the_coopmat_pq2_gemm_is_the_dp4a_batch`, gpu, ignored; receipt
`receipts/3060/coopmat-gemm-pin.log`): the same 64-token int8 activation chart and the same
synthetic PQ2_0 tensor through the coopmat PQ2 face and through the DP4A batch over
`chart::dm32` (the oracle). The INTEGER face is asserted bit for bit - with the activation's
scale face flattened (`sx = 1`, `xs = 0`) and the scale face at one, the epilogue is the s32
accumulator of each K32 MMA, exactly representable in f32 - and the f32 face over the real stored
scales is a bound: worst 4.77e-6 on the row scale 33.48 (1.4e-7 relative), the DM32 pin's
1e-5-of-scale class. 1 passed, 0.46 s, under the 3060 item lease.

**The rows** (greedy, MTP off; the receipts map below). DeviceChain is
`bonsai25_device --bench --repeat 1 --chunk N --ctx ...`, Engine is `bonsai25_bench ... as-stored
...` with `SERVEFOLD_CHUNKED_PREFILL=32`. The Engine runs each scored prompt TWICE (its receipt
holds two rows per prompt; the table quotes one of each pair), so a row is a quoted run, not the
only one; the dial is the only variable between the two arms.

| host | arm | prefill tok/s (32/29/53) | 264 | 2,062 | TTFT s (2,062) |
|---|---|---|---:|---:|---:|
| 3060 | DeviceChain chunk 32, coopmat | 8.3 / 8.6 / 8.3 | 8.4 | 7.5 | 273.6 |
| 3060 | DeviceChain chunk 32, DP4A | 7.1 / 7.2 / 8.0 | 8.6 | 7.7 | 267.7 |
| 3060 | Engine chunk 32, coopmat | 8.8 / 9.0 / 8.8 | - | 8.2 | - |
| 3060 | Engine chunk 32, DP4A | 7.0 / 6.9 / 6.8 | - | 6.4 | - |
| 3090 Ti | DeviceChain chunk 64, coopmat | 11.9 / 12.5 / 14.7 | - | 13.1 | 157.9 |
| 3090 Ti | DeviceChain chunk 64, DP4A | 10.3 / 10.7 / 11.8 | - | 12.4 | 166.4 |
| 3090 Ti | DeviceChain chunk 32, coopmat | 11.9 / 12.4 / 11.3 | 11.6 | 11.4 | 181.5 |
| 3090 Ti | DeviceChain chunk 32, DP4A | 10.5 / 10.7 / 11.7 | 12.8 | 12.5 | 164.6 |
| 3090 Ti | DeviceChain chunk 32, coopmat (second) | - | - | 11.3 | 181.7 |
| 3090 Ti | DeviceChain chunk 32, DP4A (second) | - | - | 12.3 | 167.2 |
| 3090 Ti | Engine chunk 32, coopmat | 11.5 / 12.4 / 12.0 | - | 12.0 | 172.2 |
| 3090 Ti | Engine chunk 32, DP4A | 10.5 / 10.7 / 10.6 | - | 10.3 | 199.4 |

The win is in the Engine rows and in the 64-wide chunk: +28 % on the 3060 Engine's 2K prefill
(6.4 -> 8.2) and +21 to +31 % across the six paired Engine short-prompt runs (arithmetic 7.1 ->
8.8 and 7.6 -> 9.2, format 6.9 -> 9.0 and 7.0 -> 9.2, coding 6.8 -> 8.8 and 7.0 -> 9.0), +5.6 % at
2K on the 3090 Ti DeviceChain at chunk 64 (12.4 -> 13.1). At
chunk 32 the DeviceChain 2K rows are within the box's noise on the 3060 and slightly worse on the
3090 Ti (the padding rows: a 32-row chunk runs a 64-token tile and folds twice the rows). The
mechanism, named: the projection GEMM is no longer the limiter. The step is the per-row kernels
(the fold is four dispatches a row a site, the GDN tail six, the host attention read) and the
64-token tile's waste at C < 64, which no projection kernel removes. The target stays unmet:
prefill 13.1 against Prism 1,838 (140x) and decode 10.1 against 93.33 (9.2x) on the 3090 Ti,
like-for-like on the one split `ededc9fc0a8a`.

**Counts of this round** (the 3060 box, 2026-12-20T10:00-11:41Z, under the item lease):

- the coopmat GEMM pin (`the_coopmat_pq2_gemm_is_the_dp4a_batch`): 1 passed / 0 failed.
- the chunk pins at the coopmat path: `the_chunk_widths_2_to_40_are_one_answer`,
  `the_same_prompt_twice_is_bit_identical`, `the_chunked_prefill_is_the_sequential_prefill`,
  `a_tail_batch_reads_only_its_own_columns` (with its coopmat arm), `zero_offset_is_the_static_bind`
  and `a_row_chunk_through_offsets_is_the_copied_chunk`: 6 passed / 0 failed (316.29 s).
- the super-chunk boundary pin (`the_super_chunk_boundary_is_the_sequential_prefill`, 2,056
  tokens): 1 passed / 0 failed (751.75 s, the box loaded).
- the counting pin on the serving path (`--features expand-count`,
  `the_serving_path_forms_no_f32_weights`: a chunked prefill plus one decode step): 1 passed /
  0 failed (19.24 s); 0 f32 expansions with the coopmat dial on and with it off.
- the Bonsai device parity and the device fold parity: 2 passed / 0 failed (2.16 s).
- the gpu-feature lib suite: **310 passed / 5 failed / 21 ignored**. The known list: the three
  pre-existing failures (`serve::countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`,
  `serve::server::tests::llama3_and_chatml_render_their_own_framing_and_do_not_leak_into_each_other`,
  `serve::server::tests::nothink_prefix_is_the_qwen3_form_and_off_is_a_byte_identity`), plus
  `serve::gpu::qwen4_device_tests::idx_topk_cut_timings` (a GPU timing assertion that passed in
  earlier runs) and
  `serve::model::tiers_gguf_tests::gguf_tier_load_page_cache_is_bounded_by_one_layer_s_tier_bytes`
  (a page-cache bound, both flaky under the box's shared load and neither in this diff).
- fmt: the touched file is clean (the package carries the base's pre-existing diffs in
  `hybrid.rs` and `model/mod.rs`); clippy `-D warnings -A clippy::too_many_arguments` on the
  peregrine lib: 0 diagnostics; exposure 0 at this head (the earlier pushed commit carried an
  absolute host path in a hold script; it is fixed in the files and the residue in the history is
  named in the PR body).

### 1d. The fold and the GDN tail as batch dispatches (item 720)

The fold's three kernels are dispatched once over the whole C-row window instead of once a row
(the neural stack's `FoldBatch`): the two conversions at the window's length and the rotation
with the row's sign vector tiled over the window. The GDN tail's token-parallel kernels have their
row-batched forms too: the conv (into its own output window, the state alternating between two
buffers), the two L2 norms, the gate scalars and the gated norm are six dispatches a chunk
instead of six a row, and the delta rule is one dispatch whose workgroup walks the rows in order.
`SERVEFOLD_BONSAI_ROW_FOLD=1` and `SERVEFOLD_BONSAI_ROW_TAIL=1` force the per-row forms (the A/B
arms), captured at load.

Pins on the 3090 Ti under the host lease [real ededc9fc0a8a]: `the_batch_fold_is_the_per_row_list`
and `the_row_tail_is_the_per_row_tail` - the same chunked prefill both ways, every logits row bit
identical - 1 passed each; `the_chunk_widths_2_to_40_are_one_answer` 1 passed in 158.37 s (248.92 s
with the per-row tail, so the batch forms are 1.6x on that sweep). The tail over one 32-row
prefill: 2.30 s with the six-a-chunk form against 4.63 s with the six-a-row form.

The rows at this head are unchanged at 2K (the 3090 Ti chunk 32: 11.3 tok/s, TTFT 182.1 s; chunk
64: 13.1, 157.2) - the fold and the tail were not the 2K limiter. The mechanism: the host
attention read grows with the context and dominates it. The device read is REFUSED by name (its
driver `exp` is not libm's, so it is bounded, not bit-identical), so it stays on the host; a
pinned software `exp` on both sides is a chain decision for later.

The coopmat GEMM's 64-token tile is not tailed here: `TOK` is a per-token-count specialization
constant and the projection descriptor sets are bound at load, so wiring it needs a per-call
pipeline table - not in this round.

### 1e. The attention read's host twin (item 723, step a)

`host_attention` now performs the three operations the item 723 shape names, so it is the device
read's twin: the score dot fused (`mul_add` in f64), the exponential the pinned software
`exp_pinned` on the f32 difference, and the output accumulate fused; the crate is built with
`+fma` on both sides. The reason is measured on the device: NVIDIA's shader compiler contracts a
product feeding a sum into an FMA despite `NoContraction`, so a separately rounded sum cannot be
reproduced there, while an explicit fused multiply-add has one IEEE-defined result on both sides.
The device read is wired: the f32 K/V carrier is allocated at load for the configured context
window in the kernel's position-major layout, one descriptor set a layer with the params word
holding `n` (one pipeline serves a growing context); every prefill chunk row and decode step
appends its K and V row to it while the host vectors stay the mirror; a position past the window
is refused by name, and the carrier is in the Engine's fit check (`kv_carrier_bytes` beside the
chart and chunk windows). `SERVEFOLD_BONSAI_DEV_ATTN=0` is the host-twin A/B arm, captured at
load. The pin `the_device_attention_read_is_the_host_read` runs the same chunked prefill both
ways and asserts every logits row bit-identical: 1 passed in 13.94 s on the 3090 Ti under the
host lease [real ededc9fc0a8a]. What the item 579 KV tier contributes: the dial-as-a-cell
discipline and the per-position plane accounting; its resident-share pool does not fit this f32
carrier.

### 1f. The measuring pass at the stacked head: the device read against the host twin

The measured code head is `8098ce1f` (`yokoszn/item709-coopmat`, PR 115, stacked on the item 710 migration).
Both hosts, one artifact [real ededc9fc0a8a] (sha256 verified before every load). The local apeiron
override is the item 723 shape merged with item 720's (PR 132 head `ab69de5d` plus PR 128 head
`79934414`), uncommitted and never shipped; item 723 is now apeiron main `cb4df1e6`, byte-identical
for the item's sources, so the merge stays as measured. The dials: `SERVEFOLD_BONSAI_DEV_ATTN=1` is
the device read (the default), `=0` the host twin; `SERVEFOLD_CHUNKED_PREFILL` the chunk width;
`DEC_PDL=0` on both hosts (the pre-PDL chain), so the two hosts are one dial. MTP is off (the Engine
skips the draft block), so there is no MTP-on row.

**The gpu-feature lib suite, once a host, at this head.**

- **3060 box** (under the item lease, 05:34:55-05:38:18Z): **310 passed / 5 failed / 24 ignored**.
  The five: the three pre-existing (`countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically`,
  `server::tests::llama3_and_chatml_render_their_own_framing_and_do_not_leak_into_each_other`,
  `server::tests::nothink_prefix_is_the_qwen3_form_and_off_is_a_byte_identity`),
  `gpu::qwen4_device_tests::idx_topk_cut_timings` (a GPU timing assertion, flaky under the box's
  shared load) and `model::tiers_gguf_tests::gguf_tier_load_page_cache_is_bounded_by_one_layer_s_tier_bytes`
  (a page-cache bound, flaky). None is in a file this change touches.
- **3090 Ti host** (under the host lease, 05:45:42-06:01:25Z): **305 passed / 10 failed / 24 ignored**,
  the same 305/10/24 as the suite receipt at the branch's earlier head. The ten: the three
  pre-existing; `model::qwen4_load_tests::qwen35_dir_first_token_unchanged` (that checkpoint is not
  on this host - an environment, not the code); and six device/tier tests that abort on
  `tiers.rs:295 tier traffic row 0 has 4 entries, want 2` after `IQ4_NL gather table ... open
  violation 3` - the host's tier fixture, the same class the earlier receipt carries.

**fmt / clippy / exposure.** `rustfmt --edition 2021 --check` on the two touched files
(`serve/engine.rs`, `serve/model/bonsai/gpu.rs`): clean. `cargo clippy -D warnings -A
clippy::too_many_arguments` on the peregrine lib: 0 diagnostics. Exposure: no host, login, address
or path in the committed receipts (elided `<checkpoint>`, `<target>`, `<models>`, `<tmp>`), the
diff or the commit messages.

**The rows** (greedy, one slot, a fresh state, MTP off; DeviceChain is `bonsai25_device --bench
--repeat 1 --chunk N --ctx 256,2048 --n 32`, Engine is `bonsai25_bench ... as-stored 2048 32 4096`
with the matching chunk dial; the Engine runs each scored prompt twice and the table quotes one of
each pair). `prefill` is tok/s at 32/29/53/264 tokens, then the 2,062-token prompt; `TTFT` and
`decode` are that 2K row.

| host | arm | chunk | the read | prefill tok/s (32/29/53/264) | 2K prefill | 2K TTFT s | 2K decode | VRAM MiB | RSS HWM MiB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 3090 Ti | DeviceChain | 32 | host twin | 13.0/13.6/12.4/12.7 | 12.5 | 164.5 | 5.7 | 6,935 | - |
| 3090 Ti | DeviceChain | 32 | device | 13.2/13.6/12.3/12.6 | 11.4 | 181.1 | 5.7 | 7,466 | - |
| 3090 Ti | DeviceChain | 64 | host twin | 13.4/13.7/15.9/14.4 | 13.9 | 147.6 | 5.6 | 6,935 | - |
| 3090 Ti | DeviceChain | 64 | device | 13.0/13.6/15.7/14.1 | 12.7 | 162.7 | 5.8 | 7,466 | - |
| 3090 Ti | Engine | 32 | host twin | 13.0/13.7/13.3 | 13.3 | 155.5 | 6.6 | - | 8,546.6 |
| 3090 Ti | Engine | 32 | device | 12.5/13.4/13.1 | 11.9 | 173.5 | 6.6 | - | 8,548.1 |
| 3090 Ti | Engine | 64 | host twin | 12.4/13.5/15.7 | **15.3** | **135.2** | 6.8 | - | 8,544.9 |
| 3090 Ti | Engine | 64 | device | 13.0/13.6/15.8 | 13.6 | 151.2 | 6.6 | - | 8,545.3 |
| 3060 | DeviceChain | 32 | host twin | 8.9/9.0/8.1/7.5 | 5.5 | 377 | 3.9 | 6,847 | - |
| 3060 | DeviceChain | 32 | device | 8.8/10.4/9.9/9.0 | 7.5 | 276 | 3.9 | 7,378 | - |
| 3060 | DeviceChain | 64 | host twin | 9.3/9.2/11.1/11.0 | 9.6 | 215 | 4.0 | 6,847 | - |
| 3060 | DeviceChain | 64 | device | 9.1/8.4/10.3/9.3 | 6.8 | 301 | 2.5 | 7,378 | - |
| 3060 | Engine | 32 | host twin | 8.8/9.1/9.1 | 6.4 | 322.4 | 2.8 | - | 8,586.8 |
| 3060 | Engine | 32 | device | 8.9/9.0/9.0 | 8.0 | 257.2 | 4.7 | - | 8,587.2 |
| 3060 | Engine | 64 | host twin | 9.8/9.3/11.0 | 5.9 | 348.0 | 2.9 | - | 8,587.2 |
| 3060 | Engine | 64 | device | 9.8/9.7/11.3 | 8.6 | 239.7 | 3.5 | - | 8,586.8 |
| 3090 Ti | Prism fork, the item 688 record (not re-run here) | - | - | - | **1,838** | - | **93.33** | - | - |

The receipts: `3060/{dev,engine}-chunk{32,64}-attn{1,0}-20261221T053832Z.jsonl` and
`3090ti/{dev,engine}-chunk{32,64}-attn{1,0}-20261221T{054539Z,060207Z}.jsonl` (the README maps
them). The 3090 Ti runs exit 139 at teardown after writing every row (apeiron's `Vk` has no
`Drop`), the item 688 record's own behaviour; every receipt holds all its rows. The f32 K/V
carrier is the VRAM delta: +531 MiB at the 4,096-token cap on both hosts (7,466 against 6,935 on
the 3090 Ti, 7,378 against 6,847 on the 3060). The 3060 box's co-tenants are the box's other
lanes; its rows are the noisy ones.

**The read's A/B, read honestly.** At 2K the device read is not a win on these rows: on the 3090 Ti
it is slower in all four pairs (Engine 173.5 against 155.5 s at chunk 32, 151.2 against 135.2 at 64;
DeviceChain 181.1 against 164.5, 162.7 against 147.6), and on the 3060 it wins three of four with
the box loaded. The A/B is one run a dial, the device arm first, so a page-cache or thermal order
effect is not excluded - and the box's opposite sign is the evidence that the difference is inside
the spread. What the dial does NOT change is any token (below).

**The stage table before and after the read moved** (`--profile --chunk 32`, one step, the short
context of the profile's first scored prompt).

| host | the read | device us/step | host us/step | host share | dispatches | submits | wall ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 3090 Ti | host twin | 134,340.6 | 12,890.7 | 8.76 % | 1,767 | 322 | 207.7 |
| 3090 Ti | device read | 134,757.4 | 12,403.5 | 8.43 % | 1,767 | 322 | 206.3 |
| 3060 | host twin | 124,780.7 | 20,529.8 | 14.13 % | 1,767 | 322 | 237.0 |
| 3060 | device read | 126,882.5 | 22,212.4 | 14.90 % | 1,767 | 322 | 248.6 |

The top stages are the same in every column (3090 Ti, device read): `gdn conv+silu` 74,551.3 us
(55.3 %), `gemv (DP4A Q2 chart)` 40,777.7 (30.3 %), `gdn delta rule` 3,488.8 (2.6 %), `quantize`
3,290.1 (2.4 %), `gdn gated norm` 2,807.8 (2.1 %), the three fold kernels 1,684.5 + 1,343.5 +
1,003.5 (3.0 %). The read's own move is 487 us of host time on the 3090 Ti and -1,683 us on the
3060 (it cost there): both inside the step's spread, and the profile's context is short, so the
read's growth with the context is not in this table - the rows are where it shows.

**The quality column.** Every greedy continuation is identical across the dial on both hosts,
both chunks and both arms (the `out_ids` of all 5 DeviceChain rows and all 4 Engine rows per
receipt, compared file to file: 8 pairs, all equal). The first-token agreement against the CPU
as-stored reference (`--vs-cpu 6 --limits 1,4,64`) is the same three numbers in all four runs (2
hosts x 2 dials): 1 layer argmax disagrees (worst logit diff 0.4968), 4 layers all agree (0.6761),
64 layers disagrees (5.1409) - the one-pass int8 activation chart's distance from the exact CPU
path, unchanged by the read's dial or the host.

**The target: not met.** Pre-registered: prefill within 3x of Prism (>= 613 tok/s) and decode
within 2x (>= 46.7). Measured (the quiet host, 3090 Ti): prefill 15.3 (40x short), decode 6.8 (6.9x
short); on the 3060's best row, 8.6 decode. The mechanism is the stage table: the step is 85-91 %
device time in the GDN tail and the projection gemv, and the host's share is 8.4-14.9 % - the
attention read is a fraction of the host share, so moving it to the device cannot move the
step's rate by the factor the target needs. The remaining levers are the per-row GDN tail
(55.3 % of the device time) and the gemv's occupancy, not the read.

### 1g. The GDN tail's chunk form - measured, then dropped at the v0.5.0 tag

The chunk path's GDN recurrence ran apeiron's `delta_chunk_module` on the device as an opt-in
arm (apeiron PR 142, the item 748 kernel), and the dial `SERVEFOLD_BONSAI_GDN_CHUNKED` carried
four arms: `0` the device per-token rule (the default), `1` the device chunk, `2` the host chunk
form (`delta_head_chunk`), `3` the host per-token rule (the oracle).

**The measurement's verdict (2026-12-21/22, the 3090 Ti, the records that remain)**: the device
chunk was bit-identical to the host chunk form on the chain's own rows, and it was slower on
every row: item 748's lever was measured against the HOST per-token rule, while the chain's
device per-token rule is already cheap - the whole tail is about 3.4 ms for the 48 layers in the
dial-0 stage table (`3090ti/prof-gdn0-20261221T235056Z.jsonl`). The decode rate also fell with the
dial on: the tail's state and stage buffers become host-visible when the dial is non-zero, and the
per-token decode kernel then reads its state over the PCIe window. So the default stayed the
device per-token rule and the chunk form was the opt-in arm.

**Dropped at the v0.5.0 rebase (2026-12-24)**: apeiron PR 142 is open and not in the tag, and the
owner leans not to use the form (item 748). The branch forward removes the device chunk form (its
per-head Q32.32 carrier and its kernel wiring), the host ChunkAffine arm and the host WY/UT chunk
arm, the two pins of those arms, the `bonsai25_gdn_quality` example, and their receipts (the
`gdn-chunked/` directory, the dial-1 rows and profiles, the dial-1 pin log). Kept: the device
per-token rule (dial `0`, the default) with the dial-zero fix, the host per-token rule (dial `3`,
the A/B oracle: `delta_head_chunk` at one row, exact against `delta_head_step_ref`), the item 720
row-batched tail and its pins, and the dial-0 records below. The dial refuses `1` and `2` by name
at the load.

**The dial-zero defect and its fix (the record kept)**: the first bad commit was the chain commit
`9fca0698` - the gated-norm rows dispatch moved inside the non-zero-dial branch, so the default
arm lost it and the continuation collapsed to one repeated token; the pin
`the_dial_zero_continuation_is_the_recorded_one` is RED at `665df33e` and GREEN at the fix
`5ff1a6ea` (`bisect-dial0/fix/`). The dial-0 rows at the fix head on the 3090 Ti (DeviceChain,
chunk 32): prefill 13.2/13.7/12.4/12.6 tok/s at 32/29/53/264, the 2K prefill 11.4 tok/s, TTFT
181.49 s, decode 5.7 tok/s [real ededc9fc0a8a] (`bisect-dial0/fix/rows-gdn0-fix.jsonl`); the
dial-0 stage table: device total 133,468.2 us a step, host 11,667.6 us, 1,767 dispatches, wall
201.9 ms (`bisect-dial0/fix/prof-gdn0-fix.jsonl`). The reading for the next lever: the chain's
per-token GDN rule is already cheap on the device; the tail's share is the surrounding small
kernels and the host-visible state round trips - fusion and device-local state (item 773), not
the chunk form.

### 2. The fold on device

The pinned apeiron carries the three kernels the device fold needs: `fwht_fixed_module` (the
exact integer rotation on i64 words), and the Q32.32 glue `f32_to_q32_module` /
`q32_to_f32_module`. The host fold is `to_fixed -> fwht_fixed(signs, block) -> from_fixed`; the
device form is the same conversion, the same integer kernel and the same readout, so it is
BIT-IDENTICAL to the host fold by construction (the device f32->Q32.32 is round-half-away, the
host `to_fixed` is `f64.round()` - the same rule). The activation stays the frame; the signs are
the fold's own per-width vector. The grouped `ssm_out` gather in front of the rotation stays a
host permutation for now (it needs a gather kernel), so that one site is the fallback-only seam.

### 3. Placement per stage per row

| stage | today | after |
|---|---|---|
| norm 1 / norm 2 | device (per row) | device (per row) |
| fold | HOST (per row) | device (per row: f32->q32, fwht, q32->f32) |
| activation chart | device (per row) | device (per row, copied into the C-row chart) |
| projection | device gemv (per row) | device batch GEMM (per chunk) |
| GDN recurrence | device (per row) | device (per row, on the GEMM output) |
| attention read | host (per row) | host (per row) |
| ssm_beta/alpha | host (per row) | host (per row) |

### 4. The as-stored guarantee

No stage forms `(q-1)*d`. The codes are the file's; `d` is the file's f16, read as a scale. The
`DM32` scratch is a permutation of the file's scale words with `-d` formed in the kernel's own
epilogue, which is what the decode kernel already does. The controls: the first token against
the CPU as-stored reference, the greedy continuation over the scored prompts, the same prompt
twice for determinism, and the chunk widths 2..=40 on the PQ2_0 fixture path.
