# ZAYA1-8B Q4, native, in Omnigenous — runbook and measured state

Orca item 523 (owner correction e13665). Heavy work runs only on the item's authorized benchmark
host, one job at a time under `scripts/item523-lease.sh`. The host's name, its addresses and the
item's private directories are recorded in the item's private receipts, not here.

## What is implemented (this branch)

| piece | where | reuses |
|---|---|---|
| the `ZayaForCausalLM` graph at the serving layer | `src/serve/model/zaya/forward.rs` | — |
| the Q4 chart at block level (pack / dequant / CPU row face) | `zaya/chart.rs` | `pack_proj_for`'s exact encoding, `row_chart_of`'s repack |
| CPU projections | `forward.rs::CpuExec` | `cpu_matvec_f32` / `cpu_matmat_f32` (apeiron `chart_native`, AVX2 row kernels) |
| device projections (feature `gpu`) | `zaya/gpu.rs` | modelfold Vulkan runtime: `gemv_dp4a`, `gemv_dp4a_batch`, `quantize_vec`, `quantize_batch` — no new kernel |
| the packed container + typed manifest | `zaya/mod.rs` | serde / memmap2 (workspace-pinned) |
| the streaming converter | `zaya/convert.rs` | own incremental SHA-256 (checked against apeiron's) |
| native chat template + scored prompts + length fixtures | `zaya/template.rs` | modelfold `Tokenizer::from_file` (Gemma-3 shape) |
| greedy generation with prefill/decode/TTFT/first-visible timing | `zaya/generate.rs` | — |
| CLI | `examples/zaya1.rs` | — |

Weights: every matrix ≥ 0.5 M parameters is the Omnigenous `Carrier::Q4` chart (per-32 asymmetric
affine, f16 `(d, lo)`, 5.0 bits/weight): fused `q|k|v_cur|v_del`, `o_proj`, router `down_proj`, all
16 experts' `gate_up` and `down` per layer, and the tied embedding/lm head. Everything else is f32
widened from the checkpoint's BF16 and is disclosed as such: norms, residual scales, the depthwise
and grouped conv taps, biases, `qk_norm.temp`, the router MLP (`norm`, `fc1`, `fc2`, `out_proj`),
`balancing_biases`, `router_states_scale`, input scale/bias. Activations are int8 per 32-block on
both backends (the kernels' own contract).

## Container `*.zq4`

Header `ZQ4ZAYA1`, version 1, a 4 MiB manifest room (JSON + its sha256 in the header), then
256-aligned blobs. The manifest names the base (`Zyphra/ZAYA1-8B@67d34da515b30409ee8daa67c3605c4402d03f6f`,
four shards with bytes + sha256), the converter and the apeiron/modelfold revisions, the config,
every tensor (kind, shape, offsets, source checkpoint tensors, layout note, blob hashes, layout
check), and the totals. The loader refuses any other base, format, or geometry.

## The one hard shared lease

`scripts/item523-lease.sh <job-id> -- <command>` takes the item's one lock exclusively, records a
JSON job record under `$ITEM523_WORK/zaya-native/jobs/`, admits on MemAvailable / root / (device
jobs) free VRAM, pins the job to a CPU set with `nice` and a wall clock, samples the floor every
5 s, and on a breach stops only that job's process group. (An address-space rlimit was tried and
removed: `prlimit --as=64GiB bash -c "echo"` segfaults bash 5.2 on the benchmark host.) The
convert, build and bench runners honour it; every host path they use comes from the environment
(`ITEM523_WORK`, `ITEM523_SOURCE`, `ITEM523_BIN`, `ITEM523_TARGET`, `ITEM523_RUN`,
`ITEM523_DURABLE`, `ITEM523_EXTRA_LOCK`) — nothing in the checkout assumes a layout outside it.

| job-id | admission / floor (MiB) | cores | nice | wall | extra |
|---|---|---|---|---|---|
| `build` | 12000 / 8000 | 0-5 | 10 | 45 m | — |
| `convert-shard` | 11500 / 8000 | 0-5 | 10 | 30 m | — |
| `selftest-cpu` | 13500 / 7500 | 0-7 | 5 | 20 m | — |
| `selftest-gpu` | 9500 / 7500 | 0-7 | 5 | 20 m | VRAM free ≥ artifact + 656 |
| `bench-cpu` | 13500 / 7500 | 0-7 | 5 | 60 m | — |
| `bench-gpu` | 9500 / 7500 | 0-7 | 5 | 60 m | VRAM free ≥ artifact + 656 |

The RAM figures follow from the artifact's residency: the packed file is ~5.05 GiB wherever it is
mapped, the CPU row face is a second ~5.05 GiB (so `*-cpu` jobs need 7,500 + 5,050 + headroom), the
device face is not (so `*-gpu` jobs need only the file plus headroom). A GPU load is refused unless
free VRAM covers the 5,268 MiB of charts plus the 256 MiB staging window plus 400 MiB of margin.

## Order of work

1. `build` (the example with the `gpu` feature, the lib-test binary, the unit controls).
2. `convert-shard` ×4 through `scripts/item523-zaya-convert.sh` (streaming: the two shards on disk
   via `cat`, the other two from the pinned URL), then `finish`, `verify`, `info`; `sha256sum` of
   the artifact.
3. `selftest-cpu` (cache control on the real weights, writes the reference), `selftest-gpu --ref`
   (device vs the saved reference: hidden, logits, top-5, one decode step, per-layer trace, and —
   with `ZAYA_GEMV_AUDIT=1` — every device projection re-computed on the CPU row kernels).
4. `bench-gpu`, then `bench-cpu`: 3 repeats × {arithmetic, format, coding} + {~256, ~2K} with the
   arithmetic question, 128-token cap, greedy, thinking off; samplers for VRAM/temperature and
   MemAvailable; receipts under `$ITEM523_WORK/zaya-native/`.

## Measured (RTX 3060 8 GiB idle at 1 MiB used, driver 580.196.07, 2026-12-14 03:15–03:26Z)

Artifact: `zaya1-8B-67d34da5…-q4.zq4`, 5,595,688,192 bytes, sha256
`00647f3c88cbbe5c9d06a7ee41270c615731f474f75f957c672fde1c981a3deb`, built by the streaming
converter from the four pinned shards (each streamed, each sha256 verified before commit); 2,363
tensors, 1,401 Q4 charts at 5.0 bits/weight (8,820,883,456 params), 19,606,008 f32 params; every
chart layout-checked on every row (max abs err 0.179, max rel_rms 0.114; 1,414,982 dead blocks kept
on the f16 subnormal step).

Unit controls: 8/8 — the pack is the existing packer's pack bit for bit; the layout bound;
erf/gelu/dot; the streaming SHA-256 against apeiron's; the forward against an f64 transcription of
the reference semantics (rel RMS 1.9e-4); prefill against token-at-a-time and mixed-chunk
streaming (bit-identical); the dead-block pack; the native template + tokenizer against the
reference tokenizer (38 and 35 prompt tokens, ids identical).

Greedy, one slot, thinking off, fresh cache per request, 3 repeats, 128-token cap:

| fixture (post-template prompt) | GPU decode tok/s | GPU TTFT / first visible | CPU decode tok/s | CPU TTFT / first visible |
|---|---|---|---|---|
| arithmetic (38 tok) | 38.4 / 37.9 / 37.7 (17 out, EOS) | 624 / 475 / 546 ms — 650 / 500 / 574 | 31.2 / 29.6 / 31.7 (27 out, EOS) | 495 / 431 / 503 — 532 / 463 / 533 |
| format (35 tok) | 33.7 / 36.0 / 35.2 (44 out, EOS) | 438 / 437 / 437 — 464 / 462 / 465 | 29.6 / 28.7 / 28.8 (128, no EOS) | 438 / 458 / 404 — 468 / 492 / 437 |
| coding (61 tok) | 35.7 / 33.5 / 35.2 (98 out, EOS) | 659 / 626 / 646 — 687 / 652 / 675 | 28.5 / 28.5 / 28.3 (128, no EOS) | 731 / 699 / 704 — 767 / 730 / 735 |
| ~256 (256 tok) | 29.2 / 31.2 / 30.3 (128, no EOS) | 2296 / 2333 / 2272 — 2322 / 2363 / 2307 | 28.4 / 28.7 / 29.0 (128) | 2785 / 2882 / 2938 — 2821 / 2915 / 2971 |
| ~2K (2048 tok) | 19.4 / 18.8 / 22.9 (38 out, EOS) | 32756 / 32988 / 32095 — 32862 / 33086 / 32135 | 21.7 / 20.6 / 19.4 (8 out, EOS) | 30713 / 30550 / 30776 — 30766 / 30600 / 30824 |

Prefill (whole prompt, lm head of the last position included): GPU 62.5 tok/s at 2K, 111.5 at 256,
70–94 on the scored prompts; CPU 66.7 at 2K, 88.8 at 256, 77–87 scored. Both backends clear the
owner's >8 decode tok/s target at every length (GPU 18.8–38.4, CPU 19.4–31.7).

Residency: GPU — 1,401 charts uploaded in 2.8 s, 5,257.7 MiB on device, peak VRAM used 5,400 MiB,
min free 2,441 MiB (1 s sampler), max 62 °C, max 52 W, throttle reasons only idle/none; host RSS
HWM 6.17 GiB of which ~5.2 GiB is the page-cache mapping of the artifact; min MemAvailable during
the run 60,903 MiB; root 43,647 MiB free throughout. CPU — row charts 5.05 GiB beside the file,
RSS HWM 10.4 GiB, min MemAvailable 60,350 MiB.

Strict output (a single JSON object equal to the expected one): **0/9 on each backend.** The
values are right where it matters — arithmetic gives `{"answer": 42}` then repeats it in fences
(both backends); coding gives the correct `def add(a, b)` with a docstring inside a ```` ```json ````
fence (both); format on CPU gives `{"answer": "CBA"}` then prose, on GPU a list of permutations
instead — a wrong answer on that backend. The BF16 reference smoke had the same failure class
(arrays, strict 0/2). The base model does not stop at one object under this prompt; nothing was
changed to make it pass.

Controls on the real weights: CPU cache control bit-exact (whole prefill vs token-at-a-time vs
mixed chunks: max |Δ| 0.0, the same argmax each way); device self-consistency bit-exact (the
38-token prompt prefilled as one batch vs token-at-a-time: rel 0.0); per-projection device-vs-CPU
on random activations rel 1e-5–1.5e-5 for every matrix kind; in situ (`ZAYA_GEMV_AUDIT=1`, 15,868
projections of the real forward) every call within rel 1.3e-3, 27 above 3e-4. Those rare one-LSB
activation-code differences (the device multiplies by 1/127 where the CPU divides by 127) flip
near-tied top-1 routing decisions: the per-layer trace is identical after the embeddings (0.0),
1.4e-3 after layer 0, 2.1e-2 after layer 1, ~0.13 from layer 22 on. That is greedy top-1 MoE
sensitivity, not a device fault; it is why the GPU and CPU trajectories (and the format answer)
differ.

Limiters: decode is bound by host↔device round trips — 5 per layer (qkvd, o, router, expert
gate_up, expert down) = 200 per token at ~0.1 ms plus the host conv/attention/router glue; the
2048-token rows add host attention over 2K keys (step median 43–50 ms vs 25–29 ms short-context).
Prefill is bound by per-expert round trips: up to 16 experts × 2 per layer per 128-token chunk,
~22,000 round trips for 2K tokens, hence the 32 s TTFT. Both are structural to the
host-orchestrated seam (device weights, host graph), not to the kernels or the Q4 format.

Receipts: `$ITEM523_WORK/zaya-native/` (the bench JSONL rows, samplers, host facts, self-test
lines, `zaya-native-summary.json`, `jobs/*.json`), copied to a durable volume when
`ITEM523_DURABLE` is set; the conversion log is `$ITEM523_RUN/convert.log`. The private receipt
paths are recorded on the item.

## Dependency-migration row (recorded, not re-pinned here)

`iotadb` at rev `9ecdbfcb…`, which the workspace `.cargo/config.toml` patches in for bedrock's
renamed `memoryfold`/`sangdb`, cannot be fetched from a clean checkout any more (`upload-pack:
not our ref` after the upstream history rewrite); it resolves only out of a cargo git cache that
predates the rewrite. A container build works only with that cache carried in. The patch is unused
in peregrine's own crate graph (cargo says so on every build), so it bites a full-workspace
resolution, not the `zaya1` example or its tests.

## Open checks

- The strict single-object JSON score is 0/9 on both backends (base-model behaviour; values right).
- Prefill at 2K is 32 s TTFT on both backends (per-expert round trips); not optimized in this slice.
- Device and CPU trajectories differ through top-1 routing sensitivity (1e-3 in-situ projection
  differences); the CPU path is the one checked against the f64 reference transcription.
- The OpenAI-compatible server (`serve::server`) is bound to `Engine::load` → `Model`/`CpuState`
  and has no ZAYA arm; serving this artifact needs an additive arm — see the serve slice.
