# ZAYA1-8B Q4, native, in Omnigenous — runbook and state

Operately `benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y` (Orca item 523, owner correction
e13665). Heavy work only on the authorized fallback (VM 100, `ctown-admin@10.0.63.10`), one job at
a time under `scripts/item523-lease.sh`. Private: nothing here is pushed or merged.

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
256-aligned blobs. The manifest names the base (`Zyphra/ZAYA1-8B@67d34da515b3…`, four shards with
bytes + sha256), the converter and the apeiron/modelfold revisions, the config, every tensor
(kind, shape, offsets, source checkpoint tensors, layout note, blob hashes, layout check), and the
totals. The loader refuses any other base, format, or geometry.

## Measured (VM 100, RTX 3060 8 GiB idle at 1 MiB used, driver 580.196.07, 2026-12-14 03:15–03:26Z)

Artifact: `zaya1-8B-67d34da5…-q4.zq4`, 5,595,688,192 bytes, sha256
`00647f3c88cbbe5c9d06a7ee41270c615731f474f75f957c672fde1c981a3deb`, built by the streaming converter at 80ac6a58 from the four pinned shards (each
streamed, each sha256 verified before commit); 2,363 tensors, 1,401 Q4 charts at 5.0 bits/weight
(8,820,883,456 params), 19,606,008 f32 params (norms, residual scales, conv taps, biases, the router
MLP, temperatures, balancing biases); every chart layout-checked on every row (max abs err 0.179,
max rel_rms 0.114; 1,414,982 dead blocks kept on the f16 subnormal step).

Unit controls at the final SHA: 8/8 — the pack is the existing packer's pack bit for bit; the
layout bound; erf/gelu/dot; the streaming SHA-256 against apeiron's; the forward against an f64
transcription of the reference semantics (rel RMS 1.9e-4); prefill against token-at-a-time and
mixed-chunk streaming (bit-identical); the dead-block pack; the native template + tokenizer against
the reference tokenizer (38 and 35 prompt tokens, ids identical).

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
min free 2,441 MiB (sampler, 1 s), max 62 °C, max 52 W, throttle reasons only idle/none; host RSS
HWM 6.17 GiB of which ~5.2 GiB is the page-cache mapping of the artifact; min MemAvailable during
the run 60,903 MiB; root 43,647 MiB free throughout. CPU — row charts 5.05 GiB beside the file,
RSS HWM 10.4 GiB, min MemAvailable 60,350 MiB.

Strict output (a single JSON object equal to the expected one): **0/9 on each backend.** The
values are right where it matters — arithmetic gives `{"answer": 42}` then repeats it in fences (both backends); coding gives the
correct `def add(a, b)` with a docstring inside a ` ```json ` fence (both); format on CPU gives
`{"answer": "CBA"}` then prose, on GPU a list of permutations instead — a wrong answer on that
backend. The BF16 reference smoke had the same failure class (arrays, strict 0/2). The base model
does not stop at one object under this prompt; nothing was changed to make it pass.

Controls on the real weights: CPU cache control bit-exact (whole prefill vs token-at-a-time vs
mixed chunks: max |Δ| 0.0, argmax 236782 each); device self-consistency bit-exact (the 38-token
prompt prefilled as one batch vs token-at-a-time: rel 0.0); per-projection device-vs-CPU on random
activations rel 1e-5–1.5e-5 for every matrix kind; in situ (`ZAYA_GEMV_AUDIT=1`, 15,868 projections of the
real forward) every call within rel 1.3e-3, 27 above 3e-4. Those rare one-LSB activation-code
differences (the device multiplies by 1/127 where the CPU divides by 127) flip near-tied top-1
routing decisions: the per-layer trace is identical after the embeddings (0.0), 1.4e-3 after layer
0, 2.1e-2 after layer 1, ~0.13 from layer 22 on. That is greedy top-1 MoE sensitivity, not a device
fault; it is why the GPU and CPU trajectories (and the format answer) differ.

Limiters: decode is bound by host↔device round trips — 5 per layer (qkvd, o, router, expert
gate_up, expert down) = 200 per token at ~0.1 ms plus the host conv/attention/router glue; the
2048-token rows add host attention over 2K keys (step median 43–50 ms vs 25–29 ms short-context).
Prefill is bound by per-expert round trips: up to 16 experts × 2 per layer per 128-token chunk,
~22,000 round trips for 2K tokens, hence the 32 s TTFT. Both are structural to the host-orchestrated
seam (device weights, host graph), not to the kernels or the Q4 format.

Receipts: `~/.cache/item523-models/zaya-native/` (bench-gpu/cpu-20261214T031534Z/032303Z.{jsonl,log,err,host,mem,vram,selftest-*},
zaya-native-summary.json, jobs/*.json) copied to the checkpoint disk's
`/mnt/item523-checkpoint/data/verified-item523/zaya-receipts/`; conversion log `~/factory/item523-zaya-run/convert.log`.

## History (before the restart; superseded by the section above)

- Unit tests (`cargo test --release -p peregrine --lib zaya`, 00:05:39Z, before the maintenance
  hold): **6 passed, 1 failed.**
  - `q4_pack_is_the_peregrine_packers_pack` ✓ — codes and scales bit-equal to `pack_proj_f32`.
  - `layout_error_is_within_the_block_bound` ✓.
  - `numerics_known_values` ✓ (erf/gelu/dot).
  - `streaming_sha256_matches_apeiron` ✓ (14 lengths, awkward feed sizes).
  - `forward_matches_the_reference_transcription` ✓ — final hidden vs an f64 transcription of the
    reference semantics: **rel RMS 1.9e-4**.
  - `streaming_cache_matches_whole_sequence_prefill` ✓ — token-at-a-time and mixed chunks vs one
    prefill: **max |Δhidden| = 0**.
  - `chat_template_reproduces_the_known_token_counts` ✗ — arithmetic prompt: **33 native tokens
    against 38** from `apply_chat_template`. Two of the five are the template's `<|im_end|>\n`
    after `<bos>` (fixed in this commit). The other three are unexplained until the HF token ids
    are dumped token-by-token (tokenizer only, no inference) — the first check after clearance.
- Conversion (00:05Z, three attempts in 45 s, then stopped by the refusal below): shard 1 streamed
  from disk, sha256 over the stream; the 262272×2048 embedding packed row-chunk by row-chunk
  (layout check 48 rows: max_abs 5.8e-2, rel_rms 8.5e-2); layer 0's `o_proj` packed (max_abs
  1.0e-2, rel_rms 7.8e-2); then the refusal `k_proj.weight: not a ZAYA1 tensor this converter
  knows` — the shard is walked in name order and `k_proj` sorts before `q_proj`, so the fused
  chart was never triggered. Fixed in this commit (any of the four members triggers it); the
  retry loop no longer retries deterministic refusals. Not re-run yet.
- The GPU-feature example binary built cleanly (build-5, 23:59:20Z). No device upload, no
  generation, no throughput number exists yet.

## Incident note

At 00:04:50Z the unit-test build and at 00:05:04Z the conversion ran concurrently — a breach of
the one-build-or-one-transfer rule, acknowledged. The host stayed healthy (uptime 47 d, no OOM
lines, LightOnOCR PID 45082 intact at 1,764 MiB, 6,063 MiB VRAM free); the route loss from
00:09Z was the NetBird routing peer (item 525). From here every job goes through the lease.

## The lease — one hard shared lease

`scripts/item523-lease.sh <job-id> -- <command>` takes the item's bench lock exclusively,
records a JSON job record under `~/.cache/item523-models/zaya-native/jobs/`, admits on
MemAvailable / root / (device jobs) free VRAM, pins the job to a CPU set with `nice` and a wall
clock (), samples the floor every
5 s, and on a breach stops only that job's process group. (An address-space rlimit was tried and
removed: `prlimit --as=64GiB bash -c "echo"` segfaults bash 5.2 on VM 100.) Inner scripts skip
their own lock when
`ITEM523_LEASE=1`.

| job-id | admission / floor (MiB) | cores | nice | wall | extra |
|---|---|---|---|---|---|
| `build` | 12000 / 8000 | 0-5 | 10 | 45 m | — |
| `convert-shard` | 11500 / 8000 | 0-5 | 10 | 30 m | — |
| `selftest-cpu` | 13500 / 7500 | 0-7 | 5 | 20 m | — |
| `selftest-gpu` | 9500 / 7500 | 0-7 | 5 | 20 m | VRAM free ≥ artifact + 656 |
| `bench-cpu` | 13500 / 7500 | 0-7 | 5 | 60 m | — |
| `bench-gpu` | 9500 / 7500 | 0-7 | 5 | 60 m | VRAM free ≥ artifact + 656 |

The RAM figures follow from the artifact's residency: the tmpfs file is ~5.05 GiB of RAM, the CPU
row face is a second ~5.05 GiB (so `*-cpu` jobs need 7,500 + 5,050 + headroom), the device face
is not (so `*-gpu` jobs need only the file plus headroom). A GPU load is refused unless free VRAM
covers the 5,268 MiB of charts plus the 256 MiB staging window plus 400 MiB of margin.

## Order of work after clearance

1. Read-only: uptime, OOM evidence, LightOnOCR, `ls` of the owned paths.
2. `build`: example (gpu feature) + `cargo test --release -p peregrine --lib zaya` with
   `ZAYA_TOKENIZER_DIR` set — the template/token-count check is the gate.
3. Tokenizer id diff against HF (tokenizer only) if the count still differs; fix; re-test.
4. `convert-shard` ×4 (`scripts/item523-zaya-convert.sh`, streaming; shards 2 and 3 from the
   pinned URL), then `finish`, `verify`, `info`; `sha256sum` of the artifact.
5. `selftest-cpu` (cache control on the real weights, writes the reference), `selftest-gpu --ref`
   (device vs saved reference: hidden, logits, top-5, one decode step).
6. `bench-gpu`, then `bench-cpu`: 3 repeats × {arithmetic, format, coding} + {~256, ~2K} with
   the arithmetic question, 128-token cap, greedy, thinking off; samplers for VRAM/temperature
   and MemAvailable; receipts under `~/.cache/item523-models/zaya-native/`.
7. The serve path: the existing OpenAI-compatible server (`serve::server::serve`) is bound to
   `Engine::load` → `Model` and `CpuState`; its decode dispatch (`decode.rs`) has no ZAYA arm and
   `ZayaCache` is not a `CpuState`. Serving this artifact needs an additive engine arm that owns
   `ZayaWeights` + `ZayaCache` (and the device executor) behind the session API — an interface
   addition, not a policy or floor change. Not built; reported as the gap.

## Open checks

- The strict single-object JSON score is 0/9 on both backends (base-model behaviour; values right).
- Prefill at 2K is 32 s TTFT on both backends (per-expert round trips); not optimized in this slice.
- Device and CPU trajectories differ through top-1 routing sensitivity (1e-3 in-situ projection
  differences); the CPU path is the one checked against the f64 reference transcription.

## Layout after the 2026-12-14 01:35Z restart (VM 100)

- Artifact: `~/.cache/item523-models/zaya-native/artifact/zaya1-8B-<rev>-q4.zq4` on the box root
  disk (page-cache backed; 30.9 GB free at 02:24Z). The checkpoint disk
  (`/mnt/item523-checkpoint`, ext4 f42473c1…) has ~5.3 GB free and carries receipts only; the
  invalid 469 MB partial of the first attempt sits in its `item523-zaya/` as a record.
- Build dir: `~/factory/item523-zaya-target` (disk). Receipts: `~/.cache/item523-models/zaya-native/`
  and `~/factory/item523-zaya-run/`, copied to the checkpoint disk's `zaya-receipts/`.
- LightOnOCR is not running on the box by owner ruling and is not to be restarted; the GPU is idle
  (7,839 MiB free). Nothing here depends on its absence or presence.

## Dependency-migration row (recorded, not re-pinned here)

`iotadb` at rev `9ecdbfcb…`, which the workspace `.cargo/config.toml` patches in for bedrock's
renamed `memoryfold`/`sangdb`, cannot be fetched from a clean checkout any more (`upload-pack:
not our ref` after the upstream history rewrite); it resolves only out of the box's cargo git
cache (`~/.cargo/git/checkouts/iotadb-70a350a173ffc0a4`). A container build (CT 101) works only
with that cache carried in. The patch is unused in peregrine's own crate graph (cargo says so on
 every build), so it bites a full-workspace resolution, not the `zaya1` example or its tests.
