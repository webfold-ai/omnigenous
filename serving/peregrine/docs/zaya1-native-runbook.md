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
| the OpenAI-compatible loopback arm (one slot) | `zaya/serve.rs` | `serve::server`'s `pub(super)` HTTP/JSON plumbing |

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
| `serve` | 9500 / 7500 | 0-7 | 5 | 30 m | VRAM free ≥ artifact + 656 (the server process is the job) |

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

## Serving — the OpenAI-compatible arm (`serve::zaya::serve`)

`serve::server` is bound to `Engine::load` → `Model`/`CpuState` and has no ZAYA arm, so the arm was
added beside it, additively: `src/serve/model/zaya/serve.rs` reuses the server's `pub(super)`
HTTP/JSON plumbing (`read_request`, `respond`, `esc`, `field`, `jstr`, `jnum`, `jbool`,
`CAPABILITIES`) and changes none of it. What it is:

- Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`
  (raw prompt, no template). Multi-turn chat renders the checkpoint template's reduction (a real
  system message replaces the empty one; an assistant turn carries an empty think block and is
  trimmed; a user turn is verbatim) and equals the bench's `render_chat` for one user message.
- **Loopback only**: `serve_zaya` refuses any address that does not resolve to loopback before a
  socket exists (pinned by a unit test).
- **One slot**: the weights, executor, cache and the slot's own tokenizer live on ONE worker
  thread (the device executor holds raw pointers and cannot cross a thread boundary); request
  threads hand jobs to it through a zero-capacity channel, so a request is only accepted while the
  slot is waiting. A second concurrent request is `503`, never queued.
- **Greedy only**: `temperature` ≠ 0, `top_p` ≠ 1, `n` ≠ 1, `max_tokens` outside `1..=cap`,
  `stream`, `tools`, image content parts and the `tool` role are each refused by name (`400`).
- **Identity**: the artifact is hashed at open (17.8 s for 5.6 GB); the served id is
  `zaya1-8B-<base rev 12>-q4-<sha256 12>` and `system_fingerprint` carries the whole digest, so a
  client can attribute an answer to the bytes that produced it.
- **Two real stop mechanisms**, named in every response (`x_item523.mechanism`): OpenAI `stop`
  (the content EXCLUDES the sequence) and `response_format: {"type":"json_object"}` (the content IS
  the first complete JSON value; one leading code-fence line is skipped). Neither edits a prompt or
  an expectation. The bench's `greedy` row is unchanged (`Stop::Eos`).

`zaya1 serve FILE --backend cpu|gpu --addr 127.0.0.1:PORT` runs it; `zaya1 mkreq` builds the
scored fixtures' request bodies verbatim; `zaya1 score --dir DIR` scores saved chat-completion
bodies with the SAME expected outputs the bench uses; `scripts/item523-zaya-endpoint.sh cpu|gpu`
drives the proof with the server as the leased `serve` job.

### Endpoint receipts (2026-12-14 04:42–04:44Z, both backends, one run each)

Open: CPU 21.6 s (hash 17.8 s + row face 2.6 s, 5,257.7 MiB); GPU 21.0 s (hash 17.8 s, load
0.1 s, upload 2.0 s, 5,257.7 MiB on the device). Identity line (GPU): `zaya1 serving
zaya1-8B-67d34da515b3-q4-00647f3c88cb (artifact sha256 00647f3c…3deb, backend gpu (modelfold
Vulkan: Q4 charts on device, gemv_dp4a / gemv_dp4a_batch)) on http://127.0.0.1:8423 — one slot,
loopback only`.

| probe | result (both backends unless noted) |
|---|---|
| listening ports before | 24 listeners, none on the port |
| `GET /health` | `{"status":"ok","model":"zaya1-8B-67d34da515b3-q4-00647f3c88cb","system_fingerprint":"00647f3c…","backend":…,"slot":"idle","context_tokens":1024,"artifact_bytes":5595688192}` |
| `GET /v1/models` | OpenAI list; the id, `system_fingerprint`, the capability block (`input_modalities` text, `max_images` 0, `tools` false) |
| `GET /nope` | `404` `no such route` |
| chat, the three scored prompts, EOS | GPU 1.19 / 1.71 / 3.51 s wall; CPU 29–30 decode tok/s, GPU 34–36 |
| chat, `stop: "\n```"` | 3 bodies; finish `stop` where the sequence appeared, else `length` |
| chat, `response_format: json_object` | 3 bodies; `hit: "json_value"`, finish `stop`, where a value completed |
| strict-JSON request (`json_object` + a system turn) | `{"answer": 42}`, 10 completion tokens, exact |
| `POST /v1/completions` raw prompt | `"Paris, and its currency is the Euro. …"`, finish `length` |
| `stream: true` / `temperature: 0.7` / an image part / `max_tokens: 4096` / `tools` | `400` each, by name: `stream is not implemented on the ZAYA arm`, `serves greedy only; temperature 0.7 was asked for`, `content part type 'image_url' is refused`, `max_tokens 4096 is not an integer in 1..=128`, `tools are not implemented` |
| a second request while one computes | `503` `the one slot is busy; retry` (5 ms), the first completed normally |
| `/health` after | `slot: idle` |
| listening while up | `127.0.0.1:8423` only; no wildcard bind |
| stop | SIGTERM to the server pid only; lease job `rc=143`, released, `floor_breach=0`, min MemAvailable 60,498 MiB |
| listening ports after | 24 listeners, none on the port — identical to before |

### Strict single-object JSON, base rows and LABELLED alternate rows (via the endpoint)

Expected outputs unchanged; one request per cell (`max_tokens` 128).

| mechanism (label) | CPU | GPU |
|---|---|---|
| EOS — the base row | **0/3** (arithmetic: object then a fence and a repeat; format: object then prose; coding: fence-first, runs to 128) | **0/3** (same classes; format is the wrong permutations) |
| `stop: "\n```"` (sequence excluded) | 1/3 — arithmetic `{"answer": 42}` | 1/3 — arithmetic `{"answer": 42}` |
| `response_format: json_object` (first complete value, fence trimmed) | **2/3** — arithmetic `{"answer": 42}` (10 tokens), format `{"answer": "CBA"}` (11); coding: the model degenerates after the docstring into a run of quotes, the value never closes, `length` | **2/3** — arithmetic `{"answer": 42}`, coding `{"code": "def add(a, b): … return a + b …"}` (37 tokens); format: a wrong answer (a list of permutations) |

So a real stop mechanism moves the strict score from 0 to 2/3 on each backend without touching a
prompt or an expectation; what remains is base-model behaviour (the CPU coding degeneration, the
GPU format answer), not the surface.

## Dependency-migration row (recorded, not re-pinned here)

`iotadb` at rev `9ecdbfcb…`, which the workspace `.cargo/config.toml` patches in for bedrock's
renamed `memoryfold`/`sangdb`, cannot be fetched from a clean checkout any more (`upload-pack:
not our ref` after the upstream history rewrite); it resolves only out of a cargo git cache that
predates the rewrite. A container build works only with that cache carried in. The patch is unused
in peregrine's own crate graph (cargo says so on every build), so it bites a full-workspace
resolution, not the `zaya1` example or its tests.

## Open checks

- The strict single-object JSON score is 0/9 on both backends (base-model behaviour; values right);
  with `response_format: json_object` through the endpoint it is 2/3 on each (one request per
  prompt) — the CPU coding degeneration and the GPU format answer remain.
- Prefill at 2K is 32 s TTFT on both backends (per-expert round trips); not optimized in this slice.
- Device and CPU trajectories differ through top-1 routing sensitivity (1e-3 in-situ projection
  differences); the CPU path is the one checked against the f64 reference transcription.
- The arm is greedy, non-streaming, text-only, one slot; a carried multi-turn session (the base
  server's delta prefill) and sampling are not implemented.
- The Bonsai and Qwen rows are untouched by this slice.
