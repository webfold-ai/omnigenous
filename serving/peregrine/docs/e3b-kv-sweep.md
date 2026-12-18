# E3b — the int8 KV resident-share sweep on the qwen4exp device path (Orca item 579)

Operately mirror: `e3b-int8-kv-resident-on-Hbjk37Q3qq7POwEvM0AV8u`. Written BEFORE any run
(STEP 0 of the dispatch): what the code at main `e669aaac403c` holds, the arms it admits without a
new kernel, the dial, and the inputs of the pass. The table is the deliverable; nothing here is an
adopt threshold.

## 1. Where the KV lives on the device chain (read at main)

The served device chain is `GpuDecode::new_qwen4` (`src/serve/gpu.rs`, `cfg.hc > 1`), built once per
`Engine` at `tmax = kv_cap()`. Per **attention** layer (10 of 40 on the item-523 checkpoint: blocks 3, 7, 11, …, 39 — every 4th,
`compress_ratios = 4` on each) it allocates three device planes:

| plane | allocation | layout | bytes / position / layer |
|---|---|---|---|
| `kcq` | `g.dev(kn · tmax)` | int8 K codes, word-i-major `kcq[(kvh·hd/4 + w)·tmax + pos]` | 512 |
| `sk` | `g.dev(nkv · tmax · 4)` | f32 K absmax scale `sk[kvh·tmax + pos]` | 8 |
| `vc` | `g.dev(kn · tmax · 2)` | **f16** V, row-major `vc[(kvh·tmax + pos)·hd + i]` | 1024 |

with `nh 16, nkv 2, hd 256` (`kn = nkv·hd = 512`). **15,440 B per position** on the card, all of it
device-resident; at the E3a cap (`tmax 12288`) that is 189.8 MiB. `fused_rope_kv` appends the
current position's K (int8 + scale) and V (f16) from the qkv projection; `flash_partial` (apeiron
`simt_nn::attn::sparse`) reads the planes over the QSA indexer's kept pools (`blk = kpool = 4`,
`top_k 2048 → 512 pools + the partial tail pool`), split-K over `nsplit` workgroups, then
`flash_combine`. The delta-net layers (30 of 40) carry a fixed-size recurrent state and no KV.

**What main does when the resident share is capped: nothing.** The qwen4 chain has no tier: the
planes are sized at `tmax` and everything the context reaches sits on the card. The only KV dial on
this chain is `kv_cap` (the cap itself).

The **int8 K/V + f32 scales** form the item names (10,400 B/position: `probe.rs::kv_bytes_per_tok`
= `layers · nkv · (2·hd + 8)` = `10 · 2 · 520`) is the **serving boundary's** record —
`CpuState::kv_write` (`model/state.rs`), the `HybridCold`/`ColdDecode` tier (`model/hybrid.rs`,
`model/cold.rs`), the disk tier's `block·(2·hd+8)` — i.e. the CPU chain's and the cold store's
format. The device chain's V is f16 at main; apeiron v0.4.1's flash has an int8-V form
(`flash_partial(v8 = true)`, binding for `vsc`) but **only non-compact** (`assert!(!(v8 && compact))`
in `sparse.rs`: "int8 V has no compact-pool form yet (pool_fill would need a psv plane beside
psk)"). So the tiered arms below carry the f16-V form, 15,440 B/position; the int8-V device arm
(10,400 B/position, full-resident only, not bit-identical to the f16 path) is named, not run.

## 2. The resident-share mechanism the code admits without a new kernel

The dense chain already carries the owner's "KvPool resident share": `DEC_KNOT_HOSTKV` puts the
store planes in HOST memory (`GpuCtx::host`, read over PCIe), `DEC_KNOT_COMPACT` + `DEC_KNOT_POOL`
keep a compact pool of `P` blocks per (layer, kv-head) on the device, filled for the misses only.
Every kernel is apeiron's, consumed at tag v0.4.1:

* `pool_alloc_bytes(nh, nkv, nb, maxblk, pslots, maxfill, blk)` — the device twin of
  `model/kvpool.rs::KvPool::plan`: LRU residency over the kept list, the unsealed block
  invalidated every step, the misses emitted as `(source block, pool slot)` pairs;
  `nfill[nkv + kvh]` counts `P < |kept|` overflows (a nonzero count invalidates the run).
* `pool_fill_bytes(nkv, hd, tmax, blk, pblocks, maxfill)` — copies the missed blocks store → pool
  (K, V, sk in their own layouts; a pure byte copy).
* `flash_partial_bytes(…, tmax = ppos, blk, knot = true, compact = true, v8 = false, nb_list)` with
  binding 10 = the slot table.

On the qwen4 chain the selector is the QSA indexer's own cut (`idx_pair_scan` + `idx_pair_fold`:
`kept[h·nb + j]` pool ids, head-shared, `nkept[h] = ntop + 1` with the partial tail pool appended),
so the plumbing is: the store planes in host memory, pool planes `pk/pv/psk` + the slot map on the
device, and two dispatches recorded between the cut and the flash in the attention mixer segment:
`pool_alloc` then `pool_fill`, the flash in its compact form. No loader change, no kernel.

**One seam the QSA cut opens that the dense chain's selector does not** (found by the fixture pin,
fixed in the plumbing): when the active pool completes (`pos + 1` a multiple of `kpool`) the cut
has no tail entry, so the just-completed pool may be ABSENT from the kept list — and `pool_alloc`
invalidates only kept entries. Its slot would keep the PARTIAL copy the tail refills wrote and serve
it as a sealed hit later (measured: the floor pool first left the full chain's logits at position 12).
The tier therefore clears the slot map's entry for the active pool at every completion step, both
sides of it (`slot_of[active]` and the `block_at` of the slot it named, the slots read back first):
two submits per attention layer every `kpool` positions. Clearing one side alone left a stale
back-pointer that tripped `pool_alloc`'s own overflow counter — the debris its doc names.

**The floor the selection imposes.** `pool_alloc` is sound iff `P ≥ |kept|`; the QSA cut keeps up
to `top_k/kpool + 1 = 513` pools per head. So the resident share has a hard floor of **513 pools =
2,052 positions per (layer, kv-head)** — the pool cannot be smaller than the selection it must
serve. That floor decides the admissible shares per context:

| context | run pools `nb_run` | full | half | quarter | floor |
|---|---|---|---|---|---|
| ~2K (2,062 + 144) | 552 | 552 (100 %) | 276 — **refused** (`< 513`) | 138 — **refused** | 513 (92.9 %) |
| ~8K (8,210 + 144) | 2,089 | 2,089 (100 %) | 1,045 (50.0 %) | 523 (25.0 %) | 513 (24.6 %) |

A refused arm is RUN until the kernel's own overflow counter trips and is reported with that
counter as its receipt and **no performance number** (the read that follows an overflow is wrong).

## 3. The arms (pre-registered)

Every arm on the device chain, one load per arm (the tier changes the recorded segments), the
prefill dial at main's served default for the device chain (**sequential, chunk 0** — the control
is the incumbent exactly), greedy, thinking off, one slot, a fresh state per run:

| arm | store | pool `P` | resident B/position | cold B/position |
|---|---|---|---|---|
| `full` | device (`kcq/sk/vc` at `tmax`) | — | 15,440 | 0 |
| `half` | host (`GpuCtx::host`) | `ceil(nb_run / 2)` | `15,440 · P·4 / n_run` | 15,440 |
| `quarter` | host | `ceil(nb_run / 4)` | as above | 15,440 |
| `floor` | host | `513` (`top_k/kpool + 1`) | as above | 15,440 |

`nb_run = ceil((n_prompt + n_gen + 16) / 4)`. The second node: **not reached** — the transport
surface (`serve/server.rs`) is an OpenAI-compatible HTTP server (`/health`, `/v1/models`,
`/v1/completions`, `/v1/chat/completions`) with no remote-KV tier and no RPC for KV; nothing crosses
a node. Stated, not built.

## 4. Columns, definitions, receipts

Per run: resident and cold B/position (absolute plane bytes and per run position), **hits and
misses** (`hits = Σ nkept − misses`, `misses = Σ nfill[kvh]` — the `(layer, kv-head, step)` fills
that crossed PCIe, counted separately for the prefill and the decode), the overflow count (0),
prefill tok/s (= prompt tokens / TTFT; the boundary read **is** the first token), TTFT, decode
tok/s (= (out − 1) / decode s), peak VRAM (the allocator's `stage_dev` mark: apeiron's allocation
high-water, reset per run) and host RSS (VmRSS at the run's end, VmHWM), the 1-minute load before
and after, the other jobs beside (`ps`, this process excluded), the placement (`[chunk]`/`[stage]`
lines: what ran on the GPU, what on the host components), the backend per row (the device kernels
Vulkan, apeiron `gpu` SPIR-V; the host expert seam the CPU fastrow `row_dot_fast`; the host seams on
the box's CPU). The pin: the first 16 greedy ids against the `full` arm's on the same prompt.

**The two-backends row.** The attention read at one stated position (the 2K prompt, layer 3 and
layer 39, `pos 2047`: the last position where the cut is keep-all, so the device's knot read IS the
dense causal read): backend V = `flash_partial` + `flash_combine` on the RTX 3060; backend C = the
basis's CPU attention core `engine::attn::f32_core::attn_core_f32_strided` (AVX2+FMA body, the
scalar twin bit-identical to it per apeiron's own test) over the SAME planes read back from the
card (K codes × f32 `sk`, f16 V widened, the device's own int8-quantised query). The device scores
by exact-integer DP4A on the int8 query, the CPU core by f32 FMA dots; both use an online softmax
(GLSL `exp` vs the basis's polynomial `exp_f32`). Reported: the measured max |dev| of the output
row against its scale and against an f64 scalar reference of the same kept read, the bound stated
(the f32 dot rounding `γ_256·Σ|q_i k_i|` + the softmax/V-mix accumulation over ≤ 2,051 positions),
and the first-token agreement.

## 5. The inputs (fixed before any run)

* Weights: Unsloth UD-Q4_K_M, both parts, hash-verified before the first load:
  `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` sha256
  `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`,
  `…-00002-of-00002.gguf` sha256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`,
  via the symlinks `/dev/shm/item578-e3a/…` (read-only).
* Contexts ~2K and ~8K post-template tokens on the item-523 scored prompts (arithmetic, coding,
  format), `n_gen 128`, `ctx 12288` (the E3a cap), three repeats, a fresh state each.
* llama.cpp b13171 beside on the same GGUF: its defaults (b 2048, ub 512, layers auto-fit) and
  `-b 8192 -ub 8192`; greedy raw completions of the SAME rendered prompts; a health gate of HTTP
  200; one server at a time on loopback, SIGTERM at the end.
* Gates: MemAvailable ≥ 42,000 MiB before every load (refuse, never kill; readings logged), root
  ≥ 8,000 MB free, one GPU job at a time under `~/.cache/item523-models/item523-bench.lock`
  (fd 9, every child `9>&-`, servers killed in the exit trap, the 900 s hand-off rule).
* Build: `RUSTFLAGS="-C target-cpu=haswell"`, own target dir under the lane's cache, deleted by
  the sanctioned form when done; `PEREGRINE_GGUF_FIXTURES` for the fixture tests.
