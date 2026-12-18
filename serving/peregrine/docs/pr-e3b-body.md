## Orca item 579 (E3b) — the int8 KV resident-share sweep on the qwen4exp device path: the tier dial, the two-backends capture, the sweep harness

Operately `e3b-int8-kv-resident-on-Hbjk37Q3qq7POwEvM0AV8u` (the mirror; the Orca item is the owner-facing record). Branch off `main` `e669aaac403c` (PR 95: the device chain on apeiron v0.4.1). **The law untouched**: whatever the checkpoint stores is what runs; no dequantizing step on the serving path; the loaders unchanged; no lane-written kernel — every device kernel below is apeiron's, consumed at tag v0.4.1 (`pool_alloc`, `pool_fill`, the compact `flash_partial`, the chain's own `fused_rope_kv` / indexer kernels).

### What the code at main holds (the pre-registration, `serving/peregrine/docs/e3b-kv-sweep.md`)

Per attention layer (10 of 40 on the item-523 checkpoint, `compress 4`) the device chain allocates three device planes at `tmax = kv_cap()`: K int8 (512 B/position), an f32 K scale (8 B), V at **f16** (1,024 B) — **15,440 B/position** resident on the card; the QSA cut keeps up to `top_k/kpool + 1 = 513` pools. **Main has no tier and no dial but the cap.** The int8 K/V + f32 scales form (10,400 B/position: `probe.rs::kv_bytes_per_tok`, `CpuState::kv_write`, `HybridCold`) is the serving boundary's record, not what the device chain stores; apeiron v0.4.1's flash has an int8-V form only non-compact (`assert!(!(v8 && compact))`), so the tiered arms carry f16 V — stated, with the int8-V compact form filed as an apeiron item.

### The dial and the mechanism (no kernel, no loader change)

`serving/peregrine/src/serve/model/kv_tier.rs`: the resident share — `full` (the incumbent), `half`, `quarter`, `floor` (the selection's minimum, `floor_pslots = top_k/kpool + 1`), or an explicit pool count — resolved against the run's positions into the pool geometry, the bytes and the receipt. Under a share, `GpuDecode::new_qwen4` puts the attention layers' store planes in **host memory** (the dense chain's `DEC_KNOT_HOSTKV` form) and keeps a compact device pool per (layer, kv-head) that apeiron's `pool_alloc` (the device twin of `KvPool::plan` in `model/kvpool.rs`) holds over the QSA cut's own kept list, `pool_fill` filling the misses only, the flash in its compact form (binding 10 = the slot table). The step loop reads the hit/miss tally off `pool_alloc`'s host-visible counter; the fresh-state reset re-seeds the slot map; a pool under the floor is built anyway so the kernel's own overflow counter is the receipt that refuses it (the bench stops the walk at the first overflow position and emits a `refused` row with the counter — no performance number).

### The two backends (the owner's addendum on item 598)

`serving/peregrine/src/serve/kv_twobackend.rs`: one attention read copied out of the recorded segment at a keep-all position (the capture twin: the query rows, the `flash_combine` output before the output gate, the gate, the layer's K/V planes by transfer — a byte re-layout, no value formed). Backend V: `flash_partial` + `flash_combine` (Vulkan). Backend C: apeiron's own CPU read — `engine::KvState` in its binary32 carrier through `KvState::attn_head_f32` (the `f32_core::attn_core_f32_strided` AVX2+FMA body, bit-identical to its scalar twin by the basis's test) — over the same planes and the device's own int8-quantised query. An f64 reference of the same read (the exact-integer DP4A scores, softmax and V mix in f64) and a stated bound per output element (the f32 dot envelope, the basis cache's Q32.32 interface rounding, the two exponentials' stated errors, the accumulation length) decide "within the bound".

### The harness

`qwen4_e3a_bench`: `--kv ARM`, `--kv-ref ROWS.jsonl` (the pin across processes: the tier changes the recorded segments, so one load serves one arm), `--two-backends L1,L2:POS`; the per-run columns: resident/cold bytes per position, hits and misses (prefill and run), miss bytes, the overflow counter, peak VRAM (the allocator's mark re-armed per run), RSS, the load, the jobs beside, placement, backend. `scripts/item578-e3a-bench.sh` gains the KV sweep mode (`ITEM578_KV_ARMS`: one gated load per arm — 42,000 MiB of MemAvailable, refused never waited on — the pin against the full arm, the capture on the full arm) and the 900 s hand-off rule; `scripts/item579-kv-table.py` writes the table from the pass directories.

### Counts (build box, `RUSTFLAGS="-C target-cpu=haswell"`, own target dir)

- `cargo check -p peregrine --features gpu --lib --examples --tests`: rc 0. Featureless `--lib --examples`: fails on **main's own** `examples/prompt_stage_peaks.rs` (auto-discovered, uses the gpu-only `device_allocation_peak_mib` without `required-features` — PR 91's; not this branch's file).
- Pure modules (`kv_tier`, `kv_twobackend`): **13 passed, 0 failed**.
- Device tests on the fixture (the card, under the item lease): see the pass record below (the floor pool, the overflow receipt, the capture).
- `cargo fmt --check`: the branch's files clean after rustfmt; the remaining hunks are PR 83's five files on main (`hybrid.rs`, `mod.rs`, `qsa_field.rs`, `qsa_hook.rs`, `qwen4.rs`), untouched.
- clippy `--features gpu --lib --examples -- -D warnings -A clippy::too_many_arguments` (main's known `qsa_hook.rs` lint): **rc 0**; `--tests`: 13 warnings = main's 11 known test lints (zaya/tests.rs 6, hadamard.rs 3, asstored_tests.rs 1, fold_prune.rs 1) + the 2 iotadb patch notes; **0 from this branch**.
- Exposure: internal-address scan of the diff — see the record.

### The pass (STEP 2) — posted on the item by the coordinator

The sweep's rows (2K and 8K, three repeats, llama.cpp b13171 beside) are the deliverable on Orca item 579; this PR carries the harness. The run record lands in this body when the pass completes.
