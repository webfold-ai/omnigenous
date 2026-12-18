//! The GPU decode primitives — the recorded-dispatch machinery shared by the benchmark driver
//! (`examples/simt_decode`) and the SERVED decode path (`DecodeState::Gpu`).
//!
//! These lived inside `simt_decode` when the GPU path was benchmark-only. `[STACK-SPLIT]` is the
//! consequence: attention exists on both paths, serving exists only on the CPU one, so a session, a
//! cold tier or a substrate forces the whole run onto the CPU — where `[AC2-RULER]` measured 15 s per
//! 4k sample on a 135M model, i.e. a real 8B session is not runnable at all. That blocks
//! `AC-PRODUCT`, which is the goal. Moving these here (rather than copying them) is the first step of
//! giving `Engine` a GPU branch without forking 600 lines of Vulkan.
//!
//! Nothing here is new. It is `simt_decode`'s own setup, made `pub` and moved, so both drivers record
//! the identical dispatch sequence — which is what lets the example stay the AC4 measurement
//! instrument while the server reuses it.

use apeiron::gpu::nn::*;
use apeiron::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, Carrier};
use apeiron::gpu::*;
use std::sync::OnceLock;

use crate::serve::{chart_bytes, chart_bytes_tl};

static LOCAL_CELL: OnceLock<u32> = OnceLock::new();
pub fn local_wg() -> u32 {
    *LOCAL_CELL.get_or_init(|| envu("DEC_LOCAL", 128))
}

/// **A dial's value, or its default when UNSET — never a default because the value did not parse.**
///
/// The old form was `var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(dflt)`, which cannot
/// tell "the operator did not set this" from "the operator set this and I could not read it". Those
/// are opposite situations and it served the same answer to both.
///
/// MEASURED cost of that, 2026-08-17: an A/B run passed `DEC_FULLROPE=1 DEC_NOATTNGATE=1` through a
/// zsh variable, and zsh does not word-split an unquoted parameter — so `DEC_FULLROPE` arrived as
/// the whole string `"1 DEC_NOATTNGATE=1"`, failed to parse, and silently became 0. The row printed
/// a number identical to the baseline and was READ as a measurement of the combination. It was the
/// baseline. A panic there would have cost one line of shell and saved a false reading.
pub fn envu(name: &str, dflt: u32) -> u32 {
    match std::env::var(name) {
        Err(_) => dflt,
        Ok(v) => v.trim().parse().unwrap_or_else(|_| {
            panic!(
                "{name}={v:?} is not a u32. A dial that is SET but unreadable is a typo, not a \
request for the default ({dflt}) — refusing rather than serving something else."
            )
        }),
    }
}

/// Partial count for the two-stage GPU argmax.
pub const AMAX_P: u32 = 256;
/// Staging-buffer chunk for host→device upload.
pub const STAGE_CAP: usize = 256 << 20;

pub struct Gemv {
    pub pipe: Handle,
    pub layout: Handle,
    pub dset: Handle,
    pub groups: (u32, u32),
    pub stage2: Option<(Handle, Handle, Handle, (u32, u32))>,
    /// when fold=true and >1, `y` holds this many stage-1 partials (no stage2)
    pub segs: u32,
    /// **Weight bytes this dispatch must read**, so `DEC_PROF=1` can report ACHIEVED BANDWIDTH
    /// and not just a cost. A µs column ranks kernels by expense; it cannot say whether the most
    /// expensive one is already at the card's roofline (in which case the only lever is the
    /// format) or at a third of it (in which case the lever is the kernel). Decode at batch 1 is
    /// bandwidth-bound in the weights, so this counts the chart — codes + per-32-block scales,
    /// the same expression `prefill_tile` sizes its tiles with — and NOT the activations, which
    /// are ~1/1000th of it here.
    pub bytes: u64,
    /// output rows / reduction depth — the profile groups by this, because "is the gemv slow"
    /// is really "is it slow at THIS m", and one aggregated row cannot answer it.
    pub m: u32,
    pub k: u32,
}

/// Bytes ONE row-sweep of the SUPERBLOCK chart moves: 2 bits per weight of codes plus one f16 per
/// 256. 2.0625 bits/weight against the per-32 chart's 3.0 at the same code width — the scale stream
/// is 16x sparser, which is the whole reason the face exists.
pub fn sb_chart_bytes(m: u32, k: u32) -> u64 {
    (k / 16) as u64 * m as u64 * 4 + k.div_ceil(256) as u64 * m as u64 * 4
}

pub struct Step {
    pub pipe: Handle,
    pub layout: Handle,
    pub dset: Handle,
    pub groups: (u32, u32),
    /// What this dispatch IS, for `DEC_PROF=1`. A per-dispatch timing table is useless without
    /// it — an index tells you a slot is expensive, not which kernel to fix.
    pub name: &'static str,
    /// Bytes this dispatch must move, or 0 for "not accounted". See [`Gemv::bytes`]: without a
    /// denominator the profile ranks cost but cannot distinguish a kernel that is already at the
    /// card's roofline from one at a third of it. 0 prints as `—` rather than as a fast kernel,
    /// because an unmeasured denominator must not read as a measured one.
    pub bytes: u64,
    /// **The device tests' binding audit** — the handle count this step was recorded with,
    /// and the storage-binding count its module declares. `idx_pair_scan` once recorded four
    /// handles against six declared bindings; [`Vk::ssbo_set_checked`] refuses that at
    /// record time, and the qwen4 chain test walks these two counts to prove every recorded
    /// step binds exactly its module.
    #[cfg_attr(not(test), allow(dead_code))]
    pub bufs: u32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub decls: u32,
}

/// A recorded layer is a flat list of task nodes — a Step (glue dispatch) or a Gemv (the B/U fold,
/// with its own optional split-K stage 2). The build pushes only the nodes present for this
/// carrier/model; the record loop is one `match`. This is the surface the megakernel fuses.
pub enum Node {
    Step(Step),
    Gemv(Gemv),
}

pub struct GpuCtx<'a> {
    pub vk: &'a Vk,
    pub stage_buf: Handle,
    pub stage_ptr: *mut u8,
    /// **Device bytes this context has allocated.** Counted rather than estimated, because the
    /// estimate and the allocation disagreed once already: the two-level scale face (`qsub`/`qsup`,
    /// 0.5 bits/weight) is a CPU ROW-CHART face, and the GPU chart still carries `dm` — one f16
    /// pair per 32-block, **1.0 bit/weight**. So Q4 is 5.0 bpw here where the CPU serves 4.5, and
    /// Q2 is 3.0 where the CPU serves 2.5. Reporting `Model::served_bytes()` as the VRAM figure
    /// understates this face by ~11%, which is the difference between "fits the card" and
    /// `VK_ERROR_OUT_OF_DEVICE_MEMORY` after a ten-minute load.
    pub alloc: std::cell::Cell<u64>,
    /// Charts uploaded, and how many took the TWO-LEVEL scale face — reported on the `gpu:` line
    /// in `GpuDecode::new`. The face is selected per projection by [`tl_face`] off a pack-time
    /// flag, through a packer gate that has already silently declined once
    /// (`fold_scales_two_level`'s own doc: the emission was guarded by `!gpu_face_wanted()`, so
    /// every GPU load quietly served 5.0 bits/weight where the record said 4.5). A face that
    /// declines silently is indistinguishable from one that works.
    pub charts: std::cell::Cell<u64>,
    pub tl_taken: std::cell::Cell<u64>,
    /// Bytes of KV actually backed by a FILE (`DEC_KNOT_DISKKV`). Counted so "the disk tier is on"
    /// and "the disk tier fell back to RAM" cannot print the same thing.
    pub disk_bytes: std::cell::Cell<u64>,
}

impl GpuCtx<'_> {
    /// # Safety
    /// Vulkan handle creation; the returned buffer outlives use by construction here.
    pub unsafe fn dev(&self, bytes_len: usize) -> Handle {
        // `SERVEFOLD_MEM=1`: every device allocation named before it is made, with the runtime's
        // level — the line an out-of-memory panic leaves last (the pool's first admission did)
        if std::env::var_os("SERVEFOLD_MEM").is_some() {
            eprintln!(
                "[gpu-alloc] device {} B (level {} B, peak {} B)",
                bytes_len,
                self.vk.allocation_bytes(),
                self.vk.allocation_peak_bytes()
            );
        }
        self.alloc.set(self.alloc.get() + bytes_len.max(4) as u64);
        self.vk
            .buffer(
                bytes_len.max(4) as u64,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST | BUFFER_USAGE_TRANSFER_SRC,
                MEMORY_DEVICE_LOCAL,
            )
            .unwrap()
            .0
    }
    /// A HOST-VISIBLE storage buffer the device reads over PCIe — the KV cache's home when the knot
    /// is on.
    ///
    /// This is the piece that actually replaces the KV cache rather than re-routing it. The gather
    /// already restricts `flash_partial` to the kept blocks, so putting K/V in host memory makes
    /// VRAM residency for them ZERO and the per-step traffic O(budget) instead of O(context): the
    /// 104 GiB an 8B needs at 1M leaves the card entirely, and what crosses PCIe is `nkept·blk`
    /// positions per layer. It is knot-only by necessity — a DENSE read would stream the whole
    /// window over the bus every token, which is strictly worse than holding it.
    ///
    /// # Safety
    /// as [`GpuCtx::dev`].
    pub unsafe fn host(&self, bytes_len: usize) -> Handle {
        // ── `DEC_KNOT_DISKKV=<dir>`: the SAME buffer, backed by a FILE ─────────────────────────
        // `vkAllocateMemory(HOST_VISIBLE)` returns anonymous driver-owned pages. They are not
        // file-backed, so the kernel cannot evict them: a KV larger than free RAM does not spill,
        // it OOM-kills. MEASURED 2026-08-18 — the 27B at a 256K cap allocated its 8.12 GiB of host
        // KV correctly and was then killed at 25.5 GB RSS, on a box whose swap is `zram`
        // (compressed RAM, so swapping frees nothing).
        //
        // Importing an `mmap(MAP_SHARED)` of a file instead makes the buffer PAGE-CACHE backed and
        // the tier real: cold blocks go to the SSD under pressure, come back on touch, and the
        // device reads them over PCIe exactly as before. `VK_EXT_external_memory_host` is what
        // permits it and this device exposes it at a 4 KB import alignment.
        //
        // Falls back to the RAM allocation, LOUDLY, rather than silently serving a different tier.
        // ── `DEC_KNOT_ANONKV=1`: the same buffer over an ANONYMOUS mmap ────────────────────────
        // `vkAllocateMemory(HOST_VISIBLE)` commits eagerly — a 1M `kv_cap` costs its whole
        // footprint resident the moment it is allocated, however short the context turns out to be.
        // An anonymous `mmap` is lazy, so if the driver leaves an imported anonymous mapping
        // unpinned this turns `kv_cap` into address space and the tier pays only for the context
        // actually reached. Measured either way by the RSS-vs-tmax sweep; it falls back LOUDLY.
        if std::env::var_os("DEC_KNOT_ANONKV").is_some() {
            match self.vk.buffer_from_anon_ptr(
                bytes_len.max(4) as u64,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
            ) {
                Some((buf, _mem, _ptr)) => {
                    self.disk_bytes
                        .set(self.disk_bytes.get() + bytes_len as u64);
                    return buf;
                }
                None => eprintln!(
                    "gpu: DEC_KNOT_ANONKV — anonymous import refused; falling back to RAM"
                ),
            }
        }
        if let Some(dir) = std::env::var_os("DEC_KNOT_DISKKV") {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path =
                std::path::PathBuf::from(&dir).join(format!("kv_{}_{n}.bin", std::process::id()));
            match self.vk.buffer_from_host_ptr(
                &path,
                bytes_len.max(4) as u64,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
            ) {
                Some((buf, _mem, _ptr)) => {
                    self.disk_bytes
                        .set(self.disk_bytes.get() + bytes_len as u64);
                    return buf;
                }
                // MEASURED, `modelfold/examples/host_ptr_probe.rs`: this driver imports an
                // ANONYMOUS mapping fine (memory types 2 and 3 both accept it) and REFUSES a
                // file-backed `MAP_SHARED` one — no type accepts it. That is not a bug in the
                // import path, it is the physics: the GPU DMAs these pages with no fault handling,
                // so they must be PINNED, and a page-cache mapping is by definition evictable.
                // A device disk tier therefore has to STAGE explicitly (`pread` into a pinned
                // window) as `tier.rs` does — it cannot be a mapping.
                None => eprintln!(
                    "gpu: DEC_KNOT_DISKKV — {} was refused (this driver imports only PINNABLE host \
memory; a file-backed mapping is evictable and cannot be DMA'd). Falling back to RAM. See \
modelfold/examples/host_ptr_probe.rs.",
                    path.display()
                ),
            }
        }
        self.vk
            .buffer(
                bytes_len.max(4) as u64,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
            .unwrap()
            .0
    }
    /// # Safety
    /// `ptr` must be valid for `bytes_len` bytes.
    pub unsafe fn up(&self, ptr: *const u8, bytes_len: usize) -> Handle {
        let buf = self.dev(bytes_len);
        let mut done = 0usize;
        while done < bytes_len {
            let n = (bytes_len - done).min(STAGE_CAP);
            std::ptr::copy_nonoverlapping(ptr.add(done), self.stage_ptr, n);
            let cb = self.vk.command_buffer();
            self.vk.begin(cb);
            let region = BufferCopy {
                src_offset: 0,
                dst_offset: done as u64,
                size: n as u64,
            };
            (self.vk.copy_buffer)(cb, self.stage_buf, buf, 1, &region);
            self.vk.barrier(
                cb,
                STAGE_TRANSFER,
                STAGE_COMPUTE,
                ACCESS_TRANSFER_WRITE,
                ACCESS_SHADER_READ,
            );
            check((self.vk.end_cb)(cb), "vkEndCommandBuffer");
            self.vk.submit_wait(cb);
            done += n;
        }
        buf
    }
    /// # Safety
    /// See [`GpuCtx::up`].
    pub unsafe fn up_f32(&self, v: &[f32]) -> Handle {
        self.up(v.as_ptr().cast(), v.len() * 4)
    }
    /// # Safety
    /// See [`GpuCtx::up`].
    pub unsafe fn up_u32(&self, v: &[u32]) -> Handle {
        self.up(v.as_ptr().cast(), v.len() * 4)
    }
}

/// The split-K knee: segments = next_pow2(32768 / m), clamped to the span.
/// **`DEC_SPLITK` is a SERVING DIAL, and its right value is model-dependent — measured, both ways.**
///
/// The formula makes total workgroups roughly `tt / local` for any shape too short to fill the card
/// by rows alone, so `tt` is really "how many workgroups do I want". `results/27b-decode-profile.md`
/// found the 27B's big gemvs at 531-848 GB/s where the same emitter reaches 893, and this dial is
/// what closes part of it:
///
/// | | 16384 (default) | 65536 | 131072 |
/// |---|---|---|---|
/// | Qwen3.8-27B hybrid, 11.6 GB | 46.3 tok/s | **48.9** | 38.7 |
/// | Qwen2.5-0.5B dense, 0.33 GB | **937.4** | 690.3 | — |
///
/// **The default is NOT raised, deliberately.** 65536 is +5.6% on the 27B and **-26% on the 0.5B**,
/// and the discriminator is `span = k/32`, not model size: at the 0.5B's k = 896 there are 28
/// blocks total, so 16 segments already leaves ~1.75 blocks each — all fold overhead and no
/// bandwidth. At the 27B's k = 5120-17408 (160-544 blocks) the same 16 segments still leave real
/// work per segment. A `span`-aware cap is the principled fix and needs an in-chain sweep per
/// model to set; picking one constant off one model is how this dial got tuned on the 0.5B and
/// left 5.6% on the floor at 27B for a year.
///
/// **Serving Qwen3.8-27B: set `DEC_SPLITK=65536`.**
pub fn segs(m: u32, span: u32) -> u32 {
    let tt = envu("DEC_SPLITK", 16_384);
    if m >= tt {
        1
    } else {
        ((tt / m).next_power_of_two()).min(span)
    }
}

/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
#[allow(clippy::too_many_arguments)]
pub unsafe fn make_gemv(
    g: &GpuCtx,
    carrier: Carrier,
    w: Handle,
    dm: Handle,
    x: Handle,
    xs_sx: (Handle, Handle),
    y: Handle,
    partials: Handle,
    ones: Handle,
    m: u32,
    k: u32,
    fold: bool, // fold=true: write stage-1 partials into `y` (sized s·m), NO stage2 (the consumer reduces)
    // **`sb` = the SUPERBLOCK face** (`rowq2s`/`dsb`, one f16 scale per 256 weights) rather than the
    // per-32 `(words, dm)` chart. Same SIX bindings in the same order — the shader's
    // `v_w, v_xq, v_out, v_dm, v_xs, v_ys` line up with `[w, x, out1, dm, xs, sx]` — so only the
    // module changes and `dm` carries the `dsb` stream.
    //
    // The kernel was written for this and never called from here: its own doc says *"`segs` =
    // SPLIT-K, and it is what makes this kernel usable at DECODE"*, and `bt` must be 1 under
    // split-K, which is exactly decode's `b = 1`.
    sb: bool,
    // **`two_level` = the `qsub`/`qsup` scale face** at binding 3 in place of `dm` — half the scale
    // metadata for identical values (`tl_face`, `results/scale-ladder.md`). `sup` shares `dm`'s
    // buffer at a compile-time offset, so the binding LIST below is unchanged and only the module
    // differs. Mutually exclusive with `sb`, which is a different face entirely.
    two_level: bool,
) -> Gemv {
    assert!(
        !(two_level && sb),
        "a projection cannot serve BOTH the two-level (qsub/qsup) and superblock (rowq2s/dsb) \
faces at {m}x{k} — they are different layouts on the same binding"
    );
    let span = if carrier.is_chart() { k / 32 } else { k };
    // **`DEC_COOP=1` — the cooperative-row mapping instead of one-thread-per-row + split-K.**
    // `gemv_coop` has lanes share a row and reduce in the workgroup, so it produces the final
    // value in ONE dispatch with no `s·m` partials to write and re-read. Measured cold (L2
    // evicted, `gemv_coop_bench`): 27.3 vs 33.2 µs per layer's four projections, 1.22x, against
    // a split-K arm timed WITHOUT its partials reduce. `segs` is forced to 1 because the kernel
    // is complete — a consumer that reduces one partial reduces an identity.
    //
    // **Only where split-K was needed.** `segs(m, span) > 1` is exactly the condition "this shape
    // has too few rows to fill the card", which is the problem cooperative lanes solve. Applying
    // it everywhere is measured harm: at m=151936 `lm_head` already has 594 workgroups of pure
    // row parallelism and ran at 874 GB/s, and coop took it to 631 GB/s (97.4 -> 134.8 µs/token)
    // while the four layer gemvs barely moved — which is the whole of the 912 -> 812 tok/s loss
    // the unconditional version measured.
    // The discriminator is ROW PARALLELISM, not split-K. Measured isolated and cold: coop wins at
    // gateup (m=9728, 76 workgroups) even though `segs`=1 there, and LOSES badly at lm_head
    // (m=151936, 1187 workgroups, 874 -> 631 GB/s) — so gating on `segs > 1` excluded a winner and
    // the real condition is "row mapping alone cannot fill the card". 84 SMs on this part;
    // DEC_COOP_MAXWG is the cutoff in workgroups the shipped mapping would launch.
    let coop = carrier.is_chart()
        && envu("DEC_COOP", 0) == 1
        && m.div_ceil(local_wg()) <= envu("DEC_COOP_MAXWG", 256);
    let s = if coop { 1 } else { segs(m, span) };
    // fold: stage1 writes partials directly into y (the consumer sums them). else: partials scratch + stage2.
    let out1 = if s > 1 && !fold { partials } else { y };
    if coop {
        let rpw = envu("DEC_COOP_RPW", 4);
        let lw = envu("DEC_COOP_LOCAL", 64);
        // subgroup 32: NVIDIA's warp. When lanes_per_row lands on one subgroup the reduce is a
        // shuffle with no shared array and no barriers — llama.cpp's CUDA mmvq shape.
        let sg = envu("DEC_COOP_SG", 32);
        let spv = gemv_coop_bytes_sc(m, k, lw, rpw, carrier, sg, two_level);
        let (l1, d1) =
            g.vk.ssbo_set_checked(&spv, &[w, x, out1, dm, xs_sx.0, xs_sx.1], "gemv_coop");
        let pipe = g.vk.pipeline(&spv, l1);
        return Gemv {
            pipe,
            layout: l1,
            dset: d1,
            groups: (m.div_ceil(rpw), 1),
            stage2: None,
            segs: 1,
            bytes: if sb {
                sb_chart_bytes(m, k)
            } else {
                chart_bytes_tl(m, k, carrier, two_level)
            },
            m,
            k,
        };
    }
    let (l1, d1, pipe) = if sb {
        let spv = apeiron::gpu::simt::gemv_dp4a_sb_bytes(m, k, local_wg(), 1, 1, 1, s, Carrier::Q2);
        let (l1, d1) =
            g.vk.ssbo_set_checked(&spv, &[w, x, out1, dm, xs_sx.0, xs_sx.1], "gemv_sb");
        // bt = 1 is REQUIRED under split-K (the kernel asserts the `WorkgroupId.y` claim is the
        // segment, not the batch column); rt/uu stay 1 until a decode tile sweep says otherwise.
        (l1, d1, g.vk.pipeline(&spv, l1))
    } else if carrier.is_chart() {
        let spv = gemv_dp4a_dyn_bytes_sc(m, k, local_wg(), s, carrier, two_level);
        let (l1, d1) =
            g.vk.ssbo_set_checked(&spv, &[w, x, out1, dm, xs_sx.0, xs_sx.1], "gemv_dp4a");
        (l1, d1, g.vk.pipeline(&spv, l1))
    } else {
        let spv = gemv_bytes(m, k, local_wg(), s, Carrier::F16);
        let (l1, d1) = g.vk.ssbo_set_checked(&spv, &[w, x, out1], "gemv_f16");
        (l1, d1, g.vk.pipeline(&spv, l1))
    };
    let stage2 = (s > 1 && !fold).then(|| {
        let spv2 = gemv_bytes(m, s, local_wg(), 1, Carrier::F32);
        let (l2, d2) =
            g.vk.ssbo_set_checked(&spv2, &[partials, ones, y], "gemv_f32_stage2");
        let p2 = g.vk.pipeline(&spv2, l2);
        (p2, l2, d2, (m.div_ceil(local_wg()), 1u32))
    });
    Gemv {
        pipe,
        layout: l1,
        dset: d1,
        groups: (m.div_ceil(local_wg()), s),
        stage2,
        segs: if fold { s } else { 1 },
        bytes: if sb {
            sb_chart_bytes(m, k)
        } else {
            chart_bytes_tl(m, k, carrier, two_level)
        },
        m,
        k,
    }
}

/// **The ROUTED gemv** — `n_used` slots in ONE dispatch, each folding whichever expert
/// `sel[slot]` names.
///
/// No split-K: `gid.y` is the slot, so the two claims on that axis are mutually exclusive
/// (the kernel asserts it). `bytes` is what a token actually MOVES — `n_used` experts' charts,
/// not the whole concatenated tensor — which is the only figure the roofline row can mean here.
///
/// `weighted` binds `swt` at 7 and multiplies the router's mixture weight into the store
/// (vLLM's `MUL_ROUTED_WEIGHT`). It belongs on the DOWN projection only — the gate/up gemv passes
/// `false`, and `swt` is then unread. The weighted slots stay separate rows of `y`; the seg-reduce
/// that already folds split-K partials sums them, so there is no combine dispatch.
///
/// `x_slot` is the ACTIVATION's twin of the same distinction, and it is the down projection's too:
/// gate/up folds the layer's one normed hidden against `n_used` experts, while down folds `n_used`
/// DIFFERENT vectors — the per-slot SwiGLU outputs `silu_mul_q_slot` wrote at `s·(k/4)` words and
/// `s·(k/32)` blocks. Without it every slot reads slot 0's activation.
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
#[allow(clippy::too_many_arguments)]
pub unsafe fn make_moe_gemv(
    g: &GpuCtx,
    carrier: Carrier,
    w: Handle,
    dm: Handle,
    x: Handle,
    xs_sx: (Handle, Handle),
    sel: Handle,
    swt: Handle,
    y: Handle,
    m: u32,
    k: u32,
    n_used: u32,
    weighted: bool,
    x_slot: bool,
) -> Gemv {
    let wpe = (k / carrier.pack()) * m;
    let dmpe = (k / 32) * m;
    let mut bufs = vec![w, x, y, dm, xs_sx.0, xs_sx.1, sel];
    if weighted {
        bufs.push(swt);
    }
    let spv = apeiron::gpu::simt::gemv_dp4a_moe_bytes(
        m,
        k,
        local_wg(),
        carrier,
        wpe,
        dmpe,
        weighted,
        x_slot,
    );
    let (l1, d1) = g.vk.ssbo_set_checked(&spv, &bufs, "gemv_moe");
    let pipe = g.vk.pipeline(&spv, l1);
    Gemv {
        pipe,
        layout: l1,
        dset: d1,
        groups: (m.div_ceil(local_wg()), n_used),
        stage2: None,
        segs: 1,
        bytes: chart_bytes(m, k, carrier) * n_used as u64,
        m,
        k,
    }
}

/// **The 3-trit basis matmul** — three Q2 plane-gemvs (place values {1,3,9} baked into each plane's
/// `dm`) summed into `y` (`dot_plane_sum`). fold=false so each plane fully reduces before the sum;
/// `tmp` is scratch for planes 1–2. The per-node barriers (rec_gemv/rec_step) make the shared
/// `partials`/`tmp` safe. One matmul → 3 gemvs + 2 adds, reusing the proven ternary Q2 kernel.
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
#[allow(clippy::too_many_arguments)]
pub unsafe fn make_gemv3(
    g: &GpuCtx,
    planes: &[(Handle, Handle)],
    x: Handle,
    xs_sx: (Handle, Handle),
    y: Handle,
    tmp: Handle,
    partials: Handle,
    ones: Handle,
    m: u32,
    k: u32,
) -> Vec<Node> {
    let mut out = vec![Node::Gemv(make_gemv(
        g,
        Carrier::Q2,
        planes[0].0,
        planes[0].1,
        x,
        xs_sx,
        y,
        partials,
        ones,
        m,
        k,
        false,
        false,
        false, // planes are their own face; the two-level chart is per-Proj
    ))];
    for pl in &planes[1..] {
        out.push(Node::Gemv(make_gemv(
            g,
            Carrier::Q2,
            pl.0,
            pl.1,
            x,
            xs_sx,
            tmp,
            partials,
            ones,
            m,
            k,
            false,
            false,
            false, // as above
        )));
        out.push(Node::Step(make_step_named(
            g,
            &add_inplace_bytes(m, local_wg()),
            &[y, tmp],
            m.div_ceil(local_wg()),
            1,
            "add_inplace",
        )));
    }
    out
}

/// **The RMSNorm+quant co-reduction folded into the DP4A gemv** (sanguine `FusionHidesLatency`):
/// one dispatch replaces `[rmsnorm_fused_q → gemv_dp4a_dyn]`, the norm's sumsq/absmax hiding behind
/// the gemv's weight transport (the norm rides x-in-shared). `residual = Some(res_segs)` folds the
/// residual branch (split-K partials at `res`) into a NEW stream buffer `x_out` (≠ `x_in`, so every
/// WG writes the identical sum — no cross-WG race); the caller ping-pongs. Grid divisor 256 = the
/// kernel's forced WG (byte-matches rmsnorm's reduction tree). Split-K stage 2 as `make_gemv`.
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
#[allow(clippy::too_many_arguments)]
pub unsafe fn make_fused_gemv(
    g: &GpuCtx,
    carrier: Carrier,
    w: Handle,
    dm: Handle,
    gain: Handle,
    x_in: Handle,
    x_out: Handle,
    res: Handle,
    y: Handle,
    partials: Handle,
    ones: Handle,
    m: u32,
    k: u32,
    eps: f32,
    residual: Option<u32>,
    // **`two_level` = the `qsub`/`qsup` scale face** at binding 4 in place of `dm` (`tl_face`).
    // This path serves `attn_qkv` and `ffn_gateup` whenever `fusenorm` is on — the two largest
    // projections in the stack — so omitting it read a `[sub][sup]` buffer as f16 pairs and the
    // 0.8B emitted token 0 forty times at a healthy tok/s with zero argmax mismatches.
    two_level: bool,
) -> Gemv {
    const FWG: u32 = 256; // the fused kernel forces LocalSize 256 (rmsnorm reduction byte-identity)
    let chart = carrier.is_chart();
    let s = segs(m, if chart { k / 32 } else { k });
    let out1 = if s > 1 { partials } else { y };
    // carrier is the dial: chart binds DM at slot 4 (DP4A); direct (F16) has no DM, so res/x_out
    // shift down one. `gemv_norm_bytes` matches this binding layout by carrier.
    let bufs: Vec<Handle> = match (chart, residual) {
        (true, Some(_)) => vec![w, x_in, gain, out1, dm, res, x_out],
        (true, None) => vec![w, x_in, gain, out1, dm],
        (false, Some(_)) => vec![w, x_in, gain, out1, res, x_out],
        (false, None) => vec![w, x_in, gain, out1],
    };
    let spv = gemv_norm_bytes_sc(m, k, FWG, s, carrier, eps, residual, two_level);
    let (l1, d1) = g.vk.ssbo_set_checked(&spv, &bufs, "gemv_norm");
    let pipe = g.vk.pipeline(&spv, l1);
    let stage2 = (s > 1).then(|| {
        let spv2 = gemv_bytes(m, s, local_wg(), 1, Carrier::F32);
        let (l2, d2) =
            g.vk.ssbo_set_checked(&spv2, &[partials, ones, y], "gemv_f32_stage2");
        let p2 = g.vk.pipeline(&spv2, l2);
        (p2, l2, d2, (m.div_ceil(local_wg()), 1u32))
    });
    Gemv {
        pipe,
        layout: l1,
        dset: d1,
        groups: (m.div_ceil(FWG), s),
        stage2,
        segs: 1,
        bytes: chart_bytes_tl(m, k, carrier, two_level),
        m,
        k,
    }
}

/// **`[DEC-FUSE]` the activation-producing gemv** — [`gemv_actq_module`] wired as a `Gemv` node:
/// the f32 activation source `src` is turned into the int8 chart inside the kernel, so the producer
/// dispatch (`quantize_vec` for o, `silu_mul_q` for down) and its barrier are gone. `fold` keeps the
/// stage-1 partials in `y` for the next fused-norm gemv to reduce, exactly as [`make_gemv`] does.
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
#[allow(clippy::too_many_arguments)]
pub unsafe fn make_actq_gemv(
    g: &GpuCtx,
    carrier: Carrier,
    w: Handle,
    dm: Handle,
    src: Handle,
    y: Handle,
    m: u32,
    k: u32,
    act: ActQ,
    // aux = `(part_m, part_l)` — only for `ActQ::FlashCombine`, where `src` is `part_o`
    aux: Option<(Handle, Handle)>,
    // **`two_level` = the `qsub`/`qsup` scale face** at binding 3 in place of `dm` (`tl_face`).
    // This path serves `o`, `ffn_down` and the delta-net `out` — all three of which the packer can
    // put on that face, so omitting it here would read a `[sub][sup]` buffer as though it were
    // f16 pairs: finite logits, wrong model.
    two_level: bool,
) -> Gemv {
    const FWG: u32 = 256; // gemv_actq forces LocalSize 256 (the shared quantize tree)
    let s = segs(m, k / 32);
    let mut bufs = vec![w, src, y, dm];
    if let Some((a, b)) = aux {
        bufs.push(a);
        bufs.push(b);
    }
    let spv = gemv_actq_bytes_sc(m, k, s, carrier, act, two_level);
    let (layout, dset) = g.vk.ssbo_set_checked(&spv, &bufs, "gemv_actq");
    let pipe = g.vk.pipeline(&spv, layout);
    Gemv {
        pipe,
        layout,
        dset,
        groups: (m.div_ceil(FWG), s),
        stage2: None,
        segs: s,
        bytes: chart_bytes_tl(m, k, carrier, two_level),
        m,
        k,
    }
}

/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles.
pub unsafe fn make_step(g: &GpuCtx, spv: &[u8], bufs: &[Handle], gx: u32, gy: u32) -> Step {
    make_step_named(g, spv, bufs, gx, gy, "step")
}

/// [`make_step`] with the label `DEC_PROF` reports it under.
///
/// # Safety
///
/// `spv` must be a complete SPIR-V module this device can pipeline from, every `bufs` handle a
/// live buffer of `g` ordered to match the shader's bindings, and `gx`/`gy` exactly the
/// workgroup counts the kernel's dispatch math expects — wrong sizes read or write past the
/// buffers.
pub unsafe fn make_step_named(
    g: &GpuCtx,
    spv: &[u8],
    bufs: &[Handle],
    gx: u32,
    gy: u32,
    name: &'static str,
) -> Step {
    let (layout, dset) = g.vk.ssbo_set_checked(spv, bufs, name);
    Step {
        pipe: g.vk.pipeline(spv, layout),
        layout,
        dset,
        groups: (gx, gy),
        name,
        bytes: 0,
        bufs: bufs.len() as u32,
        decls: Vk::storage_binding_count(spv),
    }
}

impl Step {
    /// Declare the bytes this dispatch moves, for the `DEC_PROF` roofline. Chained at the
    /// construction site so the count sits next to the buffers it counts.
    pub fn with_bytes(mut self, b: u64) -> Self {
        self.bytes = b;
        self
    }
}

// DEC_BAR: the inter-dispatch sync formulation. CUDA graphs keep kernels separate and make the
// transition cheap; this measures which correct Vulkan sync is cheapest for the same recorded
// dispatch sequence.
//
// RE-MEASURED 2026-08-15 on the 0.5B tern3 decode (Qwen2.5-0.5B-Instruct, 150 dispatches/token,
// `gpu_decode_bench --gen 128`), because the number this comment used to carry — "~83% barrier,
// NOBAR floor 171µs vs 1018µs" — is STALE and was stale in the optimistic direction:
//   DEC_BAR=0 1097.8 µs | =1 1115.3 | =2 1088.0 | =3 1096.2 | =9 (no barrier, WRONG output) 471.0
// So the floor is 471 µs and NOT 171, the drain is 627 µs = 57% of the token and NOT 83%, and
// modes 0-3 sit inside run-to-run spread — the FORMULATION is not a lever, only the dispatch
// COUNT is. 627 µs over 150 dispatches is ~4.18 µs each, which `DEC_PROF`'s per-shape rows
// corroborate independently: every gemv shape carries ~4-8 µs above its byte cost, and
// flash_partial/fused_rope_kv are ~4 µs each to move ~63 KB and ~1 KB, i.e. ~all overhead.
//   0 = legacy vkCmdPipelineBarrier, global MemoryBarrier (baseline)
//   1 = sync2 vkCmdPipelineBarrier2, global MemoryBarrier2 (different driver path, same semantics)
//   2 = sync2, RAW-only (dst access = SHADER_READ, no WAR): does narrowing the memory hazard help?
//   3 = sync2, execution-only (access 0→0): isolates the drain from any memory op (may be WRONG)
static BAR_MODE: OnceLock<u32> = OnceLock::new();
pub fn bar_mode() -> u32 {
    *BAR_MODE.get_or_init(|| envu("DEC_BAR", 0))
}

/// # Safety
/// Records into a command buffer that must be in the recording state.
pub unsafe fn step_barrier(vk: &Vk, cb: CommandBuffer) {
    match bar_mode() {
        1 => vk.barrier2(
            cb,
            STAGE2_COMPUTE,
            STAGE2_COMPUTE,
            ACCESS2_SHADER_WRITE,
            ACCESS2_SHADER_READ | ACCESS2_SHADER_WRITE,
        ),
        2 => vk.barrier2(
            cb,
            STAGE2_COMPUTE,
            STAGE2_COMPUTE,
            ACCESS2_SHADER_WRITE,
            ACCESS2_SHADER_READ,
        ),
        3 => vk.barrier2(cb, STAGE2_COMPUTE, STAGE2_COMPUTE, 0, 0),
        9 => {
            let _ = (vk, cb);
        } // DEC_BAR=9: NO barrier — WRONG output, measures the compute floor
        _ => vk.barrier(
            cb,
            STAGE_COMPUTE,
            STAGE_COMPUTE,
            ACCESS_SHADER_WRITE,
            ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
        ),
    }
}

/// Returns the number of dispatches recorded (each carries one [`step_barrier`]).
///
/// # Safety
/// Records into a command buffer that must be in the recording state.
pub unsafe fn rec_step(vk: &Vk, cb: CommandBuffer, s: &Step) -> u32 {
    (vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, s.pipe);
    (vk.bind_sets)(
        cb,
        PIPELINE_BIND_POINT_COMPUTE,
        s.layout,
        0,
        1,
        &s.dset,
        0,
        std::ptr::null(),
    );
    (vk.dispatch)(cb, s.groups.0, s.groups.1, 1);
    step_barrier(vk, cb);
    1
}

/// Returns the number of dispatches recorded (each carries one [`step_barrier`]).
///
/// # Safety
/// Records into a command buffer that must be in the recording state.
pub unsafe fn rec_gemv(vk: &Vk, cb: CommandBuffer, gm: &Gemv) -> u32 {
    (vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, gm.pipe);
    (vk.bind_sets)(
        cb,
        PIPELINE_BIND_POINT_COMPUTE,
        gm.layout,
        0,
        1,
        &gm.dset,
        0,
        std::ptr::null(),
    );
    (vk.dispatch)(cb, gm.groups.0, gm.groups.1, 1);
    step_barrier(vk, cb);
    if let Some((p2, l2, d2, g2)) = &gm.stage2 {
        (vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, *p2);
        (vk.bind_sets)(
            cb,
            PIPELINE_BIND_POINT_COMPUTE,
            *l2,
            0,
            1,
            d2,
            0,
            std::ptr::null(),
        );
        (vk.dispatch)(cb, g2.0, g2.1, 1);
        step_barrier(vk, cb);
        return 2;
    }
    1
}

// ═══════════════════════════════════════════════════════════════════════════════════════════════
// GpuDecode — the SERVED decode context (`[STACK-SPLIT]`'s missing half)
// ═══════════════════════════════════════════════════════════════════════════════════════════════

use crate::serve::model::{Model, Proj, ProjOffload};

/// A device-resident decode context that produces **host logits per token**, so everything `Engine`
/// layers on top of the CPU path — sessions, the cold store, the recall vote, the ridge adapter —
/// rides it unchanged. This is what `[STACK-SPLIT]` said was missing: *"attention exists on both
/// paths; serving exists only on the CPU one."*
///
/// **Difference from `examples/simt_decode`, and it is deliberate.** That driver self-feeds on the
/// device (GPU argmax writes `params[1]`, the next embed gather reads it) so the token never leaves
/// the GPU — which is why it is fast, and why it cannot serve: nothing above it can see a
/// distribution. Here the chain stops at `logits`, which is a HOST-VISIBLE mapped buffer, and the
/// host reads the full vocab row. The cost is one submit/wait per token (~130 µs) plus the read of
/// an already-mapped buffer — ~1% of an 8B token, ~8% of a 0.5B one. Sampling, the recall gate and
/// the adapter all need the distribution, so this is not optional.
///
/// **⚠ ONE CONTEXT PER SESSION, and that means one weight upload per session** (~140 ms and ~0.4 GB
/// at 0.5B; ~6.6 GB at 8B). KV must be per-session to be correct, and the weights currently ride
/// along with it. The right split is shared weights + per-session KV; until that lands the GPU path
/// is effectively SINGLE-SESSION on this box, which is enough for the `AC-PRODUCT` measurement and
/// is stated rather than discovered later.
///
/// **Scope: the tern3 production path** (chart carrier on DP4A, `fusenorm`/`fold` off exactly as
/// `simt_decode` forces them for tern3, dense attention). The knot/sparse selector and the f16
/// carriers stay in the benchmark driver until this is measured; that is a deliberate narrow first
/// cut, not an oversight.
pub struct GpuDecode {
    pub(crate) vk: Vk,
    cb: CommandBuffer,
    pub(crate) logits_map: *mut f32,
    pub(crate) params_map: *mut u32,
    /// The FINAL NORMALIZED HIDDEN, read back alongside the logits. Without this the whole AC3 side
    /// is dead on the GPU path: `SessionRidge::learn` needs `(hidden, next)`, so a `None` hidden
    /// silently disables the per-session weight carry — measured as `[ttl] ledger observations
    /// folded: 0` in the first 90-turn `AC-PRODUCT` run. The chart path's `final_rms` only emits the
    /// QUANTIZED hidden (into `xq`, for the lm_head), so a second small norm writes the f32 copy.
    hidden_map: *mut f32,
    /// the DEVICE-computed greedy token for the step just run (`[DEC-ARGMAX]`)
    argmax_map: *const u32,
    pub(crate) vocab: usize,
    hidden: usize,
    hout: Vec<f64>,
    /// **The delta-net's carried state, so it can be CLEARED between sequences.**
    ///
    /// `(handle, bytes)` for every recurrent layer's `recur` (the `[n_v_heads][hd][hd]` transposed
    /// state) and `cst` (the conv history). Retained because nothing else can reach them: the
    /// `DnG` structs are local to `new` and the recorded chain holds descriptor sets, not buffers.
    ///
    /// Without a reset the carry survives across sequences, and every metric stays healthy while
    /// the model answers from the previous one. MEASURED through the SERVER, 2026-08-17: the first
    /// request after startup is correct and later ones return `''`, `'4user.'`, or
    /// `'<|im_start|>user.4'` — that `4` being the answer to a `2+2` request several minutes
    /// earlier, and `<|im_start|>` a raw template token. The same defect had already been caught
    /// three times in the examples (chunked scoring, generation-after-scoring, multi-window
    /// perplexity) and asserted against rather than fixed; `gpu_bits`' `GB_GEN` assert names it.
    recur_bufs: Vec<(Handle, u64)>,
    /// **The qwen4 (hc) chain** — per-stage segments and their host seam windows. `None` on the
    /// dense/hybrid chain, whose one command buffer `step` replays; `Some` when `new` dispatched
    /// to [`GpuDecode::new_qwen4`], and then `step_qwen4` is the only valid step entry.
    pub(crate) q4: Option<Qwen4Chain>,
    /// **The qwen4 chain's KV tier** (Orca item 579): `None` on the full-resident incumbent and on
    /// the dense chain; `Some` when the attention layers' store planes live on the host and a
    /// compact device pool serves the QSA cut's kept list.
    pub(crate) kv_tier: Option<KvTierDev>,
    /// **The two-backends capture** (Orca item 579): the capture layer's staging, and the read once
    /// taken. `None` unless `model::kv_tier::set_kv_capture` armed one before the build.
    pub(crate) kv_capture: Vec<KvCaptureDev>,
    /// max positions the K/V caches were sized for
    pub tmax: u32,
    /// **Dispatches recorded into the one replayed command buffer** — the per-token dispatch count,
    /// counted at record time rather than estimated. `[DEC-BAR]`'s whole thesis is that this number
    /// times the barrier drain IS the token, so it must be reported, not remembered.
    pub n_disp: u32,
    /// Barriers recorded (one per dispatch under `rec_step`/`rec_gemv`).
    pub n_bar: u32,
    /// cumulative µs in `vkQueueSubmit` + fence wait — the DEVICE half of a step
    pub t_gpu: f64,
    /// cumulative µs copying the vocab logit row + the hidden out of host-visible device memory —
    /// the price the SERVED path pays that `simt_decode`'s on-device argmax does not
    pub t_read: f64,
    /// steps counted into `t_gpu`/`t_read`
    pub n_step: u64,
    /// **The batched-prefill bridge's bookkeeping** (`SERVEFOLD_GPU_PREFILL`): identity of the
    /// `CpuState` mirror the device caches were last seeded from (its address as `usize`), and how
    /// many positions the caches hold for it. `advance_h`'s Gpu arm reads both to decide whether a
    /// [`GpuDecode::seed_kv`] is owed before stepping. With the bridge off they only ever track.
    pub owner: usize,
    pub dev_len: usize,
    /// per-layer KV cache handles `(kcq, sk, vc)` — kept out of the forgotten graph so
    /// [`GpuDecode::seed_kv`] can target them after construction
    kv_handles: Vec<(Handle, Handle, Handle)>,
    /// the staging window (host-visible), kept from construction for the seed uploads
    stage_buf: Handle,
    stage_ptr: *mut u8,
    /// one re-recordable command buffer for seeds (the pool has RESET_COMMAND_BUFFER)
    seed_cb: CommandBuffer,
    layers: usize,
    nkv: usize,
    hd: usize,
    /// `DEC_PROF=1`: the timestamp pool recorded into the chain, the label per dispatch, the
    /// running per-dispatch µs, and how many steps were summed. `None` when disarmed, and then
    /// the chain is byte-identical to production.
    qpool: Option<QueryPool>,
    /// mapped `[fill count per kv-head | overflow count per kv-head]`
    pool_nfill_map: *mut u32,
    /// running sum of blocks filled per step, for the DEC_PROF row
    pfills: f64,
    plabels: Vec<String>,
    /// bytes each ticked dispatch moves, parallel to `plabels` — the roofline's denominator
    pbytes: Vec<u64>,
    ptotals: Vec<f64>,
    pticks: u64,
    /// cumulative µs in [`GpuDecode::seed_kv`] (pack + upload), and seeds counted
    pub t_seed: f64,
    pub n_seed: u64,
}

// SAFETY: `GpuDecode` owns its Vulkan context and its two mapped host-visible buffers exclusively —
// nothing else holds a copy of `logits_map`/`params_map`, and the recorded command buffer is only
// ever submitted through `&mut self`. So the whole object can MOVE between threads (the server hands
// a session to a worker thread), which is `Send`.
//
// It is deliberately NOT `Sync`: two threads calling `step` concurrently would race the shared
// `params`/`logits` buffers and interleave submits on one queue. `&mut self` on `step` is what
// forbids that, and the type must not gain a `&self` stepping method without a queue lock.
unsafe impl Send for GpuDecode {}

impl GpuDecode {
    /// Build the device context for `model`, sized for `tmax` positions. `None` if Vulkan is
    /// unavailable or the model was loaded without its GPU face.
    ///
    /// **This mirrors `simt_decode`'s LIVE path, which is the chart (DP4A) route with `tern3: false`.**
    /// That driver's own note is load-bearing: *"tern3 now IS a Q8 chart (the coupled code as one int8
    /// dot) — run it through the normal Q8 path; the 3-plane decode machinery below is superseded."*
    /// The `make_gemv3` plane path is kept in this file only as the select-substrate reference; `Proj.planes`
    /// is empty on every loader, so building on it would panic. Recorded because a first cut of this
    /// function did exactly that and the gate caught it.
    pub fn new(model: &Model, tmax: u32) -> Option<GpuDecode> {
        // ── THE QWEN4 (hc) CHAIN IS A DIFFERENT GRAPH ─────────────────────────────────────────
        // `cfg.hc > 1` cannot ride the single-recorded-cb chain below: its residual is `hc`
        // streams mixed per layer boundary, its norms are the hc modules, and its routed experts
        // may live on disk. `new_qwen4` builds the split-segment chain with the host seams; this
        // body stays byte-identical for the dense/hybrid models it serves.
        if model.cfg.hc > 1 {
            return Self::new_qwen4(model, tmax);
        }
        let c = &model.cfg; // The GPU face is `words`/`dm`; `pack_lean` DROPS it unless SERVEFOLD_GPU_FACE is set, and the
                            // resulting empty upload is the `[AC4-LOADER]` trap — every logit 0.0000 at a record tok/s.
                            // Refuse to build rather than reproduce it.
                            //
                            // **Asked of the projection the layer ACTUALLY carries.** This read `layers[0].qkv`, which on
                            // a hybrid checkpoint is empty by construction — layer 0 there is recurrent and its
                            // projections live in `dn`. So the probe reported "no GPU face" for a model whose face was
                            // fully packed, and the refusal was indistinguishable from the real one it exists to catch.
        let no_face = |l: &crate::serve::LayerW| match l.dn.as_ref() {
            Some(d) => d.qkv.words.is_empty(),
            None => l.qkv.words.is_empty(),
        };
        if model.layers.first().map(no_face).unwrap_or(true) {
            eprintln!(
                "gpu: model has no GPU face (words/dm empty) — set SERVEFOLD_GPU_FACE=1 with the lean loader"
            );
            return None;
        }
        // **And the face must be the carrier this decode READS.** The emptiness check above is not
        // sufficient: `--carrier f16|q8|q2` all produce a NON-empty `words`, in a layout the Q4
        // chart below (`let carrier = Carrier::Q4`) misreads. Measured 2026-08-15, every one of
        // them ran to completion and reported a FAST number on garbage — f16 969.3 tok/s emitting
        // "!!!!!!!!", q8 906.2 emitting '",__",__', q2 1064.8 emitting " */" — which is the
        // `[AC4-LOADER]` trap wearing a different hat, and the reason a speed result must never be
        // reported without looking at what the model said. `carrier_of` reads the packing ratio,
        // so this refuses on the actual layout rather than on the flag that was passed.
        // ── DECODE HAS NO SUPERBLOCK KERNEL, AND THE OLD CODE SERVED GARBAGE AT 100 TOK/S ───────
        // `GpuPrefill` reads the `rowq2s`/`dsb` face (it dispatches `q2sb_gpu_chart`'s transpose);
        // `GpuDecode`'s kernels are per-32 DP4A, one scale per 32 weights, and the superblock chart
        // carries one per 256. Nothing checked, and the per-32 face of an sb projection is EMPTY, so
        // every such upload became a 4-byte placeholder.
        //
        // MEASURED on Qwen3-30B-A3B under SERVEFOLD_Q2SB=1: 102.7 tok/s, 0 device-vs-host argmax
        // mismatches, emitting token 102221 (`陵`) forty-eight times. The SAME carrier on the CPU
        // writes coherent English, which is what localizes it to this path rather than to the
        // quantiser. Transposing the bytes in at upload time does not help — measured too: it moved
        // the output from one repeated token to varied nonsense, because the KERNEL still reads a
        // scale every 32 weights.
        //
        // So this refuses, and `Engine` falls back to the CPU path with its reason on stderr. A
        // superblock decode kernel is real work; serving `陵` at a record tok/s is not a stopgap.
        // The four DENSE layer projections now dispatch `gemv_dp4a_sb_bytes` when their face is the
        // superblock one. Three places still cannot, and each would fail SILENTLY rather than loudly,
        // so they are refused by name:
        //
        //   * ROUTED EXPERTS — `gemv_dp4a_moe_bytes` is the only routed gemv and it reads the per-32
        //     chart. There is no superblock routed kernel at all; that is a kernel to write, not a
        //     dispatch to wire.
        //   * the LM HEAD and EMBED — the head's upload falls back to the TIED embedding when
        //     `words` is empty, which an sb head would silently take. `carrier_of` already promotes
        //     `embed` unconditionally, so in practice this means keeping `lm` in SERVEFOLD_Q2_KEEP.
        let ex_sb = model.layers.iter().any(|l| {
            l.experts
                .iter()
                .filter_map(|s| s.resident())
                .any(|e| sb_face(&e.gateup) || sb_face(&e.down))
        });
        let head_sb_face = model.lm.as_ref().map(sb_face).unwrap_or(false) || sb_face(&model.embed);
        // ── AND A TIERED MODEL IS REFUSED TOO, FOR A DIFFERENT REASON WORTH WRITING DOWN ────────
        // `SERVEFOLD_MOE_TIERS` may leave experts as file locations. The device path does not
        // fetch in this slice, and the routed gemv's `words_per_expert` stride assumes ALL of a
        // layer's experts were concatenated — uploading only the residents would serve a partial
        // expert set silently. Refuse the way the superblock path refuses: `Engine` falls back to
        // the CPU path with the reason on stderr, and the fetch runs there.
        if model.layers.iter().any(|l| l.has_on_disk_experts()) {
            // Unreachable for a qwen4 (hc > 1) checkpoint — `new` dispatched those to
            // `new_qwen4`, whose host seams fetch and pool — before this line. What remains
            // here is the dense/hybrid chain, which still does not fetch.
            eprintln!(
                "gpu: a tiered model (SERVEFOLD_MOE_TIERS) keeps some experts as file locations; \
the dense/hybrid device chain does not fetch them (the qwen4/hc chain does — its routed layers \
are host seams). Serving on the CPU path, where the fetch runs."
            );
            return None;
        }
        // ── AND THE DENSE PROJECTIONS TOO, FOR A REASON WORTH WRITING DOWN ──────────────────────
        // Swapping in `gemv_dp4a_sb_bytes` is NOT sufficient, which cost a full wiring pass to
        // learn. The kernel is correct — `q2sb_gpu` gates it at argmax MATCH on four shapes — but
        // its last two bindings are `quantize_sb`'s `(s, y)`, a SUPERBLOCK activation quantisation
        // with its own scale-and-sum semantics. The decode chain feeds `(xs, sx)` from the per-32
        // `actq`, which are different quantities under the same names. Dispatched that way on
        // Llama-3.2-3B it ran, agreed with itself (0 device-vs-host mismatches) and emitted
        // `iqueriqueriquer…` at 179 tok/s.
        //
        // So the superblock decode path needs TWO things that do not exist, not one wiring change:
        //   1. a device-side `quantize_sb` stage in the chain, feeding the two activation streams;
        //   2. a ROUTED superblock gemv — `gemv_dp4a_moe_bytes` is the only routed kernel and it
        //      reads the per-32 chart, so MoE experts have no superblock path at all.
        // `make_gemv`'s `sb` argument and `sb_chart_bytes` are kept: they are the half that IS
        // right, and the next attempt starts from them rather than from this discovery again.
        let dense_sb = model
            .layers
            .iter()
            .any(|l| sb_face(&l.qkv) || sb_face(&l.o) || sb_face(&l.gateup) || sb_face(&l.down));
        if ex_sb || head_sb_face || dense_sb {
            eprintln!(
                "gpu: {} carries the SUPERBLOCK chart and has no decode kernel that reads it \
(the four dense layer projections do). Refusing rather than emitting one token forever at a record \
tok/s — keep `lm` in SERVEFOLD_Q2_KEEP, or serve this model without SERVEFOLD_Q2SB.",
                if ex_sb {
                    "the routed experts"
                } else if head_sb_face {
                    "the lm head/embed"
                } else {
                    "the dense projections"
                }
            );
            return None;
        }
        // Same correction as `no_face` above: on a hybrid checkpoint layer 0's `qkv` is empty and
        // the carrier that decides the chain is the RECURRENT block's own fused qkv.
        let carrier_probe = |l: &crate::serve::LayerW| match l.dn.as_ref() {
            Some(d) => carrier_of(&d.qkv),
            None => carrier_of(&l.qkv),
        };
        let Some(Some(chart_carrier)) = model.layers.first().map(carrier_probe) else {
            eprintln!(
                "gpu: decode needs a (words, dm) DP4A chart — this model's face is not one \
(f16?). Refusing rather than emitting zeros at a record tok/s; load q8, q4, q2 or tern3."
            );
            return None;
        };
        let vk = unsafe { Vk::load() }.ok()?;
        let (stage_buf, stage_mem) = unsafe {
            vk.buffer(
                STAGE_CAP as u64,
                BUFFER_USAGE_TRANSFER_SRC,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
        }?;
        let g = GpuCtx {
            vk: &vk,
            stage_buf,
            stage_ptr: unsafe { vk.map(stage_mem) }.cast::<u8>(),
            alloc: std::cell::Cell::new(0),
            charts: std::cell::Cell::new(0),
            tl_taken: std::cell::Cell::new(0),
            disk_bytes: std::cell::Cell::new(0),
        };

        // **The carrier is the model's, not a constant.** Every kernel below is already
        // carrier-parametric — `dpw = pack/4` drives the activation deinterleave, `gemv_dp4a_dyn`
        // takes the carrier, `rmsnorm_add_q_seg` takes `dpw` — so pinning it to Q4 was the ONLY
        // thing making q8 and q2 emit garbage: the loader packed 4 or 16 codes per word and the
        // decode read 8. tern3 still rides Q4/DP4A (`TernaryDP4A.int4_is_three_trits`), which is
        // why that path was the one that worked.
        let carrier = chart_carrier;
        // ── THE ROUTED GEMV'S CARRIER IS THE EXPERTS', NOT `qkv`'s ──────────────────────────────
        // `chart_carrier` is read off `l.qkv` (above), and under a MIXED keep set that is a
        // DIFFERENT carrier from the experts': `SERVEFOLD_Q2_KEEP=qkv,o,lm` holds qkv at Q4 while
        // the experts pack at Q2. The routed gemv's stride is `(k / carrier.pack()) * m`, so it
        // then walked the concatenated expert charts at 8 weights per u32 where they were laid down
        // at 16 — every expert past the first read from the middle of its predecessor.
        //
        // MEASURED on the tiny 128-expert / top-8 reproducer, two layers, q2:
        //   keep = "qkv,o,lm" (qkv Q4, experts Q2) : argmax 0/8, max rel dev 4.55e0
        //   keep = ""         (uniform Q2)         : argmax 8/8, max rel dev 1.30e-1
        // and that is the whole of Qwen3-30B-A3B emitting one token forever at 98 tok/s.
        //
        // `moe_gemv_check` could not see it: a standalone gate builds ONE carrier, so the stride it
        // passes and the stride the data was packed at are the same by construction. Same shape as
        // the `x_slot` finding this file already records — a gate degenerate along an axis cannot
        // see indexing bugs on that axis, and "the two carriers differ" is such an axis.
        // **The carrier a projection is READ at — required where it is read, inert where it is not.**
        //
        // `carrier_of(p).unwrap_or(carrier)` was written at eleven sites, and it conflates two
        // situations that could not be more different. A projection that is genuinely ABSENT (a
        // recurrent layer's `qkv`, a routed layer's dense `gateup`, a model with no experts) has no
        // carrier and nothing dispatches over it — the value is inert. A projection that is PRESENT
        // and whose chart declares no carrier is a pack this decode cannot read, and substituting
        // the model's carrier there sets the gemv's stride to `k / carrier.pack()` for the wrong
        // pack: every row read from the middle of its predecessor. This file already measured that
        // exact substitution at **0/8 argmax and 4.75e0 deviation** on the 128-expert reproducer,
        // catastrophic precisely when two projections disagree.
        //
        // So: `req` panics on a non-empty Proj with no declared carrier, and `inert` is the name a
        // reader sees when the fallback is the correct answer.
        let req = |p: &Proj, what: &str| -> Carrier {
            carrier_of(p).unwrap_or_else(|| {
                panic!(
                    "gpu: {what} is a {}x{} projection whose chart declares NO carrier — its pack \
width is unreadable and substituting the model's ({carrier:?}) would set the gemv stride for a \
different pack. Refusing.",
                    p.m, p.k
                )
            })
        };
        // the model carrier, standing in for a projection that does not exist on this layer kind
        let inert = carrier;
        let expert_carrier = model
            .layers
            .iter()
            .find_map(|l| l.experts.iter().find_map(|s| s.resident()))
            .map(|e| req(&e.gateup, "an expert gateup"))
            .unwrap_or(inert);
        // Reported once, not acted on here — every gemv now takes its OWN projection's carrier from
        // `LayerG`, so a mix is served correctly rather than merely detected. The line stays because
        // a mixed keep set is worth seeing in a log when a number looks off.
        if expert_carrier != carrier {
            eprintln!(
                "gpu: routed experts carry {:?} where the dense projections carry {:?} (a mixed \
SERVEFOLD_Q2_KEEP) — dispatching the routed gemv at the EXPERTS' pack width.",
                expert_carrier, carrier
            );
        }
        // **Per-projection carriers.** A native-ternary model is ternary in its LAYERS and full
        // precision at the head: Bonsai's layers are a Q2 chart while embed/lm_head are Q4, and
        // BitNet keeps embed_tokens BF16 the same way. Pinning one carrier for the whole model
        // read the head's chart with the layers' packing and served <unk> at 1290 tok/s. Each is
        // now read at the carrier its OWN chart declares; on a uniform model all three coincide
        // and nothing changes (Qwen stays byte-identical).
        let embed_carrier = req(&model.embed, "embed");
        // A tied-embedding checkpoint has no separate `lm` chart, and the head IS `embed` — so
        // `embed_carrier` is the right answer, not a fallback. Where `lm` exists and carries a GPU
        // face it must declare its own.
        let lm_carrier = match model.lm.as_ref().filter(|lm| !lm.words.is_empty()) {
            Some(lm) => req(lm, "lm_head"),
            None => embed_carrier,
        };
        let (hidden, dff, vocab) = (c.hidden as u32, c.dff as u32, c.vocab as u32);
        let (nh, nkv, hd) = (c.nh as u32, c.nkv as u32, c.hd as u32);
        let (qn, kn) = (nh * hd, nkv * hd);
        // ── THE GATED q PROJECTION IS WIDER THAN `qn + 2·kn` ────────────────────────────────────
        // `attn_output_gate` makes `q_proj` emit `[q(hd), gate(hd)]` PER HEAD, so the projection's
        // row count is `2·qn + 2·kn` and `qkv_m` — which was computed, not read off the weights —
        // was short by `qn`. `qkv_m` stays the POST-SPLIT width, because that is what rope, qk_norm
        // and flash all address; `qkv_m_proj` is what the gemv actually produces.
        let attn_gate = c.attn_gate;
        // `partial_rotary_factor` — the number of head dims that carry positional structure. Zero
        // in the config means "all of them"; every dense model this file has served has
        // `rope_dims == hd` and emits the identical module it always did.
        let rope_dims = if c.rope_dims == 0 {
            hd
        } else {
            c.rope_dims as u32
        };
        // FLOOR PROBES, wrong output by construction, for isolating which of the three new
        // attention mechanisms a divergence lives in: `DEC_FULLROPE=1` rotates the whole head,
        // `DEC_NOATTNGATE=1` drops the output gate. Each answers one question and neither is a
        // serving mode.
        let rope_dims = if envu("DEC_FULLROPE", 0) == 1 {
            hd
        } else {
            rope_dims
        };
        let no_attn_gate = envu("DEC_NOATTNGATE", 0) == 1;
        let qkv_m = qn + 2 * kn;
        let qkv_m_proj = if attn_gate { 2 * qn + 2 * kn } else { qkv_m };
        let scale = 1.0f32 / (hd as f32).sqrt();
        let dpw = carrier.pack() / 4;
        // The lm_head reads the activation chart `final_rms` writes, and the chart's DEINTERLEAVE
        // is a function of the carrier (`dpw` phases per word). With a Q2 layer stack and a Q4
        // head those differ (4 vs 2), so the final norm must quantize for the HEAD's carrier, not
        // the layers'. Identical on a uniform model.
        let dpw_lm = lm_carrier.pack() / 4;

        unsafe {
            let embed_w = g.up_u32(&model.embed.words);
            let embed_dm = if model.embed.dm.is_empty() {
                g.dev(4)
            } else {
                g.up_u32(&model.embed.dm)
            };
            // **The lm head takes the two-level face; the EMBED cannot.** `embed`'s forward is a
            // gather out of the same `dm` buffer, and that kernel reads f16 pairs — so converting
            // it needs `embed_chart` too. An UNTIED `lm` is its own Proj with no such reader, and
            // at Qwen3.8-27B it is 1.27 G weights: 0.5 bits/weight there is 0.08 GB, which on a
            // card with ~12.0 GB actually free (3.6 GB is the desktop and browser) is the
            // difference between a recipe fitting and `vkAllocateMemory failed: VkResult -2`.
            let (lm_w, lm_dm, lm_tl) = match &model.lm {
                Some(lm) if !lm.words.is_empty() => {
                    let tl = tl_face(lm);
                    g.charts.set(g.charts.get() + 1);
                    if tl {
                        g.tl_taken.set(g.tl_taken.get() + 1);
                        let (sub, sup) = apeiron::gpu::simt::q4_sub8_gpu_chart(
                            &lm.qsub,
                            &lm.qsup,
                            lm.m,
                            lm.k / 32,
                        );
                        let buf = apeiron::gpu::nn::two_level_chart_buffer(&sub, &sup);
                        (g.up_u32(&lm.words), g.up_u32(&buf), true)
                    } else {
                        (
                            g.up_u32(&lm.words),
                            if lm.dm.is_empty() {
                                g.dev(4)
                            } else {
                                g.up_u32(&lm.dm)
                            },
                            false,
                        )
                    }
                }
                // tied: `lm` IS `embed`, and the gather owns the face
                _ => (embed_w, embed_dm, false),
            };
            let final_norm = g.up_f32(&model.final_norm);

            // ── THE GPU COLD PATH (the "knot") ───────────────────────────────────────────────
            // `theta_scan` → `theta_select` → `flash_partial(knot=true)` is the device twin of
            // `cpu_hidden_cold`'s ball-index gather: the block bound
            // `ub_b = scale·(⟨q⁺,max_b⟩ + ⟨q⁻,min_b⟩) ≥ ⟪q,k⟫` (`SparseSelection.dot_ball_bound`)
            // ranks blocks without touching a key, `theta_select` cuts them by the
            // participation-ratio heavy rule (`heavy_count_le_PR`, closed form via
            // `heavy_cut_is_score_threshold`), and the flash pair attends over the kept set only.
            //
            // ⚠ EVERY KERNEL BELOW ALREADY EXISTED AND NONE HAD EVER BEEN DISPATCHED.
            // `simt_nn/mod.rs:1493-1506` constructs `thetascan`/`thetaselect`/`flashpartialknot`
            // for SPIR-V validation and stops there; nothing in `serve/` referenced them, and
            // `fused_rope_kv` was called with `blk = 0` so the summaries they read were never even
            // built. This wiring is therefore their FIRST run, which is why the default is the
            // equivalence gate rather than the win: `DEC_KNOT_CUT=0` makes `theta_select` keep
            // every content block, and the shader's own doc states that case is byte-identical to
            // dense. Prove that, THEN turn the cut on and let the tail cost show up in MRCR-8.
            let knot = envu("DEC_KNOT", 0) == 1;
            let blk_knot: u32 = envu("DEC_KNOT_BLK", 64);
            let knot_cut = envu("DEC_KNOT_CUT", 0) == 1;
            let nb_knot = if knot { tmax.div_ceil(blk_knot) } else { 0 };
            // Knot-only: a dense read would stream the entire window over the bus every token.
            //
            // ⛔ AND IT IS NOT SHIPPABLE AS IT STANDS — MEASURED 2026-08-12. It buys DECODE (92.2
            // tok/s vs 107.9, ~15%, for 4.16 GiB off the card) and it DESTROYS PREFILL: 422 tokens
            // in 123.9 s and 828 in 241.1 s, i.e. **3.4 tok/s against ~505 device-resident**, ~150x.
            // An 18k prompt does not return inside an hour and a half. The cause is structural, not
            // a tuning miss: the knot governs the DECODE read, while `attn_prefill` is dense by
            // construction — it must build the KV — so every position it writes and re-reads now
            // crosses PCIe into write-combined host memory.
            //
            // The fix is the split the CPU path already has and this does not: `cold_seal_range`'s
            // SPILL-AT-SEAL. Hot recent window stays device-local so prefill and the local read pay
            // VRAM speed; only the SEALED horizon moves to host, where the knot's gather is the only
            // thing that touches it. That is `SERVEFOLD_COLD_DISK`'s shape (ROADMAP item 2), ported
            // to the device tier. Until then this flag is a MEASUREMENT, not a mode.
            let compact = knot && envu("DEC_KNOT_COMPACT", 0) == 1;
            // POOL CAPACITY IS DERIVED. `ColdTierDecode.victims_suffice_iff_pool_covers_shortlist`
            // is an IFF: the free slots plus the resident-but-unwanted ones absorb the misses
            // exactly when P >= |kept|. theta_select's cut is not budgeted (its content face is the
            // participation-ratio heavy rule), so the only sound bound on |kept| is every block —
            // `DEC_KNOT_POOL` trades that soundness for VRAM and is the one dial here, defaulting
            // to the whole thing so the default is correct rather than cheap.
            // nb_knot is 0 with the knot off, and clamp(1, 0) panics — the dense path must not
            // pay for a flag it never reads.
            let pblk = envu("DEC_KNOT_POOL", nb_knot.max(1)).clamp(1, nb_knot.max(1));
            let ppos = pblk * blk_knot;
            let maxfill = pblk; // a step cannot miss more blocks than the pool holds
            if compact {
                // A pool smaller than the block count IS now legal, because `theta_select` takes
                // the pool as a BUDGET and bisects its threshold up until `|kept| ≤ P`
                // (`victims_suffice_iff_pool_covers_shortlist`, an IFF — `P ≥ |sel|` is exactly
                // the condition, necessary and sufficient). It used to be refused in prose here:
                // "the cut is UNBUDGETED … MEASURED: gpugate 5/6 at the full pool, 0/6 at 12 and
                // at 8". The floor that remains is structural rather than statistical: sink and
                // local ride unconditionally, so no threshold can go below them.
                let floor = envu("DEC_KNOT_SINK", 1) + envu("DEC_KNOT_LOCAL", 2);
                if pblk < floor {
                    eprintln!(
                        "gpu: DEC_KNOT_POOL={pblk} is below the unconditional sink+local floor \
{floor} — no threshold can bring the selection under it. Raise the pool or lower \
DEC_KNOT_SINK/DEC_KNOT_LOCAL."
                    );
                    return None;
                }
                println!(
                    "gpu: COMPACT pool {pblk} blocks ({ppos} positions) per layer, \
{:.1} MiB of KV resident vs {:.1} dense",
                    (nkv * ppos * (hd / 4 * 4 + hd * 2 + 4)) as f64 * c.layers as f64
                        / (1 << 20) as f64,
                    (nkv * tmax * (hd / 4 * 4 + hd * 2 + 4)) as f64 * c.layers as f64
                        / (1 << 20) as f64,
                );
            }
            let pool_fills = compact.then(|| g.dev((nkv * maxfill) as usize * 2 * 4));
            // 2·nkv: the per-head fill count, then the per-head OVERFLOW count. HOST-VISIBLE so
            // DEC_PROF reports the fills actually moved — the whole point of this harness is that
            // a cost is measured rather than inferred from a cap.
            let (pool_nfill, pool_nfill_map) = if compact {
                let (b, m) = vk
                    .buffer(
                        (nkv as u64) * 2 * 4,
                        BUFFER_USAGE_STORAGE,
                        MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
                    )
                    .expect("pool_nfill");
                (Some(b), vk.map(m).cast::<u32>())
            } else {
                (None, std::ptr::null_mut())
            };
            let hostkv = knot && envu("DEC_KNOT_HOSTKV", 0) == 1;
            // ── `DEC_KV_V8=1`: the V plane at int8, as K and every other tier already store it ──
            // `vc = kn·tmax·2` against `kcq = kn·tmax` made V 66% of the KV, which at 1M positions
            // on the 27B is 51.81 GB against 34.90 — the difference between fitting this box's RAM
            // and not (`knot_preflight`). `CpuState` has `vc: Vec<i8>` + `vs: Vec<f32>`, the disk
            // tier's record is `block·(2·hd+8)`, and `GpuPrefillStack` carries a `vs` plane; the
            // decode KV was the only widener, and `seed_kv` had to dequantize-and-rewiden per
            // element to feed it. OFF by default so every recorded run reproduces byte-identically.
            let v8 = envu("DEC_KV_V8", 0) == 1;
            if v8 && compact {
                // `pool_fill` moves V as opaque u32 words into a pool with a `psk` and no `psv`, so
                // an int8 V there would be scored against a scale that is not present. Refused by
                // name — the same class as `[AC4-LOADER]`, where the wrong plane still emits tokens.
                eprintln!(
                    "gpu: DEC_KV_V8 has no COMPACT-pool form yet (pool_fill needs a psv plane \
beside psk) — run without DEC_KNOT_COMPACT."
                );
                return None;
            }
            if v8 && gpu_prefill_on() {
                // `seed_kv` packs the mirror's int8 V into f16 for the device (it is the ONLY
                // consumer that has to widen, and with `v8` the widening is exactly what is being
                // removed). Its staging geometry — `per_layer`, the region offsets — is sized for
                // 2 bytes per element and there is no scale region. Refused rather than left to
                // write a half-length V that decodes as fluent garbage from turn 2, which is the
                // failure `session_generate_stream`'s MIRROR HOLE note already records once.
                eprintln!(
                    "gpu: DEC_KV_V8 with SERVEFOLD_GPU_PREFILL — `seed_kv` still stages V as f16 \
and has no scale region. Run one or the other until seed_kv carries the int8 plane."
                );
                return None;
            }
            if v8 {
                eprintln!(
                    "gpu: KV V plane at int8 (DEC_KV_V8=1) — 2x less V, and NOT bit-identical to the f16 path"
                );
            }
            // The KV footprint, PRINTED on every device build rather than only under `hostkv` —
            // it is the number the long-context claim rests on and it was only ever visible on one
            // path. K is int8 (`kn·tmax`) + `sk`; V is `kn·tmax·2` at f16 or `kn·tmax` + `vsc` at
            // int8. Attention layers only: a recurrent block allocates none of this.
            let attn_layers = model
                .layers
                .iter()
                .filter(|l| l.dn.is_none())
                .count()
                .max(1);
            let per_pos = if v8 {
                kn as usize * 2 + nkv as usize * 8
            } else {
                kn as usize * 3 + nkv as usize * 4
            };
            let kvb = per_pos * tmax as usize * attn_layers;
            println!(
                "gpu: KV {:.2} GiB at tmax {tmax} over {attn_layers} attention layer(s) — V at {} \
({} B/token/layer)",
                kvb as f64 / (1u64 << 30) as f64,
                if v8 { "int8+scale" } else { "f16" },
                per_pos,
            );
            if hostkv {
                println!(
                    "gpu: KV in HOST memory ({:.2} GiB off the card), device reads the kept blocks",
                    kvb as f64 / (1u64 << 30) as f64
                );
                // Counted, not asserted: a fallback to RAM must not print as a disk tier.
                let d = g.disk_bytes.get();
                if d > 0 {
                    println!(
                        "gpu: {:.2} GiB of that is FILE-BACKED (DEC_KNOT_DISKKV) — page-cache \
resident, evictable to SSD under pressure",
                        d as f64 / (1u64 << 30) as f64
                    );
                } else if std::env::var_os("DEC_KNOT_DISKKV").is_some() {
                    println!(
                        "gpu: ⛔ DEC_KNOT_DISKKV set but 0 bytes were file-backed — the tier is NOT on"
                    );
                }
                println!(
                    "  ⛔ PREFILL IS ~3.4 tok/s HERE (measured, vs ~505 device-resident): prefill is
                          dense and now crosses PCIe. Decode is fine (~92 tok/s). Use for measurement
                          until the hot/sealed split lands — see the comment at this flag."
                );
            }

            struct LayerG {
                // WHICH FACE each chart is, carried beside the handles for the same reason the
                // QK-norm widths are: a Handle is a device address and remembers nothing about the
                // layout it points at, and dispatching the per-32 kernel over a superblock chart is
                // how this path emitted one token forever at 102.7 tok/s.
                qkv_sb: bool,
                o_sb: bool,
                gu_sb: bool,
                dn_sb: bool,
                /// the TWO-LEVEL (`qsub`/`qsup`) scale face, per projection — see `tl_face`
                qkv_tl: bool,
                o_tl: bool,
                gu_tl: bool,
                dn_tl: bool,
                // ── AND EACH PROJECTION'S OWN CARRIER ────────────────────────────────────────
                // `chart_carrier` is read off `l.qkv` ONCE and was then used for every gemv in the
                // chain. Under a mixed `SERVEFOLD_Q2_KEEP` the projections do not share a carrier,
                // and the gemv's stride is `k / carrier.pack()`, so a Q4 stride over a Q2 chart
                // reads every row from the middle of its predecessor.
                //
                // MEASURED on the 128-expert reproducer at q2, two layers:
                //   keep ""       (uniform Q2)          argmax 8/8, dev 1.30e-1
                //   keep "qkv"    (qkv Q4, o Q2)        argmax 0/8, dev 2.72e0
                //   keep "o"      (o  Q4, qkv Q2)       argmax 0/8, dev 4.75e0
                //   keep "qkv,o"  (both Q4)             argmax 7/8, dev 2.95e-1
                // Catastrophic exactly when two projections DISAGREE, fine when they agree — which
                // is the signature of a stride, not of a quantiser.
                qkv_cr: Carrier,
                o_cr: Carrier,
                gu_cr: Carrier,
                dn_cr: Carrier,
                ex_gu_cr: Carrier,
                ex_dn_cr: Carrier,
                qkv_w: Handle,
                qkv_dm: Handle,
                qkv_b: Option<Handle>,
                o_w: Handle,
                o_dm: Handle,
                gu_w: Handle,
                gu_dm: Handle,
                dn_w: Handle,
                dn_dm: Handle,
                ln1: Handle,
                ln2: Handle,
                qg: Option<Handle>,
                kg: Option<Handle>,
                // The QK-norm gain WIDTHS, carried next to the handles because the shape — not the
                // architecture name — selects the norm (`cpu_qk_norm`, forward.rs). `hd` = per-head
                // (Qwen3), `nh·hd` / `nkv·hd` = one RMS over the whole projection (OLMoE).
                qg_n: usize,
                kg_n: usize,
                kcq: Handle,
                sk: Handle,
                vc: Handle,
                /// `DEC_KV_V8`: the V plane's per-(kv-head, position) absmax scale, the twin of
                /// `sk`. `None` = V is f16 and carries its own exponent.
                vsc: Option<Handle>,
                // SparseSelection KNOT, built at WRITE time by `fused_rope_kv` when `blk > 0`:
                // centroid `c` + covering radius `ρ` per (kv-head, block), O(1)/token. `None` in
                // dense mode so the allocation is not paid for a path that never reads it.
                bx: Option<Handle>,
                bxq: Option<Handle>,
                sbb: Option<Handle>,
                rho: Option<Handle>,
                // COMPACT pool: the O(budget) resident KV `flash_partial` reads instead of the
                // full cache, plus this layer's residency map. Per LAYER because a layer's pool
                // holds that layer's blocks — the knot scratch above can be shared across layers
                // (one step touches one layer), but residency is state carried BETWEEN steps.
                pk: Option<Handle>,
                pv: Option<Handle>,
                psk: Option<Handle>,
                pslot_of: Option<Handle>,
                pblock_at: Option<Handle>,
                plast: Option<Handle>,
                /// MoE: the router chart, its bias (zeros when the model has none), and this
                /// layer's experts CONCATENATED — expert `e`'s codes at `e·words_per_expert`, its
                /// scales at `e·dm_per_expert`. Contiguous per expert is the layout the routed
                /// gemv indexes and the unit a cache would move.
                rt_w: Option<Handle>,
                rt_dm: Option<Handle>,
                rt_b: Option<Handle>,
                ex_gu_w: Option<Handle>,
                ex_gu_dm: Option<Handle>,
                ex_dn_w: Option<Handle>,
                ex_dn_dm: Option<Handle>,
            }
            /// **A gated-delta-net layer's device side** — the THIRD layer kind.
            ///
            /// `GpuDecode` knew two (dense, routed). Qwen3.8-27B is 48 of these to 16 attention
            /// blocks, so on that checkpoint this is three quarters of the network and its absence
            /// is why the hybrid path was CPU-only.
            ///
            /// Note the field names: `LayerG`'s `dn_w`/`dn_dm` are the DOWN projection, nothing to
            /// do with delta-net. That collision is why this is a separate struct rather than more
            /// `Option` fields on `LayerG`.
            ///
            /// `recur` and `cst` are STATE, not weights — they carry between tokens and are the
            /// reason a recurrent layer needs no KV tier. They are per-layer for the same reason a
            /// layer's KV cache is: one step touches one layer, but the carry crosses steps.
            struct DnG {
                qkv_cr: Carrier,
                z_cr: Carrier,
                b_cr: Carrier,
                a_cr: Carrier,
                out_cr: Carrier,
                qkv_sb: bool,
                z_sb: bool,
                b_sb: bool,
                a_sb: bool,
                out_sb: bool,
                /// the TWO-LEVEL (`qsub`/`qsup`) scale face, per projection — see `tl_face`
                qkv_tl: bool,
                z_tl: bool,
                b_tl: bool,
                a_tl: bool,
                out_tl: bool,
                qkv_w: Handle,
                qkv_dm: Handle,
                z_w: Handle,
                z_dm: Handle,
                b_w: Handle,
                b_dm: Handle,
                a_w: Handle,
                a_dm: Handle,
                out_w: Handle,
                out_dm: Handle,
                /// depthwise conv taps, CHANNEL-MAJOR (`[conv_dim][d_conv]`)
                conv: Handle,
                dtb: Handle,
                av: Handle,
                /// the `[head_v_dim]` RMS gain on the readout — ONE vector shared by every v-head
                ng: Handle,
                /// `[n_v_heads][hd][hd]` transposed recurrent state, carried between tokens
                recur: Handle,
                /// `[conv_dim][d_conv − 1]` conv history, oldest tap first
                cst: Handle,
            }
            let updm = |p: &Proj| {
                if p.dm.is_empty() {
                    g.dev(4)
                } else {
                    g.up_u32(&p.dm)
                }
            };
            let upw = |v: &[u32]| if v.is_empty() { g.dev(4) } else { g.up_u32(v) };
            // ── THE SUPERBLOCK FACE HAD NO READER HERE, AND `upw` SWALLOWED IT ──────────────────
            // `sb_face` projections carry `rowq2s`/`dsb` and their per-32 `words`/`dm` are EMPTY by
            // construction (see that function's doc). `upw` turns an empty vec into a 4-byte device
            // buffer — correct for a genuinely absent tensor like a router bias, and silently
            // catastrophic for a REQUIRED chart. `GpuPrefill` already converts (`q2sb_gpu_chart`);
            // `GpuDecode` did not, so under `SERVEFOLD_Q2SB=1` every projection uploaded a dummy.
            //
            // MEASURED: Qwen3-30B-A3B, superblock carrier, 102.7 tok/s and 0 device-vs-host argmax
            // mismatches — emitting token 102221 (`陵`) forty-eight times. Fast, self-consistent,
            // and meaningless: exactly the `[AC4-LOADER]` empty-buffer class the record names.
            // The same carrier on the CPU writes coherent English, which is what localizes it here.
            let chart = |p: &Proj| -> (Handle, Handle) {
                if sb_face(p) {
                    // `q2sb_gpu_chart` is a TRANSPOSE of `rowq2s`/`dsb` so lane `r` and `r+1` read
                    // adjacent words — a permutation of storage, no value changes. The dispatch that
                    // reads it must be the superblock kernel; `*_sb` above carries that.
                    let (w, d) = apeiron::gpu::simt::q2sb_gpu_chart(&p.rowq2s, &p.dsb, p.m, p.k);
                    return (g.up_u32(&w), g.up_u32(&d));
                }
                // **THE TWO-LEVEL FACE** — `qsub`/`qsup` in place of `dm`, half the scale metadata
                // for identical values (`tl_face`, `results/scale-ladder.md`). `sup` is appended to
                // `sub` in ONE buffer at binding 3 rather than taking a binding of its own, so
                // nothing downstream of it moves; `ChartScale::two_level` computes the same offset
                // on the kernel side from `m` and `blocks`, and `two_level_chart_buffer` is shared
                // by both so they cannot disagree about where `sup` starts.
                g.charts.set(g.charts.get() + 1);
                if tl_face(p) {
                    g.tl_taken.set(g.tl_taken.get() + 1);
                    let (sub, sup) =
                        apeiron::gpu::simt::q4_sub8_gpu_chart(&p.qsub, &p.qsup, p.m, p.k / 32);
                    let buf = apeiron::gpu::nn::two_level_chart_buffer(&sub, &sup);
                    return (g.up_u32(&p.words), g.up_u32(&buf));
                }
                assert!(
                    !p.words.is_empty() && !p.dm.is_empty(),
                    "GpuDecode: a {}x{} projection carries NEITHER the per-32 (words, dm) chart nor \
the superblock (rowq2s, dsb) face — uploading a placeholder here is how a run reaches a record \
tok/s while emitting one token forever. Refusing.",
                    p.m,
                    p.k
                );
                (g.up_u32(&p.words), g.up_u32(&p.dm))
            };
            // Experts are concatenated IN EXPERT ORDER (the routed gemv's `words_per_expert` stride
            // depends on it), so the superblock transpose has to happen PER EXPERT and then join —
            // converting the concatenation would interleave two experts' rows.
            let ex_chart = |es: &[&crate::serve::ExpertW], gu: bool| -> (Vec<u32>, Vec<u32>) {
                let (mut w, mut d) = (Vec::new(), Vec::new());
                // PER EXPERT, then join: the routed gemv's `words_per_expert` stride depends on
                // expert order, and transposing the concatenation would interleave two experts' rows.
                for e in es {
                    let p = if gu { &e.gateup } else { &e.down };
                    if sb_face(p) {
                        let (ew, ed) =
                            apeiron::gpu::simt::q2sb_gpu_chart(&p.rowq2s, &p.dsb, p.m, p.k);
                        w.extend_from_slice(&ew);
                        d.extend_from_slice(&ed);
                    } else {
                        w.extend_from_slice(&p.words);
                        d.extend_from_slice(&p.dm);
                    }
                }
                (w, d)
            };
            // Experts are packed per-expert on the host (contiguous, which is what a cache moves);
            // the device wants one buffer per stream, so they are laid end to end IN EXPERT ORDER.
            // The routed gemv's `words_per_expert` stride depends on that order being exact.
            let lg: Vec<LayerG> = model
                .layers
                .iter()
                .map(|lw| {
                    // A RECURRENT layer has no attention projections at all — `qkv` and `o` are
                    // `Proj::empty()` on it, exactly as `gateup`/`down` are on a routed layer, and
                    // for the same reason: the mechanism that would read them is not in this layer.
                    // So they take the placeholder path rather than `chart`, whose refusal is aimed
                    // at a REQUIRED tensor arriving empty. Nothing dispatches over these handles;
                    // the recurrent branch in the loop reads `dng[li]`.
                    let attn = lw.dn.is_none();
                    // the KV planes' position span: the full window on a layer that attends, one
                    // slot on a recurrent layer that never reads them. See the note at `vc`.
                    let kv_span = if attn { tmax } else { 1 };
                    let (qkv_w, qkv_dm) = if attn {
                        chart(&lw.qkv)
                    } else {
                        (upw(&lw.qkv.words), updm(&lw.qkv))
                    };
                    let (o_w, o_dm) = if attn {
                        chart(&lw.o)
                    } else {
                        (upw(&lw.o.words), updm(&lw.o))
                    };
                    // a MoE layer has no dense FFN; those Projs are empty and must stay placeholders
                    let (gu_w, gu_dm) = if lw.experts.is_empty() {
                        chart(&lw.gateup)
                    } else {
                        (upw(&lw.gateup.words), updm(&lw.gateup))
                    };
                    let (dn_w, dn_dm) = if lw.experts.is_empty() {
                        chart(&lw.down)
                    } else {
                        (upw(&lw.down.words), updm(&lw.down))
                    };
                    let exs = lw.resident_experts();
                    let ex_gu = (!exs.is_empty()).then(|| ex_chart(&exs, true));
                    let ex_dn = (!exs.is_empty()).then(|| ex_chart(&exs, false));
                    LayerG {
                        // On a RECURRENT layer these two Projs are `Proj::empty()` and nothing
                        // dispatches over them — the value is inert and the model carrier is a
                        // placeholder. On an ATTENTION layer a projection whose chart declares no
                        // carrier is a pack this decode cannot read, and falling back to the MODEL's
                        // carrier is how a Q4 stride lands on a Q2 chart: `k / carrier.pack()`, every
                        // row read from the middle of its predecessor. Measured at 0/8 argmax and
                        // 4.75e0 deviation on the 128-expert reproducer. So: required where it is read.
                        qkv_cr: if attn {
                            req(&lw.qkv, "attention qkv")
                        } else {
                            inert
                        },
                        o_cr: if attn {
                            req(&lw.o, "attention o")
                        } else {
                            inert
                        },
                        // a ROUTED layer has no dense FFN; those two Projs are empty and inert
                        gu_cr: if lw.experts.is_empty() {
                            req(&lw.gateup, "dense ffn gateup")
                        } else {
                            inert
                        },
                        dn_cr: if lw.experts.is_empty() {
                            req(&lw.down, "dense ffn down")
                        } else {
                            inert
                        },
                        // ...and a DENSE layer has no experts, so these are the mirror case
                        ex_gu_cr: lw
                            .experts
                            .iter()
                            .find_map(|s| s.resident())
                            .map(|e| req(&e.gateup, "expert gateup"))
                            .unwrap_or(inert),
                        ex_dn_cr: lw
                            .experts
                            .iter()
                            .find_map(|s| s.resident())
                            .map(|e| req(&e.down, "expert down"))
                            .unwrap_or(inert),
                        qkv_sb: sb_face(&lw.qkv),
                        o_sb: sb_face(&lw.o),
                        gu_sb: lw.experts.is_empty() && sb_face(&lw.gateup),
                        dn_sb: lw.experts.is_empty() && sb_face(&lw.down),
                        qkv_tl: tl_face(&lw.qkv),
                        o_tl: tl_face(&lw.o),
                        gu_tl: lw.experts.is_empty() && tl_face(&lw.gateup),
                        dn_tl: lw.experts.is_empty() && tl_face(&lw.down),
                        qkv_w,
                        qkv_dm,
                        qkv_b: lw.qkv_bias.as_ref().map(|b| g.up_f32(b)),
                        o_w,
                        o_dm,
                        gu_w,
                        gu_dm,
                        dn_w,
                        dn_dm,
                        ln1: g.up_f32(&lw.ln1),
                        ln2: g.up_f32(&lw.ln2),
                        qg: lw.q_norm.as_ref().map(|v| g.up_f32(v)),
                        kg: lw.k_norm.as_ref().map(|v| g.up_f32(v)),
                        qg_n: lw.q_norm.as_ref().map_or(0, |v| v.len()),
                        kg_n: lw.k_norm.as_ref().map_or(0, |v| v.len()),
                        // DEC_KNOT_HOSTKV: the KV lives in host memory and the device reads the kept
                        // blocks across PCIe. VRAM for KV goes to zero; traffic becomes O(budget).
                        kcq: if hostkv {
                            g.host((kn * kv_span) as usize)
                        } else {
                            g.dev((kn * kv_span) as usize)
                        },
                        sk: if hostkv {
                            g.host((nkv * kv_span) as usize * 4)
                        } else {
                            g.dev((nkv * kv_span) as usize * 4)
                        },
                        // int8 V is `kn·tmax` bytes; f16 is twice that. The scale plane mirrors `sk`.
                        //
                        // ── ONLY A LAYER THAT ATTENDS GETS A KV ────────────────────────────────────
                        // `kv_span` is `tmax` on an attention layer and 1 on a recurrent one, whose
                        // carry is a fixed-size state and which never reads these planes. Allocating
                        // the full span for every layer cost **4x** on a hybrid, and it was the actual
                        // long-context blocker: MEASURED on Qwen3.5-0.8B, 48 mappings of 512 MiB =
                        // 24 GiB resident (24 layers x 2 planes) where the 6 attention layers need
                        // 6 GiB — against a `gpu: KV …` print that correctly said 6.09 GiB, because the
                        // print counted attention layers and the allocation did not. On the 27B that is
                        // 65 layers instead of 16: ~35 GB at a 256K cap against 8.72 priced, which is
                        // what the OOM-kill actually was.
                        vc: match (hostkv, v8) {
                            (true, true) => g.host((kn * kv_span) as usize),
                            (true, false) => g.host((kn * kv_span) as usize * 2),
                            (false, true) => g.dev((kn * kv_span) as usize),
                            (false, false) => g.dev((kn * kv_span) as usize * 2),
                        },
                        vsc: v8.then(|| {
                            if hostkv {
                                g.host((nkv * kv_span) as usize * 4)
                            } else {
                                g.dev((nkv * kv_span) as usize * 4)
                            }
                        }),
                        // sizes follow the shaders' own index expressions (glue.rs:113-116):
                        // bx[(kvh·hd+i)·nb+b] f16 · bxq[(kvh·(hd/4)+w)·nb+b] u32 · sc/ρ[kvh·nb+b] f32
                        bx: knot.then(|| g.dev((nkv * hd * nb_knot) as usize * 2)),
                        bxq: knot.then(|| g.dev((nkv * (hd / 4) * nb_knot) as usize * 4)),
                        sbb: knot.then(|| g.dev((nkv * nb_knot) as usize * 4)),
                        rho: knot.then(|| g.dev((nkv * nb_knot) as usize * 4)),
                        // the pool mirrors the KV planes with tmax -> ppos, so only the stride changes
                        pk: compact.then(|| g.dev((nkv * (hd / 4) * ppos) as usize * 4)),
                        pv: compact.then(|| g.dev((nkv * ppos * hd) as usize * 2)),
                        psk: compact.then(|| g.dev((nkv * ppos) as usize * 4)),
                        pslot_of: compact
                            .then(|| g.up_u32(&vec![u32::MAX; (nkv * nb_knot) as usize])),
                        pblock_at: compact
                            .then(|| g.up_u32(&vec![u32::MAX; (nkv * pblk) as usize])),
                        plast: compact.then(|| g.up_u32(&vec![0u32; (nkv * pblk) as usize])),
                        // MoE: the router, and this layer's experts concatenated in expert order.
                        // One upload per stream rather than one per expert — 64-256 handles a layer
                        // would be descriptor churn for a tensor that is read as one buffer anyway.
                        rt_w: (!lw.experts.is_empty()).then(|| upw(&lw.router.words)),
                        rt_dm: (!lw.experts.is_empty()).then(|| updm(&lw.router)),
                        rt_b: (!lw.experts.is_empty()).then(|| {
                            g.up_f32(
                                lw.router_bias
                                    .as_deref()
                                    .unwrap_or(&vec![0f32; lw.experts.len()]),
                            )
                        }),
                        ex_gu_w: ex_gu.as_ref().map(|(w, _)| upw(w)),
                        ex_gu_dm: ex_gu.as_ref().map(|(_, d)| upw(d)),
                        ex_dn_w: ex_dn.as_ref().map(|(w, _)| upw(w)),
                        ex_dn_dm: ex_dn.as_ref().map(|(_, d)| upw(d)),
                    }
                })
                .collect();

            // ── THE RECURRENT LAYERS' DEVICE SIDE ───────────────────────────────────────────────
            // `dnc` is the shape, read off the checkpoint (`Config::dn`); a layer is recurrent iff
            // it carries `LayerW::dn`, which is how the CPU hybrid step decides too — the per-layer
            // kind comes from the WEIGHTS, not from `full_attention_interval` arithmetic.
            let dnc = c.dn;
            // filled by the two closures below; see `GpuDecode::recur_bufs`
            let mut recur_bufs: Vec<(Handle, u64)> = Vec::new();
            let dng: Vec<Option<DnG>> = model
                .layers
                .iter()
                .map(|lw| {
                    let d = lw.dn.as_ref()?;
                    let dc = dnc.expect(
                        "a layer carries delta-net weights but Config::dn is None — the checkpoint \
disagrees with itself, and the shapes below would be guessed",
                    );
                    let (qkv_w, qkv_dm) = chart(&d.qkv);
                    let (z_w, z_dm) = chart(&d.z);
                    let (b_w, b_dm) = chart(&d.beta);
                    let (a_w, a_dm) = chart(&d.alpha);
                    let (out_w, out_dm) = chart(&d.out);
                    Some(DnG {
                        // A recurrent layer carries ALL five. There is no inert case here, so
                        // there is no fallback either.
                        qkv_cr: req(&d.qkv, "delta-net qkv"),
                        z_cr: req(&d.z, "delta-net z"),
                        b_cr: req(&d.beta, "delta-net beta"),
                        a_cr: req(&d.alpha, "delta-net alpha"),
                        out_cr: req(&d.out, "delta-net out"),
                        qkv_sb: sb_face(&d.qkv),
                        z_sb: sb_face(&d.z),
                        b_sb: sb_face(&d.beta),
                        a_sb: sb_face(&d.alpha),
                        out_sb: sb_face(&d.out),
                        qkv_tl: tl_face(&d.qkv),
                        z_tl: tl_face(&d.z),
                        b_tl: tl_face(&d.beta),
                        a_tl: tl_face(&d.alpha),
                        out_tl: tl_face(&d.out),
                        qkv_w,
                        qkv_dm,
                        z_w,
                        z_dm,
                        b_w,
                        b_dm,
                        a_w,
                        a_dm,
                        out_w,
                        out_dm,
                        conv: g.up_f32(&d.conv1d),
                        dtb: g.up_f32(&d.dt_bias),
                        av: g.up_f32(&d.a),
                        ng: g.up_f32(&d.norm),
                        // Both start ZERO and are uploaded so, not `g.dev`-allocated: a device
                        // buffer's contents are undefined, and an undefined recurrent state is
                        // read on the FIRST token of every sequence. That is the `[AC4-LOADER]`
                        // class again — plausible logits at full speed from uninitialised memory.
                        recur: {
                            let h = g.up_f32(&vec![0f32; dc.state_len()]);
                            recur_bufs.push((h, (dc.state_len() * 4) as u64));
                            h
                        },
                        cst: {
                            let h = g.up_f32(&vec![0f32; dc.conv_len().max(1)]);
                            recur_bufs.push((h, (dc.conv_len().max(1) * 4) as u64));
                            h
                        },
                    })
                })
                .collect();
            let n_recurrent = dng.iter().filter(|d| d.is_some()).count();
            // **The GPU face's own bytes, counted.** NOT `Model::served_bytes()`, which is the CPU
            // row chart: that one carries the two-level `qsub`/`qsup` scales at 0.5 bits/weight
            // while this face carries `dm` at 1.0, so Q4 is 5.0 bpw here against the CPU's 4.5 and
            // Q2 is 3.0 against 2.5. Quoting the CPU figure as the VRAM figure understates this by
            // ~11% — the difference between "fits the card" and VK_ERROR_OUT_OF_DEVICE_MEMORY, and
            // the reason Qwen3.8-27B OOM'd after a ten-minute load while the record said 12.37 GB.
            eprintln!(
                "gpu: weights uploaded — {:.2} GB on the (words, dm) face ({} layers, {} recurrent)",
                g.alloc.get() as f64 / 1e9,
                model.layers.len(),
                n_recurrent
            );
            // **Say how many charts took the half-metadata face, and say it every run.** The face
            // is selected per projection by `tl_face`, off a pack-time flag, through a packer gate
            // that has already silently declined once (`fold_scales_two_level`'s own doc: the
            // emission was guarded by `!gpu_face_wanted()`, so every GPU load quietly served 5.0
            // bits/weight where the record said 4.5). A face that declines silently is
            // indistinguishable from one that works, so it gets a line.
            eprintln!(
                "gpu: two-level (qsub/qsup) scale face on {} of {} uploaded charts",
                g.tl_taken.get(),
                g.charts.get()
            );
            // ── THE ATTENTION QUARTER, AND WHAT IT STILL REFUSES ────────────────────────────────
            // Qwen3.5/3.8 full-attention blocks use two mechanisms this file did not have, and both
            // are read off the checkpoint rather than inferred:
            //
            //  * `attn_output_gate` — q_proj emits `[q(hd), gate(hd)]` PER HEAD, so the projection
            //    is `2·qn + 2·kn` wide and the k/v split lands at `nh·2·hd`. Handled by
            //    `attn_qgate_split` (one dispatch, de-interleaving into the `[q | k | v]` every
            //    downstream kernel already agrees on) plus `attn_gate_apply` before the
            //    o-projection.
            //  * `partial_rotary_factor` — `rope_dims` of `hd` rotated, the tail untouched, and the
            //    frequency base divides by `rope_dims` rather than `hd`. Handled in
            //    `fused_rope_kv_fold_module`.
            //
            // The KNOT/COMPACT selector on a gated model was REFUSED here — `theta_scan` and the
            // compact pool read the key cache the same way flash does, and they were gated by
            // `q2sb_gpu`/`pool_gpu_check` on the DENSE layout only, so rather than assume the split
            // buffer carried through them unexamined the context declined to build.
            //
            // **That refusal blocked the only checkpoint we serve** (Qwen3.5/3.8 are gated-q), and
            // it was precautionary rather than a known incompatibility: every selector dispatch
            // already binds `qkv_live`, which IS `qkv_split` when the gate is on, so the
            // de-interleaved `[q | k | v]` is what `theta_scan`, `fused_rope_kv`'s ball summaries
            // and `flash_partial` read — none of them addresses the raw projection or its width.
            // The way past a precautionary refusal is to GATE it, not to delete it. The instrument
            // is `examples/qwen35_gpu_gate.rs` — the hybrid device chain against `cpu_step_qwen35`,
            // which `qwen35_gate` in turn grades against llama.cpp — and the arm that answers this
            // question is `DEC_KNOT_CUT=0`: the selector runs IN FULL (theta_scan reads q, the ball
            // summaries are written, the pool is addressed) and keeps every content block, so it
            // must reproduce dense exactly. Anything the split buffer broke would show there.
            //
            // **MEASURED 2026-08-18, Qwen3.5-0.8B (gated-q, 18 of 24 recurrent), q4, 768 steps:**
            //
            //     knot off   min corr 0.99389 (pos 132) · argmax 702/768 · 61 ties · 5 defects
            //     cut=0      min corr 0.99389 (pos 132) · argmax 702/768 · 61 ties · 5 defects
            //
            // Identical to five decimal places at the same position, with the selector adding 12
            // dispatches per token. The split buffer carries: every selector dispatch already binds
            // `qkv_live`, which IS `qkv_split` when the gate is on, and none of them addresses the
            // raw projection or its width. **So the equivalence arm is no longer refused.**
            //
            // (The `off` arm's own 5 defects are the q4 carrier over a 768-token pseudo-random id
            // walk — the baseline this equivalence is measured AGAINST, not something the knot did.)
            //
            // `DEC_KNOT_CUT=1` is still armed-only. It drops blocks by construction, so it CANNOT
            // be graded by argmax agreement with a dense reference — measured at min corr 0.94721
            // and 11 defects, which is what dropping blocks looks like and says nothing about
            // whether the right blocks were dropped. Its gate is retrieval (`qwen35_cold_gate`,
            // `niah`, the RP suite), and until that is run against it here, serving it silently is
            // the failure mode this block exists for.
            if attn_gate && knot && knot_cut && envu("DEC_KNOT_GATEDQ", 0) != 1 {
                eprintln!(
                    "gpu: the KNOT's CUT has not been graded on a gated-q layout by a RETRIEVAL \
suite (argmax-vs-dense cannot grade it — it drops blocks by design). Run with DEC_KNOT_CUT=0 (the \
equivalence arm, measured identical to dense), or set DEC_KNOT_GATEDQ=1 to arm the cut for grading."
                );
                return None;
            }
            if attn_gate && knot && knot_cut {
                eprintln!(
                    "gpu: KNOT CUT ARMED on a gated-q layout (DEC_KNOT_GATEDQ=1) — ungraded on \
retrieval; grade it before believing a token of it."
                );
            }
            // ── AND WHAT THE RECURRENT CHAIN REFUSES TO SERVE ───────────────────────────────────
            // The output projection is `make_actq_gemv`, i.e. `gemv_actq`, which is the chart
            // (DP4A) path and asserts as much — it has no superblock reader and no f16 reader. The
            // other four projections go through `make_gemv`, which does carry the `sb` flag, so
            // only this one is constrained; refusing the whole layer is still the right granularity
            // because a model that superblocks one projection superblocks the class.
            //
            // Refused by NAME rather than dispatched anyway, for the reason this file records twice
            // already: a per-32 kernel over a superblock chart does not fail, it emits one token
            // forever at 102.7 tok/s (`[AC4-LOADER]`).
            for (li, dw) in dng.iter().enumerate() {
                let Some(dw) = dw else { continue };
                assert!(
                    !dw.out_sb && dw.out_cr.is_chart(),
                    "gpu: recurrent layer {li}'s output projection carries {:?}{} — the delta-net \
chain's output projection is `gemv_actq`, which reads the per-32 chart only. Serve this checkpoint \
without SERVEFOLD_Q2SB, or write the superblock actq gemv.",
                    dw.out_cr,
                    if dw.out_sb {
                        " on the superblock face"
                    } else {
                        ""
                    }
                );
            }

            let nblocks = tmax.div_ceil(64);
            let x = g.dev(c.hidden * 4);
            let h = g.dev(c.hidden * 4);
            // The gemv writes the FULL projection (gate included); `qkv_split` is the
            // de-interleaved `[q | k | v]` that rope, qk_norm, flash and the selector all address,
            // and `attn_gatebuf` is the gate pulled out contiguous. Without the gate they are the
            // same buffer and not one dispatch changes.
            let qkv = g.dev(qkv_m_proj as usize * 4);
            let qkv_split = attn_gate.then(|| g.dev(qkv_m as usize * 4));
            let attn_gatebuf = attn_gate.then(|| g.dev(qn as usize * 4));
            let qkv_live = qkv_split.unwrap_or(qkv);
            let att = g.dev(qn as usize * 4);
            // ── nsplit IS THE CONTEXT LEVER, and the fence that said otherwise was STALE ───────
            // This read "MEASURED correctness fences, carried verbatim from `simt_decode`:
            // nsplit >= 64 collapses the fold to token 0 at long context". CARRIED VERBATIM is the
            // tell: it was copied, never re-measured, and the empty-slice DEVICE_LOST it plausibly
            // described was fixed afterwards by `flash_partial`'s neutral-partial branch
            // (`osFuse_grouping_free`).
            //
            // RE-MEASURED 2026-08-18, Qwen3.5-0.8B q4, tmax 16384, gpu_decode_bench --gen 96:
            //   nsplit  32 -> SEQHASH 5424bcc16ddbf325 · 356.8 tok/s
            //   nsplit  64 -> SEQHASH 5424bcc16ddbf325 · 348.2
            //   nsplit 128 -> SEQHASH 5424bcc16ddbf325 · 342.6
            //   nsplit 256 -> SEQHASH 5424bcc16ddbf325 · 343.1
            // BIT-IDENTICAL emission at every value, at ~4% cost from the extra partials to combine.
            // `flash_combine` loops `0..nsplit` serially and has no workgroup-size cap, which is
            // why: there was never a mechanism for the claimed collapse.
            //
            // That matters because `flash_partial`'s shared `psh` is `tmax / nsplit` floats — the
            // block size cancels — so with nsplit pinned at 32 the servable window was capped at
            // 393 216 positions and a 1M cap died with DEVICE_LOST. Choosing nsplit FROM the shared
            // budget removes the ceiling instead of refusing at it: 1M needs 128 splits for 32 KB,
            // measured serving and recalling a needle 3/3.
            let psh_cap = envu("DEC_FLASH_SHARED_CAP", 48 * 1024);
            let need = (tmax * 4).div_ceil(psh_cap); // minimum splits that keep psh inside the budget
            let nsplit = envu("DEC_FLASHSPLIT", (tmax / 64).clamp(8, 32).max(need))
                .min(nblocks.saturating_sub(1))
                .max(1);
            // ── THE CONTEXT CEILING, REFUSED RATHER THAN CRASHED ───────────────────────────────
            // `flash_partial` holds its slice's scores in shared memory: `psh` is
            // `nblocks.div_ceil(nsplit) * blk` floats, which reduces to **`tmax / nsplit`** — the
            // block size cancels. `nsplit` is fenced at 32 by a MEASURED correctness bound (">= 64
            // collapses the fold to token 0 at long context"), so the largest servable window is
            // `32 * 12288 = 393 216` positions at a 48 KB shared budget.
            //
            // MEASURED 2026-08-18, Qwen3.5-0.8B: `kv_cap 393216` serves and recalls a needle 2/2;
            // `kv_cap 1048576` builds its context, prints "decode context ready", accepts the
            // request and then dies inside it with `vkQueueWaitIdle failed: VkResult -4`
            // (DEVICE_LOST) — 128 KB of `psh`. A silent device loss on the first request is the
            // worst failure mode this file has: it looks like a hang, it poisons every mutex behind
            // it, and it costs a full load to reach. Named at build time instead.
            // The BACKSTOP. `nsplit` is chosen above to fit the budget, so this can only fire when
            // `nblocks - 1` splits are still not enough — a context so short in blocks that it
            // cannot be sliced finely enough, or an override that overrode the budget.
            let psh_bytes = (tmax as usize).div_ceil(nsplit as usize) * 4;
            if psh_bytes > psh_cap as usize {
                eprintln!(
                    "gpu: kv_cap {tmax} needs {} KB of shared memory in flash_partial (psh = \
tmax/nsplit floats, nsplit {nsplit}) against a {} KB budget — the servable ceiling is {} \
positions. Lower kv_cap, or raise DEC_FLASH_SHARED_CAP if this device really has more.",
                    psh_bytes / 1024,
                    psh_cap / 1024,
                    nsplit as usize * (psh_cap as usize / 4),
                );
                return None;
            }
            let part_o = g.dev(nh as usize * nsplit as usize * hd as usize * 4);
            let part_m = g.dev(nh as usize * nsplit as usize * 4);
            let part_l = g.dev(nh as usize * nsplit as usize * 4);
            // the selector's scratch, shared across layers (one decode step touches one layer at a
            // time, and the command buffer serializes them): pmax/ub are theta_scan's outputs,
            // kept/nkept theta_select's. Sizes are the shaders' own (sparse.rs:14, :279).
            let knot_pmax = knot.then(|| g.dev(nh as usize * nsplit as usize * 4));
            let knot_ub = knot.then(|| g.dev(nh as usize * nb_knot as usize * 4));
            let knot_kept = knot.then(|| g.dev(nh as usize * nb_knot as usize * 4));
            let knot_nkept = knot.then(|| g.dev(nh as usize * 4));
            // COMPACT: the pool slot holding kept[h·nblocks+j] (sparse.rs, binding 10). Seeded to
            // the IDENTITY slot = j, which is exactly the semantics compact had when the only
            // filler re-uploaded every kept block every step. `KvPool::plan`
            // (bedrock::serve::model::kvpool) overwrites it once the delta filler drives this, and
            // until then the shader reads the table it always implied.
            let knot_slot = compact.then(|| {
                let ident: Vec<u32> = (0..nh as usize * nb_knot as usize)
                    .map(|i| (i % nb_knot as usize) as u32)
                    .collect();
                g.up_u32(&ident)
            });
            let fold = envu("DEC_FOLD", 1) == 1;
            let fusenorm = envu("DEC_FUSENORM", 1) == 1;
            // `[DEC-FUSE]`: the o/down gemvs produce and quantize their OWN activation. Requires the
            // downstream fold (the consumer reduces the split-K partials) and the chart carrier.
            let actqfuse = fold && fusenorm && carrier.is_chart() && envu("DEC_ACTQFUSE", 1) == 1;
            // and the split-K attention merge becomes the o-projection's activation producer
            let combfuse = envu("DEC_COMBFUSE", 1) == 1;
            let segs_o = if fold { segs(hidden, qn / 32) } else { 1 };
            // the recurrent kind's own o-count, needed HERE only to size `o`; the per-layer value
            // is `dn_segs_o` in the loop, which is the same expression.
            let dn_segs_o_alloc = dnc.map_or(1, |x| segs(hidden, x.value_dim() as u32 / 32));
            let segs_d = if fold { segs(hidden, dff / 32) } else { 1 };
            // sized for whichever layer kind leaves MORE rows here — see `dn_segs_o` in the loop
            let o = g.dev(segs_o.max(dn_segs_o_alloc) as usize * c.hidden * 4);
            let gu = g.dev(2 * c.dff * 4);
            let a = g.dev(c.dff * 4);
            // ── the routed FFN's scratch, shared across layers ──
            // One decode step touches one layer at a time and the command buffer serialises them,
            // so these are per-STEP, not per-layer — the same argument the knot scratch above makes.
            // Nothing here is per-expert: the point of the slot axis is that only `n_used` of them
            // are ever live.
            let nx = c.n_experts_used.max(1) as u32;
            let mdff = c.moe_dff.max(1) as u32;
            let moe = c.n_experts > 0;
            let rlogits = moe.then(|| g.dev(c.n_experts * 4));
            let msel = moe.then(|| g.dev(nx as usize * 4));
            let mswt = moe.then(|| g.dev(nx as usize * 4));
            let megu = moe.then(|| g.dev(nx as usize * 2 * mdff as usize * 4));
            let mxq = moe.then(|| g.dev(nx as usize * (mdff / 4) as usize * 4));
            let mxs = moe.then(|| g.dev(nx as usize * (mdff / 32) as usize * 4));
            let msx = moe.then(|| g.dev(nx as usize * (mdff / 32) as usize * 4));
            // `d` carries the FFN's output for the NEXT stage's seg-reduce, and a routed layer
            // leaves `n_used` slot rows there where a dense one leaves `segs_d` split-K partials —
            // so it is sized for whichever is larger. There is no `medn`: the weighted down gemv
            // writes its slots straight into `d` and the consumer sums them, which is what retired
            // `moe_combine` (`simt_nn/moe.rs` header).
            let d = g.dev(if moe { segs_d.max(nx) } else { segs_d } as usize * c.hidden * 4);
            // ── the recurrent layers' scratch, shared across layers ──
            // Per-STEP, not per-layer, on the same argument as the routed FFN's above: one decode
            // step touches one layer and the command buffer serialises them. Only `recur`/`cst`
            // are per-layer, because only they cross tokens.
            let (dn_cd, dn_vd, _dn_kd, dn_nv) = dnc.map_or((0, 0, 0, 0), |x| {
                (x.conv_dim(), x.value_dim(), x.key_dim(), x.n_v_heads)
            });
            let dny = (n_recurrent > 0).then(|| g.dev(dn_cd * 4));
            let dnz = (n_recurrent > 0).then(|| g.dev(dn_vd * 4));
            let dno = (n_recurrent > 0).then(|| g.dev(dn_vd * 4));
            let dnb = (n_recurrent > 0).then(|| g.dev(dn_nv * 4));
            let dngv = (n_recurrent > 0).then(|| g.dev(dn_nv * 4));
            let max_ms = [
                (qkv_m_proj, segs(qkv_m_proj, hidden)),
                (hidden, segs(hidden, qn)),
                (2 * dff, segs(2 * dff, hidden)),
                (hidden, segs(hidden, dff)),
                // the recurrent layer's fused qkv and z projections off the normed hidden, plus
                // its output projection off `value_dim`. `.max(1)` on the ROW counts is not
                // cosmetic: a dense checkpoint has `dn_cd = dn_vd = 0`, and `segs(0, span)` divides
                // by its first argument — which is how these three entries panicked
                // `gpu_decode_bench` on qwen2.5-0.5b, a model that has no recurrent layer to size.
                // The products are still 1·1 there and cannot raise the max.
                (dn_cd.max(1) as u32, segs(dn_cd.max(1) as u32, hidden)),
                (dn_vd.max(1) as u32, segs(dn_vd.max(1) as u32, hidden)),
                (hidden, segs(hidden, (dn_vd.max(1) as u32).max(32) / 32)),
            ]
            .iter()
            .map(|&(m, s)| (m * s) as usize)
            .max()
            .unwrap();
            let partials = g.dev(max_ms * 4);
            // the qkv projection's OWN stage-1 partials — dedicated (not the shared `partials`
            // scratch) because the rope kernel reads them after the o/gateup/down gemvs have
            // already reused that scratch would be a hazard. `segs` must match what
            // `make_fused_gemv` picks for the same (m, k, carrier).
            let s_qkv = segs(qkv_m_proj, hidden / 32);
            let qkvp = g.dev(qkv_m_proj as usize * s_qkv as usize * 4);
            let ones = g.up_f32(&vec![1f32; 64]);
            // `dn_vd` joins the max because the recurrent layer's OUTPUT projection quantises a
            // `value_dim`-wide activation into this scratch, and at Qwen3.8-27B `value_dim` (6144)
            // exceeds `hidden` (5120). Sizing `xq` off the attention shapes alone would have the
            // gated readout write past its end — a silent overrun on the very buffer the next
            // layer's activation lands in.
            let max_k = c.dff.max(c.hidden).max(qn as usize).max(dn_vd) as u32;
            let xq = g.dev((max_k / 4) as usize * 4);
            let xs = g.dev((max_k / 32) as usize * 4);
            let sxb = g.dev((max_k / 32) as usize * 4);
            // `[DEC-READ]`: the logit row is DEVICE-LOCAL and reaches the host through a DMA copy
            // into one HOST_CACHED buffer, NOT through a host-visible storage buffer. A mapped
            // host-visible device buffer is WRITE-COMBINED on a discrete GPU — CPU reads of it run at
            // ~0.3-0.6 GB/s, and `Gpu::host_read_buffer`'s own note already records the identical trap
            // from the coopmat side ("150 ms to read 48 MB of write-combined memory"). At 151 936
            // logits that is 608 KB per token; MEASURED here at 924-1616 µs/token, i.e. 37-52% of the
            // whole token, for a model whose arithmetic is 400 µs.
            let (logits, _logits_mem) = vk.buffer(
                c.vocab as u64 * 4,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC,
                MEMORY_DEVICE_LOCAL,
            )?;
            let (params, params_mem) = vk.buffer(
                8,
                BUFFER_USAGE_STORAGE,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )?;
            let params_map = vk.map(params_mem).cast::<u32>();

            let embed_step = make_step_named(
                &g,
                &embed_chart_bytes(hidden, vocab, local_wg(), embed_carrier),
                &[embed_w, embed_dm, params, x],
                hidden.div_ceil(local_wg()),
                1,
                "embed_chart",
            );

            // the residual ping-pongs between `x` and `h` under fusenorm (x_out must differ from x_in
            // so every WG writes the identical sum); `cur` tracks which holds the live stream.
            let (mut cur, mut alt) = (x, h);
            // **The per-layer segs contract.** Whatever consumes `d` has to seg-reduce exactly the
            // number of rows the producing FFN left there: `segs_d` split-K partials for a DENSE
            // layer, `n_used` weighted slot rows for a ROUTED one. The consumer is the NEXT layer's
            // qkv stage (and, after the last layer, the two final norms), so the count travels
            // forward in this variable rather than being read off a constant. Getting it wrong does
            // not crash — it reads garbage logits at full speed, which is the standing failure mode
            // on this path (`[AC4-LOADER]`).
            let mut prev_ffn_segs = segs_d;
            let mut ls: Vec<Vec<Node>> = Vec::new();
            // `DEC_LAYERS=n` — record only the first `n` blocks. The twin of `HYBRID_LAYERS`;
            // see that dial's note. Both default to the whole stack.
            let dec_layers = envu("DEC_LAYERS", lg.len() as u32) as usize;
            for (li, l) in lg.iter().enumerate().take(dec_layers) {
                let mut nodes: Vec<Node> = Vec::new();
                let routed = l.rt_w.is_some();
                // `[DEC-FUSE]` the qkv epilogue: when nothing has to run BETWEEN the projection and
                // the rope (i.e. no per-head QK-norm — Qwen3 has it, Qwen2.5 does not), the split-K
                // stage-2 reduce and the bias add both move into the rope kernel's prologue and two
                // dispatches (two 3.71 µs barriers) per layer disappear. The gemv then writes its
                // stage-1 partials to the dedicated `qkvp` and has no stage 2.
                // `fused_rope_kv_fold` reuses bindings 5-6 for the qkv fold/bias prologue, which are
                // the knot's `bx`/`bxq` — glue.rs:100 asserts the two can never be on together. The
                // knot needs the write-time summaries, so it takes the unfused branch.
                // ── THE THIRD LAYER KIND ────────────────────────────────────────────────────
                // A gated-delta-net block replaces the whole attention section — the projections,
                // the rope, the KV append and the flash read — with a recurrence over a FIXED
                // state. It produces exactly what attention produced and nothing downstream
                // changes: a `hidden`-wide contribution in `o`, which the next stage's residual
                // seg-reduce sums. That contract is why the FFN below is shared verbatim.
                //
                // `segs_o` is the ATTENTION o-projection's split-K count, `segs(hidden, qn/32)`.
                // The recurrent output projection folds a `value_dim`-wide activation, not a
                // `qn`-wide one, so it leaves `segs(hidden, value_dim/32)` rows in `o` instead —
                // `make_actq_gemv` always split-Ks and picks that count itself. The FFN's residual
                // seg-reduce below must sum exactly what the producing projection left, so the two
                // counts travel separately. They coincide at Qwen3.8-27B (both 4) and there is no
                // reason to rely on that: a consumer summing the wrong number of rows does not
                // crash, it reads garbage at full speed.
                let dn_segs_o = if dng[li].is_some() {
                    segs(hidden, dn_vd as u32 / 32)
                } else {
                    segs_o
                };
                if let Some(dw) = dng[li].as_ref() {
                    let dc = dnc.expect("recurrent layer without Config::dn");
                    let (hdv, hk, hv) =
                        (dc.head_dim as u32, dc.n_k_heads as u32, dc.n_v_heads as u32);
                    let (kd, vd, cd) = (
                        dc.key_dim() as u32,
                        dc.value_dim() as u32,
                        dc.conv_dim() as u32,
                    );
                    let (dny, dnz, dno, dnb, dngv) = (
                        dny.unwrap(),
                        dnz.unwrap(),
                        dno.unwrap(),
                        dnb.unwrap(),
                        dngv.unwrap(),
                    );
                    // 1. residual + RMSNorm + activation quantise, in place on the live stream.
                    //    FOUR projections read this one normed vector, which is why the norm is a
                    //    standalone dispatch here rather than fused into a projection's transport
                    //    the way the attention path fuses it into qkv.
                    nodes.push(Node::Step(if li > 0 {
                        make_step_named(
                            &g,
                            &rmsnorm_add_q_seg_bytes(hidden, c.eps, dpw, prev_ffn_segs),
                            &[cur, l.ln1, d, xq, sxb, xs],
                            1,
                            1,
                            "rmsnorm_add_q_seg",
                        )
                    } else {
                        make_step_named(
                            &g,
                            &rmsnorm_fused_q_bytes(hidden, c.eps, dpw),
                            &[cur, l.ln1, xq, sxb, xs],
                            1,
                            1,
                            "rmsnorm_fused_q",
                        )
                    }));
                    // 2. the four projections off that one activation. All UNSPLIT (`fold` false):
                    //    `beta` and `alpha` are `[hidden -> n_v_heads]`, 48 rows at 27B, and a
                    //    split-K stage-2 on 48 rows costs a barrier to save nothing.
                    for (cr, w, dm, out, m, sb, tl) in [
                        (
                            dw.qkv_cr, dw.qkv_w, dw.qkv_dm, dny, cd, dw.qkv_sb, dw.qkv_tl,
                        ),
                        (dw.z_cr, dw.z_w, dw.z_dm, dnz, vd, dw.z_sb, dw.z_tl),
                        (dw.b_cr, dw.b_w, dw.b_dm, dnb, hv, dw.b_sb, dw.b_tl),
                        (dw.a_cr, dw.a_w, dw.a_dm, dngv, hv, dw.a_sb, dw.a_tl),
                    ] {
                        nodes.push(Node::Gemv(make_gemv(
                            &g,
                            cr,
                            w,
                            dm,
                            xq,
                            (xs, sxb),
                            out,
                            partials,
                            ones,
                            m,
                            hidden,
                            false,
                            sb,
                            tl,
                        )));
                    }
                    // 3. the causal depthwise conv + SiLU, and the conv history's shift
                    nodes.push(Node::Step(make_step_named(
                        &g,
                        &deltanet_conv_silu_fold_bytes(cd, dc.d_conv as u32, 1),
                        &[dny, dw.conv, dw.cst, dny],
                        cd.div_ceil(64),
                        1,
                        "dn_conv_silu",
                    )));
                    // 4. L2 (NOT RMS) per q head and per k head, in place inside the fused `dny`
                    for off in [0, kd] {
                        nodes.push(Node::Step(make_step_named(
                            &g,
                            &deltanet_l2_heads_bytes(hk, hdv, c.eps, off),
                            &[dny],
                            hk,
                            1,
                            "dn_l2_heads",
                        )));
                    }
                    // 5. sigmoid(beta) and softplus(alpha + dt_bias)*a, in place. ONE invocation
                    //    per v-head at local size 1 — the group count IS the head count.
                    nodes.push(Node::Step(make_step_named(
                        &g,
                        &deltanet_gk_fold_bytes(hv, 1),
                        &[dnb, dngv, dw.dtb, dw.av],
                        hv,
                        1,
                        "dn_gk",
                    )));
                    // 6. the delta rule. `dny` is bound three times — q at 0, k at key_dim, v at
                    //    2*key_dim — so the fused conv output needs no copy stage.
                    nodes.push(Node::Step(make_step_named(
                        &g,
                        &deltanet_rule_rb_bytes(hdv, hv, hk, (0, kd, 2 * kd)),
                        &[dw.recur, dny, dny, dny, dngv, dnb, dno],
                        deltanet_rule_row_blocks(hdv),
                        hv,
                        "dn_rule",
                    )));
                    // 7. RMSNorm(o) * gain * silu(z), per v-head — qwen35's GDN fork
                    // (`gate_sigmoid` false; the qwen4exp chain passes its own flag)
                    nodes.push(Node::Step(make_step_named(
                        &g,
                        &deltanet_gate_norm_fold_bytes(hdv, hv, c.eps, false, 1),
                        &[dno, dnz, dw.ng],
                        hv,
                        1,
                        "dn_gate_norm",
                    )));
                    // 8. the output projection, quantising the gated readout on the way in
                    nodes.push(Node::Gemv(make_actq_gemv(
                        &g,
                        dw.out_cr,
                        dw.out_w,
                        dw.out_dm,
                        dno,
                        o,
                        hidden,
                        vd,
                        ActQ::Copy,
                        None,
                        dw.out_tl,
                    )));
                } else {
                    let ropefuse = !knot
                        && fusenorm
                        && l.qg.is_none()
                        && l.kg.is_none()
                        && envu("DEC_ROPEFUSE", 1) == 1;
                    let (qkv_y, qkv_p) = if ropefuse {
                        (qkvp, qkvp)
                    } else {
                        (qkv, partials)
                    };
                    if fusenorm && li == 0 {
                        let mut gm = make_fused_gemv(
                            &g, carrier, l.qkv_w, l.qkv_dm, l.ln1, cur, alt, cur, qkv_y, qkv_p,
                            ones, qkv_m_proj, hidden, c.eps, None, l.qkv_tl,
                        );
                        if ropefuse {
                            gm.stage2 = None;
                        }
                        nodes.push(Node::Gemv(gm));
                    } else if fusenorm {
                        let mut gm = make_fused_gemv(
                            &g,
                            l.qkv_cr,
                            l.qkv_w,
                            l.qkv_dm,
                            l.ln1,
                            cur,
                            alt,
                            d,
                            qkv_y,
                            qkv_p,
                            ones,
                            qkv_m_proj,
                            hidden,
                            c.eps,
                            Some(prev_ffn_segs),
                            l.qkv_tl,
                        );
                        if ropefuse {
                            gm.stage2 = None;
                        }
                        nodes.push(Node::Gemv(gm));
                        std::mem::swap(&mut cur, &mut alt);
                    } else {
                        nodes.push(Node::Step(if li > 0 {
                            make_step_named(
                                &g,
                                &rmsnorm_add_q_seg_bytes(hidden, c.eps, dpw, prev_ffn_segs),
                                &[x, l.ln1, d, xq, sxb, xs],
                                1,
                                1,
                                "rmsnorm_add_q_seg",
                            )
                        } else {
                            make_step_named(
                                &g,
                                &rmsnorm_fused_q_bytes(hidden, c.eps, dpw),
                                &[x, l.ln1, xq, sxb, xs],
                                1,
                                1,
                                "rmsnorm_fused_q",
                            )
                        }));
                        nodes.push(Node::Gemv(make_gemv(
                            &g,
                            l.qkv_cr,
                            l.qkv_w,
                            l.qkv_dm,
                            xq,
                            (xs, sxb),
                            qkv,
                            partials,
                            ones,
                            qkv_m_proj,
                            hidden,
                            false,
                            l.qkv_sb,
                            l.qkv_tl,
                        )));
                    }
                    // **`DEC_NOROPE=1` — a FLOOR PROBE, wrong output by construction.** Drops the
                    // fused_rope_kv stage entirely (so the qkv split-K fold and the KV append do not
                    // happen) purely to price the STAGE in the chain. It is dispatched at (nh+nkv) =
                    // 16 workgroups on an 84-SM card and moves ~1 KB, so its ~4.1 µs/token/layer is
                    // stage latency, not work — and the only way to recover it is to fuse it into a
                    // neighbour. This says what that fusion is worth BEFORE it is built; three
                    // isolated wins have already failed to convert in-chain.
                    // NOTE: this must skip BOTH branches. Gating only the fused one falls through to
                    // the unfused path, which pushes a bias add + a separate rope + append — 174
                    // dispatches instead of 150, i.e. the probe measured MORE work and read as a
                    // 34 tok/s "cost" for removing a stage.
                    let norope = envu("DEC_NOROPE", 0) == 1;
                    if norope {
                    } else if ropefuse {
                        let mut bufs = vec![qkv, l.kcq, l.vc, params, l.sk, qkvp];
                        if let Some(b) = l.qkv_b {
                            bufs.push(b);
                        }
                        nodes.push(Node::Step(make_step_named(
                            &g,
                            &fused_rope_kv_fold_bytes(
                                nh,
                                nkv,
                                hd,
                                tmax,
                                c.theta,
                                0,
                                s_qkv,
                                l.qkv_b.is_some(),
                                rope_dims,
                                v8,
                            ),
                            &bufs,
                            nh + nkv,
                            1,
                            "fused_rope_kv_fold",
                        )));
                    } else {
                        if let Some(b) = l.qkv_b {
                            nodes.push(Node::Step(make_step_named(
                                &g,
                                &add_inplace_bytes(qkv_m_proj, local_wg()),
                                &[qkv, b],
                                qkv_m_proj.div_ceil(local_wg()),
                                1,
                                "add_inplace",
                            )));
                        }
                        // ── de-interleave the gated q projection ────────────────────────────────
                        // Everything below this point addresses `qkv_live`, whose layout is the
                        // plain `[q | k | v]` every kernel in this chain already agrees on.
                        if let (Some(split), Some(gbuf)) = (qkv_split, attn_gatebuf) {
                            nodes.push(Node::Step(make_step_named(
                                &g,
                                &attn_qgate_split_fold_bytes(nh, nkv, hd, 1),
                                &[qkv, split, gbuf],
                                qkv_m.div_ceil(256),
                                1,
                                "attn_qgate_split",
                            )));
                        }
                        // **The QK-norm is SHAPE-detected, not architecture-branched** — the same rule
                        // `cpu_qk_norm` (model/forward.rs) applies on the reference side, and the two
                        // must agree or the gate grades a different model than it serves.
                        //   gain width == hd            → `heads` spans of `hd`   (Qwen3, per-head)
                        //   gain width == nh·hd / nkv·hd → ONE span of the whole projection (OLMoE)
                        // `qk_norm_module` is LocalSize 1 with a scalar `0..hd` loop and no
                        // head-blocking anywhere (glue.rs:414-457), so "one head of full width" is a
                        // legal instance of the SAME module — the whole-vector branch needs zero
                        // shader change, only (heads=1, hd=width).
                        // → (dispatch count, span width) for `qk_norm_bytes`.
                        let span = |gain_n: usize, heads: u32, what: &str| -> (u32, u32) {
                            match gain_n {
                                n if n == hd as usize => (heads, hd),
                                n if n == (heads * hd) as usize => (1, heads * hd),
                                n => panic!(
                                    "{what} width {n} is neither the head dim {hd} nor the projection \
                                     {} ({heads} x {hd}) — unknown QK-norm convention",
                                    heads * hd
                                ),
                            }
                        };
                        if li == 0 {
                            // Named ONCE, like `[moe-load] dialect:` — a shape-detected branch that
                            // prints nothing is a branch nobody can tell fired.
                            let show = |h: Option<Handle>, n: usize, heads: u32, what: &str| match h
                            {
                                Some(_) => format!("{:?}", span(n, heads, what)),
                                None => "none".into(),
                            };
                            eprintln!(
                                "gpu: qk_norm (dispatches, span) q {} k {} — hd {hd}, qn {qn}, kn {}",
                                show(l.qg, l.qg_n, nh, "q_norm"),
                                show(l.kg, l.kg_n, nkv, "k_norm"),
                                nkv * hd
                            );
                        }
                        let noqk = envu("DEC_NOQKNORM", 0) == 1;
                        if let Some(qg) = l.qg.filter(|_| !noqk) {
                            let (heads, width) = span(l.qg_n, nh, "q_norm");
                            nodes.push(Node::Step(make_step_named(
                                &g,
                                &qk_norm_bytes(heads, width, c.eps, 0),
                                &[qkv_live, qg],
                                heads,
                                1,
                                "qk_norm",
                            )));
                        }
                        if let Some(kg) = l.kg.filter(|_| !noqk) {
                            let (heads, width) = span(l.kg_n, nkv, "k_norm");
                            nodes.push(Node::Step(make_step_named(
                                &g,
                                &qk_norm_bytes(heads, width, c.eps, qn),
                                &[qkv_live, kg],
                                heads,
                                1,
                                "qk_norm",
                            )));
                        }
                        nodes.push(Node::Step(make_step_named(
                            &g,
                            &fused_rope_kv_bytes(
                                nh,
                                nkv,
                                hd,
                                tmax,
                                c.theta,
                                if knot { blk_knot } else { 0 },
                                rope_dims,
                                v8,
                            ),
                            // binding 9 is the V scale plane; the knot owns 5-8 and this chains
                            // after them so a non-v8 build binds exactly what it always did.
                            &if knot {
                                vec![
                                    qkv_live,
                                    l.kcq,
                                    l.vc,
                                    params,
                                    l.sk,
                                    l.bx.unwrap(),
                                    l.bxq.unwrap(),
                                    l.sbb.unwrap(),
                                    l.rho.unwrap(),
                                ]
                                .into_iter()
                                .chain(l.vsc)
                                .collect::<Vec<_>>()
                            } else {
                                vec![qkv_live, l.kcq, l.vc, params, l.sk]
                                    .into_iter()
                                    .chain(l.vsc)
                                    .collect::<Vec<_>>()
                            },
                            nh + nkv,
                            1,
                            "fused_rope_kv",
                        )));
                    }
                    if knot {
                        // ── the selector, degree-1: rank blocks by the ball bound, touching no key ──
                        // bindings 0=q 1=bxq 2=sb 3=params 4=pmax 5=ub 6=rho, dispatch (nh·nsplit, 1)
                        nodes.push(Node::Step(make_step_named(
                            &g,
                            &theta_scan_bytes(nh, nkv, hd, tmax, scale, blk_knot, nsplit),
                            &[
                                qkv_live,
                                l.bxq.unwrap(),
                                l.sbb.unwrap(),
                                params,
                                knot_pmax.unwrap(),
                                knot_ub.unwrap(),
                                l.rho.unwrap(),
                            ],
                            nh * nsplit,
                            1,
                            "theta_scan",
                        )));
                        // ── the cut: monad (sink) + local window kept unconditionally, content judged
                        // by the participation-ratio heavy rule. `cut=false` keeps every content block
                        // and is byte-identical to dense — the equivalence gate.
                        // bindings 0=pmax 1=ub 2=params 3=kept 4=nkept, dispatch (nh, 1)
                        nodes.push(Node::Step(make_step_named(
                            &g,
                            &theta_select_bytes(
                                nh,
                                tmax,
                                blk_knot,
                                nsplit,
                                envu("DEC_KNOT_SINK", 1),
                                envu("DEC_KNOT_LOCAL", 2),
                                // DEC_LSLACK, in thousandths so an integer env var can express it: the
                                // additive keep-more margin on the heavy threshold. 0 is the pure
                                // derived participation cut; larger keeps more blocks. It is the cheap
                                // probe for "is the cut dropping blocks the answer needed" — if score
                                // climbs toward dense as this grows, it is.
                                envu("DEC_LSLACK_M", 0) as f32 / 1000.0,
                                knot_cut,
                                // **THE POOL IS THE BUDGET.** `victims_suffice_iff_pool_covers_
                                // shortlist` is an IFF, so `|kept| ≤ P` is exactly the condition
                                // for the compact pool to be able to serve the selection — passing
                                // `pblk` here is what makes a pool smaller than `nb_knot` legal
                                // instead of a measurement of the failure. 0 (no compact pool) is
                                // the unbudgeted cut, byte-identical to before.
                                // `DEC_KNOT_BUDGET=0` disables the bound while keeping compact and
                                // the small pool — the null control that separates "the bisection
                                // is wrong" from "the compact addressing is wrong". Both were live
                                // at once, and without this dial the second hid behind the first.
                                if compact {
                                    envu("DEC_KNOT_BUDGET", pblk)
                                } else {
                                    0
                                },
                                envu("DEC_KNOT_BUDGET_ITERS", 10),
                            ),
                            &[
                                knot_pmax.unwrap(),
                                knot_ub.unwrap(),
                                params,
                                knot_kept.unwrap(),
                                knot_nkept.unwrap(),
                            ],
                            nh,
                            1,
                            "theta_select",
                        )));
                    }
                    if compact {
                        // ── residency: decide it where the kept list already IS ──────────────────
                        // Planning on the host is a readback per layer per step. `pool_alloc` is the
                        // device twin of `KvPool::plan` (bedrock::serve::model::kvpool), checked
                        // slot-for-slot against it in `examples/pool_gpu_check`. One WG per kv-head at
                        // LocalSize 1, which is what makes it atomic-free.
                        nodes.push(Node::Step(make_step_named(
                            &g,
                            &pool_alloc_bytes(nh, nkv, nb_knot, nb_knot, pblk, maxfill, blk_knot),
                            &[
                                knot_kept.unwrap(),
                                knot_nkept.unwrap(),
                                l.pslot_of.unwrap(),
                                l.pblock_at.unwrap(),
                                l.plast.unwrap(),
                                knot_slot.unwrap(),
                                pool_fills.unwrap(),
                                pool_nfill.unwrap(),
                                params,
                            ],
                            nkv,
                            1,
                            "pool_alloc",
                        )));
                        // ── the DELTA: only the misses cross the link ────────────────────────────
                        // `ColdTierDecode.delta_serve_is_exact` — a resident block needs no second
                        // fetch however far the selection moved, so this moves what the allocator
                        // just said was missing and nothing else.
                        nodes.push(Node::Step(make_step_named(
                            &g,
                            &pool_fill_bytes(nkv, hd, tmax, blk_knot, pblk, maxfill),
                            &[
                                l.kcq,
                                l.vc,
                                l.sk,
                                pool_fills.unwrap(),
                                l.pk.unwrap(),
                                l.pv.unwrap(),
                                l.psk.unwrap(),
                                pool_nfill.unwrap(),
                            ],
                            // `maxfill * nkv` until 2026-08-18, following a docstring the kernel
                            // had outgrown: `pool_fill` decodes `kvh = wg / NPART` and needs
                            // `nkv·NPART`. At nkv 2 that is 32, and 8-16 were dispatched — every
                            // one on kv-head 0, so kv-head 1's pool was never written.
                            apeiron::gpu::nn::pool_fill_groups(nkv),
                            1,
                            "pool_fill",
                        )));
                    }
                    nodes.push(Node::Step(make_step_named(
                        &g,
                        &flash_partial_bytes(
                            nh,
                            nkv,
                            hd,
                            // the stride the fetch walks. Under compact every plane is the POOL's, so
                            // the row pitch is the pool's position count, not the store's.
                            if compact { ppos } else { tmax },
                            scale,
                            nsplit,
                            if knot { blk_knot } else { 64 },
                            knot,
                            // The slot table (binding 10) is now bound and seeded to the identity, so
                            // this reads a real mapping rather than uninitialised staging. What is
                            // still owed before it MEANS anything is the delta filler that writes a
                            // non-identity slot: KvPool::plan + simt_nn::pool_fill.
                            compact,
                            v8,
                            // the SELECTOR's row stride for `kept`/`slot` — `nb_knot`, the real
                            // context's block count, NOT this kernel's `ppos/blk` under compact.
                            if knot { nb_knot } else { 0 },
                        ),
                        &if knot {
                            // knot adds 8=kept 9=nkept to the dense 0..7 (sparse.rs:484); compact adds
                            // 10=slot, chained so a non-compact build binds exactly what it always did.
                            vec![
                                qkv_live,
                                if compact { l.pk.unwrap() } else { l.kcq },
                                if compact { l.pv.unwrap() } else { l.vc },
                                part_o,
                                part_m,
                                part_l,
                                params,
                                if compact { l.psk.unwrap() } else { l.sk },
                                knot_kept.unwrap(),
                                knot_nkept.unwrap(),
                            ]
                            .into_iter()
                            .chain(knot_slot)
                            .chain(l.vsc)
                            .collect::<Vec<_>>()
                        } else {
                            vec![qkv_live, l.kcq, l.vc, part_o, part_m, part_l, params, l.sk]
                                .into_iter()
                                .chain(l.vsc)
                                .collect::<Vec<_>>()
                        },
                        nh * nsplit,
                        1,
                        "flash_partial",
                    )));
                    // The output gate multiplies the attention readout BEFORE `o_proj`, and under
                    // `combfuse` that readout never materialises — the split-K merge IS the
                    // o-projection's activation. So a gated model takes the unfused merge and pays
                    // one extra dispatch on 16 of 64 blocks.
                    let combfuse = combfuse && !attn_gate;
                    if actqfuse && combfuse {
                        // the split-K attention merge IS the o-projection's activation — one dispatch
                        nodes.push(Node::Gemv(make_actq_gemv(
                            &g,
                            l.o_cr,
                            l.o_w,
                            l.o_dm,
                            part_o,
                            o,
                            hidden,
                            qn,
                            ActQ::FlashCombine(hd, nsplit),
                            Some((part_m, part_l)),
                            l.o_tl,
                        )));
                    } else if actqfuse {
                        nodes.push(Node::Step(make_step_named(
                            &g,
                            &flash_combine_bytes(nh, hd, nsplit),
                            &[part_o, part_m, part_l, att],
                            nh * hd,
                            1,
                            "flash_combine",
                        )));
                        if let Some(gbuf) = attn_gatebuf.filter(|_| !no_attn_gate) {
                            nodes.push(Node::Step(make_step_named(
                                &g,
                                &attn_gate_apply_bytes(qn),
                                &[att, gbuf],
                                qn.div_ceil(256),
                                1,
                                "attn_gate_apply",
                            )));
                        }
                        nodes.push(Node::Gemv(make_actq_gemv(
                            &g,
                            l.o_cr,
                            l.o_w,
                            l.o_dm,
                            att,
                            o,
                            hidden,
                            qn,
                            ActQ::Copy,
                            None,
                            l.o_tl,
                        )));
                    } else {
                        nodes.push(Node::Step(make_step_named(
                            &g,
                            &flash_combine_bytes(nh, hd, nsplit),
                            &[part_o, part_m, part_l, att],
                            nh * hd,
                            1,
                            "flash_combine",
                        )));
                        if let Some(gbuf) = attn_gatebuf.filter(|_| !no_attn_gate) {
                            nodes.push(Node::Step(make_step_named(
                                &g,
                                &attn_gate_apply_bytes(qn),
                                &[att, gbuf],
                                qn.div_ceil(256),
                                1,
                                "attn_gate_apply",
                            )));
                        }
                        nodes.push(Node::Step(make_step_named(
                            &g,
                            &quantize_vec_bytes(qn, dpw),
                            &[att, xq, sxb, xs],
                            1,
                            1,
                            "quantize_vec",
                        )));
                        nodes.push(Node::Gemv(make_gemv(
                            &g,
                            l.o_cr,
                            l.o_w,
                            l.o_dm,
                            xq,
                            (xs, sxb),
                            o,
                            partials,
                            ones,
                            hidden,
                            qn,
                            fold,
                            l.o_sb,
                            l.o_tl,
                        )));
                    }
                }
                if routed {
                    // ── THE ROUTED FFN ────────────────────────────────────────────────────────
                    // Seven nodes replacing the dense pair, and the shape is the reference's
                    // (vLLM `fused_moe.py::fused_moe_kernel`, read in `results/moe-reference-set.md`):
                    // norm+quantise once, route once, then two gemvs over the slot axis with the
                    // SwiGLU between them. No combine dispatch — the down gemv applies the mixture
                    // weight in its epilogue and leaves the slots as separate rows of `d`, which
                    // the next stage's residual seg-reduce sums.
                    //
                    // The dense branch's `make_fused_gemv` cannot be reused here: it fuses the norm
                    // into ONE projection's weight transport, and a routed layer's first read is
                    // the router's `[n_experts, hidden]`, whose transport is ~1/1000th of an
                    // expert's — there is nothing to hide the reduction behind. So the norm is a
                    // standalone dispatch again, in place on `cur` (one workgroup, no ping-pong).
                    let lw = &model.layers[li];
                    assert!(
                        lw.shared.is_none(),
                        "routed GPU chain: shared expert not yet emitted (layer {li}, shared_dff \
{}). The CPU path runs it for EVERY token outside the top-k, so emitting the routed part alone \
would serve a different model at full speed rather than fail. Add the shared pair's two gemvs \
before enabling the GPU path for this checkpoint.",
                        c.shared_dff
                    );
                    let (
                        Some(rlogits),
                        Some(msel),
                        Some(mswt),
                        Some(megu),
                        Some(mxq),
                        Some(mxs),
                        Some(msx),
                    ) = (rlogits, msel, mswt, megu, mxq, mxs, msx)
                    else {
                        panic!(
                            "routed GPU chain: layer {li} has experts but the MoE scratch was not \
allocated (cfg.n_experts = {}, cfg.moe_dff = {}) — the config disagrees with the weights",
                            c.n_experts, c.moe_dff
                        )
                    };
                    // 1. residual + RMSNorm + activation quantise, in place on the live stream.
                    //    `dn_segs_o` is what THIS layer's attention-slot projection left in `o` —
                    //    the attention o-projection's count on an attention layer, the recurrent
                    //    output projection's on a delta-net one.
                    nodes.push(Node::Step(make_step_named(
                        &g,
                        &rmsnorm_add_q_seg_bytes(hidden, c.eps, dpw, dn_segs_o),
                        &[cur, l.ln2, o, xq, sxb, xs],
                        1,
                        1,
                        "rmsnorm_add_q_seg",
                    )));
                    // 2. the router: `n_experts` logits, fully reduced (stage 2 runs when split-K
                    //    picks s > 1 — `moe_topk` reads finished f32, not partials).
                    nodes.push(Node::Gemv(make_gemv(
                        &g,
                        carrier,
                        l.rt_w.unwrap(),
                        l.rt_dm.unwrap(),
                        xq,
                        (xs, sxb),
                        rlogits,
                        partials,
                        ones,
                        c.n_experts as u32,
                        hidden,
                        false,
                        false,
                        false, // the ROUTER's chart is uploaded by `updm`, not `chart` — no two-level face
                    )));
                    // 3. top-k on the device. A host round-trip is impossible here: the command
                    //    buffer is recorded once and replayed. Selection/weight semantics are
                    //    `route_topk`'s, term for term (bias steers selection only).
                    nodes.push(Node::Step(make_step_named(
                        &g,
                        &moe_topk_bytes(
                            c.n_experts as u32,
                            nx,
                            c.scoring == crate::serve::model::MoeScoring::Sigmoid,
                            c.norm_topk_prob,
                            c.routed_scale,
                        ),
                        &[rlogits, msel, mswt, l.rt_b.unwrap()],
                        1,
                        1,
                        "moe_topk",
                    )));
                    // 4. gate+up for every slot in one dispatch: one activation, `n_used` experts.
                    nodes.push(Node::Gemv(make_moe_gemv(
                        &g,
                        l.ex_gu_cr,
                        l.ex_gu_w.unwrap(),
                        l.ex_gu_dm.unwrap(),
                        xq,
                        (xs, sxb),
                        msel,
                        mswt,
                        megu,
                        2 * mdff,
                        hidden,
                        nx,
                        false,
                        false,
                    )));
                    // 5. SwiGLU + quantise per slot, one workgroup each (gid.y = slot).
                    nodes.push(Node::Step(make_step_named(
                        &g,
                        &silu_mul_q_slot_fold_bytes(mdff, dpw, 1),
                        &[megu, megu, mxq, msx, mxs],
                        1,
                        nx,
                        "silu_mul_q_slot",
                    )));
                    // 6. down, WEIGHTED and per-slot on the activation side: slot `s` folds its own
                    //    SwiGLU output against expert `sel[s]`, scaled by `swt[s]`, into
                    //    `d[s·hidden + r]`. The sum is the consumer's seg-reduce.
                    nodes.push(Node::Gemv(make_moe_gemv(
                        &g,
                        l.ex_dn_cr,
                        l.ex_dn_w.unwrap(),
                        l.ex_dn_dm.unwrap(),
                        mxq,
                        (mxs, msx),
                        msel,
                        mswt,
                        d,
                        hidden,
                        mdff,
                        nx,
                        true,
                        true,
                    )));
                } else if fusenorm {
                    nodes.push(Node::Gemv(make_fused_gemv(
                        &g,
                        l.gu_cr,
                        l.gu_w,
                        l.gu_dm,
                        l.ln2,
                        cur,
                        alt,
                        o,
                        gu,
                        partials,
                        ones,
                        2 * dff,
                        hidden,
                        c.eps,
                        Some(dn_segs_o),
                        l.gu_tl,
                    )));
                    std::mem::swap(&mut cur, &mut alt);
                } else {
                    nodes.push(Node::Step(make_step_named(
                        &g,
                        &rmsnorm_add_q_seg_bytes(hidden, c.eps, dpw, dn_segs_o),
                        &[x, l.ln2, o, xq, sxb, xs],
                        1,
                        1,
                        "rmsnorm_add_q_seg",
                    )));
                    nodes.push(Node::Gemv(make_gemv(
                        &g,
                        l.gu_cr,
                        l.gu_w,
                        l.gu_dm,
                        xq,
                        (xs, sxb),
                        gu,
                        partials,
                        ones,
                        2 * dff,
                        hidden,
                        false,
                        l.gu_sb,
                        l.gu_tl,
                    )));
                }
                if routed {
                    // the down projection is emitted above, inside the routed block
                } else if actqfuse {
                    nodes.push(Node::Gemv(make_actq_gemv(
                        &g,
                        l.dn_cr,
                        l.dn_w,
                        l.dn_dm,
                        gu,
                        d,
                        hidden,
                        dff,
                        ActQ::SiluMul(dff),
                        None,
                        l.dn_tl,
                    )));
                } else {
                    nodes.push(Node::Step(make_step_named(
                        &g,
                        &silu_mul_q_fold_bytes(dff, dff, dpw, 1),
                        &[gu, gu, xq, sxb, xs],
                        1,
                        1,
                        "silu_mul_q",
                    )));
                    nodes.push(Node::Gemv(make_gemv(
                        &g,
                        l.dn_cr,
                        l.dn_w,
                        l.dn_dm,
                        xq,
                        (xs, sxb),
                        d,
                        partials,
                        ones,
                        hidden,
                        dff,
                        fold,
                        l.dn_sb,
                        l.dn_tl,
                    )));
                }
                let _ = a;
                // what this layer LEFT in `d`, for the next stage's seg-reduce (§ the segs contract)
                prev_ffn_segs = if routed { nx } else { segs_d };
                // **`DEC_PAD=N` — the marginal cost of a dispatch, measured IN THE CHAIN.**
                // Every lever left on this path is "issue fewer dispatches", and the size of that
                // lever is the slope of tok/s in the dispatch count — not the 1.07 µs an isolated
                // chain shows, and not the 4.18 µs average that a token's real kernels imply.
                // These N no-ops per layer move NOTHING (one workgroup, one word) and depend on
                // nothing, so the slope they trace is the pure per-dispatch price of the barrier
                // and the tail. Fusing K dispatches is worth K times this, and nothing else.
                for _ in 0..envu("DEC_PAD", 0) {
                    nodes.push(Node::Step(make_step_named(
                        &g,
                        &nulldispatch_bytes(64, 0),
                        &[ones, ones],
                        // DEC_PAD_G: the pad's WORKGROUP count. A one-workgroup no-op retires
                        // instantly, so its marginal cost is the floor; a real gemv launches
                        // 76-224 workgroups and pays a longer tail. Sweeping this says which
                        // number a fusion would actually recover.
                        envu("DEC_PAD_G", 1),
                        1,
                        "pad",
                    )));
                }
                ls.push(nodes);
            }
            let final_rms = make_step_named(
                &g,
                &rmsnorm_add_q_seg_bytes(hidden, c.eps, dpw_lm, prev_ffn_segs),
                &[cur, final_norm, d, xq, sxb, xs],
                1,
                1,
                "rmsnorm_add_q_seg",
            );
            // the same normalization again, f32, into a host-visible buffer — the AC3 read surface.
            // One `hidden`-length vector op; negligible against the lm_head it sits beside.
            let (hid_buf, _hid_mem) = vk.buffer(
                c.hidden as u64 * 4,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC,
                MEMORY_DEVICE_LOCAL,
            )?;
            let final_rms_f32 = make_step_named(
                &g,
                &rmsnorm_add_seg_bytes(hidden, c.eps, prev_ffn_segs),
                &[cur, final_norm, d, hid_buf],
                1,
                1,
                "rmsnorm_add_seg",
            );
            // `DEC_DEBUG_ATT=1` — overwrite the hidden readback with the LAST attention layer's
            // post-combine, post-gate `att` (its first `hidden` elements). Wrong output by
            // construction; the only way to see an INTERMEDIATE of a chain whose one host-visible
            // buffer is the final hidden.
            // 1 = `att` (post-combine, post-gate), 2 = the pulled-out gate, 3 = the split's q,
            // 4 = the split's k, 5 = the split's v. Each answers "is THIS input right", which is
            // the question a wrong `att` leaves open.
            let debug_att = match envu("DEC_DEBUG_ATT", 0) {
                0 => None,
                m => {
                    let (buf, off) = match m {
                        1 => (att, 0),
                        2 => (attn_gatebuf.unwrap_or(att), 0),
                        3 => (qkv_live, 0),
                        4 => (qkv_live, qn),
                        _ => (qkv_live, qn + kn),
                    };
                    Some(make_step_named(
                        &g,
                        &copy_vec_bytes(hidden, off),
                        &[hid_buf, buf],
                        hidden.div_ceil(256),
                        1,
                        "debug_att",
                    ))
                }
            };
            let lm_head = vec![Node::Gemv(make_gemv(
                &g,
                lm_carrier,
                lm_w,
                lm_dm,
                xq,
                (xs, sxb),
                logits,
                partials,
                ones,
                vocab,
                hidden,
                false,
                false,
                lm_tl, // two-level when UNTIED; a tied head is the embed gather's face
            ))];

            // The single HOST_CACHED readback window: `[vocab logits | hidden]`, filled by one DMA
            // copy per token. HOST_CACHED first, plain host-visible as the fallback — the same
            // two-step `Gpu::host_read_buffer` makes, spelled out here because `GpuDecode` owns a raw
            // `Vk` rather than a `Gpu`.
            // `[DEC-ARGMAX]` the greedy token, computed on the DEVICE. The host still gets the whole
            // logit row (sampling needs the distribution and nothing above this changed), but a
            // caller that only wants argmax no longer has to scan 151 936 f32 on a core that has
            // been asleep on a fence: this box's governor is `powersave`, the core idles at 800 MHz
            // waiting for the submit, and the SAME two-pass host scan MEASURED 128 µs boosted and
            // 573 µs unboosted — 11-50% of a token, and pure variance in every number above it.
            // Two dispatches (~14 µs of GPU) replace it. The tie-break in `argmax_finish_module` was
            // changed to lowest-global-index precisely so this is the host's answer, not merely a
            // correct one.
            let amaxp = g.dev(2 * AMAX_P as usize * 4);
            // 8 bytes: `argmax_finish_module` writes the winning index into `params[1]`, i.e. at
            // BYTE OFFSET 4, because it was built to feed the on-device self-feed loop's params
            // buffer. A 4-byte buffer here made every device argmax garbage — caught by the warm
            // cross-check in `gpu_decode_bench` (512/512 mismatches), which is why that check exists.
            let amax_out = g.dev(8);
            let amax1 = make_step_named(
                &g,
                &argmax_partial_bytes(vocab, AMAX_P, 256),
                &[logits, amaxp],
                1,
                1,
                "argmax_partial",
            );
            let amax2 = make_step_named(
                &g,
                &argmax_finish_bytes(AMAX_P),
                &[amaxp, amax_out],
                1,
                1,
                "argmax_finish",
            );

            let rbytes = (c.vocab + c.hidden + 1) as u64 * 4;
            let (rb, rb_mem, rb_cached) = {
                let cached = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT | MEMORY_HOST_CACHED;
                let plain = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT;
                match vk.buffer(rbytes, BUFFER_USAGE_TRANSFER_DST, cached) {
                    Some((b, m)) => (b, m, true),
                    None => {
                        let (b, m) = vk.buffer(rbytes, BUFFER_USAGE_TRANSFER_DST, plain)?;
                        (b, m, false)
                    }
                }
            };
            if !rb_cached {
                eprintln!(
                    "gpu decode: no HOST_CACHED memory type — the logit readback stays write-combined"
                );
            }
            let logits_map = vk.map(rb_mem).cast::<f32>();
            let hidden_map = logits_map.add(c.vocab);
            let argmax_map = logits_map.add(c.vocab + c.hidden).cast::<u32>();

            let cb = vk.command_buffer();
            vk.begin(cb);
            // DEC_PROF — per-dispatch GPU time, from the chain that actually runs. Not a model of
            // the cost and not a dispatch count: a timestamp latched either side of every
            // dispatch, read back as ticks x timestamp_period. The alternative (arithmetic over
            // dispatch counts) put the blame on the wrong kernel once already.
            let prof = envu("DEC_PROF", 0) == 1 && vk.timestamp_valid_bits > 0;
            let mut plabels: Vec<String> = Vec::new();
            // EXACTLY the queries that will be written. `read_timestamps` reads pool.count with
            // QUERY_RESULT_WAIT, so an over-allocated pool waits forever on queries no dispatch
            // ever writes — measured as a run that sat at 2% GPU for ten minutes. The node lists
            // already exist here, so the count is known rather than estimated.
            let n_ticks: usize =
                1 + ls.iter().map(|l| l.len()).sum::<usize>() + 2 + lm_head.len() + 2;
            let qpool = prof.then(|| vk.timestamp_pool(n_ticks as u32 + 1));
            if let Some(q) = &qpool {
                vk.cmd_reset_timestamps(cb, q);
                vk.cmd_write_timestamp(cb, q, STAGE_ALL_COMMANDS, 0);
            }
            let mut pbytes: Vec<u64> = Vec::new();
            macro_rules! tick {
                ($name:expr) => {
                    tick!($name, 0u64)
                };
                ($name:expr, $b:expr) => {
                    if let Some(q) = &qpool {
                        plabels.push($name.to_string());
                        pbytes.push($b);
                        vk.cmd_write_timestamp(cb, q, STAGE_ALL_COMMANDS, plabels.len() as u32);
                    }
                };
            }
            let mut n_disp = rec_step(&vk, cb, &embed_step);
            tick!("embed");
            for layer in &ls {
                for n in layer {
                    n_disp += match n {
                        Node::Step(s) => {
                            let r = rec_step(&vk, cb, s);
                            tick!(s.name, s.bytes);
                            r
                        }
                        Node::Gemv(gm) => {
                            let r = rec_gemv(&vk, cb, gm);
                            tick!(format!("gemv m{} k{}", gm.m, gm.k), gm.bytes);
                            r
                        }
                    }
                }
            }
            n_disp += rec_step(&vk, cb, &final_rms);
            tick!("final_rms");
            n_disp += rec_step(&vk, cb, &final_rms_f32);
            tick!("final_rms_f32");
            // `DEC_DEBUG_ATT=1` — overwrite the hidden readback with the LAST attention layer's
            // post-combine, post-gate `att`. Wrong output by construction; the only way to see an
            // intermediate of a chain whose one host-visible buffer is the final hidden.
            if let Some(dbg) = debug_att {
                n_disp += rec_step(&vk, cb, &dbg);
                tick!("debug_att");
            }
            for n in &lm_head {
                n_disp += match n {
                    Node::Step(s) => {
                        let r = rec_step(&vk, cb, s);
                        tick!(s.name, s.bytes);
                        r
                    }
                    Node::Gemv(gm) => {
                        let r = rec_gemv(&vk, cb, gm);
                        tick!("lm_head", gm.bytes);
                        r
                    }
                }
            }
            // the chain stops at `logits` and hands it to the HOST — the whole difference from the
            // benchmark driver's on-device argmax, and what lets a session read a distribution.
            // ONE DMA copy of `[logits | hidden]` into the cached readback window, then a
            // TRANSFER→HOST barrier. The copy engine writes 608 KB at DMA speed and the host then
            // reads CACHED system memory; the old shape had the host read write-combined device
            // memory directly (see the `logits` allocation above).
            n_disp += rec_step(&vk, cb, &amax1);
            tick!("argmax_partial");
            n_disp += rec_step(&vk, cb, &amax2);
            tick!("argmax_finish");
            // The chain length IS the barrier count (`n_bar: n_disp` below), and DEC_BAR's own
            // note measures the batch-1 token as ~83% barrier. So a feature that adds dispatches
            // per layer pays for them 24-48 times a token, and the count must be visible when
            // judging one.
            println!(
                "gpu: recorded {n_disp} dispatches per token ({} per layer)",
                (n_disp as f64 - 5.0) / c.layers as f64
            );
            vk.barrier(
                cb,
                STAGE_COMPUTE,
                STAGE_TRANSFER,
                ACCESS_SHADER_WRITE,
                ACCESS_TRANSFER_READ,
            );
            let r1 = BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: c.vocab as u64 * 4,
            };
            (vk.copy_buffer)(cb, logits, rb, 1, &r1);
            let r2 = BufferCopy {
                src_offset: 0,
                dst_offset: c.vocab as u64 * 4,
                size: c.hidden as u64 * 4,
            };
            (vk.copy_buffer)(cb, hid_buf, rb, 1, &r2);
            let r3 = BufferCopy {
                src_offset: 4,
                dst_offset: (c.vocab + c.hidden) as u64 * 4,
                size: 4,
            };
            (vk.copy_buffer)(cb, amax_out, rb, 1, &r3);
            vk.barrier(
                cb,
                STAGE_TRANSFER,
                STAGE_HOST,
                ACCESS_TRANSFER_WRITE,
                ACCESS_HOST_READ,
            );
            check((vk.end_cb)(cb), "vkEndCommandBuffer");

            // the bridge's handles, taken BEFORE the graph is forgotten: the per-layer KV caches the
            // seed writes, the staging window it stages through, and one resettable command buffer.
            let kv_handles: Vec<(Handle, Handle, Handle)> =
                lg.iter().map(|l| (l.kcq, l.sk, l.vc)).collect();
            let seed_cb = vk.command_buffer();
            // copied out of `g` here: `g` borrows `&vk`, and the constructor below moves `vk`
            let (stage_buf, stage_ptr) = (g.stage_buf, g.stage_ptr);

            // the graph must outlive every submit; dropping it would invalidate the recorded cb
            // (the forgets kept below are the types with a real Drop; the rest drop the same).
            std::mem::forget(ls);
            std::mem::forget(lm_head);
            std::mem::forget(lg);

            Some(GpuDecode {
                vk,
                cb,
                logits_map,
                params_map,
                hidden_map,
                argmax_map,
                vocab: c.vocab,
                hidden: c.hidden,
                hout: vec![0f64; c.hidden],
                tmax,
                n_disp,
                n_bar: n_disp,
                qpool,
                pool_nfill_map,
                pfills: 0.0,
                plabels,
                pbytes,
                ptotals: Vec::new(),
                pticks: 0,
                t_gpu: 0.0,
                t_read: 0.0,
                n_step: 0,
                owner: 0,
                dev_len: 0,
                kv_handles,
                stage_buf,
                stage_ptr,
                seed_cb,
                layers: c.layers,
                nkv: c.nkv,
                hd: c.hd,
                t_seed: 0.0,
                n_seed: 0,
                recur_bufs,
                kv_tier: None,
                kv_capture: Vec::new(),
                q4: None,
            })
        }
    }

    /// One decode step: write `(pos, tok)`, replay the recorded chain, read the full logit row back.
    /// Same signature shape as the CPU `advance`, so `Engine` dispatches on the state and nothing
    /// above it changes.
    pub fn step(&mut self, pos: usize, tok: usize) -> &[f32] {
        assert!(
            (pos as u32) < self.tmax,
            "gpu decode: pos {pos} exceeds tmax {}",
            self.tmax
        );
        unsafe {
            self.params_map.write_volatile(pos as u32);
            self.params_map.add(1).write_volatile(tok as u32);
            let t0 = std::time::Instant::now();
            self.vk.submit_wait(self.cb);
            let t1 = std::time::Instant::now();
            // DEC_PROF: the queue has drained, so the timestamps for THIS step are readable. Ticks
            // between consecutive queries are that dispatch's GPU time; the pool is reset at the
            // head of the chain so every submit overwrites cleanly.
            if let Some(q) = &self.qpool {
                let ts = self.vk.read_timestamps(q);
                let per = self.vk.timestamp_period as f64 / 1000.0; // ticks -> µs
                if self.ptotals.len() < self.plabels.len() {
                    self.ptotals = vec![0.0; self.plabels.len()];
                }
                for i in 0..self.plabels.len() {
                    self.ptotals[i] += ts[i + 1].wrapping_sub(ts[i]) as f64 * per;
                }
                self.pticks += 1;
                if !self.pool_nfill_map.is_null() {
                    let n = self.nkv;
                    let mut f = 0u32;
                    for i in 0..n {
                        f += self.pool_nfill_map.add(i).read_volatile();
                    }
                    self.pfills += f as f64;
                }
            }
            // The logit row is NOT copied into a scratch `Vec` — the caller reads the mapped
            // HOST_CACHED window directly. The old shape read a WRITE-COMBINED device mapping, where
            // an element-wise `read_volatile` loop would have been 151 936 separate bus
            // transactions, so a bulk `copy_nonoverlapping` into a Vec was the fix. With the DMA
            // copy into cached system memory (`GpuDecode::new`) the mapping is ordinary cached DRAM,
            // and that extra 608 KB pass is now pure cost: the consumer (argmax/sampler) reads the
            // vocab row exactly once either way. MEASURED 44 µs/token of copy removed.
            // Only the `hidden` is materialized, because its consumer wants f64.
            for (o, i) in self.hout.iter_mut().zip(0..self.hidden) {
                *o = *self.hidden_map.add(i) as f64;
            }
            self.t_gpu += (t1 - t0).as_secs_f64() * 1e6;
            self.t_read += t1.elapsed().as_secs_f64() * 1e6;
            self.n_step += 1;
            std::slice::from_raw_parts(self.logits_map, self.vocab)
        }
    }

    /// Zero the per-step cost counters (`t_gpu`/`t_read`/`n_step`) — call before a timed window.
    /// **Zero the delta-net carry — call this at the start of every new SEQUENCE.**
    ///
    /// A hybrid's recurrent state is not addressed by `pos`: rewinding `pos` to 0 restarts
    /// attention and leaves the delta-net holding the previous sequence. There is no token index
    /// that clears it, so it is cleared explicitly, and a caller that forgets gets a model
    /// answering from the last conversation at full speed with zero argmax mismatches.
    ///
    /// `vkCmdFillBuffer` rather than a staged upload: the state is a few MB of zeros and the fill
    /// is a device-side memset, so this costs one short command buffer rather than a host copy.
    /// A dense model has no recurrent buffers and this is a no-op.
    pub fn reset_recurrent(&mut self) {
        // ── the KV tier's slot map (Orca item 579): re-seeded with the recurrent carry ────────
        // every slot EMPTY (`0xFFFFFFFF`), every stamp 0, the fill counters 0, the tally 0 — a
        // fresh sequence starts with an empty pool exactly as it starts with a cleared carry
        if let Some(kt) = self.kv_tier.as_ref() {
            unsafe {
                let cb = self.vk.command_buffer();
                self.vk.begin(cb);
                for layer in kt.per_layer.iter().flatten() {
                    let nb = kt.tmax.div_ceil(layer.kpool);
                    (self.vk.fill_buffer)(
                        cb,
                        layer.slot_of,
                        0,
                        (kt.nkv * nb as usize * 4) as u64,
                        u32::MAX,
                    );
                    (self.vk.fill_buffer)(
                        cb,
                        layer.block_at,
                        0,
                        (kt.nkv * layer.geom.pslots as usize * 4) as u64,
                        u32::MAX,
                    );
                    (self.vk.fill_buffer)(
                        cb,
                        layer.last_used,
                        0,
                        (kt.nkv * layer.geom.pslots as usize * 4) as u64,
                        0,
                    );
                }
                self.vk.barrier(
                    cb,
                    STAGE_TRANSFER,
                    STAGE_COMPUTE,
                    ACCESS_TRANSFER_WRITE,
                    ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
                );
                check((self.vk.end_cb)(cb), "vkEndCommandBuffer");
                self.vk.submit_wait(cb);
            }
            if let Some(kt) = self.kv_tier.as_mut() {
                kt.misses = 0;
                kt.kept = 0;
                kt.steps = 0;
                for (li, o) in kt.overflow_now.iter_mut().enumerate() {
                    *o = 0;
                    // the host-visible fill/overflow words: pool_alloc writes the first `nkv`
                    // fresh every step and only INCREMENTS the overflow words, so a fresh
                    // sequence zeroes them here
                    if let Some(layer) = kt.per_layer.get(li).and_then(|l| l.as_ref()) {
                        unsafe {
                            for w in 0..2 * kt.nkv {
                                layer.nfill_map.add(w).write_volatile(0);
                            }
                        }
                    }
                }
            }
        }
        // the two-backends capture re-arms with the fresh state: every run through the capture
        // position takes its own read (item 633: at v0.4.1 the flash was not reproducible run to
        // run; apeiron PR 89 closes that at the pinned v0.4.2 — the per-run captures are the
        // evidence at either pin)
        for k in &mut self.kv_capture {
            k.taken = None;
        }
        if self.recur_bufs.is_empty() {
            return;
        }
        unsafe {
            let cb = self.vk.command_buffer();
            self.vk.begin(cb);
            for &(h, bytes) in &self.recur_bufs {
                (self.vk.fill_buffer)(cb, h, 0, bytes, 0);
            }
            self.vk.barrier(
                cb,
                STAGE_TRANSFER,
                STAGE_COMPUTE,
                ACCESS_TRANSFER_WRITE,
                ACCESS_SHADER_READ,
            );
            check((self.vk.end_cb)(cb), "vkEndCommandBuffer");
            self.vk.submit_wait(cb);
        }
    }

    /// How many recurrent buffers [`Self::reset_recurrent`] clears — 0 on a dense model. Exposed so
    /// a caller can report the reset rather than assume it.
    pub fn recurrent_buffers(&self) -> usize {
        self.recur_bufs.len()
    }

    // ── THE KV TIER and THE CAPTURE (Orca item 579) ─────────────────────────────────────────

    /// The KV tier this context was built with: `None` on the full-resident incumbent and on the
    /// dense chain; the pools, the bytes and the share a row quotes otherwise.
    pub fn kv_tier_info(&self) -> Option<crate::serve::model::kv_tier::KvTierInfo> {
        use crate::serve::model::kv_tier::tier_info;
        let kt = self.kv_tier.as_ref()?;
        let geoms: Vec<_> = kt.per_layer.iter().flatten().map(|l| l.geom).collect();
        Some(tier_info(
            kt.share,
            &geoms,
            kt.kn,
            kt.nkv,
            kt.attn_layers,
            kt.tmax,
        ))
    }

    /// The run's hit/miss tally since the last fresh state ([`Self::reset_recurrent`] zeroes it).
    pub fn kv_tally(&self) -> Option<crate::serve::model::kv_tier::KvTally> {
        use crate::serve::model::kv_tier::{plane_bytes_per_position, KvTally};
        let kt = self.kv_tier.as_ref()?;
        let per_kv_head = plane_bytes_per_position(kt.kn, kt.nkv) / kt.nkv.max(1);
        let kpool = kt
            .per_layer
            .iter()
            .flatten()
            .map(|l| l.kpool as u64)
            .max()
            .unwrap_or(1);
        Some(KvTally {
            misses: kt.misses,
            hits: kt.kept.saturating_sub(kt.misses),
            overflow: kt.overflow(),
            steps: kt.steps,
            miss_bytes: kt.misses * kpool * per_kv_head as u64,
        })
    }

    /// The two-backends capture this context is armed with and has not taken yet: the first
    /// `(layer, pos)` still owed.
    pub fn kv_capture_armed(&self) -> Option<(usize, usize)> {
        self.kv_capture
            .iter()
            .find(|k| k.taken.is_none())
            .map(|k| (k.layer, k.pos))
    }

    /// The KV tier's overflow events so far (Orca item 579): `pool_alloc`'s counters summed over
    /// the tiered layers, as the last step's tally read them; 0 without a tier.
    pub(crate) fn kv_overflow_events(&self) -> u64 {
        self.kv_tier.as_ref().map_or(0, KvTierDev::overflow)
    }

    /// Take the two-backends captures that have been read (one per armed layer, each after the
    /// step at its position); `None` when nothing is left to take.
    pub fn kv_capture_take(&mut self) -> Option<crate::serve::kv_twobackend::AttentionCapture> {
        self.kv_capture.iter_mut().find_map(|k| k.taken.take())
    }

    pub fn reset_timers(&mut self) {
        self.t_gpu = 0.0;
        self.t_read = 0.0;
        self.n_step = 0;
    }

    /// The full logit row for the step just run — the same slice [`GpuDecode::step`] returned,
    /// re-borrowable without stepping. Valid until the next [`GpuDecode::step`].
    pub fn step_logits(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.logits_map, self.vocab) }
    }

    /// **The greedy token for the step just run, computed ON THE DEVICE** — identical to
    /// `logits.iter().position(max)` on the host, including the lowest-index tie-break
    /// (`argmax_finish_module`), and free of the host's full-vocab scan. Valid until the next
    /// [`GpuDecode::step`]. Callers that sample rather than argmax still read [`GpuDecode::step`]'s
    /// full row; this is the fast path for greedy decode.
    pub fn last_argmax(&self) -> usize {
        unsafe { self.argmax_map.read() as usize }
    }

    /// The final normalized hidden for the step just run — the surface `RidgeStream`/`RidgeAdapter`
    /// fold and read on. Valid until the next [`GpuDecode::step`].
    pub fn last_hidden(&self) -> &[f64] {
        &self.hout
    }

    /// **The batched-prefill bridge's SEED** (`SERVEFOLD_GPU_PREFILL`): upload positions `0..n` of a
    /// `CpuState` KV mirror into the device caches, so the decode continues from a window the
    /// prefill STACK folded batched instead of stepping every window token through the full
    /// per-token chain (measured 8.46 ms/token at 8B — the wall `INDEX.md`'s
    /// "`SERVEFOLD_GPU` + `SERVEFOLD_PREFILL_STACK` MUTUALLY EXCLUSIVE" trap row documents).
    ///
    /// **This is a LAYOUT transform, not a re-quantization, on K.** `CpuState` holds int8 K codes
    /// with a per-(position, kv-head) absmax scale — the identical scheme the device rope kernel
    /// writes — so the codes and scales are copied verbatim into the device layout
    /// (`Kq[(kvh·(hd/4)+w)·tmax + pos]` 4 codes/word, `sk[kvh·tmax + pos]`; the host mirror is
    /// `kc[(h·hd+d)·cap + pos]`, `ks[pos·nkv + h]` — the scale transpose is the exact defect the
    /// stack's own `seed_kv` documents). V is stored f16 UNQUANTIZED on the device
    /// (`V[(kvh·tmax+pos)·hd + lane]`), so the mirror's int8 V dequantizes through its scale into
    /// f16 — the value the CPU attention reads, on the f16 grid.
    ///
    /// One staging pack (pool-parallel over layers) → one command buffer of `vkCmdCopyBuffer`
    /// regions per staged group → one submit. Groups split only when the pack outgrows the 256 MB
    /// staging window (8B at n = 640 stages ~72 MB).
    /// **`DEC_PROF=1` — where the token's GPU time actually goes, by kernel.**
    ///
    /// Aggregated over every step since construction: one row per distinct dispatch label, its
    /// total µs per token, and its share. This is measured from timestamps latched around each
    /// dispatch in the chain that runs in production — not a dispatch count, and not arithmetic
    /// over one. Reasoning from the count blamed the wrong kernel once already.
    pub fn prof_report(&self) {
        if self.pticks == 0 || self.ptotals.is_empty() {
            println!("[DEC_PROF] disarmed — run with DEC_PROF=1");
            return;
        }
        let n = self.pticks as f64;
        let mut by: Vec<(String, f64, u32, u64)> = Vec::new();
        for (i, l) in self.plabels.iter().enumerate() {
            let b = self.pbytes.get(i).copied().unwrap_or(0);
            match by.iter_mut().find(|(k, _, _, _)| k == l) {
                Some(e) => {
                    e.1 += self.ptotals[i];
                    e.2 += 1;
                    e.3 += b;
                }
                None => by.push((l.clone(), self.ptotals[i], 1, b)),
            }
        }
        by.sort_by(|a, b| b.1.total_cmp(&a.1));
        let tot: f64 = by.iter().map(|e| e.1).sum::<f64>() / n;
        println!(
            "\n[DEC_PROF] per-kernel GPU µs/token over {} steps",
            self.pticks
        );
        // GB/s is the audit column: a kernel at the card's roofline can only be fixed by moving
        // FEWER bytes (a format change), one far below it can be fixed by the kernel. `—` means
        // the dispatch has no declared byte count — unmeasured, which must not read as fast.
        println!(
            "  {:<22}{:>10}{:>9}{:>8}{:>10}{:>9}",
            "kernel", "µs/token", "% gpu", "calls", "MB/tok", "GB/s"
        );
        println!("  {}", "-".repeat(70));
        for (l, t, c, b) in &by {
            let us = t / n;
            let mb = *b as f64 / 1e6;
            let bw = if *b > 0 {
                format!("{:.0}", *b as f64 / (us * 1e3))
            } else {
                "—".into()
            };
            let mbs = if *b > 0 {
                format!("{mb:.1}")
            } else {
                "—".into()
            };
            println!(
                "  {:<22}{:>10.1}{:>8.1}%{:>8}{:>10}{:>9}",
                l,
                us,
                100.0 * us / tot,
                c,
                mbs,
                bw
            );
        }
        println!("  {}", "-".repeat(70));
        let btot: u64 = by.iter().map(|e| e.3).sum();
        println!(
            "  {:<22}{:>10.1}{:>8.1}%{:>8}{:>10.1}{:>9.0}",
            "GPU total",
            tot,
            100.0,
            self.plabels.len(),
            btot as f64 / 1e6,
            btot as f64 / (tot * 1e3)
        );
        if self.pfills > 0.0 {
            println!(
                "  pool: {:.1} blocks filled per token across all kv-heads and layers",
                self.pfills / n
            );
        }
    }

    pub fn seed_kv(&mut self, st: &CpuState, n: usize) {
        let t0 = std::time::Instant::now();
        let (nkv, hd, layers) = (self.nkv, self.hd, self.layers);
        let tmax = self.tmax as usize;
        let cap = crate::serve::model::kv_cap();
        let n = n.min(tmax).min(cap);
        if n == 0 || hd % 4 != 0 {
            return;
        }
        let wpr = hd / 4; // words per (head, position) — 4 codes/word along the dim axis
        let kbytes = nkv * wpr * n * 4;
        let skbytes = nkv * n * 4;
        let vbytes = nkv * n * hd * 2;
        let per_layer = kbytes + skbytes + vbytes;
        assert!(
            per_layer <= STAGE_CAP,
            "seed_kv: one layer outgrows the staging window"
        );
        let pool = apeiron::map::hashtrinity::par::Pool::global();
        let mut l0 = 0usize;
        while l0 < layers {
            let mut l1 = l0;
            while l1 < layers && (l1 - l0 + 1) * per_layer <= STAGE_CAP {
                l1 += 1;
            }
            let group = l1 - l0;
            // ── pack this group's layers into the staging window, disjoint slices in parallel ──
            let sp = apeiron::map::hashtrinity::par::SendPtr(self.stage_ptr);
            let (kcs, kss, vcs, vss) = (&st.kc, &st.ks, &st.vc, &st.vs);
            pool.dispatch(group, |gi| {
                let l = l0 + gi;
                // SAFETY: layer `gi` of the group writes only its own `per_layer` slice of the
                // staging window; the mirror vectors are read-only here.
                let base = unsafe { sp.add(gi * per_layer) };
                let (kc, ks, vc, vs) = (&kcs[l], &kss[l], &vcs[l], &vss[l]);
                let mut off = 0usize;
                // K codes, device word layout: word (h, w, pos) = codes for dims 4w..4w+3
                for h in 0..nkv {
                    for w in 0..wpr {
                        for pos in 0..n {
                            for j in 0..4 {
                                let c = kc[(h * hd + 4 * w + j) * cap + pos] as u8;
                                unsafe { base.add(off).write(c) };
                                off += 1;
                            }
                        }
                    }
                }
                // K scales, transposed host [pos][head] → device [head][pos]
                for h in 0..nkv {
                    for pos in 0..n {
                        let s = ks[pos * nkv + h].to_le_bytes();
                        for (j, b) in s.into_iter().enumerate() {
                            unsafe { base.add(off + j).write(b) };
                        }
                        off += 4;
                    }
                }
                // V, dequantized int8·scale → f16 on the device grid
                for h in 0..nkv {
                    for pos in 0..n {
                        let s = vs[pos * nkv + h];
                        let row = (h * cap + pos) * hd;
                        for d in 0..hd {
                            let b = modelfold::quant::seal::f16_bits(vc[row + d] as f32 * s)
                                .to_le_bytes();
                            unsafe {
                                base.add(off).write(b[0]);
                                base.add(off + 1).write(b[1]);
                            }
                            off += 2;
                        }
                    }
                }
                debug_assert_eq!(off, per_layer);
            });
            // ── record every region of the group into the one resettable cb, one submit ──
            unsafe {
                self.vk.begin(self.seed_cb);
                for gi in 0..group {
                    let l = l0 + gi;
                    let sbase = (gi * per_layer) as u64;
                    let (kcq, sk, vc) = self.kv_handles[l];
                    let kregs: Vec<BufferCopy> = (0..nkv * wpr)
                        .map(|r| BufferCopy {
                            src_offset: sbase + (r * n * 4) as u64,
                            dst_offset: (r * tmax * 4) as u64,
                            size: (n * 4) as u64,
                        })
                        .collect();
                    (self.vk.copy_buffer)(
                        self.seed_cb,
                        self.stage_buf,
                        kcq,
                        kregs.len() as u32,
                        kregs.as_ptr(),
                    );
                    let sregs: Vec<BufferCopy> = (0..nkv)
                        .map(|h| BufferCopy {
                            src_offset: sbase + (kbytes + h * n * 4) as u64,
                            dst_offset: (h * tmax * 4) as u64,
                            size: (n * 4) as u64,
                        })
                        .collect();
                    (self.vk.copy_buffer)(
                        self.seed_cb,
                        self.stage_buf,
                        sk,
                        sregs.len() as u32,
                        sregs.as_ptr(),
                    );
                    let vregs: Vec<BufferCopy> = (0..nkv)
                        .map(|h| BufferCopy {
                            src_offset: sbase + (kbytes + skbytes + h * n * hd * 2) as u64,
                            dst_offset: (h * tmax * hd * 2) as u64,
                            size: (n * hd * 2) as u64,
                        })
                        .collect();
                    (self.vk.copy_buffer)(
                        self.seed_cb,
                        self.stage_buf,
                        vc,
                        vregs.len() as u32,
                        vregs.as_ptr(),
                    );
                }
                self.vk.barrier(
                    self.seed_cb,
                    STAGE_TRANSFER,
                    STAGE_COMPUTE,
                    ACCESS_TRANSFER_WRITE,
                    ACCESS_SHADER_READ,
                );
                check((self.vk.end_cb)(self.seed_cb), "vkEndCommandBuffer");
                self.vk.submit_wait(self.seed_cb);
            }
            l0 = l1;
        }
        self.dev_len = n;
        self.t_seed += t0.elapsed().as_secs_f64() * 1e6;
        self.n_seed += 1;
        use std::sync::atomic::Ordering;
        crate::serve::SEED_STATS[3].fetch_add(1, Ordering::Relaxed);
        crate::serve::SEED_STATS[4].fetch_add(n as u64, Ordering::Relaxed);
        crate::serve::SEED_STATS[5].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// `SERVEFOLD_GPU_PREFILL=1` — the GPU decode's batched-prefill bridge: the prefill stack folds the
/// window's KV into the state's `CpuState` MIRROR batched, and the decode seeds its device caches
/// from it ([`GpuDecode::seed_kv`]) instead of folding the window one token at a time through
/// [`GpuDecode::step`]. Default OFF: unset, the mirror's watermark never moves and the serve path is
/// byte-identical to the pre-bridge code (this lane's D3 null control).
pub fn gpu_prefill_on() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        std::env::var("SERVEFOLD_GPU_PREFILL")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(false)
    })
}

/// `SERVEFOLD_CLOZE_GPU=1` — `rank_conts` (the `rp` cloze instrument) runs its prefix AND its
/// candidate scoring on the prefill stack instead of the CPU reference kernels. Its own dial, not
/// `SERVEFOLD_GPU_PREFILL`'s: one flag must not arm the other's path. Default OFF (D3 null:
/// unset, the instrument is byte-identical to the pre-flag code).
pub fn cloze_gpu_on() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        std::env::var("SERVEFOLD_CLOZE_GPU")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(false)
    })
}

// ═══════════════════════════════════════════════════════════════════════════════════════════════
// GpuPrefill — the PROJECTIONS of a batched prefill chunk, on the device
// ═══════════════════════════════════════════════════════════════════════════════════════════════

use apeiron::gpu::simt::{
    gemv_dp4a_batch_bytes, gemv_dp4a_batch_rt_bytes, gemv_dp4a_sb_bytes, gemv_dp4a_sb_pb_bytes,
};
use apeiron::gpu::{Buffer, DescriptorSet, Dispatch, Gpu, Pipeline};
use apeiron::map::hashtrinity::Table;

/// Batch tile for the prefill GEMM (`SERVEFOLD_PREFILL_BT`) — activation columns folded per weight
/// load. Measured standalone (`modelfold --example prefill_dp4a`, qwen2.5-0.5B shapes, b = 640,
/// projections only): bt 1 → 7 159 tok/s, 2 → 11 969, 4 → 17 354, 8 → 20 953, 16 → 21 065. 8 is the
/// knee; below it the 81 MB lm-head chart is DRAM-bound on its own weight stream.
pub fn prefill_bt() -> u32 {
    envu("SERVEFOLD_PREFILL_BT", 8).max(1)
}

/// The largest batch tile [`prefill_tile`] will choose — the activation and output scratch are
/// padded to a multiple of THIS, so a plan may mix per-shape tiles and every node still reads only
/// rows the caller zeroed.
pub const PREFILL_BT_MAX: usize = 32;

/// **The 2-D tile + unit-unroll for one SUPERBLOCK GEMM shape.** The per-32 rule ([`prefill_tile`])
/// does not carry over, and NOT for the reason the register arithmetic suggests. The driver's own
/// statistics (`modelfold --example simt_sass stack`, `VK_KHR_pipeline_executable_properties`) say
/// the superblock kernel is the *heavier* one per output — **166 registers at bt4×rt8 (32 outputs)
/// against the per-32 kernel's 124 at bt8×rt4 (also 32)** — because it holds a whole 256-weight
/// superblock's worth of extracted planes live. Zero spill (`Stack Size` 0) on every tile in the
/// table, so the allocator is not the binding constraint at `rt·bt = 32` for either kernel.
///
/// The values are the measured optima of the full admissible sweep at b = 640
/// (`modelfold --example prefill_sb`, both kernels swept, GPU-active device timestamps):
/// qkv 8×4, o 4×8, gateup 4×8, down 4×8 (uu 2), lm_head 4×8 — `rt·bt = 32` with the batch tile
/// SMALL. **The obvious L2 story for a bigger batch tile is measured FALSE in the wired stack**:
/// weight traffic is `chart × b/bt`, so bt 4 → 8 → 16 → 32 should cut it 8× and pay for itself once
/// the 91 MB of body chart stops fitting in this box's 64 MB L2 — the wired b = 640 numbers are
/// 25 060 / 21 536 / 23 787 / 6 572 tok/s. Monotone the wrong way past bt 4. The chart is re-read
/// per tile out of L2, one layer at a time, and the tile is not what limits it.
/// `SERVEFOLD_SB_TILE=bt:rt:uu` pins all three.
pub fn prefill_tile_sb(m: u32, _k: u32, local: u32) -> (u32, u32, u32) {
    if let Ok(v) = std::env::var("SERVEFOLD_SB_TILE") {
        let p: Vec<u32> = v.split(':').filter_map(|s| s.parse().ok()).collect();
        return (
            *p.first().unwrap_or(&4),
            *p.get(1).unwrap_or(&8),
            *p.get(2).unwrap_or(&1),
        );
    }
    // uu = 2 unrolls the whole 256-weight superblock. It used to be reserved for the deep-k shape
    // because the extra binary bought nothing elsewhere; once the activation tile is staged in
    // shared (`simt::sb_lds`) the unrolled form ALSO makes every shared index a compile-time
    // literal, so the driver forms `LDS [Rn+imm]` with no address chain at all — and it wins on
    // every shape wired (gateup 4 061 → 3 748 µs, down 2 543 → 2 465 at the same 4×4 tile).
    let uu = 2;
    // `rt·bt = 16`, not 32, and the batch tile is the SMALL one — both read off the wired node
    // profile (`servefold prefill`, b = 640, `SERVEFOLD_SB_TILE` pinned, POOL_WIDTH 6, idle):
    //
    //   tile    qkv     o   gateup   down   |  LAST-arm chunk
    //   4:4:2   901   518    3 748  2 465   |   19.4 ms  33 016 tok/s
    //   4:2:2   644   535    3 833  2 805   |   21.3     30 084
    //   8:4:1   794   635    4 081  2 876   |   21.2     30 159
    //   8:4:2  1 195   716    3 968  3 524   |   21.5     29 728
    //   4:8:2  1 025   634    4 008  3 582   |   22.6     28 365
    //   8:8:2  3 344  3 023   7 321 13 013   |  126.5      5 061   (2·rt·bt = 128, the cliff)
    //   16:2:2 4 702  2 666  24 420  4 887   |   54.8     11 682
    //
    // The old rule's `rt·bt = 32` was correct for the UNSTAGED kernel, where the activation load
    // cost `LEA + ISETP + LDG` per word and a big `rt` was the only way to amortize it over rows.
    // Staged, that load is one `LDS` slot, so the binding constraint moves back to occupancy and
    // the 32-accumulator tile wins over the 64-accumulator one.
    //
    // The waste guard tightens 50 % → 25 % for the same reason it exists: `qkv` (m = 1152) at
    // rt = 4 covers 1 536 rows to compute 1 152, and dropping to rt = 2 (1 280 rows, 11 % waste)
    // measures 901 → 644 µs. No shape here loses by it.
    let mut rt = 4u32;
    while rt > 1 {
        let slabs = m.div_ceil(local * rt);
        if (slabs * local * rt - m) * 4 <= m {
            break;
        }
        rt /= 2;
    }
    (4, rt, uu)
}

/// **The 2-D tile for one GEMM shape, DERIVED from the measured knees, not tabulated.**
///
/// Three facts came out of the sweep (`modelfold --example prefill_dp4a`, Q4, b = 640, box idle),
/// and this function is exactly those three facts and nothing else:
///
/// 1. **`rt·bt ≤ 64`.** The kernel holds `2·rt·bt` accumulators live (an i32 quantized sum and an
///    f32 running sum per output). The driver reports 40 / 64 / 123 / 240 / 255 registers per thread
///    at `2·rt·bt` = 16 / 32 / 64 / 128 / 256, so past 64 outputs the allocator pegs at the 255-register
///    cap and throughput falls off a cliff — gateup 51.7 TOPS at bt8×rt8, **11.8** at bt32×rt4.
/// 2. **`bt = 32` once the chart no longer fits in L2.** Weight traffic is `chart × b/bt`. At bt 8
///    the 81 MB lm-head chart pulls 977 GB/s, which is this box's DRAM ceiling and the kernel is
///    stalled on it; bt 32 drops it to 373 GB/s and the shape gets 38.2 TOPS instead of 25.0. Every
///    other shape's chart is ≤ 5.2 MB, serves out of L2 at ~2 TB/s, and prefers the register budget
///    spent on rows instead.
/// 3. **`rt` as large as (1) allows, subject to two shape guards** — at least two row-slabs (one slab
///    means a single workgroup column, which cannot fill 84 SMs) and at most 50% tail waste (a slab
///    is `local·rt` rows and the last one is mostly dead when `m` is small).
///
/// The rule reproduces the measured best config on all five qwen2.5-0.5B shapes with no table:
/// qkv 8×4, o 8×4, gateup 8×8, down 8×4, lm_head 32×2. `SERVEFOLD_PREFILL_BT`/`_RT` pin either axis.
pub fn prefill_tile(m: u32, k: u32, carrier: Carrier, local: u32) -> (u32, u32) {
    let chart_bytes = (k / carrier.pack()) as u64 * m as u64 * 4 + (k / 32) as u64 * m as u64 * 4;
    let bt = match std::env::var("SERVEFOLD_PREFILL_BT") {
        Ok(v) => v.parse().unwrap_or(8u32).max(1).min(PREFILL_BT_MAX as u32),
        // 32 MB: half this box's 64 MB L2, the point past which the chart stops being resident
        Err(_) if chart_bytes > 32 << 20 => 32,
        Err(_) => 8,
    };
    if let Some(rt) = std::env::var("SERVEFOLD_PREFILL_RT")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
    {
        return (bt, rt.max(1));
    }
    let mut rt = (64 / bt).max(1);
    while rt > 1 {
        let slabs = m.div_ceil(local * rt);
        let waste = slabs * local * rt - m;
        if slabs >= 2 && waste * 2 <= m {
            break;
        }
        rt /= 2;
    }
    (bt, rt)
}

/// Which projections the offload takes (`SERVEFOLD_PREFILL_GPU`): `1`/`all` = every one, `body` =
/// the 4 per-layer projections only, `lm` = the head only. `lm` and `body` are not tuning knobs,
/// they are the BISECTOR for the whole-stack gate: the head feeds nothing downstream, so an `lm`-only
/// run measures the kernel's own delta with no amplification, and the difference between the two
/// says whether a whole-stack divergence came from the kernel or from what the stack does with it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PrefillScope {
    /// every projection, including the lm head
    All,
    /// the four per-layer projections only
    Body,
    /// the lm head only — the no-amplification arm of the gate
    Lm,
}

/// Read the scope dial from `SERVEFOLD_PREFILL_GPU`.
pub fn prefill_scope() -> PrefillScope {
    match std::env::var("SERVEFOLD_PREFILL_GPU")
        .unwrap_or_default()
        .as_str()
    {
        "lm" => PrefillScope::Lm,
        "body" => PrefillScope::Body,
        _ => PrefillScope::All,
    }
}

struct Chart {
    w: Buffer,
    dm: Buffer,
    m: usize,
    k: usize,
    carrier: Carrier,
    /// descriptor set per batch-tile pipeline index
    dsets: Vec<Option<DescriptorSet>>,
}

/// **The batched projection, on the GPU** — `out[i·m + r] = Σ_k W[r,k]·x[i,k]` over the whole chunk
/// of positions, through [`gemv_dp4a_batch_bytes`]. A DROP-IN for `cpu_matmat_f32_into`: same chart
/// (`Proj::words`/`dm`, the face `pack_lean` keeps only under `SERVEFOLD_GPU_FACE`), same
/// per-32-block int8 activation quantization, same `d·(Σq·xq)·sx + lo·Σx` fold, same DP4A inner
/// product (portable `integerDotProduct4x8BitPacked`, not a vendor path).
///
/// **It is NOT bit-identical to the CPU arm and cannot be.** The CPU row-chart sums every block's
/// `d` term first and its `lo` terms after (`cpu_matmat_f32_into`'s own note); this kernel folds
/// `d·(Σqx)·sx + lo·Σx` per block into one running f32. Same values, different association — so the
/// gate is max |Δ| / max ULP / argmax agreement (`servefold prefill --gpu`), not a bit count. The
/// kernel IS bit-exact against the served DECODE gemv it tiles (`prefill_dp4a`, 0 ULP).
///
/// **Scope, stated rather than discovered: this offloads the PROJECTIONS ONLY.** Norms, RoPE,
/// attention and SwiGLU stay on the CPU exactly where `[PREFILL-2]` left them, so every chunk pays a
/// host→device activation upload and a device→host result readback per projection. That is a real
/// wall, and `servefold prefill --gpu` prints the quantize/dispatch/readback split rather than
/// hiding it inside one tok/s.
pub struct GpuPrefill {
    gpu: Gpu,
    charts: Vec<Chart>,
    /// `Proj::words.as_ptr()` → index into `charts` (one-probe lookup, not a per-call scan)
    by_ptr: Table<usize, u32>,
    /// (m, k, bt) → pipeline
    pipes: Vec<(u32, u32, u32, Pipeline)>,
    xq: Buffer,
    xs: Buffer,
    sx: Buffer,
    out: Buffer,
    out_ptr: *mut u8,
    out_cap: usize,
    xq_cap: usize,
    blk_cap: usize,
    vram: usize,
    /// row count of the lm head — the scope dial's discriminator
    head_m: usize,
    scope: PrefillScope,
    /// cumulative µs since the last [`GpuPrefill::reset_timers`]: host quantize / upload+dispatch /
    /// readback. The three numbers are the whole point — a GPU projection that is transfer-bound
    /// must say so.
    pub t_quant: f64,
    /// staged upload + dispatch + queue drain, µs
    pub t_disp: f64,
    /// mapped readback copy, µs
    pub t_back: f64,
    /// bytes moved host→device since the reset
    pub b_up: usize,
    /// bytes moved device→host since the reset
    pub b_down: usize,
}

// SAFETY: as `GpuDecode` — the context and its one mapped readback buffer are owned exclusively and
// every submit goes through `&mut self`, so the object may MOVE between threads but never be shared.
unsafe impl Send for GpuPrefill {}

/// Does this projection carry the SUPERBLOCK ternary face (`rowq2s` + `dsb`, one f16 scale per 256
/// weights)? Built by `tern3_pack_q2sb_naive` / `bonsai_q2sb_proj` under `SERVEFOLD_Q2SB=1`; when it
/// is present the per-32 face (`words`/`dm`) is EMPTY, so the two are mutually exclusive by
/// construction and there is no ambiguity about which chart a stack is running.
pub fn sb_face(p: &Proj) -> bool {
    !p.rowq2s.is_empty() && !p.dsb.is_empty() && crate::serve::model::q2sb_fits(p.k)
}

/// **Does this projection carry the TWO-LEVEL scale face** (`qsub`/`qsup`) the device can read in
/// place of `dm`, and should it?
///
/// `dm` is one f16 `(d, lo)` pair per 32-block = **1.0 bits/weight** of scale metadata; `qsub`/
/// `qsup` is a `(u8, i8)` pair against a per-row f16 super-pair = **0.5**. `results/scale-ladder.md`
/// measures the reconstruction RMS as IDENTICAL to six decimals at every code width, so this is
/// half the metadata for nothing — and `results/where-the-27b-bits-go.md` is why it matters: at
/// 3.81 bpw served, a full bit of the 27B's budget is scale.
///
/// Deliberately a per-PROJECTION predicate, exactly like [`sb_face`], because
/// `fold_scales_two_level` runs per pack and the 27B's `SERVEFOLD_Q2_KEEP` recipe puts different
/// tensors on different carriers. A global flag would have to assume the whole model agrees.
pub fn tl_face(p: &Proj) -> bool {
    !p.qsub.is_empty()
        && !p.qsup.is_empty()
        && !p.words.is_empty()
        && p.k.is_multiple_of(32)
        // the shapes `q4_sub8_gpu_chart` asserts, checked HERE so a mismatched pack declines the
        // face instead of panicking mid-upload with no projection named
        && p.qsub.len() == p.m * (p.k / 32) * 2
        && p.qsup.len() == p.m * 2
}

/// The carrier a projection's chart is READ at — required where it is read, inert where it is
/// not. `pub(crate)`: the VRAM pool's GPU half reuses it for its per-expert uploads instead of
/// a second copy of the ratio test.
pub(crate) fn carrier_of(p: &Proj) -> Option<Carrier> {
    if p.words.is_empty() || p.dm.is_empty() || !p.k.is_multiple_of(32) {
        return None;
    }
    // **Q3 first, and by EQUALITY rather than by ratio.** The two-plane chart is `3·m·k/32` words,
    // so `(m·k) / words.len()` is 32/3 = 10 under integer division — not one of the clean pack
    // widths below, which is why the ratio test correctly refused it (this panicked in `req`
    // rather than guessing, which is the safety net doing its job). Matching the exact length is
    // the honest test: a chart that is a third short of Q2 is not "Q2 with a rounding error".
    if p.words.len() == p.m * p.k * 3 / 32 {
        return Some(Carrier::Q3);
    }
    match (p.m * p.k) / p.words.len() {
        4 => Some(Carrier::Q8),
        8 => Some(Carrier::Q4),
        16 => Some(Carrier::Q2),
        _ => None,
    }
}

impl GpuPrefill {
    /// Upload every projection chart in `model` and size the scratch for `maxb` positions.
    /// `None` when Vulkan is unavailable or the model was loaded WITHOUT its GPU face — the same
    /// refusal `GpuDecode::new` makes, for the same recorded reason (`model.rs:1165`: the
    /// empty-buffer upload that returned all-zero logits at a record tok/s).
    pub fn new(model: &Model, maxb: usize) -> Option<GpuPrefill> {
        if model
            .layers
            .first()
            .map(|l| l.qkv.words.is_empty())
            .unwrap_or(true)
        {
            eprintln!(
                "gpu prefill: model has no GPU face (words/dm empty) — set SERVEFOLD_GPU_FACE=1"
            );
            return None;
        }
        let gpu = Gpu::new().ok()?;
        let mut charts: Vec<Chart> = Vec::new();
        let mut by_ptr: Table<usize, u32> = Table::new();
        let mut vram = 0usize;
        let mut projs: Vec<&Proj> = Vec::new();
        for lw in &model.layers {
            projs.extend([&lw.qkv, &lw.o, &lw.gateup, &lw.down]);
        }
        projs.push(model.lm.as_ref().unwrap_or(&model.embed));
        let (mut kmax, mut mmax) = (0usize, 0usize);
        for p in projs {
            let Some(carrier) = carrier_of(p) else {
                continue;
            };
            if by_ptr.get(&(p.words.as_ptr() as usize)).is_some() {
                continue; // a tied head shares the embed chart — upload it once
            }
            let w = gpu.upload(&p.words);
            let dm = gpu.upload(&p.dm);
            vram += (p.words.len() + p.dm.len()) * 4;
            by_ptr.put(p.words.as_ptr() as usize, charts.len() as u32);
            kmax = kmax.max(p.k);
            mmax = mmax.max(p.m);
            charts.push(Chart {
                w,
                dm,
                m: p.m,
                k: p.k,
                carrier,
                dsets: Vec::new(),
            });
        }
        if charts.is_empty() {
            return None;
        }
        // The lm head is applied in 32-position slabs by `apply_lm_batch_f32`, so the readback buffer
        // is sized for the widest BODY projection at `maxb` or a 32-wide head slab, whichever is
        // larger; `matmat` REFUSES (→ CPU fallback) anything past it rather than overrun it.
        let body_m = charts
            .iter()
            .map(|c| c.m)
            .filter(|&m| m < mmax)
            .max()
            .unwrap_or(mmax);
        let out_cap = (maxb * body_m).max(32 * mmax);
        let xq_cap = maxb.next_multiple_of(16) * kmax / 4;
        let blk_cap = maxb.next_multiple_of(16) * kmax / 32;
        let xq = gpu.device_buffer(xq_cap * 4);
        let xs = gpu.device_buffer(blk_cap * 4);
        let sx = gpu.device_buffer(blk_cap * 4);
        let (out, out_ptr) = gpu.host_read_buffer(out_cap * 4);
        vram += (xq_cap + 2 * blk_cap + out_cap) * 4;
        Some(GpuPrefill {
            gpu,
            charts,
            by_ptr,
            pipes: Vec::new(),
            xq,
            xs,
            sx,
            out,
            out_ptr,
            out_cap,
            xq_cap,
            blk_cap,
            vram,
            head_m: mmax,
            scope: prefill_scope(),
            t_quant: 0.0,
            t_disp: 0.0,
            t_back: 0.0,
            b_up: 0,
            b_down: 0,
        })
    }

    /// Device bytes held: the uploaded charts plus the fixed scratch.
    pub fn vram_bytes(&self) -> usize {
        self.vram
    }
    /// Number of projection charts resident.
    pub fn n_charts(&self) -> usize {
        self.charts.len()
    }
    /// Which projections this context takes.
    pub fn scope(&self) -> PrefillScope {
        self.scope
    }
    /// Zero the quantize/dispatch/readback accumulators.
    pub fn reset_timers(&mut self) {
        self.t_quant = 0.0;
        self.t_disp = 0.0;
        self.t_back = 0.0;
        self.b_up = 0;
        self.b_down = 0;
    }

    fn pipe_for(&mut self, ci: usize, bt: u32) -> (Pipeline, DescriptorSet) {
        let (m, k, carrier) = (
            self.charts[ci].m as u32,
            self.charts[ci].k as u32,
            self.charts[ci].carrier,
        );
        let pi = match self
            .pipes
            .iter()
            .position(|&(pm, pk, pb, _)| pm == m && pk == k && pb == bt)
        {
            Some(i) => i,
            None => {
                let p = self
                    .gpu
                    .pipeline(&gemv_dp4a_batch_bytes(m, k, local_wg(), carrier, bt), 6);
                self.pipes.push((m, k, bt, p));
                self.pipes.len() - 1
            }
        };
        let pipe = self.pipes[pi].3;
        if self.charts[ci].dsets.len() <= pi {
            self.charts[ci].dsets.resize(pi + 1, None);
        }
        if self.charts[ci].dsets[pi].is_none() {
            let ch = &self.charts[ci];
            let ds = self.gpu.bind(
                &pipe,
                &[&ch.w, &self.xq, &self.out, &ch.dm, &self.xs, &self.sx],
            );
            self.charts[ci].dsets[pi] = Some(ds);
        }
        (pipe, self.charts[ci].dsets[pi].unwrap())
    }

    /// The drop-in. `false` = this projection is not on the device (or the chunk exceeds the
    /// scratch) and the caller must run the CPU arm; `out` is untouched in that case.
    pub fn matmat(&mut self, w: &Proj, xs_in: &[&[f64]], out: &mut [f32]) -> bool {
        let b = xs_in.len();
        let Some(&ci) = self.by_ptr.get(&(w.words.as_ptr() as usize)) else {
            return false;
        };
        let ci = ci as usize;
        let (m, k, carrier) = (
            self.charts[ci].m,
            self.charts[ci].k,
            self.charts[ci].carrier,
        );
        if b == 0 || out.len() != b * m || w.m != m || w.k != k {
            return false;
        }
        match self.scope {
            PrefillScope::Lm if m != self.head_m => return false,
            PrefillScope::Body if m == self.head_m => return false,
            _ => {}
        }
        let bt = prefill_bt() as usize;
        let bp = b.div_ceil(bt) * bt;
        let blocks = k / 32;
        if bp * m > self.out_cap || bp * k / 4 > self.xq_cap || bp * blocks > self.blk_cap {
            return false;
        }
        let dpw = carrier.pack() as usize / 4;

        // ── host quantize: the convention `cpu_matmat_f32_into` uses, term for term (per-32-block
        // absmax/127, `sc = 1.0` on an all-zero block, round-half-away int8), packed into the
        // DEINTERLEAVED word order the DP4A kernel reads (`emit_quantize_from_shared`). The padded
        // rows `b..bp` stay zero — a zero activation row folds to zero and is never read back.
        let t0 = std::time::Instant::now();
        let mut xq = vec![0u32; bp * k / 4];
        let mut sc = vec![1f32; bp * blocks];
        let mut sm = vec![0f32; bp * blocks];
        {
            let pool = apeiron::map::hashtrinity::par::Pool::global();
            let nt = pool.width().min(b).max(1);
            let (qp, sp, mp) = (
                apeiron::map::hashtrinity::par::SendPtr(xq.as_mut_ptr()),
                apeiron::map::hashtrinity::par::SendPtr(sc.as_mut_ptr()),
                apeiron::map::hashtrinity::par::SendPtr(sm.as_mut_ptr()),
            );
            pool.dispatch(nt, |t| {
                let mut i = t;
                while i < b {
                    let xf: Vec<f32> = xs_in[i].iter().map(|&v| v as f32).collect();
                    let mut q8 = vec![0i8; k];
                    for bl in 0..blocks {
                        let seg = &xf[bl * 32..bl * 32 + 32];
                        let mx = seg.iter().fold(0f32, |a, &v| a.max(v.abs()));
                        let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                        // SAFETY: position i is claimed by exactly one task (stride nt over 0..b) and
                        // writes only its own i-strided windows; the dispatch barrier orders them.
                        unsafe {
                            *sp.add(i * blocks + bl) = s;
                            *mp.add(i * blocks + bl) = seg.iter().sum();
                        }
                        for (q, &v) in q8[bl * 32..bl * 32 + 32].iter_mut().zip(seg) {
                            *q = (v / s).round() as i8;
                        }
                    }
                    for c in 0..k / 4 {
                        let (cc, ll) = (c / dpw, c % dpw);
                        let base0 = cc * 4 * dpw;
                        let mut word = 0u32;
                        for j in 0..4 {
                            word |= ((q8[base0 + ll + j * dpw] as u8) as u32) << (j * 8);
                        }
                        // SAFETY: as above — task i owns the i-strided window of `xq`.
                        unsafe {
                            *qp.add(i * k / 4 + c) = word;
                        }
                    }
                    i += nt;
                }
            });
        }
        self.t_quant += t0.elapsed().as_secs_f64() * 1e6;

        let t1 = std::time::Instant::now();
        let (pipe, dset) = self.pipe_for(ci, bt as u32);
        // SAFETY: reinterpreting owned f32/u32 scratch as its own bytes for the staging copy.
        let qb: &[u8] = unsafe { std::slice::from_raw_parts(xq.as_ptr().cast(), xq.len() * 4) };
        let sb: &[u8] = unsafe { std::slice::from_raw_parts(sm.as_ptr().cast(), sm.len() * 4) };
        let cb: &[u8] = unsafe { std::slice::from_raw_parts(sc.as_ptr().cast(), sc.len() * 4) };
        self.b_up += qb.len() + sb.len() + cb.len();
        self.gpu.staged_dispatch(
            &[(&self.xq, qb), (&self.xs, sb), (&self.sx, cb)],
            &[Dispatch {
                pipe,
                dset,
                groups: ((m as u32).div_ceil(local_wg()), (bp / bt) as u32),
            }],
        );
        self.t_disp += t1.elapsed().as_secs_f64() * 1e6;

        let t2 = std::time::Instant::now();
        // ONE bulk copy out of the mapped readback buffer (HOST_CACHED when the device offers it —
        // `host_read_buffer`'s whole reason); the padded rows past `b` are never read.
        unsafe {
            std::ptr::copy_nonoverlapping(self.out_ptr.cast::<f32>(), out.as_mut_ptr(), b * m);
        }
        self.b_down += b * m * 4;
        self.t_back += t2.elapsed().as_secs_f64() * 1e6;
        true
    }
}

impl ProjOffload for GpuPrefill {
    fn matmat(&mut self, w: &Proj, xs: &[&[f64]], out: &mut [f32]) -> bool {
        GpuPrefill::matmat(self, w, xs, out)
    }
}

// ═══════════════════════════════════════════════════════════════════════════════════════════════
// GpuPrefillStack — the WHOLE layer stack on the device, one submit per chunk
// ═══════════════════════════════════════════════════════════════════════════════════════════════

use crate::serve::model::{kv_cap, CpuState};

/// One staged mirror block: the compacted f32 data and its regions.
type MirrorHold = (Vec<f32>, Vec<(u64, u64, u64)>);
/// One `(buffer, bytes, regions)` staging triple of a mirror upload.
type MirrorGroups<'a> = (&'a apeiron::gpu::Buffer, &'a [u8], &'a [(u64, u64, u64)]);
use apeiron::gpu::nn::{
    attn_prefill_bytes, attn_prefill_tiled_bytes, attn_tile_shape, last_row_gather_sb_bytes,
    qkv_rope_batch_bytes, quantize_batch_bytes, quantize_batch_sb_bytes, rmsnorm_batch_q_bytes,
    rmsnorm_batch_qsb_bytes, swiglu_batch_bytes, ATTN_TILE_CT, ATTN_TILE_FUSE, ATTN_TILE_ROWS,
    ATTN_TILE_RTS,
};

/// Vulkan's guaranteed-here workgroup shared-memory budget (`maxComputeSharedMemorySize` = 49 152 on
/// this box, and the Vulkan 1.1 minimum is 16 384 — this is the measured device value, used only to
/// REFUSE a tile, never to assume one).
const WG_SHARED_MAX: u32 = 49_152;

/// **The query tile [`GpuPrefillStack`] runs attention at, or `None` for the untiled kernel.**
///
/// `SERVEFOLD_ATTN_TILE` is the dial: `0`/`off` pins `attn_prefill_module` (one workgroup per
/// (head, position), the exact-order reference this rewrite has to agree with), `rows[:rts:ct[:fuse]]`
/// pins a tile. `fuse` = 1 folds the value sum into the partition-function walk — two walks of K
/// instead of three, and the ONLY read in this file that is not bit-identical to the reference.
/// Default is [`ATTN_TILE_ROWS`]/[`ATTN_TILE_RTS`]/[`ATTN_TILE_CT`]/[`ATTN_TILE_FUSE`].
///
/// `rows ≤ PREFILL_BT_MAX` is not a preference: the tiled dispatch is `ceil(n/rows)` columns, so a
/// wider tile would touch activation rows past the `bp = ceil(maxb/PREFILL_BT_MAX)·PREFILL_BT_MAX`
/// the caller zeroed.
fn attn_tile() -> Option<(u32, u32, u32, bool)> {
    let d = (ATTN_TILE_ROWS, ATTN_TILE_RTS, ATTN_TILE_CT, ATTN_TILE_FUSE);
    match std::env::var("SERVEFOLD_ATTN_TILE") {
        Err(_) => Some(d),
        Ok(v) if v == "0" || v == "off" => None,
        Ok(v) => {
            let p: Vec<u32> = v.split(':').filter_map(|s| s.parse().ok()).collect();
            Some((
                *p.first().unwrap_or(&d.0),
                *p.get(1).unwrap_or(&d.1),
                *p.get(2).unwrap_or(&d.2),
                p.get(3).map_or(d.3, |&f| f != 0),
            ))
        }
    }
}

/// The workgroup y-extent of a planned dispatch: a per-POSITION kernel (one workgroup column per
/// position in the chunk) or the batch-tiled GEMM (one column per `bt` positions).
#[derive(Clone, Copy)]
enum Gy {
    /// one workgroup column per position
    Batch,
    /// one column per batch tile — the GEMM's `ceil(n / bt)`. The tile is carried PER NODE, not
    /// taken from one stack-wide constant, because [`prefill_tile`] gives the lm head a different
    /// batch tile (32) from the body projections (8). The activation scratch is padded to
    /// [`PREFILL_BT_MAX`], so every node's `ceil(n/bt)·bt` rows are inside what the caller zeroed.
    Tiles(u32),
    /// exactly one workgroup column, whatever the chunk length — the last-row tail (the gather and
    /// the one-tile lm head), whose work is the SAME for b = 8 and b = 640.
    One,
}

/// **How many rows of logits this chunk's caller will actually read.**
///
/// During prefill only the LAST position's logits are needed, to sample the first generated token.
/// The interior rows exist for whoever is scoring them — the `prefill` harness's per-position
/// argmax/Δ gate, and the serving loop when `ttl`, `recall` or a `SERVEFOLD_RIDGE` adapter is armed
/// (those read row *j* to grade token *j+1*, and `route_recall` gates the substrate fold on the row
/// being non-empty). Everything else throws all but the last row away.
///
/// This is an EXPLICIT opt-in and not an inference, because the failure mode is silent: `run`'s
/// `logits: Option<&mut [f32]>` out-param already meant "do not COPY" rather than "not needed", and
/// a previous attempt to drop the lm-head node on that basis measured 9 948 → 17 645 tok/s while the
/// turn gate emitted DIFFERENT TOKENS — the callers were reading the mapped slab directly and got
/// the PREVIOUS chunk's rows. Asking the caller to name what it reads is what makes that class of
/// error impossible to reach by accident.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LogitRows {
    /// every position — [`GpuPrefillStack::logits`] is valid for `n` rows
    All,
    /// the last position only — [`GpuPrefillStack::last_logits`] is valid, [`GpuPrefillStack::logits`] is NOT
    Last,
}

/// One planned node: pipeline + descriptor set are fixed at build time (the buffers never move);
/// only the y-extent depends on the chunk length, so the whole 266-node graph is re-materialized
/// per call by a `map` and recorded into ONE command buffer.
struct PNode {
    pipe: Pipeline,
    dset: DescriptorSet,
    gx: u32,
    gy: Gy,
}

/// Per-layer readback mirrors of the KV the device just wrote — compact and position-major, so the
/// host fold back into [`CpuState`] is a strided `i8` store and not a gather.
struct KvOut {
    kout: *mut u8,
    ksout: *mut u8,
    vout: *mut u8,
    vsout: *mut u8,
}

/// **The GPU-RESIDENT batched prefill.** `[PREFILL-GPU]` put the four projections + the lm head on
/// the device and measured 1 316 tok/s against the kernel's own 20 953 — because norms, the int8
/// activation quantize, RoPE, attention and SwiGLU stayed on the HOST, so every layer round-tripped
/// the activation across PCIe and every projection paid its own queue drain (96 per chunk, 140 MB
/// up / 1 484 MB down at b = 640). This holds the residual stream in VRAM for the entire stack:
///
///   ONE upload (the chunk's embedding rows + `pos0`) → the whole 24-layer graph in ONE recorded
///   command buffer, ONE submit → ONE readback (the final hidden, the logits, and the chunk's KV).
///
/// **What it is NOT.** It is not bit-identical to the CPU stack and cannot be: the residual stream
/// is f32 here and f64 there, the norms reduce in a tree rather than a serial fold, and the softmax
/// uses the device `exp` where the CPU uses its own `fast_exp` polynomial. Every one of those sits
/// far below the per-32-block int8 requantization each projection performs on its input (one code is
/// 1/127 of the block absmax), which is the amplifier `gpu_proj_check` measures. The gate is
/// `servefold prefill --gpu`: max |Δ| against the hidden's own RMS, argmax agreement with the CPU
/// top1−top2 margin at every disagreement, and — the one that decides — an IDENTICAL emitted token
/// stream for a real turn with the offload on and off.
///
/// **It REFUSES rather than approximating.** The sparse reads (`topk`, `READ_DROP`) and the
/// union/wcap probes are host state the device attention does not implement; if any is armed, or
/// the chunk overruns the KV window, or the model has no GPU face, `run` returns `None` and the
/// caller runs the CPU stack. `model.rs:1165` is the recorded reason that matters: a GPU path once
/// pushed empty buffers, returned all-zero logits, and still reported 867.5 tok/s.
pub struct GpuPrefillStack {
    gpu: Gpu,
    plan: Vec<PNode>,
    /// the [`LogitRows::Last`] tail — the gather + the one-tile lm head that REPLACE `plan`'s final
    /// node when the caller reads one row. Held apart from `plan` so the served graph is chosen per
    /// call and the full path stays exactly the graph it was.
    tail: Vec<PNode>,
    kvout: Vec<KvOut>,
    hout_ptr: *mut u8,
    logits_ptr: *mut u8,
    /// mapped row 0 of the one-tile head's output — the chunk's LAST position, under `LogitRows::Last`
    last_ptr: *mut u8,
    /// the lm head's pipeline + its five INPUT bindings, kept so [`GpuPrefillStack::profile`] can
    /// re-time that one node against a DEVICE-LOCAL output. The served node writes into
    /// host-visible memory (that is the whole point — the logits arrive where the caller reads
    /// them), so its wall time is compute AND the PCIe write fused; the probe separates them.
    lm_probe: (Pipeline, [Buffer; 5], usize),
    x_dev: Buffer,
    params: Buffer,
    /// device K/V caches, per layer — re-seeded only when the chunk does not continue what they hold
    kc: Vec<Buffer>,
    ks: Vec<Buffer>,
    vc: Vec<Buffer>,
    vs: Vec<Buffer>,
    layers: usize,
    hidden: usize,
    nkv: usize,
    hd: usize,
    vocab: usize,
    tmax: usize,
    maxb: usize,
    bt: usize,
    kvcap: usize,
    vram: usize,
    /// identity of the `CpuState` whose KV the device caches currently mirror
    owner: usize,
    /// positions the device caches hold for `owner`
    dev_len: usize,
    /// host→device upload + submit + queue drain, µs (there is exactly ONE drain per chunk)
    pub t_disp: f64,
    /// mapped readback: the final hidden, the logits and the chunk's KV, µs
    pub t_back: f64,
    /// host-side fold of the KV mirrors back into `CpuState`, µs
    pub t_kv: f64,
    /// bytes moved host→device since the reset
    pub b_up: usize,
    /// bytes moved device→host since the reset
    pub b_down: usize,
    /// queue drains since the reset (the number `[PREFILL-GPU]` measured at 96 per chunk)
    pub n_drain: usize,
}

// SAFETY: as `GpuDecode`/`GpuPrefill` — the context and its mapped readback buffers are owned
// exclusively and every submit goes through `&mut self`, so the object may MOVE between threads but
// is never shared.
unsafe impl Send for GpuPrefillStack {}

/// **The superblock GEMM's `PhysicalStorageBuffer` face — built, bit-exact, and DEFAULT OFF because
/// it measures SLOWER wired.** `SERVEFOLD_SB_PB=1` arms it.
///
/// **What it does, and it does do it.** Six device addresses in one binding instead of six
/// descriptors (`gemv_dp4a_sb_pb_module`, `Gpu::bind_addrs`). A descriptor carries a base AND a
/// range and this driver spent one `ISETP.GE.U32` per global load on the range; a raw address has no
/// range, so the mandala mask is the only bound — `MandalaMemory.masked_load_never_oob` with nothing
/// bolted on after it. Measured at the wired tiles (`simt_sass stack` → `nvdisasm -b SM120`, inner
/// backward-BRA window, qwen2.5-0.5B):
///
/// ```text
///   kernel (wired tile)              slots   ISETP    IADD3+LEA        MACs/slot   regs
///   gateup/lm  bt4×rt8×uu1  desc      2714   210 (7.7%)  707 (26.1%)      1.51      166
///                            PHYS     2725     8 (0.3%)  727 (26.7%)      1.50      128
///   down       bt4×rt8×uu2  desc      5431   401 (7.4%) 1420 (26.1%)      1.51      128
///                            PHYS     5230     7 (0.1%) 1322 (25.3%)      1.57      128
///   qkv        bt8×rt4×uu1  desc      2812   310 (11.0%) 808 (28.7%)      1.46      128
///                            PHYS     2608     8 (0.3%)  820 (31.4%)      1.57      128
/// ```
///
/// **The guard is gone — 97–98% of it.** The prediction that came with it is FALSE: the
/// `IADD3`/`LEA` chain did NOT collapse. Its share is 26.1 % → 26.7 % at gateup and 28.7 % → 31.4 %
/// at qkv. The address arithmetic was never the descriptor's; it is the chart's own index algebra,
/// and removing the descriptor does not touch it.
///
/// **And the net is NEGATIVE where it counts.** Standalone (`prefill_sb`, one chart out of L2, best
/// tile per shape) the physical face is FASTER — 61 156 → 67 323 tok/s at b = 640, lm_head 73.6 →
/// 81.2 TOPS. Wired (`servefold prefill`, 91 MB of body chart streamed per chunk, tile PINNED by
/// `prefill_tile_sb`) it is slower at every batch, two passes each, box idle, `POOL_WIDTH=6`:
///
/// ```text
///   b        descriptor            physical         Δ
///     8    833.6 /   841.2      718.9 /   715.1   −14 %
///    64   6573.9 /  6623.0     5830.7 /  5857.1   −11 %
///   256  18486.4 / 19120.4    16598.2 / 16648.3   −11 %
///   640  29340.5 / 26631.6    26335.6 / 25273.5   −10 %
/// ```
///
/// Isolated per-node GPU-active time (`profile`, same tile both faces, µs summed over 24 layers)
/// localises it: `o` 719 → 985, `down` 4172 → 5237, `gateup` 4137 → 4519 — and `qkv` 1037 → 935,
/// the one shape on `rt = 4`. The split is by ROW TILE, not by batch tile: every `rt = 8` shape
/// regresses and the `rt = 4` shape improves, which is where the register column above points —
/// the physical face is capped at 128 registers where the descriptor face was allowed 166, so the
/// tile that needs 8 live row accumulators loses the loads it was keeping in flight. Pinning the
/// tile to `8:4:1` for both does not rescue it (25 341 tok/s at b = 640).
///
/// So: the law's instruction is gone and the measurement says the law's instruction was not the
/// wall. Kept, dialled off, and stated — not deleted, because the register cap is a driver
/// heuristic and the standalone win is real.
fn sb_pb() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        std::env::var("SERVEFOLD_SB_PB")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(false)
    })
}

/// `SERVEFOLD_STACK_DIAG=1` — trace which chunks [`GpuPrefillStack::run`] takes and which it
/// refuses, and why. Read once (this is on the per-chunk path).
fn stack_diag() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("SERVEFOLD_STACK_DIAG").is_some())
}

/// Is the CPU attention running a SPARSE or instrumented read this process? The device attention is
/// dense; taking the offload while any of these is armed would silently run a different model.
fn dense_read() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    f64::from_bits(crate::serve::model::READ_DROP.load(Relaxed)) == 0.0
        && !crate::serve::model::UNION_ON.load(Relaxed)
        && !crate::serve::model::WCAP_ON.load(Relaxed)
        && !crate::serve::model::LAYER_TRACE_ON.load(Relaxed)
}

impl GpuPrefillStack {
    /// Build the whole-stack context: upload every chart and gain, allocate the KV window (`kv_cap`
    /// positions) and the scratch for `maxb` positions, compile the 12 pipelines, and PLAN the
    /// 11-node-per-layer graph once. `None` when Vulkan is absent, the model has no GPU face, or a
    /// shape this cut does not cover (ragged layers, a non-power-of-two head width, a head that is
    /// not a chart carrier).
    pub fn new(model: &Model, maxb: usize) -> Option<GpuPrefillStack> {
        // Two GPU faces, never both: the per-32 affine chart (`words`/`dm`) and the SUPERBLOCK
        // ternary chart (`rowq2s`/`dsb`, `SERVEFOLD_Q2SB=1`). The whole stack takes one or the other
        // — mixing them across projections would mean two activation charts live at once.
        let sb = model
            .layers
            .first()
            .map(|l| sb_face(&l.qkv))
            .unwrap_or(false);
        if !sb
            && model
                .layers
                .first()
                .map(|l| l.qkv.words.is_empty())
                .unwrap_or(true)
        {
            eprintln!(
                "gpu prefill-stack: model has no GPU face (words/dm empty) — set SERVEFOLD_GPU_FACE=1"
            );
            return None;
        }
        let c = &model.cfg;
        let (hidden, dff, vocab, hd) = (c.hidden, c.dff, c.vocab, c.hd);
        let (nh, nkv) = (c.nh, c.nkv);
        let (qn, kn) = (nh * hd, nkv * hd);
        if !hd.is_power_of_two() || hd > 256 || nh % nkv != 0 {
            eprintln!("gpu prefill-stack: head shape nh={nh} nkv={nkv} hd={hd} outside this cut");
            return None;
        }
        let qkvm = model.layers[0].qkv.m;
        if qkvm != qn + 2 * kn || model.layers.iter().any(|l| l.qkv.m != qkvm) {
            eprintln!("gpu prefill-stack: ragged/unfused QKV width");
            return None;
        }
        let bias = model.layers[0].qkv_bias.is_some();
        let qknorm = model.layers[0].q_norm.is_some() && model.layers[0].k_norm.is_some();
        if model
            .layers
            .iter()
            .any(|l| l.qkv_bias.is_some() != bias || l.q_norm.is_some() != qknorm)
        {
            eprintln!("gpu prefill-stack: bias/qk-norm not uniform across layers");
            return None;
        }
        let head = model.lm.as_ref().unwrap_or(&model.embed);
        let bodyp: Vec<&Proj> = model
            .layers
            .iter()
            .flat_map(|l| [&l.qkv, &l.o, &l.gateup, &l.down])
            .collect();
        if sb && !bodyp.iter().all(|p| sb_face(p)) {
            eprintln!(
                "gpu prefill-stack: the superblock face is not on every body projection (k % 128 ≠ 0?)"
            );
            return None;
        }
        // **The head may be on the OTHER face, and on a tied-embedding model it always is.** `pack_lean`
        // routes the embedding through the 4-bit packer (`keep_cpu` ⇒ the gather reads its f32 mirror),
        // so on qwen2.5-0.5B — tied — the lm head is the per-32 chart while the 96 body projections are
        // superblock. Refusing the whole stack for that would have thrown away the 14.0 ms of body GEMM
        // to protect the 1.6 ms one-tile head, so the stack runs MIXED: superblock body, per-32 head,
        // and the two activation charts live in separate scratch (the head's is `hidden`-wide only,
        // ~0.7 MB of 444).
        let head_sb = sb_face(head);
        let mixed = sb && !head_sb;
        // the per-32 carrier is meaningless on the superblock path; `Q2` only feeds `dpw`, which the
        // superblock quantizer does not take (its word order is natural, not deinterleaved)
        let carrier = if sb {
            Carrier::Q2
        } else {
            let carriers: Vec<Carrier> = bodyp
                .iter()
                .copied()
                .chain(std::iter::once(head))
                .map(carrier_of)
                .collect::<Option<_>>()?;
            let carrier = carriers[0];
            if carriers.iter().any(|&x| x != carrier) {
                eprintln!("gpu prefill-stack: mixed carriers across projections");
                return None;
            }
            carrier
        };
        // the head's own carrier — equal to `carrier` unless the stack is MIXED
        let hcarrier = if head_sb {
            Carrier::Q2
        } else {
            carrier_of(head)?
        };
        let tmax = kv_cap();
        // The scratch is padded to the LARGEST tile any node may pick, not to one stack-wide `bt`:
        // the plan mixes tiles (body 8, lm head 32), and every node reads `ceil(n/bt)·bt` activation
        // rows. Padding to the max is what keeps the rows past `n` inside the region the caller
        // zeroed — a zero activation row folds to zero, so those outputs are discardable.
        let bp = maxb.div_ceil(PREFILL_BT_MAX) * PREFILL_BT_MAX;
        let gpu = Gpu::new().ok()?;
        let dpw = carrier.pack() / 4;
        let lw = local_wg();
        let mut vram = 0usize;

        // ── the weight faces ────────────────────────────────────────────────────────────────────
        let upf = |v: &[f32], vram: &mut usize| {
            *vram += v.len().max(1) * 4;
            gpu.upload(if v.is_empty() { &[0f32][..] } else { v })
        };
        // The SUPERBLOCK chart is `q2sb_gpu_chart`'s TRANSPOSE of `rowq2s`/`dsb` — a permutation of
        // storage so lane `r` and lane `r+1` read adjacent words (one coalesced 128-B request per
        // warp instead of 32 scattered ones). No value changes; the dot is the same chart's dot.
        let chart = |p: &Proj, vram: &mut usize| -> (Buffer, Buffer) {
            if sb_face(p) {
                let (w, d) = apeiron::gpu::simt::q2sb_gpu_chart(&p.rowq2s, &p.dsb, p.m, p.k);
                *vram += (w.len() + d.len()) * 4;
                return (gpu.upload(&w), gpu.upload(&d));
            }
            *vram += (p.words.len() + p.dm.len()) * 4;
            (gpu.upload(&p.words), gpu.upload(&p.dm))
        };
        struct LG {
            qkv: (Buffer, Buffer),
            o: (Buffer, Buffer),
            gu: (Buffer, Buffer),
            dn: (Buffer, Buffer),
            ln1: Buffer,
            ln2: Buffer,
            bias: Buffer,
            qg: Buffer,
            kg: Buffer,
        }
        let lg: Vec<LG> = model
            .layers
            .iter()
            .map(|l| LG {
                qkv: chart(&l.qkv, &mut vram),
                o: chart(&l.o, &mut vram),
                gu: chart(&l.gateup, &mut vram),
                dn: chart(&l.down, &mut vram),
                ln1: upf(&l.ln1, &mut vram),
                ln2: upf(&l.ln2, &mut vram),
                bias: upf(l.qkv_bias.as_deref().unwrap_or(&[]), &mut vram),
                qg: upf(l.q_norm.as_deref().unwrap_or(&[]), &mut vram),
                kg: upf(l.k_norm.as_deref().unwrap_or(&[]), &mut vram),
            })
            .collect();
        let final_norm = upf(&model.final_norm, &mut vram);
        let lm = chart(head, &mut vram);

        // ── scratch, sized for a padded chunk ───────────────────────────────────────────────────
        let kmax = hidden.max(qn).max(dff);
        let dev = |elems: usize, vram: &mut usize| {
            *vram += elems * 4;
            gpu.device_buffer(elems * 4)
        };
        let x_dev = dev(bp * hidden, &mut vram);
        let hbuf = dev(bp * hidden, &mut vram);
        let proj_h = dev(bp * hidden, &mut vram);
        let qkv_buf = dev(bp * qkvm, &mut vram);
        let att_buf = dev(bp * qn, &mut vram);
        let gu_buf = dev(bp * 2 * dff, &mut vram);
        let acts_buf = dev(bp * dff, &mut vram);
        // The activation scratch is rounded UP to a power of two so the last-row gather's source
        // index is closed by a single `and` — `MandalaMemory.access` is `base + (key &&& (2^k − 1))`
        // and `masked_load_never_oob` only holds for a `2^k` region. The rounding costs ~1.3 MB of
        // 443 and buys a load whose out-of-bounds case has no representing input, rather than a
        // bounds branch on a host-written length.
        let qcap = (bp * kmax / 4).next_power_of_two();
        // one scale/offset entry per 256 values on the superblock path, per 32 on the per-32 one —
        // the stride is the WIDEST stage's (`dff`), because every stage writes at `i · nsb(stage)`
        // and the buffer must hold the largest of those.
        let bden = if sb {
            crate::serve::model::Q2SB_SUPER
        } else {
            32
        };
        let bcap = (bp * kmax.div_ceil(bden)).next_power_of_two();
        let xq = dev(qcap, &mut vram);
        let xsc = dev(bcap, &mut vram);
        let xsm = dev(bcap, &mut vram);
        // the MIXED stack's second activation chart: the final norm's output in the per-32 face the
        // head reads. `hidden`-wide only, so it costs 0.7 MB of 444 — and it keeps the two charts from
        // ever aliasing, which is the failure mode a shared buffer would hide.
        let (hqcap, hbcap) = if mixed {
            (
                (bp * hidden / 4).next_power_of_two(),
                (bp * hidden / 32).next_power_of_two(),
            )
        } else {
            (qcap, bcap)
        };
        let (hxq, hxsc, hxsm) = if mixed {
            (
                dev(hqcap, &mut vram),
                dev(hbcap, &mut vram),
                dev(hbcap, &mut vram),
            )
        } else {
            (xq, xsc, xsm)
        };
        let params = dev(4, &mut vram);
        let kc: Vec<Buffer> = (0..c.layers)
            .map(|_| dev(nkv * hd * tmax, &mut vram))
            .collect();
        let ks: Vec<Buffer> = (0..c.layers).map(|_| dev(tmax * nkv, &mut vram)).collect();
        let vc: Vec<Buffer> = (0..c.layers)
            .map(|_| dev(nkv * tmax * hd, &mut vram))
            .collect();
        let vs: Vec<Buffer> = (0..c.layers).map(|_| dev(tmax * nkv, &mut vram)).collect();
        // the host-visible readback surfaces: the final hidden, the logits, and the chunk's KV
        let (hout, hout_ptr) = gpu.host_read_buffer(bp * hidden * 4);
        let (logits, logits_ptr) = gpu.host_read_buffer(bp * vocab * 4);
        let mut kvout: Vec<KvOut> = Vec::with_capacity(c.layers);
        let mut kvbuf: Vec<(Buffer, Buffer, Buffer, Buffer)> = Vec::with_capacity(c.layers);
        for _ in 0..c.layers {
            let (kb, kp) = gpu.host_read_buffer(maxb * nkv * hd * 4);
            let (ksb, ksp) = gpu.host_read_buffer(maxb * nkv * 4);
            let (vb, vp) = gpu.host_read_buffer(maxb * nkv * hd * 4);
            let (vsb, vsp) = gpu.host_read_buffer(maxb * nkv * 4);
            kvout.push(KvOut {
                kout: kp,
                ksout: ksp,
                vout: vp,
                vsout: vsp,
            });
            kvbuf.push((kb, ksb, vb, vsb));
        }

        // ── the 12 pipelines ────────────────────────────────────────────────────────────────────
        let eps = c.eps;
        let rms_bytes = |res: bool| {
            if sb {
                rmsnorm_batch_qsb_bytes(hidden as u32, eps, res)
            } else {
                rmsnorm_batch_q_bytes(hidden as u32, eps, dpw, res, 1)
            }
        };
        let p_rms0 = gpu.pipeline(&rms_bytes(false), 7);
        let p_rms = gpu.pipeline(&rms_bytes(true), 7);
        // the FINAL norm feeds the head, so on a mixed stack it emits the head's face, not the body's
        let p_rms_final = if mixed {
            gpu.pipeline(
                &rmsnorm_batch_q_bytes(hidden as u32, eps, hcarrier.pack() / 4, true, 1),
                7,
            )
        } else {
            p_rms
        };
        let p_rope = gpu.pipeline(
            &qkv_rope_batch_bytes(
                nh as u32,
                nkv as u32,
                hd as u32,
                qkvm as u32,
                tmax as u32,
                c.theta,
                eps,
                bias,
                qknorm,
                1,
                1,
            ),
            13,
        );
        let scale = 1.0f32 / (hd as f32).sqrt();
        // ── attention: the query-tiled kernel when the shape admits it, else the untiled one ────
        // The tile is REFUSED, not clamped, when it would not fit or would not divide: a silently
        // different tile is a silently different dispatch shape, and the whole point of the rewrite
        // is that the answer does not move.
        let tile = attn_tile().filter(|&(rows, rts, ct, _)| {
            let (tsz, shared) = attn_tile_shape(hd as u32, rows, rts, ct, 1);
            let ok = rows as usize <= PREFILL_BT_MAX
                && rows % rts == 0
                && (hd as u32).is_multiple_of(ct)
                && rows.is_power_of_two()
                && tsz % (hd as u32) == 0
                && rows % (tsz / hd as u32) == 0
                && (tsz / hd as u32) > 0
                && (hd as u32).is_multiple_of(tsz / hd as u32)
                && tsz <= 1024
                && shared <= WG_SHARED_MAX;
            if !ok {
                eprintln!(
                    "gpu prefill-stack: attn tile rows={rows} rts={rts} ct={ct} (wg {tsz}, shared {shared} B) \
                     outside this cut at hd={hd} — using the untiled kernel"
                );
            }
            ok
        });
        let p_attn = match tile {
            Some((rows, rts, ct, fuse)) => gpu.pipeline(
                &attn_prefill_tiled_bytes(
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    qkvm as u32,
                    tmax as u32,
                    scale,
                    rows,
                    rts,
                    ct,
                    fuse,
                ),
                7,
            ),
            None => gpu.pipeline(
                &attn_prefill_bytes(
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    qkvm as u32,
                    tmax as u32,
                    scale,
                ),
                7,
            ),
        };
        let attn_gy = match tile {
            Some((rows, _, _, _)) => Gy::Tiles(rows),
            None => Gy::Batch,
        };
        let qb = |n: usize| {
            if sb {
                quantize_batch_sb_bytes(n as u32)
            } else {
                quantize_batch_bytes(n as u32, dpw)
            }
        };
        let p_qatt = gpu.pipeline(&qb(qn), 4);
        let p_qdff = gpu.pipeline(&qb(dff), 4);
        let p_swi = gpu.pipeline(&swiglu_batch_bytes(dff as u32), 2);
        // Each GEMM shape gets its OWN 2-D tile: the register budget, the L2 residency of its chart
        // and the number of row-slabs it can fill are all shape-dependent, and one stack-wide `bt`
        // cannot be right for both a 0.5 MB o-projection and an 81 MB lm head (`prefill_tile`).
        // The pipeline carries (bt, rt); the plan node carries bt again, because it sets `groups.y`.
        // the superblock GEMM's PHYSICAL face: six device addresses in one binding instead of six
        // descriptors, so the driver has no range to compare each global load against
        let pbf = sb_pb() && gpu.has_bda();
        let gemm_face = |m: usize, k: usize, face_sb: bool, cr: Carrier| -> (Pipeline, u32) {
            if face_sb {
                let (bt, rt, uu) = prefill_tile_sb(m as u32, k as u32, lw);
                if pbf {
                    return (
                        gpu.pipeline(
                            &gemv_dp4a_sb_pb_bytes(m as u32, k as u32, lw, bt, rt, uu, 1, cr),
                            1,
                        ),
                        bt,
                    );
                }
                return (
                    gpu.pipeline(
                        &gemv_dp4a_sb_bytes(m as u32, k as u32, lw, bt, rt, uu, 1, cr),
                        6,
                    ),
                    bt,
                );
            }
            let (bt, rt) = prefill_tile(m as u32, k as u32, cr, lw);
            (
                gpu.pipeline(
                    &gemv_dp4a_batch_rt_bytes(m as u32, k as u32, lw, cr, bt, rt),
                    6,
                ),
                bt,
            )
        };
        let gemm = |m: usize, k: usize| gemm_face(m, k, sb, carrier);
        let (g_qkv, bt_qkv) = gemm(qkvm, hidden);
        let (g_o, bt_o) = gemm(hidden, qn);
        let (g_gu, bt_gu) = gemm(2 * dff, hidden);
        let (g_dn, bt_dn) = gemm(hidden, dff);
        let (g_lm, bt_lm) = gemm_face(head.m, hidden, head_sb, hcarrier);

        // ── the last-row tail: one gather + the SAME lm GEMM over ONE tile ──────────────────────
        // The served lm head writes `n · vocab` f32 into host-visible memory — 371 MiB at b = 640,
        // and the node-by-node probe puts only 4.5 ms of its 29.4 ms in the GEMM. When the caller
        // reads one row (`LogitRows::Last`), the gather copies the chunk's last quantized activation
        // row to row 0 of a `bt_lm`-row scratch and the head runs over that single tile: the GEMM
        // does 32 rows instead of 640 and 19 MiB crosses PCIe instead of 371.
        //
        // It reuses `g_lm` — the SAME pipeline, the same (bt, rt) tile, the same k-reduction order —
        // so the row it produces is the row the full slab would have held, and the delta gate is a
        // measurement of that rather than an assumption.
        let qrow = hidden / 4;
        let brow = hidden.div_ceil(if head_sb {
            crate::serve::model::Q2SB_SUPER
        } else {
            32
        });
        let xq1 = dev(bt_lm as usize * qrow, &mut vram);
        let xsc1 = dev(bt_lm as usize * brow, &mut vram);
        let xsm1 = dev(bt_lm as usize * brow, &mut vram);
        gpu.write_into(&xq1, &vec![0u32; bt_lm as usize * qrow]);
        gpu.write_into(&xsc1, &vec![0f32; bt_lm as usize * brow]);
        gpu.write_into(&xsm1, &vec![0f32; bt_lm as usize * brow]);
        let (logits1, last_ptr) = gpu.host_read_buffer(bt_lm as usize * vocab * 4);
        // the gather reads the FINAL norm's chart, so it too follows the head's face and the head's
        // buffer capacities — the mandala mask is `2^k − 1` for the region actually allocated
        let gather_bytes = if head_sb {
            last_row_gather_sb_bytes(
                qrow as u32,
                brow as u32,
                (hqcap - 1) as u32,
                (hbcap - 1) as u32,
            )
        } else {
            last_row_gather_bytes(
                qrow as u32,
                brow as u32,
                (hqcap - 1) as u32,
                (hbcap - 1) as u32,
            )
        };
        let p_gather = gpu.pipeline(&gather_bytes, 7);

        // ── the plan: 11 nodes per layer, then the final norm + the lm head ─────────────────────
        let mut plan: Vec<PNode> = Vec::with_capacity(c.layers * 11 + 2);
        // A node binds its buffers the way its PIPELINE asks: six descriptors, or — for the
        // `PhysicalStorageBuffer` GEMM, whose layout is one binding — a u64 address table built from
        // the same six buffers in the same order. Keyed off `pipe.bindings` rather than a flag, so a
        // pipeline and its binding can never disagree.
        let node = |pipe: Pipeline, bufs: &[&Buffer], gx: u32, gy: Gy| PNode {
            pipe,
            dset: if pipe.bindings == 1 && bufs.len() == 6 {
                gpu.bind_addrs(&pipe, bufs)
            } else {
                gpu.bind(&pipe, bufs)
            },
            gx,
            gy,
        };
        // a workgroup owns a slab of `local·rt` rows, so the x-extent shrinks with the row tile
        let gx_face = |m: usize, k: usize, face_sb: bool, cr: Carrier| {
            let rt = if face_sb {
                prefill_tile_sb(m as u32, k as u32, lw).1
            } else {
                prefill_tile(m as u32, k as u32, cr, lw).1
            };
            (m as u32).div_ceil(lw * rt)
        };
        let gemm_gx = |m: usize, k: usize| gx_face(m, k, sb, carrier);
        // GEMM bindings 4 and 5: the per-32 kernel reads (Σx as f32, block scale); the superblock
        // kernel reads (superblock scale, Σq as i32 bits). The SAME two scratch buffers in the
        // opposite order — `xsc` always carries the scale, `xsm` always carries the offset term.
        let (g4, g5): (&Buffer, &Buffer) = if sb { (&xsc, &xsm) } else { (&xsm, &xsc) };
        let (h4, h5): (&Buffer, &Buffer) = if head_sb {
            (&hxsc, &hxsm)
        } else {
            (&hxsm, &hxsc)
        };
        let (t4, t5): (&Buffer, &Buffer) = if head_sb {
            (&xsc1, &xsm1)
        } else {
            (&xsm1, &xsc1)
        };
        for (l, g) in lg.iter().enumerate() {
            let (rp, rb) = if l == 0 {
                (p_rms0, &x_dev)
            } else {
                (p_rms, &proj_h)
            };
            plan.push(node(
                rp,
                &[&x_dev, &g.ln1, rb, &xq, &xsc, &xsm, &hbuf],
                1,
                Gy::Batch,
            ));
            plan.push(node(
                g_qkv,
                &[&g.qkv.0, &xq, &qkv_buf, &g.qkv.1, g4, g5],
                gemm_gx(qkvm, hidden),
                Gy::Tiles(bt_qkv),
            ));
            let (kb, ksb, vb, vsb) = &kvbuf[l];
            plan.push(node(
                p_rope,
                &[
                    &qkv_buf, &g.bias, &g.qg, &g.kg, &kc[l], &ks[l], &vc[l], &vs[l], &params, kb,
                    ksb, vb, vsb,
                ],
                (nh + 2 * nkv) as u32,
                Gy::Batch,
            ));
            plan.push(node(
                p_attn,
                &[&qkv_buf, &kc[l], &ks[l], &vc[l], &vs[l], &att_buf, &params],
                nh as u32,
                attn_gy,
            ));
            plan.push(node(p_qatt, &[&att_buf, &xq, &xsc, &xsm], 1, Gy::Batch));
            plan.push(node(
                g_o,
                &[&g.o.0, &xq, &proj_h, &g.o.1, g4, g5],
                gemm_gx(hidden, qn),
                Gy::Tiles(bt_o),
            ));
            plan.push(node(
                p_rms,
                &[&x_dev, &g.ln2, &proj_h, &xq, &xsc, &xsm, &hbuf],
                1,
                Gy::Batch,
            ));
            plan.push(node(
                g_gu,
                &[&g.gu.0, &xq, &gu_buf, &g.gu.1, g4, g5],
                gemm_gx(2 * dff, hidden),
                Gy::Tiles(bt_gu),
            ));
            plan.push(node(p_swi, &[&gu_buf, &acts_buf], 1, Gy::Batch));
            plan.push(node(p_qdff, &[&acts_buf, &xq, &xsc, &xsm], 1, Gy::Batch));
            plan.push(node(
                g_dn,
                &[&g.dn.0, &xq, &proj_h, &g.dn.1, g4, g5],
                gemm_gx(hidden, dff),
                Gy::Tiles(bt_dn),
            ));
        }
        plan.push(node(
            p_rms_final,
            &[&x_dev, &final_norm, &proj_h, &hxq, &hxsc, &hxsm, &hout],
            1,
            Gy::Batch,
        ));
        let lm_gx = gx_face(head.m, hidden, head_sb, hcarrier);
        plan.push(node(
            g_lm,
            &[&lm.0, &hxq, &logits, &lm.1, h4, h5],
            lm_gx,
            Gy::Tiles(bt_lm),
        ));
        // the tail replaces the node above when the caller wants one row: gather, then one tile.
        let tail: Vec<PNode> = vec![
            node(
                p_gather,
                &[&hxq, &hxsc, &hxsm, &xq1, &xsc1, &xsm1, &params],
                1,
                Gy::One,
            ),
            node(
                g_lm,
                &[&lm.0, &xq1, &logits1, &lm.1, t4, t5],
                lm_gx,
                Gy::One,
            ),
        ];
        let lm_probe = (g_lm, [lm.0, hxq, lm.1, *h4, *h5], head.m);
        let bt = bt_lm as usize; // the head's tile — what `profile` pads its probe buffer with

        Some(GpuPrefillStack {
            gpu,
            plan,
            tail,
            kvout,
            hout_ptr,
            logits_ptr,
            last_ptr,
            lm_probe,
            x_dev,
            params,
            kc,
            ks,
            vc,
            vs,
            layers: c.layers,
            hidden,
            nkv,
            hd,
            vocab,
            tmax,
            maxb,
            bt,
            kvcap: kv_cap(),
            vram,
            owner: 0,
            dev_len: 0,
            t_disp: 0.0,
            t_back: 0.0,
            t_kv: 0.0,
            b_up: 0,
            b_down: 0,
            n_drain: 0,
        })
    }

    /// Device bytes held: the charts, the KV window and the fixed scratch.
    pub fn vram_bytes(&self) -> usize {
        self.vram
    }
    /// Positions the KV window can hold.
    pub fn tmax(&self) -> usize {
        self.tmax
    }
    /// Zero the transfer/drain accumulators.
    pub fn reset_timers(&mut self) {
        self.t_disp = 0.0;
        self.t_back = 0.0;
        self.t_kv = 0.0;
        self.b_up = 0;
        self.b_down = 0;
        self.n_drain = 0;
    }
    /// GPU-ACTIVE microseconds per node KIND for a chunk of `n` positions — the 11 stages of a
    /// layer (norm1, qkv, rope+kv, attention, quantize, o, norm2, gateup, swiglu, quantize, down)
    /// summed over layers, then the final norm and the lm head. Each node is timed on its own, so
    /// the numbers carry a launch overhead the fused graph does not pay; they are for finding which
    /// stage owns the stack, not for quoting as the stack's cost.
    pub fn profile(&self, n: usize) -> Vec<f64> {
        let mut acc = vec![0f64; 13];
        for (i, p) in self.plan.iter().enumerate() {
            let d = Dispatch {
                pipe: p.pipe,
                dset: p.dset,
                groups: (
                    p.gx,
                    match p.gy {
                        Gy::Batch => n as u32,
                        Gy::Tiles(bt) => (n as u32).div_ceil(bt),
                        Gy::One => 1,
                    },
                ),
            };
            let t = self.gpu.time(&[d]);
            let k = if i < self.layers * 11 {
                i % 11
            } else {
                11 + (i - self.layers * 11)
            };
            acc[k] += if t.is_nan() { 0.0 } else { t };
        }
        // the lm head again, writing to VRAM instead of host-visible memory: the difference IS the
        // PCIe cost of delivering the logit slab (371 MiB at b = 640), which the served node pays
        // inside its dispatch rather than in a readback.
        let (pipe, b, m) = &self.lm_probe;
        // the head's own tile and x-extent, taken from the planned node rather than re-derived
        let lmn = self.plan.last().expect("plan has the lm head");
        let lm_tiles = match lmn.gy {
            Gy::Tiles(bt) => (n as u32).div_ceil(bt),
            Gy::Batch => n as u32,
            Gy::One => 1,
        };
        let dev = self.gpu.device_buffer(lm_tiles as usize * self.bt * m * 4);
        let probe_bufs = [&b[0], &b[1], &dev, &b[2], &b[3], &b[4]];
        let ds = if pipe.bindings == 1 {
            self.gpu.bind_addrs(pipe, &probe_bufs)
        } else {
            self.gpu.bind(pipe, &probe_bufs)
        };
        let t = self.gpu.time(&[Dispatch {
            pipe: *pipe,
            dset: ds,
            groups: (lmn.gx, lm_tiles),
        }]);
        acc.push(if t.is_nan() { 0.0 } else { t });
        // the LogitRows::Last tail, timed the same way: the gather, then the head over ONE tile.
        // Together these REPLACE `lm→host` on the default path, so the two columns are directly
        // comparable and the stage that moved is visible without arithmetic.
        for p in &self.tail {
            let t = self.gpu.time(&[Dispatch {
                pipe: p.pipe,
                dset: p.dset,
                groups: (p.gx, 1),
            }]);
            acc.push(if t.is_nan() { 0.0 } else { t });
        }
        acc
    }
    /// The node-kind names [`GpuPrefillStack::profile`] indexes.
    pub const STAGES: [&'static str; 16] = [
        "norm1",
        "qkv",
        "rope+kv",
        "attn",
        "quant",
        "o",
        "norm2",
        "gateup",
        "swiglu",
        "quant2",
        "down",
        "finalnorm",
        "lm→host",
        "lm→VRAM",
        "gather",
        "lm→1tile",
    ];
    /// **The lm-head rows of the chunk just run, IN PLACE in the mapped readback buffer** —
    /// batch-major `[n · vocab]`, valid until the next [`GpuPrefillStack::run`].
    ///
    /// At b = 640 that slab is 371 MiB, and copying it into a caller `Vec` measured 33 ms of a
    /// 103 ms chunk — a third of the whole prefill spent moving bytes the caller only ever READS.
    /// The buffer is HOST_COHERENT and `submit_wait` has drained the queue, so the rows are already
    /// the caller's data; handing out the slice is not an optimization on the copy, it is the
    /// removal of a copy that never had a reason.
    ///
    /// # Safety-adjacent contract
    /// The borrow ends at the next `run`, which is enforced by `&self` against `&mut self`.
    pub fn logits(&self, n: usize) -> &[f32] {
        // SAFETY: the lm head wrote `n · vocab` f32 into this mapped, host-coherent buffer before
        // the submit that `run` waited on; `&self` forbids a concurrent `run` from overwriting it.
        unsafe { std::slice::from_raw_parts(self.logits_ptr.cast::<f32>(), n * self.vocab) }
    }
    /// The chunk's LAST position's logits, after a [`LogitRows::Last`] run — the row the caller
    /// samples the first generated token from. Valid ONLY after a `Last` run (an `All` run leaves
    /// this buffer holding whatever the previous `Last` chunk put there, which is exactly the stale
    /// -slab trap the enum exists to prevent), and only until the next `run`.
    pub fn last_logits(&self) -> &[f32] {
        // SAFETY: the one-tile lm head wrote row 0 of this mapped, host-coherent buffer before the
        // submit `run` waited on; `&self` forbids a concurrent `run` from overwriting it.
        unsafe { std::slice::from_raw_parts(self.last_ptr.cast::<f32>(), self.vocab) }
    }
    /// Forget which `CpuState` the device caches mirror — the next chunk re-seeds them.
    pub fn invalidate(&mut self) {
        self.owner = 0;
        self.dev_len = 0;
    }

    /// **The whole stack for one chunk.** Returns the post-final-norm hidden per position (the
    /// shape `cpu_prefill_batched` returns) and, when `logits` is given, fills it with the lm head
    /// over the same positions — batch-major `[n · vocab]`, computed from the hidden that never left
    /// the device. `st`'s KV is updated for `pos0..pos0+n` exactly as the CPU stack would have, so
    /// decode continues on the CPU path from here.
    ///
    /// `None` = this chunk is not for the device (sparse read armed, chunk past the window or the
    /// scratch, KV capacity changed under us); the caller runs `cpu_prefill_batched_with`.
    #[allow(clippy::too_many_arguments)] // the chunk's own tuple: every argument is one knob of it
    pub fn run(
        &mut self,
        model: &Model,
        st: &mut CpuState,
        pos0: usize,
        toks: &[usize],
        topk: usize,
        want: LogitRows,
        logits: Option<&mut [f32]>,
    ) -> Option<Vec<Vec<f64>>> {
        let n = toks.len();
        // `SERVEFOLD_STACK_DIAG=1` names every chunk the device took and every one it REFUSED, with
        // the reason. Without it a refusal is invisible: the caller silently runs the CPU stack, the
        // turn gate passes because both arms are then the SAME CPU path, and the pass says nothing
        // about the device. That vacuous-green is exactly how `[PREFILL-SB]`'s recall+ttl result was
        // read wrong in both directions, so the instrument is permanent.
        let diag = stack_diag();
        macro_rules! refuse {
            ($why:expr) => {{
                if diag {
                    eprintln!("[stack] REFUSE n={n} pos0={pos0} want={want:?}: {}", $why);
                }
                return None;
            }};
        }
        if n == 0 {
            refuse!("empty chunk");
        }
        if n > self.maxb {
            refuse!(format!("n > maxb {}", self.maxb));
        }
        if topk > 0 {
            refuse!("sparse read (topk)");
        }
        if !dense_read() {
            refuse!("instrumented/sparse attention armed");
        }
        if kv_cap() != self.kvcap {
            refuse!(format!("kv_cap moved {} -> {}", self.kvcap, kv_cap()));
        }
        if pos0 + n > self.tmax {
            refuse!(format!("past the device KV window tmax {}", self.tmax));
        }
        if let Some(l) = logits.as_deref() {
            // the out-param copy is only meaningful over rows the head actually wrote
            if want != LogitRows::All || l.len() != n * self.vocab {
                refuse!("logits out-param not a full n·vocab slab");
            }
        }
        if diag {
            eprintln!("[stack] take n={n} pos0={pos0} want={want:?}");
        }
        let (hidden, nkv, hd) = (self.hidden, self.nkv, self.hd);
        let ptr = st as *const CpuState as usize;
        // the device caches must already hold [0, pos0) for THIS state; if they don't (a new
        // session, or the CPU decoded past what they hold) re-seed them from `CpuState`.
        //
        // `pos0 < dev_len` (a REWIND) does NOT re-seed: the caches are plain per-position slots,
        // positions < pos0 are untouched by the rewind, this chunk overwrites [pos0, pos0+n) before
        // its own attention reads them (rope node precedes attention per layer, barriered), and
        // attention never reads past the current position — the same exactness argument
        // `Session::rewind_floor` makes for `Kv`. The old `dev_len != pos0` condition paid a FULL
        // O(context) re-seed on every rewind: every `SERVEFOLD_NOTHINK` turn, and every cloze
        // candidate after the first (`rank_conts` rewinds to the shared prefix per candidate).
        if pos0 > 0 && (self.owner != ptr || self.dev_len < pos0) {
            // Same owner ⇒ the device already holds `[0, dev_len)` of THIS state (nothing else has
            // touched the caches since `owner` was last set), so only the gap `[dev_len, pos0)` is
            // missing. A different owner invalidates the whole prefix. `lo` is the watermark; the
            // seed below lays only `[lo, pos0)` — the carried-prefix shape, applied to the upload.
            let lo = if self.owner == ptr {
                self.dev_len.min(pos0)
            } else {
                0
            };
            self.seed_kv(st, lo, pos0);
        }

        // ── ONE upload: the chunk's embedding rows + `pos0` ─────────────────────────────────────
        let t0 = std::time::Instant::now();
        let mut xh = vec![0f32; n * hidden];
        for (i, &t) in toks.iter().enumerate() {
            xh[i * hidden..(i + 1) * hidden]
                .copy_from_slice(&model.embed.cpu[t * hidden..(t + 1) * hidden]);
        }
        let pbuf = [pos0 as u32, n as u32, 0, 0];
        // NOT skippable when `logits` is None, and the product gate is why. Node-by-node at
        // b = 640 the lm head is 29.1 ms of a 63.5 ms chunk and the lm→VRAM probe puts only 4.6 ms
        // of that in the GEMM — the other 24.6 ms is 373 MB of logits crossing PCIe at 15.2 GB/s.
        // Every caller passes `logits: None`, so dropping the node looked free and measured
        // 9 948 → 17 645 tok/s. It is wrong: `None` means "do not COPY", not "not needed" — both
        // callers (`lib.rs` `mapped`, `main.rs` `g.logits(b)`) then read the rows straight out of
        // the mapped readback buffer. Skipping the node leaves them reading the PREVIOUS chunk's
        // slab: the turn gate emitted different tokens and the argmax row went to 640 disagreements.
        // That is `model.rs:1165`'s class exactly — a record tok/s over logits nobody wrote. The
        // 24.6 ms is real work at this interface, and it is the biggest single item in the chunk.
        // `LogitRows::All` runs the planned graph unchanged. `Last` drops the full-slab head and
        // runs the tail instead — the gather (which reads `params[1]` = n to find the last row) and
        // the same head over one tile.
        let full = want == LogitRows::All;
        let body = if full {
            &self.plan[..]
        } else {
            &self.plan[..self.plan.len() - 1]
        };
        let tailn: &[PNode] = if full { &[] } else { &self.tail[..] };
        let disp: Vec<Dispatch> = body
            .iter()
            .chain(tailn.iter())
            .map(|p| Dispatch {
                pipe: p.pipe,
                dset: p.dset,
                groups: (
                    p.gx,
                    match p.gy {
                        Gy::Batch => n as u32,
                        Gy::Tiles(bt) => (n as u32).div_ceil(bt),
                        Gy::One => 1,
                    },
                ),
            })
            .collect();
        // SAFETY: reinterpreting owned f32/u32 scratch as its own bytes for the staging copy.
        let xb: &[u8] = unsafe { std::slice::from_raw_parts(xh.as_ptr().cast(), xh.len() * 4) };
        let pb: &[u8] = unsafe { std::slice::from_raw_parts(pbuf.as_ptr().cast(), 16) };
        self.b_up += xb.len() + pb.len();
        self.gpu
            .staged_dispatch(&[(&self.x_dev, xb), (&self.params, pb)], &disp);
        self.n_drain += 1;
        self.t_disp += t0.elapsed().as_secs_f64() * 1e6;

        // ── ONE readback: the hidden, the logits, the chunk's KV ────────────────────────────────
        let t1 = std::time::Instant::now();
        let pool = apeiron::map::hashtrinity::par::Pool::global();
        let mut hs: Vec<Vec<f64>> = (0..n).map(|_| vec![0f64; hidden]).collect();
        {
            // THREADED, not one memcpy. At b = 640 the logit slab alone is 371 MiB and a single-lane
            // copy out of the mapped readback buffer measured 2.9 GB/s — 135 ms, two thirds of the
            // whole chunk once the stack itself is resident. The copy is embarrassingly parallel
            // (disjoint position rows), so it goes to the pool like every other row-parallel stage.
            let hp = apeiron::map::hashtrinity::par::SendPtr(hs.as_mut_ptr());
            let src = self.hout_ptr as usize;
            let nt = pool.width().min(n).max(1);
            pool.dispatch(nt, |t| {
                let mut i = t;
                while i < n {
                    // SAFETY: position i is claimed by exactly one task (stride nt over 0..n) and
                    // writes only its own row; the readback buffer is read-only here.
                    let row = unsafe { &mut *hp.add(i) };
                    let s = unsafe {
                        std::slice::from_raw_parts((src as *const f32).add(i * hidden), hidden)
                    };
                    for (o, &v) in row.iter_mut().zip(s) {
                        *o = v as f64;
                    }
                    i += nt;
                }
            });
        }
        // the lm head wrote `n · vocab` f32 straight into host-visible memory during its dispatch,
        // whether or not the caller asks for a copy — it crossed PCIe either way, and hiding that
        // behind an untaken `Option` would be exactly the accounting `[PREFILL-GPU]` is about.
        self.b_down += n * hidden * 4
            + if full {
                n * self.vocab * 4
            } else {
                self.bt * self.vocab * 4
            };
        if let Some(l) = logits {
            let vocab = self.vocab;
            let src = self.logits_ptr as usize;
            let lp = apeiron::map::hashtrinity::par::SendPtr(l.as_mut_ptr());
            let nt = pool.width().min(n).max(1);
            pool.dispatch(nt, |t| {
                let mut i = t;
                while i < n {
                    // SAFETY: as above — row i is this task's alone.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (src as *const f32).add(i * vocab),
                            lp.add(i * vocab),
                            vocab,
                        );
                    }
                    i += nt;
                }
            });
        }
        self.t_back += t1.elapsed().as_secs_f64() * 1e6;

        // ── fold the KV mirrors into `CpuState` (the surface the CPU decode reads) ──────────────
        let t2 = std::time::Instant::now();
        let cap = kv_cap();
        // the mapped readback pointers as integers — `*mut u8` is not `Sync`, and the pool needs a
        // shareable capture. Each task reads only its own layer's four mirrors.
        let kvo: Vec<(usize, usize, usize, usize)> = self
            .kvout
            .iter()
            .map(|o| {
                (
                    o.kout as usize,
                    o.ksout as usize,
                    o.vout as usize,
                    o.vsout as usize,
                )
            })
            .collect();
        let kvo = &kvo;
        let (kcp, vcp, ksp, vsp) = (
            apeiron::map::hashtrinity::par::SendPtr(st.kc.as_mut_ptr()),
            apeiron::map::hashtrinity::par::SendPtr(st.vc.as_mut_ptr()),
            apeiron::map::hashtrinity::par::SendPtr(st.ks.as_mut_ptr()),
            apeiron::map::hashtrinity::par::SendPtr(st.vs.as_mut_ptr()),
        );
        // ── THE FOLD'S BOUNDS, DERIVED FROM THE SAME SOURCES AS THE POINTERS, REFUSED BY NAME ──
        // 2026-08-06, the 8B settling matrix's second run: this loop panicked at
        // `index 69299868155791735` into a `len 4194304` mirror — with `cap = 4096` sane, an index
        // that size can only be `pos0 + i` with pos0 GARBAGE, i.e. a caller handed a corrupt
        // position, and the raw `from_raw_parts` slices below would have read wild had the write
        // index not tripped first. One occurrence in ~60 sessions, same flags as a clean full
        // matrix — timing-sensitive, still unattributed. This gate converts the next occurrence
        // into its own attribution: every quantity the loop will index with, checked against the
        // MIRROR'S OWN lengths before any raw slice is formed, and the refusal names them all.
        // (A `debug_assert` is not a gate: release builds are the only place this has ever fired.)
        {
            let cap_now = cap;
            let want = pos0.saturating_add(n);
            let (kl, vl, sl) = (
                st.kc.first().map_or(0, Vec::len),
                st.vc.first().map_or(0, Vec::len),
                st.ks.first().map_or(0, Vec::len),
            );
            assert!(
                want <= cap_now
                    && (nkv * hd) * cap_now <= kl
                    && (nkv * hd) * cap_now <= vl
                    && cap_now * nkv <= sl
                    && self.layers == st.kc.len(),
                "gpu prefill-stack KV fold REFUSED — corrupt geometry before any raw slice: \
                 pos0 {pos0} + n {n} vs kv_cap {cap_now}, mirror lens kc {kl} vc {vl} ks {sl}, \
                 layers {} vs mirror {}. A garbage pos0 here is the 2026-08-06 matrix crash; \
                 the caller's session position is corrupt, not this loop.",
                self.layers,
                st.kc.len()
            );
        }
        pool.dispatch(self.layers, |l| {
            // SAFETY: layer `l` is claimed by exactly one task and writes only that layer's
            // vectors at positions pos0..pos0+n; the readback mirrors are read-only here.
            let (kcl, vcl, ksl, vsl) = unsafe {
                (
                    &mut *kcp.add(l),
                    &mut *vcp.add(l),
                    &mut *ksp.add(l),
                    &mut *vsp.add(l),
                )
            };
            let (kp, ksp2, vp, vsp2) = kvo[l];
            let kk = unsafe { std::slice::from_raw_parts(kp as *const f32, n * nkv * hd) };
            let vv = unsafe { std::slice::from_raw_parts(vp as *const f32, n * nkv * hd) };
            let kss = unsafe { std::slice::from_raw_parts(ksp2 as *const f32, n * nkv) };
            let vss = unsafe { std::slice::from_raw_parts(vsp2 as *const f32, n * nkv) };
            for i in 0..n {
                let pos = pos0 + i;
                for h in 0..nkv {
                    ksl[pos * nkv + h] = kss[i * nkv + h];
                    vsl[pos * nkv + h] = vss[i * nkv + h];
                    let base = (i * nkv + h) * hd;
                    for d in 0..hd {
                        kcl[(h * hd + d) * cap + pos] = kk[base + d] as i8;
                    }
                    vcl[(h * cap + pos) * hd..(h * cap + pos) * hd + hd]
                        .iter_mut()
                        .zip(&vv[base..base + hd])
                        .for_each(|(o, &v)| *o = v as i8);
                }
            }
        });
        self.t_kv += t2.elapsed().as_secs_f64() * 1e6;
        self.owner = ptr;
        self.dev_len = pos0 + n;
        Some(hs)
    }

    /// Re-seed the device KV window from `CpuState` for positions `[lo, pos0)` — the price of a
    /// session switch (`lo = 0`: the whole prefix) or of the CPU having decoded past what the
    /// device holds (`lo = dev_len`: only the gap). The reason `dev_len` exists: a chunked prefill
    /// that walks forward in one session never pays it.
    ///
    /// **The upload is O(pos0 − lo), not O(tmax) — measured before it was fixed.** The previous
    /// body allocated and uploaded full-`tmax` f32 buffers per layer — **~1.2 GB per call at 8B
    /// (36 × 33.6 MB) whatever `pos0` was** — and the stack's owner alternates every walking turn
    /// (`sem_absorb` → gather states → the decode mirror), so `rp`'s 8B walk cell paid **35 calls /
    /// 8.4 s of a 41.8 s cell** re-laying KV the device had held moments before (2026-08-07, this
    /// worktree's probe2). Now the compacted `[lo, pos0)` slice of each row is staged once and
    /// scattered as region copies ([`apeiron::gpu::Gpu::scatter`]) — the same shape
    /// [`GpuDecode::seed_kv`] already had. Positions outside `[lo, pos0+n)` hold stale bytes and
    /// that is EXACT, not approximate: `attn_prefill_module` computes `len = pos0 + i + 1` and
    /// reads keys `s < len` only, the same argument the rewind path above states.
    ///
    /// `SERVEFOLD_SEED=full` is the null control: the whole-buffer body, kept verbatim.
    fn seed_kv(&mut self, st: &CpuState, lo: usize, pos0: usize) {
        let t_seed = std::time::Instant::now();
        let (nkv, hd, tmax) = (self.nkv, self.hd, self.tmax);
        let cap = kv_cap();
        if std::env::var("SERVEFOLD_SEED").as_deref() != Ok("full") {
            let n = pos0.saturating_sub(lo);
            if n == 0 {
                return;
            }
            // compacted bytes per layer: K rows + V heads + the two scale prefixes
            let per_layer = (nkv * hd * n + nkv * n * hd + 2 * n * nkv) * 4 + 4 * 256;
            let budget = 200usize << 20; // leave headroom under the 256 MiB staging window
            let mut l0 = 0usize;
            while l0 < self.layers {
                let l1 = (l0 + (budget / per_layer).max(1)).min(self.layers);
                // one owned block per (layer, buffer): the compacted f32 data + its regions —
                // built pool-parallel over layers (the i8→f32 compaction is ~40% of the call and
                // embarrassingly layer-disjoint, the same shape as the fold-back below)
                let pool = apeiron::map::hashtrinity::par::Pool::global();
                let nl = l1 - l0;
                let mut hold: Vec<MirrorHold> =
                    (0..nl * 4).map(|_| (Vec::new(), Vec::new())).collect();
                let hp = apeiron::map::hashtrinity::par::SendPtr(hold.as_mut_ptr());
                pool.dispatch(nl, |li| {
                    let l = l0 + li;
                    // K: row-major `(h·hd+d)·tmax + pos` — one region per (head, dim) row
                    let mut kh = vec![0f32; nkv * hd * n];
                    for r in 0..nkv * hd {
                        let src = &st.kc[l][r * cap + lo..r * cap + pos0];
                        let dst = &mut kh[r * n..(r + 1) * n];
                        for (o, &c) in dst.iter_mut().zip(src) {
                            *o = c as f32;
                        }
                    }
                    let kregs: Vec<(u64, u64, u64)> = (0..nkv * hd)
                        .map(|r| {
                            (
                                (r * n * 4) as u64,
                                ((r * tmax + lo) * 4) as u64,
                                (n * 4) as u64,
                            )
                        })
                        .collect();
                    // V: `(h·tmax + s)·hd + i` — positions contiguous per head, one region per head
                    let mut vh = vec![0f32; nkv * n * hd];
                    for h in 0..nkv {
                        let src = &st.vc[l][(h * cap + lo) * hd..(h * cap + pos0) * hd];
                        let dst = &mut vh[h * n * hd..(h + 1) * n * hd];
                        for (o, &c) in dst.iter_mut().zip(src) {
                            *o = c as f32;
                        }
                    }
                    let vregs: Vec<(u64, u64, u64)> = (0..nkv)
                        .map(|h| {
                            (
                                (h * n * hd * 4) as u64,
                                ((h * tmax + lo) * hd * 4) as u64,
                                (n * hd * 4) as u64,
                            )
                        })
                        .collect();
                    // scales: `pos·nkv + h` — position-major, ONE region each
                    let sreg = vec![(0u64, (lo * nkv * 4) as u64, (n * nkv * 4) as u64)];
                    // SAFETY: slot `li` writes exactly its own four entries; slots are disjoint per task.
                    unsafe {
                        *hp.add(li * 4) = (kh, kregs);
                        *hp.add(li * 4 + 1) = (vh, vregs);
                        *hp.add(li * 4 + 2) =
                            (st.ks[l][lo * nkv..pos0 * nkv].to_vec(), sreg.clone());
                        *hp.add(li * 4 + 3) = (st.vs[l][lo * nkv..pos0 * nkv].to_vec(), sreg);
                    }
                });
                let bufs: Vec<&apeiron::gpu::Buffer> = (l0..l1)
                    .flat_map(|l| [&self.kc[l], &self.vc[l], &self.ks[l], &self.vs[l]])
                    .collect();
                let groups: Vec<MirrorGroups> = hold
                    .iter()
                    .zip(&bufs)
                    .map(|((data, regs), &buf)| {
                        // SAFETY: reinterpreting owned f32 scratch as its own bytes for staging.
                        let bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(data.as_ptr().cast(), data.len() * 4)
                        };
                        (buf, bytes, regs.as_slice())
                    })
                    .collect();
                self.gpu.scatter(&groups);
                self.b_up += hold.iter().map(|(d, _)| d.len() * 4).sum::<usize>();
                self.n_drain += 1;
                l0 = l1;
            }
            use std::sync::atomic::Ordering;
            crate::serve::SEED_STATS[0].fetch_add(1, Ordering::Relaxed);
            crate::serve::SEED_STATS[1].fetch_add(n as u64, Ordering::Relaxed);
            crate::serve::SEED_STATS[2]
                .fetch_add(t_seed.elapsed().as_nanos() as u64, Ordering::Relaxed);
            return;
        }
        let mut kh = vec![0f32; nkv * hd * tmax];
        let mut vh = vec![0f32; nkv * tmax * hd];
        let mut ksh = vec![0f32; tmax * nkv];
        let mut vsh = vec![0f32; tmax * nkv];
        for l in 0..self.layers {
            for h in 0..nkv {
                for d in 0..hd {
                    let src = &st.kc[l][(h * hd + d) * cap..(h * hd + d) * cap + pos0];
                    let dst = &mut kh[(h * hd + d) * tmax..(h * hd + d) * tmax + pos0];
                    for (o, &c) in dst.iter_mut().zip(src) {
                        *o = c as f32;
                    }
                }
                for s in 0..pos0 {
                    let src = &st.vc[l][(h * cap + s) * hd..(h * cap + s) * hd + hd];
                    let dst = &mut vh[(h * tmax + s) * hd..(h * tmax + s) * hd + hd];
                    for (o, &c) in dst.iter_mut().zip(src) {
                        *o = c as f32;
                    }
                }
            }
            // ⚠⚠ **THE SCALE LAYOUT IS [pos][head] FOR THE BATCH KERNELS — THIS STACK'S OWN — AND
            // THE PREVIOUS "TRANSPOSE FIX" HERE TRANSPOSED INTO THE WRONG KERNEL'S LAYOUT.** The
            // comment this replaces cited `simt_nn.rs:888` (`sk[kvh·ct + pos]`) — that is
            // `fused_rope_kv`/`flash_partial`, the DECODE kernels, which read `GpuDecode`'s
            // buffers, never this stack's. The kernels that read THESE buffers are
            // `qkv_rope_batch_module` (writes `ks[pos·nkv + kvh]`, `batch.rs:882`) and
            // `attn_prefill_module`/`attn_prefill_tiled_module` (read `ks[s·nkv + kvh]`,
            // `prefill.rs:99-101`, `:477-480`) — the HOST layout, so the seed is a straight copy.
            //
            // Measured with the transpose (2026-08-06, 0.5B tern3, `SERVEFOLD_PREFILL_STACK=1`,
            // CPU decode — no other GPU lane armed): any rewind below the stack's `dev_len`
            // (an edited history; every `SERVEFOLD_NOTHINK` turn) re-seeds through this path and
            // the very next boundary token is fluent garbage ("ishing\niss ily is KX-9174…").
            // Straight-copied, the same probe answers correctly. The serving paths taken before
            // 2026-08-06 almost never re-seeded (extension turns keep `pos0 == dev_len`), which is
            // how the transposed seed sat unexercised.
            ksh[..pos0 * nkv].copy_from_slice(&st.ks[l][..pos0 * nkv]);
            vsh[..pos0 * nkv].copy_from_slice(&st.vs[l][..pos0 * nkv]);
            self.gpu.write_into(&self.kc[l], &kh);
            self.gpu.write_into(&self.vc[l], &vh);
            self.gpu.write_into(&self.ks[l], &ksh);
            self.gpu.write_into(&self.vs[l], &vsh);
            self.b_up += (kh.len() + vh.len() + ksh.len() + vsh.len()) * 4;
            self.n_drain += 4;
        }
        use std::sync::atomic::Ordering;
        crate::serve::SEED_STATS[0].fetch_add(1, Ordering::Relaxed);
        crate::serve::SEED_STATS[1].fetch_add(pos0 as u64, Ordering::Relaxed);
        crate::serve::SEED_STATS[2]
            .fetch_add(t_seed.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod seed_tests {
    use super::*;

    /// **THE DELTA SEED IS THE FULL SEED, ASSERTED AT EVERY HIDDEN.** `GpuPrefillStack::seed_kv`
    /// re-lays only `[lo, pos0)` as compacted region copies where the old body uploaded whole
    /// `tmax` buffers (~1.2 GB/call at 8B) — measured at 8.4 s of a 41.8 s 8B `rp` walk cell,
    /// 35 owner switches. The claim licensing the default is EXACTNESS, not speed: positions the
    /// partial seed leaves stale are positions `attn_prefill_module` (`len = pos0 + i + 1`) can
    /// never read. So the gate interleaves two `CpuState`s through ONE stack — every extension a
    /// forced owner switch, the append-only shape the walker produces — and requires the
    /// delta-seeded pass to return bit-identical hiddens to `SERVEFOLD_SEED=full` (the old body,
    /// kept verbatim as the null control). A tolerance here would be the claim quietly weakening
    /// (`carried_window_key_is_the_fresh_one_at_every_consult` states the same rule).
    ///
    /// ⚠ Needs a model, the `gpu` feature and a Vulkan device:
    /// `cargo test -p bedrock --release --features gpu -- --ignored seed`.
    #[test]
    #[ignore]
    fn delta_seed_matches_the_full_seed_across_owner_switches() {
        let dir = std::env::var("SERVEFOLD_TEST_MODEL").unwrap_or_else(|_| {
            format!(
                "{}/models/qwen2.5-0.5b-instruct",
                std::env::var("HOME").unwrap()
            )
        });
        crate::serve::set_kv_cap(2048);
        // the shared stack context is built lazily and only when a consumer's dial arms it
        // (`Engine::prefill_stack_ctx` reads this un-cached, so setting it here is enough)
        std::env::set_var("SERVEFOLD_WALK_GPU", "1");
        let eng = crate::serve::Engine::load(&dir, crate::serve::Precision::Tern3, 0);
        let toks_a: Vec<usize> = (100..260).collect();
        let toks_b: Vec<usize> = (300..396).collect();
        let run_pass = |full: bool| -> Vec<Vec<f64>> {
            match full {
                true => std::env::set_var("SERVEFOLD_SEED", "full"),
                false => std::env::remove_var("SERVEFOLD_SEED"),
            }
            let m = eng
                .prefill_stack_ctx(96)
                .expect("gpu build + Vulkan device required");
            let mut g = m.lock().unwrap();
            g.invalidate();
            let (mut a, mut b) = (eng.new_state(), eng.new_state());
            let mut out: Vec<Vec<f64>> = Vec::new();
            // A [0,96) · B [0,64) · A [96,160) · B [64,96) — every extension is an owner switch,
            // so the second A and B chunks each pay a seed of their whole carried prefix.
            out.extend(
                g.run(
                    &eng.model,
                    &mut a,
                    0,
                    &toks_a[..96],
                    0,
                    LogitRows::Last,
                    None,
                )
                .expect("A0"),
            );
            out.extend(
                g.run(
                    &eng.model,
                    &mut b,
                    0,
                    &toks_b[..64],
                    0,
                    LogitRows::Last,
                    None,
                )
                .expect("B0"),
            );
            out.extend(
                g.run(
                    &eng.model,
                    &mut a,
                    96,
                    &toks_a[96..],
                    0,
                    LogitRows::Last,
                    None,
                )
                .expect("A1"),
            );
            out.extend(
                g.run(
                    &eng.model,
                    &mut b,
                    64,
                    &toks_b[64..],
                    0,
                    LogitRows::Last,
                    None,
                )
                .expect("B1"),
            );
            out
        };
        let full = run_pass(true);
        let delta = run_pass(false);
        assert_eq!(full.len(), delta.len(), "position count");
        for (p, (f, d)) in full.iter().zip(&delta).enumerate() {
            for (j, (x, y)) in f.iter().zip(d).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "position {p}, dim {j}: {x} vs {y} — the delta seed is only sound if it is \
                     BIT-identical to the full seed; a tolerance here would be the claim quietly weakening"
                );
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════════════════════
// THE QWEN4 DEVICE CHAIN (`cfg.hc > 1`) — the hc form of the served decode. The hyper-connection
// streams, the per-layer embeddings (PLE) and the routed experts run on the HOST, as seams between
// per-stage device segments; the dense parts (attention qkv/o, the DeltaNet projections, the shared
// expert pair, the lm head) run on the DEVICE.
// ═══════════════════════════════════════════════════════════════════════════════════════════════
//
// Why the seams, and why they are host-side. The dense chain above records ONE command buffer for
// the whole token and can only serve a model whose residual is a single vector: every hc mix is a
// grouped norm over `hc` streams plus two tiny matvecs, and the block graph reads and writes the
// whole stream set at every layer boundary. Rather than grow hc-stream kernels into every norm
// dispatch, the chain is SPLIT at the seams the CPU reference already walks — [`hc_mix`],
// [`hc_combine`], [`ple_step`] — and each layer submits a MIXER segment (the token mixer) and an
// FFN segment (the shared expert pair; the routed top-k is the host's seam work, running the same
// functions `cpu_ffn` runs: the router matvec, the tier fetch, the VRAM pool's device chain). The
// host mixes, combines and quantises between submits. Stage inputs cross as host-written mapped
// activation streams (the VRAM pool's convention: per-32 absmax/127 int8, one Σx and one scale
// stream per block); stage outputs cross back as mapped readback rows the host sums.
// [`hc_mix`] itself is THE CPU path's own function, so the mixing arithmetic cannot drift; the
// chart face and the int8 activations are the only distance to the f64 reference, and the fixture
// test below grades exactly that distance at the same 5%-of-row-scale bar the pool's device tests
// use.
//
// What this deliberately does NOT do: the QSA indexer's pool selection has no device form, so the
// device chain attends DENSELY on every attention layer. The batched-prefill bridge has no hc
// form: the `Gpu4` state carries no KV mirror, walks prefill per token, and never seeds.

use crate::serve::model::{
    cpu_expert_swiglu, cpu_matvec, hc_combine, hc_mix, ple_row_ids, ple_step, route_topk,
    routed_expert_weights,
};

/// **The Qwen4 hc decode's HOST half** — what the device cannot hold. One per session
/// (`DecodeState::Gpu4`).
pub struct Qwen4Host {
    /// the position the NEXT step decodes; advanced at the end of [`GpuDecode::step_qwen4`], the
    /// same walk the CPU state's `base.pos` makes.
    pub pos: usize,
    /// `[hidden · hc]` — the residual streams, exactly [`Qwen4State::hc`](crate::serve::model::Qwen4State)'s contract.
    pub hc: Vec<f64>,
    /// the PLE block's conv history (`(K−1)·ngram·hc_dim` f32 taps, oldest first).
    pub ple_hist: Vec<f32>,
    /// the PLE hash window (`ngram − 1` tokens before the NEXT position, oldest first).
    pub ple_toks: Vec<usize>,
}

impl Qwen4Host {
    pub fn new(c: &crate::serve::model::Config) -> Qwen4Host {
        assert!(
            c.hc > 1,
            "qwen4 host state on a config with hyper_connection.count {}",
            c.hc
        );
        Qwen4Host {
            pos: 0,
            hc: vec![0.0; c.hidden * c.hc],
            ple_hist: c.ple.as_ref().map_or_else(Vec::new, |pc| {
                vec![0f32; (pc.conv_kernel - 1) * pc.ngram_size * c.hidden * c.hc]
            }),
            ple_toks: Vec::new(),
        }
    }
}

/// One recorded device segment: a command buffer replayed every step. What it leaves in the
/// readback window is the step loop's own bookkeeping (`mix_rows`, the fixed `off_o`/`off_d`).
pub(crate) struct QSeg {
    pub(crate) cb: CommandBuffer,
    /// **Profiling only** (`SERVEFOLD_GPU_DEBUG`): an attention mixer split at the QSA indexer
    /// into `[pre | indexer projections | score gemv | top-k cut]` — the same dispatches in the
    /// same order, recorded into four command buffers the step brackets with their own submits
    /// ahead of `cb` (the flash .. the o projection plus the readback), so the profile can time
    /// the indexer's score gemv and its top-k cut each in their own submit. Every dispatch
    /// already carries its [`step_barrier`] and `submit_wait` serialises, so the replayed
    /// sequence is identical; only the timing windows differ. `None` records the mixer whole —
    /// the default, and the served shape when the flag is off.
    pub(crate) idx_split: Option<(CommandBuffer, CommandBuffer, CommandBuffer, CommandBuffer)>,
    /// **The two-backends capture twin** (Orca item 579): the SAME dispatches as `cb`, with the
    /// attention read — the query rows, the `flash_combine` output before the output gate, the
    /// gate — copied into the readback window right after `flash_combine`. Recorded only for the
    /// capture layer when `model::kv_tier::set_kv_capture` armed one, and replayed instead of `cb`
    /// for the capture position alone (every other dispatch is identical, so the step's state is
    /// unchanged). `None` everywhere else.
    pub(crate) capture: Option<CommandBuffer>,
}

/// **The compact KV pool of one attention layer** (Orca item 579): the tier's device half — the
/// pool planes the compact flash reads (`pk` mirrors `kcq`, `pv` mirrors `vc`, `psk` mirrors `sk`,
/// each at `tmax → pslots·kpool`), the slot map `pool_alloc` keeps, its fill list, and the
/// host-visible fill counter the hit/miss tally reads after each submit. Built only under a
/// non-full `model::kv_tier`; every kernel is apeiron's (`pool_alloc`, `pool_fill`, the compact
/// `flash_partial`).
#[allow(
    dead_code,
    reason = "the handles back the recorded segment's descriptor sets and must outlive them"
)]
pub(crate) struct KvPoolDev {
    pub(crate) geom: crate::serve::model::kv_tier::KvPoolGeom,
    /// the store's pool count `ceil(tmax / kpool)`: the kept list's row stride and the slot map's
    /// block-id space
    pub(crate) nb: u32,
    pub(crate) pk: Handle,
    pub(crate) pv: Handle,
    pub(crate) psk: Handle,
    pub(crate) slot_of: Handle,
    pub(crate) block_at: Handle,
    pub(crate) last_used: Handle,
    pub(crate) slot: Handle,
    pub(crate) fills: Handle,
    pub(crate) nfill: Handle,
    pub(crate) nfill_map: *mut u32,
    /// `(buffer, mapped)` host-visible staging of `nkv` words for the completion-step invalidation
    pub(crate) stage: (Handle, *mut u32),
    /// the layer's PERSISTENT command buffer for the completion-step invalidation (reset and
    /// re-recorded every time): `vk.command_buffer()` creates a fresh command POOL per call, and
    /// at every `kpool` positions per attention layer that grew the host heap by 1-3 MB per
    /// position on the real checkpoint (the 8K half arm reached 53 GB RSS in STEP 2) — measured,
    /// then fixed here
    pub(crate) cb: CommandBuffer,
}

/// The qwen4 chain's KV tier as the step loop and the fresh-state reset see it (Orca item 579):
/// per attention layer the slot map `pool_alloc` keeps (re-seeded between sequences) and the
/// host-visible fill counter the tally reads, plus the run's hit/miss counters.
#[allow(
    dead_code,
    reason = "the handles back the recorded segment's descriptor sets and must outlive them"
)]
pub(crate) struct KvTierLayer {
    pub(crate) geom: crate::serve::model::kv_tier::KvPoolGeom,
    pub(crate) kpool: u32,
    /// the store's pool count `ceil(tmax / kpool)` — the slot map's row width per kv-head
    pub(crate) nb: u32,
    pub(crate) nkv: usize,
    pub(crate) slot_of: Handle,
    pub(crate) block_at: Handle,
    pub(crate) last_used: Handle,
    pub(crate) nfill_map: *mut u32,
    /// `(buffer, mapped)` host-visible staging of `nkv` words: the completion-step invalidation
    /// reads the active pool's slots back through it
    pub(crate) stage: (Handle, *mut u32),
    /// the layer's persistent command buffer (see [`KvPoolDev::cb`])
    pub(crate) cb: CommandBuffer,
}

/// The tier's run-level state: the per-layer bookkeeping and the tally since the last reset.
pub(crate) struct KvTierDev {
    /// the share the context was built with (the receipt quotes it, not the dial's later value)
    pub(crate) share: crate::serve::model::kv_tier::KvShare,
    pub(crate) per_layer: Vec<Option<KvTierLayer>>,
    pub(crate) kn: usize,
    pub(crate) nkv: usize,
    pub(crate) attn_layers: usize,
    pub(crate) idx_top_k: usize,
    pub(crate) tmax: u32,
    /// blocks (pools) that crossed store → pool: Σ `nfill[kvh]` over (layer, kv-head, step)
    pub(crate) misses: u64,
    /// `nfill[nkv + kvh]` is a COUNTER pool_alloc only ever increments; per layer, its current
    /// value (the last step's read) — `overflow()` sums them, and a nonzero sum means `P < |kept|`
    /// happened and the run's numbers are invalid
    pub(crate) overflow_now: Vec<u64>,
    /// Σ over (layer, step) of the kept-list length (`model::kv_tier::kept_at`)
    pub(crate) kept: u64,
    /// (layer, step) pairs tallied
    pub(crate) steps: u64,
}

impl KvTierDev {
    /// The overflow events counted so far, over every tiered layer (0 on a valid run).
    pub(crate) fn overflow(&self) -> u64 {
        self.overflow_now.iter().sum()
    }
}

/// The two-backends capture (Orca item 579): the capture layer's store planes and the host-visible
/// staging a transfer fills at the capture position.
pub(crate) struct KvCaptureDev {
    pub(crate) layer: usize,
    pub(crate) pos: usize,
    kcq: Handle,
    sk: Handle,
    vc: Handle,
    /// `(buffer, mapped pointer)` for the K codes, the K scales (f32) and the f16 V (bytes)
    stage_k: (Handle, *mut u8),
    stage_sk: (Handle, *mut f32),
    stage_v: (Handle, *mut u8),
    pub(crate) taken: Option<crate::serve::kv_twobackend::AttentionCapture>,
}

/// **The qwen4 chain's device half** — the dense chain's recorded nodes, split per segment, plus
/// the mapped windows the host seams write and read. Lives in [`GpuDecode::q4`]; `None` on the
/// dense chain, whose one command buffer `step` replays.
/// **The delta-net faces a chunk step needs** (Orca item 578): the same uploaded handles the
/// per-token segment binds, retained past `new_qwen4` so the chunk graph can build its batched
/// projections over them. No bytes are uploaded twice.
pub(crate) struct DnChunkDev {
    pub(crate) qkv_w: Handle,
    pub(crate) qkv_dm: Handle,
    pub(crate) qkv_cr: Carrier,
    pub(crate) z_w: Handle,
    pub(crate) z_dm: Handle,
    pub(crate) z_cr: Carrier,
    pub(crate) b_w: Handle,
    pub(crate) b_dm: Handle,
    pub(crate) b_cr: Carrier,
    pub(crate) a_w: Handle,
    pub(crate) a_dm: Handle,
    pub(crate) a_cr: Carrier,
    pub(crate) out_w: Handle,
    pub(crate) out_dm: Handle,
    pub(crate) out_cr: Carrier,
    pub(crate) conv: Handle,
    pub(crate) dtb: Handle,
    pub(crate) av: Handle,
    pub(crate) ng: Handle,
    pub(crate) recur: Handle,
    pub(crate) cst: Handle,
}

/// The shared expert pair's faces a chunk step needs (Orca item 578).
pub(crate) struct ShChunkDev {
    pub(crate) gu_w: Handle,
    pub(crate) gu_dm: Handle,
    pub(crate) gu_cr: Carrier,
    pub(crate) dn_w: Handle,
    pub(crate) dn_dm: Handle,
    pub(crate) dn_cr: Carrier,
    pub(crate) sdff: u32,
}

/// The chain's shared scratch handles (one set for every layer), retained for the chunk graph.
#[allow(
    dead_code,
    reason = "the handles back the per-token scratch the recorded segments bind; they are read through the mapped pointers beside them and must outlive the recordings"
)]
pub(crate) struct QScratch {
    pub(crate) dny: Handle,
    pub(crate) dnz: Handle,
    pub(crate) dno: Handle,
    pub(crate) dnb: Handle,
    pub(crate) dngv: Handle,
    pub(crate) o: Handle,
    pub(crate) o_sum: Handle,
    pub(crate) partials: Handle,
    pub(crate) ones: Handle,
    pub(crate) gu: Handle,
    pub(crate) xq: Handle,
    pub(crate) xs: Handle,
    pub(crate) sxb: Handle,
    pub(crate) dsh: Handle,
    pub(crate) rb_buf: Handle,
    pub(crate) o_rows_max: usize,
}

pub(crate) struct Qwen4Chain {
    /// the token-mixer segment per layer (attention or delta-net).
    pub(crate) mixer: Vec<QSeg>,
    /// the FFN segment per layer: the shared expert pair, on layers that carry one. `None` where
    /// the layer has neither a shared expert nor a dense FFN — the routed top-k is then entirely
    /// the host's seam work and the segment would record nothing.
    pub(crate) ffn: Vec<Option<QSeg>>,
    pub(crate) head: QSeg,
    /// host-written activation streams the segments' gemvs fold: the packed words, the per-32 Σx
    /// and the per-32 scale. Written by [`quant_act`] before each submit.
    pub(crate) mix_w: (Handle, *mut u8),
    pub(crate) mix_sum: (Handle, *mut u8),
    pub(crate) mix_scale: (Handle, *mut u8),
    /// the HOST_CACHED readback mapping: `[vocab logits | argmax | mixer rows | one FFN row]`.
    pub(crate) rb: *mut f32,
    /// element offset of the mixer-output window inside `rb`.
    pub(crate) off_o: usize,
    /// element offset of the FFN-output row inside `rb`.
    pub(crate) off_d: usize,
    /// element offsets of the two-backends capture window inside `rb` (Orca item 579): the
    /// query rows, the pre-gate attention readout, the gate — `qn` each.
    pub(crate) off_cap_q: usize,
    pub(crate) off_cap_att: usize,
    pub(crate) off_cap_gate: usize,
    /// rows the mixer left in `o`, per layer — the split-K partial count the host must sum.
    pub(crate) mix_rows: Vec<u32>,
    /// the activation deinterleave the built charts read (`pack()/4`), uniform across the chain's
    /// projections (asserted at build; a mixed pack would need per-projection host quantisers and
    /// this refuses instead of serving a stride bug).
    pub(crate) dpw: u32,
    pub(crate) hidden: usize,
    /// the chunk step's retained faces and scratch (Orca item 578): built once here, read by
    /// [`super::gpu_chunk`] when the dial asks for a chunked prefill
    pub(crate) dn_dev: Vec<Option<DnChunkDev>>,
    pub(crate) sh_dev: Vec<Option<ShChunkDev>>,
    pub(crate) scratch: QScratch,
    /// the chunk graph per width, built lazily at the first chunk of that width
    pub(crate) chunk: Vec<(usize, Box<super::gpu_chunk::ChunkGraph>)>,
    /// the last chunk step's `[chunk]` line (placement per stage), for the bench rows
    pub(crate) last_chunk: Option<String>,
    /// the device tests' binding audit of every recorded step
    /// (`chain_steps_bind_their_modules`) — the Gemv nodes are audited where they are built
    /// ([`Vk::ssbo_set_checked`]); this walk covers the named glue dispatches
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) walk: Vec<StepRec>,
    /// the QSA indexer's retained scratch (`chain_kept_matches_cpu_topk_at_550_and_2154`,
    /// `chain_outputs_identical_across_a_scramble`) — the last indexer layer's view
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) idx: Option<IdxDevView>,
    /// the attention segment's dump view (Orca item 633; `SERVEFOLD_DUMP_SEGMENT`), `None` on
    /// the served path
    pub(crate) seg: Option<SegDump>,
}

/// **One recorded step's binding audit** — retained beside the recorded chain so the device
/// tests can walk every step's handle count against its module's binding count without
/// reaching into the forgotten node lists.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct StepRec {
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    #[cfg_attr(not(test), allow(dead_code))]
    pub bufs: u32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub decls: u32,
}

/// **The QSA indexer's device scratch, retained for the device tests** — the last indexer
/// layer's score/kept/nkept buffers plus the chain-level pair scratch, with the shapes the
/// kept-list expectations need. The serving path never reads them; the retained handles are
/// the smallest window the tests can copy the cut's results out through.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct IdxDevView {
    #[cfg_attr(not(test), allow(dead_code))]
    pub iscores: Handle,
    #[cfg_attr(not(test), allow(dead_code))]
    pub ikept: Handle,
    #[cfg_attr(not(test), allow(dead_code))]
    pub inkept: Handle,
    #[cfg_attr(not(test), allow(dead_code))]
    pub pairf: Handle,
    #[cfg_attr(not(test), allow(dead_code))]
    pub pairu: Handle,
    #[cfg_attr(not(test), allow(dead_code))]
    pub nh: u32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub nb: u32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub kpool: u32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub top_pools: u32,
}

/// **The attention segment's dump view** (Orca item 633): every attention layer's indexer
/// buffers and the chain-level flash / o-projection buffers, retained when `SERVEFOLD_DUMP_SEGMENT`
/// names a file so `step_qwen4` can copy them out after a segment at a dumped position — ONE
/// trailing submit per dump, nothing recorded into the chain's own command buffers.
pub(crate) struct SegDump {
    pub(crate) layers: Vec<Option<SegLayer>>,
    pub(crate) qkv_live: Handle,
    pub(crate) att: Handle,
    pub(crate) part_o: Handle,
    pub(crate) part_m: Handle,
    pub(crate) part_l: Handle,
    pub(crate) pairf: Handle,
    pub(crate) pairu: Handle,
    pub(crate) nh: u32,
    pub(crate) nkv: u32,
    pub(crate) hd: u32,
    pub(crate) nsplit: u32,
    pub(crate) qn: u32,
    pub(crate) qkv_m: u32,
    pub(crate) tmax: u32,
    pub(crate) hidden: usize,
    pub(crate) idx_top_k: usize,
}

/// One attention layer's indexer buffers for [`SegDump`] (the `AttnDev` handles the segment's
/// kernels read and write; the norms' weight uploads are not dumped).
pub(crate) struct SegLayer {
    pub(crate) kcq: Handle,
    pub(crate) sk: Handle,
    pub(crate) vc: Handle,
    pub(crate) ikraw: Handle,
    pub(crate) iplane: Handle,
    pub(crate) iq: Handle,
    pub(crate) ipooled: Handle,
    pub(crate) iscores: Handle,
    pub(crate) ikept: Handle,
    pub(crate) inkept: Handle,
    pub(crate) idxd: u32,
    pub(crate) kpool: u32,
    pub(crate) nq: u32,
    pub(crate) nb: u32,
}

/// **The chart's own codes back as f32 rows** — the packer's mirror walk inverted
/// (`w = d16·q + lo16` per 32-block, `words[(kk/pack)·m + r]` nibble/byte order), exactly what
/// [`pack_src`]'s mirror fills and what [`device_face`] re-charts at Q8 for a sub-Q8 chart.
fn chart_rows(p: &Proj, cr: Carrier) -> Vec<f32> {
    let (m, k) = (p.m, p.k);
    let pack = cr.pack() as usize;
    let width = 32 / pack;
    let mask = if width == 8 {
        0xffu32
    } else if width == 4 {
        0xf
    } else {
        0x3
    };
    let blocks = k / 32;
    assert_eq!(
        p.dm.len(),
        m * blocks,
        "chart_rows: dm is one (d, lo) per (row, block)"
    );
    let mut rows = vec![0f32; m * k];
    for r in 0..m {
        for b in 0..blocks {
            let dmw = p.dm[b * m + r];
            let d = crate::serve::model::f16_to_f32((dmw & 0xffff) as u16);
            let lo = crate::serve::model::f16_to_f32((dmw >> 16) as u16);
            for j in 0..32 {
                let kk = b * 32 + j;
                let word = p.words[(kk / pack) * m + r];
                let q = (word >> ((kk % pack) * width)) & mask;
                rows[r * k + kk] = d * q as f32 + lo;
            }
        }
    }
    rows
}

/// **The col-major `(words, dm)` chart a projection serves on the device, at the carrier the chart
/// reads.** The qwen4 served loader packs every dense projection on the FILE-PRECISION faces —
/// f16 rows for the BF16/F32/Q8_0 tensors, the file's own block bytes for the K-quant experts —
/// and builds NO col-major chart, so the chart is BUILT here from the served face: f16 rows
/// chart at Q8 through the regular packer (one added quantisation, the same class every chart
/// carrier costs), native Q8_0/Q5_K faces exactly through [`native_gpu_chart`], and Q6_K — whose
/// scales run per 16 and have no exact per-32 pair — dequantized to f32 and charted at Q8, the
/// finer of the two lossy answers. A projection with none of these faces is a refusal, not a
/// placeholder (`[AC4-LOADER]`).
pub(crate) fn device_face(p: &Proj) -> (Vec<u32>, Vec<u32>, Carrier) {
    if !p.words.is_empty() && !p.dm.is_empty() {
        let cr = carrier_of(p).unwrap_or_else(|| {
            panic!(
                "gpu(qwen4): a {}x{} projection carries a chart that declares NO carrier — the \
pack width is unreadable and this decode refuses rather than guess",
                p.m, p.k
            )
        });
        if cr != Carrier::Q8 {
            // A chart BELOW Q8 — the file's own 4-bit role chart on a Q4_K tensor — is walked
            // back through the chart's own `w = d·q + lo` convention and RE-CHARTED at Q8: the
            // chain quantises activations for ONE pack (the `dpw` deinterleave below), and a
            // mixed-pack chain would need a second host quantiser per pack width. The added
            // weight error is finer than the chart's own grid — Q4's 16 levels re-coded at 127
            // steps of the block's own absmax — not coarser, so it is the same class the f16→Q8
            // build costs, and it keeps the whole chain at one pack. Q3 is a two-plane chart no
            // `(d, lo)` walk reads back — refused, not guessed.
            assert!(
                !matches!(cr, Carrier::Q3),
                "gpu(qwen4): a {}x{} projection carries a Q3 two-plane chart — no (d, lo) walk \
reads it back, and this decode refuses rather than serve a misread plane",
                p.m,
                p.k
            );
            let rows = chart_rows(p, cr);
            let q = crate::serve::model::pack_proj_f32(Carrier::Q8, &[&rows], p.k, false);
            assert_eq!(q.words.len(), p.m * (p.k / 4), "chart → re-chart at Q8");
            return (q.words, q.dm, Carrier::Q8);
        }
        return (p.words.clone(), p.dm.clone(), cr);
    }
    if !p.rowh.is_empty() {
        let rows: Vec<f32> = p
            .rowh
            .iter()
            .map(|&h| crate::serve::model::f16_to_f32(h))
            .collect();
        let q = crate::serve::model::pack_proj_f32(Carrier::Q8, &[&rows], p.k, false);
        // the packer's Q8 chart is `pack()` 4 — four 8-bit codes per word — `m·k/4` words
        assert_eq!(q.words.len(), p.m * (p.k / 4), "rowh → chart at Q8");
        return (q.words, q.dm, Carrier::Q8);
    }
    if !p.rown.is_empty() {
        if let Ok((w, d)) = crate::serve::model::native_gpu_chart(p) {
            return (w, d, Carrier::Q8);
        }
        use crate::serve::gguf::{block_geom, dequant_q6_k_block, GGML_TYPE_Q6_K, QK_K};
        // the dequant fallback reads Q6_K block bytes — the ONLY face that lands here (Q8_0 and
        // Q5_K native faces convert above; anything else Err-ing its way here would be read as
        // Q6_K blocks, which is a misread, not a degradation)
        assert_eq!(
            p.rown_ty, GGML_TYPE_Q6_K,
            "gpu(qwen4): a {}x{} native face that neither converts nor is Q6_K — refusing",
            p.m, p.k
        );
        let (qk, bb) = block_geom(GGML_TYPE_Q6_K).expect("Q6_K block geometry");
        assert!(
            p.k.is_multiple_of(qk),
            "rown width {} is not whole Q6_K blocks",
            p.k
        );
        let mut rows = vec![0f32; p.m * p.k];
        let mut blk = [0f32; QK_K];
        for (bi, src) in p.rown.chunks_exact(bb).enumerate() {
            dequant_q6_k_block(src, &mut blk);
            rows[bi * QK_K..(bi + 1) * QK_K].copy_from_slice(&blk);
        }
        let q = crate::serve::model::pack_proj_f32(Carrier::Q8, &[&rows], p.k, false);
        return (q.words, q.dm, Carrier::Q8);
    }
    panic!(
        "gpu(qwen4): a {}x{} projection carries no servable device face (words/dm, rowh or rown) \
— refusing rather than uploading a placeholder",
        p.m, p.k
    );
}

/// **The host activation quantise, the VRAM pool's convention term for term**
/// (`PoolGpu::quantize_h2`): per-32-block absmax/127 (scale 1.0 on an all-zero block),
/// round-half-away int8, the `dpw`-deinterleaved word order the DP4A kernel reads, one true-f32
/// Σx stream and one scale stream per block. Written into the mapped mix windows the segments'
/// gemvs bind.
///
/// # Safety
/// The chain's mapped windows were sized for exactly this shape at build (words `hidden/4` u32 —
/// the Q4-pack worst case — Σx and scale `hidden/32` f32 each), and the device reads them only in
/// the submit that follows.
pub(crate) unsafe fn quant_act(ch: &Qwen4Chain, v: &[f64]) {
    let hidden = ch.hidden;
    assert_eq!(v.len(), hidden, "quant_act: width");
    let blocks = hidden / 32;
    let dpw = ch.dpw as usize;
    let mut q8 = vec![0i8; hidden];
    let words = ch.mix_w.1.cast::<u32>();
    let sums = ch.mix_sum.1.cast::<f32>();
    let scales = ch.mix_scale.1.cast::<f32>();
    for bl in 0..blocks {
        let seg = &v[bl * 32..bl * 32 + 32];
        let mx = seg.iter().fold(0f64, |a, &x| a.max(x.abs()));
        let s = if mx > 0.0 { mx as f32 / 127.0 } else { 1.0 };
        *sums.add(bl) = seg.iter().sum::<f64>() as f32;
        *scales.add(bl) = s;
        for (q, &x) in q8[bl * 32..bl * 32 + 32].iter_mut().zip(seg) {
            *q = ((x as f32) / s).round() as i8;
        }
    }
    for c in 0..hidden / 4 {
        let (cc, ll) = (c / dpw, c % dpw);
        let base0 = cc * 4 * dpw;
        let mut word = 0u32;
        for j in 0..4 {
            word |= ((q8[base0 + ll + j * dpw] as u8) as u32) << (j * 8);
        }
        words.add(c).write(word);
    }
}

/// Host-visible storage the host writes and the device reads (the mix windows' class).
///
/// # Safety
/// Vulkan buffer and memory creation; the pointer is valid for the memory's lifetime.
unsafe fn mapped_input(vk: &Vk, bytes: usize) -> (Handle, *mut u8) {
    let (buf, mem) = vk
        .buffer(
            bytes.max(4) as u64,
            BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
        .expect("gpu(qwen4): host-visible input window refused");
    (buf, vk.map(mem).cast::<u8>())
}

/// The QK-norm span, shape-detected exactly as the dense chain detects it (per-head vs whole).
fn span_of(gain_n: usize, heads: u32, hd: u32, what: &str) -> (u32, u32) {
    match gain_n {
        n if n == hd as usize => (heads, hd),
        n if n == (heads * hd) as usize => (1, heads * hd),
        n => panic!(
            "{what} width {n} is neither the head dim {hd} nor the projection {} — unknown \
QK-norm convention",
            heads * hd
        ),
    }
}

impl GpuDecode {
    /// **The qwen4 (hc) device chain** — [`Self::new`]'s arm for `cfg.hc > 1`. Returns `None`
    /// when Vulkan is unavailable or the model lacks a face the chain reads (the raw embedding
    /// rows, the head mixer, the lm head); every other refusal panics by name, the way this file
    /// records its refusals.
    ///
    /// The dense chain's tier refusal does not exist here: a layer whose experts are on disk
    /// simply gets NO expert upload — the context is built from the dense, DeltaNet, shared and
    /// head uploads alone — and the routed top-k runs at the host seam, where the fetch
    /// ([`crate::serve::model::fetch_expert`]) and the VRAM pool's device chain already live.
    /// The router never uploads: routing is a host seam step (the same f64 matvec `cpu_ffn`
    /// runs), so its row chart stays CPU-resident and the routing decisions are bit-identical
    /// to the CPU path's.
    pub fn new_qwen4(model: &Model, tmax: u32) -> Option<GpuDecode> {
        Self::new_qwen4_with(
            model,
            tmax,
            crate::serve::model::kv_tier::kv_tier(),
            crate::serve::model::kv_tier::kv_capture(),
        )
    }

    /// [`Self::new_qwen4`] with the KV tier and the two-backends capture given EXPLICITLY (Orca
    /// item 579) — the form the device tests use, so they never touch the process dial another
    /// test's context build may be reading.
    pub fn new_qwen4_with(
        model: &Model,
        tmax: u32,
        kv_tier_read: crate::serve::model::kv_tier::KvTier,
        capture_at: Option<crate::serve::model::kv_tier::KvCapture>,
    ) -> Option<GpuDecode> {
        let c = &model.cfg;
        assert!(
            c.hc > 1,
            "new_qwen4 on a config with hyper_connection.count {}",
            c.hc
        );
        // The host seams read CPU faces on EVERY token — the hc mixers' native faces (`hc_mix`
        // over `up`/`down_inject`), the router's and shared gate's `cpu_matvec`, the PLE
        // projections' `ple_step` matvecs, the resident experts' row charts
        // (`routed_expert_weights` → `cpu_expert_swiglu`), and the raw embedding rows and the
        // head mixer the face probe below refuses without — so the dense chain's blanket
        // `SERVEFOLD_GPU_ONLY` release would serve an FFN that reads freed weights (`rowh`
        // survives that release; `rown` and the experts' role charts do not). The chain therefore
        // does NOT refuse the flag: after this upload, `engine.rs` runs the qwen4 chain's own
        // release (`release_qwen4_device_only_faces`), which sheds ONLY the device-only roles'
        // CPU faces and keeps every face a seam reads, each named there.
        let vk = unsafe { Vk::load() }.ok()?;
        let (stage_buf, stage_mem) = unsafe {
            vk.buffer(
                STAGE_CAP as u64,
                BUFFER_USAGE_TRANSFER_SRC,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
        }?;
        let g = GpuCtx {
            vk: &vk,
            stage_buf,
            stage_ptr: unsafe { vk.map(stage_mem) }.cast::<u8>(),
            alloc: std::cell::Cell::new(0),
            charts: std::cell::Cell::new(0),
            tl_taken: std::cell::Cell::new(0),
            disk_bytes: std::cell::Cell::new(0),
        };
        // The faces the seams read on the host every token. A loader without them cannot serve
        // this chain — the same refusal class as the dense chain's no-face probe.
        if model.embed_raw.is_none() || model.head_hc.is_none() {
            eprintln!(
                "gpu(qwen4): model lacks the raw embedding rows / the head hc mixer the host \
seams read (embed_raw {}, head_hc {}) — refusing.",
                model.embed_raw.is_some(),
                model.head_hc.is_some()
            );
            return None;
        }

        let (hidden, vocab) = (c.hidden, c.vocab);
        let hidden_u = hidden as u32;
        let (nh, nkv, hd) = (c.nh as u32, c.nkv as u32, c.hd as u32);
        let (qn, kn) = (nh * hd, nkv * hd);
        // ── THE KV TIER and THE CAPTURE (Orca item 579), given by the caller: the resident share
        // the attention layers are built with (`model::kv_tier`: the store planes on the host and
        // a compact device pool, or the incumbent's device store) and the one attention read the
        // two-backends row copies out. Both are fixed BEFORE this build.
        if let Some(cap) = capture_at.as_ref() {
            for &layer in &cap.layers {
                let kpool = c.compress[layer];
                assert!(
                    layer < model.layers.len() && model.layers[layer].dn.is_none(),
                    "gpu(qwen4): the two-backends capture layer {layer} is not an attention layer of this model"
                );
                assert!(
                    crate::serve::model::kv_tier::capture_is_keep_all(
                        cap.pos, kpool, c.idx_top_k
                    ),
                    "gpu(qwen4): the two-backends capture position {} is past the QSA cut's keep-all \
range on layer {layer} ({} complete pools > top_k/kpool {}): the CPU core reads the dense causal \
window, so the capture must sit where the device's knot read IS that window",
                    cap.pos,
                    (cap.pos + 1) / kpool.max(1),
                    c.idx_top_k / kpool.max(1)
                );
            }
        }
        let qkv_m = qn + 2 * kn;
        let qkv_m_proj = if c.attn_gate { 2 * qn + 2 * kn } else { qkv_m };
        let scale = 1.0f32 / (hd as f32).sqrt();
        let rope_dims = if c.rope_dims == 0 {
            hd
        } else {
            c.rope_dims as u32
        };
        let no_attn_gate = envu("DEC_NOATTNGATE", 0) == 1;
        let norope = envu("DEC_NOROPE", 0) == 1;
        let noqk = envu("DEC_NOQKNORM", 0) == 1;

        // ── per-projection device faces, and the one activation pack the chain quantises for ──
        // Every chart built from a rowh/rown face is Q8; a projection that ALREADY carries a
        // chart at another pack would read activations deinterleaved for a different width, so
        // every projection's pack is asserted uniform below (the host quantiser is one dpw).
        let mut mix_pack: Option<u32> = None;
        let mut pack_check = |cr: Carrier, what: &str| {
            match mix_pack {
                Some(p) => assert_eq!(
                    p,
                    cr.pack(),
                    "gpu(qwen4): {what} reads the {:?} pack where the chain quantises for pack \
{p} — the host quantiser deinterleaves for ONE pack; refusing",
                    cr
                ),
                None => mix_pack = Some(cr.pack()),
            }
            cr
        };
        struct AttnDev {
            qkv_w: Handle,
            qkv_dm: Handle,
            qkv_cr: Carrier,
            o_w: Handle,
            o_dm: Handle,
            o_cr: Carrier,
            qg: Option<Handle>,
            kg: Option<Handle>,
            qg_n: usize,
            kg_n: usize,
            kcq: Handle,
            sk: Handle,
            vc: Handle,
            // THE KV TIER (Orca item 579): `Some` when the store planes above live in HOST memory
            // and this layer's kept pools are served from a compact device pool
            pool: Option<KvPoolDev>,
            // THE QSA INDEXER on the device (`simt_nn::idx_*` + the knot flash): the raw-key
            // plane, the two projections' device charts and scratches, the pooled-key rows, and
            // the kept list the sparse flash folds. `has_idx` false (no indexer on the layer, or
            // `compress` 0 — the CPU's own selection gate) leaves every handle default and the
            // mixer segment records the dense flash exactly as before.
            iq_w: Handle,
            iq_dm: Handle,
            iq_cr: Carrier,
            ik_w: Handle,
            ik_dm: Handle,
            ik_cr: Carrier,
            iqn: Handle,
            ikn: Handle,
            iplane: Handle,
            ikraw: Handle,
            iq: Handle,
            ipooled: Handle,
            iscores: Handle,
            ikept: Handle,
            inkept: Handle,
            idxd: u32,
            kpool: u32,
            nq: u32,
            nb: u32,
            has_idx: bool,
        }
        struct DnDev {
            qkv_w: Handle,
            qkv_dm: Handle,
            z_w: Handle,
            z_dm: Handle,
            b_w: Handle,
            b_dm: Handle,
            a_w: Handle,
            a_dm: Handle,
            out_w: Handle,
            out_dm: Handle,
            conv: Handle,
            dtb: Handle,
            av: Handle,
            ng: Handle,
            recur: Handle,
            cst: Handle,
            qkv_cr: Carrier,
            z_cr: Carrier,
            b_cr: Carrier,
            a_cr: Carrier,
            out_cr: Carrier,
        }
        struct ShDev {
            gu_w: Handle,
            gu_dm: Handle,
            dn_w: Handle,
            dn_dm: Handle,
            sdff: u32,
            gu_cr: Carrier,
            dn_cr: Carrier,
        }
        let face_of = |p: &Proj| -> (Handle, Handle, Carrier) {
            let (w, d, cr) = device_face(p);
            (unsafe { g.up_u32(&w) }, unsafe { g.up_u32(&d) }, cr)
        };
        let mut n_att = 0usize;
        let mut n_dn = 0usize;
        let mut attns: Vec<Option<AttnDev>> = Vec::with_capacity(model.layers.len());
        // the segment dump's per-layer view (Orca item 633), filled beside `attns`
        let seg_wanted = std::env::var_os("SERVEFOLD_DUMP_SEGMENT").is_some();
        let mut seg_layers: Vec<Option<SegLayer>> = Vec::with_capacity(model.layers.len());
        // the indexer layer's device view for the device tests (the last QSA layer wins)
        let mut idx_view: Option<IdxDevView> = None;
        let mut dns: Vec<Option<DnDev>> = Vec::with_capacity(model.layers.len());
        let mut shs: Vec<Option<ShDev>> = Vec::with_capacity(model.layers.len());
        let mut recur_bufs: Vec<(Handle, u64)> = Vec::new();
        let mut kv_handles: Vec<(Handle, Handle, Handle)> = Vec::with_capacity(model.layers.len());
        // the tier's per-layer bookkeeping for the step loop's tally and the fresh-state reset
        let mut kv_tier_layers: Vec<Option<KvTierLayer>> = Vec::with_capacity(model.layers.len());
        // the capture's staging for the store planes of the capture layers, filled at the build
        let mut kv_capture_dev: Vec<KvCaptureDev> = Vec::new();
        for (li, lw) in model.layers.iter().enumerate() {
            assert!(
                lw.hc.is_some(),
                "gpu(qwen4): block without hc modules — the chain's host seams read them"
            );
            // ── the FFN's device face ──────────────────────────────────────────────────────────
            // The shared expert pair where the layer carries one (the routed top-k itself is the
            // host's seam work, so nothing else of a routed FFN uploads), or the dense pair on a
            // dense-FFN block — qwen4exp has no dense FFN, but an hc model that does must not
            // silently zero its FFN. EVERY mixer arm needs this: the delta-net blocks carry the
            // same MoE FFN the attention blocks do (`cpu_ffn` runs the shared expert on every
            // block for every token), and building the face only on the attention arm dropped the
            // shared expert of every delta-net block — the fixture's layers 0-2, so every token's
            // FFN read low by one expert. Built before the match, both arms push the same face.
            let sh_dev = if let Some(sh) = &lw.shared {
                let sdff = c.shared_dff.max(1) as u32;
                let (gu_w, gu_dm, gu_cr) = face_of(&sh.gateup);
                pack_check(gu_cr, "shared gateup");
                let (dn_w, dn_dm, dn_cr) = face_of(&sh.down);
                pack_check(dn_cr, "shared down");
                Some(ShDev {
                    gu_w,
                    gu_dm,
                    dn_w,
                    dn_dm,
                    sdff,
                    gu_cr,
                    dn_cr,
                })
            } else if lw.experts.is_empty() {
                assert!(
                    c.dff > 0,
                    "gpu(qwen4): layer {li} is neither routed nor shared nor dense-FFN — the chain would serve a zero FFN; refusing"
                );
                let sdff = c.dff as u32;
                let (gu_w, gu_dm, gu_cr) = face_of(&lw.gateup);
                pack_check(gu_cr, "dense ffn gateup");
                let (dn_w, dn_dm, dn_cr) = face_of(&lw.down);
                pack_check(dn_cr, "dense ffn down");
                Some(ShDev {
                    gu_w,
                    gu_dm,
                    dn_w,
                    dn_dm,
                    sdff,
                    gu_cr,
                    dn_cr,
                })
            } else {
                None
            };
            match &lw.dn {
                Some(d) => {
                    n_dn += 1;
                    let dc = c.dn.as_ref().expect(
                        "a layer carries delta-net weights but Config::dn is None — the \
checkpoint disagrees with itself",
                    );
                    let (qkv_w, qkv_dm, qkv_cr) = face_of(&d.qkv);
                    pack_check(qkv_cr, "delta-net qkv");
                    let (z_w, z_dm, z_cr) = face_of(&d.z);
                    pack_check(z_cr, "delta-net z");
                    let (b_w, b_dm, b_cr) = face_of(&d.beta);
                    pack_check(b_cr, "delta-net beta");
                    let (a_w, a_dm, a_cr) = face_of(&d.alpha);
                    pack_check(a_cr, "delta-net alpha");
                    let (out_w, out_dm, out_cr) = face_of(&d.out);
                    // the delta-net output projection is `gemv_actq` — the per-32 chart only,
                    // no superblock face (the same refusal the dense chain asserts)
                    assert!(
                        out_cr.is_chart(),
                        "gpu(qwen4): delta-net out projection on a face gemv_actq cannot read"
                    );
                    dns.push(Some(DnDev {
                        qkv_w,
                        qkv_dm,
                        z_w,
                        z_dm,
                        b_w,
                        b_dm,
                        a_w,
                        a_dm,
                        out_w,
                        out_dm,
                        conv: unsafe { g.up_f32(&d.conv1d) },
                        dtb: unsafe { g.up_f32(&d.dt_bias) },
                        av: unsafe { g.up_f32(&d.a) },
                        ng: unsafe { g.up_f32(&d.norm) },
                        recur: {
                            let h = unsafe { g.up_f32(&vec![0f32; dc.state_len()]) };
                            recur_bufs.push((h, (dc.state_len() * 4) as u64));
                            h
                        },
                        cst: {
                            let h = unsafe { g.up_f32(&vec![0f32; dc.conv_len().max(1)]) };
                            recur_bufs.push((h, (dc.conv_len().max(1) * 4) as u64));
                            h
                        },
                        qkv_cr,
                        z_cr,
                        b_cr,
                        a_cr,
                        out_cr,
                    }));
                    attns.push(None);
                    seg_layers.push(None);
                    shs.push(sh_dev);
                    kv_handles.push((Handle::default(), Handle::default(), Handle::default()));
                    kv_tier_layers.push(None);
                }
                None => {
                    n_att += 1;
                    let (qkv_w, qkv_dm, qkv_cr) = face_of(&lw.qkv);
                    pack_check(qkv_cr, "attention qkv");
                    let (o_w, o_dm, o_cr) = face_of(&lw.o);
                    pack_check(o_cr, "attention o");
                    // ── THE KV TIER (Orca item 579) ──────────────────────────────────────────
                    // `full`: the store planes on the device, no pool — the incumbent, byte for
                    // byte. A share: the SAME planes in HOST memory (the cold tier; the device
                    // reads the misses over PCIe, the dense chain's `DEC_KNOT_HOSTKV` form) and a
                    // compact pool of `pslots` pools per kv-head on the device that `pool_alloc`
                    // keeps over the QSA cut's kept list — the selection floor
                    // (`floor_pslots` = top_k/kpool + 1) is printed, and a pool under it is built
                    // so the kernel's own overflow counter can be the receipt that refuses it.
                    let kpool = c.compress[li] as u32;
                    let geom = match crate::serve::model::kv_tier::resolve(
                        &kv_tier_read,
                        kpool as usize,
                        c.idx_top_k,
                    ) {
                        Some(_) if lw.idx.is_none() || kpool == 0 => panic!(
                            "gpu(qwen4): the KV tier asked for a share on layer {li}, which has no \
QSA selection (indexer {}, compress {kpool}) — the compact pool is served from the cut's kept \
list and has no dense form; refusing",
                            lw.idx.is_some()
                        ),
                        g => g,
                    };
                    let store_on_host = geom.is_some();
                    // the cold store: HOST-VISIBLE storage the device reads over PCIe (the dense
                    // chain's `DEC_KNOT_HOSTKV` form), with TRANSFER_SRC so the two-backends
                    // capture can copy the planes out from under a tier too
                    let host_store = |bytes: usize| unsafe {
                        vk.buffer(
                            bytes.max(4) as u64,
                            BUFFER_USAGE_STORAGE
                                | BUFFER_USAGE_TRANSFER_DST
                                | BUFFER_USAGE_TRANSFER_SRC,
                            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
                        )
                        .unwrap_or_else(|| {
                            panic!("gpu(qwen4): the tier's host store of {bytes} B refused")
                        })
                        .0
                    };
                    let kcq = unsafe {
                        if store_on_host {
                            host_store((kn * tmax) as usize)
                        } else {
                            g.dev((kn * tmax) as usize)
                        }
                    };
                    let sk = unsafe {
                        if store_on_host {
                            host_store((nkv * tmax) as usize * 4)
                        } else {
                            g.dev((nkv * tmax) as usize * 4)
                        }
                    };
                    let vc = unsafe {
                        if store_on_host {
                            host_store((kn * tmax) as usize * 2)
                        } else {
                            g.dev((kn * tmax) as usize * 2)
                        }
                    };
                    let pool = geom.map(|geom| {
                        let nb = tmax.div_ceil(kpool);
                        let (pslots, ppos) = (geom.pslots, geom.ppos);
                        let per_pos = crate::serve::model::kv_tier::plane_bytes_per_position(kn as usize, nkv as usize);
                        eprintln!(
                            "gpu(qwen4): KV tier on layer {li}: the store ({} B/position over {} kv-heads) in HOST memory, \
a compact pool of {pslots} pools ({ppos} positions, {:.2} MiB) on the device; the \
selection floor is {} pools — {}",
                            per_pos,
                            nkv,
                            ppos as f64 * per_pos as f64 / (1u64 << 20) as f64,
                            geom.floor,
                            if geom.admissible {
                                "admissible".to_string()
                            } else {
                                format!(
                                    "BELOW IT by {} pools: pool_alloc's overflow counter nfill[nkv+kvh] will trip and every number from this run is invalid",
                                    geom.floor.saturating_sub(pslots)
                                )
                            }
                        );
                        // 2·nkv words, HOST-VISIBLE: the per-head fill count then the per-head
                        // OVERFLOW count — the hit/miss tally reads them after each submit
                        let (nfill, nfill_map) = unsafe {
                            let (b, m) = vk
                                .buffer(
                                    (nkv as u64) * 2 * 4,
                                    BUFFER_USAGE_STORAGE,
                                    MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
                                )
                                .expect("gpu(qwen4): the pool's fill counter refused");
                            (b, vk.map(m).cast::<u32>())
                        };
                        let (stage, stage_map) = unsafe {
                            let (b, m) = vk
                                .buffer(
                                    (nkv as u64) * 4,
                                    BUFFER_USAGE_TRANSFER_DST,
                                    MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
                                )
                                .expect("gpu(qwen4): the tier's slot readback staging refused");
                            (b, vk.map(m).cast::<u32>())
                        };
                        let slot_of = unsafe { g.up_u32(&vec![u32::MAX; (nkv * nb) as usize]) };
                        let block_at = unsafe { g.up_u32(&vec![u32::MAX; (nkv * pslots) as usize]) };
                        let last_used = unsafe { g.up_u32(&vec![0u32; (nkv * pslots) as usize]) };
                        KvPoolDev {
                            geom,
                            nb,
                            pk: unsafe { g.dev((nkv * ppos * hd) as usize) },
                            pv: unsafe { g.dev((nkv * ppos * hd) as usize * 2) },
                            psk: unsafe { g.dev((nkv * ppos) as usize * 4) },
                            slot_of,
                            block_at,
                            last_used,
                            slot: unsafe { g.dev((nh * nb) as usize * 4) },
                            fills: unsafe { g.dev((nkv * pslots) as usize * 2 * 4) },
                            nfill,
                            nfill_map,
                            stage: (stage, stage_map),
                            cb: unsafe { vk.reusable_command_buffer() },
                        }
                    });
                    if let Some(p) = pool.as_ref() {
                        // the slot map and the fill counter live past the forgotten graph: the
                        // reset between sequences re-seeds them and the tally reads the counter
                        for w in 0..2 * nkv as usize {
                            unsafe { p.nfill_map.add(w).write_volatile(0) };
                        }
                        kv_tier_layers.push(Some(KvTierLayer {
                            geom: p.geom,
                            kpool,
                            nb: p.nb,
                            nkv: nkv as usize,
                            slot_of: p.slot_of,
                            stage: p.stage,
                            cb: p.cb,
                            block_at: p.block_at,
                            last_used: p.last_used,
                            nfill_map: p.nfill_map,
                        }));
                    } else {
                        kv_tier_layers.push(None);
                    }
                    if capture_at
                        .as_ref()
                        .is_some_and(|cap| cap.layers.contains(&li))
                    {
                        // the capture's staging for THIS layer's store planes: host-visible,
                        // mapped, filled by a transfer at the capture position
                        let stage = |bytes: usize| unsafe {
                            vk.buffer(
                                bytes as u64,
                                BUFFER_USAGE_TRANSFER_DST,
                                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
                            )
                            .expect("gpu(qwen4): the capture's staging refused")
                        };
                        let (bk, mk_) = stage((kn * tmax) as usize);
                        let (bsk, msk) = stage((nkv * tmax) as usize * 4);
                        let (bv, mv) = stage((kn * tmax) as usize * 2);
                        kv_capture_dev.push(KvCaptureDev {
                            layer: li,
                            pos: capture_at.as_ref().map_or(0, |c| c.pos),
                            kcq,
                            sk,
                            vc,
                            stage_k: (bk, unsafe { vk.map(mk_) }.cast::<u8>()),
                            stage_sk: (bsk, unsafe { vk.map(msk) }.cast::<f32>()),
                            stage_v: (bv, unsafe { vk.map(mv) }.cast::<u8>()),
                            taken: None,
                        });
                    }
                    kv_handles.push((kcq, sk, vc));
                    // ── THE QSA INDEXER's device faces ── the selection the CPU runs as
                    // `qsa_select` runs HERE, on the device: the raw-key plane appends one
                    // `index_k_proj` row per position, each pool's pooled key builds once at its
                    // completion (`idx_pool_build`), and the per-token scorer cuts the kept
                    // pools the sparse flash folds (`idx_score_topk`, then flash at
                    // `blk = kpool`). The indexer projections read the SAME quantised mix
                    // streams the qkv gemv does, so their charts join the uniform-pack assert.
                    let kpool = c.compress[li] as u32;
                    let has_idx = lw.idx.is_some() && kpool > 0;
                    if std::env::var("SERVEFOLD_GPU_DEBUG")
                        .map(|v| v != "0")
                        .unwrap_or(false)
                    {
                        eprintln!(
                            "[gpudbg] L{li}: qkv face {}x{} attn_gate {} proj_m {qkv_m_proj} (post-split {qkv_m}) | qkv: {} | o: {}",
                            lw.qkv.m,
                            lw.qkv.k,
                            c.attn_gate,
                            dbg_face(&lw.qkv),
                            dbg_face(&lw.o)
                        );
                    }
                    let (
                        iq_w,
                        iq_dm,
                        iq_cr,
                        ik_w,
                        ik_dm,
                        ik_cr,
                        iqn,
                        ikn,
                        iplane,
                        ikraw,
                        iq,
                        ipooled,
                        iscores,
                        ikept,
                        inkept,
                        idxd,
                        nq,
                        nb,
                    ) = if let Some(ixw) = lw.idx.as_ref().filter(|_| has_idx) {
                        assert!(
                            kpool > 1
                                && c.idx_top_k > 0
                                && c.idx_top_k.is_multiple_of(kpool as usize),
                            "gpu(qwen4): QSA needs a compress ratio above 1 that divides \
indexer_top_k, got {kpool} and {} — the same refusal `qsa_select` makes",
                            c.idx_top_k
                        );
                        let idxd = ixw.k_norm.len() as u32;
                        let nq = c.idx_heads as u32 * idxd;
                        let nb = tmax.div_ceil(kpool);
                        let (iq_w, iq_dm, iq_cr) = face_of(&ixw.q);
                        pack_check(iq_cr, "indexer q");
                        let (ik_w, ik_dm, ik_cr) = face_of(&ixw.k);
                        pack_check(ik_cr, "indexer k");
                        (
                            iq_w,
                            iq_dm,
                            iq_cr,
                            ik_w,
                            ik_dm,
                            ik_cr,
                            unsafe { g.up_f32(&ixw.q_norm) },
                            unsafe { g.up_f32(&ixw.k_norm) },
                            unsafe { g.dev(tmax as usize * idxd as usize * 4) },
                            unsafe { g.dev(idxd as usize * 4) },
                            unsafe { g.dev(nq as usize * 4) },
                            unsafe { g.dev(nb as usize * idxd as usize * 4) },
                            unsafe { g.dev(nb as usize * 4) },
                            unsafe { g.dev(nh as usize * nb as usize * 4) },
                            unsafe { g.dev(nh as usize * 4) },
                            idxd,
                            nq,
                            nb,
                        )
                    } else {
                        (
                            Handle::default(),
                            Handle::default(),
                            Carrier::Q8,
                            Handle::default(),
                            Handle::default(),
                            Carrier::Q8,
                            Handle::default(),
                            Handle::default(),
                            Handle::default(),
                            Handle::default(),
                            Handle::default(),
                            Handle::default(),
                            Handle::default(),
                            Handle::default(),
                            Handle::default(),
                            0,
                            0,
                            0,
                        )
                    };
                    attns.push(Some(AttnDev {
                        qkv_w,
                        qkv_dm,
                        qkv_cr,
                        o_w,
                        o_dm,
                        o_cr,
                        qg: lw.q_norm.as_ref().map(|v| unsafe { g.up_f32(v) }),
                        kg: lw.k_norm.as_ref().map(|v| unsafe { g.up_f32(v) }),
                        qg_n: lw.q_norm.as_ref().map_or(0, |v| v.len()),
                        kg_n: lw.k_norm.as_ref().map_or(0, |v| v.len()),
                        kcq,
                        sk,
                        vc,
                        pool,
                        iq_w,
                        iq_dm,
                        iq_cr,
                        ik_w,
                        ik_dm,
                        ik_cr,
                        iqn,
                        ikn,
                        iplane,
                        ikraw,
                        iq,
                        ipooled,
                        iscores,
                        ikept,
                        inkept,
                        idxd,
                        kpool,
                        nq,
                        nb,
                        has_idx,
                    }));
                    seg_layers.push(has_idx.then_some(SegLayer {
                        kcq,
                        sk,
                        vc,
                        ikraw,
                        iplane,
                        iq,
                        ipooled,
                        iscores,
                        ikept,
                        inkept,
                        idxd,
                        kpool,
                        nq,
                        nb,
                    }));
                    if has_idx {
                        idx_view = Some(IdxDevView {
                            iscores,
                            ikept,
                            inkept,
                            pairf: Handle::default(),
                            pairu: Handle::default(),
                            nh,
                            nb,
                            kpool,
                            top_pools: c.idx_top_k as u32 / kpool,
                        });
                    }
                    dns.push(None);
                    shs.push(sh_dev);
                }
            }
        }
        let dpw = mix_pack.unwrap_or_else(|| Carrier::Q8.pack()) / 4;

        // ── the lm head ────────────────────────────────────────────────────────────────────────
        let lm_p = model
            .lm
            .as_ref()
            .filter(|lm| !lm.words.is_empty() || !lm.rowh.is_empty() || !lm.rown.is_empty());
        let Some((lm_w, lm_dm)) = lm_p.map(|lm| {
            let (w, d, _cr) = face_of(lm);
            (w, d)
        }) else {
            eprintln!(
                "gpu(qwen4): no lm_head face — a tied-embedding checkpoint has no device head \
here (the head mixer output has no row-gather form), refusing."
            );
            return None;
        };
        eprintln!(
            "gpu(qwen4): weights uploaded — {:.2} GB on the device face ({} attention, {} \
delta-net layers; charts built from the served faces at pack {})",
            g.alloc.get() as f64 / 1e9,
            n_att,
            n_dn,
            mix_pack.unwrap_or_else(|| Carrier::Q8.pack()),
        );

        // ── scratch ────────────────────────────────────────────────────────────────────────────
        // the attn qkv gemv runs fold=true under the output gate (no stage-2): `qkv` holds its
        // split-K partial rows and `attn_qgate_split` — the projection's ONE consumer —
        // finalises them, ascending row order; without the gate the consumers are several
        // (the norms, the rope, flash) and the gemv keeps its stage-2 reduce
        let s_qkv = segs(qkv_m_proj, hidden_u.max(32) / 32);
        let qkv = unsafe { g.dev(qkv_m_proj as usize * s_qkv as usize * 4) };
        let qkv_split = c.attn_gate.then(|| unsafe { g.dev(qkv_m as usize * 4) });
        let attn_gatebuf = c.attn_gate.then(|| unsafe { g.dev(qn as usize * 4) });
        let qkv_live = qkv_split.unwrap_or(qkv);
        let att = unsafe { g.dev(qn as usize * 4) };
        let psh_cap = envu("DEC_FLASH_SHARED_CAP", 48 * 1024);
        let nblocks = tmax.div_ceil(64);
        let need = (tmax * 4).div_ceil(psh_cap);
        let nsplit = envu("DEC_FLASHSPLIT", (tmax / 64).clamp(8, 32).max(need))
            .min(nblocks.saturating_sub(1))
            .max(1);
        let part_o = unsafe { g.dev(nh as usize * nsplit as usize * hd as usize * 4) };
        let part_m = unsafe { g.dev(nh as usize * nsplit as usize * 4) };
        let part_l = unsafe { g.dev(nh as usize * nsplit as usize * 4) };
        let dnc = c.dn;
        let (dn_cd, dn_vd, _dn_kd, dn_nv) =
            dnc.as_ref().map_or((0usize, 0usize, 0usize, 0usize), |x| {
                (x.conv_dim(), x.value_dim(), x.key_dim(), x.n_v_heads)
            });
        // the four projections run fold=true (no stage-2): their scratch rows hold the gemvs'
        // split-K partial rows — `segs()`-many per projection, the SAME expression the gemv
        // derives its grid from, because the consumers' fold loops read exactly that many rows
        let dn_span = hidden_u.max(32) / 32;
        let (dn_s_qkv, dn_s_z, dn_s_ba) = (
            segs(dn_cd.max(1) as u32, dn_span),
            segs(dn_vd.max(1) as u32, dn_span),
            segs(dn_nv.max(1) as u32, dn_span),
        );
        let dny = (n_dn > 0).then(|| unsafe { g.dev(dn_cd.max(1) * dn_s_qkv as usize * 4) });
        let dnz = (n_dn > 0).then(|| unsafe { g.dev(dn_vd.max(1) * dn_s_z as usize * 4) });
        let dno = (n_dn > 0).then(|| unsafe { g.dev(dn_vd.max(1) * 4) });
        let dnb = (n_dn > 0).then(|| unsafe { g.dev(dn_nv.max(1) * dn_s_ba as usize * 4) });
        let dngv = (n_dn > 0).then(|| unsafe { g.dev(dn_nv.max(1) * dn_s_ba as usize * 4) });
        // the FFN silu scratch: the widest silu input the chain quantises (the shared expert's
        // shared_dff, and a dense-FFN layer's dff — qwen4 has no dense FFN, dff is 0 there)
        let silu_k = c.dff.max(c.shared_dff).max(1);
        // the shared gate/up gemv runs fold=true (no stage-2): `gu` holds its split-K partial
        // rows and `silu_mul_q` finalises them — the same `segs` expression `make_gemv` derives
        // its grid from; segs shrinks as m grows, so the widest shape sizes the buffer
        let s_gu_max = segs((2 * silu_k) as u32, hidden_u.max(32) / 32);
        let gu = unsafe { g.dev(2 * silu_k * s_gu_max as usize * 4) };
        let xq = unsafe { g.dev((silu_k / 4).max(1) * 4) };
        let xs = unsafe { g.dev((silu_k / 32).max(1) * 4) };
        let sxb = unsafe { g.dev((silu_k / 32).max(1) * 4) };
        // the FFN segment's output row (the shared down, fold=false → the stage-2 reduce leaves
        // ONE row) and the mixer's `o` — both copied to the readback window, so both carry
        // TRANSFER_SRC.
        let dsh = unsafe {
            vk.buffer(
                (hidden_u as u64) * 4,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST,
                MEMORY_DEVICE_LOCAL,
            )
            .expect("gpu(qwen4): dsh buffer refused")
            .0
        };
        // The mixer o-projection's split-K PARTIAL rows per layer (what the `o` buffer holds),
        // kept separate from the readback's rows since the seam-floor change: the partials
        // reduce ON DEVICE (`o_seg_reduce` below, the chain's own F32 stage-2 reduce in
        // ascending segment order), so the mixer's readback carries ONE reduced row (8 KiB),
        // not the 8 partial rows (64 KiB) the host used to sum in f64 — the assignment's
        // seam-menu case "a read-back whose bytes are only mixed back in by a host linear
        // combination the device could do". The arithmetic moves from the host's f64 row sum
        // to the device's f32 sum (~1e-7 relative apart, under the int8 quantisation's ~0.8%
        // step); the accuracy line carries it, the hash is re-proven on the fixture walk.
        let o_parts: Vec<u32> = model
            .layers
            .iter()
            .enumerate()
            .map(|(li, _)| {
                if dns[li].is_some() {
                    segs(hidden_u, dn_vd as u32 / 32)
                } else {
                    segs(hidden_u, qn / 32)
                }
            })
            .collect();
        let o_rows_max = o_parts.iter().copied().max().unwrap_or(1).max(1);
        let mixer_rows: Vec<u32> = vec![1u32; model.layers.len()];
        let o = unsafe {
            vk.buffer(
                (o_rows_max as u64) * (hidden_u as u64) * 4,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST,
                MEMORY_DEVICE_LOCAL,
            )
            .expect("gpu(qwen4): o buffer refused")
            .0
        };
        // the ONE reduced mixer row the readback carries (the partials never leave the device)
        let o_sum = unsafe {
            vk.buffer(
                hidden_u as u64 * 4,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC,
                MEMORY_DEVICE_LOCAL,
            )
            .expect("gpu(qwen4): o_sum buffer refused")
            .0
        };
        let logits_buf = unsafe {
            vk.buffer(
                vocab as u64 * 4,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC,
                MEMORY_DEVICE_LOCAL,
            )
            .expect("gpu(qwen4): logits buffer refused")
            .0
        };
        let (params, params_map) = unsafe {
            let (params, params_mem) = vk
                .buffer(
                    8,
                    BUFFER_USAGE_STORAGE,
                    MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
                )
                .expect("gpu(qwen4): params buffer refused");
            let map = vk.map(params_mem).cast::<u32>();
            (params, map)
        };
        // the mix windows: host-written, device-read. Sized for the WORST pack (Q4 → hidden/4
        // words) so the allocation does not depend on the carrier read above.
        let mix_w = unsafe { mapped_input(&vk, hidden) };
        let mix_sum = unsafe { mapped_input(&vk, hidden) };
        let mix_scale = unsafe { mapped_input(&vk, hidden) };
        // the split-K stage-2 scratch: partials and the ones operand, sized from every fold=false
        // gemv the chain records
        let mut max_part = 4usize;
        let mut max_ones = 4usize;
        {
            let mut part_for = |m: u32, k: u32| {
                let s = segs(m, k / 32) as usize;
                max_part = max_part.max(s * m as usize);
                max_ones = max_ones.max(s);
            };
            for li in 0..model.layers.len() {
                if let Some(_d) = &dns[li] {
                    part_for(dn_cd.max(1) as u32, hidden_u.max(32));
                    part_for(dn_vd.max(1) as u32, hidden_u.max(32));
                    part_for(dn_nv.max(1) as u32, hidden_u.max(32));
                } else {
                    part_for(qkv_m_proj, hidden_u.max(32));
                    // the indexer's two projections split-K off the same streams on an
                    // indexer layer
                    if let Some(a) = attns[li].as_ref() {
                        if a.has_idx {
                            part_for(a.idxd.max(1), hidden_u.max(32));
                            part_for(a.nq.max(1), hidden_u.max(32));
                        }
                    }
                }
                if let Some(sh) = &shs[li] {
                    part_for(2 * sh.sdff, hidden_u.max(32));
                    part_for(hidden_u.max(1), sh.sdff.max(32));
                }
            }
            part_for(vocab as u32, hidden_u.max(32));
        }
        let partials = unsafe { g.dev(max_part * 4) };
        let ones = unsafe { g.up_f32(&vec![1f32; max_ones]) };
        // the QSA cut's fold handoff: the per-lane (best, index) pairs cross from the scan to
        // lane 0's fold through GLOBAL scratch, not a shared array — this driver loses shared
        // loads that cross lanes after a barrier inside nested control flow (MEASURED
        // 2026-12-09, the pos-7 isolation run), while the same-shaped global loads are proven
        // by the strike's visibility to the next pass's scan. One chain-level pair of
        // 64-word buffers: the cut dispatches sequentially (queue barrier between segments),
        // so the layers never race for it.
        let idx_pairf = unsafe { g.dev(64 * 4) };
        let idx_pairu = unsafe { g.dev(65 * 4) };
        if let Some(v) = idx_view.as_mut() {
            v.pairf = idx_pairf;
            v.pairu = idx_pairu;
        }
        // the device argmax pair, unchanged from the dense chain
        let amaxp = unsafe { g.dev(2 * AMAX_P as usize * 4) };
        let amax_out = unsafe { g.dev(8) };

        // ── the readback window ────────────────────────────────────────────────────────────────
        // `[vocab logits | argmax | mixer rows (o_rows_max · hidden) | one FFN row]`, HOST_CACHED
        // first (the dense chain's two-step preference), plain coherent as the fallback.
        let off_o = vocab + 1;
        let off_d = off_o + o_rows_max as usize * hidden;
        // the two-backends capture's window (Orca item 579): the query rows, the pre-gate
        // attention readout and the gate, `qn` each — filled by the capture layer's capture twin
        let off_cap_q = off_d + hidden;
        let off_cap_att = off_cap_q + qn as usize;
        let off_cap_gate = off_cap_att + qn as usize;
        let rbytes = ((off_cap_gate + qn as usize) as u64) * 4;
        let (rb_buf, rb_mem) = {
            let cached = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT | MEMORY_HOST_CACHED;
            let plain = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT;
            match unsafe { vk.buffer(rbytes, BUFFER_USAGE_TRANSFER_DST, cached) } {
                Some((b, mm)) => (b, mm),
                None => unsafe {
                    vk.buffer(rbytes, BUFFER_USAGE_TRANSFER_DST, plain)
                        .expect("gpu(qwen4): readback window refused")
                },
            }
        };
        let rb = unsafe { vk.map(rb_mem).cast::<f32>() };
        let logits_map = rb;
        // never read on this chain (`step` is the dense chain's entry; advance_h hands no hidden
        // back for `Gpu4`, exactly as it does for the CPU qwen4 state)
        let (hidden_map, argmax_map) = unsafe { (rb.add(vocab), rb.add(vocab).cast::<u32>()) };

        // ── the segments ───────────────────────────────────────────────────────────────────────
        // Every node list records into its OWN command buffer, replayed per step; the host seam
        // runs between submits. The nodes are kept alive by `forget` — the recorded cbs hold
        // their descriptor sets (the dense chain's convention).
        let mut n_disp = 0u32;
        let mut all_nodes: Vec<Node> = Vec::new();
        // The indexer split is recorded only behind the debug flag; the served chain records
        // each segment whole. Read once per build — the per-step read in `step_qwen4` governs
        // which brackets fire, this one which command buffers exist.
        let dbgrec = std::env::var("SERVEFOLD_GPU_DEBUG")
            .map(|v| v != "0")
            .unwrap_or(false);
        let record_seg = |nodes: &[Node], reads: &[(Handle, u64, u64)]| -> (CommandBuffer, u32) {
            let cb = unsafe { vk.command_buffer() };
            unsafe {
                vk.begin(cb);
                let mut n = 0u32;
                for node in nodes {
                    n += match node {
                        Node::Step(s) => rec_step(&vk, cb, s),
                        Node::Gemv(gm) => rec_gemv(&vk, cb, gm),
                    };
                }
                if !reads.is_empty() {
                    vk.barrier(
                        cb,
                        STAGE_COMPUTE,
                        STAGE_TRANSFER,
                        ACCESS_SHADER_WRITE,
                        ACCESS_TRANSFER_READ,
                    );
                    for (src, dst_off, bytes) in reads {
                        let r = BufferCopy {
                            src_offset: 0,
                            dst_offset: *dst_off,
                            size: *bytes,
                        };
                        (vk.copy_buffer)(cb, *src, rb_buf, 1, &r);
                    }
                    vk.barrier(
                        cb,
                        STAGE_TRANSFER,
                        STAGE_HOST,
                        ACCESS_TRANSFER_WRITE,
                        ACCESS_HOST_READ,
                    );
                }
                check((vk.end_cb)(cb), "vkEndCommandBuffer");
                (cb, n)
            }
        };

        let mut mixer_segs: Vec<QSeg> = Vec::with_capacity(model.layers.len());
        let mut ffn_segs: Vec<Option<QSeg>> = Vec::with_capacity(model.layers.len());
        for li in 0..model.layers.len() {
            // ── the MIXER segment ──────────────────────────────────────────────────────────────
            let mut nodes: Vec<Node> = Vec::new();
            // the indexer's node-range marks, set by the attention arm when it records one
            let mut marks = None::<(usize, usize, usize, usize)>;
            // the attention readout's node boundary (item 579's capture twin), attention arm only
            let mut i_after_combine = None::<usize>;
            if let Some(d) = dns[li].as_ref() {
                let dc = dnc.as_ref().expect("recurrent layer without Config::dn");
                let (hdv, hk, hv) = (dc.head_dim as u32, dc.n_k_heads as u32, dc.n_v_heads as u32);
                let (kd, vd, cd) = (
                    dc.key_dim() as u32,
                    dc.value_dim() as u32,
                    dc.conv_dim() as u32,
                );
                // the fold segs: the SAME expression `make_gemv` derives its split-K grid from,
                // so the consumers' fold loops read exactly the rows the gemv wrote
                let (s_qkv, s_z, s_ba) = (
                    segs(cd, hidden_u / 32),
                    segs(vd, hidden_u / 32),
                    segs(hv, hidden_u / 32),
                );
                let (dny, dnz, dno, dnb, dngv) = (
                    dny.expect("recurrent scratch"),
                    dnz.expect("recurrent scratch"),
                    dno.expect("recurrent scratch"),
                    dnb.expect("recurrent scratch"),
                    dngv.expect("recurrent scratch"),
                );
                // 1-4. the four projections off the host-quantised mix streams — fold=true: the
                // split-K partial rows land in the scratch and the consumers below (conv_silu,
                // gk, gate_norm) finalise them; there is no stage-2 reduce dispatch any more
                for (cr, w, dm, out, mm) in [
                    (d.qkv_cr, d.qkv_w, d.qkv_dm, dny, cd),
                    (d.z_cr, d.z_w, d.z_dm, dnz, vd),
                    (d.b_cr, d.b_w, d.b_dm, dnb, hv),
                    (d.a_cr, d.a_w, d.a_dm, dngv, hv),
                ] {
                    nodes.push(Node::Gemv(unsafe {
                        make_gemv(
                            &g,
                            cr,
                            w,
                            dm,
                            mix_w.0,
                            (mix_sum.0, mix_scale.0),
                            out,
                            partials,
                            ones,
                            mm,
                            hidden_u,
                            true,
                            false,
                            false,
                        )
                    }));
                }
                // 5. the causal depthwise conv + SiLU, and the conv history's shift
                nodes.push(Node::Step(unsafe {
                    make_step_named(
                        &g,
                        &deltanet_conv_silu_fold_bytes(cd, dc.d_conv as u32, s_qkv),
                        &[dny, d.conv, d.cst, dny],
                        cd.div_ceil(64),
                        1,
                        "dn_conv_silu",
                    )
                }));
                // 6. L2 per q head and per k head, in place inside the fused `dny`
                for off in [0u32, kd] {
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &deltanet_l2_heads_bytes(hk, hdv, c.eps, off),
                            &[dny],
                            hk,
                            1,
                            "dn_l2_heads",
                        )
                    }));
                }
                // 7. sigmoid(beta) and softplus(alpha + dt_bias)*a, in place
                nodes.push(Node::Step(unsafe {
                    make_step_named(
                        &g,
                        &deltanet_gk_fold_bytes(hv, s_ba),
                        &[dnb, dngv, d.dtb, d.av],
                        hv,
                        1,
                        "dn_gk",
                    )
                }));
                // 8. the delta rule
                nodes.push(Node::Step(unsafe {
                    make_step_named(
                        &g,
                        &deltanet_rule_rb_bytes(hdv, hv, hk, (0, kd, 2 * kd)),
                        &[d.recur, dny, dny, dny, dngv, dnb, dno],
                        deltanet_rule_row_blocks(hdv),
                        hv,
                        "dn_rule",
                    )
                }));
                // 9. RMSNorm(o) * gain * gate(z), per v-head — the config's `gate_sigmoid` fork
                //    (qwen4exp: sigmoid; qwen35's GDN: silu), the CPU `deltanet_gated_norm`'s own
                //    fork, so the readout cannot drift from the reference at this point
                nodes.push(Node::Step(unsafe {
                    make_step_named(
                        &g,
                        &deltanet_gate_norm_fold_bytes(hdv, hv, c.eps, dc.gate_sigmoid, s_z),
                        &[dno, dnz, d.ng],
                        hv,
                        1,
                        "dn_gate_norm",
                    )
                }));
                // 10. the output projection, quantising the gated readout on the way in; its
                //     split-K partials land in `o`
                nodes.push(Node::Gemv(unsafe {
                    make_actq_gemv(
                        &g,
                        d.out_cr,
                        d.out_w,
                        d.out_dm,
                        dno,
                        o,
                        hidden_u,
                        vd,
                        ActQ::Copy,
                        None,
                        false,
                    )
                }));
                // 11. the partials reduce ON DEVICE — [`make_gemv`]'s own stage-2 form
                //     (`gemv_bytes(m, s, Carrier::F32)` over [partials, ones, y], ascending
                //     segment order), so the mixer's readback is one reduced row and the
                //     host's f64 row sum is gone (the seam-floor change; the accuracy line
                //     carries the f32-sum arithmetic)
                let s_o = segs(hidden_u, vd / 32);
                nodes.push(Node::Step(unsafe {
                    make_step_named(
                        &g,
                        &gemv_bytes(hidden_u, s_o, local_wg(), 1, Carrier::F32),
                        &[o, ones, o_sum],
                        hidden_u.div_ceil(local_wg()),
                        1,
                        "o_seg_reduce",
                    )
                }));
            } else {
                let a = attns[li]
                    .as_ref()
                    .expect("layer is neither attention nor delta-net");
                // 1. the fused qkv off the host-quantised mix streams — fold=true under the
                //    output gate: the qgate split below is the ONE kernel that reads the
                //    projection, so its split-K partial rows are finalised there in the F32
                //    reduce's own ascending order (the dense chain's own `fused_rope_kv_fold`
                //    precedent, the dn projections' fold). Without the gate the consumers are
                //    several and the stage-2 reduce stays
                let gated = qkv_split.is_some() && attn_gatebuf.is_some();
                nodes.push(Node::Gemv(unsafe {
                    make_gemv(
                        &g,
                        a.qkv_cr,
                        a.qkv_w,
                        a.qkv_dm,
                        mix_w.0,
                        (mix_sum.0, mix_scale.0),
                        qkv,
                        partials,
                        ones,
                        qkv_m_proj,
                        hidden_u,
                        gated,
                        false,
                        false,
                    )
                }));
                // 2. de-interleave the gated q projection — everything below addresses
                //    `qkv_live`, the plain [q | k | v]
                if let (Some(split), Some(gbuf)) = (qkv_split, attn_gatebuf) {
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &attn_qgate_split_fold_bytes(
                                nh,
                                nkv,
                                hd,
                                if gated { s_qkv } else { 1 },
                            ),
                            &[qkv, split, gbuf],
                            qkv_m.div_ceil(256),
                            1,
                            "attn_qgate_split",
                        )
                    }));
                }
                // 3. the QK norms, shape-detected exactly as the dense chain detects them
                if let Some(qg) = a.qg.filter(|_| !noqk) {
                    let (heads, width) = span_of(a.qg_n, nh, hd, "q_norm");
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &qk_norm_bytes(heads, width, c.eps, 0),
                            &[qkv_live, qg],
                            heads,
                            1,
                            "qk_norm",
                        )
                    }));
                }
                if let Some(kg) = a.kg.filter(|_| !noqk) {
                    let (heads, width) = span_of(a.kg_n, nkv, hd, "k_norm");
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &qk_norm_bytes(heads, width, c.eps, qn),
                            &[qkv_live, kg],
                            heads,
                            1,
                            "qk_norm",
                        )
                    }));
                }
                // 4. rope + the KV append at the step's position (read out of `params`)
                if !norope {
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &fused_rope_kv_bytes(nh, nkv, hd, tmax, c.theta, 0, rope_dims, false),
                            &[qkv_live, a.kcq, a.vc, params, a.sk],
                            nh + nkv,
                            1,
                            "fused_rope_kv",
                        )
                    }));
                }
                // 4b. THE QSA INDEXER — the selection on the device. The raw key lands in the
                // plane at pos FIRST (the pool completing on this token must include it — the
                // reference writes the ubatch's keys into the indexer cache before pooling),
                // then the q projection, the completed pools' pooled keys, and the cut. The
                // pooled-key rows and the kept list persist across steps; only their writers
                // run per token. A layer without the indexer (or compress 0) records none of
                // this and flashes dense — the CPU's own selection gate.
                if a.has_idx {
                    let b_proj = nodes.len();
                    nodes.push(Node::Gemv(unsafe {
                        make_gemv(
                            &g,
                            a.ik_cr,
                            a.ik_w,
                            a.ik_dm,
                            mix_w.0,
                            (mix_sum.0, mix_scale.0),
                            a.ikraw,
                            partials,
                            ones,
                            a.idxd,
                            hidden_u,
                            false,
                            false,
                            false,
                        )
                    }));
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &apeiron::gpu::nn::idx_key_append_bytes(a.idxd),
                            &[a.iplane, a.ikraw, params],
                            a.idxd.div_ceil(64).max(1),
                            1,
                            "idx_key_append",
                        )
                    }));
                    nodes.push(Node::Gemv(unsafe {
                        make_gemv(
                            &g,
                            a.iq_cr,
                            a.iq_w,
                            a.iq_dm,
                            mix_w.0,
                            (mix_sum.0, mix_scale.0),
                            a.iq,
                            partials,
                            ones,
                            a.nq,
                            hidden_u,
                            false,
                            false,
                            false,
                        )
                    }));
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &apeiron::gpu::nn::idx_pool_build_bytes(
                                a.idxd, a.kpool, c.eps, rope_dims, c.theta,
                            ),
                            &[a.iplane, a.ikn, a.ipooled, params],
                            a.nb,
                            1,
                            "idx_pool_build",
                        )
                    }));
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &apeiron::gpu::nn::idx_q_prepare_bytes(
                                c.idx_heads as u32,
                                a.idxd,
                                c.eps,
                                rope_dims,
                                c.theta,
                            ),
                            &[a.iq, a.iqn, params],
                            1,
                            1,
                            "idx_q_prepare",
                        )
                    }));
                    let b_score = nodes.len();
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &apeiron::gpu::nn::idx_score_bytes(c.idx_heads as u32, a.idxd, a.kpool),
                            &[a.iq, a.ipooled, params, a.iscores],
                            apeiron::gpu::nn::idx_score_groups(a.nb.max(1)),
                            1,
                            "idx_score",
                        )
                    }));
                    let b_cut = nodes.len();
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &apeiron::gpu::nn::idx_pair_scan_bytes(
                                nh,
                                a.nb,
                                c.idx_top_k as u32 / a.kpool,
                                a.kpool,
                            ),
                            &[a.iscores, params, a.ikept, a.inkept, idx_pairf, idx_pairu],
                            1,
                            1,
                            "idx_pair_scan",
                        )
                    }));
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &apeiron::gpu::nn::idx_pair_fold_bytes(
                                nh,
                                a.nb,
                                c.idx_top_k as u32 / a.kpool,
                                a.kpool,
                            ),
                            &[a.iscores, params, a.ikept, a.inkept, idx_pairf, idx_pairu],
                            1,
                            1,
                            "idx_pair_fold",
                        )
                    }));
                    marks = Some((b_proj, b_score, b_cut, nodes.len()));
                }
                // 4c. THE RESIDENCY (Orca item 579): under a KV tier the kept list the cut just
                //     wrote is decided HERE, on the device — `pool_alloc`, the device twin of
                //     `model::kvpool::KvPool::plan` (LRU over the pool's slots, the unsealed pool
                //     invalidated so it re-fills, the misses emitted as (block, slot) pairs,
                //     `nfill[nkv + kvh]` the overflow counter) — and only the misses cross the
                //     link: `pool_fill` copies them store → pool, a byte copy in each plane's own
                //     layout. Every kernel is apeiron's; the dense chain's own order
                //     (theta_select → pool_alloc → pool_fill → the compact flash).
                if let Some(p) = a.pool.as_ref() {
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &pool_alloc_bytes(
                                nh,
                                nkv,
                                p.nb,
                                p.nb,
                                p.geom.pslots,
                                p.geom.pslots,
                                p.geom.kpool,
                            ),
                            &[
                                a.ikept,
                                a.inkept,
                                p.slot_of,
                                p.block_at,
                                p.last_used,
                                p.slot,
                                p.fills,
                                p.nfill,
                                params,
                            ],
                            nkv,
                            1,
                            "pool_alloc",
                        )
                    }));
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &pool_fill_bytes(
                                nkv,
                                hd,
                                tmax,
                                p.geom.kpool,
                                p.geom.pslots,
                                p.geom.pslots,
                            ),
                            &[a.kcq, a.vc, a.sk, p.fills, p.pk, p.pv, p.psk, p.nfill],
                            pool_fill_groups(nkv),
                            1,
                            "pool_fill",
                        )
                    }));
                }
                // 5. flash over the window — DENSE, or over the kept POOLS the indexer cut
                //    (the knot form at blk = kpool: `kept` entries are pool ids, the tail block
                //    is partial and masked by `s < len` inside the kernel). The selection
                //    REPLACES the causal mask, exactly the CPU `attn_step`'s walk of `sel`.
                //    Under the tier (item 579) the flash is the COMPACT form: every plane it
                //    fetches is the pool's (row pitch `ppos = pslots·kpool`), the slot table on
                //    binding 10 says which pool row each kept entry lives in, and `nb_list` keeps
                //    the SELECTOR's stride. `v8` is false: int8 V has no compact form in apeiron
                //    the pinned tag (v0.4.2, as v0.4.1), so the tier carries f16 V.
                let (flash_blk, knot, nb_list) = if a.has_idx {
                    (a.kpool, true, a.nb)
                } else {
                    (64, false, 0)
                };
                nodes.push(Node::Step(unsafe {
                    make_step_named(
                        &g,
                        // the split-K flash (Orca item 633): at v0.4.1 a lane of a later-scheduled
                        // warp could read the slice max out of red[0] after lane 0 had stored its
                        // pass-2 partial sum there — the serving chain's attention output moved by
                        // 20-50 % of the row scale between two identical runs from the first
                        // 33-key slice on; apeiron PR 89's one workgroup barrier after that read
                        // closes it (the pinned rev carries it; the values are the staged form's)
                        &match a.pool.as_ref() {
                            Some(p) => flash_partial_bytes(
                                nh,
                                nkv,
                                hd,
                                p.geom.ppos,
                                scale,
                                nsplit,
                                flash_blk,
                                true,
                                true,
                                false,
                                nb_list,
                            ),
                            None => flash_partial_bytes(
                                nh, nkv, hd, tmax, scale, nsplit, flash_blk, knot, false, false,
                                nb_list,
                            ),
                        },
                        &match a.pool.as_ref() {
                            // compact adds 10=slot after the knot's 8=kept 9=nkept (sparse.rs)
                            Some(p) => vec![
                                qkv_live, p.pk, p.pv, part_o, part_m, part_l, params, p.psk,
                                a.ikept, a.inkept, p.slot,
                            ],
                            None if knot => vec![
                                qkv_live, a.kcq, a.vc, part_o, part_m, part_l, params, a.sk,
                                a.ikept, a.inkept,
                            ],
                            None => {
                                vec![qkv_live, a.kcq, a.vc, part_o, part_m, part_l, params, a.sk]
                            }
                        },
                        nh * nsplit,
                        1,
                        "flash_partial",
                    )
                }));
                // 6. the split-K merge, the output gate, then the o projection — `gemv_actq`
                //    quantises `att` on the way in and leaves its split-K partials in `o`
                nodes.push(Node::Step(unsafe {
                    make_step_named(
                        &g,
                        &flash_combine_bytes(nh, hd, nsplit),
                        &[part_o, part_m, part_l, att],
                        nh * hd,
                        1,
                        "flash_combine",
                    )
                }));
                // the two-backends capture (item 579) copies the readout out HERE: after the
                // combine, before the output gate multiplies it in place
                i_after_combine = Some(nodes.len());
                if let Some(gbuf) = attn_gatebuf.filter(|_| !no_attn_gate) {
                    nodes.push(Node::Step(unsafe {
                        make_step_named(
                            &g,
                            &attn_gate_apply_bytes(qn),
                            &[att, gbuf],
                            qn.div_ceil(256),
                            1,
                            "attn_gate_apply",
                        )
                    }));
                }
                nodes.push(Node::Gemv(unsafe {
                    make_actq_gemv(
                        &g,
                        a.o_cr,
                        a.o_w,
                        a.o_dm,
                        att,
                        o,
                        hidden_u,
                        qn,
                        ActQ::Copy,
                        None,
                        false,
                    )
                }));
                // the same on-device reduce of the o-projection partials as the delta-net arm
                // above (the seam-floor change): one reduced row crosses the seam, not the 8
                // partial rows the host used to sum in f64
                let s_o = segs(hidden_u, qn / 32);
                nodes.push(Node::Step(unsafe {
                    make_step_named(
                        &g,
                        &gemv_bytes(hidden_u, s_o, local_wg(), 1, Carrier::F32),
                        &[o, ones, o_sum],
                        hidden_u.div_ceil(local_wg()),
                        1,
                        "o_seg_reduce",
                    )
                }));
            }
            // the mixer's readback: the ONE reduced o row into the readback window (the
            // partials stay on the device — the seam-floor change)
            let reads = vec![(
                o_sum,
                (off_o as u64) * 4,
                mixer_rows[li] as u64 * hidden as u64 * 4,
            )];
            // Behind the flag the mixer is recorded into FIVE command buffers at the indexer
            // boundaries — `[pre | indexer projections | score gemv | top-k cut]` with the
            // post-indexer half (the flash .. the o projection) plus the readback in `cb` — so
            // `step_qwen4` can time the indexer's score gemv and its top-k cut each in their
            // own submit. Same dispatches, same order, same barriers: only the timing windows
            // differ.
            let (seg, n) = match (dbgrec, marks) {
                (true, Some((bp, bs, bc, be))) => {
                    let (cb_pre, n0) = record_seg(&nodes[..bp], &[]);
                    let (cb_iproj, n1) = record_seg(&nodes[bp..bs], &[]);
                    let (cb_score, n2) = record_seg(&nodes[bs..bc], &[]);
                    let (cb_cut, n3) = record_seg(&nodes[bc..be], &[]);
                    let (cb_main, n4) = record_seg(&nodes[be..], &reads);
                    (
                        QSeg {
                            cb: cb_main,
                            idx_split: Some((cb_pre, cb_iproj, cb_score, cb_cut)),
                            capture: None,
                        },
                        n0 + n1 + n2 + n3 + n4,
                    )
                }
                _ => {
                    let (cb, n) = record_seg(&nodes, &reads);
                    (
                        QSeg {
                            cb,
                            idx_split: None,
                            capture: None,
                        },
                        n,
                    )
                }
            };
            // ── the two-backends capture twin (Orca item 579): the capture layer only ──────────
            // (recorded BEFORE the node list is moved into `all_nodes`)
            // The SAME dispatches as `cb`, with the query rows, the `flash_combine` output (the
            // attention read BEFORE the output gate) and the gate copied into the capture window
            // right after the combine; replayed for the capture position alone, so the step's
            // state is exactly the one `cb` leaves.
            let capture_cb = capture_at
                .as_ref()
                .filter(|c| c.layers.contains(&li))
                .map(|_| {
                    let i = i_after_combine
                        .expect("the capture layer is an attention layer (asserted at the build)");
                    let cap_reads = vec![
                        (qkv_live, (off_cap_q as u64) * 4, qn as u64 * 4),
                        (att, (off_cap_att as u64) * 4, qn as u64 * 4),
                        (
                            attn_gatebuf.unwrap_or(att),
                            (off_cap_gate as u64) * 4,
                            qn as u64 * 4,
                        ),
                    ];
                    let cb = unsafe { vk.command_buffer() };
                    unsafe {
                        vk.begin(cb);
                        for node in &nodes[..i] {
                            match node {
                                Node::Step(s) => {
                                    rec_step(&vk, cb, s);
                                }
                                Node::Gemv(gm) => {
                                    rec_gemv(&vk, cb, gm);
                                }
                            }
                        }
                        vk.barrier(
                            cb,
                            STAGE_COMPUTE,
                            STAGE_TRANSFER,
                            ACCESS_SHADER_WRITE,
                            ACCESS_TRANSFER_READ,
                        );
                        for (src, dst_off, bytes) in &cap_reads {
                            let r = BufferCopy {
                                src_offset: 0,
                                dst_offset: *dst_off,
                                size: *bytes,
                            };
                            (vk.copy_buffer)(cb, *src, rb_buf, 1, &r);
                        }
                        for node in &nodes[i..] {
                            match node {
                                Node::Step(s) => {
                                    rec_step(&vk, cb, s);
                                }
                                Node::Gemv(gm) => {
                                    rec_gemv(&vk, cb, gm);
                                }
                            }
                        }
                        if !reads.is_empty() {
                            vk.barrier(
                                cb,
                                STAGE_COMPUTE,
                                STAGE_TRANSFER,
                                ACCESS_SHADER_WRITE,
                                ACCESS_TRANSFER_READ,
                            );
                            for (src, dst_off, bytes) in &reads {
                                let r = BufferCopy {
                                    src_offset: 0,
                                    dst_offset: *dst_off,
                                    size: *bytes,
                                };
                                (vk.copy_buffer)(cb, *src, rb_buf, 1, &r);
                            }
                            vk.barrier(
                                cb,
                                STAGE_TRANSFER,
                                STAGE_HOST,
                                ACCESS_TRANSFER_WRITE,
                                ACCESS_HOST_READ,
                            );
                        }
                        check((vk.end_cb)(cb), "vkEndCommandBuffer");
                    }
                    cb
                });
            n_disp += n;
            all_nodes.append(&mut nodes);
            // the mixer's readback lands at the chain's `off_o` window offset, recorded below
            let seg = QSeg {
                cb: seg.cb,
                idx_split: seg.idx_split,
                capture: capture_cb,
            };
            mixer_segs.push(seg);

            // ── the FFN segment: the shared expert pair (the routed top-k is the host's seam) ──
            let seg = shs[li].as_ref().map(|sh| {
                let mut ffn_nodes: Vec<Node> = Vec::new();
                // the shared gate/up gemv runs fold=true — its ONE consumer is the silu below,
                // so the stage-2 reduce goes away and `silu_mul_q` finalises the partial rows
                // in the F32 reduce's own ascending order (the dn projections' fold, the pool's
                // gateup fold). The down gemv stays split+stage2: its consumer is the HOST f64
                // seam (the dsh readback), and folding would move that sum off the exactness
                // design — the receipt's named stop for the pool's down, the same shape here.
                let s_gu = segs(2 * sh.sdff, hidden_u.max(32) / 32);
                ffn_nodes.push(Node::Gemv(unsafe {
                    make_gemv(
                        &g,
                        sh.gu_cr,
                        sh.gu_w,
                        sh.gu_dm,
                        mix_w.0,
                        (mix_sum.0, mix_scale.0),
                        gu,
                        partials,
                        ones,
                        2 * sh.sdff,
                        hidden_u,
                        true,
                        false,
                        false,
                    )
                }));
                ffn_nodes.push(Node::Step(unsafe {
                    make_step_named(
                        &g,
                        &silu_mul_q_fold_bytes(sh.sdff, sh.sdff, dpw, s_gu),
                        &[gu, gu, xq, sxb, xs],
                        1,
                        1,
                        "silu_mul_q",
                    )
                }));
                ffn_nodes.push(Node::Gemv(unsafe {
                    make_gemv(
                        &g,
                        sh.dn_cr,
                        sh.dn_w,
                        sh.dn_dm,
                        xq,
                        (xs, sxb),
                        dsh,
                        partials,
                        ones,
                        hidden_u,
                        sh.sdff,
                        false,
                        false,
                        false,
                    )
                }));
                let ffn_reads = vec![(dsh, (off_d as u64) * 4, hidden as u64 * 4)];
                let (cb, n) = record_seg(&ffn_nodes, &ffn_reads);
                n_disp += n;
                all_nodes.append(&mut ffn_nodes);
                QSeg {
                    cb,
                    idx_split: None,
                    capture: None,
                }
            });
            ffn_segs.push(seg);
        }

        // ── the head segment: the lm gemv off the mixed head vector, then the device argmax ───
        let amax1 = unsafe {
            make_step_named(
                &g,
                &argmax_partial_bytes(vocab as u32, AMAX_P, 256),
                &[logits_buf, amaxp],
                1,
                1,
                "argmax_partial",
            )
        };
        let amax2 = unsafe {
            make_step_named(
                &g,
                &argmax_finish_bytes(AMAX_P),
                &[amaxp, amax_out],
                1,
                1,
                "argmax_finish",
            )
        };
        let mut head_nodes: Vec<Node> = vec![
            Node::Gemv(unsafe {
                make_gemv(
                    &g,
                    Carrier::Q8,
                    lm_w,
                    lm_dm,
                    mix_w.0,
                    (mix_sum.0, mix_scale.0),
                    logits_buf,
                    partials,
                    ones,
                    vocab as u32,
                    hidden_u,
                    false,
                    false,
                    false,
                )
            }),
            Node::Step(amax1),
            Node::Step(amax2),
        ];
        let head_reads = vec![
            (logits_buf, 0u64, vocab as u64 * 4),
            (amax_out, vocab as u64 * 4, 4),
        ];
        let (head_cb, n) = record_seg(&head_nodes, &head_reads);
        n_disp += n;
        all_nodes.append(&mut head_nodes);
        eprintln!(
            "gpu(qwen4): {} segments per token (mixer + ffn per layer + head), {n_disp} \
dispatches",
            model.layers.len() * 2 + 1,
        );

        // the device tests' binding audit: every recorded step's handle count against its
        // module's binding count, retained before the node lists are forgotten
        let walk = all_nodes
            .iter()
            .filter_map(|n| match n {
                Node::Step(s) => Some(StepRec {
                    name: s.name,
                    bufs: s.bufs,
                    decls: s.decls,
                }),
                // the Gemv nodes are audited where they are built (ssbo_set_checked); the
                // walk covers the named glue dispatches
                Node::Gemv(_) => None,
            })
            .collect();
        // the recorded graphs must outlive every submit
        std::mem::forget(all_nodes);

        // the chunk step's retained faces (Orca item 578): the same handles, no second upload
        let dn_dev: Vec<Option<DnChunkDev>> = dns
            .iter()
            .map(|d| {
                d.as_ref().map(|d| DnChunkDev {
                    qkv_w: d.qkv_w,
                    qkv_dm: d.qkv_dm,
                    qkv_cr: d.qkv_cr,
                    z_w: d.z_w,
                    z_dm: d.z_dm,
                    z_cr: d.z_cr,
                    b_w: d.b_w,
                    b_dm: d.b_dm,
                    b_cr: d.b_cr,
                    a_w: d.a_w,
                    a_dm: d.a_dm,
                    a_cr: d.a_cr,
                    out_w: d.out_w,
                    out_dm: d.out_dm,
                    out_cr: d.out_cr,
                    conv: d.conv,
                    dtb: d.dtb,
                    av: d.av,
                    ng: d.ng,
                    recur: d.recur,
                    cst: d.cst,
                })
            })
            .collect();
        let sh_dev: Vec<Option<ShChunkDev>> = shs
            .iter()
            .map(|s| {
                s.as_ref().map(|s| ShChunkDev {
                    gu_w: s.gu_w,
                    gu_dm: s.gu_dm,
                    gu_cr: s.gu_cr,
                    dn_w: s.dn_w,
                    dn_dm: s.dn_dm,
                    dn_cr: s.dn_cr,
                    sdff: s.sdff,
                })
            })
            .collect();
        let scratch = QScratch {
            dny: dny.unwrap_or(0),
            dnz: dnz.unwrap_or(0),
            dno: dno.unwrap_or(0),
            dnb: dnb.unwrap_or(0),
            dngv: dngv.unwrap_or(0),
            o,
            o_sum,
            partials,
            ones,
            gu,
            xq,
            xs,
            sxb,
            dsh,
            rb_buf,
            o_rows_max: o_rows_max as usize,
        };
        let seed_cb = unsafe { vk.command_buffer() };
        let stage_ptr_out = unsafe { vk.map(stage_mem) }.cast::<u8>();
        let chain = Qwen4Chain {
            mixer: mixer_segs,
            ffn: ffn_segs,
            head: QSeg {
                cb: head_cb,
                idx_split: None,
                capture: None,
            },
            mix_w,
            mix_sum,
            mix_scale,
            rb,
            off_o,
            off_d,
            off_cap_q,
            off_cap_att,
            off_cap_gate,
            mix_rows: mixer_rows,
            dpw,
            hidden,
            walk,
            idx: idx_view,
            seg: seg_wanted.then_some(SegDump {
                layers: seg_layers,
                qkv_live,
                att,
                part_o,
                part_m,
                part_l,
                pairf: idx_pairf,
                pairu: idx_pairu,
                nh,
                nkv,
                hd,
                nsplit,
                qn,
                qkv_m,
                tmax,
                hidden,
                idx_top_k: c.idx_top_k,
            }),
            dn_dev,
            sh_dev,
            scratch,
            chunk: Vec::new(),
            last_chunk: None,
        };

        Some(GpuDecode {
            vk,
            // never replayed on this chain — `step` is the dense chain's entry and `step_qwen4`
            // submits the segments
            cb: head_cb,
            logits_map,
            params_map,
            hidden_map,
            argmax_map,
            vocab: c.vocab,
            hidden: c.hidden,
            hout: vec![0f64; c.hidden],
            tmax,
            n_disp,
            n_bar: n_disp,
            qpool: None,
            pool_nfill_map: std::ptr::null_mut(),
            pfills: 0.0,
            plabels: Vec::new(),
            pbytes: Vec::new(),
            ptotals: Vec::new(),
            pticks: 0,
            t_gpu: 0.0,
            t_read: 0.0,
            n_step: 0,
            owner: 0,
            dev_len: 0,
            kv_handles,
            stage_buf,
            stage_ptr: stage_ptr_out,
            seed_cb,
            layers: c.layers,
            nkv: c.nkv,
            hd: c.hd,
            t_seed: 0.0,
            n_seed: 0,
            recur_bufs,
            q4: Some(chain),
            kv_tier: (!kv_tier_layers.iter().all(Option::is_none)).then_some(KvTierDev {
                share: kv_tier_read.share,
                per_layer: kv_tier_layers,
                kn: kn as usize,
                nkv: nkv as usize,
                attn_layers: n_att,
                idx_top_k: c.idx_top_k,
                tmax,
                misses: 0,
                overflow_now: vec![0; model.layers.len()],
                kept: 0,
                steps: 0,
            }),
            kv_capture: kv_capture_dev,
        })
    }

    /// **One decode step of the qwen4 hc chain** — the host seam loop around the recorded
    /// segments. Every seam runs the CPU path's own function ([`hc_mix`], [`hc_combine`],
    /// [`ple_step`], [`route_topk`]); the dense parts run on the device; the routed experts run
    /// through the same loop [`cpu_ffn`] runs (the VRAM pool's device chain via
    /// [`crate::serve::gpu_pool::vram_routed`], misses through the tier fetch and the reference
    /// swiglu). Returns the full logit row (mapped; valid until the next step); with `want_head`
    /// false the head segment is SKIPPED, not computed and discarded — no head hc-mix, no head
    /// quant, no head submit — and the returned slice is EMPTY and must not be read. Decode steps
    /// always pass `true`; the prefill loops pass the dial (`prefill_head_last_on`) and the last
    /// prompt row. Advances `st.pos` and the PLE state exactly where the CPU state advances them.
    pub fn step_qwen4(
        &mut self,
        m: &Model,
        st: &mut Qwen4Host,
        tok: usize,
        want_head: bool,
    ) -> &[f32] {
        let ch = self
            .q4
            .as_mut()
            .expect("step_qwen4 on a dense (non-hc) device context");
        assert!(
            st.pos < self.tmax as usize,
            "gpu(qwen4): pos {} exceeds tmax {}",
            st.pos,
            self.tmax
        );
        let c = &m.cfg;
        let (hidden, hcn) = (c.hidden, c.hc);
        let dbg = std::env::var("SERVEFOLD_GPU_DEBUG")
            .map(|v| v != "0")
            .unwrap_or(false);
        // ── the profile's accumulators (µs), behind the debug flag ─────────────────────────────
        // Device class = the wall time of one submit_wait bracket (the segment it replays);
        // host seam = a lap! around the seam's own call. One `[gpuprof]` line per step, at the
        // end of the step. `d_*` sum into `t_gpu` exactly as before. With the flag off the
        // laps do not run: the default path pays no timing call the served chain didn't
        // already pay.
        let t_wall = dbg.then(std::time::Instant::now);
        let (mut d_attn, mut d_dn, mut d_ffn, mut d_head) = (0f64, 0f64, 0f64, 0f64);
        let (mut d_pre, mut d_iproj, mut d_score, mut d_cut) = (0f64, 0f64, 0f64, 0f64);
        let mut n_submit = 0u32;
        let (mut h_embed, mut h_ple, mut h_mix_a, mut h_qa, mut h_read_o, mut h_comb_a) =
            (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        let (mut h_mix_f, mut h_read_d, mut h_gate, mut h_router, mut h_exp, mut h_comb_f) =
            (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        let mut h_head = 0f64;
        macro_rules! lap {
            ($acc:ident = $body:expr) => {{
                if dbg {
                    let t0 = std::time::Instant::now();
                    let out = $body;
                    $acc += t0.elapsed().as_secs_f64() * 1e6;
                    out
                } else {
                    $body
                }
            }};
        }
        unsafe {
            self.params_map.write_volatile(st.pos as u32);
            self.params_map.add(1).write_volatile(tok as u32);
        }
        // ── the embedding: hc IDENTICAL streams of the raw row (the CPU path's gather) ─────────
        let er = m
            .embed_raw
            .as_ref()
            .expect("qwen4 device chain without the raw embedding rows");
        lap!(
            h_embed = {
                let mut row = vec![0f32; hidden];
                er.row_into(tok, &mut row);
                st.hc.clear();
                st.hc.resize(hidden * hcn, 0.0);
                for s in 0..hcn {
                    for (i, &v) in row.iter().enumerate() {
                        st.hc[s * hidden + i] = v as f64;
                    }
                }
            }
        );
        for li in 0..c.layers {
            let lw = &m.layers[li];
            let hcw = lw.hc.as_ref().expect("qwen4 block without hc modules");
            // ── the per-layer embedding, on ITS block, BEFORE the attn hc-mix — the exact
            //    [`ple_step`] the CPU path runs, host-side ──
            if let Some(ple) = &lw.ple {
                let pc = c
                    .ple
                    .as_ref()
                    .expect("a PLE block on a config without the ple.* metadata");
                let n_prev = pc.ngram_size - 1;
                let ring = &st.ple_toks;
                let mut prev: Vec<Option<usize>> = Vec::with_capacity(n_prev);
                for s in 1..=n_prev {
                    prev.push(if s <= ring.len() {
                        Some(ring[ring.len() - s])
                    } else {
                        None
                    });
                }
                let ids = ple_row_ids(pc, tok, &prev);
                lap!(h_ple = ple_step(m, ple, pc, &mut st.hc, &mut st.ple_hist, &ids));
            }
            // ── the attn hc-mix, quantise, the mixer segment, the readback sum, the combine ────
            if dbg {
                let (mx, nf) = dbg_stats(&st.hc);
                eprintln!(
                    "[gpudbg] tok {} L{li} hc into mixer: max {mx:.6e} nonfinite {nf}",
                    st.pos
                );
            }
            let (mixed, inj_a) = lap!(h_mix_a = hc_mix(c, &hcw.attn, &st.hc, c.eps));
            dump_stage(3, li, st.pos, &mixed);
            if dbg {
                let (mx, nf) = dbg_stats(&mixed);
                let wv: Vec<f64> = inj_a
                    .iter()
                    .map(|s| 2.0 * (1.0 / (1.0 + (-s).exp())))
                    .collect();
                eprintln!(
                    "[gpudbg] tok {} L{li} mixer mix: max |v| {mx:.6e} nonfinite {nf} combine_w {wv:?}",
                    st.pos
                );
            }
            lap!(h_qa = unsafe { quant_act(ch, &mixed) });
            let t_gpu0 = std::time::Instant::now();
            // ── THE TWO-BACKENDS CAPTURE (Orca item 579): the capture layer at the capture position ──
            // replays the capture twin INSTEAD of `cb` (the same dispatches, whole, plus the
            // readout copy after `flash_combine`); every other (layer, position) replays as before.
            // the completion-step invalidation (item 579): see `kv_invalidate_active`
            if let Some(layer) = self
                .kv_tier
                .as_ref()
                .and_then(|kt| kt.per_layer.get(li))
                .and_then(|l| l.as_ref())
            {
                if layer.kpool > 0 && (st.pos + 1).is_multiple_of(layer.kpool as usize) {
                    unsafe { kv_invalidate_active(&self.vk, layer, st.pos) };
                }
            }
            let cap_here = self
                .kv_capture
                .iter()
                .any(|k| k.layer == li && k.pos == st.pos && k.taken.is_none());
            if cap_here {
                let cb = ch.mixer[li]
                    .capture
                    .expect("the capture layer carries its twin (recorded at the build)");
                unsafe { self.vk.submit_wait(cb) };
                let last = t_gpu0.elapsed().as_secs_f64() * 1e6;
                self.t_gpu += last;
                n_submit += 1;
                d_attn += last;
            } else {
                match ch.mixer[li].idx_split.as_ref() {
                    Some((cb_pre, cb_iproj, cb_score, cb_cut)) => {
                        unsafe { self.vk.submit_wait(*cb_pre) };
                        let t0 = t_gpu0.elapsed().as_secs_f64() * 1e6;
                        d_pre += t0;
                        let t1 = std::time::Instant::now();
                        unsafe { self.vk.submit_wait(*cb_iproj) };
                        let t2 = t1.elapsed().as_secs_f64() * 1e6;
                        d_iproj += t2;
                        let t3 = std::time::Instant::now();
                        unsafe { self.vk.submit_wait(*cb_score) };
                        let t4 = t3.elapsed().as_secs_f64() * 1e6;
                        d_score += t4;
                        let t5 = std::time::Instant::now();
                        unsafe { self.vk.submit_wait(*cb_cut) };
                        let t6 = t5.elapsed().as_secs_f64() * 1e6;
                        d_cut += t6;
                        let t7 = std::time::Instant::now();
                        unsafe { self.vk.submit_wait(ch.mixer[li].cb) };
                        let last = t7.elapsed().as_secs_f64() * 1e6;
                        self.t_gpu += t0 + t2 + t4 + t6 + last;
                        n_submit += 5;
                        if lw.dn.is_some() {
                            d_dn += last;
                        } else {
                            d_attn += last;
                        }
                    }
                    None => {
                        unsafe { self.vk.submit_wait(ch.mixer[li].cb) };
                        let last = t_gpu0.elapsed().as_secs_f64() * 1e6;
                        self.t_gpu += last;
                        n_submit += 1;
                        if lw.dn.is_some() {
                            d_dn += last;
                        } else {
                            d_attn += last;
                        }
                    }
                }
            }
            if cap_here {
                let (nh_, nkv_, hd_) = (c.nh, c.nkv, c.hd);
                let cap = self
                    .kv_capture
                    .iter_mut()
                    .find(|k| k.layer == li && k.pos == st.pos && k.taken.is_none())
                    .expect("cap_here implies the capture is armed");
                unsafe {
                    kv_capture_fetch(&self.vk, cap, ch, self.tmax, nh_, nkv_, hd_);
                }
            }
            // ── THE KV TIER's tally (Orca item 579): this layer's fills (misses) and overflows,
            //    read off the host-visible counter the segment's `pool_alloc` wrote ──
            if let Some(kt) = self.kv_tier.as_mut() {
                kv_tally_layer(kt, li, st.pos);
            }
            let delta: Vec<f64> = lap!(
                h_read_o = unsafe {
                    let rows = ch.mix_rows[li] as usize;
                    let base = ch.rb.add(ch.off_o);
                    let mut d = vec![0f64; hidden];
                    for r in 0..rows {
                        for (i, dv) in d.iter_mut().enumerate() {
                            *dv += *base.add(r * hidden + i) as f64;
                        }
                    }
                    d
                }
            );
            if dbg {
                let (mx, nf) = dbg_stats(&delta);
                eprintln!(
                    "[gpudbg] tok {} L{li} {} mixer delta: max |v| {mx:.6e} nonfinite {nf}",
                    st.pos,
                    if lw.dn.is_some() { "dn" } else { "attn" }
                );
            }
            dump_stage(0, li, st.pos, &delta);
            // the segment's own buffers (Orca item 633): one trailing copy after the readback
            if let Some(seg) = ch.seg.as_ref() {
                if seg.wants(li, st.pos) {
                    let o_sum = ch.scratch.o_sum;
                    unsafe { seg_dump(&self.vk, seg, o_sum, li, st.pos, tok, &mixed) };
                }
            }
            st.hc = lap!(h_comb_a = hc_combine(&st.hc, &delta, &inj_a));
            if dbg {
                let (mx, nf) = dbg_stats(&st.hc);
                eprintln!(
                    "[gpudbg] tok {} L{li} hc after mixer combine: max {mx:.6e} nonfinite {nf}",
                    st.pos
                );
            }
            // ── the FFN: mix, the shared pair on device — or in the pool's chain — the routed
            // top-k at the seam ──────────
            let (mixed2, inj_f) = lap!(h_mix_f = hc_mix(c, &hcw.ffn, &st.hc, c.eps));
            dump_stage(4, li, st.pos, &mixed2);
            let mut f = vec![0f64; hidden];
            // THE SHARED RIDE: with the pool armed, its policy built and this layer's shared
            // pair buffered, the pair's two products are recorded into the pool's own chain
            // (below) and this segment's submit + dsh readback are skipped — the pool builds
            // its gemvs from the chain's `device_face`, quantises `mixed2` with the same
            // convention and folds the silu with the segment's own shader, so the f64 sums the
            // host performs are unchanged; only the submit that produced the row moved. Before
            // the first routed call — and whenever the pair cannot ride — this answers false
            // and today's path runs, the warmup token included.
            let ride = !lw.experts.is_empty()
                && lw.shared.is_some()
                && crate::serve::gpu_pool::shared_rides(lw, li);
            if !ride {
                lap!(h_qa = unsafe { quant_act(ch, &mixed2) });
                if let Some(seg) = ch.ffn[li].as_ref() {
                    let t_gpu1 = std::time::Instant::now();
                    unsafe { self.vk.submit_wait(seg.cb) };
                    let last = t_gpu1.elapsed().as_secs_f64() * 1e6;
                    self.t_gpu += last;
                    d_ffn += last;
                    n_submit += 1;
                    let shared: Vec<f64> = lap!(
                        h_read_d = unsafe {
                            let base = ch.rb.add(ch.off_d);
                            (0..hidden).map(|i| *base.add(i) as f64).collect()
                        }
                    );
                    // the shared expert's own sigmoid gate, on the host, exactly as `cpu_ffn` reads
                    // it (the FACE-AGNOSTIC emptiness rule: an absent gate is gate 1.0)
                    let g = if lw.shared_gate.served_bytes() == 0 {
                        1.0
                    } else {
                        lap!(
                            h_gate = {
                                let s = cpu_matvec(&lw.shared_gate, &mixed2);
                                1.0 / (1.0 + (-s[0]).exp())
                            }
                        )
                    };
                    for (fv, sv) in f.iter_mut().zip(&shared) {
                        *fv = sv * g;
                    }
                }
            }
            if !lw.experts.is_empty() {
                // THE ROUTED SEAM — the router on the host (the same f64 matvec `cpu_ffn` runs),
                // the pool's hits on the device through `vram_routed`, the misses through the
                // tier fetch and the reference swiglu, the tier clock stepped once per call.
                let (rl, sel) = lap!(
                    h_router = {
                        let rl = cpu_matvec(&lw.router, &mixed2);
                        let sel = route_topk(c, &rl, lw.router_bias.as_deref());
                        (rl, sel)
                    }
                );
                if let Some(table) = &lw.tiers {
                    table.advance_token();
                }
                // THE SEAM'S LAYER-AHEAD ISSUE — exactly `cpu_ffn_next`'s, at the same point:
                // this layer's logits are known on the host and this layer's experts are about
                // to be fetched and applied, so the window hides the next layer's reads. With
                // heads armed (`SERVEFOLD_ROUTE_HEADS`, read at load onto the tier tables) the
                // pair head scores layer L+1 from `rl` and the tier's background threads fetch
                // the predicted, uncached candidates while the device computes layer L; the
                // counters settle below, where the CPU path settles them. Without heads (or a
                // last layer) this is one `Option` check.
                if let (Some(nw), Some(table)) = (m.layers.get(li + 1), &lw.tiers) {
                    if let Some(heads) = &table.heads {
                        crate::serve::model::route_prefetch_issue(heads, li, &rl, nw);
                    }
                }
                let mut out = vec![0f64; hidden];
                let mut sh_row = if ride { Some(vec![0f64; hidden]) } else { None };
                let routed = lap!(
                    h_exp = {
                        let routed = crate::serve::gpu_pool::vram_routed(
                            c,
                            lw,
                            li,
                            &sel,
                            &mixed2,
                            &mut out,
                            sh_row.as_deref_mut(),
                        );
                        if !routed {
                            for &(e, w) in &sel {
                                let ex = routed_expert_weights(lw, li, e);
                                let d = cpu_expert_swiglu(&ex.gateup, &ex.down, &mixed2, c.moe_dff);
                                for (o, di) in out.iter_mut().zip(&d) {
                                    *o += w * di;
                                }
                            }
                        }
                        routed
                    }
                );
                if let Some(shared) = sh_row {
                    // the ride's row replaces the segment's dsh readback — the same f32 row,
                    // the same sigmoid gate on the host, the same order into `f`
                    // (shared·g, then the routed sum)
                    assert!(
                        routed,
                        "gpu(qwen4): the pool armed the shared ride but refused the chain"
                    );
                    let g = if lw.shared_gate.served_bytes() == 0 {
                        1.0
                    } else {
                        lap!(
                            h_gate = {
                                let s = cpu_matvec(&lw.shared_gate, &mixed2);
                                1.0 / (1.0 + (-s[0]).exp())
                            }
                        )
                    };
                    for (fv, sv) in f.iter_mut().zip(&shared) {
                        *fv = sv * g;
                    }
                }
                for (fv, ov) in f.iter_mut().zip(&out) {
                    *fv += *ov;
                }
                // THE PREFETCH SETTLE — where `cpu_ffn_next` settles: this layer's cache still
                // holds pending issued by layer L−1 for THIS token's demand pass, which ran
                // above, so whatever survives is one wasted prefetch each. Evictions settle
                // their own victims earlier, so a run's end leaves nothing outstanding.
                if let Some(table) = &lw.tiers {
                    table.settle_prefetch_wasted();
                }
            }
            if dbg {
                let (mx, nf) = dbg_stats(&f);
                eprintln!(
                    "[gpudbg] tok {} L{li} ffn out: max |v| {mx:.6e} nonfinite {nf}",
                    st.pos
                );
            }
            dump_stage(1, li, st.pos, &f);
            st.hc = lap!(h_comb_f = hc_combine(&st.hc, &f, &inj_f));
            dump_stage(2, li, st.pos, &st.hc);
            if dbg {
                let (mx, nf) = dbg_stats(&st.hc);
                eprintln!(
                    "[gpudbg] tok {} L{li} hc after ffn combine: max {mx:.6e} nonfinite {nf}",
                    st.pos
                );
            }
        }
        // ── the head: the hc mixer IS the final norm (no inject), then the lm gemv ─────────────
        // PREFILL HEAD LAST: the only logits a prefill serves are the LAST prompt row's, so the
        // prefill loops pass `want_head = false` for the interior rows and this segment is skipped
        // whole — the `[gpuprof]` line then shows head 0.0 on both clocks and one fewer submit.
        if want_head {
            let head = m
                .head_hc
                .as_ref()
                .expect("qwen4 device chain without the head hc mixer");
            let (hn, _) = lap!(h_head = hc_mix(c, head, &st.hc, c.eps));
            lap!(h_qa = unsafe { quant_act(ch, &hn) });
            let t_gpu2 = std::time::Instant::now();
            unsafe { self.vk.submit_wait(ch.head.cb) };
            let last = t_gpu2.elapsed().as_secs_f64() * 1e6;
            self.t_gpu += last;
            d_head += last;
            n_submit += 1;
        }
        if dbg {
            // the tier bill per step: the counters the seam settles each layer (demand fetches,
            // prefetch reads, prefetch hits, prefetch wasted), over the steps walked so far
            let (tk_demand, tk_reads, tk_hits, tk_wasted) = {
                let steps = (st.pos + 1).max(1) as f64;
                let (demand, reads, hits, wasted, _uses, _cache_hits) =
                    crate::serve::model::tier_bill_numbers();
                (
                    demand as f64 / steps,
                    reads as f64 / steps,
                    hits as f64 / steps,
                    wasted as f64 / steps,
                )
            };
            eprintln!(
                "[gpuprof] pos {} wall {:.1}ms submits {} | dev ms: attn {:.1} dn {:.1} ffn {:.1} head {:.1} pre {:.1} iproj {:.1} score {:.1} cut {:.1} | host ms: embed {:.1} ple {:.1} mix_a {:.1} quant {:.1} read_o {:.1} comb_a {:.1} mix_f {:.1} read_d {:.1} gate {:.1} router {:.1} experts {:.1} comb_f {:.1} head {:.1} | tiers a tok: demand {:.1} prefetch {:.1} hit {:.1} wasted {:.1}",
                st.pos,
                t_wall.unwrap().elapsed().as_secs_f64() * 1e3,
                n_submit,
                d_attn / 1e3,
                d_dn / 1e3,
                d_ffn / 1e3,
                d_head / 1e3,
                d_pre / 1e3,
                d_iproj / 1e3,
                d_score / 1e3,
                d_cut / 1e3,
                h_embed / 1e3,
                h_ple / 1e3,
                h_mix_a / 1e3,
                h_qa / 1e3,
                h_read_o / 1e3,
                h_comb_a / 1e3,
                h_mix_f / 1e3,
                h_read_d / 1e3,
                h_gate / 1e3,
                h_router / 1e3,
                h_exp / 1e3,
                h_comb_f / 1e3,
                h_head / 1e3,
                tk_demand,
                tk_reads,
                tk_hits,
                tk_wasted,
            );
        }
        // ── the state advance, exactly where the CPU path advances it ─────────────────────────
        st.pos += 1;
        if let Some(pc) = &c.ple {
            let n_prev = pc.ngram_size - 1;
            if n_prev > 0 {
                let w = &mut st.ple_toks;
                if w.len() < n_prev {
                    w.push(tok);
                } else {
                    w.rotate_left(1);
                    w[n_prev - 1] = tok;
                }
            }
        }
        self.n_step += 1;
        if !want_head {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.logits_map, self.vocab) }
    }
}

/// Max |v| and the non-finite lane count of one debug vector — the `SERVEFOLD_GPU_DEBUG`
/// bracket's one-line summary. Generic over the state's f32 and the seam's f64 vectors.
fn dbg_stats<F: Copy + Into<f64>>(v: &[F]) -> (f64, usize) {
    v.iter().fold((0f64, 0usize), |(a, n), &x| {
        let x: f64 = x.into();
        if x.is_finite() {
            (a.max(x.abs()), n)
        } else {
            (a, n + 1)
        }
    })
}

/// The served f16 face's health: max |v|, non-finite count, rows touched. The device chart is
/// built FROM this face while the CPU reads the file's own native blocks, so a poisoned mirror
/// poisons the device alone — exactly the device-only non-finite this hunt chases.
/// The per-stage dump's writer and its first position (the file is opened on the first call).
impl SegDump {
    /// Does this (layer, position) fall in the dump's window (`SERVEFOLD_DUMP_SEGMENT_FROM`,
    /// `SERVEFOLD_DUMP_SEGMENT_TO` exclusive, `SERVEFOLD_DUMP_SEGMENT_LAYERS=a,b`)? Read once
    /// per process; a layer without the indexer never dumps.
    fn wants(&self, li: usize, pos: usize) -> bool {
        static CFG: OnceLock<(usize, usize, Vec<usize>)> = OnceLock::new();
        let (from, to, layers) = CFG.get_or_init(|| {
            let n = |k: &str, d: usize| {
                std::env::var(k)
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(d)
            };
            let layers = std::env::var("SERVEFOLD_DUMP_SEGMENT_LAYERS")
                .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
                .unwrap_or_default();
            (
                n("SERVEFOLD_DUMP_SEGMENT_FROM", 0),
                n("SERVEFOLD_DUMP_SEGMENT_TO", usize::MAX),
                layers,
            )
        });
        pos >= *from
            && pos < *to
            && (layers.is_empty() || layers.contains(&li))
            && self.layers[li].is_some()
    }
}

type SegWriter = Option<std::sync::Mutex<(std::io::BufWriter<std::fs::File>, bool)>>;

/// **The attention segment's dump** (Orca item 633; `SERVEFOLD_DUMP_SEGMENT=<path>`): after the
/// mixer's readback at a dumped (layer, position), ONE trailing submit copies the segment's device
/// buffers into a fresh host-visible window — the indexer's raw key, the plane row, the prepared
/// query, the pooled rows, the scores (struck by the cut), the pair scratch, the kept list and its
/// lengths, the live q|k|v rows, the flash's split partials (o, m, l), the gated attention output,
/// the o projection's reduced row — and the mixer's f64 input as f32. The bytes are appended as
/// `[pos u32][layer u32][tok u32][nbuf u32]` then per buffer `[nlen u32][name][nbytes u32][words]`.
/// Nothing is recorded into the chain's own command buffers, and the segment has already drained
/// when this runs, so the dump cannot move what it measures (the chain's own `[stage]` dumps and
/// the readback row are written before it). The shapes print once on stderr as `[segdump]`.
///
/// # Safety
/// Vulkan object creation and a queue submit; every handle must be live.
unsafe fn seg_dump(
    vk: &Vk,
    seg: &SegDump,
    o_sum: Handle,
    li: usize,
    pos: usize,
    tok: usize,
    mixed: &[f64],
) {
    use std::io::Write;
    let Some(l) = seg.layers[li].as_ref() else {
        return;
    };
    let list: Vec<(&'static str, Handle, u64, u64)> = vec![
        ("ikraw", l.ikraw, 0, l.idxd as u64 * 4),
        (
            "iplane_pos",
            l.iplane,
            pos as u64 * l.idxd as u64 * 4,
            l.idxd as u64 * 4,
        ),
        ("iq", l.iq, 0, l.nq as u64 * 4),
        ("ipooled", l.ipooled, 0, l.nb as u64 * l.idxd as u64 * 4),
        ("iscores", l.iscores, 0, l.nb as u64 * 4),
        ("pairf", seg.pairf, 0, 64 * 4),
        ("pairu", seg.pairu, 0, 65 * 4),
        ("ikept", l.ikept, 0, seg.nh as u64 * l.nb as u64 * 4),
        ("inkept", l.inkept, 0, seg.nh as u64 * 4),
        ("qkv_live", seg.qkv_live, 0, seg.qkv_m as u64 * 4),
        (
            "part_o",
            seg.part_o,
            0,
            seg.nh as u64 * seg.nsplit as u64 * seg.hd as u64 * 4,
        ),
        (
            "part_m",
            seg.part_m,
            0,
            seg.nh as u64 * seg.nsplit as u64 * 4,
        ),
        (
            "part_l",
            seg.part_l,
            0,
            seg.nh as u64 * seg.nsplit as u64 * 4,
        ),
        ("att", seg.att, 0, seg.qn as u64 * 4),
        ("o_sum", o_sum, 0, seg.hidden as u64 * 4),
        // the flash's other inputs at this position: every K scale (kvh·tmax + pos), and the V
        // row of kv-head 0 (f16); the int8 K column of kv-head 0 is copied word by word below
        ("sk", l.sk, 0, seg.nkv as u64 * seg.tmax as u64 * 4),
        (
            "vc_pos0",
            l.vc,
            pos as u64 * seg.hd as u64 * 2,
            seg.hd as u64 * 2,
        ),
    ];
    let total: u64 = list.iter().map(|x| x.3).sum::<u64>() + seg.hd as u64;
    let (dst, mem) = vk
        .buffer(
            total,
            BUFFER_USAGE_TRANSFER_DST,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
        .expect("the segment dump window");
    let p = vk.map(mem).cast::<u8>();
    let cb = vk.command_buffer();
    vk.begin(cb);
    vk.barrier(
        cb,
        STAGE_COMPUTE,
        STAGE_TRANSFER,
        ACCESS_SHADER_WRITE,
        ACCESS_TRANSFER_READ,
    );
    let mut off = 0u64;
    for (_, src, srcoff, bytes) in &list {
        let r = BufferCopy {
            src_offset: *srcoff,
            dst_offset: off,
            size: *bytes,
        };
        (vk.copy_buffer)(cb, *src, dst, 1, &r);
        off += *bytes;
    }
    // the K column of kv-head 0 at `pos`: word-i-major `Kq[(kvh·(hd/4) + w)·tmax + pos]`, one
    // 4-byte word per `w` (hd/4 words = hd bytes)
    let kcq_base = off;
    for w in 0..seg.hd / 4 {
        let r = BufferCopy {
            src_offset: (w as u64 * seg.tmax as u64 + pos as u64) * 4,
            dst_offset: off,
            size: 4,
        };
        (vk.copy_buffer)(cb, l.kcq, dst, 1, &r);
        off += 4;
    }
    vk.barrier(
        cb,
        STAGE_TRANSFER,
        STAGE_HOST,
        ACCESS_TRANSFER_WRITE,
        ACCESS_HOST_READ,
    );
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
    // the record
    let mut rec = Vec::with_capacity(64 + total as usize + mixed.len() * 4 + 256);
    rec.extend_from_slice(&(pos as u32).to_le_bytes());
    rec.extend_from_slice(&(li as u32).to_le_bytes());
    rec.extend_from_slice(&(tok as u32).to_le_bytes());
    rec.extend_from_slice(&((list.len() + 2) as u32).to_le_bytes());
    let mut off = 0u64;
    for (name, _, _, bytes) in &list {
        let nb = name.as_bytes();
        rec.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        rec.extend_from_slice(nb);
        rec.extend_from_slice(&(*bytes as u32).to_le_bytes());
        rec.extend_from_slice(std::slice::from_raw_parts(
            p.add(off as usize),
            *bytes as usize,
        ));
        off += *bytes;
    }
    // the K column: hd/4 u32 words, each the four int8 codes of dims 4w..4w+3
    let nb = b"kcq_col0";
    rec.extend_from_slice(&(nb.len() as u32).to_le_bytes());
    rec.extend_from_slice(nb);
    rec.extend_from_slice(&seg.hd.to_le_bytes());
    rec.extend_from_slice(std::slice::from_raw_parts(
        p.add(kcq_base as usize),
        seg.hd as usize,
    ));
    let nb = b"mixed_f32";
    rec.extend_from_slice(&(nb.len() as u32).to_le_bytes());
    rec.extend_from_slice(nb);
    rec.extend_from_slice(&((mixed.len() * 4) as u32).to_le_bytes());
    for x in mixed {
        rec.extend_from_slice(&(*x as f32).to_le_bytes());
    }
    static WRITER: OnceLock<SegWriter> = OnceLock::new();
    let writer = WRITER.get_or_init(|| {
        let path = std::env::var("SERVEFOLD_DUMP_SEGMENT").ok()?;
        let f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .unwrap_or_else(|e| panic!("SERVEFOLD_DUMP_SEGMENT={path}: {e}"));
        Some(std::sync::Mutex::new((std::io::BufWriter::new(f), false)))
    });
    let Some(w) = writer else {
        return;
    };
    let mut w = w.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !w.1 {
        w.1 = true;
        let n_pool = (pos as u32 + 1) / l.kpool;
        eprintln!(
            "[segdump] nh {} nkv {} hd {} nsplit {} qn {} qkv_m {} tmax {} hidden {} | layer {li}: idxd {} kpool {} nq {} nb {} idx_top_k {} top_pools {} | first dump at pos {pos} (n_pool {n_pool}, tail {})",
            seg.nh,
            seg.nkv,
            seg.hd,
            seg.nsplit,
            seg.qn,
            seg.qkv_m,
            seg.tmax,
            seg.hidden,
            l.idxd,
            l.kpool,
            l.nq,
            l.nb,
            seg.idx_top_k,
            seg.idx_top_k / l.kpool as usize,
            (pos as u32 + 1) % l.kpool
        );
    }
    let _ = w.0.write_all(&rec);
    let _ = w.0.flush();
}

type StageDump = Option<std::sync::Mutex<(std::io::BufWriter<std::fs::File>, usize)>>;

/// **The per-stage dump** (`SERVEFOLD_DUMP_LAYERS=<path>`, from `SERVEFOLD_DUMP_FROM=<pos>`): one
/// record per stage of the per-token step — `[pos u32][layer u32][kind u32][len u32][f64 …]`,
/// kind 3 = the attention hc-mix output, 0 = the mixer delta (the device readback), 4 = the FFN
/// hc-mix output, 1 = the FFN output (shared pair + routed experts), 2 = the streams after the
/// FFN combine — so two runs of one prompt can be diffed to the FIRST stage that differs (the
/// repeat-a-prompt test the chain's own reproducibility asked for).
/// **THE COMPLETION-STEP INVALIDATION** (Orca item 579). When the active pool completes
/// (`pos + 1` a multiple of `kpool`) the QSA cut carries no tail entry, so the just-completed
/// pool may be ABSENT from the kept list — and `pool_alloc` invalidates only kept entries. Its
/// slot would then keep the PARTIAL copy the tail refills wrote (positions `kpool·b .. pos − 1`)
/// and serve it as a sealed HIT at a later step: a stale read (MEASURED on the fixture: the
/// floor pool first left the full chain's logits at position 12, the step after pool 2 completed
/// unselected). So the slot map entry is cleared here, every `kpool` positions — and BOTH sides
/// of it, the way `pool_alloc` clears its own: the active pool's slots are read back first (one
/// transfer into the layer's staging), then `slot_of[active]` and the `block_at` of each slot
/// it named are filled EMPTY (one submit of `2·nkv` four-byte fills). Clearing `slot_of` alone
/// was tried and is WRONG: the stale back-pointer in `block_at` later evicted a slot that named
/// a pool legitimately resident elsewhere, wiped its fresh mapping within the same step, and the
/// re-check found no evictable slot — the kernel's own overflow counter tripped on the fixture
/// at position 5 ("the debris detonates in pass 2", `pool_alloc`'s doc). Two submits per
/// attention layer every `kpool` positions; nothing else changes. Both submits go through the
/// layer's ONE persistent command buffer, reset before each record: `vk.command_buffer()` makes a
/// fresh command pool per call, and at this cadence (10 layers every 4 positions) that grew the
/// host heap by 1-3 MB per position — the tiered arms' RSS reached 30-53 GB on the real
/// checkpoint in STEP 2 (the full arm stays at 28 GB); measured, then fixed here.
///
/// # Safety
/// Vulkan command recording and queue submits; the buffers are this context's.
pub(crate) unsafe fn kv_invalidate_active(vk: &Vk, layer: &KvTierLayer, pos: usize) {
    let active = (pos / layer.kpool as usize) as u64;
    let nb = layer.nb as u64;
    // 1. the active pool's slot per kv-head, into the staging
    let cb = layer.cb;
    vk.reset_cb(cb);
    vk.begin(cb);
    for kvh in 0..layer.nkv as u64 {
        let r = BufferCopy {
            src_offset: (kvh * nb + active) * 4,
            dst_offset: kvh * 4,
            size: 4,
        };
        (vk.copy_buffer)(cb, layer.slot_of, layer.stage.0, 1, &r);
    }
    vk.barrier(
        cb,
        STAGE_TRANSFER,
        STAGE_HOST,
        ACCESS_TRANSFER_WRITE,
        ACCESS_HOST_READ,
    );
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
    // 2. clear both sides
    vk.reset_cb(cb);
    vk.begin(cb);
    for kvh in 0..layer.nkv as u64 {
        let slot = *layer.stage.1.add(kvh as usize);
        (vk.fill_buffer)(cb, layer.slot_of, (kvh * nb + active) * 4, 4, u32::MAX);
        if slot < layer.geom.pslots {
            (vk.fill_buffer)(
                cb,
                layer.block_at,
                (kvh * layer.geom.pslots as u64 + slot as u64) * 4,
                4,
                u32::MAX,
            );
        }
    }
    vk.barrier(
        cb,
        STAGE_TRANSFER,
        STAGE_COMPUTE,
        ACCESS_TRANSFER_WRITE,
        ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
    );
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
}

/// The tier's per-step tally for one attention layer's mixer submit (Orca item 579): the fills and
/// the overflow counter `pool_alloc` left in the layer's host-visible words, and the kept-list
/// length the cut produced at this position (its own rule, on the host — `kept_at`).
pub(crate) fn kv_tally_layer(kt: &mut KvTierDev, li: usize, pos: usize) {
    let Some(layer) = kt.per_layer.get(li).and_then(|l| l.as_ref()) else {
        return;
    };
    let nkv = kt.nkv;
    let (mut fills, mut over) = (0u64, 0u64);
    unsafe {
        for i in 0..nkv {
            fills += *layer.nfill_map.add(i) as u64;
            over += *layer.nfill_map.add(nkv + i) as u64;
        }
    }
    kt.misses += fills;
    if let Some(o) = kt.overflow_now.get_mut(li) {
        *o = over;
    }
    kt.kept +=
        crate::serve::model::kv_tier::kept_at(pos, layer.kpool as usize, kt.idx_top_k) as u64;
    kt.steps += 1;
}

/// The two-backends capture's read (Orca item 579), after the capture twin replayed at the
/// capture position: the layer's store planes — every position `0..=cap.pos` — into the host-visible
/// staging by transfer (a byte copy: no value is formed), then the capture record from the readback
/// window's capture area (the query rows, the pre-gate readout, the gate) and the re-laid planes.
///
/// # Safety
/// The capture twin has been submitted and waited on this queue; `cap`'s staging and `ch.rb` are
/// mapped for the context's lifetime.
pub(crate) unsafe fn kv_capture_fetch(
    vk: &Vk,
    cap: &mut KvCaptureDev,
    ch: &Qwen4Chain,
    tmax: u32,
    nh: usize,
    nkv: usize,
    hd: usize,
) {
    let n = cap.pos + 1;
    let kn = nkv * hd;
    let tmax_ = tmax as usize;
    let cb = vk.command_buffer();
    vk.begin(cb);
    for (src, dst, bytes) in [
        (cap.kcq, cap.stage_k.0, (kn * tmax_) as u64),
        (cap.sk, cap.stage_sk.0, (nkv * tmax_ * 4) as u64),
        (cap.vc, cap.stage_v.0, (kn * tmax_ * 2) as u64),
    ] {
        let r = BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: bytes,
        };
        (vk.copy_buffer)(cb, src, dst, 1, &r);
    }
    vk.barrier(
        cb,
        STAGE_TRANSFER,
        STAGE_HOST,
        ACCESS_TRANSFER_WRITE,
        ACCESS_HOST_READ,
    );
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
    let rb = ch.rb;
    let take =
        |off: usize, count: usize| -> Vec<f32> { (0..count).map(|i| *rb.add(off + i)).collect() };
    let q = take(ch.off_cap_q, nh * hd);
    let att = take(ch.off_cap_att, nh * hd);
    let gate = take(ch.off_cap_gate, nh * hd);
    // K: the device plane is word-i-major — u32 WORDS at `kcq32[(kvh·hd/4 + w)·tmax + s]`, four
    // int8 codes each (code `i` in byte `i % 4` of word `w = i / 4`, the DP4A pack the flash and
    // `pool_fill` read); re-laid position-major `[s][kvh][i]`
    let kp = cap.stage_k.1.cast::<u32>();
    let mut k = vec![0i8; n * kn];
    for kvh in 0..nkv {
        for w in 0..hd / 4 {
            let row = (kvh * (hd / 4) + w) * tmax_;
            for s in 0..n {
                let word = *kp.add(row + s);
                for b in 0..4 {
                    let byte = (word >> (8 * b)) & 0xff;
                    k[s * kn + kvh * hd + w * 4 + b] = byte as u8 as i8;
                }
            }
        }
    }
    let sp = cap.stage_sk.1;
    let sk: Vec<f32> = (0..n * nkv)
        .map(|ix| {
            let (s, kvh) = (ix / nkv, ix % nkv);
            *sp.add(kvh * tmax_ + s)
        })
        .collect();
    let vp = cap.stage_v.1.cast::<u16>();
    let mut v = vec![0f32; n * kn];
    for s in 0..n {
        for kvh in 0..nkv {
            for i in 0..hd {
                let h = *vp.add((kvh * tmax_ + s) * hd + i);
                v[s * kn + kvh * hd + i] = crate::serve::model::f16_to_f32(h);
            }
        }
    }
    cap.taken = Some(crate::serve::kv_twobackend::AttentionCapture {
        layer: cap.layer,
        pos: cap.pos,
        nh,
        nkv,
        hd,
        scale: 1.0f32 / (hd as f32).sqrt(),
        q,
        att,
        gate,
        k,
        sk,
        v,
    });
    eprintln!(
        "[capture] attention read at layer {} pos {}: {nh} heads over {n} positions taken (the \
query rows, the pre-gate readout, the gate, the K/V planes)",
        cap.layer, cap.pos
    );
}

pub(crate) fn dump_stage(kind: u32, layer: usize, pos: usize, v: &[f64]) {
    use std::io::Write;
    static DUMP: std::sync::OnceLock<StageDump> = std::sync::OnceLock::new();
    let Some(dump) = DUMP.get_or_init(|| {
        let path = std::env::var("SERVEFOLD_DUMP_LAYERS").ok()?;
        let from = std::env::var("SERVEFOLD_DUMP_FROM")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .unwrap_or_else(|e| panic!("SERVEFOLD_DUMP_LAYERS={path}: {e}"));
        Some(std::sync::Mutex::new((std::io::BufWriter::new(f), from)))
    }) else {
        return;
    };
    let mut w = dump
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if pos < w.1 {
        return;
    }
    // Orca item 633: `SERVEFOLD_DUMP_LAYERS_ONLY=3,7` / `SERVEFOLD_DUMP_KINDS=0,3` narrow the dump
    // to the named layers and stages (read once), so a whole-prompt walk of the attention layers
    // fits on disk and the FIRST differing position can be found from position 0
    static ONLY: OnceLock<(Vec<usize>, Vec<u32>)> = OnceLock::new();
    let (layers_only, kinds_only) = ONLY.get_or_init(|| {
        let nums = |k: &str| -> Vec<u64> {
            std::env::var(k)
                .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
                .unwrap_or_default()
        };
        let layers: Vec<usize> = nums("SERVEFOLD_DUMP_LAYERS_ONLY")
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let kinds = nums("SERVEFOLD_DUMP_KINDS")
            .into_iter()
            .map(|x| x as u32)
            .collect();
        (layers, kinds)
    });
    if (!layers_only.is_empty() && !layers_only.contains(&layer))
        || (!kinds_only.is_empty() && !kinds_only.contains(&kind))
    {
        return;
    }
    let mut rec = Vec::with_capacity(16 + v.len() * 8);
    rec.extend_from_slice(&(pos as u32).to_le_bytes());
    rec.extend_from_slice(&(layer as u32).to_le_bytes());
    rec.extend_from_slice(&kind.to_le_bytes());
    rec.extend_from_slice(&(v.len() as u32).to_le_bytes());
    for x in v {
        rec.extend_from_slice(&x.to_bits().to_le_bytes());
    }
    let _ = w.0.write_all(&rec);
}

fn dbg_face(v: &Proj) -> String {
    // f16 bits → f32 (`model::tensors` is private to `model`); the sign/exp/mantissa walk keeps
    // inf and NaN distinguishable, which is the whole point here.
    let f16 = |h: u16| -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1f) as u32;
        let mant = (h & 0x3ff) as u32;
        match exp {
            0 => f32::from_bits(sign) * (mant as f32) * 2f32.powi(-24),
            31 => f32::from_bits(sign | 0x7f800000 | (mant << 13)),
            e => f32::from_bits(sign | ((e + 112) << 23) | (mant << 13)),
        }
    };
    if v.rowh.is_empty() {
        format!(
            "no rowh (rown {} B ty {}, rowq {} B, cpu {} B)",
            v.rown.len(),
            v.rown_ty,
            v.rowq.len(),
            v.cpu.len()
        )
    } else {
        let (k, m) = (v.k, v.m);
        let mut badv = 0usize;
        let mut badrows = 0usize;
        let mut mx = 0f32;
        for r in 0..m {
            let mut b = 0usize;
            for &h in &v.rowh[r * k..(r + 1) * k] {
                let f = f16(h);
                if f.is_finite() {
                    mx = mx.max(f.abs());
                } else {
                    b += 1;
                }
            }
            badv += b;
            if b > 0 {
                badrows += 1;
            }
        }
        format!("rowh {m}x{k}: max |v| {mx:.3e} nonfinite {badv} in {badrows} rows")
    }
}

// ── THE QWEN4 DEVICE TESTS ───────────────────────────────────────────────────────────────────────

#[cfg(all(test, feature = "gpu"))]
mod qwen4_device_tests {
    use super::*;
    use crate::serve::model::kv_tier;
    use crate::serve::model::{cpu_step_qwen4exp, load_model_qwen4exp_gguf, Qwen4State};
    use std::path::PathBuf;

    fn fixtures() -> PathBuf {
        let dir = std::env::var("PEREGRINE_GGUF_FIXTURES")
            .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models/fixtures".into());
        PathBuf::from(dir)
    }

    fn fixture1() -> String {
        fixtures()
            .join("tiny-qwen4-00001-of-00002.gguf")
            .to_string_lossy()
            .into_owned()
    }

    /// **THE QSA CUT IN ISOLATION AT THE REAL MODEL'S DIMS** — `idx_topk` alone against
    /// synthetic planes (nh 64, nb 12288, kpool 4, one complete pool at pos 3): the served
    /// walk's first non-finite traces to this cut, so the cut must stand on its own. kept is
    /// marker-filled; the winner must be pool 0 (`kept[0] = 0` for every head), the winner
    /// struck (`scores[0] = −1e30`), and `nkept = 1`. Env knobs (SERVEFOLD_TOPK_NH/NB/POOLS/
    /// POS/SCORE0/NOFILL/NSCORES) shrink the shape for the bisect. Skips without a Vulkan
    /// device.
    #[test]
    fn idx_topk_isolation_at_real_dims() {
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        let envu32 = |k: &str, d: u32| -> u32 {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let (nh, nb) = (
            envu32("SERVEFOLD_TOPK_NH", 64),
            envu32("SERVEFOLD_TOPK_NB", 12288),
        );
        let kpool = 4u32;
        let top_pools = envu32("SERVEFOLD_TOPK_POOLS", 2);
        let pos = envu32("SERVEFOLD_TOPK_POS", 3);
        let score0: f32 = std::env::var("SERVEFOLD_TOPK_SCORE0")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5);
        let nscores = envu32("SERVEFOLD_TOPK_NSCORES", 1) as usize;
        let nofill = std::env::var("SERVEFOLD_TOPK_NOFILL").is_ok();
        let n_pool = (pos + 1) / kpool;
        let vk = unsafe { Vk::load() }.unwrap();
        let hostbuf = |bytes: usize| -> (Handle, *mut u8) {
            let (b, m) = unsafe {
                vk.buffer(
                    bytes.max(4) as u64,
                    BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
                    MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
                )
            }
            .expect("host-visible alloc");
            let p = unsafe { vk.map(m) }.cast::<u8>();
            (b, p)
        };
        let (scores_h, scores_p) = hostbuf(nb as usize * 4);
        let (params_h, params_p) = hostbuf(8);
        let (kept_h, kept_p) = hostbuf(nh as usize * nb as usize * 4);
        let (nk_h, nk_p) = hostbuf(nh as usize * 4);
        let (pairf_h, _pairf_p) = hostbuf(64 * 4);
        let (pairu_h, _pairu_p) = hostbuf(65 * 4);
        let sp = scores_p.cast::<f32>();
        for (i, v) in (0..nscores)
            .map(|i| (i, score0 * (1.0 - i as f32 * 0.1)))
            .collect::<Vec<_>>()
        {
            unsafe { *sp.add(i) = v };
        }
        let pp = params_p.cast::<u32>();
        unsafe {
            *pp.add(0) = pos;
            *pp.add(1) = 7;
        }
        let kp = kept_p.cast::<u32>();
        if !nofill {
            for i in 0..nh as usize * nb as usize {
                unsafe { *kp.add(i) = 0xABAB_ABAB };
            }
        }
        let np = nk_p.cast::<u32>();
        for i in 0..nh as usize {
            unsafe { *np.add(i) = 0x7777_7777 };
        }
        let g = GpuCtx {
            vk: &vk,
            stage_buf: Handle::default(),
            stage_ptr: std::ptr::null_mut(),
            alloc: std::cell::Cell::new(0),
            charts: std::cell::Cell::new(0),
            tl_taken: std::cell::Cell::new(0),
            disk_bytes: std::cell::Cell::new(0),
        };
        let scan = unsafe {
            make_step_named(
                &g,
                &apeiron::gpu::nn::idx_pair_scan_bytes(nh, nb, top_pools, kpool),
                &[scores_h, params_h, kept_h, nk_h, pairf_h, pairu_h],
                1,
                1,
                "idx_pair_scan_isolation",
            )
        };
        let fold = unsafe {
            make_step_named(
                &g,
                &apeiron::gpu::nn::idx_pair_fold_bytes(nh, nb, top_pools, kpool),
                &[scores_h, params_h, kept_h, nk_h, pairf_h, pairu_h],
                1,
                1,
                "idx_pair_fold_isolation",
            )
        };
        let cb = unsafe { vk.reusable_command_buffer() };
        unsafe {
            vk.begin(cb);
            rec_step(&vk, cb, &scan);
            rec_step(&vk, cb, &fold);
            check((vk.end_cb)(cb), "vkEndCommandBuffer");
            vk.submit_wait(cb);
        }
        // the cut: ntop = min(n_pool, top_pools) winners at kept[h·nb + j], the tail entry at
        // ntop when positions survive past the last complete pool, nkept = ntop + tail.
        let ntop = n_pool.min(top_pools) as usize;
        let has_tail = (n_pool * kpool) < (pos + 1);
        let nk_exp = ntop as u32 + u32::from(has_tail);
        let mut bad = 0usize;
        for h in 0..nh as usize {
            for j in 0..ntop {
                let want = j as u32; // ascending scores: pool j wins slot j
                let got = unsafe { *kp.add(h * nb as usize + j) };
                if got != want {
                    if bad < 4 {
                        eprintln!("kept[{h}][{j}] = {got} (0x{got:08X}), want {want}");
                    }
                    bad += 1;
                }
            }
            if has_tail && unsafe { *kp.add(h * nb as usize + ntop) } != n_pool {
                bad += 1;
            }
            let got_nk = unsafe { *np.add(h) };
            if got_nk != nk_exp {
                if bad < 8 {
                    eprintln!("nkept[{h}] = {got_nk}, want {nk_exp}");
                }
                bad += 1;
            }
        }
        let struck = unsafe { *sp.add(0) };
        assert_eq!(bad, 0, "{bad} wrong kept/nkept entries at pos {pos}");
        assert_eq!(struck, -1.0e30, "scores[0] must be struck, got {struck}");
        eprintln!("idx_topk isolation clean: nh {nh} nb {nb} pos {pos} score0 {score0} nscores {nscores} nofill {nofill}");
    }

    /// **THE CUT'S FOLD SCRATCH IS NEVER READ UNDEFINED OR STALE** — the sentinel kernel
    /// ([`apeiron::gpu::nn::idx_pair_sentinel_bytes`], the cut's own scratch shape, 64
    /// lanes) fills the fold-handoff buffers with (f32::MAX, 0xFFFF_FFFF) IMMEDIATELY BEFORE
    /// the cut in the same command buffer, so any pair the cut's fold reads without the cut's
    /// scan having written it holds a value that beats every real score and a dead index: the
    /// kept list would carry the poison and the test fails. This is the pin for the 07cb7433
    /// class of bug — undefined handoff scratch read as winners — and for this driver's
    /// lost shared-array form of the same handoff (MEASURED 2026-12-09: the pos-7 isolation
    /// run picked pool 1 over pool 0, the slot-rotated form failed identically, and the
    /// global-scratch handoff is correct). Runs at the real dims (nh 64, nb 12288, pos 7 →
    /// two complete pools, two winners, no tail). Skips without a Vulkan device.
    #[test]
    fn idx_topk_fold_sentinel_before_dispatch() {
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        let (nh, nb, kpool, top_pools, pos) = (64u32, 12288u32, 4u32, 2u32, 7u32);
        let vk = unsafe { Vk::load() }.unwrap();
        let hostbuf = |bytes: usize| -> (Handle, *mut u8) {
            let (b, m) = unsafe {
                vk.buffer(
                    bytes.max(4) as u64,
                    BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
                    MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
                )
            }
            .expect("host-visible alloc");
            let p = unsafe { vk.map(m) }.cast::<u8>();
            (b, p)
        };
        let (scores_h, scores_p) = hostbuf(nb as usize * 4);
        let (params_h, params_p) = hostbuf(8);
        let (kept_h, kept_p) = hostbuf(nh as usize * nb as usize * 4);
        let (nk_h, nk_p) = hostbuf(nh as usize * 4);
        let (pairf_h, _pairf_p) = hostbuf(64 * 4);
        let (pairu_h, _pairu_p) = hostbuf(64 * 4);
        let (scratch_h, _scratch_p) = hostbuf(16);
        // pool 0 the winner, pool 1 the runner-up, everything else a clear also-ran: two
        // passes, both winners real, a poisoned slot beats both
        let sp = scores_p.cast::<f32>();
        for i in 0..nb as usize {
            let v = match i {
                0 => 0.5f32,
                1 => 0.4,
                _ => 0.25,
            };
            unsafe { *sp.add(i) = v };
        }
        let pp = params_p.cast::<u32>();
        unsafe {
            *pp.add(0) = pos;
            *pp.add(1) = 7;
        }
        let kp = kept_p.cast::<u32>();
        for i in 0..nh as usize * nb as usize {
            unsafe { *kp.add(i) = 0xABAB_ABAB };
        }
        let np = nk_p.cast::<u32>();
        for i in 0..nh as usize {
            unsafe { *np.add(i) = 0x7777_7777 };
        }
        let g = GpuCtx {
            vk: &vk,
            stage_buf: Handle::default(),
            stage_ptr: std::ptr::null_mut(),
            alloc: std::cell::Cell::new(0),
            charts: std::cell::Cell::new(0),
            tl_taken: std::cell::Cell::new(0),
            disk_bytes: std::cell::Cell::new(0),
        };
        let sentinel = unsafe {
            make_step_named(
                &g,
                &apeiron::gpu::nn::idx_pair_sentinel_bytes(64),
                &[pairf_h, pairu_h, scratch_h],
                1,
                1,
                "idx_pair_sentinel",
            )
        };
        let scan = unsafe {
            make_step_named(
                &g,
                &apeiron::gpu::nn::idx_pair_scan_bytes(nh, nb, top_pools, kpool),
                &[scores_h, params_h, kept_h, nk_h, pairf_h, pairu_h],
                1,
                1,
                "idx_pair_scan_sentinel",
            )
        };
        let fold = unsafe {
            make_step_named(
                &g,
                &apeiron::gpu::nn::idx_pair_fold_bytes(nh, nb, top_pools, kpool),
                &[scores_h, params_h, kept_h, nk_h, pairf_h, pairu_h],
                1,
                1,
                "idx_pair_fold_sentinel",
            )
        };
        let cb = unsafe { vk.reusable_command_buffer() };
        unsafe {
            vk.begin(cb);
            rec_step(&vk, cb, &sentinel);
            rec_step(&vk, cb, &scan);
            rec_step(&vk, cb, &fold);
            check((vk.end_cb)(cb), "vkEndCommandBuffer");
            vk.submit_wait(cb);
        }
        let n_pool = (pos + 1) / kpool; // 2
        let ntop = n_pool.min(top_pools) as usize; // 2
        let has_tail = (n_pool * kpool) < (pos + 1); // false
        let mut bad = 0usize;
        for h in 0..nh as usize {
            for j in 0..ntop {
                let want = j as u32;
                let got = unsafe { *kp.add(h * nb as usize + j) };
                if got != want {
                    if bad < 4 {
                        eprintln!("kept[{h}][{j}] = {got} (0x{got:08X}), want {want}");
                    }
                    bad += 1;
                }
            }
            let got_nk = unsafe { *np.add(h) };
            let want_nk = ntop as u32 + u32::from(has_tail);
            if got_nk != want_nk {
                if bad < 8 {
                    eprintln!("nkept[{h}] = {got_nk}, want {want_nk}");
                }
                bad += 1;
            }
        }
        assert_eq!(
            bad, 0,
            "{bad} wrong kept/nkept entries with the sentinel seeded"
        );
        let (s0, s1) = unsafe { (*sp.add(0), *sp.add(1)) };
        assert_eq!(s0, -1.0e30, "scores[0] must be struck, got {s0}");
        assert_eq!(s1, -1.0e30, "scores[1] must be struck, got {s1}");
        eprintln!(
            "idx_topk fold-sentinel clean: the fold read only scan-written pairs (nh {nh} nb {nb} pos {pos})"
        );
    }

    /// **THE DISPATCHED CUT AGAINST THE ONE-LANE CUT, TIMED AND THRESHOLD-CHECKED** — at the
    /// real indexer's shape (nh 16, kpool 4, top_pools 512) at the six positions bracketing
    /// the measured crossover (512, 1024, 1536, 2048, 2154, 4096 prompt tokens): the
    /// dispatched scan+fold pair (the pair split at every pool count — the serial-in-scan
    /// form is not dispatchable on this driver, see `idx_pair_scan_module`'s doc) runs on
    /// freshly filled strictly-descending scores against the kept one-lane form; BOTH paths
    /// must produce exactly the CPU reference's kept lists (strictly descending scores → pool
    /// j wins slot j, `nkept = n_top + tail`), and the threshold must pick the faster path at
    /// every printed size — the crossover is read off this printed table, threshold at the
    /// last serial-winning size. Wall time per variant (submit + wait + kernel) averages over
    /// repeated replays and lands on stderr as `idx_topk cut timing:` lines. Skips without a
    /// Vulkan device.
    #[test]
    fn idx_topk_cut_timings() {
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        let (nh, kpool, top_pools) = (16u32, 4u32, 512u32);
        let vk = unsafe { Vk::load() }.unwrap();
        let hostbuf = |bytes: usize| -> (Handle, *mut u8) {
            let (b, m) = unsafe {
                vk.buffer(
                    bytes.max(4) as u64,
                    BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
                    MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
                )
            }
            .expect("host-visible alloc");
            let p = unsafe { vk.map(m) }.cast::<u8>();
            (b, p)
        };
        let g = GpuCtx {
            vk: &vk,
            stage_buf: Handle::default(),
            stage_ptr: std::ptr::null_mut(),
            alloc: std::cell::Cell::new(0),
            charts: std::cell::Cell::new(0),
            tl_taken: std::cell::Cell::new(0),
            disk_bytes: std::cell::Cell::new(0),
        };
        for pos in [512u32, 1024, 1536, 2048, 2154, 4096] {
            // +1: the tail slot kept[h·nb + ntop] must fit the row, as the chain's
            // tmax-derived stride always does
            let nb = pos.div_ceil(kpool) + 1;
            let n_pool = ((pos + 1) / kpool) as usize;
            let ntop = (n_pool as u32).min(top_pools) as usize;
            let has_tail = (n_pool as u32 * kpool) < (pos + 1);
            let (s_h, s_p) = hostbuf(nb as usize * 4);
            let (p_h, p_p) = hostbuf(8);
            let (k_h, k_p) = hostbuf(nh as usize * nb as usize * 4);
            let (n_h, n_p) = hostbuf(nh as usize * 4);
            let (pf_h, _pf_p) = hostbuf(64 * 4);
            let (pu_h, _pu_p) = hostbuf(65 * 4);
            unsafe { *p_p.cast::<u32>().add(0) = pos };
            unsafe { *p_p.cast::<u32>().add(1) = 7 };
            let fill = |ptr: *mut u8| {
                let q = ptr.cast::<f32>();
                for i in 0..nb as usize {
                    unsafe { *q.add(i) = 1.0 - i as f32 * 1.0e-6 };
                }
            };
            let serial = unsafe {
                make_step_named(
                    &g,
                    &apeiron::gpu::nn::idx_topk_serial_bytes(nh, nb, top_pools, kpool),
                    &[s_h, p_h, k_h, n_h],
                    1,
                    1,
                    "idx_topk_serial",
                )
            };
            let scan = unsafe {
                make_step_named(
                    &g,
                    &apeiron::gpu::nn::idx_pair_scan_bytes(nh, nb, top_pools, kpool),
                    &[s_h, p_h, k_h, n_h, pf_h, pu_h],
                    1,
                    1,
                    "idx_pair_scan_bench",
                )
            };
            let fold = unsafe {
                make_step_named(
                    &g,
                    &apeiron::gpu::nn::idx_pair_fold_bytes(nh, nb, top_pools, kpool),
                    &[s_h, p_h, k_h, n_h, pf_h, pu_h],
                    1,
                    1,
                    "idx_pair_fold_bench",
                )
            };
            let run = |steps: &[&Step],
                       kptr: *mut u32,
                       nptr: *mut u32,
                       sptr: *mut f32,
                       cb: CommandBuffer|
             -> (Vec<u32>, Vec<u32>, Vec<f32>) {
                fill(sptr.cast());
                unsafe {
                    vk.begin(cb);
                    for s in steps {
                        rec_step(&vk, cb, s);
                    }
                    check((vk.end_cb)(cb), "vkEndCommandBuffer");
                    vk.submit_wait(cb);
                }
                (
                    unsafe { std::slice::from_raw_parts(kptr, nh as usize * nb as usize) }.to_vec(),
                    unsafe { std::slice::from_raw_parts(nptr, nh as usize) }.to_vec(),
                    unsafe { std::slice::from_raw_parts(sptr, ntop) }.to_vec(),
                )
            };
            let cb = unsafe { vk.reusable_command_buffer() };
            let (kept_s, nk_s, sc_s) = run(&[&serial], k_p.cast(), n_p.cast(), s_p.cast(), cb);
            let (kept_p, nk_p2, sc_p2) =
                run(&[&scan, &fold], k_p.cast(), n_p.cast(), s_p.cast(), cb);
            assert_eq!(kept_s, kept_p, "pos {pos}: the two cuts disagree on kept");
            assert_eq!(nk_s, nk_p2, "pos {pos}: the two cuts disagree on nkept");
            assert_eq!(
                sc_s, sc_p2,
                "pos {pos}: the two cuts disagree on the strikes"
            );
            for h in 0..nh as usize {
                for j in 0..ntop {
                    assert_eq!(
                        kept_s[h * nb as usize + j],
                        j as u32,
                        "pos {pos}: kept[{h}][{j}]"
                    );
                }
                let want = ntop as u32 + u32::from(has_tail);
                assert_eq!(nk_s[h], want, "pos {pos}: nkept[{h}]");
            }
            // the timing loop: fresh scores each rep, both dispatches bracketed separately;
            // three rounds, the MINIMUM round-mean per variant (min kills the scheduler noise
            // that swings these dispatches +-50% run to run)
            let reps = if pos >= 4096 { 10usize } else { 20 };
            let rounds = 3usize;
            let (mut best_s, mut best_p) = (f64::INFINITY, f64::INFINITY);
            for _ in 0..rounds {
                let (mut acc_s, mut acc_p) = (0f64, 0f64);
                for _ in 0..reps {
                    fill(s_p.cast());
                    unsafe {
                        vk.begin(cb);
                        rec_step(&vk, cb, &serial);
                        check((vk.end_cb)(cb), "vkEndCommandBuffer");
                    }
                    let t0 = std::time::Instant::now();
                    unsafe { vk.submit_wait(cb) };
                    acc_s += t0.elapsed().as_secs_f64();
                    unsafe {
                        vk.begin(cb);
                        rec_step(&vk, cb, &scan);
                        rec_step(&vk, cb, &fold);
                        check((vk.end_cb)(cb), "vkEndCommandBuffer");
                    }
                    let t1 = std::time::Instant::now();
                    unsafe { vk.submit_wait(cb) };
                    acc_p += t1.elapsed().as_secs_f64();
                }
                best_s = best_s.min(acc_s / reps as f64);
                best_p = best_p.min(acc_p / reps as f64);
            }
            let serial_us = best_s * 1e6;
            let split_us = best_p * 1e6;
            eprintln!(
                "idx_topk cut timing: pos {pos} n_pool {n_pool} ntop {ntop} serial {serial_us:.0}µs split {split_us:.0}µs ({rounds}x{reps} reps, min round-mean, submit+wait+kernel)"
            );
            // the dispatched threshold (crossover x 0.75, the owner's margin toward the
            // serial side) must pick the faster path at every printed size: the chosen
            // variant is the faster one, within the same 25% where the two forms tie
            let faster = serial_us.min(split_us);
            let chosen = if (n_pool as u32) <= apeiron::gpu::nn::IDX_SPLIT_MIN_POOLS {
                serial_us
            } else {
                split_us
            };
            assert!(
                chosen <= faster * 1.25,
                "pos {pos}: the dispatched threshold must pick the faster path (serial \
                 {serial_us:.0}µs vs split {split_us:.0}µs at {n_pool} pools, chosen \
                 {chosen:.0}µs, threshold {})",
                apeiron::gpu::nn::IDX_SPLIT_MIN_POOLS,
            );
        }
    }

    /// **THE QWEN4 HC DEVICE CHAIN AGAINST THE CPU REFERENCE.** The fixture loads the way the
    /// serving dispatch loads it (mirror off; the carrier only names the experts' role chart),
    /// and six decode tokens run through [`GpuDecode::step_qwen4`] beside
    /// [`cpu_step_qwen4exp`] on a fresh state. The grader is the pool's device tests' bar —
    /// worst |dev| <= 5% of the row scale — because the distance between the paths is exactly
    /// the two quantisations the pool chain's noise-floor note names: the device chart BUILT
    /// from the served f16 face (one added Q8 quantisation per dense projection) and the int8
    /// activation streams. Six tokens keeps the walk under the QSA indexer's bite point (the
    /// selection first drops a pool at the 8th position), so the device's dense attention is
    /// the same walk the CPU selection covers — like for like, stated rather than assumed.
    /// Skips without a Vulkan device, as the pool's device tests do.
    #[test]
    fn qwen4_device_chain_matches_the_cpu_hc_path() {
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        let m = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
        assert!(m.cfg.hc > 1, "fixture is not a qwen4exp hc model");
        let mut g = GpuDecode::new(&m, 64).expect("the qwen4 device context builds");
        let mut host = Qwen4Host::new(&m.cfg);
        let mut reft = Qwen4State::new(&m.cfg);
        let vocab = m.cfg.vocab.max(1);
        let toks: Vec<usize> = (0..6).map(|i| (i * 7 + 3) % vocab).collect();
        let mut worst_rel = 0f64;
        for (pos, &t) in toks.iter().enumerate() {
            let dev = g.step_qwen4(&m, &mut host, t, true).to_vec();
            let cpu = cpu_step_qwen4exp(&m, &mut reft, t);
            let scale = cpu.iter().fold(0f64, |a, &v| a.max(v.abs()));
            let worst = dev
                .iter()
                .zip(&cpu)
                .map(|(&d, &c)| (f64::from(d) - c).abs())
                .fold(0f64, f64::max);
            let (da, dv) = dev
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
            let (ca, cv) = cpu
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
            eprintln!(
                "[qwen4-gpu] pos {pos} tok {t}: worst |dev| {worst:.3e} of scale {:.3e} · device argmax {da} ({dv:.4}){} · cpu argmax {ca} ({cv:.4})",
                scale,
                if da == ca { " ==" } else { " !=" }
            );
            worst_rel = worst_rel.max(worst / scale.max(1e-9));
            assert!(
                worst <= 0.05 * scale,
                "device logits diverge from the CPU hc path at pos {pos}: worst |dev| {worst:.3e} over row scale {scale:.3e}"
            );
        }
        eprintln!("[qwen4-gpu] 6 tokens, worst relative deviation {worst_rel:.3e}");
    }

    /// **THE SAME CHAIN ON A TIERED MODEL** — the refusal this chain does not carry. The fixture
    /// loads under `SERVEFOLD_MOE_TIERS=1` with the device tier disabled
    /// (`SERVEFOLD_MOE_TIER0_BYTES=0`: the tiers' device budget defaults to the thesis' 8 GB,
    /// so without this the experts sit in tier 0 and nothing reaches disk), and the 1-byte
    /// per-layer CPU budget puts EVERY expert on disk. The context must BUILD (the dense chain
    /// refuses a tiered model outright; this one simply uploads no expert weights and serves
    /// the routed top-k at the host seam, where the tier fetch lives), and the same six-token
    /// grader runs against the SAME tiered model's CPU reference — so the fetch is on both
    /// sides and cancels. The env is process-global: the lock matches the tiers tests' own
    /// serialization rule.
    #[test]
    fn qwen4_device_chain_serves_a_tiered_model() {
        static TIERS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _gate = TIERS_LOCK.lock().unwrap();
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        std::env::set_var("SERVEFOLD_MOE_TIERS", "1");
        std::env::set_var("SERVEFOLD_MOE_TIER0_BYTES", "0");
        std::env::remove_var("SERVEFOLD_VRAM_POOL");
        let m = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
        std::env::remove_var("SERVEFOLD_MOE_TIERS");
        std::env::remove_var("SERVEFOLD_MOE_TIER0_BYTES");
        assert!(
            m.layers.iter().all(|l| l.has_on_disk_experts()),
            "the 1-byte tier budget must put every expert on disk for this test to mean anything"
        );
        let mut g = GpuDecode::new(&m, 64).expect(
            "the tiered qwen4 context builds — on-disk experts must not refuse the hc chain",
        );
        let mut host = Qwen4Host::new(&m.cfg);
        let mut reft = Qwen4State::new(&m.cfg);
        let vocab = m.cfg.vocab.max(1);
        let toks: Vec<usize> = (0..6).map(|i| (i * 7 + 3) % vocab).collect();
        for (pos, &t) in toks.iter().enumerate() {
            let dev = g.step_qwen4(&m, &mut host, t, true).to_vec();
            let cpu = cpu_step_qwen4exp(&m, &mut reft, t);
            let scale = cpu.iter().fold(0f64, |a, &v| a.max(v.abs()));
            let worst = dev
                .iter()
                .zip(&cpu)
                .map(|(&d, &c)| (f64::from(d) - c).abs())
                .fold(0f64, f64::max);
            eprintln!(
                "[qwen4-gpu tiers] pos {pos} tok {t}: worst |dev| {worst:.3e} of scale {:.3e}",
                scale
            );
            assert!(
                worst <= 0.05 * scale,
                "tiered device logits diverge from the CPU hc path at pos {pos}: worst |dev| {worst:.3e} over row scale {scale:.3e}"
            );
        }
    }

    /// **THE SAME CHAIN PAST THE QSA INDEXER'S BITE.** Twelve tokens on the SAME fixture — the
    /// attention layer's selection first DROPS a pool at position 7 (n = 8 = two pools of four,
    /// top_k 4 → one pool kept, tail empty), so from there the device chain's attention covers
    /// only the POOLS the device indexer scored best, exactly the set the CPU `qsa_select`
    /// returns. Below the bite the selection covers every position and this test is the first
    /// one's twin; the point is the seven positions after it, where the indexer kernels
    /// (append, pooled-key build, score, cut) and the knot flash at `blk = kpool` are what is
    /// under test — the selection REPLACES the causal mask on both sides, and a pool the
    /// device's int8-chart scores ranked differently than the CPU's f64 scores is a REAL
    /// divergence this grader refuses, not a noise-floor event. Same bar as the two tests
    /// above: worst |dev| ≤ 5% of the row scale, the pool graders' hardware-calibrated floor
    /// for two int8 quantisations (measured ≈ 1.7% on the 3060; 5% is the bar with headroom —
    /// the old "max relative deviation under 0.1" explodes on a near-zero reference row).
    /// Skips without a Vulkan device.
    #[test]
    fn qwen4_device_chain_matches_the_cpu_past_the_qsa_bite() {
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        let m = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
        assert_eq!(
            m.cfg.compress,
            vec![0, 0, 0, 4],
            "the fixture's indexer is layer 3"
        );
        let mut g = GpuDecode::new(&m, 64).expect("the qwen4 device context builds");
        let mut host = Qwen4Host::new(&m.cfg);
        let mut reft = Qwen4State::new(&m.cfg);
        let vocab = m.cfg.vocab.max(1);
        // twelve tokens: positions 0..12, the bite at pos 7 (two complete pools)
        let toks: Vec<usize> = (0..12).map(|i| (i * 7 + 3) % vocab).collect();
        let mut worst_rel = 0f64;
        for (pos, &t) in toks.iter().enumerate() {
            let cpu = cpu_step_qwen4exp(&m, &mut reft, t);
            let dev = g.step_qwen4(&m, &mut host, t, true).to_vec();
            let scale = cpu.iter().fold(0f64, |a, &v| a.max(v.abs()));
            let worst = dev
                .iter()
                .zip(&cpu)
                .map(|(&d, &c)| (f64::from(d) - c).abs())
                .fold(0f64, f64::max);
            let (da, dv) = dev
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
            let (ca, cv) = cpu
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
            eprintln!(
                "[qwen4-gpu bite] pos {pos} tok {t}: worst |dev| {worst:.3e} of scale {:.3e} · device argmax {da} ({dv:.4}){} · cpu argmax {ca} ({cv:.4})",
                scale,
                if da == ca { " ==" } else { " !=" }
            );
            worst_rel = worst_rel.max(worst / scale.max(1e-9));
            assert!(
                worst <= 0.05 * scale,
                "device logits diverge from the CPU hc path at pos {pos} (past the QSA bite \
from pos 7): worst |dev| {worst:.3e} over row scale {scale:.3e}"
            );
        }
        eprintln!(
            "[qwen4-gpu bite] 12 tokens (7 past the bite), worst relative deviation {worst_rel:.3e}"
        );
    }

    /// **THE GPU-ONLY RELEASE'S CONTRACT, ON THE FIXTURE.** `SERVEFOLD_GPU_ONLY=1` used to refuse
    /// this chain outright whenever an expert was resident; the chain now releases the
    /// device-only roles' CPU faces after the upload (`release_qwen4_device_only_faces`,
    /// engine.rs) and keeps every face a host seam reads. This test loads the way the serving
    /// dispatch loads it, builds the device context under the flag (which `new_qwen4` no longer
    /// refuses), takes the CPU reference for one token BEFORE the release, and asserts the
    /// contract per role: every seam-read projection keeps exactly the CPU face it loaded with
    /// (the hc mixers' and head mixer's faces through `hc_mix`, the router, the shared gate, the
    /// PLE projections, every resident expert's row charts through `routed_expert_weights`) and
    /// every device-only projection — attention q/k/v/o, the QSA indexer, the delta-net
    /// projections and its conv, the shared pair, the lm head — has none (`rowh`/`rown` empty,
    /// `served_cpu_face()` None). Prints the bytes released per role, the rows the desktop run
    /// reads beside its `SERVEFOLD_MEM=1` report. Then one token through `step_qwen4` against
    /// the pre-release reference at the module's 5% bar: the released model is the served model.
    /// The accounting and the asserts run without a device; the context build and the step skip
    /// without Vulkan, as the module's other tests do. Env is process-global: the lock matches
    /// the tiers tests' serialization rule.
    #[test]
    fn qwen4_gpu_only_release_keeps_seam_faces_and_sheds_device_only_faces() {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _gate = LOCK.lock().unwrap();
        std::env::set_var("SERVEFOLD_GPU_ONLY", "1");
        let mut m = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
        assert!(m.cfg.hc > 1, "fixture is not a qwen4exp hc model");
        let has_vk = unsafe { Vk::load() }.is_ok();
        let mut g = if has_vk {
            Some(
                GpuDecode::new(&m, 64)
                    .expect("the qwen4 device context builds under SERVEFOLD_GPU_ONLY"),
            )
        } else {
            eprintln!("qwen4 device test: no Vulkan device — the release asserts, the step skips");
            None
        };
        // the CPU reference is taken BEFORE the release: under the flag the CPU paths are
        // refused exactly because the faces this release sheds are the ones they stream
        let vocab = m.cfg.vocab.max(1);
        let ref_tok = (3 * 7 + 3) % vocab;
        let mut reft = Qwen4State::new(&m.cfg);
        let ref_logits = cpu_step_qwen4exp(&m, &mut reft, ref_tok);
        let ref_scale = ref_logits.iter().fold(0f64, |a, &v| a.max(v.abs()));
        std::env::remove_var("SERVEFOLD_GPU_ONLY");

        // One probe entry per projection role: (path, seam-read?, served face, rowh B, rown B,
        // conv B). The seam set is `step_qwen4`'s reads, role by role — the walk runs BEFORE the
        // release and again after it, and the two lists are compared entry by entry.
        type ProbeFace = (String, bool, Option<&'static str>, usize, usize, usize);

        fn probe_faces(m: &Model) -> Vec<ProbeFace> {
            let mut v: Vec<ProbeFace> = Vec::new();
            let push = |v: &mut Vec<_>, n: &str, seam: bool, p: &Proj, conv: usize| {
                v.push((
                    n.to_string(),
                    seam,
                    p.served_cpu_face(),
                    p.rowh.len() * 2,
                    p.rown.len(),
                    conv,
                ));
            };
            for (li, l) in m.layers.iter().enumerate() {
                let hcw = l.hc.as_ref().expect("qwen4 block without hc modules");
                for (n, p) in [
                    ("hc.attn.up", &hcw.attn.up),
                    ("hc.attn.down_inject", &hcw.attn.down_inject),
                    ("hc.ffn.up", &hcw.ffn.up),
                    ("hc.ffn.down_inject", &hcw.ffn.down_inject),
                    ("router", &l.router),
                    ("shared_gate", &l.shared_gate),
                ] {
                    push(&mut v, &format!("L{li}:{n}"), true, p, 0);
                }
                if let Some(pl) = &l.ple {
                    for (n, p) in [("ple.key", &pl.key), ("ple.value", &pl.value)] {
                        push(&mut v, &format!("L{li}:{n}"), true, p, 0);
                    }
                }
                for (ei, s) in l.experts.iter().enumerate() {
                    if let Some(w) = s.resident() {
                        for (n, p) in [("gateup", &w.gateup), ("down", &w.down)] {
                            push(&mut v, &format!("L{li}:expert{ei}:{n}"), true, p, 0);
                        }
                    }
                }
                for (n, p) in [
                    ("qkv", &l.qkv),
                    ("o", &l.o),
                    ("gateup", &l.gateup),
                    ("down", &l.down),
                ] {
                    push(&mut v, &format!("L{li}:{n}"), false, p, 0);
                }
                if let Some(ix) = &l.idx {
                    for (n, p) in [("idx.q", &ix.q), ("idx.k", &ix.k)] {
                        push(&mut v, &format!("L{li}:{n}"), false, p, 0);
                    }
                }
                if let Some(d) = &l.dn {
                    for (n, p) in [
                        ("dn.qkv", &d.qkv),
                        ("dn.z", &d.z),
                        ("dn.beta", &d.beta),
                        ("dn.alpha", &d.alpha),
                        ("dn.out", &d.out),
                    ] {
                        push(&mut v, &format!("L{li}:{n}"), false, p, 0);
                    }
                    v.push((
                        format!("L{li}:dn.conv1d"),
                        false,
                        None,
                        0,
                        0,
                        d.conv1d.len() * 4,
                    ));
                }
                if let Some(sh) = &l.shared {
                    for (n, p) in [("shared.gateup", &sh.gateup), ("shared.down", &sh.down)] {
                        push(&mut v, &format!("L{li}:{n}"), false, p, 0);
                    }
                }
            }
            if let Some(lm) = &m.lm {
                push(&mut v, "lm-head", false, lm, 0);
            }
            let head = m.head_hc.as_ref().expect("qwen4 without the head hc mixer");
            for (n, p) in [
                ("head_hc.up", &head.up),
                ("head_hc.down_inject", &head.down_inject),
            ] {
                push(&mut v, n, true, p, 0);
            }
            v
        }
        let before = probe_faces(&m);

        // ── THE RELEASE ────────────────────────────────────────────────────────────────────────
        // the pool-OFF contract (keep_shared_for_pool = false): the pool-on contract — the
        // shared face kept for the lazy ride — is
        // `qwen4_pool_arms_after_the_gpu_only_release_and_serves_the_first_request` below.
        let shed = crate::serve::model::release_qwen4_device_only_faces(&mut m, false);
        let total: usize = shed.iter().map(|(_, b)| b).sum();
        for (role, b) in &shed {
            eprintln!("[gpu-only-fixture] {role:<16} {b:>10} B released");
        }
        eprintln!(
            "[gpu-only-fixture] total released {} B ({:.3} GiB)",
            total,
            total as f64 / (1 << 30) as f64
        );

        // the contract, entry by entry: a seam-read projection serves the SAME face it loaded
        // with; a device-only projection has none — rowh/rown emptied, the conv released
        let after = probe_faces(&m);
        assert_eq!(
            before.len(),
            after.len(),
            "the probe walked a different role set after the release"
        );
        let (mut seam_held, mut seam_checked, mut shed_checked) = (0usize, 0usize, 0usize);
        for ((path, seam, face, rowh, rown, conv), (path2, seam2, face2, rowh2, rown2, conv2)) in
            before.iter().zip(after.iter())
        {
            assert_eq!(path, path2, "probe order drifted");
            assert_eq!(seam, seam2, "{path}: seam flag drifted");
            if *seam {
                assert_eq!(
                    face, face2,
                    "{path}: the seam-read projection's CPU face changed"
                );
                assert_eq!(
                    (rowh, rown),
                    (rowh2, rown2),
                    "{path}: its face bytes changed"
                );
                if face.is_some() {
                    seam_held += 1;
                }
                seam_checked += 1;
            } else {
                assert!(
                    face2.is_none() && *rowh2 == 0 && *rown2 == 0 && *conv2 == 0,
                    "{path}: a device-only projection kept a CPU face (face {:?}, rowh {rowh2} B, \
rown {rown2} B, conv {conv2} B; before: face {face:?}, rowh {rowh} B, rown {rown} B, conv {conv} B)",
                    face2
                );
                shed_checked += 1;
            }
        }
        // non-vacuity: the keep list held real faces on this fixture, something was released,
        // and the fixture actually carries device-only projections to shed
        assert!(
            seam_checked > 0 && seam_held > 0,
            "the fixture carried no seam-read faces"
        );
        assert!(
            shed_checked > 0,
            "the fixture carried no device-only projections"
        );
        assert!(total > 0, "the release freed nothing on the fixture");
        eprintln!(
            "[gpu-only-fixture] {seam_held}/{seam_checked} seam-read projections hold their \
faces; {shed_checked} device-only roles are faceless"
        );

        // the released model is the served model: one token through the device chain against the
        // pre-release CPU reference, the module's 5% quantisation bar
        if let (Some(g), true) = (g.as_mut(), has_vk) {
            let mut host = Qwen4Host::new(&m.cfg);
            let dev = g.step_qwen4(&m, &mut host, ref_tok, true).to_vec();
            let worst = dev
                .iter()
                .zip(&ref_logits)
                .map(|(&d, &c)| (f64::from(d) - c).abs())
                .fold(0f64, f64::max);
            eprintln!(
                "[qwen4-gpu gpu-only] released model, 1 token: worst |dev| {worst:.3e} of scale \
{ref_scale:.3e}"
            );
            assert!(
                worst <= 0.05 * ref_scale,
                "the released model's device logits diverge from the pre-release CPU reference: \
worst |dev| {worst:.3e} over row scale {ref_scale:.3e}"
            );
        }
    }

    /// Copy `bytes` out of a device buffer (the chain's `dev` buffers carry TRANSFER_SRC)
    /// through one copy into a fresh host-visible buffer.
    fn copy_out(g: &GpuDecode, src: Handle, bytes: usize) -> Vec<u8> {
        let vk = &g.vk;
        let (dst, mem) = unsafe {
            vk.buffer(
                bytes as u64,
                BUFFER_USAGE_TRANSFER_DST,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
        }
        .expect("host-visible copy-out buffer");
        let p = unsafe { vk.map(mem) }.cast::<u8>();
        let cb = unsafe { vk.command_buffer() };
        unsafe {
            vk.begin(cb);
            let r = BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: bytes as u64,
            };
            (vk.copy_buffer)(cb, src, dst, 1, &r);
            check((vk.end_cb)(cb), "vkEndCommandBuffer");
            vk.submit_wait(cb);
        }
        unsafe { std::slice::from_raw_parts(p, bytes) }.to_vec()
    }

    /// Fill a device buffer (TRANSFER_DST) with one repeated byte through a mapped staging
    /// buffer.
    fn fill_dev(vk: &Vk, dst: Handle, byte: u8, bytes: usize) {
        let (src, mem) = unsafe {
            vk.buffer(
                bytes as u64,
                BUFFER_USAGE_TRANSFER_SRC,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
        }
        .expect("staging buffer");
        unsafe { std::ptr::write_bytes(vk.map(mem).cast::<u8>(), byte, bytes) };
        let cb = unsafe { vk.command_buffer() };
        unsafe {
            vk.begin(cb);
            let r = BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: bytes as u64,
            };
            (vk.copy_buffer)(cb, src, dst, 1, &r);
            check((vk.end_cb)(cb), "vkEndCommandBuffer");
            vk.submit_wait(cb);
        }
    }

    fn bytes_u32(b: &[u8]) -> &[u32] {
        assert_eq!(b.len() % 4, 0);
        unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<u32>(), b.len() / 4) }
    }

    fn bytes_f32(b: &[u8]) -> &[f32] {
        assert_eq!(b.len() % 4, 0);
        unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<f32>(), b.len() / 4) }
    }

    fn medium_fixture() -> Option<String> {
        let path = std::env::var("PEREGRINE_MEDIUM_GGUF").unwrap_or_else(|_| {
            "/home/ctown-admin/factory/peewee-notes/gpuprofbox/\
medium-qwen4-00001-of-00002.gguf"
                .into()
        });
        std::path::Path::new(&path).exists().then_some(path)
    }

    /// **EVERY STEP THE CHAIN RECORDS BINDS EXACTLY ITS MODULE** — the walk of recorded
    /// steps (`Qwen4Chain.walk`, retained before the node lists are forgotten) against each
    /// step's module binding count. A step recorded with FEWER handles than its SPIR-V
    /// declares renumbered every later binding — `idx_pair_scan` once bound kept/nkept to
    /// the pair scratch and left pairf/pairu undeclared — so every recorded step must carry
    /// handle count == binding count. [`Vk::ssbo_set_checked`] refuses an under-bind at
    /// record time; this walk is the proof the recorded chain came out clean. Skips without
    /// a Vulkan device.
    #[test]
    fn chain_steps_bind_their_modules() {
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        let m = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
        let g = GpuDecode::new(&m, 64).expect("the qwen4 device context builds");
        let q4 = g.q4.as_ref().expect("the qwen4 chain");
        assert!(!q4.walk.is_empty(), "the chain recorded no steps to walk");
        let first_bad = q4.walk.iter().find(|s| s.bufs != s.decls);
        assert!(
            first_bad.is_none(),
            "step '{}' records {} handles for a module declaring {} storage bindings",
            first_bad.as_ref().map(|s| s.name).unwrap_or(""),
            first_bad.as_ref().map(|s| s.bufs).unwrap_or(0),
            first_bad.as_ref().map(|s| s.decls).unwrap_or(0),
        );
        // the audit is only meaningful if the cut itself was among the walked steps
        assert!(
            q4.walk.iter().any(|s| s.name == "idx_pair_scan"),
            "the chain never recorded idx_pair_scan — the audit walked nothing"
        );
        eprintln!(
            "chain binding audit clean: {} recorded steps, every handle count == its module \
binding count",
            q4.walk.len()
        );
    }

    /// **THE CHAIN'S KEPT INDICES ARE THE CPU TOP-K, EXACTLY, AT BOTH SIDES OF THE
    /// CROSSOVER** — the served chain's own recording path ([`GpuDecode::step_qwen4`], not
    /// a hand-made six-handle command buffer) stepped a token to 550 positions (137
    /// complete pools, at or below `IDX_SPLIT_MIN_POOLS`) and to 2,154
    /// (538 pools, above it — the pair split runs at every pool count now), then the
    /// retained indexer view is copied out and the kept lists compared against the CPU
    /// selection rules (`qsa_select`): the top `idx_top_k / kpool` pools by score, ties to
    /// the LOWER pool id, the incomplete tail unconditionally kept, `nkept = n_top + tail`.
    /// The graded scores are the CHAIN's own (`iscores`) — the combining fold strikes its
    /// winners in place (exactly `n_top` of them at every pool count), so where the copy
    /// carries those strikes the strike set IS the pick set and the kept lists grade
    /// against it (the strikes and the kept writes are different code paths of the same
    /// kernel); where the scores carry no strikes the copied ranks are the true ones and
    /// the CPU top-k grades directly. This pins the CUT, not the scorer. Runs on the box's
    /// medium
    /// real-shape fixture (the profile receipt's). Skips without a Vulkan device or the
    /// fixture.
    #[test]
    fn chain_kept_matches_cpu_topk_at_550_and_2154() {
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        let Some(path) = medium_fixture() else {
            eprintln!("medium fixture missing — skipping");
            return;
        };
        let m = load_model_qwen4exp_gguf(&path, Carrier::Q4, false);
        let mut g = GpuDecode::new(&m, 2200).expect("the qwen4 device context builds");
        let mut host = Qwen4Host::new(&m.cfg);
        let vocab = m.cfg.vocab.max(1);
        let filler = 42 % vocab;
        for &pos in &[550usize, 2154] {
            while host.pos < pos {
                let t = if host.pos == 0 { 7 % vocab } else { filler };
                g.step_qwen4(&m, &mut host, t, true);
            }
            // the step AT the position: its cut is what gets graded
            g.step_qwen4(&m, &mut host, filler, true);
            let q4 = g.q4.as_ref().expect("the qwen4 chain");
            let ix = q4
                .idx
                .as_ref()
                .expect("the fixture carries a QSA indexer layer");
            let n_pool = (pos as u32 + 1) / ix.kpool;
            let n_top = n_pool.min(ix.top_pools) as usize;
            let has_tail = (n_pool * ix.kpool) < (pos as u32 + 1);
            if pos == 550 {
                assert!(
                    n_pool <= IDX_SPLIT_MIN_POOLS,
                    "pos 550 must sit at or below the split crossover, got {n_pool} pools"
                );
            } else {
                assert!(
                    n_pool > IDX_SPLIT_MIN_POOLS,
                    "pos 2154 must sit above the split crossover, got {n_pool} pools"
                );
            }
            let scores = copy_out(&g, ix.iscores, ix.nb as usize * 4);
            let kept = copy_out(&g, ix.ikept, ix.nh as usize * ix.nb as usize * 4);
            let nkept = copy_out(&g, ix.inkept, ix.nh as usize * 4);
            let sc = bytes_f32(&scores);
            let kp = bytes_u32(&kept);
            let np = bytes_u32(&nkept);
            let mut bad = 0usize;
            // strike-aware grading: the serial cut strikes its winners IN the scores buffer,
            // the pair cut leaves them untouched
            let n_strikes = sc[..n_pool as usize]
                .iter()
                .filter(|&&v| v <= -1.0e29)
                .count();
            let want_sorted: Vec<u32> = if n_strikes == n_top {
                let mut struck: Vec<u32> =
                    (0..n_pool).filter(|&p| sc[p as usize] <= -1.0e29).collect();
                struck.sort_unstable();
                struck
            } else {
                assert_eq!(
                    n_strikes, 0,
                    "pos {pos}: {n_strikes} struck scores, expected 0 or {n_top}"
                );
                // the CPU rules: stable descending by score, ties keep the lower pool id
                let mut order: Vec<u32> = (0..n_pool).collect();
                order.sort_by(|&a, &b| sc[b as usize].total_cmp(&sc[a as usize]));
                order.truncate(n_top);
                order.sort_unstable();
                order
            };
            for h in 0..ix.nh as usize {
                let mut got_sorted: Vec<u32> =
                    kp[h * ix.nb as usize..h * ix.nb as usize + n_top].to_vec();
                got_sorted.sort_unstable();
                if got_sorted != want_sorted {
                    if bad < 8 {
                        eprintln!("pos {pos} kept[{h}] = {got_sorted:?}, want {want_sorted:?}");
                    }
                    bad += 1;
                }
                if has_tail {
                    let got = kp[h * ix.nb as usize + n_top];
                    if got != n_pool && bad < 8 {
                        eprintln!("pos {pos} kept[{h}][tail] = {got}, want {n_pool}");
                    }
                    bad += u32::from(got != n_pool) as usize;
                }
                let want_nk = n_top as u32 + u32::from(has_tail);
                if np[h] != want_nk && bad < 8 {
                    eprintln!("pos {pos} nkept[{h}] = {}, want {want_nk}", np[h]);
                }
                bad += u32::from(np[h] != want_nk) as usize;
            }
            assert_eq!(bad, 0, "{bad} wrong kept/nkept entries at pos {pos}");
            eprintln!(
                "chain kept == cpu top-k at pos {pos}: {n_pool} pools (kpool {}, top_pools \
{}, n_top {n_top}, tail {has_tail}) — exact",
                ix.kpool, ix.top_pools
            );
        }
    }

    /// **THE CHAIN IS BYTE-IDENTICAL ACROSS A SCRAMBLE, BOTH SIDES OF THE CROSSOVER** — the
    /// same chain walked twice in one process (two sequential constructions: a `Vk` holds
    /// no teardown, so run 1's context stays allocated and run 2 builds beside it, hence
    /// pool-on — the experts stay on disk): run 1 walks to 550 and 2,154 snapshotting the
    /// readback window's written regions (logits | argmax | the last layer's mixer row |
    /// the FFN row); run 2 — after an UNRELATED device buffer (a 1 MiB decoy) is filled
    /// with different bytes and the cut's pair scratch itself is scrambled — must reproduce
    /// all three regions BYTE FOR BYTE. Any read of scratch the current token's scan did
    /// not write, or any spill past a buffer's end (the misbound cut used to write nh·nb
    /// kept words into the 64-word pair buffer), shows up as a difference. Skips without a
    /// Vulkan device or the fixture.
    #[test]
    fn chain_outputs_identical_across_a_scramble() {
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        static SCRAMBLE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _gate = SCRAMBLE_LOCK.lock().unwrap();
        std::env::set_var("SERVEFOLD_VRAM_POOL", "1");
        let Some(path) = medium_fixture() else {
            std::env::remove_var("SERVEFOLD_VRAM_POOL");
            eprintln!("medium fixture missing — skipping");
            return;
        };
        let m = load_model_qwen4exp_gguf(&path, Carrier::Q4, false);
        // one walk of the chain to both positions; `scramble` fills the cut's pair scratch
        // with junk first (the scan must rewrite everything its fold reads)
        let walk = |decoy_byte: u8, scramble: bool| -> Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> {
            let mut g = GpuDecode::new(&m, 2200).expect("the qwen4 device context builds");
            let mut host = Qwen4Host::new(&m.cfg);
            let vocab = m.cfg.vocab.max(1);
            let filler = 42 % vocab;
            // an unrelated device buffer, filled with THIS run's byte
            let (decoy, _decoy_mem) = unsafe {
                g.vk.buffer(
                    1 << 20,
                    BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
                    MEMORY_DEVICE_LOCAL,
                )
            }
            .expect("decoy buffer");
            fill_dev(&g.vk, decoy, decoy_byte, 1 << 20);
            if scramble {
                let q4 = g.q4.as_ref().unwrap();
                let ix = q4
                    .idx
                    .as_ref()
                    .expect("the fixture carries a QSA indexer layer");
                fill_dev(&g.vk, ix.pairf, !decoy_byte, 64 * 4);
                fill_dev(&g.vk, ix.pairu, !decoy_byte, 65 * 4);
            }
            let mut snaps = Vec::new();
            for &pos in &[550usize, 2154] {
                while host.pos < pos {
                    let t = if host.pos == 0 { 7 % vocab } else { filler };
                    g.step_qwen4(&m, &mut host, t, true);
                }
                g.step_qwen4(&m, &mut host, filler, true);
                let q4 = g.q4.as_ref().unwrap();
                // the readback window's three WRITTEN regions (an unwritten gap between
                // the mixer rows and the FFN row holds fresh allocation garbage)
                let rows = *q4.mix_rows.last().unwrap_or(&0) as usize * g.hidden;
                let snap = |off: usize, elems: usize| -> Vec<u8> {
                    let words = unsafe { std::slice::from_raw_parts(q4.rb.add(off), elems) };
                    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), elems * 4) }
                        .to_vec()
                };
                snaps.push((
                    snap(0, q4.off_o),
                    snap(q4.off_o, rows),
                    snap(q4.off_d, g.hidden),
                ));
            }
            snaps
        };
        let run1 = walk(0x11, false);
        let run2 = walk(0xE7, true);
        std::env::remove_var("SERVEFOLD_VRAM_POOL");
        assert_eq!(run1.len(), 2, "both positions snapshotted");
        for (i, (a, b)) in run1.iter().zip(&run2).enumerate() {
            let pos = if i == 0 { 550 } else { 2154 };
            let (ah, am, af) = a;
            let (bh, bm, bf) = b;
            assert_eq!(
                ah, bh,
                "logits|argmax differ across the scramble at pos {pos}"
            );
            assert_eq!(
                am, bm,
                "the mixer row differs across the scramble at pos {pos}"
            );
            assert_eq!(
                af, bf,
                "the FFN row differs across the scramble at pos {pos}"
            );
        }
        eprintln!(
            "chain scramble determinism clean: logits/mixer/FFN windows byte-identical at \
550 and 2154 ({}+{}+{} bytes each), decoy 0x11 vs 0xE7, pair scratch scrambled in run 2",
            run1[0].0.len(),
            run1[0].1.len(),
            run1[0].2.len()
        );
    }

    /// **THE SAME PROMPT TWICE IS BIT-IDENTICAL ON THE REAL CHECKPOINT** (Orca item 633): one
    /// loaded checkpoint, two device contexts beside each other (a `Vk` holds no teardown, as the
    /// scramble test says), each walking the prompt of `PEREGRINE_REAL_PROMPT_FILE` (token ids)
    /// through `step_qwen4` to its last position with the head read there only — the boundary
    /// logits compared bit for bit. MEASURED before the fix (apeiron v0.4.1's staged flash, two
    /// fresh processes on the box): the arithmetic prompt's runs differed at every one of the
    /// 248,320 logits (7.0 of a 24.4 scale) from position 1024 on — the first slice of 33 keys,
    /// where a few flash workgroups per step read the slice max after lane 0 had overwritten the
    /// shared `red[0]` slot with its pass-2 partial (apeiron PR 89 closes it with one barrier).
    /// Ignored unless `PEREGRINE_REAL_QWEN4_GGUF` names the checkpoint;
    /// `PEREGRINE_REAL_QWEN4_TMAX` sets the context (default 4096).
    #[test]
    #[ignore = "the real checkpoint: set PEREGRINE_REAL_QWEN4_GGUF and PEREGRINE_REAL_PROMPT_FILE"]
    fn same_prompt_twice_is_bit_identical_on_the_real_checkpoint() {
        let Ok(gguf) = std::env::var("PEREGRINE_REAL_QWEN4_GGUF") else {
            eprintln!("PEREGRINE_REAL_QWEN4_GGUF unset — skipping");
            return;
        };
        let prompt: Vec<usize> = std::fs::read_to_string(
            std::env::var("PEREGRINE_REAL_PROMPT_FILE").expect("PEREGRINE_REAL_PROMPT_FILE"),
        )
        .expect("read the prompt file")
        .split_whitespace()
        .map(|w| w.parse().expect("prompt ids are token numbers"))
        .collect();
        let tmax: u32 = std::env::var("PEREGRINE_REAL_QWEN4_TMAX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        assert!(
            prompt.len() < tmax as usize,
            "the prompt ({}) must fit the context ({tmax})",
            prompt.len()
        );
        let m = load_model_qwen4exp_gguf(&gguf, Carrier::Q4, false);
        let walk = || -> Vec<u32> {
            let mut g = GpuDecode::new(&m, tmax).expect("the qwen4 device context builds");
            let mut host = Qwen4Host::new(&m.cfg);
            let mut last: Vec<u32> = Vec::new();
            for (i, &tok) in prompt.iter().enumerate() {
                let is_last = i + 1 == prompt.len();
                let out = g.step_qwen4(&m, &mut host, tok, is_last);
                if is_last {
                    last = out.iter().map(|v| v.to_bits()).collect();
                }
            }
            last
        };
        let run1 = walk();
        let run2 = walk();
        assert!(!run1.is_empty(), "the head read at the last position");
        let differing = run1.iter().zip(&run2).filter(|(a, b)| a != b).count();
        eprintln!(
            "same prompt twice ({} tokens, tmax {tmax}): {differing} of {} boundary logits differ",
            prompt.len(),
            run1.len()
        );
        assert_eq!(
            differing,
            0,
            "{differing} of {} boundary logits differ between two walks of the same prompt",
            run1.len()
        );
    }

    /// **THE POOL ARMS AFTER THE GPU-ONLY RELEASE — THE FIRST ROUTED REQUEST MUST STILL
    /// SERVE.** The serving path's order on the box's medium fixture (the profile receipt's),
    /// exactly as `qwen4_serve` with `SERVEFOLD_GPU=1 SERVEFOLD_GPU_ONLY=1 SERVEFOLD_VRAM_POOL=1`
    /// runs it: load the way the dispatch loads (mirror off), build the device context, take
    /// the CPU reference for the request's tokens BEFORE the release, run the GPU-only release
    /// (`release_qwen4_device_only_faces`, engine.rs) — and THEN the first routed request. The
    /// pool arms at the routed seam (`vram_routed`), and the step loop's `shared_rides` ask
    /// then builds the layer's shared set LAZILY (`build_shared` → the chain's `device_face`),
    /// re-deriving the shared pair's device chart from its served CPU face — which the release
    /// used to shed (the pair is device-only for the pool-OFF path), so the request panicked
    /// inside `device_face` ("a 1024x2048 projection carries no servable device face") and the
    /// second decode thread died on the poisoned gpu mutex (`decode.rs:417`). Asserts the
    /// request's six steps run without that panic, grade against the pre-release CPU reference
    /// at the module's 5% bar, and the FIRST routed token's argmax is the reference's — the
    /// right first token. `#[ignore]`: the pool's gate is a PROCESS-GLOBAL one-shot (`GATE`
    /// arms on the first `vram_routed` call anywhere in the process and never closes), so the
    /// test that must observe the arm needs a process where no other test stepped a chain
    /// first — run it alone, the module's `delta_seed_matches_the_full_seed` pattern:
    /// `cargo test --features gpu --offline --lib qwen4_pool_arms_after -- --ignored
    /// --test-threads=1 --nocapture`. Skips without a Vulkan device or the fixture.
    #[test]
    #[ignore]
    fn qwen4_pool_arms_after_the_gpu_only_release_and_serves_the_first_request() {
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        let Some(path) = medium_fixture() else {
            eprintln!("medium fixture missing — skipping");
            return;
        };
        std::env::set_var("SERVEFOLD_VRAM_POOL", "1");
        let mut m = load_model_qwen4exp_gguf(&path, Carrier::Q4, false);
        assert!(m.cfg.hc > 1, "fixture is not a qwen4exp hc model");
        let mut g = GpuDecode::new(&m, 64).expect("the qwen4 device context builds");
        // the request's reference, taken BEFORE the release: under the flag the CPU paths are
        // refused exactly because the release sheds the faces they stream
        let vocab = m.cfg.vocab.max(1);
        let toks: Vec<usize> = (0..6).map(|i| (i * 7 + 3) % vocab).collect();
        let mut reft = Qwen4State::new(&m.cfg);
        let refs: Vec<Vec<f64>> = toks
            .iter()
            .map(|&t| cpu_step_qwen4exp(&m, &mut reft, t))
            .collect();
        let ref_argmax0 = refs[0]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .expect("non-empty logits");
        // THE GPU-ONLY RELEASE, the order engine.rs runs it: AFTER the device build, BEFORE
        // the first routed request, with the pool's own gate flag — the shared pair's served
        // face must survive this release for the ride below to build from it
        let shed = crate::serve::model::release_qwen4_device_only_faces(
            &mut m,
            crate::serve::model::vram_pool_enabled_from_env(),
        );
        let total: usize = shed.iter().map(|(_, b)| *b).sum();
        assert!(total > 0, "the gpu-only release released nothing");
        let shared_face = m.layers[0]
            .shared
            .as_ref()
            .map(|s| s.gateup.served_cpu_face())
            .unwrap_or(None);
        eprintln!(
            "[pool-after-release] gpu-only released {total} B across roles {:?}; after it, the \
layer-0 shared gateup holds face {shared_face:?}",
            shed.iter().map(|(r, _)| *r).collect::<Vec<_>>()
        );
        // THE FIRST ROUTED REQUEST: token 1 arms the gate at the first routed seam; the very
        // same token's later layers ask `shared_rides` with the gate open and the pool builds
        // their shared sets from the faces the release must still be holding
        let mut host = Qwen4Host::new(&m.cfg);
        let mut worst_rel = 0f64;
        for (pos, (&t, ref_l)) in toks.iter().zip(&refs).enumerate() {
            let dev = g.step_qwen4(&m, &mut host, t, true).to_vec();
            let scale = ref_l.iter().fold(0f64, |a, &v| a.max(v.abs()));
            let worst = dev
                .iter()
                .zip(ref_l)
                .map(|(&d, &c)| (f64::from(d) - c).abs())
                .fold(0f64, f64::max);
            worst_rel = worst_rel.max(worst / scale.max(1e-9));
            assert!(
                worst <= 0.05 * scale,
                "the first routed request diverges from the pre-release CPU reference at pos \
{pos}: worst |dev| {worst:.3e} over row scale {scale:.3e}"
            );
            if pos == 0 {
                let argmax = dev
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .expect("non-empty logits");
                assert_eq!(
                    argmax, ref_argmax0,
                    "the first routed token's argmax moved off the pre-release reference: dev \
{argmax} vs ref {ref_argmax0}"
                );
            }
        }
        eprintln!(
            "[pool-after-release] 6 routed tokens past the gpu-only release, pool on — worst \
relative deviation {worst_rel:.3e}, first token argmax {ref_argmax0}"
        );
        std::env::remove_var("SERVEFOLD_VRAM_POOL");
    }

    // ── THE KV TIER (Orca item 579) ──────────────────────────────────────────────────────────

    /// Teacher-force `toks` through a fresh FULL device chain (the incumbent): the logits per
    /// position — the reference walk the tier arms replay, and the chain's own run-to-run noise
    /// when run twice.
    fn teacher_walk(m: &Model, toks: &[usize]) -> Vec<Vec<f32>> {
        let mut g = GpuDecode::new_qwen4_with(m, 64, kv_tier::KvTier::FULL, None)
            .expect("the full device context builds");
        let mut host = Qwen4Host::new(&m.cfg);
        let mut logits = Vec::with_capacity(toks.len());
        for &t in toks {
            let l = g.step_qwen4(m, &mut host, t, true).to_vec();
            logits.push(l);
        }
        assert!(g.kv_tier_info().is_none(), "the full arm carries no tier");
        logits
    }

    /// Twenty greedy tokens through the FULL device chain (the incumbent), each token the chain's
    /// own argmax: the token sequence the teacher-forced walks replay.
    fn greedy_walk(m: &Model, n: usize) -> Vec<usize> {
        let mut g = GpuDecode::new_qwen4_with(m, 64, kv_tier::KvTier::FULL, None)
            .expect("the full device context builds");
        let mut host = Qwen4Host::new(&m.cfg);
        let vocab = m.cfg.vocab.max(1);
        let mut toks = vec![(3usize) % vocab];
        for pos in 0..n {
            let l = g
                .step_qwen4(m, &mut host, *toks.last().expect("one token"), true)
                .to_vec();
            if pos + 1 < n {
                let next = l
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .expect("non-empty logits");
                toks.push(next);
            }
        }
        toks
    }

    /// **THE COMPACT POOL IS THE SAME READ, WITHIN THE CHAIN'S OWN REPRODUCIBILITY.** The fixture's
    /// cut (top_k 4, kpool 4 → a floor of 2 pools: one complete pool + the tail) served from a pool
    /// AT the floor, the store on the host: twenty teacher-forced tokens whose logits are graded
    /// against the full chain's at the chain's own bar (worst |dev| ≤ 5 % of the row scale) — and
    /// beside the full chain's OWN run-to-run deviation over the same walk (at apeiron v0.4.1
    /// the sparse-attention flash was not reproducible run to run — Orca item 633, the `red[0]`
    /// reuse race, measured at 20-50 % of the row scale on the real checkpoint — so bit identity
    /// was not a claim that pin could make; apeiron PR 89, carried by the pinned v0.4.2, closes
    /// it, and the noise printed beside the bar reads 0 there). The miss counter does what the
    /// design says: the
    /// unsealed tail pool re-fills every step (`misses ≥ steps`), nothing overflows, and every
    /// kept entry is either a hit or a miss. The reset between sequences re-seeds the slot map, so
    /// the walk replays from an empty pool with the same counts. Skips without a Vulkan device.
    #[test]
    fn qwen4_kv_tier_pool_at_the_floor_is_the_same_read_and_counts_its_misses() {
        use kv_tier::{KvShare, KvTier};
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        let m = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
        assert!(m.cfg.hc > 1, "fixture is not a qwen4exp hc model");
        let toks = greedy_walk(&m, 20);
        let reference = teacher_walk(&m, &toks);
        // the full chain's own noise: the same teacher-forced walk once more
        let again = teacher_walk(&m, &toks);
        let mut noise = 0f64;
        for (a, b) in reference.iter().zip(&again) {
            noise = noise.max(
                a.iter()
                    .zip(b)
                    .map(|(&x, &y)| (x - y).abs() as f64)
                    .fold(0f64, f64::max),
            );
        }
        eprintln!("[kv-tier] the full chain's own run-to-run deviation over the walk: {noise:.3e}");
        let floor = kv_tier::floor_pslots(m.cfg.compress[3].max(1), m.cfg.idx_top_k);
        assert_eq!(
            floor, 2,
            "the fixture's cut keeps one complete pool plus the tail"
        );
        for attempt in 0..2 {
            let mut g = GpuDecode::new_qwen4_with(
                &m,
                64,
                KvTier {
                    share: KvShare::Floor,
                    n_run: 64,
                },
                None,
            )
            .expect("the tiered context builds");
            if attempt == 1 {
                // the second pass starts from the slot map the first left behind: the reset must
                // re-seed it (an empty pool again, the same counts)
                g.reset_recurrent();
                assert_eq!(g.kv_tally().expect("a tally").steps, 0);
            }
            let info = g.kv_tier_info().expect("the tier");
            assert_eq!((info.pslots, info.floor, info.admissible), (2, 2, true));
            assert!(info.resident_bytes > 0 && info.cold_bytes > info.resident_bytes);
            assert_eq!(
                info.resident_share(),
                0.125,
                "2 pools = 8 of the 64-position run"
            );
            let mut host = Qwen4Host::new(&m.cfg);
            let mut worst = 0f64;
            let mut worst_rel = 0f64;
            let mut first = None;
            for (pos, &t) in toks.iter().enumerate() {
                let l = g.step_qwen4(&m, &mut host, t, true).to_vec();
                let scale = reference[pos].iter().fold(0f32, |a, &v| a.max(v.abs()));
                let w = l
                    .iter()
                    .zip(&reference[pos])
                    .map(|(&a, &b)| (a - b).abs() as f64)
                    .fold(0f64, f64::max);
                if w > 0.0 && first.is_none() {
                    first = Some(pos);
                }
                worst = worst.max(w);
                worst_rel = worst_rel.max(w / f64::from(scale.max(1e-9)));
                eprintln!(
                    "[kv-tier] pass {attempt} pos {pos}: |dev| {w:.3e} of scale {:.3e}, tally {:?}",
                    scale,
                    g.kv_tally()
                );
            }
            eprintln!(
                "[kv-tier] pass {attempt}: 20 tokens through the floor pool, worst |dev| {worst:.3e} ({worst_rel:.3e} of the row scale; the full chain's own {noise:.3e}), first nonzero at {first:?}"
            );
            assert!(
                worst_rel <= 0.05,
                "the compact pool's logits leave the chain's own 5 % bar: {worst_rel:.3e}"
            );
            let tally = g.kv_tally().expect("a tally");
            eprintln!(
                "[kv-tier] pass {attempt}: hits {} misses {} overflow {} steps {} miss bytes {}",
                tally.hits, tally.misses, tally.overflow, tally.steps, tally.miss_bytes
            );
            assert_eq!(tally.overflow, 0, "a pool at the floor must never overflow");
            assert!(tally.steps > 0);
            assert!(
                tally.misses >= tally.steps,
                "the tail pool re-fills every step"
            );
            assert!(
                tally.miss_bytes >= tally.misses * 4 * 3 * (m.cfg.hd as u64),
                "each fill moves a pool's K, scale and f16 V"
            );
        }
    }

    /// **THE OVERFLOW RECEIPT.** A pool UNDER the selection floor (1 slot against the fixture's
    /// 2-entry kept list) trips `pool_alloc`'s own overflow counter at the first position the cut
    /// keeps two pools (position 4: one complete pool + the tail) and nowhere before it — the
    /// receipt the refused 2K arms carry, with no performance number. Skips without a Vulkan
    /// device.
    #[test]
    fn qwen4_kv_tier_under_the_floor_trips_the_overflow_counter() {
        use kv_tier::{KvShare, KvTier};
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        let m = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
        let toks = greedy_walk(&m, 8);
        let mut g = GpuDecode::new_qwen4_with(
            &m,
            64,
            KvTier {
                share: KvShare::Slots(1),
                n_run: 64,
            },
            None,
        )
        .expect("the under-floor context builds (the receipt needs it to run)");
        let info = g.kv_tier_info().expect("the tier");
        assert!(
            !info.admissible,
            "one slot is under the fixture's floor of 2"
        );
        let mut host = Qwen4Host::new(&m.cfg);
        let mut first = None;
        for (pos, &t) in toks.iter().enumerate() {
            let _ = g.step_qwen4(&m, &mut host, t, true);
            let ov = g.kv_overflow_events();
            if ov > 0 && first.is_none() {
                first = Some((pos, ov));
            }
        }
        let (pos, ov) = first.expect("the overflow counter trips under the floor");
        eprintln!("[kv-tier] under the floor: overflow first read at position {pos} ({ov} events)");
        assert_eq!(
            pos, 4,
            "the cut keeps two pools from position 4 (n = 5: one complete pool + the tail)"
        );
    }

    /// **THE TWO-BACKENDS CAPTURE ON THE DEVICE** (the owner's addendum on item 598): the
    /// capture twin at position 12 of layer 3 copies the attention read out, and the basis's CPU
    /// core over the same planes lands inside the stated bound of the f64 reference — on the
    /// fixture, the same grader the real checkpoint's row carries. Skips without a Vulkan device.
    #[test]
    fn qwen4_two_backends_capture_holds_on_the_fixture() {
        if unsafe { Vk::load() }.is_err() {
            eprintln!("qwen4 device test: no Vulkan device — skipping");
            return;
        }
        let m = load_model_qwen4exp_gguf(&fixture1(), Carrier::Q4, false);
        let toks = greedy_walk(&m, 1);
        let att = m
            .layers
            .iter()
            .position(|l| l.dn.is_none())
            .expect("the fixture has an attention layer");
        let kpool = m.cfg.compress[att].max(1);
        // keep-all on the fixture (top_k 4 / kpool 4 = one complete pool kept): n = 7 is one
        // complete pool plus the tail
        let pos = kpool * (m.cfg.idx_top_k / kpool) - 1;
        let capture = kv_tier::KvCapture {
            layers: vec![att],
            pos,
        };
        assert!(kv_tier::capture_is_keep_all(pos, kpool, m.cfg.idx_top_k));
        let mut g = GpuDecode::new_qwen4_with(&m, 64, kv_tier::KvTier::FULL, Some(capture))
            .expect("the context with the capture builds");
        assert_eq!(g.kv_capture_armed(), Some((att, pos)));
        let mut host = Qwen4Host::new(&m.cfg);
        let mut t = toks[0];
        for p in 0..=pos {
            let l = g.step_qwen4(&m, &mut host, t, true).to_vec();
            t = l
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .expect("non-empty logits");
            if p < pos {
                assert!(g.kv_capture_take().is_none(), "nothing before the position");
            }
        }
        let cap = g.kv_capture_take().expect("the capture at its position");
        assert!(g.kv_capture_take().is_none(), "taken once");
        assert_eq!((cap.layer, cap.pos, cap.positions()), (att, pos, pos + 1));
        assert_eq!((cap.nh, cap.nkv, cap.hd), (m.cfg.nh, m.cfg.nkv, m.cfg.hd));
        let report = crate::serve::kv_twobackend::compare(&cap).expect("finite planes");
        eprintln!(
            "[two-backends] layer {att} pos {pos}: device vs ref {:.3e}, cpu vs ref {:.3e}, device vs cpu {:.3e}, row scale {:.3e}, bound {:.3e}, within {}",
            report.max_dev_device_vs_ref,
            report.max_dev_cpu_vs_ref,
            report.max_dev_device_vs_cpu,
            report.min_row_scale,
            report.max_bound,
            report.all_within_bound
        );
        assert!(report.all_within_bound, "{report:?}");
    }
}
