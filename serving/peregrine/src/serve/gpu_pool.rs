//! **THE VRAM SIDE OF THE EXPERT POOL** (`SERVEFOLD_VRAM_POOL=1`, feature `gpu`) — device
//! buffers per pooled `(layer, expert)`, the per-expert gemvs, and the one-recorded-chain
//! runner the pool's hits execute as.
//!
//! Division of labour with [`crate::serve::model::vram_pool`]: THAT side decides — which
//! experts are resident, the byte budget, whom to evict, the counters. THIS side holds — one
//! set of device buffers per resident expert (its gateup and down charts, uploaded exactly the
//! way [`GpuDecode`][crate::serve::gpu::GpuDecode] uploads a dense projection, superblock and
//! two-level faces included — and where the CPU face is one of THE FILE'S OWN, the chart is
//! built at insert from those bytes: `model::quant`'s `q4k_gpu_chart` / `native_gpu_chart`
//! convert the Q4_K passthrough face to the Q4 carrier and the native Q5_K/Q8_0 face to the
//! Q8 carrier, exact codes, no re-quantization; the CPU face stays native and the CPU path
//! never repacks for a miss), the two [`Gemv`]s and the per-expert SwiGLU quantise step built
//! ONCE at admission against those buffers, and the mapped readback the down projection
//! writes. An eviction releases the accounting on the policy side and moves the buffers to a
//! free list here; the next admission of the same byte shape reuses them. Device buffers are
//! never destroyed in this file — the same never-freed convention `GpuDecode` runs on — so
//! "release" means the set returns to the pool's own free list, and the byte budget the policy
//! side enforces is what caps actual device residency.
//!
//! THE CHAIN. `cpu_ffn`'s routed loop stays the reference; the pool's hits take a per-layer
//! device chain instead. One activation (`h2`, already normed — the reference quantises it on
//! the host with the exact convention `GpuPrefill::matmat` established: per-32-block
//! absmax/127, round-half-away int8, the DEINTERLEAVED word order `dpw` fixes, one true-f32
//! `Σx` stream and one scale stream per block), then per pooled expert one gateup gemv, one
//! slot-0 `silu_mul_q_slot`, one down gemv into that expert's own mapped row — all
//! recorded into ONE command buffer with ONE `submit_wait` per layer. The layer's down rows —
//! the host-served rows (misses, f64 → f32) first, then each valid hit's, copied in by the
//! chain — meet in one shared buffer and ONE reduce dispatch (the chain's own stage-2 form,
//! the router's mixture weights riding as its `ones` operand, uploaded with the activation),
//! and the seam reads back ONE reduced row into the f64 accumulator. A pool MISS runs today's CPU path verbatim
//! and may admit afterwards; a STALE handle (the policy evicted between the route and the
//! chain — a same-token admission can name a hit as its victim) degrades that expert to the
//! same CPU path, which is what makes a stale generation harmless.
//!
//! With the flag unset nothing here is ever constructed: the gate reads
//! `SERVEFOLD_VRAM_POOL` once, finds it closed, and [`vram_routed`] answers `false` forever —
//! the reference loop in `cpu_ffn` runs byte-identically, which the existing `cpu_ffn` tests
//! pin.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use modelfold::gpu::*;
use modelfold::simt::{gemv_bytes, Carrier};
use modelfold::simt_nn::{silu_mul_q_slot_bytes, two_level_chart_buffer};

use crate::serve::gpu::{
    carrier_of, local_wg, make_gemv, make_step_named, rec_gemv, rec_step, sb_face, segs, tl_face,
    Gemv, GpuCtx, Step, STAGE_CAP,
};
use crate::serve::model::{
    cpu_expert_swiglu, price_expert_for_pool, routed_expert_weights,
    routed_experts_weights_parallel, AdmitOutcome, Config, ExpertW, LayerW, PoolHandle, Proj,
    VramPool,
};

/// The gate. `OnceLock` and not `LazyLock` because the initializer needs the model's shapes —
/// runtime input, not a constant.
static GATE: OnceLock<Mutex<Option<PoolGpu>>> = OnceLock::new();

/// **The `cpu_ffn` seam.** Arms the gate on the first routed MoE call (the env read happens
/// once, inside [`open_gate`]), then answers for every call after: `true` = `out` holds the
/// routed mixture (hits on the device, misses through today's CPU path), `false` = the gate is
/// closed and the caller must run the reference loop unchanged.
pub fn vram_routed(
    cfg: &Config,
    lw: &LayerW,
    layer: usize,
    sel: &[(usize, f64)],
    h2: &[f64],
    out: &mut [f64],
) -> bool {
    let gate = GATE.get_or_init(|| Mutex::new(open_gate(cfg)));
    let mut g = gate
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(pg) = g.as_mut() else {
        return false;
    };
    pg.routed_ffn(lw, layer, sel, h2, out)
}

/// Opens the gate: `None` (forever) when the flag does not arm the pool or the device does not
/// come up. Both answers print once — a gate that silently did nothing would read as a
/// measurement of the pool when it is a measurement of a typo.
fn open_gate(cfg: &Config) -> Option<PoolGpu> {
    if !crate::serve::model::vram_pool_enabled_from_env() {
        return None;
    }
    match PoolGpu::open(cfg) {
        Ok(pg) => {
            eprintln!(
                "[vram-pool] armed: budget {} B, {} layers x {} experts",
                crate::serve::model::vram_pool_budget_from_env(),
                cfg.layers,
                cfg.n_experts
            );
            Some(pg)
        }
        Err(e) => {
            eprintln!("[vram-pool] disabled: {e}");
            None
        }
    }
}

/// One expert's device-side state. The gemvs and the silu step are BUILT ONCE at admission
/// (pipeline and descriptor-set creation is admission-rate cost, never per-token cost); the
/// chain at serve time only records and submits them.
struct ExpertBuf {
    /// the generation this buffer set was built for — the stale-handle check
    gen: u64,
    gu: Gemv,
    silu: Step,
    dn: Gemv,
    /// the gateup output (device-local; the silu step reads it twice — silu(g)·u)
    y_gu: Handle,
    /// the down output, written by the down gemv into a HOST-CACHED mapped row the chain then
    /// copies into the pool's shared reduce-row buffer (`dn_rows`) — never read by the host
    y_dn: Handle,
    y_dn_ptr: *mut u8,
    /// the device bytes this buffer set occupies (the policy side's accounting mirror)
    bytes: u64,
    /// the gateup chart's `pack()/4` — the activation deinterleave the host quantiser packs
    /// `h2` with (per-layer uniform by the loader's keep set)
    gu_dpw: usize,
}

/// A released buffer set, waiting for the next admission of the same byte shape.
struct FreeBuf {
    bytes: u64,
    y_gu: Handle,
    y_dn: Handle,
    y_dn_ptr: *mut u8,
}

/// One expert's charts, converted on the HOST before the policy decides — the byte count the
/// admission prices is the count actually uploaded, not an estimate.
struct ExpertCharts {
    gu_w: Vec<u32>,
    gu_dm: Vec<u32>,
    gu_cr: Carrier,
    gu_sb: bool,
    gu_tl: bool,
    gu_dpw: usize,
    dn_w: Vec<u32>,
    dn_dm: Vec<u32>,
    dn_cr: Carrier,
    dn_sb: bool,
    dn_tl: bool,
    dn_dpw: usize,
    bytes: u64,
}

/// The pool's device half. Owns its Vulkan context exclusively (as `GpuDecode` owns its).
pub struct PoolGpu {
    vk: Vk,
    stage_buf: Handle,
    stage_ptr: *mut u8,
    /// one reusable command buffer; the per-layer chain is recorded, submitted and drained
    /// through it
    cb: CommandBuffer,
    /// the policy side — `None` until the first routed call can see an expert's byte price
    /// (the slot capacity is the budget over real bytes; the gates were read once at open)
    pool: Option<VramPool>,
    /// live buffer sets by packed `(layer, expert)`
    bufs: HashMap<u64, ExpertBuf>,
    free: Vec<FreeBuf>,
    // ── the shared per-layer scratch ── the quantised activation the gateup gemvs fold, and
    // the slot-0 SwiGLU output the down gemvs fold. The input is written by the HOST per
    // layer, the slot by the silu step per expert; both are HOST-VISIBLE+COHERENT mapped
    // windows.
    xs_words: (Handle, *mut u8),
    xs_sum: (Handle, *mut u8),
    xs_scale: (Handle, *mut u8),
    slot_words: (Handle, *mut u8),
    slot_sx: (Handle, *mut u8),
    slot_xs: (Handle, *mut u8),
    /// the ONE reduce: row i of a mapped buffer — the host-served rows first, then the pooled
    /// hits (the host's own accumulation order today) — the chain's copies fill the hit slots
    /// and the host writes the host-served slots; the router's mixture weight of each row
    /// rides `wts` (one f32, uploaded with the activation); the reduce writes the single row
    /// `y_out` and the seam reads that one row back
    dn_rows: (Handle, *mut u8),
    wts: (Handle, *mut u8),
    y_out: (Handle, *mut u8),
    /// the reduce dispatch per row count — its three bindings are pool-level constants and
    /// only the segment count varies, so each count builds its step once
    reduces: HashMap<u32, Step>,
    /// split-K stage-1 partials and the all-ones reduce operand — (re)allocated once the
    /// widest expert shape admitted so far outgrows them
    partials: Handle,
    ones: Handle,
    ones_len: usize,
    partials_bytes: u64,
    hidden: usize,
    mdff: usize,
    n_layers: usize,
    n_experts: usize,
    /// the last token the report line printed for
    last_report: u64,
}

// SAFETY: `PoolGpu` owns its Vulkan context, its mapped staging/input/readback windows and its
// command buffer exclusively, exactly as `GpuDecode` owns its; the raw pointers are only ever
// used from the owning thread (the decode loop is single-threaded), the handles are plain
// integers, and the `Mutex` in `GATE` makes this one instance's sendability the only question.
unsafe impl Send for PoolGpu {}

/// Host-written, device-read mapped storage (the quantised activation and the slot scratch).
///
/// # Safety
/// Vulkan buffer and memory creation; the returned pointer is valid for the memory's lifetime.
unsafe fn mapped_coherent(vk: &Vk, bytes: usize) -> Result<(Handle, *mut u8), String> {
    let (buf, mem) = vk
        .buffer(
            bytes.max(4) as u64,
            BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
        .ok_or_else(|| format!("host-visible alloc of {bytes} B refused"))?;
    let ptr = vk.map(mem).cast::<u8>();
    Ok((buf, ptr))
}

/// Device-written, host-read mapped storage: prefers a HOST_CACHED type — `host_read_buffer`'s
/// own preference (reading a write-combined mapping is ~0.3 GB/s; cached DRAM is the fix) —
/// and falls back to plain coherent rather than failing.
///
/// # Safety
/// as [`mapped_coherent`].
unsafe fn mapped_readback(vk: &Vk, bytes: usize) -> Result<(Handle, *mut u8), String> {
    let cached = MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT | MEMORY_HOST_CACHED;
    for props in [cached, MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT] {
        if let Some((buf, mem)) = vk.buffer(
            bytes.max(4) as u64,
            BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
            props,
        ) {
            let ptr = vk.map(mem).cast::<u8>();
            return Ok((buf, ptr));
        }
    }
    Err(format!(
        "no host-visible memory for a {bytes} B readback row"
    ))
}

/// One projection's device face, as [`proj_chart_host`] converts it: the col-major chart the
/// gemv binds, the carrier it is READ at, and which alternate face (superblock, two-level)
/// selects the dispatch.
struct DevChart {
    words: Vec<u32>,
    dm: Vec<u32>,
    carrier: Carrier,
    sb: bool,
    tl: bool,
}

/// One projection's chart as the device reads it — converted on the host so the admission
/// prices the bytes actually uploaded. The faces in priority order, matching the CPU dispatch:
/// superblock, two-level, the per-32 `(words, dm)` chart — and where the CPU face is one of
/// THE FILE'S OWN (native `rown` or the Q4_K passthrough `rowq`), the chart is BUILT at insert
/// from those bytes by `model::quant`'s `q4k_gpu_chart` / `native_gpu_chart`: exact codes, the
/// f16 scale folds the passthrough itself makes, nothing re-quantized. Q4_K gate/up rides the
/// Q4 carrier, native Q5_K/Q8_0 the Q8 carrier (the file's codes re-based unsigned — the DP4A
/// dot reads them unsigned and the `(d, lo)` pair carries the affine); Q6_K refuses (per-16
/// scales have no exact per-32 chart) and the expert stays CPU, loudly.
fn proj_chart_host(p: &Proj) -> Result<DevChart, String> {
    if sb_face(p) {
        // the superblock transpose is a permutation of storage; the dispatch that reads it
        // must be the superblock kernel, which `sb` selects in `make_gemv`
        let carrier = carrier_of(p).ok_or_else(|| {
            format!(
                "a {}x{} superblock projection declares no carrier",
                p.m, p.k
            )
        })?;
        let (words, dm) = modelfold::simt::q2sb_gpu_chart(&p.rowq2s, &p.dsb, p.m, p.k);
        return Ok(DevChart {
            words,
            dm,
            carrier,
            sb: true,
            tl: false,
        });
    }
    if tl_face(p) {
        // the two-level face: `sup` appended to `sub` in ONE buffer at the dm binding
        let carrier = carrier_of(p)
            .ok_or_else(|| format!("a {}x{} two-level projection declares no carrier", p.m, p.k))?;
        let (sub, sup) = modelfold::simt::q4_sub8_gpu_chart(&p.qsub, &p.qsup, p.m, p.k / 32);
        let dm = two_level_chart_buffer(&sub, &sup);
        return Ok(DevChart {
            words: p.words.clone(),
            dm,
            carrier,
            sb: false,
            tl: true,
        });
    }
    if !p.words.is_empty() && !p.dm.is_empty() {
        let carrier = carrier_of(p).ok_or_else(|| {
            format!(
                "a {}x{} expert projection carries a {}-word chart that declares no carrier — \
                 the pool refuses rather than guessing a pack width",
                p.m,
                p.k,
                p.words.len()
            )
        })?;
        return Ok(DevChart {
            words: p.words.clone(),
            dm: p.dm.clone(),
            carrier,
            sb: false,
            tl: false,
        });
    }
    if !p.rown.is_empty() {
        let (words, dm) = crate::serve::model::native_gpu_chart(p)?;
        return Ok(DevChart {
            words,
            dm,
            carrier: Carrier::Q8,
            sb: false,
            tl: false,
        });
    }
    if !p.rowq.is_empty() && !p.dfr.is_empty() {
        let (words, dm) = crate::serve::model::q4k_gpu_chart(p)?;
        return Ok(DevChart {
            words,
            dm,
            carrier: Carrier::Q4,
            sb: false,
            tl: false,
        });
    }
    Err(format!(
        "a {}x{} expert projection carries neither the per-32 (words, dm) chart nor the \
         superblock, two-level, native (rown) or Q4_K passthrough (rowq) face — the pool \
         refuses rather than uploading a placeholder",
        p.m, p.k
    ))
}

/// Converts one expert's two projections and prices the whole set's device bytes. The carrier
/// comes back from the CONVERSION itself — a native-face expert carries no chart for
/// [`carrier_of`] to read, and the Q4/Q8 packing the conversion picked is the packing every
/// stride below must use.
fn host_expert_charts(ex: &ExpertW) -> Result<ExpertCharts, String> {
    let gu = proj_chart_host(&ex.gateup)?;
    let dn = proj_chart_host(&ex.down)?;
    let bytes = ((gu.words.len() + gu.dm.len() + dn.words.len() + dn.dm.len()) * 4) as u64;
    Ok(ExpertCharts {
        gu_dpw: gu.carrier.pack() as usize / 4,
        dn_dpw: dn.carrier.pack() as usize / 4,
        gu_w: gu.words,
        gu_dm: gu.dm,
        gu_cr: gu.carrier,
        gu_sb: gu.sb,
        gu_tl: gu.tl,
        dn_w: dn.words,
        dn_dm: dn.dm,
        dn_cr: dn.carrier,
        dn_sb: dn.sb,
        dn_tl: dn.tl,
        bytes,
    })
}

/// The split-K scratch one pair of expert shapes needs: stage-1 partials for the widest
/// projection and the all-ones reduce operand for the widest segment count. The cooperative
/// mapping (`DEC_COOP`) produces no stage-1 at all; sizing for the split-K shape is generous
/// there, never short.
fn reduce_scratch_for(gu: &Proj, gu_cr: Carrier, dn: &Proj, dn_cr: Carrier) -> (u64, usize) {
    let span = |p: &Proj, cr: Carrier| if cr.is_chart() { p.k / 32 } else { p.k };
    let s_gu = segs(gu.m as u32, span(gu, gu_cr) as u32) as u64;
    let s_dn = segs(dn.m as u32, span(dn, dn_cr) as u32) as u64;
    (
        s_gu.max(s_dn) * gu.m.max(dn.m) as u64 * 4,
        s_gu.max(s_dn) as usize,
    )
}

impl PoolGpu {
    /// Builds the device half for `cfg`'s shapes. `Err` names what the device refused; the
    /// gate then stays closed and prints once.
    fn open(cfg: &Config) -> Result<PoolGpu, String> {
        PoolGpu::open_shaped(cfg.hidden, cfg.moe_dff, cfg.layers, cfg.n_experts)
    }

    /// The shape-only constructor — the tests build a pool for synthetic shapes without a
    /// `Config`. The DP4A chart kernel requires k % 32 == 0 on BOTH projections (gateup folds
    /// the hidden, down folds the moe_dff), asserted here rather than assumed.
    fn open_shaped(
        hidden: usize,
        mdff: usize,
        n_layers: usize,
        n_experts: usize,
    ) -> Result<PoolGpu, String> {
        assert!(
            hidden.is_multiple_of(32) && mdff.is_multiple_of(32),
            "vram-pool: expert shapes need hidden % 32 == 0 and moe_dff % 32 == 0, got \
             {hidden}/{mdff}"
        );
        let vk = unsafe { Vk::load() }.map_err(|e| format!("Vulkan: {e}"))?;
        let (stage_buf, stage_mem) = unsafe {
            vk.buffer(
                STAGE_CAP as u64,
                BUFFER_USAGE_TRANSFER_SRC,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
        }
        .ok_or("stage buffer alloc refused")?;
        let stage_ptr = unsafe { vk.map(stage_mem) }.cast::<u8>();
        let cb = unsafe { vk.reusable_command_buffer() };
        let xs_words = unsafe { mapped_coherent(&vk, hidden) }?;
        let xs_sum = unsafe { mapped_coherent(&vk, hidden / 8) }?;
        let xs_scale = unsafe { mapped_coherent(&vk, hidden / 8) }?;
        let slot_words = unsafe { mapped_coherent(&vk, mdff) }?;
        let slot_sx = unsafe { mapped_coherent(&vk, mdff / 8) }?;
        let slot_xs = unsafe { mapped_coherent(&vk, mdff / 8) }?;
        // the reduce rows: one slot per expert of a layer is the ceiling (hits + misses
        // partition `sel`, and `sel` cannot name more than `n_experts` experts), so the
        // windows are sized once here and never grown
        let dn_rows = unsafe { mapped_coherent(&vk, n_experts * hidden * 4) }?;
        let wts = unsafe { mapped_coherent(&vk, n_experts * 4) }?;
        let y_out = unsafe { mapped_readback(&vk, hidden * 4) }?;
        Ok(PoolGpu {
            vk,
            stage_buf,
            stage_ptr,
            cb,
            pool: None,
            bufs: HashMap::new(),
            free: Vec::new(),
            xs_words,
            xs_sum,
            xs_scale,
            slot_words,
            slot_sx,
            slot_xs,
            dn_rows,
            wts,
            y_out,
            reduces: HashMap::new(),
            partials: Handle::default(),
            ones: Handle::default(),
            ones_len: 0,
            partials_bytes: 0,
            hidden,
            mdff,
            n_layers,
            n_experts,
            last_report: 0,
        })
    }

    /// A build-time [`GpuCtx`] view over this pool's context — the uploads and pipeline
    /// creations take one; the per-layer chain records with the `Vk` directly.
    fn ctx(&self) -> GpuCtx<'_> {
        GpuCtx {
            vk: &self.vk,
            stage_buf: self.stage_buf,
            stage_ptr: self.stage_ptr,
            alloc: std::cell::Cell::new(0),
            charts: std::cell::Cell::new(0),
            tl_taken: std::cell::Cell::new(0),
            disk_bytes: std::cell::Cell::new(0),
        }
    }

    /// The packed `(layer, expert)` the buffer map and the policy's keys agree on.
    fn key_of(&self, layer: usize, expert: usize) -> u64 {
        layer as u64 * self.n_experts as u64 + expert as u64
    }

    /// **The routed MoE through the pool.** Route every selection (the policy's use stream
    /// sees exactly what the router picks), serve misses through today's CPU path and admit
    /// them per policy, run the layer's hits as ONE recorded chain. Always `true` once the
    /// pool exists — `out` is complete either way.
    fn routed_ffn(
        &mut self,
        lw: &LayerW,
        layer: usize,
        sel: &[(usize, f64)],
        h2: &[f64],
        out: &mut [f64],
    ) -> bool {
        self.ensure_pool(lw, sel);
        if self.pool.is_none() {
            // no expert byte price visible yet: the reference loop runs instead (a one-call
            // warmup; the next call builds the pool from the misses it just priced)
            return false;
        }
        // ONE routed MoE call = one clock step; the pool's half-life is scaled by the layer
        // count, so an idle expert still halves every 128 REAL tokens
        if let Some(p) = self.pool.as_mut() {
            p.advance_token();
        }
        let mut hits: Vec<(usize, f64, PoolHandle)> = Vec::with_capacity(sel.len());
        let mut misses: Vec<(usize, f64)> = Vec::with_capacity(sel.len());
        {
            let pool = self.pool.as_mut().expect("ensured above");
            for &(e, w) in sel {
                match pool.route(layer, e) {
                    Some(h) => hits.push((e, w, h)),
                    None => misses.push((e, w)),
                }
            }
        }
        // THE MISSES: today's CPU path, with the layer's misses FETCHED TOGETHER
        // ([`routed_experts_weights_parallel`] — the reads concurrent, the pack and the cache
        // commit in the routed order, so the faces and the cache state are the serial path's),
        // served in that same order; then the admission rule: FILL first — every miss carries
        // an upload while the pool has room (`SERVEFOLD_VRAM_POOL_UPLOAD_SHARE` still governs
        // the post-fill trickle), the rest stay CPU-only while their use feeds the stream
        let ids: Vec<usize> = misses.iter().map(|&(e, _)| e).collect();
        let weights = routed_experts_weights_parallel(lw, layer, &ids);
        // the misses' rows are computed here at the reference precision (f64,
        // `cpu_expert_swiglu`) but not added to `out` — they ride the device reduce as its
        // FIRST rows, exactly the host's own accumulation order (misses ascending, then the
        // hits ascending)
        let mut host_rows: Vec<(f64, Vec<f64>)> = Vec::with_capacity(misses.len());
        for (k, &(e, w)) in misses.iter().enumerate() {
            let ex = &weights[k];
            price_expert_for_pool(layer, e, ex);
            host_rows.push((w, cpu_expert_swiglu(&ex.gateup, &ex.down, h2, self.mdff)));
            let fill = self
                .pool
                .as_ref()
                .map(|p| p.resident_bytes() < p.budget())
                .unwrap_or(false);
            let sampled = self
                .pool
                .as_mut()
                .map(|p| p.miss_upload_sampled(layer, e))
                .unwrap_or(false);
            if fill || sampled {
                self.admit_expert(layer, e, ex);
            }
        }
        // THE HITS: one command buffer for the whole layer's pooled experts, the host-served
        // rows riding the same reduce
        if !hits.is_empty() || !host_rows.is_empty() {
            let ok = self.run_hits(layer, &hits, &host_rows, h2, out);
            for ((e, w, _h), good) in hits.iter().zip(&ok) {
                if !good {
                    // a generation the buffer no longer carries: today's CPU path
                    let ex = routed_expert_weights(lw, layer, *e);
                    price_expert_for_pool(layer, *e, &ex);
                    let d = cpu_expert_swiglu(&ex.gateup, &ex.down, h2, self.mdff);
                    for (o, di) in out.iter_mut().zip(&d) {
                        *o += w * di;
                    }
                }
            }
        }
        self.maybe_report();
        true
    }

    /// Builds the policy pool on the first routed call that can see an expert's byte price —
    /// a resident slot's converted charts, or the tier plan's own price. Until then every use
    /// misses and the reference loop runs.
    fn ensure_pool(&mut self, lw: &LayerW, sel: &[(usize, f64)]) {
        if self.pool.is_some() {
            return;
        }
        let mut bytes = None;
        for &(e, _) in sel {
            if let Some(ex) = lw.experts[e].resident() {
                if let Ok(c) = host_expert_charts(ex) {
                    bytes = Some(c.bytes);
                    break;
                }
            }
        }
        let bytes = bytes.or_else(|| {
            lw.tiers
                .as_ref()
                .and_then(|t| sel.first().map(|&(e, _)| t.bytes[e]))
        });
        if let Some(bytes) = bytes {
            self.pool = VramPool::from_env(self.n_layers, self.n_experts, bytes);
        }
    }

    /// Admits one missed expert: convert its charts on the host (pricing the exact bytes),
    /// let the policy admit (naming the evictions), release the evicted buffer sets, then
    /// upload. An upload failure rolls the accounting back, so the policy and the device never
    /// disagree about residency.
    fn admit_expert(&mut self, layer: usize, e: usize, ex: &ExpertW) {
        if self
            .pool
            .as_ref()
            .is_none_or(|p| p.lookup(layer, e).is_some())
        {
            return; // not armed yet, or already resident
        }
        let conv = match host_expert_charts(ex) {
            Ok(c) => c,
            Err(m) => {
                eprintln!("[vram-pool] layer {layer} expert {e}: {m} — stays CPU");
                return;
            }
        };
        let evicted = match self.pool.as_mut().map(|p| p.admit(layer, e, conv.bytes)) {
            Some(AdmitOutcome::Admitted { evicted }) => evicted,
            _ => return, // Resident or Refused: nothing to upload
        };
        for (vl, ve) in &evicted {
            self.release_buf(*vl, *ve);
        }
        let Some(gen) = self
            .pool
            .as_ref()
            .and_then(|p| p.lookup(layer, e))
            .map(|h| h.gen)
        else {
            return;
        };
        match self.upload_and_build(ex, &conv, gen) {
            Ok(buf) => {
                self.bufs.insert(self.key_of(layer, e), buf);
            }
            Err(m) => {
                if let Some(p) = self.pool.as_mut() {
                    p.release(layer, e);
                }
                eprintln!("[vram-pool] layer {layer} expert {e}: upload failed ({m}) — stays CPU");
            }
        }
    }

    /// Uploads one expert's converted charts and builds its three dispatches. The reduce
    /// scratch is grown first (the gemvs bind it); a released buffer set of the same byte
    /// shape donates its mapped readback row instead of a fresh allocation.
    fn upload_and_build(
        &mut self,
        ex: &ExpertW,
        conv: &ExpertCharts,
        gen: u64,
    ) -> Result<ExpertBuf, String> {
        let (pneed, oneed) = reduce_scratch_for(&ex.gateup, conv.gu_cr, &ex.down, conv.dn_cr);
        let mut scratch_new: Option<(Handle, Handle, usize, u64)> = None;
        if self.partials_bytes < pneed || self.ones_len < oneed {
            {
                let ctx = self.ctx();
                unsafe {
                    let p = ctx.dev(pneed.max(4) as usize);
                    let ones_v: Vec<f32> = vec![1.0; oneed.max(4)];
                    let o = ctx.up_f32(&ones_v);
                    scratch_new = Some((p, o, oneed, pneed));
                }
            }
        }
        let (partials, ones, _ones_len, pb) = match scratch_new {
            Some((p, o, l, c)) => (p, o, l, c),
            None => (self.partials, self.ones, self.ones_len, self.partials_bytes),
        };
        let reused = self
            .free
            .iter()
            .position(|f| f.bytes == conv.bytes)
            .map(|at| self.free.remove(at));
        // the gateup gemv runs fold=true (no stage-2): its split-K partial rows land in
        // y_gu and the silu step finalises them, the SAME segs() expression the gemv
        // derives its grid from. The down gemv stays split+stage2: its stage-2 reduces the
        // split-K partials into the expert's own row, which the chain copies into the pool's
        // shared reduce buffer — that row is one reduce input either way, and this keeps the
        // chain's own stage-2 form.
        let gu_s = segs(ex.gateup.m as u32, ex.gateup.k as u32 / 32);
        let buf;
        {
            let ctx = self.ctx();
            unsafe {
                let gu_w = ctx.up_u32(&conv.gu_w);
                let gu_dm = ctx.up_u32(&conv.gu_dm);
                let dn_w = ctx.up_u32(&conv.dn_w);
                let dn_dm = ctx.up_u32(&conv.dn_dm);
                let (y_gu, y_dn, y_dn_ptr) = match reused {
                    Some(f) => (f.y_gu, f.y_dn, f.y_dn_ptr),
                    None => {
                        let y_gu = ctx.dev(ex.gateup.m * gu_s as usize * 4);
                        let (y_dn, y_dn_ptr) = mapped_readback(&self.vk, ex.down.m * 4)?;
                        (y_gu, y_dn, y_dn_ptr)
                    }
                };
                let gu = make_gemv(
                    &ctx,
                    conv.gu_cr,
                    gu_w,
                    gu_dm,
                    self.xs_words.0,
                    (self.xs_sum.0, self.xs_scale.0),
                    y_gu,
                    partials,
                    ones,
                    ex.gateup.m as u32,
                    ex.gateup.k as u32,
                    true,
                    conv.gu_sb,
                    conv.gu_tl,
                );
                let silu = make_step_named(
                    &ctx,
                    &silu_mul_q_slot_bytes(self.mdff as u32, conv.dn_dpw as u32, gu_s),
                    &[
                        y_gu,
                        y_gu,
                        self.slot_words.0,
                        self.slot_sx.0,
                        self.slot_xs.0,
                    ],
                    1,
                    1,
                    "vram_silu_q_slot",
                );
                let dn = make_gemv(
                    &ctx,
                    conv.dn_cr,
                    dn_w,
                    dn_dm,
                    self.slot_words.0,
                    (self.slot_xs.0, self.slot_sx.0),
                    y_dn,
                    partials,
                    ones,
                    ex.down.m as u32,
                    ex.down.k as u32,
                    false,
                    conv.dn_sb,
                    conv.dn_tl,
                );
                buf = ExpertBuf {
                    gen,
                    gu,
                    silu,
                    dn,
                    y_gu,
                    y_dn,
                    y_dn_ptr,
                    bytes: conv.bytes,
                    gu_dpw: conv.gu_dpw,
                };
            }
        }
        if let Some((p, o, l, _c)) = scratch_new {
            self.partials = p;
            self.ones = o;
            self.ones_len = l;
            self.partials_bytes = pb;
        }
        Ok(buf)
    }

    /// Releases one expert's buffer set to the free list (the policy side already dropped the
    /// residency; this drops the device half).
    fn release_buf(&mut self, layer: usize, e: usize) {
        let key = self.key_of(layer, e);
        if let Some(buf) = self.bufs.remove(&key) {
            self.free.push(FreeBuf {
                bytes: buf.bytes,
                y_gu: buf.y_gu,
                y_dn: buf.y_dn,
                y_dn_ptr: buf.y_dn_ptr,
            });
        }
    }

    /// **The layer's pooled hits and host-served rows: one reduce, one readback.** Validates
    /// every handle against the live buffers first (a same-token admission may have evicted a
    /// hit — its generation no longer matches, and that expert degrades to the CPU path), then
    /// fills the reduce rows — the `host_rows` (a miss's CPU-computed SwiGLU row, f64 → f32)
    /// first, then per valid hit a copy of the expert's `y_dn` row — and records the ONE
    /// reduce dispatch (`gemv_bytes(hidden, n_rows, …, F32)` over [rows, weights, y]: the
    /// chain's own stage-2 form with the router's mixture weights as the `ones` operand). One
    /// submit, one drain, and the seam reads back the ONE reduced row into the f64
    /// accumulator. Returns per-hit success; `false` entries were NOT accumulated (the
    /// caller's CPU fallback adds them after).
    fn run_hits(
        &mut self,
        layer: usize,
        hits: &[(usize, f64, PoolHandle)],
        host_rows: &[(f64, Vec<f64>)],
        h2: &[f64],
        out: &mut [f64],
    ) -> Vec<bool> {
        let mut ok = vec![false; hits.len()];
        let mut valid: Vec<usize> = Vec::new();
        let mut dpw = 0usize;
        for (i, (_e, _w, h)) in hits.iter().enumerate() {
            if let Some(buf) = self.bufs.get(&self.key_of(h.layer, h.expert)) {
                if buf.gen == h.gen {
                    valid.push(i);
                    if dpw == 0 {
                        dpw = buf.gu_dpw;
                    }
                }
            }
        }
        let n_rows = host_rows.len() + valid.len();
        if n_rows == 0 {
            return ok;
        }
        if !valid.is_empty() {
            self.quantize_h2(h2, dpw);
        }
        {
            // THE PER-DISPATCH LINE (`SERVEFOLD_GPU_DEBUG=1`): device timestamps around every
            // dispatch of the pool's chain — the mechanism `GpuDecode::new`'s DEC_PROF uses — so
            // the pool's segment can be held against the bytes rule per dispatch, not only per
            // submit_wait bracket. The pool is sized EXACTLY for the ticks written (one before
            // the chain, one after each dispatch, one after the copies, one after the reduce):
            // `read_timestamps` waits on every query the pool carries, so an over-allocated
            // pool would wait forever.
            let prof = std::env::var("SERVEFOLD_GPU_DEBUG")
                .map(|v| v != "0")
                .unwrap_or(false)
                && self.vk.timestamp_valid_bits > 0;
            let mut plabels: Vec<String> = Vec::new();
            let ncopies = usize::from(!valid.is_empty());
            let nticks = 1 + valid.len() * 3 + ncopies + 1;
            let qpool = prof.then(|| unsafe { self.vk.timestamp_pool(nticks as u32) });
            // THE HOST'S PER-LAYER UPLOAD, CONTINUED (the activation rode `quantize_h2`): the
            // mixture weight of every reduce row and the host-served rows themselves — a miss's
            // expert is not resident, so its row is computed on the CPU and written here, cast
            // to the reduce's f32. The row ORDER is the host's own accumulation order today —
            // host-served rows ascending, then the pooled hits ascending — and the reduce folds
            // ascending fp32, so the order is kept; the weights ride with the row indices, one
            // f32 per slot.
            // SAFETY: hits + misses partition `sel`, and `sel` cannot name more than
            // `n_experts` experts, so `n_rows ≤ n_experts` and every write below stays inside
            // the windows sized at open; the device reads them only after the submit below.
            unsafe {
                let wtsp = self.wts.1.cast::<f32>();
                for (i, (w, _)) in host_rows.iter().enumerate() {
                    *wtsp.add(i) = *w as f32;
                }
                for (k, &i) in valid.iter().enumerate() {
                    *wtsp.add(host_rows.len() + k) = hits[i].1 as f32;
                }
                let rp = self.dn_rows.1.cast::<f32>();
                for (j, (_w, d)) in host_rows.iter().enumerate() {
                    assert!(
                        d.len() == self.hidden,
                        "vram-pool: a host-served row is {} wide, hidden is {}",
                        d.len(),
                        self.hidden
                    );
                    let row = std::slice::from_raw_parts_mut(rp.add(j * self.hidden), self.hidden);
                    for (r, &v) in row.iter_mut().zip(d) {
                        *r = v as f32;
                    }
                }
            }
            // the reduce dispatch for this row count: its three bindings are pool-level
            // constants, so each count builds its step once and the cache rides admissions
            let nr = n_rows as u32;
            if !self.reduces.contains_key(&nr) {
                let ctx = self.ctx();
                let step = unsafe {
                    make_step_named(
                        &ctx,
                        &gemv_bytes(self.hidden as u32, nr, local_wg(), 1, Carrier::F32),
                        &[self.dn_rows.0, self.wts.0, self.y_out.0],
                        (self.hidden as u32).div_ceil(local_wg()),
                        1,
                        "pool_row_reduce",
                    )
                };
                self.reduces.insert(nr, step);
            }
            // SAFETY: every buffer below was allocated by this pool and its descriptors were
            // bound at admission; the command buffer is reset, recorded, ended and drained
            // synchronously, so the mapped readback rows are complete when they are read.
            unsafe {
                self.vk.reset_cb(self.cb);
                self.vk.begin(self.cb);
                if let Some(q) = &qpool {
                    self.vk.cmd_reset_timestamps(self.cb, q);
                    self.vk
                        .cmd_write_timestamp(self.cb, q, STAGE_ALL_COMMANDS, 0);
                }
                for &i in &valid {
                    let (_e, _w, h) = &hits[i];
                    let buf = self
                        .bufs
                        .get(&self.key_of(h.layer, h.expert))
                        .expect("validated above");
                    rec_gemv(&self.vk, self.cb, &buf.gu);
                    if let Some(q) = &qpool {
                        plabels.push(format!(
                            "gu m{} k{} {:.2}MB",
                            buf.gu.m,
                            buf.gu.k,
                            buf.gu.bytes as f64 / 1e6
                        ));
                        self.vk.cmd_write_timestamp(
                            self.cb,
                            q,
                            STAGE_ALL_COMMANDS,
                            plabels.len() as u32,
                        );
                    }
                    rec_step(&self.vk, self.cb, &buf.silu);
                    if let Some(q) = &qpool {
                        plabels.push("silu".to_string());
                        self.vk.cmd_write_timestamp(
                            self.cb,
                            q,
                            STAGE_ALL_COMMANDS,
                            plabels.len() as u32,
                        );
                    }
                    rec_gemv(&self.vk, self.cb, &buf.dn);
                    if let Some(q) = &qpool {
                        plabels.push(format!(
                            "dn m{} k{} {:.2}MB",
                            buf.dn.m,
                            buf.dn.k,
                            buf.dn.bytes as f64 / 1e6
                        ));
                        self.vk.cmd_write_timestamp(
                            self.cb,
                            q,
                            STAGE_ALL_COMMANDS,
                            plabels.len() as u32,
                        );
                    }
                }
                if !valid.is_empty() {
                    // the valid hits' down rows into their reduce slots — one copy each. The
                    // COMPUTE→TRANSFER edge orders the down gemv's stage-2 writes ahead of the
                    // copies; the TRANSFER→COMPUTE edge (the upload path's own, reversed)
                    // orders the copies ahead of the reduce.
                    self.vk.barrier(
                        self.cb,
                        STAGE_COMPUTE,
                        STAGE_TRANSFER,
                        ACCESS_SHADER_WRITE,
                        ACCESS_TRANSFER_READ,
                    );
                    for (k, &i) in valid.iter().enumerate() {
                        let h = &hits[i].2;
                        let buf = self
                            .bufs
                            .get(&self.key_of(h.layer, h.expert))
                            .expect("validated above");
                        let region = BufferCopy {
                            src_offset: 0,
                            dst_offset: ((host_rows.len() + k) * self.hidden * 4) as u64,
                            size: (self.hidden * 4) as u64,
                        };
                        (self.vk.copy_buffer)(self.cb, buf.y_dn, self.dn_rows.0, 1, &region);
                    }
                    if let Some(q) = &qpool {
                        plabels.push("cp".to_string());
                        self.vk.cmd_write_timestamp(
                            self.cb,
                            q,
                            STAGE_ALL_COMMANDS,
                            plabels.len() as u32,
                        );
                    }
                    self.vk.barrier(
                        self.cb,
                        STAGE_TRANSFER,
                        STAGE_COMPUTE,
                        ACCESS_TRANSFER_WRITE,
                        ACCESS_SHADER_READ,
                    );
                }
                // THE REDUCE: one dispatch — rows ascending (the host-served rows first, then
                // the hits, the host's own accumulation order), each weighted by the router's
                // mixture weight; its own dispatch because a fold inside a consuming kernel
                // would race past the workgroup barrier (the seam-floor finding)
                let red = self.reduces.get(&nr).expect("built above");
                rec_step(&self.vk, self.cb, red);
                if let Some(q) = &qpool {
                    plabels.push("reduce".to_string());
                    self.vk.cmd_write_timestamp(
                        self.cb,
                        q,
                        STAGE_ALL_COMMANDS,
                        plabels.len() as u32,
                    );
                }
                check((self.vk.end_cb)(self.cb), "vkEndCommandBuffer");
                self.vk.submit_wait(self.cb);
                if let Some(q) = &qpool {
                    let ts = self.vk.read_timestamps(q);
                    let mut line = String::new();
                    for (w, l) in plabels.iter().enumerate() {
                        let us = (ts[w + 1].wrapping_sub(ts[w])) as f64
                            * self.vk.timestamp_period as f64
                            / 1000.0;
                        line.push_str(&format!(" {l} {us:.1} |"));
                    }
                    eprintln!("[gpuprof-pool] layer {layer} hits {} {}", valid.len(), line);
                }
                // THE ONE READBACK: the reduced row carries every hit's and every host-served
                // row's weighted contribution, so the f64 accumulator takes it once — the
                // seam's whole read
                let row = std::slice::from_raw_parts(self.y_out.1.cast::<f32>(), self.hidden);
                for (o, &v) in out.iter_mut().zip(row) {
                    *o += v as f64;
                }
            }
        }
        for &i in &valid {
            ok[i] = true;
        }
        ok
    }

    /// Host quantisation of the one activation every gateup slot folds — the convention
    /// `GpuPrefill::matmat` established, term for term: per-32-block absmax/127 (scale 1.0 on
    /// an all-zero block), round-half-away int8, the `dpw`-deinterleaved word order the DP4A
    /// kernel reads, one true-f32 `Σx` stream and one scale stream per block.
    fn quantize_h2(&self, h2: &[f64], dpw: usize) {
        let hidden = self.hidden;
        assert!(
            h2.len() == hidden,
            "vram-pool: h2 width {} != hidden {hidden}",
            h2.len()
        );
        let blocks = hidden / 32;
        let mut q8 = vec![0i8; hidden];
        let words = self.xs_words.1.cast::<u32>();
        let sums = self.xs_sum.1.cast::<f32>();
        let scales = self.xs_scale.1.cast::<f32>();
        // SAFETY: each mapped window was sized for exactly this many elements (hidden/4
        // words, hidden/32 f32 per stream), and the writes below stay in those bounds by
        // construction; the device reads them only after the submit that follows.
        unsafe {
            for bl in 0..blocks {
                let seg = &h2[bl * 32..bl * 32 + 32];
                let mx = seg.iter().fold(0f64, |a, &v| a.max(v.abs()));
                let s = if mx > 0.0 { mx as f32 / 127.0 } else { 1.0 };
                *sums.add(bl) = seg.iter().sum::<f64>() as f32;
                *scales.add(bl) = s;
                for (q, &v) in q8[bl * 32..bl * 32 + 32].iter_mut().zip(seg) {
                    *q = ((v as f32) / s).round() as i8;
                }
            }
            for c in 0..hidden / 4 {
                let (cc, ll) = (c / dpw, c % dpw);
                let base0 = cc * 4 * dpw;
                let mut word = 0u32;
                for j in 0..4 {
                    word |= ((q8[base0 + ll + j * dpw] as u8) as u32) << (j * 8);
                }
                *words.add(c) = word;
            }
        }
    }

    /// The `SERVEFOLD_VRAM_POOL_REPORT=<steps>` line: running totals every N routed
    /// layer-calls (default 256 — about five decode tokens on a 48-MoE-layer stack; `0`
    /// silences). The measurement quotes these.
    fn maybe_report(&mut self) {
        let (tok, t, rate, resident, entries, budget) = {
            let Some(pool) = self.pool.as_ref() else {
                return;
            };
            (
                pool.token(),
                pool.totals(),
                pool.hit_rate(),
                pool.resident_bytes(),
                pool.resident_entries(),
                pool.budget(),
            )
        };
        if tok == 0 || tok == self.last_report {
            return;
        }
        let every = report_interval();
        if every == 0 || tok % every != 0 {
            return;
        }
        self.last_report = tok;
        eprintln!(
            "[vram-pool] step {tok}: {} hits / {} misses ({:.1}% hit) · {} evictions · {} B \
             uploaded · resident {} B in {} experts (budget {} B)",
            t.hits,
            t.misses,
            100.0 * rate,
            t.evictions,
            t.bytes_uploaded,
            resident,
            entries,
            budget
        );
    }
}

/// The report cadence: `SERVEFOLD_VRAM_POOL_REPORT=<layer-calls>`, default 256, `0` silences.
fn report_interval() -> u64 {
    static N: std::sync::LazyLock<u64> =
        std::sync::LazyLock::new(|| match std::env::var("SERVEFOLD_VRAM_POOL_REPORT") {
            Err(_) => 256,
            Ok(v) if v.trim().is_empty() => 256,
            Ok(v) => v
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("SERVEFOLD_VRAM_POOL_REPORT={v}: not a step count")),
        });
    *N
}

#[cfg(test)]
mod gpu_pool_tests {
    use super::*;
    use crate::serve::model::{pack_proj_f32, VramPool as Pool, VramPoolOpts};

    /// xorshift64 — no `rand` dependency for a fixture.
    struct Xs(u64);

    impl Xs {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn f32(&mut self) -> f32 {
            ((self.next() >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        }
    }

    /// The CPU `swiglu` the chain is graded against, computed from the RAW f32 weights the
    /// charts were packed from — row-major `[row, k]`, gate rows first, up rows after.
    fn ref_swiglu(
        gate: &[f32],
        up: &[f32],
        down: &[f32],
        h2: &[f64],
        dff: usize,
        hidden: usize,
    ) -> Vec<f64> {
        let mut a = vec![0f64; dff];
        for i in 0..dff {
            let g: f64 = (0..hidden)
                .map(|j| gate[i * hidden + j] as f64 * h2[j])
                .sum();
            let u: f64 = (0..hidden).map(|j| up[i * hidden + j] as f64 * h2[j]).sum();
            a[i] = g / (1.0 + (-g).exp()) * u;
        }
        let mut out = vec![0f64; hidden];
        for (oi, o) in out.iter_mut().enumerate() {
            *o = (0..dff).map(|i| down[oi * dff + i] as f64 * a[i]).sum();
        }
        out
    }

    fn expert(seed: u64, hidden: usize, dff: usize) -> (ExpertW, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut rng = Xs(seed);
        let gate: Vec<f32> = (0..dff * hidden).map(|_| rng.f32()).collect();
        let up: Vec<f32> = (0..dff * hidden).map(|_| rng.f32()).collect();
        let dn: Vec<f32> = (0..hidden * dff).map(|_| rng.f32()).collect();
        let gateup = pack_proj_f32(Carrier::Q8, &[&gate, &up], hidden, false);
        let down = pack_proj_f32(Carrier::Q8, &[&dn], dff, false);
        (ExpertW { gateup, down }, gate, up, dn)
    }

    /// **THE DEVICE TESTS, ONE CONTEXT** — the chain matches the CPU swiglu; the weighted
    /// sum over two slots is the reference sum; eviction releases and re-admission reuses.
    /// ONE test on ONE PoolGpu on purpose: the never-destroyed Vulkan contexts (the pinned
    /// modelfold has no Drop) pile up per test, and two or more live contexts segfault the
    /// loader's atexit teardown after the last assertion — one context per process exits
    /// clean. That asymmetry cost the first hardware run three spurious 139s.
    #[test]
    fn vram_pool_device_chain_weighted_sum_and_eviction() {
        let (hidden, dff) = (64usize, 32usize);
        let Some(mut pg) = PoolGpu::open_shaped(hidden, dff, 1, 2).ok() else {
            eprintln!("vram-pool test: no Vulkan device — skipping");
            return;
        };
        let h2: Vec<f64> = {
            let mut rng = Xs(0xABCD_0002);
            (0..hidden).map(|_| rng.f32() as f64).collect()
        };

        // ── phase 1: the single-expert chain equals the CPU swiglu ──────────────────────
        let (ex0, gate, up, dn) = expert(0x5EED_0001, hidden, dff);
        let bytes = host_expert_charts(&ex0).expect("charts convert").bytes;
        let want = ref_swiglu(&gate, &up, &dn, &h2, dff, hidden);
        pg.pool = Some(Pool::new(
            1,
            2,
            bytes,
            VramPoolOpts {
                budget: 1 << 30,
                floor_slots: 0,
                upload_share: 1.0,
            },
        ));
        pg.admit_expert(0, 0, &ex0);
        let h = pg
            .pool
            .as_ref()
            .and_then(|p| p.lookup(0, 0))
            .expect("admitted");
        let mut out = vec![0f64; hidden];
        let ok = pg.run_hits(0, &[(0, 1.0, h)], &[], &h2, &mut out);
        assert!(ok[0], "the chain did not run");
        assert_chain_close(&out, &want, "single expert");

        // ── phase 2: the weighted sum over two slots is the reference sum ────────────────
        // the shared slot scratch is strictly ordered (each expert's silu writes it after
        // its gateup, before its down), so the sum is each expert's own contribution,
        // weighted, not slot 0 twice.
        let (exa, ga, ua, da) = expert(0x1111_0003, hidden, dff);
        let (exb, gb, ub, db) = expert(0x2222_0004, hidden, dff);
        let wa = ref_swiglu(&ga, &ua, &da, &h2, dff, hidden);
        let wb = ref_swiglu(&gb, &ub, &db, &h2, dff, hidden);
        let want2: Vec<f64> = wa.iter().zip(&wb).map(|(a, b)| 0.3 * a + 0.7 * b).collect();
        pg.pool = Some(Pool::new(
            1,
            2,
            bytes,
            VramPoolOpts {
                budget: 1 << 30,
                floor_slots: 0,
                upload_share: 1.0,
            },
        ));
        pg.admit_expert(0, 0, &exa);
        pg.admit_expert(0, 1, &exb);
        let ha = pg
            .pool
            .as_ref()
            .and_then(|p| p.lookup(0, 0))
            .expect("e0 resident");
        let hb = pg
            .pool
            .as_ref()
            .and_then(|p| p.lookup(0, 1))
            .expect("e1 resident");
        let mut out2 = vec![0f64; hidden];
        let ok = pg.run_hits(0, &[(0, 0.3, ha), (1, 0.7, hb)], &[], &h2, &mut out2);
        assert!(ok[0] && ok[1], "the chain did not run for both slots");
        assert_chain_close(&out2, &want2, "two-slot weighted chain");

        // ── phase 3: eviction releases, re-admission reuses ─────────────────────────────
        // e1 rides a DIFFERENT byte shape (Q4 charts against e0's Q8): a donated set only
        // serves an admission of the same shape, so e0's eviction stays observable in the
        // free list instead of being donated straight to e1's upload.
        let mut rng = Xs(0x5555_0007);
        let g1: Vec<f32> = (0..dff * hidden).map(|_| rng.f32()).collect();
        let u1: Vec<f32> = (0..dff * hidden).map(|_| rng.f32()).collect();
        let d1: Vec<f32> = (0..hidden * dff).map(|_| rng.f32()).collect();
        let ex_q4 = ExpertW {
            gateup: pack_proj_f32(Carrier::Q4, &[&g1, &u1], hidden, false),
            down: pack_proj_f32(Carrier::Q4, &[&d1], dff, false),
        };
        pg.pool = Some(Pool::new(
            1,
            2,
            bytes,
            VramPoolOpts {
                budget: bytes,
                floor_slots: 0,
                upload_share: 1.0,
            },
        ));
        pg.admit_expert(0, 0, &ex0);
        let stale = pg
            .pool
            .as_ref()
            .and_then(|p| p.lookup(0, 0))
            .expect("e0 resident");
        assert!(pg.bufs.contains_key(&pg.key_of(0, 0)));
        assert!(pg.free.is_empty());
        pg.admit_expert(0, 1, &ex_q4);
        assert!(pg.bufs.contains_key(&pg.key_of(0, 1)));
        assert!(!pg.bufs.contains_key(&pg.key_of(0, 0)), "e0 still buffered");
        assert_eq!(pg.free.len(), 1, "e0's set did not reach the free list");
        let ok = pg.run_hits(0, &[(0, 1.0, stale)], &[], &h2, &mut vec![0f64; hidden]);
        assert!(!ok[0], "a stale handle ran a chain");
        pg.pool.as_mut().unwrap().route(0, 0);
        pg.admit_expert(0, 0, &ex0);
        assert!(pg.bufs.contains_key(&pg.key_of(0, 0)));
        assert_eq!(
            pg.free.len(),
            1,
            "re-admission allocated instead of reusing"
        );
        let h = pg
            .pool
            .as_ref()
            .and_then(|p| p.lookup(0, 0))
            .expect("e0 re-admitted");
        let mut out3 = vec![0f64; hidden];
        let ok = pg.run_hits(0, &[(0, 1.0, h)], &[], &h2, &mut out3);
        assert!(ok[0], "the re-admitted expert's chain did not run");
        assert_chain_close(&out3, &want, "re-admitted expert");
    }

    /// The device chain's grader: absolute deviation against the row scale — the chain's
    /// own noise floor is two int8 quantisations moving slot codes ±1 at rounding
    /// boundaries, and a pure relative metric explodes exactly where a random fixture's
    /// reference nearly cancels. Measured on the desktop 3060: worst |dev| ≈ 0.6 against a
    /// row scale ≈ 35; a genuinely broken chain reads orders above it.
    fn assert_chain_close(out: &[f64], want: &[f64], what: &str) {
        let scale = want.iter().fold(0f64, |m, &v| m.max(v.abs()));
        let worst = out
            .iter()
            .zip(want)
            .map(|(&o, &w)| (o - w).abs())
            .fold(0f64, f64::max);
        eprintln!("[vram-pool] test: {what} worst |dev| {worst:.3e} (row scale {scale:.3e})");
        assert!(
            worst <= 0.05 * scale,
            "{what}: worst |dev| {worst:.3e} over row scale {scale:.3e}"
        );
    }
}
