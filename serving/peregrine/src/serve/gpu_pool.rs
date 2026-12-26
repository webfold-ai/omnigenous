//! **THE VRAM SIDE OF THE EXPERT POOL** (`SERVEFOLD_VRAM_POOL=1`, feature `gpu`) — device
//! buffers per pooled `(layer, expert)`, the per-expert gemvs, and the one-recorded-chain
//! runner the pool's hits execute as.
//!
//! Division of labour with [`crate::serve::model::vram_pool`]: THAT side decides — which
//! experts are resident, the byte budget, whom to evict, the counters. THIS side holds — one
//! buffers per resident expert (its gateup and down charts, uploaded exactly the
//! way [`GpuDecode`][crate::serve::gpu::GpuDecode] uploads a dense projection, superblock and
//! two-level faces included — and where the CPU face is one of THE FILE'S OWN, the chart is
//! built at insert from those bytes AS STORED (Orca item 708): `model::quant`'s `q4k_gpu_chart`
//! converts the Q4_K passthrough face to the Q4 carrier; the basis's own packers
//! (`as_stored_native_chart`) carry a native Q8_0, Q5_K, IQ4_XS, IQ4_NL or IQ face through the
//! carrier the basis serves its type with, and native Q6_K rides the per-16 chart
//! [`crate::serve::gpu_q6`] builds and the per-16 gemv that unfolds it — the file's codes and
//! scales carried raw, no re-chart; the CPU face stays native and the CPU path never repacks
//! for a miss),
//! the two [`Gemv`]s and the per-expert SwiGLU quantise step built
//! ONCE at admission against those buffers, and the ONE gather window the layer's hits copy
//! their down rows into (one DMA copy per hit inside the same command buffer, one mapped read
//! after the drain — the readback shape [`GpuDecode`][crate::serve::gpu::GpuDecode] uses for
//! its logits). An eviction releases the accounting on the policy side and moves the buffers
//! to a
//! free list here; the next admission of the same byte shape reuses them. Device buffers are
//! never destroyed in this file — the same never-freed convention `GpuDecode` runs on — so
//! "release" means the set returns to the pool's own free list, and the byte budget the policy
//! side enforces is what caps actual device residency.
//!
//! THE CHAIN. `cpu_ffn`'s routed loop stays the reference; the pool's hits take a per-layer
//! device chain. One activation (`h2`, already normed — the reference quantises it on
//! the host with the exact convention `GpuPrefill::matmat` established: per-32-block
//! absmax/127, round-half-away int8, the DEINTERLEAVED word order `dpw` fixes (plus the
//! contiguous window when a Q6_K gateup rides the layer), one true-f32
//! `Σx` stream and one scale stream per block), then per pooled expert one gateup gemv, one
//! slot-0 `silu_mul_q_slot`, one down gemv — all
//! recorded into ONE command buffer with ONE DMA gather of the down rows at the end, one
//! `submit_wait` per layer, and the gathered rows folded into the f64
//! accumulator with the router's mixture weight in ONE host walk. A pool MISS runs today's
//! CPU path verbatim and may admit afterwards; a STALE handle (the policy evicted between the
//! route and the chain — a same-token admission can name a hit as its victim) degrades that
//! expert to the same CPU path, which is what makes a stale generation harmless.
//!
//! With the flag unset nothing here is ever constructed: the gate reads
//! `SERVEFOLD_VRAM_POOL` once, finds it closed, and [`vram_routed`] answers `false` forever —
//! the reference loop in `cpu_ffn` runs byte-identically, which the existing `cpu_ffn` tests
//! pin.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex};

use nous::gpu::decode::pack::{
    pack_iq1_m_raw, pack_iq1_s_raw, pack_iq2_s_raw, pack_iq2_xs_raw, pack_iq2_xxs_raw,
    pack_iq3_s_raw, pack_iq3_xxs_raw, pack_iq4_nl_raw, pack_iq4_xs_raw, pack_q5_k_raw,
};
use nous::gpu::nn::{
    coopmat_gemm_chart_bytes, coopmat_gemm_groups, coopmat_gemm_swiglu_bytes, quantize_batch_bytes,
    silu_mul_q_fold_bytes, silu_mul_q_slot_fold_bytes, swiglu_batch_bytes, two_level_chart_buffer,
};
use nous::gpu::simt::{gemv_dp4a_batch_bytes, Carrier};
use nous::gpu::*;

use crate::serve::gpu::{
    carrier_of, device_face, local_wg, make_gemv, make_step_named, prefill_tile, rec_gemv,
    rec_step, sb_face, segs, tl_face, Gemv, GpuCtx, Step, STAGE_CAP,
};
use crate::serve::model::{
    cpu_expert_swiglu, fetch_expert_weights_static, fetch_threads, peak_rss_bytes, pool_static_row,
    price_expert_for_pool, routed_expert_weights, routed_experts_weights_parallel,
    vram_pool_opts_from_env, AdmitOutcome, Config, CpuWeights, ExpertW, LayerW, PoolHandle, Proj,
    VramPool,
};

/// The gate. `LazyLock` holds the cell and its initializer; the POOL itself is runtime input —
/// the model's shapes arm it on the first [`vram_routed`] call (the env read happens once,
/// inside [`open_gate`]) — and [`shared_rides`] only ever PEEKS, so the device chain's step
/// loop can ask before any routed call has armed the pool.
enum Gate {
    Unopened,
    Closed,
    Open(Box<PoolGpu>),
}

static GATE: LazyLock<Mutex<Gate>> = LazyLock::new(|| Mutex::new(Gate::Unopened));

/// **The shared expert's ride-along check, for the device chain's step loop.** `true` = the
/// pool is armed, its policy is built, and this layer's shared pair has device buffers — the
/// caller may skip its own shared-FFN segment and take the row from [`vram_routed`]'s
/// `shared_out`. Builds the layer's buffers on the first ask that can answer true; a pair that
/// cannot ride (no `shared`, or a build failure) answers `false` and is remembered, so the
/// caller's own segment keeps serving it. NEVER arms the gate: before the first routed call the
/// answer is `false` and the chain runs today's path, the warmup token included.
pub fn shared_rides(lw: &LayerW, layer: usize) -> bool {
    if !rows_on() {
        return false;
    }
    let mut g = GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Gate::Open(pg) = &mut *g else {
        return false;
    };
    if pg.pool.is_none() {
        return false;
    }
    let Some(sh) = lw.shared.as_ref() else {
        return false;
    };
    pg.ensure_shared(layer, &sh.gateup, &sh.down)
}

/// Whether an upload error is a NAMED REFUSAL (the budget or the device said no) rather than
/// an unbuildable shape: the first stops admitting, the second only sends this expert to the CPU.
fn is_named_refusal(m: &str) -> bool {
    m.contains("refused by name") || m.contains("ran out of memory")
}

/// The gather window's slot count — the hits of one layer (`route_topk`'s k). A hit beyond
/// the cap never reaches the chain: `run_hits` leaves its slot `false` and the caller serves
/// it on the CPU path, so a wider top-k degrades to CPU, never to wrong numbers.
const GATHER_CAP: usize = 64;

/// The batched expert path's padded row count (Orca item 708): the int8 batch GEMM's token tile.
/// A row set smaller than this is zero-padded; a layer routes at most [`GATHER_CAP`] rows to one
/// expert, so one tile always covers it.
const BATCH_ROWS: usize = 64;

/// `SERVEFOLD_VRAM_POOL_ROWS=0`: the per-ROW pool chain ([`vram_routed`], the decode step's
/// expert seam, and the shared pair's ride with it) answers nothing and the host fastrow serves
/// every expert, while the chunk prefill's BATCHED path ([`vram_routed_batch`]) keeps the pool.
/// Unset or any other value keeps the per-row chain on (the item 659 behaviour). Measured on the
/// UD-Q4_K_M file on the RTX 3060 (Orca item 708): with the per-row chain on, decode reads
/// 3.65 to 4.54 tok/s against 5.13 to 5.39 with it off - eight experts a layer a token through
/// the row kernels, the Q5_K and per-16 Q6_K projections' row gemvs among them, against the
/// host's one weight pass over the eight - so the serving configuration this item recommends
/// for the 8 GB card is the pool with the batch path and `ROWS=0`.
fn rows_on() -> bool {
    std::env::var("SERVEFOLD_VRAM_POOL_ROWS")
        .map(|v| v != "0")
        .unwrap_or(true)
}

/// Whether the pool's gate is open (the pool armed on this device) — for the tests that must
/// know the batched path actually served rather than silently fallen back to the host.
pub fn pool_armed() -> bool {
    let g = GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    matches!(*g, Gate::Open(_))
}

/// **The `cpu_ffn` seam.** Arms the gate on the first routed MoE call (the env read happens
/// once, inside [`open_gate`]), then answers for every call after: `true` = `out` holds the
/// routed mixture (hits on the device, misses through today's CPU path), `false` = the gate is
/// closed and the caller must run the reference loop unchanged. `shared_out` — `Some` asks the
/// pool to ALSO record the layer's shared pair into the hits' chain and write the reduced row
/// there (the device chain's step loop, which consulted [`shared_rides`] before skipping its
/// own segment); `None` = the routed mixture only, the reference callers' shape.
pub fn vram_routed(
    cfg: &Config,
    lw: &LayerW,
    layer: usize,
    sel: &[(usize, f64)],
    h2: &[f64],
    out: &mut [f64],
    shared_out: Option<&mut [f64]>,
) -> bool {
    if !rows_on() {
        return false;
    }
    let mut g = GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if matches!(*g, Gate::Unopened) {
        *g = match open_gate(cfg) {
            Some(pg) => Gate::Open(Box::new(pg)),
            None => Gate::Closed,
        };
    }
    let Gate::Open(pg) = &mut *g else {
        return false;
    };
    pg.routed_ffn(lw, layer, sel, h2, out, shared_out)
}

/// **THE BATCHED ROUTED EXPERTS ON DEVICE** (Orca item 708). The chunk prefill's seam: for each
/// distinct expert of the layer that the VRAM pool holds, the rows that routed to it run the int8
/// batch GEMM chain on device and are folded into `out` with the router weight; the returned ids
/// are the experts served that way. Every other expert is the caller's host fastrow - the device
/// path is an addition, never a substitution. Empty when the pool is off or not armed.
pub fn vram_routed_batch(
    cfg: &Config,
    lw: &LayerW,
    layer: usize,
    rows: &[Vec<f64>],
    sels: &[Vec<(usize, f64)>],
    out: &mut [Vec<f64>],
) -> Vec<usize> {
    let mut g = GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if matches!(*g, Gate::Unopened) {
        *g = match open_gate(cfg) {
            Some(pg) => Gate::Open(Box::new(pg)),
            None => Gate::Closed,
        };
    }
    let Gate::Open(pg) = &mut *g else {
        return Vec::new();
    };
    pg.routed_ffn_batch(lw, layer, rows, sels, out)
}

/// **THE MISSES' PARALLEL COMPUTE** — each miss's [`cpu_expert_swiglu`] (its two projections
/// against the same `h2`) runs on the fetch threads at once, instead of one after another on
/// the seam's thread. The same scoped shape [`fetch_experts_parallel`] runs: the cap is
/// `SERVEFOLD_FETCH_THREADS` (the one knob sizes both halves of the miss path), the misses
/// are chunked across it, and the rows come back IN THE ROUTED ORDER for the caller's
/// weighted fold — each row is independent, so the split is exact: the serial compute's
/// arithmetic, token for token, only the wall clock moves. One miss (or none) needs no pool.
fn misses_swiglus_parallel(weights: &[CpuWeights<'_>], h2: &[f64], dff: usize) -> Vec<Vec<f64>> {
    if weights.len() <= 1 {
        return weights
            .iter()
            .map(|ex| cpu_expert_swiglu(&ex.gateup, &ex.down, h2, dff))
            .collect();
    }
    let threads = fetch_threads().min(weights.len());
    let chunk = weights.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let slice = &weights[t * chunk..((t + 1) * chunk).min(weights.len())];
            handles.push(scope.spawn(move || {
                slice
                    .iter()
                    .map(|ex| cpu_expert_swiglu(&ex.gateup, &ex.down, h2, dff))
                    .collect::<Vec<_>>()
            }));
        }
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("the miss-compute pool panicked"))
            .collect()
    })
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

/// **THE JOINT REPORT'S NUMBERS** (`SERVEFOLD_MEM=1`'s `moe-pool` lines, via `mem.rs`): per
/// layer the static and dynamic resident counts, then the miss bill — pool hits, misses
/// served from the host-resident tier, misses read from the drive. `None` while the gate is
/// closed or the pool is not armed yet.
/// * `(static, dynamic)` per layer
/// * pool hits · misses from tier1 · misses from drive
pub type PoolJointReport = (Vec<(usize, usize)>, u64, u64, u64);

pub fn pool_joint_report() -> Option<PoolJointReport> {
    let g = GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Gate::Open(pg) = &*g else {
        return None;
    };
    let pool = pg.pool.as_ref()?;
    let layers = (0..pg.n_layers)
        .map(|l| (pool.static_count_of(l), pool.dynamic_count_of(l)))
        .collect();
    let t = pool.totals();
    Some((layers, t.hits, t.misses_from_tier1, t.misses_from_drive))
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
    /// the four chart planes the gemvs bind (kept so an eviction can hand them back for reuse)
    gu_w: Handle,
    gu_dm: Handle,
    dn_w: Handle,
    dn_dm: Handle,
    /// the gateup output (device-local; the silu step reads it twice — silu(g)·u)
    y_gu: Handle,
    /// the down output, device-local; the per-layer chain copies every hit's row into ONE
    /// mapped gather window and the host reads that once after the drain
    y_dn: Handle,
    /// the device bytes this buffer set occupies (the policy side's accounting mirror)
    bytes: u64,
    /// the byte shape the free list matches on (chart lengths and output rows)
    shape: BufShape,
    /// the gateup chart's `pack()/4` — the activation deinterleave the host quantiser packs
    /// `h2` with (per-layer uniform by the loader's keep set)
    gu_dpw: usize,
    /// the gateup chart is the per-16 Q6_K chart — its gemv folds the contiguous activation
    /// word window ([`PoolGpu::xsq_words`]) the chain fills alongside the shared one
    gu_q6: bool,
    /// the carriers of the two charts, for the batch kernels' own specialization
    gu_cr: Carrier,
    dn_cr: Carrier,
    /// the down chart's `pack()/4` (the batched quantise's deinterleave) and whether it is the
    /// per-16 Q6_K chart
    dn_dpw: usize,
    dn_q6: bool,
    /// the alternate faces each chart took (superblock, two-level): the batch kernels serve the
    /// plain chart only, so a set on one of these rides the per-row gemv instead
    gu_sb: bool,
    gu_tl: bool,
    dn_sb: bool,
    dn_tl: bool,
    /// **THE BATCHED EXPERT KERNELS** (Orca item 708): the dispatches that serve this expert's
    /// routed rows on the device through the carrier its charts were packed at, recorded
    /// against the pool's shared batch scratch. Built lazily by [`PoolGpu::batch_steps`] the
    /// first time a chunk prefill serves this expert; `None` until then (a decode-only run
    /// never builds one).
    bg: Option<BatchSteps>,
}

/// Which batch kernel reads a projection's chart at the basis (Orca item 708, the as-stored
/// rule; [`PoolGpu::batch_kind`] is the table).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BatchKind {
    /// the batch-tiled DP4A GEMM (`gemv_dp4a_batch_bytes`): the plain Q8/Q4/Q2 per-32 charts
    Dp4a,
    /// the cooperative-matrix chart GEMM: the IQ4 lattice pair, which the batch DP4A refuses
    Coopmat,
    /// no batch kernel reads this chart (Q5_K as stored, the per-16 Q6_K chart, the alternate
    /// faces, the IQ2/IQ1/IQ3 lattices): the projection rides its row gemv once per routed row
    Rows,
}

/// The gate/up half of one expert's batched-expert dispatch set (Orca item 708). The weights
/// are this expert's chart planes; the activations and outputs are the pool's ONE shared batch
/// scratch, because the steps are recorded and submitted one expert at a time.
enum GuBatch {
    /// the batch-tiled DP4A GEMM into `y_gu`, then the batched SwiGLU and the batched quantise
    /// of its output into the three down-chart planes
    Dp4a { gu: Step, swi: Step, q: Step },
    /// the cooperative-matrix GEMM with the fused SwiGLU epilogue, writing the down chart
    /// (words, scales, sums) into the one fused buffer the down GEMM reads
    Fused(Step),
    /// the gate/up rides the expert's own per-row gemv, its activation copied row by row from
    /// the batch chart (the whole per-row chain then, the down with it)
    Rows,
}

/// One expert's batched-expert dispatch set (Orca item 708): the gate/up half, and the down
/// GEMM over the rows — `None` when the down projection's chart is the row kernel's alone
/// (Q5_K as stored, the per-16 Q6_K chart), in which case each routed row's down chart is
/// copied into the pool's per-row windows and the expert's own down gemv folds it.
struct BatchSteps {
    gu: GuBatch,
    dn: Option<Step>,
}

/// The shared scratch of the batched expert path (Orca item 708): 64 padded rows (the GEMM's
/// token tile), the gate/up activation chart, the down chart and the output planes. One expert
/// is recorded and submitted at a time, so one set serves every expert of every layer; the
/// weight-side bindings come from the expert's own [`ExpertBuf`].
struct BatchScratch {
    /// the host-written gate/up activation chart of the expert's rows: words (dpw order), the
    /// per-32 sums and the per-32 scales; transfer-source too, for the per-row fallback
    act_w: (Handle, *mut u8),
    act_xs: (Handle, *mut u8),
    act_sx: (Handle, *mut u8),
    /// the gate/up GEMM's f32 output (`cpad × 2·moe_dff`)
    y_gu: Handle,
    /// the batched SwiGLU's f32 output (`cpad × moe_dff`)
    acts: Handle,
    /// the down projection's activation chart, written by the batched quantise
    dn_w: Handle,
    dn_xs: Handle,
    dn_sx: Handle,
    /// the fused epilogue's down chart: `cpad·mdff/4` code words, then the scales and the sums
    dn_chart: Handle,
    /// the down GEMM's f32 output (`cpad × hidden`)
    y_dn: Handle,
    /// the gather readback: one `hidden`-row per served expert-row pair, mapped host-cached
    gather: (Handle, *mut u8),
}

/// The identity a free buffer set is reused under: the four chart plane lengths and the two
/// output rows. Equal shape = equal allocation, so a set serves the next expert of that shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BufShape {
    gu_w: usize,
    gu_dm: usize,
    dn_w: usize,
    dn_dm: usize,
    y_gu: usize,
    y_dn: usize,
}

/// A released buffer set, waiting for the next admission of the same byte shape. ALL SIX
/// buffers are kept: apeiron's runtime never destroys a buffer, so a set that is not reused is
/// device memory the pool has already paid for and can never get back.
struct FreeBuf {
    shape: BufShape,
    bytes: u64,
    gu_w: Handle,
    gu_dm: Handle,
    dn_w: Handle,
    dn_dm: Handle,
    y_gu: Handle,
    y_dn: Handle,
}

/// One layer's shared-expert device set — the same three dispatches the device chain's FFN
/// segment runs, recorded into the pool's hits chain when the layer rides. Charts converted by
/// the CHAIN's [`device_face`] (which re-charts below-Q8 faces at Q8 exactly as the segment's
/// gemvs were built), the silu the segment's exact shader (`silu_mul_q_fold_bytes`), the down still
/// split+stage-2 into a mapped readback row: the row's arithmetic is the segment's, bit for
/// bit; only the submit that produced it moved. The gemvs hold their own bindings; the mapped
/// windows and device buffers stay alive under the pool's never-destroyed convention, so only
/// the readback pointer is kept here.
struct SharedBuf {
    gu: Gemv,
    silu: Step,
    dn: Gemv,
    /// the down output, written by the down gemv straight into a HOST-CACHED mapped row the
    /// host reads after `submit_wait` — the same mapped-readback shape the segment's `dsh` is
    y_dn_ptr: *mut u8,
}

/// One expert's charts, converted on the HOST before the policy decides — the byte count the
/// admission prices is the count actually uploaded, not an estimate. The `q6` flags say which
/// projection the per-16 Q6_K gemv serves.
struct ExpertCharts {
    gu_w: Vec<u32>,
    gu_dm: Vec<u32>,
    gu_cr: Carrier,
    gu_sb: bool,
    gu_tl: bool,
    gu_q6: bool,
    gu_dpw: usize,
    dn_w: Vec<u32>,
    dn_dm: Vec<u32>,
    dn_cr: Carrier,
    dn_sb: bool,
    dn_tl: bool,
    dn_q6: bool,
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
    /// a configuration the pool refused BY NAME (the budget cannot hold one expert, or the
    /// device has no room above the dense face): remembered so the refusal prints once and
    /// every later routed call runs today's CPU path without retrying allocations
    pool_refused: bool,
    /// the first budget refusal has been printed (a per-admission refusal repeats on every
    /// miss; one named line is the record, the counters carry the rest)
    budget_refusal_printed: bool,
    /// Device bytes this pool has actually allocated, measured from the runtime's own counter:
    /// every fresh buffer set, the reduce scratch when it grows, and every shared ride. Monotone:
    /// apeiron never destroys a buffer, so an eviction returns a set to the free list, it does
    /// not give the bytes back.
    held_bytes: u64,
    /// the pool has been full once: the FILL rule stops (see `routed_ffn`) and only the
    /// sampled trickle admits. Latched, never cleared.
    filled: bool,
    /// live buffer sets by packed `(layer, expert)`
    bufs: HashMap<u64, ExpertBuf>,
    /// the layers whose profiled static placement already ran — once per layer, at that
    /// layer's first routed call ([`PoolGpu::place_static`])
    static_placed: std::collections::HashSet<usize>,
    free: Vec<FreeBuf>,
    /// per-layer shared-expert sets (the rides), and the layers whose pair can never ride —
    /// each remembered so the ask costs one hash lookup after the first
    shared: HashMap<usize, SharedBuf>,
    shared_dead: HashSet<usize>,
    /// The first named refusal of a shared-expert set (the budget or the device could not fund
    /// it). The ride then answers `false` forever for that layer and the chain's own FFN
    /// segment keeps serving it; kept as a receipt for the tests and the refusal line.
    shared_refusal: Option<String>,
    /// the shared gu's own activation words (its carrier's deinterleave, dpw `sh_dpw`) —
    /// allocated with the first shared set, written by [`Self::quantize_h2`] alongside the
    /// hits' window: same codes, same per-32 Σx and scales, the u32 word order the carrier's
    xs_words_sh: Option<(Handle, *mut u8)>,
    sh_dpw: Option<usize>,
    // ── the shared per-layer scratch ── the quantised activation the gateup gemvs fold, and
    // the slot-0 SwiGLU output the down gemvs fold. The input is written by the HOST per
    // layer, the slot by the silu step per expert; both are HOST-VISIBLE+COHERENT mapped
    // windows.
    xs_words: (Handle, *mut u8),
    xs_sum: (Handle, *mut u8),
    xs_scale: (Handle, *mut u8),
    /// the CONTIGUOUS activation word window (one int8 per byte, no deinterleave) the Q6_K
    /// gateup gemvs fold — the shared `xs_words` stays laid out for the layer's non-Q6
    /// carrier, so a mixed layer quantises both and each gemv reads its own order
    xsq_words: (Handle, *mut u8),
    slot_words: (Handle, *mut u8),
    slot_sx: (Handle, *mut u8),
    slot_xs: (Handle, *mut u8),
    /// ONE mapped readback window for the whole layer's hits: each hit's down row is copied
    /// here at its slot's offset, and the host reads `hits · hidden` f32 in ONE walk after
    /// the drain
    gather: (Handle, *mut u8),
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
    /// the batched expert path's shared scratch; allocated on the first chunk prefill that
    /// serves an expert on device, never for a decode-only run
    batch: Option<BatchScratch>,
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

/// [`mapped_coherent`] that is also a transfer SOURCE: the batch chart the per-row fallback
/// copies its activation rows out of.
///
/// # Safety
/// As [`mapped_coherent`].
unsafe fn mapped_coherent_src(vk: &Vk, bytes: usize) -> Result<(Handle, *mut u8), String> {
    let (buf, mem) = vk
        .buffer(
            bytes.max(4) as u64,
            BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST | BUFFER_USAGE_TRANSFER_SRC,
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

/// **The device-local heap's total**, summed over HEAPS (never over memory types: several
/// types share one heap and would double count it). This is the runtime's own view of how much
/// VRAM the card has.
pub(crate) fn device_local_heap_bytes(vk: &Vk) -> u64 {
    let mut total = 0u64;
    for i in 0..vk.mem.memory_heap_count as usize {
        let h = &vk.mem.memory_heaps[i];
        if h.flags & MEMORY_DEVICE_LOCAL != 0 {
            total += h.size;
        }
    }
    total
}

/// The margin left above the dense face and the pool: the chain's transient activations, the
/// driver's own overhead and the framebuffer. The pool's OWN allocations are pre-checked and
/// caught (a named refusal, never a panic), but the CHAIN's dense allocations cannot be turned
/// into a value by the pool - the margin is what keeps them out of the card's last byte. The
/// default is one GiB; `SERVEFOLD_VRAM_POOL_MARGIN_BYTES` raises it when a model's transient is
/// larger (the Qwen4-35B-A3B device chain's chunk scratch is not all visible to the pool's
/// context).
pub const POOL_MARGIN_BYTES: u64 = 1 << 30;

/// The margin dial: [`POOL_MARGIN_BYTES`] unless `SERVEFOLD_VRAM_POOL_MARGIN_BYTES` names one.
/// A malformed value is refused BY NAME (one loud line) and the default margin stands: a typo
/// in the dial must not kill the process it was meant to tune (Orca item 659, the PR 103
/// review's small edge).
pub(crate) fn pool_margin_from_env() -> u64 {
    static M: std::sync::LazyLock<u64> =
        std::sync::LazyLock::new(|| match std::env::var("SERVEFOLD_VRAM_POOL_MARGIN_BYTES") {
            Err(_) => POOL_MARGIN_BYTES,
            Ok(v) if v.trim().is_empty() => POOL_MARGIN_BYTES,
            Ok(v) => match v.trim().parse() {
                Ok(n) => n,
                Err(_) => {
                    eprintln!(
                        "[vram-pool] refused: SERVEFOLD_VRAM_POOL_MARGIN_BYTES={v} is not a byte \
                         count - using the default {POOL_MARGIN_BYTES} B margin"
                    );
                    POOL_MARGIN_BYTES
                }
            },
        });
    *M
}

/// **The VRAM the pool may budget**: the device-local heap less what this pool context already
/// holds, less the dense face's published level ([`crate::serve::gpu::dense_face_bytes`] — the
/// chain owns a different `Vk` and the pool cannot read it directly), less the margin. Reading
/// the heap and the allocator level is the runtime's existing query; nothing is allocated.
pub fn pool_budget_ceiling(vk: &Vk, dense_face: u64, margin: u64) -> u64 {
    budget_ceiling_from(
        device_local_heap_bytes(vk),
        vk.allocation_bytes(),
        dense_face,
        margin,
    )
}

/// The ceiling's arithmetic alone, over the four readings the card gives: the pure core of
/// [`pool_budget_ceiling`], so the subtraction and its saturation are tested against fake
/// readings without a GPU (the review's finding: the test recomputed the expression inline
/// and never ran the real one). Saturating at every step: a dense face plus a margin wider
/// than the heap leaves ZERO for the pool, never a wrapped huge number.
pub(crate) fn budget_ceiling_from(heap: u64, pool_holds: u64, dense_face: u64, margin: u64) -> u64 {
    heap.saturating_sub(pool_holds)
        .saturating_sub(dense_face)
        .saturating_sub(margin)
}

/// The budget dial after the device clamp: never more than the card can hold. Pure, so the
/// clamp is tested against fake readings without a GPU.
fn clamp_budget(requested: u64, ceiling: u64) -> u64 {
    requested.min(ceiling)
}

/// **The bytes one expert's buffer set actually allocates** — the uploaded chart planes plus
/// the gateup's split-K output rows and the down row. Measured from the allocator's counter at
/// the first fresh set of a shape (the test pins this formula against the delta); used as the
/// price BEFORE allocating on every later admission of that shape.
fn expert_device_bytes(ex: &ExpertW, conv: &ExpertCharts) -> u64 {
    let gu_s = segs(ex.gateup.m as u32, ex.gateup.k as u32 / 32) as u64;
    conv.bytes + ex.gateup.m as u64 * gu_s * 4 + ex.down.m as u64 * 4
}

/// One projection's device face, as [`proj_chart_host`] converts it: the col-major chart the
/// gemv binds, the carrier it is READ at, which alternate face (superblock, two-level)
/// selects the dispatch, and whether the scales are the per-16 Q6_K chart
/// ([`crate::serve::gpu_q6`]) the Q6 gemv unfolds.
struct DevChart {
    words: Vec<u32>,
    dm: Vec<u32>,
    carrier: Carrier,
    sb: bool,
    tl: bool,
    q6: bool,
}

/// One projection's chart as the device reads it — converted on the host so the admission
/// prices the bytes actually uploaded. The faces in priority order, matching the CPU dispatch:
/// superblock, two-level, the per-32 `(words, dm)` chart — and where the CPU face is one of
/// THE FILE'S OWN (native `rown` or the Q4_K passthrough `rowq`), the chart is BUILT at insert
/// from those bytes by `model::quant`'s `q4k_gpu_chart` and by the basis's own as-stored
/// packers ([`as_stored_native_chart`]): the Q4_K passthrough rides the Q4 carrier; a native
/// Q8_0, Q5_K, IQ4_XS, IQ4_NL or IQ face rides the carrier the basis serves its type with
/// (item 708: no `Q5_K`-to-`Q8` re-chart and no `Q6_K` dequant on the expert path); native Q6_K
/// rides the per-16 chart and its own gemv (the file's f16 `d` and int8 scales carried raw —
/// see the module's exactness note), so the refusal below fires only for a type with no
/// as-stored device entry at the basis, by name.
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
        let (words, dm) = nous::gpu::simt::q2sb_gpu_chart(&p.rowq2s, &p.dsb, p.m, p.k);
        return Ok(DevChart {
            words,
            dm,
            carrier,
            sb: true,
            tl: false,
            q6: false,
        });
    }
    if tl_face(p) {
        // the two-level face: `sup` appended to `sub` in ONE buffer at the dm binding
        let carrier = carrier_of(p)
            .ok_or_else(|| format!("a {}x{} two-level projection declares no carrier", p.m, p.k))?;
        let (sub, sup) = nous::gpu::simt::q4_sub8_gpu_chart(&p.qsub, &p.qsup, p.m, p.k / 32);
        let dm = two_level_chart_buffer(&sub, &sup);
        return Ok(DevChart {
            words: p.words.clone(),
            dm,
            carrier,
            sb: false,
            tl: true,
            q6: false,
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
            q6: false,
        });
    }
    // the native faces (rown), each through the carrier the basis serves its type with
    if !p.rown.is_empty() {
        return as_stored_native_chart(p);
    }
    if !p.rowq.is_empty() && !p.dfr.is_empty() {
        let (words, dm) = crate::serve::model::q4k_gpu_chart(p)?;
        return Ok(DevChart {
            words,
            dm,
            carrier: Carrier::Q4,
            sb: false,
            tl: false,
            q6: false,
        });
    }
    Err(format!(
        "a {}x{} expert projection carries neither the per-32 (words, dm) chart nor the \
         superblock, two-level, native (rown), Q6_K (rown, per-16) or Q4_K passthrough (rowq) \
         face — the pool refuses rather than uploading a placeholder",
        p.m, p.k
    ))
}

/// **The native face AS STORED, through the carrier the basis serves its type with** (Orca item
/// 708; owner law: the stored block is the carrier and nothing dequantizes on the serving path).
/// The entry per type is the basis's own at `v0.5.0` (`nous::gpu::decode::pack`), read from the
/// tag before this was written:
///
/// * `Q8_0` — [`pack_q8_0_raw`]: the signed codes re-based by one XOR, `dm = f16(d) | f16(−128·d)`
///   exact, [`Carrier::Q8`]; the batch GEMMs and the row kernel both read it;
/// * `Q5_K` — [`pack_q5_k_raw`] (the basis's PR 136): the six-word as-stored chart and the
///   `(f16 d, f16 dmin)` pair, [`Carrier::Q5K`], read by the row DP4A decode kernel ALONE (the
///   batch-tiled DP4A GEMM and the coopmat GEMM refuse it by name), so a Q5_K projection rides
///   the per-row path. The `Q5_K`-to-`Q8` re-chart of `native_gpu_chart` is NOT this entry (the
///   lossy class the item 727 audit named; it stays the dense faces' path until item 831);
/// * `IQ4_XS` / `IQ4_NL` — [`pack_iq4_xs_raw`] / [`pack_iq4_nl_raw`]: the nibble plane over the
///   fixed `IQ4_NL` lattice and the `f16(d) | sub<<16 | sub<<24` word, [`Carrier::IQ4_XS`] /
///   [`Carrier::IQ4_NL`]: the row DP4A decode kernel's lattice arm and the coopmat GEMM's IQ4
///   specializations (the two forms that carry the lattice);
/// * the seven IQ lattice carriers — their `pack_iq*_raw`, read by the row kernel's lattice arm;
/// * `Q6_K` — the per-16 chart of [`crate::serve::gpu_q6`] above (the file's `f16 d` and int8
///   scales carried raw), the per-16 gemv's; the basis's `Carrier::Q6` two-plane chart has no
///   wired row kernel at the tag, so it is not chosen;
/// * any other type — refused BY NAME: the expert stays on the host fastrow, and the refusal line
///   names the type. Never the `Q6_K` dequant fallback of the dense path.
///
/// The earlier doc on this function named `native_gpu_chart` for the native `Q5_K` face; that
/// conversion (the file's five-bit codes re-coded at 127 steps of each block's absmax, its
/// `(d, dmin)` products folded to f16) is a re-chart, and the item 710 merge gate measured the
/// class: the device chain's first token disagreed with the as-stored host chain's.
fn as_stored_native_chart(p: &Proj) -> Result<DevChart, String> {
    use crate::serve::gguf::*;
    let (m, k) = (p.m, p.k);
    let raw = &p.rown;
    let packed =
        |what: &str,
         cr: Carrier,
         r: Result<nous::gpu::decode::pack::Proj, nous::format::quant::QuantError>| {
            match r {
                Ok(proj) => Ok(DevChart {
                    words: proj.words,
                    dm: proj.dm,
                    carrier: cr,
                    sb: false,
                    tl: false,
                    q6: false,
                }),
                Err(e) => Err(format!(
                    "refused by name: a {m}x{k} native {what} face does not pack as stored ({e}) \
                 — the expert stays CPU"
                )),
            }
        };
    match p.rown_ty {
        GGML_TYPE_Q6_K => {
            // THE PER-16 FACE — the file's own blocks, codes scattered 1:1 and the (d, s0, s1)
            // word carried raw; `gpu_q6`'s kernel applies the scales every 16 weights. Read at
            // the Q8 carrier's packing (one unsigned byte per code), which is why `dpw` stays 1.
            let (words, dm) = crate::serve::gpu_q6::q6k_gpu_chart(p)?;
            Ok(DevChart {
                words,
                dm,
                carrier: Carrier::Q8,
                sb: false,
                tl: false,
                q6: true,
            })
        }
        GGML_TYPE_Q8_0 => packed("Q8_0", Carrier::Q8, {
            use nous::gpu::decode::pack::pack_q8_0_raw;
            pack_q8_0_raw(raw, m, k)
        }),
        GGML_TYPE_Q5_K => packed("Q5_K", Carrier::Q5K, pack_q5_k_raw(raw, m, k)),
        GGML_TYPE_IQ4_XS => packed("IQ4_XS", Carrier::IQ4_XS, pack_iq4_xs_raw(raw, m, k)),
        GGML_TYPE_IQ4_NL => packed("IQ4_NL", Carrier::IQ4_NL, pack_iq4_nl_raw(raw, m, k)),
        GGML_TYPE_IQ2_XXS => packed("IQ2_XXS", Carrier::IQ2_XXS, pack_iq2_xxs_raw(raw, m, k)),
        GGML_TYPE_IQ2_XS => packed("IQ2_XS", Carrier::IQ2_XS, pack_iq2_xs_raw(raw, m, k)),
        GGML_TYPE_IQ2_S => packed("IQ2_S", Carrier::IQ2_S, pack_iq2_s_raw(raw, m, k)),
        GGML_TYPE_IQ1_S => packed("IQ1_S", Carrier::IQ1_S, pack_iq1_s_raw(raw, m, k)),
        GGML_TYPE_IQ3_XXS => packed("IQ3_XXS", Carrier::IQ3_XXS, pack_iq3_xxs_raw(raw, m, k)),
        GGML_TYPE_IQ3_S => packed("IQ3_S", Carrier::IQ3_S, pack_iq3_s_raw(raw, m, k)),
        GGML_TYPE_IQ1_M => packed("IQ1_M", Carrier::IQ1_M, pack_iq1_m_raw(raw, m, k)),
        other => Err(format!(
            "refused by name: a {m}x{k} native face of {} has no as-stored device entry at the \
             basis (nous v0.5.0 serves Q8_0, Q5_K, IQ4_XS, IQ4_NL and the IQ lattice types as \
             stored, Q6_K through the per-16 chart) — the expert stays CPU",
            ggml_type_name(other)
        )),
    }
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
        gu_q6: gu.q6,
        dn_w: dn.words,
        dn_dm: dn.dm,
        dn_cr: dn.carrier,
        dn_sb: dn.sb,
        dn_tl: dn.tl,
        dn_q6: dn.q6,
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
        let xsq_words = unsafe { mapped_coherent(&vk, hidden) }?;
        let slot_words = unsafe { mapped_coherent(&vk, mdff) }?;
        let slot_sx = unsafe { mapped_coherent(&vk, mdff / 8) }?;
        let slot_xs = unsafe { mapped_coherent(&vk, mdff / 8) }?;
        let gather = unsafe { mapped_readback(&vk, GATHER_CAP * hidden * 4) }?;
        Ok(PoolGpu {
            vk,
            stage_buf,
            stage_ptr,
            cb,
            pool: None,
            pool_refused: false,
            budget_refusal_printed: false,
            held_bytes: 0,
            filled: false,
            bufs: HashMap::new(),
            static_placed: std::collections::HashSet::new(),
            free: Vec::new(),
            shared: HashMap::new(),
            shared_dead: HashSet::new(),
            shared_refusal: None,
            xs_words_sh: None,
            sh_dpw: None,
            xs_words,
            xs_sum,
            xs_scale,
            xsq_words,
            slot_words,
            slot_sx,
            slot_xs,
            gather,
            partials: Handle::default(),
            ones: Handle::default(),
            ones_len: 0,
            partials_bytes: 0,
            hidden,
            mdff,
            n_layers,
            n_experts,
            last_report: 0,
            batch: None,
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
            publish_level: false,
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
        shared_out: Option<&mut [f64]>,
    ) -> bool {
        self.ensure_pool(lw, layer, sel);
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
        // THE MISSES' PARALLEL COMPUTE: every miss's two projections run at once on the fetch
        // threads (`misses_swiglus_parallel`, the same cap the parallel fetch reads), instead
        // of one after another on the seam's thread. The rows come back IN THE ROUTED ORDER
        // and the fold below stays there, so the summed output — and everything the pool's
        // policy and cache see — is the serial compute's, token for token.
        let ds = misses_swiglus_parallel(&weights, h2, self.mdff);
        for (k, &(e, w)) in misses.iter().enumerate() {
            let ex = &weights[k];
            price_expert_for_pool(layer, e, ex);
            // THE MISS BILL: where this miss's weights came from — the host-resident tier (a
            // tier ≤ 1 slot, served from RAM) or the drive (an OnDisk slot the fetch read)
            let tier1 = lw.experts[e].resident().is_some();
            if let Some(p) = self.pool.as_mut() {
                p.note_miss_source(layer, tier1);
            }
            let d = &ds[k];
            for (o, di) in out.iter_mut().zip(d) {
                *o += w * di;
            }
            // FILL is bounded by the DYNAMIC keep measured over the DYNAMIC occupancy (`budget
            // − static_budget` against `resident_bytes − static_bytes`; the whole budget when
            // no profile arms the placement): the static share stays reserved for the
            // placement, the trickle still follows `SERVEFOLD_VRAM_POOL_UPLOAD_SHARE`
            // FILL once: while the pool has never been full, every miss may carry an
            // upload; after that the sampled trickle follows the routing's shifts. Without
            // the latch a pool at its cap re-admits on every miss (one eviction each),
            // rewriting a chart plane per admission for no gain in hits.
            let fill = !self.filled
                && self
                    .pool
                    .as_ref()
                    .map(|p| p.dynamic_bytes() < p.dynamic_budget())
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
        // THE HITS: one command buffer for the whole layer's pooled experts — plus the shared
        // pair when the caller asked for its row here (the device chain skipped its own FFN
        // segment on `shared_rides`' answer, so this call owes it the row)
        if !hits.is_empty() || shared_out.is_some() {
            let ok = self.run_hits(layer, &hits, h2, out, shared_out);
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
    /// misses and the reference loop runs. Once the pool exists, the layer's PROFILED STATIC
    /// PLACEMENT runs here (once per layer, at that layer's first routed call — [`Self::
    /// place_static`]).
    fn ensure_pool(&mut self, lw: &LayerW, layer: usize, sel: &[(usize, f64)]) {
        if self.pool_refused {
            return;
        }
        if self.pool.is_some() {
            self.place_static(layer, lw);
            return;
        }
        let mut bytes = None;
        for &(e, _) in sel {
            if let Some(ex) = lw.experts[e].resident() {
                if let Ok(c) = host_expert_charts(ex) {
                    bytes = Some(expert_device_bytes(ex, &c));
                    break;
                }
            }
        }
        let bytes = bytes.or_else(|| {
            lw.tiers
                .as_ref()
                .and_then(|t| sel.first().map(|&(e, _)| t.bytes[e]))
        });
        let Some(bytes) = bytes else { return };
        // THE DEVICE CLAMP: the pool's budget is what the card has left after the dense
        // face and the margin, whatever the dial asked for. The heap and the allocator's
        // level are the runtime's own numbers; the dense face's is published by the chain.
        let margin = pool_margin_from_env();
        let ceiling = pool_budget_ceiling(&self.vk, crate::serve::gpu::dense_face_bytes(), margin);
        let mut opts = vram_pool_opts_from_env();
        let requested = opts.budget;
        opts.budget = clamp_budget(requested, ceiling);
        match VramPool::new_checked(self.n_layers, self.n_experts, bytes, opts) {
            Ok(p) => {
                eprintln!(
                    "[vram-pool] device: heap {} B, pool holds {} B, chain {} B, margin \
                     {margin} B -> ceiling {ceiling} B; requested {requested} B, \
                     budget {} B",
                    device_local_heap_bytes(&self.vk),
                    self.vk.allocation_bytes(),
                    crate::serve::gpu::dense_face_bytes(),
                    opts.budget
                );
                self.pool = Some(p);
            }
            Err(name) => {
                eprintln!("[vram-pool] refused: {name}");
                self.pool_refused = true;
            }
        }
    }

    /// **THE PROFILED STATIC PLACEMENT** (`SERVEFOLD_VRAM_POOL_PROFILE=<tally>`): once per
    /// layer, at that layer's first routed call (the pool is armed, the byte price visible),
    /// admit the tally's top-ranked experts — [`pool_static_row`], the ONE source the tier
    /// plan's exclusion also reads — into the pool's static share: convert and upload each
    /// ONCE, a resident expert from its slot, an OnDisk expert through the tier source with
    /// the slab reads' page cache released (`fetch_expert_weights_static` — the placement
    /// reads each slab once and the expert then lives in VRAM, the load-time rule the tier
    /// fill already runs). A static admission never evicts. The progress line names the
    /// layer's placement and the load's peak resident size. Once per LAYER, enforced here:
    /// the marked layer never walks its row again (a re-walk would re-fetch every static
    /// expert's slabs on every routed call — the fixture measured 35 ms a layer-call and a
    /// 41 GB page-cache churn before this gate existed).
    fn place_static(&mut self, layer: usize, lw: &LayerW) {
        let Some(p) = self.pool.as_ref() else {
            return;
        };
        if p.static_budget() == 0 || !self.static_placed.insert(layer) {
            return;
        }
        let Some(row) = pool_static_row(layer, self.n_layers, p.expert_bytes()) else {
            return;
        };
        let t0 = std::time::Instant::now();
        let (mut placed, mut bytes) = (0usize, 0u64);
        for e in row {
            if self.pool_refused {
                break;
            }
            let owned: Arc<ExpertW>;
            let ex: &ExpertW = match lw.experts[e].resident() {
                Some(w) => w,
                None => {
                    let Some(loc) = lw.experts[e].loc() else {
                        continue;
                    };
                    let Some(table) = lw.tiers.as_ref() else {
                        eprintln!(
                            "[vram-pool] layer {layer} expert {e}: on disk with no tier table \
                             — the static placement skips it"
                        );
                        continue;
                    };
                    match fetch_expert_weights_static(table, layer, e, loc) {
                        Ok(w) => {
                            owned = w;
                            &owned
                        }
                        Err(err) => {
                            eprintln!(
                                "[vram-pool] layer {layer} expert {e}: static fetch refused \
                                 ({err}) — the placement skips it"
                            );
                            continue;
                        }
                    }
                }
            };
            let conv = match host_expert_charts(ex) {
                Ok(c) => c,
                Err(m) => {
                    eprintln!(
                        "[vram-pool] layer {layer} expert {e}: {m} — the static placement \
                         skips it"
                    );
                    continue;
                }
            };
            let price = expert_device_bytes(ex, &conv);
            match self.pool.as_mut().map(|p| p.admit_static(layer, e, price)) {
                Some(AdmitOutcome::Admitted { evicted }) => {
                    debug_assert!(evicted.is_empty(), "a static admission never evicts");
                }
                Some(AdmitOutcome::Resident) => continue,
                _ => {
                    eprintln!(
                        "[vram-pool] layer {layer}: static budget exhausted after {placed} experts"
                    );
                    break;
                }
            }
            let Some(gen) = self
                .pool
                .as_ref()
                .and_then(|p| p.lookup(layer, e))
                .map(|h| h.gen)
            else {
                continue;
            };
            match self.upload_and_build(ex, &conv, gen, Self::shape_of(ex, &conv)) {
                Ok(buf) => {
                    self.bufs.insert(self.key_of(layer, e), buf);
                    placed += 1;
                    bytes += price;
                }
                Err(m) => {
                    if let Some(p) = self.pool.as_mut() {
                        p.release(layer, e);
                    }
                    if is_named_refusal(&m) {
                        self.pool_refused = true;
                        eprintln!(
                            "[vram-pool] refused by name: {m} at layer {layer} expert {e}; \
                             the pool stops admitting (residents keep serving), the rest runs \
                             on the CPU"
                        );
                    } else {
                        eprintln!(
                            "[vram-pool] layer {layer} expert {e}: static upload failed ({m}) \
                             — stays CPU"
                        );
                    }
                }
            }
        }
        let peak = peak_rss_bytes();
        eprintln!(
            "[vram-pool] layer {layer}: static placement: {placed} experts {bytes} B (static \
             budget {} B) in {:.0} ms · load peak RSS {:.2} GiB",
            self.pool.as_ref().map(|p| p.static_budget()).unwrap_or(0),
            t0.elapsed().as_secs_f64() * 1e3,
            peak as f64 / (1 << 30) as f64
        );
    }

    /// Admits one missed expert: convert its charts on the host and price the set on the bytes
    /// it actually allocates (the uploaded planes plus both output rows), pre-check the price
    /// against the pool's held bytes and the device's free memory, let the policy admit (naming
    /// the evictions), release the evicted buffer sets, then upload into a reused or fresh set.
    /// An upload failure rolls the accounting back, so the policy and the device never disagree
    /// about residency.
    fn admit_expert(&mut self, layer: usize, e: usize, ex: &ExpertW) {
        if self.pool_refused {
            return;
        }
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
        let shape = Self::shape_of(ex, &conv);
        // THE PRICE: a set of this shape already on the free list has a MEASURED byte count;
        // otherwise the formula over the planes and rows is the price the first fresh upload
        // will be checked against (and, by the test, equals its allocator delta).
        let reused_price = self.free.iter().find(|f| f.shape == shape).map(|f| f.bytes);
        let price = reused_price.unwrap_or_else(|| expert_device_bytes(ex, &conv));
        let budget = self.pool.as_ref().map(|p| p.budget()).unwrap_or(0);
        // THE FRESH-SET GUARD, BEFORE THE POLICY MOVES. A set of this shape already on the free
        // list is reusable and costs nothing; a FRESH set is a new allocation the runtime can
        // never give back, so it must fit what the pool already holds AND what the device has
        // left right now (the chain's live level, not only its construction level). Checked
        // BEFORE `admit`: a refusal then evicts NOTHING and the residents keep serving (the
        // review's finding - the old order released the victims and then refused, and the
        // sampled trickle could lose one resident per attempt).
        let margin = pool_margin_from_env();
        let live_ceiling =
            pool_budget_ceiling(&self.vk, crate::serve::gpu::dense_face_bytes(), margin);
        if self.free.iter().all(|f| f.shape != shape)
            && (self.held_bytes.saturating_add(price) > budget || price > live_ceiling)
        {
            self.filled = true;
            if !self.budget_refusal_printed {
                self.budget_refusal_printed = true;
                eprintln!(
                    "[vram-pool] refused by name: a fresh expert set is {price} B; the pool \
                     holds {} B of a {budget} B budget and the device has {live_ceiling} B left \
                     above the dense face ({}) and the {margin} B margin (every \
                     buffer is never destroyed, so the budget bounds allocated bytes, not \
                     residency) — the routed path stays on the CPU from here",
                    self.held_bytes,
                    crate::serve::gpu::dense_face_bytes()
                );
            }
            return;
        }
        let evicted = match self.pool.as_mut().map(|p| p.admit(layer, e, price)) {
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
        match self.upload_and_build(ex, &conv, gen, shape) {
            Ok(buf) => {
                self.bufs.insert(self.key_of(layer, e), buf);
                let (budget, expert_bytes) = self
                    .pool
                    .as_ref()
                    .map(|p| (p.budget(), p.expert_bytes()))
                    .unwrap_or((0, 0));
                if self.held_bytes.saturating_add(expert_bytes) > budget {
                    self.filled = true;
                }
            }
            Err(m) => {
                if let Some(p) = self.pool.as_mut() {
                    p.release(layer, e);
                }
                if is_named_refusal(&m) {
                    self.pool_refused = true;
                    self.filled = true;
                    eprintln!(
                        "[vram-pool] refused by name: {m} at layer {layer} expert {e}; the pool \
                         stops admitting (residents keep serving), the rest runs on the CPU"
                    );
                } else {
                    eprintln!(
                        "[vram-pool] layer {layer} expert {e}: upload failed ({m}) — stays CPU"
                    );
                }
            }
        }
    }

    /// The byte shape a buffer set is identified by: the four chart plane lengths and the two
    /// output rows. Two experts of equal shape have equal allocations, so one set serves both.
    fn shape_of(ex: &ExpertW, conv: &ExpertCharts) -> BufShape {
        let gu_s = segs(ex.gateup.m as u32, ex.gateup.k as u32 / 32) as usize;
        BufShape {
            gu_w: conv.gu_w.len(),
            gu_dm: conv.gu_dm.len(),
            dn_w: conv.dn_w.len(),
            dn_dm: conv.dn_dm.len(),
            y_gu: ex.gateup.m * gu_s * 4,
            y_dn: (ex.down.m * 4).max(4),
        }
    }

    /// Copies `data` into an EXISTING device buffer through the staging window. The buffer is
    /// one the pool already owns (a reused set), so this allocates nothing.
    ///
    /// # Safety
    /// `dst` must be a storage buffer of at least `data.len() * 4` bytes, not in use by any
    /// submitted command buffer.
    unsafe fn rewrite_u32(&self, dst: Handle, data: &[u32]) {
        let bytes = std::mem::size_of_val(data);
        if bytes == 0 {
            return;
        }
        let src = data.as_ptr().cast::<u8>();
        let mut done = 0usize;
        while done < bytes {
            let n = (bytes - done).min(STAGE_CAP);
            std::ptr::copy_nonoverlapping(src.add(done), self.stage_ptr, n);
            self.vk.begin(self.cb);
            let region = BufferCopy {
                src_offset: 0,
                dst_offset: done as u64,
                size: n as u64,
            };
            (self.vk.copy_buffer)(self.cb, self.stage_buf, dst, 1, &region);
            self.vk.barrier(
                self.cb,
                STAGE_TRANSFER,
                STAGE_COMPUTE,
                ACCESS_TRANSFER_WRITE,
                ACCESS_SHADER_READ,
            );
            check((self.vk.end_cb)(self.cb), "vkEndCommandBuffer");
            self.vk.submit_wait(self.cb);
            done += n;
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
        shape: BufShape,
    ) -> Result<ExpertBuf, String> {
        let (pneed, oneed) = reduce_scratch_for(&ex.gateup, conv.gu_cr, &ex.down, conv.dn_cr);
        let mut scratch_new: Option<(Handle, Handle, usize, u64)> = None;
        if self.partials_bytes < pneed || self.ones_len < oneed {
            // THE SCRATCH IS PART OF WHAT THE POOL HOLDS: pre-check it against the budget and
            // the live device ceiling before allocating (an assert at an OOM is not a value),
            // and count whatever it allocates into `held_bytes` - so the policy's fit check is
            // no longer optimistic by the scratch (the review's finding), and the field's
            // "actually allocated" is true again.
            let scratch_need = pneed.max(4) + oneed.max(4) as u64 * 4;
            let margin = pool_margin_from_env();
            let ceiling =
                pool_budget_ceiling(&self.vk, crate::serve::gpu::dense_face_bytes(), margin);
            let budget = self.pool.as_ref().map(|p| p.budget()).unwrap_or(u64::MAX);
            if self.held_bytes.saturating_add(scratch_need) > budget || scratch_need > ceiling {
                return Err(format!(
                    "refused by name: the reduce scratch needs {scratch_need} B; the pool \
                     holds {} B of a {budget} B budget and the device has {ceiling} B left \
                     above the dense face and the {margin} B margin",
                    self.held_bytes
                ));
            }
            let before = self.vk.allocation_bytes();
            let scratch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let ctx = self.ctx();
                unsafe {
                    let p = ctx.dev(pneed.max(4) as usize);
                    let ones_v: Vec<f32> = vec![1.0; oneed.max(4)];
                    let o = ctx.up_f32(&ones_v);
                    (p, o)
                }
            }));
            let allocated = self.vk.allocation_bytes() - before;
            self.held_bytes = self.held_bytes.saturating_add(allocated);
            match scratch {
                Ok((p, o)) => scratch_new = Some((p, o, oneed, pneed)),
                Err(_) => {
                    return Err(format!(
                        "refused by name: the device ran out of memory growing the reduce \
                         scratch ({allocated} B landed before the refusal)"
                    ))
                }
            }
        }
        let (partials, ones, _ones_len, pb) = match scratch_new {
            Some((p, o, l, c)) => (p, o, l, c),
            None => (self.partials, self.ones, self.ones_len, self.partials_bytes),
        };
        // the gateup gemv runs fold=true (no stage-2): its split-K partial rows land in
        // y_gu and the silu step finalises them, the SAME segs() expression the gemv
        // derives its grid from. The down gemv stays split+stage2: its consumer is the
        // HOST's f64 seam, and folding there would move the sum off the exact design.
        // A Q6_K gateup keeps its own stage-2 reduce — make_gemv_q6 writes FINAL values —
        // so its silu step folds ONE partial per row: silu_s.
        let gu_s = segs(ex.gateup.m as u32, ex.gateup.k as u32 / 32);
        let silu_s = if conv.gu_q6 { 1 } else { gu_s };
        // THE SET: a free set of this exact shape is rewritten in place (the runtime never
        // destroys a buffer, so this is the only way an eviction can give bytes back to the
        // budget); otherwise six fresh buffers. The allocator's own counter around the fresh
        // path is the measured price.
        let reused = self
            .free
            .iter()
            .position(|f| f.shape == shape)
            .map(|at| self.free.remove(at));
        let reused_bytes = reused.as_ref().map(|f| f.bytes);
        let before = self.vk.allocation_bytes();
        // THE ALLOCATION, CAUGHT. apeiron's `Vk::buffer` asserts on `VK_ERROR_OUT_OF_DEVICE_MEMORY`
        // before returning its Option, so the chain cannot turn that failure into a value by
        // asking; but a panic at an allocation is recoverable HERE: no DEVICE MEMORY is counted
        // for a failed `vkAllocateMemory` (the budget's concern), and the pool's answer is a
        // named refusal instead of the process dying (Orca item 659). The buffer HANDLE
        // `vkCreateBuffer` already made is not destroyed - the runtime's never-destroy
        // convention, and the one thing this recovery does leave behind.
        let alloc = {
            let this = &*self;
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                match reused {
                    Some(f) => {
                        // SAFETY: the four planes are the pool's own storage buffers, sized by
                        // the shape match to exactly these lengths, and no submitted command
                        // buffer references them (the generation that did was evicted).
                        unsafe {
                            this.rewrite_u32(f.gu_w, &conv.gu_w);
                            this.rewrite_u32(f.gu_dm, &conv.gu_dm);
                            this.rewrite_u32(f.dn_w, &conv.dn_w);
                            this.rewrite_u32(f.dn_dm, &conv.dn_dm);
                        }
                        Ok((f.gu_w, f.gu_dm, f.dn_w, f.dn_dm, f.y_gu, f.y_dn))
                    }
                    None => {
                        let ctx = this.ctx();
                        unsafe {
                            let gu_w = ctx.up_u32(&conv.gu_w);
                            let gu_dm = ctx.up_u32(&conv.gu_dm);
                            let dn_w = ctx.up_u32(&conv.dn_w);
                            let dn_dm = ctx.up_u32(&conv.dn_dm);
                            // the gateup gemv may run fold=true: its gu_s split-K partial rows
                            // land in y_gu and the silu step finalises them
                            let y_gu = ctx.dev(ex.gateup.m * gu_s as usize * 4);
                            // device-local, not mapped: the chain copies each hit's row into
                            // the ONE gather window, so this never takes a host-visible type
                            let y_dn = this
                                .vk
                                .buffer(
                                    (ex.down.m * 4).max(4) as u64,
                                    BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC,
                                    MEMORY_DEVICE_LOCAL,
                                )
                                .ok_or_else(|| {
                                    format!("device-local alloc of {} B refused", ex.down.m * 4)
                                })?
                                .0;
                            Ok((gu_w, gu_dm, dn_w, dn_dm, y_gu, y_dn))
                        }
                    }
                }
            }))
        };
        // Whatever landed before a panic is still device memory that can never be freed:
        // count it before answering.
        let allocated = self.vk.allocation_bytes() - before;
        let (gu_w, gu_dm, dn_w, dn_dm, y_gu, y_dn) = match alloc {
            Ok(Ok(t)) => t,
            Ok(Err(m)) => {
                self.held_bytes = self.held_bytes.saturating_add(allocated);
                return Err(m);
            }
            Err(_) => {
                self.held_bytes = self.held_bytes.saturating_add(allocated);
                return Err(format!(
                    "the device ran out of memory during an expert upload ({allocated} B landed \
                     before the refusal)"
                ));
            }
        };
        let bytes = match reused_bytes {
            Some(b) => b,
            None => {
                self.held_bytes = self.held_bytes.saturating_add(allocated);
                allocated
            }
        };
        let buf = {
            let ctx = self.ctx();
            unsafe {
                let gu = if conv.gu_q6 {
                    // the Q6_K gemv keeps its own stage-2 reduce and writes FINAL values,
                    // so the silu step below folds ONE partial per row (silu_s)
                    crate::serve::gpu_q6::make_gemv_q6(
                        &ctx,
                        gu_w,
                        gu_dm,
                        self.xsq_words.0,
                        self.xs_scale.0,
                        y_gu,
                        partials,
                        ones,
                        ex.gateup.m as u32,
                        ex.gateup.k as u32,
                    )
                } else {
                    make_gemv(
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
                        // fold=true (the seams' split-K cut): stage-1 partial rows land in
                        // y_gu, the silu step finalises them
                        true,
                        conv.gu_sb,
                        conv.gu_tl,
                    )
                };
                let silu = make_step_named(
                    &ctx,
                    &silu_mul_q_slot_fold_bytes(self.mdff as u32, conv.dn_dpw as u32, silu_s),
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
                let dn = if conv.dn_q6 {
                    // the slot words the silu step wrote at dpw = 1 ARE contiguous — this
                    // projection's own per-16 order, per-expert, serialized by the chain
                    crate::serve::gpu_q6::make_gemv_q6(
                        &ctx,
                        dn_w,
                        dn_dm,
                        self.slot_words.0,
                        self.slot_sx.0,
                        y_dn,
                        partials,
                        ones,
                        ex.down.m as u32,
                        ex.down.k as u32,
                    )
                } else {
                    make_gemv(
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
                    )
                };
                ExpertBuf {
                    gen,
                    gu,
                    silu,
                    dn,
                    gu_w,
                    gu_dm,
                    dn_w,
                    dn_dm,
                    y_gu,
                    y_dn,
                    bytes,
                    shape,
                    gu_dpw: conv.gu_dpw,
                    gu_q6: conv.gu_q6,
                    gu_cr: conv.gu_cr,
                    dn_cr: conv.dn_cr,
                    dn_dpw: conv.dn_dpw,
                    dn_q6: conv.dn_q6,
                    gu_sb: conv.gu_sb,
                    gu_tl: conv.gu_tl,
                    dn_sb: conv.dn_sb,
                    dn_tl: conv.dn_tl,
                    bg: None,
                }
            }
        };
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
                shape: buf.shape,
                bytes: buf.bytes,
                gu_w: buf.gu_w,
                gu_dm: buf.gu_dm,
                dn_w: buf.dn_w,
                dn_dm: buf.dn_dm,
                y_gu: buf.y_gu,
                y_dn: buf.y_dn,
            });
        }
    }

    /// Builds (once) the layer's shared-expert device set. `true` = [`Self::run_hits`] may be
    /// asked to serve the row. A pair that cannot ride — a shape the asserts refuse, an
    /// allocation the device refuses — is remembered in `shared_dead` and answers `false`
    /// forever, so the chain's own FFN segment keeps serving it (it never stopped:
    /// [`shared_rides`] is consulted BEFORE the segment is skipped).
    fn ensure_shared(&mut self, layer: usize, gu_p: &Proj, dn_p: &Proj) -> bool {
        if self.shared.contains_key(&layer) {
            return true;
        }
        if self.shared_dead.contains(&layer) {
            return false;
        }
        match self.build_shared(gu_p, dn_p) {
            Ok(buf) => {
                self.shared.insert(layer, buf);
                true
            }
            Err(m) => {
                eprintln!("[vram-pool] layer {layer} shared pair: {m} — the chain's FFN segment keeps serving it");
                if self.shared_refusal.is_none() {
                    self.shared_refusal = Some(m);
                }
                self.shared_dead.insert(layer);
                false
            }
        }
    }

    /// One layer's shared set. The conversion is the CHAIN's [`device_face`] — not
    /// [`proj_chart_host`] — so a below-Q8 chart is re-charted at Q8 exactly as the FFN
    /// segment's gemvs were built and the row's arithmetic is the segment's, bit for bit; the
    /// fixture's pair is native Q8_0, where both converters agree (`native_gpu_chart`). The
    /// activation words get their own window: the shared gu's deinterleave (Q8, dpw 1) differs
    /// from the hits' when the expert pool rides Q4 charts (dpw 2) — the codes, the per-32 Σx
    /// and the scales are identical values, only the u32 word order is the carrier's, so the
    /// host packs BOTH layouts from one quantise.
    fn build_shared(&mut self, gu_p: &Proj, dn_p: &Proj) -> Result<SharedBuf, String> {
        let sdff = dn_p.k;
        assert!(
            sdff.is_multiple_of(32),
            "vram-pool: shared_dff {sdff} is not whole 32-blocks"
        );
        assert_eq!(
            gu_p.m,
            2 * sdff,
            "vram-pool: shared gateup m {} is not 2·sdff {sdff}",
            gu_p.m
        );
        assert_eq!(
            gu_p.k, self.hidden,
            "vram-pool: shared gateup k {} != hidden {}",
            gu_p.k, self.hidden
        );
        assert_eq!(
            dn_p.m, self.hidden,
            "vram-pool: shared down m {} != hidden {}",
            dn_p.m, self.hidden
        );
        // `device_face` refuses a stored IQ4_XS/IQ4_NL native face BY NAME (Orca item 710: the iq4
        // carrier is the host's path in this build); the shared pair carries it out as the Err
        let Some((gu_wv, gu_dmv, gu_cr)) = device_face(gu_p) else {
            return Err(format!(
                "gpu(qwen4): the shared gate/up face of type {} is not served on the device in this build - the iq4 carrier is the host's path (Orca item 710)",
                crate::serve::gguf::ggml_type_name(gu_p.rown_ty)
            ));
        };
        let Some((dn_wv, dn_dmv, dn_cr)) = device_face(dn_p) else {
            return Err(format!(
                "gpu(qwen4): the shared down face of type {} is not served on the device in this build - the iq4 carrier is the host's path (Orca item 710)",
                crate::serve::gguf::ggml_type_name(dn_p.rown_ty)
            ));
        };
        let s_gu = segs(gu_p.m as u32, gu_p.k as u32 / 32);
        let s_dn = segs(dn_p.m as u32, dn_p.k as u32 / 32);
        // the reduce scratch, grown for the shared shapes first (the gemvs bind it) - the same
        // expression `upload_and_build` sizes the experts' scratch with
        let pneed = s_gu.max(s_dn) as u64 * gu_p.m.max(dn_p.m) as u64 * 4;
        let oneed = (s_gu.max(s_dn) as usize).max(4);
        let grow = self.partials_bytes < pneed || self.ones_len < oneed;
        // THE GUARD, BEFORE ANY ALLOCATION: price every byte this set will allocate and refuse
        // BY NAME when the pool's budget or the device's free memory cannot fund it. apeiron's
        // `Vk::buffer` ASSERTS on VK_ERROR_OUT_OF_DEVICE_MEMORY before it ever returns its
        // Option, so a refusal that is a value has to be decided before the call - this check
        // IS that guard (and the catch below is the backstop for anything unaccounted). The
        // answer is the chain's documented degrade: the shared ride stays on its own FFN
        // segment, no panic, residents keep serving (Orca item 659, the review's G1).
        let need = ((gu_wv.len() + gu_dmv.len() + dn_wv.len() + dn_dmv.len()) * 4) as u64
            + gu_p.m as u64 * s_gu as u64 * 4
            + if grow {
                pneed.max(4) + oneed.max(4) as u64 * 4
            } else {
                0
            }
            + if self.xs_words_sh.is_none() {
                self.hidden.max(4) as u64
            } else {
                0
            }
            + self.hidden.max(4) as u64
            + sdff.max(4) as u64
            + 2 * (sdff / 8).max(4) as u64;
        let margin = pool_margin_from_env();
        let ceiling = pool_budget_ceiling(&self.vk, crate::serve::gpu::dense_face_bytes(), margin);
        let budget = self.pool.as_ref().map(|p| p.budget()).unwrap_or(u64::MAX);
        if self.held_bytes.saturating_add(need) > budget {
            return Err(format!(
                "refused by name: the shared set needs {need} B; the pool holds {} B of a \
                 {budget} B budget - lower the shared set or raise the budget",
                self.held_bytes
            ));
        }
        if need > ceiling {
            return Err(format!(
                "refused by name: the shared set needs {need} B; the device has {ceiling} B \
                 left above the dense face ({} B) and the {margin} B margin",
                crate::serve::gpu::dense_face_bytes()
            ));
        }
        let before = self.vk.allocation_bytes();
        let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || -> Result<SharedBuf, String> {
                if self.partials_bytes < pneed || self.ones_len < oneed {
                    {
                        let ctx = self.ctx();
                        unsafe {
                            let p = ctx.dev(pneed.max(4) as usize);
                            let ones_v: Vec<f32> = vec![1.0; oneed];
                            let o = ctx.up_f32(&ones_v);
                            self.partials = p;
                            self.ones = o;
                            self.ones_len = oneed;
                            self.partials_bytes = pneed.max(4);
                        }
                    }
                }
                if self.xs_words_sh.is_none() {
                    self.xs_words_sh = Some(unsafe { mapped_coherent(&self.vk, self.hidden) }?);
                    self.sh_dpw = Some(gu_cr.pack() as usize / 4);
                }
                let xs_sh = self.xs_words_sh.expect("allocated above");
                let buf;
                {
                    let ctx = self.ctx();
                    unsafe {
                        let gu_w = ctx.up_u32(&gu_wv);
                        let gu_dm = ctx.up_u32(&gu_dmv);
                        let dn_w = ctx.up_u32(&dn_wv);
                        let dn_dm = ctx.up_u32(&dn_dmv);
                        let y_gu = ctx.dev(gu_p.m * s_gu as usize * 4);
                        let (y_dn, y_dn_ptr) = mapped_readback(&self.vk, self.hidden * 4)?;
                        let slot_words = mapped_coherent(&self.vk, sdff)?;
                        let slot_sx = mapped_coherent(&self.vk, sdff / 8)?;
                        let slot_xs = mapped_coherent(&self.vk, sdff / 8)?;
                        // the shared gu runs fold=true (its ONE consumer is the silu below, the FFN
                        // segment's exact shader — `silu_mul_q_fold_bytes(sdff, sdff, dpw, s_gu)`, the
                        // ascending-r fold the segment's fold-finalise runs); the down stays
                        // split+stage2 into the mapped row: its consumer is the HOST's f64 seam, and
                        // folding there would move the sum off the exactness design — the receipt's
                        // named stop, the same one the segment and the experts' down carry
                        let gu = make_gemv(
                            &ctx,
                            gu_cr,
                            gu_w,
                            gu_dm,
                            xs_sh.0,
                            (self.xs_sum.0, self.xs_scale.0),
                            y_gu,
                            self.partials,
                            self.ones,
                            gu_p.m as u32,
                            gu_p.k as u32,
                            true,
                            false,
                            false,
                        );
                        let silu = make_step_named(
                            &ctx,
                            &silu_mul_q_fold_bytes(
                                sdff as u32,
                                sdff as u32,
                                dn_cr.pack() / 4,
                                s_gu,
                            ),
                            &[y_gu, y_gu, slot_words.0, slot_sx.0, slot_xs.0],
                            1,
                            1,
                            "vram_silu_q_sh",
                        );
                        let dn = make_gemv(
                            &ctx,
                            dn_cr,
                            dn_w,
                            dn_dm,
                            slot_words.0,
                            (slot_xs.0, slot_sx.0),
                            y_dn,
                            self.partials,
                            self.ones,
                            dn_p.m as u32,
                            dn_p.k as u32,
                            false,
                            false,
                            false,
                        );
                        buf = SharedBuf {
                            gu,
                            silu,
                            dn,
                            y_dn_ptr,
                        };
                    }
                }
                Ok(buf)
            },
        ));
        // Whatever landed before a panic is still device memory that can never be freed:
        // count it before answering.
        let allocated = self.vk.allocation_bytes() - before;
        self.held_bytes = self.held_bytes.saturating_add(allocated);
        match built {
            Ok(r) => r,
            Err(_) => Err(format!(
                "refused by name: the device ran out of memory while building the shared set \
                 ({allocated} B landed before the refusal)"
            )),
        }
    }

    /// **The layer's pooled hits, in one recorded chain.** Validates every handle against the
    /// live buffers first (a same-token admission may have evicted a hit — its generation no
    /// longer matches, and that expert degrades to the CPU path), quantises `h2` once (plus
    /// the contiguous window when a Q6_K gateup is among the hits, plus the shared gu's own
    /// deinterleave window when the shared pair rides), then per expert: gateup gemv, slot-0
    /// silu quantise, down gemv; finally the layer's SHARED pair when `shared_out` asks for
    /// its row (the same three dispatches the chain's FFN segment ran, now recorded here —
    /// the caller skipped that segment on [`shared_rides`]' answer). ALL of it goes into ONE
    /// command buffer, closed by ONE compute→transfer barrier, ONE DMA copy per hit into the
    /// shared gather window and ONE transfer→host barrier; a single `submit_wait`, then the
    /// host walks the gather rows in ONE pass folding each into the f64 accumulator with the
    /// router's mixture weight, and the shared row lands in `shared_out` from its own mapped
    /// readback. Where the per-hit chain paid a submit-and-drain per expert, the layer pays
    /// one drain total — a submit and a seam less when the shared pair rides. Returns
    /// per-hit success; `false` entries were NOT accumulated (a stale handle, or a hit
    /// beyond the gather window's [`GATHER_CAP`]).
    fn run_hits(
        &mut self,
        layer: usize,
        hits: &[(usize, f64, PoolHandle)],
        h2: &[f64],
        out: &mut [f64],
        shared_out: Option<&mut [f64]>,
    ) -> Vec<bool> {
        let mut ok = vec![false; hits.len()];
        let mut valid: Vec<usize> = Vec::new();
        let mut dpw = 0usize;
        let mut q6_words = false;
        for (i, (_e, _w, h)) in hits.iter().enumerate() {
            if let Some(buf) = self.bufs.get(&self.key_of(h.layer, h.expert)) {
                if buf.gen == h.gen {
                    if valid.len() == GATHER_CAP {
                        break; // beyond the gather window's slots: CPU path, not a wrong sum
                    }
                    q6_words |= buf.gu_q6;
                    if dpw == 0 && !buf.gu_q6 {
                        dpw = buf.gu_dpw;
                    }
                    valid.push(i);
                }
            }
        }
        // the shared ride: its buffers exist iff the caller got `true` from `shared_rides` —
        // consulted BEFORE the chain skipped its own FFN segment — so a `Some` here with no
        // built set is a bug, not a degrade path
        let sh = if shared_out.is_some() {
            Some(self.shared.get(&layer).unwrap_or_else(|| {
                panic!("vram-pool: layer {layer} asked for the shared row with no shared set built")
            }))
        } else {
            None
        };
        if valid.is_empty() && sh.is_none() {
            return ok;
        }
        // `dpw` stays 0 when EVERY hit folds a Q6_K gateup: the shared window's deinterleave
        // is meaningless then, so the quantiser runs at dpw 1 and the q6 window mirrors it.
        // With no valid hits the hits' words window goes unread — only Σx and scales matter,
        // and they are dpw-independent.
        self.quantize_h2(
            h2,
            if dpw == 0 { 1 } else { dpw },
            sh.map(|_| self.sh_dpw.expect("a shared set was built")),
        );
        if q6_words {
            self.quantize_h2_q6_words(h2);
        }
        {
            // THE PER-DISPATCH LINE (`SERVEFOLD_GPU_DEBUG=1`): device timestamps around every
            // dispatch of the pool's chain — the mechanism `GpuDecode::new`'s DEC_PROF uses — so
            // the pool's segment can be held against the bytes rule per dispatch, not only per
            // submit_wait bracket. The pool is sized EXACTLY for the ticks written (one before
            // the chain, one after each dispatch): `read_timestamps` waits on every query the
            // pool carries, so an over-allocated pool would wait forever.
            let prof = std::env::var("SERVEFOLD_GPU_DEBUG")
                .map(|v| v != "0")
                .unwrap_or(false)
                && self.vk.timestamp_valid_bits > 0;
            let mut plabels: Vec<String> = Vec::new();
            let nticks = 1 + valid.len() * 3 + if sh.is_some() { 3 } else { 0 };
            let qpool = prof.then(|| unsafe { self.vk.timestamp_pool(nticks as u32) });
            // SAFETY: every buffer below was allocated by this pool and its descriptors were
            // bound at admission; the command buffer is reset, recorded, ended and drained
            // synchronously, and the compute→transfer barrier orders the copies after the
            // down gemvs' stores, so the gathered rows are complete when they are read.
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
                // THE SHARED RIDE, recorded last so the line reads hits-then-shared: the same
                // gu(fold) → silu → dn(split+stage2) triple the chain's FFN segment ran
                if let Some(buf) = sh {
                    rec_gemv(&self.vk, self.cb, &buf.gu);
                    if let Some(q) = &qpool {
                        plabels.push(format!(
                            "sh-gu m{} k{} {:.2}MB",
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
                        plabels.push("sh-silu".to_string());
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
                            "sh-dn m{} k{} {:.2}MB",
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
                // the down gemvs' shader stores → the DMA reads
                self.vk.barrier(
                    self.cb,
                    STAGE_COMPUTE,
                    STAGE_TRANSFER,
                    ACCESS_SHADER_WRITE,
                    ACCESS_TRANSFER_READ,
                );
                let row_bytes = (self.hidden * 4) as u64;
                for (j, &i) in valid.iter().enumerate() {
                    let h = &hits[i].2;
                    let buf = self
                        .bufs
                        .get(&self.key_of(h.layer, h.expert))
                        .expect("validated above");
                    (self.vk.copy_buffer)(
                        self.cb,
                        buf.y_dn,
                        self.gather.0,
                        1,
                        &BufferCopy {
                            src_offset: 0,
                            dst_offset: j as u64 * row_bytes,
                            size: row_bytes,
                        },
                    );
                }
                self.vk.barrier(
                    self.cb,
                    STAGE_TRANSFER,
                    STAGE_HOST,
                    ACCESS_TRANSFER_WRITE,
                    ACCESS_HOST_READ,
                );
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
                // THE ONE READ: every hit's row came back contiguous in the gather window
                let rows = std::slice::from_raw_parts(
                    self.gather.1.cast::<f32>(),
                    valid.len() * self.hidden,
                );
                for (j, &i) in valid.iter().enumerate() {
                    let (_e, w, _h) = &hits[i];
                    let row = &rows[j * self.hidden..(j + 1) * self.hidden];
                    for (o, &v) in out.iter_mut().zip(row) {
                        *o += w * v as f64;
                    }
                    ok[i] = true;
                }
                if let (Some(buf), Some(dst)) = (sh, shared_out) {
                    // the shared row the chain's FFN segment used to hand the host — one
                    // reduced f32 row, read as f64, the segment's `h_read_d` conversion
                    assert_eq!(
                        dst.len(),
                        self.hidden,
                        "vram-pool: shared_out width {} != hidden {}",
                        dst.len(),
                        self.hidden
                    );
                    let row = std::slice::from_raw_parts(buf.y_dn_ptr.cast::<f32>(), self.hidden);
                    for (d, &v) in dst.iter_mut().zip(row) {
                        *d = v as f64;
                    }
                }
            }
        }
        ok
    }

    /// Host quantisation of the one activation every gateup slot folds — the convention
    /// `GpuPrefill::matmat` established, term for term: per-32-block absmax/127 (scale 1.0 on
    /// an all-zero block), round-half-away int8, the `dpw`-deinterleaved word order the DP4A
    /// kernel reads, one true-f32 `Σx` stream and one scale stream per block. When the shared
    /// row rides (`sh_dpw`), the same codes are ALSO packed at the shared gu's deinterleave
    /// into `xs_words_sh` — the per-32 Σx and scale streams are dpw-independent, so both
    /// windows read identical values.
    fn quantize_h2(&self, h2: &[f64], dpw: usize, sh_dpw: Option<usize>) {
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
            if let (Some((_, sh_ptr)), Some(d2)) = (self.xs_words_sh, sh_dpw) {
                let sh_words = sh_ptr.cast::<u32>();
                for c in 0..hidden / 4 {
                    let (cc, ll) = (c / d2, c % d2);
                    let base0 = cc * 4 * d2;
                    let mut word = 0u32;
                    for j in 0..4 {
                        word |= ((q8[base0 + ll + j * d2] as u8) as u32) << (j * 8);
                    }
                    *sh_words.add(c) = word;
                }
            }
        }
    }

    /// The SAME per-32 quantisation [`PoolGpu::quantize_h2`] runs, written in the CONTIGUOUS
    /// word order the Q6_K gemv reads (one int8 per byte, no deinterleave). Scales and sums
    /// are already in the shared windows; this only reorders the words, and it runs only when
    /// a Q6_K gateup is among the layer's hits.
    fn quantize_h2_q6_words(&self, h2: &[f64]) {
        let hidden = self.hidden;
        let blocks = hidden / 32;
        let mut q8 = vec![0i8; hidden];
        let words = self.xsq_words.1.cast::<u32>();
        // SAFETY: the window is `hidden` bytes and the writes below stay in bounds; the sx
        // stream it implies is the shared one, already written by `quantize_h2`.
        unsafe {
            for bl in 0..blocks {
                let seg = &h2[bl * 32..bl * 32 + 32];
                let mx = seg.iter().fold(0f64, |a, &v| a.max(v.abs()));
                let s = if mx > 0.0 { mx as f32 / 127.0 } else { 1.0 };
                for (q, &v) in q8[bl * 32..bl * 32 + 32].iter_mut().zip(seg) {
                    *q = ((v as f32) / s).round() as i8;
                }
            }
            for c in 0..hidden / 4 {
                let base = c * 4;
                *words.add(c) = ((q8[base] as u8) as u32)
                    | (((q8[base + 1] as u8) as u32) << 8)
                    | (((q8[base + 2] as u8) as u32) << 16)
                    | (((q8[base + 3] as u8) as u32) << 24);
            }
        }
    }

    /// **Which batch kernel reads a projection's chart at the basis** (Orca item 708, the
    /// as-stored rule): the entry per carrier, read from the tag before this was written
    /// (`nous/src/gpu/simt/dp4a.rs`, `nous/src/gpu/nn/coopmat_gemm.rs` at v0.5.0).
    fn batch_kind(cr: Carrier, sb: bool, tl: bool, q6: bool) -> BatchKind {
        if sb || tl || q6 {
            // the alternate faces have their own per-row kernels only
            return BatchKind::Rows;
        }
        match cr {
            // the batch-tiled DP4A GEMM's chart carriers
            Carrier::Q8 | Carrier::Q4 | Carrier::Q2 => BatchKind::Dp4a,
            // the lattice pair the cooperative-matrix GEMM carries (`SPEC_IQ4XS`, `SPEC_IQ4NL`);
            // `gemv_dp4a_batch` refuses every lattice carrier by name
            Carrier::IQ4_XS | Carrier::IQ4_NL => BatchKind::Coopmat,
            // `Q5_K` as stored (the batch DP4A and the coopmat GEMM both refuse it by name), the
            // IQ2/IQ1/IQ3 lattices (the row kernel's lattice arm alone), the two-plane Q5/Q6 and
            // Q3 charts the pool never builds: the row kernel, once per routed row
            _ => BatchKind::Rows,
        }
    }

    /// **THE BATCHED EXPERT KERNELS, BUILT ONCE PER RESIDENT EXPERT** (Orca item 708): the
    /// steps that serve this expert's routed rows on the device, through the carrier its charts
    /// were packed at — the batch-tiled DP4A GEMM for the plain Q8/Q4/Q2 charts, the
    /// cooperative-matrix GEMM with its fused SwiGLU epilogue for the IQ4 lattice pair, and the
    /// expert's own per-row gemvs for a chart no batch kernel reads (Q5_K as stored, the per-16
    /// Q6_K chart, the alternate faces). Every path is AS STORED: no weight value is formed and
    /// no chart is re-coded; the activation is the only thing quantised, from the rows. `None`
    /// only before the scratch exists.
    fn batch_steps(&self, buf: &ExpertBuf) -> Option<BatchSteps> {
        let b = self.batch.as_ref()?;
        let (hidden, mdff) = (self.hidden as u32, self.mdff as u32);
        let lw = local_wg();
        let cpad = BATCH_ROWS as u32;
        let gu_kind = Self::batch_kind(buf.gu_cr, buf.gu_sb, buf.gu_tl, buf.gu_q6);
        // the cooperative-matrix GEMM needs the device's int8 16x16x32 shape, the fused epilogue
        // a gate/up row count that is a multiple of its 128-row tile, and both projections a
        // width that is whole 64-weight stages; without them the lattice pair rides the row kernel
        let coopmat =
            self.vk.has_coopmat && (2 * mdff) % 128 == 0 && hidden % 64 == 0 && mdff % 64 == 0;
        let gu_kind = if gu_kind == BatchKind::Coopmat && !coopmat {
            BatchKind::Rows
        } else {
            gu_kind
        };
        let mut dn_kind = Self::batch_kind(buf.dn_cr, buf.dn_sb, buf.dn_tl, buf.dn_q6);
        if dn_kind == BatchKind::Coopmat && !coopmat {
            dn_kind = BatchKind::Rows;
        }
        if gu_kind == BatchKind::Rows {
            // the whole per-row chain from the batch activation chart; `dn` is the expert's own
            // gemv then (built at admission)
            return Some(BatchSteps {
                gu: GuBatch::Rows,
                dn: None,
            });
        }
        if gu_kind == BatchKind::Dp4a {
            let bt_gu = prefill_tile(2 * mdff, hidden, buf.gu_cr, lw).0.max(1);
            if !cpad.is_multiple_of(bt_gu) {
                return None;
            }
            let (gu, swi, q) = unsafe {
                let ctx = self.ctx();
                let gu = make_step_named(
                    &ctx,
                    &gemv_dp4a_batch_bytes(2 * mdff, hidden, lw, buf.gu_cr, bt_gu),
                    &[
                        buf.gu_w, b.act_w.0, b.y_gu, buf.gu_dm, b.act_xs.0, b.act_sx.0,
                    ],
                    (2 * mdff).div_ceil(lw),
                    cpad / bt_gu,
                    "item708_gu_batch",
                );
                let swi = make_step_named(
                    &ctx,
                    &swiglu_batch_bytes(mdff),
                    &[b.y_gu, b.acts],
                    1,
                    cpad,
                    "item708_swiglu_batch",
                );
                let q = make_step_named(
                    &ctx,
                    &quantize_batch_bytes(mdff, buf.dn_dpw as u32),
                    &[b.acts, b.dn_w, b.dn_sx, b.dn_xs],
                    1,
                    cpad,
                    "item708_quant_batch",
                );
                (gu, swi, q)
            };
            let dn = match dn_kind {
                BatchKind::Dp4a => {
                    let bt_dn = prefill_tile(hidden, mdff, buf.dn_cr, lw).0.max(1);
                    if !cpad.is_multiple_of(bt_dn) {
                        return None;
                    }
                    unsafe {
                        let ctx = self.ctx();
                        Some(make_step_named(
                            &ctx,
                            &gemv_dp4a_batch_bytes(hidden, mdff, lw, buf.dn_cr, bt_dn),
                            &[buf.dn_w, b.dn_w, b.y_dn, buf.dn_dm, b.dn_xs, b.dn_sx],
                            hidden.div_ceil(lw),
                            cpad / bt_dn,
                            "item708_dn_batch",
                        ))
                    }
                }
                BatchKind::Coopmat => {
                    if mdff % 64 != 0 || hidden % 16 != 0 {
                        return None;
                    }
                    unsafe {
                        let ctx = self.ctx();
                        Some(make_step_named(
                            &ctx,
                            &coopmat_gemm_chart_bytes(hidden, mdff, buf.dn_cr, 0, 0),
                            &[buf.dn_w, b.dn_w, b.y_dn, buf.dn_dm, b.dn_xs, b.dn_sx],
                            coopmat_gemm_groups(hidden, cpad).0,
                            coopmat_gemm_groups(hidden, cpad).1,
                            "item708_dn_coopmat",
                        ))
                    }
                }
                BatchKind::Rows => None,
            };
            return Some(BatchSteps {
                gu: GuBatch::Dp4a { gu, swi, q },
                dn,
            });
        }
        // the fused cooperative-matrix gate/up GEMM: its epilogue IS the batched SwiGLU and the
        // batched quantise, writing the down chart (words, then scales at `scoff`, sums at
        // `smoff`) into the one buffer the down GEMM reads through XQ/XS/SX
        let scoff = cpad * mdff / 4;
        let smoff = scoff + cpad * mdff / 32;
        let dn = match dn_kind {
            BatchKind::Rows => None,
            _ => {
                if mdff % 64 != 0 || hidden % 16 != 0 {
                    return None;
                }
                unsafe {
                    let ctx = self.ctx();
                    Some(make_step_named(
                        &ctx,
                        &coopmat_gemm_chart_bytes(hidden, mdff, buf.dn_cr, scoff, smoff),
                        &[
                            buf.dn_w, b.dn_chart, b.y_dn, buf.dn_dm, b.dn_chart, b.dn_chart,
                        ],
                        coopmat_gemm_groups(hidden, cpad).0,
                        coopmat_gemm_groups(hidden, cpad).1,
                        "item708_dn_coopmat",
                    ))
                }
            }
        };
        let gu = unsafe {
            let ctx = self.ctx();
            make_step_named(
                &ctx,
                &coopmat_gemm_swiglu_bytes(
                    2 * mdff,
                    hidden,
                    buf.gu_cr,
                    buf.dn_dpw as u32,
                    scoff,
                    smoff,
                ),
                &[
                    buf.gu_w, b.act_w.0, b.dn_chart, buf.gu_dm, b.act_xs.0, b.act_sx.0,
                ],
                coopmat_gemm_groups(2 * mdff, cpad).0,
                coopmat_gemm_groups(2 * mdff, cpad).1,
                "item708_gu_coopmat",
            )
        };
        Some(BatchSteps {
            gu: GuBatch::Fused(gu),
            dn,
        })
    }

    /// Allocates the batched expert path's shared scratch on first use. `false` = the device
    /// refused it; the caller then leaves every expert on the host path (a named line, once).
    fn ensure_batch(&mut self) -> bool {
        if self.batch.is_some() {
            return true;
        }
        let (hidden, mdff, cpad) = (self.hidden, self.mdff, BATCH_ROWS);
        let made: Result<BatchScratch, String> = (|| unsafe {
            let act_w = mapped_coherent_src(&self.vk, cpad * hidden)?;
            let act_xs = mapped_coherent_src(&self.vk, cpad * (hidden / 32) * 4)?;
            let act_sx = mapped_coherent_src(&self.vk, cpad * (hidden / 32) * 4)?;
            let dev = |bytes: u64, what: &str| -> Result<Handle, String> {
                self.vk
                    .buffer(
                        bytes.max(4),
                        BUFFER_USAGE_STORAGE
                            | BUFFER_USAGE_TRANSFER_SRC
                            | BUFFER_USAGE_TRANSFER_DST,
                        MEMORY_DEVICE_LOCAL,
                    )
                    .map(|b| b.0)
                    .ok_or_else(|| format!("device-local alloc of {bytes} B refused ({what})"))
            };
            let y_gu = dev((cpad * 2 * mdff * 4) as u64, "gateup rows")?;
            let acts = dev((cpad * mdff * 4) as u64, "swiglu rows")?;
            let dn_w = dev((cpad * mdff) as u64, "down words")?;
            let dn_xs = dev((cpad * (mdff / 32) * 4) as u64, "down sums")?;
            let dn_sx = dev((cpad * (mdff / 32) * 4) as u64, "down scales")?;
            // the fused chart: words (cpad·mdff/4 u32), then the scales and the sums (f32 each)
            let dn_chart = dev(
                ((cpad * mdff / 4) + 2 * (cpad * mdff / 32)) as u64 * 4,
                "fused down chart",
            )?;
            let y_dn = dev((cpad * hidden * 4) as u64, "down rows")?;
            let gather = mapped_readback(&self.vk, cpad * hidden * 4)?;
            Ok(BatchScratch {
                act_w,
                act_xs,
                act_sx,
                y_gu,
                acts,
                dn_w,
                dn_xs,
                dn_sx,
                dn_chart,
                y_dn,
                gather,
            })
        })();
        match made {
            Ok(b) => {
                self.batch = Some(b);
                true
            }
            Err(m) => {
                eprintln!("[vram-pool] batched experts refused by name: {m}");
                false
            }
        }
    }

    /// Writes `rows` into the batch activation chart, compacted at token slots `0..rows.len()` and
    /// zero-padded to the GEMM's row tile. The convention is [`PoolGpu::quantize_h2`]'s, one row
    /// at a time: per-32 absmax/127, round-half-away int8, the `dpw` deinterleave, one true-f32
    /// sum and one scale stream per block.
    fn quantize_rows(&self, rows: &[&[f64]], dpw: usize) {
        let b = self.batch.as_ref().expect("batch scratch ensured");
        let hidden = self.hidden;
        let blocks = hidden / 32;
        let words = b.act_w.1.cast::<u32>();
        let sums = b.act_xs.1.cast::<f32>();
        let scales = b.act_sx.1.cast::<f32>();
        // SAFETY: each mapped window is sized for BATCH_ROWS rows of exactly these streams, and the
        // writes stay inside it; the device reads it only in the submit that follows.
        unsafe {
            for t in 0..BATCH_ROWS {
                let wbase = t * (hidden / 4);
                let bbase = t * blocks;
                let Some(row) = rows.get(t) else {
                    std::ptr::write_bytes(words.add(wbase), 0, hidden / 4);
                    std::ptr::write_bytes(sums.add(bbase), 0, blocks);
                    std::ptr::write_bytes(scales.add(bbase), 0, blocks);
                    continue;
                };
                assert_eq!(
                    row.len(),
                    hidden,
                    "a batch row has the model's hidden width"
                );
                let mut q8 = vec![0i8; hidden];
                for bl in 0..blocks {
                    let seg = &row[bl * 32..bl * 32 + 32];
                    let mx = seg.iter().fold(0f64, |a, &v| a.max(v.abs()));
                    let s = if mx > 0.0 { mx as f32 / 127.0 } else { 1.0 };
                    *sums.add(bbase + bl) = seg.iter().sum::<f64>() as f32;
                    *scales.add(bbase + bl) = s;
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
                    words.add(wbase + c).write(word);
                }
            }
        }
    }

    /// Records, submits and folds ONE expert's rows through the batched path — the steps
    /// [`Self::batch_steps`] bound at admission, over the rows this chunk routed to the expert:
    /// gate/up, SwiGLU, activation quantise, down, then the per-row copy of each down row into
    /// the gather window and the host fold with the router weight. A projection no batch kernel
    /// reads rides the expert's own per-row gemv once per routed row, its activation copied from
    /// the batch chart row by row (the same codes, sums and scales the batch kernel would have
    /// read). Returns `false` when the expert has no batch steps, in which case nothing was
    /// recorded and the caller leaves it to the host.
    ///
    /// # Safety
    /// The command buffer is the pool's own, reset and drained synchronously; every buffer was
    /// allocated by this pool and bound at admission; every copy→dispatch and dispatch→copy
    /// edge below carries its barrier.
    unsafe fn record_expert_batch(
        &mut self,
        layer: usize,
        e: usize,
        routed: &[(usize, f64)],
        out: &mut [Vec<f64>],
    ) -> bool {
        let key = self.key_of(layer, e);
        if self.bufs.get(&key).is_none_or(|buf| buf.bg.is_none()) {
            return false;
        }
        let hidden = self.hidden;
        let mdff = self.mdff;
        let row_bytes = (hidden * 4) as u64;
        let chart_row = (mdff / 4) as u64 * 4; // mdff/4 u32 words: 4 int8 codes a word, any dpw
        let scale_row = (mdff / 32) as u64 * 4;
        let act_row = (hidden / 4) as u64 * 4;
        let act_scale_row = (hidden / 32) as u64 * 4;
        let copy =
            |vk: &Vk, cb: CommandBuffer, src: Handle, dst: Handle, so: u64, dof: u64, n: u64| {
                (vk.copy_buffer)(
                    cb,
                    src,
                    dst,
                    1,
                    &BufferCopy {
                        src_offset: so,
                        dst_offset: dof,
                        size: n,
                    },
                );
            };
        let to_transfer = |vk: &Vk, cb: CommandBuffer| {
            vk.barrier(
                cb,
                STAGE_COMPUTE,
                STAGE_TRANSFER,
                ACCESS_SHADER_WRITE,
                ACCESS_TRANSFER_READ,
            )
        };
        let to_compute = |vk: &Vk, cb: CommandBuffer| {
            vk.barrier(
                cb,
                STAGE_TRANSFER,
                STAGE_COMPUTE,
                ACCESS_TRANSFER_WRITE,
                ACCESS_SHADER_READ,
            )
        };
        {
            let vk = &self.vk;
            let cb = self.cb;
            vk.reset_cb(cb);
            vk.begin(cb);
            let buf = self.bufs.get(&key).expect("checked above");
            let bg = buf.bg.as_ref().expect("checked above");
            let b = self.batch.as_ref().expect("batch scratch ensured");
            match &bg.gu {
                GuBatch::Dp4a { gu, swi, q } => {
                    rec_step(vk, cb, gu);
                    rec_step(vk, cb, swi);
                    rec_step(vk, cb, q);
                }
                GuBatch::Fused(gu) => {
                    rec_step(vk, cb, gu);
                }
                GuBatch::Rows => {}
            }
            let fused = matches!(bg.gu, GuBatch::Fused(_));
            if let Some(dn) = &bg.dn {
                rec_step(vk, cb, dn);
                to_transfer(vk, cb);
                for (j, _) in routed.iter().enumerate() {
                    copy(
                        vk,
                        cb,
                        b.y_dn,
                        b.gather.0,
                        j as u64 * row_bytes,
                        j as u64 * row_bytes,
                        row_bytes,
                    );
                }
            } else {
                // THE PER-ROW DOWN: each routed row's down chart (or, when the gate/up is the
                // row kernel's too, its activation chart) is copied from the batch scratch into
                // the pool's per-row windows, the expert's own gemvs fold it, and its down row
                // lands in the gather slot
                let full_rows = matches!(bg.gu, GuBatch::Rows);
                for (j, _) in routed.iter().enumerate() {
                    if full_rows {
                        to_transfer(vk, cb);
                        let (words_win, sums_win, scales_win) = if buf.gu_q6 {
                            (self.xsq_words.0, None, Some(self.xs_scale.0))
                        } else {
                            (self.xs_words.0, Some(self.xs_sum.0), Some(self.xs_scale.0))
                        };
                        copy(vk, cb, b.act_w.0, words_win, j as u64 * act_row, 0, act_row);
                        if let Some(s) = sums_win {
                            copy(
                                vk,
                                cb,
                                b.act_xs.0,
                                s,
                                j as u64 * act_scale_row,
                                0,
                                act_scale_row,
                            );
                        }
                        if let Some(s) = scales_win {
                            copy(
                                vk,
                                cb,
                                b.act_sx.0,
                                s,
                                j as u64 * act_scale_row,
                                0,
                                act_scale_row,
                            );
                        }
                        to_compute(vk, cb);
                        rec_gemv(vk, cb, &buf.gu);
                        rec_step(vk, cb, &buf.silu);
                    } else {
                        to_transfer(vk, cb);
                        if fused {
                            let scoff = (BATCH_ROWS * mdff / 4) as u64 * 4;
                            let smoff = scoff + (BATCH_ROWS * mdff / 32) as u64 * 4;
                            copy(
                                vk,
                                cb,
                                b.dn_chart,
                                self.slot_words.0,
                                j as u64 * chart_row,
                                0,
                                chart_row,
                            );
                            copy(
                                vk,
                                cb,
                                b.dn_chart,
                                self.slot_sx.0,
                                scoff + j as u64 * scale_row,
                                0,
                                scale_row,
                            );
                            copy(
                                vk,
                                cb,
                                b.dn_chart,
                                self.slot_xs.0,
                                smoff + j as u64 * scale_row,
                                0,
                                scale_row,
                            );
                        } else {
                            copy(
                                vk,
                                cb,
                                b.dn_w,
                                self.slot_words.0,
                                j as u64 * chart_row,
                                0,
                                chart_row,
                            );
                            copy(
                                vk,
                                cb,
                                b.dn_sx,
                                self.slot_sx.0,
                                j as u64 * scale_row,
                                0,
                                scale_row,
                            );
                            copy(
                                vk,
                                cb,
                                b.dn_xs,
                                self.slot_xs.0,
                                j as u64 * scale_row,
                                0,
                                scale_row,
                            );
                        }
                        to_compute(vk, cb);
                    }
                    rec_gemv(vk, cb, &buf.dn);
                    to_transfer(vk, cb);
                    copy(
                        vk,
                        cb,
                        buf.y_dn,
                        b.gather.0,
                        0,
                        j as u64 * row_bytes,
                        row_bytes,
                    );
                }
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
        }
        let g = self.batch.as_ref().expect("batch scratch");
        let folded = std::slice::from_raw_parts(g.gather.1.cast::<f32>(), routed.len() * hidden);
        for (j, &(t, w)) in routed.iter().enumerate() {
            let row = &folded[j * hidden..(j + 1) * hidden];
            for (o, &v) in out[t].iter_mut().zip(row) {
                *o += w * v as f64;
            }
        }
        true
    }

    /// **The routed MoE of a prefill chunk through the batched device path** (Orca item 708): every
    /// distinct expert of the layer is offered to the pool, and the ones it holds run their rows
    /// through the batch kernels their charts read (the DP4A batch GEMM, the cooperative-matrix
    /// GEMM with the fused SwiGLU, or the per-row gemvs for a chart no batch kernel serves —
    /// Q5_K as stored, the per-16 Q6_K chart); the returned ids are the experts whose rows were
    /// summed into `out` on device. A caller runs the host fastrow for every other expert.
    /// Residency is the existing policy: `route` for the use stream, FILL (or the sampled
    /// trickle) to admit a miss, eviction inside `admit`, refusal by name.
    fn routed_ffn_batch(
        &mut self,
        lw: &LayerW,
        layer: usize,
        rows: &[Vec<f64>],
        sels: &[Vec<(usize, f64)>],
        out: &mut [Vec<f64>],
    ) -> Vec<usize> {
        let mut experts: Vec<usize> = Vec::new();
        for sel in sels {
            for &(e, _) in sel {
                if !experts.contains(&e) {
                    experts.push(e);
                }
            }
        }
        let flat: Vec<(usize, f64)> = sels.iter().flatten().copied().collect();
        self.ensure_pool(lw, layer, &flat);
        if self.pool.is_none() {
            return Vec::new();
        }
        if let Some(p) = self.pool.as_mut() {
            p.advance_token();
        }
        if !self.ensure_batch() {
            return Vec::new();
        }
        let mut served: Vec<usize> = Vec::new();
        for &e in &experts {
            let hit = self
                .pool
                .as_mut()
                .expect("armed above")
                .route(layer, e)
                .is_some();
            if !hit {
                let ex = routed_expert_weights(lw, layer, e);
                let fill = !self.filled
                    && self
                        .pool
                        .as_ref()
                        .map(|p| p.dynamic_bytes() < p.dynamic_budget())
                        .unwrap_or(false);
                let sampled = self
                    .pool
                    .as_mut()
                    .map(|p| p.miss_upload_sampled(layer, e))
                    .unwrap_or(false);
                if fill || sampled {
                    self.admit_expert(layer, e, &ex);
                }
            }
            let key = self.key_of(layer, e);
            if !self.bufs.contains_key(&key) {
                continue;
            }
            if self.bufs.get(&key).is_some_and(|b| b.bg.is_none()) {
                let steps = self.batch_steps(self.bufs.get(&key).expect("present"));
                if let Some(steps) = steps {
                    if let Some(b) = self.bufs.get_mut(&key) {
                        b.bg = Some(steps);
                    }
                }
            }
            if self.bufs.get(&key).is_some_and(|b| b.bg.is_none()) {
                continue;
            }
            let mut routed: Vec<(usize, f64)> = Vec::new();
            for (t, sel) in sels.iter().enumerate() {
                for &(ee, w) in sel {
                    if ee == e {
                        routed.push((t, w));
                    }
                }
            }
            if routed.is_empty() {
                continue;
            }
            let dpw = self.bufs.get(&key).expect("present").gu_dpw;
            let act_rows: Vec<&[f64]> = routed.iter().map(|&(t, _)| rows[t].as_slice()).collect();
            self.quantize_rows(&act_rows, dpw);
            if unsafe { self.record_expert_batch(layer, e, &routed, out) } {
                served.push(e);
            }
        }
        served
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
        let placement_armed = self
            .pool
            .as_ref()
            .map(|p| p.static_budget() > 0)
            .unwrap_or(false);
        if placement_armed {
            // THE PLACEMENT'S RUNS: the bill line joins the step line when the profiled static
            // placement is armed (its dials split the misses by serve source); without the
            // profile the line is byte-identical to the pre-placement pool's
            eprintln!(
                "[vram-pool] step {tok}: {} hits / {} misses ({:.1}% hit) · {} evictions · {} B \
                 uploaded · resident {} B in {} experts (budget {} B) · misses from tier1 {} · \
                 from drive {}",
                t.hits,
                t.misses,
                100.0 * rate,
                t.evictions,
                t.bytes_uploaded,
                resident,
                entries,
                budget,
                t.misses_from_tier1,
                t.misses_from_drive
            );
        } else {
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

    /// **The clamp is a pure min over readings the card gives** (fake readings, no GPU): the
    /// dial never spends past the device's free memory, and never raises it.
    #[test]
    fn the_budget_clamps_to_the_device_reading() {
        let gib = 1u64 << 30;
        assert_eq!(
            clamp_budget(8 * gib, 5 * gib),
            5 * gib,
            "a greedy dial is clamped"
        );
        assert_eq!(clamp_budget(gib, 5 * gib), gib, "a modest dial is kept");
        assert_eq!(clamp_budget(8 * gib, 0), 0, "no room means no budget");
        // THE CEILING ITSELF, through the real arithmetic (not an inline copy of it): heap
        // 8 GiB, the pool holds 1 GiB, the dense face 2 GiB, margin 1 GiB -> 4 GiB for the pool
        let heap = 8 * gib;
        let ceiling = budget_ceiling_from(heap, gib, 2 * gib, POOL_MARGIN_BYTES);
        assert_eq!(ceiling, 4 * gib, "8 - 1 - 2 - 1 GiB");
        assert_eq!(clamp_budget(5 * gib, ceiling), ceiling);
        assert_eq!(clamp_budget(gib, ceiling), gib);
        // saturation, step by step: every term can overrun the one before it and NONE wraps
        assert_eq!(
            budget_ceiling_from(heap, heap, 0, 0),
            0,
            "pool holds the heap"
        );
        assert_eq!(
            budget_ceiling_from(heap, heap + 1, 0, 0),
            0,
            "pool over the heap"
        );
        assert_eq!(
            budget_ceiling_from(heap, 0, heap, 0),
            0,
            "dense face is the heap"
        );
        assert_eq!(
            budget_ceiling_from(heap, 0, 0, heap),
            0,
            "margin is the heap"
        );
        assert_eq!(
            budget_ceiling_from(heap, gib, heap, gib),
            0,
            "dense face and margin together overrun"
        );
        assert_eq!(
            budget_ceiling_from(heap, gib, 2 * gib, POOL_MARGIN_BYTES),
            heap - gib - 2 * gib - POOL_MARGIN_BYTES
        );
    }

    /// **The price counts every uploaded plane and BOTH output rows** — the chart-only count
    /// is what the pool used to admit on, and the rows are part of the difference that let a
    /// "250 MB" pool hold gigabytes.
    #[test]
    fn the_price_counts_chart_planes_and_both_output_rows() {
        let (ex, ..) = expert(0x99, 64, 32);
        let conv = host_expert_charts(&ex).expect("charts convert");
        let gu_s = segs(ex.gateup.m as u32, ex.gateup.k as u32 / 32) as u64;
        assert_eq!(
            expert_device_bytes(&ex, &conv),
            conv.bytes + ex.gateup.m as u64 * gu_s * 4 + ex.down.m as u64 * 4
        );
        assert!(
            expert_device_bytes(&ex, &conv) > conv.bytes,
            "the rows must be priced above the planes"
        );
    }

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
        expert_carrier(seed, hidden, dff, Carrier::Q8)
    }

    /// The same random expert on a chosen carrier: the Q4 and Q8 faces of one shape allocate
    /// DIFFERENT chart planes, so they are different [`BufShape`]s - the fixture the reuse
    /// test needs to prove a set is only donated to its own shape.
    fn expert_carrier(
        seed: u64,
        hidden: usize,
        dff: usize,
        carrier: Carrier,
    ) -> (ExpertW, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut rng = Xs(seed);
        let gate: Vec<f32> = (0..dff * hidden).map(|_| rng.f32()).collect();
        let up: Vec<f32> = (0..dff * hidden).map(|_| rng.f32()).collect();
        let dn: Vec<f32> = (0..hidden * dff).map(|_| rng.f32()).collect();
        let gateup = pack_proj_f32(carrier, &[&gate, &up], hidden, false);
        let down = pack_proj_f32(carrier, &[&dn], dff, false);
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
        let conv0 = host_expert_charts(&ex0).expect("charts convert");
        let bytes = conv0.bytes;
        let price0 = expert_device_bytes(&ex0, &conv0);
        assert!(
            price0 > bytes,
            "the price must count the output rows too: {price0} vs chart {bytes}"
        );
        let want = ref_swiglu(&gate, &up, &dn, &h2, dff, hidden);
        pg.pool = Some(Pool::new(
            1,
            2,
            price0,
            VramPoolOpts {
                budget: 1 << 30,
                floor_slots: 0,
                upload_share: 1.0,
                static_share: 0.0,
            },
        ));
        pg.admit_expert(0, 0, &ex0);
        // THE PRICE PIN: the formula the policy is opened with (`price0`) is the allocator's
        // own delta for the set (`set.bytes`), and it equals an INDEPENDENT byte count of the
        // expert's buffers computed here from the converted chart lengths and the two output
        // rows - not from `expert_device_bytes`. (The earlier pin compared `set.bytes` with
        // `held_bytes`, the same delta twice, and never touched the formula: the review's
        // finding.)
        {
            let set = pg.bufs.get(&pg.key_of(0, 0)).expect("e0 buffered");
            let gu_s = segs(ex0.gateup.m as u32, ex0.gateup.k as u32 / 32) as u64;
            let independent =
                ((conv0.gu_w.len() + conv0.gu_dm.len() + conv0.dn_w.len() + conv0.dn_dm.len()) * 4)
                    as u64
                    + ex0.gateup.m as u64 * gu_s * 4
                    + ex0.down.m as u64 * 4;
            assert_eq!(
                price0, independent,
                "the price formula ({price0}) is not the independent buffer count ({independent})"
            );
            assert_eq!(
                price0, set.bytes,
                "the price the policy was opened with ({price0}) is not the allocator delta ({})",
                set.bytes
            );
            // `held_bytes` is the set PLUS whatever the reduce scratch took (it is counted
            // now): the set is never more than what the pool holds.
            assert!(
                pg.held_bytes >= set.bytes,
                "the pool holds {} B, less than one set's {}",
                pg.held_bytes,
                set.bytes
            );
        }
        let h = pg
            .pool
            .as_ref()
            .and_then(|p| p.lookup(0, 0))
            .expect("admitted");
        let mut out = vec![0f64; hidden];
        let ok = pg.run_hits(0, &[(0, 1.0, h)], &h2, &mut out, None);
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
            price0,
            VramPoolOpts {
                budget: 1 << 30,
                floor_slots: 0,
                upload_share: 1.0,
                static_share: 0.0,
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
        let ok = pg.run_hits(0, &[(0, 0.3, ha), (1, 0.7, hb)], &h2, &mut out2, None);
        assert!(ok[0] && ok[1], "the chain did not run for both slots");
        assert_chain_close(&out2, &want2, "two-slot weighted chain");

        // ── phase 3: an eviction returns the WHOLE set, re-admission reuses it ────────────
        // apeiron's runtime never destroys a buffer, so a set that is not reused is device
        // memory the pool can never get back: the free list keeps all six buffers and a
        // re-admission must allocate nothing.
        pg.pool = Some(Pool::new(
            1,
            2,
            price0,
            VramPoolOpts {
                budget: 1 << 30,
                floor_slots: 0,
                upload_share: 1.0,
                static_share: 0.0,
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
        // the policy drops e0, then the device half returns its buffers exactly as the
        // eviction path in admit_expert does
        assert!(pg.pool.as_mut().unwrap().release(0, 0));
        pg.release_buf(0, 0);
        assert_eq!(pg.free.len(), 1, "e0's set did not reach the free list");
        let ok = pg.run_hits(0, &[(0, 1.0, stale)], &h2, &mut vec![0f64; hidden], None);
        assert!(!ok[0], "a stale handle ran a chain");
        let alloc_before = pg.vk.allocation_bytes();
        let held_before = pg.held_bytes;
        pg.pool.as_mut().unwrap().route(0, 0);
        pg.admit_expert(0, 0, &ex0);
        assert!(pg.bufs.contains_key(&pg.key_of(0, 0)));
        assert_eq!(
            pg.free.len(),
            0,
            "re-admission allocated instead of reusing"
        );
        assert_eq!(
            pg.vk.allocation_bytes(),
            alloc_before,
            "re-admission allocated device memory"
        );
        assert_eq!(
            pg.held_bytes, held_before,
            "re-admission grew the held price"
        );
        let h = pg
            .pool
            .as_ref()
            .and_then(|p| p.lookup(0, 0))
            .expect("e0 re-admitted");
        let mut out3 = vec![0f64; hidden];
        let ok = pg.run_hits(0, &[(0, 1.0, h)], &h2, &mut out3, None);
        assert!(ok[0], "the re-admitted expert's chain did not run");
        assert_chain_close(&out3, &want, "re-admitted expert");

        // ── phase 4: the shared ride — the pool's chain serves a shared pair's row ───────
        // the shared set is the chain's FFN segment transplanted (device_face charts, the
        // segment's silu shader, split+stage-2 down into a mapped row); its row grades
        // against the same CPU swiglu, and the chain's own hit keeps accumulating beside it
        let (shx, sg, su, sd) = expert(0x7777_0009, hidden, dff);
        let want_sh = ref_swiglu(&sg, &su, &sd, &h2, dff, hidden);
        assert!(
            pg.ensure_shared(0, &shx.gateup, &shx.down),
            "the shared set was refused"
        );
        let mut out4 = vec![0f64; hidden];
        let mut sh_row = vec![0f64; hidden];
        let ok = pg.run_hits(0, &[(0, 1.0, h)], &h2, &mut out4, Some(&mut sh_row));
        assert!(ok[0], "the chain did not run beside the shared row");
        assert_chain_close(&out4, &want, "hit beside the shared row");
        assert_chain_close(&sh_row, &want_sh, "shared ride row");

        // ── phase 5: an UNFUNDABLE configuration is a NAMED REFUSAL, never a panic ──────────
        // The device test the review's G1 asks for: a configuration the card cannot fund
        // completes (this test's rc 0) with the refusal recorded and no panic. A 1-byte
        // budget cannot fund any set, so the guard refuses before apeiron's OOM assert can
        // ever be reached, and the ride degrades to the chain's own FFN segment.
        pg.shared.remove(&0);
        pg.shared_dead.remove(&0);
        pg.shared_refusal = None;
        pg.pool = Some(Pool::new(
            1,
            2,
            price0,
            VramPoolOpts {
                budget: 1,
                floor_slots: 0,
                upload_share: 1.0,
                static_share: 0.0,
            },
        ));
        let ok = pg.ensure_shared(0, &shx.gateup, &shx.down);
        assert!(!ok, "an unfundable shared set must not ride");
        let refusal = pg
            .shared_refusal
            .as_deref()
            .expect("the refusal must be recorded (the receipt)");
        assert!(
            refusal.contains("refused by name"),
            "the refusal is not named: {refusal}"
        );
        assert!(pg.shared_dead.contains(&0), "the ride must be marked dead");

        // ── phase 6: a set is donated only to its OWN shape ────────────────────────────────
        // (the old cross-shape case was removed with the whole-set reuse; this is its
        // replacement.) A Q8 set waits on the free list; a Q4 expert of the same shape
        // dimensions allocates a DIFFERENT chart, so it must not consume it.
        pg.pool = Some(Pool::new(
            1,
            2,
            price0,
            VramPoolOpts {
                budget: 1 << 30,
                floor_slots: 0,
                upload_share: 1.0,
                static_share: 0.0,
            },
        ));
        pg.pool.as_mut().unwrap().release(0, 0);
        pg.release_buf(0, 0);
        let q8_shape = pg.free.last().expect("a freed set").shape;
        let (exq4, ..) = expert_carrier(0x4444_0010, hidden, dff, Carrier::Q4);
        pg.admit_expert(0, 0, &exq4);
        assert!(
            pg.free.iter().any(|f| f.shape == q8_shape),
            "a different shape donated the Q8 set"
        );
        let q4_price = pg
            .bufs
            .get(&pg.key_of(0, 0))
            .expect("the Q4 expert admitted")
            .bytes;
        assert_ne!(
            pg.bufs.get(&pg.key_of(0, 0)).unwrap().shape,
            q8_shape,
            "the Q4 set reused the Q8 buffer set"
        );

        // ── phase 7: the FILL latch, and a refusal that evicts NOTHING ─────────────────────
        // A budget between one and two fresh sets: the first admission succeeds and latches
        // (one more set cannot fit); the next is refused before the policy moves, so the
        // resident it would have evicted keeps serving.
        let held = pg.held_bytes;
        pg.pool = Some(Pool::new(
            1,
            2,
            q4_price,
            VramPoolOpts {
                budget: held + q4_price + q4_price / 2,
                floor_slots: 0,
                upload_share: 1.0,
                static_share: 0.0,
            },
        ));
        pg.filled = false;
        let (exq4b, ..) = expert_carrier(0x5555_0011, hidden, dff, Carrier::Q4);
        pg.admit_expert(0, 1, &exq4b);
        assert!(
            pg.pool.as_ref().unwrap().lookup(0, 1).is_some(),
            "the fresh set that fits admitted"
        );
        assert!(pg.filled, "the FILL latch did not set at the cap");
        let ev_before = pg.pool.as_ref().unwrap().totals().evictions;
        pg.filled = false; // to observe the REFUSAL setting it, not the admission
        let (exq4c, ..) = expert_carrier(0x6666_0012, hidden, dff, Carrier::Q4);
        pg.admit_expert(0, 2, &exq4c);
        assert!(pg.filled, "the refusal did not latch FILL");
        assert!(
            pg.pool.as_ref().unwrap().lookup(0, 1).is_some(),
            "the refused admission evicted a resident"
        );
        assert_eq!(
            pg.pool.as_ref().unwrap().totals().evictions,
            ev_before,
            "the refused admission evicted"
        );
        assert!(pg.budget_refusal_printed, "the refusal is not recorded");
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

    /// A whole expert whose down projection is a NATIVE Q6_K face (the file's own 210-byte
    /// blocks) and whose gate/up ride the Q8 chart — the Qwen4-35B-UD shape the pool refused
    /// about 63 % of ("native type 14 has no exact per-32 GPU chart"). Codes, scales and the
    /// f16 block scale are all random; `pack_q6k_block` lays them out per `dequant_q6_k_block`.
    fn q6k_down_expert(seed: u64, hidden: usize, dff: usize) -> ExpertW {
        let mut rng = Xs(seed);
        let gate: Vec<f32> = (0..dff * hidden).map(|_| rng.f32()).collect();
        let up: Vec<f32> = (0..dff * hidden).map(|_| rng.f32()).collect();
        ExpertW {
            // mirror=true: the f32 rows stay as the CPU face `cpu_expert_swiglu` serves
            gateup: pack_proj_f32(Carrier::Q8, &[&gate, &up], hidden, true),
            down: q6k_face((rng.next() >> 8) | 1, hidden, dff),
        }
    }

    /// A native Q6_K Proj: `rows` random 210-byte blocks (one 256-weight super-block each),
    /// `m` rows of `k = 256·blocks` weights, with the loader's CPU mirror (the dequantized
    /// rows `cpu_expert_swiglu` serves) beside them.
    fn q6k_face(seed: u64, m: usize, k: usize) -> crate::serve::model::Proj {
        let blocks = k / 256;
        let mut rng = Xs(seed);
        let mut rown = Vec::with_capacity(m * blocks * 210);
        for _ in 0..m * blocks {
            let q: Vec<u8> = (0..256).map(|_| (rng.next() >> 56) as u8 % 64).collect();
            let scales: Vec<i8> = (0..16)
                .map(|_| ((rng.next() >> 56) as u8 % 120) as i8 - 60)
                .collect();
            let d = 0.03125 * (1.0 + ((rng.next() >> 56) as u8 % 32) as f64);
            rown.extend_from_slice(&crate::serve::gpu_q6::pack_q6k_block(
                q.as_slice().try_into().expect("256 codes"),
                scales.as_slice().try_into().expect("16 scales"),
                d as f32,
            ));
        }
        let mut cpu = Vec::with_capacity(m * k);
        for blk in rown.chunks_exact(210) {
            let mut out = [0f32; 256];
            crate::serve::gguf::dequant_q6_k_block(blk, &mut out);
            cpu.extend_from_slice(&out);
        }
        crate::serve::model::native_face_proj(
            "vram-pool q6 fixture",
            crate::serve::gguf::GGML_TYPE_Q6_K,
            rown,
            m,
            k,
            true,
            &cpu,
        )
        .expect("the Q6_K face builds")
    }

    /// **THE Q6_K DEVICE TEST AND THE ONE-READ GATHER** — needs a Vulkan device
    /// (`cargo test --release -p peregrine --lib --features gpu -- --ignored
    /// vram_pool_q6k_device_chain_and_gather_readback`); the build box has none, so it
    /// executes only the skip there. ONE test on ONE PoolGpu for the teardown reason the main
    /// test states — run it and the main test in separate cargo invocations.
    ///
    /// Grading: [`assert_chain_close`]'s tolerance — worst |dev| ≤ 5 % of the row scale, the
    /// tolerance the existing device chain test grades the Q8_0 chart's chain at (its
    /// measured noise floor: int8 activation codes ±1 at rounding boundaries against a random
    /// fixture's row scale). Q6_K rides the SAME int8 activation quantisation, so the same
    /// bar applies; the weight side is exact (the chart carries the file's own f16 `d` and
    /// int8 per-16 scales, multiplied in f32 — see [`crate::serve::gpu_q6`]).
    ///
    /// 1. the Qwen4-35B shape (Q8 gate/up, native Q6_K down — the old refusal's shape)
    ///    converts, prices, admits and runs the chain to the CPU kernel's answer;
    /// 2. a Q6_K GATEUP expert runs too (the contiguous window the chain fills beside the
    ///    shared one);
    /// 3. the batched readback returns the per-hit path's values EXACTLY: a two-hit chain
    ///    folds `w0·r0 + w1·r1` in the same order two single-hit chains folded separately
    ///    and summed, so f64 bit-equality is the bar, not a tolerance;
    /// 4. a MIXED layer — the Q6_K gateup and the Q8 gateup side by side — hits both
    ///    activation word orders and still lands on the CPU mixture.
    #[ignore = "needs a Vulkan device (desktop); the build box skips"]
    #[test]
    fn vram_pool_q6k_device_chain_and_gather_readback() {
        let (hidden, dff) = (256usize, 256usize);
        let Some(mut pg) = PoolGpu::open_shaped(hidden, dff, 1, 4).ok() else {
            eprintln!("vram-pool q6 test: no Vulkan device — skipping");
            return;
        };
        let h2: Vec<f64> = {
            let mut rng = Xs(0xABCD_0006);
            (0..hidden).map(|_| rng.f32() as f64).collect()
        };
        pg.pool = Some(Pool::new(
            1,
            4,
            1 << 20,
            VramPoolOpts {
                budget: 1 << 30,
                floor_slots: 0,
                upload_share: 1.0,
                static_share: 0.0,
            },
        ));

        // ── phase 1: the Qwen4 shape — Q8 gate/up, native Q6_K down ─────────────────────
        let ex = q6k_down_expert(0x6001_0002, hidden, dff);
        let conv = host_expert_charts(&ex).expect("the Q6_K down converts, no refusal");
        assert!(conv.dn_q6, "the down projection must ride the per-16 chart");
        assert!(!conv.gu_q6);
        let want = cpu_expert_swiglu(&ex.gateup, &ex.down, &h2, dff);
        pg.admit_expert(0, 0, &ex);
        let h = pg
            .pool
            .as_ref()
            .and_then(|p| p.lookup(0, 0))
            .expect("the Qwen4-shaped expert admitted");
        let mut out = vec![0f64; hidden];
        let ok = pg.run_hits(0, &[(0, 1.0, h)], &h2, &mut out, None);
        assert!(ok[0], "the Q6_K chain did not run");
        assert_chain_close(&out, &want, "the Qwen4 shape: Q8 gate/up, native Q6_K down");

        // ── phase 2: a Q6_K GATEUP expert — the contiguous activation window ────────────
        let dn8: Vec<f32> = {
            let mut rng = Xs(0x6001_0005);
            (0..hidden * dff).map(|_| rng.f32()).collect()
        };
        let ex2 = ExpertW {
            gateup: q6k_face(0x6001_0004, 2 * dff, hidden),
            // mirror=true: the CPU face the reference in phase 2/4 serves
            down: pack_proj_f32(Carrier::Q8, &[&dn8], dff, true),
        };
        let conv2 = host_expert_charts(&ex2).expect("the Q6_K gateup converts");
        assert!(conv2.gu_q6 && !conv2.dn_q6);
        let want2 = cpu_expert_swiglu(&ex2.gateup, &ex2.down, &h2, dff);
        pg.admit_expert(0, 1, &ex2);
        let h2h = pg
            .pool
            .as_ref()
            .and_then(|p| p.lookup(0, 1))
            .expect("the Q6_K gateup expert admitted");
        let mut out2 = vec![0f64; hidden];
        let ok = pg.run_hits(0, &[(1, 1.0, h2h)], &h2, &mut out2, None);
        assert!(ok[0], "the Q6_K gateup chain did not run");
        assert_chain_close(&out2, &want2, "the Q6_K gateup chain");

        // ── phase 3: the batched readback returns the per-hit values EXACTLY ────────────
        let (exa, ga, ua, da) = expert(0x1111_0008, hidden, dff);
        let (exb, gb, ub, db) = expert(0x2222_0009, hidden, dff);
        pg.admit_expert(0, 2, &exa);
        pg.admit_expert(0, 3, &exb);
        let ha = pg
            .pool
            .as_ref()
            .and_then(|p| p.lookup(0, 2))
            .expect("e2 resident");
        let hb = pg
            .pool
            .as_ref()
            .and_then(|p| p.lookup(0, 3))
            .expect("e3 resident");
        let mut solo_a = vec![0f64; hidden];
        let mut solo_b = vec![0f64; hidden];
        assert!(pg.run_hits(0, &[(2, 0.3, ha)], &h2, &mut solo_a, None)[0]);
        assert!(pg.run_hits(0, &[(3, 0.7, hb)], &h2, &mut solo_b, None)[0]);
        let mut per_hit = vec![0f64; hidden];
        for (p, s) in per_hit.iter_mut().zip(&solo_a) {
            *p += s;
        }
        for (p, s) in per_hit.iter_mut().zip(&solo_b) {
            *p += s;
        }
        let mut batched = vec![0f64; hidden];
        let oks = pg.run_hits(0, &[(2, 0.3, ha), (3, 0.7, hb)], &h2, &mut batched, None);
        assert!(oks[0] && oks[1], "the two-hit chain did not run");
        assert_eq!(
            batched, per_hit,
            "the gathered two-hit chain must fold exactly what the per-hit chains folded"
        );
        let _ = (ga, ua, da, gb, ub, db);

        // ── phase 4: the MIXED layer — Q6_K gateup beside a Q8 gateup ───────────────────
        let mut full_a = vec![0f64; hidden];
        assert!(pg.run_hits(0, &[(2, 1.0, ha)], &h2, &mut full_a, None)[0]);
        let mut mixed = vec![0f64; hidden];
        let oks = pg.run_hits(0, &[(1, 0.4, h2h), (2, 0.6, ha)], &h2, &mut mixed, None);
        assert!(oks[0] && oks[1], "the mixed chain did not run");
        let want_mixed: Vec<f64> = want2
            .iter()
            .zip(&full_a)
            .map(|(a, b)| 0.4 * a + 0.6 * b)
            .collect();
        assert_chain_close(&mixed, &want_mixed, "mixed Q6_K + Q8 layer");
    }

    /// **THE PER-LAYER CHAIN, TIMED: per-hit submits against ONE chain and ONE gather** —
    /// needs a Vulkan device; run it alone with `--ignored vram_pool_chain_timing
    /// --nocapture` (see the q6 test's one-context note). Shapes are the 35B's routed FFN:
    /// hidden 5120, dff 1536, eight hits a layer. The per-hit arm reconstructs the OLD
    /// shape — a submit-and-drain per expert — by calling the chain once per hit; the
    /// batched arm is the new chain: one submit, one gather, one host walk. The printed
    /// µs/layer pair is the before/after the brief asks for.
    #[ignore = "needs a Vulkan device (desktop); prints with --nocapture"]
    #[test]
    fn vram_pool_chain_timing_per_hit_vs_batched() {
        let (hidden, dff) = (5120usize, 1536usize);
        let Some(mut pg) = PoolGpu::open_shaped(hidden, dff, 1, 8).ok() else {
            eprintln!("vram-pool timing test: no Vulkan device — skipping");
            return;
        };
        let h2: Vec<f64> = {
            let mut rng = Xs(0x7E17_0001);
            (0..hidden).map(|_| rng.f32() as f64).collect()
        };
        pg.pool = Some(Pool::new(
            1,
            8,
            1 << 22,
            VramPoolOpts {
                budget: 4 << 30,
                floor_slots: 0,
                upload_share: 1.0,
                static_share: 0.0,
            },
        ));
        let mut hs = Vec::with_capacity(8);
        for i in 0..8u64 {
            let gate: Vec<f32> = {
                let mut rng = Xs(0xBEEF_0000 + i);
                (0..dff * hidden).map(|_| rng.f32()).collect()
            };
            let up: Vec<f32> = {
                let mut rng = Xs(0xF00D_0000 + i);
                (0..dff * hidden).map(|_| rng.f32()).collect()
            };
            let dn: Vec<f32> = {
                let mut rng = Xs(0xD00D_0000 + i);
                (0..hidden * dff).map(|_| rng.f32()).collect()
            };
            let ex = ExpertW {
                gateup: pack_proj_f32(Carrier::Q8, &[&gate, &up], hidden, false),
                down: pack_proj_f32(Carrier::Q8, &[&dn], dff, false),
            };
            pg.admit_expert(0, i as usize, &ex);
            hs.push(
                pg.pool
                    .as_ref()
                    .and_then(|p| p.lookup(0, i as usize))
                    .unwrap_or_else(|| panic!("expert {i} admitted")),
            );
        }
        let hits: Vec<(usize, f64, PoolHandle)> =
            hs.iter().enumerate().map(|(i, h)| (i, 0.125, *h)).collect();
        let mut out = vec![0f64; hidden];
        let chain_len = |ok: &[bool]| assert!(ok.iter().all(|&o| o), "a hit missed the chain");
        // warmup: the pipelines compile, the free list settles
        for (k, h) in hs.iter().enumerate() {
            chain_len(&pg.run_hits(0, &[(k, 0.125, *h)], &h2, &mut out, None));
        }
        chain_len(&pg.run_hits(0, &hits, &h2, &mut out, None));
        const REPS: usize = 20;
        let t0 = std::time::Instant::now();
        for _ in 0..REPS {
            for (k, h) in hs.iter().enumerate() {
                let ok = pg.run_hits(0, &[(k, 0.125, *h)], &h2, &mut out, None);
                chain_len(&ok);
            }
        }
        let per_hit = t0.elapsed().as_secs_f64() * 1e6 / REPS as f64;
        let t0 = std::time::Instant::now();
        for _ in 0..REPS {
            let ok = pg.run_hits(0, &hits, &h2, &mut out, None);
            chain_len(&ok);
        }
        let batched = t0.elapsed().as_secs_f64() * 1e6 / REPS as f64;
        println!(
            "[vram-pool] chain timing (hidden {hidden}, dff {dff}, 8 hits): per-hit \
             {per_hit:.0} µs/layer · batched+gather {batched:.0} µs/layer · {:.2}x",
            per_hit / batched
        );
    }

    /// **THE PLACEMENT'S DEVICE ROWS ARE THE SAME EXPERTS' DEVICE ROWS, BIT FOR BIT** — the
    /// fixture's experts reach the device buffers through TWO homes: the profiled static
    /// placement (tier-2 slab fetch → converted → uploaded) and the tier-1 resident slot of
    /// an untiered load (resident weights → converted → uploaded). The same experts' weights,
    /// another home: `run_hits` answers identical f64 rows. (The full-step logits proof is
    /// the fixture receipt's 49-step hash; in-process the pool gate is a read-once cell the
    /// gate test arms `false`, so this test drives `PoolGpu` directly.) Skips without a
    /// Vulkan device or the fixture. Sorted LAST (after the seam test): it arms the profile
    /// table's one-shot and sets process env, cleaned at the end.
    #[cfg(all(test, feature = "gpu"))]
    #[test]
    fn vram_pool_zz_static_placement_rows_match_the_resident_home_bit_for_bit() {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _gate = LOCK.lock().unwrap();
        // this test arms the profiled placement's dials, and the memoized tally table would
        // otherwise answer every later ask of the process (the tier plan's exclusion and the
        // pool tests' own placements): start clean, and clean up on every way out
        crate::serve::pool_profile_table_reset();
        if unsafe { nous::gpu::Vk::load() }.is_err() {
            eprintln!("vram-pool placement test: no Vulkan device — skipping");
            crate::serve::pool_profile_table_reset();
            return;
        }
        let dir = std::env::var("PEREGRINE_GGUF_FIXTURES")
            .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models/fixtures".into());
        let path = std::path::PathBuf::from(dir).join("tiny-qwen4-00001-of-00002.gguf");
        if !path.exists() {
            eprintln!("vram-pool placement test: fixture absent — skipping");
            return;
        }
        use nous::gpu::simt::Carrier;
        // THE TIERED LOAD: every expert OnDisk (1-byte tier budget, tier 0 off) — the home
        // the placement fetches from
        std::env::set_var("SERVEFOLD_MOE_TIERS", "1");
        std::env::set_var("SERVEFOLD_MOE_TIER0_BYTES", "0");
        let m = crate::serve::model::load_model_qwen4exp_gguf(
            path.to_str().unwrap(),
            Carrier::Q4,
            false,
        );
        std::env::remove_var("SERVEFOLD_MOE_TIERS");
        std::env::remove_var("SERVEFOLD_MOE_TIER0_BYTES");
        let (layers, nexp) = (m.cfg.layers, m.cfg.n_experts);
        let (hidden, dff) = (m.cfg.hidden, m.cfg.moe_dff);
        let ebytes = m.layers[0]
            .tiers
            .as_ref()
            .expect("the tier gate builds tables")
            .bytes[0];
        // THE TALLY the test writes: every expert used, rank = id order (expert 0 hottest)
        let mut tally = format!("{layers} {nexp}\n");
        for l in 0..layers {
            for e in 0..nexp {
                tally.push_str(&format!("{l} {e} {}\n", (nexp - e) * 10));
            }
        }
        let tally_path = std::env::temp_dir().join("vram-pool-zz-static-tally.txt");
        std::fs::write(&tally_path, &tally).expect("the tally writes");
        // THE PLACEMENT DIALS — the profile table's one-shot reads them HERE (its first
        // access in this process), so the test's env wins
        std::env::set_var("SERVEFOLD_VRAM_POOL", "1");
        std::env::set_var("SERVEFOLD_VRAM_POOL_PROFILE", &tally_path);
        // the static per-layer share must fit EVERY expert: 0.9 · budget / layers with budget
        // = 4 · ebytes · layers · nexp leaves 3.6 ebytes of room per expert
        let budget = 4 * ebytes * layers as u64 * nexp as u64;
        let mut pg = match PoolGpu::open_shaped(hidden, dff, layers, nexp) {
            Ok(pg) => pg,
            Err(_) => {
                eprintln!("vram-pool placement test: no usable device — skipping");
                std::env::remove_var("SERVEFOLD_VRAM_POOL");
                std::env::remove_var("SERVEFOLD_VRAM_POOL_PROFILE");
                crate::serve::pool_profile_table_reset();
                let _ = std::fs::remove_file(&tally_path);
                return;
            }
        };
        pg.pool = Some(Pool::new(
            layers,
            nexp,
            ebytes,
            VramPoolOpts {
                budget,
                floor_slots: 0,
                upload_share: 1.0,
                static_share: 0.9,
            },
        ));
        pg.place_static(0, &m.layers[0]);
        let static_count = pg.pool.as_ref().map(|p| p.static_count_of(0)).unwrap_or(0);
        assert_eq!(
            static_count, nexp,
            "every expert of layer 0 must place (budget {budget}, ebytes {ebytes})"
        );
        let h2: Vec<f64> = (0..hidden)
            .map(|i| ((i * 7) % 13) as f64 / 13.0 - 0.5)
            .collect();
        let mut out_static = vec![0f64; hidden];
        let sel: Vec<(usize, f64, PoolHandle)> = (0..nexp)
            .map(|e| {
                (
                    e,
                    1.0 / nexp as f64,
                    pg.pool
                        .as_ref()
                        .and_then(|p| p.lookup(0, e))
                        .expect("placed above"),
                )
            })
            .collect();
        let ok = pg.run_hits(0, &sel, &h2, &mut out_static, None);
        assert!(ok.iter().all(|&o| o), "the static chain did not run");

        // THE RESIDENT HOME: an untiered load, the same experts admitted dynamically
        let m_res = crate::serve::model::load_model_qwen4exp_gguf(
            path.to_str().unwrap(),
            Carrier::Q4,
            false,
        );
        pg.pool = Some(Pool::new(
            layers,
            nexp,
            ebytes,
            VramPoolOpts {
                budget: 1 << 30,
                floor_slots: 0,
                upload_share: 1.0,
                static_share: 0.0,
            },
        ));
        for e in 0..nexp {
            let ex = m_res.layers[0].experts[e]
                .resident()
                .expect("the untiered load is resident");
            pg.admit_expert(0, e, ex);
        }
        let sel_res: Vec<(usize, f64, PoolHandle)> = (0..nexp)
            .map(|e| {
                (
                    e,
                    1.0 / nexp as f64,
                    pg.pool
                        .as_ref()
                        .and_then(|p| p.lookup(0, e))
                        .expect("admitted above"),
                )
            })
            .collect();
        let mut out_resident = vec![0f64; hidden];
        let ok2 = pg.run_hits(0, &sel_res, &h2, &mut out_resident, None);
        assert!(
            ok2.iter().all(|&o| o),
            "the resident-home chain did not run"
        );
        assert_eq!(
            out_static, out_resident,
            "the placement's device rows must equal the resident-home rows bit for bit"
        );
        std::env::remove_var("SERVEFOLD_VRAM_POOL");
        std::env::remove_var("SERVEFOLD_VRAM_POOL_PROFILE");
        crate::serve::pool_profile_table_reset();
        let _ = std::fs::remove_file(&tally_path);
    }
}
