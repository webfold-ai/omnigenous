//! **The chunked prefill on the qwen4exp DEVICE chain** (Orca item 578, experiment E3a's device
//! rows): a chunk of `C` prompt rows (`1..=CHUNK_MAX`) through apeiron's batched device kernels,
//! the state carried chunk to chunk under the contract `Engine::prefill_qwen4_chunked_state` gives
//! the CPU read (the position, the PLE ring and conv history, the recurrent carry and the attention
//! KV all advanced by the call; the head for the LAST row only).
//!
//! Every kernel here is apeiron's — the basis's own builders, nothing written in this crate. What
//! the chunk changes against the per-token step is where the WEIGHT TRAFFIC goes:
//!
//! * **the delta-net layers' four projections** (qkv, z, beta, alpha; 30 of the 40 layers on the
//!   item-578 checkpoint) run as ONE `gemv_dp4a_batch_module` GEMM per projection over the C rows
//!   (the same chart the per-token gemv walks; a weight row is read once and dotted against `C`
//!   activations instead of one), then per row the chain's OWN recurrent kernels replay on the
//!   same device buffers in row order — conv+SiLU with its history, the L2 norms, the gates, the
//!   row-block delta rule on the recurrent state, the gated readout, the `out` projection and its
//!   reduce — one recorded command buffer per layer per chunk, the carry advanced C times exactly
//!   as C per-token steps would advance it;
//! * **the shared expert pair** on every layer runs the same way: the gate/up GEMM over the C rows,
//!   the quantising SwiGLU per row, the down GEMM over the C rows;
//! * **the attention layers** (10 of 40) keep their per-token segment per row in this first cut:
//!   the position enters through the chain's `params` buffer, which the host writes between
//!   submits, so the QSA indexer's key append, pooling and selection and the flash stay the
//!   committed per-row path, byte for byte;
//! * **the host seams** stay the CPU path's own functions per row, exactly as the per-token step
//!   runs them: the hyper-connection mixes and combines (`hc_mix`, `hc_combine`), the PLE module,
//!   the router, the routed experts (the VRAM pool's device chain or the reference swiglu), the
//!   shared expert's sigmoid gate. The head runs for the last row only.
//!
//! The graph per chunk width is built once, lazily, at the first chunk of that width: the
//! host-written activation windows in the batch kernel's batch-strided layout, the per-projection
//! output buffers, the mapped readbacks, and the recorded command buffers. The placement per stage
//! is printed on the `[chunk]` line: what ran on the device, what on the host components.
#![allow(clippy::too_many_arguments)]

use super::gpu::GpuDecode;
use super::gpu::Node;
use super::gpu::Qwen4Chain;
use super::gpu::Qwen4Host;
use super::gpu::Step;
use super::model as sm;
use apeiron::gpu::nn::deltanet_conv_silu_fold_bytes;
use apeiron::gpu::nn::deltanet_gate_norm_fold_bytes;
use apeiron::gpu::nn::deltanet_gk_fold_bytes;
use apeiron::gpu::nn::deltanet_l2_heads_bytes;
use apeiron::gpu::nn::deltanet_rule_rb_bytes;
use apeiron::gpu::nn::deltanet_rule_row_blocks;
use apeiron::gpu::nn::silu_mul_q_fold_bytes;
use apeiron::gpu::nn::ActQ;
use apeiron::gpu::simt::gemv_bytes as spv_gemv_bytes;
use apeiron::gpu::simt::gemv_dp4a_batch_bytes;
use apeiron::gpu::simt::Carrier;
use apeiron::gpu::vulkan::*;
use sm::cpu_expert_swiglu;
use sm::cpu_matvec;
use sm::hc_combine;
use sm::hc_mix;
use sm::ple_row_ids;
use sm::ple_step;
use sm::route_prefetch_issue;
use sm::route_topk;
use sm::routed_expert_weights;
use sm::Model;

/// The graph for one chunk width (Orca item 578). Handles are never destroyed — the chain's own
/// convention — and the recorded command buffers outlive every submit.
#[allow(
    dead_code,
    reason = "the handles back the recorded command buffers: each one is bound into a descriptor set at record time and must outlive it"
)]
pub(crate) struct ChunkGraph {
    /// the width
    pub c: usize,
    /// the padded row count (a multiple of the batch tile): rows `c..cpad` hold zero activations
    cpad: usize,
    /// host-visible activation chart: `C · hidden/4` words, `C · hidden/32` sums and scales
    w: (Handle, *mut u32),
    xs: (Handle, *mut f32),
    sx: (Handle, *mut f32),
    /// the down GEMM's chart (device-written by the SwiGLU's copies): `C · sdff` rows
    w2: Handle,
    xs2: Handle,
    sx2: Handle,
    /// the projections' batched outputs
    o_qkv: Handle,
    o_z: Handle,
    o_b: Handle,
    o_a: Handle,
    o_gu: Handle,
    o_dsh: Handle,
    /// the reduce's ones window (the dial's segment reduce)
    _ones_md: Handle,
    /// the dial's partial planes (`PREFILL_MATCH_DECODE`): kept alive with the graph
    _parts: Vec<Handle>,
    /// the readbacks: `C · hidden` mixer rows and `C · hidden` shared rows
    rb_o: (Handle, *mut f32),
    rb_d: (Handle, *mut f32),
    /// one command buffer per delta-net layer, one per layer with a shared pair
    dn_cb: Vec<Option<CommandBuffer>>,
    ffn_cb: Vec<Option<CommandBuffer>>,
    /// the recorded nodes' pipelines and sets (kept alive)
    _keep: Vec<Step>,
}

/// The batch tile a projection of `m × k` rows takes: the dense stack's own tile rule
/// (`prefill_tile`), 8 or 32 — NEVER bounded by the width. The kernel pads its batch to the tile
/// (`cpad`), so a narrow chunk dispatches one tile over mostly zero rows. The first cut clamped
/// the tile to the width, which built batch kernels at tiles 1..7 that no prefill in this tree
/// ever dispatches, and the process died on a driver thread (a SIGSEGV anywhere in the host code
/// after the build) at widths 3, 4, 6 and 14 — never at a width that took the standard tile.
fn bt_for(m: u32, k: u32, cr: Carrier, _c: usize) -> u32 {
    let (bt, _rt) = super::gpu::prefill_tile(m, k, cr, super::gpu::local_wg());
    bt.max(1)
}

/// `PREFILL_MATCH_DECODE=1` (or `SERVEFOLD_PREFILL_MATCH_DECODE=1`, the chain's spelling — apeiron
/// PR 85's dial, read by its prefill stack the same way): the chunk's batch GEMMs take the decode
/// gemv's k windows and its f32 fold, so the chunked prefill is BIT-IDENTICAL to the per-token
/// step for one projection — at apeiron's measured cost (3.3–10.9× on the 0.5B's shapes). The dial
/// is read once per process.
fn match_decode() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        ["PREFILL_MATCH_DECODE", "SERVEFOLD_PREFILL_MATCH_DECODE"]
            .iter()
            .any(|k| {
                std::env::var(k)
                    .map(|v| v != "0" && !v.is_empty())
                    .unwrap_or(false)
            })
    })
}

/// One batch GEMM of the chunk graph: the step, its z dispatch (the k windows under the dial, 1
/// otherwise) and, under the dial with more than one window, the f32 reduce over the partial
/// planes that follows it — the two steps apeiron's prefill stack records for the same dial.
struct BatchGemm {
    gemm: Step,
    gz: u32,
    reduce: Option<Step>,
    /// the partial plane and the ones vector the reduce reads: kept alive with the graph
    _keep: Vec<Handle>,
}

/// Record a batch GEMM (and its reduce): the chain's own step record with a z dispatch.
///
/// # Safety
/// As `rec_step`: the command buffer is recording.
unsafe fn rec_batch(vk: &Vk, cb: CommandBuffer, bg: &BatchGemm) {
    (vk.bind_pipe)(cb, PIPELINE_BIND_POINT_COMPUTE, bg.gemm.pipe);
    (vk.bind_sets)(
        cb,
        PIPELINE_BIND_POINT_COMPUTE,
        bg.gemm.layout,
        0,
        1,
        &bg.gemm.dset,
        0,
        std::ptr::null(),
    );
    (vk.dispatch)(cb, bg.gemm.groups.0, bg.gemm.groups.1, bg.gz);
    super::gpu::step_barrier(vk, cb);
    if let Some(r) = &bg.reduce {
        super::gpu::rec_step(vk, cb, r);
    }
}

/// The batch GEMM `OUT[i·m + r] = Σ_k W[r,k]·X[i,k]` over the graph's padded rows, on the dense
/// prefill's tile, under the dial if it is on (`s = segs(m, k/32)` k windows and the f32 reduce
/// into `out`; the partial plane `s·cpad·m` f32 is the graph's to keep).
#[allow(clippy::too_many_arguments)]
unsafe fn batch_gemm(
    vk: &Vk,
    gcx: &super::gpu::GpuCtx<'_>,
    lw: u32,
    cpad: usize,
    ones: Handle,
    m: u32,
    k: u32,
    cr: Carrier,
    bufs: [Handle; 6],
    name: &'static str,
) -> BatchGemm {
    let (bt, rt) = super::gpu::prefill_tile(m, k, cr, super::gpu::local_wg());
    let (bt, rt) = (bt.max(1), rt.max(1));
    let s = if match_decode() {
        super::gpu::segs(m, k / 32)
    } else {
        1
    };
    if s > 1 {
        let part = dev_buf(vk, s as usize * cpad * m as usize, "batch partial plane");
        let gemm = step(
            gcx,
            &apeiron::gpu::simt::gemv_dp4a_batch_rt_seg_bytes(m, k, lw, cr, bt, rt, s, cpad as u32),
            &[bufs[0], bufs[1], part, bufs[3], bufs[4], bufs[5]],
            m.div_ceil(lw * rt),
            (cpad / bt as usize) as u32,
            name,
        );
        let reduce = step(
            gcx,
            &spv_gemv_bytes(m * cpad as u32, s, lw, 1, Carrier::F32),
            &[part, ones, bufs[2]],
            (m * cpad as u32).div_ceil(lw),
            1,
            "chunk_batch_seg_reduce",
        );
        BatchGemm {
            gemm,
            gz: s,
            reduce: Some(reduce),
            _keep: vec![part],
        }
    } else {
        let gemm = step(
            gcx,
            &gemv_dp4a_batch_bytes(m, k, lw, cr, bt),
            &bufs,
            m.div_ceil(lw),
            (cpad / bt as usize) as u32,
            name,
        );
        BatchGemm {
            gemm,
            gz: 1,
            reduce: None,
            _keep: Vec::new(),
        }
    }
}

/// A device-local buffer of `n` f32 (STORAGE | TRANSFER src/dst).
unsafe fn dev_buf(vk: &Vk, n: usize, what: &str) -> Handle {
    vk.buffer(
        (n as u64) * 4,
        BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST,
        MEMORY_DEVICE_LOCAL,
    )
    .unwrap_or_else(|| panic!("gpu(qwen4 chunk): {what} buffer refused"))
    .0
}

/// A host-visible, coherent, device-readable buffer of `bytes` bytes: `(handle, mapped pointer)`.
unsafe fn mapped_window(vk: &Vk, bytes: usize, what: &str) -> (Handle, *mut u8) {
    let (buf, mem) = vk
        .buffer(
            bytes.max(4) as u64,
            BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
        .unwrap_or_else(|| panic!("gpu(qwen4 chunk): {what} window refused"));
    (buf, vk.map(mem).cast::<u8>())
}

/// A host-visible readback buffer of `n` f32.
unsafe fn mapped_readback(vk: &Vk, n: usize, what: &str) -> (Handle, *mut f32) {
    let (buf, mem) = vk
        .buffer(
            (n as u64) * 4,
            BUFFER_USAGE_TRANSFER_DST,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
        .unwrap_or_else(|| panic!("gpu(qwen4 chunk): {what} readback refused"));
    (buf, vk.map(mem).cast::<f32>())
}

/// A recorded pipeline step over `bufs` (the chain's own binding audit applies at record time).
unsafe fn step(
    g: &super::gpu::GpuCtx<'_>,
    spv: &[u8],
    bufs: &[Handle],
    gx: u32,
    gy: u32,
    name: &'static str,
) -> Step {
    super::gpu::make_step_named(g, spv, bufs, gx, gy, name)
}

/// A `Node::Step` copy of a step (the node lists are forgotten into the command buffers; the
/// original `Step` stays in the graph's keep list).
fn node_of(s: &Step) -> Node {
    Node::Step(Step {
        pipe: s.pipe,
        layout: s.layout,
        dset: s.dset,
        groups: s.groups,
        name: s.name,
        bytes: 0,
        bufs: s.bufs,
        decls: s.decls,
    })
}

/// Record a device-to-device copy of `n` f32 from `src + src_off` to `dst + dst_off`.
unsafe fn copy_f32(
    vk: &Vk,
    cb: CommandBuffer,
    src: Handle,
    src_off: usize,
    dst: Handle,
    dst_off: usize,
    n: usize,
) {
    let r = BufferCopy {
        src_offset: (src_off * 4) as u64,
        dst_offset: (dst_off * 4) as u64,
        size: (n * 4) as u64,
    };
    (vk.copy_buffer)(cb, src, dst, 1, &r);
}

/// Record a byte-granular copy (the SwiGLU's quantised row into the down GEMM's chart).
unsafe fn copy_bytes(
    vk: &Vk,
    cb: CommandBuffer,
    src: Handle,
    dst: Handle,
    dst_off: u64,
    size: u64,
) {
    let r = BufferCopy {
        src_offset: 0,
        dst_offset: dst_off,
        size,
    };
    (vk.copy_buffer)(cb, src, dst, 1, &r);
}

unsafe fn compute_to_transfer(vk: &Vk, cb: CommandBuffer) {
    vk.barrier(
        cb,
        STAGE_COMPUTE,
        STAGE_TRANSFER,
        ACCESS_SHADER_WRITE,
        ACCESS_TRANSFER_READ,
    );
}

unsafe fn transfer_to_compute(vk: &Vk, cb: CommandBuffer) {
    vk.barrier(
        cb,
        STAGE_TRANSFER,
        STAGE_COMPUTE,
        ACCESS_TRANSFER_WRITE,
        ACCESS_SHADER_READ,
    );
}

unsafe fn transfer_to_host(vk: &Vk, cb: CommandBuffer) {
    vk.barrier(
        cb,
        STAGE_TRANSFER,
        STAGE_HOST,
        ACCESS_TRANSFER_WRITE,
        ACCESS_HOST_READ,
    );
}

/// Build the chunk graph for width `c` over the chain's retained faces (Orca item 578).
///
/// # Safety
/// Vulkan buffer, memory, pipeline and command-buffer creation on `vk`.
pub(crate) unsafe fn build_chunk_graph(g: &GpuDecode, m: &Model, c: usize) -> Box<ChunkGraph> {
    let tracing = trace();
    let milestone = |what: &str| {
        if tracing {
            eprintln!("[trace] build width {c}: {what}");
        }
    };
    milestone("start");
    let vk = &g.vk;
    let ch = g.q4.as_ref().expect("the qwen4 device chain");
    let hidden = m.cfg.hidden as u32;
    let hidden_n = m.cfg.hidden;
    let dnc = m.cfg.dn.as_ref();
    let cd = dnc.map_or(0, |d| d.conv_dim());
    let vd = dnc.map_or(0, |d| d.value_dim());
    let hv = dnc.map_or(0, |d| d.n_v_heads);
    let sdff = ch
        .sh_dev
        .iter()
        .flatten()
        .map(|s| s.sdff as usize)
        .max()
        .unwrap_or(0);
    let bt_max = ch
        .dn_dev
        .iter()
        .flatten()
        .map(|d| bt_for(cd as u32, hidden, d.qkv_cr, c))
        .max()
        .unwrap_or(1) as usize;
    // EVERY batch pads its rows to a multiple of ITS tile, and the tiles differ per GEMM (a chart
    // over 32 MB takes 32 columns, a smaller one 8; a width under the tile takes the width) — so
    // the buffers are sized for the largest row count any tile can pad `c` to: the next multiple
    // of the largest tile, and each GEMM dispatches `cpad / bt` tiles (rows beyond the last tile
    // are zero rows nobody reads). Sizing by the delta-net tile alone put a 14-row chunk's
    // 16-row gate/up GEMM two rows past its buffer.
    let cpad = (c.div_ceil(8) * 8).max(c.div_ceil(bt_max) * bt_max);
    assert!(
        cpad.is_multiple_of(bt_max) && cpad.is_multiple_of(8),
        "cpad {cpad} must be a multiple of every tile ({bt_max}, 8)"
    );
    // the activation windows sized by the largest row count any tile pads to
    let w = mapped_window(vk, cpad * (hidden_n / 4) * 4, "activation words");
    let xs = mapped_window(vk, cpad * (hidden_n / 32) * 4, "activation sums");
    let sx = mapped_window(vk, cpad * (hidden_n / 32) * 4, "activation scales");
    std::ptr::write_bytes(w.1, 0, cpad * (hidden_n / 4) * 4);
    std::ptr::write_bytes(xs.1, 0, cpad * (hidden_n / 32) * 4);
    std::ptr::write_bytes(sx.1, 0, cpad * (hidden_n / 32) * 4);
    let sdff_max = sdff.max(32);
    let w2 = dev_buf(vk, cpad * (sdff_max / 4), "down words");
    let xs2 = dev_buf(vk, cpad * (sdff_max / 32), "down sums");
    let sx2 = dev_buf(vk, cpad * (sdff_max / 32), "down scales");
    let o_qkv = dev_buf(vk, cpad * cd, "qkv out");
    let o_z = dev_buf(vk, cpad * vd, "z out");
    let o_b = dev_buf(vk, cpad * hv, "beta out");
    let o_a = dev_buf(vk, cpad * hv, "alpha out");
    let o_gu = dev_buf(vk, cpad * 2 * sdff_max, "gateup out");
    let o_dsh = dev_buf(vk, cpad * hidden_n, "shared down out");
    // the ones vector the dial's segment reduce reads (f32 1.0s; the most windows a projection
    // of this chain takes is 64), written through the coherent mapping — no staging here
    let ones_w = mapped_window(vk, 256 * 4, "reduce ones");
    for i in 0..256 {
        (ones_w.1 as *mut f32).add(i).write(1.0);
    }
    let ones_md = ones_w.0;
    let rb_o = mapped_readback(vk, c * hidden_n, "mixer rows");
    let rb_d = mapped_readback(vk, c * hidden_n, "shared rows");
    // an upload-free context: the graph records against the device directly
    let gcx = super::gpu::GpuCtx {
        vk,
        stage_buf: 0,
        stage_ptr: std::ptr::null_mut(),
        alloc: std::cell::Cell::new(0),
        charts: std::cell::Cell::new(0),
        tl_taken: std::cell::Cell::new(0),
        disk_bytes: std::cell::Cell::new(0),
        // the serving chain: every allocation of this graph publishes its live level
        publish_level: true,
    };
    let lw = super::gpu::local_wg();
    let sc = &ch.scratch;
    let mut keep: Vec<Step> = Vec::new();
    // the dial's partial planes, alive with the graph
    let mut parts: Vec<Handle> = Vec::new();
    milestone("buffers allocated");
    let mut dn_cb: Vec<Option<CommandBuffer>> = Vec::with_capacity(m.layers.len());
    let mut ffn_cb: Vec<Option<CommandBuffer>> = Vec::with_capacity(m.layers.len());
    for li in 0..m.layers.len() {
        // ── the delta-net layers: four batched projections, then the per-row recurrent tail ──
        if let (Some(d), Some(dc)) = (ch.dn_dev[li].as_ref(), dnc) {
            let (hdv, hk, hvu) = (dc.head_dim as u32, dc.n_k_heads as u32, dc.n_v_heads as u32);
            let kd = dc.key_dim();
            let cdd = dc.conv_dim();
            let mut nodes: Vec<BatchGemm> = Vec::new();
            for (cr, w_h, dm, out, mm, name) in [
                (
                    d.qkv_cr,
                    d.qkv_w,
                    d.qkv_dm,
                    o_qkv,
                    cd as u32,
                    "chunk_dn_qkv_batch",
                ),
                (d.z_cr, d.z_w, d.z_dm, o_z, vd as u32, "chunk_dn_z_batch"),
                (d.b_cr, d.b_w, d.b_dm, o_b, hvu, "chunk_dn_beta_batch"),
                (d.a_cr, d.a_w, d.a_dm, o_a, hvu, "chunk_dn_alpha_batch"),
            ] {
                let bg = batch_gemm(
                    vk,
                    &gcx,
                    lw,
                    cpad,
                    ones_md,
                    mm,
                    hidden,
                    cr,
                    [w_h, w.0, out, dm, xs.0, sx.0],
                    name,
                );
                nodes.push(bg);
            }
            // the per-row tail: the chain's own recurrent kernels, fold forms at segs = 1
            let mut tail: Vec<Node> = Vec::new();
            let s = step(
                &gcx,
                &deltanet_conv_silu_fold_bytes(cdd as u32, dc.d_conv as u32, 1),
                &[sc.dny, d.conv, d.cst, sc.dny],
                (cdd as u32).div_ceil(64),
                1,
                "chunk_dn_conv_silu",
            );
            tail.push(node_of(&s));
            keep.push(s);
            for off in [0u32, kd as u32] {
                let s = step(
                    &gcx,
                    &deltanet_l2_heads_bytes(hk, hdv, m.cfg.eps, off),
                    &[sc.dny],
                    hk,
                    1,
                    "chunk_dn_l2_heads",
                );
                tail.push(node_of(&s));
                keep.push(s);
            }
            let s = step(
                &gcx,
                &deltanet_gk_fold_bytes(hvu, 1),
                &[sc.dnb, sc.dngv, d.dtb, d.av],
                hvu,
                1,
                "chunk_dn_gk",
            );
            tail.push(node_of(&s));
            keep.push(s);
            let s = step(
                &gcx,
                &deltanet_rule_rb_bytes(hdv, hvu, hk, (0, kd as u32, 2 * kd as u32)),
                &[d.recur, sc.dny, sc.dny, sc.dny, sc.dngv, sc.dnb, sc.dno],
                deltanet_rule_row_blocks(hdv),
                hvu,
                "chunk_dn_rule",
            );
            tail.push(node_of(&s));
            keep.push(s);
            let s = step(
                &gcx,
                &deltanet_gate_norm_fold_bytes(hdv, hvu, m.cfg.eps, dc.gate_sigmoid, 1),
                &[sc.dno, sc.dnz, d.ng],
                hvu,
                1,
                "chunk_dn_gate_norm",
            );
            tail.push(node_of(&s));
            keep.push(s);
            tail.push(Node::Gemv(super::gpu::make_actq_gemv(
                &gcx,
                d.out_cr,
                d.out_w,
                d.out_dm,
                sc.dno,
                sc.o,
                hidden,
                vd as u32,
                ActQ::Copy,
                None,
                false,
            )));
            let s_o = super::gpu::segs(hidden, vd as u32 / 32);
            let red = step(
                &gcx,
                &spv_gemv_bytes(hidden, s_o, lw, 1, Carrier::F32),
                &[sc.o, sc.ones, sc.o_sum],
                hidden.div_ceil(lw),
                1,
                "chunk_o_seg_reduce",
            );
            tail.push(node_of(&red));
            keep.push(red);
            let cb = vk.command_buffer();
            vk.begin(cb);
            for bg in &nodes {
                rec_batch(vk, cb, bg);
            }
            // the recorded steps and their partial planes stay alive with the graph
            for bg in nodes {
                keep.push(bg.gemm);
                keep.extend(bg.reduce);
                parts.extend(bg._keep);
            }
            for t in 0..c {
                compute_to_transfer(vk, cb);
                copy_f32(vk, cb, o_qkv, t * cd, sc.dny, 0, cd);
                copy_f32(vk, cb, o_z, t * vd, sc.dnz, 0, vd);
                copy_f32(vk, cb, o_b, t * hv, sc.dnb, 0, hv);
                copy_f32(vk, cb, o_a, t * hv, sc.dngv, 0, hv);
                transfer_to_compute(vk, cb);
                for n in &tail {
                    match n {
                        Node::Step(s) => {
                            super::gpu::rec_step(vk, cb, s);
                        }
                        Node::Gemv(gm) => {
                            super::gpu::rec_gemv(vk, cb, gm);
                        }
                    }
                }
                compute_to_transfer(vk, cb);
                copy_f32(vk, cb, sc.o_sum, 0, rb_o.0, t * hidden_n, hidden_n);
            }
            transfer_to_host(vk, cb);
            check((vk.end_cb)(cb), "vkEndCommandBuffer");
            std::mem::forget(tail);
            milestone(&format!("dn command buffer recorded for layer {li}"));
            dn_cb.push(Some(cb));
        } else {
            dn_cb.push(None);
        }
        // ── the shared expert pair: the gate/up GEMM over the rows, the SwiGLU per row, down ──
        if let Some(sh) = ch.sh_dev[li].as_ref() {
            let sd = sh.sdff as usize;
            let gu_bg = batch_gemm(
                vk,
                &gcx,
                lw,
                cpad,
                ones_md,
                2 * sh.sdff,
                hidden,
                sh.gu_cr,
                [sh.gu_w, w.0, o_gu, sh.gu_dm, xs.0, sx.0],
                "chunk_sh_gateup_batch",
            );
            let swi = step(
                &gcx,
                &silu_mul_q_fold_bytes(sh.sdff, sh.sdff, ch.dpw, 1),
                &[sc.gu, sc.gu, sc.xq, sc.sxb, sc.xs],
                1,
                1,
                "chunk_sh_silu",
            );
            let dn_bg = batch_gemm(
                vk,
                &gcx,
                lw,
                cpad,
                ones_md,
                hidden,
                sh.sdff,
                sh.dn_cr,
                [sh.dn_w, w2, o_dsh, sh.dn_dm, xs2, sx2],
                "chunk_sh_down_batch",
            );
            let cb = vk.command_buffer();
            vk.begin(cb);
            rec_batch(vk, cb, &gu_bg);
            for t in 0..c {
                compute_to_transfer(vk, cb);
                copy_f32(vk, cb, o_gu, t * 2 * sd, sc.gu, 0, 2 * sd);
                transfer_to_compute(vk, cb);
                super::gpu::rec_step(vk, cb, &swi);
                compute_to_transfer(vk, cb);
                // the SwiGLU's quantised row into the down GEMM's batch-strided chart
                copy_bytes(
                    vk,
                    cb,
                    sc.xq,
                    w2,
                    (t * (sd / 4)) as u64 * 4,
                    (sd / 4) as u64 * 4,
                );
                copy_bytes(
                    vk,
                    cb,
                    sc.xs,
                    xs2,
                    (t * (sd / 32)) as u64 * 4,
                    (sd / 32) as u64 * 4,
                );
                copy_bytes(
                    vk,
                    cb,
                    sc.sxb,
                    sx2,
                    (t * (sd / 32)) as u64 * 4,
                    (sd / 32) as u64 * 4,
                );
            }
            transfer_to_compute(vk, cb);
            rec_batch(vk, cb, &dn_bg);
            compute_to_transfer(vk, cb);
            copy_f32(vk, cb, o_dsh, 0, rb_d.0, 0, c * hidden_n);
            transfer_to_host(vk, cb);
            check((vk.end_cb)(cb), "vkEndCommandBuffer");
            keep.push(gu_bg.gemm);
            keep.extend(gu_bg.reduce);
            parts.extend(gu_bg._keep);
            keep.push(swi);
            keep.push(dn_bg.gemm);
            keep.extend(dn_bg.reduce);
            parts.extend(dn_bg._keep);
            milestone(&format!("shared command buffer recorded for layer {li}"));
            ffn_cb.push(Some(cb));
        } else {
            ffn_cb.push(None);
        }
    }
    let gr = Box::new(ChunkGraph {
        c,
        cpad,
        w: (w.0, w.1.cast::<u32>()),
        xs: (xs.0, xs.1.cast::<f32>()),
        sx: (sx.0, sx.1.cast::<f32>()),
        w2,
        xs2,
        sx2,
        o_qkv,
        o_z,
        o_b,
        o_a,
        o_gu,
        o_dsh,
        rb_o,
        rb_d,
        _ones_md: ones_w.0,
        dn_cb,
        ffn_cb,
        _keep: keep,
        _parts: parts,
    });
    milestone("done");
    gr
}

/// The host activation quantise for row `t` of the chunk window — `quant_act`'s arithmetic
/// (per-32 absmax/127, round-half-away int8, the `dpw` deinterleave) at the row's batch offset.
///
/// # Safety
/// The graph's windows were sized for `cpad` rows of `k`; `t < c <= cpad`.
unsafe fn quant_row(ch: &Qwen4Chain, gr: &ChunkGraph, v: &[f64], t: usize, k: usize) {
    let blocks = k / 32;
    let dpw = ch.dpw as usize;
    let words = gr.w.1.add(t * (k / 4));
    let sums = gr.xs.1.add(t * blocks);
    let scales = gr.sx.1.add(t * blocks);
    let mut q8 = vec![0i8; k];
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
    for c in 0..k / 4 {
        let (cc, ll) = (c / dpw, c % dpw);
        let base0 = cc * 4 * dpw;
        let mut word = 0u32;
        for j in 0..4 {
            word |= ((q8[base0 + ll + j * dpw] as u8) as u32) << (j * 8);
        }
        words.add(c).write(word);
    }
}

/// Zero rows `c..cpad` of the activation windows (a zero activation row folds to a zero output
/// row, which the readback never touches).
///
/// # Safety
/// As [`quant_row`].
unsafe fn zero_pad_rows(gr: &ChunkGraph, k: usize) {
    let pad = gr.cpad - gr.c;
    if pad == 0 {
        return;
    }
    // `write_bytes` counts ELEMENTS of the pointer's type (u32 words, f32), not bytes: the first
    // form passed a byte count and wrote each pad row sixteen times its width — past the end of
    // the mapped window (a SIGSEGV on the main thread one page beyond `w` when the overflow
    // crossed the mapping, silent corruption of the neighbouring windows when it did not)
    std::ptr::write_bytes(gr.w.1.add(gr.c * (k / 4)), 0, pad * (k / 4));
    std::ptr::write_bytes(gr.xs.1.add(gr.c * (k / 32)), 0, pad * (k / 32));
    std::ptr::write_bytes(gr.sx.1.add(gr.c * (k / 32)), 0, pad * (k / 32));
}

/// The per-stage placement of a chunk step, one `[chunk]` line per chunk.
pub(crate) struct ChunkPlacement {
    /// delta-net layers in the chunk
    pub dn_layers: usize,
    /// attention layers (per-row segment replays: the indexer's four submits and the mixer)
    pub attn_layers: usize,
    /// layers whose shared pair ran batched
    pub shared_layers: usize,
    /// device submits: one per delta-net layer, one per shared pair, `c` per attention layer
    pub submits: usize,
    /// the rows of the chunk
    pub rows: usize,
}

impl std::fmt::Display for ChunkPlacement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GPU: {} delta-net layers (4 batched projections + the per-row recurrent kernels) + {} \
             shared pairs (batched gate/up and down, per-row SwiGLU) + {} attention layers ({} per-row \
             segment replays) = {} submits for {} rows; host components: hc mixes/combines, PLE, router, \
             routed experts, the shared gate, per row",
            self.dn_layers,
            self.shared_layers,
            self.attn_layers,
            self.attn_layers * self.rows,
            self.submits,
            self.rows
        )
    }
}

impl GpuDecode {
    /// The chunk graph for width `c`, built on first use.
    ///
    /// # Safety
    /// Vulkan object creation.
    pub(crate) unsafe fn chunk_graph(&mut self, m: &Model, c: usize) -> *const ChunkGraph {
        if let Some((_, g)) = self
            .q4
            .as_ref()
            .expect("the qwen4 device chain")
            .chunk
            .iter()
            .find(|(w, _)| *w == c)
        {
            return g.as_ref() as *const ChunkGraph;
        }
        if self
            .q4
            .as_ref()
            .expect("the qwen4 device chain")
            .chunk_refused
        {
            // a width whose graph the device already refused: do not retry (every attempt
            // would leak the partial graph); the caller serves the chunk row by row
            return std::ptr::null();
        }
        // THE ALLOCATION, CAUGHT: the graph is many `GpuCtx::dev` allocations, and apeiron's
        // `Vk::buffer` asserts on VK_ERROR_OUT_OF_DEVICE_MEMORY. A panic here is recoverable:
        // no state has advanced, and the caller can run the same rows through the per-token
        // step, which needs no new graph (Orca item 659, the review's G1). The partial graph's
        // buffers are never destroyed - the runtime's convention - so the build is latched
        // refused rather than retried.
        let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            build_chunk_graph(self, m, c)
        }));
        let ch = self.q4.as_mut().expect("the qwen4 device chain");
        match built {
            Ok(g) => {
                ch.chunk.push((c, g));
                ch.chunk.last().expect("just pushed").1.as_ref() as *const ChunkGraph
            }
            Err(_) => {
                ch.chunk_refused = true;
                eprintln!(
                    "[chunk] refused by name: the device ran out of memory building the {c}-row \
                     chunk graph - serving this chunk row by row"
                );
                std::ptr::null()
            }
        }
    }

    /// **A chunk of `toks` through the qwen4exp device chain** (Orca item 578): the chunked prefill
    /// of E3a's device rows, `1..=CHUNK_MAX` rows, the state carried under the CPU read's contract.
    /// Returns the LAST row's logits (mapped; valid until the next step), or the empty slice when
    /// `want_head` is false. Advances `st.pos`, the PLE ring and conv history exactly as the same
    /// tokens through `step_qwen4` would; the recurrent carry and the attention KV are advanced by
    /// the recorded replays in row order (destructive, like every carry here).
    pub fn step_qwen4_chunk(
        &mut self,
        m: &Model,
        st: &mut Qwen4Host,
        toks: &[usize],
        want_head: bool,
    ) -> &[f32] {
        let c = toks.len();
        assert!(c >= 1, "gpu(qwen4 chunk): an empty chunk");
        // Keep the VRAM pool's device clamp current (Orca item 659): the chain's own
        // allocations grow past construction and the pool owns a separate `Vk`.
        crate::serve::gpu::DENSE_FACE_BYTES.store(
            self.vk.allocation_bytes(),
            std::sync::atomic::Ordering::Relaxed,
        );
        assert!(
            c <= sm::CHUNK_MAX,
            "gpu(qwen4 chunk): {} rows is above CHUNK_MAX ({})",
            c,
            sm::CHUNK_MAX
        );
        let cfg = &m.cfg;
        let (hidden, hcn) = (cfg.hidden, cfg.hc);
        let base_pos = st.pos;
        assert!(
            base_pos + c <= self.tmax as usize,
            "gpu(qwen4 chunk): pos {} + {c} exceeds tmax {}",
            base_pos,
            self.tmax
        );
        let gr = unsafe { self.chunk_graph(m, c) };
        if gr.is_null() {
            // THE DEGRADE: the chunk graph could not be funded, so run the same rows through
            // the per-token step (the state contract is identical - the chunk is defined as
            // the sequential path). The refusal is already printed and named; this returns
            // the last row's logits exactly as the graph path would.
            let mut last: (*const f32, usize) = (std::ptr::null(), 0);
            for (i, &tok) in toks.iter().enumerate() {
                let l = self.step_qwen4(m, st, tok, want_head && i + 1 == c);
                if i + 1 == c {
                    last = (l.as_ptr(), l.len());
                }
            }
            if let Some(ch) = self.q4.as_mut() {
                ch.last_chunk = Some(format!(
                    "pos {base_pos}..{} rows {c}: chunk graph refused by name - served row by row",
                    base_pos + c
                ));
            }
            return unsafe { std::slice::from_raw_parts(last.0, last.1) };
        }
        if trace() {
            let (cpad, w, xs, sx, rbo) =
                unsafe { ((*gr).cpad, (*gr).w.1, (*gr).xs.1, (*gr).sx.1, (*gr).rb_o.1) };
            eprintln!("[trace] graph returned: c {c}, cpad {cpad}, w {w:p}, xs {xs:p}, sx {sx:p}, rb_o {rbo:p}");
        }
        let gr = unsafe { &*gr };
        let t_wall = std::time::Instant::now();
        // ── the embedding: hc IDENTICAL streams of the raw row, PER ROW ──
        let er = m
            .embed_raw
            .as_ref()
            .expect("qwen4 device chain without the raw embedding rows");
        // EVERY row starts as the per-token step starts it: hc IDENTICAL streams of its own
        // embedding (the reference's gather; the streams are the token's residual stack, not a
        // carry — what crosses a chunk boundary is the recurrent carry, the KV and the position,
        // the CPU chunk's own contract). The first cut carried the previous chunk's last streams
        // into row 0 of the next chunk: the fixture's pin caught it at C = 1 (token 1 already 4x
        // off).
        let mut x: Vec<Vec<f64>> = Vec::with_capacity(c);
        for &tok in toks {
            let mut row = vec![0f32; hidden];
            er.row_into(tok, &mut row);
            let mut res = vec![0f64; hidden * hcn];
            for s in 0..hcn {
                for (i, &v) in row.iter().enumerate() {
                    res[s * hidden + i] = v as f64;
                }
            }
            x.push(res);
        }
        if trace() {
            eprintln!("[trace] rows built: {}", x.len());
        }
        let (mut n_dn, mut n_attn, mut n_shared, mut submits) = (0usize, 0usize, 0usize, 0usize);
        let (mut d_dev, mut h_host, mut h_ple) = (0f64, 0f64, 0f64);
        let (mut h_experts, mut h_router_ms, mut n_dev_rows) = (0f64, 0f64, 0usize);
        for li in 0..m.layers.len() {
            let lw = &m.layers[li];
            let hcw = lw.hc.as_ref().expect("qwen4 block without hc modules");
            // ── the PLE, per row, in row order: the ring plus the chunk's prefix (the CPU chunk's
            //    own window rule) ──
            if let Some(ple) = &lw.ple {
                let pc = cfg
                    .ple
                    .as_ref()
                    .expect("a PLE block on a config without the ple.* metadata");
                let n_prev = pc.ngram_size - 1;
                let cached = st.ple_toks.len();
                let t0 = std::time::Instant::now();
                for (t, xt) in x.iter_mut().enumerate() {
                    let hist_len = cached + t;
                    let mut prev: Vec<Option<usize>> = Vec::with_capacity(n_prev);
                    for s in 1..=n_prev {
                        prev.push(if s <= hist_len {
                            let idx = hist_len - s;
                            Some(if idx < cached {
                                st.ple_toks[idx]
                            } else {
                                toks[idx - cached]
                            })
                        } else {
                            None
                        });
                    }
                    let ids = ple_row_ids(pc, toks[t], &prev);
                    ple_step(m, ple, pc, xt, &mut st.ple_hist, &ids);
                }
                h_ple += t0.elapsed().as_secs_f64() * 1e3;
                if trace() {
                    eprintln!("[trace] layer {li}: PLE done");
                }
            }
            // ── the attn hc-mix per row; on a delta-net layer the quantise into the batch window ──
            let mut mixed: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(c);
            let t0 = std::time::Instant::now();
            for xt in &x {
                mixed.push(hc_mix(cfg, &hcw.attn, xt, cfg.eps));
            }
            for (t, (mx, _)) in mixed.iter().enumerate() {
                super::gpu::dump_stage(3, li, base_pos + t, mx);
            }
            let dn = lw.dn.is_some();
            if dn {
                let ch = self.q4.as_ref().expect("the qwen4 device chain");
                unsafe {
                    for (t, (mx, _)) in mixed.iter().enumerate() {
                        quant_row(ch, gr, mx, t, hidden);
                    }
                    zero_pad_rows(gr, hidden);
                    if trace() {
                        eprintln!(
                            "[trace] layer {li}: rows quantised into the window (c {c}, cpad {})",
                            gr.cpad
                        );
                    }
                }
            }
            h_host += t0.elapsed().as_secs_f64() * 1e3;
            // ── the mixer ──
            let mut deltas: Vec<Vec<f64>> = vec![vec![0f64; hidden]; c];
            let mut injects: Vec<Vec<f64>> = Vec::with_capacity(c);
            if dn {
                n_dn += 1;
                if stage_lines() {
                    self.vk.reset_allocation_peak();
                }
                let t0 = std::time::Instant::now();
                unsafe {
                    if trace() {
                        eprintln!("[trace] dn layer {li}: submit (rows {c})");
                    }
                    self.vk
                        .submit_wait(gr.dn_cb[li].expect("a delta-net layer's chunk graph"));
                    if stage_lines() {
                        stage_line(
                            &self.vk,
                            &format!("chunk[{base_pos}..{}].L{li}.dn", base_pos + c),
                            t0,
                        );
                    }
                    for (t, d) in deltas.iter_mut().enumerate() {
                        for (i, dv) in d.iter_mut().enumerate() {
                            *dv = *gr.rb_o.1.add(t * hidden + i) as f64;
                        }
                    }
                }
                d_dev += t0.elapsed().as_secs_f64() * 1e3;
                submits += 1;
                for (_, inj) in &mixed {
                    injects.push(inj.clone());
                }
            } else {
                n_attn += 1;
                let ch = self.q4.as_ref().expect("the qwen4 device chain");
                let t_seg = std::time::Instant::now();
                if stage_lines() {
                    self.vk.reset_allocation_peak();
                }
                for (t, (mx, inj)) in mixed.iter().enumerate() {
                    let t0 = std::time::Instant::now();
                    unsafe {
                        super::gpu::quant_act(ch, mx);
                        // the row's params, as the per-token step writes them: the position and
                        // the token id
                        self.params_map.write_volatile((base_pos + t) as u32);
                        self.params_map.add(1).write_volatile(toks[t] as u32);
                        // the row's WHOLE segment, as `step_qwen4` replays it: on a sparse-attention
                        // layer the indexer's four submits (key append, indexer projection, score,
                        // cut) run before the mixer — the cut this row's mixer reads is made here,
                        // per position. The first cut submitted the mixer alone and read a stale
                        // cut: the fixture's pin caught it (64 % of the row scale at C = 1).
                        if let Some((cb_pre, cb_iproj, cb_score, cb_cut)) =
                            ch.mixer[li].idx_split.as_ref()
                        {
                            self.vk.submit_wait(*cb_pre);
                            self.vk.submit_wait(*cb_iproj);
                            self.vk.submit_wait(*cb_score);
                            self.vk.submit_wait(*cb_cut);
                            submits += 4;
                        }
                        if trace() {
                            eprintln!("[trace] attn layer {li} row {t}: submit mixer");
                        }
                        self.vk.submit_wait(ch.mixer[li].cb);
                        let rows = ch.mix_rows[li] as usize;
                        let base = ch.rb.add(ch.off_o);
                        let d = &mut deltas[t];
                        for r in 0..rows {
                            for (i, dv) in d.iter_mut().enumerate() {
                                *dv += *base.add(r * hidden + i) as f64;
                            }
                        }
                    }
                    d_dev += t0.elapsed().as_secs_f64() * 1e3;
                    submits += 1;
                    injects.push(inj.clone());
                }
                if stage_lines() {
                    stage_line(
                        &self.vk,
                        &format!("chunk[{base_pos}..{}].L{li}.attn-rows", base_pos + c),
                        t_seg,
                    );
                }
            }
            for (t, d) in deltas.iter().enumerate() {
                super::gpu::dump_stage(0, li, base_pos + t, d);
            }
            // ── the combine per row ──
            for (t, xt) in x.iter_mut().enumerate() {
                *xt = hc_combine(xt, &deltas[t], &injects[t]);
                if dbg() {
                    let (mx, nf) = dbg_stats(xt);
                    let (dm, _) = dbg_stats(&deltas[t]);
                    eprintln!(
                        "[chunkdbg] tok {} L{li} {} mixer delta: max |v| {dm:.6e}; hc after mixer combine: max {mx:.6e} nonfinite {nf}",
                        base_pos + t,
                        if dn { "dn" } else { "attn" }
                    );
                }
            }
            // ── the FFN: the mix per row, the shared pair batched, the routed experts per row ──
            let mut mixed2: Vec<Vec<f64>> = Vec::with_capacity(c);
            let mut inj_f: Vec<Vec<f64>> = Vec::with_capacity(c);
            let t0 = std::time::Instant::now();
            for xt in &x {
                let (mx, inj) = hc_mix(cfg, &hcw.ffn, xt, cfg.eps);
                mixed2.push(mx);
                inj_f.push(inj);
            }
            for (t, mx) in mixed2.iter().enumerate() {
                super::gpu::dump_stage(4, li, base_pos + t, mx);
            }
            let mut shared: Vec<Vec<f64>> = vec![vec![0f64; hidden]; c];
            if let Some(cb) = gr.ffn_cb[li] {
                n_shared += 1;
                let ch = self.q4.as_ref().expect("the qwen4 device chain");
                unsafe {
                    for (t, mx) in mixed2.iter().enumerate() {
                        quant_row(ch, gr, mx, t, hidden);
                    }
                    zero_pad_rows(gr, hidden);
                    let t1 = std::time::Instant::now();
                    if stage_lines() {
                        self.vk.reset_allocation_peak();
                    }
                    if trace() {
                        eprintln!("[trace] shared pair layer {li}: submit (rows {c})");
                    }
                    self.vk.submit_wait(cb);
                    if stage_lines() {
                        stage_line(
                            &self.vk,
                            &format!("chunk[{base_pos}..{}].L{li}.shared", base_pos + c),
                            t1,
                        );
                    }
                    d_dev += t1.elapsed().as_secs_f64() * 1e3;
                    submits += 1;
                    for (t, s) in shared.iter_mut().enumerate() {
                        for (i, sv) in s.iter_mut().enumerate() {
                            *sv = *gr.rb_d.1.add(t * hidden + i) as f64;
                        }
                    }
                }
            }
            h_host += t0.elapsed().as_secs_f64() * 1e3;
            // ── the FFN per row: the shared gate, the router, the layer-ahead prefetch; the routed
            //    experts per EXPERT over the chunk (Orca item 578, step 1b): the rows the VRAM pool
            //    serves keep the pool's device path (its kernels are per row); every other expert's
            //    rows go through ONE weight pass — the gate/up and down projections batched over
            //    the rows that routed to it (`cpu_matmat_f32`: each output bit-identical to the
            //    per-row matvec by its gate), the weights fetched once per expert per chunk. A row's
            //    sum keeps its routed order, so it is the per-row loop's sum bit for bit.
            //    `SERVEFOLD_CHUNK_EXPERTS=perrow` runs the per-row loop instead (the before).
            let t0 = std::time::Instant::now();
            let perrow = chunk_experts_perrow();
            let mut sels: Vec<Vec<(usize, f64)>> = Vec::with_capacity(c);
            let mut served = vec![false; c];
            let mut routed_out: Vec<Vec<f64>> = vec![vec![0f64; hidden]; c];
            let mut ffn: Vec<Vec<f64>> = vec![vec![0f64; hidden]; c];
            let mut h_dev_rows = 0usize;
            let t_r = std::time::Instant::now();
            for (t, mx) in mixed2.iter().enumerate() {
                let mut f = vec![0f64; hidden];
                // the shared expert's own sigmoid gate, on the host, exactly as `cpu_ffn` reads it
                let g = if lw.shared_gate.served_bytes() == 0 {
                    1.0
                } else {
                    let s = cpu_matvec(&lw.shared_gate, mx);
                    1.0 / (1.0 + (-s[0]).exp())
                };
                for (fv, sv) in f.iter_mut().zip(&shared[t]) {
                    *fv = sv * g;
                }
                ffn[t] = f;
                if !lw.experts.is_empty() {
                    let rl = cpu_matvec(&lw.router, mx);
                    let sel = route_topk(cfg, &rl, lw.router_bias.as_deref());
                    // the route tally (`SERVEFOLD_ROUTE_TALLY_FILE`), fed as the CPU chunk feeds it
                    if sm::route_tally_armed() {
                        sm::moe_tally_feed(cfg, li, &sel);
                    }
                    if let Some(table) = &lw.tiers {
                        table.advance_token();
                    }
                    if let (Some(nw), Some(table)) = (m.layers.get(li + 1), &lw.tiers) {
                        if let Some(heads) = &table.heads {
                            route_prefetch_issue(heads, li, &rl, nw);
                        }
                    }
                    if !perrow && !batch_on() {
                        // THE DISPATCH: the pool serves this row's experts on the device or not at all
                        served[t] = crate::serve::gpu_pool::vram_routed(
                            cfg,
                            lw,
                            li,
                            &sel,
                            mx,
                            &mut routed_out[t],
                            None,
                        );
                        if served[t] {
                            h_dev_rows += 1;
                        }
                    }
                    sels.push(sel);
                } else {
                    sels.push(Vec::new());
                }
            }
            let h_router = t_r.elapsed().as_secs_f64() * 1e3;
            // THE BATCHED DEVICE EXPERTS (Orca item 708): the pool's int8 batch GEMM chain over
            // every expert it holds, one expert set at a time; the returned ids are the experts
            // whose rows are already summed into `routed_out`, so the host fastrow below skips
            // exactly those. Empty when the pool is off or refuses.
            let mut dev_served: Vec<usize> = Vec::new();
            if !perrow && batch_on() && !lw.experts.is_empty() {
                dev_served = crate::serve::gpu_pool::vram_routed_batch(
                    cfg,
                    lw,
                    li,
                    &mixed2,
                    &sels,
                    &mut routed_out,
                );
                h_dev_rows = sels
                    .iter()
                    .filter(|s| !s.is_empty() && s.iter().all(|&(e, _)| dev_served.contains(&e)))
                    .count();
            }
            let t_e = std::time::Instant::now();
            if !lw.experts.is_empty() {
                if perrow {
                    // the before: every row's experts one by one, fetched per row
                    for (t, sel) in sels.iter().enumerate() {
                        let mut out = vec![0f64; hidden];
                        for &(e, w) in sel {
                            let ex = routed_expert_weights(lw, li, e);
                            let d =
                                cpu_expert_swiglu(&ex.gateup, &ex.down, &mixed2[t], cfg.moe_dff);
                            for (o, di) in out.iter_mut().zip(&d) {
                                *o += w * di;
                            }
                        }
                        for (fv, ov) in ffn[t].iter_mut().zip(&out) {
                            *fv += *ov;
                        }
                    }
                } else {
                    // the batched fastrow: the distinct experts of the chunk in first-seen order, fetched
                    // together; each one's rows in one weight pass per projection
                    let mut ids: Vec<usize> = Vec::new();
                    for (t, sel) in sels.iter().enumerate() {
                        if served[t] {
                            continue;
                        }
                        for &(e, _) in sel {
                            if dev_served.contains(&e) {
                                continue;
                            }
                            if !ids.contains(&e) {
                                ids.push(e);
                            }
                        }
                    }
                    let weights = sm::routed_experts_weights_parallel(lw, li, &ids);
                    // per expert: the rows that routed to it (first-seen order), their positions in `ids`
                    let mut rows_of: Vec<Vec<usize>> = vec![Vec::new(); ids.len()];
                    for (t, sel) in sels.iter().enumerate() {
                        if served[t] {
                            continue;
                        }
                        for &(e, _) in sel {
                            if dev_served.contains(&e) {
                                continue;
                            }
                            let k = ids.iter().position(|&i| i == e).expect("a routed expert");
                            if !rows_of[k].contains(&t) {
                                rows_of[k].push(t);
                            }
                        }
                    }
                    let mut d_of: Vec<Vec<Vec<f64>>> = Vec::with_capacity(ids.len());
                    for (k, ex) in weights.iter().enumerate() {
                        let rows = &rows_of[k];
                        if rows.is_empty() {
                            d_of.push(Vec::new());
                            continue;
                        }
                        let xs: Vec<&[f64]> = rows.iter().map(|&t| mixed2[t].as_slice()).collect();
                        let gu = sm::cpu_matmat_f32(&ex.gateup, &xs);
                        let acts: Vec<Vec<f64>> = gu
                            .iter()
                            .map(|g| {
                                (0..cfg.moe_dff)
                                    .map(|i| {
                                        let gi = f64::from(g[i]);
                                        gi / (1.0 + (-gi).exp()) * f64::from(g[cfg.moe_dff + i])
                                    })
                                    .collect()
                            })
                            .collect();
                        let ar: Vec<&[f64]> = acts.iter().map(Vec::as_slice).collect();
                        let dn = sm::cpu_matmat_f32(&ex.down, &ar);
                        d_of.push(
                            dn.iter()
                                .map(|d| d.iter().map(|&v| f64::from(v)).collect())
                                .collect(),
                        );
                    }
                    for (t, sel) in sels.iter().enumerate() {
                        if served[t] {
                            continue;
                        }
                        let mut out = vec![0f64; hidden];
                        for &(e, w) in sel {
                            if dev_served.contains(&e) {
                                // already summed into routed_out by the device chain
                                continue;
                            }
                            let k = ids.iter().position(|&i| i == e).expect("a routed expert");
                            let pos = rows_of[k]
                                .iter()
                                .position(|&r| r == t)
                                .expect("the row routes to it");
                            let d = &d_of[k][pos];
                            for (o, di) in out.iter_mut().zip(d) {
                                *o += w * di;
                            }
                        }
                        for (o, di) in routed_out[t].iter_mut().zip(&out) {
                            *o += *di;
                        }
                    }
                }
            }
            let h_exp = t_e.elapsed().as_secs_f64() * 1e3;
            for (t, xt) in x.iter_mut().enumerate() {
                if !perrow && !lw.experts.is_empty() {
                    for (fv, ov) in ffn[t].iter_mut().zip(&routed_out[t]) {
                        *fv += *ov;
                    }
                }
                super::gpu::dump_stage(1, li, base_pos + t, &ffn[t]);
                *xt = hc_combine(xt, &ffn[t], &inj_f[t]);
                super::gpu::dump_stage(2, li, base_pos + t, xt);
                if dbg() {
                    let (mx, nf) = dbg_stats(xt);
                    let (fm, _) = dbg_stats(&ffn[t]);
                    let (sm, _) = dbg_stats(&shared[t]);
                    eprintln!(
                        "[chunkdbg] tok {} L{li} shared: max |v| {sm:.6e}; ffn out: max |v| {fm:.6e}; hc after ffn combine: max {mx:.6e} nonfinite {nf}",
                        base_pos + t
                    );
                }
            }
            h_host += t0.elapsed().as_secs_f64() * 1e3;
            h_experts += h_exp;
            h_router_ms += h_router;
            n_dev_rows += h_dev_rows;
        }
        // ── the state advance, exactly where the CPU path advances it ──
        st.pos = base_pos + c;
        if let Some(pc) = &cfg.ple {
            let n_prev = pc.ngram_size - 1;
            if n_prev > 0 {
                for &t in toks {
                    let w = &mut st.ple_toks;
                    if w.len() < n_prev {
                        w.push(t);
                    } else {
                        w.rotate_left(1);
                        w[n_prev - 1] = t;
                    }
                }
            }
        }
        // the LAST row's streams are what the sequential path holds after its last token
        st.hc = x.pop().expect("a chunk has at least one row");
        self.n_step += c as u64;
        let place = ChunkPlacement {
            dn_layers: n_dn,
            attn_layers: n_attn,
            shared_layers: n_shared,
            submits,
            rows: c,
        };
        let line = format!(
            "pos {base_pos}..{} rows {c}: wall {:.1} ms, device submits {} ({:.1} ms), host seams \
             {:.1} ms (routed experts {:.1} ms over {} rows on the device, router {:.1} ms, PLE \
             {:.1}); {place}",
            base_pos + c,
            t_wall.elapsed().as_secs_f64() * 1e3,
            submits,
            d_dev,
            h_host,
            h_experts,
            n_dev_rows,
            h_router_ms,
            h_ple,
        );
        eprintln!("[chunk] {line}");
        if let Some(ch) = self.q4.as_mut() {
            ch.last_chunk = Some(line);
        }
        if !want_head {
            return &[];
        }
        // ── the head for the LAST row: the committed head segment ──
        {
            let ch = self.q4.as_ref().expect("the qwen4 device chain");
            let head = m
                .head_hc
                .as_ref()
                .expect("qwen4 device chain without the head hc mixer");
            let (hn, _) = hc_mix(cfg, head, &st.hc, cfg.eps);
            unsafe {
                super::gpu::quant_act(ch, &hn);
                self.vk.submit_wait(ch.head.cb);
            }
        }
        // after the chunk's whole transient (head included): the LIVE level for the pool
        crate::serve::gpu::DENSE_FACE_BYTES.store(
            self.vk.allocation_bytes(),
            std::sync::atomic::Ordering::Relaxed,
        );
        unsafe { std::slice::from_raw_parts(self.logits_map, self.vocab) }
    }
}

impl GpuDecode {
    /// The last chunk step's `[chunk]` line: the placement per stage for the bench rows (Orca
    /// item 578); `None` until a chunk ran.
    pub fn qwen4_last_chunk_line(&self) -> Option<String> {
        self.q4.as_ref().and_then(|ch| ch.last_chunk.clone())
    }

    /// **This process's share of the card**, MiB: the runtime's allocation high-water mark
    /// (apeiron `Vk::allocation_peak_bytes`, Orca item 578 / item 580's device receipt) — the
    /// device-local bytes the chain holds and has held, where `nvidia-smi` reports the card's
    /// total. `None` without a device context.
    pub fn allocation_peak_mib(&self) -> Option<u64> {
        self.q4.as_ref()?;
        Some(self.vk.allocation_peak_bytes() >> 20)
    }

    /// Re-arm the allocation mark at the current level: a stage-boundary instrument calls it at
    /// the start of each stage (item 580).
    pub fn reset_allocation_peak(&self) {
        self.vk.reset_allocation_peak();
    }
}

/// `SERVEFOLD_STAGE_LINES=1`: one `[stage]` line per kernel boundary inside a chunk (item 580's
/// device receipt: per layer the delta-net batch + replay submit, the shared-pair submit, the
/// attention rows), each with its wall ms, the allocator's mark (`dev_peak_MiB`, this process's
/// share) and the resident high-water mark (`peak_MiB`, VmHWM).
/// `SERVEFOLD_GPU_DEBUG=1`: the per-stage `[chunkdbg]` lines, the per-token step's `[gpudbg]`
/// shape, so one token's two paths can be diffed layer by layer.
/// `SERVEFOLD_CHUNK_TRACE=1`: one line before every submit of the chunk step and at the graph
/// build's milestones, so a crash names its submit.
fn trace() -> bool {
    std::env::var("SERVEFOLD_CHUNK_TRACE")
        .map(|v| v != "0")
        .unwrap_or(false)
}

/// `SERVEFOLD_CHUNK_EXPERTS=perrow`: the routed experts one row at a time (the before of step
/// 1b); unset or `batched`: per expert over the chunk, the rows the VRAM pool serves on the
/// device, the rest through one weight pass each.
fn chunk_experts_perrow() -> bool {
    std::env::var("SERVEFOLD_CHUNK_EXPERTS")
        .map(|v| v == "perrow")
        .unwrap_or(false)
}

/// `SERVEFOLD_EXPERT_BATCH=0`: the chunk prefill's routed experts keep the per-row VRAM pool
/// chain (the before of Orca item 708); unset or any other value arms the batched device path
/// ([`crate::serve::gpu_pool::vram_routed_batch`]). With the pool off both answer nothing on
/// device and the host fastrow serves every expert.
fn batch_on() -> bool {
    std::env::var("SERVEFOLD_EXPERT_BATCH")
        .map(|v| v != "0")
        .unwrap_or(true)
}

fn dbg() -> bool {
    std::env::var("SERVEFOLD_GPU_DEBUG")
        .map(|v| v != "0")
        .unwrap_or(false)
}

/// Max |v| and the non-finite lane count of one vector (the chain's own summary).
fn dbg_stats(v: &[f64]) -> (f64, usize) {
    let mut mx = 0f64;
    let mut nf = 0usize;
    for &x in v {
        if x.is_finite() {
            mx = mx.max(x.abs());
        } else {
            nf += 1;
        }
    }
    (mx, nf)
}

fn stage_lines() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SERVEFOLD_STAGE_LINES").is_some())
}

fn vm_hwm_mib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| {
                l.split_whitespace()
                    .nth(1)
                    .and_then(|v| v.parse::<u64>().ok())
            })
        })
        .map_or(0, |kb| kb >> 10)
}

/// One `[stage]` line in the item 580 harness's shape: `[stage] <name> wall_ms=<n> peak_MiB=<n>
/// dev_peak_MiB=<n>`.
fn stage_line(vk: &Vk, name: &str, t0: std::time::Instant) {
    let peak_mib = vk.allocation_peak_bytes() >> 20;
    eprintln!(
        "[stage] {name} wall_ms={} peak_MiB={} dev_peak_MiB={peak_mib}",
        t0.elapsed().as_millis(),
        vm_hwm_mib()
    );
}

#[cfg(all(test, feature = "gpu"))]
#[path = "gpu_chunk_tests.rs"]
mod tests;
