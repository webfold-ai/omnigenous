//! Per-device-segment accuracy of the qwen4 hc chain — ONE walk of the fixture, and at each
//! asked position every DEVICE segment that can be isolated runs STANDALONE on the same input
//! the CPU reference consumed, and is compared against that reference.
//!
//! Method (the receipt's isolation pattern, `examples/qwen4_gpuprof_isolate.rs`):
//! * THE WALK: `GpuDecode::step_qwen4` (the served chain, unchanged) beside
//!   `cpu_step_qwen4exp` (the grader's CPU reference) — one step per position, both states
//!   advancing together. `[segacc-chain]` compares the two logits rows; `[segacc-hc]`
//!   compares `Qwen4Host::hc` against `Qwen4State::hc` — the residual streams the next step
//!   consumes, i.e. the carried state both sides hand forward.
//! * THE SEGMENTS: the chain's own kernels (`gemv_dp4a_dyn` + its F32 reduce, `gemv_actq`,
//!   `silu_mul_q`) at the chain's exact shapes, grids (`segs`, `local_wg`) and charts. The
//!   charts are built from the served faces exactly as `GpuDecode::new_qwen4`'s
//!   `device_face` builds them (mirrored below on the pub surface: native face through
//!   `native_gpu_chart`, f16 rows re-charted at Q8, Q6_K dequantised and re-charted), and
//!   the activations are quantised exactly as the chain's `quant_act` does (per-32
//!   absmax/127, round-half-away, one true-f32 Σx and one f32 scale per block). Where the
//!   chain folds split-K partials into the consuming kernel, this harness reduces them with
//!   the F32 reduce in the same ascending segment order the fold consumers use — the same
//!   arithmetic.
//! * THE REFERENCES: the crate's own `cpu_matvec_pub` on the same projection (the kernel
//!   path `cpu_matvec` runs; `SERVEFOLD_PORTABLE` unset). Each segment's input is the CPU
//!   walk's own value for that segment at that position, read from the reference walk's
//!   taps (`PEWEE_TAP_DIR`, the `tap` module in `src/serve/model/qwen4.rs` — f32 files, the
//!   reference widens them to f64), so BOTH sides consume the same input. The shared
//!   expert's swiglu is mirrored term for term from `cpu_ffn`'s shared block
//!   (`src/serve/model/moe.rs:1131`: silu(gate)·up, down matvec, sigmoid gate) over
//!   `cpu_matvec_pub` matvecs.
//!
//! NOT measurable from example code — printed as notes, not invented (the references are
//! `pub(crate)` and the device side lives in the chain's private buffers):
//! * attention o projection + flash step: the CPU reference `attn_step` and the flash's own
//!   input (the attention core output) are `pub(crate)`/internal;
//! * indexer scorer + cut: the CPU reference `qsa_select`/`qsa_pooled_key` is `pub(crate)`;
//!   the device scores and kept list are the chain's private buffers — the cut's index diff
//!   needs both sides, neither is reachable;
//! * delta-net conv+silu, gate normalisation, delta rule (state and readout): the CPU
//!   reference is `deltanet_core`'s interior (`pub(crate)`), the device state lives in the
//!   chain's private `recur` buffers. The carried-state question is answered by the
//!   `[segacc-chain]`/`[segacc-hc]` rows across positions instead;
//! * the host seams (embedding, PLE, hc mix/combine, router, shared gate) run the CPU path's
//!   own functions on both sides of the served chain — 0 by construction, not table rows.
//!
//! ```sh
//! cargo build --release -p peregrine --features gpu --offline --example qwen4_segacc
//! # SERVEFOLD_VRAM_POOL stays unset (the served chain's own default; the routed top-k is
//! # then the host seam on both walks and cancels out of every row below)
//! ~/.target/devseg/release/examples/qwen4_segacc <model.gguf> [tmax] [0,1,2,100,550,2154]
//! ```

use nous::gpu::nn::{gemv_actq_bytes_sc, silu_mul_q_fold_bytes, ActQ};
use nous::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, Carrier};
use nous::gpu::*;
use peregrine::serve::gguf::{block_geom, dequant_q6_k_block, GGML_TYPE_Q6_K, QK_K};
use peregrine::serve::gpu::{
    local_wg, make_step_named, rec_step, segs, GpuCtx, GpuDecode, Qwen4Host, Step, STAGE_CAP,
};
use peregrine::serve::model::{
    cpu_matvec_pub, cpu_step_qwen4exp, f16_to_f32, load_model_qwen4exp_gguf, native_gpu_chart,
    pack_proj_f32, Proj, Qwen4State,
};

/// `GpuDecode::new_qwen4`'s `device_face` (src/serve/gpu.rs), mirrored on the pub surface:
/// same arm order, same re-chart at Q8, same Q6_K dequant — the chart the chain uploads.
fn device_chart(p: &Proj) -> (Vec<u32>, Vec<u32>) {
    if !p.words.is_empty() && !p.dm.is_empty() {
        let cr = carrier_of(p).unwrap_or_else(|| {
            panic!(
                "gpu(qwen4): a {}x{} projection carries a chart that declares NO carrier",
                p.m, p.k
            )
        });
        if cr != Carrier::Q8 {
            let rows = chart_rows(p, cr);
            let q = pack_proj_f32(Carrier::Q8, &[&rows], p.k, false);
            return (q.words, q.dm);
        }
        return (p.words.clone(), p.dm.clone());
    }
    if !p.rowh.is_empty() {
        let rows: Vec<f32> = p.rowh.iter().map(|&h| f16_to_f32(h)).collect();
        let q = pack_proj_f32(Carrier::Q8, &[&rows], p.k, false);
        return (q.words, q.dm);
    }
    if !p.rown.is_empty() {
        if let Ok((w, d)) = native_gpu_chart(p) {
            return (w, d);
        }
        assert_eq!(
            p.rown_ty, GGML_TYPE_Q6_K,
            "gpu(qwen4): a {}x{} native face that neither converts nor is Q6_K — refusing",
            p.m, p.k
        );
        let (qk, bb) = block_geom(GGML_TYPE_Q6_K).expect("Q6_K block geometry");
        assert!(
            p.k.is_multiple_of(qk),
            "gpu(qwen4): row width {} is not whole Q6_K blocks",
            p.k
        );
        let mut rows = vec![0f32; p.m * p.k];
        let mut blk = [0f32; QK_K];
        for (bi, src) in p.rown.chunks_exact(bb).enumerate() {
            dequant_q6_k_block(src, &mut blk);
            rows[bi * QK_K..(bi + 1) * QK_K].copy_from_slice(&blk);
        }
        let q = pack_proj_f32(Carrier::Q8, &[&rows], p.k, false);
        return (q.words, q.dm);
    }
    panic!(
        "gpu(qwen4): a {}x{} projection carries no servable device face",
        p.m, p.k
    );
}

/// `serve::gpu::carrier_of` (pub(crate)), mirrored: the chart carrier from the word count.
fn carrier_of(p: &Proj) -> Option<Carrier> {
    if p.words.is_empty() || p.dm.is_empty() || !p.k.is_multiple_of(32) {
        return None;
    }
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

/// `serve::gpu::chart_rows` (pub(crate)), mirrored: the chart's own codes back as f32 rows.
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
    assert_eq!(p.dm.len(), m * blocks, "chart_rows: dm length");
    let mut rows = vec![0f32; m * k];
    for r in 0..m {
        for b in 0..blocks {
            let dmw = p.dm[b * m + r];
            let d = f16_to_f32((dmw & 0xffff) as u16);
            let lo = f16_to_f32((dmw >> 16) as u16);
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

/// `serve::gpu::quant_act` (the chain's host activation quantise), mirrored for an arbitrary
/// width: per-32-block absmax/127 (scale 1.0 on an all-zero block), round-half-away int8,
/// the dpw-deinterleaved word order, one true-f32 Σx and one f32 scale per block. The chain's
/// dpw is 1 (every chart carrier is Q8, pack 4), asserted at its build.
fn quant_act_like(v: &[f64], dpw: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let n = v.len();
    assert!(
        n.is_multiple_of(32),
        "quant_act_like: width {n} not whole 32-blocks"
    );
    let blocks = n / 32;
    let mut q8 = vec![0i8; n];
    let mut sums = vec![0f32; blocks];
    let mut scales = vec![0f32; blocks];
    for bl in 0..blocks {
        let seg = &v[bl * 32..bl * 32 + 32];
        let mx = seg.iter().fold(0f64, |a, &x| a.max(x.abs()));
        let s = if mx > 0.0 { mx as f32 / 127.0 } else { 1.0 };
        sums[bl] = seg.iter().sum::<f64>() as f32;
        scales[bl] = s;
        for (q, &x) in q8[bl * 32..bl * 32 + 32].iter_mut().zip(seg) {
            *q = ((x as f32) / s).round() as i8;
        }
    }
    let mut words = vec![0u32; n / 4];
    for (c, wslot) in words.iter_mut().enumerate() {
        let (cc, ll) = (c / dpw, c % dpw);
        let base0 = cc * 4 * dpw;
        let mut word = 0u32;
        for j in 0..4 {
            word |= ((q8[base0 + ll + j * dpw] as u8) as u32) << (j * 8);
        }
        *wslot = word;
    }
    (words, sums, scales)
}

/// # Safety
/// Vulkan buffer creation + mapping; the pointer is valid for the process lifetime.
unsafe fn mapped(vk: &Vk, bytes: usize) -> (Handle, *mut u8) {
    let (b, mem) = vk
        .buffer(
            bytes.max(4) as u64,
            BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
        .expect("gpu(qwen4): host-visible window refused");
    (b, vk.map(mem).cast::<u8>())
}

/// # Safety
/// Command-buffer recording over live pipelines/descriptor sets.
unsafe fn record(vk: &Vk, steps: &[&Step]) -> CommandBuffer {
    let cb = vk.reusable_command_buffer();
    vk.begin(cb);
    for s in steps {
        rec_step(vk, cb, s);
    }
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    cb
}

/// One standalone chart gemv — the chain's `make_gemv` stage 1 (+ its stage-2 F32 reduce
/// where split-K needs one), recorded once; the inputs are the mapped windows `run` writes.
struct GemvPlan {
    name: String,
    m: u32,
    k: u32,
    xq: (Handle, *mut u8),
    xs: (Handle, *mut u8),
    sx: (Handle, *mut u8),
    y: (Handle, *mut u8),
    cb: CommandBuffer,
}

impl GemvPlan {
    /// # Safety
    /// Vulkan pipeline/descriptor/command-buffer creation over a live `GpuCtx`.
    unsafe fn build(
        g: &GpuCtx,
        name: &str,
        chart: (Vec<u32>, Vec<u32>),
        m: u32,
        k: u32,
        fold: bool,
    ) -> GemvPlan {
        let s = segs(m, k / 32);
        let lw = local_wg();
        let wb = g.up_u32(&chart.0);
        let dmb = g.up_u32(&chart.1);
        let xq = mapped(g.vk, k as usize / 4 * 4);
        let xs = mapped(g.vk, k as usize / 32 * 4);
        let sx = mapped(g.vk, k as usize / 32 * 4);
        let y = mapped(g.vk, m as usize * 4);
        // out1: with fold=true the s·m partial rows land in `y` for the consumer to fold (the
        // chain's gateup); with fold=false they land in scratch and this harness reduces them
        // with the F32 reduce — the same ascending segment order the chain's fold consumers
        // use, so the final values match.
        let (parts, out1) = if s > 1 && !fold {
            let parts = g.up_f32(&vec![0f32; (s * m) as usize]);
            (Some(parts), parts)
        } else {
            (None, y.0)
        };
        let s1 = make_step_named(
            g,
            &gemv_dp4a_dyn_bytes_sc(m, k, lw, s, Carrier::Q8, false),
            &[wb, xq.0, out1, dmb, xs.0, sx.0],
            m.div_ceil(lw),
            s,
            "segacc_s1",
        );
        let mut steps = vec![s1];
        if let Some(parts) = parts {
            let ones = g.up_f32(&vec![1f32; s as usize]);
            steps.push(make_step_named(
                g,
                &gemv_bytes(m, s, lw, 1, Carrier::F32),
                &[parts, ones, y.0],
                m.div_ceil(lw),
                1,
                "segacc_s2",
            ));
        }
        let refs: Vec<&Step> = steps.iter().collect();
        let cb = record(g.vk, &refs);
        // the recorded cbs hold their descriptor sets — the nodes are kept alive by forget,
        // the dense/qwen4 chains' own convention
        std::mem::forget(steps);
        GemvPlan {
            name: name.to_string(),
            m,
            k,
            xq,
            xs,
            sx,
            y,
            cb,
        }
    }

    /// # Safety
    /// Submits the recorded command buffer; the mapped windows are coherent.
    unsafe fn run(&self, vk: &Vk, x: &[f64]) -> Vec<f32> {
        assert_eq!(x.len(), self.k as usize, "{}: input width", self.name);
        let (words, sums, scales) = quant_act_like(x, 1);
        std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), self.xq.1, words.len() * 4);
        std::ptr::copy_nonoverlapping(sums.as_ptr().cast::<u8>(), self.xs.1, sums.len() * 4);
        std::ptr::copy_nonoverlapping(scales.as_ptr().cast::<u8>(), self.sx.1, scales.len() * 4);
        vk.submit_wait(self.cb);
        std::slice::from_raw_parts(self.y.1.cast::<f32>(), self.m as usize).to_vec()
    }
}

/// One standalone `gemv_actq` gemv — the chain's `make_actq_gemv` at `ActQ::Copy` (the
/// activation is quantised INSIDE the kernel) + the chain's `o_seg_reduce` where split-K
/// needs one. The f32 source is the mapped window `run` writes.
struct ActqPlan {
    name: String,
    m: u32,
    k: u32,
    src: (Handle, *mut u8),
    y: (Handle, *mut u8),
    cb: CommandBuffer,
}

impl ActqPlan {
    /// # Safety
    /// Vulkan pipeline/descriptor/command-buffer creation over a live `GpuCtx`.
    unsafe fn build(
        g: &GpuCtx,
        name: &str,
        chart: (Vec<u32>, Vec<u32>),
        m: u32,
        k: u32,
    ) -> ActqPlan {
        let s = segs(m, k / 32);
        let wb = g.up_u32(&chart.0);
        let dmb = g.up_u32(&chart.1);
        let src = mapped(g.vk, k as usize * 4);
        let y = mapped(g.vk, m as usize * 4);
        let (parts, out1) = if s > 1 {
            let parts = g.up_f32(&vec![0f32; (s * m) as usize]);
            (Some(parts), parts)
        } else {
            (None, y.0)
        };
        let s1 = make_step_named(
            g,
            &gemv_actq_bytes_sc(m, k, s, Carrier::Q8, ActQ::Copy, false),
            &[wb, src.0, out1, dmb],
            m.div_ceil(256), // the actq gemv forces LocalSize 256 (its FWG)
            s,
            "segacc_actq_s1",
        );
        let mut steps = vec![s1];
        if let Some(parts) = parts {
            let ones = g.up_f32(&vec![1f32; s as usize]);
            steps.push(make_step_named(
                g,
                &gemv_bytes(m, s, local_wg(), 1, Carrier::F32),
                &[parts, ones, y.0],
                m.div_ceil(local_wg()),
                1,
                "segacc_actq_s2",
            ));
        }
        let refs: Vec<&Step> = steps.iter().collect();
        let cb = record(g.vk, &refs);
        std::mem::forget(steps);
        ActqPlan {
            name: name.to_string(),
            m,
            k,
            src,
            y,
            cb,
        }
    }

    /// # Safety
    /// Submits the recorded command buffer; the mapped windows are coherent.
    unsafe fn run(&self, vk: &Vk, src: &[f32]) -> Vec<f32> {
        assert_eq!(src.len(), self.k as usize, "{}: src width", self.name);
        std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), self.src.1, src.len() * 4);
        vk.submit_wait(self.cb);
        std::slice::from_raw_parts(self.y.1.cast::<f32>(), self.m as usize).to_vec()
    }
}

/// The shared expert's device half, the chain's FFN segment exactly: the gate/up gemv with
/// its split-K partials left for `silu_mul_q` to fold (the chain's fold=true shape), the
/// silu·mul requantise into the down gemv's activation chart, the down gemv with its stage-2
/// reduce into the readback row. `gateup` is the fold=false row plan for the gate/up row's
/// own values (the same sum `silu_mul_q` folds, in the same order).
struct SharedPlan {
    sdff: u32,
    gateup: GemvPlan,
    xq: (Handle, *mut u8),
    xs: (Handle, *mut u8),
    sx: (Handle, *mut u8),
    dsh: (Handle, *mut u8),
    cb: CommandBuffer,
}

impl SharedPlan {
    /// # Safety
    /// Vulkan pipeline/descriptor/command-buffer creation over a live `GpuCtx`.
    unsafe fn build(
        g: &GpuCtx,
        name: &str,
        gu_chart: (Vec<u32>, Vec<u32>),
        dn_chart: (Vec<u32>, Vec<u32>),
        hidden: u32,
        sdff: u32,
    ) -> SharedPlan {
        let gateup = GemvPlan::build(
            g,
            &format!("{name}.gateup"),
            (gu_chart.0.clone(), gu_chart.1.clone()),
            2 * sdff,
            hidden,
            false,
        );
        let s_gu = segs(2 * sdff, hidden / 32);
        let s_dn = segs(hidden, sdff / 32);
        let lw = local_wg();
        let guw = g.up_u32(&gu_chart.0);
        let gudm = g.up_u32(&gu_chart.1);
        let dnw = g.up_u32(&dn_chart.0);
        let dndm = g.up_u32(&dn_chart.1);
        let xq = mapped(g.vk, hidden as usize / 4 * 4);
        let xs = mapped(g.vk, hidden as usize / 32 * 4);
        let sx = mapped(g.vk, hidden as usize / 32 * 4);
        let gu = g.up_f32(&vec![0f32; (s_gu * 2 * sdff) as usize]);
        let xq2 = g.up_u32(&vec![0u32; sdff as usize / 4]);
        let xs2 = g.up_f32(&vec![0f32; sdff as usize / 32]);
        let sx2 = g.up_f32(&vec![0f32; sdff as usize / 32]);
        let dsh = mapped(g.vk, hidden as usize * 4);
        let parts = g.up_f32(&vec![0f32; (s_dn * hidden) as usize]);
        let ones = g.up_f32(&vec![1f32; s_dn as usize]);
        // the chain's four dispatches, the chain's bindings: silu_mul_q writes the words at
        // binding 2, the SCALE stream at binding 3 and the Σx stream at binding 4, and the
        // down gemv reads them back as (xs, sx) at bindings 4/5 — the exact pair order
        // `make_gemv`'s xs_sx binds.
        let gu_s1 = make_step_named(
            g,
            &gemv_dp4a_dyn_bytes_sc(2 * sdff, hidden, lw, s_gu, Carrier::Q8, false),
            &[guw, xq.0, gu, gudm, xs.0, sx.0],
            (2 * sdff).div_ceil(lw),
            s_gu,
            "segacc_gu_s1",
        );
        let silu = make_step_named(
            g,
            &silu_mul_q_fold_bytes(sdff, sdff, 1, s_gu),
            &[gu, gu, xq2, sx2, xs2],
            1,
            1,
            "segacc_silu",
        );
        let dn_s1 = make_step_named(
            g,
            &gemv_dp4a_dyn_bytes_sc(hidden, sdff, lw, s_dn, Carrier::Q8, false),
            &[dnw, xq2, parts, dndm, xs2, sx2],
            hidden.div_ceil(lw),
            s_dn,
            "segacc_dn_s1",
        );
        let dn_s2 = make_step_named(
            g,
            &gemv_bytes(hidden, s_dn, lw, 1, Carrier::F32),
            &[parts, ones, dsh.0],
            hidden.div_ceil(lw),
            1,
            "segacc_dn_s2",
        );
        let steps = vec![gu_s1, silu, dn_s1, dn_s2];
        let refs: Vec<&Step> = steps.iter().collect();
        let cb = record(g.vk, &refs);
        std::mem::forget(steps);
        SharedPlan {
            sdff,
            gateup,
            xq,
            xs,
            sx,
            dsh,
            cb,
        }
    }

    /// The fold path's readback row (the down gemv's output, BEFORE the shared gate).
    ///
    /// # Safety
    /// Submits the recorded command buffer; the mapped windows are coherent.
    unsafe fn run_down(&self, vk: &Vk, fmixed: &[f64]) -> Vec<f32> {
        let (words, sums, scales) = quant_act_like(fmixed, 1);
        std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), self.xq.1, words.len() * 4);
        std::ptr::copy_nonoverlapping(sums.as_ptr().cast::<u8>(), self.xs.1, sums.len() * 4);
        std::ptr::copy_nonoverlapping(scales.as_ptr().cast::<u8>(), self.sx.1, scales.len() * 4);
        vk.submit_wait(self.cb);
        std::slice::from_raw_parts(self.dsh.1.cast::<f32>(), self.gateup.k as usize).to_vec()
    }
}

/// The walk's per-segment measurements, printed per position and summarised at the end.
struct Rows {
    v: Vec<(String, usize, f64, f64, f64)>, // name, pos, maxabs, rel, scale
}

/// One delta-net layer's standalone plans: the four fold projections and the actq output.
type DnPlans = Vec<Option<(GemvPlan, GemvPlan, GemvPlan, GemvPlan, ActqPlan)>>;

fn diff<F: Copy + Into<f64>>(dev: &[F], cpu: &[f64]) -> (f64, f64, f64) {
    assert_eq!(dev.len(), cpu.len(), "row width");
    let scale = cpu.iter().fold(0f64, |a, &v| a.max(v.abs()));
    let maxabs = dev
        .iter()
        .zip(cpu)
        .map(|(&d, &c)| (d.into() - c).abs())
        .fold(0f64, f64::max);
    (maxabs, maxabs / scale.max(1e-9), scale)
}

/// # Safety
/// Reads a tap file the reference walk just wrote.
fn tap(dir: &std::path::Path, name: &str, want: usize) -> Vec<f32> {
    let bytes = std::fs::read(dir.join(format!("{name}.f32")))
        .unwrap_or_else(|e| panic!("tap {name}: {e}"));
    let v: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(v.len(), want, "tap {name}: width");
    v
}

fn tap_clean(dir: &std::path::Path) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args
        .first()
        .cloned()
        .expect("usage: qwen4_segacc <model.gguf> [tmax] [targets e.g. 0,1,2,100,550,2154]");
    let tmax: u32 = args
        .get(1)
        .map(|s| s.parse().expect("tmax is a u32"))
        .unwrap_or(4096);
    let mut targets: Vec<usize> = args
        .get(2)
        .map(|s| {
            s.split(',')
                .map(|p| p.parse().expect("target is a position"))
                .collect()
        })
        .unwrap_or_else(|| vec![0, 1, 2, 100, 550, 2154]);
    targets.sort_unstable();
    targets.dedup();
    if std::env::var_os("SERVEFOLD_VRAM_POOL").is_some() {
        eprintln!(
            "[segacc-run] SERVEFOLD_VRAM_POOL is set — unset it: the served chain's default \
(routed top-k at the host seam) is what every row below compares"
        );
    }
    // the tap dir must be armed BEFORE the first cpu_step: the tap module reads it once
    let tapdir = std::env::var_os("PEWEE_TAP_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/tmp/qwen4_segacc_tap"));
    std::fs::create_dir_all(&tapdir).expect("tap dir");
    std::env::set_var("PEWEE_TAP_DIR", &tapdir);

    let t0 = std::time::Instant::now();
    let m = load_model_qwen4exp_gguf(&path, Carrier::Q4, false);
    let c = &m.cfg;
    eprintln!(
        "[segacc-run] model {path}: layers {} hc {} vocab {} in {:.1} s",
        m.layers.len(),
        c.hc,
        c.vocab,
        t0.elapsed().as_secs_f64()
    );
    let (hidden, vocab) = (c.hidden as u32, c.vocab.max(1) as u32);
    let filler = 42usize % vocab as usize;

    // the served chain (unchanged) and the CPU reference walk, in lockstep
    let mut g = GpuDecode::new(&m, tmax).expect("the qwen4 device context builds");
    let mut host = Qwen4Host::new(c);
    let mut reft = Qwen4State::new(c);

    // the standalone segment harness (the isolation pattern)
    let vk = unsafe { Vk::load() }.expect("Vulkan device for the segment harness");
    let (stage_buf, stage_mem) = unsafe {
        vk.buffer(
            STAGE_CAP as u64,
            BUFFER_USAGE_TRANSFER_SRC,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
    }
    .expect("stage buffer");
    let gpu = GpuCtx {
        vk: &vk,
        stage_buf,
        stage_ptr: unsafe { vk.map(stage_mem) }.cast::<u8>(),
        alloc: std::cell::Cell::new(0),
        charts: std::cell::Cell::new(0),
        tl_taken: std::cell::Cell::new(0),
        disk_bytes: std::cell::Cell::new(0),
        publish_level: false,
    };

    // ── build the per-layer plans ──
    let mut dn_plans: DnPlans = Vec::with_capacity(m.layers.len());
    let mut attn_plans: Vec<Option<(GemvPlan, GemvPlan, GemvPlan)>> =
        Vec::with_capacity(m.layers.len());
    let mut shared_plans: Vec<Option<SharedPlan>> = Vec::with_capacity(m.layers.len());
    for (li, lw) in m.layers.iter().enumerate() {
        if let Some(dnw) = &lw.dn {
            let name = format!("L{li} dn");
            unsafe {
                dn_plans.push(Some((
                    GemvPlan::build(
                        &gpu,
                        &format!("{name}.qkv"),
                        device_chart(&dnw.qkv),
                        dnw.qkv.m as u32,
                        dnw.qkv.k as u32,
                        false,
                    ),
                    GemvPlan::build(
                        &gpu,
                        &format!("{name}.z"),
                        device_chart(&dnw.z),
                        dnw.z.m as u32,
                        dnw.z.k as u32,
                        false,
                    ),
                    GemvPlan::build(
                        &gpu,
                        &format!("{name}.beta"),
                        device_chart(&dnw.beta),
                        dnw.beta.m as u32,
                        dnw.beta.k as u32,
                        false,
                    ),
                    GemvPlan::build(
                        &gpu,
                        &format!("{name}.alpha"),
                        device_chart(&dnw.alpha),
                        dnw.alpha.m as u32,
                        dnw.alpha.k as u32,
                        false,
                    ),
                    ActqPlan::build(
                        &gpu,
                        &format!("{name}.out"),
                        device_chart(&dnw.out),
                        dnw.out.m as u32,
                        dnw.out.k as u32,
                    ),
                )));
            }
            attn_plans.push(None);
        } else {
            let name = format!("L{li} attn");
            unsafe {
                attn_plans.push(Some((
                    GemvPlan::build(
                        &gpu,
                        &format!("{name}.qkv"),
                        device_chart(&lw.qkv),
                        lw.qkv.m as u32,
                        lw.qkv.k as u32,
                        false,
                    ),
                    GemvPlan::build(
                        &gpu,
                        &format!("{name} idx.k"),
                        device_chart(&lw.idx.as_ref().expect("fixture indexer").k),
                        lw.idx.as_ref().unwrap().k.m as u32,
                        lw.idx.as_ref().unwrap().k.k as u32,
                        false,
                    ),
                    GemvPlan::build(
                        &gpu,
                        &format!("{name} idx.q"),
                        device_chart(&lw.idx.as_ref().unwrap().q),
                        lw.idx.as_ref().unwrap().q.m as u32,
                        lw.idx.as_ref().unwrap().q.k as u32,
                        false,
                    ),
                )));
            }
            dn_plans.push(None);
        }
        let shp = lw.shared.as_ref().map(|sh| unsafe {
            SharedPlan::build(
                &gpu,
                &format!("L{li} shared"),
                device_chart(&sh.gateup),
                device_chart(&sh.down),
                hidden,
                c.shared_dff as u32,
            )
        });
        shared_plans.push(shp);
    }
    let head_lm = m.lm.as_ref().unwrap_or(&m.embed);
    let head = unsafe {
        GemvPlan::build(
            &gpu,
            "head",
            device_chart(head_lm),
            head_lm.m as u32,
            head_lm.k as u32,
            false,
        )
    };
    eprintln!(
        "[segacc-run] plans built in {:.1} s ({} device-local chart bytes)",
        t0.elapsed().as_secs_f64(),
        gpu.alloc.get()
    );
    eprintln!(
        "[segacc-note] host seams (embedding, PLE, hc mix/combine, router, shared gate, \
argmax) run the CPU path's own f64 functions on both sides of the served chain — 0 by \
construction; not table rows"
    );
    eprintln!(
        "[segacc-note] attn o projection + flash step: the CPU reference attn_step \
(src/serve/model/qwen4.rs) and the flash's own input (the attention core output) are \
pub(crate)/internal — no same-input comparison is reachable from example code; NOT measured"
    );
    eprintln!(
        "[segacc-note] indexer scorer + cut: the CPU reference qsa_select/qsa_pooled_key \
(src/serve/model/qwen4.rs:529/459) is pub(crate); the device scores and kept list are the \
chain's private buffers — the cut's index diff needs both sides; NOT measured"
    );
    eprintln!(
        "[segacc-note] delta-net conv+silu, gate normalisation, delta rule (state and \
readout): the CPU reference is deltanet_core's interior (pub(crate)); the device state lives \
in the chain's private recur buffers — NOT measured; the carried-state question is answered \
by the [segacc-chain]/[segacc-hc] rows across positions"
    );
    eprintln!(
        "[segacc-note] activation-diet dial: none exists for this chain — ActQ's variants are \
structural (which activation precedes the gemv), quant_act is fixed, and the SERVEFOLD_GPU_* \
dials are load/debug/dispatch; reported in the receipt, no dial added"
    );

    // ── the walk ──
    let mut rows = Rows { v: Vec::new() };
    let last = *targets.last().expect("targets");
    assert!(last < tmax as usize, "target {last} past tmax {tmax}");
    let mut since_progress = 0usize;
    let mut t_block = std::time::Instant::now();
    for pos in 0..=last {
        let tok = if pos == 0 { 7 % vocab as usize } else { filler };
        let cpu = cpu_step_qwen4exp(&m, &mut reft, tok);
        let dev_logits = g.step_qwen4(&m, &mut host, tok, true).to_vec();
        if targets.binary_search(&pos).is_ok() {
            // the whole-chain row: the served chain's logits against the CPU reference's
            let (ma, rel, scale) = diff(&dev_logits, &cpu);
            eprintln!("[segacc-chain] pos {pos} maxabs {ma:.3e} rel {rel:.3e} scale {scale:.3e}");
            rows.v
                .push(("CHAIN logits".to_string(), pos, ma, rel, scale));
            // the carried state: the residual streams the next step consumes, both sides
            let (ma, rel, scale) = diff(&host.hc, &reft.hc);
            eprintln!("[segacc-hc] pos {pos} maxabs {ma:.3e} rel {rel:.3e} scale {scale:.3e}");
            rows.v
                .push(("CHAIN hc streams".to_string(), pos, ma, rel, scale));

            let hidden_us = hidden as usize;
            for li in 0..m.layers.len() {
                let lw = &m.layers[li];
                let mixed = tap(&tapdir, &format!("t{pos}_l{li}_mixed"), hidden_us);
                let mixed_f64: Vec<f64> = mixed.iter().map(|&v| v as f64).collect();
                if let Some((qkv, z, beta, alpha, out)) = &dn_plans[li] {
                    unsafe {
                        for (p, nm) in [
                            (qkv, "dn.qkv"),
                            (z, "dn.z"),
                            (beta, "dn.beta"),
                            (alpha, "dn.alpha"),
                        ] {
                            let y = p.run(&vk, &mixed_f64);
                            let proj = match nm {
                                "dn.qkv" => &lw.dn.as_ref().unwrap().qkv,
                                "dn.z" => &lw.dn.as_ref().unwrap().z,
                                "dn.beta" => &lw.dn.as_ref().unwrap().beta,
                                _ => &lw.dn.as_ref().unwrap().alpha,
                            };
                            let r = cpu_matvec_pub(proj, &mixed_f64);
                            let (ma, rel, scale) = diff(&y, &r);
                            eprintln!("[segacc] pos {pos} L{li} {nm} maxabs {ma:.3e} rel {rel:.3e} scale {scale:.3e}");
                            rows.v.push((format!("L{li} {nm}"), pos, ma, rel, scale));
                        }
                        let oo = tap(&tapdir, &format!("t{pos}_l{li}_dn_oo"), out.k as usize);
                        let y = out.run(&vk, &oo);
                        let oo_f64: Vec<f64> = oo.iter().map(|&v| v as f64).collect();
                        let r = cpu_matvec_pub(&lw.dn.as_ref().unwrap().out, &oo_f64);
                        let (ma, rel, scale) = diff(&y, &r);
                        eprintln!("[segacc] pos {pos} L{li} dn.out maxabs {ma:.3e} rel {rel:.3e} scale {scale:.3e}");
                        rows.v.push((format!("L{li} dn.out"), pos, ma, rel, scale));
                    }
                }
                if let Some((qkv, ik, iq)) = &attn_plans[li] {
                    let ix = lw.idx.as_ref().expect("fixture indexer");
                    unsafe {
                        for (p, nm, proj) in [
                            (qkv, "attn.qkv(+gate)", &lw.qkv),
                            (ik, "idx.k", &ix.k),
                            (iq, "idx.q", &ix.q),
                        ] {
                            let y = p.run(&vk, &mixed_f64);
                            let r = cpu_matvec_pub(proj, &mixed_f64);
                            let (ma, rel, scale) = diff(&y, &r);
                            eprintln!("[segacc] pos {pos} L{li} {nm} maxabs {ma:.3e} rel {rel:.3e} scale {scale:.3e}");
                            rows.v.push((format!("L{li} {nm}"), pos, ma, rel, scale));
                        }
                    }
                }
                if let Some(sh) = &shared_plans[li] {
                    let fmixed = tap(&tapdir, &format!("t{pos}_l{li}_fmixed"), hidden_us);
                    let fmixed_f64: Vec<f64> = fmixed.iter().map(|&v| v as f64).collect();
                    let sw = lw.shared.as_ref().unwrap();
                    unsafe {
                        // the gate/up row: the chain's gemv against the reference matvec
                        let y = sh.gateup.run(&vk, &fmixed_f64);
                        let gu = cpu_matvec_pub(&sw.gateup, &fmixed_f64);
                        let (ma, rel, scale) = diff(&y, &gu);
                        eprintln!("[segacc] pos {pos} L{li} shared.gateup maxabs {ma:.3e} rel {rel:.3e} scale {scale:.3e}");
                        rows.v
                            .push((format!("L{li} shared.gateup"), pos, ma, rel, scale));
                        // the down row: the chain's fold path (gateup partials → silu_mul_q's
                        // requantise → down gemv) against the reference swiglu mirrored from
                        // cpu_ffn's shared block (silu(gate)·up, then the down matvec)
                        let dsh = sh.run_down(&vk, &fmixed_f64);
                        let sdff = sh.sdff as usize;
                        let a: Vec<f64> = (0..sdff)
                            .map(|i| gu[i] / (1.0 + (-gu[i]).exp()) * gu[sdff + i])
                            .collect();
                        let r = cpu_matvec_pub(&sw.down, &a);
                        let (ma, rel, scale) = diff(&dsh, &r);
                        eprintln!("[segacc] pos {pos} L{li} shared.down maxabs {ma:.3e} rel {rel:.3e} scale {scale:.3e}");
                        rows.v
                            .push((format!("L{li} shared.down"), pos, ma, rel, scale));
                    }
                }
            }
            // the head: the served chain's lm gemv against the reference matvec, both on the
            // CPU walk's own mixed head vector
            let hn = tap(&tapdir, &format!("t{pos}_head"), hidden_us);
            let hn_f64: Vec<f64> = hn.iter().map(|&v| v as f64).collect();
            unsafe {
                let y = head.run(&vk, &hn_f64);
                let r = cpu_matvec_pub(head_lm, &hn_f64);
                let (ma, rel, scale) = diff(&y, &r);
                eprintln!(
                    "[segacc] pos {pos} head maxabs {ma:.3e} rel {rel:.3e} scale {scale:.3e}"
                );
                rows.v.push(("head".to_string(), pos, ma, rel, scale));
            }
        }
        tap_clean(&tapdir);
        since_progress += 1;
        if since_progress >= 256 {
            eprintln!(
                "[segacc-run] pos {pos} |{since_progress} steps avg {:.0} ms/step",
                t_block.elapsed().as_secs_f64() * 1e3 / since_progress as f64
            );
            since_progress = 0;
            t_block = std::time::Instant::now();
        }
    }

    // ── the summary: per segment, the relative error at pos 0 and its worst over the walk ──
    eprintln!("[segacc-run] done at pos {}", host.pos);
    let mut names: Vec<String> = rows.v.iter().map(|(n, _, _, _, _)| n.clone()).collect();
    names.sort_unstable();
    names.dedup();
    eprintln!("[segacc-sum] segment | rel @pos0 | worst rel (pos)");
    for n in &names {
        let at0 = rows
            .v
            .iter()
            .find(|(nm, p, _, _, _)| nm == n && *p == 0)
            .map(|(_, _, _, rel, _)| *rel);
        let worst = rows
            .v
            .iter()
            .filter(|(nm, _, _, _, _)| nm == n)
            .max_by(|a, b| a.3.total_cmp(&b.3))
            .unwrap();
        let at0s = at0
            .map(|r| format!("{r:.3e}"))
            .unwrap_or_else(|| "-".to_string());
        eprintln!(
            "[segacc-sum] {n} | {at0s} | {:.3e} (pos {}){}",
            worst.3,
            worst.1,
            if at0.is_some_and(|r| r > 1e-3) {
                "  >1e-3 AT POS 0"
            } else {
                ""
            }
        );
    }
    // the clean shutdown (examples/qwen4_gpuprof.rs has the note): skip the loader teardown.
    {
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
    }
    unsafe { libc::_exit(0) };
}
