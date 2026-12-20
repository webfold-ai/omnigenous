//! The Bonsai 2.5-27B as-stored path on the DEVICE, on apeiron's kernels (Orca item 523).
//!
//! Every kernel is apeiron's, by dependency at the pinned revision: the norms, the activation
//! quantizer, the SiLU·up and the residual add from apeiron::gpu::nn, the GDN recurrence
//! (conv+SiLU, the L2 norms, the per-head scalars, the delta rule, the gated norm) from
//! apeiron::gpu::nn::deltanet, and the integer-dot gemv over the file's own 128-weight scale
//! group from apeiron::gpu::simt::dp4a::gemv_dp4a_pq2_module — the chart fold in its native form,
//! d·(Σ q·x) − d·(Σ x) per group, the chart laid out by apeiron::engine::pq2_0_chart_layout
//! (super::chart): 2.125 bpw, the chart that fits the 8 GB card. Nothing here emits SPIR-V.
//!
//! The fold is apeiron's too, and it runs on the HOST: apeiron's device fold
//! (`gpu::simt::hadamard::fwht_fixed_module`) works on i64 words and carries no f32→Q32.32 /
//! Q32→f32 glue kernel at the pinned revision, so each normed activation is rotated through the
//! CPU path's own HadamardFold::fold_activation (apeiron's exact integer engine::fwht_fixed) in
//! the host-visible buffer the norm wrote, and the folded activation is what the device's int8
//! chart is cut from (the two glue kernels are item 573's). The GDN's two small F32 projections
//! (ssm_beta, ssm_alpha, 48 rows each, not folded) are the host's dot products on the same normed
//! activation. The cost of those host passes is measured and reported with the rows. The laws
//! hold throughout: the rotation is applied to the activation, the kernel is the signed fold over
//! the stored codes, and no code on this path forms a weight value.
//!
//! One decode step is a sequence of submits per block; the attention block's read (QK norms,
//! RoPE, the softmax over the host K/V cache) stays on the host, as in the first chain.

use std::collections::HashMap;

use apeiron::gpu::nn::add_inplace_bytes;
use apeiron::gpu::nn::deltanet_conv_silu_bytes;
use apeiron::gpu::nn::deltanet_gate_norm_bytes;
use apeiron::gpu::nn::deltanet_gk_bytes;
use apeiron::gpu::nn::deltanet_l2_heads_bytes;
use apeiron::gpu::nn::deltanet_rule_bytes;
use apeiron::gpu::nn::quantize_vec_bytes;
use apeiron::gpu::nn::rmsnorm_add_seg_bytes;
use apeiron::gpu::nn::silu_mul_bytes;
use apeiron::gpu::simt::dp4a::gemv_dp4a_pq2_bytes;
use apeiron::gpu::simt::hadamard::pack_signs;
use apeiron::gpu::simt::rmsnorm_bytes;
use apeiron::gpu::simt::Carrier;
use apeiron::gpu::{Buffer, DescriptorSet, Dispatch, Gpu, Pipeline};
use rayon::prelude::*;

use super::chart;
use super::stored::AsStoredModel;
use super::stored::DnShape;
use crate::serve::gguf::Gguf;
use crate::serve::gguf::GGML_TYPE_PQ2_0;
use crate::serve::HadamardFold;

const LOCAL: u32 = 128;
const SILU_LOCAL: u32 = 256;
const NEG_BIG: f64 = -1.0e30;
/// The Q2 chart's weight words per 32-block, the quantizer's dpw.
const DPW: u32 = Carrier::Q2.pack() / 4;

/// One projection on the device: the chart's two faces and its shape.
#[derive(Clone, Copy)]
struct Proj {
    w: Buffer,
    dm: Buffer,
    m: usize,
    k: usize,
}

/// One input width's int8 activation chart: the packed codes, the per-32 scales and sums.
#[derive(Clone, Copy)]
struct Chart {
    xq: Buffer,
    sx: Buffer,
    xs: Buffer,
}

/// Where a fold lives: the host-visible, normed activation (one row of width k), the fold's
/// contract for it (a folded tensor name of that width, the grouped shape).
#[derive(Clone, Copy)]
struct FoldSite {
    ptr: *mut u8,
    k: usize,
    grouped: Option<(usize, usize, usize)>,
    name: &'static str,
}

/// A quantize site: the host rotates the activation in place, then the device cuts its chart
/// (one workgroup).
#[derive(Clone, Copy)]
struct Quant {
    pipe: Pipeline,
    dset: DescriptorSet,
    fold: FoldSite,
    /// The fold on the DEVICE, when the site has one (the as-stored path's default): the three
    /// apeiron kernels replace the host rotation. `None` for the grouped `ssm_out` gather, whose
    /// permutation has no kernel yet - that site stays the host fold, the fallback-only seam.
    dev: Option<DevFold>,
}

/// The fold on the device: apeiron's `f32_to_q32_module` (the activation's exact Q32.32 image),
/// `fwht_fixed` (the exact integer Walsh-Hadamard with the fold's signs) and `q32_to_f32_module`
/// (the readout). The same three steps the host performs (`to_fixed -> fwht_fixed -> from_fixed`),
/// so the folded activation is the host's by construction; the Q32 words live in one device
/// buffer per site and the status word is apeiron's own refusal channel (non-finite, out of
/// range), read after the submit exactly as the host fold's `Err` would be.
#[derive(Clone, Copy)]
struct DevFold {
    to_q32: Pipeline,
    s_to_q32: DescriptorSet,
    g_to_q32: (u32, u32),
    fwht: Pipeline,
    s_fwht: DescriptorSet,
    g_fwht: (u32, u32),
    to_f32: Pipeline,
    s_to_f32: DescriptorSet,
    g_to_f32: (u32, u32),
    /// apeiron's status word (host-visible): 1 non-finite, 2 out of range, 0 both valid
    status: *mut u32,
    name: &'static str,
}

impl Quant {
    /// The host fold (apeiron's fwht_fixed through the CPU path), then the quantize dispatch.
    fn push(self, list: &mut Vec<Dispatch>, fold: &HadamardFold) -> Result<f64, String> {
        if let Some(dev) = self.dev {
            // the fold on the device, in one dispatch list: convert, rotate, convert back. The
            // quantize below reads the same f32 row the host fold would have written.
            list.push(Dispatch {
                pipe: dev.to_q32,
                dset: dev.s_to_q32,
                groups: dev.g_to_q32,
            });
            list.push(Dispatch {
                pipe: dev.fwht,
                dset: dev.s_fwht,
                groups: dev.g_fwht,
            });
            list.push(Dispatch {
                pipe: dev.to_f32,
                dset: dev.s_to_f32,
                groups: dev.g_to_f32,
            });
            list.push(Dispatch {
                pipe: self.pipe,
                dset: self.dset,
                groups: (1, 1),
            });
            return Ok(0.0);
        }
        let t0 = std::time::Instant::now();
        let site = self.fold;
        let x = unsafe { std::slice::from_raw_parts_mut(site.ptr.cast::<f32>(), site.k) };
        fold.fold_activation(site.name, site.k, x, site.grouped)?;
        let us = t0.elapsed().as_secs_f64() * 1e6;
        list.push(Dispatch {
            pipe: self.pipe,
            dset: self.dset,
            groups: (1, 1),
        });
        Ok(us)
    }
}

/// A projection's gemv site: apeiron's Q2 chart gemv over the activation chart.
#[derive(Clone, Copy)]
struct Gemv {
    pipe: Pipeline,
    dset: DescriptorSet,
    groups: (u32, u32),
}

impl Gemv {
    fn push(self, list: &mut Vec<Dispatch>) {
        list.push(Dispatch {
            pipe: self.pipe,
            dset: self.dset,
            groups: self.groups,
        });
    }
}

#[derive(Clone, Copy)]
struct FfnG {
    gate: Proj,
    up: Proj,
    down: Proj,
    ln2: Buffer,
}

/// Per-FFN dispatch sites: the pipelines are shared, the sets bind this layer's buffers.
#[derive(Clone, Copy)]
struct FfnSets {
    n2: DescriptorSet,
    gate: Gemv,
    up: Gemv,
    down: Gemv,
}

#[derive(Clone, Copy)]
struct GdnG {
    /// ssm_beta and ssm_alpha as the file holds them, [n_embd, n_v_heads] k-major: the host's
    /// two small projections
    beta: &'static [f32],
    alpha: &'static [f32],
    convw: Buffer,
    convst: Buffer,
    recur: Buffer,
    dtb: Buffer,
    av: Buffer,
    ng: Buffer,
    ffn: FfnG,
    s: GdnSets,
}

#[derive(Clone, Copy)]
struct GdnSets {
    n1_first: DescriptorSet,
    n1: DescriptorSet,
    qkv: Gemv,
    z: Gemv,
    conv: DescriptorSet,
    l2q: DescriptorSet,
    l2k: DescriptorSet,
    gk: DescriptorSet,
    rule: DescriptorSet,
    gn: DescriptorSet,
    out: Gemv,
}

#[derive(Clone, Copy)]
struct AttnG {
    ffn: FfnG,
    s: AttnSets,
}

#[derive(Clone, Copy)]
struct AttnSets {
    n1_first: DescriptorSet,
    n1: DescriptorSet,
    q: Gemv,
    k: Gemv,
    v: Gemv,
    o: Gemv,
}

/// Pipelines are shared, the sets bind this layer's buffers.
struct Pipes {
    gemv: HashMap<(usize, usize), Pipeline>,
    q: HashMap<usize, Pipeline>,
    /// the device fold's Q32.32 glue, keyed by the activation width
    to_q32: HashMap<usize, Pipeline>,
    to_f32: HashMap<usize, Pipeline>,
    /// the exact integer rotation, one block per workgroup (the fold's block)
    fwht: Pipeline,
    norm: Pipeline,
    norm0: Pipeline,
    silu: Pipeline,
    conv: Pipeline,
    l2q: Pipeline,
    l2k: Pipeline,
    gk: Pipeline,
    rule: Pipeline,
    gn: Pipeline,
    /// res += d, in place
    add: Pipeline,
}

/// The host's K/V cache for one attention block (v1: the read is on the host).
struct HostKv {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// The whole forward on the device: the stored charts, the per-layer sites, the scratch, the
/// host K/V caches.
pub struct DeviceChain {
    gpu: Gpu,
    b: AsStoredModel,
    dn: DnShape,
    p: Pipes,
    kv: Vec<HostKv>,
    gdn: Vec<GdnG>,
    attn: Vec<AttnG>,
    gdn_at: Vec<Option<usize>>,
    attn_at: Vec<Option<usize>>,
    /// the residual stream (device)
    res: Buffer,
    /// the normed, then FOLDED activation (host-visible: the host rotates it in place between
    /// the norm's submit and the quantize's)
    x: Buffer,
    x_ptr: *mut u8,
    dny: Buffer,
    dnz: Buffer,
    /// the GDN readout, host-visible for the grouped fold on the host
    dno: Buffer,
    dno_ptr: *mut u8,
    /// the GDN's small projections' outputs (written by the host, read by the gk kernel)
    dnb: Buffer,
    dngv: Buffer,
    o: Buffer,
    g: Buffer,
    u: Buffer,
    /// the SiLU·up output, host-visible for the host fold
    gu: Buffer,
    gu_ptr: *mut u8,
    d: Buffer,
    /// the attention block's output, host-visible: the host writes it, folds it, the device
    /// quantizes it
    attn_out: Buffer,
    attn_ptr: *mut u8,
    q_out: Buffer,
    q_ptr: *mut u8,
    k_out: Buffer,
    k_ptr: *mut u8,
    v_out: Buffer,
    v_ptr: *mut u8,
    logits: Buffer,
    logits_ptr: *mut u8,
    qa: Chart,
    qc: Chart,
    qd: Chart,
    s_qa: Quant,
    s_qc: Quant,
    s_qc_attn: Quant,
    s_qd: Quant,
    s_silu: DescriptorSet,
    s_addres: DescriptorSet,
    s_final: DescriptorSet,
    s_head: Gemv,
    s_ffn: Vec<FfnSets>,
    /// run only the first n blocks, then the final norm and the head — the layer bisect
    /// against the CPU forward's HYBRID_LAYERS=n (diagnostic, None = the whole stack)
    pub limit: Option<usize>,
    /// per-stage device timing (one step with every dispatch timed alone), off by default
    profile: bool,
    prof: Vec<(&'static str, u32, f64)>,
    labels: HashMap<u64, &'static str>,
    device_bytes: usize,
    pub submits_last_step: usize,
    pub dispatches_last_step: usize,
    /// host microseconds of the last step: the folds and the two small projections
    pub host_us_last_step: f64,
    /// The device folds' apeiron status words (host-visible) and their site names: read after
    /// the step, the refusal channel the host fold's `Err` used to be.
    fold_sites: Vec<(*mut u32, &'static str)>,
}

fn bytes_of<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

fn read_f32(ptr: *mut u8, n: usize) -> Vec<f32> {
    unsafe { std::slice::from_raw_parts(ptr.cast::<f32>(), n) }.to_vec()
}

fn groups(m: usize, local: u32) -> (u32, u32) {
    ((m as u32).div_ceil(local), 1)
}

fn gemv_pipe(gpu: &Gpu, p: &mut Pipes, m: usize, k: usize) -> Pipeline {
    if let Some(x) = p.gemv.get(&(m, k)) {
        return *x;
    }
    // apeiron's PQ2_0 integer-dot gemv over the file's own 128-weight scale group: bindings W
    // (k-packed codes), XQ (the int8 activation chart), OUT, DM (one f16 d per group and row,
    // two rows per word), XS and SX (the per-32 sub-block sums and scales)
    let np = gpu.pipeline(&gemv_dp4a_pq2_bytes(m as u32, k as u32, LOCAL), 6);
    p.gemv.insert((m, k), np);
    np
}

fn q_pipe(gpu: &Gpu, p: &mut Pipes, k: usize) -> Pipeline {
    if let Some(x) = p.q.get(&k) {
        return *x;
    }
    let np = gpu.pipeline(&quantize_vec_bytes(k as u32, DPW), 4);
    p.q.insert(k, np);
    np
}

/// Bind a quantize site on the host-visible, normed activation at ptr (width k): the host folds
/// it under name (grouped when the GDN's ssm_out contract says so), the device cuts the chart c.
#[allow(clippy::too_many_arguments)]
fn quant_site(
    gpu: &Gpu,
    p: &mut Pipes,
    src: &Buffer,
    ptr: *mut u8,
    k: usize,
    grouped: Option<(usize, usize, usize)>,
    name: &'static str,
    c: &Chart,
    fold: &HadamardFold,
) -> Quant {
    let pipe = q_pipe(gpu, p, k);
    // the grouped ssm_out gather is a host permutation with no device kernel yet: that ONE site
    // keeps the host fold (the fallback-only seam the design names)
    let fwht = p.fwht;
    // `SERVEFOLD_BONSAI_HOST_FOLD=1` forces the host rotation: the A/B arm of the device fold,
    // so the same binary measures both sides under the same box load (the paired rows).
    let host_fold = std::env::var_os("SERVEFOLD_BONSAI_HOST_FOLD").is_some();
    // A width the host fold would refuse (a block that does not tile it, a missing sign vector
    // while the contract has signs) keeps the host fold, so the refusal is the host's own
    // message, not a silently truncated device dispatch.
    let dev = (!host_fold
        && grouped.is_none()
        && k.is_multiple_of(fold.block)
        && (fold.signs.is_empty() || fold.signs.iter().any(|(w, _)| *w == k)))
    .then(|| dev_fold_site(gpu, &mut p.to_q32, &mut p.to_f32, fwht, src, k, fold, name));
    Quant {
        pipe,
        dset: gpu.bind(&pipe, &[src, &c.xq, &c.sx, &c.xs]),
        fold: FoldSite {
            ptr,
            k,
            grouped,
            name,
        },
        dev,
    }
}

/// Bind the device fold for one activation row of width `k` over the host-visible buffer `src`:
/// `src` (f32) -> Q32.32 words -> the integer FWHT with the fold's signs -> back into `src`.
#[allow(clippy::too_many_arguments)]
fn dev_fold_site(
    gpu: &Gpu,
    to_q32_pipes: &mut HashMap<usize, Pipeline>,
    to_f32_pipes: &mut HashMap<usize, Pipeline>,
    fwht: Pipeline,
    src: &Buffer,
    k: usize,
    fold: &HadamardFold,
    name: &'static str,
) -> DevFold {
    let local = 256u32.min(k as u32);
    let to_q32 = *to_q32_pipes
        .entry(k)
        .or_insert_with(|| gpu.pipeline(&apeiron::gpu::nn::f32_to_q32_bytes(k as u32, local), 3));
    let to_f32 = *to_f32_pipes
        .entry(k)
        .or_insert_with(|| gpu.pipeline(&apeiron::gpu::nn::q32_to_f32_bytes(k as u32, local), 2));
    // the Q32.32 words: two u32 per activation, read and written by all three kernels
    let q32 = gpu.device_buffer(k * 8);
    // the fold's own sign vector for this width, packed as the kernel reads it (the empty
    // contract is the all-ones vector, apeiron's own default)
    let packed = {
        let s: Vec<i8> = fold
            .signs
            .iter()
            .find(|(w, _)| *w == k)
            .map(|(_, v)| v.iter().map(|&x| x as i8).collect())
            .unwrap_or_else(|| vec![1i8; k]);
        pack_signs(&s)
    };
    let signs = gpu.upload(&packed);
    let (status, status_ptr) = gpu.host_buffer(4);
    // SAFETY: the host-visible 4-byte window just allocated for this site
    unsafe { std::ptr::write(status_ptr.cast::<u32>(), 0) };
    let block = fold.block as u32;
    DevFold {
        to_q32,
        s_to_q32: gpu.bind(&to_q32, &[src, &q32, &status]),
        g_to_q32: ((k as u32).div_ceil(local), 1),
        fwht,
        s_fwht: gpu.bind(&fwht, &[&q32, &signs, &status]),
        g_fwht: (k as u32 / block, 1),
        to_f32,
        s_to_f32: gpu.bind(&to_f32, &[&q32, src]),
        g_to_f32: ((k as u32).div_ceil(local), 1),
        status: status_ptr.cast::<u32>(),
        name,
    }
}

fn gemv_site(gpu: &Gpu, p: &mut Pipes, pr: &Proj, c: &Chart, y: &Buffer) -> Gemv {
    let pipe = gemv_pipe(gpu, p, pr.m, pr.k);
    Gemv {
        pipe,
        dset: gpu.bind(&pipe, &[&pr.w, &c.xq, y, &pr.dm, &c.xs, &c.sx]),
        groups: groups(pr.m, LOCAL),
    }
}

/// The GDN's two small projections on the host: ssm_beta and ssm_alpha (k-major, 48 rows each)
/// against the normed activation — the 96 dot products across the thread pool.
fn small_projections(beta: &[f32], alpha: &[f32], x: &[f32], nv: usize) -> (Vec<f32>, Vec<f32>) {
    let k = x.len();
    let dot = |w: &[f32], r: usize| -> f32 {
        let row = &w[r..];
        let mut s = 0f32;
        for c in 0..k {
            s += row[c * nv] * x[c];
        }
        s
    };
    let b: Vec<f32> = (0..nv).into_par_iter().map(|r| dot(beta, r)).collect();
    let a: Vec<f32> = (0..nv).into_par_iter().map(|r| dot(alpha, r)).collect();
    (b, a)
}

// SAFETY: as `GpuDecode` (gpu.rs): `DeviceChain` owns its Vulkan context, buffers and the
// host-visible mappings exclusively, and every dispatch is reached through `&mut self`
// (`step`/`reset`), so the object may MOVE between threads (the server hands one to a worker)
// but is never shared. Raw pointers make it `!Send` by default; this is the claim that none of
// them aliases memory another thread can reach without that `&mut`.
unsafe impl Send for DeviceChain {}

impl DeviceChain {
    /// Upload the model as stored, every projection read by apeiron's Q2 chart gemv. The
    /// chain's device_bytes() is what the device holds for it; the caller decides fit BEFORE
    /// calling (the fit test compares it against free VRAM).
    pub fn load(b: AsStoredModel, g: &Gguf, gpu: Gpu) -> Result<DeviceChain, String> {
        let mut device_bytes = 0usize;
        let dn = b.dn.ok_or("no GDN shape in the checkpoint")?;
        let (hidden, dff, nh, nkv, hd) = (b.hidden, b.dff, b.nh, b.nkv, b.hd);
        let (qnn, knn, vd, cd, kd) = (
            nh * hd,
            nkv * hd,
            dn.value_dim(),
            dn.conv_dim(),
            dn.key_dim(),
        );
        let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
        let mut proj = |name: &str| -> Result<Proj, String> {
            let l = chart::from_gguf_layout(g, name)?;
            let w = gpu.upload(&l.words);
            let dmb = gpu.upload(&l.dm);
            device_bytes += l.bytes;
            Ok(Proj {
                w,
                dm: dmb,
                m: l.m,
                k: l.k,
            })
        };
        let mut p = Pipes {
            gemv: HashMap::new(),
            q: HashMap::new(),
            to_q32: HashMap::new(),
            to_f32: HashMap::new(),
            fwht: gpu.pipeline(
                &apeiron::gpu::simt::hadamard::fwht_fixed_bytes(
                    b.fold.block as u32,
                    256u32.min(b.fold.block as u32),
                ),
                3,
            ),
            norm: gpu.pipeline(&rmsnorm_add_seg_bytes(hidden as u32, b.eps, 1), 4),
            norm0: gpu.pipeline(&rmsnorm_bytes(hidden as u32, b.eps), 3),
            silu: gpu.pipeline(&silu_mul_bytes(dff as u32, SILU_LOCAL, 0), 3),
            conv: gpu.pipeline(&deltanet_conv_silu_bytes(cd as u32, dn.d_conv as u32), 4),
            l2q: gpu.pipeline(
                &deltanet_l2_heads_bytes(dn.n_k_heads as u32, dn.head_dim as u32, b.eps, 0),
                1,
            ),
            l2k: gpu.pipeline(
                &deltanet_l2_heads_bytes(dn.n_k_heads as u32, dn.head_dim as u32, b.eps, kd as u32),
                1,
            ),
            gk: gpu.pipeline(&deltanet_gk_bytes(dn.n_v_heads as u32), 4),
            rule: gpu.pipeline(
                &deltanet_rule_bytes(
                    dn.head_dim as u32,
                    dn.n_v_heads as u32,
                    dn.n_k_heads as u32,
                    (0, kd as u32, 2 * kd as u32),
                ),
                7,
            ),
            gn: gpu.pipeline(
                &deltanet_gate_norm_bytes(dn.head_dim as u32, dn.n_v_heads as u32, b.eps),
                3,
            ),
            add: gpu.pipeline(&add_inplace_bytes(hidden as u32, LOCAL), 2),
        };
        // ── scratch ─────────────────────────────────────────────────────────────
        let dev = |n: usize| gpu.device_buffer(n * 4);
        let res = dev(hidden);
        // the rows the HOST reads back (the fold's inputs) live in host-visible CACHED memory:
        // an uncached mapping made the fold's own reads 30x its arithmetic (measured 615 us per
        // 20 KB row against 64 us for the whole fold)
        let (x, x_ptr) = gpu.host_read_buffer(hidden * 4);
        let dny = dev(cd);
        let dnz = dev(vd);
        let (dno, dno_ptr) = gpu.host_read_buffer(vd * 4);
        let dnb = dev(dn.n_v_heads);
        let dngv = dev(dn.n_v_heads);
        let o = dev(hidden);
        let g = dev(dff);
        let u = dev(dff);
        let (gu, gu_ptr) = gpu.host_read_buffer(dff * 4);
        let d = dev(hidden);
        let (attn_out, attn_ptr) = gpu.host_buffer(vd * 4);
        // attn_q emits [q(hd), gate(hd)] INTERLEAVED per head (attn_gate): 2·nh·hd wide
        let (q_out, q_ptr) = gpu.host_read_buffer(2 * qnn * 4);
        let (k_out, k_ptr) = gpu.host_read_buffer(knn * 4);
        let (v_out, v_ptr) = gpu.host_read_buffer(knn * 4);
        let (logits, logits_ptr) = gpu.host_read_buffer(b.vocab * 4);
        let chart = |k: usize| Chart {
            xq: dev(k),
            sx: dev(k / 32 * 4),
            xs: dev(k / 32 * 4),
        };
        let (qa, qc, qd) = (chart(hidden), chart(vd), chart(dff));
        // ── shared dispatch sites ────────────────────────────────────────────────
        // the fold's contract per width: a folded tensor name of that width (the sign vector is
        // keyed by width; the grouped shape travels with the site)
        let n_hidden = leak("blk.0.attn_qkv.weight".to_string());
        let n_vd_attn = leak("blk.3.attn_output.weight".to_string());
        let n_vd_gdn = leak("blk.0.ssm_out.weight".to_string());
        let n_dff = leak("blk.0.ffn_down.weight".to_string());
        let s_qa = quant_site(
            &gpu, &mut p, &x, x_ptr, hidden, None, n_hidden, &qa, &b.fold,
        );
        let s_qc = quant_site(
            &gpu,
            &mut p,
            &dno,
            dno_ptr,
            vd,
            dn.grouped(),
            n_vd_gdn,
            &qc,
            &b.fold,
        );
        let s_qc_attn = quant_site(
            &gpu, &mut p, &attn_out, attn_ptr, vd, None, n_vd_attn, &qc, &b.fold,
        );
        let s_qd = quant_site(&gpu, &mut p, &gu, gu_ptr, dff, None, n_dff, &qd, &b.fold);
        let s_silu = gpu.bind(&p.silu, &[&g, &u, &gu]);
        let s_addres = gpu.bind(&p.add, &[&res, &d]);
        let head = proj("output.weight")?;
        let out_norm = gpu.upload(&b.out_norm);
        let s_final = gpu.bind(&p.norm0, &[&res, &out_norm, &x]);
        let s_head = gemv_site(&gpu, &mut p, &head, &qa, &logits);
        // ── the trunk ───────────────────────────────────────────────────────────
        let mut gdn = Vec::new();
        let mut attn = Vec::new();
        let mut gdn_at = Vec::new();
        let mut attn_at = Vec::new();
        let mut s_ffn = Vec::new();
        for (i, l) in b.layers.iter().enumerate() {
            let pfx = format!("blk.{i}.");
            let ln1 = gpu.upload(&l.ln1);
            let ln2 = gpu.upload(&l.ln2);
            let ffn = FfnG {
                gate: proj(&format!("{pfx}ffn_gate.weight"))?,
                up: proj(&format!("{pfx}ffn_up.weight"))?,
                down: proj(&format!("{pfx}ffn_down.weight"))?,
                ln2,
            };
            s_ffn.push(FfnSets {
                n2: gpu.bind(&p.norm, &[&res, &ln2, &o, &x]),
                gate: gemv_site(&gpu, &mut p, &ffn.gate, &qa, &g),
                up: gemv_site(&gpu, &mut p, &ffn.up, &qa, &u),
                down: gemv_site(&gpu, &mut p, &ffn.down, &qd, &d),
            });
            if l.gdn {
                let convw = gpu.upload(l.conv1d.as_ref().expect("gdn conv"));
                let convst = gpu.upload(&vec![0f32; dn.conv_len()]);
                let recur = gpu.upload(&vec![0f32; dn.state_len()]);
                let dtb = gpu.upload(l.dt_bias.as_ref().expect("gdn dt"));
                let av = gpu.upload(l.a.as_ref().expect("gdn a"));
                let ng = gpu.upload(l.gdn_norm.as_ref().expect("gdn norm"));
                let qkv = proj(&format!("{pfx}attn_qkv.weight"))?;
                let z = proj(&format!("{pfx}attn_gate.weight"))?;
                let out = proj(&format!("{pfx}ssm_out.weight"))?;
                let s = GdnSets {
                    n1_first: gpu.bind(&p.norm0, &[&res, &ln1, &x]),
                    n1: gpu.bind(&p.norm, &[&res, &ln1, &d, &x]),
                    qkv: gemv_site(&gpu, &mut p, &qkv, &qa, &dny),
                    z: gemv_site(&gpu, &mut p, &z, &qa, &dnz),
                    conv: gpu.bind(&p.conv, &[&dny, &convw, &convst, &dny]),
                    l2q: gpu.bind(&p.l2q, &[&dny]),
                    l2k: gpu.bind(&p.l2k, &[&dny]),
                    gk: gpu.bind(&p.gk, &[&dnb, &dngv, &dtb, &av]),
                    rule: gpu.bind(&p.rule, &[&recur, &dny, &dny, &dny, &dngv, &dnb, &dno]),
                    gn: gpu.bind(&p.gn, &[&dno, &dnz, &ng]),
                    out: gemv_site(&gpu, &mut p, &out, &qc, &o),
                };
                gdn_at.push(Some(gdn.len()));
                attn_at.push(None);
                gdn.push(GdnG {
                    beta: Box::leak(
                        l.beta
                            .as_ref()
                            .expect("gdn beta")
                            .clone()
                            .into_boxed_slice(),
                    ),
                    alpha: Box::leak(
                        l.alpha
                            .as_ref()
                            .expect("gdn alpha")
                            .clone()
                            .into_boxed_slice(),
                    ),
                    convw,
                    convst,
                    recur,
                    dtb,
                    av,
                    ng,
                    ffn,
                    s,
                });
            } else {
                let q = proj(&format!("{pfx}attn_q.weight"))?;
                let k = proj(&format!("{pfx}attn_k.weight"))?;
                let v = proj(&format!("{pfx}attn_v.weight"))?;
                let o_ = proj(&format!("{pfx}attn_output.weight"))?;
                let s = AttnSets {
                    n1_first: gpu.bind(&p.norm0, &[&res, &ln1, &x]),
                    n1: gpu.bind(&p.norm, &[&res, &ln1, &d, &x]),
                    q: gemv_site(&gpu, &mut p, &q, &qa, &q_out),
                    k: gemv_site(&gpu, &mut p, &k, &qa, &k_out),
                    v: gemv_site(&gpu, &mut p, &v, &qa, &v_out),
                    o: gemv_site(&gpu, &mut p, &o_, &qc, &o),
                };
                gdn_at.push(None);
                attn_at.push(Some(attn.len()));
                attn.push(AttnG { ffn, s });
            }
        }
        let fold_sites: Vec<(*mut u32, &'static str)> = [s_qa, s_qc, s_qc_attn, s_qd]
            .iter()
            .filter_map(|q| q.dev.map(|d| (d.status, d.name)))
            .collect();
        let labels: HashMap<u64, &'static str> = p
            .gemv
            .values()
            .map(|pl| (pl.pipe, "gemv (DP4A Q2 chart)"))
            .chain(p.q.values().map(|pl| (pl.pipe, "quantize (int8 chart)")))
            .chain(p.to_q32.values().map(|pl| (pl.pipe, "fold: f32->Q32.32")))
            .chain(p.to_f32.values().map(|pl| (pl.pipe, "fold: Q32.32->f32")))
            .chain([
                (p.fwht.pipe, "fold: fwht_fixed"),
                (p.norm.pipe, "rmsnorm (+residual)"),
                (p.norm0.pipe, "rmsnorm"),
                (p.silu.pipe, "silu·up"),
                (p.conv.pipe, "gdn conv+silu"),
                (p.l2q.pipe, "gdn l2 norm"),
                (p.l2k.pipe, "gdn l2 norm"),
                (p.gk.pipe, "gdn gk"),
                (p.rule.pipe, "gdn delta rule"),
                (p.gn.pipe, "gdn gated norm"),
                (p.add.pipe, "add (residual)"),
            ])
            .collect();
        Ok(DeviceChain {
            gpu,
            b,
            dn,
            p,
            kv: (0..attn.len())
                .map(|_| HostKv {
                    k: Vec::new(),
                    v: Vec::new(),
                })
                .collect(),
            gdn,
            attn,
            gdn_at,
            attn_at,
            res,
            x,
            x_ptr,
            dny,
            dnz,
            dno,
            dno_ptr,
            dnb,
            dngv,
            o,
            g,
            u,
            gu,
            gu_ptr,
            d,
            attn_out,
            attn_ptr,
            q_out,
            q_ptr,
            k_out,
            k_ptr,
            v_out,
            v_ptr,
            logits,
            logits_ptr,
            qa,
            qc,
            qd,
            s_qa,
            s_qc,
            s_qc_attn,
            s_qd,
            s_silu,
            s_addres,
            s_final,
            s_head,
            s_ffn,
            limit: None,
            profile: false,
            prof: Vec::new(),
            labels,
            device_bytes,
            submits_last_step: 0,
            dispatches_last_step: 0,
            host_us_last_step: 0.0,
            fold_sites,
        })
    }

    /// The bytes the device holds for the charts.
    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }

    /// The device, for the per-projection controls that run beside the chain.
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Reset every sequence state: the conv histories, the recurrent states, the K/V caches.
    pub fn reset(&mut self) {
        let zeros_conv = vec![0f32; self.dn.conv_len()];
        let zeros_state = vec![0f32; self.dn.state_len()];
        let mut ups: Vec<(&Buffer, &[u8])> = Vec::new();
        for gg in &self.gdn {
            ups.push((&gg.convst, bytes_of(&zeros_conv)));
            ups.push((&gg.recur, bytes_of(&zeros_state)));
        }
        self.gpu.staged_dispatch(&ups, &[]);
        for c in &mut self.kv {
            c.k.clear();
            c.v.clear();
        }
    }

    /// Profile the next step: every dispatch alone under device timestamps.
    pub fn set_profile(&mut self, on: bool) {
        self.profile = on;
    }

    /// The last profiled step's stages: `(label, dispatches, device µs)`, by descending time.
    pub fn take_profile(&mut self) -> Vec<(&'static str, u32, f64)> {
        let mut v = std::mem::take(&mut self.prof);
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }
}

impl DeviceChain {
    /// One decode step: token at `pos` in, logits out (read back through the host-cached buffer).
    /// Every kernel is apeiron's; the folds and the two small projections run on the host between
    /// the submits (their microseconds are kept in `host_us_last_step`).
    pub fn step(&mut self, token: usize, pos: usize) -> Result<Vec<f32>, String> {
        let hidden = self.b.hidden;
        let (nh, nkv, hd) = (self.b.nh, self.b.nkv, self.b.hd);
        let (qnn, knn) = (nh * hd, nkv * hd);
        let mut e = vec![0f32; hidden];
        self.b.embed_row(token, &mut e)?;
        let dq = |pipe, dset| Dispatch {
            pipe,
            dset,
            groups: (1, 1),
        };
        let (mut submits, mut dispatches) = (0usize, 0usize);
        let mut list: Vec<Dispatch> = Vec::with_capacity(48);
        let Self {
            gpu,
            b,
            dn,
            p,
            kv,
            gdn,
            attn,
            gdn_at,
            attn_at,
            res,
            dnb,
            dngv,
            s_qa,
            s_qc,
            s_qc_attn,
            s_qd,
            s_silu,
            s_addres,
            s_final,
            s_head,
            s_ffn,
            ..
        } = self;
        let (s_qa, s_qc, s_qc_attn, s_qd, s_head) = (*s_qa, *s_qc, *s_qc_attn, *s_qd, *s_head);
        let (s_silu, s_addres, s_final) = (*s_silu, *s_addres, *s_final);
        let x_ptr = self.x_ptr;
        let attn_ptr = self.attn_ptr;
        let (q_ptr, k_ptr, v_ptr, logits_ptr) =
            (self.q_ptr, self.k_ptr, self.v_ptr, self.logits_ptr);
        let profile = self.profile;
        let mut prof: Vec<(&'static str, u32, f64)> = Vec::new();
        let labels = if profile {
            self.labels.clone()
        } else {
            HashMap::new()
        };
        let mut submit = |gpu: &Gpu, ups: &[(&Buffer, &[u8])], list: &[Dispatch]| {
            if !profile {
                gpu.staged_dispatch(ups, list);
                return;
            }
            if !ups.is_empty() {
                gpu.staged_dispatch(ups, &[]);
            }
            for dd in list {
                let us = gpu.time(std::slice::from_ref(dd));
                let label = labels.get(&dd.pipe.pipe).copied().unwrap_or("?");
                match prof.iter_mut().find(|entry| entry.0 == label) {
                    Some(entry) => {
                        entry.1 += 1;
                        entry.2 += us;
                    }
                    None => prof.push((label, 1, us)),
                }
            }
        };
        let embedding: Vec<(&Buffer, &[u8])> = vec![(res, bytes_of(&e))];
        let no_uploads: Vec<(&Buffer, &[u8])> = Vec::new();
        let (vd, cd, nv) = (dn.value_dim(), dn.conv_dim(), dn.n_v_heads);
        let mut host_us = 0f64;
        let nl = self.limit.unwrap_or(b.layers.len()).min(b.layers.len());
        for li in 0..nl {
            let first = li == 0;
            let f = s_ffn[li];
            if let Some(gi) = gdn_at[li] {
                let gg = &gdn[gi];
                let s = &gg.s;
                // ── norm 1 (the stream takes the previous block's FFN output) ────────
                list.push(if first {
                    dq(p.norm0, s.n1_first)
                } else {
                    dq(p.norm, s.n1)
                });
                dispatches += list.len();
                submit(gpu, if first { &embedding } else { &no_uploads }, &list);
                submits += 1;
                list.clear();
                // ── host: the two small projections on the normed activation, then the fold ──
                let t0 = std::time::Instant::now();
                let xrow = unsafe { std::slice::from_raw_parts(x_ptr.cast::<f32>(), hidden) };
                let (beta, alpha) = small_projections(gg.beta, gg.alpha, xrow, nv);
                host_us += t0.elapsed().as_secs_f64() * 1e6;
                host_us += s_qa.push(&mut list, &b.fold)?;
                s.qkv.push(&mut list);
                s.z.push(&mut list);
                list.push(Dispatch {
                    pipe: p.conv,
                    dset: s.conv,
                    groups: (cd as u32 / 64, 1),
                });
                list.push(Dispatch {
                    pipe: p.l2q,
                    dset: s.l2q,
                    groups: (dn.n_k_heads as u32, 1),
                });
                list.push(Dispatch {
                    pipe: p.l2k,
                    dset: s.l2k,
                    groups: (dn.n_k_heads as u32, 1),
                });
                list.push(Dispatch {
                    pipe: p.gk,
                    dset: s.gk,
                    groups: (nv as u32, 1),
                });
                // apeiron's rule kernel takes one workgroup per v-head along y
                list.push(Dispatch {
                    pipe: p.rule,
                    dset: s.rule,
                    groups: (1, nv as u32),
                });
                list.push(Dispatch {
                    pipe: p.gn,
                    dset: s.gn,
                    groups: (nv as u32, 1),
                });
                dispatches += list.len();
                submit(
                    gpu,
                    &[(dnb, bytes_of(&beta)), (dngv, bytes_of(&alpha))],
                    &list,
                );
                submits += 1;
                list.clear();
                // ── host: the grouped fold of the readout; the out projection; norm 2 ──
                host_us += s_qc.push(&mut list, &b.fold)?;
                s.out.push(&mut list);
                list.push(dq(p.norm, f.n2));
                dispatches += list.len();
                submit(gpu, &no_uploads, &list);
                submits += 1;
                list.clear();
            } else {
                let ai = attn_at[li].expect("attention layer without an entry");
                let s = &attn[ai].s;
                list.push(if first {
                    dq(p.norm0, s.n1_first)
                } else {
                    dq(p.norm, s.n1)
                });
                dispatches += list.len();
                submit(gpu, if first { &embedding } else { &no_uploads }, &list);
                submits += 1;
                list.clear();
                // ── host: the fold; the device: the chart and q, k, v ─────────────
                host_us += s_qa.push(&mut list, &b.fold)?;
                s.q.push(&mut list);
                s.k.push(&mut list);
                s.v.push(&mut list);
                dispatches += list.len();
                submit(gpu, &no_uploads, &list);
                submits += 1;
                list.clear();
                // ── host: QK norms, RoPE, the read over this block's K/V, the gate ────
                let t0 = std::time::Instant::now();
                let qg = read_f32(q_ptr, 2 * qnn);
                let mut q = vec![0f32; qnn];
                let mut gate = vec![0f32; qnn];
                for hh in 0..nh {
                    q[hh * hd..(hh + 1) * hd].copy_from_slice(&qg[hh * 2 * hd..hh * 2 * hd + hd]);
                    gate[hh * hd..(hh + 1) * hd]
                        .copy_from_slice(&qg[hh * 2 * hd + hd..(hh + 1) * 2 * hd]);
                }
                let mut k = read_f32(k_ptr, knn);
                let v = read_f32(v_ptr, knn);
                let l = &b.layers[li];
                rms_heads(&mut q, nh, hd, l.q_norm.as_deref().expect("q norm"), b.eps);
                rms_heads(&mut k, nkv, hd, l.k_norm.as_deref().expect("k norm"), b.eps);
                rope(&mut q, nh, hd, b.rope_dims, pos, b.theta);
                rope(&mut k, nkv, hd, b.rope_dims, pos, b.theta);
                let cache = &mut kv[ai];
                cache.k.extend_from_slice(&k);
                cache.v.extend_from_slice(&v);
                let mut out = host_attention(cache, &q, nh, nkv, hd, pos);
                // the gate multiplies the attention output BEFORE the o-projection (sigmoid)
                for (oc, gt) in out.chunks_exact_mut(hd).zip(gate.chunks_exact(hd)) {
                    for (v, gt) in oc.iter_mut().zip(gt) {
                        *v *= 1.0 / (1.0 + (-*gt).exp());
                    }
                }
                let dst = unsafe { std::slice::from_raw_parts_mut(attn_ptr.cast::<f32>(), vd) };
                dst.copy_from_slice(&out);
                host_us += t0.elapsed().as_secs_f64() * 1e6;
                // ── host: the fold of the attention output; the device: o, norm 2 ──
                host_us += s_qc_attn.push(&mut list, &b.fold)?;
                s.o.push(&mut list);
                list.push(dq(p.norm, f.n2));
                dispatches += list.len();
                submit(gpu, &no_uploads, &list);
                submits += 1;
                list.clear();
            }
            // ── the FFN: host fold of the normed activation; the device: chart, gate, up,
            // SiLU·up ──────────────────────────────────────────────────────────────────────
            host_us += s_qa.push(&mut list, &b.fold)?;
            f.gate.push(&mut list);
            f.up.push(&mut list);
            list.push(Dispatch {
                pipe: p.silu,
                dset: s_silu,
                groups: groups(b.dff, SILU_LOCAL),
            });
            dispatches += list.len();
            submit(gpu, &no_uploads, &list);
            submits += 1;
            list.clear();
            // ── host: the fold of the SwiGLU output; the device: chart, down ─────────
            host_us += s_qd.push(&mut list, &b.fold)?;
            f.down.push(&mut list);
            dispatches += list.len();
            submit(gpu, &no_uploads, &list);
            submits += 1;
            list.clear();
        }
        // ── the last block's FFN output joins the stream, the final norm, the head ──────
        if nl > 0 {
            list.push(Dispatch {
                pipe: p.add,
                dset: s_addres,
                groups: groups(hidden, LOCAL),
            });
        }
        list.push(dq(p.norm0, s_final));
        dispatches += list.len();
        submit(gpu, &no_uploads, &list);
        submits += 1;
        list.clear();
        host_us += s_qa.push(&mut list, &b.fold)?;
        s_head.push(&mut list);
        dispatches += list.len();
        submit(gpu, &no_uploads, &list);
        submits += 1;
        if profile {
            self.prof = prof;
        }
        self.submits_last_step = submits;
        self.dispatches_last_step = dispatches;
        self.host_us_last_step = host_us;
        // The device folds' own refusal channel: apeiron's status word (1 = non-finite,
        // 2 = out of the Q32.32 range), the same two cases the host fold returned as `Err`.
        // Sticky by construction: a site that ever refused keeps refusing, which cannot hide
        // a later bad activation. Four host reads of four bytes after the submits.
        for (ptr, name) in &self.fold_sites {
            // SAFETY: the host-visible, coherent 4-byte window this site was built with
            let st = unsafe { *(*ptr) };
            if st != 0 {
                return Err(format!(
                    "the device fold on {name} refused the activation (apeiron status {st}: \
                     1 = non-finite, 2 = out of the Q32.32 range)"
                ));
            }
        }
        Ok(read_f32(logits_ptr, b.vocab))
    }
}

/// Per-head RMSNorm on the host (QK norms), `g` of length `hd` (per head) or the whole.
fn rms_heads(v: &mut [f32], heads: usize, hd: usize, g: &[f32], eps: f32) {
    if g.len() == hd {
        for h in 0..heads {
            rms_span(v, h * hd, hd, g, eps);
        }
    } else {
        rms_span(v, 0, heads * hd, g, eps);
    }
}

fn rms_span(x: &mut [f32], off: usize, n: usize, g: &[f32], eps: f32) {
    let ms = (0..n)
        .map(|i| x[off + i] as f64 * x[off + i] as f64)
        .sum::<f64>()
        / n as f64;
    let inv = 1.0 / (ms + eps as f64).sqrt();
    for i in 0..n {
        x[off + i] = (x[off + i] as f64 * inv * g[i] as f64) as f32;
    }
}

/// Partial rotary, NeoX pairing (`j` with `j + dims/2`) over the FIRST `dims` of each head — the
/// CPU forward's rope_partial; a `dims == 0` model rotates nothing.
fn rope(x: &mut [f32], heads: usize, hd: usize, dims: usize, pos: usize, theta: f32) {
    let d2 = dims / 2;
    for h in 0..heads {
        let b = h * hd;
        for j in 0..d2 {
            let invf = ((-2.0 * j as f32 / dims as f32) * theta.ln()).exp() as f64;
            let ang = pos as f64 * invf;
            let (c, s) = (ang.cos(), ang.sin());
            let (x0, x1) = (x[b + j] as f64, x[b + j + d2] as f64);
            x[b + j] = (x0 * c - x1 * s) as f32;
            x[b + j + d2] = (x1 * c + x0 * s) as f32;
        }
    }
}

/// The attention read for one position over the host K/V cache (which already holds this
/// position's key): scores in f64 against the cached keys, a global max, a global sum, keys
/// ascending — the CPU forward's reduction order; heads across the thread pool.
fn host_attention(
    kv: &HostKv,
    q: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    pos: usize,
) -> Vec<f32> {
    let scale = 1.0 / (hd as f64).sqrt();
    let group = nh / nkv;
    let n = pos + 1;
    let mut out = vec![0f32; nh * hd];
    out.par_chunks_exact_mut(hd)
        .enumerate()
        .for_each(|(h, oh)| {
            let kvh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut scores = vec![0f64; n];
            let mut mx = NEG_BIG;
            for (pp, sc) in scores.iter_mut().enumerate() {
                let kp = &kv.k[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
                let s = (0..hd).map(|i| qh[i] as f64 * kp[i] as f64).sum::<f64>() * scale;
                *sc = s;
                mx = mx.max(s);
            }
            let ex: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
            let z: f64 = ex.iter().sum();
            for (pp, &ee) in ex.iter().enumerate() {
                let vp = &kv.v[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
                let a = (ee / z) as f32;
                for i in 0..hd {
                    oh[i] += a * vp[i];
                }
            }
        });
    out
}

// ── THE FIT CHECK ─────────────────────────────────────────────────────────────────────────────
//
// The chain's chart is the file's PQ2_0 projections laid out as stored blocks. On a card that
// cannot hold it, the first `vkAllocateMemory` inside [`DeviceChain::load`] panics. The law is a
// named refusal before any allocation, so the engine prices the chart from the stored-block
// layout and compares it against the device's own heap reading first, in the PR 103 form: the
// device-local heap less what the context already holds, the dense face and the margin.

/// One PQ2_0 tensor's chart bytes from the file's stored-block layout, for a tensor of `m`
/// rows and input width `k`: `m·k/4` code bytes (16 codes per u32 word) plus one scale word per
/// two rows of each 128-weight group (`(k/128)·⌈m/2⌉` words of 4 bytes), exactly the words
/// [`chart::layout`] produces.
pub fn tensor_chart_bytes(m: u64, k: u64) -> u64 {
    (m * (k / 16) + (k / 128) * m.div_ceil(2)) * 4
}

/// The device bytes the as-stored chart will allocate for `g`: every PQ2_0 projection the
/// chain uploads, summed from the file's stored-block layout. `token_embd.weight` is not
/// uploaded by the chain, so it is not counted. Arithmetic only: no tensor is read and nothing
/// is allocated. A tensor the chart cannot read (not rank two, or a width that is not a multiple
/// of 128) is priced at its stored bytes, which is never below its chart, so the estimate cannot
/// under-count a file the chain would go on to allocate.
pub fn chart_device_bytes(g: &Gguf) -> u64 {
    g.tensors
        .iter()
        .filter(|t| t.ggml_type == GGML_TYPE_PQ2_0 && t.name != "token_embd.weight")
        .map(|t| match t.dims.as_slice() {
            [k, m] if k % 128 == 0 => tensor_chart_bytes(*m, *k),
            _ => t.n_bytes().unwrap_or(0),
        })
        .sum()
}

/// The fit refusal's figures: what the chart needs and what the card had free above the dense
/// face and the margin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChartShortfall {
    pub needed: u64,
    pub free: u64,
}

impl std::fmt::Display for ChartShortfall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "refused by name: the as-stored Bonsai chart needs {} B and the card has {} B free \
above the dense face and the margin",
            self.needed, self.free
        )
    }
}

/// The fit check's arithmetic: `need` against the device-local heap less what this context
/// already holds, the dense face and the margin — the PR 103 helper
/// ([`crate::serve::gpu_pool::budget_ceiling_from`]) itself, so the subtraction and its
/// saturation are the tested ones. Saturating at every step: a dense face plus a margin wider
/// than the heap leaves ZERO, never a wrapped huge number. Pure, so the refusal is exercised
/// against fake heap readings without a GPU.
pub fn chart_fit(
    heap: u64,
    holds: u64,
    dense_face: u64,
    margin: u64,
    need: u64,
) -> Result<u64, ChartShortfall> {
    let free = crate::serve::gpu_pool::budget_ceiling_from(heap, holds, dense_face, margin);
    if need > free {
        Err(ChartShortfall { needed: need, free })
    } else {
        Ok(free)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chart_bytes_are_the_stored_block_layout() {
        // an odd row count: the second row of every 128-group shares a scale word, and the
        // formula must count that half-filled word exactly as the real layout does.
        let (m, k) = (3usize, 256usize);
        let raw = vec![0u8; m * (k / 128) * super::chart::BLOCK_BYTES];
        let (words, dm) = super::chart::layout(&raw, m, k);
        assert_eq!(
            tensor_chart_bytes(m as u64, k as u64),
            ((words.len() + dm.len()) * 4) as u64
        );
    }

    /// **The batch-tiled DP4A GEMM over the PQ2_0 chart is the as-stored decode gemv.** The batch
    /// kernel reads `DM[bb·M + r]` where the chart stores one f16 `d` per 128-group and two rows
    /// per word; [`chart::dm32`] lays out `(d, -d)` per 32-block and row, and the batch epilogue
    /// `d·(Σq·xq)·sx + lo·XS` with `lo = -d` is then the PQ2_0 law. Asserted: the two kernels'
    /// outputs agree row for row (the batch's per-row value against the decode gemv's). `#[ignore]`d:
    /// a Vulkan device.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn the_batch_gemm_over_the_pq2_chart_is_the_decode_gemv() {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("no Vulkan device: {e}");
                return;
            }
        };
        let (m, k) = (256usize, 512usize);
        // a synthetic PQ2_0 tensor: every 128-group a distinct positive f16 d, random codes
        let mut raw = vec![0u8; m * (k / 128) * chart::BLOCK_BYTES];
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for r in 0..m {
            for b in 0..k / 128 {
                let o = (r * (k / 128) + b) * chart::BLOCK_BYTES;
                let d = 0.125 * ((r + b) % 7 + 1) as f32;
                raw[o..o + 2].copy_from_slice(&crate::serve::f32_to_f16(d).to_le_bytes());
                for c in 0..32 {
                    raw[o + 2 + c] = next() as u8;
                }
            }
        }
        let (words, dm) = chart::layout(&raw, m, k);
        let dm32 = chart::dm32(&dm, m, k);
        // the activation and its int8 chart (apeiron's quantizer, one workgroup)
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 29) % 61) as f32 - 30.0) / 30.0)
            .collect();
        let xb = gpu.upload(&x);
        let xq = gpu.device_buffer(k / 4 * 4);
        let sx = gpu.device_buffer(k / 32 * 4);
        let xs = gpu.device_buffer(k / 32 * 4);
        let qp = gpu.pipeline(&quantize_vec_bytes(k as u32, DPW), 4);
        let qs = gpu.bind(&qp, &[&xb, &xq, &sx, &xs]);
        gpu.run(&[Dispatch {
            pipe: qp,
            dset: qs,
            groups: (1, 1),
        }]);
        let wbuf = gpu.upload(&words);
        let dmbuf = gpu.upload(&dm);
        let dm32buf = gpu.upload(&dm32);
        // the as-stored decode gemv
        let (y, yp) = gpu.host_read_buffer(m * 4);
        let pp = gpu.pipeline(&gemv_dp4a_pq2_bytes(m as u32, k as u32, LOCAL), 6);
        let ps = gpu.bind(&pp, &[&wbuf, &xq, &y, &dmbuf, &xs, &sx]);
        gpu.run(&[Dispatch {
            pipe: pp,
            dset: ps,
            groups: (m as u32 / LOCAL, 1),
        }]);
        // the batch-tiled GEMM, one column
        let (o, op) = gpu.host_read_buffer(m * 4);
        let bp = gpu.pipeline(
            &apeiron::gpu::simt::dp4a::gemv_dp4a_batch_bytes(
                m as u32,
                k as u32,
                LOCAL,
                Carrier::Q2,
                1,
            ),
            6,
        );
        let bs = gpu.bind(&bp, &[&wbuf, &xq, &o, &dm32buf, &xs, &sx]);
        gpu.run(&[Dispatch {
            pipe: bp,
            dset: bs,
            groups: (m as u32 / LOCAL, 1),
        }]);
        let yv = unsafe { std::slice::from_raw_parts(yp.cast::<f32>(), m) };
        let ov = unsafe { std::slice::from_raw_parts(op.cast::<f32>(), m) };
        let worst = yv
            .iter()
            .zip(ov)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let scale = yv.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-6);
        assert!(
            worst <= 1e-5 * scale,
            "the batch GEMM differs from the as-stored gemv by {worst} (scale {scale})"
        );
    }

    /// The device fold through apeiron's three kernels is the host fold, bit for bit: the same
    /// `to_fixed`, the same exact integer FWHT with the same signs, the same readout. `#[ignore]`d:
    /// a Vulkan device.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn the_device_fold_is_the_host_fold() {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("no Vulkan device: {e}");
                return;
            }
        };
        let (k, block) = (4096usize, 1024usize);
        let signs: Vec<f32> = (0..k)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let fold = HadamardFold {
            version: 1,
            block,
            names: vec!["test".to_string()],
            inverse_names: vec![],
            signs: vec![(k, signs)],
            gdn_v_grouped: false,
        };
        // a row with a wide dynamic range and both signs, in the normed activation's range
        let mut host: Vec<f32> = (0..k)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 50.0 * (1.0 + (i % 7) as f32))
            .collect();
        let (src, ptr) = gpu.host_buffer(k * 4);
        unsafe { std::ptr::copy_nonoverlapping(host.as_ptr(), ptr.cast::<f32>(), k) };
        let fwht = gpu.pipeline(
            &apeiron::gpu::simt::hadamard::fwht_fixed_bytes(block as u32, 256),
            3,
        );
        let (mut mq, mut mf) = (HashMap::new(), HashMap::new());
        let dev = dev_fold_site(&gpu, &mut mq, &mut mf, fwht, &src, k, &fold, "test");
        gpu.run(&[
            Dispatch {
                pipe: dev.to_q32,
                dset: dev.s_to_q32,
                groups: dev.g_to_q32,
            },
            Dispatch {
                pipe: dev.fwht,
                dset: dev.s_fwht,
                groups: dev.g_fwht,
            },
            Dispatch {
                pipe: dev.to_f32,
                dset: dev.s_to_f32,
                groups: dev.g_to_f32,
            },
        ]);
        fold.fold_activation("test", k, &mut host, None)
            .expect("the host fold");
        let got = unsafe { std::slice::from_raw_parts(ptr.cast::<f32>(), k) };
        let worst = got
            .iter()
            .zip(&host)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert_eq!(unsafe { *dev.status }, 0, "the device reported a refusal");
        assert_eq!(
            worst, 0.0,
            "the device fold differs from the host fold by {worst}"
        );
    }

    #[test]
    fn an_unfundable_chart_is_refused_by_name_with_the_figures() {
        const GIB: u64 = 1 << 30;
        // an 8 GiB card, 1 GiB already held by this context, no dense face, the PR 103 1 GiB
        // margin: 6 GiB free, and a 7 GiB chart cannot fit.
        let short = chart_fit(8 * GIB, GIB, 0, GIB, 7 * GIB)
            .expect_err("a 7 GiB chart cannot fit 6 GiB of free device heap");
        assert_eq!(
            short,
            ChartShortfall {
                needed: 7 * GIB,
                free: 6 * GIB
            }
        );
        let msg = short.to_string();
        assert!(msg.contains("refused by name"), "{msg}");
        assert!(msg.contains(&format!("{} B", 7 * GIB)), "{msg}");
        assert!(msg.contains(&format!("{} B", 6 * GIB)), "{msg}");
        // exactly the free bytes is funded, not refused.
        assert_eq!(chart_fit(8 * GIB, GIB, 0, GIB, 6 * GIB), Ok(6 * GIB));
        // a dense face and margin wider than the heap leave ZERO, never a wrapped huge number.
        let short = chart_fit(2 * GIB, GIB, 2 * GIB, GIB, 1).expect_err("nothing is left");
        assert_eq!(short, ChartShortfall { needed: 1, free: 0 });
    }
}
