//! The Bonsai 2.5-27B as-stored path on the DEVICE, on apeiron's kernels (Orca item 523).
//!
//! Every kernel is apeiron's, by dependency at the pinned revision: the norms, the activation
//! quantizer, the SiLU·up and the residual add from nous::gpu::nn, the GDN recurrence
//! (conv+SiLU, the L2 norms, the per-head scalars, the delta rule, the gated norm) from
//! nous::gpu::nn::deltanet, and the integer-dot gemv over the file's own 128-weight scale
//! group from nous::gpu::simt::dp4a::gemv_dp4a_pq2_module — the chart fold in its native form,
//! d·(Σ q·x) − d·(Σ x) per group, the chart laid out by nous::engine::pq2_0_chart_layout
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

use nous::gpu::nn::add_inplace_bytes;
use nous::gpu::nn::deltanet_conv_silu_bytes;
use nous::gpu::nn::deltanet_gate_norm_bytes;
use nous::gpu::nn::deltanet_gk_bytes;
use nous::gpu::nn::deltanet_l2_heads_bytes;
use nous::gpu::nn::deltanet_rule_bytes;
use nous::gpu::nn::quantize_vec_bytes;
use nous::gpu::nn::rmsnorm_add_seg_bytes;
use nous::gpu::nn::silu_mul_bytes;
use nous::gpu::runtime::DispatchOffset;
use nous::gpu::simt::dp4a::gemv_dp4a_pq2_bytes;
use nous::gpu::simt::hadamard::pack_signs;
use nous::gpu::simt::rmsnorm_bytes;
use nous::gpu::simt::Carrier;
use nous::gpu::{Buffer, DescriptorSet, Dispatch, Gpu, Pipeline};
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
    /// the file's scale words as uploaded (the native `DM` face), kept for the batch `DM32`
    /// scratch: `(d, -d)` per 32-block and row is an EXPANSION of these words, never a second
    /// chart of the weights (0.78 GiB at the 27B, the stored scale face)
    dm_host: &'static [u32],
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
    /// the device carrier of the same rows (item 723's read): the host vectors stay the mirror
    /// the reference and the A/B arm compare against
    dev: Option<DevKv>,
}

/// The device K/V carrier of one attention layer: the K and V rows in the read kernel's
/// position-major layout for the configured context window, the query and output windows, the
/// per-head f64 score and f32 weight scratch, and the params word the kernel reads `n` from (so
/// one pipeline serves a growing context). Allocated once at load.
struct DevKv {
    k: Buffer,
    v: Buffer,
    q: Buffer,
    out: Buffer,
    out_ptr: *mut u8,
    scores: Buffer,
    weights: Buffer,
    params: Buffer,
    params_ptr: *mut u32,
    set: DescriptorSet,
    pipe: Pipeline,
    /// the context window the carrier is sized for: a position at or past it is refused by name
    cap: usize,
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
    /// the device attention read's dial (the A/B arm); the carrier exists iff it was on at load
    attn_dev: bool,
    /// **The chunked prefill** (Orca item 709): the C-row batch windows, the dynamic-offset
    /// pipelines and the per-layer descriptor sets. See [`Chunk`].
    chunk: Chunk,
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
        .or_insert_with(|| gpu.pipeline(&nous::gpu::nn::f32_to_q32_bytes(k as u32, local), 3));
    let to_f32 = *to_f32_pipes
        .entry(k)
        .or_insert_with(|| gpu.pipeline(&nous::gpu::nn::q32_to_f32_bytes(k as u32, local), 2));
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
        // the device attention read's carrier: the dial, and the context window it is sized for
        let attn_dev = dev_attn_on();
        let kv_cap = crate::serve::model::kv_cap();
        let mut kv_dev: Vec<Option<DevKv>> = Vec::new();
        let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
        let mut proj = |name: &str| -> Result<Proj, String> {
            let l = chart::from_gguf_layout(g, name)?;
            let w = gpu.upload(&l.words);
            let dmb = gpu.upload(&l.dm);
            device_bytes += l.bytes;
            let dm_host: &'static [u32] = Box::leak(l.dm.into_boxed_slice());
            Ok(Proj {
                w,
                dm: dmb,
                dm_host,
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
                &nous::gpu::simt::hadamard::fwht_fixed_bytes(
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
        // the chunk path's shared state (the batch prefill of Orca item 709): its C-row windows,
        // its dynamic pipelines and the sets every layer rebinds
        let mut chunk = chunk_skeleton(&gpu, &b, &dn, &head, &out_norm);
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
                // the conv state and its alternate: host-visible so an odd chunk count copies
                // the final state back into the buffer the decode path reads (item 720)
                let (convst, convst_ptr) = gpu.host_read_buffer(dn.conv_len() * 4);
                let (convst2, convst2_ptr) = gpu.host_read_buffer(dn.conv_len() * 4);
                unsafe {
                    std::ptr::write_bytes(convst_ptr, 0, dn.conv_len() * 4);
                    std::ptr::write_bytes(convst2_ptr, 0, dn.conv_len() * 4);
                }
                let (recur, recur_ptr) = if chunk.gdn_dial != 0 {
                    let (buf, ptr) = gpu.host_read_buffer(dn.state_len() * 4);
                    // SAFETY: the host-visible window just allocated for the state
                    unsafe { std::ptr::write_bytes(ptr, 0, dn.state_len() * 4) };
                    (buf, Some(ptr))
                } else {
                    (gpu.upload(&vec![0f32; dn.state_len()]), None)
                };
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
                // the chunk path's dynamic sets for this layer: one set per kernel, rebound per row
                let cl = {
                    let n1 = gpu.bind_ranges(
                        &chunk.norm0,
                        &[
                            (&chunk.res, u64::MAX),
                            (&ln1, u64::MAX),
                            (&chunk.x, u64::MAX),
                        ],
                    );
                    let n2 = gpu.bind_ranges(
                        &chunk.norm_add,
                        &[
                            (&chunk.res, u64::MAX),
                            (&ln2, u64::MAX),
                            (&chunk.o, u64::MAX),
                            (&chunk.x, u64::MAX),
                        ],
                    );
                    let conv = gpu.bind_ranges(
                        &chunk.conv,
                        &[
                            (&chunk.dny, u64::MAX),
                            (&convw, u64::MAX),
                            (&convst, u64::MAX),
                            (&chunk.dny, u64::MAX),
                        ],
                    );
                    let l2q = gpu.bind_ranges(&chunk.l2q, &[(&chunk.dny, u64::MAX)]);
                    let l2k = gpu.bind_ranges(&chunk.l2k, &[(&chunk.dny, u64::MAX)]);
                    let gk = gpu.bind_ranges(
                        &chunk.gk,
                        &[
                            (&chunk.dnb, u64::MAX),
                            (&chunk.dngv, u64::MAX),
                            (&dtb, u64::MAX),
                            (&av, u64::MAX),
                        ],
                    );
                    let rule = gpu.bind_ranges(
                        &chunk.rule,
                        &[
                            (&recur, u64::MAX),
                            (&chunk.dny, u64::MAX),
                            (&chunk.dny, u64::MAX),
                            (&chunk.dny, u64::MAX),
                            (&chunk.dngv, u64::MAX),
                            (&chunk.dnb, u64::MAX),
                            (&chunk.dno, u64::MAX),
                        ],
                    );
                    let gn = gpu.bind_ranges(
                        &chunk.gn,
                        &[
                            (&chunk.dno, u64::MAX),
                            (&chunk.dnz, u64::MAX),
                            (&ng, u64::MAX),
                        ],
                    );
                    let (qa_xq, qa_xs, qa_sx) = (chunk.qa.xq, chunk.qa.xs, chunk.qa.sx);
                    let (qc_xq, qc_xs, qc_sx) = (chunk.qc.xq, chunk.qc.xs, chunk.qc.sx);
                    let (qd_xq, qd_xs, qd_sx) = (chunk.qd.xq, chunk.qd.xs, chunk.qd.sx);
                    let (cb_dny, cb_dnz, cb_o, cb_g, cb_u, cb_d) =
                        (chunk.dny, chunk.dnz, chunk.o, chunk.g, chunk.u, chunk.d);
                    let conv_rows_a = gpu.bind_ranges(
                        &chunk.conv_rows,
                        &[
                            (&chunk.dny, u64::MAX),
                            (&convw, u64::MAX),
                            (&convst, u64::MAX),
                            (&chunk.dny_out, u64::MAX),
                            (&convst2, u64::MAX),
                            (&chunk.nr, u64::MAX),
                        ],
                    );
                    let conv_rows_b = gpu.bind_ranges(
                        &chunk.conv_rows,
                        &[
                            (&chunk.dny, u64::MAX),
                            (&convw, u64::MAX),
                            (&convst2, u64::MAX),
                            (&chunk.dny_out, u64::MAX),
                            (&convst, u64::MAX),
                            (&chunk.nr, u64::MAX),
                        ],
                    );
                    let l2q_rows = gpu.bind_ranges(&chunk.l2q_rows, &[(&chunk.dny_out, u64::MAX)]);
                    let l2k_rows = gpu.bind_ranges(&chunk.l2k_rows, &[(&chunk.dny_out, u64::MAX)]);
                    let gk_rows = gpu.bind_ranges(
                        &chunk.gk_rows,
                        &[
                            (&chunk.dnb, u64::MAX),
                            (&chunk.dngv, u64::MAX),
                            (&dtb, u64::MAX),
                            (&av, u64::MAX),
                        ],
                    );
                    let rule_rows = gpu.bind_ranges(
                        &chunk.rule_rows,
                        &[
                            (&recur, u64::MAX),
                            (&chunk.dny_out, u64::MAX),
                            (&chunk.dny_out, u64::MAX),
                            (&chunk.dny_out, u64::MAX),
                            (&chunk.dngv, u64::MAX),
                            (&chunk.dnb, u64::MAX),
                            (&chunk.dno, u64::MAX),
                            (&chunk.nr, u64::MAX),
                        ],
                    );
                    let gn_rows = gpu.bind_ranges(
                        &chunk.gn_rows,
                        &[
                            (&chunk.dno, u64::MAX),
                            (&chunk.dnz, u64::MAX),
                            (&ng, u64::MAX),
                        ],
                    );
                    let qkv_s = chunk.batch_set(&gpu, &qkv, &qa_xq, &qa_xs, &qa_sx, &cb_dny, 0);
                    let z_s = chunk.batch_set(&gpu, &z, &qa_xq, &qa_xs, &qa_sx, &cb_dnz, 1);
                    let out_s = chunk.batch_set(&gpu, &out, &qc_xq, &qc_xs, &qc_sx, &cb_o, 2);
                    let gate = chunk.batch_set(&gpu, &ffn.gate, &qa_xq, &qa_xs, &qa_sx, &cb_g, 3);
                    let up = chunk.batch_set(&gpu, &ffn.up, &qa_xq, &qa_xs, &qa_sx, &cb_u, 4);
                    let down = chunk.batch_set(&gpu, &ffn.down, &qd_xq, &qd_xs, &qd_sx, &cb_d, 5);
                    ChunkLayer {
                        dm_src: vec![qkv, z, out, ffn.gate, ffn.up, ffn.down],
                        n1,
                        n2,
                        conv: Some(conv),
                        l2q: Some(l2q),
                        l2k: Some(l2k),
                        gk: Some(gk),
                        rule: Some(rule),
                        gn: Some(gn),
                        qkv: qkv_s,
                        z: Some(z_s),
                        out: out_s,
                        q: None,
                        k: None,
                        v: None,
                        o: None,
                        gate,
                        up,
                        down,
                        conv_rows: Some((conv_rows_a, conv_rows_b)),
                        conv_state: Some((convst, convst2, convst_ptr, convst2_ptr)),
                        l2q_rows: Some(l2q_rows),
                        l2k_rows: Some(l2k_rows),
                        gk_rows: Some(gk_rows),
                        rule_rows: Some(rule_rows),
                        gn_rows: Some(gn_rows),
                        recur_ptr,
                    }
                };
                chunk.layers.push(cl);
                kv_dev.push(None);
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
                let cl = {
                    let n1 = gpu.bind_ranges(
                        &chunk.norm0,
                        &[
                            (&chunk.res, u64::MAX),
                            (&ln1, u64::MAX),
                            (&chunk.x, u64::MAX),
                        ],
                    );
                    let n2 = gpu.bind_ranges(
                        &chunk.norm_add,
                        &[
                            (&chunk.res, u64::MAX),
                            (&ln2, u64::MAX),
                            (&chunk.o, u64::MAX),
                            (&chunk.x, u64::MAX),
                        ],
                    );
                    let (qa_xq, qa_xs, qa_sx) = (chunk.qa.xq, chunk.qa.xs, chunk.qa.sx);
                    let (qc_xq, qc_xs, qc_sx) = (chunk.qc.xq, chunk.qc.xs, chunk.qc.sx);
                    let (qd_xq, qd_xs, qd_sx) = (chunk.qd.xq, chunk.qd.xs, chunk.qd.sx);
                    let (cb_o, cb_g, cb_u, cb_d, cb_q, cb_k, cb_v) = (
                        chunk.o, chunk.g, chunk.u, chunk.d, chunk.q, chunk.k, chunk.v,
                    );
                    let q_s = chunk.batch_set(&gpu, &q, &qa_xq, &qa_xs, &qa_sx, &cb_q, 0);
                    let k_s = chunk.batch_set(&gpu, &k, &qa_xq, &qa_xs, &qa_sx, &cb_k, 1);
                    let v_s = chunk.batch_set(&gpu, &v, &qa_xq, &qa_xs, &qa_sx, &cb_v, 2);
                    let o_s = chunk.batch_set(&gpu, &o_, &qc_xq, &qc_xs, &qc_sx, &cb_o, 3);
                    let gate = chunk.batch_set(&gpu, &ffn.gate, &qa_xq, &qa_xs, &qa_sx, &cb_g, 4);
                    let up = chunk.batch_set(&gpu, &ffn.up, &qa_xq, &qa_xs, &qa_sx, &cb_u, 5);
                    let down = chunk.batch_set(&gpu, &ffn.down, &qd_xq, &qd_xs, &qd_sx, &cb_d, 6);
                    ChunkLayer {
                        dm_src: vec![q, k, v, o_, ffn.gate, ffn.up, ffn.down],
                        n1,
                        n2,
                        conv: None,
                        l2q: None,
                        l2k: None,
                        gk: None,
                        rule: None,
                        gn: None,
                        qkv: q_s,
                        z: None,
                        out: o_s,
                        q: Some(q_s),
                        k: Some(k_s),
                        v: Some(v_s),
                        o: Some(o_s),
                        gate,
                        up,
                        down,
                        conv_rows: None,
                        conv_state: None,
                        l2q_rows: None,
                        l2k_rows: None,
                        gk_rows: None,
                        rule_rows: None,
                        gn_rows: None,
                        recur_ptr: None,
                    }
                };
                chunk.layers.push(cl);
                kv_dev.push(if attn_dev {
                    let knn = nkv * hd;
                    let kbuf = gpu.device_buffer(kv_cap * knn * 4);
                    let vbuf = gpu.device_buffer(kv_cap * knn * 4);
                    let qbuf = gpu.device_buffer(qnn * 4);
                    let (obuf, optr) = gpu.host_read_buffer(qnn * 4);
                    let (sbytes, wbytes) = nous::gpu::nn::attn_read_scratch(kv_cap, nh);
                    let sbuf = gpu.device_buffer(sbytes);
                    let wbuf = gpu.device_buffer(wbytes);
                    let (pbuf, pptr) = gpu.host_buffer(8);
                    let ar = nous::gpu::nn::AttnRead::f32(hd as u32, nh as u32, nkv as u32, 32);
                    let pipe = gpu.pipeline(&nous::gpu::nn::attn_read_bytes(&ar), ar.bindings());
                    let set = gpu.bind(&pipe, &[&qbuf, &kbuf, &vbuf, &obuf, &sbuf, &wbuf, &pbuf]);
                    Some(DevKv {
                        k: kbuf,
                        v: vbuf,
                        q: qbuf,
                        out: obuf,
                        out_ptr: optr,
                        scores: sbuf,
                        weights: wbuf,
                        params: pbuf,
                        params_ptr: pptr.cast(),
                        set,
                        pipe,
                        cap: kv_cap,
                    })
                } else {
                    None
                });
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
            kv: kv_dev
                .into_iter()
                .map(|dev| HostKv {
                    k: Vec::new(),
                    v: Vec::new(),
                    dev,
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
            attn_dev,
            chunk,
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

    /// Set the GDN tail's carrier dial after load (Orca items 748 and 709): the A/B arm of the
    /// quality row and the pins. 0 the device per-token rule (the default), 1 the DEVICE chunk
    /// form (the opt-in), 2 the host chunked form, 3 the host per-token rule. The stage buffers exist when
    /// `SERVEFOLD_BONSAI_GDN_CHUNKED` was non-zero at load; the device chunk's carrier only when
    /// it was 1 (a flip to 1 without it is refused by name).
    pub fn set_gdn_dial(&mut self, dial: u8) {
        self.chunk.gdn_dial = dial;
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
    // the parallel host read touches the mirror only: the carrier's raw handles never cross a
    // thread boundary
    let (km, vm) = (&kv.k, &kv.v);
    out.par_chunks_exact_mut(hd)
        .enumerate()
        .for_each(|(h, oh)| {
            let kvh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut scores = vec![0f64; n];
            let mut mx = NEG_BIG;
            for (pp, sc) in scores.iter_mut().enumerate() {
                let kp = &km[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
                let s = (0..hd).map(|i| qh[i] as f64 * kp[i] as f64).sum::<f64>() * scale;
                *sc = s;
                mx = mx.max(s);
            }
            // the one host line item 723 changes: the pinned software exp, the device's own
            let ex: Vec<f64> = scores
                .iter()
                .map(|s| f64::from(nous::gpu::nn::exp_pinned((s - mx) as f32)))
                .collect();
            let z: f64 = ex.iter().sum();
            for (pp, &ee) in ex.iter().enumerate() {
                let vp = &vm[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
                let a = (ee / z) as f32;
                for i in 0..hd {
                    oh[i] += a * vp[i];
                }
            }
        });
    out
}

// ══ THE CHUNKED PREFILL (Orca item 709) ══════════════════════════════════════════════════════
//
// The batch GEMM over the PQ2_0 chart (`gemv_dp4a_batch_module`) reads a weight word once and
// dots it against `bt` activation columns, so `C` prompt rows cost the weight traffic of one.
// The activation chart of `C` rows is `C` contiguous per-column faces (`XQ[j·k/4 + c]`,
// `XS[j·blocks + b]`), which is exactly what the per-row quantizer writes for one row: column
// `i` is the row's own words at byte offset `i·k`. Nothing is copied into a batch layout.
//
// Every per-row kernel (norm, fold, quantize, the GDN tail, SiLU) binds the C-row buffers at its
// row's byte offset through apeiron's DYNAMIC descriptor offsets (PR 123): the descriptor set is
// written once and rebound per dispatch, so a row window is a binding, not a copy.
//
// The order is LAYER-MAJOR over a super-chunk of [`CHUNK_ROWS`] rows: every row of one layer,
// then the next layer. That is what makes the batch DM32 scratch affordable - it is rebuilt once
// per projection per layer per super-chunk instead of once per C-row chunk, and one slot per
// projection of the layer (at most [`CHUNK_DM32_SLOTS`]) holds them all at once. The residual
// stream of the super-chunk is the only buffer that grows with the prompt, and it is a fixed
// [`CHUNK_ROWS`]·hidden.

/// Rows per super-chunk: the residual stream is `CHUNK_ROWS·hidden·4` bytes on the device
/// (40 MiB at the 27B's 5120 hidden), independent of the prompt length, and the DM32 scratch is
/// rebuilt once per super-chunk.
const CHUNK_ROWS: usize = 2048;
/// The batch tile of the chunk GEMM (`gemv_dp4a_batch_module`'s `bt`): one weight word dotted
/// against this many activation columns.
const CHUNK_BT: u32 = 4;
/// The widest chunk the dial can ask for (`serve::model::deltanet::CHUNK_MAX`): every C-row
/// buffer is sized for it, so any dial value runs without reallocating.
const CHUNK_ALLOC: usize = 64;
/// One DM32 scratch per projection of a layer, at most (6 GDN projections, 7 attention).
const CHUNK_DM32_SLOTS: usize = 7;

/// The cooperative-matrix PQ2 GEMM is the chunk's projection kernel when the shape admits it
/// ([`coop_applies`]) and the dial does not force the DP4A batch: `SERVEFOLD_BONSAI_COOPMAT=0` is
/// the fallback arm (and the A/B), unset or `1` the coopmat path. It is not a chunk-width rule:
/// the chunk dial's auto stays 0 (the sequential path) exactly as before.
fn coop_on() -> bool {
    std::env::var_os("SERVEFOLD_BONSAI_COOPMAT").is_none_or(|v| v != "0")
}

/// The device attention read (item 723) is the chain's read when the carrier is allocated:
/// `SERVEFOLD_BONSAI_DEV_ATTN=0` keeps the host twin (the A/B arm and the fallback), unset or `1`
/// is the device read. Captured at load with the other levers.
fn dev_attn_on() -> bool {
    std::env::var_os("SERVEFOLD_BONSAI_DEV_ATTN").is_none_or(|v| v != "0")
}

/// The GDN tail's carrier dial (Orca items 748 and 709), captured once at load like the other
/// levers: `SERVEFOLD_BONSAI_GDN_CHUNKED` unset or `0` is the device per-token rule (the default);
/// `=1` the DEVICE chunk form, apeiron's `delta_chunk_module` over the rows, as the opt-in arm;
/// `=2` the HOST chunked form (`delta_head_chunk`, the identity pin's other backend) and `=3` the
/// host per-token rule (`delta_head_step_ref`, the A/B oracle carrier). The chunk form is the
/// opt-in because the measurement found it slower than the device rule on every row and it
/// costs the decode path its device-local state; the host forms are oracles, never defaults.
/// The chunk form and the host arms need the tail's stage buffers host-visible (the device
/// chunk stages the rule's own words); they are allocated when this is non-zero.
fn gdn_dial() -> u8 {
    match std::env::var("SERVEFOLD_BONSAI_GDN_CHUNKED")
        .ok()
        .as_deref()
    {
        Some("1") => 1,
        Some("2") => 2,
        Some("3") => 3,
        _ => 0,
    }
}

/// Whether the cooperative-matrix PQ2 GEMM can serve this projection: the kernel reads the file's
/// stored 128-weight scale groups (`k % 128 == 0`), stages whole K32 pairs (`k % 64 == 0`) and
/// stores 16-row fragments (`m % 16 == 0`). Every Bonsai projection is a PQ2_0 tensor of the file,
/// so the shapes hold; the test is the law, not an assumption.
fn coop_applies(pr: &Proj) -> bool {
    pr.m > 0
        && pr.m.is_multiple_of(16)
        && pr.k.is_multiple_of(128)
        && pr.k.is_multiple_of(32 * nous::gpu::nn::TILE_KB as usize)
}

/// One dispatch through a DYNAMIC layout: the pipeline, the one descriptor set it rebinds, the
/// workgroups and the per-binding byte offsets (binding order).
struct Dd {
    pipe: Pipeline,
    dset: DescriptorSet,
    groups: (u32, u32),
    offs: Vec<u32>,
}

/// Record and submit a list of dynamic dispatches: one `run_offsets`, one submit.
fn run_dd(gpu: &Gpu, ds: &[Dd]) {
    let list: Vec<DispatchOffset> = ds
        .iter()
        .map(|d| DispatchOffset {
            pipe: d.pipe,
            dset: d.dset,
            groups: d.groups,
            offsets: &d.offs,
        })
        .collect();
    gpu.run_offsets(&list);
}

/// A dynamic pipeline and the descriptor set binding its buffers once: the ranges are the
/// buffers' full sizes, and each dispatch's offsets position the window inside them.
fn dyn_site(gpu: &Gpu, spv: &[u8], bufs: &[(&Buffer, u64)]) -> (Pipeline, DescriptorSet) {
    let pipe = gpu.pipeline_offset(spv, bufs.len() as u32);
    let dset = gpu.bind_ranges(&pipe, bufs);
    (pipe, dset)
}

/// The fold's own sign vector for width `k` (an empty contract is the all-ones vector,
/// apeiron's own default).
fn fold_sign_vec(fold: &HadamardFold, k: usize) -> Vec<i8> {
    fold.signs
        .iter()
        .find(|(w, _)| *w == k)
        .map(|(_, v)| v.iter().map(|&x| x as i8).collect())
        .unwrap_or_else(|| vec![1i8; k])
}

/// The same vector packed as the FWHT kernel reads it per row.
fn fold_signs(fold: &HadamardFold, k: usize) -> Vec<u32> {
    pack_signs(&fold_sign_vec(fold, k))
}

/// A dynamic pipeline with its descriptor set: what one chunk dispatch binds.
#[derive(Clone, Copy)]
struct BSite {
    pipe: Pipeline,
    dset: DescriptorSet,
    /// the projection's output rows (the batch kernel's `m`, its x workgroups)
    m: usize,
    /// the cooperative-matrix kernel (its grid is tiles, not `m/local` rows); `false` is the
    /// DP4A batch over the DM32 scratch
    coop: bool,
    /// the same PQ2 face with the token limit set to half the tile (item 720's `TOK`): a chunk of
    /// at most that many rows does no MMA work on the padded columns, the live fragments'
    /// arithmetic unchanged
    tail: Option<(Pipeline, DescriptorSet)>,
}

/// One layer's dynamic descriptor sets for the chunk path: one set per kernel, each binding this
/// layer's buffers once and rebound per row with a byte offset.
struct ChunkLayer {
    dm_src: Vec<Proj>,
    n1: DescriptorSet,
    n2: DescriptorSet,
    conv: Option<DescriptorSet>,
    l2q: Option<DescriptorSet>,
    l2k: Option<DescriptorSet>,
    gk: Option<DescriptorSet>,
    rule: Option<DescriptorSet>,
    gn: Option<DescriptorSet>,
    qkv: BSite,
    z: Option<BSite>,
    out: BSite,
    q: Option<BSite>,
    k: Option<BSite>,
    v: Option<BSite>,
    o: Option<BSite>,
    gate: BSite,
    up: BSite,
    down: BSite,
    /// the GDN tail's row-batched sets (item 720), and the two conv state buffers with their
    /// host mappings: the conv alternates A (state -> alt) and B (alt -> state) per chunk, and
    /// the last chunk's state is copied back to `state` when the chunk count is odd
    conv_rows: Option<(DescriptorSet, DescriptorSet)>,
    conv_state: Option<(Buffer, Buffer, *mut u8, *mut u8)>,
    l2q_rows: Option<DescriptorSet>,
    l2k_rows: Option<DescriptorSet>,
    gk_rows: Option<DescriptorSet>,
    rule_rows: Option<DescriptorSet>,
    gn_rows: Option<DescriptorSet>,
    /// the recurrent state's host mapping, present when the GDN host dial is on (the host tail
    /// reads and writes the same f32 state the device rule does)
    recur_ptr: Option<*mut u8>,
}

/// The chunk path's device state: the C-row working windows (one per stage), the C-row activation
/// charts, the per-layer DM32 scratch and every dynamic pipeline/set. Built once at load.
struct Chunk {
    x: Buffer,
    x_ptr: *mut u8,
    q32: Buffer,
    status: Buffer,
    status_ptr: *mut u32,
    qa: Chart,
    qc: Chart,
    qd: Chart,
    dny: Buffer,
    dnz: Buffer,
    o: Buffer,
    g: Buffer,
    u: Buffer,
    d: Buffer,
    gu: Buffer,
    gu_ptr: *mut u8,
    dno: Buffer,
    dno_ptr: *mut u8,
    attn: Buffer,
    attn_ptr: *mut u8,
    q: Buffer,
    q_ptr: *mut u8,
    k: Buffer,
    k_ptr: *mut u8,
    v: Buffer,
    v_ptr: *mut u8,
    dnb: Buffer,
    dngv: Buffer,
    dm32: Vec<Buffer>,
    logits: Buffer,
    logits_ptr: *mut u8,
    /// the super-chunk residual stream
    res: Buffer,
    toq_h: Pipeline,
    toq_v: Pipeline,
    toq_f: Pipeline,
    tof_h: Pipeline,
    tof_v: Pipeline,
    tof_f: Pipeline,
    fwht: Pipeline,
    quant_h: Pipeline,
    quant_v: Pipeline,
    quant_f: Pipeline,
    norm0: Pipeline,
    norm_add: Pipeline,
    conv: Pipeline,
    l2q: Pipeline,
    l2k: Pipeline,
    gk: Pipeline,
    rule: Pipeline,
    gn: Pipeline,
    silu: Pipeline,
    add: Pipeline,
    head: Pipeline,
    batch: HashMap<(usize, usize), Pipeline>,
    sq_qa: DescriptorSet,
    sq_qc: DescriptorSet,
    sq_qc_attn: DescriptorSet,
    sq_qd: DescriptorSet,
    stq_x: DescriptorSet,
    stq_attn: DescriptorSet,
    stq_gu: DescriptorSet,
    sfwht_h: DescriptorSet,
    sfwht_v: DescriptorSet,
    sfwht_f: DescriptorSet,
    stf_x: DescriptorSet,
    stf_attn: DescriptorSet,
    stf_gu: DescriptorSet,
    s_silu: DescriptorSet,
    s_add: DescriptorSet,
    s_head: DescriptorSet,
    s_final: DescriptorSet,
    /// the cooperative-matrix PQ2 GEMM per projection shape, when the path is on
    coop: HashMap<(usize, usize), Pipeline>,
    /// the same kernel's half-tile token tail per projection shape
    tail: HashMap<(usize, usize), Pipeline>,
    /// the dial captured ONCE at load: the projection sets are bound for it and the row
    /// padding must be the kernel's own, so a mid-process change of the variable is ignored
    coop_dial: bool,
    /// the rows every C-row window is sized for (the fold batch geometry's row count)
    alloc_rows: usize,
    /// the fold's pre-item-720 per-row dispatch list (the A/B arm of the equivalence pin);
    /// `SERVEFOLD_BONSAI_ROW_FOLD` read once at load, the batch forms the default
    row_fold: bool,
    /// the GDN tail's pre-item-720 per-row form (`SERVEFOLD_BONSAI_ROW_TAIL`), the A/B arm
    row_tail: bool,
    /// the GDN tail's carrier dial (`SERVEFOLD_BONSAI_GDN_CHUNKED`, Orca items 748 and 709),
    /// captured at load: 0 the device per-token rule (the default), 1 the DEVICE chunk form
    /// (the opt-in), 2 the host chunked form, 3 the host per-token rule.
    gdn_dial: u8,
    /// the GDN tail's stage buffers' host mappings, present when `gdn_dial != 0`: the
    /// post-conv/norm `q|k|v` rows, the `beta` and `decay` scalars (the readout's `dno_ptr` is
    /// already a host mapping on every arm)
    dny_out_ptr: *mut u8,
    dnb_ptr: *mut u8,
    dngv_ptr: *mut u8,
    /// the conv rows kernel's output window (never in place: a later row reads earlier rows)
    dny_out: Buffer,
    /// the rows kernels' one-word row count, host-visible, written per chunk
    nr: Buffer,
    nr_ptr: *mut u32,
    conv_rows: Pipeline,
    l2q_rows: Pipeline,
    l2k_rows: Pipeline,
    gk_rows: Pipeline,
    rule_rows: Pipeline,
    gn_rows: Pipeline,
    /// the DEVICE chunk form (Orca item 748's `delta_chunk_module`, this seat's wiring): the
    /// per-head Q32.32 carrier and its scratch, allocated when the load-time dial is 1. `s`,
    /// `q|k|v`, `decay`, `beta` and `out` are host-visible (the chain stages the rule's own words
    /// and reads the readout back); `u` and `s0` are the kernel's scratch; `c` is the deferred
    /// decay, one word a head, written once at load (the kernel never writes it: the exit state
    /// is real, so the caller holds `c = 1`).
    dc_on: bool,
    dc_s: Buffer,
    dc_s_ptr: *mut u8,
    dc_c: Buffer,
    dc_c_ptr: *mut u8,
    dc_q: Buffer,
    dc_q_ptr: *mut u8,
    dc_k: Buffer,
    dc_k_ptr: *mut u8,
    dc_v: Buffer,
    dc_v_ptr: *mut u8,
    dc_dec: Buffer,
    dc_dec_ptr: *mut u8,
    dc_bet: Buffer,
    dc_bet_ptr: *mut u8,
    dc_out: Buffer,
    dc_out_ptr: *mut u8,
    dc_u: Buffer,
    dc_s0: Buffer,
    /// the chunk kernel's refusal channel: ONE status word per head (the fixed head's channel)
    dc_status: Buffer,
    dc_status_ptr: *mut u32,
    /// the chunk kernel per chunk width (the width is a specialization constant)
    dc_chunks: HashMap<u32, (Pipeline, DescriptorSet)>,
    layers: Vec<ChunkLayer>,
}

impl Chunk {
    /// The batch GEMM's descriptor set for one projection reading chart `xq` (with its `xs`/`sx`)
    /// into `out`, over DM32 slot `slot`. The pipeline is shared per `(m, k)`.
    #[allow(clippy::too_many_arguments)]
    fn batch_set(
        &mut self,
        gpu: &Gpu,
        pr: &Proj,
        xq: &Buffer,
        xs: &Buffer,
        sx: &Buffer,
        out: &Buffer,
        slot: usize,
    ) -> BSite {
        let wb = (pr.k / 16 * pr.m * 4) as u64;
        if self.coop_dial && coop_applies(pr) {
            // The PQ2_0 face of the one cooperative-matrix kernel: DM is the FILE's stored
            // scale word (no DM32 expansion), the codes widened in the kernel.
            let pipe = *self.coop.entry((pr.m, pr.k)).or_insert_with(|| {
                gpu.pipeline_offset(
                    &nous::gpu::nn::coopmat_gemm_pq2_bytes(pr.m as u32, pr.k as u32),
                    6,
                )
            });
            let dset = gpu.bind_ranges(
                &pipe,
                &[
                    (&pr.w, wb),
                    (xq, u64::MAX),
                    (out, u64::MAX),
                    (&pr.dm, u64::MAX),
                    (xs, u64::MAX),
                    (sx, u64::MAX),
                ],
            );
            // the half-tile tail: a chunk of at most TILE_BN/2 rows leaves the second half of the
            // token tile as padding, and this face's fragments there do no work
            let tail_pipe = *self.tail.entry((pr.m, pr.k)).or_insert_with(|| {
                gpu.pipeline_offset(
                    &nous::gpu::nn::coopmat_gemm_pq2_tail_bytes(
                        pr.m as u32,
                        pr.k as u32,
                        nous::gpu::nn::TILE_BN / 2,
                    ),
                    6,
                )
            });
            let tail = gpu.bind_ranges(
                &tail_pipe,
                &[
                    (&pr.w, wb),
                    (xq, u64::MAX),
                    (out, u64::MAX),
                    (&pr.dm, u64::MAX),
                    (xs, u64::MAX),
                    (sx, u64::MAX),
                ],
            );
            return BSite {
                pipe,
                m: pr.m,
                coop: true,
                tail: Some((tail_pipe, tail)),
                dset,
            };
        }
        let pipe = *self.batch.entry((pr.m, pr.k)).or_insert_with(|| {
            gpu.pipeline_offset(
                &nous::gpu::simt::dp4a::gemv_dp4a_batch_bytes(
                    pr.m as u32,
                    pr.k as u32,
                    LOCAL,
                    Carrier::Q2,
                    CHUNK_BT,
                ),
                6,
            )
        });
        BSite {
            pipe,
            m: pr.m,
            coop: false,
            tail: None,
            dset: gpu.bind_ranges(
                &pipe,
                &[
                    (&pr.w, wb),
                    (xq, u64::MAX),
                    (out, u64::MAX),
                    (&self.dm32[slot], u64::MAX),
                    (xs, u64::MAX),
                    (sx, u64::MAX),
                ],
            ),
        }
    }
}

// SAFETY: as `DeviceChain`: the chunk owns its Vulkan buffers and mappings exclusively, and every
// dispatch is reached through `&mut DeviceChain`.
unsafe impl Send for Chunk {}

impl Chunk {
    /// **The GDN tail's recurrence on the host** (Orca item 748), the experimental carrier the
    /// `SERVEFOLD_BONSAI_GDN_CHUNKED` dial selects. The conv, the L2 norms and the two gate
    /// scalars have already run as the chain's device kernels into the host-visible stage
    /// buffers, so the inputs are the device rule's own words, bit for bit: only the
    /// recurrence's carrier differs. The `q|k|v` rows are read as the rule kernel indexes them
    /// (q at `kh·hd`, k at `kd + kh·hd`, v at `2·kd + h·hd`, the query carrying `1/√hd`), the
    /// decay is `exp(g)` and beta the sigmoid the gk kernel wrote, and the state maps between the
    /// chain's f32 store (`M[j][i] = S[i][j]`) and the kernel's key-row-major Q32.32 words.
    ///
    /// The arms: `3` the per-token rule (`delta_head_step_ref`, the A/B oracle), `2` the composed
    /// WY/UT chunk (`delta_head_chunk`), `1` the same chunk whose state transition is the exact
    /// [`nous::engine::ChunkAffine`] monoid (`delta_chunk_pair` + `delta_chunk_apply`). The
    /// readout is always the chunk's own; the state at `1` is the monoid's.
    fn gdn_host_tail(&mut self, dn: &DnShape, li: usize, n: usize) -> Result<(), String> {
        let dial = self.gdn_dial;
        let (hd, nk, nv) = (dn.head_dim, dn.n_k_heads, dn.n_v_heads);
        let (kd, vd, cd) = (dn.key_dim(), dn.value_dim(), dn.conv_dim());
        let recur_ptr = self.layers[li]
            .recur_ptr
            .ok_or("the GDN host dial: no host recurrent state")?;
        let (x_ptr, b_ptr, g_ptr, o_ptr) =
            (self.dny_out_ptr, self.dnb_ptr, self.dngv_ptr, self.dno_ptr);
        if x_ptr.is_null() || b_ptr.is_null() || g_ptr.is_null() {
            return Err(String::from("the GDN host dial: no host stage buffer"));
        }
        // SAFETY: host-visible, coherent windows of the sizes allocated at load for this chunk;
        // the device work that wrote them has been submitted and waited for by `run_dd`.
        let x = unsafe { std::slice::from_raw_parts(x_ptr.cast::<f32>(), n * cd) };
        let bb = unsafe { std::slice::from_raw_parts(b_ptr.cast::<f32>(), n * nv) };
        let gg = unsafe { std::slice::from_raw_parts(g_ptr.cast::<f32>(), n * nv) };
        let oo = unsafe { std::slice::from_raw_parts_mut(o_ptr.cast::<f32>(), n * vd) };
        let state =
            unsafe { std::slice::from_raw_parts_mut(recur_ptr.cast::<f32>(), nv * hd * hd) };
        let scale = 1.0f64 / (hd as f64).sqrt();
        let q32 = crate::serve::model::q32_word;
        for h in 0..nv {
            let kh = h % nk;
            let mut q = vec![0i64; n * hd];
            let mut k = vec![0i64; n * hd];
            let mut v = vec![0i64; n * hd];
            let mut decay = vec![0i64; n];
            let mut beta = vec![0i64; n];
            for t in 0..n {
                let row = &x[t * cd..(t + 1) * cd];
                for i in 0..hd {
                    q[t * hd + i] = q32(f64::from(row[kh * hd + i]) * scale);
                    k[t * hd + i] = q32(f64::from(row[kd + kh * hd + i]));
                    v[t * hd + i] = q32(f64::from(row[2 * kd + h * hd + i]));
                }
                decay[t] = q32(f64::from(gg[t * nv + h].exp()));
                beta[t] = q32(f64::from(bb[t * nv + h]));
            }
            // The Q32.32 carrier cannot hold a decay below one LSB; the device's f32 can. A
            // decay word of zero would make the deferred product refuse (c <= 0), so the host
            // arm floors it at 2^-32: a contribution the Q32 grid cannot represent either way.
            for d in decay.iter_mut() {
                if *d == 0 {
                    *d = 1;
                }
            }
            let m = &mut state[h * hd * hd..(h + 1) * hd * hd];
            let mut s = vec![0i64; hd * hd];
            for j in 0..hd {
                for i in 0..hd {
                    s[i * hd + j] = q32(f64::from(m[j * hd + i]));
                }
            }
            let mut c = 1i64 << 32;
            let out = match dial {
                3 => {
                    // the per-token rule as the composed kernel at C = 1 (the step oracle):
                    // `delta_head_chunk` is exact against `delta_head_step_ref` at one row, and
                    // it keeps the deferred decay inside the chunk's own precision instead of
                    // refusing when a long run's decay underflows the Q32.32 `c`.
                    let mut o = Vec::with_capacity(n * hd);
                    for t in 0..n {
                        let row = nous::engine::delta_head_chunk(
                            &mut s,
                            &mut c,
                            &q[t * hd..(t + 1) * hd],
                            &k[t * hd..(t + 1) * hd],
                            &v[t * hd..(t + 1) * hd],
                            &decay[t..t + 1],
                            &beta[t..t + 1],
                            hd,
                            hd,
                            1,
                        )
                        .map_err(|e| {
                            format!("layer {li} head {h} token {t}: the GDN host per-token rule refused: {e:?}")
                        })?;
                        o.extend_from_slice(&row);
                    }
                    o
                }
                1 => {
                    let s_in = s.clone();
                    let (map, _) =
                        nous::engine::delta_chunk_pair(&q, &k, &v, &decay, &beta, hd, hd, n)
                            .map_err(|e| {
                                format!(
                                    "layer {li} head {h}: the GDN host chunk pair refused: {e:?}"
                                )
                            })?;
                    let s_pair = nous::engine::delta_chunk_apply(&map, &s_in).map_err(|e| {
                        format!("layer {li} head {h}: the GDN host chunk apply refused: {e:?}")
                    })?;
                    let o = nous::engine::delta_head_chunk(
                        &mut s, &mut c, &q, &k, &v, &decay, &beta, hd, hd, n,
                    )
                    .map_err(|e| {
                        format!("layer {li} head {h}: the GDN host chunk refused: {e:?}")
                    })?;
                    s = s_pair;
                    o
                }
                _ => nous::engine::delta_head_chunk(
                    &mut s, &mut c, &q, &k, &v, &decay, &beta, hd, hd, n,
                )
                .map_err(|e| format!("the GDN host chunk refused: {e:?}"))?,
            };
            // the deferred decay folded in, then back onto the chain's f32 store
            for j in 0..hd {
                for i in 0..hd {
                    let w = (i128::from(s[i * hd + j]) * i128::from(c) + (1i128 << 31)) >> 32;
                    m[j * hd + i] = (w as f64 / 4294967296.0) as f32;
                }
            }
            for t in 0..n {
                for l in 0..hd {
                    oo[t * vd + h * hd + l] = (out[t * hd + l] as f64 / 4294967296.0) as f32;
                }
            }
        }
        Ok(())
    }

    /// **The GDN tail's recurrence on the DEVICE** (Orca item 748's `delta_chunk_module`, this
    /// seat's wiring): the default carrier. The conv, the L2 norms and the two gate scalars are
    /// the chain's own device kernels; this stages their words into the kernel's per-head
    /// Q32.32 layout with the same conversions the host chunk form uses, dispatches the one
    /// chunk kernel, and writes the readout and the exit state back onto the chain's f32 stores.
    /// Bit-identical to the host chunk form by the module's own exactness.
    fn gdn_device_tail(
        &mut self,
        gpu: &Gpu,
        dn: &DnShape,
        li: usize,
        n: usize,
    ) -> Result<(), String> {
        if !self.dc_on {
            return Err(String::from(
                "the GDN device chunk dial is on but its carrier was not allocated at load",
            ));
        }
        if n < 2 {
            return Err(format!(
                "the GDN device chunk form needs 2..=CHUNK_MAX rows, got {n}"
            ));
        }
        let (hd, nk, nv) = (dn.head_dim, dn.n_k_heads, dn.n_v_heads);
        let (kd, vd, cd) = (dn.key_dim(), dn.value_dim(), dn.conv_dim());
        let recur_ptr = self.layers[li]
            .recur_ptr
            .ok_or("the GDN device chunk: no host recurrent state")?;
        let (x_ptr, b_ptr, g_ptr, o_ptr) =
            (self.dny_out_ptr, self.dnb_ptr, self.dngv_ptr, self.dno_ptr);
        if x_ptr.is_null() || b_ptr.is_null() || g_ptr.is_null() {
            return Err(String::from("the GDN device chunk: no host stage buffer"));
        }
        // SAFETY: host-visible, coherent windows of the sizes allocated at load; the device work
        // that wrote them was submitted and waited for by `run_dd`.
        let x = unsafe { std::slice::from_raw_parts(x_ptr.cast::<f32>(), n * cd) };
        let bb = unsafe { std::slice::from_raw_parts(b_ptr.cast::<f32>(), n * nv) };
        let gg = unsafe { std::slice::from_raw_parts(g_ptr.cast::<f32>(), n * nv) };
        let oo = unsafe { std::slice::from_raw_parts_mut(o_ptr.cast::<f32>(), n * vd) };
        let state =
            unsafe { std::slice::from_raw_parts_mut(recur_ptr.cast::<f32>(), nv * hd * hd) };
        let q = unsafe { std::slice::from_raw_parts_mut(self.dc_q_ptr.cast::<i64>(), nv * n * hd) };
        let k = unsafe { std::slice::from_raw_parts_mut(self.dc_k_ptr.cast::<i64>(), nv * n * hd) };
        let v = unsafe { std::slice::from_raw_parts_mut(self.dc_v_ptr.cast::<i64>(), nv * n * hd) };
        let decay =
            unsafe { std::slice::from_raw_parts_mut(self.dc_dec_ptr.cast::<i64>(), nv * n) };
        let beta = unsafe { std::slice::from_raw_parts_mut(self.dc_bet_ptr.cast::<i64>(), nv * n) };
        let s =
            unsafe { std::slice::from_raw_parts_mut(self.dc_s_ptr.cast::<i64>(), nv * hd * hd) };
        let out = unsafe { std::slice::from_raw_parts(self.dc_out_ptr.cast::<i64>(), nv * n * hd) };
        let scale = 1.0f64 / (hd as f64).sqrt();
        let q32 = crate::serve::model::q32_word;
        for h in 0..nv {
            let kh = h % nk;
            let rows = h * n * hd;
            let scal = h * n;
            for t in 0..n {
                let row = &x[t * cd..(t + 1) * cd];
                for i in 0..hd {
                    q[rows + t * hd + i] = q32(f64::from(row[kh * hd + i]) * scale);
                    k[rows + t * hd + i] = q32(f64::from(row[kd + kh * hd + i]));
                    v[rows + t * hd + i] = q32(f64::from(row[2 * kd + h * hd + i]));
                }
                decay[scal + t] = q32(f64::from(gg[t * nv + h].exp()));
                beta[scal + t] = q32(f64::from(bb[t * nv + h]));
            }
            // the Q32.32 carrier cannot hold a decay below one LSB; the host form floors it too
            for d in &mut decay[scal..scal + n] {
                if *d == 0 {
                    *d = 1;
                }
            }
            // the chain's f32 store `M[j][i]` -> the kernel's key-row-major `S[i][j]`
            let m = &state[h * hd * hd..(h + 1) * hd * hd];
            let sp = &mut s[h * hd * hd..(h + 1) * hd * hd];
            for j in 0..hd {
                for i in 0..hd {
                    sp[i * hd + j] = q32(f64::from(m[j * hd + i]));
                }
            }
        }
        let key = n as u32;
        let (pipe, set) = match self.dc_chunks.get(&key).copied() {
            Some(e) => e,
            None => {
                let pipe = gpu.pipeline_offset(
                    &nous::gpu::nn::delta_chunk_bytes(hd as u32, hd as u32, key),
                    12,
                );
                let set = gpu.bind_ranges(
                    &pipe,
                    &[
                        (&self.dc_s, u64::MAX),
                        (&self.dc_c, u64::MAX),
                        (&self.dc_q, u64::MAX),
                        (&self.dc_k, u64::MAX),
                        (&self.dc_v, u64::MAX),
                        (&self.dc_dec, u64::MAX),
                        (&self.dc_bet, u64::MAX),
                        (&self.dc_out, u64::MAX),
                        (&self.dc_u, u64::MAX),
                        (&self.nr, u64::MAX),
                        (&self.dc_status, u64::MAX),
                        (&self.dc_s0, u64::MAX),
                    ],
                );
                self.dc_chunks.insert(key, (pipe, set));
                (pipe, set)
            }
        };
        // the row count the kernel reads, and the per-head refusal words the host zeroes
        // SAFETY: the host-visible windows allocated at load
        unsafe { *self.nr_ptr = n as u32 };
        let st = unsafe { std::slice::from_raw_parts_mut(self.dc_status_ptr, nv) };
        st.fill(0);
        run_dd(
            gpu,
            &[Dd {
                pipe,
                dset: set,
                groups: (1, nv as u32),
                offs: vec![0; 12],
            }],
        );
        let st = unsafe { std::slice::from_raw_parts(self.dc_status_ptr, nv) };
        if let Some(h) = st.iter().position(|w| *w != 0) {
            return Err(format!(
                "layer {li} head {h}: the GDN chunk form refused (a non-positive chunk count, \
                 an entry state word beyond STATE_BOUND, or an exit one)"
            ));
        }
        for h in 0..nv {
            let m = &mut state[h * hd * hd..(h + 1) * hd * hd];
            let sp = &s[h * hd * hd..(h + 1) * hd * hd];
            for j in 0..hd {
                for i in 0..hd {
                    m[j * hd + i] = (sp[i * hd + j] as f64 / 4294967296.0) as f32;
                }
            }
            for t in 0..n {
                for l in 0..hd {
                    oo[t * vd + h * hd + l] =
                        (out[h * n * hd + t * hd + l] as f64 / 4294967296.0) as f32;
                }
            }
        }
        Ok(())
    }
}

/// The chunk path's shared state: the C-row windows and charts, the dynamic pipelines, and the
/// descriptor sets that do not depend on a layer. The per-layer sets are pushed by `load`'s
/// trunk loop ([`ChunkLayer`]).
///
/// Built unconditionally at load, with the dial off too: the per-layer dynamic descriptor sets
/// bind the layer buffers (norms, conv history, recurrent state, the projections) ONCE, and they
/// cannot be rebuilt later without the host state those buffers were built from. The dial selects
/// whether the windows are USED, not whether they exist; their bytes are in the Engine's fit
/// accounting ([`chunk_device_bytes`]).
fn chunk_skeleton(
    gpu: &Gpu,
    b: &AsStoredModel,
    dn: &DnShape,
    head: &Proj,
    out_norm: &Buffer,
) -> Chunk {
    let hidden = b.hidden;
    let dff = b.dff;
    let vd = dn.value_dim();
    let cd = dn.conv_dim();
    let kd = dn.key_dim();
    let gdn_dial = gdn_dial();
    // the host GDN tail (Orca item 748) reads the tail's stages from the host: those buffers are
    // host-visible only when its dial is on, so the device arm's memory is untouched.
    let host_tail = gdn_dial != 0;
    // the DEVICE chunk form (dial 1) owns the per-head Q32.32 carrier below; the host arms (2, 3)
    // do not allocate it, and a mid-process flip to 1 without it is refused by name.
    let dc_on = gdn_dial == 1;
    let c = CHUNK_ALLOC;
    let dev = |n: usize| gpu.device_buffer(n * 4);
    let chartc = |k: usize| Chart {
        xq: dev((k / 4) * c),
        sx: dev((k / 32) * c),
        xs: dev((k / 32) * c),
    };
    let qa = chartc(hidden);
    let qc = chartc(vd);
    let qd = chartc(dff);
    let (x, x_ptr) = gpu.host_read_buffer(c * hidden * 4);
    // the Q32.32 words of one row at a time: the widest fold row is the FFN's
    let q32 = gpu.device_buffer(c * dff.max(hidden).max(vd) * 8);
    let (status, status_ptr) = gpu.host_buffer(4);
    // SAFETY: the 4-byte host-visible window just allocated
    unsafe { std::ptr::write(status_ptr.cast::<u32>(), 0) };
    let dny = dev(c * dn.conv_dim());
    let (dny_out, dny_out_ptr) = if host_tail {
        gpu.host_read_buffer(c * dn.conv_dim() * 4)
    } else {
        (dev(c * dn.conv_dim()), std::ptr::null_mut())
    };
    let (nr, nr_ptr) = gpu.host_buffer(4);
    // SAFETY: the 4-byte host-visible window just allocated
    unsafe { std::ptr::write(nr_ptr.cast::<u32>(), 0) };
    let dnz = dev(c * vd);
    let o = dev(c * hidden);
    let g = dev(c * dff);
    let u = dev(c * dff);
    let d = dev(c * hidden);
    let (gu, gu_ptr) = gpu.host_read_buffer(c * dff * 4);
    let (dno, dno_ptr) = gpu.host_read_buffer(c * vd * 4);
    let (attn, attn_ptr) = gpu.host_buffer(c * vd * 4);
    let (q, q_ptr) = gpu.host_read_buffer(c * 2 * b.nh * b.hd * 4);
    let (k, k_ptr) = gpu.host_read_buffer(c * b.nkv * b.hd * 4);
    let (v, v_ptr) = gpu.host_read_buffer(c * b.nkv * b.hd * 4);
    let (dnb, dnb_ptr) = if host_tail {
        gpu.host_read_buffer(c * dn.n_v_heads * 4)
    } else {
        (dev(c * dn.n_v_heads), std::ptr::null_mut())
    };
    let (dngv, dngv_ptr) = if host_tail {
        gpu.host_read_buffer(c * dn.n_v_heads * 4)
    } else {
        (dev(c * dn.n_v_heads), std::ptr::null_mut())
    };
    // one DM32 scratch per projection of a layer: the largest is `dff·hidden/8` bytes
    let dm32_max = dff * hidden / 8;
    let dm32: Vec<Buffer> = (0..CHUNK_DM32_SLOTS)
        .map(|_| gpu.device_buffer(dm32_max))
        .collect();
    let (logits, logits_ptr) = gpu.host_read_buffer(b.vocab * 4);
    let res = dev(CHUNK_ROWS * hidden);
    // ── the DEVICE chunk form's carrier (dial 1) ────────────────────────────────────────────
    // Every buffer is per head, the head the high product of the kernel's layout. The rows are
    // sized for the widest chunk (CHUNK_ALLOC); a dispatch's stride is its own chunk width.
    let (dc_rows_max, dc_hd, dc_nv) = (CHUNK_ALLOC, dn.head_dim, dn.n_v_heads);
    let dc_i64 = |words: usize| -> (Buffer, *mut u8) {
        if dc_on {
            gpu.host_read_buffer(words * 8)
        } else {
            (gpu.device_buffer(8), std::ptr::null_mut())
        }
    };
    let dc_dev = |words: usize| {
        if dc_on {
            gpu.device_buffer(words * 8)
        } else {
            gpu.device_buffer(8)
        }
    };
    let (dc_s, dc_s_ptr) = dc_i64(dc_nv * dc_hd * dc_hd);
    let (dc_c, dc_c_ptr) = dc_i64(dc_nv);
    let (dc_q, dc_q_ptr) = dc_i64(dc_nv * dc_rows_max * dc_hd);
    let (dc_k, dc_k_ptr) = dc_i64(dc_nv * dc_rows_max * dc_hd);
    let (dc_v, dc_v_ptr) = dc_i64(dc_nv * dc_rows_max * dc_hd);
    let (dc_dec, dc_dec_ptr) = dc_i64(dc_nv * dc_rows_max);
    let (dc_bet, dc_bet_ptr) = dc_i64(dc_nv * dc_rows_max);
    let (dc_out, dc_out_ptr) = dc_i64(dc_nv * dc_rows_max * dc_hd);
    let dc_u = dc_dev(dc_nv * dc_rows_max * dc_hd);
    let dc_s0 = dc_dev(dc_nv * dc_hd * dc_hd);
    let (dc_status, dc_status_ptr) = gpu.host_buffer(4 * dc_nv);
    // SAFETY: the host-visible window just allocated for `nv` words
    unsafe { std::ptr::write_bytes(dc_status_ptr, 0, 4 * dc_nv) };
    if dc_on {
        // `c` is one word a head, the deferred decay: the chain enters every chunk at c = 1 and
        // the kernel's exit state is real, so it is written once and never changed
        // SAFETY: the host-visible window just allocated for `nv` words
        unsafe { std::ptr::write_bytes(dc_c_ptr, 0, dc_nv * 8) };
        let c = unsafe { std::slice::from_raw_parts_mut(dc_c_ptr.cast::<i64>(), dc_nv) };
        c.fill(1i64 << 32);
    }

    let site = |spv: &[u8], bufs: &[&Buffer]| -> (Pipeline, DescriptorSet) {
        let p = gpu.pipeline_offset(spv, bufs.len() as u32);
        // the ranges are whole buffers (`VK_WHOLE_SIZE`): the per-dispatch dynamic offset is the
        // window, and a range that stopped short of an access would read zero, not crash
        let r: Vec<(&Buffer, u64)> = bufs.iter().map(|b| (*b, u64::MAX)).collect();
        (p, gpu.bind_ranges(&p, &r))
    };
    // the fold's two conversions are elementwise: one module over the whole CHUNK_ALLOC-row
    // window, dispatched over the rows present (item 720's batch forms)
    let toq = |k: usize| {
        gpu.pipeline_offset(
            &nous::gpu::nn::f32_to_q32_batch_bytes(
                CHUNK_ALLOC as u32,
                k as u32,
                256u32.min(k as u32),
            ),
            3,
        )
    };
    let tof = |k: usize| {
        gpu.pipeline_offset(
            &nous::gpu::nn::q32_to_f32_batch_bytes(
                CHUNK_ALLOC as u32,
                k as u32,
                256u32.min(k as u32),
            ),
            2,
        )
    };
    let (toq_h, toq_v, toq_f) = (toq(hidden), toq(vd), toq(dff));
    let (tof_h, tof_v, tof_f) = (tof(hidden), tof(vd), tof(dff));
    let fwht = gpu.pipeline_offset(
        &nous::gpu::simt::hadamard::fwht_fixed_bytes(
            b.fold.block as u32,
            256u32.min(b.fold.block as u32),
        ),
        3,
    );
    // the rotation indexes the sign vector by the GLOBAL element of the window: the row's vector
    // tiled CHUNK_ALLOC times (item 720's `pack_signs_rows`)
    let sign_rows = |k: usize| {
        gpu.upload(&nous::gpu::nn::pack_signs_rows(
            &fold_sign_vec(&b.fold, k),
            CHUNK_ALLOC,
        ))
    };
    let signs_h = sign_rows(hidden);
    let signs_v = sign_rows(vd);
    let signs_f = sign_rows(dff);
    let stq_x = gpu.bind_ranges(&toq_h, &[(&x, u64::MAX), (&q32, u64::MAX), (&status, 4)]);
    let stq_attn = gpu.bind_ranges(&toq_v, &[(&attn, u64::MAX), (&q32, u64::MAX), (&status, 4)]);
    let stq_gu = gpu.bind_ranges(&toq_f, &[(&gu, u64::MAX), (&q32, u64::MAX), (&status, 4)]);
    let sfwht_h = gpu.bind_ranges(
        &fwht,
        &[(&q32, u64::MAX), (&signs_h, u64::MAX), (&status, 4)],
    );
    let sfwht_v = gpu.bind_ranges(
        &fwht,
        &[(&q32, u64::MAX), (&signs_v, u64::MAX), (&status, 4)],
    );
    let sfwht_f = gpu.bind_ranges(
        &fwht,
        &[(&q32, u64::MAX), (&signs_f, u64::MAX), (&status, 4)],
    );
    let stf_x = gpu.bind_ranges(&tof_h, &[(&q32, u64::MAX), (&x, u64::MAX)]);
    let stf_attn = gpu.bind_ranges(&tof_v, &[(&q32, u64::MAX), (&attn, u64::MAX)]);
    let stf_gu = gpu.bind_ranges(&tof_f, &[(&q32, u64::MAX), (&gu, u64::MAX)]);

    let (quant_h, sq_qa) = site(
        &quantize_vec_bytes(hidden as u32, DPW),
        &[&x, &qa.xq, &qa.sx, &qa.xs],
    );
    let (quant_v, sq_qc) = site(
        &quantize_vec_bytes(vd as u32, DPW),
        &[&dno, &qc.xq, &qc.sx, &qc.xs],
    );
    let (_, sq_qc_attn) = site(
        &quantize_vec_bytes(vd as u32, DPW),
        &[&attn, &qc.xq, &qc.sx, &qc.xs],
    );
    let (quant_f, sq_qd) = site(
        &quantize_vec_bytes(dff as u32, DPW),
        &[&gu, &qd.xq, &qd.sx, &qd.xs],
    );
    let (silu, s_silu) = site(&silu_mul_bytes(dff as u32, SILU_LOCAL, 0), &[&g, &u, &gu]);
    let (add, s_add) = site(&add_inplace_bytes(hidden as u32, LOCAL), &[&res, &d]);
    let (head, s_head) = site(
        &gemv_dp4a_pq2_bytes(head.m as u32, head.k as u32, LOCAL),
        &[&head.w, &qa.xq, &logits, &head.dm, &qa.xs, &qa.sx],
    );
    let norm0 = gpu.pipeline_offset(&rmsnorm_bytes(hidden as u32, b.eps), 3);
    let norm_add = gpu.pipeline_offset(&rmsnorm_add_seg_bytes(hidden as u32, b.eps, 1), 4);
    let s_final = gpu.bind_ranges(
        &norm0,
        &[(&res, u64::MAX), (out_norm, u64::MAX), (&x, u64::MAX)],
    );
    Chunk {
        x,
        x_ptr,
        q32,
        status,
        status_ptr: status_ptr.cast::<u32>(),
        qa,
        qc,
        qd,
        dny,
        dnz,
        o,
        g,
        u,
        d,
        gu,
        gu_ptr,
        dno,
        dno_ptr,
        attn,
        attn_ptr,
        q,
        q_ptr,
        k,
        k_ptr,
        v,
        v_ptr,
        dnb,
        dngv,
        dm32,
        logits,
        logits_ptr,
        res,
        toq_h,
        toq_v,
        toq_f,
        tof_h,
        tof_v,
        tof_f,
        fwht,
        quant_h,
        quant_v,
        quant_f,
        norm0,
        norm_add,
        conv: gpu.pipeline_offset(
            &deltanet_conv_silu_bytes(dn.conv_dim() as u32, dn.d_conv as u32),
            4,
        ),
        l2q: gpu.pipeline_offset(
            &deltanet_l2_heads_bytes(dn.n_k_heads as u32, dn.head_dim as u32, b.eps, 0),
            1,
        ),
        l2k: gpu.pipeline_offset(
            &deltanet_l2_heads_bytes(
                dn.n_k_heads as u32,
                dn.head_dim as u32,
                b.eps,
                dn.key_dim() as u32,
            ),
            1,
        ),
        gk: gpu.pipeline_offset(&deltanet_gk_bytes(dn.n_v_heads as u32), 4),
        rule: gpu.pipeline_offset(
            &deltanet_rule_bytes(
                dn.head_dim as u32,
                dn.n_v_heads as u32,
                dn.n_k_heads as u32,
                (0, dn.key_dim() as u32, 2 * dn.key_dim() as u32),
            ),
            7,
        ),
        gn: gpu.pipeline_offset(
            &deltanet_gate_norm_bytes(dn.head_dim as u32, dn.n_v_heads as u32, b.eps),
            3,
        ),
        conv_rows: gpu.pipeline_offset(
            &nous::gpu::nn::deltanet_conv_silu_rows_bytes(cd as u32, dn.d_conv as u32, cd as u32),
            6,
        ),
        l2q_rows: gpu.pipeline_offset(
            &nous::gpu::nn::deltanet_l2_heads_rows_bytes(
                dn.n_k_heads as u32,
                dn.head_dim as u32,
                b.eps,
                0,
                cd as u32,
            ),
            1,
        ),
        l2k_rows: gpu.pipeline_offset(
            &nous::gpu::nn::deltanet_l2_heads_rows_bytes(
                dn.n_k_heads as u32,
                dn.head_dim as u32,
                b.eps,
                kd as u32,
                cd as u32,
            ),
            1,
        ),
        gk_rows: gpu.pipeline_offset(
            &nous::gpu::nn::deltanet_gk_rows_bytes(dn.n_v_heads as u32, dn.n_v_heads as u32),
            4,
        ),
        rule_rows: gpu.pipeline_offset(
            &nous::gpu::nn::deltanet_rule_rows_bytes(
                dn.head_dim as u32,
                dn.n_v_heads as u32,
                dn.n_k_heads as u32,
                (0, kd as u32, 2 * kd as u32),
                cd as u32,
                dn.n_v_heads as u32,
                vd as u32,
            ),
            8,
        ),
        gn_rows: gpu.pipeline_offset(
            &nous::gpu::nn::deltanet_gate_norm_rows_bytes(
                dn.head_dim as u32,
                dn.n_v_heads as u32,
                b.eps,
                vd as u32,
                vd as u32,
            ),
            3,
        ),
        silu,
        add,
        head,
        batch: HashMap::new(),
        sq_qa,
        sq_qc,
        sq_qc_attn,
        sq_qd,
        stq_x,
        stq_attn,
        stq_gu,
        sfwht_h,
        sfwht_v,
        sfwht_f,
        stf_x,
        stf_attn,
        stf_gu,
        s_silu,
        s_add,
        s_head,
        s_final,
        coop: HashMap::new(),
        tail: HashMap::new(),
        coop_dial: coop_on(),
        alloc_rows: CHUNK_ALLOC,
        row_fold: std::env::var_os("SERVEFOLD_BONSAI_ROW_FOLD").is_some_and(|v| v != "0"),
        row_tail: std::env::var_os("SERVEFOLD_BONSAI_ROW_TAIL").is_some_and(|v| v != "0"),
        gdn_dial,
        dny_out_ptr,
        dnb_ptr,
        dngv_ptr,
        dny_out,
        nr,
        nr_ptr: nr_ptr.cast::<u32>(),
        dc_on,
        dc_s,
        dc_s_ptr,
        dc_c,
        dc_c_ptr,
        dc_q,
        dc_q_ptr,
        dc_k,
        dc_k_ptr,
        dc_v,
        dc_v_ptr,
        dc_dec,
        dc_dec_ptr,
        dc_bet,
        dc_bet_ptr,
        dc_out,
        dc_out_ptr,
        dc_u,
        dc_s0,
        dc_status,
        dc_status_ptr: dc_status_ptr.cast::<u32>(),
        dc_chunks: HashMap::new(),
        layers: Vec::new(),
    }
}

/// One row-window fold + chart: rows `0..n` of width `k` at `src` (row stride `k`), folded in
/// place and quantized into the C-row chart `sq` at column `i`.
///
/// The device arm is apeiron's three kernels at the row's byte offsets; the host arm is the fold's
/// own CPU path (the grouped `ssm_out` permutation, or `SERVEFOLD_BONSAI_HOST_FOLD` for the A/B).
#[allow(clippy::too_many_arguments)]
fn fold_quant_site(
    gpu: &Gpu,
    c: &Chunk,
    n: usize,
    k: usize,
    local: u32,
    block: usize,
    src: *mut u8,
    name: &'static str,
    grouped: Option<(usize, usize, usize)>,
    fold: &HadamardFold,
    toq: Pipeline,
    stq: DescriptorSet,
    fwht: Pipeline,
    sfwht: DescriptorSet,
    tof: Pipeline,
    stf: DescriptorSet,
    quant: Pipeline,
    sq: DescriptorSet,
) -> Result<(), String> {
    let host = grouped.is_some()
        || std::env::var_os("SERVEFOLD_BONSAI_HOST_FOLD").is_some()
        || !k.is_multiple_of(block)
        || !(fold.signs.is_empty() || fold.signs.iter().any(|(w, _)| *w == k));
    if host {
        for i in 0..n {
            // SAFETY: the C-row window at row i, `k` f32 wide
            let x = unsafe { std::slice::from_raw_parts_mut(src.add(i * k * 4).cast::<f32>(), k) };
            fold.fold_activation(name, k, x, grouped)?;
        }
        let mut l: Vec<Dd> = Vec::with_capacity(n);
        for i in 0..n {
            l.push(Dd {
                pipe: quant,
                dset: sq,
                groups: (1, 1),
                offs: vec![
                    (i * k * 4) as u32,
                    (i * (k / 4) * 4) as u32,
                    (i * (k / 32) * 4) as u32,
                    (i * (k / 32) * 4) as u32,
                ],
            });
        }
        run_dd(gpu, &l);
        return Ok(());
    }
    let rows = n as u32;
    let mut l: Vec<Dd> = Vec::with_capacity(3 + n);
    if c.row_fold {
        // the pre-item-720 list: three dispatches a row (the A/B arm of the pin)
        for i in 0..n {
            let xo = (i * k * 4) as u32;
            let qo = (i * k * 8) as u32;
            l.push(Dd {
                pipe: toq,
                dset: stq,
                groups: ((k as u32).div_ceil(local), 1),
                offs: vec![xo, qo, 0],
            });
            l.push(Dd {
                pipe: fwht,
                dset: sfwht,
                groups: ((k / block) as u32, 1),
                offs: vec![qo, 0, 0],
            });
            l.push(Dd {
                pipe: tof,
                dset: stf,
                groups: ((k as u32).div_ceil(local), 1),
                offs: vec![qo, xo],
            });
        }
    } else {
        // item 720's batch forms: one dispatch a kernel over the rows present, every offset 0
        let fb = nous::gpu::nn::FoldBatch::new(c.alloc_rows as u32, k as u32, block as u32, local);
        l.push(Dd {
            pipe: toq,
            dset: stq,
            groups: fb.conv_groups(rows),
            offs: vec![0, 0, 0],
        });
        l.push(Dd {
            pipe: fwht,
            dset: sfwht,
            groups: fb.fwht_groups(rows),
            offs: vec![0, 0, 0],
        });
        l.push(Dd {
            pipe: tof,
            dset: stf,
            groups: fb.conv_groups(rows),
            offs: vec![0, 0],
        });
    }
    // the quantizer stays one workgroup a row
    for i in 0..n {
        l.push(Dd {
            pipe: quant,
            dset: sq,
            groups: (1, 1),
            offs: vec![
                (i * k * 4) as u32,
                (i * (k / 4) * 4) as u32,
                (i * (k / 32) * 4) as u32,
                (i * (k / 32) * 4) as u32,
            ],
        });
    }
    run_dd(gpu, &l);
    Ok(())
}

/// Zero rows `n..npad` of a host-visible row window: the batch kernel reads its columns past
/// the last full tile, and the fold of a zero row is zero, so the padded chart columns are ZEROS
/// rather than whatever the previous chunk left there (or uninitialized words on the first use).
fn zero_rows(ptr: *mut u8, n: usize, npad: usize, row_bytes: usize) {
    if npad > n {
        unsafe {
            std::ptr::write_bytes(ptr.add(n * row_bytes), 0, (npad - n) * row_bytes);
        }
    }
}

/// The batch dispatch for one projection site over `npad` padded activation columns: the DP4A
/// batch's `npad/bt` column tiles, or the cooperative-matrix kernel's own tile grid.
fn bdd(site: BSite, npad: usize) -> Dd {
    if let Some((pipe, dset)) = site.tail {
        if npad <= nous::gpu::nn::TILE_BN as usize / 2 {
            return Dd {
                pipe,
                dset,
                groups: nous::gpu::nn::coopmat_gemm_groups(site.m as u32, npad as u32),
                offs: vec![0; 6],
            };
        }
    }
    let groups = if site.coop {
        nous::gpu::nn::coopmat_gemm_groups(site.m as u32, npad as u32)
    } else {
        ((site.m as u32).div_ceil(LOCAL), (npad as u32) / CHUNK_BT)
    };
    Dd {
        pipe: site.pipe,
        dset: site.dset,
        groups,
        offs: vec![0; 6],
    }
}

/// The attention read of one row: the QK norms, RoPE, the softmax over the host K/V cache (this
/// row's key/value appended first) and the gate. The same arithmetic `step` runs inline.
#[allow(clippy::too_many_arguments)]
fn attn_read_row(
    b: &AsStoredModel,
    kv: &mut HostKv,
    li: usize,
    pos: usize,
    qg: &[f32],
    kg: &[f32],
    vg: &[f32],
    out: &mut [f32],
    gpu: &Gpu,
    use_dev: bool,
) -> Result<(), String> {
    let (nh, nkv, hd) = (b.nh, b.nkv, b.hd);
    let mut q = vec![0f32; nh * hd];
    let mut gate = vec![0f32; nh * hd];
    for hh in 0..nh {
        q[hh * hd..(hh + 1) * hd].copy_from_slice(&qg[hh * 2 * hd..hh * 2 * hd + hd]);
        gate[hh * hd..(hh + 1) * hd].copy_from_slice(&qg[hh * 2 * hd + hd..(hh + 1) * 2 * hd]);
    }
    let mut k = kg.to_vec();
    let v = vg.to_vec();
    let l = &b.layers[li];
    rms_heads(&mut q, nh, hd, l.q_norm.as_deref().expect("q norm"), b.eps);
    rms_heads(&mut k, nkv, hd, l.k_norm.as_deref().expect("k norm"), b.eps);
    rope(&mut q, nh, hd, b.rope_dims, pos, b.theta);
    rope(&mut k, nkv, hd, b.rope_dims, pos, b.theta);
    kv.k.extend_from_slice(&k);
    kv.v.extend_from_slice(&v);
    // the device read: the row appended to the carrier, `n` written to its params word, one
    // dispatch a head; the host twin below is the A/B arm and the fallback
    let dev_o = match (&kv.dev, use_dev) {
        (Some(dk), true) => {
            if pos >= dk.cap {
                return Err(format!(
                    "the Bonsai attention context is past its window: position {pos} at the \
                     carrier's {} rows - refused by name, never wrapped",
                    dk.cap
                ));
            }
            let knn = nkv * hd;
            let row_bytes = (knn * 4) as u64;
            let ko = (pos * knn * 4) as u64;
            gpu.scatter(&[
                (&dk.k, bytes_of(&k), &[(0, ko, row_bytes)]),
                (&dk.v, bytes_of(&v), &[(0, ko, row_bytes)]),
            ]);
            gpu.write_into(&dk.q, &q);
            gpu.write_into(
                &dk.params,
                &nous::gpu::nn::attn_read_params((pos + 1) as u32, dk.cap as u32),
            );
            gpu.run(&[Dispatch {
                pipe: dk.pipe,
                dset: dk.set,
                groups: (nh as u32, 1),
            }]);
            // SAFETY: the host-visible output window is nh*hd f32, written by the dispatch above
            let got = unsafe { std::slice::from_raw_parts(dk.out_ptr.cast::<f32>(), nh * hd) };
            Some(got.to_vec())
        }
        _ => None,
    };
    let mut o = dev_o.unwrap_or_else(|| host_attention(kv, &q, nh, nkv, hd, pos));
    // the gate multiplies the attention output BEFORE the o-projection (sigmoid)
    for (oc, gt) in o.chunks_exact_mut(hd).zip(gate.chunks_exact(hd)) {
        for (v, gt) in oc.iter_mut().zip(gt) {
            *v *= 1.0 / (1.0 + (-*gt).exp());
        }
    }
    out.copy_from_slice(&o);
    Ok(())
}

impl DeviceChain {
    /// **The chunked prefill** (Orca item 709): `toks` folded as a batch over the PQ2_0 chart,
    /// starting at `start_pos` of the carried sequence, `chunk` rows per batch GEMM (the dial),
    /// layer-major over super-chunks of [`CHUNK_ROWS`].
    ///
    /// The order is the decode step's per row, with the projections batched: every per-row kernel
    /// is the same kernel rebound at the row's byte offset. The recurrent carry (conv history,
    /// delta-net state, KV) advances in row order, exactly as `toks.len()` sequential steps would.
    ///
    /// Returns one logits row per token when `want_all`, else the last token's row only (the
    /// boundary read a session samples from).
    #[allow(clippy::too_many_lines)]
    pub fn prefill_prompt(
        &mut self,
        toks: &[usize],
        start_pos: usize,
        chunk: usize,
        want_all: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        if toks.is_empty() {
            return Ok(Vec::new());
        }
        assert!(
            (1..=CHUNK_ALLOC).contains(&chunk),
            "chunk {chunk} is outside 1..={CHUNK_ALLOC}"
        );
        let hidden = self.b.hidden;
        let dff = self.b.dff;
        let (nh, nkv, hd) = (self.b.nh, self.b.nkv, self.b.hd);
        let (qnn, knn) = (nh * hd, nkv * hd);
        let (vd, cd, nv) = (self.dn.value_dim(), self.dn.conv_dim(), self.dn.n_v_heads);
        let (hb, vb, db) = (hidden * 4, vd * 4, dff * 4);
        let nl = self
            .limit
            .unwrap_or(self.b.layers.len())
            .min(self.b.layers.len());
        let block = self.b.fold.block;
        // the projection kernel for this run: the cooperative-matrix PQ2 GEMM (the default where
        // the shapes admit it) or the DP4A batch over the DM32 scratch (the dial's fallback),
        // the dial captured once at load so the padding and the bound sets cannot disagree
        let coop = self.chunk.coop_dial;
        let local_h = 256u32.min(hidden as u32);
        let local_v = 256u32.min(vd as u32);
        let local_f = 256u32.min(dff as u32);
        // the fold contract's names for the four folded widths (the same strings `load` leaks)
        const NAME_H: &str = "blk.0.attn_qkv.weight";
        const NAME_V: &str = "blk.0.ssm_out.weight";
        const NAME_V_ATTN: &str = "blk.3.attn_output.weight";
        const NAME_F: &str = "blk.0.ffn_down.weight";
        let mut rows_out: Vec<Vec<f32>> = Vec::new();
        let total = toks.len();
        let mut base = 0usize;
        // which conv state buffer each layer's next chunk reads (item 720's rows form
        // alternates; the parity is per layer, since the layers interleave chunk by chunk)
        let mut conv_parity = vec![0usize; nl];
        for sc in toks.chunks(CHUNK_ROWS) {
            let s = sc.len();
            // 1. the embedding rows onto the residual stream (one upload)
            let mut emb = vec![0f32; s * hidden];
            for (i, &t) in sc.iter().enumerate() {
                self.b
                    .embed_row(t, &mut emb[i * hidden..(i + 1) * hidden])?;
            }
            self.gpu
                .staged_dispatch(&[(&self.chunk.res, bytes_of(&emb))], &[]);
            drop(emb);
            // 2. layer-major over the super-chunk
            for (li, par) in conv_parity.iter_mut().enumerate() {
                // the DM32 of each projection of this layer: once per super-chunk
                {
                    let cl = &self.chunk.layers[li];
                    for (slot, pr) in cl.dm_src.iter().enumerate() {
                        // the cooperative-matrix PQ2 GEMM reads the file's stored scale word
                        // itself: no DM32 expansion is built for it
                        if coop && coop_applies(pr) {
                            continue;
                        }
                        let d32 = chart::dm32(pr.dm_host, pr.m, pr.k);
                        self.gpu
                            .staged_dispatch(&[(&self.chunk.dm32[slot], bytes_of(&d32))], &[]);
                    }
                }
                for (ci, sub) in sc.chunks(chunk).enumerate() {
                    let r0 = ci * chunk;
                    let n = sub.len();
                    // The projection kernel's token tile pads the chart and OUT: the
                    // cooperative-matrix kernel's TILE_BN (64, and CHUNK_ALLOC is 64), or the
                    // DP4A batch's `CHUNK_BT` columns when the fallback is forced. The padding
                    // rows are zeroed below so the kernel reads zeros, never stale words.
                    let npad = if coop {
                        n.div_ceil(nous::gpu::nn::TILE_BN as usize)
                            * nous::gpu::nn::TILE_BN as usize
                    } else {
                        n.div_ceil(CHUNK_BT as usize) * CHUNK_BT as usize
                    };
                    let cl = &self.chunk.layers[li];
                    let n2_set = cl.n2;
                    let (gate_site, up_site, down_site) = (cl.gate, cl.up, cl.down);
                    let mut l: Vec<Dd>;
                    if let Some(gi) = self.gdn_at[li] {
                        let gg = &self.gdn[gi];
                        // A. norm 1 of every row
                        l = Vec::with_capacity(n);
                        for i in 0..n {
                            l.push(Dd {
                                pipe: self.chunk.norm0,
                                dset: cl.n1,
                                groups: (1, 1),
                                offs: vec![((r0 + i) * hb) as u32, 0, (i * hb) as u32],
                            });
                        }
                        run_dd(&self.gpu, &l);
                        // the two small projections on each normed row (host), before the fold
                        let mut beta = vec![0f32; n * nv];
                        let mut alpha = vec![0f32; n * nv];
                        for i in 0..n {
                            let xrow = unsafe {
                                std::slice::from_raw_parts(
                                    self.chunk.x_ptr.add(i * hb).cast::<f32>(),
                                    hidden,
                                )
                            };
                            let (bb, aa) = small_projections(gg.beta, gg.alpha, xrow, nv);
                            beta[i * nv..(i + 1) * nv].copy_from_slice(&bb);
                            alpha[i * nv..(i + 1) * nv].copy_from_slice(&aa);
                        }
                        self.gpu.staged_dispatch(
                            &[
                                (&self.chunk.dnb, bytes_of(&beta)),
                                (&self.chunk.dngv, bytes_of(&alpha)),
                            ],
                            &[],
                        );
                        // B. the fold and the chart of every row (the padded columns zeroed)
                        zero_rows(self.chunk.x_ptr, n, npad, hb);
                        fold_quant_site(
                            &self.gpu,
                            &self.chunk,
                            npad,
                            hidden,
                            local_h,
                            block,
                            self.chunk.x_ptr,
                            NAME_H,
                            None,
                            &self.b.fold,
                            self.chunk.toq_h,
                            self.chunk.stq_x,
                            self.chunk.fwht,
                            self.chunk.sfwht_h,
                            self.chunk.tof_h,
                            self.chunk.stf_x,
                            self.chunk.quant_h,
                            self.chunk.sq_qa,
                        )?;
                        // C. the qkv and z projections
                        l = vec![bdd(cl.qkv, npad)];
                        if let Some(z) = cl.z {
                            l.push(bdd(z, npad));
                        }
                        run_dd(&self.gpu, &l);
                        // D. the GDN tail, in row order (the state carries)
                        let mut tail_run = true;
                        let mut out_site = cl.out;
                        if self.chunk.row_tail {
                            // the per-row form (the A/B arm)
                            l = Vec::with_capacity(6 * n);
                            for i in 0..n {
                                let dv = (i * cd * 4) as u32;
                                let vv = (i * vb) as u32;
                                let nv4 = (i * nv * 4) as u32;
                                l.push(Dd {
                                    pipe: self.chunk.conv,
                                    dset: cl.conv.expect("conv"),
                                    groups: (cd as u32 / 64, 1),
                                    offs: vec![dv, 0, 0, dv],
                                });
                                l.push(Dd {
                                    pipe: self.chunk.l2q,
                                    dset: cl.l2q.expect("l2q"),
                                    groups: (self.dn.n_k_heads as u32, 1),
                                    offs: vec![dv],
                                });
                                l.push(Dd {
                                    pipe: self.chunk.l2k,
                                    dset: cl.l2k.expect("l2k"),
                                    groups: (self.dn.n_k_heads as u32, 1),
                                    offs: vec![dv],
                                });
                                l.push(Dd {
                                    pipe: self.chunk.gk,
                                    dset: cl.gk.expect("gk"),
                                    groups: (nv as u32, 1),
                                    offs: vec![nv4, nv4, 0, 0],
                                });
                                l.push(Dd {
                                    pipe: self.chunk.rule,
                                    dset: cl.rule.expect("rule"),
                                    groups: (1, nv as u32),
                                    offs: vec![0, dv, dv, dv, nv4, nv4, vv],
                                });
                                l.push(Dd {
                                    pipe: self.chunk.gn,
                                    dset: cl.gn.expect("gn"),
                                    groups: (nv as u32, 1),
                                    offs: vec![vv, vv, 0],
                                });
                            }
                        } else {
                            // the row-batched form: six dispatches a chunk, the rule sequential
                            // inside its workgroup. Under the GDN dial (Orca items 748 and 709)
                            // the rule dispatch is replaced by the chunk form (the DEVICE kernel
                            // is the default) or by the host tail: the same conv, L2 and gate
                            // kernels feed every arm, so the inputs are bit-identical and only
                            // the recurrence's carrier differs.
                            unsafe { *self.chunk.nr_ptr = n as u32 };
                            let (ca, cb) = cl.conv_rows.expect("conv rows");
                            let rule_rows = cl.rule_rows.expect("rule rows");
                            let gn_rows = cl.gn_rows.expect("gn rows");
                            out_site = cl.out;
                            l = vec![
                                Dd {
                                    pipe: self.chunk.conv_rows,
                                    dset: if *par == 0 { ca } else { cb },
                                    groups: ((cd as u32).div_ceil(64), n as u32),
                                    offs: vec![0; 6],
                                },
                                Dd {
                                    pipe: self.chunk.l2q_rows,
                                    dset: cl.l2q_rows.expect("l2q rows"),
                                    groups: (self.dn.n_k_heads as u32, n as u32),
                                    offs: vec![0],
                                },
                                Dd {
                                    pipe: self.chunk.l2k_rows,
                                    dset: cl.l2k_rows.expect("l2k rows"),
                                    groups: (self.dn.n_k_heads as u32, n as u32),
                                    offs: vec![0],
                                },
                                Dd {
                                    pipe: self.chunk.gk_rows,
                                    dset: cl.gk_rows.expect("gk rows"),
                                    groups: (nv as u32, n as u32),
                                    offs: vec![0; 4],
                                },
                            ];
                            if self.chunk.gdn_dial == 0 {
                                // The per-token rule AND the gated norm: the bisect of item 709
                                // found that 9fca0698 moved the gate-norm rows dispatch inside
                                // the `gdn_dial != 0` branch, so the default arm ran the rule
                                // and lost the gate norm after it - the readout ungated, the
                                // continuation collapsed. They are one list here, as before.
                                l.push(Dd {
                                    pipe: self.chunk.rule_rows,
                                    dset: rule_rows,
                                    groups: (1, nv as u32),
                                    offs: vec![0; 8],
                                });
                                l.push(Dd {
                                    pipe: self.chunk.gn_rows,
                                    dset: gn_rows,
                                    groups: (nv as u32, n as u32),
                                    offs: vec![0; 3],
                                });
                            }
                            *par ^= 1;
                            run_dd(&self.gpu, &l);
                            tail_run = false;
                            if self.chunk.gdn_dial != 0 {
                                match self.chunk.gdn_dial {
                                    // the DEVICE chunk form (the opt-in); a one-row tail has no
                                    // chunk form (the kernel is 2..=CHUNK_MAX rows) and takes the
                                    // device per-token rule instead
                                    1 if n >= 2 => {
                                        self.chunk.gdn_device_tail(&self.gpu, &self.dn, li, n)?
                                    }
                                    1 => run_dd(
                                        &self.gpu,
                                        &[Dd {
                                            pipe: self.chunk.rule_rows,
                                            dset: rule_rows,
                                            groups: (1, nv as u32),
                                            offs: vec![0; 8],
                                        }],
                                    ),
                                    // the HOST forms: the identity pin's other backend and the oracle
                                    _ => self.chunk.gdn_host_tail(&self.dn, li, n)?,
                                }
                                run_dd(
                                    &self.gpu,
                                    &[Dd {
                                        pipe: self.chunk.gn_rows,
                                        dset: gn_rows,
                                        groups: (nv as u32, n as u32),
                                        offs: vec![0; 3],
                                    }],
                                );
                            }
                        }
                        if tail_run {
                            run_dd(&self.gpu, &l);
                        }
                        // E. the grouped ssm_out fold (host) and its chart (the padded columns
                        // zeroed: the host fold of a zero row is zero)
                        zero_rows(self.chunk.dno_ptr, n, npad, vb);
                        fold_quant_site(
                            &self.gpu,
                            &self.chunk,
                            npad,
                            vd,
                            local_v,
                            block,
                            self.chunk.dno_ptr,
                            NAME_V,
                            self.dn.grouped(),
                            &self.b.fold,
                            self.chunk.toq_v,
                            self.chunk.stq_attn,
                            self.chunk.fwht,
                            self.chunk.sfwht_v,
                            self.chunk.tof_v,
                            self.chunk.stf_attn,
                            self.chunk.quant_v,
                            self.chunk.sq_qc,
                        )?;
                        // F. the out projection
                        run_dd(&self.gpu, &[bdd(out_site, npad)]);
                    } else {
                        let ai = self.attn_at[li].expect("attention layer without an entry");
                        // A. norm 1 of every row, then its fold and chart
                        l = Vec::with_capacity(n);
                        for i in 0..n {
                            l.push(Dd {
                                pipe: self.chunk.norm0,
                                dset: cl.n1,
                                groups: (1, 1),
                                offs: vec![((r0 + i) * hb) as u32, 0, (i * hb) as u32],
                            });
                        }
                        run_dd(&self.gpu, &l);
                        zero_rows(self.chunk.x_ptr, n, npad, hb);
                        fold_quant_site(
                            &self.gpu,
                            &self.chunk,
                            npad,
                            hidden,
                            local_h,
                            block,
                            self.chunk.x_ptr,
                            NAME_H,
                            None,
                            &self.b.fold,
                            self.chunk.toq_h,
                            self.chunk.stq_x,
                            self.chunk.fwht,
                            self.chunk.sfwht_h,
                            self.chunk.tof_h,
                            self.chunk.stf_x,
                            self.chunk.quant_h,
                            self.chunk.sq_qa,
                        )?;
                        // B. q, k, v
                        run_dd(
                            &self.gpu,
                            &[
                                bdd(cl.q.expect("q"), npad),
                                bdd(cl.k.expect("k"), npad),
                                bdd(cl.v.expect("v"), npad),
                            ],
                        );
                        // C. the host read of every row, in order (the KV cache extends)
                        for i in 0..n {
                            let pos = start_pos + base + r0 + i;
                            let qg = unsafe {
                                std::slice::from_raw_parts(
                                    self.chunk.q_ptr.add(i * 2 * qnn * 4).cast::<f32>(),
                                    2 * qnn,
                                )
                            };
                            let kg = unsafe {
                                std::slice::from_raw_parts(
                                    self.chunk.k_ptr.add(i * knn * 4).cast::<f32>(),
                                    knn,
                                )
                            };
                            let vg = unsafe {
                                std::slice::from_raw_parts(
                                    self.chunk.v_ptr.add(i * knn * 4).cast::<f32>(),
                                    knn,
                                )
                            };
                            let mut o = vec![0f32; vd];
                            attn_read_row(
                                &self.b,
                                &mut self.kv[ai],
                                li,
                                pos,
                                qg,
                                kg,
                                vg,
                                &mut o,
                                &self.gpu,
                                self.attn_dev,
                            )?;
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    o.as_ptr(),
                                    self.chunk.attn_ptr.add(i * vb).cast::<f32>(),
                                    vd,
                                )
                            };
                        }
                        // D. the attention output's fold and chart (the padded columns zeroed)
                        zero_rows(self.chunk.attn_ptr, n, npad, vb);
                        fold_quant_site(
                            &self.gpu,
                            &self.chunk,
                            npad,
                            vd,
                            local_v,
                            block,
                            self.chunk.attn_ptr,
                            NAME_V_ATTN,
                            None,
                            &self.b.fold,
                            self.chunk.toq_v,
                            self.chunk.stq_attn,
                            self.chunk.fwht,
                            self.chunk.sfwht_v,
                            self.chunk.tof_v,
                            self.chunk.stf_attn,
                            self.chunk.quant_v,
                            self.chunk.sq_qc_attn,
                        )?;
                        // E. the o projection
                        run_dd(&self.gpu, &[bdd(cl.o.expect("o"), npad)]);
                    }
                    // G. norm 2: res[row] += o[row], then the norm
                    l = Vec::with_capacity(n);
                    for i in 0..n {
                        l.push(Dd {
                            pipe: self.chunk.norm_add,
                            dset: n2_set,
                            groups: (1, 1),
                            offs: vec![((r0 + i) * hb) as u32, 0, (i * hb) as u32, (i * hb) as u32],
                        });
                    }
                    run_dd(&self.gpu, &l);
                    // H. its fold and chart (the padded columns zeroed)
                    zero_rows(self.chunk.x_ptr, n, npad, hb);
                    fold_quant_site(
                        &self.gpu,
                        &self.chunk,
                        npad,
                        hidden,
                        local_h,
                        block,
                        self.chunk.x_ptr,
                        NAME_H,
                        None,
                        &self.b.fold,
                        self.chunk.toq_h,
                        self.chunk.stq_x,
                        self.chunk.fwht,
                        self.chunk.sfwht_h,
                        self.chunk.tof_h,
                        self.chunk.stf_x,
                        self.chunk.quant_h,
                        self.chunk.sq_qa,
                    )?;
                    // I. the FFN gate and up
                    run_dd(&self.gpu, &[bdd(gate_site, npad), bdd(up_site, npad)]);
                    // J. SiLU·up per row
                    l = Vec::with_capacity(n);
                    for i in 0..n {
                        l.push(Dd {
                            pipe: self.chunk.silu,
                            dset: self.chunk.s_silu,
                            groups: groups(dff, SILU_LOCAL),
                            offs: vec![(i * db) as u32, (i * db) as u32, (i * db) as u32],
                        });
                    }
                    run_dd(&self.gpu, &l);
                    // K. its fold and chart (the padded columns zeroed)
                    zero_rows(self.chunk.gu_ptr, n, npad, db);
                    fold_quant_site(
                        &self.gpu,
                        &self.chunk,
                        npad,
                        dff,
                        local_f,
                        block,
                        self.chunk.gu_ptr,
                        NAME_F,
                        None,
                        &self.b.fold,
                        self.chunk.toq_f,
                        self.chunk.stq_gu,
                        self.chunk.fwht,
                        self.chunk.sfwht_f,
                        self.chunk.tof_f,
                        self.chunk.stf_gu,
                        self.chunk.quant_f,
                        self.chunk.sq_qd,
                    )?;
                    // L. the FFN down projection
                    run_dd(&self.gpu, &[bdd(down_site, npad)]);
                    // M. the residual add
                    l = Vec::with_capacity(n);
                    for i in 0..n {
                        l.push(Dd {
                            pipe: self.chunk.add,
                            dset: self.chunk.s_add,
                            groups: groups(hidden, LOCAL),
                            offs: vec![((r0 + i) * hb) as u32, (i * hb) as u32],
                        });
                    }
                    run_dd(&self.gpu, &l);
                }
            }
            // 3. the final norm and the head for the rows this super-chunk owns
            let last_sc = base + s == total;
            for i in 0..s {
                if !(want_all || (last_sc && i + 1 == s)) {
                    continue;
                }
                run_dd(
                    &self.gpu,
                    &[Dd {
                        pipe: self.chunk.norm0,
                        dset: self.chunk.s_final,
                        groups: (1, 1),
                        offs: vec![(i * hb) as u32, 0, 0],
                    }],
                );
                fold_quant_site(
                    &self.gpu,
                    &self.chunk,
                    1,
                    hidden,
                    local_h,
                    block,
                    self.chunk.x_ptr,
                    NAME_H,
                    None,
                    &self.b.fold,
                    self.chunk.toq_h,
                    self.chunk.stq_x,
                    self.chunk.fwht,
                    self.chunk.sfwht_h,
                    self.chunk.tof_h,
                    self.chunk.stf_x,
                    self.chunk.quant_h,
                    self.chunk.sq_qa,
                )?;
                run_dd(
                    &self.gpu,
                    &[Dd {
                        pipe: self.chunk.head,
                        dset: self.chunk.s_head,
                        groups: groups(self.b.vocab, LOCAL),
                        offs: vec![0; 6],
                    }],
                );
                rows_out.push(read_f32(self.chunk.logits_ptr, self.b.vocab));
            }
            base += s;
        }
        // The conv state sits in the alternate buffer after an odd chunk count: copy it back into
        // the one the decode path reads (host-visible, once per prefill).
        {
            let bytes = self.dn.conv_len() * 4;
            for (li, par) in conv_parity.iter().enumerate() {
                if *par == 1 {
                    if let Some((_, _, st, alt)) = self.chunk.layers[li].conv_state {
                        unsafe { std::ptr::copy_nonoverlapping(alt, st, bytes) };
                    }
                }
            }
        }
        // The chunk fold's refusal channel: apeiron's status word (1 = non-finite, 2 = out of
        // the Q32.32 range), the same two cases the host fold returns as `Err`.
        let st = unsafe { *self.chunk.status_ptr };
        if st != 0 {
            return Err(format!(
                "the chunked prefill's device fold refused the activation (apeiron status {st}: \
                 1 = non-finite, 2 = out of the Q32.32 range)"
            ));
        }
        Ok(rows_out)
    }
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

/// The device bytes the attention read's K/V carrier allocates at load: per attention layer, the
/// K and V rows (f32) for `cap` positions, the per-head f64 score and f32 weight scratch for the
/// same window, the query and output windows and the params word. Zero when the carrier dial is
/// off - the host twin allocates nothing.
pub fn kv_carrier_bytes(b: &AsStoredModel, cap: usize) -> u64 {
    if !dev_attn_on() {
        return 0;
    }
    let attn = b.layers.iter().filter(|l| !l.gdn).count() as u64;
    let (nh, nkv, hd) = (b.nh as u64, b.nkv as u64, b.hd as u64);
    let cap = cap as u64;
    let (scores, weights) = (cap * nh * 8, cap * nh * 4);
    attn * (2 * cap * nkv * hd * 4 + scores + weights + 2 * nh * hd * 4 + 8)
}

/// The device bytes the chunk path allocates at load ([`chunk_skeleton`]): the C-row windows,
/// the three activation charts, the per-projection `DM32` slots and the super-chunk residual.
/// Arithmetic only, from the model's shape; `0` when the checkpoint carries no GDN shape (the
/// chain cannot load it). Included beside the chart's bytes in the Engine's fit check, so a card
/// that cannot hold the chart AND the chunk is refused by name with the figures.
pub fn chunk_device_bytes(b: &AsStoredModel) -> u64 {
    let Some(dn) = b.dn else { return 0 };
    let c = CHUNK_ALLOC as u64;
    let (hidden, dff) = (b.hidden as u64, b.dff as u64);
    let vd = dn.value_dim() as u64;
    let cd = dn.conv_dim() as u64;
    let nv = dn.n_v_heads as u64;
    let qnn = (b.nh * b.hd) as u64;
    let knn = (b.nkv * b.hd) as u64;
    let chart = |k: u64| (k / 4 + 2 * (k / 32)) * c * 4;
    let mut n = chart(hidden) + chart(vd) + chart(dff);
    n += c * hidden * 4; // x
    n += c * dff.max(hidden).max(vd) * 8; // q32
    n += 4; // status
    n += c * cd * 4; // dny
    n += c * vd * 4; // dnz
    n += c * hidden * 4; // o
    n += 2 * c * dff * 4; // g, u
    n += c * hidden * 4; // d
    n += c * dff * 4; // gu
    n += c * vd * 4; // dno
    n += c * vd * 4; // attn
    n += c * 2 * qnn * 4; // q
    n += 2 * c * knn * 4; // k, v
    n += 2 * c * nv * 4; // dnb, dngv
    n += CHUNK_DM32_SLOTS as u64 * (dff * hidden / 8); // dm32
    n += b.vocab as u64 * 4; // logits
    n += CHUNK_ROWS as u64 * hidden * 4; // res
    if gdn_dial() == 1 {
        // the device chunk form's carrier (the rows are sized for the widest chunk)
        let (hd, nv, rows) = (dn.head_dim as u64, dn.n_v_heads as u64, CHUNK_ALLOC as u64);
        n += 2 * nv * hd * hd * 8; // s (host-visible), s0 (scratch)
        n += nv * 8; // c
        n += 3 * nv * rows * hd * 8; // q, k, v
        n += 2 * nv * rows * 8; // decay, beta
        n += 2 * nv * rows * hd * 8; // out, u
    }
    n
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
            &nous::gpu::simt::dp4a::gemv_dp4a_batch_bytes(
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
            &nous::gpu::simt::hadamard::fwht_fixed_bytes(block as u32, 256),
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

// ── THE CHUNK PATH'S PINS (Orca item 709) ────────────────────────────────────────────────────

#[cfg(all(test, feature = "gpu"))]
mod chunk_tests {
    //! The offset-binding pins of the chunk path: zero offset is the static bind bit for bit, a
    //! row chunk through offsets is the same chunk copied, and the chunk widths are one answer
    //! on the PQ2_0 path (the model-backed pins read `BONSAI_GGUF`).

    use super::*;
    use nous::gpu::runtime::DispatchOffset;
    use nous::gpu::simt::dp4a::gemv_dp4a_batch_bytes;

    /// Deterministic words (no system RNG).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
    }

    fn read_u32(ptr: *const u8, n: usize) -> Vec<u32> {
        unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), n).to_vec() }
    }

    fn device() -> Option<Gpu> {
        match Gpu::new() {
            Ok(g) => Some(g),
            Err(e) => {
                eprintln!("no Vulkan device: {e}");
                None
            }
        }
    }

    /// One dispatch: the static bind when `offs` is None, the dynamic one otherwise.
    fn run_kernel(
        gpu: &Gpu,
        spv: &[u8],
        bufs: &[&Buffer],
        groups: (u32, u32),
        offs: Option<&[u32]>,
    ) {
        match offs {
            Some(o) => {
                let pipe = gpu.pipeline_offset(spv, bufs.len() as u32);
                let ranges: Vec<(&Buffer, u64)> = bufs.iter().map(|b| (*b, u64::MAX)).collect();
                let dset = gpu.bind_ranges(&pipe, &ranges);
                gpu.run_offsets(&[DispatchOffset {
                    pipe,
                    dset,
                    groups,
                    offsets: o,
                }]);
            }
            None => {
                let pipe = gpu.pipeline(spv, bufs.len() as u32);
                let dset = gpu.bind(&pipe, bufs);
                gpu.run(&[Dispatch { pipe, dset, groups }]);
            }
        }
    }

    /// The PQ2 gemv, the batch module, the FWHT and the Q32 glue at zero dynamic offset are their
    /// static binds, bit for bit: the layout variant changes where the driver gets the offset,
    /// not the arithmetic.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn zero_offset_is_the_static_bind() {
        let Some(gpu) = device() else { return };
        let (m, k, local) = (64u32, 128u32, 32u32);
        let mut rng = Rng(11);
        let w: Vec<u32> = (0..(k / 16) * m).map(|_| rng.next()).collect();
        let xq: Vec<u32> = (0..k / 4).map(|_| rng.next()).collect();
        let dm: Vec<u32> = (0..(k / 128) * m.div_ceil(2))
            .map(|_| 0x3C00u32 | (0x3800u32 << 16))
            .collect();
        let xs: Vec<f32> = (0..k / 32).map(|_| rng.next() as f32 / 1e6).collect();
        let sx: Vec<f32> = (0..k / 32).map(|_| 0.5 + (rng.next() % 8) as f32).collect();
        let wb = gpu.upload(&w);
        let xqb = gpu.upload(&xq);
        let dmb = gpu.upload(&dm);
        let xsb = gpu.upload(&xs);
        let sxb = gpu.upload(&sx);
        let (o1, p1) = gpu.host_read_buffer(m as usize * 4);
        let (o2, p2) = gpu.host_read_buffer(m as usize * 4);
        let spv = gemv_dp4a_pq2_bytes(m, k, local);
        let groups = (m.div_ceil(local), 1);
        run_kernel(
            &gpu,
            &spv,
            &[&wb, &xqb, &o1, &dmb, &xsb, &sxb],
            groups,
            None,
        );
        run_kernel(
            &gpu,
            &spv,
            &[&wb, &xqb, &o2, &dmb, &xsb, &sxb],
            groups,
            Some(&[0; 6]),
        );
        assert_eq!(read_u32(p1, m as usize), read_u32(p2, m as usize), "gemv");

        // the batch module, bt columns
        let bt = 4u32;
        let xqb2: Vec<u32> = (0..(k / 4) * bt).map(|_| rng.next()).collect();
        let dmb2: Vec<u32> = (0..(k / 32) * m)
            .map(|_| 0x3C00u32 | (0xBC00u32 << 16))
            .collect();
        let xsb2: Vec<f32> = (0..(k / 32) * bt)
            .map(|_| rng.next() as f32 / 1e7)
            .collect();
        let sxb2: Vec<f32> = (0..(k / 32) * bt)
            .map(|_| 0.5 + (rng.next() % 8) as f32)
            .collect();
        let xqb2 = gpu.upload(&xqb2);
        let dmb2 = gpu.upload(&dmb2);
        let xsb2 = gpu.upload(&xsb2);
        let sxb2 = gpu.upload(&sxb2);
        let n_out = (m * bt) as usize;
        let (b1, bp1) = gpu.host_read_buffer(n_out * 4);
        let (b2, bp2) = gpu.host_read_buffer(n_out * 4);
        let spv = gemv_dp4a_batch_bytes(m, k, local, Carrier::Q2, bt);
        run_kernel(
            &gpu,
            &spv,
            &[&wb, &xqb2, &b1, &dmb2, &xsb2, &sxb2],
            (m.div_ceil(local), 1),
            None,
        );
        run_kernel(
            &gpu,
            &spv,
            &[&wb, &xqb2, &b2, &dmb2, &xsb2, &sxb2],
            (m.div_ceil(local), 1),
            Some(&[0; 6]),
        );
        assert_eq!(read_u32(bp1, n_out), read_u32(bp2, n_out), "batch");

        // the FWHT (in place) and the Q32 glue
        let (block, n) = (64usize, 256usize);
        let signs = vec![0x0101_0101u32; n / 4];
        let sb = gpu.upload(&signs);
        let x: Vec<i64> = (0..n).map(|i| ((i as i64) * 37 - 1000) << 8).collect();
        let (x1, p1) = gpu.host_buffer(n * 8);
        let (x2, p2) = gpu.host_buffer(n * 8);
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), p1.cast::<i64>(), n);
            std::ptr::copy_nonoverlapping(x.as_ptr(), p2.cast::<i64>(), n);
        }
        let (st1, sp1) = gpu.host_buffer(4);
        let (st2, sp2) = gpu.host_buffer(4);
        let spv = nous::gpu::simt::hadamard::fwht_fixed_bytes(block as u32, 64);
        let groups = ((n / block) as u32, 1);
        run_kernel(&gpu, &spv, &[&x1, &sb, &st1], groups, None);
        run_kernel(&gpu, &spv, &[&x2, &sb, &st2], groups, Some(&[0, 0, 0]));
        let r1 = unsafe { std::slice::from_raw_parts(p1.cast::<i64>(), n).to_vec() };
        let r2 = unsafe { std::slice::from_raw_parts(p2.cast::<i64>(), n).to_vec() };
        assert_eq!(r1, r2, "fwht");
        assert_eq!(read_u32(sp1, 1), read_u32(sp2, 1), "fwht status");

        let f: Vec<f32> = (0..n).map(|i| (i as f32 - 64.0) * 0.125).collect();
        let fb = gpu.upload(&f);
        let (g1, gp1) = gpu.host_read_buffer(2 * n * 4);
        let (g2, gp2) = gpu.host_read_buffer(2 * n * 4);
        let (gs1, gsp1) = gpu.host_buffer(4);
        let (gs2, gsp2) = gpu.host_buffer(4);
        let spv = nous::gpu::nn::f32_to_q32_bytes(n as u32, 32);
        let groups = ((n as u32).div_ceil(32), 1);
        run_kernel(&gpu, &spv, &[&fb, &g1, &gs1], groups, None);
        run_kernel(&gpu, &spv, &[&fb, &g2, &gs2], groups, Some(&[0, 0, 0]));
        assert_eq!(read_u32(gp1, 2 * n), read_u32(gp2, 2 * n), "f32_to_q32");
        assert_eq!(read_u32(gsp1, 1), read_u32(gsp2, 1), "glue status");
        let q: Vec<u32> = read_u32(gp1, 2 * n);
        let qb = gpu.upload(&q);
        let (h1, hp1) = gpu.host_read_buffer(n * 4);
        let (h2, hp2) = gpu.host_read_buffer(n * 4);
        let spv = nous::gpu::nn::q32_to_f32_bytes(n as u32, 32);
        run_kernel(&gpu, &spv, &[&qb, &h1], groups, None);
        run_kernel(&gpu, &spv, &[&qb, &h2], groups, Some(&[0, 0]));
        assert_eq!(read_u32(hp1, n), read_u32(hp2, n), "q32_to_f32");
    }

    /// The PQ2 gemv over rows `[r0, r0+n)` through dynamic offsets is the same rows copied into
    /// compact buffers, bit for bit: the full buffers are bound at the chunk's first row.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn a_row_chunk_through_offsets_is_the_copied_chunk() {
        let Some(gpu) = device() else { return };
        let a = u32::try_from(gpu.storage_offset_alignment())
            .unwrap_or(u32::MAX)
            .max(1);
        let (m, k, local, n) = (256u32, 128u32, 32u32, 32u32);
        let r0 = (a / 2).max(2); // even: the DM row pair stays a pair
        assert_eq!(r0 % 2, 0);
        assert_eq!((r0 * 4) % a, 0);
        assert_eq!((2 * r0) % a, 0);
        assert!(r0 + n <= m);
        let mrow = m.div_ceil(2);
        let mut rng = Rng(23);
        let w: Vec<u32> = (0..(k / 16) * m).map(|_| rng.next()).collect();
        let xq: Vec<u32> = (0..k / 4).map(|_| rng.next()).collect();
        let dm: Vec<u32> = (0..(k / 128) * mrow).map(|_| rng.next()).collect();
        let xs: Vec<f32> = (0..k / 32).map(|_| rng.next() as f32 / 1e6).collect();
        let sx: Vec<f32> = (0..k / 32).map(|_| 0.5 + (rng.next() % 8) as f32).collect();
        let wb = gpu.upload(&w);
        let xqb = gpu.upload(&xq);
        let dmb = gpu.upload(&dm);
        let xsb = gpu.upload(&xs);
        let sxb = gpu.upload(&sx);
        let (of, opf) = gpu.host_read_buffer(m as usize * 4);
        let spv = gemv_dp4a_pq2_bytes(m, k, local);
        run_kernel(
            &gpu,
            &spv,
            &[&wb, &xqb, &of, &dmb, &xsb, &sxb],
            (n.div_ceil(local), 1),
            Some(&[r0 * 4, 0, r0 * 4, 2 * r0, 0, 0]),
        );
        // the copy-based reference: the chunk's rows of every face, a module of width n
        let mut wc = vec![0u32; (k / 16) as usize * n as usize];
        for cc in 0..(k / 16) as usize {
            for r in 0..n as usize {
                wc[cc * n as usize + r] = w[cc * m as usize + r0 as usize + r];
            }
        }
        let mrowc = n.div_ceil(2);
        let mut dmc = vec![0u32; (k / 128) as usize * mrowc as usize];
        for bb in 0..(k / 128) as usize {
            for r in 0..mrowc as usize {
                dmc[bb * mrowc as usize + r] = dm[bb * mrow as usize + (r0 as usize) / 2 + r];
            }
        }
        let wcb = gpu.upload(&wc);
        let dmcb = gpu.upload(&dmc);
        let (oc, opc) = gpu.host_read_buffer(n as usize * 4);
        let spvc = gemv_dp4a_pq2_bytes(n, k, local);
        run_kernel(
            &gpu,
            &spvc,
            &[&wcb, &xqb, &oc, &dmcb, &xsb, &sxb],
            (n.div_ceil(local), 1),
            None,
        );
        let full: Vec<u32> = read_u32(opf, m as usize);
        assert_eq!(
            full[r0 as usize..(r0 + n) as usize].to_vec(),
            read_u32(opc, n as usize),
            "the offset chunk differs from the copied chunk"
        );
    }

    /// **The cooperative-matrix PQ2 GEMM is the DP4A batch over the DM32 expansion, bit for
    /// bit** (Orca item 709, the kernel of item 717). The same 64-token int8 activation chart and
    /// the same stored PQ2_0 tensor through `coopmat_gemm_pq2_module` (the file's stored scale
    /// word, `lo = -d` formed in the kernel) and through `gemv_dp4a_batch_module` over
    /// `chart::dm32` (the oracle). The integer accumulator of each K32 MMA is the same
    /// `Σ q·xq`, and the epilogue is the same `(d·q)·sx + (-d)·xs` on the same f16 `d`. The
    /// INTEGER face is asserted bit for bit; the f32 face over the real stored scales is a BOUND
    /// (1e-5 of the row scale, the DM32 pin's class), the reassociation of `d` the only difference.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn the_coopmat_pq2_gemm_is_the_dp4a_batch() {
        let Some(gpu) = device() else { return };
        let (m, k, tokens) = (256usize, 512usize, 64usize);
        // a synthetic PQ2_0 tensor: every 128-group a distinct positive f16 d, random codes
        let mut raw = vec![0u8; m * (k / 128) * chart::BLOCK_BYTES];
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        for r in 0..m {
            for b in 0..k / 128 {
                let o = (r * (k / 128) + b) * chart::BLOCK_BYTES;
                let d = 0.125 * ((r + b) % 7 + 1) as f32;
                raw[o..o + 2].copy_from_slice(&crate::serve::f32_to_f16(d).to_le_bytes());
                for c in 0..32 {
                    raw[o + 2 + c] = rng.next() as u8;
                }
            }
        }
        let (words, dm) = chart::layout(&raw, m, k);
        let dm32 = chart::dm32(&dm, m, k);
        // the activation window and its chart, one row at a time through the dynamic quantizer
        // (the same per-row chart layout the chunk's fold writes)
        let x: Vec<f32> = (0..tokens * k)
            .map(|i| {
                let (r, c) = (i / k, i % k);
                ((((c * 29 + r * 7) % 61) as f32) - 30.0) / 30.0
            })
            .collect();
        let xb = gpu.upload(&x);
        let xq = gpu.device_buffer(tokens * k / 4);
        let sx = gpu.device_buffer(tokens * k / 32);
        let xs = gpu.device_buffer(tokens * k / 32);
        let qp = gpu.pipeline_offset(&quantize_vec_bytes(k as u32, DPW), 4);
        let qs = gpu.bind_ranges(
            &qp,
            &[
                (&xb, u64::MAX),
                (&xq, u64::MAX),
                (&sx, u64::MAX),
                (&xs, u64::MAX),
            ],
        );
        let qoffs: Vec<Vec<u32>> = (0..tokens)
            .map(|i| {
                vec![
                    (i * k * 4) as u32,
                    (i * k / 4 * 4) as u32,
                    (i * k / 32 * 4) as u32,
                    (i * k / 32 * 4) as u32,
                ]
            })
            .collect();
        let qd: Vec<DispatchOffset> = (0..tokens)
            .map(|i| DispatchOffset {
                pipe: qp,
                dset: qs,
                groups: (1, 1),
                offsets: &qoffs[i],
            })
            .collect();
        gpu.run_offsets(&qd);
        let wbuf = gpu.upload(&words);
        let dmbuf = gpu.upload(&dm);
        let dm32buf = gpu.upload(&dm32);
        // the oracle: the DP4A batch over the DM32 expansion
        let bt = 4u32;
        let (bo, bp) = gpu.host_read_buffer(tokens * m * 4);
        let bpipe = gpu.pipeline(
            &gemv_dp4a_batch_bytes(m as u32, k as u32, LOCAL, Carrier::Q2, bt),
            6,
        );
        let bset = gpu.bind(&bpipe, &[&wbuf, &xq, &bo, &dm32buf, &xs, &sx]);
        gpu.run(&[Dispatch {
            pipe: bpipe,
            dset: bset,
            groups: ((m as u32).div_ceil(LOCAL), (tokens as u32) / bt),
        }]);
        // the PQ2_0 face of the cooperative-matrix kernel
        let (co, cp) = gpu.host_read_buffer(tokens * m * 4);
        let cpipe = gpu.pipeline(
            &nous::gpu::nn::coopmat_gemm_pq2_bytes(m as u32, k as u32),
            6,
        );
        let cset = gpu.bind(&cpipe, &[&wbuf, &xq, &co, &dmbuf, &xs, &sx]);
        gpu.run(&[Dispatch {
            pipe: cpipe,
            dset: cset,
            groups: nous::gpu::nn::coopmat_gemm_groups(m as u32, tokens as u32),
        }]);
        let oracle = read_u32(bp, tokens * m);
        let got = read_u32(cp, tokens * m);
        let worst = oracle
            .iter()
            .zip(&got)
            .map(|(a, b)| {
                let (a, b) = (f32::from_bits(*a), f32::from_bits(*b));
                (a - b).abs()
            })
            .fold(0f32, f32::max);
        // the f32 face: the same accumulator and the same epilogue terms, reassociated by the
        // kernel's own placement of d (inside the 32-block term); the bound is the DM32 pin's.
        let scale = oracle
            .iter()
            .map(|a| f32::from_bits(*a).abs())
            .fold(0f32, f32::max)
            .max(1e-6);
        eprintln!("the f32 face: worst {worst} of the row scale {scale}");
        assert!(
            worst <= 1e-5 * scale,
            "the coopmat PQ2 GEMM differs from the DP4A batch over DM32 by {worst} (scale {scale})"
        );
        // THE INTEGER FACE, bit for bit: with the activation's scale face flattened (sx = 1,
        // xs = 0) and the scale face held at one (DM32 = (1, -1), the stored face = (1, 1)), the
        // epilogue is the s32 accumulator itself - `(1·q)·1 + (-1)·0` - so the two kernels'
        // outputs are their K32 MMA accumulators, exactly representable in f32, and must agree
        // word for word. This is the DM32 oracle's integer face against the PQ2 carrier's.
        let sxb = gpu.upload(&vec![1f32; tokens * (k / 32)]);
        let xsb = gpu.upload(&vec![0f32; tokens * (k / 32)]);
        let dm32one = gpu.upload(&vec![0x3C00u32 | (0xBC00u32 << 16); (k / 32) * m]);
        let dmone = gpu.upload(&vec![
            0x3C00u32 | (0x3C00u32 << 16);
            (k / 128) * m.div_ceil(2)
        ]);
        let (bo1, bp1) = gpu.host_read_buffer(tokens * m * 4);
        let bset = gpu.bind(&bpipe, &[&wbuf, &xq, &bo1, &dm32one, &xsb, &sxb]);
        gpu.run(&[Dispatch {
            pipe: bpipe,
            dset: bset,
            groups: ((m as u32).div_ceil(LOCAL), (tokens as u32) / bt),
        }]);
        let (co1, cp1) = gpu.host_read_buffer(tokens * m * 4);
        let cset = gpu.bind(&cpipe, &[&wbuf, &xq, &co1, &dmone, &xsb, &sxb]);
        gpu.run(&[Dispatch {
            pipe: cpipe,
            dset: cset,
            groups: nous::gpu::nn::coopmat_gemm_groups(m as u32, tokens as u32),
        }]);
        assert_eq!(
            read_u32(bp1, tokens * m),
            read_u32(cp1, tokens * m),
            "the coopmat PQ2 GEMM's integer face differs from the DP4A batch's"
        );
    }

    /// **The item 720 batch fold is the per-row dispatch list, bit for bit, on the real rows**:
    /// the same chunked prefill with the three batch kernels and with the pre-720 list of three
    /// dispatches a row, every logits row equal word for word. `SERVEFOLD_BONSAI_ROW_FOLD` is the
    /// A/B arm; the dial is captured at load, so the test sets it on the chunk directly.
    #[test]
    #[ignore = "needs the official Bonsai file and a Vulkan device"]
    fn the_batch_fold_is_the_per_row_list() {
        let Some((mut ch, tok, _)) = chain() else {
            return;
        };
        let user = crate::serve::zaya::template::scored_prompts()
            .remove(0)
            .user;
        let ids = tok.encode(&chat(&user));
        let ids = &ids[..ids.len().min(40)];
        ch.reset();
        let batch = ch.prefill_prompt(ids, 0, 32, true).expect("the batch fold");
        ch.reset();
        ch.chunk.row_fold = true;
        let row = ch.prefill_prompt(ids, 0, 32, true).expect("the row fold");
        ch.chunk.row_fold = false;
        assert_eq!(batch.len(), row.len(), "a logits row per token");
        for (i, (a, b)) in batch.iter().zip(&row).enumerate() {
            assert_eq!(bits(a), bits(b), "row {i}: the batch fold differs");
        }
    }

    // ── the model-backed pins (the official file, the 3060 box under the lease) ──────────────

    fn chat(user: &str) -> String {
        format!(
            "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n thinking\n\n</think>\n\n"
        )
    }

    fn chain() -> Option<(DeviceChain, crate::serve::Tokenizer, String)> {
        let Ok(path) = std::env::var("BONSAI_GGUF") else {
            eprintln!("BONSAI_GGUF unset: SKIP");
            return None;
        };
        let gpu = device()?;
        let g = Gguf::open(&path).expect("the official file");
        let b = AsStoredModel::load(&path).expect("the as-stored model");
        let ch = DeviceChain::load(b, &g, gpu).expect("the device chain");
        let tok = crate::serve::gguf::tokenizer_for(&path);
        Some((ch, tok, path))
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Load the chain with the device chunk's carrier allocated: the dial is captured at load and
    /// the chunk form is the opt-in, so the A/B pins that flip to it must load with it on. The
    /// pins run one test thread, so the process environment is not raced.
    fn chain_with_chunk_carrier() -> Option<(DeviceChain, crate::serve::Tokenizer, String)> {
        std::env::set_var("SERVEFOLD_BONSAI_GDN_CHUNKED", "1");
        let r = chain();
        std::env::remove_var("SERVEFOLD_BONSAI_GDN_CHUNKED");
        r
    }

    /// **The item 720 row-batched GDN tail is the per-row tail, bit for bit, on the real rows**:
    /// the same chunked prefill with the six rows kernels and with the pre-720 six-dispatches-a-row
    /// form, every logits row equal word for word. `SERVEFOLD_BONSAI_ROW_TAIL` is the A/B arm; the
    /// dial is captured at load, so the test sets it on the chunk directly.
    #[test]
    #[ignore = "needs the official Bonsai file and a Vulkan device"]
    fn the_row_tail_is_the_per_row_tail() {
        let Some((mut ch, tok, _)) = chain() else {
            return;
        };
        // the A/B is the row-batching itself: the recurrence is the per-token rule in both arms
        ch.set_gdn_dial(0);
        let user = crate::serve::zaya::template::scored_prompts()
            .remove(0)
            .user;
        let ids = tok.encode(&chat(&user));
        let ids = &ids[..ids.len().min(40)];
        for &width in &[3usize, 7, 32] {
            ch.reset();
            let t0 = std::time::Instant::now();
            let rows_form = ch
                .prefill_prompt(ids, 0, width, true)
                .expect("the rows tail");
            let rows_s = t0.elapsed().as_secs_f64();
            ch.reset();
            ch.chunk.row_tail = true;
            let t0 = std::time::Instant::now();
            let per_row = ch
                .prefill_prompt(ids, 0, width, true)
                .expect("the per-row tail");
            let per_row_s = t0.elapsed().as_secs_f64();
            ch.chunk.row_tail = false;
            eprintln!(
                "width {width}: the rows form {rows_s:.2} s, the per-row form {per_row_s:.2} s"
            );
            assert_eq!(rows_form.len(), per_row.len(), "a logits row per token");
            for (i, (a, b)) in rows_form.iter().zip(&per_row).enumerate() {
                assert_eq!(
                    bits(a),
                    bits(b),
                    "width {width} row {i}: the rows tail differs"
                );
            }
        }
    }

    /// **The device attention read is the host twin, bit for bit, on the chain's own rows**
    /// (item 723): the same chunked prefill with the read on the device and with it on the host
    /// (the A/B arm), every logits row equal word for word. The carrier is allocated at load when
    /// the dial is on; the dial is flipped on the chain for the two arms.
    #[test]
    #[ignore = "needs the official Bonsai file and a Vulkan device"]
    fn the_device_attention_read_is_the_host_read() {
        let Some((mut ch, tok, _)) = chain() else {
            return;
        };
        if ch.kv.iter().all(|k| k.dev.is_none()) {
            eprintln!("the attention carrier dial is off: SKIP");
            return;
        }
        let user = crate::serve::zaya::template::scored_prompts()
            .remove(0)
            .user;
        let ids = tok.encode(&chat(&user));
        let ids = &ids[..ids.len().min(40)];
        ch.reset();
        ch.attn_dev = true;
        let dev = ch
            .prefill_prompt(ids, 0, 32, true)
            .expect("the device read");
        ch.reset();
        ch.attn_dev = false;
        let host = ch.prefill_prompt(ids, 0, 32, true).expect("the host read");
        assert_eq!(dev.len(), host.len(), "a logits row per token");
        for (i, (a, b)) in dev.iter().zip(&host).enumerate() {
            assert_eq!(bits(a), bits(b), "row {i}: the device read differs");
        }
    }

    /// **The device chunk form is the host chunk form, bit for bit, on the chain's own rows**:
    /// the same chunked prefill twice, once with the device kernel (dial 1) and once with the
    /// host WY/UT chunk (dial 2), every logits row equal word for word. The comparison is
    /// like-for-like on one split: the same rows through the two forms.
    #[test]
    #[ignore = "needs the official Bonsai file and a Vulkan device"]
    fn the_device_chunk_form_is_the_host_chunk_form() {
        let Some((mut ch, tok, _)) = chain_with_chunk_carrier() else {
            return;
        };
        if !ch.chunk.dc_on {
            eprintln!("the device chunk carrier is not allocated at this load: SKIP");
            return;
        }
        let user = crate::serve::zaya::template::scored_prompts()
            .remove(0)
            .user;
        let ids = tok.encode(&chat(&user));
        let ids = &ids[..ids.len().min(40)];
        ch.set_gdn_dial(1);
        ch.reset();
        let dev = ch
            .prefill_prompt(ids, 0, 32, true)
            .expect("the device chunk");
        ch.set_gdn_dial(2);
        ch.reset();
        let host = ch.prefill_prompt(ids, 0, 32, true).expect("the host chunk");
        assert_eq!(dev.len(), host.len(), "a logits row per token");
        for (i, (a, b)) in dev.iter().zip(&host).enumerate() {
            assert_eq!(
                bits(a),
                bits(b),
                "row {i}: the device chunk form differs from the host chunk form"
            );
        }
    }

    /// **The chunk width sweep with the GDN device chunk on**: every width `2..=40` gives the
    /// same first greedy token. The chunk form's arithmetic is width-dependent (a different
    /// composition rounds differently), so this is the token pin, not bit-identity - and the
    /// bit-identity across widths is the projection's pin at dial 0.
    #[test]
    #[ignore = "needs the official Bonsai file and a Vulkan device"]
    fn the_chunk_widths_2_to_40_are_one_token_with_the_gdn_chunk() {
        let Some((mut ch, tok, _)) = chain_with_chunk_carrier() else {
            return;
        };
        ch.set_gdn_dial(1);
        let user = crate::serve::zaya::template::scored_prompts()
            .remove(0)
            .user;
        let ids = tok.encode(&chat(&user));
        let ids = &ids[..ids.len().min(40)];
        let first = |rows: Vec<Vec<f32>>| {
            let l = rows.last().expect("one row");
            (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap()
        };
        ch.reset();
        let want = first(
            ch.prefill_prompt(ids, 0, 40, false)
                .expect("the width-40 prefill"),
        );
        for w in 2..=40usize {
            ch.reset();
            let got = first(
                ch.prefill_prompt(ids, 0, w, false)
                    .unwrap_or_else(|e| panic!("width {w}: {e}")),
            );
            assert_eq!(got, want, "width {w}: the first token differs");
        }
    }

    /// **The dial-zero arm's first continuation token is the recorded one** (the bisect's pin,
    /// Orca item 709). With the device per-token rule the arithmetic prompt's continuation begins
    /// `4754, 8944, 763, 220, ...` (receipt `3090ti/rows-chunk-20261220T054433Z.jsonl`,
    /// split=ededc9fc0a8a [real ededc9fc0a8a]). The 9fca0698 defect - the gate-norm rows dispatch
    /// moved inside the `gdn_dial != 0` branch, so the default arm loses it - makes this RED
    /// until the chain is fixed; the bisect's receipts are under `receipts/bisect-dial0/`.
    #[test]
    #[ignore = "needs the official Bonsai file and a Vulkan device"]
    fn the_dial_zero_continuation_is_the_recorded_one() {
        let Some((mut ch, tok, _)) = chain() else {
            return;
        };
        ch.set_gdn_dial(0);
        let user = crate::serve::zaya::template::scored_prompts()
            .remove(0)
            .user;
        let ids = tok.encode(&chat(&user));
        let ids = &ids[..ids.len().min(40)];
        ch.reset();
        let mut rows = ch
            .prefill_prompt(ids, 0, 32, false)
            .expect("the dial-zero prefill");
        let l = rows.pop().expect("one row");
        let t = (0..l.len())
            .max_by(|&a, &b| l[a].total_cmp(&l[b]))
            .unwrap();
        assert_eq!(
            t, 4754,
            "the dial-zero first continuation token is not the recorded one"
        );
    }

    /// Every chunk width `2..=40` folds the same prompt to the same last logits, bit for bit: a
    /// column's arithmetic in the batch GEMM does not depend on the chunk it was grouped in.
    /// (With the GDN chunk form on, the recurrence's composition is width-dependent: this is the
    /// projection's pin, so the tail is the per-token rule.)
    #[test]
    #[ignore = "needs the official Bonsai file and a Vulkan device"]
    fn the_chunk_widths_2_to_40_are_one_answer() {
        let Some((mut ch, tok, _)) = chain() else {
            return;
        };
        ch.set_gdn_dial(0);
        let user = crate::serve::zaya::template::scored_prompts()
            .remove(0)
            .user;
        let ids = tok.encode(&chat(&user));
        let ids = &ids[..ids.len().min(40)];
        ch.reset();
        let want = ch
            .prefill_prompt(ids, 0, 40, false)
            .expect("the width-40 prefill")
            .pop()
            .expect("one row");
        for w in 2..=40usize {
            ch.reset();
            let got = ch
                .prefill_prompt(ids, 0, w, false)
                .unwrap_or_else(|e| panic!("width {w}: {e}"))
                .pop()
                .expect("one row");
            assert_eq!(bits(&got), bits(&want), "width {w} differs");
        }
    }

    /// The same prompt twice on a fresh state is bit-identical (the batch and the offsets are
    /// deterministic; nothing here depends on an uninitialized read).
    #[test]
    #[ignore = "needs the official Bonsai file and a Vulkan device"]
    fn the_same_prompt_twice_is_bit_identical() {
        let Some((mut ch, tok, _)) = chain() else {
            return;
        };
        let user = crate::serve::zaya::template::scored_prompts()
            .remove(0)
            .user;
        let ids = tok.encode(&chat(&user));
        let ids = &ids[..ids.len().min(40)];
        ch.reset();
        let a = ch.prefill_prompt(ids, 0, 32, true).expect("the first run");
        ch.reset();
        let b = ch.prefill_prompt(ids, 0, 32, true).expect("the second run");
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(bits(x), bits(y), "row {i} differs");
        }
    }

    /// The chunked prefill is the sequential prefill: the same greedy continuation on the scored
    /// prompts (the projections reassociate in f32, so this is the token pin, not bit-identity).
    #[test]
    #[ignore = "needs the official Bonsai file and a Vulkan device"]
    fn the_chunked_prefill_is_the_sequential_prefill() {
        let Some((mut ch, tok, _)) = chain() else {
            return;
        };
        for sp in crate::serve::zaya::template::scored_prompts() {
            let ids = tok.encode(&chat(&sp.user));
            let ids = &ids[..ids.len().min(40)];
            ch.reset();
            let mut seq = Vec::new();
            for (p, &t) in ids.iter().enumerate() {
                seq = ch.step(t, p).expect("the sequential step");
            }
            let seq_tok = (0..seq.len())
                .max_by(|&a, &b| seq[a].total_cmp(&seq[b]))
                .unwrap();
            ch.reset();
            let mut rows = ch.prefill_prompt(ids, 0, 32, false).expect("the chunk");
            let chunk_tok = {
                let l = rows.pop().expect("one row");
                (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap()
            };
            assert_eq!(seq_tok, chunk_tok, "{}: the first token differs", sp.name);
        }
    }
    /// The batch columns past the last full tile: the kernel reads `bt`-wide tiles, so a tail of
    /// `n` columns reads `npad - n` columns it was never given. The chain zeroes them; this pins
    /// that the padding's contents cannot reach the real columns - the same run with the padding
    /// zeroed and with it filled with garbage agrees, bit for bit, on columns 0..n.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn a_tail_batch_reads_only_its_own_columns() {
        let Some(gpu) = device() else { return };
        let (m, k, local, bt) = (64u32, 128u32, 32u32, 4u32);
        let blocks = k / 32;
        let cols = 8u32; // room for the padded tail, as the chain allocates CHUNK_ALLOC
        let n = 5u32; // not a multiple of bt
        let mut rng = Rng(41);
        let w: Vec<u32> = (0..(k / 16) * m).map(|_| rng.next()).collect();
        let dm: Vec<u32> = (0..blocks * m)
            .map(|_| 0x3C00u32 | (0xBC00u32 << 16))
            .collect();
        let wb = gpu.upload(&w);
        let dmb = gpu.upload(&dm);
        let spv = gemv_dp4a_batch_bytes(m, k, local, Carrier::Q2, bt);
        let groups = (m.div_ceil(local), cols / bt);
        let run = |xq: &[u32], xs: &[f32], sx: &[f32]| -> Vec<u32> {
            let xqb = gpu.upload(xq);
            let xsb = gpu.upload(xs);
            let sxb = gpu.upload(sx);
            let (ob, op) = gpu.host_read_buffer((m * cols) as usize * 4);
            run_kernel(
                &gpu,
                &spv,
                &[&wb, &xqb, &ob, &dmb, &xsb, &sxb],
                groups,
                None,
            );
            read_u32(op, (m * cols) as usize)
        };
        let xq: Vec<u32> = (0..(k / 4) * cols).map(|_| rng.next()).collect();
        let xs: Vec<f32> = (0..blocks * cols)
            .map(|_| rng.next() as f32 / 1e7)
            .collect();
        let sx: Vec<f32> = (0..blocks * cols)
            .map(|_| 0.5 + (rng.next() % 8) as f32)
            .collect();
        // the chart layouts are column-major: XQ[j*(k/4) + c], XS/SX[j*blocks + bb]
        let mut xq0 = xq.clone();
        let (mut xs0, mut sx0) = (xs.clone(), sx.clone());
        for j in n as usize..cols as usize {
            for c in 0..(k / 4) as usize {
                xq0[j * (k / 4) as usize + c] = 0;
            }
            for bb in 0..blocks as usize {
                xs0[j * blocks as usize + bb] = 0.0;
                sx0[j * blocks as usize + bb] = 0.0;
            }
        }
        // the same padding, filled with bit patterns that are not numbers
        let mut xq1 = xq0.clone();
        let (mut xs1, mut sx1) = (xs0.clone(), sx0.clone());
        for j in n as usize..cols as usize {
            for c in 0..(k / 4) as usize {
                xq1[j * (k / 4) as usize + c] = 0x7FC0_0000;
            }
            for bb in 0..blocks as usize {
                xs1[j * blocks as usize + bb] = f32::NAN;
                sx1[j * blocks as usize + bb] = f32::NAN;
            }
        }
        let a = run(&xq0, &xs0, &sx0);
        let b = run(&xq1, &xs1, &sx1);
        for j in 0..n as usize {
            for r in 0..m as usize {
                assert_eq!(
                    a[j * m as usize + r],
                    b[j * m as usize + r],
                    "column {j} row {r}"
                );
            }
        }
        // the same tail through the cooperative-matrix PQ2 kernel: its token tile is 64, so the
        // 5-column tail sits in a 64-row chart (59 padding columns) and the same comparison -
        // the padding zeroed against non-numbers - must hold on the real columns, bit for bit.
        let cols = 64u32;
        let dmstore: Vec<u32> = (0..(k / 128) * m.div_ceil(2))
            .map(|_| 0x3C00u32 | (0x3C00u32 << 16))
            .collect();
        let dmstoreb = gpu.upload(&dmstore);
        let spvc = nous::gpu::nn::coopmat_gemm_pq2_bytes(m, k);
        let groupsc = nous::gpu::nn::coopmat_gemm_groups(m, cols);
        let runc = |xq: &[u32], xs: &[f32], sx: &[f32]| -> Vec<u32> {
            let xqb = gpu.upload(xq);
            let xsb = gpu.upload(xs);
            let sxb = gpu.upload(sx);
            let (ob, op) = gpu.host_read_buffer((m * cols) as usize * 4);
            run_kernel(
                &gpu,
                &spvc,
                &[&wb, &xqb, &ob, &dmstoreb, &xsb, &sxb],
                groupsc,
                None,
            );
            read_u32(op, (m * cols) as usize)
        };
        let xq: Vec<u32> = (0..(k / 4) * cols).map(|_| rng.next()).collect();
        let xs: Vec<f32> = (0..blocks * cols)
            .map(|_| rng.next() as f32 / 1e7)
            .collect();
        let sx: Vec<f32> = (0..blocks * cols)
            .map(|_| 0.5 + (rng.next() % 8) as f32)
            .collect();
        let mut xq0 = xq.clone();
        let (mut xs0, mut sx0) = (xs.clone(), sx.clone());
        for j in n as usize..cols as usize {
            for c in 0..(k / 4) as usize {
                xq0[j * (k / 4) as usize + c] = 0;
            }
            for bb in 0..blocks as usize {
                xs0[j * blocks as usize + bb] = 0.0;
                sx0[j * blocks as usize + bb] = 0.0;
            }
        }
        let mut xq1 = xq0.clone();
        let (mut xs1, mut sx1) = (xs0.clone(), sx0.clone());
        for j in n as usize..cols as usize {
            for c in 0..(k / 4) as usize {
                xq1[j * (k / 4) as usize + c] = 0x7FC0_0000;
            }
            for bb in 0..blocks as usize {
                xs1[j * blocks as usize + bb] = f32::NAN;
                sx1[j * blocks as usize + bb] = f32::NAN;
            }
        }
        let a = runc(&xq0, &xs0, &sx0);
        let b = runc(&xq1, &xs1, &sx1);
        for j in 0..n as usize {
            for r in 0..m as usize {
                assert_eq!(
                    a[j * m as usize + r],
                    b[j * m as usize + r],
                    "coopmat column {j} row {r}"
                );
            }
        }
    }

    /// A prompt just over the super-chunk rows: the `CHUNK_ROWS` split and the base position
    /// accounting. The chunked first token is the sequential first token, like-for-like on the
    /// same artifact and prompt.
    #[test]
    #[ignore = "needs the official Bonsai file and a Vulkan device"]
    fn the_super_chunk_boundary_is_the_sequential_prefill() {
        let Some((mut ch, tok, _)) = chain() else {
            return;
        };
        let filler = "The quick brown fox jumps over the lazy dog while the quiet river winds through the valley. ";
        let mut text = String::new();
        while tok.encode(&text).len() < CHUNK_ROWS + 8 {
            text.push_str(filler);
        }
        let ids = tok.encode(&text);
        let ids = &ids[..CHUNK_ROWS + 8];
        ch.reset();
        let mut seq = Vec::new();
        for (p, &t) in ids.iter().enumerate() {
            seq = ch.step(t, p).expect("the sequential step");
        }
        let seq_tok = (0..seq.len())
            .max_by(|&a, &b| seq[a].total_cmp(&seq[b]))
            .unwrap();
        ch.reset();
        let mut rows = ch.prefill_prompt(ids, 0, 32, false).expect("the chunk");
        let l = rows.pop().expect("one row");
        let chunk_tok = (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
        assert_eq!(
            seq_tok, chunk_tok,
            "the super-chunk boundary changed the first token"
        );
    }
    /// The counting pin: the as-stored serving path never forms an f32 weight from the stored
    /// blocks. `nous`'s counter sits at every dequantizing entry point (the GGUF reader's f32
    /// expansion, the block oracles, the f32 re-chart packers); a chunked prefill - the fold, the
    /// cooperative-matrix PQ2 GEMM over the file's stored codes, the per-row kernels - and one
    /// decode step must leave it at zero. Runs with `--features expand-count`.
    #[cfg(feature = "expand-count")]
    #[test]
    #[ignore = "needs the official Bonsai file and a Vulkan device"]
    fn the_serving_path_forms_no_f32_weights() {
        let Some((mut ch, tok, _)) = chain() else {
            return;
        };
        let ids = tok.encode(&chat("2+2"));
        let _ = nous::format::expand_count::take();
        ch.reset();
        let rows = ch
            .prefill_prompt(&ids, 0, 32, false)
            .expect("the chunked prefill");
        let last = rows.last().expect("one row");
        let next = (0..last.len())
            .max_by(|&a, &b| last[a].total_cmp(&last[b]))
            .unwrap();
        let _ = ch.step(next, ids.len()).expect("one decode step");
        assert_eq!(
            nous::format::expand_count::get(),
            0,
            "the as-stored serving path formed f32 weights"
        );
    }
}
