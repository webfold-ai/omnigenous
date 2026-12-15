//! The as-stored device chain: every projection a gemv over the file's PQ2_0 bytes (one scale
//! word per 128 weights), the fold applied to ACTIVATIONS — `y = W_f·(H·(s ⊙ (P·x)))` — by
//! the FWHT kernel in front of each folded gemv, and the small float tensors of the block
//! (norms, the GDN's conv taps, decay and norm gain) uploaded as they are. The weights are never
//! de-rotated and no weight value is formed: the oracle's un-folded carriers are what this chain
//! is checked against (the as-stored forward's own controls in `asstored_tests`, PR #84's bound).
//!
//! Three gemv forms read the same file bytes ([`Act`]): the DP4A form over an int8-quantized
//! activation (`gemv_dp4a_pq2`, the k-packed chart — one pass, the activation at 8 bits); the
//! DP4A form over a TWO-pass activation (`gemv_dp4a_pq2` twice — the int8 chart of `x`, then the
//! chart of the residual `x − sx·xq`, two gemvs summed, the activation at 16 effective bits); and
//! the float form over the folded activation as it stands (`gemv_pq2_f32`, the file's bytes
//! row-major — the CPU kernel's arithmetic). The activation is a vector-side quantity in all
//! three; each gemv applies the block scale once to the block's signed partial sum.
//!
//! One decode step is a sequence of `staged_dispatch` submits, each a recorded list of dispatches
//! with no host round trip inside it: a GDN block is ONE submit (norm, the activation
//! quantization(s), the gemvs, conv+SiLU, the two L2 norms, the decay, the delta rule, the gated
//! norm, the grouped FWHT, the out projection, the FFN). An attention block is two, because v1
//! keeps the QK norms, RoPE and the attention read on the host: q, k, v come down, the context's
//! K/V live in host memory, the read goes back up. The head is one submit; the logits come back
//! through a host-cached buffer and the argmax is the host's.

use std::collections::HashMap;

use modelfold::gpu::{Buffer, DescriptorSet, Dispatch, Gpu, Pipeline};
use modelfold::simt::gemv_dp4a_pq2_bytes;
use modelfold::simt::rmsnorm_bytes;
use modelfold::simt::Carrier;
use modelfold::simt_nn::add_vec_bytes;
use modelfold::simt_nn::deltanet_conv_silu_bytes;
use modelfold::simt_nn::deltanet_gate_norm_bytes;
use modelfold::simt_nn::deltanet_gk_bytes;
use modelfold::simt_nn::deltanet_l2_heads_bytes;
use modelfold::simt_nn::deltanet_rule_bytes;
use modelfold::simt_nn::deltanet_rule_row_blocks;
use modelfold::simt_nn::fwht_sign_bytes;
use modelfold::simt_nn::gemv_f32rows_bytes;
use modelfold::simt_nn::gemv_pq2_f32_bytes;
use modelfold::simt_nn::quantize_residual_vec_bytes;
use modelfold::simt_nn::quantize_vec_bytes;
use modelfold::simt_nn::rmsnorm_add_seg_bytes;
use modelfold::simt_nn::silu_mul_bytes;
use rayon::prelude::*;

use super::chart;
use super::chart::Act;
use super::stored::AsStoredModel;
use super::stored::DnShape;
use crate::serve::gguf::Gguf;

const LOCAL: u32 = 128;
const SILU_LOCAL: u32 = 256;
const DPW: u32 = Carrier::Q2.pack() / 4;
const NEG_BIG: f64 = -1.0e30;

/// One projection on the device: the chart's two faces and its shape.
struct Proj {
    w: Buffer,
    dm: Buffer,
    m: usize,
    k: usize,
}

/// One input width's int8 activation chart: the packed codes, the per-32 scales and sums.
struct Chart {
    xq: Buffer,
    sx: Buffer,
    xs: Buffer,
}

/// A quantize site: `quantize_vec` (the int8 chart of the folded activation) and, under the
/// two-pass form, the residual quantizer after it. One workgroup each.
#[derive(Clone, Copy)]
struct Quant {
    pipe: Pipeline,
    hi: DescriptorSet,
    lo: Option<(Pipeline, DescriptorSet)>,
}

impl Quant {
    fn push(self, list: &mut Vec<Dispatch>) {
        list.push(Dispatch {
            pipe: self.pipe,
            dset: self.hi,
            groups: (1, 1),
        });
        if let Some((pipe, dset)) = self.lo {
            list.push(Dispatch {
                pipe,
                dset,
                groups: (1, 1),
            });
        }
    }
}

/// A projection's gemv site: the (first) gemv, and under the two-pass form the second gemv over
/// the residual chart and the add that closes it (`y = y_hi + y_lo`, in place).
#[derive(Clone, Copy)]
struct Gemv {
    pipe: Pipeline,
    hi: DescriptorSet,
    lo: Option<DescriptorSet>,
    add: Option<(Pipeline, DescriptorSet, (u32, u32))>,
    groups: (u32, u32),
}

impl Gemv {
    fn push(self, list: &mut Vec<Dispatch>) {
        list.push(Dispatch {
            pipe: self.pipe,
            dset: self.hi,
            groups: self.groups,
        });
        if let (Some(lo), Some((ap, ad, ag))) = (self.lo, self.add) {
            list.push(Dispatch {
                pipe: self.pipe,
                dset: lo,
                groups: self.groups,
            });
            list.push(Dispatch {
                pipe: ap,
                dset: ad,
                groups: ag,
            });
        }
    }
}

struct FfnG {
    gate: Proj,
    up: Proj,
    down: Proj,
}

/// Per-FFN dispatch sites: the pipelines are shared, the sets bind this layer's buffers.
struct FfnSets {
    n2: DescriptorSet,
    gate: Gemv,
    up: Gemv,
    down: Gemv,
}

struct GdnG {
    beta: Buffer,
    alpha: Buffer,
    convw: Buffer,
    convst: Buffer,
    recur: Buffer,
    dtb: Buffer,
    av: Buffer,
    ng: Buffer,
    ffn: FfnG,
    s: GdnSets,
}

struct GdnSets {
    n1_first: DescriptorSet,
    n1: DescriptorSet,
    beta: DescriptorSet,
    alpha: DescriptorSet,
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

struct AttnG {
    ffn: FfnG,
    s: AttnSets,
}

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
    /// the float-form PQ2_0 gemv (binding 4: codes, d, x, y)
    gemv_f32: HashMap<(usize, usize), Pipeline>,
    q: HashMap<usize, Pipeline>,
    /// the residual quantizer per width (two-pass form)
    qr: HashMap<usize, Pipeline>,
    /// the in-place two-pass add per output width
    add: HashMap<usize, Pipeline>,
    fw: HashMap<(usize, bool), Pipeline>,
    norm: Pipeline,
    norm0: Pipeline,
    silu: Pipeline,
    conv: Pipeline,
    l2q: Pipeline,
    l2k: Pipeline,
    gk: Pipeline,
    rule: Pipeline,
    gn: Pipeline,
    /// the F32 gemv for the GDN's beta and alpha projections (not ternary, not folded)
    small: Pipeline,
}

/// The two-pass form's extra buffers: the residual chart per input width and the second output
/// of every gemv site.
struct Twins {
    qa: Chart,
    qc: Chart,
    qd: Chart,
    dny: Buffer,
    dnz: Buffer,
    o: Buffer,
    g: Buffer,
    u: Buffer,
    d: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    logits: Buffer,
}

/// The host's K/V cache for one attention block (v1: the read is on the host).
struct HostKv {
    k: Vec<f32>,
    v: Vec<f32>,
}

pub struct DeviceChain {
    b: AsStoredModel,
    dn: DnShape,
    gdn: Vec<GdnG>,
    attn: Vec<AttnG>,
    /// per trunk layer: which GDN or attention entry it is
    gdn_at: Vec<Option<usize>>,
    attn_at: Vec<Option<usize>>,
    // shared scratch
    res: Buffer,
    x: Buffer,
    qa: Chart,
    qc: Chart,
    qd: Chart,
    dny: Buffer,
    dnz: Buffer,
    dno: Buffer,
    dnb: Buffer,
    dngv: Buffer,
    o: Buffer,
    g: Buffer,
    u: Buffer,
    gu: Buffer,
    d: Buffer,
    attn_out: Buffer,
    q_out: Buffer,
    k_out: Buffer,
    v_out: Buffer,
    logits: Buffer,
    q_ptr: *mut u8,
    k_ptr: *mut u8,
    v_ptr: *mut u8,
    logits_ptr: *mut u8,
    gpu: Gpu,
    // shared dispatch sites
    s_qa: Quant,
    s_qc: Quant,
    s_qc_attn: Quant,
    s_qd: Quant,
    s_silu: DescriptorSet,
    /// `res += d`: the last block's FFN output into the stream before the final norm (every
    /// other block's `d` is folded in by the NEXT block's first norm)
    s_addres: DescriptorSet,
    s_final: DescriptorSet,
    s_head: Gemv,
    s_ffn: Vec<FfnSets>,
    s_fw: [DescriptorSet; 4],
    p: Pipes,
    kv: Vec<HostKv>,
    /// which gemv reads the stored blocks
    pub act: Act,
    twins: Option<Twins>,
    pub device_bytes: usize,
    pub submits_last_step: usize,
    pub dispatches_last_step: usize,
    /// run only the first `n` blocks, then the final norm and the head — the layer bisect
    /// against the CPU forward's `HYBRID_LAYERS=n` (diagnostic, `None` = the whole stack)
    pub limit: Option<usize>,
    /// named host-visible scratch under `BONSAI_DEVICE_DEBUG=1` (the layer bisect's reads)
    dbg: HashMap<&'static str, (*mut u8, usize)>,
    /// per-stage device timing (one step with every dispatch timed alone), off by default
    pub profile: bool,
    prof: Vec<(&'static str, u32, f64)>,
    labels: HashMap<u64, &'static str>,
}

fn bytes_of<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

fn read_f32(ptr: *mut u8, n: usize) -> Vec<f32> {
    unsafe { std::slice::from_raw_parts(ptr.cast::<f32>(), n) }.to_vec()
}

fn gemv_pipe(gpu: &Gpu, p: &mut Pipes, m: usize, k: usize, act: Act) -> Pipeline {
    let map = match act {
        Act::Int8 | Act::Int8Hl => &mut p.gemv,
        Act::F32 => &mut p.gemv_f32,
    };
    if let Some(x) = map.get(&(m, k)) {
        return *x;
    }
    let np = match act {
        Act::Int8 | Act::Int8Hl => {
            gpu.pipeline(&gemv_dp4a_pq2_bytes(m as u32, k as u32, LOCAL, 1), 6)
        }
        Act::F32 => gpu.pipeline(&gemv_pq2_f32_bytes(m as u32, k as u32, LOCAL), 4),
    };
    map.insert((m, k), np);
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

fn qr_pipe(gpu: &Gpu, p: &mut Pipes, k: usize) -> Pipeline {
    if let Some(x) = p.qr.get(&k) {
        return *x;
    }
    let np = gpu.pipeline(&quantize_residual_vec_bytes(k as u32, DPW), 7);
    p.qr.insert(k, np);
    np
}

fn add_pipe(gpu: &Gpu, p: &mut Pipes, m: usize) -> Pipeline {
    if let Some(x) = p.add.get(&m) {
        return *x;
    }
    let np = gpu.pipeline(&add_vec_bytes(m as u32, LOCAL), 3);
    p.add.insert(m, np);
    np
}

fn fw_pipe(
    gpu: &Gpu,
    p: &mut Pipes,
    k: usize,
    grouped: Option<(usize, usize, usize)>,
    block: usize,
) -> Pipeline {
    let key = (k, grouped.is_some());
    if let Some(x) = p.fw.get(&key) {
        return *x;
    }
    let np = gpu.pipeline(
        &fwht_sign_bytes(
            k as u32,
            block as u32,
            LOCAL,
            grouped.map(|(a, c, d)| (a as u32, c as u32, d as u32)),
        ),
        2,
    );
    p.fw.insert(key, np);
    np
}

fn groups(m: usize, local: u32) -> (u32, u32) {
    ((m as u32).div_ceil(local), 1)
}

/// Bind a quantize site on the folded activation `src` of width `k`, writing the chart `c` (and,
/// under the two-pass form, the residual chart `c2` after it).
#[allow(clippy::too_many_arguments)]
fn quant_site(
    gpu: &Gpu,
    p: &mut Pipes,
    act: Act,
    src: &Buffer,
    k: usize,
    c: &Chart,
    c2: Option<&Chart>,
) -> Quant {
    let pipe = q_pipe(gpu, p, k);
    let hi = gpu.bind(&pipe, &[src, &c.xq, &c.sx, &c.xs]);
    let lo = match (act, c2) {
        (Act::Int8Hl, Some(c2)) => {
            let lp = qr_pipe(gpu, p, k);
            let ld = gpu.bind(&lp, &[src, &c.xq, &c.sx, &c2.xq, &c2.sx, &c2.xs, &c.xs]);
            Some((lp, ld))
        }
        _ => None,
    };
    Quant { pipe, hi, lo }
}

/// Bind a projection's gemv site: the float form reads the folded activation where the FWHT left
/// it (`x_folded`); the int8 forms read the chart (and, two-pass, the residual chart and the add
/// into `y`).
#[allow(clippy::too_many_arguments)]
fn gemv_site(
    gpu: &Gpu,
    p: &mut Pipes,
    act: Act,
    pr: &Proj,
    x_folded: &Buffer,
    c: &Chart,
    c2: Option<&Chart>,
    y: &Buffer,
    y2: Option<&Buffer>,
) -> Gemv {
    let pipe = gemv_pipe(gpu, p, pr.m, pr.k, act);
    match act {
        Act::F32 => {
            let hi = gpu.bind(&pipe, &[&pr.w, &pr.dm, x_folded, y]);
            Gemv {
                pipe,
                hi,
                lo: None,
                add: None,
                groups: groups(pr.m, LOCAL / 32),
            }
        }
        Act::Int8 | Act::Int8Hl => {
            let hi = gpu.bind(&pipe, &[&pr.w, &c.xq, y, &pr.dm, &c.xs, &c.sx]);
            let (lo, add) = match c2.zip(y2) {
                Some((c2, y2)) => {
                    let lo = gpu.bind(&pipe, &[&pr.w, &c2.xq, y2, &pr.dm, &c2.xs, &c2.sx]);
                    let ap = add_pipe(gpu, p, pr.m);
                    let ad = gpu.bind(&ap, &[y, y2, y]);
                    (Some(lo), Some((ap, ad, groups(pr.m, LOCAL))))
                }
                None => (None, None),
            };
            Gemv {
                pipe,
                hi,
                lo,
                add,
                groups: groups(pr.m, LOCAL),
            }
        }
    }
}

impl DeviceChain {
    /// Upload the model as stored, every projection read by `act`'s gemv (the same file bytes,
    /// two layouts). The returned figure is what the device holds for it; the caller decides fit
    /// BEFORE calling (the fit test compares it against free VRAM).
    pub fn load(b: AsStoredModel, g: &Gguf, gpu: Gpu, act: Act) -> Result<DeviceChain, String> {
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
        let mut proj = |name: &str| -> Result<Proj, String> {
            let l = chart::from_gguf_layout(g, name, act)?;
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
        // `BONSAI_DEVICE_DEBUG=1`: the named scratch buffers become host-visible so a debug read
        // can copy them out after a step (the layer bisect against the CPU forward)
        let debug = std::env::var_os("BONSAI_DEVICE_DEBUG").is_some();
        let mut dbg: HashMap<&'static str, (*mut u8, usize)> = HashMap::new();
        let dev = |n: usize| gpu.device_buffer(n * 4);
        let mut dev_dbg = |name: &'static str, n: usize| -> Buffer {
            let (b, p) = gpu.host_buffer(n * 4);
            dbg.insert(name, (p, n));
            b
        };
        let mut p = Pipes {
            gemv: HashMap::new(),
            gemv_f32: HashMap::new(),
            q: HashMap::new(),
            qr: HashMap::new(),
            add: HashMap::new(),
            fw: HashMap::new(),
            norm: gpu.pipeline(&rmsnorm_add_seg_bytes(hidden as u32, b.eps, 1), 4),
            norm0: gpu.pipeline(&rmsnorm_bytes(hidden as u32, b.eps), 3),
            silu: gpu.pipeline(&silu_mul_bytes(dff as u32, SILU_LOCAL, 0), 3),
            conv: gpu.pipeline(&deltanet_conv_silu_bytes(cd as u32, dn.d_conv as u32, 1), 4),
            l2q: gpu.pipeline(
                &deltanet_l2_heads_bytes(dn.n_k_heads as u32, dn.head_dim as u32, b.eps, 0),
                1,
            ),
            l2k: gpu.pipeline(
                &deltanet_l2_heads_bytes(dn.n_k_heads as u32, dn.head_dim as u32, b.eps, kd as u32),
                1,
            ),
            gk: gpu.pipeline(&deltanet_gk_bytes(dn.n_v_heads as u32, 1), 4),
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
                &deltanet_gate_norm_bytes(dn.head_dim as u32, dn.n_v_heads as u32, b.eps, false, 1),
                3,
            ),
            // the small F32 projections: a row-major warp-per-row matvec (the chart family's
            // column-major one-thread-per-row gemv is wrong at this shape — measured, see the
            // runbook)
            small: gpu.pipeline(
                &gemv_f32rows_bytes(dn.n_v_heads as u32, hidden as u32, LOCAL),
                3,
            ),
        };
        // ── scratch ─────────────────────────────────────────────────────────────
        let (res, x) = if debug {
            (dev_dbg("res", hidden), dev_dbg("x", hidden))
        } else {
            (dev(hidden), dev(hidden))
        };
        let chart = |k: usize| Chart {
            xq: dev(k),
            sx: dev(k / 32),
            xs: dev(k / 32),
        };
        let (qa, qc, qd) = (chart(hidden), chart(vd), chart(dff));
        let twins = (act == Act::Int8Hl).then(|| Twins {
            qa: chart(hidden),
            qc: chart(vd),
            qd: chart(dff),
            dny: dev(cd),
            dnz: dev(vd),
            o: dev(hidden),
            g: dev(dff),
            u: dev(dff),
            d: dev(hidden),
            q: dev(2 * qnn),
            k: dev(knn),
            v: dev(knn),
            logits: dev(b.vocab),
        });
        let (dny, dnz, dno, dnb, dngv) = if debug {
            (
                dev_dbg("dny", cd),
                dev_dbg("dnz", vd),
                dev_dbg("dno", vd),
                dev_dbg("dnb", dn.n_v_heads),
                dev_dbg("dngv", dn.n_v_heads),
            )
        } else {
            (
                dev(cd),
                dev(vd),
                dev(vd),
                dev(dn.n_v_heads),
                dev(dn.n_v_heads),
            )
        };
        let (o, g, u, gu, d, attn_out) = if debug {
            (
                dev_dbg("o", hidden),
                dev_dbg("g", dff),
                dev_dbg("u", dff),
                dev_dbg("gu", dff),
                dev_dbg("d", hidden),
                dev_dbg("attn_out", vd),
            )
        } else {
            (
                dev(hidden),
                dev(dff),
                dev(dff),
                dev(dff),
                dev(hidden),
                dev(vd),
            )
        };
        // q_proj emits [q(hd), gate(hd)] INTERLEAVED per head (`attn_gate`): 2·nh·hd wide
        let (q_out, q_ptr) = gpu.host_read_buffer(2 * qnn * 4);
        let (k_out, k_ptr) = gpu.host_read_buffer(knn * 4);
        let (v_out, v_ptr) = gpu.host_read_buffer(knn * 4);
        let (logits, logits_ptr) = gpu.host_read_buffer(b.vocab * 4);
        // the fold's sign vectors, one per input width (6144 is shared by the GDN's grouped
        // readout and the attention output)
        let signs = |k: usize| -> Vec<f32> {
            b.fold
                .signs
                .iter()
                .find(|(w, _)| *w == k)
                .map(|(_, s)| s.clone())
                .unwrap_or_else(|| vec![1.0; k])
        };
        let sgn = [
            gpu.upload(&signs(hidden)),
            gpu.upload(&signs(vd)),
            gpu.upload(&signs(dff)),
        ];
        // ── shared dispatch sites ────────────────────────────────────────────────
        let tw = twins.as_ref();
        let s_qa = quant_site(&gpu, &mut p, act, &x, hidden, &qa, tw.map(|t| &t.qa));
        let s_qc = quant_site(&gpu, &mut p, act, &dno, vd, &qc, tw.map(|t| &t.qc));
        let s_qc_attn = quant_site(&gpu, &mut p, act, &attn_out, vd, &qc, tw.map(|t| &t.qc));
        let s_qd = quant_site(&gpu, &mut p, act, &gu, dff, &qd, tw.map(|t| &t.qd));
        let s_silu = gpu.bind(&p.silu, &[&g, &u, &gu]);
        let s_addres = gpu.bind(&add_pipe(&gpu, &mut p, hidden), &[&res, &d, &res]);
        let s_fw = [
            gpu.bind(
                &fw_pipe(&gpu, &mut p, hidden, None, b.fold.block),
                &[&x, &sgn[0]],
            ),
            gpu.bind(
                &fw_pipe(&gpu, &mut p, vd, None, b.fold.block),
                &[&attn_out, &sgn[1]],
            ),
            gpu.bind(
                &fw_pipe(&gpu, &mut p, vd, dn.grouped(), b.fold.block),
                &[&dno, &sgn[1]],
            ),
            gpu.bind(
                &fw_pipe(&gpu, &mut p, dff, None, b.fold.block),
                &[&gu, &sgn[2]],
            ),
        ];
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
            };
            s_ffn.push(FfnSets {
                n2: gpu.bind(&p.norm, &[&res, &ln2, &o, &x]),
                gate: gemv_site(
                    &gpu,
                    &mut p,
                    act,
                    &ffn.gate,
                    &x,
                    &qa,
                    tw.map(|t| &t.qa),
                    &g,
                    tw.map(|t| &t.g),
                ),
                up: gemv_site(
                    &gpu,
                    &mut p,
                    act,
                    &ffn.up,
                    &x,
                    &qa,
                    tw.map(|t| &t.qa),
                    &u,
                    tw.map(|t| &t.u),
                ),
                down: gemv_site(
                    &gpu,
                    &mut p,
                    act,
                    &ffn.down,
                    &gu,
                    &qd,
                    tw.map(|t| &t.qd),
                    &d,
                    tw.map(|t| &t.d),
                ),
            });
            if l.gdn {
                let convw = gpu.upload(l.conv1d.as_ref().expect("gdn conv"));
                let convst = gpu.upload(&vec![0f32; dn.conv_len()]);
                let recur = gpu.upload(&vec![0f32; dn.state_len()]);
                let dtb = gpu.upload(l.dt_bias.as_ref().expect("gdn dt"));
                let av = gpu.upload(l.a.as_ref().expect("gdn a"));
                let ng = gpu.upload(l.gdn_norm.as_ref().expect("gdn norm"));
                // beta and alpha are F32 in the file, `[n_embd, n_v_heads]` in ggml's `[k, m]`
                // order: k-major with the 48 outputs contiguous — row-major for the warp-per-row
                // matvec, exactly as stored
                let beta = gpu.upload(l.beta.as_ref().expect("gdn beta"));
                let alpha = gpu.upload(l.alpha.as_ref().expect("gdn alpha"));
                let qkv = proj(&format!("{pfx}attn_qkv.weight"))?;
                let z = proj(&format!("{pfx}attn_gate.weight"))?;
                let out = proj(&format!("{pfx}ssm_out.weight"))?;
                let s = GdnSets {
                    n1_first: gpu.bind(&p.norm0, &[&res, &ln1, &x]),
                    n1: gpu.bind(&p.norm, &[&res, &ln1, &d, &x]),
                    beta: gpu.bind(&p.small, &[&beta, &x, &dnb]),
                    alpha: gpu.bind(&p.small, &[&alpha, &x, &dngv]),
                    qkv: gemv_site(
                        &gpu,
                        &mut p,
                        act,
                        &qkv,
                        &x,
                        &qa,
                        tw.map(|t| &t.qa),
                        &dny,
                        tw.map(|t| &t.dny),
                    ),
                    z: gemv_site(
                        &gpu,
                        &mut p,
                        act,
                        &z,
                        &x,
                        &qa,
                        tw.map(|t| &t.qa),
                        &dnz,
                        tw.map(|t| &t.dnz),
                    ),
                    conv: gpu.bind(&p.conv, &[&dny, &convw, &convst, &dny]),
                    l2q: gpu.bind(&p.l2q, &[&dny]),
                    l2k: gpu.bind(&p.l2k, &[&dny]),
                    gk: gpu.bind(&p.gk, &[&dnb, &dngv, &dtb, &av]),
                    rule: gpu.bind(&p.rule, &[&recur, &dny, &dny, &dny, &dngv, &dnb, &dno]),
                    gn: gpu.bind(&p.gn, &[&dno, &dnz, &ng]),
                    out: gemv_site(
                        &gpu,
                        &mut p,
                        act,
                        &out,
                        &dno,
                        &qc,
                        tw.map(|t| &t.qc),
                        &o,
                        tw.map(|t| &t.o),
                    ),
                };
                gdn_at.push(Some(gdn.len()));
                attn_at.push(None);
                gdn.push(GdnG {
                    beta,
                    alpha,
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
                    q: gemv_site(
                        &gpu,
                        &mut p,
                        act,
                        &q,
                        &x,
                        &qa,
                        tw.map(|t| &t.qa),
                        &q_out,
                        tw.map(|t| &t.q),
                    ),
                    k: gemv_site(
                        &gpu,
                        &mut p,
                        act,
                        &k,
                        &x,
                        &qa,
                        tw.map(|t| &t.qa),
                        &k_out,
                        tw.map(|t| &t.k),
                    ),
                    v: gemv_site(
                        &gpu,
                        &mut p,
                        act,
                        &v,
                        &x,
                        &qa,
                        tw.map(|t| &t.qa),
                        &v_out,
                        tw.map(|t| &t.v),
                    ),
                    o: gemv_site(
                        &gpu,
                        &mut p,
                        act,
                        &o_,
                        &attn_out,
                        &qc,
                        tw.map(|t| &t.qc),
                        &o,
                        tw.map(|t| &t.o),
                    ),
                };
                gdn_at.push(None);
                attn_at.push(Some(attn.len()));
                attn.push(AttnG { ffn, s });
            }
        }
        // ── the head ────────────────────────────────────────────────────────────
        let head = proj("output.weight")?;
        let out_norm = gpu.upload(&b.out_norm);
        let s_final = gpu.bind(&p.norm0, &[&res, &out_norm, &x]);
        let s_head = gemv_site(
            &gpu,
            &mut p,
            act,
            &head,
            &x,
            &qa,
            tw.map(|t| &t.qa),
            &logits,
            tw.map(|t| &t.logits),
        );
        let kv = (0..attn.len())
            .map(|_| HostKv {
                k: Vec::with_capacity(2560 * knn),
                v: Vec::with_capacity(2560 * knn),
            })
            .collect();
        // the per-stage labels the profiled step reports (every pipeline lives in `p`)
        let mut labels = HashMap::new();
        for pl in p.gemv.values() {
            labels.insert(pl.pipe, "gemv (DP4A PQ2_0)");
        }
        for pl in p.gemv_f32.values() {
            labels.insert(pl.pipe, "gemv (float PQ2_0)");
        }
        for pl in p.q.values() {
            labels.insert(pl.pipe, "quantize (int8 chart)");
        }
        for pl in p.qr.values() {
            labels.insert(pl.pipe, "quantize (residual chart)");
        }
        for pl in p.add.values() {
            labels.insert(pl.pipe, "add (two-pass sum)");
        }
        for pl in p.fw.values() {
            labels.insert(pl.pipe, "fwht + signs");
        }
        for (pl, label) in [
            (p.norm, "rmsnorm (+residual)"),
            (p.norm0, "rmsnorm"),
            (p.silu, "silu·up"),
            (p.conv, "gdn conv+silu"),
            (p.l2q, "gdn l2 norm"),
            (p.l2k, "gdn l2 norm"),
            (p.gk, "gdn gk"),
            (p.rule, "gdn delta rule"),
            (p.gn, "gdn gated norm"),
            (p.small, "beta/alpha (f32 gemv)"),
        ] {
            labels.insert(pl.pipe, label);
        }
        Ok(DeviceChain {
            b,
            dn,
            gdn,
            attn,
            gdn_at,
            attn_at,
            res,
            x,
            qa,
            qc,
            qd,
            dny,
            dnz,
            dno,
            dnb,
            dngv,
            o,
            g,
            u,
            gu,
            d,
            attn_out,
            q_out,
            k_out,
            v_out,
            logits,
            q_ptr,
            k_ptr,
            v_ptr,
            logits_ptr,
            gpu,
            s_qa,
            s_qc,
            s_qc_attn,
            s_qd,
            s_silu,
            s_addres,
            s_final,
            s_head,
            s_ffn,
            s_fw,
            p,
            kv,
            act,
            twins,
            device_bytes,
            submits_last_step: 0,
            dispatches_last_step: 0,
            limit: None,
            dbg,
            profile: false,
            prof: Vec::new(),
            labels,
        })
    }

    /// Time one step stage by stage: every dispatch submitted alone under device timestamps,
    /// summed per kernel kind. `take_profile` returns `(stage, dispatches, µs)` after the step.
    pub fn set_profile(&mut self, on: bool) {
        self.profile = on;
        self.prof.clear();
    }

    /// The per-stage record of the last profiled step: `(stage, dispatches, device µs)`, the
    /// slowest first.
    pub fn take_profile(&mut self) -> Vec<(&'static str, u32, f64)> {
        let mut v = std::mem::take(&mut self.prof);
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }
}

/// The FFN after the block's first contribution sits in `o`: norm2, the fold, (the activation
/// quantization — int8 forms only), gate/up, SiLU·up, the fold at the FFN width, (quantization),
/// down. Appended to `list`; every site is passed in so the caller's borrows stay disjoint.
#[allow(clippy::too_many_arguments)]
fn push_ffn(
    p: &Pipes,
    act: Act,
    f: &FfnSets,
    s_qa: Quant,
    s_qd: Quant,
    s_silu: DescriptorSet,
    s_fw0: DescriptorSet,
    s_fw3: DescriptorSet,
    hidden: usize,
    dff: usize,
    list: &mut Vec<Dispatch>,
) {
    let dq = |pipe, dset| Dispatch {
        pipe,
        dset,
        groups: (1, 1),
    };
    list.push(dq(p.norm, f.n2));
    list.push(dq(p.fw[&(hidden, false)], s_fw0));
    if act != Act::F32 {
        s_qa.push(list);
    }
    f.gate.push(list);
    f.up.push(list);
    list.push(Dispatch {
        pipe: p.silu,
        dset: s_silu,
        groups: groups(dff, SILU_LOCAL),
    });
    list.push(dq(p.fw[&(dff, false)], s_fw3));
    if act != Act::F32 {
        s_qd.push(list);
    }
    f.down.push(list);
}

impl DeviceChain {
    /// One decode step: token at `pos` in, logits out (read back through the host-cached buffer).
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
        let dd = |pipe, dset, m: usize| Dispatch {
            pipe,
            dset,
            groups: groups(m, LOCAL),
        };
        let (mut submits, mut dispatches) = (0usize, 0usize);
        let mut list: Vec<Dispatch> = Vec::with_capacity(48);
        let Self {
            gpu,
            b,
            dn,
            p,
            kv,
            act,
            gdn,
            attn,
            gdn_at,
            attn_at,
            res,
            attn_out,
            s_qa,
            s_qc,
            s_qc_attn,
            s_qd,
            s_silu,
            s_addres,
            s_final,
            s_head,
            s_ffn,
            s_fw,
            q_ptr,
            k_ptr,
            v_ptr,
            logits_ptr,
            ..
        } = self;
        // the Copy sites and pointers, copied out of the mutable borrows
        let (s_qa, s_qc, s_qc_attn, s_qd, s_silu, s_addres, s_final, s_head) = (
            *s_qa, *s_qc, *s_qc_attn, *s_qd, *s_silu, *s_addres, *s_final, *s_head,
        );
        let s_fw = *s_fw;
        let act = *act;
        let (q_ptr, k_ptr, v_ptr, logits_ptr) = (*q_ptr, *k_ptr, *v_ptr, *logits_ptr);
        let int8 = act != Act::F32;
        // the profiled form: the uploads first, then every dispatch alone under device timestamps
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
            for d in list {
                let us = gpu.time(std::slice::from_ref(d));
                let label = labels.get(&d.pipe.pipe).copied().unwrap_or("?");
                match prof.iter_mut().find(|e| e.0 == label) {
                    Some(e) => {
                        e.1 += 1;
                        e.2 += us;
                    }
                    None => prof.push((label, 1, us)),
                }
            }
        };
        let embedding: Vec<(&Buffer, &[u8])> = vec![(res, bytes_of(&e))];
        let no_uploads: Vec<(&Buffer, &[u8])> = Vec::new();
        let (vd, cd, nv_) = (dn.value_dim(), dn.conv_dim(), dn.n_v_heads);
        let nl = self.limit.unwrap_or(b.layers.len()).min(b.layers.len());
        for li in 0..nl {
            let first = li == 0;
            if let Some(gi) = gdn_at[li] {
                let s = &gdn[gi].s;
                list.push(if first {
                    dq(p.norm0, s.n1_first)
                } else {
                    dq(p.norm, s.n1)
                });
                let sg = groups(nv_, LOCAL / 32);
                list.push(Dispatch {
                    pipe: p.small,
                    dset: s.beta,
                    groups: sg,
                });
                list.push(Dispatch {
                    pipe: p.small,
                    dset: s.alpha,
                    groups: sg,
                });
                list.push(dq(p.fw[&(hidden, false)], s_fw[0]));
                if int8 {
                    s_qa.push(&mut list);
                }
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
                    groups: (nv_ as u32, 1),
                });
                list.push(Dispatch {
                    pipe: p.rule,
                    dset: s.rule,
                    groups: (deltanet_rule_row_blocks(dn.head_dim as u32), nv_ as u32),
                });
                list.push(Dispatch {
                    pipe: p.gn,
                    dset: s.gn,
                    groups: (nv_ as u32, 1),
                });
                list.push(dq(p.fw[&(vd, true)], s_fw[2]));
                if int8 {
                    s_qc.push(&mut list);
                }
                s.out.push(&mut list);
                push_ffn(
                    p, act, &s_ffn[li], s_qa, s_qd, s_silu, s_fw[0], s_fw[3], hidden, b.dff,
                    &mut list,
                );
                dispatches += list.len();
                submit(gpu, if first { &embedding } else { &no_uploads }, &list);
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
                list.push(dq(p.fw[&(hidden, false)], s_fw[0]));
                if int8 {
                    s_qa.push(&mut list);
                }
                s.q.push(&mut list);
                s.k.push(&mut list);
                s.v.push(&mut list);
                dispatches += list.len();
                submit(gpu, if first { &embedding } else { &no_uploads }, &list);
                submits += 1;
                list.clear();
                // ── host: QK norms, RoPE, the read over this block's K/V ──────────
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
                let mut out = host_attention(
                    &mut kv[ai],
                    &mut q,
                    &mut k,
                    &v,
                    l.q_norm.as_deref().expect("q norm"),
                    l.k_norm.as_deref().expect("k norm"),
                    nh,
                    nkv,
                    hd,
                    pos,
                    b.theta,
                    b.eps,
                    b.rope_dims,
                );
                // the gate multiplies the attention output BEFORE o_proj (sigmoid)
                for (o, g) in out.iter_mut().zip(&gate) {
                    *o *= 1.0 / (1.0 + (-*g).exp());
                }
                let ups: Vec<(&Buffer, &[u8])> = vec![(attn_out, bytes_of(&out))];
                list.push(dq(p.fw[&(vd, false)], s_fw[1]));
                if int8 {
                    s_qc_attn.push(&mut list);
                }
                s.o.push(&mut list);
                push_ffn(
                    p, act, &s_ffn[li], s_qa, s_qd, s_silu, s_fw[0], s_fw[3], hidden, b.dff,
                    &mut list,
                );
                dispatches += list.len();
                submit(gpu, &ups, &list);
                submits += 1;
                list.clear();
            }
        }
        if nl > 0 {
            // the last block's FFN output joins the stream before the final norm
            list.push(Dispatch {
                pipe: add_pipe(gpu, p, hidden),
                dset: s_addres,
                groups: groups(hidden, LOCAL),
            });
        }
        list.push(dq(p.norm0, s_final));
        list.push(dq(p.fw[&(hidden, false)], s_fw[0]));
        if int8 {
            s_qa.push(&mut list);
        }
        s_head.push(&mut list);
        dispatches += list.len();
        submit(gpu, &no_uploads, &list);
        submits += 1;
        if profile {
            self.prof = prof;
        }
        self.submits_last_step = submits;
        self.dispatches_last_step = dispatches;
        Ok(read_f32(logits_ptr, b.vocab))
    }

    /// The device, for the per-projection controls that run beside the chain.
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// A named scratch buffer's current contents (after a step), when the chain was built under
    /// `BONSAI_DEVICE_DEBUG=1`: `x`, `res`, `dny`, `dnz`, `dno`, `dnb`, `dngv`, `o`, `g`, `u`,
    /// `gu`, `d`, `attn_out`.
    pub fn debug_read(&self, name: &str) -> Option<Vec<f32>> {
        let (p, n) = *self.dbg.get(name)?;
        Some(unsafe { std::slice::from_raw_parts(p.cast::<f32>(), n) }.to_vec())
    }

    /// Reset the recurrent and conv states and the K/V caches for a new sequence.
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
/// CPU forward's `rope_partial`; a `dims == 0` model rotates nothing.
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

/// The attention read on the host, the oracle's arithmetic (`forward.rs`): per-head QK norms,
/// RoPE at `pos`, the K/V appended to the block's cache, and per q-head a softmax over the causal
/// range with the grouped K/V head (`kvh = h / (nh/nkv)`).
#[allow(clippy::too_many_arguments)]
fn host_attention(
    kv: &mut HostKv,
    q: &mut [f32],
    k: &mut [f32],
    v: &[f32],
    qn: &[f32],
    kn: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    pos: usize,
    theta: f32,
    eps: f32,
    rope_dims: usize,
) -> Vec<f32> {
    if qn.len() == hd {
        for h in 0..nh {
            rms_span(q, h * hd, hd, qn, eps);
        }
    } else {
        rms_span(q, 0, nh * hd, qn, eps);
    }
    if kn.len() == hd {
        for h in 0..nkv {
            rms_span(k, h * hd, hd, kn, eps);
        }
    } else {
        rms_span(k, 0, nkv * hd, kn, eps);
    }
    rope(q, nh, hd, rope_dims, pos, theta);
    rope(k, nkv, hd, rope_dims, pos, theta);
    kv.k.extend_from_slice(k);
    kv.v.extend_from_slice(v);
    let scale = 1.0 / (hd as f64).sqrt();
    let group = nh / nkv;
    let mut out = vec![0f32; nh * hd];
    out.par_chunks_exact_mut(hd)
        .enumerate()
        .for_each(|(h, oh)| {
            let kvh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let n = pos + 1;
            let mut scores = vec![0f64; n];
            let mut mx = NEG_BIG;
            for (p, sc) in scores.iter_mut().enumerate() {
                let kp = &kv.k[(p * nkv + kvh) * hd..(p * nkv + kvh) * hd + hd];
                let s = (0..hd).map(|i| qh[i] as f64 * kp[i] as f64).sum::<f64>() * scale;
                *sc = s;
                mx = mx.max(s);
            }
            let ex: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
            let z: f64 = ex.iter().sum();
            for (p, &e) in ex.iter().enumerate() {
                let vp = &kv.v[(p * nkv + kvh) * hd..(p * nkv + kvh) * hd + hd];
                let a = (e / z) as f32;
                for i in 0..hd {
                    oh[i] += a * vp[i];
                }
            }
        });
    out
}
