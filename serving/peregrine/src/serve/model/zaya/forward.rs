//! The ZAYA1 forward on the host, over a projection executor.
//!
//! One graph, two executors: [`CpuExec`] serves every chart through the existing row kernels
//! (`cpu_matvec_f32` / `cpu_matmat_f32`), and — feature `gpu` — [`super::gpu::ZayaGpu`] serves the
//! same charts on the device. The architecture code below never sees which; it asks for `y = W·x`
//! or its batched form and does the rest in f32 on the host.
//!
//! The cache a decode step carries, per layer: the K/V rows of every position (K post-rope; V =
//! current value head | previous position's delayed projection), the last two raw `q|k` frames
//! (the CCA conv's receptive field), and the last delayed projection. Across layers inside one
//! forward: the per-position router hidden state.
//!
//! Semantics, all transcribed from `transformers` 5.15.0's `models/zaya` and its imports:
//!
//! * stream: `h = (embed + in_bias) · in_scale`, f32 throughout.
//! * attention: `s = [q_proj | k_proj](x)`; the 2-tap depthwise then 2-tap grouped causal conv
//!   over `s` (fused here as `A·d_prev + B·d_new` per head block, exact algebra); residual
//!   `qr[h] = (q[h] + k[h // rep]) / 2`, `kr[g] = mean_j qr[g·rep + j]`; `q = conv + qr`,
//!   `k = conv + kr`; L2 norm to `sqrt(hd)` per head, `k *= temp[g]`; partial rotary on the
//!   first `rope_dims` (rotate-half, θ from the config); GQA; softmax attention at
//!   `hd^-0.5`; `o_proj`.
//! * block: `h = (attn + hs_bias)·hs_scale + (h + res_bias)·res_scale`, RMSNorm, router, experts,
//!   the second residual scale.
//! * router: `r = down(x) + b (+ r_prev · scale on every layer after the first)`, RMSNorm,
//!   `gelu(fc1)`, `gelu(fc2)`, `out_proj → classes`; `sel = argmax(softmax + balancing)`;
//!   the last class is the no-compute skip (output 0); otherwise `softmax[sel] · expert_sel(x)`
//!   with SwiGLU, gate first.
//! * head: RMSNorm, logits = the tied embedding rows · `h`.

use apeiron::map::hashtrinity::par::{Pool, SendPtr};

use super::super::{cpu_matmat_f32, cpu_matvec_f32};
use super::{Mat, ZayaConfig, ZayaLayer, ZayaWeights};

/// `torch.finfo(bfloat16).eps` — the reference's `clamp_min` on the q/k norms (the tensors are
/// bf16 there); it only matters for an all-zero head.
pub const QK_NORM_EPS: f32 = 7.8125e-3;

// ── the projection seam ─────────────────────────────────────────────────────────────────────────

/// Where `y = W·x` runs. One implementation per backend; the graph is written once against it.
pub trait Projections {
    /// `W·x` for one activation.
    fn gemv(&mut self, w: &ZayaWeights, mat: Mat, x: &[f32]) -> Vec<f32>;
    /// `W·x_i` for every `x_i`, as `out[i]` (a batch shares every row load).
    fn gemm(&mut self, w: &ZayaWeights, mat: Mat, xs: &[&[f32]]) -> Vec<Vec<f32>>;
    fn name(&self) -> &'static str;
    /// host↔device round trips so far (0 on the CPU).
    fn round_trips(&self) -> u64 {
        0
    }
}

/// The CPU executor: the existing row kernels over the `Proj` CPU face.
pub struct CpuExec;

impl Projections for CpuExec {
    fn gemv(&mut self, w: &ZayaWeights, mat: Mat, x: &[f32]) -> Vec<f32> {
        let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        cpu_matvec_f32(w.proj(mat), &xd)
    }
    fn gemm(&mut self, w: &ZayaWeights, mat: Mat, xs: &[&[f32]]) -> Vec<Vec<f32>> {
        if xs.len() == 1 {
            return vec![self.gemv(w, mat, xs[0])];
        }
        let xd: Vec<Vec<f64>> = xs
            .iter()
            .map(|r| r.iter().map(|&v| v as f64).collect())
            .collect();
        let refs: Vec<&[f64]> = xd.iter().map(|v| v.as_slice()).collect();
        cpu_matmat_f32(w.proj(mat), &refs)
    }
    fn name(&self) -> &'static str {
        "cpu (apeiron chart_native row kernels over the Q4 row chart)"
    }
}

// ── numerics ────────────────────────────────────────────────────────────────────────────────────

/// An 8-lane dot product — independent accumulators, so the compiler keeps it as FMA on AVX2 and
/// the association is fixed (the same sum everywhere the forward uses it).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut acc = [0f32; 8];
    let mut i = 0;
    while i + 8 <= n {
        for j in 0..8 {
            acc[j] += a[i + j] * b[i + j];
        }
        i += 8;
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

/// RMSNorm (`Qwen3MoeRMSNorm`): `g · x · rsqrt(mean(x²) + eps)`.
#[inline]
pub fn rmsnorm(x: &[f32], g: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut acc = [0f64; 4];
    for (i, &v) in x.iter().enumerate() {
        acc[i % 4] += (v * v) as f64;
    }
    let var = ((acc[0] + acc[1]) + (acc[2] + acc[3])) / n as f64;
    let inv = (var + eps as f64).recip().sqrt() as f32;
    for ((o, &v), &gv) in out.iter_mut().zip(x).zip(g) {
        *o = v * inv * gv;
    }
}

/// RMSNorm over every `g.len()`-wide row of `h`.
pub fn rmsnorm_rows(h: &[f32], g: &[f32], eps: f32, out: &mut [f32]) {
    let n = g.len();
    assert_eq!(h.len() % n, 0, "rows not a multiple of the norm width");
    for (o, x) in out.chunks_mut(n).zip(h.chunks_exact(n)) {
        rmsnorm(x, g, eps, o);
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `erf` in f64: the Maclaurin series below 3, Legendre's continued fraction for `erfc` above.
pub fn erf(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 3.0 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = x;
        let mut n = 0f64;
        loop {
            n += 1.0;
            term *= 2.0 * x2 / (2.0 * n + 1.0);
            sum += term;
            if term.abs() <= 1e-17 * sum.abs() || n > 200.0 {
                break;
            }
        }
        2.0 / std::f64::consts::PI.sqrt() * (-x2).exp() * sum
    } else {
        let mut t = ax;
        for nn in (1..=80).rev() {
            t = ax + (nn as f64) * 0.5 / t;
        }
        let erfc = (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * t);
        if x > 0.0 {
            1.0 - erfc
        } else {
            erfc - 1.0
        }
    }
}

/// The exact (erf) GELU of `nn.GELU()`.
#[inline]
pub fn gelu(x: f32) -> f32 {
    (0.5 * x as f64 * (1.0 + erf(x as f64 * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// In-place softmax (f32, max-shifted).
pub fn softmax_inplace(s: &mut [f32]) {
    let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in s.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    for v in s.iter_mut() {
        *v /= sum;
    }
}

/// `f(i)` for every `i in 0..n` on the persistent pool, blocking until all return. `f` writes
/// through raw pointers it captured (disjoint slots) — the pool's own discipline.
pub fn par_for(n: usize, f: impl Fn(usize) + Sync) {
    if n == 0 {
        return;
    }
    Pool::global().dispatch(n, f);
}

// ── the cache ────────────────────────────────────────────────────────────────────────────────────

/// The decode/prefill cache: per layer the K/V rows and the conv/recurrent state, plus the rope
/// tables up to `cap` positions.
pub struct ZayaCache {
    pub cap: usize,
    /// positions filled so far.
    pub len: usize,
    /// `[layer][cap · nkv·hd]`, row `t` = K of position `t`.
    pub k: Vec<Vec<f32>>,
    /// `[layer][cap · nkv·hd]`, row `t` = `[value_current | value_delayed]` of position `t`.
    pub v: Vec<Vec<f32>>,
    /// `[layer][conv_ch]`: the raw `q|k` frame of the last position (`s[t-1]`).
    pub s1: Vec<Vec<f32>>,
    /// `[layer][conv_ch]`: the frame before that (`s[t-2]`).
    pub s2: Vec<Vec<f32>>,
    /// `[layer][nkv·hd/2]`: the last position's delayed projection.
    pub vdel: Vec<Vec<f32>>,
    /// `[cap][rope_dims/2]`.
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl ZayaCache {
    pub fn new(cfg: &ZayaConfig, cap: usize) -> ZayaCache {
        let kv = cap * cfg.nkv * cfg.hd;
        let half = cfg.rope_dims / 2;
        let mut cos = vec![0f32; cap * half];
        let mut sin = vec![0f32; cap * half];
        for p in 0..cap {
            for j in 0..half {
                let f = cfg
                    .rope_theta
                    .powf(-(2.0 * j as f64) / cfg.rope_dims as f64);
                let a = p as f64 * f;
                cos[p * half + j] = a.cos() as f32;
                sin[p * half + j] = a.sin() as f32;
            }
        }
        ZayaCache {
            cap,
            len: 0,
            k: vec![vec![0f32; kv]; cfg.layers],
            v: vec![vec![0f32; kv]; cfg.layers],
            s1: vec![vec![0f32; cfg.conv_ch()]; cfg.layers],
            s2: vec![vec![0f32; cfg.conv_ch()]; cfg.layers],
            vdel: vec![vec![0f32; cfg.nkv * cfg.hd / 2]; cfg.layers],
            cos,
            sin,
        }
    }

    /// Forget every position (the state vectors too) and start at position 0.
    pub fn reset(&mut self) {
        self.len = 0;
        for l in 0..self.k.len() {
            self.k[l].fill(0.0);
            self.v[l].fill(0.0);
            self.s1[l].fill(0.0);
            self.s2[l].fill(0.0);
            self.vdel[l].fill(0.0);
        }
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        let per = |v: &Vec<Vec<f32>>| v.iter().map(|r| r.len() * 4).sum::<usize>();
        per(&self.k)
            + per(&self.v)
            + per(&self.s1)
            + per(&self.s2)
            + per(&self.vdel)
            + (self.cos.len() + self.sin.len()) * 4
    }
}

// ── the attention block (host) ──────────────────────────────────────────────────────────────────

#[inline]
fn rope_head(v: &mut [f32], _hd: usize, p: usize, cos: &[f32], sin: &[f32], rope_dims: usize) {
    let half = rope_dims / 2;
    for j in 0..half {
        let (c, s) = (cos[p * half + j], sin[p * half + j]);
        let (x0, x1) = (v[j], v[j + half]);
        v[j] = x0 * c - x1 * s;
        v[j + half] = x0 * s + x1 * c;
    }
}

#[allow(clippy::too_many_arguments)]
fn attend(
    ck: &[f32],
    cv: &[f32],
    stride: usize,
    upto: usize,
    g: usize,
    hd: usize,
    qh: &[f32],
    scale: f32,
    out: &mut [f32],
) {
    let mut scores: Vec<f32> = Vec::with_capacity(upto);
    let mut mx = f32::NEG_INFINITY;
    for t in 0..upto {
        let s = dot(qh, &ck[t * stride + g * hd..t * stride + g * hd + hd]) * scale;
        if s > mx {
            mx = s;
        }
        scores.push(s);
    }
    let mut sum = 0f32;
    for s in scores.iter_mut() {
        *s = (*s - mx).exp();
        sum += *s;
    }
    let inv = 1.0 / sum;
    out.fill(0.0);
    for (t, &p) in scores.iter().enumerate() {
        let p = p * inv;
        let v = &cv[t * stride + g * hd..t * stride + g * hd + hd];
        for (o, &vv) in out.iter_mut().zip(v) {
            *o += p * vv;
        }
    }
}

/// The CCA projection, q/k norm, rope, K/V store and attention for positions `pos0..pos0+n` of
/// layer `l`, reading the fused projection's output in `raw` (row `i` = `[q | k | vc | vd]`).
#[allow(clippy::too_many_arguments)]
fn attention_block(
    lw: &ZayaLayer,
    cfg: &ZayaConfig,
    c: &mut ZayaCache,
    raw: &[f32],
    l: usize,
    pos0: usize,
    n: usize,
    q: &mut [f32],
    attn: &mut [f32],
    scratch: &mut Scratch,
) {
    let (nh, nkv, hd) = (cfg.nh, cfg.nkv, cfg.hd);
    let rep = nh / nkv;
    let q_rows = nh * hd;
    let kv_rows = nkv * hd;
    let vh = kv_rows / 2;
    let cc = cfg.conv_ch();
    let groups = nh + nkv;
    let qr = cfg.qkvd_rows();
    let stride = kv_rows;
    let (s1, s2, vdel) = (c.s1[l].clone(), c.s2[l].clone(), c.vdel[l].clone());

    // ── the depthwise 2-tap: the two frames the grouped conv dots ──────────────────────────────
    let (dprev, dnew, conv) = (
        &mut scratch.dprev[..n * cc],
        &mut scratch.dnew[..n * cc],
        &mut scratch.conv[..n * cc],
    );
    for i in 0..n {
        let s_i = &raw[i * qr..i * qr + cc];
        let sp1: &[f32] = if i >= 1 {
            &raw[(i - 1) * qr..(i - 1) * qr + cc]
        } else {
            &s1
        };
        let sp2: &[f32] = if i >= 2 {
            &raw[(i - 2) * qr..(i - 2) * qr + cc]
        } else if i == 1 {
            &s1
        } else {
            &s2
        };
        for ch in 0..cc {
            let (w0, w1, b) = (lw.conv_dw[ch * 2], lw.conv_dw[ch * 2 + 1], lw.conv_dw_b[ch]);
            dprev[i * cc + ch] = w0 * sp2[ch] + w1 * sp1[ch] + b;
            dnew[i * cc + ch] = w0 * sp1[ch] + w1 * s_i[ch] + b;
        }
    }
    // ── the grouped 2-tap, one task per (position, head block) ─────────────────────────────────
    let cp = SendPtr(conv.as_mut_ptr());
    let gg = &lw.conv_g;
    let gb = &lw.conv_g_b;
    par_for(n * groups, |t| {
        let (i, b) = (t / groups, t % groups);
        let dp = &dprev[i * cc + b * hd..i * cc + b * hd + hd];
        let dn = &dnew[i * cc + b * hd..i * cc + b * hd + hd];
        let out = unsafe { std::slice::from_raw_parts_mut(cp.add(i * cc + b * hd), hd) };
        for (j, o) in out.iter_mut().enumerate() {
            let cch = b * hd + j;
            let row = &gg[cch * 2 * hd..cch * 2 * hd + 2 * hd];
            *o = dot(&row[..hd], dp) + dot(&row[hd..], dn) + gb[cch];
        }
    });

    let k = &mut scratch.k[..n * kv_rows];
    let norm_scale = (hd as f32).sqrt();
    let (cos, sin) = (&c.cos, &c.sin);
    for i in 0..n {
        let p = pos0 + i;
        let s_i = &raw[i * qr..i * qr + cc];
        let q_raw = &s_i[..q_rows];
        let k_raw = &s_i[q_rows..cc];
        let qi = &mut q[i * q_rows..(i + 1) * q_rows];
        // residual q/k
        for h in 0..nh {
            let g = h / rep;
            for d in 0..hd {
                qi[h * hd + d] = 0.5 * (q_raw[h * hd + d] + k_raw[g * hd + d]);
            }
        }
        for g in 0..nkv {
            for d in 0..hd {
                let mut s = 0f32;
                for j in 0..rep {
                    s += qi[(g * rep + j) * hd + d];
                }
                k[i * kv_rows + g * hd + d] = s / rep as f32 + conv[i * cc + q_rows + g * hd + d];
            }
        }
        for h in 0..nh {
            for d in 0..hd {
                qi[h * hd + d] += conv[i * cc + h * hd + d];
            }
        }
        // qk norm
        for h in 0..nh {
            let v = &mut qi[h * hd..h * hd + hd];
            let nrm = dot(v, v).sqrt();
            let f = norm_scale / nrm.max(QK_NORM_EPS);
            for x in v.iter_mut() {
                *x *= f;
            }
        }
        for g in 0..nkv {
            let v = &mut k[i * kv_rows + g * hd..i * kv_rows + g * hd + hd];
            let nrm = dot(v, v).sqrt();
            let f = norm_scale / nrm.max(QK_NORM_EPS) * lw.qk_temp[g];
            for x in v.iter_mut() {
                *x *= f;
            }
        }
        // rope
        for h in 0..nh {
            rope_head(
                &mut q[i * q_rows + h * hd..i * q_rows + h * hd + hd],
                hd,
                p,
                cos,
                sin,
                cfg.rope_dims,
            );
        }
        for g in 0..nkv {
            rope_head(
                &mut k[i * kv_rows + g * hd..i * kv_rows + g * hd + hd],
                hd,
                p,
                cos,
                sin,
                cfg.rope_dims,
            );
        }
        // K / V store: value head 0 = current, head 1 = the previous position's delayed projection
        c.k[l][p * stride..(p + 1) * stride].copy_from_slice(&k[i * kv_rows..(i + 1) * kv_rows]);
        let cv = &mut c.v[l][p * stride..(p + 1) * stride];
        cv[..vh].copy_from_slice(&raw[i * qr + q_rows + kv_rows..i * qr + q_rows + kv_rows + vh]);
        if i >= 1 {
            cv[vh..].copy_from_slice(
                &raw[(i - 1) * qr + q_rows + kv_rows + vh
                    ..(i - 1) * qr + q_rows + kv_rows + 2 * vh],
            );
        } else {
            cv[vh..].copy_from_slice(&vdel);
        }
    }
    // ── attention, one task per (position, head) ──────────────────────────────────────────────
    let scale = 1.0 / (hd as f32).sqrt();
    let ap = SendPtr(attn.as_mut_ptr());
    let (ck, cvd) = (&c.k[l], &c.v[l]);
    par_for(n * nh, |t| {
        let (i, h) = (t / nh, t % nh);
        let g = h / rep;
        let upto = pos0 + i + 1;
        let out = unsafe { std::slice::from_raw_parts_mut(ap.add(i * q_rows + h * hd), hd) };
        attend(
            ck,
            cvd,
            stride,
            upto,
            g,
            hd,
            &q[i * q_rows + h * hd..i * q_rows + h * hd + hd],
            scale,
            out,
        );
    });
    // ── the recurrent state for the next chunk ────────────────────────────────────────────────
    if n >= 2 {
        c.s2[l].copy_from_slice(&raw[(n - 2) * qr..(n - 2) * qr + cc]);
    } else {
        c.s2[l].copy_from_slice(&s1);
    }
    c.s1[l].copy_from_slice(&raw[(n - 1) * qr..(n - 1) * qr + cc]);
    c.vdel[l].copy_from_slice(
        &raw[(n - 1) * qr + q_rows + kv_rows + vh..(n - 1) * qr + q_rows + kv_rows + 2 * vh],
    );
    c.len = pos0 + n;
}

/// Per-forward scratch, allocated once per chunk by the caller (not per layer).
pub struct Scratch {
    dprev: Vec<f32>,
    dnew: Vec<f32>,
    conv: Vec<f32>,
    k: Vec<f32>,
}

impl Scratch {
    fn new(cfg: &ZayaConfig, n: usize) -> Scratch {
        Scratch {
            dprev: vec![0f32; n * cfg.conv_ch()],
            dnew: vec![0f32; n * cfg.conv_ch()],
            conv: vec![0f32; n * cfg.conv_ch()],
            k: vec![0f32; n * cfg.nkv * cfg.hd],
        }
    }
}

// ── the router ───────────────────────────────────────────────────────────────────────────────────

/// `r` (the router down-projection, bias and EDA state already folded in) → `(selected class,
/// its softmax probability)`; the skip class comes back as `experts` with probability 0.
pub fn router_route(lw: &ZayaLayer, cfg: &ZayaConfig, r: &[f32]) -> (usize, f32) {
    let rh = cfg.router_hidden;
    let mut z = vec![0f32; rh];
    rmsnorm(r, &lw.router_norm, cfg.eps, &mut z);
    let mut a = vec![0f32; rh];
    for (ai, (row, &bias)) in a.iter_mut().zip(lw.fc1.chunks_exact(rh).zip(&lw.fc1_b)) {
        *ai = gelu(dot(row, &z) + bias);
    }
    let mut b = vec![0f32; rh];
    for (bi, (row, &bias)) in b.iter_mut().zip(lw.fc2.chunks_exact(rh).zip(&lw.fc2_b)) {
        *bi = gelu(dot(row, &a) + bias);
    }
    let classes = cfg.router_classes();
    let mut logits: Vec<f32> = lw
        .out_proj
        .chunks_exact(rh)
        .map(|row| dot(row, &b))
        .collect();
    debug_assert_eq!(logits.len(), classes, "out_proj rows vs router classes");
    softmax_inplace(&mut logits);
    let mut sel = 0usize;
    let mut best = f32::NEG_INFINITY;
    for (i, (&lg, &bias)) in logits.iter().zip(&lw.balancing_biases).enumerate() {
        let v = lg + bias;
        if v > best {
            best = v;
            sel = i;
        }
    }
    if sel == cfg.experts {
        (cfg.experts, 0.0)
    } else {
        (sel, logits[sel])
    }
}

// ── the forward ──────────────────────────────────────────────────────────────────────────────────

/// Run `toks` at positions `cache.len()…` through the model and return the final-norm hidden
/// state of the LAST position (the lm head is applied by the caller).
pub fn forward(
    w: &ZayaWeights,
    ex: &mut dyn Projections,
    c: &mut ZayaCache,
    toks: &[usize],
) -> Vec<f32> {
    forward_with_hook(w, ex, c, toks, None)
}

/// A per-stage hook for [`forward_with_hook`]: `hook(stage, residual_stream)`.
pub type LayerHook<'a> = Option<&'a mut dyn FnMut(usize, &[f32])>;

/// [`forward`] with a per-stage hook: `hook(0, h)` after the embeddings, `hook(l + 1, h)`
/// after decoder layer `l` — `h` being the whole residual stream of the chunk. The device/CPU
/// differential reads it to name the layer where two backends part.
pub fn forward_with_hook(
    w: &ZayaWeights,
    ex: &mut dyn Projections,
    c: &mut ZayaCache,
    toks: &[usize],
    mut hook: LayerHook<'_>,
) -> Vec<f32> {
    let cfg = &w.cfg;
    let n = toks.len();
    let pos0 = c.len;
    assert!(n > 0, "forward: empty chunk");
    assert!(
        pos0 + n <= c.cap,
        "forward: {} + {} positions past the cache cap {}",
        pos0,
        n,
        c.cap
    );
    let (hidden, nh, hd) = (cfg.hidden, cfg.nh, cfg.hd);
    let q_rows = nh * hd;
    let qr = cfg.qkvd_rows();
    let rh = cfg.router_hidden;
    let dff = cfg.moe_dff;

    let mut scratch = Scratch::new(cfg, n);
    // ── embeddings ──────────────────────────────────────────────────────────────────────────────
    let mut h = vec![0f32; n * hidden];
    {
        let mut row = vec![0f32; hidden];
        for (i, &t) in toks.iter().enumerate() {
            w.embed_row(t, &mut row);
            let dst = &mut h[i * hidden..(i + 1) * hidden];
            for cidx in 0..hidden {
                dst[cidx] = (row[cidx] + w.in_bias[cidx]) * w.in_scale[cidx];
            }
        }
    }
    let mut x = vec![0f32; n * hidden];
    let mut raw = vec![0f32; n * qr];
    let mut q = vec![0f32; n * q_rows];
    let mut attn = vec![0f32; n * q_rows];
    let mut x2 = vec![0f32; n * hidden];
    let mut r = vec![0f32; n * rh];
    let mut mlp = vec![0f32; n * hidden];
    let mut rstate: Option<Vec<f32>> = None;
    let mut by_e: Vec<Vec<usize>> = vec![Vec::new(); cfg.experts];
    if let Some(hk) = hook.as_deref_mut() {
        hk(0, &h);
    }

    for (l, lw) in w.layers.iter().enumerate() {
        rmsnorm_rows(&h, &lw.ln1, cfg.eps, &mut x);
        let rows: Vec<&[f32]> = (0..n).map(|i| &x[i * hidden..(i + 1) * hidden]).collect();
        let raw_rows = ex.gemm(w, Mat::Qkvd(l), &rows);
        for i in 0..n {
            raw[i * qr..(i + 1) * qr].copy_from_slice(&raw_rows[i]);
        }
        attention_block(
            lw,
            cfg,
            c,
            &raw,
            l,
            pos0,
            n,
            &mut q,
            &mut attn,
            &mut scratch,
        );
        let arows: Vec<&[f32]> = (0..n)
            .map(|i| &attn[i * q_rows..(i + 1) * q_rows])
            .collect();
        let att = ex.gemm(w, Mat::O(l), &arows);
        for i in 0..n {
            lw.rs_attn.apply(
                &att[i],
                &h[i * hidden..(i + 1) * hidden],
                &mut x2[i * hidden..(i + 1) * hidden],
            );
        }
        for (dst, src) in h.chunks_exact_mut(hidden).zip(x2.chunks_exact(hidden)) {
            dst.copy_from_slice(src);
        }
        rmsnorm_rows(&h, &lw.ln2, cfg.eps, &mut x2);
        // ── the router ───────────────────────────────────────────────────────────────────────────
        let xrows: Vec<&[f32]> = (0..n).map(|i| &x2[i * hidden..(i + 1) * hidden]).collect();
        let rd = ex.gemm(w, Mat::RouterDown(l), &xrows);
        let mut sel = vec![0usize; n];
        let mut prob = vec![0f32; n];
        for i in 0..n {
            let ri = &mut r[i * rh..(i + 1) * rh];
            ri.copy_from_slice(&rd[i]);
            for (v, &bias) in ri.iter_mut().zip(&lw.router_down_b) {
                *v += bias;
            }
            if let (Some(s), Some(sc)) = (rstate.as_ref(), lw.router_states_scale.as_ref()) {
                let sp = &s[i * rh..(i + 1) * rh];
                for (v, (&sv, &scv)) in ri.iter_mut().zip(sp.iter().zip(sc)) {
                    *v += sv * scv;
                }
            }
            let (s, p) = router_route(lw, cfg, ri);
            sel[i] = s;
            prob[i] = p;
        }
        rstate = Some(r.clone());
        // ── the experts, grouped by expert ──────────────────────────────────────────────────────
        mlp.fill(0.0);
        for b in by_e.iter_mut() {
            b.clear();
        }
        for i in 0..n {
            if sel[i] < cfg.experts {
                by_e[sel[i]].push(i);
            }
        }
        for (e, idx) in by_e.iter().enumerate() {
            if idx.is_empty() {
                continue;
            }
            let xs: Vec<&[f32]> = idx
                .iter()
                .map(|&i| &x2[i * hidden..(i + 1) * hidden])
                .collect();
            let gu = ex.gemm(w, Mat::ExpertGu(l, e), &xs);
            let mut act = vec![0f32; idx.len() * dff];
            for (j, row) in gu.iter().enumerate() {
                for d in 0..dff {
                    act[j * dff + d] = silu(row[d]) * row[dff + d];
                }
            }
            let arows: Vec<&[f32]> = act.chunks_exact(dff).collect();
            let dn = ex.gemm(w, Mat::ExpertDown(l, e), &arows);
            for (j, &i) in idx.iter().enumerate() {
                let p = prob[i];
                let dst = &mut mlp[i * hidden..(i + 1) * hidden];
                for cidx in 0..hidden {
                    dst[cidx] += p * dn[j][cidx];
                }
            }
        }
        for i in 0..n {
            lw.rs_mlp.apply(
                &mlp[i * hidden..(i + 1) * hidden],
                &h[i * hidden..(i + 1) * hidden],
                &mut x2[i * hidden..(i + 1) * hidden],
            );
        }
        for (dst, src) in h.chunks_exact_mut(hidden).zip(x2.chunks_exact(hidden)) {
            dst.copy_from_slice(src);
        }
        if let Some(hk) = hook.as_deref_mut() {
            hk(l + 1, &h);
        }
    }
    let mut hn = vec![0f32; hidden];
    rmsnorm(
        &h[(n - 1) * hidden..n * hidden],
        &w.final_norm,
        cfg.eps,
        &mut hn,
    );
    hn
}

/// The logits of one final-norm hidden state: the tied embedding rows · `hn`.
pub fn logits(w: &ZayaWeights, ex: &mut dyn Projections, hn: &[f32]) -> Vec<f32> {
    ex.gemm(w, Mat::Embed, &[hn]).remove(0)
}

/// Greedy argmax (lowest index on a tie).
pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}
