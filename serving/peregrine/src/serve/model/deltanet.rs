//! **Gated DeltaNet — the linear-attention layer that is 48 of Qwen3.8-27B's 65 blocks.**
//!
//! This is the mechanism `results/qwen38-27b-target.md` names as the critical path, and the one
//! thing in that model fold had no analogue for. It is not attention: there is no KV cache and no
//! softmax. Each layer carries a FIXED-SIZE recurrent state — `[S, S]` per head — that every token
//! decays, corrects and reads. The state does not grow with context, which is why only the 16
//! full-attention layers need a KV tier at all.
//!
//! **Transcribed from the reference, not derived.** llama.cpp `ggml_compute_forward_gated_delta_net`
//! (`ggml/src/ggml-cpu/ops.cpp`) and `src/models/qwen35.cpp`. Two details are easy to get wrong by
//! reasoning about the maths instead of reading the code, and both are load-bearing:
//!
//! * the state is stored **TRANSPOSED** — `M[j][i] = S[i][j]` — so a row of `M` is a column of `S`
//!   and every inner loop is a contiguous dot;
//! * `q`/`k` have FEWER heads than `v` (16 vs 48 here) and the mapping is **modulo**
//!   (`iq1 = iv1 % neq1`), not divide. Head 17 reads q/k head 1, not head 5.
//!
//! The per-token recurrence, per head, exactly as the reference computes it:
//!
//! ```text
//!   M[j][i] *= exp(g)                        decay, one scalar per head
//!   d[j]     = (v[j] − dot(M[j], k)) · beta  the delta rule's correction
//!   M[j]    += d[j] · k                      rank-1 update
//!   o[j]     = dot(M[j], q) / sqrt(S)        readout
//! ```

use super::*;

/// One gated-delta-net layer's weights. Shapes for Qwen3.8-27B in brackets.
#[derive(Clone)]
pub struct DeltaNetW {
    /// `[n_embd, 2·key_dim + value_dim]` — the fused q/k/v the causal conv runs over. [5120, 10240]
    pub qkv: Proj,
    /// `[n_embd, value_dim]` — `z`, the output gate. [5120, 6144]
    pub z: Proj,
    /// depthwise causal conv, CHANNEL-MAJOR: `[conv_dim][d_conv]`, i.e. one channel's taps
    /// contiguous. That is HF's native `[conv_dim, 1, d_conv]` layout flattened.
    ///
    /// **Both sources already use this order** — but the shapes LOOK transposed and that is the
    /// trap. HF says `[conv_dim, 1, d_conv]`; the GGUF says `[4, 6144]`, which reads as "4 rows of
    /// 6144" and is not: ggml's `ne[0]` is the FASTEST-varying dimension, so it is 6144 groups of
    /// 4. Both are channel-major and neither loader transposes.
    ///
    /// Getting this wrong is silent. A transposed read is still a well-formed convolution, just
    /// over the wrong weights — finite, plausibly scaled, and visible only as a magnitude against
    /// the reference (measured 0.0121 where llama.cpp had 0.03228).
    pub conv1d: Vec<f32>,
    /// `[n_embd, n_v_heads]` → sigmoid → the delta rule's step size. [5120, 48]
    pub beta: Proj,
    /// `[n_embd, n_v_heads]` → +dt_bias → softplus → ·a → the log decay. [5120, 48]
    pub alpha: Proj,
    /// `[n_v_heads]` bias added before the softplus. [48]
    pub dt_bias: Vec<f32>,
    /// `[n_v_heads]`, already holding `−exp(A_log)`, so the forward only multiplies. [48]
    pub a: Vec<f32>,
    /// `[head_v_dim]` RMSNorm gain on the readout. [128]
    pub norm: Vec<f32>,
    /// `[value_dim, n_embd]` output projection. [6144, 5120]
    pub out: Proj,
}

/// The shape constants a delta-net layer needs. Read from the checkpoint, not assumed.
#[derive(Clone, Copy, Debug)]
pub struct DeltaNetCfg {
    /// `ssm.state_size` — head width for k and v alike. [128]
    pub head_dim: usize,
    /// `ssm.group_count` — q/k heads. [16]
    pub n_k_heads: usize,
    /// `ssm.time_step_rank` — v heads, and the number of independent states. [48]
    pub n_v_heads: usize,
    /// `ssm.conv_kernel`. [4]
    pub d_conv: usize,
    pub eps: f32,
}

impl DeltaNetCfg {
    pub fn key_dim(&self) -> usize {
        self.head_dim * self.n_k_heads
    }
    pub fn value_dim(&self) -> usize {
        self.head_dim * self.n_v_heads
    }
    /// The channel count the causal conv runs over: q, k and v together.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    /// Floats of recurrent state per layer — `n_v_heads · head_dim²`, and **constant in context**.
    /// At Qwen3.8-27B that is 48·128² = 786 432 per layer, 3.1 MB at f32, 151 MB over 48 layers.
    pub fn state_len(&self) -> usize {
        self.n_v_heads * self.head_dim * self.head_dim
    }
    /// Floats of conv history per layer: the `d_conv − 1` taps still in flight.
    pub fn conv_len(&self) -> usize {
        self.conv_dim() * (self.d_conv - 1)
    }
}

/// One layer's carried state. Both terms are FIXED SIZE — this is the whole reason a 3:1 hybrid
/// collapses the KV budget.
#[derive(Clone)]
pub struct DeltaNetState {
    /// `[n_v_heads][head_dim][head_dim]`, transposed: `M[h][j][i] = S[i][j]`.
    pub recur: Vec<f32>,
    /// `[conv_dim][d_conv − 1]`, oldest tap first.
    pub conv: Vec<f32>,
}

impl DeltaNetState {
    pub fn new(c: &DeltaNetCfg) -> DeltaNetState {
        DeltaNetState {
            recur: vec![0f32; c.state_len()],
            conv: vec![0f32; c.conv_len()],
        }
    }
}

/// L2 normalise each head in place: `x / sqrt(Σx² + eps)`. NOT an RMS norm — the reference calls
/// `ggml_l2_norm`, which has no `1/n` and no learned gain.
fn l2_norm_heads(x: &mut [f64], heads: usize, hd: usize, eps: f32) {
    for h in 0..heads {
        let s = &mut x[h * hd..(h + 1) * hd];
        let ss: f64 = s.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss + eps as f64).sqrt();
        for v in s.iter_mut() {
            *v *= inv;
        }
    }
}

/// **One decode step through a gated-delta-net layer.** `x` is the normed hidden; the return is the
/// residual delta. `st` is advanced in place — this layer IS its state.
pub fn deltanet_step(
    c: &DeltaNetCfg,
    w: &DeltaNetW,
    x: &[f64],
    st: &mut DeltaNetState,
) -> Vec<f64> {
    // ── projections ──
    let qkv = cpu_matvec(&w.qkv, x); // [conv_dim]
    let z = cpu_matvec(&w.z, x); // [value_dim]
    let beta_raw = cpu_matvec(&w.beta, x);
    let alpha = cpu_matvec(&w.alpha, x);

    let o = deltanet_core(c, w, &qkv, &z, &beta_raw, &alpha, st);
    cpu_matvec(&w.out, &o)
}

/// **Everything between the projections and the output projection** — conv, the delta rule, the
/// gated norm — with the four projected vectors supplied rather than computed.
///
/// This is the seam the GPU chain is gated across (`deltanet_gpu_layer`): the projections are
/// ordinary chart gemvs that three other paths already exercise, and the recurrence is not. Feeding
/// both arms the SAME `qkv`/`z`/`beta_raw`/`alpha` removes the gemv's own quantisation error from
/// the comparison, so a discrepancy in the result can only have come from the four kernels under
/// test. Returns `o` — the gated readout, before `w.out`.
pub fn deltanet_core(
    c: &DeltaNetCfg,
    w: &DeltaNetW,
    qkv: &[f64],
    z: &[f64],
    beta_raw: &[f64],
    alpha: &[f64],
    st: &mut DeltaNetState,
) -> Vec<f64> {
    let (hd, hk, hv) = (c.head_dim, c.n_k_heads, c.n_v_heads);
    let (kd, vd, cd) = (c.key_dim(), c.value_dim(), c.conv_dim());

    let beta: Vec<f64> = beta_raw.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();

    // g = softplus(alpha + dt_bias) · a, and `a` already carries −exp(A_log)
    let g: Vec<f64> = (0..hv)
        .map(|h| {
            let t = alpha[h] + w.dt_bias[h] as f64;
            // softplus, in the numerically stable form the large-|t| tail needs
            let sp = if t > 20.0 { t } else { (1.0 + t.exp()).ln() };
            sp * w.a[h] as f64
        })
        .collect();

    // ── causal depthwise conv over the fused qkv, then SiLU ──
    // window per channel is [conv_state ... , this token]; the state then shifts by one.
    let taps = c.d_conv - 1;
    let mut y = vec![0f64; cd];
    for ch in 0..cd {
        let mut acc = 0f64;
        let kb = ch * c.d_conv; // channel-major: this channel's taps are contiguous
        for r in 0..taps {
            acc += w.conv1d[kb + r] as f64 * st.conv[ch * taps + r] as f64;
        }
        acc += w.conv1d[kb + taps] as f64 * qkv[ch];
        // SiLU
        y[ch] = acc / (1.0 + (-acc).exp());
        // advance the history: drop the oldest tap, append this token's pre-conv value
        for r in 0..taps.saturating_sub(1) {
            st.conv[ch * taps + r] = st.conv[ch * taps + r + 1];
        }
        if taps > 0 {
            st.conv[ch * taps + taps - 1] = qkv[ch] as f32;
        }
    }

    let mut q: Vec<f64> = y[..kd].to_vec();
    let mut k: Vec<f64> = y[kd..2 * kd].to_vec();
    let v: &[f64] = &y[2 * kd..2 * kd + vd];
    l2_norm_heads(&mut q, hk, hd, c.eps);
    l2_norm_heads(&mut k, hk, hd, c.eps);

    // ── the delta rule, per v-head ──
    let scale = 1.0 / (hd as f64).sqrt();
    let mut o = vec![0f64; vd];
    let mut delta = vec![0f64; hd];
    for h in 0..hv {
        // q/k heads are FEWER than v heads and the map is MODULO (reference: iq1 = iv1 % neq1)
        let kh = h % hk;
        let (qh, kkh) = (&q[kh * hd..(kh + 1) * hd], &k[kh * hd..(kh + 1) * hd]);
        let vh = &v[h * hd..(h + 1) * hd];
        let m = &mut st.recur[h * hd * hd..(h + 1) * hd * hd];

        let decay = g[h].exp() as f32;
        for e in m.iter_mut() {
            *e *= decay;
        }
        for j in 0..hd {
            let row = &m[j * hd..(j + 1) * hd];
            let dot: f64 = row.iter().zip(kkh).map(|(a, b)| *a as f64 * b).sum();
            delta[j] = (vh[j] - dot) * beta[h];
        }
        for j in 0..hd {
            let dj = delta[j];
            let row = &mut m[j * hd..(j + 1) * hd];
            for (e, kv) in row.iter_mut().zip(kkh) {
                *e += (dj * kv) as f32;
            }
        }
        for j in 0..hd {
            let row = &m[j * hd..(j + 1) * hd];
            let dot: f64 = row.iter().zip(qh).map(|(a, b)| *a as f64 * b).sum();
            o[h * hd + j] = dot * scale;
        }
    }

    // ── gated norm: RMSNorm(o, w.norm) · silu(z), per head ──
    for h in 0..hv {
        let s = &mut o[h * hd..(h + 1) * hd];
        let ss: f64 = s.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / hd as f64 + c.eps as f64).sqrt();
        for (j, e) in s.iter_mut().enumerate() {
            let zj = z[h * hd + j];
            *e = *e * inv * w.norm[j] as f64 * (zj / (1.0 + (-zj).exp()));
        }
    }

    o
}
