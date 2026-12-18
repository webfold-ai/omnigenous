//! **The two-backends row** (Orca item 579; the owner's addendum on item 598): ONE attention read —
//! every query head of one layer over the int8 K / f16 V planes at one position — computed by the
//! basis's two backends and compared against an f64 reference of the same read over the same bytes.
//!
//! * **Backend V (Vulkan, the RTX 3060):** the served chain's own `flash_partial` + `flash_combine`
//!   (apeiron `gpu::nn::attn::sparse`, SPIR-V). The query is int8-quantised per head
//!   (`sq = max|q|/127`, codes `round-half-away(v/sq)` clamped ±127 — `Kb::int8_code`), the score
//!   is the EXACT integer dot of those codes against the K codes, scaled `((scale·sq)·sk[s])·dot`
//!   in f32; a split-K online softmax in f32 with GLSL `exp`; the V mix in f32.
//! * **Backend C (the CPU fastrow):** apeiron's own CPU attention read — `engine::KvState` in its
//!   binary32 carrier, read through `KvState::attn_head_f32`, which runs the basis's attention core
//!   `f32_core::attn_core_f32_strided` (the AVX2+FMA body, bit-identical to its scalar twin by the
//!   basis's own test) — over the SAME planes read back from the card: the same int8 query codes
//!   as f32 (`code·sq`), the K codes as f32 with their row scale (`code·sk`), V widened from f16
//!   (exact). The cache's interface is Q32.32 rows (rounded once on the way in at `2^-32`, once on
//!   the way out), its score is an f32 FMA dot over `hd` terms, its softmax the basis's polynomial
//!   `exp_f32` (relative error < 2e-7, stated in `engine/mixer/f32_carrier.rs`), its scale the
//!   basis's `fixed_rsqrt(head_dim)`.
//!
//! The two backends see identical inputs; what differs is the arithmetic. [`compare`] measures the
//! deviation of each backend from the f64 reference of the read and of one backend from the other,
//! and states the bound: the f32 score rounding envelope `γ·D_s` (`D_s = scale·sq·sk[s]·Σ_i
//! |q_i·k_{s,i}|`), the two exponentials' relative error, and the accumulation length `n ≤ 2,051`
//! kept positions — folded into one number per output element, so a row can say "within the bound"
//! or cannot. The device's output is never re-derived here: it is copied out of the recorded
//! segment ([`AttentionCapture`]).
//!
//! No kernel is written in this crate: the device read is apeiron's, the CPU read is apeiron's,
//! and the f64 reference is an instrument (the same role `probe.rs` plays for the CPU path).

use apeiron::engine::{AttnError, KvState};

const Q32: f64 = 4294967296.0; // 2^32
const Q32_STEP: f64 = 1.0 / 4294967296.0;

/// The basis's cache interface: a binary32 value as Q32.32 (round to nearest, as the cache stores it).
#[inline]
fn to_q32(x: f64) -> i64 {
    (x * Q32).round() as i64
}

/// One attention read, copied out of the device chain at one position: the inputs the flash saw
/// and its output before the output gate.
#[derive(Clone, Debug)]
pub struct AttentionCapture {
    pub layer: usize,
    pub pos: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    /// the flash's `scale = 1/√hd`, the f32 constant the module was built with
    pub scale: f32,
    /// the query rows after the QK-norm and the rope, `[h·hd + i]` f32
    pub q: Vec<f32>,
    /// `flash_combine`'s output per head — the attention readout BEFORE the output gate —
    /// `[h·hd + i]` f32
    pub att: Vec<f32>,
    /// the output gate rows, `[h·hd + i]` f32 (the chain applies `att ·= σ(gate)` after the read)
    pub gate: Vec<f32>,
    /// the K codes at `pos`, `[s·nkv·hd + kvh·hd + i]` — the device plane `kcq` re-laid out
    /// position-major (a byte re-layout: no value is formed)
    pub k: Vec<i8>,
    /// the K scales, `[s·nkv + kvh]` f32
    pub sk: Vec<f32>,
    /// V at `pos`, `[s·nkv·hd + kvh·hd + i]`, f16 widened to f32 (exact)
    pub v: Vec<f32>,
}

impl AttentionCapture {
    /// positions held (`pos + 1`)
    pub fn positions(&self) -> usize {
        debug_assert_eq!(self.k.len(), (self.pos + 1) * self.nkv * self.hd);
        debug_assert_eq!(self.sk.len(), (self.pos + 1) * self.nkv);
        debug_assert_eq!(self.v.len(), (self.pos + 1) * self.nkv * self.hd);
        self.pos + 1
    }
    fn kvh_of(&self, h: usize) -> usize {
        h * self.nkv / self.nh
    }
}

/// The flash's own query quantisation (`flash_partial`: `absmax_reduce_global` floored at 1e-12,
/// `sq = qamax·(1/127)` in f32; `Kb::int8_code`: `round-half-away(v/sq)` clamped ±127). Bit for bit
/// the rule the device runs, in the same f32 operations.
pub fn device_query_codes(q: &[f32]) -> (Vec<i8>, f32) {
    let mut qamax = 1.0e-12f32;
    for &v in q {
        qamax = qamax.max(v.abs());
    }
    let sq = qamax * (1.0f32 / 127.0f32);
    let codes = q
        .iter()
        .map(|&v| {
            let d = v / sq;
            let adj = if d > 0.0 { 0.5f32 } else { -0.5f32 };
            let qa = d + adj;
            qa.clamp(-127.0, 127.0) as i8
        })
        .collect();
    (codes, sq)
}

/// **Backend C** — the basis's CPU attention read over the captured planes for query head `h`,
/// causal over `0..=pos` (the capture position is keep-all, so this IS the device's kept set): a
/// one-layer `KvState` in its binary32 carrier, the captured rows appended as Q32.32 (the cache's
/// interface), read by `attn_head_f32`.
pub fn cpu_core_read(cap: &AttentionCapture, h: usize) -> Result<Vec<f32>, AttnError> {
    let (hd, nkv, n) = (cap.hd, cap.nkv, cap.positions());
    let mut state = KvState::new(1, cap.nh, nkv, hd, n)?;
    assert_eq!(
        state.bytes_per_position_kv(),
        2 * nkv * hd * 4,
        "the basis's cache is not in its binary32 carrier — the f32 core reads f32 planes; set \
APEIRON_KV_CARRIER=f32 before the first capture"
    );
    let width = nkv * hd;
    let mut k = vec![0i64; width];
    let mut v = vec![0i64; width];
    for s in 0..n {
        for kvh in 0..nkv {
            let sk = cap.sk[s * nkv + kvh] as f64;
            let base = s * width + kvh * hd;
            for (i, (kr, vr)) in k[kvh * hd..kvh * hd + hd]
                .iter_mut()
                .zip(&mut v[kvh * hd..kvh * hd + hd])
                .enumerate()
            {
                let ix = base + i;
                *kr = to_q32(cap.k[ix] as f64 * sk);
                *vr = to_q32(cap.v[ix] as f64);
            }
        }
        state.append(0, &k, &v)?;
    }
    let (codes, sq) = device_query_codes(&cap.q[h * hd..h * hd + hd]);
    let q: Vec<i64> = codes
        .iter()
        .map(|&c| to_q32(c as f64 * sq as f64))
        .collect();
    let mut out = vec![0i64; hd];
    state.attn_head_f32(0, h, &q, cap.pos, &mut out)?;
    Ok(out.iter().map(|&x| (x as f64 * Q32_STEP) as f32).collect())
}

/// The f64 reference of the same read: scores `scale·sq·sk[s]·dot(qq, K_s)` with the integer dot
/// exact (the device's own value, computed in f64), the softmax and the V mix in f64. Also the two
/// per-position terms the bound folds: the dot-magnitude `D_s = scale·sq·sk[s]·Σ_i |qq_i·K_{s,i}|`
/// and the interface magnitude `I_s = scale·(Σ_i |qq_i·sq| + Σ_i |K_{s,i}·sk[s]|)` backend C's
/// Q32.32 rows round within.
pub struct RefRead {
    pub out: Vec<f64>,
    pub p: Vec<f64>,
    pub dmag: Vec<f64>,
    pub imag: Vec<f64>,
    pub scores: Vec<f64>,
}

pub fn reference_read(cap: &AttentionCapture, h: usize) -> RefRead {
    let (hd, nkv, n) = (cap.hd, cap.nkv, cap.positions());
    let kvh = cap.kvh_of(h);
    let (codes, sq) = device_query_codes(&cap.q[h * hd..h * hd + hd]);
    let (scale, sq) = (cap.scale as f64, sq as f64);
    let qmag: f64 = codes.iter().map(|&c| (c as f64) * sq).sum();
    let mut sc = Vec::with_capacity(n);
    let mut dmag = Vec::with_capacity(n);
    let mut imag = Vec::with_capacity(n);
    let width = nkv * hd;
    for s in 0..n {
        let base = s * width + kvh * hd;
        let mut dot = 0i64;
        let mut mag = 0f64;
        let mut kmag = 0f64;
        for (&qc, &c) in codes.iter().zip(&cap.k[base..base + hd]) {
            dot += i64::from(qc) * i64::from(c);
            mag += f64::from(qc) * f64::from(c);
            kmag += f64::from(c).abs();
        }
        let sk = f64::from(cap.sk[s * nkv + kvh]);
        sc.push(scale * sq * sk * dot as f64);
        dmag.push(scale * sq * sk * mag);
        imag.push(scale * (qmag + sk * kmag));
    }
    let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = sc.iter().map(|&x| (x - m).exp()).collect();
    let z = w.iter().sum::<f64>();
    let p: Vec<f64> = w.iter().map(|&x| x / z).collect();
    let mut out = vec![0f64; hd];
    for (s, &ps) in p.iter().enumerate() {
        let base = s * width + kvh * hd;
        for (o, &vv) in out.iter_mut().zip(&cap.v[base..base + hd]) {
            *o += ps * f64::from(vv);
        }
    }
    RefRead {
        out,
        p,
        dmag,
        imag,
        scores: sc,
    }
}

/// One head's two-backends comparison.
#[derive(Clone, Debug)]
pub struct HeadReport {
    pub head: usize,
    /// max |device − reference| over the head's output row
    pub dev_device_vs_ref: f64,
    /// max |CPU core − reference| over the head's output row
    pub dev_cpu_vs_ref: f64,
    /// max |device − CPU core| over the head's output row
    pub dev_device_vs_cpu: f64,
    /// max |reference| over the row — the scale the deviations are quoted against
    pub row_scale: f64,
    /// the bound over the row (the largest per-element bound), the same units as the deviations
    pub bound: f64,
    /// every element of both backends inside the bound against the reference
    pub within_bound: bool,
}

/// The capture's comparison over every head.
#[derive(Clone, Debug)]
pub struct TwoBackendsReport {
    pub layer: usize,
    pub pos: usize,
    pub heads: Vec<HeadReport>,
    /// the largest deviation and bound over the heads
    pub max_dev_device_vs_ref: f64,
    pub max_dev_cpu_vs_ref: f64,
    pub max_dev_device_vs_cpu: f64,
    pub min_row_scale: f64,
    pub max_bound: f64,
    pub all_within_bound: bool,
}

const EPS0: f64 = (1u64 << 24) as f64; // 2^24: one f32 ulp at 1.0 is 1/EPS0
const Q32_HALF: f64 = 1.0 / (1u64 << 33) as f64; // half a Q32.32 step: the cache interface's rounding

/// `γ_k = k · 2^-24` — the f32 accumulation envelope over `k` terms.
fn gamma(k: usize) -> f64 {
    k as f64 / EPS0
}

/// The bound on one output element, from the reference's weights, the dot-magnitude terms and the
/// two exponentials' stated relative errors: the score rounding (both backends) moves each log-weight
/// by at most `δ_s = 2·γ_{hd+2}·D_s + 4·2^-24·|sc_s − m| + 2^-33·I_s` (the f32 dot envelope, the
/// scale products and the basis cache's Q32.32 interface); the exponentials add
/// `2e-7` (the basis's polynomial) + `4·2^-24` (the device's GLSL `exp`, allowance); the V mix
/// and the normalisation accumulate over `n` terms; the output crosses the interface once more.
fn element_bound(r: &RefRead, v_row: &[f64], n: usize, hd: usize, m: f64) -> f64 {
    let eps_exp = 2.0e-7 + 4.0 / EPS0;
    let mut b = Q32_HALF;
    for ((((&ps, &vs), &dm), &sc), &im) in
        r.p.iter()
            .zip(v_row.iter())
            .zip(&r.dmag)
            .zip(&r.scores)
            .zip(&r.imag)
    {
        let delta = 2.0 * gamma(hd + 2) * dm + 4.0 / EPS0 * (sc - m).abs() + Q32_HALF * im;
        b += ps * vs.abs() * (delta + eps_exp);
    }
    b += gamma(2 * n + 4)
        * r.p
            .iter()
            .zip(v_row)
            .map(|(&w, &v)| w * v.abs())
            .sum::<f64>();
    b
}

/// Compare the two backends' reads against the reference, head by head.
pub fn compare(cap: &AttentionCapture) -> Result<TwoBackendsReport, AttnError> {
    let (hd, n) = (cap.hd, cap.positions());
    let mut heads = Vec::with_capacity(cap.nh);
    for h in 0..cap.nh {
        let cpu = cpu_core_read(cap, h)?;
        let reference = reference_read(cap, h);
        let m = reference
            .scores
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let kvh = cap.kvh_of(h);
        let base_row = |s: usize| s * cap.nkv * hd + kvh * hd;
        let mut bound = 0f64;
        let mut row_scale = 0f64;
        let (mut d_dr, mut d_cr, mut d_dc) = (0f64, 0f64, 0f64);
        for (i, ((&r, &c), &a)) in reference
            .out
            .iter()
            .zip(&cpu)
            .zip(&cap.att[h * hd..h * hd + hd])
            .enumerate()
        {
            let v_row: Vec<f64> = (0..n).map(|s| f64::from(cap.v[base_row(s) + i])).collect();
            bound = bound.max(element_bound(&reference, &v_row, n, hd, m));
            row_scale = row_scale.max(r.abs());
            d_dr = d_dr.max((f64::from(a) - r).abs());
            d_cr = d_cr.max((f64::from(c) - r).abs());
            d_dc = d_dc.max((f64::from(a) - f64::from(c)).abs());
        }
        heads.push(HeadReport {
            head: h,
            dev_device_vs_ref: d_dr,
            dev_cpu_vs_ref: d_cr,
            dev_device_vs_cpu: d_dc,
            row_scale,
            bound,
            within_bound: d_dr <= bound && d_cr <= bound,
        });
    }
    let pick = |f: &dyn Fn(&HeadReport) -> f64| heads.iter().map(f).fold(0f64, f64::max);
    Ok(TwoBackendsReport {
        layer: cap.layer,
        pos: cap.pos,
        max_dev_device_vs_ref: pick(&|r| r.dev_device_vs_ref),
        max_dev_cpu_vs_ref: pick(&|r| r.dev_cpu_vs_ref),
        max_dev_device_vs_cpu: pick(&|r| r.dev_device_vs_cpu),
        min_row_scale: heads
            .iter()
            .map(|r| r.row_scale)
            .fold(f64::INFINITY, f64::min),
        max_bound: pick(&|r| r.bound),
        all_within_bound: heads.iter().all(|r| r.within_bound),
        heads,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic pseudo-random capture: int8 K codes, f32 scales near 1/127 of a unit
    /// row, f16-quantised V, a unit-scale query per head.
    fn synthetic(nh: usize, nkv: usize, hd: usize, n: usize, seed: u64) -> AttentionCapture {
        let mut x = seed | 1;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let q: Vec<f32> = (0..nh * hd).map(|_| (rnd() * 2.0 - 1.0) as f32).collect();
        let k: Vec<i8> = (0..n * nkv * hd)
            .map(|_| ((rnd() * 2.0 - 1.0) * 127.0).round() as i8)
            .collect();
        let sk: Vec<f32> = (0..n * nkv).map(|_| (0.5 + rnd()) as f32 / 127.0).collect();
        let v: Vec<f32> = (0..n * nkv * hd)
            .map(|_| {
                crate::serve::model::f16_to_f32(crate::serve::model::f32_to_f16(
                    (rnd() * 2.0 - 1.0) as f32,
                ))
            })
            .collect();
        AttentionCapture {
            layer: 3,
            pos: n - 1,
            nh,
            nkv,
            hd,
            scale: 1.0 / (hd as f32).sqrt(),
            q,
            att: vec![0.0; nh * hd],
            gate: vec![0.0; nh * hd],
            k,
            sk,
            v,
        }
    }

    #[test]
    fn the_query_codes_follow_the_flash_rule() {
        // max|q| = 2 → sq = 2/127; v = 1.0 → 63.5 → 64 (half away from zero); v = -0.25 → -15.875 → -16
        let (codes, sq) = device_query_codes(&[2.0f32, 1.0, -0.25, 0.0]);
        assert_eq!(sq, 2.0f32 * (1.0 / 127.0));
        assert_eq!(codes, vec![127, 64, -16, 0]);
        // an all-zero head: the floor scale, zero codes
        let (codes, sq) = device_query_codes(&[0.0f32; 4]);
        assert_eq!(sq, 1.0e-12f32 * (1.0 / 127.0));
        assert_eq!(codes, vec![0; 4]);
    }

    #[test]
    fn the_cpu_core_is_the_basis_kernel_and_sits_inside_the_bound() {
        let mut cap = synthetic(4, 2, 64, 257, 7);
        // the device's output is not re-derived here; give the comparison the reference as the
        // "device" row so the only deviation measured is backend C's own
        for h in 0..cap.nh {
            let reference = reference_read(&cap, h);
            for i in 0..cap.hd {
                cap.att[h * cap.hd + i] = reference.out[i] as f32;
            }
        }
        let r = compare(&cap).expect("the core refuses nothing on finite planes");
        assert!(r.all_within_bound, "{r:?}");
        assert!(
            r.max_dev_cpu_vs_ref > 0.0,
            "two f32 paths never agree bit for bit here"
        );
        assert!(r.max_dev_cpu_vs_ref <= r.max_bound);
        assert!(r.min_row_scale > 0.0);
    }

    #[test]
    fn an_out_of_bound_row_is_reported_as_such() {
        let mut cap = synthetic(2, 1, 32, 40, 3);
        for h in 0..cap.nh {
            let reference = reference_read(&cap, h);
            for i in 0..cap.hd {
                cap.att[h * cap.hd + i] = reference.out[i] as f32 + 1.0;
            }
        }
        let r = compare(&cap).expect("finite planes");
        assert!(!r.all_within_bound);
        assert!(r.max_dev_device_vs_ref >= 1.0 - 1e-6);
    }

    #[test]
    fn the_reference_read_is_causal_and_normalised() {
        let cap = synthetic(2, 2, 16, 33, 11);
        let r0 = reference_read(&cap, 0);
        assert_eq!(r0.p.len(), 33);
        assert!((r0.p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(r0.out.iter().all(|o| o.is_finite()));
        assert_eq!(cap.kvh_of(0), 0);
        assert_eq!(cap.kvh_of(1), 1);
    }
}
