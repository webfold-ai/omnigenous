//! The QUANTISERS — every packer that turns weights into a carrier chart: ternary/GPTQ, the q4/q2
//! charts, the 2-bit superblock (`rowq2s`/`dsb`), f16 rows, and the native-ternary projections.

use super::*;
use modelfold::quant::gptq::{gptq_affine, gptq_ternary};
use nous::gpu::simt::Carrier;

/// Pack an f32 weight matrix `[m,k]` to the **3-trit ternary basis** (`levels` balanced trits,
/// `maxlev=(3^levels−1)/2`; `levels=3` ⇒ 27 codes covering the 4-bit range) with GPTQ
/// error-feedback over its Gram. CPU-only: fills the dequant mirror (`cpu`) the reference forward
/// runs on; `words`/`dm` stay empty (no 27-level GPU carrier — the GPU path is the 3-plane decode).
pub fn ternary_pack(w: &[f32], m: usize, k: usize, gram: &[f64], levels: u32) -> Proj {
    let q = gptq_ternary(w, m, k, gram, levels, 32);
    Proj {
        cb: Vec::new(),
        cbc: Vec::new(),
        cbs: Vec::new(),
        cbs32: Vec::new(),
        words: vec![],
        dm: vec![],
        dmf: vec![],
        rowq: vec![],
        rowq2: vec![],
        rowq2s: vec![],
        dsb: vec![],
        qsub: vec![],
        qsup: vec![],
        rowh: vec![],
        dfr: vec![],
        lofr: vec![],
        cpu: q.wq,
        m,
        k,
        rown: vec![],
        rown_ty: 0,
        planes: vec![],
        pq2: None,
    }
}

/// Pack an f32 weight matrix `[m,k]` into the carrier chart with GPTQ error-feedback over its
/// calibration Gram `[k,k]`. Identical chart layout to [`pack_proj`] (the GPU + CPU consume it
/// unchanged); only the codes/scales carry the feedback. Scales land on the f16 grid, same as the
/// naive pack, so the CPU mirror is exactly what the GPU dequantizes.
pub fn gptq_pack(
    carrier: Carrier,
    w: &[f32],
    m: usize,
    k: usize,
    gram: &[f64],
    mirror: bool,
) -> Proj {
    assert!(k.is_multiple_of(32), "chart carriers need k % 32 == 0");
    let levels = carrier.qmask();
    let ch = gptq_affine(w, m, k, gram, levels, 32);
    let pack = carrier.pack() as usize;
    let width = (32 / pack) as u32;
    let blocks = k / 32;
    let mut words = vec![0u32; k / pack * m];
    let mut dm = vec![0u32; m * blocks];
    let mut cpu = vec![0f32; if mirror { m * k } else { 0 }];
    for rr in 0..m {
        for b in 0..blocks {
            let d0 = f16_to_f32(f32_to_f16(ch.d[rr * blocks + b]));
            let d = if d0 == 0.0 { 1.0 } else { d0 };
            let lo = f16_to_f32(f32_to_f16(ch.lo[rr * blocks + b]));
            dm[b * m + rr] = (f32_to_f16(d) as u32) | ((f32_to_f16(lo) as u32) << 16);
            for j in 0..32 {
                let kk = b * 32 + j;
                let q = u32::from(ch.codes[rr * k + kk]);
                words[(kk / pack) * m + rr] |= q << ((kk % pack) as u32 * width);
                if mirror {
                    cpu[rr * k + kk] = d * q as f32 + lo;
                }
            }
        }
    }
    {
        let (rowq, dfr, lofr) = row_chart_of(carrier, &words, &dm, m, k);
        Proj {
            cb: Vec::new(),
            cbc: Vec::new(),
            cbs: Vec::new(),
            cbs32: Vec::new(),
            dmf: dmf_of(&dm),
            rowq,
            rowq2: vec![],
            rowq2s: vec![],
            dsb: vec![],
            qsub: vec![],
            qsup: vec![],
            rowh: vec![],
            dfr,
            lofr,
            words,
            dm,
            cpu,
            m,
            k,
            rown: vec![],
            rown_ty: 0,
            planes: vec![],
            pq2: None,
        }
    }
}

/// Load a model and quantize it to `carrier` with GPTQ error-feedback (calibrated on `ncalib`
/// tokens over the f16 weights) instead of the naive per-block affine. Same chart out, usable at
/// low bit-width. `mirror` fills the CPU reference (needed for the GATE).
/// Lay a Q2 plane's `{0,1,2}` codes + per-(row,block) `(d, lo)` into the decode's chart buffers
/// (`words` k-packed col-major, `dm` f16-packed (d,lo) per (block,row)). `d`/`lo` already carry the
/// plane's place value (`d = 3ᵖ·s`, `lo = −3ᵖ·s`); the activation scale is applied by the kernel.
fn plane_chart(codes: &[u8], d: &[f32], lo: &[f32], m: usize, k: usize) -> (Vec<u32>, Vec<u32>) {
    let (pack, width, blocks) = (16usize, 2u32, k / 32); // Q2
    let mut words = vec![0u32; k / pack * m];
    let mut dm = vec![0u32; m * blocks];
    for rr in 0..m {
        for b in 0..blocks {
            let d0 = f16_to_f32(f32_to_f16(d[rr * blocks + b]));
            let dd = if d0 == 0.0 { 1.0 } else { d0 };
            let lo0 = f16_to_f32(f32_to_f16(lo[rr * blocks + b]));
            dm[b * m + rr] = (f32_to_f16(dd) as u32) | ((f32_to_f16(lo0) as u32) << 16);
            for j in 0..32 {
                let kk = b * 32 + j;
                words[(kk / pack) * m + rr] |=
                    u32::from(codes[rr * k + kk]) << ((kk % pack) as u32 * width);
            }
        }
    }
    (words, dm)
}

/// Lay a `{0..15}` code + per-(row,block) `(d, lo)` into a **Q4** chart (8 codes/word, 4-bit, 2 DP4A
/// phases). The 4-bit→ternary code is int4's information — 15 values — which fit a **nibble**
/// (`TernaryDP4A.int4_is_three_trits`: the code IS a balanced trit-triple). So the descent rides Q4:
/// int4 b/w, int4 tok/s, int4 VRAM. Storing this in a Q8 int8 was doubling the transport of a thing
/// that fits Q4 — the sin. The trit reading is a free interpretation on top; on binary-MAC silicon
/// the dot is just the Q4 dot.
fn q4_chart(codes: &[u8], d: &[f32], lo: &[f32], m: usize, k: usize) -> Proj {
    let (pack, width, blocks) = (8usize, 4u32, k / 32); // Q4: 8 codes/word, 4-bit
    let mut words = vec![0u32; k / pack * m];
    let mut dm = vec![0u32; m * blocks];
    let mut cpu = vec![0f32; m * k];
    for rr in 0..m {
        for b in 0..blocks {
            let d0 = f16_to_f32(f32_to_f16(d[rr * blocks + b]));
            let dd = if d0 == 0.0 { 1.0 } else { d0 };
            let lo0 = f16_to_f32(f32_to_f16(lo[rr * blocks + b]));
            dm[b * m + rr] = (f32_to_f16(dd) as u32) | ((f32_to_f16(lo0) as u32) << 16);
            for j in 0..32 {
                let kk = b * 32 + j;
                let q = u32::from(codes[rr * k + kk]); // 0..15
                words[(kk / pack) * m + rr] |= q << ((kk % pack) as u32 * width);
                cpu[rr * k + kk] = dd * q as f32 + lo0;
            }
        }
    }
    {
        let (rowq, dfr, lofr) = row_chart_of(Carrier::Q4, &words, &dm, m, k);
        Proj {
            cb: Vec::new(),
            cbc: Vec::new(),
            cbs: Vec::new(),
            cbs32: Vec::new(),
            dmf: dmf_of(&dm),
            rowq,
            rowq2: vec![],
            rowq2s: vec![],
            dsb: vec![],
            qsub: vec![],
            qsup: vec![],
            rowh: vec![],
            dfr,
            lofr,
            words,
            dm,
            cpu,
            m,
            k,
            rown: vec![],
            rown_ty: 0,
            planes: vec![],
            pq2: None,
        }
    }
}

/// Pack an f32 weight matrix to the **ternary basis on DP4A = Q4**. GPTQ error-feedback into the
/// 15-level nibble chart (`gptq_affine`, levels=15): the 4-bit→ternary lossless radix change, stored
/// where it fits — a Q4 code, int4 b/w. The trit-triple is the free reading of each nibble.
pub fn tern3_pack(w: &[f32], m: usize, k: usize, gram: &[f64]) -> Proj {
    let ch = gptq_affine(w, m, k, gram, 15, 32);
    q4_chart(&ch.codes, &ch.d, &ch.lo, m, k)
}

/// FAST ternary pack — symmetric per-32-block round to the 15-level code (`scale = max|w|/7`,
/// `c ∈ [−7,7]` → nibble `c+7`), no Gram/H⁻¹ (O(m·k)). Same Q4 chart as [`tern3_pack`]. Any size.
pub fn tern3_pack_naive(w: &[f32], m: usize, k: usize) -> Proj {
    let blocks = k / 32;
    let mut codes = vec![0u8; m * k];
    let mut d = vec![0f32; m * blocks];
    let mut lo = vec![0f32; m * blocks];
    for rr in 0..m {
        for b in 0..blocks {
            let base = rr * k + b * 32;
            let maxabs = (0..32).map(|j| w[base + j].abs()).fold(0f32, f32::max);
            let s = if maxabs > 0.0 { maxabs / 7.0 } else { 1.0 };
            d[rr * blocks + b] = s;
            lo[rr * blocks + b] = -7.0 * s; // symmetric: nibble q = c + 7, so d·q + lo = s·c
            for j in 0..32 {
                codes[base + j] = (((w[base + j] / s).round().clamp(-7.0, 7.0)) as i32 + 7) as u8;
            }
        }
    }
    q4_chart(&codes, &d, &lo, m, k)
}

/// Lay `{0,1,2}` ternary codes into the **2-bit** row chart (`rowq2`): 4 codes/byte, 8 bytes per
/// 32-block, `m*k/4` total — HALF the `rowq` weight stream (lever B; decode is bandwidth-bound). Byte
/// `j∈0..8` of a block holds codes `j, j+8, j+16, j+24` at bit-offsets `0,2,4,6` — the layout the
/// `srlv_epi64` unpack in `row_dot_q2_avx2` reverses in one shift. Scales are f16 (`dfr`/`lofr`), same
/// as the q4 chart. The f32 mirror is `d·code + lo` (the reference/gate face).
fn q2_chart(codes: &[u8], d: &[f32], lo: &[f32], m: usize, k: usize) -> Proj {
    let blocks = k / 32;
    let mut rowq2 = vec![0u8; m * k / 4];
    let mut cpu = vec![0f32; m * k];
    let (mut dfr, mut lofr) = (vec![0u16; m * blocks], vec![0u16; m * blocks]);
    // ── THE TWO-LEVEL FACE, ON THE 2-BIT CHART TOO ──────────────────────────────────────────────
    // Same 0.5 bits/weight the q4 chart just stopped spending: two f16 per 32-block is 1.0
    // bit/weight of metadata on a chart whose CODES are only 2. At Qwen3.8-27B `gateup` is ~42% of
    // the weights and carries this face, so it is ~0.7 GB — the difference between 13.08 GB and
    // fitting the 12.5 GB this card actually has free.
    //
    // ONE DIFFERENCE FROM THE q4 PATH, AND IT IS A REAL COST: the codes arrive already chosen
    // against the EXACT `(d, lo)`, and there are no weights here to re-derive them from. So the
    // sub-scale rounding biases every weight by up to ~1/510 where `q4_row_chart_direct` re-derives
    // its codes against the reconstructed pair and carries no such bias. Measured, not assumed.
    let two_level = q4_sub8_enabled();
    let (mut qsub, mut qsup) = if two_level {
        (vec![0u8; m * blocks * 2], vec![0u16; m * 2])
    } else {
        (Vec::new(), Vec::new())
    };
    for rr in 0..m {
        // the row's maxima set the super-pair; f16-rounded, because that is what the kernel reads
        let (mut dsup, mut losup) = (1f32, 1f32);
        if two_level {
            let (mut dmax, mut lomax) = (0f32, 0f32);
            for b in 0..blocks {
                dmax = dmax.max(d[rr * blocks + b].abs());
                lomax = lomax.max(lo[rr * blocks + b].abs());
            }
            dsup = f16_to_f32(f32_to_f16(dmax / 255.0)).max(f32::MIN_POSITIVE);
            losup = f16_to_f32(f32_to_f16(lomax / 127.0)).max(f32::MIN_POSITIVE);
            qsup[rr * 2] = f32_to_f16(dsup);
            qsup[rr * 2 + 1] = f32_to_f16(losup);
        }
        for b in 0..blocks {
            let (dd, lo0) = if two_level {
                let d8 = (d[rr * blocks + b] / dsup).round().clamp(1.0, 255.0) as u8;
                let l8 = (lo[rr * blocks + b] / losup).round().clamp(-127.0, 127.0) as i8;
                qsub[(rr * blocks + b) * 2] = d8;
                qsub[(rr * blocks + b) * 2 + 1] = l8 as u8;
                (d8 as f32 * dsup, l8 as f32 * losup)
            } else {
                let d0 = f16_to_f32(f32_to_f16(d[rr * blocks + b]));
                (
                    if d0 == 0.0 { 1.0 } else { d0 },
                    f16_to_f32(f32_to_f16(lo[rr * blocks + b])),
                )
            };
            if !two_level {
                dfr[rr * blocks + b] = f32_to_f16(dd);
                lofr[rr * blocks + b] = f32_to_f16(lo0);
            }
            let cbase = rr * k + b * 32;
            let obase = rr * (k / 4) + b * 8;
            for j in 0..8 {
                rowq2[obase + j] = codes[cbase + j]
                    | (codes[cbase + j + 8] << 2)
                    | (codes[cbase + j + 16] << 4)
                    | (codes[cbase + j + 24] << 6);
            }
            for j in 0..32 {
                cpu[cbase + j] = dd * codes[cbase + j] as f32 + lo0;
            }
        }
    }
    Proj {
        cb: Vec::new(),
        cbc: Vec::new(),
        cbs: Vec::new(),
        cbs32: Vec::new(),
        words: vec![],
        dm: vec![],
        dmf: vec![],
        rowq: vec![],
        rowq2,
        rowq2s: vec![],
        dsb: vec![],
        qsub,
        qsup,
        rowh: vec![],
        dfr: if two_level { Vec::new() } else { dfr },
        lofr: if two_level { Vec::new() } else { lofr },
        cpu,
        m,
        k,
        rown: vec![],
        rown_ty: 0,
        planes: vec![],
        pq2: None,
    }
}

/// 2-bit TERNARY pack with GPTQ error-feedback (levels=3 over the calibration Gram) → the `q2_chart`.
/// The error-feedback (`gptq_affine`) compensates each weight's rounding into the still-unquantized
/// weights along the Hessian — the difference between "3-level round destroys the model" and "usable".
pub fn tern3_pack_q2_gptq(w: &[f32], m: usize, k: usize, gram: &[f64]) -> Proj {
    let ch = gptq_affine(w, m, k, gram, 3, 32);
    q2_chart(&ch.codes, &ch.d, &ch.lo, m, k)
}

/// FAST 2-bit TERNARY pack (BitNet-b1.58 style): per-32-block scale `s`, code `round(w/s) ∈ {−1,0,1}`
/// → `{0,1,2}`, into the 2-bit `rowq2` chart. Exact-representable (3 levels in 2 bits), half the `tern3`
/// stream → ~2× decode tok/s (bandwidth-bound), at a quantization-quality cost measured against the
/// 4-bit chart. `d = s`, `lo = −s` so `d·code + lo = s·(code−1) = s·trit`.
///
/// **The scale is the mean of `|w|` over the NONZERO lanes, not over all 32.** This was `sum/32` — the
/// absmean rule — and that rule is the L2 optimum for a SIGN code (`sanguine
/// Closures/Engineering/BinarySignCode.lean::absmean_is_l2_optimal`, stated for `t ∈ {−1,+1}`), which is
/// exactly the hypothesis a sparse ternary tensor breaks. For a FIXED trit pattern `t ∈ {−1,0,+1}`,
/// minimising `Σ(wᵢ − d·tᵢ)²` over `d` gives `d* = Σtᵢwᵢ / Σtᵢ² = Σ|wᵢ| / nnz` — the zero lanes
/// contribute nothing to EITHER sum, so dividing by 32 shrinks every magnitude by `nnz/32`. On Bonsai
/// (41.9% zeros, mean nnz 18.4/32) that was a ~0.58 gain error on every block: the trit pattern came
/// back perfectly (that IS `native_ternary_zero_residual`) while the weight came back at 58% of size,
/// max |w−ŵ| up to 6.5e-1. On a pretrained checkpoint nothing is exactly zero, `nnz == 32`, and this
/// reduces to `sum/32` BIT-IDENTICALLY (the skipped terms are `+0.0` added to a non-negative
/// accumulator, which cannot change it) — so the Qwen tern3 path is unmoved.
///
/// `nnz == 0` (an all-zero block) ⇒ `s = 1`, keeping the dequant EXACT: codes are all `1`, and
/// `d·1 + lo = 1 − 1 = 0`. `s = 0` would divide by zero above, and `q2_chart`'s `d0 == 0 ⇒ dd = 1`
/// guard would then pair `d = 1` with `lo = −0`, dequantizing every zero to `+1`.
/// Squared reconstruction error of a 2-bit affine block at `(d, lo)` — `w ≈ d·code + lo`, code
/// clamped into the 4 points the chart actually has.
#[inline]
pub(crate) fn q2_sse(w: &[f32], d: f32, lo: f32) -> f32 {
    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut e = 0f32;
    for &x in w {
        let c = (((x - lo) * inv).round()).clamp(0.0, 3.0);
        let r = d * c + lo - x;
        e += r * r;
    }
    e
}

/// One least-squares refit of `(d, lo)` holding the current code assignment fixed — the 2×2 normal
/// equations `[Σc², Σc; Σc, n]·[d; lo] = [Σcw; Σw]`. This is `[MERGE]`'s observation that the fold
/// IS the normal equations, at n = 2: the quantizer's scale/offset is a two-parameter fold over the
/// block, so it is solved, not guessed.
#[inline]
fn q2_refit(w: &[f32], d: f32, lo: f32) -> (f32, f32) {
    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
    let (mut scc, mut sc, mut scw, mut sw) = (0f64, 0f64, 0f64, 0f64);
    for &x in w {
        let c = (((x - lo) * inv).round()).clamp(0.0, 3.0) as f64;
        scc += c * c;
        sc += c;
        scw += c * x as f64;
        sw += x as f64;
    }
    let n = w.len() as f64;
    let det = scc * n - sc * sc;
    if det.abs() < 1e-12 {
        return (d, lo);
    }
    (
        ((scw * n - sc * sw) / det) as f32,
        ((scc * sw - sc * scw) / det) as f32,
    )
}

/// **Fit the 2-bit affine block properly, using all FOUR code points.**
///
/// The packer this replaces emitted `round(w/absmean).clamp(-1,1) + 1` — three of the four code
/// points, with code 3 dead, and a hard clip at ±1·absmean that flattened everything past ~1.2σ.
/// `[Q2-CARRIER]` measured what that costs end to end: **21.38 bits/token on `qwen2.5-0.5b`, past
/// the 17.21 uniform line**, at 3.00 bpw — while llama.cpp's `Q2_K` carries the same pretrained
/// checkpoint at 2.625 bpw. More bits, no model. That is a defect, not a bound.
///
/// It is NOT what `TernaryDP4A.pretrained_escapes_one_trit` says. That theorem is about the TERNARY
/// alphabet at one trit per weight; this chart has four affine points `d·c + lo`, which is a strictly
/// richer code, and the theorem never licensed clamping to three of them.
///
/// **THE LEGACY CHOICE IS KEPT AS A CANDIDATE**, so this fit is a strict improvement by construction
/// — it can only pick something with lower SSE — and a natively-ternary block still lands EXACTLY
/// where `native_ternary_zero_residual` says it does (its `{-s, 0, s}` is candidate 0, error 0, and
/// nothing beats 0).
/// **The affine block fit as a least-squares SOLVE, not a min/max span.**
///
/// Given `levels` (3 for 2-bit, 7 for 3-bit, 15 for 4-bit), find `(d, lo)` minimising
/// `Σ (w − d·q − lo)²` over codes `q ∈ [0, levels]`. Alternating: given `(d, lo)` the codes are a
/// rounding; given the codes, `(d, lo)` is a two-parameter least squares in closed form. Seeded
/// from min/max so it can only improve on it, and it is the shape `make_qkx3_quants` uses in
/// llama.cpp.
///
/// **Why this exists.** `tern3_pack_q3_naive` spanned `[min, max]` over 8 levels — the weakest fit
/// there is — and Q3 carries `qkv`/`o`/`down`/`lm`, i.e. most of the served 27B.
/// `results/imatrix-is-the-fit.md` measured the gap on 219 904 real blocks: at 3-bit, min/max
/// 1.3176e4 → this solve **1.0543e4 (−20.0 %)**, with importance weighting a further −48 % on top.
/// This is the half that needs NO calibration walk and no imatrix, so it applies to every recipe
/// including the hybrids `calibrate_diag` cannot yet walk.
///
/// Deterministic: a fixed iteration count, no randomness, and it returns the min/max seed unchanged
/// if the solve degenerates.
pub fn fit_affine_lsq(w: &[f32], levels: f32) -> (f32, f32) {
    let (mn, mx) = w
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, z), &v| (a.min(v), z.max(v)));
    let seed = (((mx - mn) / levels).max(f32::MIN_POSITIVE), mn);
    let (mut d, mut lo) = (f64::from(seed.0), f64::from(seed.1));
    for _ in 0..8 {
        // codes | scale
        let (mut sa, mut sq, mut sqq, mut sw, mut sqw) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for &v in w {
            let x = f64::from(v);
            let q = ((x - lo) / d).round().clamp(0.0, f64::from(levels));
            sa += 1.0;
            sq += q;
            sqq += q * q;
            sw += x;
            sqw += q * x;
        }
        // scale | codes: the normal equations for `min_{d,lo} Σ (w − d·q − lo)²`
        let det = sa * sqq - sq * sq;
        if det.abs() < 1e-30 {
            break;
        }
        let nd = (sa * sqw - sq * sw) / det;
        let nlo = (sqq * sw - sq * sqw) / det;
        if nd <= 0.0 || !nd.is_finite() || !nlo.is_finite() {
            break;
        }
        let done = (nd - d).abs() < 1e-12 * d.abs();
        d = nd;
        lo = nlo;
        if done {
            break;
        }
    }
    if d > 0.0 && d.is_finite() && lo.is_finite() {
        (d as f32, lo as f32)
    } else {
        seed
    }
}

fn fit_q2_block(w: &[f32]) -> (f32, f32) {
    // candidate 0 — the shipped choice: absmean of the nonzeros, levels {−s, 0, s, 2s}
    let (mut sum, mut nnz) = (0f32, 0usize);
    for &x in w {
        let a = x.abs();
        if a > 0.0 {
            sum += a;
            nnz += 1;
        }
    }
    let s = if nnz > 0 { sum / nnz as f32 } else { 1.0 };
    let (mut best, mut berr) = ((s, -s), q2_sse(w, s, -s));
    // candidate 1 — **ggml's `Q2_0`, adapted** (`ggml-common.h:187`, `ggml-quants.c:74`). Their block
    // is `{ ggml_half d; uint8_t qs[QK2_0/4]; }` at `QK2_0 = 64`: ONE f16 scale, `d = amax`,
    // `q = clamp(round(w/d) + 1, 0, 3)`, dequant `w = (q − 1)·d` — levels `{−d, 0, +d, +2d}`, 2.25 bpw.
    // That is EXACTLY this chart at `(d, lo) = (amax, −amax)`: their scale-only code is a subfamily of
    // our affine `(d, lo)` pair, so there is no third packer to write — the adaptation is one point in
    // the search. (Their 64-wide block is COARSER than our 32; the geometry difference is a bits/weight
    // lever, 2.25 vs 3.00, not a quality one, and it is not what was broken here.)
    // candidate 2 — the LEAST-SQUARES solve. The two candidates around it are closed-form guesses
    // (absmean, amax); this one actually minimises `Σ (w − d·q − lo)²` by alternating, and it joins
    // the same `q2_sse` bake-off rather than replacing them, so it can only lower the block error.
    {
        let (ld, llo) = fit_affine_lsq(w, 3.0);
        if ld > 0.0 {
            let e = q2_sse(w, ld, llo);
            if e < berr {
                berr = e;
                best = (ld, llo);
            }
        }
    }
    let amax = w.iter().fold(0f32, |a, &x| a.max(x.abs()));
    if amax > 0.0 {
        let e = q2_sse(w, amax, -amax);
        if e < berr {
            berr = e;
            best = (amax, -amax);
        }
    }
    // candidates 2.. — the block's own range split into 4 even levels, then refined by the solve
    // above. The shrink ladder is llama.cpp's trick in `make_qkx2_quants`: the widest range is
    // outlier-dominated, so a slightly tighter one usually wins on total squared error.
    let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
    for &x in w {
        mn = mn.min(x);
        mx = mx.max(x);
    }
    if mx > mn {
        let (mid, halfw) = (0.5 * (mn + mx), 0.5 * (mx - mn));
        for shrink in [1.0f32, 0.95, 0.90, 0.85, 0.80] {
            let (a, b) = (mid - halfw * shrink, mid + halfw * shrink);
            let (mut d, mut lo) = ((b - a) / 3.0, a);
            for _ in 0..3 {
                let (nd, nl) = q2_refit(w, d, lo);
                if nd == 0.0 || !nd.is_finite() || !nl.is_finite() {
                    break;
                }
                d = nd;
                lo = nl;
            }
            let e = q2_sse(w, d, lo);
            if e < berr {
                berr = e;
                best = (d, lo);
            }
        }
    }
    best
}

/// **The 2-bit RECIPE — one definition, read by BOTH loaders.**
///
/// `SERVEFOLD_Q2_KEEP` names the projections held at the 4-bit coupled chart. A 2-bit level is a
/// recipe, not a uniform application, and `[Q2-FIX]` measured the ladder (`prec_quality`,
/// qwen2.5-0.5b, 512 tok):
///
///     (empty) 11.6023 | down 7.4136 | down,gateup 4.1335 | down,qkv,o 3.4081 bits/token
///
/// `gateup` is 58.5 % of the layer weights, so `down,qkv,o` leaves the MAJORITY of the model at two
/// bits and still lands at 3.41. Set it empty to measure the uniform carrier.
///
/// This lives at module scope because `Precision::Q2` ([`load_model`]) and `SERVEFOLD_Q2`
/// ([`load_model_tern3_lean`]) reading DIFFERENT recipes off one flag name is half of the collision
/// `[Q2-FIX]` left open — the other half being two packers. Both are now one.
pub fn q2_keep_set() -> Vec<String> {
    std::env::var("SERVEFOLD_Q2_KEEP")
        .unwrap_or_else(|_| "down,qkv,o".into())
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.trim().to_string())
        .collect()
}

/// The carrier one NAMED projection actually gets. Identity except at [`Carrier::Q2`], where
/// [`q2_keep_set`] holds the named projections at the 4-bit chart.
///
/// `embed` is unconditional and is not a recipe entry: its forward is a GATHER out of `Proj.cpu`
/// (not a matvec), so a 2-bit embedding is the input representation itself, and on a
/// `tie_word_embeddings` checkpoint — which qwen2.5-0.5b is — it IS the lm head, so two bits there
/// is two bits on every logit. `load_model` quantized it with everything else; that, plus the min/max
/// packer, is the 20.7261 − 11.6023 = 9.12 bits/token `Precision::Q2` carried over `SERVEFOLD_Q2`.
pub(crate) fn carrier_of(carrier: Carrier, name: &str, keep: &[String]) -> Carrier {
    // **`SERVEFOLD_Q3_KEEP` — the middle rung, checked FIRST.** We had 2.5 and 4.5 bits/weight and
    // nothing between, where llama.cpp's own file spans 1.75 -> 4.25 in seven steps, and that gap
    // is what stopped `gateup` (42% of Qwen3.8-27B) coming off the 2-bit rung: promoting it to Q4
    // is +2.85 GB and does not fit a 16 GB card. At 3.5 bpw it is +1.43 GB and does.
    // `results/scale-ladder.md` prices the rung itself: 0.001839 against IQ3_XXS's 0.001861 at
    // 3.0625 — a tie — where Q2 is 2.32x worse.
    if carrier == Carrier::Q2 && name != "embed" && q3_keep_set().iter().any(|s| s == name) {
        return Carrier::Q3;
    }
    if carrier == Carrier::Q2 && (name == "embed" || keep.iter().any(|s| s == name)) {
        Carrier::Q4
    } else {
        carrier
    }
}

/// Roles served at [`Carrier::Q3`], read from `SERVEFOLD_Q3_KEEP`. Empty by default: the rung is
/// new, and a format that changes what every byte means should be asked for by name until a
/// served measurement says it is the better default.
///
/// Checked BEFORE `SERVEFOLD_Q2_KEEP`, so a role named in both lands on Q3 — the cheaper of the
/// two, which is the direction someone naming it in both meant.
pub fn q3_keep_set() -> Vec<String> {
    std::env::var("SERVEFOLD_Q3_KEEP")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_string())
        .collect()
}

pub fn tern3_pack_q2_naive(w: &[f32], m: usize, k: usize) -> Proj {
    let blocks = k / 32;
    let mut codes = vec![0u8; m * k];
    let (mut d, mut lo) = (vec![0f32; m * blocks], vec![0f32; m * blocks]);
    for rr in 0..m {
        for b in 0..blocks {
            let base = rr * k + b * 32;
            let (bd, blo) = fit_q2_block(&w[base..base + 32]);
            d[rr * blocks + b] = bd;
            lo[rr * blocks + b] = blo;
            let inv = if bd != 0.0 { 1.0 / bd } else { 0.0 };
            for j in 0..32 {
                codes[base + j] = (((w[base + j] - blo) * inv).round().clamp(0.0, 3.0)) as u8;
            }
        }
    }
    let mut p = q2_chart(&codes, &d, &lo, m, k);
    // **Also build the GPU face.** `q2_chart` emits only `rowq2` — the CPU row-major 2-bit face —
    // so a Bonsai model loaded fine and then `GpuDecode::new` refused it with "words/dm empty".
    // The device chart is col-major by row with `pack` codes per u32 in k order, exactly as
    // `pack::pack_proj_for` writes it: `words[(kk/pack)*m + r] |= q << ((kk%pack)*width)`, and one
    // f16-packed `(d, lo)` word per (block, row) at `dm[b*m + r]`. Same expression, so the
    // ternary path and the generic packer cannot drift.
    const PACK: usize = 16; // Q2: 16 codes per u32
    const WIDTH: u32 = 2;
    let mut words = vec![0u32; m * k / PACK];
    let mut dmw = vec![0u32; m * blocks];
    for r in 0..m {
        for b in 0..blocks {
            let dv = f32_to_f16(d[r * blocks + b]) as u32;
            let lv = f32_to_f16(lo[r * blocks + b]) as u32;
            dmw[b * m + r] = dv | (lv << 16);
            for j in 0..32 {
                let kk = b * 32 + j;
                let q = codes[r * k + kk] as u32;
                words[(kk / PACK) * m + r] |= q << ((kk % PACK) as u32 * WIDTH);
            }
        }
    }
    p.words = words;
    p.dm = dmw;
    p
}

/// Pack a Bonsai-style NATIVE ternary weight (`.weight` ∈ {−1,0,1} + per-ROW `.scales`) into the 2-bit
/// chart — EXACT (trit·scale lands on 3 of the 4 q2 code points, no requant). trit→code {0,1,2},
/// d=scale, lo=−scale ⇒ d·code+lo = scale·(code−1) = scale·trit. The per-row scale broadcasts to every
/// 32-block of the row.
pub fn bonsai_q2_proj(trits: &[f32], scales: &[f32], m: usize, k: usize) -> Proj {
    assert_eq!(trits.len(), m * k);
    assert_eq!(scales.len(), m);
    let blocks = k / 32;
    let mut codes = vec![0u8; m * k];
    let (mut d, mut lo) = (vec![0f32; m * blocks], vec![0f32; m * blocks]);
    for i in 0..m {
        let s = scales[i];
        for b in 0..blocks {
            d[i * blocks + b] = s;
            lo[i * blocks + b] = -s;
        }
        for j in 0..k {
            codes[i * k + j] = (trits[i * k + j].round().clamp(-1.0, 1.0) as i32 + 1) as u8;
        }
    }
    let mut p = q2_chart(&codes, &d, &lo, m, k);
    // **Also build the GPU face.** `q2_chart` emits only `rowq2` — the CPU row-major 2-bit face —
    // so a Bonsai model loaded fine and then `GpuDecode::new` refused it with "words/dm empty".
    // The device chart is col-major by row with `pack` codes per u32 in k order, exactly as
    // `pack::pack_proj_for` writes it: `words[(kk/pack)*m + r] |= q << ((kk%pack)*width)`, and one
    // f16-packed `(d, lo)` word per (block, row) at `dm[b*m + r]`. Same expression, so the
    // ternary path and the generic packer cannot drift.
    const PACK: usize = 16; // Q2: 16 codes per u32
    const WIDTH: u32 = 2;
    let mut words = vec![0u32; m * k / PACK];
    let mut dmw = vec![0u32; m * blocks];
    for r in 0..m {
        for b in 0..blocks {
            let dv = f32_to_f16(d[r * blocks + b]) as u32;
            let lv = f32_to_f16(lo[r * blocks + b]) as u32;
            dmw[b * m + r] = dv | (lv << 16);
            for j in 0..32 {
                let kk = b * 32 + j;
                let q = codes[r * k + kk] as u32;
                words[(kk / PACK) * m + r] |= q << ((kk % PACK) as u32 * WIDTH);
            }
        }
    }
    p.words = words;
    p.dm = dmw;
    p
}

// ── SUPERBLOCK ternary carrier (`rowq2s` + `dsb`) ────────────────────────────────────────────────
//
// WHY THIS FORMAT EXISTS, in the two numbers that named it:
//
//  1. INSTRUCTION DENSITY. The per-32 affine chart pays a scale broadcast AND a `lo·Σx` epilogue term
//     every 32 MACs; `ggml_vec_dot_tq2_0_q8_K` pays one broadcast and one offset every 256 and is the
//     densest kernel in the reference (0.1719 instr/MAC against our 0.3750). That difference is the
//     FORMAT, not the kernel: nothing an unpack can do removes a per-32-block float.
//  2. BITS/WEIGHT. Two f16 per 32 weights is 1.0000 bits/weight of scale metadata. One f16 per 256 is
//     0.0625. On a natively-ternary checkpoint the chart goes 3.0000 → 2.0625 bpw, and decode is
//     bandwidth-bound (tok/s ≈ mem_bw / model_bytes), so that is a decode win as well as an issue win.
//
// WHAT IT COSTS. A 256-wide scale has 8× less dynamic range to spend than a 32-wide one. For a
// NATIVELY ternary tensor that costs exactly nothing — `native_ternary_zero_residual` /
// `q2_chart_exact` (sanguine `Closures/Engineering/TernaryDP4A.lean` §10–§11) says `w = trit·s` lands
// on the symmetric chart `d·code + lo = s·(code − 1)` with ZERO residual at the three code points, and
// that argument never mentions the block width: it only needs `s` to be constant wherever the trits
// were defined against it. Bonsai's scale is per-OUTPUT-ROW, so it is constant over any partition of
// the row, per-32 or per-256 alike. For a tensor that is NOT natively ternary the coarser scale is a
// real loss and is measured, not assumed (`examples/q2sb_check`, and bits/token through `prec_tps`).

/// Weights per superblock scale in the `rowq2s` carrier — llama.cpp's `QK_K`, and the width that buys
/// `block_tq2_0`'s 2.0625 bpw.
pub const Q2SB_SUPER: usize = 256;
/// Weights per PLANE UNIT: 128 weights in 32 bytes, four 32-wide 2-bit planes. The unpack granule.
pub const Q2SB_UNIT: usize = 128;

/// Superblock scales per row for width `k`. `k` must be a multiple of [`Q2SB_UNIT`]; when `k/128` is
/// odd the final superblock covers a single 128-weight unit (`k = 896` ⇒ 7 units ⇒ 4 scales, so the
/// scale stream is 0.0714 bits/weight there rather than the 0.0625 a multiple of 256 gets).
pub fn q2sb_scales_per_row(k: usize) -> usize {
    k.div_ceil(Q2SB_SUPER)
}

/// Does width `k` admit the superblock carrier at all? Both models this serves are clear
/// (qwen2.5-0.5b: 896 and 4864; Bonsai-0.5B: 1536 and 4096 — all multiples of 128), but a width that
/// is not is a silent-wrong-answer trap, so the packers return the per-32 chart instead of asserting.
pub fn q2sb_fits(k: usize) -> bool {
    k.is_multiple_of(Q2SB_UNIT)
}

/// Lay `{0,1,2}` ternary codes + one scale per 256 into the superblock chart. Byte `i` of a 128-weight
/// unit holds weight `unit·128 + 32p + i` at bit offset `2p` (see [`Proj::rowq2s`]).
///
/// **The scale is NOT guarded away from zero, unlike [`q2_chart`].** That guard exists there because
/// the affine chart's `lo` is a second, independently-rounded stream: `d = 0` paired with `lo = −s`
/// would dequantize every code to `−s`. Here the chart is `s·(code − 1)` with ONE stream, so `s = 0`
/// reproduces the all-but-zero block it came from — which is the *correct* answer for a block whose
/// absmean underflows f16, and strictly better than promoting it to `s = 1` (that would turn ±1 trits
/// of magnitude ~1e-8 into ±1.0).
fn q2sb_chart(codes: &[u8], s: &[f32], m: usize, k: usize) -> Proj {
    assert!(q2sb_fits(k), "superblock chart needs k % 128 == 0");
    let nsb = q2sb_scales_per_row(k);
    let mut rowq2s = vec![0u8; m * k / 4];
    let mut dsb = vec![0u16; m * nsb];
    let mut cpu = vec![0f32; m * k];
    for r in 0..m {
        for sb in 0..nsb {
            dsb[r * nsb + sb] = f32_to_f16(s[r * nsb + sb]);
        }
        for j in 0..k {
            let c = codes[r * k + j];
            debug_assert!(c <= 2, "superblock chart is TERNARY: code 3 never occurs");
            let (unit, inu) = (j / Q2SB_UNIT, j % Q2SB_UNIT);
            rowq2s[r * (k / 4) + unit * 32 + (inu % 32)] |= c << (2 * (inu / 32));
            cpu[r * k + j] = f16_to_f32(dsb[r * nsb + j / Q2SB_SUPER]) * (c as f32 - 1.0);
        }
    }
    Proj {
        cb: Vec::new(),
        cbc: Vec::new(),
        cbs: Vec::new(),
        cbs32: Vec::new(),
        words: vec![],
        dm: vec![],
        dmf: vec![],
        rowq: vec![],
        rowq2: vec![],
        rowq2s,
        dsb,
        qsub: vec![],
        qsup: vec![],
        rowh: vec![],
        dfr: vec![],
        lofr: vec![],
        cpu,
        m,
        k,
        rown: vec![],
        rown_ty: 0,
        planes: vec![],
        pq2: None,
    }
}

/// FAST superblock ternary pack — the [`tern3_pack_q2_naive`] rule at 256-weight granularity.
///
/// The scale is `Σ|w| / nnz` over the SUPERBLOCK, with the same nonzero denominator and for the same
/// reason: for a fixed trit pattern `t ∈ {−1,0,+1}`, `argmin_d Σ(wᵢ − d·tᵢ)² = Σ|wᵢ|/Σtᵢ²= Σ|wᵢ|/nnz`.
/// Dividing by 256 instead would shrink every magnitude by the sparsity factor exactly as dividing by
/// 32 did (0.58× on Bonsai, residual to 6.5e-1) — the block width does not change that argument, so
/// the wider block inherits the fix rather than needing its own.
pub fn tern3_pack_q2sb_naive(w: &[f32], m: usize, k: usize) -> Proj {
    if !q2sb_fits(k) {
        return tern3_pack_q2_naive(w, m, k);
    }
    let nsb = q2sb_scales_per_row(k);
    let mut codes = vec![1u8; m * k];
    let mut s = vec![0f32; m * nsb];
    for r in 0..m {
        for sb in 0..nsb {
            let (lo, hi) = (sb * Q2SB_SUPER, ((sb + 1) * Q2SB_SUPER).min(k));
            let base = r * k;
            let (mut sum, mut nnz) = (0f32, 0usize);
            for j in lo..hi {
                let a = w[base + j].abs();
                if a > 0.0 {
                    sum += a;
                    nnz += 1;
                }
            }
            // The superblock chart is TERNARY by contract (`q2sb_chart` asserts `c <= 2`), so the
            // only free parameter is the scale — but absmean is the wrong one for a PRETRAINED
            // block, and `[Q2-CARRIER]` measured this carrier at 17.69 bits/token, also past
            // uniform. Given the trit assignment the L2-optimal scale is the projection
            // `s = Σ w·t / Σ t²` (the same one-parameter fold, solved rather than assumed), so
            // alternate assign/solve from the absmean start and keep the best by squared error.
            // The absmean is candidate 0, so this cannot be worse — and a natively-ternary block
            // still scores exactly 0 there, keeping `native_ternary_zero_residual`.
            let sc0 = if nnz > 0 { sum / nnz as f32 } else { 1.0 };
            let blk = &w[base + lo..base + hi];
            let sse = |sv: f32| -> f32 {
                let inv = if sv != 0.0 { 1.0 / sv } else { 0.0 };
                blk.iter()
                    .map(|&x| {
                        let r = sv * (x * inv).round().clamp(-1.0, 1.0) - x;
                        r * r
                    })
                    .sum()
            };
            let (mut sc, mut best) = (sc0, sse(sc0));
            let mut cur = sc0;
            for _ in 0..4 {
                let inv = if cur != 0.0 { 1.0 / cur } else { 0.0 };
                let (mut num, mut den) = (0f64, 0f64);
                for &x in blk {
                    let t = (x * inv).round().clamp(-1.0, 1.0) as f64;
                    num += t * x as f64;
                    den += t * t;
                }
                if den <= 0.0 {
                    break;
                }
                let cand = (num / den) as f32;
                if !cand.is_finite() || cand <= 0.0 {
                    break;
                }
                let e = sse(cand);
                if e < best {
                    best = e;
                    sc = cand;
                }
                if (cand - cur).abs() <= 1e-9 * cur.abs().max(1e-9) {
                    break;
                }
                cur = cand;
            }
            s[r * nsb + sb] = sc;
            let inv = if sc != 0.0 { 1.0 / sc } else { 0.0 };
            for j in lo..hi {
                codes[base + j] = ((w[base + j] * inv).round().clamp(-1.0, 1.0) as i32 + 1) as u8;
            }
        }
    }
    q2sb_chart(&codes, &s, m, k)
}

/// [`bonsai_q2_proj`] on the superblock chart: the learned per-ROW scale broadcast to every superblock
/// of the row. Still EXACT (`native_ternary_zero_residual`) — a per-row scale is constant over any
/// partition of the row, so widening the partition cannot introduce residual.
pub fn bonsai_q2sb_proj(trits: &[f32], scales: &[f32], m: usize, k: usize) -> Proj {
    assert_eq!(trits.len(), m * k);
    assert_eq!(scales.len(), m);
    if !q2sb_fits(k) {
        return bonsai_q2_proj(trits, scales, m, k);
    }
    let nsb = q2sb_scales_per_row(k);
    let mut codes = vec![0u8; m * k];
    let mut s = vec![0f32; m * nsb];
    for i in 0..m {
        for sb in 0..nsb {
            s[i * nsb + sb] = scales[i];
        }
        for j in 0..k {
            codes[i * k + j] = (trits[i * k + j].round().clamp(-1.0, 1.0) as i32 + 1) as u8;
        }
    }
    q2sb_chart(&codes, &s, m, k)
}

/// `SERVEFOLD_Q2SB` — route the 2-bit packers to the SUPERBLOCK chart. Read once (a `getenv` per
/// tensor takes the env lock); off by default, so the per-32 carrier stays the shipped path until the
/// superblock one is proven better on every axis.
pub fn q2sb_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("SERVEFOLD_Q2SB").is_some())
}

/// Pack a FULL-PRECISION [m,k] tensor (f32 view of the checkpoint's bf16) into the row-major **f16**
/// serving chart (`rowh`) — the first-class CPU path for unquantized tensors (Bonsai's embed/lm_head).
/// bf16→f16 is EXACT for every weight in f16's normal range (f16 has 10 mantissa bits to bf16's 7);
/// only |w| < 2^−14 rounds (subnormal) and |w| > 65504 saturates — neither occurs in a trained head.
/// `mirror` keeps the f32 dequant for gather faces (the embed row read); the lm head drops it (the
/// old serving path read that 4 B/weight mirror through the reference dispatch — half the bandwidth
/// AND the retired path).
pub fn f16_row_proj(w: &[f32], m: usize, k: usize, mirror: bool) -> Proj {
    assert_eq!(w.len(), m * k);
    let rowh: Vec<u16> = w.iter().map(|&v| f32_to_f16(v)).collect();
    let cpu = if mirror {
        rowh.iter().map(|&h| f16_to_f32(h)).collect()
    } else {
        vec![]
    };
    Proj {
        cb: Vec::new(),
        cbc: Vec::new(),
        cbs: Vec::new(),
        cbs32: Vec::new(),
        words: vec![],
        dm: vec![],
        dmf: vec![],
        rowq: vec![],
        rowq2: vec![],
        rowq2s: vec![],
        dsb: vec![],
        qsub: vec![],
        qsup: vec![],
        rowh,
        dfr: vec![],
        lofr: vec![],
        cpu,
        m,
        k,
        rown: vec![],
        rown_ty: 0,
        planes: vec![],
        pq2: None,
    }
}

/// The NullSeed ternary chart — a natively-ternary tensor (`trit ∈ {−1,0,+1}`, ONE per-tensor
/// scale) laid into the **Q4 chart exactly**: codes `{0,1,2}`, `d = s`, `lo = −s`, so the dequant
/// `d·q + lo = s·(q−1)` reproduces `trit·s` with zero residual (`native_ternary_zero_residual`).
/// The row-major CPU chart (`rowq`/`dfr`/`lofr` — what the AVX2 kernel streams) and the f32 mirror
/// carry the f32 scale EXACTLY; `dm`/`dmf` (the GPU/portable face) carry its f16 image.
pub fn nullseed_ternary_proj(trits: &[i8], scale: f32, m: usize, k: usize) -> Proj {
    assert_eq!(trits.len(), m * k);
    assert!(k.is_multiple_of(32), "the chart needs k % 32 == 0");
    let codes: Vec<u8> = trits.iter().map(|&t| (t + 1) as u8).collect();
    let blocks = k / 32;
    let d = vec![scale; m * blocks];
    let lo = vec![-scale; m * blocks];
    let mut p = q4_chart(&codes, &d, &lo, m, k);
    // the CPU scale stream is f16 (matches the GPU dm face); f16-round the ternary scale here too.
    let (sh, nsh) = (f32_to_f16(scale), f32_to_f16(-scale));
    for v in p.dfr.iter_mut() {
        *v = sh;
    }
    for v in p.lofr.iter_mut() {
        *v = nsh;
    }
    for (cv, &t) in p.cpu.iter_mut().zip(trits) {
        *cv = f32::from(t) * scale;
    }
    p
}

/// As [`nullseed_ternary_proj`] but with per-(row, 32-block) scales — the `gptq_ternary`
/// `levels=1` chart (`scales[row·blocks + b]`), the foldlm head's exact Q4 carrier.
pub fn ternary_block_proj(trits: &[i8], scales: &[f32], m: usize, k: usize) -> Proj {
    assert_eq!(trits.len(), m * k);
    assert!(k.is_multiple_of(32), "the chart needs k % 32 == 0");
    let blocks = k / 32;
    assert_eq!(scales.len(), m * blocks);
    let codes: Vec<u8> = trits.iter().map(|&t| (t + 1) as u8).collect();
    let lo: Vec<f32> = scales.iter().map(|&s| -s).collect();
    let mut p = q4_chart(&codes, scales, &lo, m, k);
    // f16 scale stream on the CPU faces (matches the GPU dm words)
    for (d, &s) in p.dfr.iter_mut().zip(scales) {
        *d = f32_to_f16(s);
    }
    for (l, &s) in p.lofr.iter_mut().zip(scales) {
        *l = f32_to_f16(-s);
    }
    for r in 0..m {
        for kk in 0..k {
            p.cpu[r * k + kk] = f32::from(trits[r * k + kk]) * scales[r * blocks + kk / 32];
        }
    }
    p
}

/// The public face of the CPU packed matvec (`W·x` on the chart, the decode hot loop) — for
/// serving non-Qwen architectures on the same carriers (e.g. the NullSeed byte-LM example).
pub fn proj_matvec(w: &Proj, x: &[f64]) -> Vec<f64> {
    cpu_matvec(w, x)
}

/// `SERVEFOLD_Q4_SUB8` — quantize the Q4 chart's per-32 `(d, lo)` to 8 bits against a per-ROW
/// super-scale, instead of storing two f16 per block.
///
/// The BYTES this would save are 0.5 bits/weight — our chart is 5.0 bits/weight for 4-bit codes
/// where `block_q4_K` is 4.5 — but nothing here changes a byte yet: the dial exists so the QUALITY
/// cost is measured before a layout and an AVX2 kernel are written against it. Off by default.
pub fn q4_sub8_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("SERVEFOLD_Q4_SUB8").is_some())
}

/// **The 3-bit rung** — affine per 32-block at 8 levels, the two-plane GPU chart, and a 4-bit CPU
/// row face.
///
/// `results/scale-ladder.md` is why this exists: measured on real FFN weights with every scheme's
/// metadata quantised as it ships, our 3-bit chart at 3.5 bpw scores **0.001839** against
/// llama.cpp IQ3_XXS's **0.001861** at 3.0625 — a tie — where the Q2 we serve is **2.32× worse**.
/// `results/vs-llamacpp-27b.md` adds the other half: our raw tok/s deficit against their Vulkan is
/// a FORMAT deficit, and at our own measured 620 GB/s their byte count is 60 tok/s.
///
/// **Three faces, and they are not the same width.**
/// * `words` — [`q3_planes_gpu_chart`]'s two planes, **3.0 bits/weight**, what the device reads.
/// * `rowq` — a 4-bit nibble row chart. The codes are 0..7 so they FIT a nibble exactly; this is
///   the same values at a wider storage, which is why `declared_cpu_face(Q3)` is `"rowq"` and why
///   the CPU matvec needs no new kernel. It costs a bit/weight of host RAM on a load that keeps
///   the CPU face and nothing on a `SERVEFOLD_GPU_FACE` load, which sheds it.
/// * `qsub`/`qsup` (or `dfr`/`lofr`) — the scale face, identical to every other chart carrier's.
///
/// The scale half is `q2_chart`'s, term for term, including its recorded cost: the codes are chosen
/// against the EXACT `(d, lo)` and the sub-scale rounding then biases every weight by up to ~1/510.
pub fn tern3_pack_q3_naive(w: &[f32], m: usize, k: usize) -> Proj {
    assert_eq!(w.len(), m * k);
    assert!(k.is_multiple_of(32), "the 3-bit chart is per-32-block");
    let blocks = k / 32;
    let mut codes = vec![0u8; m * k];
    let (mut d, mut lo) = (vec![0f32; m * blocks], vec![0f32; m * blocks]);
    for rr in 0..m {
        for b in 0..blocks {
            let base = rr * k + b * 32;
            let blk = &w[base..base + 32];
            // **A SOLVE, not a span.** This spanned `[min, max]` over 8 levels, which is the
            // weakest fit available — and Q3 carries `qkv`/`o`/`down`/`lm`, i.e. most of the served
            // 27B. `fit_affine_lsq` is the alternating least squares seeded from that same span, so
            // it can only improve on it: −20.0 % block error at 3-bit over 219 904 real blocks
            // (`results/imatrix-is-the-fit.md`), with no calibration data and no imatrix.
            let (dd, mn) = fit_affine_lsq(blk, 7.0);
            let dd = dd.max(f32::MIN_POSITIVE);
            d[rr * blocks + b] = dd;
            lo[rr * blocks + b] = mn;
            for j in 0..32 {
                codes[base + j] = ((blk[j] - mn) / dd).round().clamp(0.0, 7.0) as u8;
            }
        }
    }

    let two_level = q4_sub8_enabled();
    let mut rowq = vec![0u8; m * k / 2];
    let mut cpu = vec![0f32; m * k];
    let (mut dfr, mut lofr) = (vec![0u16; m * blocks], vec![0u16; m * blocks]);
    let (mut qsub, mut qsup) = if two_level {
        (vec![0u8; m * blocks * 2], vec![0u16; m * 2])
    } else {
        (Vec::new(), Vec::new())
    };
    let mut dmw = vec![0u32; m * blocks];
    for rr in 0..m {
        let (mut dsup, mut losup) = (1f32, 1f32);
        if two_level {
            let (mut dmax, mut lomax) = (0f32, 0f32);
            for b in 0..blocks {
                dmax = dmax.max(d[rr * blocks + b].abs());
                lomax = lomax.max(lo[rr * blocks + b].abs());
            }
            dsup = f16_to_f32(f32_to_f16(dmax / 255.0)).max(f32::MIN_POSITIVE);
            losup = f16_to_f32(f32_to_f16(lomax / 127.0)).max(f32::MIN_POSITIVE);
            qsup[rr * 2] = f32_to_f16(dsup);
            qsup[rr * 2 + 1] = f32_to_f16(losup);
        }
        for b in 0..blocks {
            let (dd, lo0) = if two_level {
                let d8 = (d[rr * blocks + b] / dsup).round().clamp(1.0, 255.0) as u8;
                let l8 = (lo[rr * blocks + b] / losup).round().clamp(-127.0, 127.0) as i8;
                qsub[(rr * blocks + b) * 2] = d8;
                qsub[(rr * blocks + b) * 2 + 1] = l8 as u8;
                (d8 as f32 * dsup, l8 as f32 * losup)
            } else {
                let d0 = f16_to_f32(f32_to_f16(d[rr * blocks + b]));
                (
                    if d0 == 0.0 { 1.0 } else { d0 },
                    f16_to_f32(f32_to_f16(lo[rr * blocks + b])),
                )
            };
            if !two_level {
                dfr[rr * blocks + b] = f32_to_f16(dd);
                lofr[rr * blocks + b] = f32_to_f16(lo0);
            }
            // the GPU scale face is f16 (d, lo) per (block, row) either way — `tl_face` swaps the
            // buffer for `qsub`/`qsup` at upload, exactly as it does for Q4 and Q2
            dmw[b * m + rr] = u32::from(f32_to_f16(dd)) | (u32::from(f32_to_f16(lo0)) << 16);
            let cbase = rr * k + b * 32;
            for j in 0..32 {
                cpu[cbase + j] = dd * f32::from(codes[cbase + j]) + lo0;
                // 4-bit row chart: two codes per byte, low nibble first — `rowq`'s convention
                let idx = (cbase + j) / 2;
                if (cbase + j).is_multiple_of(2) {
                    rowq[idx] |= codes[cbase + j];
                } else {
                    rowq[idx] |= codes[cbase + j] << 4;
                }
            }
        }
    }
    Proj {
        cb: Vec::new(),
        cbc: Vec::new(),
        cbs: Vec::new(),
        cbs32: Vec::new(),
        words: nous::gpu::simt::q3_planes_gpu_chart(&codes, m, k),
        dm: dmw,
        dmf: vec![],
        rowq,
        rowq2: vec![],
        rowq2s: vec![],
        dsb: vec![],
        qsub,
        qsup,
        rowh: vec![],
        dfr: if two_level { Vec::new() } else { dfr },
        lofr: if two_level { Vec::new() } else { lofr },
        cpu,
        m,
        k,
        rown: vec![],
        rown_ty: 0,
        planes: vec![],
        pq2: None,
    }
}

/// **Q4_K passthrough chart** — the file's OWN 4-bit codes and per-32 (sc, mn) scales, repacked
/// into the row-chart faces (`rowq` + f16 `dfr`/`lofr`) with no re-quantization: the served
/// weight is the file weight up to the two f16 scale folds (~0.05%). File-precision serving for
/// the experts: re-quantizing the file's Q4_K gate/up through the min/max chart added ~9% weight
/// RMS on top of the file's own ~1.5%, and at 35B that error alone flipped the boundary
/// prediction to whitespace (2026-12-07 taps; see load_model_qwen4exp_gguf).
///
/// Value identity: the file's weight is `d·sc·q − dmin·mn` with q ∈ 0..15, the chart's is
/// `d_b·q + lo_b` — so `d_b = d·sc` and `lo_b = −dmin·mn` reproduce it exactly, and the nibbles
/// repack 1:1 (per 64-group `j4`, chart block `2·j4` reads the group's LOW nibbles, `2·j4+1` the
/// HIGH nibbles, both from the same 32 bytes).
pub fn q4k_passthrough(
    g: &crate::serve::gguf::Gguf,
    name: &str,
    elem_off: u64,
    n_elem: u64,
    k: usize,
) -> Result<Proj, String> {
    let (ty, raw) = g.raw_range(name, elem_off, n_elem)?;
    if ty != crate::serve::gguf::GGML_TYPE_Q4_K {
        return Err(format!(
            "{name}: passthrough needs Q4_K, got {}",
            crate::serve::gguf::ggml_type_name(ty)
        ));
    }
    q4k_passthrough_raw(name, raw, k)
}

/// [`q4k_passthrough`]'s body over slab bytes already read (the tier fetch's `slab_raw` pread),
/// so a fetched expert packs 1:1 like the resident one from ONE implementation. Same checks on
/// the raw length: `k` a multiple of 256, `raw` exactly `n_elem/256·144` bytes.
pub fn q4k_passthrough_raw(name: &str, raw: Vec<u8>, k: usize) -> Result<Proj, String> {
    use crate::serve::gguf::q4k_scale_min;
    const BB: usize = 144; // a Q4_K block: d, dmin, scales[12], qs[128]
    if !k.is_multiple_of(256) || !raw.len().is_multiple_of(BB) {
        return Err(format!(
            "{name}: passthrough needs whole 256-blocks (row width {k}, {} raw bytes)",
            raw.len()
        ));
    }
    let m = raw.len() / (k / 256) / BB;
    let sb_per_row = k / 256;
    let blocks = k / 32;
    let mut rowq = vec![0u8; m * k / 2];
    let mut dfr = vec![0u16; m * blocks];
    let mut lofr = vec![0u16; m * blocks];
    for r in 0..m {
        for sb in 0..sb_per_row {
            let at = (r * sb_per_row + sb) * BB;
            let blk = &raw[at..at + BB];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
            let qs = &blk[16..144];
            for j4 in 0u8..4 {
                for half in 0u8..2 {
                    let gidx = j4 as usize * 2 + half as usize; // the 32-group within the superblock
                    let b = sb * 8 + gidx; // the row's chart block
                    let (sc, mn) = q4k_scale_min(scales, gidx);
                    dfr[r * blocks + b] = f32_to_f16(d * f32::from(sc));
                    lofr[r * blocks + b] = f32_to_f16(-(dmin * f32::from(mn)));
                    let shift = if half == 0 { 0 } else { 4 };
                    let base = b * 16;
                    for jj in 0..16usize {
                        let lo_c = (qs[j4 as usize * 32 + jj] >> shift) & 0xF;
                        let hi_c = (qs[j4 as usize * 32 + 16 + jj] >> shift) & 0xF;
                        rowq[r * (k / 2) + base + jj] = lo_c | (hi_c << 4);
                    }
                }
            }
        }
    }
    Ok(Proj {
        cb: vec![],
        cbc: vec![],
        cbs: vec![],
        cbs32: vec![],
        words: vec![],
        dm: vec![],
        dmf: vec![],
        rowq,
        rowq2: vec![],
        rowq2s: vec![],
        dsb: vec![],
        qsub: vec![],
        qsup: vec![],
        rowh: vec![],
        dfr,
        lofr,
        cpu: vec![],
        m,
        k,
        rown: vec![],
        rown_ty: 0,
        planes: vec![],
        pq2: None,
    })
}

/// **The native face packer** — a Q5_K / Q6_K / Q8_0 / IQ4_XS / IQ4_NL slab served from its OWN block
/// bytes, VERBATIM (`Proj::rown`). Where [`q4k_passthrough`] repacks Q4_K 1:1 into the row-chart
/// faces (the file's codes are the chart's codes), the K-quants' own layouts are already exactly
/// what apeiron's `q8act_*_row_fast` kernels stream, and the IQ4 blocks are exactly what the nous
/// iq4 carrier's row dot folds (`iq4_carrier::iq4_rows`, Orca item 710) — so the face is the file:
/// a copy of the bytes, no decode, no repack, no scale fold, zero added weight error. Re-quantizing
/// this slab into the min/max chart measured ~+8% weight RMS (the Q5_K `ffn_down_exps` that broke
/// the decode); holding it f16 measured ~0.02% but at 2 B/weight (+12.6 GB resident on the real
/// file).
///
/// `raw` is the slab's storage (`Gguf::raw_range`), `m·k` elements, `k` a multiple of the
/// family's block width. `mirror` keeps the caller's f32 dequant as the reference face (tests);
/// serving drops it.
pub fn native_face_proj(
    name: &str,
    ggml_type: u32,
    raw: Vec<u8>,
    m: usize,
    k: usize,
    mirror: bool,
    cpu: &[f32],
) -> Result<Proj, String> {
    use crate::serve::gguf::{
        block_geom, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
        GGML_TYPE_Q8_0,
    };
    if !matches!(
        ggml_type,
        GGML_TYPE_Q5_K | GGML_TYPE_Q6_K | GGML_TYPE_Q8_0 | GGML_TYPE_IQ4_XS | GGML_TYPE_IQ4_NL
    ) {
        return Err(format!(
            "{name}: native face needs Q5_K/Q6_K/Q8_0/IQ4_XS/IQ4_NL, got {} ({ggml_type})",
            crate::serve::gguf::ggml_type_name(ggml_type)
        ));
    }
    let (qk, bb) = block_geom(ggml_type).expect("block_geom above");
    if !k.is_multiple_of(qk) {
        return Err(format!("{name}: row width {k} is not whole {qk}-blocks"));
    }
    let want = m * (k / qk) * bb;
    if raw.len() != want {
        return Err(format!(
            "{name}: native face holds {} B, want {want} for {m} rows of {k}",
            raw.len()
        ));
    }
    if mirror && cpu.len() != m * k {
        return Err(format!(
            "{name}: native mirror holds {} elements, want {}",
            cpu.len(),
            m * k
        ));
    }
    Ok(Proj {
        cb: vec![],
        cbc: vec![],
        cbs: vec![],
        cbs32: vec![],
        words: vec![],
        dm: vec![],
        dmf: vec![],
        rowq: vec![],
        rowq2: vec![],
        rowq2s: vec![],
        dsb: vec![],
        qsub: vec![],
        qsup: vec![],
        rowh: vec![],
        dfr: vec![],
        lofr: vec![],
        rown: raw,
        rown_ty: ggml_type,
        cpu: if mirror { cpu.to_vec() } else { vec![] },
        m,
        k,
        planes: vec![],
        pq2: None,
    })
}

/// **The GPU face, built at insert from the file's bytes** — the col-major `(words, dm)` DP4A
/// chart the device gemvs read ([`Carrier::Q4`]), converted FROM the Q4_K passthrough face.
/// The VRAM pool's admission ([`crate::serve::gpu_pool::host_expert_charts`], feature `gpu`)
/// calls this so a pooled expert's device buffers carry exactly the codes the CPU serves: the
/// file's nibbles scatter 1:1 (the chart word at `(kk/8)·m + r`, shift `(kk%8)·4`, holds the
/// same 4-bit code the face's `rowq` nibble does), and `dm` carries the face's OWN `(dfr,
/// lofr)` pair rearranged col-major — nothing re-quantizes, the same two f16 scale folds the
/// passthrough makes are the only distance to the file.
pub fn q4k_gpu_chart(p: &Proj) -> Result<(Vec<u32>, Vec<u32>), String> {
    let (m, k) = (p.m, p.k);
    let blocks = k / 32;
    if !k.is_multiple_of(32)
        || p.rowq.len() != m * (k / 2)
        || p.dfr.len() != m * blocks
        || p.lofr.len() != m * blocks
    {
        return Err(format!(
            "passthrough face {}x{}: rowq {}/{} B, dfr/lofr {}/{} — not a whole Q4_K face",
            m,
            k,
            p.rowq.len(),
            m * (k / 2),
            p.dfr.len(),
            m * blocks
        ));
    }
    let mut words = vec![0u32; m * (k / 8)];
    let mut dm = vec![0u32; m * blocks];
    for r in 0..m {
        let rq = &p.rowq[r * (k / 2)..(r + 1) * (k / 2)];
        for b in 0..blocks {
            dm[b * m + r] =
                (u32::from(p.dfr[r * blocks + b])) | (u32::from(p.lofr[r * blocks + b]) << 16);
            let base = b * 16;
            for j in 0..16usize {
                let byte = u32::from(rq[base + j]);
                // the face's own pairing: byte j of the 32-block holds weight j LOW, weight
                // j+16 HIGH (llama.cpp's byte plane — `q4k_passthrough_raw` wrote it so)
                let kl = b * 32 + j;
                let kh = b * 32 + 16 + j;
                words[(kl / 8) * m + r] |= (byte & 0xF) << ((kl % 8) * 4);
                words[(kh / 8) * m + r] |= (byte >> 4) << ((kh % 8) * 4);
            }
        }
    }
    Ok((words, dm))
}

/// **The GPU face, built at insert from the file's bytes** — the col-major `(words, dm)` DP4A
/// chart at the [`Carrier::Q8`] packing, converted FROM the native face ([`native_face_proj`],
/// the file's own block bytes VERBATIM). The VRAM pool's admission calls this so a pooled
/// expert serves its FILE weights on the device: each block's codes re-base to unsigned
/// `0..=255` (the DP4A dot reads code bytes unsigned, `w = d·code + lo` per 32-block), `d`
/// folds f16, `lo` is the negative leg. Nothing re-quantizes; the only distance to the file is
/// the f16 fold of `d` (and `dmin`'s leg) — the same fold class the passthrough makes.
///
/// Q8_0 is exact outright (`lo = −128·d` is an exponent shift). **Q6_K is REFUSED**: its
/// scales run per 16 weights and the chart's `(d, lo)` is per 32, so no exact chart exists —
/// the admission prints "stays CPU" rather than serve wrong weights.
pub fn native_gpu_chart(p: &Proj) -> Result<(Vec<u32>, Vec<u32>), String> {
    use crate::serve::gguf::{q4k_scale_min, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0};
    let (m, k) = (p.m, p.k);
    if p.rown.is_empty() || p.rown_ty == 0 {
        return Err(format!("{m}x{k}: no native face to convert"));
    }
    if !k.is_multiple_of(32) {
        return Err(format!("{m}x{k}: row width is not whole 32-blocks"));
    }
    let blocks = k / 32;
    let mut words = vec![0u32; m * (k / 4)];
    let mut dm = vec![0u32; m * blocks];
    match p.rown_ty {
        GGML_TYPE_Q8_0 => {
            if !k.is_multiple_of(32) || p.rown.len() != m * blocks * 34 {
                return Err(format!(
                    "{m}x{k}: native Q8_0 holds {} B, want {}",
                    p.rown.len(),
                    m * blocks * 34
                ));
            }
            for (t, blk) in p.rown.chunks_exact(34).enumerate() {
                let (r, b) = (t / blocks, t % blocks);
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                // code = q + 128 re-bases the file's signed i8 to unsigned 0..=255 — the
                // byte XOR 0x80, exactly; lo = −128·d folds to f16 EXACTLY (exponent shift)
                dm[b * m + r] = (f32_to_f16(d) as u32) | (u32::from(f32_to_f16(-128.0 * d)) << 16);
                for (j, &qb) in blk[2..].iter().enumerate() {
                    let kk = b * 32 + j;
                    words[(kk / 4) * m + r] |= u32::from(qb ^ 0x80) << ((kk % 4) * 8);
                }
            }
        }
        GGML_TYPE_Q5_K => {
            const BB: usize = 176; // d, dmin, scales[12], qh[32], ql[128] — one 256 super-block
            if p.rown.len() != m * (blocks / 8) * BB {
                return Err(format!(
                    "{m}x{k}: native Q5_K holds {} B, want {}",
                    p.rown.len(),
                    m * (blocks / 8) * BB
                ));
            }
            for (t, blk) in p.rown.chunks_exact(BB).enumerate() {
                let r = t / (blocks / 8);
                let sb = t % (blocks / 8);
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales: &[u8; crate::serve::gguf::K_SCALE_SIZE] =
                    blk[4..16].try_into().unwrap();
                let qh = &blk[16..48];
                let ql = &blk[48..176];
                for b64 in 0..4usize {
                    // the same two-scale walk `dequant_q5_k_block` runs: group `2·b64` serves
                    // the 32-block at `sb·8 + 2·b64`, group `2·b64 + 1` the one after
                    let (sl, ml) = q4k_scale_min(scales, 2 * b64);
                    let (sh, mh) = q4k_scale_min(scales, 2 * b64 + 1);
                    let bl = sb * 8 + 2 * b64;
                    let bh = bl + 1;
                    dm[bl * m + r] = (f32_to_f16(d * f32::from(sl)) as u32)
                        | (u32::from(f32_to_f16(-(dmin * f32::from(ml)))) << 16);
                    dm[bh * m + r] = (f32_to_f16(d * f32::from(sh)) as u32)
                        | (u32::from(f32_to_f16(-(dmin * f32::from(mh)))) << 16);
                    let u1 = 1u32 << (2 * b64);
                    let u2 = 2u32 << (2 * b64);
                    for l in 0..32usize {
                        let q = ql[32 * b64 + l];
                        let q1 = u32::from(q & 0xF) + 16 * u32::from(u32::from(qh[l]) & u1 != 0);
                        let q2 = u32::from(q >> 4) + 16 * u32::from(u32::from(qh[l]) & u2 != 0);
                        let kl = bl * 32 + l;
                        let kh = bh * 32 + l;
                        words[(kl / 4) * m + r] |= q1 << ((kl % 4) * 8);
                        words[(kh / 4) * m + r] |= q2 << ((kh % 4) * 8);
                    }
                }
            }
        }
        other => {
            return Err(format!(
                "{m}x{k}: native type {other} has no exact per-32 GPU chart (Q6_K's scales run \
                 per 16) — the expert stays CPU"
            ));
        }
    }
    Ok((words, dm))
}

#[cfg(test)]
mod gpu_face_tests {
    use super::*;
    use crate::serve::gguf::{
        dequant_q4_k_block, dequant_q5_k_block, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
        Q6_K_BLOCK_BYTES, QK_K,
    };

    /// xorshift64 — no `rand` dependency for a fixture.
    struct Xs(u64);

    impl Xs {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn byte(&mut self) -> u8 {
            (self.next() >> 56) as u8
        }
    }

    /// One chart weight decoded the way the GPU dot reads it: `w = d·code + lo` per 32-block,
    /// `pack` codes per word at `32/pack` bits.
    fn chart_weight(words: &[u32], dm: &[u32], m: usize, pack: usize, r: usize, kk: usize) -> f64 {
        let b = kk / 32;
        let width = 32 / pack;
        let mask = if width == 4 { 0xFu32 } else { 0xFFu32 };
        let code = (words[(kk / pack) * m + r] >> ((kk % pack) * width)) & mask;
        let dmp = dm[b * m + r];
        let d = f16_to_f32((dmp & 0xFFFF) as u16) as f64;
        let lo = f16_to_f32((dmp >> 16) as u16) as f64;
        d * f64::from(code) + lo
    }

    /// **THE PASSTHROUGH'S GPU CHART IS THE PASSTHROUGH FACE** — the same nibbles and the same
    /// `(d, lo)` f16 pair the face serves, rearranged to the col-major chart; the decoded chart
    /// weight is the file weight within the two f16 scale folds.
    #[test]
    fn q4k_gpu_chart_matches_the_passthrough_face() {
        let (m, k) = (4usize, 256usize);
        let blocks = k / 32;
        let mut rng = Xs(0xA11C_E001);
        let mut raw = vec![0u8; m * (k / 256) * 144];
        for chunk in raw.chunks_exact_mut(144) {
            let d = f32_to_f16(0.0625 * (1.0 + (rng.byte() & 15) as f32));
            let dmin = f32_to_f16(0.03125 * (1.0 + (rng.byte() & 15) as f32));
            chunk[0..2].copy_from_slice(&d.to_le_bytes());
            chunk[2..4].copy_from_slice(&dmin.to_le_bytes());
            for byte in &mut chunk[4..] {
                *byte = rng.byte();
            }
        }
        let p = q4k_passthrough_raw("t", raw.clone(), k).unwrap();
        let (words, dm) = q4k_gpu_chart(&p).unwrap();
        // the dm word IS the face's own (dfr, lofr) pair, rearranged col-major
        for r in 0..m {
            for b in 0..blocks {
                assert_eq!(
                    dm[b * m + r],
                    u32::from(p.dfr[r * blocks + b]) | (u32::from(p.lofr[r * blocks + b]) << 16),
                    "dm mismatch at row {r} block {b}"
                );
            }
        }
        // the codes ARE the face's nibbles, read back per weight
        for r in 0..m {
            for b in 0..blocks {
                for j in 0..16usize {
                    let byte = p.rowq[r * (k / 2) + b * 16 + j];
                    let kl = b * 32 + j;
                    let kh = b * 32 + 16 + j;
                    assert_eq!(
                        (words[(kl / 8) * m + r] >> ((kl % 8) * 4)) & 0xF,
                        u32::from(byte & 0xF),
                        "low nibble mismatch at row {r} weight {kl}"
                    );
                    assert_eq!(
                        (words[(kh / 8) * m + r] >> ((kh % 8) * 4)) & 0xF,
                        u32::from(byte >> 4),
                        "high nibble mismatch at row {r} weight {kh}"
                    );
                }
            }
        }
        // and the decoded chart weight is the FILE weight within the folds' tolerance
        let mut blk = [0f32; QK_K];
        for (t, chunk) in raw.chunks_exact(144).enumerate() {
            dequant_q4_k_block(chunk, &mut blk);
            let r = t / (k / 256);
            let sb = t % (k / 256);
            for (i, &wf) in blk.iter().enumerate() {
                let kk = sb * 256 + i;
                let wc = chart_weight(&words, &dm, m, 8, r, kk);
                let dmp = dm[(kk / 32) * m + r];
                let d = f16_to_f32((dmp & 0xFFFF) as u16) as f64;
                let lo = f16_to_f32((dmp >> 16) as u16) as f64;
                let tol = (d.abs() * 16.0 + lo.abs()) * 2f64.powi(-10) + 1e-6;
                assert!(
                    (wc - f64::from(wf)).abs() <= tol,
                    "weight {r},{kk}: chart {wc} vs file {wf} (tol {tol})"
                );
            }
        }
    }

    /// **THE NATIVE Q5_K SLAB'S GPU CHART SERVES THE FILE** — codes re-based unsigned, per-32
    /// `(d, lo)` from the same scale walk the dequantizer runs, within the f16 folds.
    #[test]
    fn q5k_gpu_chart_matches_the_file_blocks() {
        let (m, k) = (2usize, 512usize);
        let mut rng = Xs(0x5E17_C001);
        let mut raw = vec![0u8; m * (k / 256) * 176];
        for chunk in raw.chunks_exact_mut(176) {
            let d = f32_to_f16(0.03125 * (1.0 + (rng.byte() & 15) as f32));
            let dmin = f32_to_f16(0.015625 * (1.0 + (rng.byte() & 15) as f32));
            chunk[0..2].copy_from_slice(&d.to_le_bytes());
            chunk[2..4].copy_from_slice(&dmin.to_le_bytes());
            for byte in &mut chunk[4..] {
                *byte = rng.byte();
            }
        }
        let p = native_face_proj("t", GGML_TYPE_Q5_K, raw.clone(), m, k, false, &[]).unwrap();
        let (words, dm) = native_gpu_chart(&p).unwrap();
        let mut blk = [0f32; QK_K];
        for (t, chunk) in raw.chunks_exact(176).enumerate() {
            dequant_q5_k_block(chunk, &mut blk);
            let r = t / (k / 256);
            let sb = t % (k / 256);
            for (i, &wf) in blk.iter().enumerate() {
                let kk = sb * 256 + i;
                let wc = chart_weight(&words, &dm, m, 4, r, kk);
                let dmp = dm[(kk / 32) * m + r];
                let d = f16_to_f32((dmp & 0xFFFF) as u16) as f64;
                let lo = f16_to_f32((dmp >> 16) as u16) as f64;
                let tol = (d.abs() * 32.0 + lo.abs()) * 2f64.powi(-10) + 1e-6;
                assert!(
                    (wc - f64::from(wf)).abs() <= tol,
                    "weight {r},{kk}: chart {wc} vs file {wf} (tol {tol})"
                );
            }
        }
    }

    /// **THE NATIVE Q8_0 SLAB'S GPU CHART IS EXACT** — the signed i8 codes re-base by the byte
    /// XOR 0x80 and `lo = −128·d` folds exactly, so the decoded chart weight IS the file weight.
    #[test]
    fn q8_0_gpu_chart_is_exact() {
        let (m, k) = (2usize, 64usize);
        let blocks = k / 32;
        let mut rng = Xs(0x0E0E_0001);
        let mut raw = vec![0u8; m * blocks * 34];
        for chunk in raw.chunks_exact_mut(34) {
            let d = f32_to_f16(0.03125 * (1.0 + (rng.byte() & 15) as f32));
            chunk[0..2].copy_from_slice(&d.to_le_bytes());
            for byte in &mut chunk[2..] {
                *byte = rng.byte();
            }
        }
        let p = native_face_proj("t", GGML_TYPE_Q8_0, raw.clone(), m, k, false, &[]).unwrap();
        let (words, dm) = native_gpu_chart(&p).unwrap();
        for (t, chunk) in raw.chunks_exact(34).enumerate() {
            let r = t / blocks;
            let b = t % blocks;
            let d = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            let dmp = dm[b * m + r];
            assert_eq!(dmp & 0xFFFF, u32::from(f32_to_f16(d)));
            assert_eq!(dmp >> 16, u32::from(f32_to_f16(-128.0 * d)));
            for (j, &qb) in chunk[2..].iter().enumerate() {
                let w_file = d * f32::from(qb as i8);
                let wc = chart_weight(&words, &dm, m, 4, r, b * 32 + j);
                assert_eq!(wc, f64::from(w_file), "weight {r},{t}·{j} drifted");
            }
        }
    }

    /// **Q6_K REFUSES** — per-16 scales have no exact per-32 chart; the pool must hear about it
    /// rather than serve wrong weights.
    #[test]
    fn q6k_native_gpu_chart_is_refused() {
        let (m, k) = (1usize, 256usize);
        let raw = vec![0u8; m * Q6_K_BLOCK_BYTES];
        let p = native_face_proj("t", GGML_TYPE_Q6_K, raw, m, k, false, &[]).unwrap();
        assert!(native_gpu_chart(&p).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The solve must beat the span it is seeded from, on weights shaped like real ones.**
    ///
    /// `tern3_pack_q3_naive` spanned `[min, max]` over 8 levels. A span is only optimal when the
    /// values fill it uniformly; real weight blocks are heavy-tailed, so one outlier stretches `d`
    /// and every other weight pays. Pinned because the packer is the one place a quality
    /// regression is invisible — it produces a model that loads, serves, and is subtly worse.
    #[test]
    fn the_lsq_fit_beats_the_minmax_span_it_seeds_from() {
        let sse = |w: &[f32], d: f32, lo: f32, lv: f32| -> f64 {
            w.iter()
                .map(|&v| {
                    let q = ((v - lo) / d).round().clamp(0.0, lv);
                    let e = f64::from(v - (d * q + lo));
                    e * e
                })
                .sum()
        };
        // a heavy-tailed block: 31 small values and one outlier — the shape that punishes a span
        let mut w = [0f32; 32];
        for (i, x) in w.iter_mut().enumerate() {
            *x = ((i as f32) * 0.37).sin() * 0.05;
        }
        w[7] = 1.9;
        for &levels in &[3.0f32, 7.0, 15.0] {
            let (mn, mx) = w
                .iter()
                .fold((f32::MAX, f32::MIN), |(a, z), &v| (a.min(v), z.max(v)));
            let span = (((mx - mn) / levels).max(f32::MIN_POSITIVE), mn);
            let lsq = fit_affine_lsq(&w, levels);
            let (e_span, e_lsq) = (
                sse(&w, span.0, span.1, levels),
                sse(&w, lsq.0, lsq.1, levels),
            );
            assert!(
                e_lsq <= e_span,
                "levels {levels}: lsq {e_lsq:.6e} must not exceed the min/max span {e_span:.6e}"
            );
        }
        // and on the outlier block it must be a real improvement, not a tie
        let (mn, mx) = w
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, z), &v| (a.min(v), z.max(v)));
        let span = (((mx - mn) / 7.0).max(f32::MIN_POSITIVE), mn);
        let lsq = fit_affine_lsq(&w, 7.0);
        assert!(
            sse(&w, lsq.0, lsq.1, 7.0) < 0.9 * sse(&w, span.0, span.1, 7.0),
            "the solve should cut a heavy-tailed block's error by >10%"
        );
    }
}
