//! **The Lloyd codebook carrier** — the fit, the dial, the per-block scale, the packed codes, and
//! the Q32.32 slab conversion.
//!
//! A projection carried on this face stores [`Proj::cb`] (the codebook, `2^bits` Q32.32 `i64`
//! words), [`Proj::cbc`] (the codes, row major, PACKED — [`cb_row_bytes`]) and one scale per
//! (row, weight block) in [`Proj::cbs`]/[`Proj::cbs32`]. Rows serve through `row_dot_cb_portable`
//! or, at 4 bits, `row_dot_cb_avx2` (rowdot.rs). The fit is [`fit_codebook_blocks`]:
//!
//! 1. **Per-block scale.** Every row is split along its input dimension into blocks of
//!    `SERVEFOLD_CODEBOOK_BLOCK` weights (default 128; 32/64/128/256 accepted). Each block is
//!    divided by its own absmax — so every value the fit sees is in [−1, 1] no matter what the
//!    raw weight range was — and the scale is stored f16 (or f32, [`fit_codebook_blocks`]'s
//!    `wide` arm) and APPLIED at serve: `w = cb[code] · 2^-32 · s`. The fit divides by the scale
//!    it will store (f16-rounded before the division when narrow), so what the fit optimised is
//!    bit-for-bit what the kernel reconstructs — the face never quantises against a value it
//!    does not serve (the same rule `qsub`'s super-pair already follows).
//! 2. **Lloyd fit.** Round the scaled slab ONCE to Q32.32 words ([`to_q32_32`]), then
//!    `apeiron::learn::code::lloyd::lloyd_fit` picks `2^bits` words and a nearest code per
//!    weight under its laws L1–L7 (nearest = ascending scan with the lowest index winning ties;
//!    centroids = round-half-to-even quotients; `bits` in `2..=8`).
//!
//! **Input convention.** `lloyd_fit` takes the data as Q32.32 `i64` words. The scaled slab is
//! f32 in [−1.001, 1], so it is rounded ONCE — scale by 2^32, round half away from zero
//! ([`to_q32_32`]) — which is the engine's own f32→Q32.32 convention (apeiron
//! `src/engine/num/dequant.rs`: "`F32::to_q32` adds the half quantum and truncates"). The ×2^32
//! and the half-quantum add are exact in f64, so the words here are exactly `to_q32`'s. The
//! f16 scale rounds DOWN at worst by 2^-12 relative, so a scaled value can reach 1 + 2^-11 —
//! words reach ±(1 + 2^-11)·2^32, far inside the `i64` the fit computes in and one part in
//! 2048 past the Q32.32 edge the engine's own converter would refuse; the fit is integer and
//! has no such refusal.
//!
//! **Packing.** Codes for `bits ≤ 4` pack two per byte in the crate's q4 `rowq` byte-plane
//! shape — per 32-weight block, byte `j`'s low nibble carries weight `j` and its high nibble
//! weight `j + half` ([`cb_pack_row`]); 6-bit codes pack four per three bytes, little-endian bit
//! order ([`cb_code_at`] is the one decoder both kernels and the measurement paths share). Bits
//! 5, 7 and 8 stay one byte per code. A row's codes are packed per row (`k` may leave a padded
//! tail nibble), so row `r` lives at `cbc[r·cb_row_bytes(k, bits) ..]`.
//!
//! **Off by default.** The dials are `SERVEFOLD_CODEBOOK_BITS` (2..=8; UNSET = OFF),
//! `SERVEFOLD_CODEBOOK_ITERS` (default [`DEFAULT_ITERS`]) and `SERVEFOLD_CODEBOOK_BLOCK`
//! (default 128). With the bits var unset nothing runs, no byte accounting changes, and every
//! load is bit-identical to before.
//!
//! **Not persisted.** The tern3 pack (`tern3_io.rs`) pins its layout to `PACK_MAGIC` /
//! `PACK_VERSION` and reads fixed-width fields past them; adding a face would break the
//! version and every existing file, so the codebook face is re-fitted at load and never saved.

use super::*;
use apeiron::gpu::simt::Carrier;
use apeiron::learn::code::lloyd::{self, LloydError};

/// The iteration default, set from the measured sweep (`SERVEFOLD_CODEBOOK_ITERS` 8/16/32/64 on
/// `layers.0.mlp.gate_proj` 3584×1024, block 128, fit time included — measured 2026-12-07):
///
/// | iters | 4-bit rel err | 4-bit fit | 6-bit rel err | 6-bit fit |
/// |-------|---------------|-----------|---------------|-----------|
/// | 8     | 10.341 %      | 3.1 s     | 2.642 %       | 10.2 s    |
/// | 16    | 9.879 %       | 5.9 s     | 2.632 %       | 19.6 s    |
/// | 32    | 9.468 %       | 11.1 s    | 2.614 %       | 38.9 s    |
/// | 64    | 9.291 %       | 21.6 s    | 2.574 %       | 77.4 s    |
///
/// 8→16 buys 0.46 pp for 2.8 s; 16→32 another 0.41 pp for 5.2 s; 32→64 only 0.18 pp for 10.5 s.
/// 6-bit is insensitive past 8 (the 16 centroids → 64 assignment converges almost immediately).
/// 16 is the knee: the last doubling that still pays.
pub(crate) const DEFAULT_ITERS: u32 = 16;

/// The block default: 128 weights per scale (`bits + 0.125` bits/weight of scale stream). The
/// measured sweep (same run as [`DEFAULT_ITERS`], six real projections, 4 and 6 bits): the
/// relative error improves monotonically toward smaller blocks but flattens — at 4 bits on
/// gate_proj, 32/64/128/256 give 8.74/9.58/10.34/11.01 %, i.e. every halving below 128 buys
/// ≈0.5–0.9 pp for exactly +16/block bits of scale stream. 128 is the largest block whose error
/// still responds to the next step down; 32's extra 0.375 bpw buys 1.6 pp at 4 bits and 0.47 pp
/// at 6 bits, which the report prices rather than assumes.
pub(crate) const DEFAULT_BLOCK: usize = 128;

/// **The f32 → Q32.32 rounding the fit takes** — scale by 2^32, round half away from zero (the
/// engine's convention; the module doc has the exactness argument). Values at or past ±2^31
/// leave the Q32.32 grid: the engine's converter refuses there, `as i64` saturates — the fit is
/// only ever fed block-scaled weights, many orders below the edge.
pub fn to_q32_32(x: &[f32]) -> Vec<i64> {
    x.iter()
        .map(|&v| {
            let s = f64::from(v) * 4294967296.0; // ×2^32, exact in f64
            let r = if s >= 0.0 { s + 0.5 } else { s - 0.5 };
            // `.trunc`, not `.floor`/`.ceil` — the sign move already made the tie go away from
            // zero, and truncation of `s ± 0.5` is exactly the round-halves-away quotient.
            r.trunc() as i64
        })
        .collect()
}

/// **Fit a codebook to an f32 slab** — [`to_q32_32`], then `apeiron::learn::code::lloyd::lloyd_fit`
/// at `2^bits` words (`bits` in `2..=8`, laws L1–L7) for at most `iters` Lloyd steps, returning
/// `(codebook, codes)` with one code per slab weight. This is the UNSCALED reference fit: the
/// serving face always carries per-block scales ([`fit_codebook_blocks`]); this one remains as
/// the plain lloyd wrapper the determinism and tie-law tests exercise. Deterministic: integer
/// arithmetic only, no thread, no float on the kernel path.
pub fn fit_codebook(x: &[f32], bits: u32, iters: u32) -> Result<(Vec<i64>, Vec<u8>), LloydError> {
    let words = to_q32_32(x);
    let f = lloyd::lloyd_fit(&words, bits, iters)?;
    Ok((f.codebook, f.codes))
}

/// **The scale face a codebook fit produced.** Exactly one arm is filled: `F16` (2 bytes per
/// (row, block) scale, `+16/block` bits/weight over the code width) or `F32` (4 bytes,
/// `+32/block`, the arm that stores the absmax bit-exactly when the f16 rounding measurably
/// costs error — the slice measurement decides which one ships as the default).
#[derive(Clone, Debug)]
pub enum CbScale {
    /// f16 bits, row major: `cbs[r · blocks + b]`.
    F16(Vec<u16>),
    /// f32, row major, same indexing.
    F32(Vec<f32>),
}

impl CbScale {
    /// Scale count (`m · blocks`).
    pub fn len(&self) -> usize {
        match self {
            CbScale::F16(v) => v.len(),
            CbScale::F32(v) => v.len(),
        }
    }

    /// True when the face holds no scale (an unfilled arm).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Block `b` of row `r` widened to f32 — the value the kernels and the dequant apply.
    /// f16 → f32 is an exact widening, so both arms read through the same f32 arithmetic.
    pub fn get(&self, r: usize, b: usize, blocks_per_row: usize) -> f32 {
        match self {
            CbScale::F16(v) => f16_to_f32(v[r * blocks_per_row + b]),
            CbScale::F32(v) => v[r * blocks_per_row + b],
        }
    }
}

/// **Fit a codebook to an f32 slab with a per-(row, block) absmax scale** — the serving face's
/// fit. Every row of `slab` (`m·k`, row major) is split into blocks of `block` weights, each
/// block divided by its own absmax (f16-rounded FIRST when `wide` is false, so the fit divides
/// by exactly the scale the kernel will apply), the scaled slab is rounded once to Q32.32 and
/// `lloyd_fit` runs at `2^bits` words for at most `iters` steps. Returns the codebook, the
/// codes PACKED per row ([`cb_pack_row`]), and the scales. Deterministic: same slab, same
/// words, same fit.
pub fn fit_codebook_blocks(
    slab: &[f32],
    m: usize,
    k: usize,
    bits: u32,
    iters: u32,
    block: usize,
    wide: bool,
) -> Result<(Vec<i64>, Vec<u8>, CbScale), LloydError> {
    assert_eq!(slab.len(), m * k, "slab must be m·k, row major");
    assert!(
        (2..=8).contains(&bits),
        "codebook bits {bits} outside 2..=8"
    );
    assert!(
        block.is_multiple_of(32) && block >= 32,
        "codebook block {block} must be a multiple of 32 (the activation chunks it scales are 32 wide)"
    );
    let blocks = k.div_ceil(block);
    let mut scaled = vec![0f32; slab.len()];
    let scales = if wide {
        let mut s32 = vec![0f32; m * blocks];
        for r in 0..m {
            let row = &slab[r * k..(r + 1) * k];
            for b in 0..blocks {
                let (lo, hi) = (b * block, ((b + 1) * block).min(k));
                let mx = row[lo..hi].iter().fold(0f32, |a, &v| a.max(v.abs()));
                let s = if mx > 0.0 { mx } else { 1.0 };
                s32[r * blocks + b] = s;
                for (d, &v) in scaled[r * k + lo..r * k + hi].iter_mut().zip(&row[lo..hi]) {
                    *d = v / s;
                }
            }
        }
        CbScale::F32(s32)
    } else {
        let mut s16 = vec![0u16; m * blocks];
        for r in 0..m {
            let row = &slab[r * k..(r + 1) * k];
            for b in 0..blocks {
                let (lo, hi) = (b * block, ((b + 1) * block).min(k));
                let mx = row[lo..hi].iter().fold(0f32, |a, &v| a.max(v.abs()));
                // round the scale BEFORE dividing: what the fit optimises is bit-for-bit what
                // `w = cb[code]·2^-32·s` reconstructs (f16→f32 is exact, so the kernel divides
                // by nothing else). A scale so small f16 rounds it to zero would make the
                // divide produce Inf and saturate every word — floor it at the smallest f16
                // subnormal, where the block's values are negligible anyway.
                let mut sb = f32_to_f16(if mx > 0.0 { mx } else { 1.0 });
                if f16_to_f32(sb) == 0.0 {
                    sb = 1;
                }
                let s = f16_to_f32(sb);
                s16[r * blocks + b] = sb;
                for (d, &v) in scaled[r * k + lo..r * k + hi].iter_mut().zip(&row[lo..hi]) {
                    *d = v / s;
                }
            }
        }
        CbScale::F16(s16)
    };
    let words = to_q32_32(&scaled);
    let f = lloyd::lloyd_fit(&words, bits, iters)?;
    let prb = cb_row_bytes(k, bits);
    let mut cbc = Vec::with_capacity(m * prb);
    for r in 0..m {
        cbc.extend_from_slice(&cb_pack_row(&f.codes[r * k..(r + 1) * k], bits));
    }
    Ok((f.codebook, cbc, scales))
}

// ── code packing ────────────────────────────────────────────────────────────────────────────────

/// `log2` of the codebook size — the code width in bits. `cb.len()` is exactly `2^bits`
/// (`lloyd_fit` law), so the width travels in the codebook itself and needs no second field.
pub fn cb_bits(cb_len: usize) -> u32 {
    let b = cb_len.trailing_zeros();
    assert!(
        cb_len >= 4 && cb_len.is_power_of_two(),
        "codebook length {cb_len} is not 2^bits with bits in 2..=8"
    );
    assert!(
        b <= 8,
        "codebook length {cb_len} implies {b} bits, past 2..=8"
    );
    b
}

/// True when the width uses a packed layout ([`cb_row_bytes`] / [`cb_code_at`]): two codes per
/// byte at up to 4 bits, four per three bytes at 6 bits. 5, 7 and 8 stay one byte per code —
/// there is no byte-aligned packing below 8 bits a whole byte per code does not already give.
pub fn cb_packed(bits: u32) -> bool {
    bits <= 4 || bits == 6
}

/// Packed byte length of ONE row's codes at width `bits` (`k` codes, tail nibble padded).
pub fn cb_row_bytes(k: usize, bits: u32) -> usize {
    if bits == 6 {
        k.div_ceil(4) * 3
    } else if bits <= 4 {
        k.div_ceil(2)
    } else {
        k
    }
}

/// Pack one row's codes at width `bits`. Bits ≤ 4 use the crate's q4 `rowq` byte-plane shape:
/// per 32-weight block, byte `j` (j < 16) carries weight `j` in its LOW nibble and weight
/// `j + half` in its HIGH nibble (`half` = block length / 2, 16 on full blocks) — the layout
/// `row_dot_q4_avx2` already streams and `row_dot_cb_avx2` unpacks with the same two
/// `and`/`srli` pairs. 6-bit codes pack sequentially, four per three bytes, little-endian bit
/// order ([`cb_code_at`] is the one decoder for both). Pads the final byte with zeros.
pub fn cb_pack_row(codes: &[u8], bits: u32) -> Vec<u8> {
    let k = codes.len();
    let mut out = vec![0u8; cb_row_bytes(k, bits)];
    match bits {
        0..=4 => {
            for (blk, c) in codes.chunks(32).enumerate() {
                let half = c.len().div_ceil(2);
                for (o, &w) in c.iter().enumerate() {
                    let b = &mut out[blk * 16 + if o < half { o } else { o - half }];
                    if o < half {
                        *b |= w & 0xF;
                    } else {
                        *b |= (w & 0xF) << 4;
                    }
                }
            }
        }
        6 => {
            // little-endian bit order: code j fills bit 6j upward, bytes drained as they fill —
            // exactly the layout `cb_code_at` re-reads as a 24-bit little-endian word
            let mut acc = 0u32;
            let mut nbits = 0u32;
            let mut oi = 0usize;
            for &c in codes.iter() {
                acc |= u32::from(c & 0x3F) << nbits;
                nbits += 6;
                while nbits >= 8 {
                    out[oi] = (acc & 0xFF) as u8;
                    acc >>= 8;
                    nbits -= 8;
                    oi += 1;
                }
            }
            if nbits > 0 {
                out[oi] = (acc & 0xFF) as u8;
            }
        }
        _ => out.copy_from_slice(codes),
    }
    out
}

/// The one code decoder — weight `j` of a row (of `k` weights, needed for the partial last
/// 32-block's plane split) packed at width `bits`. Both kernels, the dequant and the tests read
/// codes through this; the AVX2 kernel unpacks the same byte planes with nibble shifts,
/// asserted equal by the packing round-trip test.
#[inline]
pub fn cb_code_at(codes: &[u8], j: usize, bits: u32, k: usize) -> u8 {
    match bits {
        0..=4 => {
            let (blk, o) = (j / 32, j % 32);
            let half = 32.min(k - blk * 32).div_ceil(2);
            let byte = codes[blk * 16 + if o < half { o } else { o - half }];
            if o < half {
                byte & 0xF
            } else {
                byte >> 4
            }
        }
        6 => {
            let w = (j / 4) * 3;
            let sh = ((j % 4) * 6) as u32;
            let bits24 = u32::from(codes[w]) | (u32::from(codes[w + 1]) << 8);
            (((bits24 | (u32::from(codes[w + 2]) << 16)) >> sh) & 0x3F) as u8
        }
        _ => codes[j],
    }
}

/// **The codebook dial** — `SERVEFOLD_CODEBOOK_BITS` (2..=8, unset = OFF),
/// `SERVEFOLD_CODEBOOK_ITERS` (default [`DEFAULT_ITERS`]) and `SERVEFOLD_CODEBOOK_BLOCK`
/// (default [`DEFAULT_BLOCK`]; 32/64/128/256 accepted). Read once into a `LazyLock`: a getenv
/// per load site takes the env lock, and the dial cannot change under a running load anyway.
pub(crate) fn codebook_dial() -> Option<(u32, u32, usize)> {
    static D: std::sync::LazyLock<Option<(u32, u32, usize)>> = std::sync::LazyLock::new(|| {
        let raw = std::env::var_os("SERVEFOLD_CODEBOOK_BITS")?;
        let bits: u32 = raw
            .to_str()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| {
                panic!("SERVEFOLD_CODEBOOK_BITS={raw:?} is not an integer in 2..=8")
            });
        assert!(
            (2..=8).contains(&bits),
            "SERVEFOLD_CODEBOOK_BITS={bits} outside 2..=8"
        );
        let iters = match std::env::var_os("SERVEFOLD_CODEBOOK_ITERS") {
            None => DEFAULT_ITERS,
            Some(v) => v
                .to_str()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(|| panic!("SERVEFOLD_CODEBOOK_ITERS={v:?} is not an integer")),
        };
        let block = parse_codebook_block(std::env::var_os("SERVEFOLD_CODEBOOK_BLOCK").as_deref());
        Some((bits, iters, block))
    });
    *D
}

/// `SERVEFOLD_CODEBOOK_BLOCK`'s parse, outside the dial so a test can pin the accepted set and
/// the default without touching the process env.
pub(crate) fn parse_codebook_block(v: Option<&std::ffi::OsStr>) -> usize {
    match v {
        None => DEFAULT_BLOCK,
        Some(v) => {
            let b: usize = v
                .to_str()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(|| panic!("SERVEFOLD_CODEBOOK_BLOCK={v:?} is not an integer"));
            assert!(
                matches!(b, 32 | 64 | 128 | 256),
                "SERVEFOLD_CODEBOOK_BLOCK={b} outside the accepted set 32|64|128|256"
            );
            b
        }
    }
}

/// The activation face the codebook row dot consumes — the SAME per-32-block int8 absmax
/// quantization the q4/q2 charts take in `cpu_matvec_f32_with` (scale `mx/127`, ties away from
/// zero by `.round()`), with a shorter tail block when `k % 32 != 0`. Returns `(xq, xs)`: the
/// int8 codes and each block's scale.
pub(crate) fn quantize_act_cb(xf: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut xq = vec![0i8; xf.len()];
    let mut xs = Vec::with_capacity(xf.len().div_ceil(32));
    let mut bl = 0usize;
    while bl < xf.len() {
        let len = 32.min(xf.len() - bl);
        let seg = &xf[bl..bl + len];
        let mx = seg.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let sc = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        xs.push(sc);
        for (q, &v) in xq[bl..bl + len].iter_mut().zip(seg) {
            *q = (v / sc).round() as i8;
        }
        bl += len;
    }
    (xq, xs)
}

/// **The served codebook face, dequantized weight by weight** — `cb[code]·2^-32·s` through the
/// SAME layout the kernels read: packed codes per row ([`cb_code_at`]), the projection's own
/// scale arm ([`Proj::cbs`] f16 or [`Proj::cbs32`] f32) and its block size. This is the
/// measurement path's dequant: whatever a quality number below says, it says about the bytes a
/// served token actually streams, not about an idealized `(codebook, codes)` pair.
pub fn codebook_dequant(p: &Proj) -> Vec<f32> {
    assert!(
        !p.cb.is_empty(),
        "codebook_dequant on a face without a codebook"
    );
    let bits = cb_bits(p.cb.len());
    let block = codebook_block_of(p);
    let blocks = k_blocks(p.k, block);
    let prb = cb_row_bytes(p.k, bits);
    const WORD_SCALE: f32 = 1.0 / 4294967296.0; // 2^-32, exact in f32
    let mut out = vec![0f32; p.m * p.k];
    for r in 0..p.m {
        let row = &p.cbc[r * prb..(r + 1) * prb];
        let orow = &mut out[r * p.k..(r + 1) * p.k];
        for (kk, d) in orow.iter_mut().enumerate() {
            let c = usize::from(cb_code_at(row, kk, bits, p.k));
            *d = p.cb[c] as f32 * WORD_SCALE * scale_of(p, r, kk / block, blocks);
        }
    }
    out
}

/// The projection's codebook block size — the smallest sensible read of the scale streams
/// (`m·blocks` scales per row count). `SERVEFOLD_CODEBOOK_BLOCK` at fit time; re-derived here so
/// the measurement path needs no second bookkeeping field on `Proj`.
pub fn k_blocks(k: usize, block: usize) -> usize {
    k.div_ceil(block)
}

/// The projection's codebook block size — the smallest sensible read of the scale streams
/// (`m·blocks` scales per row count). `SERVEFOLD_CODEBOOK_BLOCK` at fit time; re-derived here so
/// the measurement path needs no second bookkeeping field on `Proj`.
pub(crate) fn codebook_block_of(p: &Proj) -> usize {
    if !p.cbs.is_empty() {
        p.k.div_ceil(p.cbs.len() / p.m.max(1))
    } else if !p.cbs32.is_empty() {
        p.k.div_ceil(p.cbs32.len() / p.m.max(1))
    } else {
        p.k // unit scale: every weight its own "block", i.e. the unscaled face
    }
}

fn scale_of(p: &Proj, r: usize, b: usize, blocks: usize) -> f32 {
    if !p.cbs.is_empty() {
        f16_to_f32(p.cbs[r * blocks + b])
    } else if !p.cbs32.is_empty() {
        p.cbs32[r * blocks + b]
    } else {
        1.0
    }
}

/// Row `r`'s block scales widened to f32 into `dst` (`k_blocks` wide) — the f16 arm through
/// [`widen_f16`] (bit-exact on every half), the f32 arm copied. What both row kernels and the
/// dequant read once per row, mirroring `decode_scales_row`'s role on the q4 charts.
pub(crate) fn cb_scale_row(p: &Proj, r: usize, dst: &mut [f32]) {
    let blocks = k_blocks(p.k, codebook_block_of(p));
    if !p.cbs.is_empty() {
        widen_f16(&p.cbs[r * blocks..(r + 1) * blocks], dst);
    } else if !p.cbs32.is_empty() {
        dst[..blocks].copy_from_slice(&p.cbs32[r * blocks..(r + 1) * blocks]);
    }
}

/// **Relative f32 reconstruction error of a served codebook face against its fit slab** —
/// `‖x − deq‖ / ‖x‖` with `deq` = [`codebook_dequant`] (packed codes, stored scales, the whole
/// serve path except the activation). THE quality number of this face; everything the slice
/// report quotes came through here.
pub fn codebook_rel_error(p: &Proj, slab: &[f32]) -> f64 {
    let deq = codebook_dequant(p);
    rel_error(&deq, slab)
}

/// `‖deq − x‖ / ‖x‖` over a whole slab, SKIPPING weights whose target is below 1e-30 in
/// magnitude — the checkpoint stores `f32::MIN_POSITIVE` sentinels where a weight is "zero"
/// (hundreds of rows of the delta-net `in_proj_qkv` are entire rows of them), and a relative
/// error against a 1e-37 target is noise: the q4 chart reconstructs those sentinels as ±15
/// (measured — `d = 1`, code 15), the codebook face as ~0, and neither number is signal. The
/// skip is applied to BOTH faces' measures, so the comparison stays like for like.
pub fn rel_error(deq: &[f32], slab: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (d, &v) in deq.iter().zip(slab) {
        if v.abs() < 1e-30 {
            continue;
        }
        let e = f64::from(*d) - f64::from(v);
        num += e * e;
        den += f64::from(v) * f64::from(v);
    }
    num.max(0.0).sqrt() / den.max(1e-30).sqrt()
}

/// **Bits per weight the projection SERVES** — [`Proj::served_bytes`]·8 over the weight count,
/// the same numerator the tok/s law divides. On the codebook face this reads
/// `bits + 16/block` (f16 scales; `+32/block` for the f32 arm) up to the codebook's own
/// `8·2^bits` bytes, which is noise on any real projection.
pub fn served_bpw(p: &Proj) -> f64 {
    let n = p.m * p.k;
    p.served_bytes() as f64 * 8.0 / n.max(1) as f64
}

/// **The Q4 carrier measured on the SAME slab, through the crate's own dequant path** — pack
/// the bf16 rows as a Q4 chart (`pack_proj`, mirror kept), then [`chart_get_row`] per row (the
/// dequant `absorbed MLA` and the reference path use). Returns `(relative f32 reconstruction
/// error, bits per weight served)` — the like-for-like baseline every codebook number below is
/// read against.
pub fn q4_slab_quality(t: &[u16], m: usize, k: usize) -> (f64, f64) {
    let p = pack_proj(Carrier::Q4, &[t], k, true);
    assert_eq!(p.m, m, "q4 pack must keep the row count");
    let slab: Vec<f32> = t.iter().map(|&h| bf16_to_f32(h)).collect();
    let mut deq = vec![0f32; m * k];
    for r in 0..m {
        let row = chart_get_row(&p, r);
        for (d, v) in deq[r * k..(r + 1) * k].iter_mut().zip(row) {
            *d = v as f32;
        }
    }
    (rel_error(&deq, &slab), served_bpw(&p))
}

/// **Carry a packed projection on the codebook face**: fit `slab` (the row-major f32 the pack
/// just read, `p.m·p.k` values in the pack's part order) with a per-block absmax scale, store
/// `(cb, cbc, scales)`, and release every face the codebook replaces — [`shed_dead_faces`]' move
/// taken one step further, because a codebook projection has NO device face for anything to
/// upload: the row chart (`rowq`/`rowq2`/`rowq2s` with their scales), the f16 row face, the
/// two-level pair, the GPU/portable chart (`words`/`dm`/`dmf`) and the 3-trit planes are all
/// dead weight the moment `cb` is filled. The f32 mirror stays only when `keep_mirror` — a
/// reference face, exactly `shed_dead_faces`' rule.
///
/// `SERVEFOLD_CODEBOOK_STATS=1` prints one line per fit: shape, width, block, convergence, the
/// relative reconstruction error of the SERVED face against the f32 slab
/// ([`codebook_rel_error`]) and the served bits/weight ([`served_bpw`]).
pub(crate) fn apply_codebook_fit(
    p: &mut Proj,
    slab: &[f32],
    bits: u32,
    iters: u32,
    block: usize,
    keep_mirror: bool,
) {
    assert_eq!(
        slab.len(),
        p.m * p.k,
        "codebook fit slab must be the whole projection (m·k values)"
    );
    let t0 = std::time::Instant::now();
    let (cb, cbc, scales) = fit_codebook_blocks(slab, p.m, p.k, bits, iters, block, false)
        .unwrap_or_else(|e| panic!("codebook fit failed on a {}x{} projection: {e:?}", p.m, p.k));
    let fit_s = t0.elapsed();
    p.cb = cb;
    p.cbc = cbc;
    match scales {
        CbScale::F16(v) => p.cbs = v,
        CbScale::F32(v) => p.cbs32 = v,
    }
    p.words = Vec::new();
    p.dm = Vec::new();
    p.dmf = Vec::new();
    p.rowq = Vec::new();
    p.dfr = Vec::new();
    p.lofr = Vec::new();
    p.rowq2 = Vec::new();
    p.rowq2s = Vec::new();
    p.dsb = Vec::new();
    p.rowh = Vec::new();
    p.qsub = Vec::new();
    p.qsup = Vec::new();
    p.planes = Vec::new();
    if !keep_mirror {
        p.cpu = Vec::new();
    }
    if std::env::var_os("SERVEFOLD_CODEBOOK_STATS").is_some() {
        let rel = codebook_rel_error(p, slab);
        eprintln!(
            "[codebook] {}x{} · 2^{bits} codes · block {block} · fit {:.1} s · rel f32 err {:.3}% · {:.3} bpw served",
            p.m,
            p.k,
            fit_s.as_secs_f64(),
            100.0 * rel,
            served_bpw(p),
        );
    }
}

/// **[`pack_proj`] + the dial**: pack `carrier` as usual, then — only when
/// `SERVEFOLD_CODEBOOK_BITS` is set — fit the codebook face from the SAME bf16 sources the pack
/// just read and release the faces it replaces. With the dial unset this IS `pack_proj`, bit
/// for bit, on every load.
pub(crate) fn pack_proj_codebook(
    carrier: Carrier,
    rows: &[&[u16]],
    k: usize,
    mirror: bool,
) -> Proj {
    let mut p = pack_proj(carrier, rows, k, mirror);
    if let Some((bits, iters, block)) = codebook_dial() {
        let slab: Vec<f32> = rows
            .iter()
            .flat_map(|r| r.iter().map(|&h| bf16_to_f32(h)))
            .collect();
        apply_codebook_fit(&mut p, &slab, bits, iters, block, mirror);
    }
    p
}
