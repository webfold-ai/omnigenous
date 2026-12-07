//! `Q1_0` — the one-bit sign code (rung 3 of `BinarySignCode`): packer and row dots.

use super::*;

// ═══════════════════════════════════════════════════════════════════════════════════════════════
// Q1_0 — the one-bit sign code (rung 3 of `BinarySignCode` → `Song.BinarySign`)   CITATION-EXEMPT: `Song/BinarySign` is on no `song` branch — claim unverified
// ═══════════════════════════════════════════════════════════════════════════════════════════════

/// Weights per `Q1_0` block — llama.cpp's `QK1_0`. One f16 scale per 128 sign bits is
/// `(16 + 128)/128 = 1.125` bits/weight, against our `tern3` nibble chart's ~5.
pub const QK1: usize = 128;

/// **Pack an f32 matrix to the `Q1_0` sign code**, row-major, bit-exact with
/// `ggml-quants.c:quantize_row_q1_0_ref`.
///
/// `d = (1/n)Σ|wⱼ|` (**absmean**) and `bitⱼ = [wⱼ ≥ 0]` — ties POSITIVE, matching llama.cpp's
/// `if (x >= 0.0f)`, which is `Song.BinarySign.signPlus` and never emits a skip.
///
/// The absmean is not a heuristic: `BinarySignCode.absmean_is_l2_optimal` proves it is the exact
/// `argmin_d Σ(wⱼ − d·σⱼ)²`, with excess exactly `n·(d − d*)²`, so there is nothing to tune here.
///
/// ⚠ **This is LOSSY on a pretrained tensor and that is a theorem, not a bug**
/// (`TernaryDP4A.pretrained_escapes_one_trit`; the live witness is `Song.BinarySign`'s   CITATION-EXEMPT: `Song/BinarySign` is on no `song` branch — claim unverified
/// `[7,−1,2,−6,1] → [3,−3,3,−3,3]`). It round-trips exactly only on a NATIVELY binary tensor
/// (`nativeRoundtrip`) — i.e. Bonsai, not a Qwen checkpoint. Do not point this at a pretrained
/// model and expect the quality to survive.
///
/// Returns `(bits, scales)`: `m*k/8` bytes of sign, `m*(k/128)` f16 scales.
pub fn q1_pack(w: &[f32], m: usize, k: usize) -> (Vec<u8>, Vec<u16>) {
    assert!(
        k.is_multiple_of(QK1),
        "q1_pack: k={k} must be a multiple of {QK1}"
    );
    let nb = k / QK1;
    let mut bits = vec![0u8; m * k / 8];
    let mut scales = vec![0u16; m * nb];
    for r in 0..m {
        for b in 0..nb {
            let seg = &w[r * k + b * QK1..r * k + b * QK1 + QK1];
            // absmean — llama.cpp's `sum_abs / qk`, accumulated in f32 exactly as it does.
            let mut sum_abs = 0f32;
            for &v in seg {
                sum_abs += v.abs();
            }
            scales[r * nb + b] = f32_to_f16(sum_abs / QK1 as f32);
            let base = (r * k + b * QK1) / 8;
            for (j, &v) in seg.iter().enumerate() {
                if v >= 0.0 {
                    bits[base + j / 8] |= 1 << (j % 8);
                }
            }
        }
    }
    (bits, scales)
}

/// The PORTABLE face of the sign-code dot — the definition every other path is checked against.
///
/// `⟨d·σ, x⟩ = d · (Σ_{bit set} x − Σ_{bit clear} x)`: **no multiply by a weight anywhere**, only
/// a conditional negate and a sum (`BinarySignCode.binary_dot_is_signed_sum` /
/// `Song.BinarySign.signedSum`). Activations arrive int8 per 32-block, so each 128-weight block   CITATION-EXEMPT: `Song/BinarySign` is on no `song` branch — claim unverified
/// spans FOUR activation blocks — the same pairing llama.cpp uses (`y_ptr = &y[ib*4]`).
pub fn row_dot_q1_scalar(bits: &[u8], scales: &[u16], xq: &[i8], xs: &[f32], nb: usize) -> f32 {
    // ⚠ MIRRORS THE AVX2 REDUCTION ORDER EXACTLY — 8 f32 lanes carried across blocks, hsummed once
    // at the end in the same (lo+hi, movehl, shuffle) tree. A naive one-accumulator-per-block scalar
    // loop is mathematically identical but differs by 1 ULP on ~79% of rows, because f32 addition is
    // not associative. That is not a kernel bug, and weakening the gate to a tolerance would have
    // hidden a real bug behind the same slack; keeping the orders identical keeps `to_bits()`
    // equality as the pass criterion. The integer part (`maddubs`/`madd` over signed bytes) is exact,
    // so ONLY the float association had to be matched.
    let mut vacc = [0f32; 8];
    for b in 0..nb {
        let d = f16_to_f32(scales[b]);
        let mut blk = [0f32; 8];
        for s in 0..4 {
            // 8 lanes, each the sum of 4 consecutive signed bytes — exactly `maddubs`+`madd`
            let mut lane = [0i32; 8];
            for (l, lv) in lane.iter_mut().enumerate() {
                let mut acc = 0i32;
                for j in 0..4 {
                    let idx = b * QK1 + s * 32 + l * 4 + j;
                    let v = xq[idx] as i32;
                    *lv += 0; // keep the loop shape obvious
                    acc += if (bits[idx / 8] >> (idx % 8)) & 1 == 1 {
                        v
                    } else {
                        -v
                    };
                }
                *lv = acc;
            }
            for l in 0..8 {
                blk[l] = (lane[l] as f32).mul_add(xs[b * 4 + s], blk[l]);
            }
        }
        for l in 0..8 {
            vacc[l] = blk[l].mul_add(d, vacc[l]);
        }
    }
    // the same horizontal tree the intrinsics use
    let s4: [f32; 4] = [
        vacc[0] + vacc[4],
        vacc[1] + vacc[5],
        vacc[2] + vacc[6],
        vacc[3] + vacc[7],
    ];
    let s2: [f32; 2] = [s4[0] + s4[2], s4[1] + s4[3]];
    s2[0] + s2[1]
}

/// **The AVX2 sign-code dot — a transcription of llama.cpp's `ggml_vec_dot_q1_0_q8_0`.**
///
/// The trick worth naming: `maddubs` is fed `ones_8`, NOT the weights. There is no multiplier in
/// this kernel at all. `sm = cmpeq(and(shuffle(bits), bit_masks), 0)` is `0xFF` on a CLEAR bit, and
/// `sy = (x XOR sm) − sm` is two's-complement conditional negate; `maddubs(1, sy)` then
/// `madd(·, 1)` is a pure horizontal sum. That is `binary_dot_is_signed_sum` compiled — the weight
/// only ever picks `+` or `−`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[allow(unsafe_code)]
unsafe fn row_dot_q1_avx2(bits: &[u8], scales: &[u16], xq: &[i8], xs: &[f32], nb: usize) -> f32 {
    use std::arch::x86_64::*;
    let ones_8 = _mm256_set1_epi8(1);
    let ones_16 = _mm256_set1_epi16(1);
    // byte i of the u32 broadcast to lanes 8i..8i+7, so lane j tests bit j of the 32-bit group
    let byte_shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_masks = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64,
        -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8,
    );
    let zero = _mm256_setzero_si256();
    let mut vacc = _mm256_setzero_ps();
    // The hoist `decode_scales` made for q4/q2 and q1 never got: `f16_to_f32` is a branchy scalar
    // routine and it ran once per 128-weight block INSIDE the loop. Eight scales at a time through
    // `widen_f16` (one `vcvtph2ps`) into a stack window — no allocation, and the widening is a pure
    // function of `scales[b]`, so the values and their order are unchanged.
    let mut dwin = [0f32; 8];
    for b in 0..nb {
        if b % 8 == 0 {
            let n = (nb - b).min(8);
            widen_f16(&scales[b..b + n], &mut dwin[..n]);
        }
        let d = _mm256_set1_ps(dwin[b % 8]);
        let w32 = bits.as_ptr().add(b * (QK1 / 8)) as *const u32;
        let mut blk = _mm256_setzero_ps();
        for s in 0..4 {
            let qy = _mm256_loadu_si256(xq.as_ptr().add(b * QK1 + s * 32) as *const __m256i);
            let grp = _mm256_set1_epi32(w32.add(s).read_unaligned() as i32);
            // 0xFF on a CLEAR bit → xor+sub negates exactly those lanes
            let sm = _mm256_cmpeq_epi8(
                _mm256_and_si256(_mm256_shuffle_epi8(grp, byte_shuf), bit_masks),
                zero,
            );
            let sy = _mm256_sub_epi8(_mm256_xor_si256(qy, sm), sm);
            // horizontal sum of the signed bytes — the multiplicand is 1, never a weight
            let s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_8, sy), ones_16);
            blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(xs[b * 4 + s]), blk);
        }
        vacc = _mm256_fmadd_ps(blk, d, vacc);
    }
    let hi = _mm256_extractf128_ps(vacc, 1);
    let s4 = _mm_add_ps(_mm256_castps256_ps128(vacc), hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1)
}

/// Dispatch: AVX2 where the ISA floor allows (`.cargo/config.toml` pins x86-64-v3), else portable.
pub fn row_dot_q1(bits: &[u8], scales: &[u16], xq: &[i8], xs: &[f32], nb: usize) -> f32 {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    #[allow(unsafe_code)]
    unsafe {
        return row_dot_q1_avx2(bits, scales, xq, xs, nb);
    }
    #[allow(unreachable_code)]
    row_dot_q1_scalar(bits, scales, xq, xs, nb)
}
