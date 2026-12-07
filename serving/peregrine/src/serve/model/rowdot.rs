//! **The ROW KERNELS** — one weight row dotted against one int8 activation. AVX2 q4/q2/q2sb/f16
//! plus their portable twins, and the activation quantiser they consume.

use super::*;

/// Matrix-vector `W·x` — the per-projection fold, the CPU decode's hot loop. Threaded over output
/// rows (rayon). When the Q4-packed weights are present (`words`/`dm`, ~4 bits/weight) it reads THOSE
/// — 8× less memory than the f32 dequant — decoding `w = d·q + lo` per 32-block on the fly; the CPU
/// decode is memory-bandwidth-bound, so reading the packed form is the win (the same `words` the GPU
/// runs). Falls back to the f32 dequant mirror only when no packed form exists.
/// Matrix-vector `W·x` — the CPU decode's hot loop, memory-bandwidth-bound. When the Q4-packed
/// weights exist (`words`/`dm`, ~4 bits/weight vs the f32 mirror's 32) it reads THOSE, 8× less memory.
/// The pack is col-major (`words[(kk/8)·m + r]`, GPU-coalesced), so we process ROW-CHUNKS: within a
/// chunk the col-major reads are contiguous (cache-line-efficient), and chunks run in parallel. Decode
/// is `w = d·q + lo` per 32-block: `dot = Σ_block d·(Σ q·x) + lo·(Σ x)`. Falls back to the f32 mirror
/// when no packed form exists.
///
/// One row's Q4 dot via the llama.cpp byte-plane pattern — `vpmaddubsw` does 32 u8×i8 MACs per
/// instruction on the two nibble planes (ONE and + ONE shift per 32 nibbles), accumulators stay
/// in registers, scales applied per 2-block pair via FMA. ~0.2 instr/MAC vs the portable path's
/// ~0.75 (measured against ggml_vec_dot_q4_K_q8_K's disassembly). x86-64-v3 only; the col-major
/// integer path is the portable fallback.
///
/// ## The SpinorFold one-null-half read does NOT transfer to this kernel (checked 2026-07-20)
///
/// `SpinorFold.lean`'s 2× (banked in hashtrinity's coordinate readout, and visible in hashbrown's
/// `match_tag` and llama.cpp's online softmax) removes the REDUNDANT half of a degree-2 observable
/// of ONE stream: it needs `one_half_decides`' decryptor hypothesis `lower = dec ∘ upper` — the
/// second channel determined by the first (hashtrinity: the stored key IS a function of the
/// coordinate, `CoordInv`/regrow, so it is never touched). The q4 dot's two candidate halves are
/// the two nibble byte-planes, and the hypothesis fails twice over:
///
/// 1. **No decryptor.** Per 32-block the dot is `Σ_j lo_j·x_j + Σ_j hi_j·x_{j+16}` — `lo_j = w[j]`
///    and `hi_j = w[j+16]` are INDEPENDENTLY quantized weights, and they pair with DIFFERENT
///    activation halves. Neither plane is a function of the other; the operative theorem is
///    `opaque_needs_lower` (both halves carry independent degree-1 information → both multiply
///    streams must run — the vector face is forced, not chosen).
/// 2. **The pack-time basis change dies on the activation pairing.** The raw byte is already the
///    composite `b_j = lo_j + 16·hi_j`, so one maddubs on it gives `Σ b_j·y_j = Σ lo_j·y_j +
///    16·Σ hi_j·y_j`. Matching the true dot needs `y_j = x_j` AND `x_{j+16} = 16·x_j`
///    simultaneously — an identity on arbitrary activations that is false. The composite-byte
///    collapse only works when both nibbles multiply the SAME scalar (radix composition, e.g. a
///    scale ladder), i.e. exactly when the activation pairing collapses. Here it does not.
///
/// And there is no redundant arithmetic left to halve: 2 maddubs per 64 nibble-MACs is already
/// 1 hardware MAC per independent scalar product — `W·x` is a bilinear in TWO independent streams,
/// every product degree-1 and essential, where SpinorFold's 2× halves a bilinear of one stream.
/// The spinor structure this decode DOES already stand on is elsewhere: the softmax's carried
/// (max, sum) pair and the int8 KV's (scale, code) amplitude/rapidity split.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[allow(unsafe_code)]
pub(crate) unsafe fn row_dot_q4_avx2(
    rq: &[u8],
    xq: &[i8],
    xs: &[f32],
    xsum_b: &[f32],
    dfr: &[f32],
    lofr: &[f32],
    blocks: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let mut vacc = _mm256_setzero_ps();
    let nib = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    // {0,0,0,0,1,1,1,1}: one `vpermps` turns the 2 block scales into the ymm the FMA wants.
    let spread = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    let pairs = blocks / 2;
    for b2 in 0..pairs {
        let b = 2 * b2;
        // 32 bytes = block b's 16 (lo plane w[0..16], hi plane w[16..32]) then block b+1's 16.
        let bytes = _mm256_loadu_si256(rq.as_ptr().add(b2 * 32) as *const __m256i);
        let lo_n = _mm256_and_si256(bytes, nib);
        let hi_n = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nib);
        // activations: [A0..16 | B0..16] and [A16..32 | B16..32] from the two contiguous blocks.
        let xa = _mm256_loadu_si256(xq.as_ptr().add(b * 32) as *const __m256i);
        let xb = _mm256_loadu_si256(xq.as_ptr().add(b * 32 + 32) as *const __m256i);
        let xlo = _mm256_permute2x128_si256(xa, xb, 0x20);
        let xhi = _mm256_permute2x128_si256(xa, xb, 0x31);
        // u8×i8 pair-MACs: ≤ 2·15·127 = 3810 per i16 lane; the plane sum ≤ 7620 — no overflow.
        let p = _mm256_add_epi16(
            _mm256_maddubs_epi16(lo_n, xlo),
            _mm256_maddubs_epi16(hi_n, xhi),
        );
        let s32 = _mm256_madd_epi16(p, ones); // 8×i32: lanes 0..3 block b, 4..7 block b+1
                                              // `d·xs` for BOTH blocks in one 8-byte load each + one `vmulps` + one `vpermps`, replacing
                                              // the four bounds-checked scalar indexes and the `vmovss/vmulss/vinsertf128/vshufps` chain
                                              // `_mm256_set_m128` compiled to. Lanewise `mulps` is the same IEEE product `mulss` gave.
        let d2 = _mm_castpd_ps(_mm_load_sd(dfr.as_ptr().add(b) as *const f64));
        let x2 = _mm_castpd_ps(_mm_load_sd(xs.as_ptr().add(b) as *const f64));
        let dv = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_mul_ps(d2, x2)), spread);
        vacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), dv, vacc);
    }
    // horizontal reduce + the odd tail block (scalar) + the lo·Σx term over all blocks.
    let mut acc = {
        let hi = _mm256_extractf128_ps(vacc, 1);
        let s4 = _mm_add_ps(_mm256_castps256_ps128(vacc), hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1)
    };
    acc = odd_block_tail(rq, xq, xs, dfr, 2 * pairs, blocks, acc);
    lo_sigma_x(lofr, xsum_b, blocks, acc)
}

/// The ODD trailing 32-block of the q4 row dot — the one the pair loop cannot take.
///
/// Dead for every shape this stack serves (`k ∈ {896, 4864, …}` ⇒ `blocks` even), and it was still
/// costing: `rq[b*16+j]`, `xq[b*32+j]`, `xq[b*32+16+j]`, `dfr[b]`, `xs[b]` planted **five** of
/// `row_dot_q4_avx2`'s nine `panic_bounds_check` landing pads, and LLVM unrolled and vectorized the
/// never-taken loop into ~600 bytes of the function's text. Four zipped exact-chunk streams instead:
/// the trip count is a function of the lengths, the inner walk is three 16-element iterators, and no
/// index is ever compared against a bound. Same products, same order — the `q` accumulation is
/// integer and therefore exact anyway.
#[inline]
fn odd_block_tail(
    rq: &[u8],
    xq: &[i8],
    xs: &[f32],
    dfr: &[f32],
    from: usize,
    blocks: usize,
    acc: f32,
) -> f32 {
    let mut a = acc;
    let wt = rq[from * 16..blocks * 16].chunks_exact(16);
    let xt = xq[from * 32..blocks * 32].chunks_exact(32);
    for (((w, x), &d), &s) in wt.zip(xt).zip(&dfr[from..blocks]).zip(&xs[from..blocks]) {
        let (xlo, xhi) = x.split_at(16);
        let mut q = 0i32;
        for ((&byte, &l), &h) in w.iter().zip(xlo).zip(xhi) {
            q += (byte & 0xF) as i32 * l as i32 + (byte >> 4) as i32 * h as i32;
        }
        a += d * s * q as f32;
    }
    a
}

/// **`row_dot_q4_avx2` with FOUR activations sharing one weight unpack — the batched path's density
/// lever, and the one place we were structurally behind llama.cpp.**
///
/// The row kernel above is 40 instructions per 128 nibble-MACs = **0.3125 instr/MAC**, which already
/// beats `ggml_vec_dot_q4_K_q8_K` (97 per 256 = 0.379) and `ggml_gemv_q4_K_8x8_q8_K` (202 per 512 =
/// 0.395). What it does not beat is `ggml_gemm_q4_K_8x8_q8_K` at **0.207**, and the reason is
/// structural rather than a missing trick: llama.cpp's prefill kernel unpacks eight interleaved rows
/// once and reuses them across the column block, while our batched prefill calls the one-activation
/// row dot `T` times and repays `vmovdqu`+`vpsrlw`+2×`vpand` — and the `d` load — on every one.
///
/// Per pair of 32-blocks: 4 weight-unpack instructions and the `d` load are paid ONCE for four
/// activations instead of four times, and only the 13 genuinely per-activation instructions (two
/// activation loads, two `vperm2i128`, two `vpmaddubsw`, `vpaddw`, `vpmaddwd`, `vcvtdq2ps`, the `xs`
/// load, `vmulps`, `vpermps`, `vfmadd`) repeat.
///
/// **Bit-identical to four separate calls, by construction.** Each `vacc[j]` sees exactly the
/// sequence of FMAs `row_dot_q4_avx2` would have applied in exactly the same order, is horizontally
/// reduced by the same tree, and is finished by the same tail and the same [`lo_sigma_x`] fold. The
/// only thing that changed is which instructions are shared between four independent accumulators.
#[allow(clippy::too_many_arguments)] // four-lane kernel: one argument plane per accumulator,
// mirroring the single-lane row_dot_q4_avx2 signature.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[allow(unsafe_code)]
pub(crate) unsafe fn row_dot_q4_avx2_x4(
    rq: &[u8],
    xq: &[i8],
    xs: &[f32],
    xsum_b: &[f32],
    k: usize,
    dfr: &[f32],
    lofr: &[f32],
    blocks: usize,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let nib = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let spread = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    let mut vacc = [_mm256_setzero_ps(); 4];
    let pairs = blocks / 2;
    for b2 in 0..pairs {
        let b = 2 * b2;
        // ── shared across the four activations ──
        let bytes = _mm256_loadu_si256(rq.as_ptr().add(b2 * 32) as *const __m256i);
        let lo_n = _mm256_and_si256(bytes, nib);
        let hi_n = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nib);
        let d2 = _mm_castpd_ps(_mm_load_sd(dfr.as_ptr().add(b) as *const f64));
        for (j, va) in vacc.iter_mut().enumerate() {
            let xp = xq.as_ptr().add(j * k + b * 32);
            let xa = _mm256_loadu_si256(xp as *const __m256i);
            let xb = _mm256_loadu_si256(xp.add(32) as *const __m256i);
            let xlo = _mm256_permute2x128_si256(xa, xb, 0x20);
            let xhi = _mm256_permute2x128_si256(xa, xb, 0x31);
            let p = _mm256_add_epi16(
                _mm256_maddubs_epi16(lo_n, xlo),
                _mm256_maddubs_epi16(hi_n, xhi),
            );
            let s32 = _mm256_madd_epi16(p, ones);
            let x2 = _mm_castpd_ps(_mm_load_sd(xs.as_ptr().add(j * blocks + b) as *const f64));
            let dv = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_mul_ps(d2, x2)), spread);
            *va = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), dv, *va);
        }
    }
    let mut out = [0f32; 4];
    for (j, o) in out.iter_mut().enumerate() {
        let mut acc = {
            let hi = _mm256_extractf128_ps(vacc[j], 1);
            let s4 = _mm_add_ps(_mm256_castps256_ps128(vacc[j]), hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            _mm_cvtss_f32(s1)
        };
        acc = odd_block_tail(
            rq,
            &xq[j * k..],
            &xs[j * blocks..],
            dfr,
            2 * pairs,
            blocks,
            acc,
        );
        *o = lo_sigma_x(lofr, &xsum_b[j * blocks..], blocks, acc);
    }
    out
}

/// **`Σ_b lo_b·Σx_b` — the affine half of the block dequant, and (measured) the largest single block
/// of scalar mass in the q4/q2 row kernels.**
///
/// `objdump` of the pre-rewrite `row_dot_q4_avx2` inner region: the vector loop is 30 instructions
/// per 64 nibble-MACs and runs `blocks/2` times, while this epilogue was 10 instructions (two
/// bounds-checked indexes, `vmovss`, `vmulss`, `vaddss`, the counter) running `blocks` times — 280
/// instructions against the vector loop's 420 at `k = 896`. It is a length-`blocks` f32 dot that was
/// sitting in a scalar loop.
///
/// **The products vectorize; the additions must not.** `acc` enters carrying the vector part, and the
/// reference form folds each term into it one at a time — f32 addition is not associative, so any
/// tree or split accumulator changes `to_bits()` and the equivalence gate would be measuring a
/// different function. So: `vmulps` computes eight products at a time (lanewise IEEE multiply = the
/// `mulss` it replaces, and Rust never contracts a `mul` + `add` into an FMA, so the split is exact),
/// and the eight are then folded into `acc` in the original order. Loads, multiplies and bounds
/// checks go from ~8·per-element to ~4 per eight; the dependent `addss` chain — the part that is
/// actually semantic — is untouched.
///
/// Takes the running `acc` and returns it with the epilogue folded in, so the left-to-right order
/// from `acc` survives literally (returning a delta and letting the caller add it would round twice).
///
/// The extent travels with the pointer instead of an index being checked against it: `chunks_exact`
/// fixes the trip count once as a function of both lengths, and the eight-wide bodies are
/// `[f32; 8]`, whose index provably cannot leave the array — so there is no bounds check to elide
/// and no `panic_bounds_check` landing pad, without an unchecked read anywhere.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[allow(unsafe_code)]
#[inline]
fn lo_sigma_x(lofr: &[f32], xsum_b: &[f32], blocks: usize, acc: f32) -> f32 {
    use std::arch::x86_64::*;
    let mut a = acc;
    let (lo, xm) = (&lofr[..blocks], &xsum_b[..blocks]);
    let mut buf = [0f32; 8];
    let mut lc = lo.chunks_exact(8);
    let mut xc = xm.chunks_exact(8);
    for (lch, xch) in lc.by_ref().zip(xc.by_ref()) {
        // SAFETY: `chunks_exact(8)` yields exactly 8 elements, and `buf` is 8 wide.
        #[allow(unsafe_code)]
        unsafe {
            let p = _mm256_mul_ps(_mm256_loadu_ps(lch.as_ptr()), _mm256_loadu_ps(xch.as_ptr()));
            _mm256_storeu_ps(buf.as_mut_ptr(), p);
        }
        for &v in buf.iter() {
            a += v;
        }
    }
    for (&lv, &xv) in lc.remainder().iter().zip(xc.remainder()) {
        a += lv * xv;
    }
    a
}

/// **The row's per-block `(d, lo)` scales, decoded from f16 ONCE per row.**
///
/// This is the compute the batched path came for, and it was hiding in plain sight: `f16_to_f32` is a
/// branchy scalar routine and the row kernels called it `2 · blocks` times PER DOT — 56 calls per
/// 896-wide row, against 28 `maddubs`. Per (row, activation) that decode is as much work as the
/// arithmetic; and it is *loop-invariant in the activation*, so a batch of `T` amortizes it `T`-fold.
/// (`Proj.dmf` already made exactly this move for the col-major chart — "the software f16 decode per
/// (block, row) was ~31M scalar bit-twiddles per token" — the ROW chart never got it.)
///
/// Same values, same order, so every dot is bit-identical to the decode-inside form.
///
/// ## The scalar routine was still 19–30% of prefill AFTER the hoist — `vcvtph2ps` is one instruction
///
/// Hoisting made the decode loop-invariant in the activation; it did not make it cheap. `objdump` of
/// the hoisted `decode_scales` shows LLVM autovectorized [`f16_to_f32`]'s *branches* — ~55
/// instructions per 8 halves (`vpcmpeqw`/`vpblendvps`/`vpandn`/`vpmovsxwd` reconstructing the
/// denormal, inf and NaN cases by hand) — because it cannot know the routine is the IEEE binary16
/// widening that x86-64-v3 already has in silicon. `perf` on `servefold prefill 640`
/// (`HASHTRINITY_POOL_WIDTH=6`): `decode_scales` 18.7% of P-core cycles / 30.0% of E-core cycles,
/// second only to `row_dot_q4_avx2` itself. F16C's `vcvtph2ps` does the same 8 halves in ONE.
///
/// **Bit-identical for all 65536 half patterns, not just the ones a checkpoint holds** — binary16 →
/// binary32 is an exact widening (every half is representable, denormal halves land on normal
/// floats), so the hardware and [`f16_to_f32`] agree on every finite input, on ±0 and on ±∞. They
/// disagree on exactly one class: `f16_to_f32` collapses every NaN to Rust's positive quiet
/// `f32::NAN`, while `vcvtph2ps` preserves the sign and payload. One `vcmpps`-unordered + `vblendvps`
/// restores that, so the equality is total — `decode_scales_exhaustive` asserts it over all 2^16.
#[inline]
/// **One row's `(d, lo)` scales as f32, from whichever face the projection carries.**
///
/// The per-32 face is two f16 per block; the TWO-LEVEL face is two u8 per block against a per-row
/// f16 super-pair (`Proj::qsub` / `Proj::qsup`), which is 0.5 bits/weight of metadata instead of
/// 1.0 and the whole of the 5.0 → 4.5 bits/weight the chart used to spend.
///
/// This is the seam, and it is why the layout change does not reach the kernel: the AVX2 inner loop
/// reads the f32 `d`/`lo` scratch this fills and cannot tell which face produced it.
pub(crate) fn decode_scales_row(
    w: &crate::serve::model::Proj,
    r: usize,
    blocks: usize,
    d: &mut [f32],
    lo: &mut [f32],
) {
    if !w.qsub.is_empty() {
        let (dsup, losup) = (f16_to_f32(w.qsup[r * 2]), f16_to_f32(w.qsup[r * 2 + 1]));
        let q = &w.qsub[r * blocks * 2..(r + 1) * blocks * 2];
        for b in 0..blocks.min(d.len()).min(lo.len()) {
            d[b] = q[b * 2] as f32 * dsup;
            lo[b] = (q[b * 2 + 1] as i8) as f32 * losup;
        }
        return;
    }
    decode_scales(
        &w.dfr[r * blocks..(r + 1) * blocks],
        &w.lofr[r * blocks..(r + 1) * blocks],
        d,
        lo,
    );
}

pub(crate) fn decode_scales(dfr: &[u16], lofr: &[u16], d: &mut [f32], lo: &mut [f32]) {
    let n = d.len().min(lo.len());
    widen_f16(&dfr[..n], &mut d[..n]);
    widen_f16(&lofr[..n], &mut lo[..n]);
}

/// `dst[i] = f16_to_f32(src[i])` for `i < min(len)` — the F16C face of [`f16_to_f32`], bit-identical
/// on all 2^16 inputs (see [`decode_scales`]; the NaN blend is what makes "all" literal). Carries its
/// own portable fallback, so callers need no `cfg` of their own.
#[inline]
pub(crate) fn widen_f16(src: &[u16], dst: &mut [f32]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "f16c",
        target_feature = "avx"
    ))]
    {
        use std::arch::x86_64::*;
        let n = src.len().min(dst.len());
        let mut sc = src[..n].chunks_exact(8);
        let mut dc = dst[..n].chunks_exact_mut(8);
        for (s, d) in sc.by_ref().zip(dc.by_ref()) {
            // SAFETY: `f16c`/`avx` are compile-time target features here (the x86-64-v3 ISA floor of
            // `.cargo/config.toml`), and both chunks are exactly 8 wide by construction.
            #[allow(unsafe_code)]
            unsafe {
                let qnan = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fc0_0000u32 as i32));
                let v = _mm256_cvtph_ps(_mm_loadu_si128(s.as_ptr() as *const __m128i));
                // `f16_to_f32` collapses every NaN half to the positive quiet NaN; the hardware keeps
                // sign and payload. Unordered-with-itself is exactly the NaN lanes.
                let m = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
                _mm256_storeu_ps(d.as_mut_ptr(), _mm256_blendv_ps(v, qnan, m));
            }
        }
        for (&s, d) in sc.remainder().iter().zip(dc.into_remainder()) {
            *d = f16_to_f32(s);
        }
        return;
    }
    #[allow(unreachable_code)]
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = f16_to_f32(s);
    }
}

/// One row's 2-bit dot (lever B). Per 32-block: load 8 packed bytes, broadcast to four 64-bit lanes,
/// `srlv_epi64` by `{0,2,4,6}` + mask `0x3` → the 32 codes `{0..3}` in order (lane L = codes `8L..8L+8`,
/// matching the `q2_chart` layout), one `maddubs` against the 32 int8 activations, `madd` to i32.
/// HALF the bytes of `row_dot_q4_avx2` (8 vs 16 per block) — the bandwidth win. `dot = Σ_b d_b·(Σ
/// code·xq)·xs_b + lo_b·Σx_b`, the same affine as q4.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[allow(unsafe_code)]
pub(crate) unsafe fn row_dot_q2_avx2(
    rq2: &[u8],
    xq: &[i8],
    xs: &[f32],
    xsum_b: &[f32],
    dfr: &[f32],
    lofr: &[f32],
    blocks: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(0x03);
    let ones = _mm256_set1_epi16(1);
    let shifts = _mm256_set_epi64x(6, 4, 2, 0); // lane 3→6, 2→4, 1→2, 0→0
                                                // DEFERRED reduction (matches `row_dot_q4_avx2`): keep the block's 8 i32 lanes, scale by the
                                                // block's `d·xs` (broadcast) and FMA into a VECTOR f32 accumulator — NO per-block horizontal sum.
                                                // Since `d_b·xs_b` is a scalar and hsum is linear, `Σ_b hsum(s32_b)·scale_b = hsum(Σ_b s32_b·scale_b)`,
                                                // so one hsum at the end is exact. The old per-block hsum (6 shuffle/add ops + a scalar float chain)
                                                // made 2-bit COMPUTE-bound and 6× slower than q4 despite reading half the bytes.
    let mut vacc = _mm256_setzero_ps();
    // The extent travels with the pointer: four zipped exact-chunk streams fix the trip count once,
    // so no `b` is ever compared against a length inside the loop (the two `cmp/je` + two
    // `panic_bounds_check` pads `dfr[b]`/`xs[b]` used to plant per iteration are gone).
    let wq = rq2[..blocks * 8].chunks_exact(8);
    let xw = xq[..blocks * 32].chunks_exact(32);
    for (((w, x), &d), &s) in wq.zip(xw).zip(&dfr[..blocks]).zip(&xs[..blocks]) {
        // 8 packed bytes → four 64-bit copies → per-lane right shift → 32 codes {0..3} in order
        let packed = _mm_loadl_epi64(w.as_ptr() as *const __m128i);
        let bcast = _mm256_broadcastq_epi64(packed);
        let codes = _mm256_and_si256(_mm256_srlv_epi64(bcast, shifts), mask);
        let xa = _mm256_loadu_si256(x.as_ptr() as *const __m256i);
        let s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(codes, xa), ones); // 8×i32
        let scale = _mm256_set1_ps(d * s);
        vacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), scale, vacc);
    }
    let acc = {
        let hi = _mm256_extractf128_ps(vacc, 1);
        let s4 = _mm_add_ps(_mm256_castps256_ps128(vacc), hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1)
    };
    lo_sigma_x(lofr, xsum_b, blocks, acc)
}

/// Quantize ONE activation for the superblock chart: int8 with one absmax scale per **256** (the
/// weight's own superblock partition), plus `Σq` per superblock as an INTEGER.
///
/// The int sum is the whole reason the epilogue collapses. The chart is `w = s·(code − 1)`, so
/// `Σ w·x = s·xs·(Σ code·q − Σ q)` — the offset is not a float term at all, it is one `vpsubd` of a
/// precomputed integer, once per 256 MACs. The per-32 affine chart cannot do this: its `lo` is an
/// independent f16 per block, so `Σ lo_b·Σx_b` is a genuine float dot of length `blocks`
/// (`lo_sigma_x`, which fe5f95d had to vectorize on its own).
///
/// The activation scale moves from per-32 to per-256 WITH the weight scale — it has to, or the
/// integer accumulation cannot cross a 32-block boundary and the format buys nothing. That is a
/// second quality cost on top of the weight one, it lands on the same 256-wide granule, and it is
/// measured in the same runs.
pub(crate) fn quantize_act_sb(xf: &[f32], k: usize) -> (Vec<i8>, Vec<f32>, Vec<i32>) {
    let nsb = q2sb_scales_per_row(k);
    let mut xq = vec![0i8; k];
    let (mut xs, mut ysum) = (vec![0f32; nsb], vec![0i32; nsb]);
    for sb in 0..nsb {
        let (lo, hi) = (sb * Q2SB_SUPER, ((sb + 1) * Q2SB_SUPER).min(k));
        let seg = &xf[lo..hi];
        let mx = seg.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        xs[sb] = s;
        let mut acc = 0i32;
        for (q, &v) in xq[lo..hi].iter_mut().zip(seg) {
            *q = (v / s).round() as i8;
            acc += *q as i32;
        }
        ysum[sb] = acc;
    }
    (xq, xs, ysum)
}

/// One row's SUPERBLOCK 2-bit dot — the format's kernel, shaped after `ggml_vec_dot_tq2_0_q8_K`.
///
/// Per 128-weight unit: ONE 32-byte load, three `srli_epi16`, four `and`, four 32-byte activation
/// loads, four `maddubs`, four i16 adds — 20 instructions for 128 byte-products. (The `srli_epi16` is
/// safe on byte-packed data: shifting 16-bit lanes drags the high byte's low bits down into the low
/// byte's *upper* bits, and the `and 3` discards exactly those.) Two units accumulate into the same
/// i16 pair, so the epilogue — `madd` to i32, one `vpsubd` for `Σq`, one broadcast, one FMA — is paid
/// once per 256 MACs instead of once per 32.
///
/// i16 headroom: `|code·q| ≤ 2·127`, `maddubs` pairs two of them (≤ 508), four such adds per
/// superblock lane ⇒ `|s0| ≤ 2032`, and the `Σq` offset (≤ 32512) is applied only after the widening
/// to i32. Nothing can overflow at any admissible input, which is why the accumulation may stay
/// narrow for a whole superblock.
///
/// The reduction is DEFERRED exactly as `row_dot_q2_avx2` defers it: eight f32 lanes across all
/// superblocks, one hsum at the end. [`row_dot_q2sb_portable`] mirrors that lane structure literally
/// so the two are bit-equal, not merely close.
///
/// **Measured density, `objdump` on the release binary, fe5f95d's counting rule** (MAC = one
/// weight-element × one activation-element product folded into the dot; only `vpmaddubsw`/`vpdpbusd`
/// create those, 32 byte-products per ymm; `vpmaddwd` against a constant `ones` is a reduction and
/// counts 0). The loop body is 43 instructions with 8 `vpmaddubsw` = 256 MACs, on BOTH instantiations
/// (`cpu_matvec_f32_with`'s row loop and `cpu_matmat_q2sb_into`'s):
///
/// ```text
///   ours row_dot_q2sb_avx2          43/256 = 0.1680
///   ggml_vec_dot_tq2_0_q8_K         44/256 = 0.1719   (counted the same way, same box)
///   ours row_dot_q2_avx2 (per-32)   25/64  = 0.3906
/// ```
///
/// The two kernels are the same shape; the one instruction is bookkeeping, not arithmetic — ggml
/// converts its f16 scale in the loop (`movzwl` + a 64 K lookup table) and subtracts a 16-lane
/// `bsums` vector, while this one reads a scale already widened per row by `widen_f16` and subtracts
/// a single i32 `Σq`. LLVM folded all EIGHT activation loads into the `vpmaddubsw` memory operands,
/// which is where the budget for that came from.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[allow(unsafe_code)]
unsafe fn row_dot_q2sb_avx2(
    rq: &[u8],
    xq: &[i8],
    xs: &[f32],
    ysum: &[i32],
    dsb: &[f32],
    k: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let m3 = _mm256_set1_epi8(3);
    let ones = _mm256_set1_epi16(1);
    let nunits = k / Q2SB_UNIT;
    let full = nunits / 2; // superblocks holding the full 2 units
    let mut vacc = _mm256_setzero_ps();
    // ONE UNIT: 32 bytes of codes against 128 int8 activations, folded into the (s0, s1) i16 pair.
    let unit = |s0: __m256i, s1: __m256i, wp: *const u8, xp: *const i8| -> (__m256i, __m256i) {
        let q = _mm256_loadu_si256(wp as *const __m256i);
        let q0 = _mm256_and_si256(q, m3);
        let q1 = _mm256_and_si256(_mm256_srli_epi16(q, 2), m3);
        let q2 = _mm256_and_si256(_mm256_srli_epi16(q, 4), m3);
        let q3 = _mm256_and_si256(_mm256_srli_epi16(q, 6), m3);
        let y0 = _mm256_loadu_si256(xp as *const __m256i);
        let y1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
        let y2 = _mm256_loadu_si256(xp.add(64) as *const __m256i);
        let y3 = _mm256_loadu_si256(xp.add(96) as *const __m256i);
        (
            _mm256_add_epi16(
                s0,
                _mm256_add_epi16(_mm256_maddubs_epi16(q0, y0), _mm256_maddubs_epi16(q1, y1)),
            ),
            _mm256_add_epi16(
                s1,
                _mm256_add_epi16(_mm256_maddubs_epi16(q2, y2), _mm256_maddubs_epi16(q3, y3)),
            ),
        )
    };
    // The extent travels with the pointer (as in `row_dot_q2_avx2`): four zipped exact-chunk streams
    // fix the trip count once, so no superblock index is ever compared against a length in the loop.
    let wq = rq[..full * 64].chunks_exact(64);
    let xw = xq[..full * Q2SB_SUPER].chunks_exact(Q2SB_SUPER);
    for ((((w, x), &d), &s), &ys) in wq
        .zip(xw)
        .zip(&dsb[..full])
        .zip(&xs[..full])
        .zip(&ysum[..full])
    {
        let (mut s0, mut s1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        (s0, s1) = unit(s0, s1, w.as_ptr(), x.as_ptr());
        (s0, s1) = unit(s0, s1, w.as_ptr().add(32), x.as_ptr().add(Q2SB_UNIT));
        let t = _mm256_madd_epi16(_mm256_add_epi16(s0, s1), ones);
        let t = _mm256_sub_epi32(t, _mm256_castsi128_si256(_mm_cvtsi32_si128(ys)));
        vacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), _mm256_set1_ps(d * s), vacc);
    }
    // ODD unit count (k = 896 ⇒ 7): the last superblock is a single 128-weight unit. Kept out of the
    // hot loop so the loop above stays a straight two-unit body with no per-superblock branch.
    if nunits % 2 == 1 {
        let (w, x) = (&rq[full * 64..], &xq[full * Q2SB_SUPER..]);
        let (mut s0, mut s1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        (s0, s1) = unit(s0, s1, w.as_ptr(), x.as_ptr());
        let t = _mm256_madd_epi16(_mm256_add_epi16(s0, s1), ones);
        let t = _mm256_sub_epi32(t, _mm256_castsi128_si256(_mm_cvtsi32_si128(ysum[full])));
        vacc = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(t),
            _mm256_set1_ps(dsb[full] * xs[full]),
            vacc,
        );
    }
    let hi = _mm256_extractf128_ps(vacc, 1);
    let s4 = _mm_add_ps(_mm256_castps256_ps128(vacc), hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)))
}

/// Portable twin of [`row_dot_q2sb_avx2`] — **the reference for the bit-exactness gate**, so it
/// mirrors the vector's REDUCTION ORDER rather than computing the mathematically equal thing in a
/// convenient order. `row_dot_q1_scalar` records why: f32 addition is not associative, so a reference
/// that sums left-to-right is a DIFFERENT function from a kernel that keeps eight lanes, and a gate
/// between them measures the difference of two functions instead of the correctness of one. Loosening
/// the gate to an epsilon would hide exactly the lane-mapping bugs it exists to catch.
///
/// The lane map, derived from the intrinsics: `maddubs` lane `j` holds byte products `2j, 2j+1`;
/// `madd_epi16(·, 1)` lane `l` holds i16 lanes `2l, 2l+1`. So i32 lane `l` accumulates byte positions
/// `4l..4l+4` of every plane of every unit in the superblock, and the `Σq` offset lands in lane 0
/// alone. `mul_add` is `vfmadd`, matching the kernel's fused multiply-add.
fn row_dot_q2sb_portable(
    rq: &[u8],
    xq: &[i8],
    xs: &[f32],
    ysum: &[i32],
    dsb: &[f32],
    k: usize,
) -> f32 {
    let nunits = k / Q2SB_UNIT;
    let nsb = nunits.div_ceil(2);
    let mut lanes = [0f32; 8];
    for sb in 0..nsb {
        let (u0, u1) = (sb * 2, ((sb + 1) * 2).min(nunits));
        let mut acc = [0i32; 8];
        for u in u0..u1 {
            for p in 0..4 {
                for i in 0..32 {
                    let c = ((rq[u * 32 + i] >> (2 * p)) & 3) as i32;
                    acc[i / 4] += c * xq[u * Q2SB_UNIT + p * 32 + i] as i32;
                }
            }
        }
        acc[0] -= ysum[sb];
        let scale = dsb[sb] * xs[sb];
        for (l, &a) in lanes.iter_mut().zip(acc.iter()) {
            *l = (a as f32).mul_add(scale, *l);
        }
    }
    // the kernel's hsum tree, literally: (lo+hi) → (+movehl) → (+shuffle-1).
    let s4 = [
        lanes[0] + lanes[4],
        lanes[1] + lanes[5],
        lanes[2] + lanes[6],
        lanes[3] + lanes[7],
    ];
    (s4[0] + s4[2]) + (s4[1] + s4[3])
}

/// Dispatch one superblock row dot: AVX2 where the ISA floor provides it, the portable mirror
/// otherwise or under `SERVEFOLD_PORTABLE`. The two are bit-equal by construction (see
/// [`row_dot_q2sb_portable`]), so unlike the q4/q2 charts this switch does not change the numbers —
/// `q2sb_kernel_matches_portable` asserts that, and `examples/q2sb_check` counts it over a matrix.
#[inline]
pub(crate) fn row_dot_q2sb(
    rq: &[u8],
    xq: &[i8],
    xs: &[f32],
    ysum: &[i32],
    dsb: &[f32],
    k: usize,
    force_portable: bool,
) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if !force_portable {
        // SAFETY: avx2 is a compile-time target feature here (the x86-64-v3 floor of
        // `.cargo/config.toml`); the slices are the caller's row/activation windows, whose lengths the
        // kernel's `chunks_exact` streams fix against `k`.
        #[allow(unsafe_code)]
        return unsafe { row_dot_q2sb_avx2(rq, xq, xs, ysum, dsb, k) };
    }
    let _ = force_portable;
    row_dot_q2sb_portable(rq, xq, xs, ysum, dsb, k)
}

/// One row's **CODEBOOK** dot — the Lloyd carrier's portable kernel, the bit-identity reference
/// the AVX2 twin is gated against.
///
/// Same activation contract as [`row_dot_portable`](super::matvec::row_dot_portable): `xq` is the
/// activation quantized to int8 per 32-block with absmax scale ([`quantize_act_cb`] makes it),
/// `xs[b]` that block's scale. The weight half: row `r`'s PACKED codes (`cb_code_at` decodes;
/// `bits` the code width), each weight `w = cb[code]·2^-32·s[bw]` with `bw = kk / block` the
/// weight's scale block (`block` a multiple of 32, so every 32-weight activation chunk sits in
/// exactly one weight block), `s` the row's scales already widened to f32.
///
/// Per chunk: the integer dot is exact — `|Σ cb·xq| ≤ 32·2^32·127 < 2^63` for block-scaled words
/// (`|w| ≤ 1 + 2^-11` after the absmax divide), and the kernel computes it in `i128` outright —
/// folded by the word scale `2^-32` (an exact power-of-two f32 multiply), then `s·xs`, one `a +=`
/// per chunk in f32. The `lo` epilogue is gone because a codebook word has no affine split.
#[allow(
    clippy::too_many_arguments,
    reason = "the kernel's arguments ARE the row's streams (codebook, packed codes, width, \
              scales, block size, quantized activation, activation scales, extent); a struct \
              would put a constructor on every call site in the matvec dispatch"
)]
pub(crate) fn row_dot_cb_portable(
    cb: &[i64],
    codes: &[u8],
    bits: u32,
    s: &[f32],
    block: usize,
    xq: &[i8],
    xs: &[f32],
    k: usize,
) -> f32 {
    const WORD_SCALE: f32 = 1.0 / 4294967296.0; // 2^-32, exact in f32
    let mut a = 0f32;
    for (c, cblk) in xq[..k].chunks(32).enumerate() {
        let base = c * 32;
        let bw = base / block;
        let mut q = 0i128;
        for (j, &x) in cblk.iter().enumerate() {
            let code = usize::from(cb_code_at(codes, base + j, bits, k));
            q += i128::from(cb[code]) * i128::from(x);
        }
        a += xs[c] * (s[bw] * (q as f32 * WORD_SCALE));
    }
    a
}

/// The codebook's 16-entry f32 lookup table — `cb[c]·2^-32` widened once, two `__m256` halves
/// for the `vpermd` blend tree. Built per matvec call (it depends only on `cb`, never on the
/// row), so no scratch field on `Proj` and no per-row rebuild.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub(crate) fn cb_f32_lut(cb: &[i64]) -> [std::arch::x86_64::__m256; 2] {
    use std::arch::x86_64::*;
    const WORD_SCALE: f32 = 1.0 / 4294967296.0; // 2^-32, exact in f32
    let mut t = [0f32; 16];
    for (t, &w) in t.iter_mut().zip(cb.iter().take(16)) {
        // `as f32` rounds the 33-significant-bit Q32.32 word to binary32 (nearest, ties even):
        // ≤ 2^-24 RELATIVE per weight — five orders under the fit's own quantization error.
        // This is the one place the AVX2 twin's contract differs from the portable one (exact
        // integer words); the row-bound test measures it and the kernel doc states it.
        *t = w as f32 * WORD_SCALE;
    }
    // SAFETY: `t` is `[f32; 16]`, aligned enough for unaligned loads, both halves in bounds.
    #[allow(unsafe_code)]
    unsafe {
        [
            _mm256_loadu_ps(t.as_ptr()),
            _mm256_loadu_ps(t.as_ptr().add(8)),
        ]
    }
}

/// One row's CODEBOOK dot on AVX2 — the 4-bit packed twin of [`row_dot_cb_portable`].
///
/// Layout: the codes are the q4 `rowq` byte-plane shape (low nibble = even weight, high nibble =
/// odd), so per 32-weight chunk 16 bytes unpack into FOUR 8-lane nibble vectors — lo planes for
/// weights 0..16, hi planes for 16..32 — with the same `and`/`srli` pair the q4 kernel uses. Each
/// nibble vector selects its codebook value from the 16-entry f32 LUT (`cb[c]·2^-32`) through
/// `vpermps` + one `blendv` (2 permutes + 1 shift + 1 blend per 8 weights; bit 3 of the code,
/// shifted into the sign bit, picks the table half), the int8 activations widen and convert
/// in-lane, and four `fmadd`s build the chunk's 8-lane partial, which hsums to ONE scalar folded
/// in the portable kernel's exact per-chunk shape: `a += xs[b] · (s[bw] · t)`.
///
/// ## The contract differs from the portable kernel, and by how much
///
/// The portable kernel's per-chunk integer dot is EXACT (`i128`) and rounds once per chunk; this
/// one multiplies per-weight f32 LUT values against per-weight f32 activations through a 4-deep
/// `fmadd` tree and hsums eight lanes. Two differences, each bounded:
/// 1. **LUT rounding** — `cb[c] as f32·2^-32` is ≤ 2^-24 RELATIVE per weight (a Q32.32 word of a
///    block-scaled weight carries up to 33 significant bits, binary32 24);
/// 2. **within-chunk f32 accumulation** — ≤ 32 FMAs, each moving the partial by ≤ 2^-24 of the
///    running magnitude.
///
/// The f16 scale widens exactly (f16→f32 is an exact widening), the `s·xs` products and the
/// serial per-chunk `a +=` are the portable kernel's own shape, and the code width is always 4
/// on this path (dispatch gates on it). The face's own error is the fit's quantization error,
/// measured at 1–7 % relative on real projections; the kernel contract sums to ≤ ~40·2^-24 ≈
/// 2.4e-6 relative of the dot magnitude — four orders under it, and far under the activation
/// quantization's `xs/2` half-step, which both kernels share. `row_dot_cb_avx2_within_bound`
/// asserts the bound row by row and prints the measured deltas.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[allow(unsafe_code)]
pub(crate) unsafe fn row_dot_cb_avx2(
    cb: &[i64],
    codes: &[u8],
    s: &[f32],
    block: usize,
    xq: &[i8],
    xs: &[f32],
    k: usize,
) -> f32 {
    use std::arch::x86_64::*;
    const WORD_SCALE: f32 = 1.0 / 4294967296.0; // 2^-32, exact in f32
                                                // the 16-entry LUT, f32 side (see the contract
                                                // note for its rounding), plus the two table
                                                // halves `vpermps` selects from.
    let mut t = [0f32; 16];
    for (t, &w) in t.iter_mut().zip(cb.iter().take(16)) {
        *t = w as f32 * WORD_SCALE;
    }
    // SAFETY: `t` is `[f32; 16]`; both loads read inside it (unaligned loads, no alignment need).
    let (l0, l1) = unsafe {
        (
            _mm256_loadu_ps(t.as_ptr()),
            _mm256_loadu_ps(t.as_ptr().add(8)),
        )
    };
    let nib = _mm256_set1_epi32(0x0F);
    let nch = k / 32;
    let mut a = 0f32;
    for (c, &xsc) in xs[..nch].iter().enumerate() {
        // 16 packed bytes: low nibbles = weights 0..16 of the chunk, high nibbles = 16..32.
        let raw = _mm_loadu_si128(codes.as_ptr().add(c * 16) as *const __m128i);
        let los = _mm256_and_si256(_mm256_cvtepu8_epi32(raw), nib);
        let los1 = _mm256_and_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(raw, 8)), nib);
        let hic = _mm_srli_epi64(raw, 4);
        let his = _mm256_and_si256(_mm256_cvtepu8_epi32(hic), nib);
        let his1 = _mm256_and_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(hic, 8)), nib);
        // 16-entry LUT through vpermps + blendv: lanes 0..7 from table half 0, 8..15 from half
        // 1, selected by the code's bit 3 shifted into the blend mask's sign bit (`<< 28`:
        // bit 3 · 2^28 = 2^31; `<< 29` would push it out of the lane entirely and misclassify
        // every code with bit 3 set but bit 2 clear).
        let lut = |d: std::arch::x86_64::__m256i| -> std::arch::x86_64::__m256 {
            _mm256_blendv_ps(
                _mm256_permutevar8x32_ps(l0, d),
                _mm256_permutevar8x32_ps(l1, d),
                _mm256_castsi256_ps(_mm256_slli_epi32(d, 28)),
            )
        };
        // activations, widened in the same split: weights 0..8 ↔ xq[0..8], … 24..32 ↔ xq[24..32].
        let xp = xq.as_ptr().add(c * 32);
        let x0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadu_si128(xp as *const __m128i)));
        let x1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadu_si128(
            xp.add(8) as *const __m128i
        )));
        let x2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadu_si128(
            xp.add(16) as *const __m128i
        )));
        let x3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadu_si128(
            xp.add(24) as *const __m128i
        )));
        // the chunk's 8-lane partial: lane l holds weights {l, l+8, l+16, l+24} products.
        let mut part = _mm256_mul_ps(lut(los), x0);
        part = _mm256_fmadd_ps(lut(los1), x1, part);
        part = _mm256_fmadd_ps(lut(his), x2, part);
        part = _mm256_fmadd_ps(lut(his1), x3, part);
        // hsum the 8 lanes → ONE scalar per chunk, then the portable per-chunk shape verbatim.
        let s4 = _mm_add_ps(_mm256_castps256_ps128(part), _mm256_extractf128_ps(part, 1));
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let tt = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
        let bw = (c * 32) / block;
        a += xsc * (s[bw] * tt);
    }
    // the tail chunk (k % 32 != 0): the same f32 contract, scalar through the same LUT values.
    let base = nch * 32;
    if base < k {
        let bw = base / block;
        let mut tt = 0f32;
        for (j, &x) in xq[base..k].iter().enumerate() {
            let code = usize::from(cb_code_at(codes, base + j, 4, k));
            tt += t[code] * f32::from(x);
        }
        a += xs[nch] * (s[bw] * tt);
    }
    a
}

/// Dispatch one codebook row dot: the AVX2 twin at 4 bits where the ISA floor provides it, the
/// portable kernel otherwise or under `SERVEFOLD_PORTABLE`. The two differ inside the stated
/// per-row bound (see [`row_dot_cb_avx2`]'s contract note), not bit-for-bit — unlike the q2sb
/// pair, so the switch DOES change numbers, by at most ~2.4e-6 relative of the dot.
#[allow(
    clippy::too_many_arguments,
    reason = "the kernel's arguments ARE the row's streams (codebook, packed codes, width, \
              scales, block size, quantized activation, activation scales, extent); a struct \
              would put a constructor on every call site in the matvec dispatch"
)]
#[inline]
pub(crate) fn row_dot_cb(
    cb: &[i64],
    codes: &[u8],
    bits: u32,
    s: &[f32],
    block: usize,
    xq: &[i8],
    xs: &[f32],
    k: usize,
    force_portable: bool,
) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if bits == 4 && !force_portable {
        // SAFETY: avx2 is a compile-time target feature here (the x86-64-v3 ISA floor of
        // `.cargo/config.toml`); `codes` is the caller's row window (`cb_row_bytes(k, 4)` bytes)
        // and `s`/`xs` the caller's widened scale rows, all sized against `k`.
        #[allow(unsafe_code)]
        return unsafe { row_dot_cb_avx2(cb, codes, s, block, xq, xs, k) };
    }
    let _ = force_portable;
    row_dot_cb_portable(cb, codes, bits, s, block, xq, xs, k)
}

/// One row's f16 dot (the full-precision serving kernel): 16 halves per step through two
/// `cvtph_ps` + FMA chains (two accumulators hide the FMA latency), horizontal sum at the end.
/// Streams 2 B/weight — half the f32 mirror the reference path reads.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[allow(unsafe_code)]
pub(crate) unsafe fn row_dot_f16_avx2(row: &[u16], xf: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0usize;
    while i + 16 <= n {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(i) as *const __m128i));
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(i + 8) as *const __m128i));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xf.as_ptr().add(i)), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xf.as_ptr().add(i + 8)), acc1);
        i += 16;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    let mut r = _mm_cvtss_f32(s1);
    while i < n {
        r += f16_to_f32(row[i]) * xf[i];
        i += 1;
    }
    r
}
