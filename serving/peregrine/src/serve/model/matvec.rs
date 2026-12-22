//! The projection DISPATCH: `cpu_matvec*` (one activation) and `cpu_matmat*` (a BATCH sharing
//! every row load) over whichever chart the `Proj` carries.

use super::*;
use nous::engine::chart_native::{
    act_plan_admitted, build_act_plan, native_dot_to_f32, row_dot_plan,
};
use nous::gpu::simt::Carrier;

/// The matvec gate hook (examples/matvec_check.rs): pack `w` (row-major bf16) as the given
/// chart and return (kernel-path, portable-path, f32-mirror) outputs for the same `x`.
pub fn cpu_matvec_check(
    carrier: Carrier,
    w_bf16: &[u16],
    x: &[f64],
    m: usize,
    k: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let p = pack_proj(carrier, &[w_bf16], k, true);
    let kernel = cpu_matvec_with(&p, x, false);
    let portable = cpu_matvec_with(&p, x, true);
    let mirror: Vec<f64> = (0..m)
        .map(|r| (0..k).map(|kk| p.cpu[r * k + kk] as f64 * x[kk]).sum())
        .collect();
    (kernel, portable, mirror)
}

/// SERVEFOLD_PORTABLE read once — a getenv per matvec call takes the env lock ~97×/token.
fn portable_forced() -> &'static bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    F.get_or_init(|| std::env::var_os("SERVEFOLD_PORTABLE").is_some())
}

pub(crate) fn cpu_matvec(w: &Proj, x: &[f64]) -> Vec<f64> {
    cpu_matvec_with(w, x, *portable_forced())
}

/// Public matvec for kernel-correctness checks (examples/q2_check.rs): the kernel path over `w`.
/// [`cpu_matvec_f32`] exported for the batched-path equivalence gate — the batched projection must
/// agree with the sequential one BIT-FOR-BIT, not approximately, or the argmax gate stops meaning
/// anything about the served model.
pub fn cpu_matvec_f32_pub(w: &Proj, x: &[f64]) -> Vec<f32> {
    cpu_matvec_f32(w, x)
}

pub fn cpu_matvec_pub(w: &Proj, x: &[f64]) -> Vec<f64> {
    cpu_matvec_with(w, x, false)
}

/// [`cpu_matvec_f32_pub`] with the portable/kernel switch given EXPLICITLY, so a gate can run both
/// sides in one process. `SERVEFOLD_PORTABLE` is a `OnceLock` (a getenv per matvec takes the env lock
/// ~97×/token), which means the env var cannot be flipped mid-run — without this entry a
/// kernel-vs-portable comparison would have to be two processes and could not diff `to_bits()`.
pub fn cpu_matvec_f32_forced(w: &Proj, x: &[f64], force_portable: bool) -> Vec<f32> {
    cpu_matvec_f32_with(w, x, force_portable)
}

/// The f64 face over the f32 kernel: every path below already accumulates in f32 and the widening
/// is monotone, so this is bit-identical to the old direct-f64 write — the f64 API is a view.
fn cpu_matvec_with(w: &Proj, x: &[f64], force_portable: bool) -> Vec<f64> {
    cpu_matvec_f32_with(w, x, force_portable)
        .iter()
        .map(|&v| v as f64)
        .collect()
}

/// As `cpu_matvec` but returning the kernel's NATIVE f32 accumulators — no widening pass. For the
/// lm head (vocab = 151936 rows) the f64 conversion was a pure-waste 1.2 MB write + 1.2 MB argmax
/// read per token; this is the hot decode path (`apply_lm_f32` / `cpu_step_f32`).
pub(crate) fn cpu_matvec_f32(w: &Proj, x: &[f64]) -> Vec<f32> {
    cpu_matvec_f32_with(w, x, *portable_forced())
}

/// **Batched projection: the same weight row, read ONCE, dotted against `b` activations.**
///
/// Decode is bandwidth-bound — one token streams the whole matrix to do `m` dot products, ~1 FLOP
/// per byte. PREFILL does not have to be: `b` tokens can share every row load, turning `b` matrix
/// reads into one and moving the wall from memory to arithmetic. That is the same surplus
/// `[THESIS]` §1 rests on (llama.cpp on this box: 6536 tok/s pp512 against 120 tg128, a 54x ratio),
/// and until now `servefold` collected NONE of it — `session_generate_stream` folds the prefill one
/// token at a time through `advance_h`, i.e. it prefills at DECODE speed.
///
/// It matters more for the walker than for a normal stack: the active window is reassembled every
/// turn (evidence spans change, so the prompt is never a prefix of the last one), so the walker
/// re-prefills O(window) PER TURN where an append-only cache pays only for new tokens. The one
/// operation this architecture leans on hardest was the unbatched one.
///
/// **No new kernels.** This is a loop REORDER around the existing per-row dots, so each output is
/// bit-identical to `cpu_matvec_f32` on the same activation — the argmax gate stays meaningful.
/// Carriers without a quantized row chart fall back to `b` sequential calls (correct, just no win).
pub fn cpu_matmat_f32(w: &Proj, xs_in: &[&[f64]]) -> Vec<Vec<f32>> {
    let (b, m) = (xs_in.len(), w.m);
    let mut out = vec![0f32; b * m];
    cpu_matmat_f32_into(w, xs_in, &mut out);
    (0..b).map(|i| out[i * m..(i + 1) * m].to_vec()).collect()
}

/// Activations per batch TILE inside [`cpu_matmat_f32_into`]. The first cut of the batched projection
/// held the whole batch in the inner loop and measured **0.80× at b=512** — because the loop then
/// walks `b·k` bytes of quantized activation PER ROW (512 × 896 B = 459 KB, far past L1/L2), trading
/// the weight traffic it saved for activation traffic it created. Tiling closes that: `T` activations
/// (T × 896 B ≈ 14 KB at T = 16) stay in L1 while the row range streams once per tile, so the weight
/// stream is amortized `T`-fold and nothing else grows. `SERVEFOLD_MATMAT_TILE` overrides.
fn matmat_tile() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("SERVEFOLD_MATMAT_TILE")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&t| t > 0)
            .unwrap_or(16)
    })
}

/// [`cpu_matmat_f32`] writing a caller-owned **batch-major** buffer (`out[i * m + r]`, length `b·m`)
/// — the form the batched prefill uses so a 640-position layer does not allocate `b` row vectors per
/// projection per layer.
pub fn cpu_matmat_f32_into(w: &Proj, xs_in: &[&[f64]], out: &mut [f32]) {
    let b = xs_in.len();
    let (m, k) = (w.m, w.k);
    let force_portable = *portable_forced();
    assert_eq!(out.len(), b * m, "matmat out buffer must be b*m");
    // Only the quantized row charts have a row-reusable kernel; anything else stays sequential.
    //
    // `SERVEFOLD_PORTABLE` stays sequential TOO, and that is a correctness constraint, not laziness:
    // with a q4 chart the portable sequential path walks the COL-MAJOR `words` and accumulates
    // `d·(Σq·x) + lo·Σx` per block into a running row accumulator, while the row-chart scalar dot sums
    // the `d` terms first and the `lo` terms after. Same value, different f32 association — so a
    // batched portable path would be a few ULP off the sequential one it is supposed to reproduce.
    // The ISA floor here is x86-64-v3; the portable walk is the escape hatch, and it keeps its own
    // numbers.
    // SUPERBLOCK chart: batched the same way (tile-outer, row-middle, activation-inner), and it may
    // take the PORTABLE row dot batched too — unlike the q4/q2 charts, whose scalar walk associates
    // the `d` and `lo` sums differently from their kernels, `row_dot_q2sb_portable` is bit-equal to
    // `row_dot_q2sb_avx2`, so batching it cannot move a number.
    if b > 0 && !w.rowq2s.is_empty() {
        cpu_matmat_q2sb_into(w, xs_in, out, force_portable);
        return;
    }
    if b == 0 || force_portable || (w.rowq.is_empty() && w.rowq2.is_empty()) || k % 32 != 0 {
        for (i, x) in xs_in.iter().enumerate() {
            out[i * m..(i + 1) * m].copy_from_slice(&cpu_matvec_f32(w, x));
        }
        return;
    }
    let blocks = k / 32;
    // Quantize each activation ONCE, into flat per-batch strides. This is the same per-32-block
    // int8 quantization the scalar path does; hoisting it out of the row loop is why the row can
    // then be reused across the batch without redoing it `m` times.
    let mut xq = vec![0i8; b * k];
    let mut xsc = vec![0f32; b * blocks];
    let mut xsum = vec![0f32; b * blocks];
    {
        // Per-activation and independent, so it parallelizes without touching the arithmetic: the
        // same absmax/round each position would have got on its own. Serial it is ~10% of a wide
        // batched layer (b·k round-trips against a b·m/T-amortized weight stream).
        let pool = apeiron::map::hashtrinity::par::Pool::global();
        let nt = pool.width().min(b).max(1);
        let (qp, sp, mp) = (
            apeiron::map::hashtrinity::par::SendPtr(xq.as_mut_ptr()),
            apeiron::map::hashtrinity::par::SendPtr(xsc.as_mut_ptr()),
            apeiron::map::hashtrinity::par::SendPtr(xsum.as_mut_ptr()),
        );
        pool.dispatch(nt, |t| {
            let mut i = t;
            while i < b {
                let xf: Vec<f32> = xs_in[i].iter().map(|&v| v as f32).collect();
                // SAFETY: position i is claimed by exactly one task (stride nt over 0..b), and each
                // writes only its own `i`-strided windows; the dispatch barrier orders them.
                let qrow = unsafe { std::slice::from_raw_parts_mut(qp.add(i * k), k) };
                for bl in 0..blocks {
                    let seg = &xf[bl * 32..bl * 32 + 32];
                    let mx = seg.iter().fold(0f32, |m2, &v| m2.max(v.abs()));
                    let sc = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                    unsafe {
                        *sp.add(i * blocks + bl) = sc;
                        *mp.add(i * blocks + bl) = seg.iter().sum();
                    }
                    for (q, &v) in qrow[bl * 32..bl * 32 + 32].iter_mut().zip(seg) {
                        *q = (v / sc).round() as i8;
                    }
                }
                i += nt;
            }
        });
    }
    let pool = apeiron::map::hashtrinity::par::Pool::global();
    let nt = pool.width().min(m.div_ceil(64)).max(1);
    let per = m.div_ceil(nt);
    let optr = apeiron::map::hashtrinity::par::SendPtr(out.as_mut_ptr());
    let (xqr, xscr, xsumr) = (&xq, &xsc, &xsum);
    let tile = matmat_tile();
    pool.dispatch(nt, |t| {
        let (r0, r1) = (t * per, ((t + 1) * per).min(m));
        if r0 >= r1 {
            return;
        }
        // TILE-outer, ROW-middle, activation-inner. Per tile the task streams its row range once and
        // reuses each row `≤ T` times; the tile's quantized activations (T·k bytes) sit in L1 for the
        // whole sweep. Whole-batch-inner (the b = 512 shape that measured 0.80×) has the same weight
        // traffic but a working set `b/T` times bigger.
        let (mut dbuf, mut lobuf) = (vec![0f32; blocks], vec![0f32; blocks]);
        for i0 in (0..b).step_by(tile) {
            let i1 = (i0 + tile).min(b);
            for r in r0..r1 {
                // ONE f16 decode of this row's scales for the whole tile — `2 · blocks` branchy
                // scalar conversions amortized over `T` activations instead of paid per dot. This,
                // not the weight stream, is the compute the sequential loop repeats.
                decode_scales_row(w, r, blocks, &mut dbuf, &mut lobuf);
                let (dfr, lofr) = (&dbuf[..], &lobuf[..]);
                // ── REGISTER-BLOCKED q4: four activations per weight unpack (0.230 vs 0.3125
                // instr/MAC; see `row_dot_q4_avx2_x4`). Only the q4 chart has the blocked form, and
                // only whole groups of 4 take it — the remainder falls through to the row dot below,
                // which computes the identical value.
                // (only the AVX2 arm advances `i`; the portable walk recomputes it per group)
                #[cfg_attr(
                    not(all(target_arch = "x86_64", target_feature = "avx2")),
                    allow(unused_mut)
                )]
                let mut i = i0;
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                if w.rowq2.is_empty() && !w.rowq.is_empty() && !force_portable {
                    let kh = k / 2;
                    let rq = &w.rowq[r * kh..(r + 1) * kh];
                    while i + 4 <= i1 {
                        let v = unsafe {
                            row_dot_q4_avx2_x4(
                                rq,
                                &xqr[i * k..],
                                &xscr[i * blocks..],
                                &xsumr[i * blocks..],
                                k,
                                dfr,
                                lofr,
                                blocks,
                            )
                        };
                        for (j, &vj) in v.iter().enumerate() {
                            // SAFETY: as the single-activation write below — row `r` is owned by this
                            // task and the `(i+j) * m + r` slots are disjoint across tasks and `i`.
                            unsafe { *optr.add((i + j) * m + r) = vj };
                        }
                        i += 4;
                    }
                }
                for i in i..i1 {
                    let (q, sc, sm) = (
                        &xqr[i * k..(i + 1) * k],
                        &xscr[i * blocks..(i + 1) * blocks],
                        &xsumr[i * blocks..(i + 1) * blocks],
                    );
                    // the row slices are loop-invariant in `i` — that reuse IS the optimization.
                    let v = {
                        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                        {
                            if !w.rowq2.is_empty() && !force_portable {
                                let kq = k / 4;
                                unsafe {
                                    row_dot_q2_avx2(
                                        &w.rowq2[r * kq..(r + 1) * kq],
                                        q,
                                        sc,
                                        sm,
                                        dfr,
                                        lofr,
                                        blocks,
                                    )
                                }
                            } else if !w.rowq.is_empty() && !force_portable {
                                let kh = k / 2;
                                unsafe {
                                    row_dot_q4_avx2(
                                        &w.rowq[r * kh..(r + 1) * kh],
                                        q,
                                        sc,
                                        sm,
                                        dfr,
                                        lofr,
                                        blocks,
                                    )
                                }
                            } else {
                                row_dot_portable(w, r, q, sc, sm, dfr, lofr, blocks, k)
                            }
                        }
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                        {
                            row_dot_portable(w, r, q, sc, sm, dfr, lofr, blocks, k)
                        }
                    };
                    // SAFETY: row r is owned by exactly one task; the `i * m + r` slots it writes are
                    // disjoint across tasks and across i. The dispatch barrier orders them before read.
                    unsafe { *optr.add(i * m + r) = v };
                }
            }
        }
    });
}

/// [`cpu_matmat_f32_into`] for the SUPERBLOCK chart. Same shape as the per-32 batched path — quantize
/// every activation once in parallel, then tile-outer / row-middle / activation-inner so a row's
/// codes are streamed once per tile and reused `≤ T` times — with two simplifications the format
/// hands over: the per-row scale decode is `nsb` halves instead of `2·blocks` (4 vs 56 at k = 896),
/// and there is no `lo` stream to decode at all. Each output is the identical call the sequential
/// path makes, so `servefold prefill`'s bit-exactness gate stays meaningful.
fn cpu_matmat_q2sb_into(w: &Proj, xs_in: &[&[f64]], out: &mut [f32], force_portable: bool) {
    let (b, m, k) = (xs_in.len(), w.m, w.k);
    let nsb = q2sb_scales_per_row(k);
    let mut xq = vec![0i8; b * k];
    let mut xsc = vec![0f32; b * nsb];
    let mut ysum = vec![0i32; b * nsb];
    {
        let pool = apeiron::map::hashtrinity::par::Pool::global();
        let nt = pool.width().min(b).max(1);
        let (qp, sp, mp) = (
            apeiron::map::hashtrinity::par::SendPtr(xq.as_mut_ptr()),
            apeiron::map::hashtrinity::par::SendPtr(xsc.as_mut_ptr()),
            apeiron::map::hashtrinity::par::SendPtr(ysum.as_mut_ptr()),
        );
        pool.dispatch(nt, |t| {
            let mut i = t;
            while i < b {
                let xf: Vec<f32> = xs_in[i].iter().map(|&v| v as f32).collect();
                let (q, s, y) = quantize_act_sb(&xf, k);
                // SAFETY: position i is claimed by exactly one task (stride nt over 0..b); each writes
                // only its own i-strided windows, and the dispatch barrier orders them.
                unsafe {
                    std::slice::from_raw_parts_mut(qp.add(i * k), k).copy_from_slice(&q);
                    std::slice::from_raw_parts_mut(sp.add(i * nsb), nsb).copy_from_slice(&s);
                    std::slice::from_raw_parts_mut(mp.add(i * nsb), nsb).copy_from_slice(&y);
                }
                i += nt;
            }
        });
    }
    let pool = apeiron::map::hashtrinity::par::Pool::global();
    let nt = pool.width().min(m.div_ceil(64)).max(1);
    let per = m.div_ceil(nt);
    let optr = apeiron::map::hashtrinity::par::SendPtr(out.as_mut_ptr());
    let (xqr, xscr, ysr) = (&xq, &xsc, &ysum);
    let tile = matmat_tile();
    pool.dispatch(nt, |t| {
        let (r0, r1) = (t * per, ((t + 1) * per).min(m));
        if r0 >= r1 {
            return;
        }
        let mut dbuf = vec![0f32; nsb];
        let kq = k / 4;
        for i0 in (0..b).step_by(tile) {
            let i1 = (i0 + tile).min(b);
            for r in r0..r1 {
                widen_f16(&w.dsb[r * nsb..(r + 1) * nsb], &mut dbuf);
                let rq = &w.rowq2s[r * kq..(r + 1) * kq];
                for i in i0..i1 {
                    let v = row_dot_q2sb(
                        rq,
                        &xqr[i * k..(i + 1) * k],
                        &xscr[i * nsb..(i + 1) * nsb],
                        &ysr[i * nsb..(i + 1) * nsb],
                        &dbuf,
                        k,
                        force_portable,
                    );
                    // SAFETY: row r is owned by exactly one task; the `i * m + r` slots it writes are
                    // disjoint across tasks and across i, and the dispatch barrier orders them.
                    unsafe { *optr.add(i * m + r) = v };
                }
            }
        }
    });
}

/// Scalar row dot over the `rowq2`/`rowq` charts — the same per-block affine the AVX2 kernels apply,
/// factored out so [`cpu_matmat_f32`] has one fallback instead of an inline copy per carrier. The
/// sequential matvec's portable route and the rows-subset route run this same walk, so the tests
/// can pin each route against it directly.
#[allow(
    clippy::too_many_arguments,
    reason = "the kernel's arguments ARE the row's streams (chart, activation quantization, activation scales, block sums, extent); a struct would put a constructor on every call site in the dispatch"
)]
pub(crate) fn row_dot_portable(
    w: &Proj,
    r: usize,
    xq: &[i8],
    xs: &[f32],
    xsum_b: &[f32],
    dfr: &[f32],
    lofr: &[f32],
    blocks: usize,
    k: usize,
) -> f32 {
    let mut a = 0f32;
    if !w.rowq2.is_empty() {
        let kq = k / 4;
        let rq2 = &w.rowq2[r * kq..(r + 1) * kq];
        for b in 0..blocks {
            let mut q = 0i32;
            for j in 0..8 {
                let byte = rq2[b * 8 + j];
                q += (byte & 3) as i32 * xq[b * 32 + j] as i32
                    + ((byte >> 2) & 3) as i32 * xq[b * 32 + 8 + j] as i32
                    + ((byte >> 4) & 3) as i32 * xq[b * 32 + 16 + j] as i32
                    + ((byte >> 6) & 3) as i32 * xq[b * 32 + 24 + j] as i32;
            }
            a += dfr[b] * xs[b] * q as f32;
        }
    } else {
        let kh = k / 2;
        let rq = &w.rowq[r * kh..(r + 1) * kh];
        for b in 0..blocks {
            let mut q = 0i32;
            for j in 0..16 {
                let byte = rq[b * 16 + j];
                q += (byte & 15) as i32 * xq[b * 32 + j] as i32
                    + ((byte >> 4) & 15) as i32 * xq[b * 32 + 16 + j] as i32;
            }
            a += dfr[b] * xs[b] * q as f32;
        }
    }
    for b in 0..blocks {
        a += lofr[b] * xsum_b[b];
    }
    a
}

/// **The projection restricted to a ROW SUBSET — `out[i] = Σ_k W[rows[i], k]·x[k]`.**
///
/// Every `cpu_matvec*` face projects ALL `m` rows. For the lm head that is **151 936 rows**, so a
/// caller that needs the logit of six specific tokens — a cross-entropy probe, a cloze scorer, a
/// forced-continuation grade — does **25 322× more row dots than it reads**. `chart_get_row` is not
/// this primitive: it DEQUANTISES a row to f32 and hands it back, so a caller that wants a dot pays
/// a `k`-wide materialisation and then writes its own reduction, which is a second arithmetic and
/// not the served one.
///
/// **Bit-exact against the full projection by construction, not by agreement.** The activation
/// preparation is the same code on the same `x` (one `xf` widen; one per-32-block absmax/round for
/// the packed charts; one `quantize_act_sb` for the superblock chart), and each requested row runs
/// the SAME `row_dot_*` kernel with the SAME arguments that row would have got at its own index in
/// [`cpu_matvec_f32_with`]. Rows are independent there — every branch writes `out[r]` from row `r`'s
/// bytes alone — so restricting the row set cannot re-associate anything. Every face is a per-row
/// kernel call on both sides (the portable row-chart walk included), so the identity holds in every
/// build; the old col-major `words` fallback — row-BLOCKED in the full projection, per-row here —
/// is gone, and a chart that fills no `words` no longer has a branch that would index one.
///
/// Serial over `rows`: the intended sizes are 1–64, where a pool barrier costs more than the dots.
pub fn cpu_matvec_f32_rows(w: &Proj, x: &[f64], rows: &[usize]) -> Vec<f32> {
    cpu_matvec_f32_rows_with(w, x, rows, *portable_forced())
}

/// [`cpu_matvec_f32_rows`] with the portable/kernel switch given explicitly — the shape
/// [`cpu_matvec_f32_forced`] has, so one process can diff both sides.
pub fn cpu_matvec_f32_rows_with(
    w: &Proj,
    x: &[f64],
    rows: &[usize],
    force_portable: bool,
) -> Vec<f32> {
    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let (m, k) = (w.m, w.k);
    for &r in rows {
        assert!(r < m, "row {r} out of range for a {m}-row projection");
    }
    // ── PQ2_0 AS STORED (the rotated-basis face): the fold on the activation, then the direct
    // chart fold on the requested rows — the identical group terms the full projection sums.
    if let Some(pq) = &w.pq2 {
        return pq
            .chart_fold_rows(&xf, rows)
            .unwrap_or_else(|e| panic!("{e}"));
    }
    // ── FULL-PRECISION row chart (`rowh`) ──
    if !w.rowh.is_empty() {
        return rows
            .iter()
            .map(|&r| {
                let row = &w.rowh[r * k..(r + 1) * k];
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "f16c",
                    target_feature = "fma"
                ))]
                if !force_portable {
                    return unsafe { row_dot_f16_avx2(row, &xf) };
                }
                let _ = force_portable;
                row.iter()
                    .zip(&xf)
                    .map(|(&h, &xv)| f16_to_f32(h) * xv)
                    .sum::<f32>()
            })
            .collect();
    }
    // ── CODEBOOK face: the same kernel and activation prep as `cpu_matvec_f32_with`'s arm,
    // restricted to the requested rows. The kernel switch (`row_dot_cb`) is the same one, so
    // `SERVEFOLD_PORTABLE` moves the value by at most the stated AVX2 contract bound here too.
    if !w.cb.is_empty() {
        let bits = cb_bits(w.cb.len());
        let prb = cb_row_bytes(k, bits);
        let block = codebook_block_of(w);
        let blocks = k_blocks(k, block);
        let (xq, xs) = quantize_act_cb(&xf);
        let mut sbuf = vec![0f32; blocks];
        return rows
            .iter()
            .map(|&r| {
                cb_scale_row(w, r, &mut sbuf);
                row_dot_cb(
                    &w.cb,
                    &w.cbc[r * prb..(r + 1) * prb],
                    bits,
                    &sbuf,
                    block,
                    &xq,
                    &xs,
                    k,
                    force_portable,
                )
            })
            .collect();
    }
    // ── SUPERBLOCK 2-bit chart ──
    if !w.rowq2s.is_empty() {
        let nsb = q2sb_scales_per_row(k);
        let (xq, xsb, ysum) = quantize_act_sb(&xf, k);
        let mut dbuf = vec![0f32; nsb];
        let kq = k / 4;
        return rows
            .iter()
            .map(|&r| {
                widen_f16(&w.dsb[r * nsb..(r + 1) * nsb], &mut dbuf);
                row_dot_q2sb(
                    &w.rowq2s[r * kq..(r + 1) * kq],
                    &xq,
                    &xsb,
                    &ysum,
                    &dbuf,
                    k,
                    force_portable,
                )
            })
            .collect();
    }
    // ── NATIVE face (`rown`): the same plan the sequential route builds, the same
    // `row_dot_plan` per row — the subset is the full projection restricted, exactly the way
    // the other faces restrict. A plan the admission refuses falls to the mirror walk below,
    // which refuses a face with no `cpu`, naming `native`.
    if !w.rown.is_empty() {
        if let Some((plan, scale)) = native_plan(w, x) {
            let (qk, bb) = crate::serve::gguf::block_geom(w.rown_ty)
                .expect("native face of a known ggml type");
            let (qk, bb) = (qk, bb);
            let blocks = k / qk;
            // the same one-read-per-call `SERVEFOLD_ROWS` choice the sequential route makes
            let fast = !force_portable && rows_mode() == RowsMode::Fast;
            return rows
                .iter()
                .map(|&r| {
                    let row = &w.rown[r * blocks * bb..(r + 1) * blocks * bb];
                    native_row_dot(w.rown_ty, row, blocks, &plan, scale, fast, force_portable)
                })
                .collect();
        }
    }
    // ── f32 mirror (no packed chart) ──
    if w.rowq.is_empty() && w.rowq2.is_empty() {
        if w.cpu.is_empty() {
            // The same refusal `cpu_matvec_f32_with` makes: no servable CPU face, so name the
            // face kind instead of indexing an empty stream.
            panic!(
                "projection {m}×{k}: no servable CPU face — the dispatch names `{}` and every stream it reads is empty",
                w.cpu_face()
            );
        }
        return rows
            .iter()
            .map(|&r| {
                let row = &w.cpu[r * k..(r + 1) * k];
                (0..k).map(|kk| row[kk] * xf[kk]).sum::<f32>()
            })
            .collect();
    }
    // ── the packed row charts: one activation quantization, then per-row kernels ──
    let blocks = k / 32;
    let mut xq = vec![0i8; k];
    let mut xs = vec![0f32; blocks];
    let mut xsum_b = vec![0f32; blocks];
    for b in 0..blocks {
        let seg = &xf[b * 32..b * 32 + 32];
        let mx = seg.iter().fold(0f32, |m2, &v| m2.max(v.abs()));
        let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        xs[b] = s;
        xsum_b[b] = seg.iter().sum();
        for (q, &v) in xq[b * 32..b * 32 + 32].iter_mut().zip(seg) {
            *q = (v / s).round() as i8;
        }
    }
    let (mut dbuf, mut lobuf) = (vec![0f32; blocks], vec![0f32; blocks]);
    rows.iter()
        .map(|&r| {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            if !force_portable {
                decode_scales_row(w, r, blocks, &mut dbuf, &mut lobuf);
                if !w.rowq2.is_empty() {
                    let kq = k / 4;
                    return unsafe {
                        row_dot_q2_avx2(
                            &w.rowq2[r * kq..(r + 1) * kq],
                            &xq,
                            &xs,
                            &xsum_b,
                            &dbuf,
                            &lobuf,
                            blocks,
                        )
                    };
                }
                let kh = k / 2;
                return unsafe {
                    row_dot_q4_avx2(
                        &w.rowq[r * kh..(r + 1) * kh],
                        &xq,
                        &xs,
                        &xsum_b,
                        &dbuf,
                        &lobuf,
                        blocks,
                    )
                };
            }
            // the SAME portable kernel the sequential and batched paths run, on the SAME
            // per-row decode — the subset is the full projection restricted, in every build.
            // (The old code walked the col-major `words` face here: a second f32 association
            // against every other path, and an index into an empty Vec on a chart that fills
            // no `words` — the rowq direct packs and every dead-face shed.)
            decode_scales_row(w, r, blocks, &mut dbuf, &mut lobuf);
            row_dot_portable(w, r, &xq, &xs, &xsum_b, &dbuf, &lobuf, blocks, k)
        })
        .collect()
}

/// One activation, quantized for the native face: the chart families' plan (`Q5_K`/`Q6_K`/`Q8_0`,
/// [`nous::engine::chart_native::ActPlan`]) or the IQ4 carriers' int8 chart (`IQ4_XS`/`IQ4_NL`,
/// [`nous::engine::iq4_carrier::Q8Activation`] - the same per-32 power-of-two scales and int8
/// codes, through the carrier's public door), each under the pre-shift scale its admission
/// demanded. Orca item 710: the owner law - the stored block is the carrier, so an IQ4 row is
/// folded by the carrier's row dot exactly, in Q32.32; no f32 weight is ever formed.
enum NativePlan {
    Chart(nous::engine::chart_native::ActPlan),
    Iq4(nous::engine::iq4_carrier::Q8Activation),
}

/// The native face's plan, with the activation PRE-SHIFT the exact-`i128` admission demands:
/// the dot is linear in `x`, so quantizing `x·2^-t` (exact — `t` is a power of two) and
/// scaling the row results back by `2^t` serves any finite magnitude on the same kernels.
/// The tiny fixture's hc activations reach 3.7e6, past the narrow `Q8_0` admission's
/// `|x| ≲ 127·2^12`; the real file's hidden states sit far below it, so `t = 0` there and
/// this costs one admission check. `None` (a non-finite lane even scaled, or past the 96
/// shift cap) falls through to the named refusal. The IQ4 carriers take the Q32.32 vector
/// itself (`Q8Activation::quantize`), and its refusal - a `S_b·xq_j` that would leave `i64` -
/// is the same reason to shift.
fn native_plan(w: &Proj, x: &[f64]) -> Option<(NativePlan, f32)> {
    let iq4 = crate::serve::model::loaders::iq4_carrier_type(w.rown_ty);
    let mut t = 0i32;
    loop {
        let scaled: Vec<f64> = if t == 0 {
            x.to_vec()
        } else {
            let f = 2f64.powi(-t);
            x.iter().map(|&v| v * f).collect()
        };
        if iq4 {
            if let Some(act) = q32_32(&scaled)
                .and_then(|xi| nous::engine::iq4_carrier::Q8Activation::quantize(&xi))
            {
                return Some((NativePlan::Iq4(act), 2f32.powi(t)));
            }
        } else if let Some(p) = build_act_plan(&scaled) {
            if act_plan_admitted(w.rown_ty, w.k, &p) {
                return Some((NativePlan::Chart(p), 2f32.powi(t)));
            }
        }
        t += 4;
        if t > 96 {
            return None;
        }
    }
}

/// `x·2^32` rounded to nearest - the conversion [`build_act_plan`] makes, for the carrier's door,
/// which takes the Q32.32 vector; `None` for a lane outside `i64` or non-finite.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the range check immediately above admits only values inside `i64`"
)]
#[allow(
    clippy::cast_precision_loss,
    reason = "`i64::MIN/MAX as f64` are the nearest powers of two - the bounds only widen"
)]
fn q32_32(x: &[f64]) -> Option<Vec<i64>> {
    let mut xi = Vec::with_capacity(x.len());
    for &v in x {
        let scaled = v * 4_294_967_296.0;
        if !scaled.is_finite() || scaled < i64::MIN as f64 || scaled >= i64::MAX as f64 {
            return None;
        }
        xi.push(scaled.round() as i64);
    }
    Some(xi)
}

/// `SERVEFOLD_ROWS` — the native face's row-dot format, read once per dispatch call: the
/// whole call serves one format (a per-row getenv would be both wrong and slow, and a
/// process-wide latch would make the fast-vs-exact comparison this variable exists for
/// impossible in one process). `fast` — the default where the tree is compiled with AVX2 —
/// serves apeiron's exported `row_dot_fast` (its AVX2 twin, `avx = true`) and that f32
/// directly; `exact` is today's exact-`i128` path; any other value reads as the build's own
/// default. Without AVX2 compiled in the fast twin does not exist, the exact path serves
/// whatever the variable says, and [`rows_format_name`] says so.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowsMode {
    /// apeiron `row_dot_fast`'s AVX2 twin, exact-path fallback on any refusal.
    Fast,
    /// today's exact-`i128` row dot (`row_dot_plan`).
    Exact,
}

/// The request: `SERVEFOLD_ROWS` where it says `fast`/`exact`, else the build's own default.
fn rows_mode() -> RowsMode {
    match std::env::var("SERVEFOLD_ROWS").as_deref() {
        Ok("fast") => RowsMode::Fast,
        Ok("exact") => RowsMode::Exact,
        _ if cfg!(target_feature = "avx2") => RowsMode::Fast,
        _ => RowsMode::Exact,
    }
}

/// The one `SERVEFOLD_MEM` line's format token — what ACTUALLY runs: a `fast` request on a
/// build without AVX2 compiled in serves the exact path, and the report names that instead
/// of letting a receipt mistake the two.
pub(crate) fn rows_format_name() -> &'static str {
    match (rows_mode(), cfg!(target_feature = "avx2")) {
        (RowsMode::Fast, true) => "fast (apeiron row_dot_fast, avx2)",
        (RowsMode::Fast, false) => "exact (SERVEFOLD_ROWS=fast, no AVX2 compiled in)",
        (RowsMode::Exact, _) => "exact (row_dot_plan, exact-i128)",
    }
}

/// The native face's per-row dot, shared by BOTH dispatch routes (the sequential matvec and
/// the rows subset) so the two cannot drift. `fast` serves `row_dot_fast`'s f32 — the same
/// Q32.32 finisher the exact twins share (`fastrows.rs` widens the scales in one place for
/// both), times the pre-shift scale the plan was built under — and ANY refusal (a family
/// beyond Q5_K/Q6_K/Q8_0/Q2_K, a length the geometry rejects, a non-finite file scale) falls
/// back to today's exact path, whose own refusal stays the NaN the old dequant path produced
/// for one, never a silent wrong number.
fn native_row_dot(
    ty: u32,
    row: &[u8],
    blocks: usize,
    plan: &NativePlan,
    scale: f32,
    fast: bool,
    force_portable: bool,
) -> f32 {
    match plan {
        // THE IQ4 CARRIERS (Orca item 710): the carrier folds the row's stored blocks against the
        // int8 chart, exactly, in Q32.32; `fast` and `force_portable` have no meaning here - there
        // is one kernel, and a refusal is the NaN the chart path's refusal is.
        NativePlan::Iq4(act) => {
            let qk = crate::serve::gguf::block_geom(ty)
                .map(|(qk, _)| qk)
                .expect("the iq4 carrier's two types have block geometry");
            match nous::engine::iq4_carrier::iq4_rows(ty, row, 1, blocks * qk, act) {
                Ok(v) => v
                    .first()
                    .map_or(f32::NAN, |&acc| iq4_dot_to_f32(acc) * scale),
                Err(_) => f32::NAN,
            }
        }
        NativePlan::Chart(plan) => {
            if fast {
                if let Ok(acc) =
                    nous::engine::chart_native::row_dot_fast(ty, row, blocks, plan, true)
                {
                    return acc * scale;
                }
            }
            match row_dot_plan(ty, row, blocks, plan, !force_portable) {
                Ok(acc) => native_dot_to_f32(acc) * scale,
                Err(_) => f32::NAN,
            }
        }
    }
}

/// The Q32.32 -> f32 finisher for the carrier's `i64` row result: `iq4_rows` returns the dot
/// already in Q32.32 (the chart kernels' `i128` is the Q64.64 product, which `native_dot_to_f32`
/// shifts down first), so the conversion is the one division, widened through f64.
fn iq4_dot_to_f32(acc: i64) -> f32 {
    (f64::from(acc) / 4_294_967_296.0) as f32
}

pub(crate) fn cpu_matvec_f32_with(w: &Proj, x: &[f64], force_portable: bool) -> Vec<f32> {
    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let (m, k) = (w.m, w.k);
    // **PQ2_0 AS STORED — the rotated-basis face** (`Proj::pq2`, Orca item 523): the fold on the
    // ACTIVATION (`HadamardFold::fold_activation`, apeiron's `fwht_fixed`, grouped for an
    // `ssm_out`), then apeiron's chart fold over the file's own 34-byte blocks
    // (`Pq2AsStored::chart_fold_matvec`: `engine::chart_fold_pq2_row` per 128-weight scale
    // group, `engine::pq2_0_block`'s blocks). First, as the codebook face is: the face is the
    // whole projection, no chart can compete with it, and the release build has no dequantizer
    // that could fill one. `force_portable` has no meaning here — there is one kernel.
    if let Some(pq) = &w.pq2 {
        return pq.chart_fold_matvec(&xf).unwrap_or_else(|e| panic!("{e}"));
    }
    // **CODEBOOK face** — the Lloyd carrier (`Proj::cb`/`Proj::cbc`/scales, fit at load behind
    // `SERVEFOLD_CODEBOOK_BITS`): quantize the activation the same way the packed charts do,
    // then one table-lookup row dot per row — `row_dot_cb` dispatches to the AVX2 twin at 4
    // bits and keeps the portable kernel otherwise. `Proj::cpu_face` names this arm FIRST for
    // the same reason the branch sits first: the fit releases every chart it replaces, so a
    // non-empty `cb` is the whole serving face.
    if !w.cb.is_empty() {
        let bits = cb_bits(w.cb.len());
        let prb = cb_row_bytes(k, bits);
        let block = codebook_block_of(w);
        let blocks = k_blocks(k, block);
        let (xq, xs) = quantize_act_cb(&xf);
        let mut out = vec![0f32; m];
        let pool = apeiron::map::hashtrinity::par::Pool::global();
        let nt = pool.width().min(m.div_ceil(64)).max(1);
        let per = m.div_ceil(nt);
        let optr = apeiron::map::hashtrinity::par::SendPtr(out.as_mut_ptr());
        let (cbr, cbcr) = (&w.cb, &w.cbc);
        pool.dispatch(nt, |t| {
            let (r0, r1) = (t * per, ((t + 1) * per).min(m));
            if r0 >= r1 {
                return;
            }
            let mut sbuf = vec![0f32; blocks];
            // SAFETY: task t writes only rows r0..r1 (disjoint by construction); the dispatch
            // barrier orders every write before `out` is read.
            let ochunk = unsafe { std::slice::from_raw_parts_mut(optr.add(r0), r1 - r0) };
            for (dr, r) in ochunk.iter_mut().zip(r0..r1) {
                cb_scale_row(w, r, &mut sbuf);
                *dr = row_dot_cb(
                    cbr,
                    &cbcr[r * prb..(r + 1) * prb],
                    bits,
                    &sbuf,
                    block,
                    &xq,
                    &xs,
                    k,
                    force_portable,
                );
            }
        });
        return out;
    }
    // FULL-PRECISION serving chart (`rowh`, row-major f16): the first-class path for unquantized
    // tensors (Bonsai's lm_head). Row-partitioned on the pool like the packed charts; per row one
    // f16 stream (cvtph+FMA on AVX2/F16C, scalar widen otherwise).
    if !w.rowh.is_empty() {
        let row_dot = |r: usize| -> f32 {
            let row = &w.rowh[r * k..(r + 1) * k];
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "f16c",
                target_feature = "fma"
            ))]
            if !force_portable {
                return unsafe { row_dot_f16_avx2(row, &xf) };
            }
            let _ = force_portable;
            row.iter()
                .zip(&xf)
                .map(|(&h, &xv)| f16_to_f32(h) * xv)
                .sum::<f32>()
        };
        let mut out = vec![0f32; m];
        let pool = apeiron::map::hashtrinity::par::Pool::global();
        let nt = pool.width().min(m.div_ceil(64)).max(1);
        let per = m.div_ceil(nt);
        let optr = apeiron::map::hashtrinity::par::SendPtr(out.as_mut_ptr());
        pool.dispatch(nt, |t| {
            let (r0, r1) = (t * per, ((t + 1) * per).min(m));
            if r0 >= r1 {
                return;
            }
            // SAFETY: task t writes only rows r0..r1 (disjoint by construction); the dispatch
            // barrier orders every write before `out` is read.
            let ochunk = unsafe { std::slice::from_raw_parts_mut(optr.add(r0), r1 - r0) };
            for (dr, r) in ochunk.iter_mut().zip(r0..r1) {
                *dr = row_dot(r);
            }
        });
        return out;
    }
    // SUPERBLOCK 2-bit chart — its own activation quantization (per 256, matching the weight scale),
    // and it takes priority over `rowq2`/`rowq` because a Proj never carries both.
    if !w.rowq2s.is_empty() {
        let nsb = q2sb_scales_per_row(k);
        let (xq, xsb, ysum) = quantize_act_sb(&xf, k);
        let mut out = vec![0f32; m];
        let pool = apeiron::map::hashtrinity::par::Pool::global();
        let nt = pool.width().min(m.div_ceil(64)).max(1);
        let per = m.div_ceil(nt);
        let optr = apeiron::map::hashtrinity::par::SendPtr(out.as_mut_ptr());
        pool.dispatch(nt, |t| {
            let (r0, r1) = (t * per, ((t + 1) * per).min(m));
            if r0 >= r1 {
                return;
            }
            // SAFETY: task t writes only rows r0..r1 (disjoint by construction); the dispatch barrier
            // orders every write before `out` is read.
            let ochunk = unsafe { std::slice::from_raw_parts_mut(optr.add(r0), r1 - r0) };
            let mut dbuf = vec![0f32; nsb];
            let kq = k / 4;
            for (dr, r) in ochunk.iter_mut().zip(r0..r1) {
                widen_f16(&w.dsb[r * nsb..(r + 1) * nsb], &mut dbuf);
                *dr = row_dot_q2sb(
                    &w.rowq2s[r * kq..(r + 1) * kq],
                    &xq,
                    &xsb,
                    &ysum,
                    &dbuf,
                    k,
                    force_portable,
                );
            }
        });
        return out;
    }
    // ── NATIVE FACE (`rown`, the file's own block bytes) ── Q5_K/Q6_K/Q8_0 slabs packed by
    // `native_face_proj` serve straight from the file: the row dot runs apeiron's exported
    // row kernel over the row's blocks — `row_dot_fast` (its AVX2 twin) under
    // `SERVEFOLD_ROWS=fast`, the default on an AVX2 build, today's exact `row_dot_plan`
    // otherwise (`native_row_dot`) — on the same int8-per-32 activation plan the packed
    // charts feed their kernels. The plan is built once per call; `act_plan_admitted` is the
    // face-level gate — a plan outside the exact-`i128` bound falls through to the same
    // refusal the empty-face walk makes, which names `native`.
    if !w.rown.is_empty() {
        if let Some((plan, scale)) = native_plan(w, x) {
            let (qk, bb) = crate::serve::gguf::block_geom(w.rown_ty).unwrap_or_else(|| {
                panic!(
                    "projection {m}×{k}: native face of unknown ggml type {}",
                    w.rown_ty
                )
            });
            let (qk, bb) = (qk, bb);
            let blocks = k / qk;
            // one read per call: the whole call serves one `SERVEFOLD_ROWS` format, and a
            // `force_portable` caller (the kernel-vs-portable gates) stays on the exact path
            let fast = !force_portable && rows_mode() == RowsMode::Fast;
            let row_dot = |r: usize| -> f32 {
                let row = &w.rown[r * blocks * bb..(r + 1) * blocks * bb];
                native_row_dot(w.rown_ty, row, blocks, &plan, scale, fast, force_portable)
            };
            let mut out = vec![0f32; m];
            let pool = apeiron::map::hashtrinity::par::Pool::global();
            let nt = pool.width().min(m.div_ceil(64)).max(1);
            let per = m.div_ceil(nt);
            let optr = apeiron::map::hashtrinity::par::SendPtr(out.as_mut_ptr());
            pool.dispatch(nt, |t| {
                let (r0, r1) = (t * per, ((t + 1) * per).min(m));
                if r0 >= r1 {
                    return;
                }
                // SAFETY: task t writes only rows r0..r1 (disjoint by construction); the dispatch
                // barrier orders every write before `out` is read.
                let ochunk = unsafe { std::slice::from_raw_parts_mut(optr.add(r0), r1 - r0) };
                for (dr, r) in ochunk.iter_mut().zip(r0..r1) {
                    *dr = row_dot(r);
                }
            });
            return out;
        }
    }
    // The CPU fast path streams `rowq` (4-bit) or `rowq2` (2-bit) + dfr/lofr. The F16 carrier fills
    // neither and reads the f32 mirror. Gate on the CPU carriers (not `dm`) so the lean loader can drop
    // the GPU/portable carriers (`words`/`dm`/`dmf`) without tripping this fallback.
    if w.rowq.is_empty() && w.rowq2.is_empty() {
        if w.cpu.is_empty() {
            if !w.rown.is_empty() {
                // THE NATIVE FACE'S ACTIVATION REFUSAL: the face is here and servable —
                // `native_plan` refused it on the ACTIVATION: a non-finite lane (scaling never
                // repairs NaN/inf) or a finite magnitude past the 96-step pre-shift cap. The
                // old fall-through blamed empty streams this dispatch never read; name the
                // activation instead.
                let (nf, mx) = x.iter().fold((0usize, 0f64), |(n, a), &v| {
                    if v.is_finite() {
                        (n, a.max(v.abs()))
                    } else {
                        (n + 1, a)
                    }
                });
                panic!(
                    "projection {m}×{k}: native face present but the activation is not \
servable — {nf} non-finite lanes, max finite |x| {mx:.3e} (every pre-shift up to 2^96 refused)",
                );
            }
            // THE DISPATCH'S REFUSAL: every face the CPU can serve is empty — a GPU-only or
            // dead-face-shed Proj reached the CPU matvec. There is no weight stream here to
            // serve; indexing the empty face panicked a worker with no carrier named (the Q8
            // hybrid-load class). Panic naming the face kind instead of indexing: the pack
            // gate and the tier fetch (`Proj::served_cpu_face`) refuse this shape before a
            // worker ever sees it, and a Result cannot be threaded from here without
            // rewriting the whole forward, whose ~45 call sites return bare `Vec<f64>`.
            panic!(
                "projection {m}×{k}: no servable CPU face — the dispatch names `{}` and every stream it reads is empty",
                w.cpu_face()
            );
        }
        let row_dot = |r: usize| -> f32 {
            let row = &w.cpu[r * k..(r + 1) * k];
            (0..k).map(|kk| row[kk] * xf[kk]).sum::<f32>()
        };
        if m * k < 1 << 16 {
            return (0..m).map(row_dot).collect();
        }
        // The f32-mirror rows on the SAME persistent pool as the packed path — NOT rayon. Mixing
        // rayon's work-stealing + crossbeam-epoch GC into the forward raced the epoch collector and
        // corrupted the heap at high thread count + long context (TSan: `Collector::register` via
        // `Stealer::steal`); the fold discipline forbids reverting to rayon here anyway. Disjoint row
        // chunks, one task per executor, the dispatch barrier orders the writes.
        let mut out = vec![0f32; m];
        let pool = apeiron::map::hashtrinity::par::Pool::global();
        let nt = pool.width().min(m.div_ceil(64)).max(1);
        let per = m.div_ceil(nt);
        let optr = apeiron::map::hashtrinity::par::SendPtr(out.as_mut_ptr());
        pool.dispatch(nt, |t| {
            let (r0, r1) = (t * per, ((t + 1) * per).min(m));
            if r0 >= r1 {
                return;
            }
            let ochunk = unsafe { std::slice::from_raw_parts_mut(optr.add(r0), r1 - r0) };
            for (dr, r) in ochunk.iter_mut().zip(r0..r1) {
                *dr = row_dot(r);
            }
        });
        return out;
    }
    let blocks = k / 32;
    // The CPU DP4A discipline: quantize the ACTIVATION to int8 per 32-block (`xq`, scale `xs`) so
    // the nibble dot is an INTEGER inner product — `Σ q_j·x_j ≈ xs_b · Σ q_j·xq_j` — plain
    // shift/and/mul i32 code the compiler autovectorizes on any SIMD ISA (AVX2/NEON/SVE), no
    // intrinsics, no per-nibble int→float converts (the old inner loop's cost). The block sum
    // `Σx` for the `lo` term stays exact f32. Same trade llama.cpp makes (Q4×Q8 blocks).
    let mut xq = vec![0i8; k];
    let mut xs = vec![0f32; blocks];
    let mut xsum_b = vec![0f32; blocks];
    for b in 0..blocks {
        let seg = &xf[b * 32..b * 32 + 32];
        let mx = seg.iter().fold(0f32, |m2, &v| m2.max(v.abs()));
        let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        xs[b] = s;
        xsum_b[b] = seg.iter().sum();
        for (q, &v) in xq[b * 32..b * 32 + 32].iter_mut().zip(seg) {
            *q = (v / s).round() as i8;
        }
    }
    let mut out = vec![0f32; m];
    // The persistent pool (apeiron::map::hashtrinity::par), static contiguous row ranges — ONE task per
    // executor, schedule-free (`Web.preduceAt_schedule_free`): the ~97 rayon fork-joins per
    // token (sleep/wake + deque churn, measured ~28%) become ~97 warm-pool barriers, and each
    // executor streams one contiguous row range (prefetch-friendly) instead of stolen slivers.
    let pool = apeiron::map::hashtrinity::par::Pool::global();
    let nt = pool.width().min(m.div_ceil(64)).max(1);
    let per = m.div_ceil(nt);
    let optr = apeiron::map::hashtrinity::par::SendPtr(out.as_mut_ptr());
    pool.dispatch(nt, |t| {
        let (r0, r1) = (t * per, ((t + 1) * per).min(m));
        if r0 >= r1 {
            return;
        }
        let rows = r1 - r0;
        // SAFETY: task t writes only rows r0..r1 (disjoint by construction); the dispatch
        // barrier orders every write before `out` is read.
        let ochunk = unsafe { std::slice::from_raw_parts_mut(optr.add(r0), rows) };
        // the row kernels take the scales already in f32 (see `decode_scales`); at b = 1 this is the
        // same conversions in the same order, one loop earlier — bit-identical, and it is what lets
        // the batched path pay them once per row instead of once per dot.
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let (mut dbuf, mut lobuf) = (vec![0f32; blocks], vec![0f32; blocks]);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if !w.rowq2.is_empty() && !force_portable {
            let kq = k / 4; // 2-bit: 8 bytes/32-block
            for (dr, r) in ochunk.iter_mut().zip(r0..r1) {
                decode_scales_row(w, r, blocks, &mut dbuf, &mut lobuf);
                *dr = unsafe {
                    row_dot_q2_avx2(
                        &w.rowq2[r * kq..(r + 1) * kq],
                        &xq,
                        &xs,
                        &xsum_b,
                        &dbuf,
                        &lobuf,
                        blocks,
                    )
                };
            }
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if !w.rowq.is_empty() && !force_portable {
            let kh = k / 2;
            for (dr, r) in ochunk.iter_mut().zip(r0..r1) {
                decode_scales_row(w, r, blocks, &mut dbuf, &mut lobuf);
                *dr = unsafe {
                    row_dot_q4_avx2(
                        &w.rowq[r * kh..(r + 1) * kh],
                        &xq,
                        &xs,
                        &xsum_b,
                        &dbuf,
                        &lobuf,
                        blocks,
                    )
                };
            }
            return;
        }
        // PORTABLE ROW-CHART WALK (a non-AVX2 build, or SERVEFOLD_PORTABLE): both row charts —
        // `rowq2` (2-bit) and `rowq` (4-bit, the tern3 row face included) — run the SAME scalar
        // kernel the batched path runs (`row_dot_portable`), on the SAME per-row scale decode
        // (`decode_scales_row`, which reads the two-level `qsub`/`qsup` face as well as the f16
        // pair). One walk, so the sequential, batched and row-subset dots are bit-identical in
        // every build. The old code walked the COL-MAJOR `words` face here — a different f32
        // association (the scalar prefill pins failed on exactly that) and, on a chart that
        // fills no `words` (every q2/tern3/Q4 direct pack, every dead-face-shed load), an
        // index into an empty Vec: the `range start index .. out of range for slice of
        // length 0` panic at matvec.rs:906, per worker thread.
        let (mut dbuf, mut lobuf) = (vec![0f32; blocks], vec![0f32; blocks]);
        for (dr, r) in ochunk.iter_mut().zip(r0..r1) {
            decode_scales_row(w, r, blocks, &mut dbuf, &mut lobuf);
            *dr = row_dot_portable(w, r, &xq, &xs, &xsum_b, &dbuf, &lobuf, blocks, k);
        }
    });
    out
}
