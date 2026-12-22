//! Unit tests for the model modules — moved verbatim from the single-file `model.rs`.

use super::*;
use nous::engine::PlannerError;
use nous::gpu::simt::Carrier;

/// A deterministic f64 stream in `[-1, 1)` — no rand dependency, and the same draws every run.
fn lcg(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

/// **THE SCORE-ANCHORED CUT KEEPS THE ARGMAX'S BLOCK AND THE RANK CUT DOES NOT — both halves
/// asserted, on honest balls built from the keys.**
///
/// This is [`cold_cut`]'s two arms against the two theorems, on the object the served selector uses
/// (per-block `μ = mean key`, `r = max‖k−μ‖`, `ub/lb = (⟪q,μ⟫ ± ‖q‖r)/√hd`):
///
/// * `score_anchored_gather_keeps_argmax` (`SparseSelection.lean:314`) — with `θ = mlb − L`, `L = 0`,
///   the block holding the TRUE argmax key survives on **every** trial. Its hypothesis `hmlb` is
///   discharged here the way the served code discharges it, `mlb = max_b lb_b` via
///   `dot_ball_lower_bound`, and the test also asserts that inequality directly — if the anchor ever
///   rose above the winner's score the guarantee would be void and everything downstream of it
///   meaningless.
/// * `ub_rank_is_not_score_rank` (`:291`) — the `topk` arm at the served `keep_blocks = 8` DROPS the
///   argmax's block on some trial. That is the theorem's witness appearing on this data rather than in
///   ℝ, and it is asserted, so a change that made the rank cut accidentally safe would fail here
///   instead of quietly retiring the reason this arm exists.
/// * and the CERTIFICATE is a tautology under `theta`: `dropped_max_ub ≤ τ` on every trial, which is
///   why `certified = 100%` validates the wiring and grades nothing (`cold_cut_theta`'s own note).
///
/// It also prints the survivor count, because "sound but it keeps everything" is the outcome the
/// theorems permit and the one the measurement has to be able to report.
#[test]
fn cold_cut_theta_keeps_the_argmax_block_where_the_rank_cut_does_not() {
    let (hd, block, nblk, keep) = (64usize, 64usize, 24usize, 8usize);
    let scale = 1.0 / (hd as f64).sqrt();
    let (mut theta_kept_argmax, mut topk_dropped_argmax, mut surv_sum) = (0usize, 0usize, 0usize);
    for trial in 0..64u64 {
        let q = lcg(500 + trial, hd);
        // Keys with per-block STRUCTURE, so the balls are not all the same size: block `bi`'s keys are
        // a shared centre plus noise scaled by `bi`, i.e. tight local knots and loose stale envelopes
        // in one context — the configuration `ub_rank_is_not_score_rank` is about.
        let keys: Vec<Vec<f64>> = (0..nblk * block)
            .map(|s| {
                let (bi, j) = (s / block, s % block);
                let ctr = lcg(9000 + trial * 97 + bi as u64, hd);
                let noise = lcg(30000 + trial * 991 + s as u64, hd);
                let w = 0.05 + 0.45 * (bi % 5) as f64;
                (0..hd)
                    .map(|i| ctr[i] + w * noise[i] * (1.0 + (j % 7) as f64 / 7.0))
                    .collect()
            })
            .collect();
        let qnorm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let (mut ub, mut lb) = (vec![0f64; nblk], vec![0f64; nblk]);
        for bi in 0..nblk {
            let mut mu = vec![0f64; hd];
            for krow in &keys[bi * block..(bi + 1) * block] {
                for i in 0..hd {
                    mu[i] += krow[i] / block as f64;
                }
            }
            let r = (bi * block..(bi + 1) * block)
                .map(|s| {
                    (0..hd)
                        .map(|i| (keys[s][i] - mu[i]).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .fold(0f64, f64::max);
            ub[bi] = (dot(&q, &mu) + qnorm * r) * scale;
            lb[bi] = (dot(&q, &mu) - qnorm * r) * scale;
        }
        // the true argmax key and the block holding it
        let (mut amax_bi, mut amax_z) = (0usize, f64::NEG_INFINITY);
        for (s, k) in keys.iter().enumerate() {
            let z = dot(&q, k) * scale;
            if z > amax_z {
                (amax_bi, amax_z) = (s / block, z);
            }
        }
        let mlb = lb.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        // `hmlb` — the anchor is genuinely below the winner's score, which is what makes the
        // conclusion apply. Asserted, not assumed: this is the theorem's one non-ball hypothesis.
        assert!(
            mlb <= amax_z,
            "trial {trial}: anchor {mlb} above the true max {amax_z}"
        );
        let last = nblk - 1;
        let (ts, tf) = cold_cut(&ub, &lb, keep, true, 0.0, false);
        let tsel = |bi: usize| bi == 0 || bi == last || ts[bi] >= tf;
        if tsel(amax_bi) {
            theta_kept_argmax += 1;
        }
        surv_sum += (0..nblk).filter(|&bi| tsel(bi)).count();
        // the certificate, under theta, by construction
        let dmax = (0..nblk)
            .filter(|&bi| !tsel(bi))
            .map(|bi| ub[bi])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            dmax <= mlb,
            "trial {trial}: theta dropped a block with ub {dmax} > tau {mlb}"
        );
        let (ks, kf) = cold_cut(&ub, &lb, keep, false, 0.0, false);
        let ksel = |bi: usize| bi == 0 || bi == last || ks[bi] >= kf;
        if !ksel(amax_bi) {
            topk_dropped_argmax += 1;
        }
    }
    assert_eq!(
        theta_kept_argmax, 64,
        "score_anchored_gather_keeps_argmax must hold on EVERY trial"
    );
    assert!(
        topk_dropped_argmax > 0,
        "the rank cut never dropped the argmax's block — `ub_rank_is_not_score_rank`'s witness did not \
         reproduce on this data, so this test is no longer evidence for the arm"
    );
    eprintln!(
        "[cold-cut] theta kept the argmax block 64/64 · topk (keep {keep}) dropped it {topk_dropped_argmax}/64 · \
         theta survivors {:.1}/{nblk} blocks",
        surv_sum as f64 / 64.0
    );
}

/// **`L` IS A REAL DIAL AND IT IS THE ONLY ONE — raising it drops blocks, and `L = 0` is the edge.**
/// `score_anchored_gather_keeps_argmax` is stated at `0 < L` and its guarantee is on the winner's own
/// block clearing `mlb − L`; a LARGER `L` keeps MORE (the cut moves down), so the arm's cost dial runs
/// the other way from a budget. Asserted as monotonicity of the survivor set in `L`, which is the
/// property a sweep of `COLD_L` depends on and which no theorem states.
#[test]
fn cold_l_is_monotone_and_zero_is_the_tight_end() {
    let (nblk, keep) = (16usize, 4usize);
    let ub: Vec<f64> = (0..nblk).map(|i| 1.0 - 0.05 * i as f64).collect();
    let lb: Vec<f64> = ub.iter().map(|u| u - 0.4).collect();
    let last = nblk - 1;
    let count = |l: f64| {
        let (s, f) = cold_cut(&ub, &lb, keep, true, l, false);
        (0..nblk)
            .filter(|&bi| bi == 0 || bi == last || s[bi] >= f)
            .count()
    };
    let (c0, c1, c2) = (count(0.0), count(0.2), count(10.0));
    assert!(
        c0 <= c1 && c1 <= c2,
        "survivors must be monotone in L: {c0} {c1} {c2}"
    );
    assert_eq!(c2, nblk, "a large enough L keeps every block");
    assert!(
        c0 < nblk,
        "on separated blocks L=0 must actually cut something (got {c0}/{nblk})"
    );
    // and the `topk` arm is a CONSTANT where this one is data-dependent — the contrast the arm is for.
    let (s, f) = cold_cut(&ub, &lb, keep, false, 0.0, false);
    assert_eq!(
        (0..nblk)
            .filter(|&bi| bi == 0 || bi == last || s[bi] >= f)
            .count(),
        keep + 1
    );
}

/// **[`ColdAnchor`]'s tables ARE [`rope_table`], bit-for-bit, at every shift it can be asked for.**
/// The constructor hoists `rope_table`'s inverse-frequency expression out of a per-`k` loop; this is
/// the check that the hoist did not change a value, rather than a comment claiming it did not. The
/// f32 intermediate (`(-2j/hd)·ln θ` in f32, `exp`, then the f64 cast) is exactly why this is
/// asserted on `to_bits()` and not on an ε.
#[test]
fn cold_anchor_matches_rope_table() {
    for &(hd, theta) in &[(64usize, 10000.0f32), (128, 1000000.0), (64, 1000.0)] {
        let (block, maxpos) = (64usize, 1300usize);
        let a = ColdAnchor::build(hd, theta, block, maxpos);
        assert_eq!(a.block, block);
        for k in 0..a.tabs.len() {
            let want = rope_table(hd, theta, k * block);
            assert_eq!(a.tabs[k].len(), want.len(), "hd {hd} k {k}");
            for (j, (&(gc, gs), &(wc, ws))) in a.tabs[k].iter().zip(&want).enumerate() {
                assert_eq!(
                    gc.to_bits(),
                    wc.to_bits(),
                    "cos hd {hd} theta {theta} k {k} j {j}"
                );
                assert_eq!(
                    gs.to_bits(),
                    ws.to_bits(),
                    "sin hd {hd} theta {theta} k {k} j {j}"
                );
            }
        }
    }
}

/// **ROTATING THE QUERY BACK IS SCORING THE KEY FORWARD — the identity the whole arm rests on.**
///
/// `⟪R(iθ)q̃, R(jθ)k̃⟫ = ⟪q̃, R((j−i)θ)k̃⟫` (RoPE is relative) and `⟪q, R(Δθ)k⟫ = ⟪R(−Δθ)q, k⟫` (a
/// rotation is orthogonal, so its transpose is its inverse). Checked END TO END against
/// [`cpu_rope_cached`] and [`rope_table`] — the key is roped at `s` and independently at `s + Δ` by
/// the production functions, and the query-rotation score is compared with the second one — so a
/// wrong PAIRING `(j, j + hd/2)`, a wrong frequency index or a wrong SIGN all fail here rather than
/// silently costing probes. Run at absolute positions of order 10⁵–10⁶, which is the regime the arm
/// exists for and where the naive "absolute magnitude is the problem" reading would predict trouble.
#[test]
fn cold_anchor_query_rotation_is_the_key_rotation() {
    let (hd, theta, block) = (64usize, 10000.0f32, 64usize);
    let anchor = ColdAnchor::build(hd, theta, block, 1_000_000);
    let (qt, kt) = (lcg(11, hd), lcg(29, hd));
    let mut worst = 0f64;
    for &pos in &[900_000usize, 131_072, 4_096] {
        for &s in &[8_000usize, 1_024, 64] {
            for &k in &[1usize, 7, 63] {
                let t = s + k * block;
                if t >= pos {
                    continue;
                }
                let rope_at = |p: usize, v: &[f64]| {
                    let mut x = v.to_vec();
                    cpu_rope_cached(&mut x, 1, hd, &rope_table(hd, theta, p));
                    x
                };
                let (q, ks, kt2) = (rope_at(pos, &qt), rope_at(s, &kt), rope_at(t, &kt));
                let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
                // the reference: the key genuinely roped at the TARGET position
                let want = dot(&q, &kt2);
                // ours: the key untouched at `s`, the query rotated back through the same shift
                let mut qr = vec![0f64; hd];
                anchor.unrotate_into(k, &q, &mut qr);
                let got = dot(&qr, &ks);
                let rel = (got - want).abs() / want.abs().max(1e-12);
                worst = worst.max(rel);
                assert!(
                    rel < 1e-9,
                    "pos {pos} s {s} k {k}: got {got} want {want} rel {rel:e}"
                );
                // and the un-anchored score is the OUT-OF-DISTRIBUTION one it replaces: at these
                // offsets the two are genuinely different numbers, so the arm is not a no-op.
                assert!(
                    (dot(&q, &ks) - want).abs() > 1e-6 * want.abs().max(1e-12),
                    "pos {pos} s {s} k {k}"
                );
            }
        }
    }
    eprintln!("[cold-anchor] query-rotation vs key-rotation, worst relative error {worst:e}");
}

/// **THE PRECISION FINDING, MEASURED RATHER THAN ASSUMED: re-quantising the rotated keys costs
/// three to four orders of magnitude more than rotating the query.**
///
/// The store holds `code: i8` and one f32 `scale` per (position, kv-head) — `CpuState::kv_write`'s
/// absmax/127 chart. Three ways to score the key stored at `s` as if it sat at `s + Δ`:
///
/// * **A (the reference)** — dequantise, rotate in f64, dot in f64. The exact score OF THE STORED
///   (already-quantised) KEY at its new position, so this isolates re-anchoring's precision from
///   the store's, which every arm pays equally.
/// * **B (what ships)** — rotate the QUERY back, then the served kernel's own `sc32` f32
///   accumulation over the untouched codes. No value is re-quantised.
/// * **C (the rejected form)** — rotate the dequantised key, re-quantise against a FRESH absmax,
///   score with the same f32 accumulation. A rotation preserves the L2 norm but not the max-abs, so
///   the new scale is a different chart and the second rounding is on the payload.
///
/// The assertion is the ORDERING plus B's own bound; the measured sizes print, because "negligible"
/// is exactly the kind of claim this repo requires a number for.
#[test]
fn cold_anchor_requantising_the_keys_costs_precision() {
    let (hd, theta, block) = (64usize, 10000.0f32, 64usize);
    let anchor = ColdAnchor::build(hd, theta, block, 100_000);
    let quant = |v: &[f64]| -> (Vec<i8>, f64) {
        let s = v.iter().fold(0f64, |m, &x| m.max(x.abs())) / 127.0;
        let s = if s > 0.0 { s } else { 1.0 };
        (
            v.iter()
                .map(|&x| (x / s).round().clamp(-127.0, 127.0) as i8)
                .collect(),
            s,
        )
    };
    // the served kernel's arithmetic: f32 MACs over the codes, the f32 scale applied once, in f64.
    let served = |q: &[f64], code: &[i8], sc: f64| -> f64 {
        let mut acc = 0f32;
        for (i, &c) in code.iter().enumerate() {
            acc += q[i] as f32 * c as f32;
        }
        acc as f64 * sc as f32 as f64
    };
    let (mut sb, mut sc_, mut nb, mut wb, mut wc) = (0f64, 0f64, 0usize, 0f64, 0f64);
    for trial in 0..64u64 {
        let (qt, kt) = (lcg(1000 + trial, hd), lcg(7000 + trial, hd));
        let pos = 90_000 + 137 * trial as usize;
        let s = 1_024 + 64 * (trial as usize % 11);
        let k = 1 + (trial as usize % 29);
        let rope_at = |p: usize, v: &[f64]| {
            let mut x = v.to_vec();
            cpu_rope_cached(&mut x, 1, hd, &rope_table(hd, theta, p));
            x
        };
        let q = rope_at(pos, &qt);
        let (code, scale) = quant(&rope_at(s, &kt));
        // A — the stored key, dequantised, rotated forward in f64
        let deq: Vec<f64> = code.iter().map(|&c| c as f64 * scale).collect();
        let mut fwd = deq.clone();
        cpu_rope_cached(&mut fwd, 1, hd, &rope_table(hd, theta, k * block));
        let a = q.iter().zip(&fwd).map(|(x, y)| x * y).sum::<f64>();
        // B — the query rotated back, codes untouched
        let mut qr = vec![0f64; hd];
        anchor.unrotate_into(k, &q, &mut qr);
        let b = served(&qr, &code, scale);
        // C — the key rotated and RE-quantised
        let (code2, scale2) = quant(&fwd);
        let cc = served(&q, &code2, scale2);
        let den = a.abs().max(1e-12);
        let (rb, rc) = ((b - a).abs() / den, (cc - a).abs() / den);
        sb += rb;
        sc_ += rc;
        wb = wb.max(rb);
        wc = wc.max(rc);
        nb += 1;
    }
    let (mb, mc) = (sb / nb as f64, sc_ / nb as f64);
    eprintln!(
        "[cold-anchor] relative score error vs the f64 reference, {nb} draws — \
         query-rotation (ships): mean {mb:e} max {wb:e} · key-rotate+requantise: mean {mc:e} max {wc:e}"
    );
    assert!(
        wb < 1e-5,
        "the shipped path should carry f32-accumulation noise only, max rel {wb:e}"
    );
    assert!(
        mc > 20.0 * mb,
        "re-quantising must be the WORSE path: {mc:e} vs {mb:e}"
    );
}

/// **The F16C `decode_scales` is the scalar one on ALL 65536 half patterns, `to_bits()` equal.**
///
/// Not a sample and not an ε: the domain is finite and small, so the equivalence is checked by
/// exhaustion — every normal, every denormal, ±0, ±∞ and all 2046 NaN encodings, in every lane
/// position (the `+ off` shift walks each input through all 8 lanes of the vector and through the
/// scalar remainder). This is what licenses calling the rewrite bit-exact rather than close.
#[test]
fn decode_scales_exhaustive() {
    for off in 0..9usize {
        let n = 65536 + off;
        let src: Vec<u16> = (0..n)
            .map(|i| (i.wrapping_sub(off) & 0xffff) as u16)
            .collect();
        let (mut d, mut lo) = (vec![0f32; n], vec![0f32; n]);
        decode_scales(&src, &src, &mut d, &mut lo);
        for (i, (&dv, &lv)) in d.iter().zip(lo.iter()).enumerate() {
            let want = f16_to_f32(src[i]);
            assert_eq!(
                dv.to_bits(),
                want.to_bits(),
                "off {off} idx {i} half {:#06x}",
                src[i]
            );
            assert_eq!(
                lv.to_bits(),
                want.to_bits(),
                "off {off} idx {i} half {:#06x}",
                src[i]
            );
        }
    }
}

/// The `tern3_pack_q2_naive` denominator. Three properties, one per regime:
///
/// 1. **No zeros ⇒ never worse than absmean.** AMENDED by `[Q2-FIX]`: this clause used to assert the
///    dense scale was the old `sum/32` BIT-FOR-BIT, and that assertion went red the moment
///    `fit_q2_block` landed — correctly, because the fit *deliberately* supersedes that rule. The
///    absmean-of-nonzeros is candidate 0 of the fit, so the fit returns it unless some candidate has
///    STRICTLY lower `q2_sse`. Bit-identity is therefore the wrong invariant; "never worse in the
///    objective the packer optimizes" is the right one, and it is what is asserted here. The dense
///    reduction (`nnz == 32 ⇒ nonzero-mean == sum/32`) is still checked directly, on the f16 bits,
///    since that is a fact about the candidate rather than about which candidate wins.
/// 2. **Sparse ternary ⇒ exact.** `w = trit·s` with zeros present used to come back at `s·nnz/32`;
///    the nonzero-mean recovers `s` and the chart is exact (`d = s`, `lo = −s`, `d·code+lo = s·trit`).
/// 3. **All-zero block ⇒ exact zero, not `+1`.** The `nnz == 0 ⇒ s = 1` guard, checked through the
///    dequant rather than through `d` (see the `q2_chart` `d0 == 0` note).
#[test]
fn q2_naive_scale_is_the_nonzero_mean() {
    let k = 64usize; // two 32-blocks
                     // ── 1. a dense block (no exact zeros): the fit is never WORSE than the old sum/32 rule ────
    let dense: Vec<f32> = (0..k)
        .map(|j| ((j % 7) as f32 - 3.5) * 0.011 + 0.003)
        .collect();
    assert!(
        dense.iter().all(|&v| v != 0.0),
        "the dense case must have no exact zeros"
    );
    let p = tern3_pack_q2_naive(&dense, 1, k);
    for b in 0..2 {
        let blk = &dense[b * 32..b * 32 + 32];
        // the legacy rule, recomputed independently: absmean over all 32
        let old = blk.iter().map(|v| v.abs()).sum::<f32>() / 32.0;
        // `nnz == 32`, so candidate 0 (absmean of the NONZEROS) reduces to it bit-for-bit
        let (sum, nnz) = blk.iter().fold((0f32, 0usize), |(s, n), v| {
            if v.abs() > 0.0 {
                (s + v.abs(), n + 1)
            } else {
                (s, n)
            }
        });
        assert_eq!(
            nnz, 32,
            "dense block {b}: the dense case must have nnz == 32"
        );
        assert_eq!(
            f32_to_f16(sum / nnz as f32),
            f32_to_f16(old),
            "dense block {b}: candidate 0 no longer reduces to the old sum/32 rule"
        );
        // and the fit's choice is never worse than that candidate in the packer's own objective
        let (fd, flo) = (f16_to_f32(p.dfr[b]), f16_to_f32(p.lofr[b]));
        assert!(
            q2_sse(blk, fd, flo) <= q2_sse(blk, old, -old) + 1e-12,
            "dense block {b}: the fit is WORSE than absmean — fit sse {} vs absmean sse {}",
            q2_sse(blk, fd, flo),
            q2_sse(blk, old, -old)
        );
    }
    // ── 2. a sparse native-ternary row: the chart must reproduce it exactly ─────────────────
    let s = 0.0234375f32; // a bf16-exact scale, as Bonsai's `.scales` are
    let trits: Vec<f32> = (0..k).map(|j| [0.0, 1.0, 0.0, -1.0, 0.0][j % 5]).collect();
    let w: Vec<f32> = trits.iter().map(|t| t * s).collect();
    let nnz = w.iter().filter(|&&v| v != 0.0).count();
    assert!(
        nnz > 0 && nnz < k,
        "the sparse case must be genuinely sparse ({nnz}/{k})"
    );
    let ps = tern3_pack_q2_naive(&w, 1, k);
    for b in 0..2 {
        assert_eq!(
            ps.dfr[b],
            f32_to_f16(s),
            "sparse block {b}: scale is not the per-trit magnitude"
        );
    }
    let mx = w
        .iter()
        .zip(&ps.cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert_eq!(
        mx, 0.0,
        "native ternary must land on the 2-bit chart at zero residual"
    );
    // ── 3. an all-zero block dequantizes to zero ────────────────────────────────────────────
    let zeros = vec![0f32; k];
    let pz = tern3_pack_q2_naive(&zeros, 1, k);
    assert!(
        pz.cpu.iter().all(|&v| v == 0.0),
        "an all-zero block must dequantize to zero"
    );
}

/// **`Precision::Q2` must run the Q2 KERNEL, not the f32 mirror** — the gate `[Q2-FIX]` lacked.
///
/// The defect it pins, verbatim: `pack_proj` at `Carrier::Q2` emits `words.len() == m*k/16`
/// (pack = 16 codes/u32), `row_chart_of`'s guard is `words.len() != m*k/8`, so the row chart came
/// back EMPTY and `cpu_matvec_f32_with`'s `if w.rowq.is_empty() && w.rowq2.is_empty()` fallback
/// dequantized through `Proj.cpu` at 32 bits/weight — a silent no-op that still printed
/// **20.7261 bits/token, past the 17.21 uniform-over-vocab line.**
///
/// Three claims, and the round trip is the third: the chart the kernel streams must reconstruct
/// the weight inside the block's OWN error bound — `d/2` from nearest-level rounding, plus the
/// saturation distance for a weight outside the code's span `[lo, lo+3d]`. Not a tolerance
/// picked to pass: a picked one would have hidden this exact bug.
#[test]
fn precision_q2_serves_the_q2_kernel() {
    let (m, k) = (6usize, 896); // qwen2.5-0.5b's k — 28 blocks, the shape the recipe runs on
    let mut st = 0xf00d_1234_5678_9abcu64;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / 8388608.0 - 0.5
    };
    let w32: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
    let bf: Vec<u16> = w32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    let p = pack_proj(Carrier::Q2, &[&bf], k, true);
    assert_eq!(
        p.cpu_face(),
        "rowq2",
        "Carrier::Q2 dispatches on `{}` — no 2-bit kernel reads this chart, so the forward runs the f32 mirror",
        p.cpu_face()
    );
    assert_eq!(
        p.rowq2.len(),
        m * k / 4,
        "the 2-bit row chart is the wrong length"
    );
    // round trip: unpack the stream the kernel indexes and check it against the block's own bound
    for r in 0..m {
        for b in 0..k / 32 {
            let d = f16_to_f32(p.dfr[r * (k / 32) + b]);
            let lo = f16_to_f32(p.lofr[r * (k / 32) + b]);
            for j in 0..32 {
                // byte j%8 of the block packs codes j, j+8, j+16, j+24 at bit offsets 0,2,4,6
                let c = (p.rowq2[r * (k / 4) + b * 8 + (j % 8)] >> (2 * (j / 8))) & 3;
                let got = d * c as f32 + lo;
                let want = bf16_to_f32(bf[r * k + b * 32 + j]);
                assert_eq!(
                    got.to_bits(),
                    p.cpu[r * k + b * 32 + j].to_bits(),
                    "r {r} b {b} j {j}: stream ≠ mirror"
                );
                // the block's OWN bound: nearest-level rounding gives |w−ŵ| ≤ d/2 INSIDE the code's
                // span `[lo, lo+3d]`; outside it the code saturates and the residual is the clip
                // distance, by construction (`fit_q2_block` spends its 4 points where the SSE is,
                // and candidate 0 deliberately clips outliers). Asserting d/2 everywhere is a
                // FALSE bound — it fired at |w−ŵ| = 0.234375 vs d/2 = 0.23327637 on the first run.
                let (a, bnd) = (lo.min(lo + 3.0 * d), lo.max(lo + 3.0 * d));
                let bound = if want < a {
                    a - want
                } else if want > bnd {
                    want - bnd
                } else {
                    0.0
                } + 0.5 * d.abs();
                assert!(
                    (got - want).abs() <= bound + 1e-6,
                    "r {r} b {b} j {j}: |w−ŵ| = {} exceeds the 4-point affine bound {}",
                    (got - want).abs(),
                    bound
                );
            }
        }
    }
}

/// **SHEDDING A DEAD FACE CANNOT MOVE A VALUE** — the gate that pins the 2026-08-05 resident-memory
/// fix, and the class it closes is *"the loader kept a buffer nothing reads and the budget paid for
/// it"*: at qwen2.5-1.5b the served tern3 model held **9.774 GB of weights** over a 1.110 GB serving
/// stream, i.e. a 7.108 GB f32 mirror plus a 1.554 GB GPU chart, and process RSS was **11.25 GB**
/// against `ROADMAP`'s 4–6 GB.
///
/// The claim being pinned is not "the model got smaller" (that is a measurement) but **the forward
/// is bit-identical after the shed** — so this computes the matvec on the FULL `Proj`, sheds, and
/// computes it again, comparing `to_bits()`. It also asserts *which* faces went, so the day a new
/// carrier field is added and shed by mistake the test names it instead of a bits/token number
/// moving somewhere downstream. Same discipline as `carrier_faces_are_declared` below: state the
/// face contract rather than assume it.
#[test]
fn shedding_a_dead_face_cannot_move_a_value() {
    let (m, k) = (8usize, 896);
    let mut st = 0x51ed_face_dead_beefu64;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / 8388608.0 - 0.5
    };
    let w: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
    let x: Vec<f64> = (0..k).map(|_| f64::from(rnd())).collect();
    let mut p = tern3_pack_naive(&w, m, k);
    // the pack builds every face; the CPU serving stream is the row chart.
    assert_eq!(
        p.cpu_face(),
        "rowq",
        "tern3 must serve on the row chart, not the mirror"
    );
    assert!(
        !p.cpu.is_empty() && !p.words.is_empty(),
        "the pack builds both dead faces"
    );
    let before = cpu_matvec_f32(&p, &x);
    shed_dead_faces(&mut p, false);
    assert!(
        p.cpu.is_empty(),
        "the f32 mirror is unreachable once `rowq` exists — it must go"
    );
    assert!(
        p.words.is_empty() && p.dm.is_empty() && p.dmf.is_empty(),
        "the GPU face is dead on a CPU run"
    );
    assert!(
        !p.rowq.is_empty() && !p.dfr.is_empty() && !p.lofr.is_empty(),
        "the SERVING stream must survive"
    );
    assert_eq!(
        p.cpu_face(),
        "rowq",
        "the dispatch face is unchanged by the shed"
    );
    let after = cpu_matvec_f32(&p, &x);
    assert_eq!(before.len(), after.len());
    for (r, (a, b)) in before.iter().zip(&after).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "row {r}: shedding the mirror moved the matvec {a} -> {b}"
        );
    }
}

/// **Every carrier dispatches on the face it is DECLARED to dispatch on** — the generalisation of
/// `precision_q2_serves_the_q2_kernel` to the whole ladder, and the gate LANE I owed `AC-CARRIER`.
///
/// `[Q2-FIX]`'s assert covered `Carrier::Q2` alone, so the identical failure on any other carrier
/// stayed invisible: an empty row chart is INDISTINGUISHABLE downstream from "this carrier has no
/// row kernel", and `cpu_matvec_f32_with` prints a bits/token number either way. This test asserts
/// [`Proj::cpu_face`] against [`declared_cpu_face`] for all five variants — so a SERVING carrier
/// that silently drops to `f32-mirror` fails here, and a REFERENCE carrier that is *supposed* to
/// be there is stated rather than assumed.
///
/// `Carrier::Q8` is the row this exists to fix (`STATE.md` OPEN #5). It is DECLARED
/// `"f32-mirror"`, and the claim that makes that honest is the second half of this test: the
/// mirror it serves on is `d·q + lo` over the SAME `words` codes the device DP4A chart carries,
/// bit-for-bit. So Q8's **4.8159 bits/token is a measurement of the 8-bit code**, not of f32
/// weights wearing a Q8 label — which is exactly what `AC-CARRIER` grades, and it passes.
#[test]
fn carrier_faces_are_declared() {
    let (m, k) = (6usize, 896);
    let mut st = 0xdead_c0de_1234_5678u64;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / 8388608.0 - 0.5
    };
    let w32: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
    let bf: Vec<u16> = w32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    // `Carrier::F32` IS in this loop now. It used to be excluded, with the note *"F32 is declared
    // but never packed here: `pack_proj`'s generic affine divides by `qmask() = 0` for it"* — which
    // is a correct reading of a carrier that had no branch, recorded as if it were a property of
    // the ladder rather than the defect it was (`054ef9b`: every weight packed non-finite, and this
    // very test declared F32 out of scope rather than failing). All five pack.
    for &c in &[
        Carrier::F32,
        Carrier::F16,
        Carrier::Q8,
        Carrier::Q4,
        Carrier::Q2,
    ] {
        // `pack_proj` gates internally; assert here too so the failure names the carrier.
        let p = pack_proj(c, &[&bf], k, true);
        assert_eq!(
            p.cpu_face(),
            declared_cpu_face(c),
            "carrier {} dispatches on `{}`, declared `{}`",
            c.name(),
            p.cpu_face(),
            declared_cpu_face(c)
        );
    }
    // ── Q8's reference face is SOUND: the f32 mirror it serves on IS the 8-bit dequant. ──
    let p = pack_proj(Carrier::Q8, &[&bf], k, true);
    assert_eq!(p.cpu_face(), "f32-mirror");
    assert_eq!(p.words.len(), m * k / 4, "Q8 packs 4 codes/u32");
    assert!(
        p.rowq.is_empty() && p.rowq2.is_empty(),
        "Q8 must not carry a CPU row chart — see `declared_cpu_face`"
    );
    let blocks = k / 32;
    for r in 0..m {
        for b in 0..blocks {
            let w = p.dm[b * m + r];
            let (d, lo) = (
                f16_to_f32((w & 0xffff) as u16),
                f16_to_f32((w >> 16) as u16),
            );
            for j in 0..32 {
                let kk = b * 32 + j;
                let q = (p.words[(kk / 4) * m + r] >> ((kk % 4) as u32 * 8)) & 0xFF;
                let got = d * q as f32 + lo;
                // the mirror is the chart, not a second quantization of the same weight
                assert_eq!(
                    got.to_bits(),
                    p.cpu[r * k + kk].to_bits(),
                    "r {r} b {b} j {j}: Q8 mirror ≠ its own chart"
                );
                // THE BLOCK'S OWN BOUND, derived — not d/2, and the difference is a real
                // property of this packer. `lo`/`hi` are the block's min/max so no weight ever
                // clips, but `q = round((w−lo)/d)` rounds against the UNROUNDED `(d, lo)` while
                // the dequant is `d16·q + lo16`. So
                //   |w − ŵ| ≤ d/2  +  q·|d − d16|  +  |lo − lo16|,
                // the nearest-level term plus the two f16 grid shifts. Asserting a bare `d/2`
                // is a FALSE bound and it fired on the first run at |w−ŵ| = 0.0038452148 vs
                // d/2 = 0.003692627. (That gap is avoidable — rounding against `(d16, lo16)`
                // would restore d16/2 — but changing it moves Q4's served numbers, so it is a
                // finding for its own lane, not a fix to smuggle into a classification gate.)
                let want = bf16_to_f32(bf[r * k + kk]);
                let seg = &bf[r * k + b * 32..r * k + b * 32 + 32];
                let (mn, mx) = seg
                    .iter()
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, z), &h| {
                        let v = bf16_to_f32(h);
                        (a.min(v), z.max(v))
                    });
                let dex = if mx > mn { (mx - mn) / 255.0 } else { 1.0 };
                let bound = 0.5 * dex.abs() + q as f32 * (dex - d).abs() + (mn - lo).abs();
                assert!(
                    (got - want).abs() <= bound + 1e-6,
                    "r {r} b {b} j {j}: |w−ŵ| = {} exceeds the 8-bit block bound {}",
                    (got - want).abs(),
                    bound
                );
            }
        }
    }
}

/// **The superblock chart's STREAM is its mirror**, at both admissible shapes.
///
/// `q2sb_chart` writes two faces of the same tensor — the packed `rowq2s` + `dsb` the kernel walks,
/// and the `cpu` f32 mirror the reference face reads — and a layout bug (wrong plane, wrong unit
/// stride, wrong superblock for the scale) shows up as a DISAGREEMENT between them, not as a bad
/// number. So unpack the stream exactly as `row_dot_q2sb_portable` indexes it and demand
/// `to_bits()` equality with the mirror. `k = 896` is the odd-unit-count shape (7 units ⇒ a final
/// single-unit superblock); `k = 512` is the even one.
#[test]
fn q2sb_stream_is_the_mirror() {
    for &k in &[512usize, 896] {
        let m = 5usize;
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 40) as f32 / 8388608.0 - 0.5
        };
        let w: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
        let p = tern3_pack_q2sb_naive(&w, m, k);
        let nsb = q2sb_scales_per_row(k);
        assert_eq!(p.rowq2s.len(), m * k / 4);
        assert_eq!(p.dsb.len(), m * nsb);
        for r in 0..m {
            for j in 0..k {
                let (u, inu) = (j / Q2SB_UNIT, j % Q2SB_UNIT);
                let c = (p.rowq2s[r * (k / 4) + u * 32 + (inu % 32)] >> (2 * (inu / 32))) & 3;
                assert!(c <= 2, "k {k} r {r} j {j}: code 3 is not a trit");
                let want = f16_to_f32(p.dsb[r * nsb + j / Q2SB_SUPER]) * (c as f32 - 1.0);
                assert_eq!(
                    p.cpu[r * k + j].to_bits(),
                    want.to_bits(),
                    "k {k} r {r} j {j}"
                );
            }
        }
    }
}

/// **The AVX2 superblock kernel and its portable mirror agree on every row, `to_bits()`.**
///
/// This is the gate the format's correctness rests on: the portable walk indexes the plane layout
/// by hand and reduces in the kernel's exact lane order (see `row_dot_q2sb_portable`), so equality
/// here means the `srli`/`maddubs`/`madd` unpack maps byte `i` bit-pair `p` to the weight the
/// packer put there — and nothing weaker would. Both `k` shapes, so the odd-unit tail is covered.
#[test]
fn q2sb_kernel_matches_portable() {
    for &k in &[512usize, 896] {
        let m = 64usize;
        let mut st = 0x1234_5678_9abc_def0u64;
        let mut rnd = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 40) as f32 / 8388608.0 - 0.5
        };
        let w: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
        let x: Vec<f64> = (0..k).map(|_| rnd() as f64).collect();
        let p = tern3_pack_q2sb_naive(&w, m, k);
        let kern = cpu_matvec_f32_with(&p, &x, false);
        let port = cpu_matvec_f32_with(&p, &x, true);
        let diff = kern
            .iter()
            .zip(&port)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            diff, 0,
            "k {k}: {diff}/{m} rows differ between the AVX2 kernel and the portable mirror"
        );
        assert!(
            kern.iter().any(|&v| v != 0.0),
            "k {k}: the kernel returned all zeros"
        );
    }
}

/// **A natively-ternary tensor lands on the SUPERBLOCK chart at exactly zero residual too.**
///
/// `native_ternary_zero_residual` needs the scale to be constant wherever the trits were defined
/// against it; Bonsai's is per-output-ROW, so it is constant over the 256-wide partition exactly as
/// it was over the 32-wide one. Widening the block therefore costs nothing HERE — the coarser
/// granularity is only a loss when the scale genuinely varies within a row, which is the
/// non-ternary case `examples/q2sb_check` measures. Includes zeros (Bonsai is ~42% zero) and an
/// all-zero row, where the mirror must be zero rather than the `s = 1` a guard would produce.
#[test]
fn q2sb_native_ternary_zero_residual() {
    let (m, k) = (4usize, 896usize);
    let scales: Vec<f32> = (0..m)
        .map(|i| [0.0234375f32, 0.0078125, 0.125, 0.001953125][i])
        .collect();
    let mut trits = vec![0f32; m * k];
    for i in 0..m {
        for j in 0..k {
            trits[i * k + j] = if i == 3 {
                0.0
            } else {
                [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0][(i + j) % 7]
            };
        }
    }
    let w: Vec<f32> = (0..m * k).map(|idx| trits[idx] * scales[idx / k]).collect();
    let p = bonsai_q2sb_proj(&trits, &scales, m, k);
    let mx = w
        .iter()
        .zip(&p.cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert_eq!(
        mx, 0.0,
        "native ternary must land on the superblock chart at zero residual"
    );
    assert!(
        p.cpu[3 * k..].iter().all(|&v| v == 0.0),
        "the all-zero row must dequantize to zero"
    );
}

/// **THE ROW-SUBSET LM HEAD IS THE FULL HEAD RESTRICTED — `to_bits()`, on every carrier face.**
///
/// [`cpu_matvec_f32_rows`] exists because `apply_lm`/`apply_lm_f32`/`apply_lm_batch_f32` all project
/// **151 936 rows**, so a scorer that reads six token logits was doing 25 322× more row dots than it
/// used. A restriction is only worth having if it is the SAME arithmetic — otherwise a cross-entropy
/// probe run through it grades a different model from the one that generated. So the assertion is
/// bitwise equality against `cpu_matvec_f32_forced`'s own output at the same indices, not a
/// tolerance, and it is made for **every chart the matvec dispatches on**: `rowh` (f16 row),
/// `rowq2s` (superblock ternary), `rowq2` (2-bit), `rowq` (4-bit) and the col-major `words`/f32
/// mirror that `Carrier::F16`/`Q8` fall back to — each on BOTH the kernel and the portable path,
/// because those are two different associations and the subset has to reproduce whichever is live.
///
/// The row list is deliberately out of order and repeated: the subset read must be a pure gather,
/// so asking for row 3 twice must return the same bits twice and asking for 5 before 1 must not
/// reorder anything.
#[test]
fn row_subset_projection_is_the_full_projection_restricted() {
    let (m, k) = (64usize, 896);
    let mut st = 0x51ed_2701_a3b4_c5d6u64;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / 8388608.0 - 0.5
    };
    let w32: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
    let bf: Vec<u16> = w32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    let x = lcg(0xfeed_face, k);
    let rows = [0usize, 5, 3, 3, 63, 1, 32];

    let mut charts: Vec<(&'static str, Proj)> = Vec::new();
    for &c in &[Carrier::F16, Carrier::Q8, Carrier::Q4, Carrier::Q2] {
        charts.push((c.name(), pack_proj(c, &[&bf], k, true)));
    }
    charts.push(("q2sb", tern3_pack_q2sb_naive(&w32, m, k)));
    charts.push(("rowh", f16_row_proj(&w32, m, k, true)));

    for (name, p) in &charts {
        for &portable in &[false, true] {
            let full = cpu_matvec_f32_forced(p, &x, portable);
            let sub = cpu_matvec_f32_rows_with(p, &x, &rows, portable);
            assert_eq!(sub.len(), rows.len());
            for (i, &r) in rows.iter().enumerate() {
                assert_eq!(
                    sub[i].to_bits(),
                    full[r].to_bits(),
                    "chart {name} (face `{}`, portable {portable}) row {r}: subset {} vs full {}",
                    p.cpu_face(),
                    sub[i],
                    full[r]
                );
            }
        }
    }
}

// ── face-dispatch: one kernel per face kind, in both routes ─────────────────────────────────────

/// **EVERY FACE KIND IS SERVED BY ITS OWN KERNEL IN BOTH ROUTES.** The face kinds are the
/// dispatch arms of [`cpu_matvec_f32_with`]: codebook, rowh, rowq2s, rowq (per-32 and two-level
/// scales), rowq2 and the f32 mirror. For each one this test builds a Proj carrying exactly that
/// face, asserts the dispatch NAMES it ([`Proj::served_cpu_face`]), and asserts the arithmetic:
/// the portable route bit-equals the scalar row walk it is defined by (`row_dot_portable` on the
/// same activation quantization and scale decode the dispatch uses — checked for the row-chart
/// faces it defines), and on an AVX2 build, where the kernel route is a different binary, the
/// kernel route bit-equals the direct AVX2 kernel call on the same row. A `rowq` face that fills
/// no `words` (the `q4_row_chart_direct` pack, and everything `shed_dead_faces` leaves) is in
/// the loop deliberately: it is the shape that panicked a scalar build at `matvec.rs:906`.
#[test]
fn every_face_kind_is_served_by_its_own_kernel_in_both_routes() {
    let (m, k) = (8usize, 128usize); // k a multiple of 128: admits the superblock chart
    let mut st = 0xface_d155_d17cu64;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / 8388608.0 - 0.5
    };
    let w32: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
    let bf: Vec<u16> = w32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    let x: Vec<f64> = (0..k)
        .map(|i| ((i * 37) % 23) as f64 / 23.0 - 0.5)
        .collect();

    let named = |want: &'static str, p: Proj, what: &str| -> Proj {
        assert_eq!(
            p.served_cpu_face(),
            Some(want),
            "{what}: the dispatch must name the face it serves on"
        );
        p
    };

    // `rowq` — the 4-bit row chart, DIRECT (no `words`): the scalar-build panic shape.
    let rowq_direct = named(
        "rowq",
        pack_proj(Carrier::Q4, &[&bf], k, false),
        "rowq direct",
    );
    // `rowq` with the TWO-LEVEL scale face (`qsub`/`qsup`, `dfr`/`lofr` released).
    let mut rowq_tl = pack_proj(Carrier::Q4, &[&bf], k, false);
    fold_scales_two_level(&mut rowq_tl);
    let rowq_tl = named("rowq", rowq_tl, "rowq two-level");
    // `rowq2` — the 2-bit ternary chart.
    let rowq2 = named("rowq2", pack_proj(Carrier::Q2, &[&bf], k, false), "rowq2");
    // `rowq2s` — the superblock chart.
    let rowq2s = named("rowq2s", tern3_pack_q2sb_naive(&w32, m, k), "rowq2s");
    // `rowh` — the f16 row face.
    let rowh = named("rowh", f16_row_proj(&w32, m, k, false), "rowh");
    // `codebook` — the Lloyd fit, straight (the env-gated loader path is off in tests).
    let mut cb = pack_proj(Carrier::Q4, &[&bf], k, false);
    apply_codebook_fit(&mut cb, &w32, 4, 2, 64, false);
    let cb = named("codebook", cb, "codebook");
    // `f32-mirror` — the reference face.
    let mirror = named(
        "f32-mirror",
        pack_proj(Carrier::F16, &[&bf], k, true),
        "mirror",
    );

    let charts: [(&'static str, &Proj); 7] = [
        ("rowq", &rowq_direct),
        ("rowq two-level", &rowq_tl),
        ("rowq2", &rowq2),
        ("rowq2s", &rowq2s),
        ("rowh", &rowh),
        ("codebook", &cb),
        ("f32-mirror", &mirror),
    ];

    // the activation prep, the dispatch's own: per-32 int8 absmax quantization.
    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let blocks = k / 32;
    let mut xq = vec![0i8; k];
    let mut xs = vec![0f32; blocks];
    let mut xsum = vec![0f32; blocks];
    for b in 0..blocks {
        let seg = &xf[b * 32..b * 32 + 32];
        let mx = seg.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        xs[b] = s;
        xsum[b] = seg.iter().sum();
        for (q, &v) in xq[b * 32..b * 32 + 32].iter_mut().zip(seg) {
            *q = (v / s).round() as i8;
        }
    }
    let (mut dbuf, mut lobuf) = (vec![0f32; blocks], vec![0f32; blocks]);

    for (name, p) in charts {
        let port = cpu_matvec_f32_forced(p, &x, true);
        assert_eq!(port.len(), m, "{name}: row count");
        assert!(
            port.iter().any(|&v| v != 0.0),
            "{name}: the portable route returned all zeros"
        );

        // THE PORTABLE ROUTE, against its definition, for the faces `row_dot_portable` defines:
        // the row-chart walks. (The other portables — superblock, codebook, f16, mirror — have
        // their own kernel-matches-portable gates.)
        if matches!(name, "rowq" | "rowq two-level" | "rowq2") {
            for (r, &got) in port.iter().enumerate() {
                decode_scales_row(p, r, blocks, &mut dbuf, &mut lobuf);
                let want = row_dot_portable(p, r, &xq, &xs, &xsum, &dbuf, &lobuf, blocks, k);
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{name} row {r}: the portable route is not the row walk it is defined by"
                );
            }
        }

        // THE KERNEL ROUTE: on an AVX2 build it is the face's AVX2 kernel per row; on a scalar
        // build it IS the portable walk (one kernel per face, per route — never an indexing
        // fallback).
        let kern = cpu_matvec_f32_forced(p, &x, false);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        for r in 0..m {
            let want = match name {
                // SAFETY: avx2/f16c/fma are compile-time target features here (the x86-64-v3
                // floor of `.cargo/config.toml`); every slice is this row's own window, sized
                // against `k` above. Only the row-chart faces decode scales per row — the
                // superblock face widens `dsb`, exactly as the dispatch does.
                "rowq" | "rowq two-level" => {
                    decode_scales_row(p, r, blocks, &mut dbuf, &mut lobuf);
                    unsafe {
                        row_dot_q4_avx2(
                            &p.rowq[r * k / 2..(r + 1) * k / 2],
                            &xq,
                            &xs,
                            &xsum,
                            &dbuf,
                            &lobuf,
                            blocks,
                        )
                    }
                }
                "rowq2" => {
                    decode_scales_row(p, r, blocks, &mut dbuf, &mut lobuf);
                    unsafe {
                        row_dot_q2_avx2(
                            &p.rowq2[r * k / 4..(r + 1) * k / 4],
                            &xq,
                            &xs,
                            &xsum,
                            &dbuf,
                            &lobuf,
                            blocks,
                        )
                    }
                }
                "rowq2s" => {
                    let nsb = q2sb_scales_per_row(k);
                    let mut dsb = vec![0f32; nsb];
                    widen_f16(&p.dsb[r * nsb..(r + 1) * nsb], &mut dsb);
                    let (xqs, xsb, ysum) = quantize_act_sb(&xf, k);
                    row_dot_q2sb(
                        &p.rowq2s[r * k / 4..(r + 1) * k / 4],
                        &xqs,
                        &xsb,
                        &ysum,
                        &dsb,
                        k,
                        false,
                    )
                }
                "rowh" => unsafe { row_dot_f16_avx2(&p.rowh[r * k..(r + 1) * k], &xf) },
                "codebook" => {
                    let bits = cb_bits(p.cb.len());
                    let block = codebook_block_of(p);
                    let prb = cb_row_bytes(k, bits);
                    let mut sbuf = vec![0f32; k_blocks(k, block)];
                    cb_scale_row(p, r, &mut sbuf);
                    // the codebook arm quantizes with `quantize_act_cb`, not the generic
                    // per-32 walk — mirror it exactly or the bit-equality proves nothing.
                    let (xqcb, xscb) = quantize_act_cb(&xf);
                    row_dot_cb(
                        &p.cb,
                        &p.cbc[r * prb..(r + 1) * prb],
                        bits,
                        &sbuf,
                        block,
                        &xqcb,
                        &xscb,
                        k,
                        false,
                    )
                }
                _ => port[r], // f32-mirror: one walk, both routes
            };
            assert_eq!(
                kern[r].to_bits(),
                want.to_bits(),
                "{name} row {r}: the kernel route is not the {name} kernel"
            );
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        for (r, (kv, pv)) in kern.iter().zip(&port).enumerate() {
            assert_eq!(
                kv.to_bits(),
                pv.to_bits(),
                "{name} row {r}: on a scalar build the kernel route IS the portable walk"
            );
        }
        let _ = kern;
    }
}

/// **A PROJECTION WITH NO SERVABLE FACE IS REFUSED BY NAME, NOT INDEXED.** The all-streams-empty
/// shape (a GPU-only or dead-face-shed `Proj` with a shape — the Q8-hybrid-load class) used to
/// reach the f32 mirror arm and index the empty `cpu`: a worker panic with no carrier named.
/// The dispatch refuses first and names the face kind.
#[test]
#[should_panic(expected = "no servable CPU face — the dispatch names `f32-mirror`")]
fn an_unservable_projection_is_refused_by_name_not_indexed() {
    let mut p = Proj::empty();
    p.m = 8;
    p.k = 64;
    let x = vec![0.5f64; 64];
    let _ = cpu_matvec_f32_forced(&p, &x, false);
}

/// A tiny deterministic [`Model`] on the Q4 row chart — the SERVING dispatch (`rowq` + `dfr`/`lofr`),
/// not the f32 mirror, so an equivalence proved on it is proved on the kernel the product runs. Small
/// enough (2 layers, hidden 64) that a whole-forward comparison is microseconds, which is what lets
/// forward-path restructurings carry a unit gate instead of a model download.
fn tiny_model(
    layers: usize,
    hidden: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    dff: usize,
    vocab: usize,
) -> Model {
    let mut st = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / 8388608.0 - 0.5
    };
    let proj = |m_rows: usize, k: usize, r: &mut dyn FnMut() -> f32| {
        let w: Vec<f32> = (0..m_rows * k).map(|_| r()).collect();
        let bf: Vec<u16> = w.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
        pack_proj(Carrier::Q4, &[&bf], k, true)
    };
    let cfg = Config {
        hidden,
        layers,
        nh,
        nkv,
        hd,
        dff,
        vocab,
        eps: 1e-6,
        theta: 10000.0,
        has_bias: false,
        has_qk_norm: false,
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        n_experts: 0,
        n_experts_used: 0,
        moe_dff: 0,
        norm_topk_prob: true,
        scoring: MoeScoring::Softmax,
        shared_dff: 0,
        routed_scale: 1.0,
        dn: None,
        full_attn_interval: 0,
        attn_gate: false,
        rope_dims: 0,
        hc: 0,
        hc_low_rank: 0,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: Vec::new(),
        ple: None,
    };
    let ls = (0..layers)
        .map(|_| LayerW {
            qkv: proj((nh + 2 * nkv) * hd, hidden, &mut rnd),
            qkv_bias: None,
            o: proj(hidden, nh * hd, &mut rnd),
            gateup: proj(2 * dff, hidden, &mut rnd),
            down: proj(hidden, dff, &mut rnd),
            ln1: (0..hidden).map(|_| 1.0 + rnd() * 0.1).collect(),
            ln2: (0..hidden).map(|_| 1.0 + rnd() * 0.1).collect(),
            q_norm: None,
            k_norm: None,
            qa: Proj::empty(),
            qb: Proj::empty(),
            kva: Proj::empty(),
            kvb: Proj::empty(),
            qa_ln: vec![],
            kva_ln: vec![],
            dff,
            router: Proj::empty(),
            experts: vec![],
            tiers: None,
            shared: None,
            shared_gate: Proj::empty(),
            router_bias: None,
            dn: None,
            hc: None,
            idx: None,
            ple: None,
        })
        .collect();
    let embed = proj(vocab, hidden, &mut rnd);
    Model {
        cfg,
        layers: ls,
        embed,
        lm: None,
        final_norm: (0..hidden).map(|_| 1.0 + rnd() * 0.1).collect(),
        head_hc: None,
        ple_table: None,
        embed_raw: None,
    }
}

/// **THE BATCHED SPINE PREFILL IS `n` SEQUENTIAL `cpu_step_spine` CALLS — `to_bits()` on the hidden
/// states AND on the surviving carry.**
///
/// `STATE.md` OPEN #3 says the spine "still prefills one token at a time" and gives the reason: the
/// eviction depends on the previous step. That reason binds the attention READ, not the four
/// projections — so [`cpu_prefill_spine`] batches the projections and leaves append/attend/mass/evict
/// strictly sequential. This test is the argument's gate rather than its restatement.
///
/// **Both halves are asserted, and the second is the one that matters.** A batching bug that ran the
/// evictions in the wrong order, or evicted against the wrong `pos`, would leave the hidden states
/// looking plausible — the carry is what remembers it. So the retained `(pos, mass, k, v)` of every
/// (layer, kv-head) slot is compared bitwise too. The budget is set BELOW the token count on purpose
/// (`budget = n_sink + window + 2` against 12 tokens), so eviction actually fires; with a budget
/// above the context the eviction path never runs and the test would pass vacuously.
#[test]
fn spine_prefill_is_the_sequential_spine() {
    let (nh, nkv, hd) = (4usize, 2usize, 16usize);
    let m = tiny_model(2, 64, nh, nkv, hd, 96, 128);
    let toks: Vec<usize> = (0..12).map(|i| (i * 37 + 5) % 128).collect();
    let (n_sink, window) = (2usize, 3usize);

    let mut seq_st = SpineState::new(&m.cfg, n_sink + window + 2, n_sink, window);
    let seq: Vec<Vec<f64>> = toks
        .iter()
        .enumerate()
        .map(|(p, &t)| cpu_step_spine(&m, &mut seq_st, p, t))
        .collect();

    let mut bat_st = SpineState::new(&m.cfg, n_sink + window + 2, n_sink, window);
    let hid = cpu_prefill_spine(&m, &mut bat_st, 0, &toks);
    assert_eq!(hid.len(), toks.len());

    // eviction must actually have fired, or this proves nothing
    assert!(
        bat_st.max_retained() < toks.len(),
        "budget never bound — the eviction path was not exercised"
    );

    for (p, h) in hid.iter().enumerate() {
        let lg = apply_lm(&m, h);
        assert_eq!(lg.len(), seq[p].len());
        for (v, r) in lg.iter().zip(&seq[p]) {
            assert_eq!(
                v.to_bits(),
                r.to_bits(),
                "pos {p}: batched spine logit {v} vs sequential {r}"
            );
        }
    }
    for l in 0..m.cfg.layers {
        for kvh in 0..nkv {
            let (a, b) = (&seq_st.ret[l][kvh], &bat_st.ret[l][kvh]);
            assert_eq!(a.len(), b.len(), "layer {l} kv-head {kvh}: carry length");
            for (s, (ra, rb)) in a.iter().zip(b).enumerate() {
                assert_eq!(
                    ra.pos, rb.pos,
                    "layer {l} kv-head {kvh} slot {s}: retained position"
                );
                assert_eq!(
                    ra.mass.to_bits(),
                    rb.mass.to_bits(),
                    "layer {l} kv-head {kvh} slot {s}: accumulated mass"
                );
                for (ka, kb) in ra.k.iter().zip(&rb.k) {
                    assert_eq!(
                        ka.to_bits(),
                        kb.to_bits(),
                        "layer {l} kv-head {kvh} slot {s}: retained key"
                    );
                }
                for (va, vb) in ra.v.iter().zip(&rb.v) {
                    assert_eq!(
                        va.to_bits(),
                        vb.to_bits(),
                        "layer {l} kv-head {kvh} slot {s}: retained value"
                    );
                }
            }
        }
    }
}

/// **THE LM HEAD RESTRICTED TO SIX ROWS IS THE FULL HEAD AT THOSE SIX ROWS — through `apply_lm_rows`,
/// on a real [`Model`] rather than a bare [`Proj`].**
///
/// [`row_subset_projection_is_the_full_projection_restricted`] gates the primitive; this gates the
/// face the callers will reach for, including the `m.lm.unwrap_or(&m.embed)` tie every reader here
/// already goes through. The point of the face is that a scorer needing 6 logits stops doing 151 936
/// row dots, and the only thing that makes that substitution legal is that it is the SAME number.
#[test]
fn apply_lm_rows_is_the_full_head_restricted() {
    let m = tiny_model(2, 64, 4, 2, 16, 96, 128);
    let mut cs = CpuState::new(&m.cfg);
    let h = cpu_hidden(&m, &mut cs, 0, 7, 0);
    let full = apply_lm_f32(&m, &h);
    let want = [0usize, 127, 64, 3, 3, 99];
    let got = apply_lm_rows(&m, &h, &want);
    for (i, &t) in want.iter().enumerate() {
        assert_eq!(
            got[i].to_bits(),
            full[t].to_bits(),
            "token {t}: apply_lm_rows {} vs apply_lm_f32 {}",
            got[i],
            full[t]
        );
    }
}

/// FNV-1a over the raw bits of every logit — a whole-output fingerprint, so a before/after
/// comparison of a forward restructuring is BITWISE and not a cosine.
fn logit_digest(lg: &[Vec<f64>]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for row in lg {
        for v in row {
            for b in v.to_bits().to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
            }
        }
    }
    h
}

/// **`cpu_prefill_web`'s OUTPUT IS UNCHANGED BY BATCHING ITS PROJECTIONS — pinned to the digest the
/// PARENT COMMIT produced.**
///
/// The four projections went from four sequential `cpu_matvec` per (layer, position) — 61 440 calls
/// at `n = 640` over 24 layers — to four `cpu_matmat_f32_into` per layer, 96 calls, plus one batched
/// lm head in place of a full-vocab `apply_lm` per position. `cpu_matmat_f32_into`'s contract is that
/// it is a loop REORDER around the identical per-row kernels, so the claim is bit-equality and not
/// closeness; a claim like that needs the previous value, not an argument. `0xdf607a95f40738a4` was produced
/// by this exact code on the pre-change binary (a `git worktree add --detach HEAD` build, per
/// `AGENTS.md`'s "verify against a pristine checkout, never the worktree"), so if a future change to
/// any projection path moves a single ULP anywhere in the stack this fails and names it.
#[test]
fn web_prefill_output_is_pinned_across_the_projection_batching() {
    let m = tiny_model(2, 64, 4, 2, 16, 96, 128);
    let toks: Vec<usize> = (0..9).map(|i| (i * 37 + 5) % 128).collect();
    let d = logit_digest(&cpu_prefill_web(&m, &toks));
    println!("WEB_PREFILL_DIGEST {d:#018x}");
    // The digest is per-ROUTE, and that is what it always was: the q4 row kernel and its
    // portable scalar walk are two different f32 associations, so the lanes never agreed
    // bitwise, and the scalar lane could not hold the AVX2 lane's pin. Face-dispatch gave the
    // scalar lane ONE walk everywhere (sequential == batched == row-subset, bit-for-bit), so
    // each lane pins its own stable value: the AVX2 value is the pre-change binary's (the
    // batching reorder must not move a ULP), the portable value dates from the face-dispatch
    // change and pins the same claim on the scalar lane.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    assert_eq!(
        d, 0xdf60_7a95_f407_38a4,
        "cpu_prefill_web output moved (avx2 lane): {d:#018x}"
    );
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    assert_eq!(
        d, 0x535a_009d_4fdb_e8b9,
        "cpu_prefill_web output moved (portable lane): {d:#018x}"
    );
}

// ── MoE routing ────────────────────────────────────────────────────────────────────────────────

fn moe_cfg(n: usize, k: usize, scoring: MoeScoring, norm: bool) -> Config {
    let mut c = tiny_model(1, 64, 4, 2, 16, 96, 128).cfg;
    c.n_experts = n;
    c.n_experts_used = k;
    c.scoring = scoring;
    c.norm_topk_prob = norm;
    c.routed_scale = 1.0;
    c
}

/// Softmax routing picks the top-k by logit and, with `norm_topk_prob`, hands back weights that
/// sum to 1 — the Mixtral/Qwen contract.
#[test]
fn softmax_routing_selects_top_k_and_renormalises() {
    let cfg = moe_cfg(6, 3, MoeScoring::Softmax, true);
    let logits = vec![0.1, 5.0, 0.2, 4.0, 0.3, 3.0];
    let sel = route_topk(&cfg, &logits, None);

    assert_eq!(sel.len(), 3);
    let ids: Vec<usize> = sel.iter().map(|&(e, _)| e).collect();
    assert_eq!(ids, vec![1, 3, 5], "top-3 logits are experts 1, 3, 5");

    let s: f64 = sel.iter().map(|&(_, w)| w).sum();
    assert!((s - 1.0).abs() < 1e-12, "renormalised weights sum to {s}");
    // and the order is by weight, descending
    assert!(sel[0].1 > sel[1].1 && sel[1].1 > sel[2].1);
}

/// Without `norm_topk_prob` the weights are the raw softmax mass of the selected experts, which is
/// strictly less than 1 — the dropped mass is the point, so renormalising here would be wrong.
#[test]
fn softmax_routing_without_renorm_keeps_the_dropped_mass() {
    let cfg = moe_cfg(6, 3, MoeScoring::Softmax, false);
    let logits = vec![0.1, 5.0, 0.2, 4.0, 0.3, 3.0];
    let s: f64 = route_topk(&cfg, &logits, None)
        .iter()
        .map(|&(_, w)| w)
        .sum();
    assert!(s < 1.0 && s > 0.9, "unrenormalised top-3 mass = {s}");
}

/// **The DeepSeek-V3 / GLM-4.5 trap.** `e_score_correction_bias` steers WHICH experts are chosen
/// and must not enter the mixture weight. Here expert 0 wins its slot only because of the bias, but
/// its weight has to be the unbiased sigmoid score.
#[test]
fn sigmoid_router_bias_moves_selection_but_not_the_weight() {
    let cfg = moe_cfg(4, 2, MoeScoring::Sigmoid, false);
    let logits = vec![0.0, 1.0, 0.5, -1.0];
    let bias = vec![10.0f32, 0.0, 0.0, 0.0];

    let unbiased = route_topk(&cfg, &logits, None);
    assert_eq!(
        unbiased.iter().map(|&(e, _)| e).collect::<Vec<_>>(),
        vec![1, 2],
        "without bias the top-2 sigmoid scores are experts 1 and 2"
    );

    let biased = route_topk(&cfg, &logits, Some(&bias));
    let ids: Vec<usize> = biased.iter().map(|&(e, _)| e).collect();
    assert!(
        ids.contains(&0),
        "the bias must pull expert 0 into the top-2"
    );

    // expert 0's weight is sigmoid(0.0) = 0.5 renormalised against sigmoid(1.0), NOT anything
    // containing the +10 bias — a bias-in-the-weight bug would put this near 1.0
    let w0 = biased.iter().find(|&&(e, _)| e == 0).unwrap().1;
    let s0 = 0.5f64;
    let s1 = 1.0 / (1.0 + (-1.0f64).exp());
    assert!(
        (w0 - s0 / (s0 + s1)).abs() < 1e-12,
        "expert 0 weight {w0} carried the selection bias into the mixture"
    );
}

/// Sigmoid scores do not sum to anything in particular, so that family renormalises regardless of
/// what `norm_topk_prob` says.
#[test]
fn sigmoid_routing_always_renormalises() {
    let cfg = moe_cfg(4, 2, MoeScoring::Sigmoid, false);
    let s: f64 = route_topk(&cfg, &[2.0, 1.0, 0.5, -1.0], None)
        .iter()
        .map(|&(_, w)| w)
        .sum();
    assert!((s - 1.0).abs() < 1e-12, "sigmoid top-k weights sum to {s}");
}

// ══ THE APEIRON PLANNER WIRING (steps 1 and 2 of the integration map) ══════════════════════════
// These fixtures build the MoE layer `cpu_ffn` routes over from packed charts, so the route tally
// and the format choice are tested the way serving runs them — no model files, no env gate.

/// A one-layer MoE fixture: `n` packed experts of `dff` width under a packed Q4 router over the
/// 64-wide hidden — every face `cpu_ffn`'s MoE branch reads, with the dense faces left over from
/// [`tiny_model`] (the MoE branch never touches them).
fn moe_fixture(n: usize, k: usize, dff: usize) -> (Config, LayerW) {
    let mut cfg = moe_cfg(n, k, MoeScoring::Softmax, true);
    cfg.moe_dff = dff;
    let mut st = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / 8388608.0 - 0.5
    };
    let proj = |m_rows: usize, kk: usize, r: &mut dyn FnMut() -> f32| {
        let w: Vec<f32> = (0..m_rows * kk).map(|_| r()).collect();
        let bf: Vec<u16> = w.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
        pack_proj(Carrier::Q4, &[&bf], kk, true)
    };
    let base = tiny_model(1, 64, 4, 2, 16, 96, 128).layers.pop().unwrap();
    let lw = LayerW {
        router: proj(n, 64, &mut rnd),
        experts: (0..n)
            .map(|_| {
                ExpertSlot::Resident(ExpertW {
                    gateup: proj(2 * dff, 64, &mut rnd),
                    down: proj(64, dff, &mut rnd),
                })
            })
            .collect(),
        ..base
    };
    (cfg, lw)
}

/// **THE ROUTE TALLY COUNTS WHAT THE ROUTER SELECTED — per expert, exactly.** The fixture routes
/// four tokens of top-2 at the same hidden through a window of eight, so the counts must say
/// exactly 4 hits per selected expert, 0 for the unselected, and 8 in sum: tokens × experts-used.
/// Four tokens more fold a second window into the same accumulator, so the sum doubles —
/// accumulation across windows is what `plan_tiers`' traffic vector reads.
#[test]
fn route_tally_counts_tokens_times_experts_used() {
    let (cfg, lw) = moe_fixture(4, 2, 96);
    let h2 = vec![0.25f64; cfg.hidden];
    let logits = cpu_matvec(&lw.router, &h2);
    let ids: Vec<usize> = route_topk(&cfg, &logits, lw.router_bias.as_deref())
        .iter()
        .map(|&(e, _)| e)
        .collect();
    assert_eq!(ids.len(), 2, "the fixture routes top-2");

    let mut tally = RouteTally::new(1, cfg.n_experts, 8);
    for _ in 0..4 {
        let sel = route_topk(&cfg, &logits, lw.router_bias.as_deref());
        tally
            .feed(0, &sel)
            .expect("the router only selects experts below the expert count");
    }
    let traffic = tally.traffic_of(0);
    let sum: u64 = traffic.iter().sum();
    assert_eq!(sum, 8, "tally sum {sum} != 4 tokens × 2 experts");
    for (e, hits) in traffic.iter().enumerate() {
        let want = u64::from(ids.contains(&e)) * 4;
        assert_eq!(*hits, want, "expert {e}: counted {hits}, routed {want}");
    }

    for _ in 0..4 {
        let sel = route_topk(&cfg, &logits, lw.router_bias.as_deref());
        tally
            .feed(0, &sel)
            .expect("same selections, still in range");
    }
    let sum: u64 = tally.traffic_of(0).iter().sum();
    assert_eq!(sum, 16, "the second window must fold into the same traffic");
}

/// **THE PLANNER'S REFUSAL PASSES THROUGH THE TALLY UNCHANGED** — the tally never decides what
/// counts as an expert, so an out-of-range selection comes back as `tally_routes`' own
/// `IndexOutOfRange`, with the index and the expert count the planner named.
#[test]
fn route_tally_passes_the_planners_refusal_through() {
    let mut tally = RouteTally::new(1, 4, 2);
    tally
        .feed(0, &[(1, 0.5)])
        .expect("in-range selections buffer, they do not refuse");
    let err = tally
        .feed(0, &[(7, 0.5)])
        .expect_err("index 7 is past the 4 experts");
    assert_eq!(
        err,
        PlannerError::IndexOutOfRange {
            index: 7,
            n_experts: 4
        }
    );
}

/// **THE FORMAT CHOICE NAMES THE ADMISSIBLE CARRIER OF LEAST CHART BYTES, AND REFUSES LIKE THE
/// PLANNER.** Over the candidate table `[F16, Q8, Q4, Q2]` at a 1024×4096 chart (every `k` count
/// divides), an all-admissible table takes Q2 — least bytes; a bound that cuts the finer carriers
/// takes the least-bytes carrier still in range, Q8; and `NoAdmissibleFormat` and
/// `LengthMismatch` come back verbatim from `nous::engine::choose_format`.
#[test]
fn expert_format_choice_is_admissible_and_least_bytes() {
    let (m, k) = (1024usize, 4096usize);
    let (at, bytes) =
        choose_expert_format(&[0, 1, 2, 3], m, k, 15).expect("every candidate is admissible");
    assert_eq!(at, 3, "Q2 is the least-bytes candidate at every m×k");
    assert_eq!(bytes, chart_bytes(m as u32, k as u32, Carrier::Q2));

    // the bound cuts Q4 and Q2 (errors 2 and 3 above 1): the least-bytes carrier still in range
    // is Q8, against F16's wider chart
    let (at, bytes) =
        choose_expert_format(&[0, 1, 2, 3], m, k, 1).expect("F16 and Q8 are admissible");
    assert_eq!(at, 1);
    assert_eq!(bytes, chart_bytes(m as u32, k as u32, Carrier::Q8));
    assert!(bytes < chart_bytes(m as u32, k as u32, Carrier::F16));

    assert_eq!(
        choose_expert_format(&[0, 1], m, k, 15),
        Err(PlannerError::LengthMismatch { left: 2, right: 4 })
    );
    assert_eq!(
        choose_expert_format(&[16, 17, 18, 19], m, k, 15),
        Err(PlannerError::NoAdmissibleFormat)
    );
}

/// **THE MOE FIXTURE ROUTES**: `cpu_ffn` over the fixture takes the expert branch and returns a
/// finite hidden — the shape check the two planner tests lean on, and the seam the `layer`
/// argument enters at.
#[test]
fn cpu_ffn_routes_the_moe_fixture() {
    let (cfg, lw) = moe_fixture(4, 2, 96);
    let h2 = vec![0.25f64; cfg.hidden];
    let out = cpu_ffn(&cfg, &lw, 0, &h2);
    assert_eq!(out.len(), cfg.hidden);
    assert!(out.iter().all(|v| v.is_finite()));
}

/// **THE ROWS PATH IS `cpu_ffn` PER ROW**: several rows of one layer through `cpu_ffn_rows` give
/// exactly what `cpu_ffn` gives row by row (the layer's experts obtained once for all rows),
/// and one row is `cpu_ffn` itself.
#[test]
fn cpu_ffn_rows_equals_cpu_ffn_per_row() {
    let (cfg, lw) = moe_fixture(4, 2, 96);
    let rows: Vec<Vec<f64>> = (0..7)
        .map(|r| {
            (0..cfg.hidden)
                .map(|i| ((r * 7 + i * 3) % 11) as f64 / 11.0 - 0.5)
                .collect()
        })
        .collect();
    let together = cpu_ffn_rows(&cfg, &lw, 0, &rows);
    assert_eq!(together.len(), rows.len());
    for (r, h2) in rows.iter().enumerate() {
        assert_eq!(together[r], cpu_ffn(&cfg, &lw, 0, h2), "row {r} moved");
    }
    assert_eq!(
        cpu_ffn_rows(&cfg, &lw, 0, &rows[..1])[0],
        cpu_ffn(&cfg, &lw, 0, &rows[0])
    );
}

/// A dense LAYER inside a MoE stack routes through the dense arithmetic — the branch is on the
/// layer's own experts, not on the model, which is what makes DeepSeek's leading dense layers and
/// Qwen2-MoE's `decoder_sparse_step` gaps work without a config key.
#[test]
fn cpu_ffn_branches_on_the_layer_not_the_model() {
    let m = tiny_model(1, 64, 4, 2, 16, 96, 128);
    let mut cfg = m.cfg.clone();
    cfg.n_experts = 4;
    cfg.n_experts_used = 2;
    // the layer itself has no experts, so this must take the dense path and not index `experts`
    assert!(m.layers[0].experts.is_empty());
    let h2 = vec![0.25f64; cfg.hidden];
    let out = cpu_ffn(&cfg, &m.layers[0], 0, &h2);
    assert_eq!(out.len(), cfg.hidden);
    assert!(out.iter().all(|v| v.is_finite()));
}

/// **THE PACK EMITS NO NON-FINITE FLOAT, ON ANY CARRIER, FROM EITHER SOURCE** — the gate that would
/// have made `054ef9b`'s defect loud instead of silent.
///
/// `Carrier::F32` fell through to the chart path, where `levels = qmask()` is 0 for a float
/// carrier, so `d = (hi − lo)/levels` degenerated and **254 279 680 of 254 279 680** embedding
/// values packed non-finite. Three gates were standing and none of them fired: `declared_cpu_face`
/// checks WHICH face is populated and at what length, and `cpu` was the right face at the right
/// length; the forward propagated NaN rather than failing; and the sweep harness reported a
/// PERFECT 1.00000 correlation for it, because `f64::min` returns the non-NaN operand.
///
/// So the check belongs where the values are written. The second half of this test is the part that
/// keeps it from being vacuous: a deliberately poisoned `Proj` must be NAMED — face and index — or
/// `first_nonfinite` is an assertion that never fails and therefore says nothing.
#[test]
fn a_pack_never_emits_a_non_finite_float() {
    let (m, k) = (6usize, 128);
    let mut st = 0x0f32_5eed_1234_5678u64;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / 8388608.0 - 0.5
    };
    let w32: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
    let bf: Vec<u16> = w32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    // the bf16 face WIDENED — the same values the f32 entry point must see
    let wide: Vec<f32> = bf.iter().map(|&h| f16_bf_widen(h)).collect();
    for &c in &[
        Carrier::F32,
        Carrier::F16,
        Carrier::Q8,
        Carrier::Q4,
        Carrier::Q2,
    ] {
        for &mirror in &[true, false] {
            // `pack_proj`/`pack_proj_f32` gate internally; assert here too so a failure names the
            // carrier and the source rather than unwinding out of a packer.
            let p = pack_proj(c, &[&bf], k, mirror);
            assert!(
                first_nonfinite(&p, c).is_none(),
                "carrier {} (bf16 source, mirror {mirror}) packed {:?}",
                c.name(),
                first_nonfinite(&p, c)
            );
            let q = pack_proj_f32(c, &[&wide], k, mirror);
            assert!(
                first_nonfinite(&q, c).is_none(),
                "carrier {} (f32 source, mirror {mirror}) packed {:?}",
                c.name(),
                first_nonfinite(&q, c)
            );
            // ── THE ENTRY POINT'S CONTRACT: same values in, same BYTES out. ──
            // `pack_proj_f32` is not a second packer; it is the same one reading a wider source. Fed
            // the widened bf16 it must reproduce `pack_proj` exactly, or the two sources have drifted
            // and every carrier number measured through one of them stops applying to the other.
            assert_eq!(p.words, q.words, "carrier {} words drift", c.name());
            assert_eq!(p.dm, q.dm, "carrier {} dm drift", c.name());
            assert_eq!(p.cpu, q.cpu, "carrier {} mirror drift", c.name());
            assert_eq!(p.rowq, q.rowq, "carrier {} rowq drift", c.name());
            assert_eq!(p.rowq2, q.rowq2, "carrier {} rowq2 drift", c.name());
        }
    }
    // ── the detector is not vacuous: poison one value in each float face and demand it be named ──
    let mut p = pack_proj(Carrier::Q4, &[&bf], k, true);
    p.cpu[7] = f32::NAN;
    assert_eq!(
        first_nonfinite(&p, Carrier::Q4).map(|(f, i, _)| (f, i)),
        Some(("cpu", 7)),
        "a NaN in the mirror must be named"
    );
    p.cpu[7] = 0.0;
    p.dfr[2] = 0x7c00; // f16 +inf
    assert_eq!(
        first_nonfinite(&p, Carrier::Q4).map(|(f, i, _)| (f, i)),
        Some(("dfr", 2)),
        "an Inf in the row-chart scale must be named"
    );
    let mut f = pack_proj(Carrier::F32, &[&bf], k, true);
    f.words[3] = f32::NAN.to_bits();
    assert_eq!(
        first_nonfinite(&f, Carrier::F32).map(|(fa, i, _)| (fa, i)),
        Some(("words", 3)),
        "F32's GPU face IS the weights — a NaN there must be named"
    );
}

/// bf16 half → f32, spelled out here so the test does not depend on which private helper the
/// packer happens to use.
fn f16_bf_widen(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// **F32's `words` face is the COLUMN-major layout the device gemv reads.**
///
/// `054ef9b`'s stopgap wrote it row-major. Nothing binds it today — `GpuDecode::new` refuses a model
/// whose `qkv` is not a `(words, dm)` chart, and `make_gemv`'s non-chart arm hardcodes
/// `Carrier::F16` — so no number moved. But `gemv_module`'s F32 arm
/// (`modelfold/src/simt/gemv.rs:449`) loads `W[kid·M + r]`, and a dead face in a layout no kernel
/// reads is how `[AC4-LOADER]` gets written a second time. F16 is pinned beside it as the
/// half-width twin of the same index, which is the reason to believe the F32 one.
#[test]
fn the_f32_gpu_face_is_column_major() {
    let (m, k) = (4usize, 32);
    let w32: Vec<f32> = (0..m * k).map(|i| i as f32 * 0.25 - 3.0).collect();
    let bf: Vec<u16> = w32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    let wide: Vec<f32> = bf.iter().map(|&h| f16_bf_widen(h)).collect();

    let p = pack_proj(Carrier::F32, &[&bf], k, true);
    assert_eq!(p.words.len(), m * k, "F32 packs one word per weight");
    for r in 0..m {
        for kk in 0..k {
            assert_eq!(
                f32::from_bits(p.words[kk * m + r]),
                wide[r * k + kk],
                "words[kk·m + r] must be w[r][kk] — the gemv's `W[kid·M + r]`"
            );
            assert_eq!(
                p.cpu[r * k + kk],
                wide[r * k + kk],
                "the mirror is row-major"
            );
        }
    }
    // F16 is the same index at half the width: two rows per word, low half the even row.
    let h = pack_proj(Carrier::F16, &[&bf], k, true);
    assert_eq!(h.words.len(), m * k / 2);
    for r in 0..m {
        for kk in 0..k {
            let word = h.words[kk * (m / 2) + r / 2];
            let half = (word >> ((r % 2) * 16)) as u16;
            assert_eq!(f16_to_f32(half), h.cpu[r * k + kk], "F16 word ↔ mirror");
        }
    }
}

/// **The fused Q4 row chart equals the two passes it replaces, byte for byte.**
///
/// `q4_row_chart_direct` skips the col-major `words`/`dm` intermediate that `shed_dead_faces` frees
/// anyway, emitting `rowq`/`dfr`/`lofr` straight from the source rows. That is a LAYOUT change, so
/// the only acceptable evidence is elementwise equality against the path it replaces — a correlation
/// or a bits/token reading would hide a single mis-nibbled block, and the nibble order (`j` low,
/// `j + 16` high) plus the `(v − lo)/d` unrounded code are exactly the details a rewrite drops.
///
/// Two parts and an odd row count on purpose: `qkv` packs from three tensors and `gateup` from two,
/// so the flat row index the parallel split uses is not the source's own, and `m` that is not a
/// multiple of any tile would hide behind a rounder number.
#[test]
fn q4_direct_matches_the_two_pass_chart() {
    let k = 96; // 3 blocks of 32
    let (ra, rb) = (23usize, 14usize); // 37 rows, odd, across two parts
    let a: Vec<f32> = lcg(0xA11CE, ra * k).iter().map(|v| *v as f32).collect();
    let b: Vec<f32> = lcg(0xB0B, rb * k)
        .iter()
        .map(|v| (*v as f32) * 4.0)
        .collect();
    let src = Src::F32(&[&a, &b]);
    let m = ra + rb;

    // mirror = true forces the two-pass path (the direct one is excluded for mirror packs) and
    // leaves the chart arithmetic untouched — `mirror` only ever writes `cpu`.
    let two = pack_proj_for(Carrier::Q4, src, k, true);
    let direct = q4_row_chart_direct(src, m, k);

    assert_eq!(two.m, direct.m);
    assert_eq!(two.k, direct.k);
    assert_eq!(direct.rowq.len(), m * k / 2, "rowq is 4 bits per weight");
    assert!(
        direct.words.is_empty() && direct.dm.is_empty(),
        "the intermediate is not built"
    );
    assert_eq!(two.rowq, direct.rowq, "the packed codes must be identical");
    assert_eq!(two.dfr, direct.dfr, "the f16 scales must be identical");
    assert_eq!(two.lofr, direct.lofr, "the f16 offsets must be identical");
    assert_eq!(direct.cpu_face(), declared_cpu_face(Carrier::Q4));
}

// ════════════════════════════════════════════════════════════════════════════════════════════════
// The Lloyd codebook carrier (`SERVEFOLD_CODEBOOK_BITS`): the Q32.32 rounding, kernel vs dequant
// reference, fit determinism and the L1 tie law, dispatch through `cpu_matvec`, byte accounting.
// ════════════════════════════════════════════════════════════════════════════════════════════════

// NOTE on the rounding bound: `row_dot_cb_portable`'s per-chunk integer dot is exact (`i128`),
// so the contract has two pieces — the ACTIVATION half-step `|x_j − xs_b·q_j| ≤ xs_b/2` and the
// KERNEL roundings `≤ (2 + 2·blocks)·2^-24·Σ xs_b·s_bw·|q_b|·2^-32`. The kernel tests below
// re-derive both inline against the SCALE face (the bound carries `s_bw` now); the AVX2 twin adds
// its own documented terms on top (rowdot.rs).

#[test]
fn to_q32_32_rounds_half_away_from_zero() {
    let q = |v: f32| to_q32_32(&[v])[0];
    assert_eq!(q(1.0), 1 << 32);
    assert_eq!(q(-1.0), -(1i64 << 32));
    let half = 1.0 / (1u64 << 33) as f32; // exactly half a Q32.32 quantum — THE tie
    assert_eq!(q(half), 1, "positive tie must round away from zero");
    assert_eq!(q(-half), -1, "negative tie must round away from zero");
    let three_halves = 1.5 / (1u64 << 32) as f32;
    assert_eq!(q(three_halves), 2);
    assert_eq!(q(-three_halves), -2);
    assert_eq!(
        q(0.49 / (1u64 << 32) as f32),
        0,
        "under the tie rounds to zero"
    );
}

#[test]
fn lloyd_fit_deterministic_and_nearest_tie_is_lowest_index() {
    use nous::learn::code::lloyd::nearest_index;
    let slab: Vec<f32> = lcg(7, 4096).iter().map(|&d| (d * 0.5) as f32).collect();
    let a = fit_codebook(&slab, 4, 8).unwrap();
    let b = fit_codebook(&slab, 4, 8).unwrap();
    assert_eq!(
        a.0, b.0,
        "two fits on one input must give byte-identical codebooks"
    );
    assert_eq!(
        a.1, b.1,
        "two fits on one input must give byte-identical codes"
    );

    // L1's lowest-index tie law against brute force, with duplicated words so ties really occur.
    for t in 0..200u64 {
        let draws = lcg(10_000 + t, 16);
        let mut cb: Vec<i64> = draws.iter().map(|&d| (d * 8.0) as i64 * 65536).collect();
        if t % 2 == 0 {
            cb[3] = cb[7]; // a guaranteed tie pair
        }
        let x: i64 = (lcg(20_000 + t, 1)[0] * 8.0) as i64 * 65536;
        let got = nearest_index(x, &cb).unwrap();
        let brute = (0..cb.len())
            .map(|j| (i128::abs_diff(i128::from(x), i128::from(cb[j])), j))
            .min_by_key(|&(d, j)| (d, j))
            .unwrap()
            .1;
        assert_eq!(
            got, brute,
            "nearest_index must be the ascending-scan argmin (lowest index on ties)"
        );
    }
    // the explicit equidistant tie, both orders: the LOWEST INDEX wins, whichever word it holds —
    // with `&[4, 0]` the winner is the 4, proving selection is by index and not by value
    assert_eq!(nearest_index(2, &[0, 4]).unwrap(), 0);
    assert_eq!(nearest_index(2, &[4, 0]).unwrap(), 0);
}

/// Build a SERVED codebook face the way the fit leaves it: `fit_codebook_blocks` at `bits`/
/// `block`, f16 scales, packed codes. The one face constructor every kernel/dispatch test shares.
fn cb_face(slab: &[f32], m: usize, k: usize, bits: u32, block: usize) -> Proj {
    let (cb, cbc, scales) = fit_codebook_blocks(slab, m, k, bits, 4, block, false)
        .expect("fit on a valid slab must not refuse");
    let mut p = Proj::empty();
    p.m = m;
    p.k = k;
    p.cb = cb;
    p.cbc = cbc;
    match scales {
        CbScale::F16(v) => p.cbs = v,
        CbScale::F32(v) => p.cbs32 = v,
    }
    p
}

/// Row `r`'s scales widened, its code slice, and the derived row geometry — the per-row view the
/// kernels take, shared by the tests so the slicing rules live in exactly one place.
fn cb_row_view<'a>(
    p: &'a Proj,
    r: usize,
    sbuf: &'a mut [f32],
) -> (&'a [u8], &'a [f32], u32, usize) {
    let bits = cb_bits(p.cb.len());
    let prb = cb_row_bytes(p.k, bits);
    let block = codebook_block_of(p);
    cb_scale_row(p, r, sbuf);
    (&p.cbc[r * prb..(r + 1) * prb], sbuf, bits, block)
}

#[test]
fn codebook_row_dot_matches_f32_dequant_reference() {
    let mut max_diff = 0f64;
    let mut max_bound = 0f64;
    for trial in 0..16u64 {
        let k = [96usize, 64, 70, 32][(trial % 4) as usize]; // 70 keeps a short tail block
        let nk = 16usize;
        let weights: Vec<f32> = lcg(1000 + trial, nk)
            .iter()
            .map(|&d| (d * 2.0) as f32)
            .collect();
        let cb = to_q32_32(&weights);
        let codes: Vec<u8> = lcg(2000 + trial, k)
            .iter()
            .map(|&d| (((d + 1.0) * 0.5) * nk as f64).floor() as u8)
            .collect();
        let xf: Vec<f32> = lcg(3000 + trial, k)
            .iter()
            .map(|&d| (d * 3.0) as f32)
            .collect();
        let (xq, xs) = quantize_act_cb(&xf);
        // the scale face: block 32, every block its own absmax-style scale (varied so the bw
        // indexing is actually exercised), widened to f32 the way the kernel reads it
        let block = 32usize;
        let blocks = k.div_ceil(block);
        let s: Vec<f32> = (0..blocks)
            .map(|b| (1.0 + lcg(4000 + trial, blocks)[b].abs()) as f32)
            .collect();
        let packed = cb_pack_row(&codes, cb_bits(cb.len()));

        let got = row_dot_cb_portable(&cb, &packed, cb_bits(cb.len()), &s, block, &xq, &xs, k);
        // the f64 dequant reference over the ORIGINAL f32 activations, through the SERVED
        // per-weight value `cb[code]·2^-32·s[bw]`
        let reference: f64 = codes
            .iter()
            .enumerate()
            .map(|(j, &c)| {
                (cb[usize::from(c)] as f64 / 4294967296.0)
                    * f64::from(s[j / block])
                    * f64::from(xf[j])
            })
            .sum();
        // the bound, updated for the scale face: the activation term carries `s[j/block]`, the
        // kernel term folds each chunk's exact integer dot through `s[bw]`
        let act = 0.5
            * codes
                .iter()
                .enumerate()
                .map(|(j, &c)| {
                    (cb[usize::from(c)] as f64 / 4294967296.0).abs()
                        * f64::from(s[j / block])
                        * f64::from(xs[j / 32])
                })
                .sum::<f64>();
        let mut qsum = 0f64;
        for (b, cblk) in codes.chunks(32).enumerate() {
            let mut q = 0i128;
            for (j, &c) in cblk.iter().enumerate() {
                q += i128::from(cb[usize::from(c)]) * i128::from(xq[b * 32 + j]);
            }
            qsum += f64::from(xs[b]) * f64::from(s[b]) * (q as f64).abs() / 4294967296.0;
        }
        let bound = act + (2.0 + 2.0 * blocks as f64) * 2f64.powi(-24) * qsum;
        let diff = (f64::from(got) - reference).abs();
        assert!(
            diff <= bound * (1.0 + 1e-12),
            "trial {trial}: |kernel − dequant ref| = {diff:.3e} exceeds the contract bound {bound:.3e}"
        );
        max_diff = max_diff.max(diff);
        max_bound = max_bound.max(bound);
    }
    println!(
        "codebook row dot vs f64 dequant reference: max |Δ| = {max_diff:.3e}, contract bound ≤ {max_bound:.3e}"
    );
}

#[test]
fn cpu_matvec_codebook_face_matches_reference_matvec() {
    let (m, k) = (8usize, 128usize);
    let slab: Vec<f32> = lcg(31, m * k).iter().map(|&d| (d * 0.3) as f32).collect();
    let p = cb_face(&slab, m, k, 4, 64);
    assert_eq!(
        p.cpu_face(),
        "codebook",
        "dispatch must name the codebook arm"
    );

    let x: Vec<f64> = lcg(32, k);
    let out = cpu_matvec_f32_forced(&p, &x, false);
    let out_portable = cpu_matvec_f32_forced(&p, &x, true);
    // the two switches are NOT bit-identical any more: the AVX2 twin reads the codebook through
    // the f32 LUT and accumulates in lanes (contract in rowdot.rs), the portable one keeps the
    // exact per-chunk integer dot. Both must sit inside the stated per-row bound; print the
    // measured spread so the bound stays honest.
    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let (xq, xs) = quantize_act_cb(&xf);
    let mut max_switch = 0f64;
    let mut max_diff = 0f64;
    let mut max_bound = 0f64;
    let mut sbuf = vec![0f32; k / 64];
    for r in 0..m {
        let (codes, s, _bits, block) = cb_row_view(&p, r, &mut sbuf);
        // f64 dequant reference for this row
        let reference: f64 = (0..k)
            .map(|kk| {
                (p.cb[usize::from(cb_code_at(codes, kk, 4, k))] as f64 / 4294967296.0)
                    * f64::from(s[kk / block])
                    * x[kk]
            })
            .sum();
        // the two contract terms (activation half-step, kernel rounding of the exact dot)
        let act = 0.5
            * (0..k)
                .map(|kk| {
                    (p.cb[usize::from(cb_code_at(codes, kk, 4, k))] as f64 / 4294967296.0).abs()
                        * f64::from(s[kk / block])
                        * f64::from(xs[kk / 32])
                })
                .sum::<f64>();
        let mut mag = 0f64;
        let mut qsum = 0f64;
        for b in 0..k / 32 {
            let mut q = 0i128;
            for j in 0..32 {
                let c = usize::from(cb_code_at(codes, b * 32 + j, 4, k));
                q += i128::from(p.cb[c]) * i128::from(xq[b * 32 + j]);
                mag += (p.cb[c] as f64 / 4294967296.0).abs()
                    * f64::from(s[b * 32 / block])
                    * f64::from(xq[b * 32 + j]).abs()
                    / 127.0;
            }
            qsum +=
                f64::from(xs[b]) * f64::from(s[b * 32 / block]) * (q as f64).abs() / 4294967296.0;
        }
        let kernel = (2.0 + 2.0 * (k / 32) as f64) * 2f64.powi(-24) * qsum;
        // the AVX2 twin adds its f32 LUT + lane-accumulation contract on top (rowdot.rs): ≤ 40
        // roundings of ≤ 2^-24 relative against the dot magnitude `mag`
        let bound = act + kernel + 40.0 * 2f64.powi(-24) * mag;
        let diff = (f64::from(out[r]) - reference).abs();
        assert!(
            diff <= bound * (1.0 + 1e-12),
            "row {r}: |out − ref| = {diff:.3e} exceeds the contract bound {bound:.3e}"
        );
        let sw = (f64::from(out[r]) - f64::from(out_portable[r])).abs();
        assert!(
            sw <= bound * (1.0 + 1e-12),
            "row {r}: |avx2 − portable| = {sw:.3e} exceeds the combined contract bound {bound:.3e}"
        );
        max_diff = max_diff.max(diff);
        max_bound = max_bound.max(bound);
        max_switch = max_switch.max(sw);
    }
    println!(
        "codebook cpu_matvec: fit relative reconstruction error = {:.3e} ({:.3}%), served = {:.4} bpw",
        codebook_rel_error(&p, &slab),
        100.0 * codebook_rel_error(&p, &slab),
        served_bpw(&p)
    );
    println!(
        "codebook cpu_matvec vs f64 reference: max |Δ| = {max_diff:.3e}, contract bound ≤ {max_bound:.3e}; max |avx2 − portable| = {max_switch:.3e}"
    );
}

#[test]
fn codebook_faces_are_accounted_exactly() {
    // the identity: every scale arm named exactly once, served_bytes == face_bytes on the face
    let (m, k) = (4usize, 64usize);
    let mut p = Proj::empty();
    let before: usize = p.face_bytes().iter().map(|(_, b)| *b).sum();
    p.m = m;
    p.k = k;
    p.cb = vec![1i64; 16];
    p.cbc = vec![0u8; m * k / 2]; // 4-bit codes, packed two per byte
    p.cbs = vec![0u16; m * 2]; // block 32 → 2 blocks per 64-wide row
    let face = 8 * p.cb.len() + p.cbc.len() + p.cbs.len() * 2;
    let after: usize = p.face_bytes().iter().map(|(_, b)| *b).sum();
    assert_eq!(
        after - before,
        face,
        "face_bytes must grow by exactly 8·cb.len() + cbc.len() + 2·cbs.len()"
    );
    assert_eq!(
        p.served_bytes(),
        face,
        "served_bytes must grow by exactly the same face"
    );
    let fb = p.face_bytes();
    assert!(
        fb.iter().any(|&(n, b)| n == "cb" && b == 8 * 16),
        "cb must be named once with its own bytes"
    );
    assert!(
        fb.iter().any(|&(n, b)| n == "cbc" && b == m * k / 2),
        "cbc must be named once with its own bytes"
    );
    assert!(
        fb.iter().any(|&(n, b)| n == "cbs" && b == m * 4),
        "cbs must be named once with its own bytes"
    );
    // the f32 scale arm accounts identically when it is the filled one
    let mut q = Proj::empty();
    q.m = m;
    q.k = k;
    q.cb = vec![1i64; 16];
    q.cbc = vec![0u8; m * k / 2];
    q.cbs32 = vec![0f32; m * 2];
    let face32 = 8 * q.cb.len() + q.cbc.len() + q.cbs32.len() * 4;
    assert_eq!(
        q.served_bytes(),
        face32,
        "the f32 arm must account at 4 B/scale"
    );
    assert_eq!(
        q.face_bytes().iter().map(|(_, b)| *b).sum::<usize>(),
        face32
    );
    // the codebook arm outranks the row charts in the byte accounting and in the dispatch name —
    // a state the fit never leaves behind, but the priority is the contract, so pin it
    let mut r = Proj::empty();
    r.cb = vec![0i64; 4];
    r.cbc = vec![0u8; 8];
    r.rowq = vec![0u8; 100];
    assert_eq!(r.served_bytes(), 8 * 4 + 8);
    assert_eq!(r.cpu_face(), "codebook");
    // release_cpu_mirrors names them: here it frees exactly the codebook face's bytes
    let freed = p.release_cpu_mirrors();
    assert_eq!(freed, face);
    assert!(p.cb.is_empty() && p.cbc.is_empty() && p.cbs.is_empty());
    let freed32 = q.release_cpu_mirrors();
    assert_eq!(freed32, face32);
    assert!(q.cbs32.is_empty());
}

/// **The served bits-per-weight contract**: on the codebook face, `served_bytes·8 / (m·k)` must
/// read `bits + 16/block` (f16 scales) or `bits + 32/block` (f32 scales) within rounding — the
/// codebook's own `2^bits` words are the only slack, and at realistic projection sizes that is
/// thousandths of a bit. Verified at both measured widths and both scale arms, at the block sizes
/// the dial accepts.
#[test]
fn codebook_served_bpw_reads_bits_plus_scale_overhead() {
    let (m, k) = (2048usize, 1024usize); // a gate_proj-shaped real projection
    let prb = |bits: u32| cb_row_bytes(k, bits);
    let blocks = |block: usize| k / block;
    for &bits in &[4u32, 6] {
        for &block in &[32usize, 64, 128, 256] {
            let mut p = Proj::empty();
            p.m = m;
            p.k = k;
            p.cb = vec![0i64; 1usize << bits];
            p.cbc = vec![0u8; m * prb(bits)];
            p.cbs = vec![0u16; m * blocks(block)];
            let want = f64::from(bits) + 16.0 / block as f64;
            let got = served_bpw(&p);
            assert!(
                (got - want).abs() < 0.01,
                "{bits}-bit f16 face at block {block}: served {got:.4} bpw, contract {want:.4}"
            );
            let mut q = p.clone();
            q.cbs = Vec::new();
            q.cbs32 = vec![0f32; m * blocks(block)];
            let want32 = f64::from(bits) + 32.0 / block as f64;
            let got32 = served_bpw(&q);
            assert!(
                (got32 - want32).abs() < 0.01,
                "{bits}-bit f32 face at block {block}: served {got32:.4} bpw, contract {want32:.4}"
            );
        }
    }
}

/// **The pack/unpack round trip** — every width the dial accepts: `cb_pack_row` then
/// `cb_code_at` must return the original code for every position, the row occupies exactly
/// `cb_row_bytes(k, bits)` bytes, and the nibble/6-bit byte offsets are the documented ones
/// (code 1 in the HIGH nibble of byte 0; 6-bit code 1 in byte 0 bits 6..8 + byte 1 bits 0..4).
#[test]
fn codebook_pack_round_trip_all_widths() {
    for bits in 2u32..=8 {
        for k in [31usize, 32, 33, 96, 1024] {
            let codes: Vec<u8> = lcg(7000 + u64::from(bits) * 100 + k as u64, k)
                .iter()
                .map(|&d| {
                    (((d + 1.0) * 0.5) * f64::from(1u32 << bits))
                        .floor()
                        .min(f64::from((1u32 << bits).saturating_sub(1))) as u8
                })
                .collect();
            let packed = cb_pack_row(&codes, bits);
            assert_eq!(
                packed.len(),
                cb_row_bytes(k, bits),
                "{bits}-bit row of {k} codes must fill exactly cb_row_bytes"
            );
            for (j, &c) in codes.iter().enumerate() {
                assert_eq!(
                    cb_code_at(&packed, j, bits, k),
                    c,
                    "{bits}-bit code {j} of a {k}-wide row changed through the round trip"
                );
            }
        }
    }
    // the layout pins themselves: 4-bit nibble order, and 6-bit little-endian bit order
    assert_eq!(cb_pack_row(&[1, 2], 4), vec![0x21]);
    assert_eq!(cb_code_at(&[0x21], 0, 4, 2), 1);
    assert_eq!(cb_code_at(&[0x21], 1, 4, 2), 2);
    // codes 0..4 through the little-endian bit fills: byte0 = 0x40 (code 1's low 2 bits on top),
    // byte1 = 0x20 (code 2's low 4 on top), byte2 = 0x0C (code 3 in the top 6)
    let p6 = cb_pack_row(&[0, 1, 2, 3], 6);
    assert_eq!(p6.len(), 3);
    assert_eq!(p6, vec![0x40, 0x20, 0x0C]);
    assert_eq!(cb_code_at(&p6, 1, 6, 4), 1);
    assert_eq!(cb_code_at(&p6, 3, 6, 4), 3);
    // unpacked widths: one byte per code, identity both ways
    assert_eq!(cb_pack_row(&[7, 200], 8), vec![7, 200]);
}

/// **The face is OFF by default**: with `SERVEFOLD_CODEBOOK_BITS` unset in the process,
/// `pack_proj_codebook` IS `pack_proj` bit for bit — no fit, no scale streams, no accounting
/// change. (The dial is a `LazyLock`, so this pins the test process's own environment: no other
/// test in this binary may set the var.)
#[test]
fn codebook_face_off_by_default_is_pack_proj() {
    assert!(
        codebook_dial().is_none(),
        "SERVEFOLD_CODEBOOK_BITS is set in the test process; the off-by-default pin cannot bind"
    );
    let t: Vec<u16> = lcg(11, 8 * 64)
        .iter()
        .map(|&d| f32_to_bf16((d * 0.5) as f32))
        .collect();
    let a = pack_proj(Carrier::Q4, &[&t], 64, true);
    let b = pack_proj_codebook(Carrier::Q4, &[&t], 64, true);
    assert_eq!(a.cb, b.cb, "no fit must run with the dial unset");
    assert_eq!(a.cbc, b.cbc, "no fit must run with the dial unset");
    assert!(
        b.cbs.is_empty() && b.cbs32.is_empty(),
        "no scales must appear"
    );
    assert_eq!(a.words, b.words);
    assert_eq!(a.rowq, b.rowq);
    assert_eq!(a.dfr, b.dfr);
    assert_eq!(a.lofr, b.lofr);
    assert_eq!(a.cpu, b.cpu, "the packed faces must be bit-identical");
    assert_eq!(a.served_bytes(), b.served_bytes());
    assert_eq!(a.cpu_face(), b.cpu_face());
}

/// **`SERVEFOLD_CODEBOOK_BLOCK`'s parse** — the accepted set is exactly {32, 64, 128, 256}, the
/// default 128, anything else refused before a fit can run on it.
#[test]
fn codebook_block_dial_accepts_exactly_the_documented_set() {
    use std::ffi::OsStr;
    assert_eq!(parse_codebook_block(None), 128);
    for &ok in &[32usize, 64, 128, 256] {
        assert_eq!(parse_codebook_block(Some(OsStr::new(&ok.to_string()))), ok);
    }
    for bad in ["16", "0", "48", "512", "abc", "-32"] {
        let r = std::panic::catch_unwind(|| parse_codebook_block(Some(OsStr::new(bad))));
        assert!(r.is_err(), "SERVEFOLD_CODEBOOK_BLOCK={bad} must be refused");
    }
}

/// **The two scale arms agree on what they serve** — the f16 arm's error against its slab sits
/// within the f16 scale rounding of the f32 arm's error (measured here on a fit, not asserted
/// bit-equality: the arms quantize the scale differently by design). This is the measurement that
/// picks the default arm; it stays in the suite so the gap cannot drift silently.
#[test]
fn codebook_scale_arms_f16_tracks_f32_within_f16_rounding() {
    let (m, k) = (4usize, 128usize);
    let slab: Vec<f32> = lcg(41, m * k).iter().map(|&d| (d * 2.5) as f32).collect();
    let bits = 4u32;
    let block = 64usize;
    let (_, cbc, scales) = fit_codebook_blocks(&slab, m, k, bits, 8, block, false).unwrap();
    let (cb, cbc32, scales32) = fit_codebook_blocks(&slab, m, k, bits, 8, block, true).unwrap();
    // NOTE: two fits, and lloyd's assignment is deterministic per input — but the inputs differ
    // by the scale rounding, so compare ARMS on their own fits, not the codes against each other.
    let mut f16p = Proj::empty();
    f16p.m = m;
    f16p.k = k;
    f16p.cb = cb.clone();
    f16p.cbc = cbc;
    f16p.cbs = match &scales {
        CbScale::F16(v) => v.clone(),
        CbScale::F32(_) => unreachable!("narrow fit returned the f32 arm"),
    };
    let mut f32p = Proj::empty();
    f32p.m = m;
    f32p.k = k;
    f32p.cb = cb;
    f32p.cbc = cbc32;
    f32p.cbs32 = match scales32 {
        CbScale::F32(v) => v,
        CbScale::F16(_) => unreachable!("wide fit returned the f16 arm"),
    };
    let e16 = codebook_rel_error(&f16p, &slab);
    let e32 = codebook_rel_error(&f32p, &slab);
    println!(
        "scale arms on an 8x128 fit: f16 rel err {:.4}% · f32 rel err {:.4}% · gap {:.4} pp",
        100.0 * e16,
        100.0 * e32,
        100.0 * (e16 - e32).abs()
    );
    // f16 rounds the scale by ≤ 2^-12 relative; the error gap must stay inside the scale rounding
    // it induces (5× slack for the code assignment moving with it)
    assert!(
        (e16 - e32).abs() <= 5.0 * (1f64 / 4096.0),
        "f16 scale arm drifted {e16} vs f32 {e32} — the arm choice needs re-measuring"
    );
}

/// **The kernel margin, measured** — one fitted 2048×1024 face, 256 activations, both kernels
/// over identical rows: ns per row-dot and the MB/s the codes stream. This is the number item 5
/// keeps or drops the AVX2 twin on; the end-to-end tok/s corroborates it in the slice report.
#[test]
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
fn row_dot_cb_avx2_faster_than_portable_by_margin() {
    let (m, k) = (512usize, 1024usize);
    let slab: Vec<f32> = lcg(91, m * k).iter().map(|&d| (d * 0.4) as f32).collect();
    let p = cb_face(&slab, m, k, 4, 128);
    let xf: Vec<f32> = lcg(92, k).iter().map(|&d| (d * 2.0) as f32).collect();
    let (xq, xs) = quantize_act_cb(&xf);
    let bits = cb_bits(p.cb.len());
    let prb = cb_row_bytes(k, bits);
    let block = codebook_block_of(&p);
    let blocks = k_blocks(k, block);
    let mut sbuf = vec![0f32; blocks];
    let rows: Vec<usize> = (0..256).map(|i| (i * 2) % m).collect();
    // warm both paths once (page in, branch predictors), then time the same row set
    let mut time = |portable: bool| -> f64 {
        let t0 = std::time::Instant::now();
        let mut sink = 0f32;
        for _ in 0..3 {
            for &r in &rows {
                cb_scale_row(&p, r, &mut sbuf);
                let codes = &p.cbc[r * prb..(r + 1) * prb];
                sink += row_dot_cb(&p.cb, codes, bits, &sbuf, block, &xq, &xs, k, portable);
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(sink);
        dt / (3 * rows.len()) as f64 * 1e9 // ns per row dot
    };
    let t_avx = time(false);
    let t_port = time(true);
    let bytes_per_row = prb as f64 + blocks as f64 * 2.0;
    println!(
        "codebook row dot: avx2 {t_avx:.0} ns/row · portable {t_port:.0} ns/row · speedup {:.2}x · codes stream {:.2} GB/s (avx2)",
        t_port / t_avx,
        bytes_per_row / t_avx // ns → GB/s directly: bytes / ns = GB/s
    );
    assert!(
        t_avx < t_port * 0.8,
        "the AVX2 twin must hold a ≥1.25x kernel margin to stay (avx2 {t_avx:.0} ns vs portable {t_port:.0} ns)"
    );
}

#[test]
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
fn row_dot_cb_avx2_within_bound_of_portable() {
    let mut max_sw = 0f64;
    let mut max_bound = 0f64;
    for trial in 0..6u64 {
        let k = [256usize, 128, 96][(trial % 3) as usize]; // 96 keeps a tail chunk of 32
        let m = 4usize;
        let slab: Vec<f32> = lcg(5000 + trial, m * k)
            .iter()
            .map(|&d| (d * 2.0) as f32)
            .collect();
        let p = cb_face(&slab, m, k, 4, 128);
        let xf: Vec<f32> = lcg(6000 + trial, k)
            .iter()
            .map(|&d| (d * 3.0) as f32)
            .collect();
        let (xq, xs) = quantize_act_cb(&xf);
        let mut sbuf = vec![0f32; k.div_ceil(codebook_block_of(&p))];
        let (codes, s, bits, block) = cb_row_view(&p, trial as usize % m, &mut sbuf);
        let port = row_dot_cb_portable(&p.cb, codes, bits, s, block, &xq, &xs, k);
        // SAFETY: avx2 is a compile-time target feature here; the slices are the row windows this
        // test just sized against `k`.
        let avx = unsafe { row_dot_cb_avx2(&p.cb, codes, s, block, &xq, &xs, k) };
        // combined contract bound: portable's two terms + the AVX2 f32 terms, all against the row
        // magnitude — deliberately loose in the cancellation case, exact in shape (rowdot.rs)
        let mut mag = 0f64;
        for j in 0..k {
            let c = usize::from(cb_code_at(codes, j, 4, k));
            mag += (p.cb[c] as f64 / 4294967296.0).abs()
                * f64::from(s[j / block])
                * f64::from(xf[j]).abs();
        }
        let bound = 48.0 * 2f64.powi(-24) * mag.max(1e-30);
        let sw = (f64::from(avx) - f64::from(port)).abs();
        assert!(
            sw <= bound * (1.0 + 1e-12),
            "trial {trial}: |avx2 − portable| = {sw:.3e} exceeds the stated bound {bound:.3e}"
        );
        max_sw = max_sw.max(sw);
        max_bound = max_bound.max(bound);
    }
    println!("codebook avx2 vs portable: max |Δ| = {max_sw:.3e}, stated bound ≤ {max_bound:.3e}");
}

/// **The NATIVE face serves the file's own bytes on every family, within the activation
/// quantization bound of the f64 dequant reference.** The row bytes are real family blocks
/// (the scale fields overwritten finite, the code bytes arbitrary — the pack only validates
/// geometry), so the reference dot is exact in f64 and the native kernel's only error is the
/// activation plan's: per lane `|w_j|·S_b/2`, plus the Q32.32 finisher grain. All three CPU
/// routes run it: the sequential matvec (AVX2 and forced-portable) and the rows-subset.
#[test]
fn native_faces_serve_within_the_activation_bound_per_family() {
    use crate::serve::gguf::{
        block_geom, dequant_raw, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
    };
    use nous::engine::chart_native::build_act_plan;

    let mut st = 0x9E37_79B9_7F4A_7C15u64;
    let mut byte = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 24) as u8
    };
    // Q4_K is NOT here: its file bytes serve through the q4k passthrough chart (rowq), not
    // the native face — the native families are the ones finer than the chart passthrough.
    for (ty, blocks) in [
        (GGML_TYPE_Q8_0, 4usize),
        (GGML_TYPE_Q5_K, 4),
        (GGML_TYPE_Q6_K, 4),
    ] {
        let (qk, bb) = block_geom(ty).expect("a served family has geometry");
        let k = qk * blocks;
        let mut raw = vec![0u8; blocks * bb];
        for b in raw.iter_mut() {
            *b = byte();
        }
        // the scale fields, finite: the families' d/dmin f16 halves (and Q6_K's i8 scales)
        let d16 = 0x3400u16.to_le_bytes(); // 0.25
        let dmin16 = 0x0800u16.to_le_bytes(); // 2^-9
        match ty {
            GGML_TYPE_Q8_0 => raw[0..2].copy_from_slice(&d16),
            GGML_TYPE_Q4_K | GGML_TYPE_Q5_K => {
                raw[0..2].copy_from_slice(&d16);
                raw[2..4].copy_from_slice(&dmin16);
                for b in &mut raw[4..16] {
                    *b = 0x88;
                }
            }
            GGML_TYPE_Q6_K => {
                for b in &mut raw[192..208] {
                    *b = 0x11;
                }
                raw[208..210].copy_from_slice(&d16);
            }
            _ => unreachable!("the four served families only"),
        }
        let p = crate::serve::model::quant::native_face_proj(
            "native-row",
            ty,
            raw.clone(),
            1,
            k,
            false,
            &[],
        )
        .expect("the packed face");
        let x: Vec<f64> = (0..k).map(|j| ((j * 7 % 32) as f64 - 15.5) / 4.0).collect();
        let plan = build_act_plan(&x).expect("bounded activations quantize");
        let kernel = cpu_matvec_f32_with(&p, &x, false);
        let portable = cpu_matvec_f32_with(&p, &x, true);
        let sub = cpu_matvec_f32_rows_with(&p, &x, &[0], false);
        let row = dequant_raw("native-row", ty, &raw, k).expect("the same bytes dequantize");
        let mut bound = 0f64;
        for (j, &d) in row.iter().enumerate() {
            let s = plan.act_scales[j / 32] as f64 / 4_294_967_296.0;
            bound += f64::from(d.abs()) * s / 2.0;
        }
        bound += (bound + 1.0) * 2f64.powi(-32) + 1e-6;
        let ref_dot: f64 = row.iter().zip(&x).map(|(&d, &v)| d as f64 * v).sum();
        for (tag, got) in [
            ("kernel", kernel[0] as f64),
            ("portable", portable[0] as f64),
            ("subset", sub[0] as f64),
        ] {
            assert!(
                (got - ref_dot).abs() <= bound,
                "family {ty} {tag}: {got} vs the f64 reference {ref_dot} (bound {bound})"
            );
        }
    }
}

/// **AN IQ4_XS / IQ4_NL ROW THROUGH THE LOOP IS THE CARRIER ROW DOT** (Orca item 710). The owner
/// law: the stored block is the carrier, no dequantizing step on the serving path - so the host
/// expert loop serves the IQ4 tensors through the nous iq4 carrier's row dot, as stored. A native
/// face of one row of real-shaped blocks (the f16 scale overwritten finite, the code bytes
/// arbitrary), served by the three CPU routes the loop runs, equals
/// `nous::engine::iq4_carrier::iq4_rows` on the same bytes and the same Q32.32 activation bit for
/// bit (both finish in Q32.32), and sits within the activation quantization bound of the f64
/// reference over the test build's oracle dequant - the decoder a serving build does not carry.
#[test]
fn an_iq4_row_through_the_loop_is_the_carrier_row_dot() {
    use crate::serve::gguf::{block_geom, dequant_raw, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS};
    use nous::engine::chart_native::build_act_plan;
    use nous::engine::iq4_carrier::{iq4_rows, Q8Activation};

    let mut st = 0x9E37_79B9_7F4A_7C15u64;
    let mut byte = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 24) as u8
    };
    for ty in [GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL] {
        let (qk, bb) = block_geom(ty).expect("the iq4 carrier's types have geometry");
        let blocks = 4usize;
        let k = qk * blocks;
        let mut raw = vec![0u8; blocks * bb];
        for b in raw.iter_mut() {
            *b = byte();
        }
        // the f16 block scale at the head of every block, finite: 0.25
        let d16 = 0x3400u16.to_le_bytes();
        for blk in raw.chunks_exact_mut(bb) {
            blk[0..2].copy_from_slice(&d16);
        }
        let p = crate::serve::model::quant::native_face_proj(
            "iq4-row",
            ty,
            raw.clone(),
            1,
            k,
            false,
            &[],
        )
        .expect("the packed iq4 face");
        assert_eq!(p.rown_ty, ty);
        let x: Vec<f64> = (0..k).map(|j| ((j * 7 % 32) as f64 - 15.5) / 4.0).collect();
        let kernel = cpu_matvec_f32_with(&p, &x, false);
        let portable = cpu_matvec_f32_with(&p, &x, true);
        let sub = cpu_matvec_f32_rows_with(&p, &x, &[0], false);
        // the carrier's public row dot on the same bytes and the same Q32.32 activation (the
        // pre-shift is t = 0 at these magnitudes, so the vector is the plan's)
        let xi: Vec<i64> = x
            .iter()
            .map(|&v| (v * 4_294_967_296.0).round() as i64)
            .collect();
        let act = Q8Activation::quantize(&xi).expect("bounded activations quantize");
        let carrier = iq4_rows(ty, &raw, 1, k, &act).expect("the carrier serves its own type");
        // the carrier returns the dot in Q32.32: the one division
        let want = (f64::from(carrier[0]) / 4_294_967_296.0) as f32;
        for (tag, got) in [
            ("kernel", kernel[0]),
            ("portable", portable[0]),
            ("subset", sub[0]),
        ] {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "type {ty} {tag}: the loop must BE the carrier row dot ({got} vs {want})"
            );
        }
        // and within the activation quantization bound of the f64 reference over the oracle
        let plan = build_act_plan(&x).expect("bounded activations quantize");
        let row =
            dequant_raw("iq4-row", ty, &raw, k).expect("the same bytes dequantize under cfg(test)");
        let mut bound = 0f64;
        for (j, &d) in row.iter().enumerate() {
            let s = plan.act_scales[j / 32] as f64 / 4_294_967_296.0;
            bound += f64::from(d.abs()) * s / 2.0;
        }
        bound += (bound + 1.0) * 2f64.powi(-32) + 1e-6;
        let ref_dot: f64 = row.iter().zip(&x).map(|(&d, &v)| d as f64 * v).sum();
        assert!(
            (kernel[0] as f64 - ref_dot).abs() <= bound,
            "type {ty}: {} vs the f64 reference {ref_dot} (bound {bound})",
            kernel[0]
        );
    }
}

// ── the real-file native exactness probe (peewee/native-exactness) ──────────────────────────────

/// The row's weights as the exact Q32.32 integers its bytes denote — the spec the f32
/// dequantizer rounds: `w = d·q` for `Q8_0`, `w = d·sc·q − dmin·mn` for `Q4_K`/`Q5_K` (the
/// nibble/`qh`-bit lane order of ggml's dequantizers), `w = d·sc·(q − 32)` for `Q6_K`. Every
/// product here is exact: a finite `f16` scale times 2^32 is an integer (11-bit mantissa,
/// exponent ≥ −24), so the fixed-point weight is recovered without rounding.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "the reference is integer arithmetic by construction: code bytes wrap into i8 by \
              the family spec, and the f16→Q32.32 fixed conversion is exact"
)]
fn native_exactness_row_weights_i64(ty: u32, row: &[u8], k: usize) -> Vec<i64> {
    use nous::format::quant::f16_to_f32;

    let fixed = |at: usize| -> i64 {
        (f64::from(f16_to_f32(u16::from_le_bytes([row[at], row[at + 1]]))) * 4_294_967_296.0) as i64
    };
    let mut w = vec![0i64; k];
    match ty {
        crate::serve::gguf::GGML_TYPE_Q8_0 => {
            for (b, wb) in w.chunks_exact_mut(32).enumerate() {
                let d = fixed(b * 34);
                for (l, out) in wb.iter_mut().enumerate() {
                    *out = d * i64::from(row[b * 34 + 2 + l] as i8);
                }
            }
        }
        crate::serve::gguf::GGML_TYPE_Q4_K => {
            for (b, wb) in w.chunks_exact_mut(256).enumerate() {
                let at = b * 144;
                let (d, dmin) = (fixed(at), fixed(at + 2));
                let sc: &[u8; 12] = row[at + 4..at + 16].try_into().expect("12 scale bytes");
                for g in 0..8 {
                    let (s, m) = crate::serve::gguf::q4k_scale_min(sc, g);
                    let qs = &row[at + 16 + 32 * (g / 2)..at + 16 + 32 * (g / 2) + 32];
                    for (l, out) in wb[32 * g..32 * g + 32].iter_mut().enumerate() {
                        let q = i64::from(if g % 2 == 0 { qs[l] & 0xF } else { qs[l] >> 4 });
                        *out = d * i64::from(s) * q - dmin * i64::from(m);
                    }
                }
            }
        }
        crate::serve::gguf::GGML_TYPE_Q5_K => {
            for (b, wb) in w.chunks_exact_mut(256).enumerate() {
                let at = b * 176;
                let (d, dmin) = (fixed(at), fixed(at + 2));
                let sc: &[u8; 12] = row[at + 4..at + 16].try_into().expect("12 scale bytes");
                let qh = &row[at + 16..at + 48];
                let ql = &row[at + 48..at + 176];
                for pair in 0..4usize {
                    let (s, m) = crate::serve::gguf::q4k_scale_min(sc, 2 * pair);
                    let (sh, mh) = crate::serve::gguf::q4k_scale_min(sc, 2 * pair + 1);
                    let (ulo, uhi) = (1u8 << (2 * pair), 2u8 << (2 * pair));
                    for l in 0..32usize {
                        let qlo =
                            i64::from(ql[32 * pair + l] & 0xF) + i64::from(qh[l] & ulo != 0) * 16;
                        let qhi =
                            i64::from(ql[32 * pair + l] >> 4) + i64::from(qh[l] & uhi != 0) * 16;
                        wb[64 * pair + l] = d * i64::from(s) * qlo - dmin * i64::from(m);
                        wb[64 * pair + 32 + l] = d * i64::from(sh) * qhi - dmin * i64::from(mh);
                    }
                }
            }
        }
        crate::serve::gguf::GGML_TYPE_Q6_K => {
            for (b, wb) in w.chunks_exact_mut(256).enumerate() {
                let at = b * 210;
                let d = fixed(at + 208);
                let ql = &row[at..at + 128];
                let qh = &row[at + 128..at + 192];
                let sc = &row[at + 192..at + 208];
                for n in 0..2usize {
                    for l in 0..32usize {
                        let is = l / 16;
                        let q = [
                            (i64::from(ql[64 * n + l] & 0xF)
                                | (i64::from(qh[32 * n + l] & 3) << 4))
                                - 32,
                            (i64::from(ql[64 * n + 32 + l] & 0xF)
                                | (i64::from((qh[32 * n + l] >> 2) & 3) << 4))
                                - 32,
                            (i64::from(ql[64 * n + l] >> 4)
                                | (i64::from((qh[32 * n + l] >> 4) & 3) << 4))
                                - 32,
                            (i64::from(ql[64 * n + 32 + l] >> 4)
                                | (i64::from((qh[32 * n + l] >> 6) & 3) << 4))
                                - 32,
                        ];
                        for (o, &qv) in q.iter().enumerate() {
                            let s = i64::from(sc[8 * n + is + 2 * o] as i8);
                            wb[128 * n + 32 * o + l] = d * s * qv;
                        }
                    }
                }
            }
        }
        other => panic!("family {other} has no exact reference in this probe"),
    }
    w
}

/// The GGUF the exactness probe reads rows from: the box's serving file, both splits opened by
/// [`Gguf::open`] (every tensor probed here lives in part 1). `PEWEE_QWEN4_GGUF` overrides; on a
/// host without the file the test prints and returns, it never fails a suite that has no model.
fn native_exactness_model_path() -> Option<String> {
    if let Some(p) = std::env::var_os("PEWEE_QWEN4_GGUF") {
        return Some(p.to_string_lossy().into_owned());
    }
    let p =
        "/home/ctown-admin/factory/peewee-models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    std::path::Path::new(p).is_file().then(|| p.to_string())
}

/// A tapped activation fixture widened to f64: little-endian f32, one lane per 4 bytes.
#[allow(
    clippy::cast_precision_loss,
    reason = "f32 → f64 is exact; the taps arrive as f32, the plan consumes f64"
)]
fn tapped_activation(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(4)
        .map(|c| f64::from(f32::from_le_bytes(c.try_into().expect("a 4-byte f32 lane"))))
        .collect()
}

/// The tap tiled or truncated to a projection's row width: the 8192-lane hc-concat rows tile
/// the 2048-lane states ×4, the 512-lane down rows take the prefix.
fn fit_tap(v: &[f64], n: usize) -> Vec<f64> {
    (0..n).map(|j| v[j % v.len()]).collect()
}

/// **THE NATIVE ROWS ARE EXACT FOR THE ACTIVATION THEY ARE GIVEN, on the file's own bytes.**
///
/// Sixty-four real rows from each served family — the Q8_0 attention-side
/// `blk.0.hc_attn_down_inject`, the Q4_K `blk.0.ffn_gate_exps` slab, the Q5_K
/// `blk.0.ffn_down_exps` slab and the Q6_K `output` head — are read straight out of the GGUF
/// pair ([`Gguf::raw_range`], no model load) and dotted with the activations the head's
/// `PEWEE_TAP_DIR` facility recorded on 2026-12-07 (`testdata/native_exactness_tap_*.f32`: the
/// hc-concat residual `t0_l0_res_ffn`, the ffn-mixed state `t0_l0_fmixed`, the head input
/// `t0_head`; tiled/truncated to each row width). Three activations per family, and per row ×
/// activation four numbers:
///
/// * **(a)** the facade's native dot — [`build_act_plan`] on the activation, [`row_dot_plan`]
///   on the row's file bytes, the Q32.32 quotient `(acc + 2^31) >> 32`;
/// * **(b)** the exact reference — the weights the bytes DENOTE
///   ([`native_exactness_row_weights_i64`], full Q32.32 fixed point) dotted in exact `i128`
///   with the same reconstructed activation `x̂ = S_b·xq`, truncated (not rounded) to Q32.32;
/// * **(b′)** the dequantized path's own weights ([`dequant_raw`], the f32 the verbatim mirror
///   serves) widened to f64, dotted with `x̂`;
/// * **(c)** the exact weights against the UNquantized activation.
///
/// ASSERTED: **(a) − (b) ≤ 2 Q32.32 units** on every row × activation — one unit for the
/// finisher's round-to-nearest shift, one for (b)'s truncation. That is the kernel-exactness
/// claim. REPORTED per family: (a) − (b′) — the served f32 dequant rounds each weight product
/// (and the `Q6_K` `d·sc·q` product, 25 mantissa bits, exceeds f32) where the kernel stays
/// exact, so this number is the REFERENCE's rounding, measured; the smallest row where it
/// crosses the same 2-unit line; the per-lane dequant rounding the same way; and the
/// activation-quantization error (c) − (b′) (relative, median and maximum) — the effect this
/// slice separates from kernel error. `Q4_K` serves through the q4k passthrough chart, not a
/// native face, so only its KERNEL exactness is probed here.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::type_complexity,
    reason = "the Q32.32 quotient fits i64 under the facade's admission bound, i64/i128 → f64 \
             rounds far above the asserted grain, and the probe table is a four-tuple by design"
)]
#[test]
fn native_rows_on_the_real_file_are_exact_for_the_activations_they_are_given() {
    use crate::serve::gguf::{
        block_geom, dequant_raw, Gguf, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
        GGML_TYPE_Q8_0,
    };
    use nous::engine::chart_native::{build_act_plan, native_dot_to_f32, row_dot_plan};

    let Some(path) = native_exactness_model_path() else {
        eprintln!("native exactness: no Qwen4 GGUF on this host (set PEWEE_QWEN4_GGUF); skipped");
        return;
    };
    let g = Gguf::open(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let res_ffn = tapped_activation(include_bytes!("testdata/native_exactness_tap_res_ffn.f32"));
    let fmixed = tapped_activation(include_bytes!("testdata/native_exactness_tap_fmixed.f32"));
    let head = tapped_activation(include_bytes!("testdata/native_exactness_tap_head.f32"));
    assert_eq!(res_ffn.len(), 8192, "the hc-concat tap");
    assert_eq!(fmixed.len(), 2048, "the ffn-mixed tap");
    assert_eq!(head.len(), 2048, "the head tap");

    const ROWS: usize = 64;
    let families: Vec<(&str, u32, usize, Vec<Vec<f64>>)> = vec![
        (
            "blk.0.hc_attn_down_inject.weight",
            GGML_TYPE_Q8_0,
            8192,
            vec![
                res_ffn.clone(),
                fit_tap(&fmixed, 8192),
                fit_tap(&head, 8192),
            ],
        ),
        (
            "blk.0.ffn_gate_exps.weight",
            GGML_TYPE_Q4_K,
            2048,
            vec![fmixed.clone(), head.clone(), res_ffn[..2048].to_vec()],
        ),
        (
            "blk.0.ffn_down_exps.weight",
            GGML_TYPE_Q5_K,
            512,
            vec![
                fmixed[..512].to_vec(),
                head[..512].to_vec(),
                res_ffn[..512].to_vec(),
            ],
        ),
        (
            "output.weight",
            GGML_TYPE_Q6_K,
            2048,
            vec![head.clone(), fmixed.clone(), res_ffn[..2048].to_vec()],
        ),
    ];

    for (name, ty, k, acts) in families {
        let (ty_read, raw) = g
            .raw_range(name, 0, (ROWS * k) as u64)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(ty_read, ty, "{name}: the file's family changed");
        let (qk, bb) = block_geom(ty).expect("a served family has geometry");
        let blocks = k / qk;
        assert_eq!(raw.len(), ROWS * blocks * bb, "{name}: row geometry");

        // the plan once per activation; the served f32 dequant and the exact weights per row
        let plans: Vec<_> = acts
            .iter()
            .map(|x| build_act_plan(x).expect("real activations admit a plan"))
            .collect();

        // PER-LANE PIN: the served dequant reproduces the bytes' exact weights — Q8_0
        // bit-exactly (19-bit products), the K families within f32's rounding of the
        // `d·sc·q` product / min-term subtraction. This pins both the probe's own reference
        // and the reference's rounding, per lane.
        let mut lane_rel_max = 0f64;
        let mut weights = Vec::with_capacity(ROWS);
        let mut rows_f32 = Vec::with_capacity(ROWS);
        for r in 0..ROWS {
            let row = &raw[r * blocks * bb..(r + 1) * blocks * bb];
            let rowf =
                dequant_raw(name, ty, row, k).unwrap_or_else(|e| panic!("{name} row {r}: {e}"));
            let wex = native_exactness_row_weights_i64(ty, row, k);
            for (j, (&deq, &wij)) in rowf.iter().zip(wex.iter()).enumerate() {
                let exact = (wij as f64 / 4_294_967_296.0) as f32;
                if ty == GGML_TYPE_Q8_0 {
                    assert_eq!(
                        exact.to_bits(),
                        deq.to_bits(),
                        "{name} row {r} lane {j}: the served dequant is not the bytes' exact \
                         weight ({deq} vs {exact})"
                    );
                } else {
                    let rel =
                        (f64::from(exact) - f64::from(deq)).abs() / f64::from(deq).abs().max(1e-30);
                    assert!(
                        rel <= 2f64.powi(-22),
                        "{name} row {r} lane {j}: served dequant {deq} vs exact {exact} \
                         (rel {rel})"
                    );
                    lane_rel_max = lane_rel_max.max(rel);
                }
            }
            weights.push(wex);
            rows_f32.push(rowf);
        }

        let mut max_exact_units = 0f64;
        let mut max_deq_units = 0f64;
        let mut first_fail: Option<(usize, usize, f64)> = None;
        let mut rels: Vec<f64> = Vec::new();
        for (ai, plan) in plans.iter().enumerate() {
            let x = &acts[ai];
            for r in 0..ROWS {
                let row = &raw[r * blocks * bb..(r + 1) * blocks * bb];
                // (a): the facade's native dot, in Q32.32 units
                let acc = row_dot_plan(ty, row, blocks, plan, true).unwrap_or_else(|e| {
                    panic!("{name} act {ai} row {r}: the facade refused {e:?}")
                });
                let a_units = (((acc + (1i128 << 31)) >> 32) as i64) as f64;
                // (b): the exact integer reference, truncated to Q32.32
                let mut s = 0i128;
                for (j, &wij) in weights[r].iter().enumerate() {
                    s += i128::from(wij)
                        * i128::from(plan.act_scales[j / 32])
                        * i128::from(plan.codes[j]);
                }
                let b_units = (s >> 32) as f64;
                let diff_exact = (a_units - b_units).abs();
                assert!(
                    diff_exact <= 2.0,
                    "{name} act {ai} row {r}: the native dot is {diff_exact} Q32.32 units off \
                     the exact reference (acc {acc}) — the kernel is not exact for the \
                     activation it is given"
                );
                max_exact_units = max_exact_units.max(diff_exact);
                // (b′): the served dequant's f32 weights, f64 dot — and (c) against x itself
                let mut b_deq = 0f64;
                let mut c = 0f64;
                for (j, &deq) in rows_f32[r].iter().enumerate() {
                    let wf = f64::from(deq);
                    let s = plan.act_scales[j / 32] as f64 / 4_294_967_296.0;
                    b_deq += wf * f64::from(plan.codes[j]) * s;
                    c += wf * x[j];
                }
                let diff_deq = (a_units - b_deq * 4_294_967_296.0).abs();
                max_deq_units = max_deq_units.max(diff_deq);
                if diff_deq > 2.0 && first_fail.is_none() {
                    first_fail = Some((ai, r, diff_deq));
                }
                rels.push((c - b_deq).abs() / b_deq.abs().max(1e-30));
            }
        }
        rels.sort_by(|p, q| p.total_cmp(q));
        let (med, worst) = (rels[rels.len() / 2], rels[rels.len() - 1]);
        let fail_line = match first_fail {
            Some((ai, r, u)) => format!(
                "FIRST ROW PAST 2 UNITS vs the served dequant: act {ai} row {r} at {u:.1} units"
            ),
            None => "no row past 2 units vs the served dequant".to_string(),
        };
        println!(
            "{name}: kernel vs EXACT reference max {max_exact_units:.3} Q32.32 units; vs served \
             f32 dequant max {max_deq_units:.3} units; {fail_line}; per-lane dequant rounding \
             ≤ {lane_rel_max:.2e} (rel); activation quantization: median {med:.3e}, max \
             {worst:.3e} (rel)"
        );

        // the served dispatch must BE the facade on the native families (scale 1: the real
        // activations sit far under the shift cap, so `native_plan` pre-shifts nothing)
        if ty != GGML_TYPE_Q4_K {
            let packed = crate::serve::model::quant::native_face_proj(
                name,
                ty,
                raw.clone(),
                ROWS,
                k,
                false,
                &[],
            )
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            for (ai, x) in acts.iter().enumerate() {
                let served = cpu_matvec_f32_with(&packed, x, false);
                for (r, s) in served.iter().enumerate() {
                    let row = &raw[r * blocks * bb..(r + 1) * blocks * bb];
                    let acc =
                        row_dot_plan(ty, row, blocks, &plans[ai], true).expect("admitted above");
                    assert_eq!(
                        s.to_bits(),
                        native_dot_to_f32(acc).to_bits(),
                        "{name} act {ai} row {r}: the dispatch diverged from the facade"
                    );
                }
            }
        }
    }
}
