//! The order-free, integer-grid gradient exchange — `Song.WebTrainer`/`Song.Boost`/
//! `Song.BoostKernel`, ported to Rust. This is the primitive that makes cross-node consensus
//! (Solana, in `nousnet`'s current design) unnecessary for merging training updates from
//! untrusted peers.
//!
//! **The problem this replaces.** `nousnet` (`Psyche`)'s `DisTrO` quantizes to a 1-bit sign and
//! aggregates by `scatter_reduce("mean")`; Prime Intellect's `DiLoCo` keeps full precision but
//! also aggregates by `AVG`. Both use a MEAN, and a mean does not distribute over
//! concatenation — `mean([2,4,6]) = 4` but `mean([2,4]) + mean([6]) = 3 + 6 = 9`
//! (`Song.WebTrainer.webtrain_mean_not_mergeable`). A node that receives a different subset of
//! peer contributions computes a *different* result and diverges — which is exactly why both
//! systems need an out-of-band mechanism (Solana on-chain consensus, a synchronous all-reduce
//! barrier) to agree on "the applied set" before anyone can safely average.
//!
//! **The fix: put the pseudo-gradient on the integer grid and aggregate by SUM, not mean.**
//! Integer addition is associative and commutative *exactly* (unlike float addition), so the
//! merge is bit-exact regardless of arrival order or partition
//! (`Song.Boost.hsum_merge_order_free`, exercised by [`add`] below), and a late contribution just
//! adds in — no staleness window, no membership consensus, no barrier
//! (`Song.Boost.hsum_append`, exercised by [`hsum`]). The division that would need a separate
//! contributor count (mean's actual problem) never happens: the denominator rides *inside* the
//! accumulated pair itself ([`leaf`]/`Song.Boost.leaf` — the `x = B/U` ridge head, `-Σg/(Σh+λ)`),
//! so `add`ing two nodes' partial sums is always correct, with no external bookkeeping.
//!
//! **The codebook** ([`lloyd_fit`]/`Song.BoostKernel.lloydFit`) is what lets this stay accurate at
//! low bit-widths: rather than rounding gradients to uniformly-spaced integer levels (which wastes
//! precision where there's no gradient mass), Lloyd's algorithm fits centroids to where the data
//! actually is — the same idea as Song Han's "Deep Compression" weight codebooks. One dial
//! (`k`, the codebook size) spans `DisTrO`'s aggressive compression (`k=3`, ternary) and `DiLoCo`'s
//! lossless end (`k` large enough that quantization error vanishes) — not two protocols, two
//! settings of one knob (`Song.WebTrainer.webtrainer_dial_spans_regimes`).
//!
//! **What this crate does NOT do (yet).** This is the algebra only — the histogram monoid and
//! the quantizer. It does not touch the network transport (`Song.WebTrainer`'s own Proof 7 says
//! iroh-blobs/iroh-gossip need no modification — the durable exactly-once dedup is an
//! application-layer concern, a `sangdb`/kvlog-backed hash-set, not built here), the
//! consensus-replacement primitives (`Song.Federate`'s `Universe.pi` federation,
//! `honesty_decided_at_the_cell` trustless verification, and the `resolve` conflict-floor —
//! `nousnet`'s actual Solana-removal target), or the Solana-stripping itself. Named as the next
//! slices, not silently deferred.

/// A quantized gradient/Hessian pair on the integer grid — `Song.Boost.GH := ℤ × ℤ`. `i64` gives
/// far more headroom than any real gradient sum needs; Lean's `ℤ` is unbounded by definition, so
/// this is the one honest concretization choice this port makes.
pub type GH = (i64, i64);

/// The count monoid on [`GH`] — componentwise integer addition, the histogram merge.
/// `Song.Boost.add`.
#[must_use]
pub fn add(a: GH, b: GH) -> GH {
    (a.0 + b.0, a.1 + b.1)
}

/// The group inverse of [`add`] — componentwise integer subtraction. `Song.Boost.sub`.
#[must_use]
pub fn sub(a: GH, b: GH) -> GH {
    (a.0 - b.0, a.1 - b.1)
}

/// Fold a stream of gradient pairs into one bucket under [`add`]. `Song.Boost.hsum`.
///
/// Splits exactly: `hsum(rest ++ flaw) == add(hsum(rest), hsum(flaw))`
/// (`Song.Boost.hsum_append`) — a late contribution is one more `add`, never a re-scan. And any
/// order of merging partial sums lands the identical bucket, to the bit
/// (`Song.Boost.hsum_merge_order_free`, exercised directly by the
/// `hsum_merge_order_free_holds_broadly` test) — what a float mean cannot promise.
#[must_use]
pub fn hsum(gs: &[GH]) -> GH {
    gs.iter().fold((0, 0), |acc, &g| add(acc, g))
}

/// Recover one child's bucket from the parent and the other child, with no re-scan of the
/// recovered side — `sub(hsum(l ++ r), hsum(l)) == hsum(r)`. `Song.Boost.hist_subtract`.
#[must_use]
pub fn hist_subtract(parent: GH, known_child: GH) -> GH {
    sub(parent, known_child)
}

/// The Newton/ridge leaf value as the boundary/drag pair `(-Σg, Σh+λ)` — `x = B/U`, not a fitted
/// parameter. `Song.Boost.leaf`.
#[must_use]
pub fn leaf(gh: GH, lambda: i64) -> GH {
    (-gh.0, gh.1 + lambda)
}

// ── Seal's integer quantization (`Song.BoostKernel`) ────────────────────────────────────────

/// Round-clamp a nonnegative scaled magnitude onto `[0, nmax]`. `Song.Seal.clampCode`.
#[must_use]
pub fn clamp_code(v: f64, nmax: u32) -> u32 {
    let r = v.round();
    if r <= 0.0 {
        0
    } else {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "r > 0.0 here, and nmax (a small quantization width, <= 256 in practice) bounds the useful range")]
        let k = r as u32;
        k.min(nmax)
    }
}

/// The per-block max magnitude — the symmetric absmax scale numerator. `Song.BoostKernel.absmax`.
#[must_use]
pub fn absmax(xs: &[f64]) -> f64 {
    xs.iter().fold(0.0_f64, |m, &x| x.abs().max(m))
}

/// The inverse block scale `nmax / absmax` (0 for an all-zero block). `Song.BoostKernel.invScaleOf`.
#[must_use]
pub fn inv_scale_of(xs: &[f64], nmax: u32) -> f64 {
    let a = absmax(xs);
    if a == 0.0 { 0.0 } else { f64::from(nmax) / a }
}

/// Quantize one value to the signed integer grid: magnitude round-clamped to `[0, nmax]`, sign
/// carried separately — the symmetric ±absmax floor. `Song.BoostKernel.qCode`.
#[must_use]
pub fn q_code(x: f64, inv_scale: f64, nmax: u32) -> i64 {
    let m = i64::from(clamp_code(x.abs() * inv_scale, nmax));
    if x >= 0.0 { m } else { -m }
}

/// Uniform quantization — levels spaced evenly on `[-absmax, absmax]`. The baseline the Lloyd
/// codebook beats (measured 1121× worse at ternary, per `Song.BoostKernel`'s own doc comment) —
/// kept only so [`cb_quant`] has something to be measured against, not a recommended path.
/// `Song.BoostKernel.qGrad`.
#[must_use]
pub fn q_grad(g: &[f64], h: &[f64], nmax: u32) -> Vec<GH> {
    let isg = inv_scale_of(g, nmax);
    let ish = inv_scale_of(h, nmax);
    g.iter().zip(h.iter()).map(|(&gi, &hi)| (q_code(gi, isg, nmax), q_code(hi, ish, nmax))).collect()
}

// ── The Lloyd codebook — the δS=0 data-fit floor (`Song.BoostKernel`) ───────────────────────

/// Nearest-centroid assignment — the codebook lookup (the NB select). `Song.BoostKernel.cbAssign`.
#[must_use]
pub fn cb_assign(x: f64, c: &[f64]) -> usize {
    let mut best = 0;
    for (j, &cj) in c.iter().enumerate().skip(1) {
        if (x - cj).abs() < (x - c[best]).abs() {
            best = j;
        }
    }
    best
}

/// One Lloyd step: assign every point to its nearest centroid (NB), then recompute each centroid
/// as the mean of its assigned points (B/U) — the δS=0 fixed-point iteration.
/// `Song.BoostKernel.lloydStep`.
#[must_use]
pub fn lloyd_step(xs: &[f64], c: &[f64]) -> Vec<f64> {
    let k = c.len();
    let mut sum = vec![0.0_f64; k];
    let mut cnt = vec![0_u64; k];
    for &x in xs {
        let j = cb_assign(x, c);
        sum[j] += x;
        cnt[j] += 1;
    }
    (0..k)
        .map(|j| if cnt[j] > 0 { sum[j] / u_to_f64(cnt[j]) } else { c[j] })
        .collect()
}

/// Fit a `k`-level codebook to `xs` by iterating [`lloyd_step`] from an evenly-spaced initial
/// guess. Centroids land where the gradient mass actually is (data-fit, not uniform) — measured:
/// ternary Lloyd matches 8-bit-uniform accuracy. `Song.BoostKernel.lloydFit`.
///
/// # Panics
/// Never for `xs` non-empty; an empty `xs` (not a case `Song.BoostKernel.lloydFit` itself
/// excludes, since Lean's `Array.get!`/`getD` never panics) returns a flat `0.0` codebook here
/// instead, since there is no data to seed an initial range from.
#[must_use]
pub fn lloyd_fit(xs: &[f64], k: usize, iters: usize) -> Vec<f64> {
    if xs.is_empty() {
        return vec![0.0; k];
    }
    let lo = xs.iter().copied().fold(xs[0], f64::min);
    let hi = xs.iter().copied().fold(xs[0], f64::max);
    let d = u_to_f64(k.saturating_sub(1).max(1) as u64);
    let mut c: Vec<f64> = (0..k).map(|i| lo + (hi - lo) * u_to_f64(i as u64) / d).collect();
    for _ in 0..iters {
        c = lloyd_step(xs, &c);
    }
    c
}

/// Quantize gradients/Hessians through a Lloyd codebook onto the integer grid: fit the δS=0
/// codebook to `g` and `h` separately (12 Lloyd iterations, matching `Song.BoostKernel.cbQuant`
/// exactly), quantize the codebook's own levels to int (Seal [`q_code`]), then assign each input
/// value to its nearest level's pre-quantized code. Every value sharing a codebook bucket gets
/// the identical integer code. `Song.BoostKernel.cbQuant`.
#[must_use]
pub fn cb_quant(g: &[f64], h: &[f64], k: usize, nmax: u32) -> Vec<GH> {
    let cg = lloyd_fit(g, k, 12);
    let ch = lloyd_fit(h, k, 12);
    let isg = inv_scale_of(&cg, nmax);
    let ish = inv_scale_of(&ch, nmax);
    let cgi: Vec<i64> = cg.iter().map(|&v| q_code(v, isg, nmax)).collect();
    let chi: Vec<i64> = ch.iter().map(|&v| q_code(v, ish, nmax)).collect();
    g.iter().zip(h.iter()).map(|(&gi, &hi)| (cgi[cb_assign(gi, &cg)], chi[cb_assign(hi, &ch)])).collect()
}

/// Fold Seal-quantized gradients into per-`(feature, bin)` buckets under the count monoid
/// [`add`]. `bin_of(row, feature)` gives row `row`'s stored bin for `feature` — the coordinate,
/// no decode needed. Every bucket ends as [`hsum`] of its rows, so [`hist_subtract`]-style
/// incremental merging and the order-free merge property both apply to the output.
/// `Song.BoostKernel.histKernel`.
#[must_use]
pub fn hist_kernel(nrows: usize, nfeat: usize, nbins: usize, bin_of: impl Fn(usize, usize) -> usize, qg: &[GH]) -> Vec<GH> {
    let mut hist = vec![(0_i64, 0_i64); nfeat * nbins];
    for (i, &g) in qg.iter().enumerate().take(nrows) {
        for j in 0..nfeat {
            let idx = j * nbins + bin_of(i, j);
            hist[idx] = add(hist[idx], g);
        }
    }
    hist
}

#[allow(clippy::cast_precision_loss, reason = "counts here are histogram/codebook sizes, always far below f64's exact-integer range")]
fn u_to_f64(n: u64) -> f64 {
    n as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    // Every test below transcribes a `#guard` from the real Lean source
    // (`song/Song/Boost.lean`, `song/Song/BoostKernel.lean`) verbatim -- cross-implementation
    // verification against the proof, not just self-consistency.

    #[test]
    fn hsum_sums_a_bucket() {
        // #guard hsum [(3, 1), (5, 2)] == (8, 3)
        assert_eq!(hsum(&[(3, 1), (5, 2)]), (8, 3));
    }

    #[test]
    fn hsum_splits_exactly() {
        // #guard hsum ([(3, 1), (5, 2)] ++ [(7, 4)]) == add (hsum [(3, 1), (5, 2)]) (hsum [(7, 4)])
        let whole = hsum(&[(3, 1), (5, 2), (7, 4)]);
        let split = add(hsum(&[(3, 1), (5, 2)]), hsum(&[(7, 4)]));
        assert_eq!(whole, split);
    }

    #[test]
    fn hist_subtract_recovers_the_right_child() {
        // #guard sub (hsum ([(3, 1), (5, 2)] ++ [(7, 4)])) (hsum [(3, 1), (5, 2)]) == hsum [(7, 4)]
        let parent = hsum(&[(3, 1), (5, 2), (7, 4)]);
        let left = hsum(&[(3, 1), (5, 2)]);
        assert_eq!(hist_subtract(parent, left), hsum(&[(7, 4)]));
    }

    #[test]
    fn merge_is_order_free() {
        // #guard add (add (1, 1) (2, 2)) (3, 3) == add (1, 1) (add (3, 3) (2, 2))
        assert_eq!(add(add((1, 1), (2, 2)), (3, 3)), add((1, 1), add((3, 3), (2, 2))));
    }

    /// The property `merge_is_order_free` exercises directly, for arbitrary triples -- not just
    /// the one Lean `#guard` vector, since the module doc cites this by name.
    #[test]
    fn hsum_merge_order_free_holds_broadly() {
        for a in [(-5_i64, 2_i64), (0, 0), (7, 3)] {
            for b in [(1_i64, 1_i64), (-2, 4)] {
                for c in [(3_i64, -1_i64), (0, 5)] {
                    assert_eq!(add(add(a, b), c), add(a, add(c, b)));
                }
            }
        }
    }

    #[test]
    fn leaf_is_the_bu_ridge_head() {
        // #guard leaf (10, 4) 1 == (-10, 5)
        assert_eq!(leaf((10, 4), 1), (-10, 5));
    }

    #[test]
    fn q_grad_matches_the_real_vectors() {
        // #guard qGrad #[1.0,-0.5] #[1.0,1.0] 127 == #[(127,127),(-64,127)]
        assert_eq!(q_grad(&[1.0, -0.5], &[1.0, 1.0], 127), vec![(127, 127), (-64, 127)]);
        // #guard qGrad #[0.8,-0.9,0.0] #[1.0,1.0,1.0] 1 == #[(1,1),(-1,1),(0,1)]
        assert_eq!(q_grad(&[0.8, -0.9, 0.0], &[1.0, 1.0, 1.0], 1), vec![(1, 1), (-1, 1), (0, 1)]);
    }

    #[test]
    fn hist_kernel_matches_the_real_vectors() {
        // #guard histKernel 3 1 2 (fun i _ => if i == 1 then 1 else 0) #[(3,1),(5,2),(7,4)] == #[(10,5),(5,2)]
        let bin_of = |i: usize, _j: usize| usize::from(i == 1);
        let hist = hist_kernel(3, 1, 2, bin_of, &[(3, 1), (5, 2), (7, 4)]);
        assert_eq!(hist, vec![(10, 5), (5, 2)]);
        // the bucket = hsum of its rows (the kernel IS the proof, run)
        assert_eq!(hist[0], hsum(&[(3, 1), (7, 4)]));
    }

    #[test]
    fn hist_subtract_holds_on_real_buckets() {
        // #guard sub (hsum [(3,1),(5,2),(7,4)]) (hsum [(3,1),(5,2)]) == hsum [(7,4)]
        assert_eq!(sub(hsum(&[(3, 1), (5, 2), (7, 4)]), hsum(&[(3, 1), (5, 2)])), hsum(&[(7, 4)]));
    }

    #[test]
    fn cb_assign_finds_the_nearest_centroid() {
        // #guard cbAssign 0.9 #[-1.0,0.0,1.0] == 2
        assert_eq!(cb_assign(0.9, &[-1.0, 0.0, 1.0]), 2);
        // #guard cbAssign (-0.4) #[-1.0,0.0,1.0] == 1
        assert_eq!(cb_assign(-0.4, &[-1.0, 0.0, 1.0]), 1);
    }

    #[test]
    fn lloyd_fit_recovers_the_ternary_modes() {
        // the δS=0 ternary fit recovers the three modes {-,0,+} where the mass is (data-fit)
        let c = lloyd_fit(&[-1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0], 3, 12);
        assert!(c[0] < -0.5, "expected a negative centroid, got {c:?}");
        assert!(c[1].abs() < 0.01, "expected a near-zero centroid, got {c:?}");
        assert!(c[2] > 0.5, "expected a positive centroid, got {c:?}");
    }

    #[test]
    fn cb_quant_matches_the_real_vector() {
        // #guard cbQuant #[-1.0,-1.0,0.0,0.0,1.0] #[1.0,1.0,1.0,1.0,1.0] 3 1
        //         == #[(-1,1),(-1,1),(0,1),(0,1),(1,1)]
        let q = cb_quant(&[-1.0, -1.0, 0.0, 0.0, 1.0], &[1.0, 1.0, 1.0, 1.0, 1.0], 3, 1);
        assert_eq!(q, vec![(-1, 1), (-1, 1), (0, 1), (0, 1), (1, 1)]);
    }

    #[test]
    fn webtrainer_dial_spans_regimes() {
        // Song.WebTrainer.webtrainer_dial_spans_regimes: step(bits) = 2^(8-min(bits,8)).
        // step 1 = 128, step 8 = 1 -- one dial spans Psyche's coarse end and DiLoCo's lossless end.
        let step = |bits: u32| 2_u32.pow(8 - bits.min(8));
        assert_eq!(step(1), 128);
        assert_eq!(step(8), 1);
    }
}
