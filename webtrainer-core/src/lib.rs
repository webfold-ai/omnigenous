//! The order-free, integer-grid gradient exchange — `Song.WebTrainer`/`Song.Boost`/
//! `Song.BoostKernel`, ported to Rust. This is the primitive that makes cross-node consensus
//! (Solana, in `nousnet`'s current design) unnecessary for merging training updates from
//! untrusted peers.
//!
//! **The problem this replaces.** `nousnet` (`Peregrine`)'s `DisTrO` quantizes to a 1-bit sign and
//! aggregates by `scatter_reduce("mean")`; Prime Intellect's `DiLoCo` keeps full precision but
//! also aggregates by `AVG`. Both use a MEAN, and a mean does not distribute over
//! concatenation — `mean([2,4,6]) = 4` but `mean([2,4]) + mean([6]) = 3 + 6 = 9`
//! (`Song.WebTrainer.peregrine_mean_not_mergeable`). A node that receives a different subset of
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
//! application-layer concern, a `iotadb`/kvlog-backed hash-set, not built here), the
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
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "r > 0.0 here, and nmax (a small quantization width, <= 256 in practice) bounds the useful range"
        )]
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
    g.iter()
        .zip(h.iter())
        .map(|(&gi, &hi)| (q_code(gi, isg, nmax), q_code(hi, ish, nmax)))
        .collect()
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
        .map(|j| {
            if cnt[j] > 0 {
                sum[j] / u_to_f64(cnt[j])
            } else {
                c[j]
            }
        })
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
    let mut c: Vec<f64> = (0..k)
        .map(|i| lo + (hi - lo) * u_to_f64(i as u64) / d)
        .collect();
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
    g.iter()
        .zip(h.iter())
        .map(|(&gi, &hi)| (cgi[cb_assign(gi, &cg)], chi[cb_assign(hi, &ch)]))
        .collect()
}

/// Fold Seal-quantized gradients into per-`(feature, bin)` buckets under the count monoid
/// [`add`]. `bin_of(row, feature)` gives row `row`'s stored bin for `feature` — the coordinate,
/// no decode needed. Every bucket ends as [`hsum`] of its rows, so [`hist_subtract`]-style
/// incremental merging and the order-free merge property both apply to the output.
/// `Song.BoostKernel.histKernel`.
#[must_use]
pub fn hist_kernel(
    nrows: usize,
    nfeat: usize,
    nbins: usize,
    bin_of: impl Fn(usize, usize) -> usize,
    qg: &[GH],
) -> Vec<GH> {
    let mut hist = vec![(0_i64, 0_i64); nfeat * nbins];
    for (i, &g) in qg.iter().enumerate().take(nrows) {
        for j in 0..nfeat {
            let idx = j * nbins + bin_of(i, j);
            hist[idx] = add(hist[idx], g);
        }
    }
    hist
}

#[allow(
    clippy::cast_precision_loss,
    reason = "counts here are histogram/codebook sizes, always far below f64's exact-integer range"
)]
fn u_to_f64(n: u64) -> f64 {
    n as f64
}

// ── Multi-Shard Integer-Grid Gram Monoid & Closed-Form Ridge Readout ─────────────────────────

/// Order-free integer-grid sufficient statistics `(G = X_qᵀ X_q, B = X_qᵀ Y_q, rows)` for a
/// distributed training shard (`Sanguine.TrainingCollapse.gram_stack`).
///
/// Unlike `DisTrO` / `DiLoCo` float gradient averaging (`mean(A ++ B) != mean(A) + mean(B)`),
/// two [`GramShard`]s merge by exact `i64` addition in any arrival order and can unfold/evict a
/// poisoned or retracted shard in `O(d²)` without re-scanning remaining peers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GramShard {
    /// Feature dimension `d`.
    pub d: usize,
    /// Target/output dimension `out_dim`.
    pub out_dim: usize,
    /// Number of rows accumulated in this shard.
    pub rows: u64,
    /// Quantization grid bound `nmax` used when encoding `X` and `Y`.
    pub nmax: u32,
    /// Exact integer Gram matrix `G = X_qᵀ X_q` (`d × d` row-major).
    pub g: Vec<i64>,
    /// Exact integer right-hand side `B = X_qᵀ Y_q` (`d × out_dim` row-major).
    pub b: Vec<i64>,
}

impl GramShard {
    /// An empty accumulator for `(d, out_dim)` at quantization grid `nmax`.
    #[must_use]
    pub fn zeros(d: usize, out_dim: usize, nmax: u32) -> Self {
        Self {
            d,
            out_dim,
            rows: 0,
            nmax,
            g: vec![0_i64; d * d],
            b: vec![0_i64; d * out_dim],
        }
    }

    /// Quantize `x` (`rows × d`) and `y` (`rows × out_dim`) directly onto the shared integer grid
    /// (`scale = nmax / 4.0`, no coarse codebook collapse) and fold into an exact integer
    /// [`GramShard`], matching `apeiron::learn::gram::gram_fold_i8`.
    #[must_use]
    pub fn from_direct_int_grid(
        x: &[f64],
        y: &[f64],
        rows: usize,
        d: usize,
        out_dim: usize,
        nmax: u32,
    ) -> Self {
        let scale = f64::from(nmax) / 16.0;
        let xq: Vec<i64> = x.iter().map(|&v| q_code(v, scale, nmax)).collect();
        let yq: Vec<i64> = y.iter().map(|&v| q_code(v, scale, nmax)).collect();
        Self::from_quantized_codes(&xq, &yq, rows, d, out_dim, nmax)
    }

    /// Quantize `x` (`rows × d`) through a data-fit `k`-level Lloyd codebook (`lloyd_fit` +
    /// `cb_assign`) and `y` (`rows × out_dim`) onto the shared fixed-point grid (`scale = nmax / 4.0`)
    /// and fold into an exact integer [`GramShard`]. Because `X_q` and `Y_q` share the grid scale,
    /// `B / U = (X_qᵀ X_q)⁻¹ (X_qᵀ Y_q)` is homogeneous of degree 0 and merges across shards with
    /// zero scale drift.
    #[must_use]
    pub fn from_lloyd_quant(
        x: &[f64],
        y: &[f64],
        rows: usize,
        d: usize,
        out_dim: usize,
        k: usize,
        nmax: u32,
    ) -> Self {
        let scale = f64::from(nmax) / 16.0;
        let cx = lloyd_fit(x, k, 12);
        let cxi: Vec<i64> = cx.iter().map(|&v| q_code(v, scale, nmax)).collect();
        let xq: Vec<i64> = x.iter().map(|&v| cxi[cb_assign(v, &cx)]).collect();
        let yq: Vec<i64> = y.iter().map(|&v| q_code(v, scale, nmax)).collect();

        Self::from_quantized_codes(&xq, &yq, rows, d, out_dim, nmax)
    }

    /// Quantize `x` through a `k`-level uniformly spaced codebook on `[min(x), max(x)]` (0 Lloyd
    /// iterations — the uniform quantizer baseline that [`Self::from_lloyd_quant`] beats on skewed /
    /// multimodal activations) onto the same shared fixed-point grid (`scale = nmax / 4.0`).
    #[must_use]
    pub fn from_uniform_quant(
        x: &[f64],
        y: &[f64],
        rows: usize,
        d: usize,
        out_dim: usize,
        k: usize,
        nmax: u32,
    ) -> Self {
        let scale = f64::from(nmax) / 16.0;
        let cu = lloyd_fit(x, k, 0);
        let cui: Vec<i64> = cu.iter().map(|&v| q_code(v, scale, nmax)).collect();
        let xq: Vec<i64> = x.iter().map(|&v| cui[cb_assign(v, &cu)]).collect();
        let yq: Vec<i64> = y.iter().map(|&v| q_code(v, scale, nmax)).collect();
        Self::from_quantized_codes(&xq, &yq, rows, d, out_dim, nmax)
    }

    /// Fold pre-quantized integer codes `xq` (`rows × d`) and `yq` (`rows × out_dim`) into `(G, B)`.
    #[must_use]
    pub fn from_quantized_codes(
        xq: &[i64],
        yq: &[i64],
        rows: usize,
        d: usize,
        out_dim: usize,
        nmax: u32,
    ) -> Self {
        // The accumulate is the core's `wsyrk` - the Gram **as an operation**, which is what
        // survives in BOTH core lineages. `gram_fold_i8` is webfold-only: the new engine
        // (`sanguinehost/apeiron`) deleted `learn/gram.rs` and has zero `gram_fold` references, so a
        // shard built on it cannot run on the new engine. `syrk::wsyrk` is in both.
        let wz = d + out_dim;
        // `wsyrk`'s input bound is enforced on the REAL value and refuses well below 2^36 raw, so the
        // codes are scaled by 2^24 (`code / 256`, i.e. <= 0.5 for the i8 grid) - a wide margin. The
        // Gram is quadratic in the scale, so it is undone by its square.
        const CODE_SCALE_SHIFT: i64 = 24;
        let f = 1i64 << CODE_SCALE_SHIFT;
        let mut design = vec![0i64; rows * wz];
        for r in 0..rows {
            for i in 0..d {
                design[r * wz + i] = xq[r * d + i] * f;
            }
            for c in 0..out_dim {
                design[r * wz + d + c] = yq[r * out_dim + c] * f;
            }
        }
        let g_all = apeiron::learn::solve::syrk::wsyrk(&design, None, rows, wz)
            .unwrap_or_else(|e| panic!("wsyrk refused: {e:?}"));
        // Verified by hand, not by reading: `wsyrk` with entries `code * 2^s` returns
        // `code_i * code_j * 2^(2s - 32)`. With `s = 24` that is raw counts `<< 16`, so `word >> 16`
        // is exact. (`webtrainer-core/examples/syrk_scale.rs`: `[3*2^16, 5*2^16]` returns exactly
        // `[9, 15, 15, 25]` = raw counts; `[3, 5]` returns all zeros, so the scaling is load-bearing -
        // a bare code of 3 rounds away in Q32.32.)
        let mut g = vec![0i64; d * d];
        let mut b = vec![0i64; d * out_dim];
        for i in 0..d {
            for j in 0..d {
                g[i * d + j] = (i128::from(g_all[i * wz + j]) >> 16)
                    .try_into()
                    .unwrap_or(0);
            }
            for c in 0..out_dim {
                b[i * out_dim + c] = (i128::from(g_all[i * wz + d + c]) >> 16)
                    .try_into()
                    .unwrap_or(0);
            }
        }
        Self {
            d,
            out_dim,
            rows: rows as u64,
            nmax,
            g,
            b,
        }
    }

    /// Fold the calibration rows **in shards** and merge the shards - the same state, one accumulate
    /// per shard.
    ///
    /// The row range is split into `shards` disjoint chunks, each is folded on its own, and the
    /// chunks are merged with [`Self::merge`]. Because the merge is componentwise `i64` addition it is
    /// associative, commutative and has [`Self::zeros`] as identity, the answer is **bit-identical**
    /// to the single-shard fold - the law is asserted by
    /// `sharded_fold_equals_the_single_fold`, not assumed. That is the point of the state being
    /// `(G, B, rows)` rather than a matrix that a pass mutates: the rows can be handed to N shards, on N
    /// threads or N peers, in any order, and the state they produce is the state one pass would have
    /// produced.
    ///
    /// This is the lift's cost knob. On the recorded round-trip, `embed_tokens` spent **267 s** in the
    /// lift against **0.9 s** in fold/unlearn - the accumulate is the expensive half, and it is the
    /// half that shards exactly.
    #[must_use]
    pub fn from_quantized_codes_sharded(
        xq: &[i64],
        yq: &[i64],
        rows: usize,
        d: usize,
        out_dim: usize,
        nmax: u32,
        shards: usize,
    ) -> Self {
        let shards = shards.max(1).min(rows.max(1));
        if shards == 1 {
            return Self::from_quantized_codes(xq, yq, rows, d, out_dim, nmax);
        }
        let per = rows.div_ceil(shards);
        let mut acc = Self::zeros(d, out_dim, nmax);
        let mut start = 0usize;
        while start < rows {
            let end = (start + per).min(rows);
            let n = end - start;
            let shard = Self::from_quantized_codes(
                &xq[start * d..end * d],
                &yq[start * out_dim..end * out_dim],
                n,
                d,
                out_dim,
                nmax,
            );
            acc.merge(&shard);
            start = end;
        }
        acc
    }

    /// Order-free monoid merge (`Sanguine.TrainingCollapse.gram_stack`): componentwise `i64`
    /// addition of `(G, B, rows)`. Bit-exact regardless of peer arrival order.
    pub fn merge(&mut self, other: &Self) {
        assert_eq!((self.d, self.out_dim), (other.d, other.out_dim));
        self.rows += other.rows;
        for (a, &x) in self.g.iter_mut().zip(&other.g) {
            *a += x;
        }
        for (a, &x) in self.b.iter_mut().zip(&other.b) {
            *a += x;
        }
    }

    /// Group inverse of [`Self::merge`] (`stage_removal_exact`): subtract a retracted or Byzantine
    /// peer's shard in `O(d²)` with zero re-scan of the remaining peers.
    pub fn unfold(&mut self, other: &Self) {
        assert_eq!((self.d, self.out_dim), (other.d, other.out_dim));
        self.rows = self.rows.saturating_sub(other.rows);
        for (a, &x) in self.g.iter_mut().zip(&other.g) {
            *a -= x;
        }
        for (a, &x) in self.b.iter_mut().zip(&other.b) {
            *a -= x;
        }
    }

    /// Spectral cone fraction `Σ_{k < top_r} λ_k² / ‖G‖_F²` (`REG-3`) via deflated power iteration.
    #[must_use]
    pub fn cone_fraction(&self, top_r: usize) -> f64 {
        let d = self.d;
        if d == 0 {
            return 0.0;
        }
        let scale = (self.rows.max(1) as f64) * f64::from(self.nmax.max(1)).powi(2);
        let mut m: Vec<f64> = self.g.iter().map(|&v| (v as f64) / scale).collect();
        let frob_sq: f64 = m.iter().map(|&v| v * v).sum();
        if frob_sq <= 1e-30 {
            return 0.0;
        }
        let mut top_sq = 0.0_f64;
        let r_use = top_r.min(d);
        for mode in 0..r_use {
            let mut v = vec![0.0_f64; d];
            v[mode] = 1.0;
            for _ in 0..24 {
                let mut mv = vec![0.0_f64; d];
                for i in 0..d {
                    let mut s = 0.0;
                    for j in 0..d {
                        s += m[i * d + j] * v[j];
                    }
                    mv[i] = s;
                }
                let norm = mv.iter().map(|x| x * x).sum::<f64>().sqrt();
                if norm <= 1e-15 {
                    break;
                }
                for x in &mut mv {
                    *x /= norm;
                }
                v = mv;
            }
            let mut lam = 0.0_f64;
            for i in 0..d {
                for j in 0..d {
                    lam += v[i] * m[i * d + j] * v[j];
                }
            }
            if lam > 0.0 {
                top_sq += lam * lam;
                for i in 0..d {
                    for j in 0..d {
                        m[i * d + j] -= lam * v[i] * v[j];
                    }
                }
            }
        }
        (top_sq / frob_sq).clamp(0.0, 1.0)
    }

    /// Closed-form SPD Cholesky ridge solve `(G/rows + λI)⁻¹ (B/rows)` (`FACE-3`, `ridgeHead_unique`).
    /// Returns row-major weights `[d, out_dim]`.
    #[must_use]
    pub fn solve_ridge(&self, lambda: f64) -> Vec<f64> {
        let d = self.d;
        let k = self.out_dim;
        let scale = (self.rows.max(1) as f64) * f64::from(self.nmax.max(1)).powi(2);
        const ONE: f64 = 4_294_967_296.0; // 2^32, apeiron's Q32.32 unit

        // The same law as before - `(G/scale + λI)⁻¹ (B/scale)` - with apeiron's Cholesky doing
        // the arithmetic (`apeiron::learn::solve::chol::chol_solve`, `src/learn/solve/chol.rs:839`).
        let lam = lambda.max(1e-8);
        let mut a = vec![0_i64; d * d];
        for (idx, &v) in self.g.iter().enumerate() {
            a[idx] = ((v as f64) / scale * ONE).round() as i64;
        }
        let mut bq = vec![0_i64; d * k];
        for (idx, &v) in self.b.iter().enumerate() {
            bq[idx] = ((v as f64) / scale * ONE).round() as i64;
        }

        // A centred Gram can be singular at a tiny ridge. Rather than clamping a pivot, raise the
        // ridge until apeiron's factor accepts the matrix: the answer is then a ridge solution
        // with a stated ridge, not a silently clamped factorisation.
        let mut ridge = lam;
        for _ in 0..8 {
            let mut a_ridged = a.clone();
            let ridge_q32 = (ridge * ONE).round() as i64;
            for i in 0..d {
                a_ridged[i * d + i] += ridge_q32;
            }
            if let Ok(solved) = apeiron::learn::solve::chol::chol_solve(&a_ridged, &bq, d, k) {
                return solved.x.iter().map(|v| (*v as f64) / ONE).collect();
            }
            ridge *= 10.0;
        }
        vec![0.0_f64; d * k]
    }
}

// ── Durable `iotadb` (RESP Face) Exactly-Once Dedup & Integer-Grid Ledger ────────────────────

/// Outcome of submitting a peer's `(g, h)` bucket contribution to [`RespLedger`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitOutcome {
    /// First time this `(run_id, peer_step_id, bucket)` was seen; added into `iotadb` and returned
    /// the new accumulated `(Σg, Σh)`.
    Applied(GH),
    /// Duplicate gossip delivery detected via `SETNX`; ignored without double-counting.
    DuplicateIgnored,
}

/// Zero-dependency RESP client for `iotadb` (`iotadb-server`), implementing `Song.WebTrainer`
/// Proof 7's application-layer durable deduplication (`SETNX`) and order-free integer-grid
/// accumulation (`HINCRBY`).
pub struct RespLedger {
    addr: String,
}

impl RespLedger {
    /// Connect to an `iotadb` RESP endpoint (e.g. `"127.0.0.1:38179"`).
    #[must_use]
    pub fn new(addr: impl Into<String>) -> Self {
        Self { addr: addr.into() }
    }

    fn cmd_int(&self, args: &[&str]) -> std::io::Result<i64> {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpStream;

        let mut stream = TcpStream::connect(&self.addr)?;
        let mut payload = format!("*{}\r\n", args.len());
        for a in args {
            payload.push_str(&format!("${}\r\n{a}\r\n", a.len()));
        }
        stream.write_all(payload.as_bytes())?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed == "+OK" {
            Ok(1)
        } else if let Some(rest) = trimmed.strip_prefix(':') {
            rest.parse::<i64>()
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
        } else if trimmed.starts_with('$') {
            if trimmed == "$-1" {
                return Ok(0);
            }
            let mut val = String::new();
            reader.read_line(&mut val)?;
            val.trim_end_matches(&['\r', '\n'][..])
                .parse::<i64>()
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unexpected RESP reply: {trimmed}"),
            ))
        }
    }

    /// Submit one peer's quantized `(g, h)` bucket to `iotadb` with atomic `SET ... NX` deduplication.
    pub fn submit_gh(
        &self,
        run_id: &str,
        peer_step_id: &str,
        bucket: usize,
        gh: GH,
    ) -> std::io::Result<SubmitOutcome> {
        let seen_key = format!("wt:{run_id}:seen:{peer_step_id}:{bucket}");
        let inserted = self.cmd_int(&["SET", &seen_key, "1", "NX"])?;
        if inserted == 0 {
            return Ok(SubmitOutcome::DuplicateIgnored);
        }
        let g_key = format!("wt:{run_id}:g");
        let h_key = format!("wt:{run_id}:h");
        let b_str = bucket.to_string();
        let g_str = gh.0.to_string();
        let h_str = gh.1.to_string();
        let new_g = self.cmd_int(&["HINCRBY", &g_key, &b_str, &g_str])?;
        let new_h = self.cmd_int(&["HINCRBY", &h_key, &b_str, &h_str])?;
        Ok(SubmitOutcome::Applied((new_g, new_h)))
    }

    /// Evict / unlearn a previously applied peer contribution via `hist_subtract` on `iotadb`.
    pub fn revoke_gh(
        &self,
        run_id: &str,
        peer_step_id: &str,
        bucket: usize,
        gh: GH,
    ) -> std::io::Result<Option<GH>> {
        let seen_key = format!("wt:{run_id}:seen:{peer_step_id}:{bucket}");
        let removed = self.cmd_int(&["DEL", &seen_key])?;
        if removed == 0 {
            return Ok(None);
        }
        let g_key = format!("wt:{run_id}:g");
        let h_key = format!("wt:{run_id}:h");
        let b_str = bucket.to_string();
        let neg_g = (-gh.0).to_string();
        let neg_h = (-gh.1).to_string();
        let new_g = self.cmd_int(&["HINCRBY", &g_key, &b_str, &neg_g])?;
        let new_h = self.cmd_int(&["HINCRBY", &h_key, &b_str, &neg_h])?;
        Ok(Some((new_g, new_h)))
    }

    /// Read the current accumulated `(Σg, Σh)` bucket from `iotadb`.
    pub fn read_gh(&self, run_id: &str, bucket: usize) -> std::io::Result<GH> {
        let g_key = format!("wt:{run_id}:g");
        let h_key = format!("wt:{run_id}:h");
        let b_str = bucket.to_string();
        let g = self.cmd_int(&["HGET", &g_key, &b_str])?;
        let h = self.cmd_int(&["HGET", &h_key, &b_str])?;
        Ok((g, h))
    }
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
        assert_eq!(
            add(add((1, 1), (2, 2)), (3, 3)),
            add((1, 1), add((3, 3), (2, 2)))
        );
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
        assert_eq!(
            q_grad(&[1.0, -0.5], &[1.0, 1.0], 127),
            vec![(127, 127), (-64, 127)]
        );
        // #guard qGrad #[0.8,-0.9,0.0] #[1.0,1.0,1.0] 1 == #[(1,1),(-1,1),(0,1)]
        assert_eq!(
            q_grad(&[0.8, -0.9, 0.0], &[1.0, 1.0, 1.0], 1),
            vec![(1, 1), (-1, 1), (0, 1)]
        );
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
        assert_eq!(
            sub(hsum(&[(3, 1), (5, 2), (7, 4)]), hsum(&[(3, 1), (5, 2)])),
            hsum(&[(7, 4)])
        );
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
        assert!(
            c[1].abs() < 0.01,
            "expected a near-zero centroid, got {c:?}"
        );
        assert!(c[2] > 0.5, "expected a positive centroid, got {c:?}");
    }

    #[test]
    fn cb_quant_matches_the_real_vector() {
        // #guard cbQuant #[-1.0,-1.0,0.0,0.0,1.0] #[1.0,1.0,1.0,1.0,1.0] 3 1
        //         == #[(-1,1),(-1,1),(0,1),(0,1),(1,1)]
        let q = cb_quant(
            &[-1.0, -1.0, 0.0, 0.0, 1.0],
            &[1.0, 1.0, 1.0, 1.0, 1.0],
            3,
            1,
        );
        assert_eq!(q, vec![(-1, 1), (-1, 1), (0, 1), (0, 1), (1, 1)]);
    }

    #[test]
    fn webtrainer_dial_spans_regimes() {
        // Song.WebTrainer.webtrainer_dial_spans_regimes: step(bits) = 2^(8-min(bits,8)).
        // step 1 = 128, step 8 = 1 -- one dial spans Peregrine's coarse end and DiLoCo's lossless end.
        let step = |bits: u32| 2_u32.pow(8 - bits.min(8));
        assert_eq!(step(1), 128);
        assert_eq!(step(8), 1);
    }

    #[test]
    fn gram_shard_merges_order_free_and_unfolds_poisoned_peer() {
        let s1 = GramShard::from_quantized_codes(&[10, -20, 30, 40], &[15, 25], 2, 2, 1, 127);
        let s2 = GramShard::from_quantized_codes(&[-5, 12, 8, -16], &[-3, 9], 2, 2, 1, 127);
        let poison =
            GramShard::from_quantized_codes(&[127, 127, -127, -127], &[-127, 127], 2, 2, 1, 127);

        let mut a = GramShard::zeros(2, 1, 127);
        a.merge(&s1);
        a.merge(&poison);
        a.merge(&s2);
        a.unfold(&poison);

        let mut b = GramShard::zeros(2, 1, 127);
        b.merge(&s2);
        b.merge(&s1);

        assert_eq!(
            a, b,
            "order-free merge + exact unfold must be bit-identical"
        );
    }
}

#[cfg(test)]
mod overlap_control {
    //! The control the overlap index asks for: the local API must be apeiron's arithmetic, bit for
    //! bit. If someone re-introduces a local fold or a local Cholesky, this fails the build.

    use super::GramShard;

    /// Deterministic codes, so the test is a fact and not a seed.
    fn codes(n: usize, bound: i64) -> Vec<i64> {
        let mut s: i64 = 0x2545F4914F6CDD1D;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) % (2 * bound + 1)) - bound
            })
            .collect()
    }

    #[test]
    fn the_fold_is_the_direct_gram() {
        let (rows, d, k, nmax) = (64usize, 5usize, 3usize, 127u32);
        let xq = codes(rows * d, 127);
        let yq = codes(rows * k, 127);
        let shard = GramShard::from_quantized_codes(&xq, &yq, rows, d, k, nmax);

        // the same codes, folded by the definition
        let wz = d + k;
        let mut direct = vec![0i64; wz * wz];
        for r in 0..rows {
            for i in 0..wz {
                let xi = if i < d {
                    xq[r * d + i]
                } else {
                    yq[r * k + i - d]
                };
                for j in 0..wz {
                    let xj = if j < d {
                        xq[r * d + j]
                    } else {
                        yq[r * k + j - d]
                    };
                    direct[i * wz + j] += xi * xj;
                }
            }
        }
        for i in 0..d {
            for j in 0..d {
                assert_eq!(
                    shard.g[i * d + j],
                    direct[i * wz + j],
                    "G[{i}][{j}] is not apeiron's fold"
                );
            }
            for c in 0..k {
                assert_eq!(
                    shard.b[i * k + c],
                    direct[i * wz + d + c],
                    "B[{i}][{c}] is not the cross block of apeiron's fold"
                );
            }
        }
    }

    #[test]
    fn sharded_fold_equals_the_single_fold() {
        let (rows, d, k, nmax) = (97usize, 5usize, 3usize, 127u32);
        let xq = codes(rows * d, 127);
        let yq = codes(rows * k, 127);
        let whole = GramShard::from_quantized_codes(&xq, &yq, rows, d, k, nmax);
        for shards in [2usize, 3, 7, 16, 97] {
            let split = GramShard::from_quantized_codes_sharded(&xq, &yq, rows, d, k, nmax, shards);
            assert_eq!(split.g, whole.g, "{shards} shards changed G");
            assert_eq!(split.b, whole.b, "{shards} shards changed B");
            assert_eq!(
                split.rows, whole.rows,
                "{shards} shards changed the row count"
            );
        }
    }

    #[test]
    fn the_read_solves_the_ridge_normal_equations() {
        let (rows, d, k, nmax, lambda) = (64usize, 5usize, 3usize, 127u32, 1e-3f64);
        let xq = codes(rows * d, 127);
        let yq = codes(rows * k, 127);
        let shard = GramShard::from_quantized_codes(&xq, &yq, rows, d, k, nmax);
        let w = shard.solve_ridge(lambda);
        assert_eq!(w.len(), d * k);

        // (G/scale + lambda I) w must equal B/scale
        let scale = (rows as f64) * f64::from(nmax).powi(2);
        for i in 0..d {
            for c in 0..k {
                let mut acc = 0.0;
                for t in 0..d {
                    acc += (shard.g[i * d + t] as f64) / scale * w[t * k + c];
                }
                acc += lambda * w[i * k + c];
                let rhs = (shard.b[i * k + c] as f64) / scale;
                let tol = 1e-9 + 1e-6 * rhs.abs();
                assert!((acc - rhs).abs() <= tol, "row {i} col {c}: {acc} vs {rhs}");
            }
        }
    }
}

#[cfg(test)]
mod engine_shard_tests {
    //! The engine's calibration accumulator (`apeiron::learn::fold::stats::capture::Grams`) merges
    //! exactly, so the webtrainer coordinator can merge peers' engine shards the same way it merges
    //! `GramShard`s. This pins that the pinned apeiron carries `merge` + the wire form.
    use apeiron::learn::fold::stats::capture::Grams;
    use apeiron::learn::grad::model::Config;

    #[test]
    fn empty_engine_shards_merge_and_round_trip_the_wire() {
        let cfg = Config {
            n_layer: 1,
            n_head: 1,
            n_head_kv: 1,
            n_embd: 4,
            n_ff: 6,
            vocab: 8,
            head_dim: 4,
            eps: 1,
            rope_theta: 10_000.0,
        };
        let mut a = Grams::new(&cfg).unwrap();
        let b = Grams::new(&cfg).unwrap();
        a.merge(&b).unwrap();
        assert_eq!(Grams::from_wire(&a.to_wire()).unwrap(), a);
    }
}
