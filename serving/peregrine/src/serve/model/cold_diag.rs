//! Accounting and diagnostics for the cold-store gather: `ColdStats`, the survivor histogram, the
//! selector-variant A/B, and the block-cut gates (theta / L / centre / re-anchor).

use super::*;

/// Read-time gather accounting for the cold-store attention: how much of the KV the block-bound index
/// actually TOUCHED (survivor keys scored), vs the full O(n) scan it replaces. `built` is the boxes
/// read to build the index — amortized to WRITE time in a real system (each `kv_write` updates its
/// block's running box), so it is NOT hot-tier traffic; only `gathered` is the per-step cold-tier read.
#[derive(Default)]
pub struct ColdStats {
    pub gathered: std::sync::atomic::AtomicU64, // survivor keys scored (the cold-tier gather)
    pub total: std::sync::atomic::AtomicU64,    // full scan it replaces (Σ len over heads·layers)
    pub certified: std::sync::atomic::AtomicU64, // head-steps where the cheap gather PROVABLY kept the argmax
    pub headsteps: std::sync::atomic::AtomicU64, // head-steps evaluated (the certificate denominator)
    /// **How many blocks the cut actually kept, as a DISTRIBUTION.** Under `COLD_CUT=topk` this is a
    /// constant by construction (`keep_blocks` + anchors) and reports nothing; under `COLD_CUT=theta`
    /// it is the measurement that decides whether a sound gather is affordable at all.
    pub surv: SurvHist,
    /// `SEL_DIAG=1` only — the selector's RANKING quality against the true per-block score. Zero
    /// cost and zero effect when disarmed (see [`sel_diag_armed`]).
    pub diag: SelDiag,
    /// `POOL_DIAG=1` only — what a delta gather would actually fetch under OUR selector, rather
    /// than under the one coldkv measured. See [`PoolDiag`].
    pub pool: PoolDiag,
}

/// **The surviving-block distribution, per (layer, head, step).** A mean is not enough here: the question
/// `COLD_CUT=theta` is built to answer is whether a SOUND cut is affordable, and "affordable on average
/// while keeping everything on the steps that matter" is the failure mode a mean hides. So the full
/// histogram is carried (survivor counts are small integers, so it is exact, not a sketch) and the
/// quantiles are read off it.
///
/// Cost is three relaxed atomic adds per head-step, alongside the four the existing counters already do,
/// and it cannot change a served value.
///
// LOOP-EXEMPT: a dense array of RELAXED ATOMICS written from inside the attention pool, through `&self`.
// `Table::add`/`count` is the count face for a keyed histogram, and it is the right face for one built
// on a single thread — but it takes `&mut self`, so from `Pool::dispatch`'s shared closure it would need
// a `Mutex` (a lock per head-step in the parallel section, which is the defect `dec_measure_pr` was just
// removed for) or one table per executor plus a `fuse`. The key here is a small DENSE integer, not a
// coordinate, so the table's probe buys nothing over an index. This is the `av1_ec.rs` `&mut` exemption
// with a lock-free-write reason on top; it is a diagnostic, off the served value path.
pub struct SurvHist {
    /// `hist[n]` = head-steps that kept exactly `n` blocks; `hist[CAP]` is the overflow bucket
    /// (`n ≥ CAP`), reported rather than folded, because a non-zero overflow makes the quantiles a lower
    /// bound instead of a value.
    hist: Box<[std::sync::atomic::AtomicU64]>,
    /// Σ survivors and Σ blocks-considered, so "survivors as a fraction of the blocks that existed" is
    /// available without dividing two quantiles.
    sum: std::sync::atomic::AtomicU64,
    nblk: std::sync::atomic::AtomicU64,
    max: std::sync::atomic::AtomicU64,
}

impl SurvHist {
    /// Exact for any context up to `CAP · block` positions — 262 144 at the served `block = 64`. Past it
    /// the overflow bucket is what is reported.
    pub const CAP: usize = 4096;
    /// One head-step's outcome.
    pub fn record(&self, kept: usize, nblk: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        self.hist[kept.min(Self::CAP)].fetch_add(1, Relaxed);
        self.sum.fetch_add(kept as u64, Relaxed);
        self.nblk.fetch_add(nblk as u64, Relaxed);
        self.max.fetch_max(kept as u64, Relaxed);
    }
    /// `(head-steps, mean, p50, p95, max, mean nblk, overflow)` — `None` when nothing was recorded.
    /// The quantiles are the smallest count `q` with `cumulative(q) ≥ f·n`, i.e. the order statistic, not
    /// an interpolation.
    pub fn read(&self) -> Option<(u64, f64, u64, u64, u64, f64, u64)> {
        use std::sync::atomic::Ordering::Relaxed;
        let counts: Vec<u64> = self.hist.iter().map(|a| a.load(Relaxed)).collect();
        let n: u64 = counts.iter().sum();
        if n == 0 {
            return None;
        }
        let q = |f: f64| -> u64 {
            let need = (f * n as f64).ceil() as u64;
            let mut acc = 0u64;
            for (i, &c) in counts.iter().enumerate() {
                acc += c;
                if acc >= need.max(1) {
                    return i as u64;
                }
            }
            (counts.len() - 1) as u64
        };
        Some((
            n,
            self.sum.load(Relaxed) as f64 / n as f64,
            q(0.5),
            q(0.95),
            self.max.load(Relaxed),
            self.nblk.load(Relaxed) as f64 / n as f64,
            counts[Self::CAP],
        ))
    }
    /// Zero it — so a harness can report the DECODE window rather than prefill + decode. (The scalar
    /// counters are snapshot-and-subtract; a histogram cannot be subtracted, so it is reset instead.)
    pub fn reset(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        for a in self.hist.iter() {
            a.store(0, Relaxed);
        }
        self.sum.store(0, Relaxed);
        self.nblk.store(0, Relaxed);
        self.max.store(0, Relaxed);
    }
}

impl Default for SurvHist {
    fn default() -> Self {
        SurvHist {
            hist: (0..=Self::CAP)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            sum: std::sync::atomic::AtomicU64::new(0),
            nblk: std::sync::atomic::AtomicU64::new(0),
            max: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

/// One score variant's ranking record, in fixed point (×1e9) so the fold is a lock-free atomic add.
#[derive(Default)]
pub struct SelVariant {
    /// Σ Spearman ρ(variant score, true per-block max) over head-steps where ρ is defined, ×1e9.
    pub rho_sum: std::sync::atomic::AtomicI64,
    /// head-steps contributing to `rho_sum` (both rankings non-degenerate).
    pub rho_n: std::sync::atomic::AtomicU64,
    /// Σ BLOCK-RECALL@keep — |{true top-keep blocks} ∩ {selected}| / min(keep, nblk) — ×1e9.
    pub recall_sum: std::sync::atomic::AtomicI64,
    /// head-steps where the block holding the global true argmax position was SELECTED.
    pub hit: std::sync::atomic::AtomicU64,
    /// head-steps recorded (the `recall_sum`/`hit` denominator).
    pub n: std::sync::atomic::AtomicU64,
}

/// **The selector diagnostic (`SEL_DIAG=1`).** The served cut ranks blocks by the SOUND ball bound
/// `ub = (⟪q,μ_b⟫ + ‖q‖·r_b)·scale` and keeps the `keep_blocks` largest. `SparseSelection.ub_rank_is_not_score_rank`
/// (`SparseSelection.lean:291`) already FORBIDS that order being the score's order — it exhibits a
/// tight knot out-scoring a loose one while ranking below it — and `score_anchored_gather_keeps_argmax`
/// (`:305`) gives the sound alternative (a SCORE-anchored θ, never a rank). What the theorem does not
/// say is HOW BAD the rank is on this model at this depth, nor which of the bound's two terms carries
/// the damage. This measures exactly that, and nothing here changes what is served.
///
/// Three scores, ranked against the TRUE per-block max `max_{s∈b} ⟪q,k_s⟫·scale` (computed with the
/// identical i-outer f32 accumulation the gather scores survivors with, so it is the same object):
/// * `ub` — the served bound.
/// * `center` — `⟪q,μ_b⟫·scale`, the radius term DROPPED. **Not an upper bound** ⇒ not sound; that is
///   accepted here because this measures RANKING, and the certificate the soundness buys already reads
///   0.0% past 256 tokens (`STATE.md` § KV REPLACEMENT) so soundness is not being achieved operationally.
/// * `nodot` — `‖q‖·r_b·scale`, the radius term ALONE. `‖q‖` is one scalar shared by every block, so
///   this variant is query-content-free: it ranks blocks by their own HETEROGENEITY. Its ρ is the
///   direct measurement of how much query-independent noise the served `ub` is adding to `center`.
/// * `cross` — `⟪q_hi, μ_hi⟫ · ⟪q_lo, μ_lo⟫`, the head dimension split in half. The two-FRAME form of
///   the same summary: `NullReadout.nNorm_is_the_two_flaw_product` (`N z = readPlus z · readMinus z`)
///   with `readout_gram_nondegenerate` (the self-pairings vanish; only the cross-pairing carries) and
///   `one_flaw_is_blind` (a single frame has a nonzero kernel). A sum over all coordinates cannot tell
///   "relevant on both halves" from "relevant on one"; a product collapses when either reading is near
///   zero (`one_reading_zero_kills_the_norm`).
///   ⚠ **The half-split is DECLARED, not derived** — nothing says `c.hd`'s first half is a frame. It is
///   the cheapest two-frame probe available on this object, and a win at one split is not a result about
///   two-frame reads, only a reason to ask which split. ⚠ It is also NOT monotone in relevance: two
///   strongly NEGATIVE half-dots multiply to a large positive, so an anti-aligned block can rank top.
///   Reported as specified rather than repaired, so the number grades the stated score.
///
/// `center`/`nodot` are read off `ub`/`lb` with no extra state (`center = (ub+lb)/2`, `nodot = (ub−lb)/2`);
/// `cross` needs the centroid, so its two half-dots are accumulated in the ranking loop under the arm
/// flag only. All four are rank-compared, so the omitted positive `scale` factor on `cross` is inert.
// LOOP-EXEMPT: same reason as [`SurvHist`] — every counter below is a RELAXED ATOMIC accumulated from
// the attention pool through `&self`, which hashtrinity's `&mut`-taking count face cannot serve without
// a lock in the parallel section. The addresses are fixed struct fields, not keys, so there is no lookup
// to fold. `SEL_DIAG=1` only, and it never touches a served value.
#[derive(Default)]
pub struct SelDiag {
    /// `ub` — the served bound `⟪q,μ⟫ + ‖q‖r`.
    pub ub: SelVariant,
    /// `center` — `⟪q,μ⟫` alone (radius dropped; NOT sound).
    pub center: SelVariant,
    /// `nodot` — `‖q‖r` alone (query-content-free).
    pub nodot: SelVariant,
    /// `cross` — `⟪q_hi,μ_hi⟫·⟪q_lo,μ_lo⟫` over a declared half-split of the head dimension.
    pub cross: SelVariant,
    /// **`anchors` — THE RUN'S OWN NULL, and the column the other four must be read against.** The
    /// sink and the last block ride unconditionally (`ub_rank_is_not_score_rank` is why they are not
    /// the bound's to drop), so every variant's recall and argmax-hit start from whatever those two
    /// blocks alone deliver — and the last block is the LOCAL WINDOW, which holds the true argmax
    /// most of the time by recency. Without this row an argmax-hit of 90% is unreadable: it does not
    /// say whether the ranking found anything. `ρ` is undefined here (constant score) and prints NaN.
    pub anchors: SelVariant,
    /// Σ nblk over recorded head-steps (so the mean block count is reportable beside the ratios).
    pub nblk_sum: std::sync::atomic::AtomicU64,
}

/// `SEL_DIAG=1` in the environment — the diagnostic is COMPILED in but costs one relaxed bool load
/// per head-step unless armed.
pub fn sel_diag_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SEL_DIAG").map(|v| v == "1").unwrap_or(false))
}

static SEL_DIAG_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Arm/disarm the selector diagnostic. It is a per-head-step DENSE rescore, so a harness must arm it
/// around the DECODE window only — armed through a 32k prefill it would be O(depth²).
pub fn set_sel_diag_armed(on: bool) {
    SEL_DIAG_ARMED.store(
        on && sel_diag_enabled(),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Is the selector diagnostic live for this head-step?
pub fn sel_diag_armed() -> bool {
    SEL_DIAG_ARMED.load(std::sync::atomic::Ordering::Relaxed)
}

/// **`COLD_UB=ball|center` — WHICH SCORE THE LIVE BLOCK SELECTOR RANKS BY.** `ball` (the default, and
/// bit-for-bit today's behaviour) ranks by the sound Cauchy–Schwarz ball bound
/// `ub = (⟪q,μ_b⟫ + ‖q‖·r_b)·scale`; `center` ranks by `⟪q,μ_b⟫·scale` alone — the radius term
/// DROPPED, computed as `(ub+lb)/2` so it is the identical expression [`SelDiag`]'s `ub_center` row
/// was measured on.
///
/// **Why the arm exists.** `SparseSelection.ub_rank_is_not_score_rank` (`SparseSelection.lean:291`)
/// FORBIDS the cheap bound's ORDER being the score's order — it exhibits a tight knot out-scoring a
/// loose one while ranking below it, which is exactly the radius term promoting a heterogeneous block
/// over a well-aligned one. `SEL_DIAG=1` then measured how much that costs on this model: dropping the
/// radius beat the served bound on Spearman ρ and block-recall@8 at every depth measured, while the
/// radius ALONE ranks at ρ ≈ 0 (query-content-free noise — `‖q‖` is one scalar shared by every block,
/// so that term ranks blocks by their own heterogeneity and nothing about the query).
///
/// ⚠ **`center` IS NOT AN UPPER BOUND, so it forfeits the soundness `ball` buys** — the certificate
/// `score_anchored_gather_keeps_argmax` counts (`ColdStats::certified`) are still computed against the
/// true `ub`/`lb`, because that condition is sufficient for THIS gather whatever chose its set, but the
/// gather is no longer *selecting* by a bound. That is accepted only because the certificate already
/// reads **0.0% past 256 tokens** on the served path (`STATE.md` § KV REPLACEMENT), i.e. the guarantee
/// is not currently being achieved and so is not what is being given up.
///
/// ⚠ **A component win is not a gate win** (`STATE.md` failure mode 5): block-recall@8 grades a RANK,
/// the product grades DELIVERY. The default does not change on a ρ.
pub fn cold_ub_center() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("COLD_UB").as_deref() {
        Ok("center") => true,
        Ok("ball") | Err(_) => false,
        Ok(other) => panic!("COLD_UB={other:?} — expected `ball` (default) or `center`"),
    })
}

/// **`COLD_CUT=topk|theta` — WHETHER THE BLOCK CUT IS A RANK OR A SCORE.** `topk` is the default and is
/// bit-for-bit today's behaviour: keep the `keep_blocks` highest-scoring blocks. `theta` is the
/// SCORE-ANCHORED gather, and the survivor count becomes DATA-DEPENDENT.
///
/// **THE TWO THEOREMS, read at the source rather than paraphrased** (`SparseSelection.lean`):
///
/// * `ub_rank_is_not_score_rank` (`:291`) FORBIDS the deployed cut. It exhibits two keys in sound knots
///   where the first scores strictly higher and yet its knot's upper bound ranks strictly LOWER — a tight
///   local knot (radius 0) against a loose stale envelope (radius 2). Bound TIGHTNESS varies per block,
///   so a rank of the bounds can evict the true winner while keeping a loose loser. `topk` is that rank.
/// * `score_anchored_gather_keeps_argmax` (`:314`) gives the sound replacement and its hypotheses are
///   exactly two: `hball` (every key inside its own block's ball) and `hmlb : mlb ≤ ⟪q, k j⟫` — a lower
///   bound on the WINNER's score. Its conclusion is `mlb - L < ⟪q, c j⟫ + ‖q‖ * ρ j`: the winner's own
///   block clears the cut **for any sound ball, however loose**, because the proof runs
///   `mlb ≤ ⟪q,k j⟫ ≤ ub j` (`dot_ball_bound`) and never through the bound's rank.
///   `argmax_block_in_score_anchored_gather` (`:325`) is the same statement as set membership.
///
/// **`mlb` IS DISCHARGED, NOT ASSUMED.** `hmlb` needs a lower bound on the winner's score without knowing
/// the winner. `dot_ball_lower_bound` (`:50`) gives `⟪q,c_b⟫ − ‖q‖ρ_b ≤ ⟪q,k⟫` for EVERY key `k` in block
/// `b`, so each `lb_b` is below its own block's max, so `mlb = max_b lb_b` is below the global max — which
/// is the argmax's score. That is why the anchor is computable from the same `(μ, r)` the upper bound uses
/// and needs no exact key score. It is the identical quantity the certificate already called `τ`.
///
/// **THE RULE, and why `≥` and not `>`.** Keep `b` iff `ub_b ≥ mlb − L`, `L = `[`cold_l`]`` (default 0).
/// The theorem is stated at `0 < L` with a strict conclusion; at `L = 0` its own chain still gives
/// `mlb ≤ ub_j`, which is non-strict, so the non-strict keep is the correct `L = 0` rule and `L = 0` is
/// the strictly argmax-preserving cut. `L > 0` trades that guarantee for survivors at the rate
/// `missed_mass_bound` (`:88`) prices — `L` is a score-space slack in the SCALED units `ub`/`lb` carry
/// (post `1/√hd`), not a mass and not a count.
///
/// **⚠ `COLD_UB=center` AND `theta` ARE NOT COMPOSABLE, AND THIS IS THE RESOLUTION.** [`cold_ub_center`]
/// drops the radius term, so its score is not an upper bound on anything and a filter built from it
/// filters nothing soundly. Under `theta` the filter therefore reads the TRUE `ub`/`lb` whatever `COLD_UB`
/// says, and `COLD_UB` becomes INERT for selection. The composition "θ filters, then the centroid ranks
/// the survivors" is deliberately NOT implemented: ranking the survivors down to a budget is a rank cut
/// again, it re-admits `ub_rank_is_not_score_rank` at the second step, and it would destroy the one
/// property this arm exists to obtain. **The only dial that reduces survivors here is `L`**, which is
/// priced by a theorem. (And when `θ` keeps every block, that hybrid is pointwise the `topk`+`center` arm
/// already shipped, so nothing is lost by refusing it.)
///
/// **⚠ UNDER `theta` THE `certified` COLUMN IS A TAUTOLOGY.** The certificate counts head-steps where
/// `dropped_max_ub ≤ τ`, and `theta` drops exactly the blocks with `ub < mlb − L ≤ τ`. So `certified`
/// reading ~100% under `theta` VALIDATES THE IMPLEMENTATION and measures nothing about the gather; it is
/// the null control for this arm, not a result. What the arm has to be judged on is the SURVIVOR
/// DISTRIBUTION ([`ColdStats::surv`]) and delivered recall.
pub fn cold_cut_theta() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("COLD_CUT").as_deref() {
        Ok("theta") => true,
        Ok("topk") | Err(_) => false,
        Ok(other) => panic!("COLD_CUT={other:?} — expected `topk` (default) or `theta`"),
    })
}

/// **`COLD_L=<f64>` — the score-anchored gather's slack, `θ = mlb − L`.** Default `0`, the strictly
/// argmax-preserving rule (see [`cold_cut_theta`]). Read once; only `COLD_CUT=theta` consumes it.
///
/// **`L` IS A THEOREM'S PARAMETER, NOT A TUNED CONSTANT.** It is the `L` of
/// `SparseSelection.score_anchored_gather_keeps_argmax`, whose hypothesis is `hL : 0 < L` and whose
/// conclusion is that the winner's own block clears `mlb − L`; and the price of raising it is
/// `SparseSelection.missed_mass_bound`, which converts a score cut `θ` into a softmax-mass bound
/// `n·e^{θ−m}` at the softmax's own exponential rate. So the dial has a derivation on both sides: what it
/// buys (survivors) and what it can cost (mass), with `L = 0` the end where nothing is given up
/// (`SparseSelection.dot_ball_bound` is non-strict, so the `L = 0` keep is `≥`).
///
/// Units are the SCALED score's (`ub`/`lb` carry the `1/√hd` factor), so `L` is comparable to a logit
/// gap and not to a softmax mass. Negative is a refusal: `L < 0` would cut ABOVE the anchor and drop the
/// argmax's own block, which is the one thing the arm exists to make impossible.
pub fn cold_l() -> f64 {
    static L: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *L.get_or_init(|| match std::env::var("COLD_L") {
        Err(_) => 0.0,
        Ok(s) => {
            let v: f64 = s.trim().parse().unwrap_or_else(|_| panic!("COLD_L={s:?} — expected a finite f64 ≥ 0"));
            assert!(v.is_finite() && v >= 0.0, "COLD_L={s:?} — expected a finite f64 ≥ 0 (negative would drop the argmax's own block)");
            v
        }
    })
}

/// **The block cut, both arms in ONE place: which score is ranked, and the floor it is cut at.** Returns
/// `(score, floor)`; the caller's predicate is `bi == 0 || bi == last || score[bi] >= floor` (block 0 is
/// the attention sink and the last block IS the local window — `ub_rank_is_not_score_rank` is why neither
/// is the bound's to drop). Flags are ARGUMENTS, not `env` reads, so a test exercises the served
/// predicate itself instead of a copy of it.
///
/// * `theta = false` — `topk`: the `keep_blocks`-th largest score is the floor (`-inf` when the budget
///   cannot bind), and `center` chooses whether that score is the sound `ub` or `⟪q,μ⟫` alone.
/// * `theta = true` — the score-anchored cut: the score is the TRUE `ub` regardless of `center` (see
///   [`cold_cut_theta`]) and the floor is `mlb − L` with `mlb = max_b lb_b`. `keep_blocks` is not read:
///   the survivor count is derived, which is the whole point of the arm.
pub(crate) fn cold_cut<'a>(
    ub: &'a [f64],
    lb: &[f64],
    keep_blocks: usize,
    theta: bool,
    l: f64,
    center: bool,
) -> (std::borrow::Cow<'a, [f64]>, f64) {
    let nblk = ub.len();
    if theta {
        let mlb = lb.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        return (std::borrow::Cow::Borrowed(ub), mlb - l);
    }
    let score: std::borrow::Cow<[f64]> = if center {
        std::borrow::Cow::Owned((0..nblk).map(|bi| 0.5 * (ub[bi] + lb[bi])).collect())
    } else {
        std::borrow::Cow::Borrowed(ub)
    };
    let floor = if nblk > keep_blocks {
        let mut v = score.to_vec();
        v.sort_unstable_by(|a, b| b.total_cmp(a));
        v[keep_blocks - 1]
    } else {
        f64::NEG_INFINITY
    };
    (score, floor)
}

/// **`COLD_ANCHOR=off|on` — AT WHAT RELATIVE DISTANCE THE SURVIVING BLOCKS ARE SCORED.** `off` is the
/// default and is bit-for-bit today's behaviour.
///
/// **The problem it addresses, stated precisely, because the obvious version of it is wrong.** RoPE is
/// RELATIVE: with `q` roped at `i` and `k` roped at `j`, `⟪R(iθ)q, R(jθ)k⟫ = ⟪q, R((j−i)θ)k⟫`, so the
/// score depends on `j − i` and NOT on the magnitude of `i`. A query at 900 000 reading a key at
/// 899 000 is at relative distance 1000 and is IN distribution. Absolute position magnitude is not the
/// defect. What IS out of distribution is the RELATIVE distance the *gather* creates: `cold_attn_head_into`
/// keeps the sink, the local window and the `keep_blocks` heaviest interior blocks, and an interior
/// block that survives from position 8 000 while the query sits at 900 000 is presented to the model at
/// a relative offset of 892 000 — far past the 32 768 it was trained on.
///
/// **The composition.** Because RoPE is a rotation, moving a stored key to another position is another
/// rotation: the key stored at `s` is scored as if it sat at `t` by rotating it through `(t−s)θ`. This
/// arm does that, with three decisions stated rather than tuned:
///
/// 1. **THE LAYOUT IS COMPACTED, and it is the only choice that is not a parameter.** The surviving
///    interior blocks are packed adjacently, in their original order, ending immediately behind the
///    local (last) block. Within a block every key takes the SAME shift, so within-block relative
///    order is exact; between blocks, nearest-in-original-position ends up nearest to the query. The
///    shift is therefore always a whole multiple of `block` (only the last block can be partial, and
///    it never moves), which is what lets the rotation tables be shared — see [`ColdAnchor`].
/// 2. **THE SINK AND THE LOCAL BLOCK KEEP THEIR TRUE OFFSETS.** Block 0 rides unconditionally as an
///    attention sink and the last block IS the local window; moving either would change the one part
///    of the read that is already in distribution.
/// 3. **THE TRAINED SPAN IS NOT A CASE THAT ARISES, and no constant clamps it.** After compaction every
///    gathered interior key sits within `(keep_blocks + 1)·block` of the query — 576 positions at the
///    served `keep 8 / block 64`. The only offset that can exceed the trained span is block 0's, by
///    rule 2. If `keep_blocks·block` were ever set past the trained span the rule is unchanged (pack
///    adjacently, no clamp); there is no tuned constant here to sweep.
///
/// **THE ROTATION IS APPLIED TO THE QUERY, NOT TO THE STORED KEYS, AND THAT IS A PRECISION DECISION.**
/// `⟪q, R(Δθ)k⟫ = ⟪R(−Δθ)q, k⟫` because a rotation is orthogonal, so its transpose is its inverse. Both
/// sides are the same real number; the two implementations are not. Rotating the KEYS means
/// dequantising an int8 code, rotating, and re-quantising against a fresh absmax scale — a second
/// quantisation of an already-quantised value, on the payload. Rotating the QUERY touches nothing in
/// the store: it is `hd/2` plane rotations of an f64 vector per (surviving block, head), the codes and
/// their scales are read exactly as the `off` arm reads them, and the arithmetic that follows is the
/// unchanged `sc32` accumulation. It is also the cheaper side (one `hd`-vector per query-head versus
/// `block·hd` per kv-head). `cold_anchor_requantising_the_keys_costs_precision` measures the size of
/// what this avoids rather than asserting it is small.
///
/// **WHAT `on` FORFEITS, said plainly.** `AttentionSpinor.sparse_exact_on_support` is the law the `off`
/// gather satisfies: the softmax over the survivors is EXACT, so gathering fewer blocks changes what is
/// summed and never how it is summed. Re-anchoring changes the SCORES of the survivors, so the read is
/// no longer full attention restricted to a support — it is a different attention, and that theorem
/// stops applying. `SparseSelection.ball_gather_complete` is untouched: SELECTION runs first, on the
/// stored absolute-position geometry, so the balls bound the keys they were built from and `COLD_UB`
/// keeps its meaning. The argmax certificate (`score_anchored_gather_keeps_argmax`) is computed from
/// those same pre-anchor bounds and therefore describes the SELECTION, not the scores that were
/// summed — under `on` it is not a statement about this read. It already reads 0.0% past 256 tokens on
/// the served path, so nothing measured is being given up.
///
/// ⚠ **NO LAW IN ANY OF THE FOUR CORPORA STATES RoPE's RELATIVE-SHIFT PROPERTY** (`prior-art.sh
/// re-rotat` and `relative distance` both print nothing), so this arm's legitimacy rests on an f64
/// identity check (`cold_anchor_query_rotation_is_the_key_rotation`), not on a rung-1 theorem. Rung 1
/// is OWED if the arm pays.
pub fn cold_anchor_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("COLD_ANCHOR").as_deref() {
        Ok("on") => true,
        Ok("off") | Err(_) => false,
        Ok(other) => panic!("COLD_ANCHOR={other:?} — expected `off` (default) or `on`"),
    })
}

/// **The re-anchor rotation tables — `R(k·block·θ)` for every whole-block shift `k` a step can need.**
///
/// Built ONCE per token (or per prefill batch) and read by every (layer, head): the rotation depends
/// only on `(hd, theta, shift)`, exactly as [`rope_table`] is position-dependent but LAYER-independent.
/// Per-head-step construction was the alternative and it is what makes the naive form unaffordable —
/// ~10 tables × 14 heads × 24 layers of `hd/2` transcendentals per token, the same cost `rope_table`'s
/// own comment records paying once and stopping.
///
/// Every shift is a whole multiple of `block` because the compacted layout moves only FULL interior
/// blocks (the last block is the only partial one and it never moves), so `tabs[k]` covers shift
/// `k·block` and the table is `⌈len/block⌉ + 1` rows deep.
pub struct ColdAnchor {
    pub(crate) block: usize,
    /// `tabs[k]` = `rope_table(hd, theta, k*block)` — asserted equal to it, not assumed
    /// (`cold_anchor_matches_rope_table`).
    pub(crate) tabs: Vec<Vec<(f64, f64)>>,
}

impl ColdAnchor {
    /// `Some` iff `COLD_ANCHOR=on`; `None` is the default arm and costs one cached bool.
    pub fn for_span(c: &Config, block: usize, maxpos: usize) -> Option<ColdAnchor> {
        cold_anchor_on().then(|| ColdAnchor::build(c.hd, c.theta, block, maxpos))
    }
    /// The flag-free constructor, so a test can build one without touching the process environment.
    pub(crate) fn build(hd: usize, theta: f32, block: usize, maxpos: usize) -> ColdAnchor {
        let block = block.max(1);
        let kmax = (maxpos + 1).div_ceil(block);
        let d2 = hd / 2;
        // `rope_table`'s OWN inverse-frequency expression, hoisted out of the per-`k` loop — same f32
        // intermediate, same cast, so `tabs[k]` is bit-equal to `rope_table(hd, theta, k*block)`.
        let invf: Vec<f64> = (0..d2)
            .map(|j| ((-2.0 * j as f32 / hd as f32) * theta.ln()).exp() as f64)
            .collect();
        let tabs = (0..=kmax)
            .map(|k| {
                let d = (k * block) as f64;
                invf.iter()
                    .map(|&f| {
                        let ang = d * f;
                        (ang.cos(), ang.sin())
                    })
                    .collect()
            })
            .collect();
        ColdAnchor { block, tabs }
    }
    /// `out = R(−k·block·θ)·q` — the TRANSPOSE of [`cpu_rope_cached`], pair `(j, j+hd/2)` with the
    /// frequency of index `j`, which is the pairing `rope_table` itself indexes by. Scoring a key
    /// stored at `s` against this is scoring it as if it sat at `s + k·block`.
    pub(crate) fn unrotate_into(&self, k: usize, q: &[f64], out: &mut [f64]) {
        let d2 = q.len() / 2;
        let tab = &self.tabs[k];
        for (j, &(cs, sn)) in tab.iter().enumerate().take(d2) {
            let (x0, x1) = (q[j], q[j + d2]);
            out[j] = x0 * cs + x1 * sn;
            out[j + d2] = x1 * cs - x0 * sn;
        }
    }
}

/// Average (mid-)ranks, 1-based, ties sharing their mean — the tie handling Spearman requires and the
/// same convention `serve::auroc` uses for Mann–Whitney.
fn avg_ranks(v: &[f64]) -> Vec<f64> {
    let n = v.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_unstable_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0f64; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && v[idx[j]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j - 1) as f64 / 2.0 + 1.0;
        for &k in &idx[i..j] {
            r[k] = avg;
        }
        i = j;
    }
    r
}

/// Spearman ρ = Pearson on average ranks. `None` when either side is constant (ρ undefined, not 0).
fn spearman(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.len() < 2 || a.len() != b.len() {
        return None;
    }
    let (ra, rb) = (avg_ranks(a), avg_ranks(b));
    let n = a.len() as f64;
    let (ma, mb) = (ra.iter().sum::<f64>() / n, rb.iter().sum::<f64>() / n);
    let (mut num, mut da, mut db) = (0f64, 0f64, 0f64);
    for i in 0..a.len() {
        let (x, y) = (ra[i] - ma, rb[i] - mb);
        num += x * y;
        da += x * x;
        db += y * y;
    }
    if da <= 0.0 || db <= 0.0 {
        return None;
    }
    Some(num / (da * db).sqrt())
}

/// Score one variant against the truth and fold the record in. `sel_v` reproduces the served rule
/// exactly — sink and last block ride unconditionally, everything else clears the keep-th largest
/// score — so the three variants differ in the SCORE and in nothing else.
pub(crate) fn sel_diag_record(
    v: &SelVariant,
    score: Option<&[f64]>,
    truth: &[f64],
    keep: usize,
    top_true: &[usize],
    amax_bi: usize,
) {
    use std::sync::atomic::Ordering::Relaxed;
    let nblk = truth.len();
    let last = nblk - 1;
    // `score = None` is the ANCHORS-ONLY null: no ranking at all, only the two unconditional blocks.
    let floor = match score {
        Some(s) if nblk > keep => {
            let mut s = s.to_vec();
            s.sort_unstable_by(|a, b| b.total_cmp(a));
            s[keep - 1]
        }
        Some(_) => f64::NEG_INFINITY,
        None => f64::INFINITY,
    };
    let sel = |bi: usize| bi == 0 || bi == last || score.is_some_and(|s| s[bi] >= floor);
    if let Some(r) = score.and_then(|s| spearman(s, truth)) {
        v.rho_sum.fetch_add((r * 1e9) as i64, Relaxed);
        v.rho_n.fetch_add(1, Relaxed);
    }
    let hit_n = top_true.iter().filter(|&&bi| sel(bi)).count();
    v.recall_sum
        .fetch_add((hit_n as f64 / top_true.len() as f64 * 1e9) as i64, Relaxed);
    if sel(amax_bi) {
        v.hit.fetch_add(1, Relaxed);
    }
    v.n.fetch_add(1, Relaxed);
}

// ═══════════════ POOL_DIAG — does fold's own selector carry over? ═══════════════

/// **The number that decides whether the delta gather is worth porting.**
///
/// coldkv measured 89.93% one-step carryover and cut host traffic 19.5× by re-fetching only the
/// misses ([`crate::serve::model::kvpool::KvPool`], Sanguine
/// `ColdTierDecode.delta_serve_is_exact`). But that was ITS selector — a whitened sign signature
/// over pre-RoPE keys. Ours is a different object: the Cauchy–Schwarz ball bound
/// `ub = (⟪q,μ_b⟫ + ‖q‖r_b)·scale` over per-block centroids, with the sink and the local window
/// riding unconditionally. Two selectors can agree on accuracy and disagree completely on
/// STABILITY, and stability is the whole value of a pool: a selection that jumps every token makes
/// the delta gather cost exactly what the full gather costs, while staying — by
/// `delta_serve_is_exact` — equally correct.
///
/// So this measures ours rather than assuming coldkv's transfers. Per (layer, head) it runs the
/// real allocator against the real kept set and reports what the pool would actually fetch.
/// `POOL_DIAG=1` arms it; disarmed it is one relaxed atomic load and nothing else.
pub struct PoolDiag {
    /// blocks the pool already held, summed over head-steps
    pub hits: std::sync::atomic::AtomicU64,
    /// blocks that had to cross the link
    pub misses: std::sync::atomic::AtomicU64,
    /// head-steps that contributed (the denominator for a per-step mean)
    pub steps: std::sync::atomic::AtomicU64,
    /// head-steps whose kept set OUTGREW the pool, forcing a resize. `cold_cut`'s floor is the
    /// k-th largest selection score, so ties admit more than `keep_blocks`, and the budget is not
    /// a hard bound on |kept|. Each resize drops that head's history, which UNDERSTATES carryover
    /// — so a nonzero count here is a caveat on the number beside it, not a footnote.
    pub resizes: std::sync::atomic::AtomicU64,
    /// one pool per (layer, head); `None` until armed and sized.
    pub pools: std::sync::Mutex<Vec<crate::serve::model::kvpool::KvPool>>,
}

impl Default for PoolDiag {
    fn default() -> Self {
        PoolDiag {
            hits: Default::default(),
            misses: Default::default(),
            steps: Default::default(),
            resizes: Default::default(),
            pools: std::sync::Mutex::new(Vec::new()),
        }
    }
}

fn pool_diag_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("POOL_DIAG")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

static POOL_DIAG_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Process-wide `[hits, misses, head-steps]`, the shape `COLD_ACCOUNT` uses and for the same
/// reason: `ColdStats` is per-decode-state, so a harness spanning sessions cannot read it.
pub static POOL_TOTALS: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// `(carryover, blocks fetched per head-step, resizes)` across the whole process, or `None` if
/// `POOL_DIAG` never armed — which a report must print as UNARMED, never as zero.
pub fn pool_report() -> Option<(f64, f64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let (h, m, s) = (
        POOL_TOTALS[0].load(Relaxed),
        POOL_TOTALS[1].load(Relaxed),
        POOL_TOTALS[2].load(Relaxed),
    );
    if s == 0 || h + m == 0 {
        return None;
    }
    Some((
        h as f64 / (h + m) as f64,
        m as f64 / s as f64,
        POOL_TOTALS[3].load(Relaxed),
    ))
}

/// Arm/disarm the pool diagnostic. Like [`set_sel_diag_armed`], a harness arms it around the
/// DECODE window: carryover between prefill chunks is not the quantity — the quantity is how much
/// of THIS token's selection the previous TOKEN already had.
pub fn set_pool_diag_armed(on: bool) {
    POOL_DIAG_ARMED.store(
        on && pool_diag_enabled(),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Is the pool diagnostic live for this head-step?
pub fn pool_diag_armed() -> bool {
    POOL_DIAG_ARMED.load(std::sync::atomic::Ordering::Relaxed)
}

impl PoolDiag {
    /// Feed one head-step's kept block list through the real allocator.
    ///
    /// `capacity` is the pool size in blocks and must satisfy `P ≥ |kept|` —
    /// `victims_suffice_iff_pool_covers_shortlist`, asserted inside `plan`. The caller passes the
    /// budget it actually gathered with, so a run cannot quietly measure a pool it could not
    /// afford.
    pub fn observe(
        &self,
        l: usize,
        hh: usize,
        heads: usize,
        nblocks: u32,
        capacity: u32,
        kept: &[u32],
    ) {
        use std::sync::atomic::Ordering::Relaxed;
        let idx = l * heads + hh;
        let mut g = match self.pools.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        while g.len() <= idx {
            g.push(crate::serve::model::kvpool::KvPool::new(capacity, nblocks));
        }
        // `plan` refuses a kept set larger than the pool — that refusal IS
        // victims_suffice_iff_pool_covers_shortlist, and it is right. Grow rather than crash a
        // benchmark, and COUNT it: a resize drops this head's residency, so it understates
        // carryover, and a run with many of them is reporting a pool it kept having to enlarge.
        if (kept.len() as u32) > g[idx].capacity() {
            g[idx] = crate::serve::model::kvpool::KvPool::new(kept.len() as u32, nblocks);
            self.resizes.fetch_add(1, Relaxed);
            POOL_TOTALS[3].fetch_add(1, Relaxed);
        }
        let before = (g[idx].hits, g[idx].misses);
        g[idx].plan(kept);
        let (dh, dm) = (g[idx].hits - before.0, g[idx].misses - before.1);
        drop(g);
        self.hits.fetch_add(dh, Relaxed);
        self.misses.fetch_add(dm, Relaxed);
        self.steps.fetch_add(1, Relaxed);
        POOL_TOTALS[0].fetch_add(dh, Relaxed);
        POOL_TOTALS[1].fetch_add(dm, Relaxed);
        POOL_TOTALS[2].fetch_add(1, Relaxed);
    }

    /// `(carryover, blocks fetched per head-step)` — the two numbers the port turns on, or `None`
    /// if nothing was observed.
    pub fn report(&self) -> Option<(f64, f64)> {
        use std::sync::atomic::Ordering::Relaxed;
        let (h, m, s) = (
            self.hits.load(Relaxed),
            self.misses.load(Relaxed),
            self.steps.load(Relaxed),
        );
        if s == 0 || h + m == 0 {
            return None;
        }
        Some((h as f64 / (h + m) as f64, m as f64 / s as f64))
    }
}
