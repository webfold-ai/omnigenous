//! **COLD-STORE ATTENTION** — the ball-index two-tier gather: block bounds select the heavy
//! blocks, softmax stays exact on the support, the hot tier stays O(budget).

use super::*;

/// As [`cpu_hidden`] but the SPARSE read finds its heavy keys through a per-block **ball index** instead
/// of scanning all of K — the two-tier gather. Per (layer, kv-head) the positions are blocked (`block`);
/// each block carries a centroid+radius summary `(μ, r=max‖k−μ‖)` (built at write time in a real system).
/// For query `q`, Cauchy-Schwarz bounds every key in the block: `q·k ∈ [q·μ−‖q‖r, q·μ+‖q‖r]`.
///
/// The gate is a **bounded** gather — the `keep_blocks` heaviest blocks by upper bound (+ sink + window),
/// a fixed budget ⇒ flat cold-tier cost. Dropping the tail is low-MASS error (`bounded_support_gap` §10),
/// not always argmax-provable: most heads are DIFFUSE, so a purely sound gather cannot shrink the read
/// (measured — it keeps ~everything). The ball bound instead yields a per-step **certificate**: when every
/// dropped block's UB ≤ `τ = max_block(lower bound)`, the cheap gather provably kept the argmax
/// (`SparseSelection.score_anchored_gather_keeps_argmax` — the needle is retained exactly). Retrieval
/// heads certify; diffuse heads don't, but their dropped mass is thin. `stats` records the gather volume
/// and the certified fraction. The full KV never enters the hot path.
#[allow(clippy::too_many_arguments)]
pub fn cpu_hidden_cold(
    m: &Model,
    st: &mut CpuState,
    pos: usize,
    tok: usize,
    block: usize,
    keep_blocks: usize,
    stats: &ColdStats,
) -> Vec<f64> {
    use std::sync::atomic::Ordering::Relaxed;
    let c = &m.cfg;
    let rope = rope_table(c.hd, c.theta, pos);
    let mut x: Vec<f64> = (0..c.hidden)
        .map(|k| m.embed.cpu[tok * c.hidden + k] as f64)
        .collect();
    for (l, lw) in m.layers.iter().enumerate() {
        let h = cpu_rms(&x, &lw.ln1, c.eps);
        let mut qkv = cpu_matvec(&lw.qkv, &h);
        if let Some(b) = &lw.qkv_bias {
            for (v, &bb) in qkv.iter_mut().zip(b) {
                *v += bb as f64;
            }
        }
        let (qn, kn) = (c.nh * c.hd, c.nkv * c.hd);
        if let (Some(qg), Some(kg)) = (&lw.q_norm, &lw.k_norm) {
            cpu_qk_norm(&mut qkv, qg, kg, c.nh, c.nkv, c.hd, c.eps);
        }
        cpu_rope_cached(&mut qkv[0..qn], c.nh, c.hd, &rope);
        cpu_rope_cached(&mut qkv[qn..qn + kn], c.nkv, c.hd, &rope);
        for hh in 0..c.nkv {
            let kh: Vec<f64> = (0..c.hd).map(|i| qkv[qn + hh * c.hd + i]).collect();
            let vh: Vec<f64> = (0..c.hd).map(|i| qkv[qn + kn + hh * c.hd + i]).collect();
            st.kv_write(l, pos, hh, c.hd, c.nkv, &kh, &vh);
        }
        let scale = 1.0 / (c.hd as f64).sqrt();
        let group = c.nh / c.nkv;
        let len = pos + 1;
        let nblk = len.div_ceil(block);
        let mut att = vec![0f64; qn];
        let aptr = apeiron::map::hashtrinity::par::SendPtr(att.as_mut_ptr());
        let (gath, totl, cert, hs) = (
            &stats.gathered,
            &stats.total,
            &stats.certified,
            &stats.headsteps,
        );
        apeiron::map::hashtrinity::par::Pool::global().dispatch(c.nh, |hh| {
            let att_h = unsafe { std::slice::from_raw_parts_mut(aptr.add(hh * c.hd), c.hd) };
            let kvh = hh / group;
            let q = &qkv[hh * c.hd..hh * c.hd + c.hd];
            // per-block SOUND ball bound (Cauchy-Schwarz) from a centroid+radius summary — tighter than
            // an axis-aligned box in high-d and half the footprint (hd+1 vs 2·hd). μ = mean key, r =
            // max‖k−μ‖ over the block; then q·k ∈ [q·μ − ‖q‖r, q·μ + ‖q‖r] for EVERY key in the block
            // (ball_gather_complete). Built here from the int8 codes; live, μ,r update at kv_write.
            let qnorm = (0..c.hd).map(|i| q[i] * q[i]).sum::<f64>().sqrt();
            let mut ub = vec![f64::NEG_INFINITY; nblk];
            let mut lb = vec![f64::NEG_INFINITY; nblk];
            for bi in 0..nblk {
                let (b0, b1) = (bi * block, ((bi + 1) * block).min(len));
                let n = (b1 - b0) as f64;
                let mut mu = vec![0f64; c.hd];
                for (i, mui) in mu.iter_mut().enumerate() {
                    let base = (kvh * c.hd + i) * kv_cap();
                    let mut acc = 0.0;
                    for s in b0..b1 {
                        acc += st.kc[l][base + s] as f64 * st.ks[l][s * c.nkv + kvh] as f64;
                    }
                    *mui = acc / n;
                }
                let mut r2 = 0f64;
                for s in b0..b1 {
                    let ksc = st.ks[l][s * c.nkv + kvh] as f64;
                    let mut d2 = 0f64;
                    for (i, &mui) in mu.iter().enumerate() {
                        let e = st.kc[l][(kvh * c.hd + i) * kv_cap() + s] as f64 * ksc - mui;
                        d2 += e * e;
                    }
                    r2 = r2.max(d2);
                }
                let qmu: f64 = (0..c.hd).map(|i| q[i] * mu[i]).sum();
                let rad = qnorm * r2.sqrt();
                ub[bi] = (qmu + rad) * scale;
                lb[bi] = (qmu - rad) * scale;
            }
            let last = nblk - 1;
            // PRIMARY = BOUNDED gather: the `keep_blocks` heaviest blocks by UB (+ sink + window). Fixed
            // budget ⇒ flat cold-tier cost; the dropped tail is low MASS, so softmax error is bounded
            // (`bounded_support_gap` §10), not necessarily argmax-provable — most heads are diffuse.
            // Through the SAME `cold_cut` the live path uses, pinned to this function's own arm
            // (`topk`, sound `ub`, no `COLD_L`): one cut expression in the tree, and this reference
            // path stays bit-identical because that call returns `Cow::Borrowed(&ub)` and the identical
            // kth-largest floor. The flags are deliberately NOT read here — this is the O(depth²)
            // reference reader with no live callers, not a served path.
            let (selscore, floor) = cold_cut(&ub, &lb, keep_blocks, false, 0.0, false);
            let sel = |bi: usize| bi == 0 || bi == last || selscore[bi] >= floor;
            // CERTIFICATE (not a gate): τ = the best GUARANTEED score (max lower bound). If EVERY dropped
            // block's UB ≤ τ, this cheap gather provably kept the argmax (score_anchored_gather_keeps_argmax
            // — the needle, argmax for its own query, is retained exactly). Retrieval heads certify; diffuse
            // heads don't, but there the dropped mass is thin. Count coverage, don't escalate.
            let tau = lb.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let dropped_max_ub = (0..nblk)
                .filter(|&bi| !sel(bi))
                .map(|bi| ub[bi])
                .fold(f64::NEG_INFINITY, f64::max);
            if dropped_max_ub <= tau {
                cert.fetch_add(1, Relaxed);
            }
            hs.fetch_add(1, Relaxed);
            // EXACT softmax over the gathered survivor positions only
            let mut mx = f64::NEG_INFINITY;
            let mut sc = vec![(0usize, 0f64); 0];
            for bi in 0..nblk {
                if !sel(bi) {
                    continue;
                }
                let (b0, b1) = (bi * block, ((bi + 1) * block).min(len));
                for s in b0..b1 {
                    let mut dot = 0f64;
                    for (i, &qi) in q.iter().enumerate() {
                        dot += qi * st.kc[l][(kvh * c.hd + i) * kv_cap() + s] as f64;
                    }
                    let z = dot * st.ks[l][s * c.nkv + kvh] as f64 * scale;
                    mx = mx.max(z);
                    sc.push((s, z));
                }
            }
            gath.fetch_add(sc.len() as u64, Relaxed);
            totl.fetch_add(len as u64, Relaxed);
            let mut tot = 0f64;
            for (_, z) in &sc {
                tot += fast_exp((*z - mx) as f32) as f64;
            }
            let mut ah32 = vec![0f32; c.hd];
            for (s, z) in &sc {
                let p = (fast_exp((*z - mx) as f32) as f64 / tot * st.vs[l][s * c.nkv + kvh] as f64)
                    as f32;
                let vrow =
                    &st.vc[l][(kvh * kv_cap() + s) * c.hd..(kvh * kv_cap() + s) * c.hd + c.hd];
                for (a, &vb) in ah32.iter_mut().zip(vrow) {
                    *a += p * vb as f32;
                }
            }
            for (a, &v) in att_h.iter_mut().zip(&ah32) {
                *a = v as f64;
            }
        });
        let o = cpu_matvec(&lw.o, &att);
        for i in 0..c.hidden {
            x[i] += o[i];
        }
        let h2 = cpu_rms(&x, &lw.ln2, c.eps);
        let d = cpu_ffn(c, lw, l, &h2);
        for i in 0..c.hidden {
            x[i] += d[i];
        }
    }
    cpu_rms(&x, &m.final_norm, c.eps)
}

/// One decode step with the cold-store (block-bound gather) attention. Same embed/projections/MLP/norm
/// as the softmax forward; only the READ path changes (the full KV lives in the cold tier, the index
/// finds the heavy blocks). `stats` accumulates the gather volume across the call.
pub fn cpu_step_cold(
    m: &Model,
    st: &mut CpuState,
    pos: usize,
    tok: usize,
    block: usize,
    keep_blocks: usize,
    stats: &ColdStats,
) -> Vec<f64> {
    let xf = cpu_hidden_cold(m, st, pos, tok, block, keep_blocks, stats);
    apply_lm(m, &xf)
}

/// The cold decode carrying its own **write-time-amortized** ball index — the production cold-store
/// state. Full int8 KV lives in `cpu` (the cold tier, never compressed below the distinct-binding
/// count — `RidgeFiltration.over_capacity_crosstalk`); the index is per (layer, kv-head, block) a ball
/// summary `(μ, r)` computed ONCE when the block fills (its int8 codes freeze) rather than rebuilt each
/// step. `Song/Table.merge_is_state_fold` + `Foundation.state_spine_step`: folding each block's summary
/// in as it seals gives the SAME accumulator as any per-step rebuild — so the gather set, and the EXACT
/// softmax over its survivors (`AttentionSpinor.sparse_exact_on_support`; tail error bounded by dropped
/// mass, `bounded_support_gap` §10), match `cpu_step_cold` while the ranking drops from O(context) to
/// O(context/block) per step. The substrate updates as the walker moves (`kv_write` → seal). μ/r are
/// f32 (the hd+1-float footprint) and drive only *selection* — the softmax reads the real codes — so
/// the f32 rounding can only ever shift a borderline block, never the exactness over whoever survives.
pub struct ColdDecode {
    /// The full int8 KV (the cold tier).
    pub cpu: CpuState,
    mu: Vec<f32>, // [((l*nkv+kvh)*maxblk + b)*hd + i]  sealed-block centroid
    rr: Vec<f32>, // [ (l*nkv+kvh)*maxblk + b ]          sealed-block radius max‖k−μ‖
    maxblk: usize,
    /// Positions per block (the ball granularity).
    pub block: usize,
    /// Heaviest blocks gathered per query (+ sink + local window ride unconditionally).
    pub keep_blocks: usize,
    /// Gather-volume / certificate counters across the run.
    pub stats: ColdStats,
    /// The file-backed cold tier (`SERVEFOLD_COLD_DISK=<dir>`). `None` — the default — is the
    /// RAM tier, byte-for-byte the pre-tier behaviour (D3's standing null control).
    pub tier: Option<ColdTier>,
}

impl ColdDecode {
    /// A cold decode over `block`-position balls, gathering the `keep_blocks` heaviest per query. Index
    /// sized to the current `kv_cap()`; set it (`set_kv_cap`) to the target context before constructing.
    pub fn new(c: &Config, block: usize, keep_blocks: usize) -> ColdDecode {
        let maxblk = kv_cap().div_ceil(block.max(1));
        ColdDecode {
            cpu: CpuState::new(c),
            mu: vec![0f32; c.layers * c.nkv * maxblk * c.hd],
            rr: vec![0f32; c.layers * c.nkv * maxblk],
            maxblk,
            block: block.max(1),
            keep_blocks: keep_blocks.max(1),
            stats: ColdStats::default(),
            tier: ColdTier::from_env(c, block.max(1), maxblk),
        }
    }
    /// The index footprint in bytes ((hd+1) f32 per (layer, kv-head, block)).
    pub fn index_bytes(&self) -> usize {
        (self.mu.len() + self.rr.len()) * 4
    }
}

/// One production cold decode step: fold `tok` at `pos` into the full int8 KV, seal the block if it just
/// filled (amortized index write), gather the heavy blocks via the sealed balls, EXACT softmax over the
/// survivors, logits out. Bitwise-parallel to `cpu_step_cold` up to the f32 ball rounding (selection-only).
pub fn cpu_step_cold_live(m: &Model, cd: &mut ColdDecode, pos: usize, tok: usize) -> Vec<f64> {
    apply_lm(m, &cpu_hidden_cold_live(m, cd, pos, tok))
}

/// **The cold ball index, borrowed apart from the KV state.** `ColdDecode` owns both, but the
/// batched prefill needs `&mut CpuState` (to write KV) and the index at the same time — and a
/// struct cannot be borrowed mutably twice. Destructuring `ColdDecode` yields DISJOINT field
/// borrows, which is what lets one kernel serve both the dense and the cold path instead of two
/// copies of a 200-line function (duplication is a framework signal).
pub struct ColdIx<'a> {
    pub mu: &'a mut [f32],
    pub rr: &'a mut [f32],
    pub maxblk: usize,
    pub block: usize,
    pub keep_blocks: usize,
    pub stats: &'a ColdStats,
    /// The file-backed tier, when armed (`SERVEFOLD_COLD_DISK`). Shared: the seal spills through
    /// it (single-threaded, before any head attends), the gather reads through it (`pread` is
    /// `&self`), the counters are atomics.
    pub tier: Option<&'a ColdTier>,
}

impl ColdDecode {
    /// Split into `(KV state, ball index)` — the disjoint borrow the batched prefill needs.
    pub fn split(&mut self) -> (&mut CpuState, ColdIx<'_>) {
        (
            &mut self.cpu,
            ColdIx {
                mu: &mut self.mu,
                rr: &mut self.rr,
                maxblk: self.maxblk,
                block: self.block,
                keep_blocks: self.keep_blocks,
                stats: &self.stats,
                tier: self.tier.as_ref(),
            },
        )
    }
}

/// **The amortized SEAL for every block completed in `[pos0, pos0+n)`**, layer `l`. Lifted out of
/// `cpu_hidden_cold_live` unchanged so the batched prefill runs the identical arithmetic: a block
/// is sealed exactly once, when its last position is written, from codes that are already frozen.
/// Sealing is O(blocks-completed), never O(positions) — which is why batching it is legal at all.
///
/// **What it establishes, and the laws that consume it.** The seal computes `mu` = the mean of the
/// block's member keys and `rr` = `max ||k - mu||` over them. That IS the hypothesis
/// `SparseSelection.dot_ball_bound` (`SparseSelection.lean:38`) requires — `||k - c|| <= rho` — and
/// it is what makes the gather's per-block upper bound sound rather than a heuristic.
/// `ball_gather_complete` (`:63`) is the consequence the gather relies on: with sound balls, the
/// kept set provably contains every key above the cut. `radius_update_sound` (`:81`) is why a
/// radius may be recomputed against a moved centroid without invalidating the bound.
pub fn cold_seal_range(
    c: &Config,
    st: &CpuState,
    ix: &mut ColdIx<'_>,
    l: usize,
    pos0: usize,
    n: usize,
) {
    let block = ix.block;
    for i in 0..n {
        let pos = pos0 + i;
        if !(pos + 1).is_multiple_of(block) {
            continue;
        }
        let b = pos / block;
        let (b0, b1) = (b * block, b * block + block);
        for kvh in 0..c.nkv {
            let mbase = ((l * c.nkv + kvh) * ix.maxblk + b) * c.hd;
            for j in 0..c.hd {
                let kbase = (kvh * c.hd + j) * kv_cap();
                let mut acc = 0f64;
                for sp in b0..b1 {
                    acc += st.kc[l][kbase + sp] as f64 * st.ks[l][sp * c.nkv + kvh] as f64;
                }
                ix.mu[mbase + j] = (acc / block as f64) as f32;
            }
            let mut r2 = 0f64;
            for sp in b0..b1 {
                let ksc = st.ks[l][sp * c.nkv + kvh] as f64;
                let mut d2 = 0f64;
                for j in 0..c.hd {
                    let e = st.kc[l][(kvh * c.hd + j) * kv_cap() + sp] as f64 * ksc
                        - ix.mu[mbase + j] as f64;
                    d2 += e * e;
                }
                r2 = r2.max(d2);
            }
            ix.rr[(l * c.nkv + kvh) * ix.maxblk + b] = r2.sqrt() as f32;
            // SEAL-BEFORE-SPILL: the seal has just consumed this block's RAM codes; spill them to
            // the tier file now, so no dim-major RAM read of a sealed block ever hits the file
            // and the gather's read of it is one contiguous position-major pread.
            if let Some(t) = ix.tier {
                t.spill(st, l, kvh, b);
            }
        }
    }
    // Release the RAM behind the sealed horizon of this layer (chunked; no-op until a whole
    // `SERVEFOLD_COLD_DISK_CHUNK` is behind it, and a no-op entirely with the tier off or verify on).
    // ⚠ The horizon is the horizon BEFORE this call's range — `pos0`, not `pos0 + n` — because a
    // batched prefill's attention runs AFTER this seal and a mid-batch position `i` still reads any
    // block that is partial FROM ITS OWN `len` out of RAM, including blocks this very batch completed.
    // Measured before the margin existed: `decode 16384` cold keys 187358 → 187318 with madvise armed
    // — mid-batch live summaries reading released (zeroed) codes. One call of slack closes the class:
    // a view-partial block always starts at ≥ ⌊pos0/block⌋·block of the call that wrote it.
    if let Some(t) = ix.tier {
        t.advise_layer(st, l, (pos0 / block) * block);
    }
}

/// **The cold gather for ONE (position, head)** — extracted verbatim from
/// [`cpu_hidden_cold_live`]'s per-head closure so the BATCHED cold prefill can call the same code
/// rather than a second copy of it. Pure code motion: same operations, same order, same rounding,
/// so `cpu_hidden_cold_live` is bit-identical across the extraction and the batched path cannot
/// drift from the sequential one by construction.
///
/// `&ColdDecode` is shared, not mutable: the ball index (`mu`/`rr`) is READ here and written only by
/// the seal, which is amortized once per block and happens outside. The stats are atomics. That
/// split is what makes the whole `(position, head)` grid dispatchable at once.
///
/// Mirrors [`attn_head_into`]'s signature so the batched kernel's dispatch swaps one call for the
/// other and nothing else changes — plus one argument it does not have: `anchor`, `Some` only under
/// `COLD_ANCHOR=on` ([`cold_anchor_on`]), which re-anchors the surviving blocks' RELATIVE distance to
/// the query. `None` is the default and the code below then reads the query exactly as it always did.
///
/// **The laws it realizes**, all three verified present in the corpus:
/// * `SparseSelection.score_anchored_gather_keeps_argmax` (`SparseSelection.lean:314`) — the
///   certificate this function COUNTS: if every dropped block's upper bound is `<= tau`, the max
///   lower bound, the cheap gather provably kept the heaviest key. That is the `cert` counter.
/// * `SparseSelection.ub_rank_is_not_score_rank` (`:291`) — why the sink and the last block ride
///   unconditionally rather than being trusted to a rank of the bounds, and why the rank cut it forbids
///   is a FLAG ([`cold_cut_theta`]) rather than the only option.
/// * `AttentionSpinor.sparse_exact_on_support` (`AttentionSpinor.lean:228`) — the softmax over the
///   survivors is EXACT on its support, which is why gathering fewer blocks changes what is
///   summed and never how it is summed.
#[allow(clippy::too_many_arguments)]
pub fn cold_attn_head_into(
    c: &Config,
    st: &CpuState,
    ix: &ColdIx<'_>,
    l: usize,
    hh: usize,
    pos: usize,
    q: &[f64],
    anchor: Option<&ColdAnchor>,
    att_h: &mut [f64],
) {
    use std::sync::atomic::Ordering::Relaxed;
    let (block, keep_blocks, maxblk) = (ix.block, ix.keep_blocks, ix.maxblk);
    let len = pos + 1;
    let nblk = len.div_ceil(block);
    let last = nblk - 1;
    let scale = 1.0 / (c.hd as f64).sqrt();
    let group = c.nh / c.nkv;
    let (gath, totl, cert, hs) = (
        &ix.stats.gathered,
        &ix.stats.total,
        &ix.stats.certified,
        &ix.stats.headsteps,
    );
    let (mu, rr) = (&ix.mu, &ix.rr);
    let (kc, ks, vc, vs) = (&st.kc, &st.ks, &st.vc, &st.vs);
    let kvh = hh / group;
    let qnorm = (0..c.hd).map(|i| q[i] * q[i]).sum::<f64>().sqrt();
    let mut ub = vec![f64::NEG_INFINITY; nblk];
    let mut lb = vec![f64::NEG_INFINITY; nblk];
    // `SEL_DIAG=1` only: the two-frame `cross` score needs μ_b, which is dropped after `qmu`.
    // Allocated and filled ONLY when armed, so the served ranking loop is unchanged — and the
    // served `qmu` keeps its single full-width summation, so its rounding is untouched too.
    let diag_on = sel_diag_armed();
    let mut cross: Vec<f64> = if diag_on {
        vec![0f64; nblk]
    } else {
        Vec::new()
    };
    // ranking: sealed (full) blocks read the amortized ball; the one active (partial) block —
    // never sealed — is summarized live from its ≤block frozen codes (bounded, O(block·hd)).
    for bi in 0..nblk {
        let full = (bi + 1) * block <= len;
        let (mu_b, r_b): (std::borrow::Cow<[f64]>, f64) = if full {
            let mbase = ((l * c.nkv + kvh) * maxblk + bi) * c.hd;
            (
                std::borrow::Cow::Owned((0..c.hd).map(|i| mu[mbase + i] as f64).collect()),
                rr[(l * c.nkv + kvh) * maxblk + bi] as f64,
            )
        } else {
            let (b0, b1) = (bi * block, len);
            let n = (b1 - b0) as f64;
            let mut m0 = vec![0f64; c.hd];
            for (i, m0i) in m0.iter_mut().enumerate() {
                let base = (kvh * c.hd + i) * kv_cap();
                let mut acc = 0.0;
                for s in b0..b1 {
                    acc += kc[l][base + s] as f64 * ks[l][s * c.nkv + kvh] as f64;
                }
                *m0i = acc / n;
            }
            let mut r2 = 0f64;
            for s in b0..b1 {
                let ksc = ks[l][s * c.nkv + kvh] as f64;
                let mut d2 = 0f64;
                for i in 0..c.hd {
                    let e = kc[l][(kvh * c.hd + i) * kv_cap() + s] as f64 * ksc - m0[i];
                    d2 += e * e;
                }
                r2 = r2.max(d2);
            }
            (std::borrow::Cow::Owned(m0), r2.sqrt())
        };
        let qmu: f64 = (0..c.hd).map(|i| q[i] * mu_b[i]).sum();
        let rad = qnorm * r_b;
        ub[bi] = (qmu + rad) * scale;
        lb[bi] = (qmu - rad) * scale;
        if diag_on {
            let half = c.hd / 2;
            let hi: f64 = (0..half).map(|i| q[i] * mu_b[i]).sum();
            let lo: f64 = (half..c.hd).map(|i| q[i] * mu_b[i]).sum();
            cross[bi] = hi * lo;
        }
    }
    // THE CUT (`cold_cut`, both arms in one place). `COLD_CUT=topk` (default) is the BOUNDED
    // gather: the keep_blocks heaviest by the SELECTION SCORE — `COLD_UB=ball` makes that the ball
    // bound `ub` (the same `ub.clone()` sort it always was), `COLD_UB=center` drops the radius
    // term. `COLD_CUT=theta` is the SCORE-ANCHORED cut `ub_b ≥ mlb − L` and has no budget at all.
    // Block 0 (sink) and the last block (local window) ride unconditionally either way. The
    // certificate below stays on `ub`/`lb` — it is a statement about THIS gather's dropped set,
    // not about how the set was chosen (and under `theta` it is satisfied BY CONSTRUCTION, which
    // makes it that arm's null control rather than one of its results).
    let (selscore, floor) = cold_cut(
        &ub,
        &lb,
        keep_blocks,
        cold_cut_theta(),
        cold_l(),
        cold_ub_center(),
    );
    let sel = |bi: usize| bi == 0 || bi == last || selscore[bi] >= floor;
    // POOL_DIAG: the kept set, through the real allocator. coldkv's 19.5x rests on 89.93% of a
    // step's selection being carried over from the last one, but that was ITS selector (a whitened
    // sign signature); this is the ball bound. Two selectors can agree on accuracy and disagree
    // completely on STABILITY, and stability is the entire value of a pool — so measure ours.
    // Capacity is the budget this gather actually used, so a run cannot measure a pool it could
    // not afford (`victims_suffice_iff_pool_covers_shortlist`, asserted in `plan`).
    if crate::serve::model::cold_diag::pool_diag_armed() {
        let kept: Vec<u32> = (0..nblk)
            .filter(|&bi| sel(bi))
            .map(|bi| bi as u32)
            .collect();
        ix.stats.pool.observe(
            l,
            hh,
            c.nh,
            maxblk.max(nblk) as u32,
            (kept.len() as u32).max(keep_blocks as u32 + 2),
            &kept,
        );
    }
    // argmax certificate (count only): if every dropped block's UB ≤ τ=max lower bound, the cheap
    // gather provably kept the heaviest key (`score_anchored_gather_keeps_argmax`). `τ` IS the `mlb`
    // that arm anchors on — one quantity, two uses.
    let tau = lb.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut dropped_max_ub = f64::NEG_INFINITY;
    let mut kept = 0usize;
    for (bi, &ubv) in ub.iter().enumerate() {
        if sel(bi) {
            kept += 1;
        } else {
            dropped_max_ub = dropped_max_ub.max(ubv);
        }
    }
    if dropped_max_ub <= tau {
        cert.fetch_add(1, Relaxed);
    }
    ix.stats.surv.record(kept, nblk);
    hs.fetch_add(1, Relaxed);
    // ── RE-ANCHOR (`COLD_ANCHOR=on`): the shift, in whole blocks, this step gives each block ──
    // The surviving INTERIOR blocks (block 0 is the sink, `last` is the local window; both keep
    // their true offsets) are packed adjacently in original order, ending flush against
    // `last*block`. So the `i`-th of `m` survivors targets `last*block − (m−i)*block`, i.e. a
    // shift of `last − (m−i) − bi` blocks — zero when the survivors are already packed, which is
    // why a non-binding budget (every block surviving) is the exact identity: `m = last−1`,
    // `ms[i] = 1+i`, every shift 0, and the loop below borrows `q` unchanged.
    let ashift: Vec<usize> = match anchor {
        Some(_) if nblk > 2 => {
            let ms: Vec<usize> = (1..last).filter(|&bi| sel(bi)).collect();
            let m = ms.len();
            let mut v = vec![0usize; nblk];
            for (i, &bi) in ms.iter().enumerate() {
                v[bi] = last - (m - i) - bi;
            }
            v
        }
        _ => Vec::new(),
    };
    let mut qrot = vec![0f64; if ashift.is_empty() { 0 } else { c.hd }];
    // ── SELECTOR DIAGNOSTIC (`SEL_DIAG=1`, armed by the harness around the DECODE window) ──
    // A per-head-step DENSE rescore: the TRUE per-block max score, against which the served
    // `ub` order and its two ablations are ranked. Disarmed this is one relaxed bool load and
    // the served path is byte-identical (`ROADMAP` D3: every lane ships its own null).
    if diag_on {
        let mut truth = vec![f64::NEG_INFINITY; nblk];
        let (mut amax_bi, mut amax_z) = (0usize, f64::NEG_INFINITY);
        for (bi, tmax) in truth.iter_mut().enumerate() {
            let (b0, b1) = (bi * block, ((bi + 1) * block).min(len));
            let mut sc32 = vec![0f32; b1 - b0];
            for i in 0..c.hd {
                let qv = q[i] as f32;
                let krow =
                    &kc[l][(kvh * c.hd + i) * kv_cap() + b0..(kvh * c.hd + i) * kv_cap() + b1];
                for (scs, &kb) in sc32.iter_mut().zip(krow) {
                    *scs += qv * kb as f32;
                }
            }
            let mut bmax = f64::NEG_INFINITY;
            for (j, s) in (b0..b1).enumerate() {
                let z = sc32[j] as f64 * ks[l][s * c.nkv + kvh] as f64 * scale;
                bmax = bmax.max(z);
            }
            *tmax = bmax;
            if bmax > amax_z {
                amax_z = bmax;
                amax_bi = bi;
            }
        }
        // the TRUE top-`keep_blocks` blocks — the set BLOCK-RECALL@keep is measured against.
        let mut order: Vec<usize> = (0..nblk).collect();
        order.sort_unstable_by(|&a, &b| truth[b].total_cmp(&truth[a]));
        let top_true = &order[..keep_blocks.min(nblk)];
        // `center = (ub+lb)/2 = ⟪q,μ⟫·scale`; `nodot = (ub−lb)/2 = ‖q‖·r·scale`. Exact, no state.
        let center: Vec<f64> = (0..nblk).map(|bi| 0.5 * (ub[bi] + lb[bi])).collect();
        let nodot: Vec<f64> = (0..nblk).map(|bi| 0.5 * (ub[bi] - lb[bi])).collect();
        let d = &ix.stats.diag;
        sel_diag_record(&d.ub, Some(&ub), &truth, keep_blocks, top_true, amax_bi);
        sel_diag_record(
            &d.center,
            Some(&center),
            &truth,
            keep_blocks,
            top_true,
            amax_bi,
        );
        sel_diag_record(
            &d.nodot,
            Some(&nodot),
            &truth,
            keep_blocks,
            top_true,
            amax_bi,
        );
        sel_diag_record(
            &d.cross,
            Some(&cross),
            &truth,
            keep_blocks,
            top_true,
            amax_bi,
        );
        sel_diag_record(&d.anchors, None, &truth, keep_blocks, top_true, amax_bi);
        d.nblk_sum.fetch_add(nblk as u64, Relaxed);
    }
    // ── THE FILE TIER (`SERVEFOLD_COLD_DISK`): each selected SEALED block's record is one
    // contiguous position-major pread; the partial block — and this whole path with the
    // tier off — reads RAM exactly as before. Queue depth is structural: this function runs
    // across the pool's (position, head) grid, so the preads are concurrent by construction
    // (the `GATHER_PAR` lesson, 20 → 131–285 tok/s at 1M, without a knob). Bit-identity:
    // the record holds the same int8 codes and the same f32 scales, and the loops below add
    // the same values into the same accumulators in the same ascending-dim order — j-outer
    // vs i-outer only reorders across INDEPENDENT accumulators, never within one.
    let tier = ix.tier;
    let (mut trec, mut tat): (Vec<u8>, Vec<(usize, usize)>) = (Vec::new(), Vec::new());
    if let Some(t) = tier {
        let rb = t.rec_bytes();
        for bi in 0..nblk {
            if sel(bi) && (bi + 1) * block <= len {
                let at = trec.len();
                trec.resize(at + rb, 0);
                t.read_block(st, l, kvh, bi, &mut trec[at..at + rb]);
                tat.push((bi, at));
            }
        }
    }
    // EXACT softmax over the gathered survivor positions only (reads the real int8 codes),
    // scored EXACTLY as the full path scores them (i-outer f32 accumulation, ascending i —
    // `cpu_hidden`'s sc32 loop): same rounding ⇒ full-gather cold == full softmax argmax
    // stream (the exactness gate), and the kc walk is contiguous bytes instead of a
    // kv_cap()-strided column read.
    let mut mx = f64::NEG_INFINITY;
    let mut sc = vec![(0usize, 0f64); 0];
    // Per-`sc`-entry record base into `trec` (`usize::MAX` = RAM). Empty with the tier off.
    let mut vat: Vec<usize> = Vec::new();
    for bi in 0..nblk {
        if !sel(bi) {
            continue;
        }
        let (b0, b1) = (bi * block, ((bi + 1) * block).min(len));
        // `COLD_ANCHOR=on` with a non-zero shift for this block: score its keys as if they sat
        // `k*block` positions later by rotating the QUERY back through the same angle (the
        // transpose of the rotation is its inverse). Nothing in the store is read differently —
        // same codes, same scales, same f32 accumulation — so no value is re-quantised.
        let ks_shift = ashift.get(bi).copied().unwrap_or(0);
        if ks_shift > 0 {
            anchor
                .expect("a non-zero shift implies the arm is on")
                .unrotate_into(ks_shift, q, &mut qrot);
        }
        let qa: &[f64] = if ks_shift > 0 { &qrot } else { q };
        let file_at = tat.iter().find(|&&(b, _)| b == bi).map(|&(_, at)| at);
        if let (Some(t), Some(at)) = (tier, file_at) {
            // the tier record: position-major K rows, per-position f32 scales. Same adds,
            // same order, into each position's own accumulator — bit-identical to the RAM arm.
            for (j, s) in (b0..b1).enumerate() {
                let kr = &trec[at + t.k_at(j)..at + t.k_at(j) + c.hd];
                let mut acc = 0f32;
                for i in 0..c.hd {
                    acc += qa[i] as f32 * (kr[i] as i8) as f32;
                }
                let z = acc as f64 * t.ks_at(&trec[at..], j) as f64 * scale;
                mx = mx.max(z);
                sc.push((s, z));
                vat.push(at);
            }
        } else {
            let mut sc32 = vec![0f32; b1 - b0];
            for i in 0..c.hd {
                let qv = qa[i] as f32;
                let krow =
                    &kc[l][(kvh * c.hd + i) * kv_cap() + b0..(kvh * c.hd + i) * kv_cap() + b1];
                for (scs, &kb) in sc32.iter_mut().zip(krow) {
                    *scs += qv * kb as f32;
                }
            }
            for (j, s) in (b0..b1).enumerate() {
                let z = sc32[j] as f64 * ks[l][s * c.nkv + kvh] as f64 * scale;
                mx = mx.max(z);
                sc.push((s, z));
                if tier.is_some() {
                    vat.push(usize::MAX);
                }
            }
        }
    }
    gath.fetch_add(sc.len() as u64, Relaxed);
    totl.fetch_add(len as u64, Relaxed);
    let mut tot = 0f64;
    for (_, z) in &sc {
        tot += fast_exp((*z - mx) as f32) as f64;
    }
    let mut ah32 = vec![0f32; c.hd];
    if let Some(t) = tier {
        for (idx, (s, z)) in sc.iter().enumerate() {
            let at = vat[idx];
            if at != usize::MAX {
                // a spilled block is always FULL and block-aligned, so the in-record row is s % block
                let j = s % block;
                let p = (fast_exp((*z - mx) as f32) as f64 / tot * t.vs_at(&trec[at..], j) as f64)
                    as f32;
                let vrow = &trec[at + t.v_at(j)..at + t.v_at(j) + c.hd];
                for (a, &vb) in ah32.iter_mut().zip(vrow) {
                    *a += p * (vb as i8) as f32;
                }
            } else {
                let p = (fast_exp((*z - mx) as f32) as f64 / tot * vs[l][s * c.nkv + kvh] as f64)
                    as f32;
                let vrow = &vc[l][(kvh * kv_cap() + s) * c.hd..(kvh * kv_cap() + s) * c.hd + c.hd];
                for (a, &vb) in ah32.iter_mut().zip(vrow) {
                    *a += p * vb as f32;
                }
            }
        }
    } else {
        for (s, z) in &sc {
            let p =
                (fast_exp((*z - mx) as f32) as f64 / tot * vs[l][s * c.nkv + kvh] as f64) as f32;
            let vrow = &vc[l][(kvh * kv_cap() + s) * c.hd..(kvh * kv_cap() + s) * c.hd + c.hd];
            for (a, &vb) in ah32.iter_mut().zip(vrow) {
                *a += p * vb as f32;
            }
        }
    }
    for (a, &v) in att_h.iter_mut().zip(&ah32) {
        *a = v as f64;
    }
}

/// The cold walking decode returning the post-final-norm HIDDEN state (pre-lm). The hot decode loop
/// applies `apply_lm_f32` to this directly (native f32 logits, no vocab-wide f64 round-trip); the f64
/// `cpu_step_cold_live` above is the reference view over the same hidden.
pub fn cpu_hidden_cold_live(m: &Model, cd: &mut ColdDecode, pos: usize, tok: usize) -> Vec<f64> {
    let c = &m.cfg;
    let block = cd.block;
    let rope = rope_table(c.hd, c.theta, pos);
    // Same lifetime as `rope` and for the same reason: shift-dependent, layer-independent, built once
    // per token. `None` unless `COLD_ANCHOR=on`.
    let anch = ColdAnchor::for_span(c, block, pos);
    let mut x: Vec<f64> = (0..c.hidden)
        .map(|k| m.embed.cpu[tok * c.hidden + k] as f64)
        .collect();
    for (l, lw) in m.layers.iter().enumerate() {
        let h = cpu_rms(&x, &lw.ln1, c.eps);
        let mut qkv = cpu_matvec(&lw.qkv, &h);
        if let Some(b) = &lw.qkv_bias {
            for (v, &bb) in qkv.iter_mut().zip(b) {
                *v += bb as f64;
            }
        }
        let (qn, kn) = (c.nh * c.hd, c.nkv * c.hd);
        if let (Some(qg), Some(kg)) = (&lw.q_norm, &lw.k_norm) {
            cpu_qk_norm(&mut qkv, qg, kg, c.nh, c.nkv, c.hd, c.eps);
        }
        cpu_rope_cached(&mut qkv[0..qn], c.nh, c.hd, &rope);
        cpu_rope_cached(&mut qkv[qn..qn + kn], c.nkv, c.hd, &rope);
        for hh in 0..c.nkv {
            let kh: Vec<f64> = (0..c.hd).map(|i| qkv[qn + hh * c.hd + i]).collect();
            let vh: Vec<f64> = (0..c.hd).map(|i| qkv[qn + kn + hh * c.hd + i]).collect();
            cd.cpu.kv_write(l, pos, hh, c.hd, c.nkv, &kh, &vh);
        }
        // AMORTIZED SEAL: the block that just filled (all its `block` positions written, codes frozen)
        // gets its ball (μ, r) computed ONCE — through the ONE seal (`cold_seal_range`, the same call
        // the batched prefill makes, identical arithmetic to the inline copy this replaced), so the
        // tier spill exists in exactly one place. `split` first: the seal writes the index while the
        // state is read-only, which is the same disjoint borrow the dispatch below needs.
        let mut att = vec![0f64; qn];
        let aptr = apeiron::map::hashtrinity::par::SendPtr(att.as_mut_ptr());
        let (stx, mut ixr) = cd.split();
        cold_seal_range(c, stx, &mut ixr, l, pos, 1);
        // The seal above is the only writer of the ball index, so from here `cd` is SHARED and the
        // whole head grid dispatches at once — the same split the batched prefill needs.
        let (stx, ixr) = (&*stx, &ixr);
        let qkv = &qkv;
        apeiron::map::hashtrinity::par::Pool::global().dispatch(c.nh, |hh| {
            // SAFETY: head hh owns att[hh*hd..(hh+1)*hd] — disjoint across tasks.
            let att_h = unsafe { std::slice::from_raw_parts_mut(aptr.add(hh * c.hd), c.hd) };
            cold_attn_head_into(
                c,
                stx,
                ixr,
                l,
                hh,
                pos,
                &qkv[hh * c.hd..hh * c.hd + c.hd],
                anch.as_ref(),
                att_h,
            );
        });
        let o = cpu_matvec(&lw.o, &att);
        for i in 0..c.hidden {
            x[i] += o[i];
        }
        let h2 = cpu_rms(&x, &lw.ln2, c.eps);
        let d = cpu_ffn(c, lw, l, &h2);
        for i in 0..c.hidden {
            x[i] += d[i];
        }
    }
    cpu_rms(&x, &m.final_norm, c.eps)
}

/// As [`cpu_hidden_cold`] but the per-step selection is SUB-LINEAR via a **two-level ball tree** — the
/// coarse super-block tier that makes the O(ctx) block scan `O(nsup + opened·sup)` (`disk_kv_bench` names
/// this the fix). `sup` blocks group under one parent knot `(Cp = mean child centroid, Rp = max_child
/// (‖μ_b − Cp‖ + r_b))`; the parent ball bounds the whole subtree (`SparseSelection.child_in_parent_ball`),
/// so pruning a parent prunes its blocks (`tree_gather_complete`). Per query we rank the `nsup` parents by
/// CENTROID dot (`centroid_gap_ranks`: the centroid ranks, the radius is the completeness guard), open the
/// top `keep_blocks·over/sup`, then score only those parents' child blocks by their ball UB and keep the
/// heaviest `keep_blocks` (+ sink + last, which ride unconditionally — `ub_rank_is_not_score_rank`). The
/// gather + softmax over survivors is EXACT, identical to the flat path; only which blocks get scored
/// changes. Block balls are built ONCE per kv-head (not per query-head as the flat path does). `over`
/// tunes the speed↔recall knob (measured on synthetic locality: over≈24 ⇒ ~91% recall of the flat top-k).
#[allow(clippy::too_many_arguments)]
pub fn cpu_hidden_cold_tree(
    m: &Model,
    st: &mut CpuState,
    pos: usize,
    tok: usize,
    block: usize,
    keep_blocks: usize,
    sup: usize,
    over: usize,
    stats: &ColdStats,
) -> Vec<f64> {
    use std::sync::atomic::Ordering::Relaxed;
    let c = &m.cfg;
    let rope = rope_table(c.hd, c.theta, pos);
    let mut x: Vec<f64> = (0..c.hidden)
        .map(|k| m.embed.cpu[tok * c.hidden + k] as f64)
        .collect();
    for (l, lw) in m.layers.iter().enumerate() {
        let h = cpu_rms(&x, &lw.ln1, c.eps);
        let mut qkv = cpu_matvec(&lw.qkv, &h);
        if let Some(b) = &lw.qkv_bias {
            for (v, &bb) in qkv.iter_mut().zip(b) {
                *v += bb as f64;
            }
        }
        let (qn, kn) = (c.nh * c.hd, c.nkv * c.hd);
        if let (Some(qg), Some(kg)) = (&lw.q_norm, &lw.k_norm) {
            cpu_qk_norm(&mut qkv, qg, kg, c.nh, c.nkv, c.hd, c.eps);
        }
        cpu_rope_cached(&mut qkv[0..qn], c.nh, c.hd, &rope);
        cpu_rope_cached(&mut qkv[qn..qn + kn], c.nkv, c.hd, &rope);
        for hh in 0..c.nkv {
            let kh: Vec<f64> = (0..c.hd).map(|i| qkv[qn + hh * c.hd + i]).collect();
            let vh: Vec<f64> = (0..c.hd).map(|i| qkv[qn + kn + hh * c.hd + i]).collect();
            st.kv_write(l, pos, hh, c.hd, c.nkv, &kh, &vh);
        }
        let scale = 1.0 / (c.hd as f64).sqrt();
        let group = c.nh / c.nkv;
        let len = pos + 1;
        let nblk = len.div_ceil(block);
        let nsup = nblk.div_ceil(sup);
        // ── build the ball TREE ONCE per kv-head: block balls (μ, r) then super-block parents (Cp, Rp) ──
        // Block balls (μ, r) + parent CENTROIDS (Cp). Parents are ranked by centroid dot (the ranker,
        // `centroid_gap_ranks`); a fixed-budget open by UB would hit `ub_rank_is_not_score_rank`, so the
        // parent radius Rp is not needed here (it is the guard for a θ-THRESHOLD open, a later variant).
        let mut mus = vec![vec![0f64; nblk * c.hd]; c.nkv];
        let mut rs = vec![vec![0f64; nblk]; c.nkv];
        let mut pmus = vec![vec![0f64; nsup * c.hd]; c.nkv];
        for kvh in 0..c.nkv {
            for bi in 0..nblk {
                let (b0, b1) = (bi * block, ((bi + 1) * block).min(len));
                let n = (b1 - b0) as f64;
                for i in 0..c.hd {
                    let base = (kvh * c.hd + i) * kv_cap();
                    let mut acc = 0.0;
                    for s in b0..b1 {
                        acc += st.kc[l][base + s] as f64 * st.ks[l][s * c.nkv + kvh] as f64;
                    }
                    mus[kvh][bi * c.hd + i] = acc / n;
                }
                let mut r2 = 0f64;
                for s in b0..b1 {
                    let ksc = st.ks[l][s * c.nkv + kvh] as f64;
                    let mut d2 = 0f64;
                    for i in 0..c.hd {
                        let e = st.kc[l][(kvh * c.hd + i) * kv_cap() + s] as f64 * ksc
                            - mus[kvh][bi * c.hd + i];
                        d2 += e * e;
                    }
                    r2 = r2.max(d2);
                }
                rs[kvh][bi] = r2.sqrt();
            }
            for pj in 0..nsup {
                let (c0, c1) = (pj * sup, ((pj + 1) * sup).min(nblk));
                let nc = (c1 - c0) as f64;
                for bi in c0..c1 {
                    for i in 0..c.hd {
                        pmus[kvh][pj * c.hd + i] += mus[kvh][bi * c.hd + i];
                    }
                }
                for i in 0..c.hd {
                    pmus[kvh][pj * c.hd + i] /= nc;
                }
            }
        }
        let mut att = vec![0f64; qn];
        let aptr = apeiron::map::hashtrinity::par::SendPtr(att.as_mut_ptr());
        let (gath, totl, hs) = (&stats.gathered, &stats.total, &stats.headsteps);
        let pkeep = (keep_blocks.div_ceil(sup) * over).min(nsup);
        let (mus, rs, pmus) = (&mus, &rs, &pmus);
        apeiron::map::hashtrinity::par::Pool::global().dispatch(c.nh, |hh| {
            let att_h = unsafe { std::slice::from_raw_parts_mut(aptr.add(hh * c.hd), c.hd) };
            let kvh = hh / group;
            let q = &qkv[hh * c.hd..hh * c.hd + c.hd];
            let qnorm = (0..c.hd).map(|i| q[i] * q[i]).sum::<f64>().sqrt();
            // rank parents by centroid dot; open the top `pkeep`
            let mut pd: Vec<(f64, usize)> = (0..nsup)
                .map(|pj| {
                    (
                        (0..c.hd)
                            .map(|i| q[i] * pmus[kvh][pj * c.hd + i])
                            .sum::<f64>(),
                        pj,
                    )
                })
                .collect();
            if pd.len() > pkeep {
                pd.select_nth_unstable_by(pkeep - 1, |a, b| b.0.total_cmp(&a.0));
                pd.truncate(pkeep);
            }
            // score ONLY the opened parents' child blocks by their ball UB; keep the heaviest `keep_blocks`
            let mut cand: Vec<(f64, usize)> = Vec::with_capacity(pkeep * sup);
            for &(_, pj) in &pd {
                let (c0, c1) = (pj * sup, ((pj + 1) * sup).min(nblk));
                for bi in c0..c1 {
                    let qmu: f64 = (0..c.hd).map(|i| q[i] * mus[kvh][bi * c.hd + i]).sum();
                    cand.push(((qmu + qnorm * rs[kvh][bi]) * scale, bi));
                }
            }
            if cand.len() > keep_blocks {
                cand.select_nth_unstable_by(keep_blocks - 1, |a, b| b.0.total_cmp(&a.0));
                cand.truncate(keep_blocks);
            }
            let mut chosen: Vec<usize> = cand.iter().map(|&(_, bi)| bi).collect();
            chosen.push(0);
            chosen.push(nblk - 1); // sink + local ride unconditionally
            chosen.sort_unstable();
            chosen.dedup();
            // EXACT softmax over the gathered survivor positions (identical to the flat path)
            let mut mx = f64::NEG_INFINITY;
            let mut sc = Vec::new();
            for &bi in &chosen {
                let (b0, b1) = (bi * block, ((bi + 1) * block).min(len));
                for s in b0..b1 {
                    let mut dot = 0f64;
                    for (i, &qi) in q.iter().enumerate() {
                        dot += qi * st.kc[l][(kvh * c.hd + i) * kv_cap() + s] as f64;
                    }
                    let z = dot * st.ks[l][s * c.nkv + kvh] as f64 * scale;
                    mx = mx.max(z);
                    sc.push((s, z));
                }
            }
            gath.fetch_add(sc.len() as u64, Relaxed);
            totl.fetch_add(len as u64, Relaxed);
            hs.fetch_add(1, Relaxed);
            let mut tot = 0f64;
            for (_, z) in &sc {
                tot += fast_exp((*z - mx) as f32) as f64;
            }
            let mut ah32 = vec![0f32; c.hd];
            for (s, z) in &sc {
                let p = (fast_exp((*z - mx) as f32) as f64 / tot * st.vs[l][s * c.nkv + kvh] as f64)
                    as f32;
                let vrow =
                    &st.vc[l][(kvh * kv_cap() + s) * c.hd..(kvh * kv_cap() + s) * c.hd + c.hd];
                for (a, &vb) in ah32.iter_mut().zip(vrow) {
                    *a += p * vb as f32;
                }
            }
            for (a, &v) in att_h.iter_mut().zip(&ah32) {
                *a = v as f64;
            }
        });
        let o = cpu_matvec(&lw.o, &att);
        for i in 0..c.hidden {
            x[i] += o[i];
        }
        let h2 = cpu_rms(&x, &lw.ln2, c.eps);
        let d = cpu_ffn(c, lw, l, &h2);
        for i in 0..c.hidden {
            x[i] += d[i];
        }
    }
    cpu_rms(&x, &m.final_norm, c.eps)
}

/// One decode step with the SUB-LINEAR two-level ball-tree cold read (`cpu_hidden_cold_tree`).
#[allow(clippy::too_many_arguments)]
pub fn cpu_step_cold_tree(
    m: &Model,
    st: &mut CpuState,
    pos: usize,
    tok: usize,
    block: usize,
    keep_blocks: usize,
    sup: usize,
    over: usize,
    stats: &ColdStats,
) -> Vec<f64> {
    let xf = cpu_hidden_cold_tree(m, st, pos, tok, block, keep_blocks, sup, over, stats);
    apply_lm(m, &xf)
}

/// Extract a fixed-size feature vector from ANY loaded model for a token sequence: teacher-force the
/// tokens through the model's forward and MEAN-POOL the final hidden state over positions (`[hidden]`)
/// — the sequence's representation, robust for classification. The model is whatever
/// `load_model`/`load_model_gptq`/`load_model_tern3` produced (any safetensors model, any precision):
/// this is the seam between an arbitrary pretrained model and the fold.
pub fn sequence_feature(m: &Model, tokens: &[usize]) -> Vec<f64> {
    let mut st = CpuState::new(&m.cfg);
    let mut feat = vec![0f64; m.cfg.hidden];
    for (pos, &tok) in tokens.iter().enumerate() {
        let h = cpu_hidden(m, &mut st, pos, tok, 0);
        for (a, &v) in feat.iter_mut().zip(&h) {
            *a += v;
        }
    }
    let inv = 1.0 / tokens.len().max(1) as f64;
    feat.iter_mut().for_each(|v| *v *= inv);
    feat
}
