//! **THE BOOST LANE — superpose, never select.** The resonance index and its reads
//! (`resonance_fold`/`resonance_span`, `spinor_read`, the hidden-valued twin), the order-free
//! reduction they share (`spinor_fold`), the contracting carry, and the `mixDist` mix that puts
//! the read into the field as a BOOST rather than a projection.

use super::*;

/// How many continuations the superposed read carries out of `spinor_fold`.
pub const SPINOR_TOP: usize = 64;

/// **The superposed read's reduction, as a function of the MULTISET it reduces.**
///
/// One entry per stored resonance key: `(continuation, cos, hub)` — the continuation token this key
/// votes for (`None` when the key's position has no successor in the window yet), its cosine against
/// the query, and its CSLS hub correction. The reduction is the tail of [`Engine::spinor_read`],
/// split out so it can be permuted: `ScheduleFreedomContrapositive.order_dependent_iff_witness` says
/// the diagnostic for order dependence is a permutation replay, and a permutation replay needs the
/// reduction to be callable on a list.
///
/// **The combiner is integer `+`.** Both Σs are taken in FIXED POINT and the selection carries an
/// explicit total tie key, so the reduction is `reduceWith` over an honest commutative monoid
/// (`ScheduleFreedomContrapositive.reduceWith_wellDefined`) rather than an f32 Σ pretending to be
/// one. Three things were order-dependent and all three are gone:
///
/// * `rq`, the mean cosine — an f32 Σ. Cosines live in `[-1, 1]`, so `c · 2^30` fits `i32` exactly
///   and the Σ is an `i64`. Quantization is 9.3e-10 per cosine, and `rq` is a common shift that
///   `- m` almost entirely cancels;
/// * the per-continuation mass — an f32 Σ, non-associative, so permuting the store moved the
///   returned probabilities. The max is subtracted before `exp`, so every weight lies in `(0, 1]`
///   with the largest EXACTLY `1.0`; the accumulator is `u64` at `2^-40` (holds `2^24` = 16.7 M
///   entries), quantization ≤ 9.1e-13 absolute against `ssum ≥ 1`, i.e. ≤ `n · 2^-41` relative —
///   4.5e-7 at a *million* entries, and 1.4e-8 at the 30 k the gate exercises. That is the honest
///   ULP consequence: the read's masses MOVE, in the 7th decimal (measured: kept mass
///   0.954552333 → 0.954690819, +1.385e-4 across 1500 survivors, no rank changed);
/// * the cut — `sort_unstable_by` on the score alone, then `truncate`. The selection is now
///   `(mass desc, continuation asc)` on the INTEGER mass: a total order on data the entries already
///   carry. Boundary ties are the common case, not the exception — keys voting for the same
///   continuation with the same score accumulate bit-equal mass — and they were being cut by the
///   accumulator's address layout.
///
/// Each quantization is a function of its own entry (`g` in the theorem's `reduceWith C g`), so it
/// cannot reintroduce the dependence it removes. The `+ 2^52` in the weight quantization is the
/// branchless magic-number round-to-nearest: `w · 2^40` is exact (a power-of-two scale), so the one
/// rounding is at the integer, and Rust's saturating `as u64` cast — a compare-and-select chain — is
/// avoided. Measured 1.52x → 1.36x of the f32 form from that change alone.
///
/// **Does the `top` cut interact with the off-the-cone claim?** `docs/NULLCELL-DERIVATION.md` §2 [D]: the
/// null coordinates are the running max `M` and running sum `S`, `N = 4·S·e^M = 4Z`, and the read
/// stays off the cone because every stored key contributes nonzero weight so neither channel is ever
/// zeroed. **The truncate does not touch either channel.** `m` and `ssum` are finalized over the
/// WHOLE store before the cut, and the returned masses are normalized by that full `ssum` — not
/// renormalized over the survivors — so `N` is exactly what it was and the Absorption Lemma still
/// cannot fire. What the cut projects is the returned LIST, and only `top = 1` would be the argmax
/// §2 names as the locking regime; at `top = 64` there are 64 nonzero channels, no winner, no span,
/// no text. The truncate is kept because it is load-bearing for cost — `generate_spinor` walks the
/// returned list once per decoded token — and the fix does not change its character. What it changes
/// is that WHICH `top` survives is now a function of the store's contents instead of the
/// accumulator's address layout: before, tied continuations at the boundary (the common case) were
/// cut by insertion history, so the retained support was not a function of the data at all. The
/// honest residue is that a consumer sees exactly zero for a continuation outside the cut — that
/// zeroing is at the CONSUMER, it predates this change, and it is the one place the superposed read
/// does meet a projection.
pub fn spinor_fold(ent: &[(Option<usize>, f32, f32)], beta: f32, top: usize) -> Vec<(usize, f32)> {
    if ent.is_empty() {
        return Vec::new();
    }
    /// `2^30` — the cosine scale (`c · 2^30` fits `i32`, and `n < 2^33` of them fit `i64`).
    const QC: f64 = 1_073_741_824.0;
    /// `2^40` — the weight scale (`n · 2^40` fits `u64` for `n < 2^24` = 16.7 M entries).
    const QW: f64 = 1_099_511_627_776.0;
    /// `2^52` — the magic constant: adding it lands the integer in the f64 mantissa, round-to-nearest.
    const QM: f64 = 4_503_599_627_370_496.0;
    debug_assert!(
        ent.len() < 1 << 24,
        "spinor_fold: fixed-point accumulator sized for < 2^24 entries"
    );
    let cq: i64 = ent.iter().map(|e| (e.1 as f64 * QC) as i64).sum();
    let rq = (cq as f64 / QC / ent.len() as f64) as f32;
    // the ONLINE fold: running max `M`, running sum `S` — the two null coordinates, accumulated
    // over the whole store in bounded state. This is the read, not a search.
    // **TWO PASSES, NOT AN ONLINE RESCALE.** The online form exists so a STREAM can be folded
    // without knowing the max in advance; here the entries are already materialized, so the max
    // is one cheap scan away and the rescale was never needed. Taking it first makes the
    // accumulator WRITE-ONLY — pure `insert_with`, no `values_mut`, no `clear` — which is why
    // `apeiron::map::hashtrinity::Table` deliberately exposes no mutable iteration: `insert_with` is *the one
    // mutator*, and a fold that needs to reach back into its own accumulator is not yet a fold.
    //
    // Exact, not approximate: `docs/NULLCELL-DERIVATION.md` §2 — the rescale is a BOOST (`N = 1`), and
    // boosts compose, so applying one at the end is the same element as applying it stepwise.
    let mut m = f32::NEG_INFINITY;
    for &(n, c, h) in ent {
        if n.is_some() {
            let sc = beta * (2.0 * c - rq - h);
            if sc > m {
                m = sc;
            }
        }
    }
    if !m.is_finite() {
        return Vec::new();
    }
    let mut acc: apeiron::map::hashtrinity::CoordMap<usize, u64> =
        apeiron::map::hashtrinity::CoordMap::coordinate();
    let mut ssum = 0u64;
    for &(n, c, h) in ent {
        let Some(nxt) = n else { continue };
        // `w · QW` is exact (power-of-two scale), so `+ QM` is the ONLY rounding, and it is
        // round-to-nearest-even at the integer — a deterministic function of `w` alone.
        let w = (beta * (2.0 * c - rq - h) - m).exp() as f64;
        let wgt = (w * QW + QM).to_bits() & ((1u64 << 52) - 1);
        ssum += wgt;
        acc.insert_with(nxt, wgt, |new, old| new + old);
    }
    if ssum == 0 {
        return Vec::new();
    }
    let mut out: Vec<(usize, u64)> = acc.iter().map(|(t, &v)| (t, v)).collect();
    // the TOTAL order: mass descending, then continuation id ascending. `truncate` is a projection
    // either way — the point is that WHICH `top` it projects onto is now a function of the entries.
    out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    out.truncate(top);
    let z = ssum as f64;
    out.into_iter()
        .map(|(t, v)| (t, (v as f64 / z) as f32))
        .collect()
}

/// **The contracting carry, one step.** `carry ← lam·carry + (1−lam)·read`, with the decay in the
/// COMBINER, which is what makes it a fold rather than a read-modify-write. `read` is fixed for an
/// utterance, so the carry ramps to it as `(1 − lam^k)·read` — Law 3's contraction (`L < 1`), not a
/// one-shot paste.
///
/// Split out of [`Engine::generate_spinor`]'s loop so the SAME contraction runs on the carried
/// emission path (`SUBTRACTION IS THE LAW`: one carry, two call sites, no second rule to drift).
pub fn spinor_carry(
    carry: &mut apeiron::map::hashtrinity::CoordMap<usize, f32>,
    read: &[(usize, f32)],
    lam: f32,
) {
    for (t, v) in read {
        carry.insert_with(*t, (1.0 - lam) * v, |new, old| lam * old + new);
    }
}

/// **`mixDist` — the superposed read mixed into the base field, in PROBABILITY space.**
/// Returns `(1−α)·p_base + α·carry(t)` per vocabulary entry.
///
/// LINEAR, not log-linear, and that is `CountLMFloor.mixDist` rather than a preference: `[SETTLE]`
/// established log-linear pooling multiplies the two opinions, so no weight below 1 rescues a token
/// the base scores ≈ 0 — which is exactly what recalling an unfamiliar name requires. It is also why
/// this lane is NOT shaped like `route_recall`'s `logit += λ·ln(1+c)`: that face mixes integer COUNTS
/// additively in log space, and the boost is a normalized DISTRIBUTION whose whole job is to move mass
/// onto tokens the local field has already sent to zero.
///
/// Off the null cone by construction (`docs/NULLCELL-DERIVATION.md` §2): `p_base` is a softmax so every
/// entry is `> 0`, and `α < 1` keeps it so — no channel is ever zeroed, `N ≠ 0`, the Absorption Lemma
/// cannot fire. That is the whole claim the lane exists to test.
pub fn spinor_mix(
    logits: &[f32],
    carry: &apeiron::map::hashtrinity::CoordMap<usize, f32>,
    alpha: f32,
) -> Vec<f32> {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = logits.iter().map(|v| (v - mx).exp()).sum();
    logits
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            (1.0 - alpha) * ((l - mx).exp() / z) + alpha * carry.get(&i).copied().unwrap_or(0.0)
        })
        .collect()
}

/// **`SERVEFOLD_SPINOR_BIAS=<α>` — the BOOST lane on the carried decode path. OFF by default.**
///
/// `docs/NULLCELL-DERIVATION.md` §7's defect table names the boost for the echo/paste defect explicitly —
/// *"`spinor_read`'s superposed distribution"* — and its one-line design rule is *retrieval must be a
/// boost, never a projection*. Five paste arms are falsified and the derivation predicts that (a paste
/// is a projection, projections are null, the cone is absorbing). The boost, however, has only ever
/// been decoded through [`Engine::generate_spinor`], which holds no `Session`: pure argmax, no
/// [`apply_rep_pen`], no [`Session::said`], no `λR`. So it has never been measured against the pastes
/// on equal terms.
///
/// With this set, [`Engine::session_generate_stream`] mixes [`Session::spin`] into the post-penalty
/// field at every decode step, through [`spinor_mix`]/[`spinor_carry`]. Unset (the default) the field
/// is never read, nothing is allocated, and the tree reproduces the baseline **bit-for-bit** — D3's
/// standing requirement.
///
/// `SERVEFOLD_SPINOR_LAM=<λ>` is the carry rate, default `0.9`. Both defaults are arm (h)'s measured
/// settings (`α = 0.35`, `λ = 0.9`), so the lane changes the EMISSION PATH and nothing else.
pub fn spinor_bias() -> Option<f32> {
    let v = std::env::var("SERVEFOLD_SPINOR_BIAS").ok()?;
    if v.is_empty() || v == "off" || v == "0" {
        return None;
    }
    // A flag that parses to garbage and silently disables the lane is the "silent no-op reports a
    // number" trap wearing an env var. Refuse instead — `AGENTS.md`: flags are the real API.
    let a: f32 = v.parse().unwrap_or_else(|_| {
        panic!("SERVEFOLD_SPINOR_BIAS={v}: expected a mixing weight in (0,1], or `off`")
    });
    assert!(
        a > 0.0 && a <= 1.0,
        "SERVEFOLD_SPINOR_BIAS={a}: the mixing weight must lie in (0,1]"
    );
    Some(a)
}

/// The boost lane's carry rate — `SERVEFOLD_SPINOR_LAM`, default `0.9` (arm (h)'s).
pub fn spinor_lam() -> f32 {
    std::env::var("SERVEFOLD_SPINOR_LAM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.9)
}

impl Engine {
    /// Index `toks[from..]` into the session's RESONANCE store: a pooled whitened key every
    /// `stride` positions. `SpectralEmbed::pool` over a `w`-token window is the context's semantic
    /// code — `SpectralRecall`, "the meaning is in the company, not the spelling".
    ///
    /// Cost is O(n/stride) keys, not O(n): at stride 16 a 4000-token session is 250 keys.
    pub fn resonance_fold(
        &self,
        sess: &mut Session,
        toks: &[usize],
        from: usize,
        w: usize,
        stride: usize,
    ) {
        let Some(se) = self.spectral.as_ref() else {
            return;
        };
        let mut pos = from.max(w);
        while pos < toks.len() {
            let win: Vec<u32> = toks[pos - w..pos].iter().map(|&t| t as u32).collect();
            let v = se.pool(&win);
            let n = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            sess.res
                .push((v.iter().map(|x| (x / n) as f32).collect(), pos, 0.0));
            pos += stride.max(1);
        }
        // r(k) — each key's mean similarity to the rest. This is the HUBNESS term of CSLS
        // (`SpectralEmbed::fit_hub`/`sim_hub`, Conneau et al.): whitening isotropizes the AXES, this
        // removes the residual per-key bias in the SCORE. Recomputed on growth; O(m²) in keys, and m
        // is the strided count, not the token count.
        let m = sess.res.len();
        if m > 1 {
            let sims: Vec<f32> = (0..m)
                .map(|i| {
                    let acc: f32 = (0..m)
                        .filter(|&j| j != i)
                        .map(|j| {
                            sess.res[i]
                                .0
                                .iter()
                                .zip(&sess.res[j].0)
                                .map(|(a, b)| a * b)
                                .sum::<f32>()
                        })
                        .sum();
                    acc / (m - 1) as f32
                })
                .collect();
            for (e, r) in sess.res.iter_mut().zip(sims) {
                e.2 = r;
            }
        }
    }

    /// ⛔ **THIS RETURNS A SPAN, SO IT IS A PROJECTION, AND IT IS CLOSED. DO NOT WIRE IT.**
    /// `-> Option<Vec<usize>>`, body `toks[lo..hi].to_vec()` — a literal slice of tokens, i.e. a
    /// PASTE. `docs/NULLCELL-DERIVATION.md` §7's one-line design rule is *retrieval must be a boost,
    /// never a projection*; §1 adds that a span paste is a projection at the token level and §0's
    /// Absorption Lemma makes the cone inescapable once entered. This read is **doubly** on the
    /// cone — a strict `argmax` over the index (below), then the span. `STATE.md`'s CLOSED table
    /// carries it (*"returns a SPAN ⇒ a paste ⇒ §7's projection. BENCH-ONLY by decision"*,
    /// 2026-08-02, a code read, no run), and `[AC-PRODUCT-1]`/`[FRONTIER-3]` measured five paste
    /// arms losing to the no-paste carried arm. `6eeefa5` closes the other side at n = 144: the
    /// ORACLE *"is this span inside the true site"* scores **prec@4 0.792, BELOW the 0.806
    /// keep-everything base rate**, so the poison is not a selection failure and no sharpening of
    /// the address reaches it. **The distribution-valued face is [`Engine::spinor_read`]**, which
    /// is WIRED. `scripts/test-guards.py` pins the classification mechanically — the bench CLI is
    /// kept out of `foldindex.product_files()` *because* a transitive walk promotes this function.
    ///
    /// ⚠ **AND THE GATE THE CASE-FOR-WIRING RESTS ON HAS NEVER BEEN EXERCISED.** Both call sites
    /// (`bin/servefold/session.rs`, modes 6 and 11) pass `tau = 0.0, margin = 0.0`. `best.0` is the
    /// running max so `best.0 − second ≥ 0` always ⇒ **the dominance test can never fire**, and τ
    /// admits any above-average CSLS match. Every recorded number for this read was taken with the
    /// gate open, so *"its τ-gate is real"* is not evidence for it. ⚠ **And `rp` cannot re-measure
    /// it**: `rp`'s arms are `walk|spin|trunc|dense|cold` and none calls this — `rp` calls
    /// [`Engine::resonance_fold`] (the index) and [`Engine::spinor_read`] (the distribution). Any
    /// "re-measure through `rp`" is an rp ARM that does not exist, i.e. adding a mechanism to a
    /// closed question.
    ///
    /// **The GATED read: confident, or silent — as WRITTEN, not as CALLED.** Score every stored key
    /// by CSLS `2·cos(q,k) − r(q) − r(k)`, take the strict winner, and fire ONLY if it clears `tau`
    /// and beats the runner-up by `margin`. Otherwise return `None` and let the base speak
    /// untouched.
    ///
    /// `gated_silent`'s shape — silent unless recognized — is exactly what the ENTROPY router
    /// lacks: measured 11/12 → 3/12 because it spoke when it did not recognize.
    ///
    /// τ is on the CSLS scale, where 0 means "an above-average match", so the default is derived
    /// rather than chosen; `margin` is the strictness of the winner's dominance.
    ///
    /// ## What is established here, and by what
    ///
    /// * **Interpreted (bridge):** `GatedResonance.gated_retrieves` and `gated_silent`
    ///   (`Substrate/Algebra/Neural/GatedResonance.lean:81`, `:104`). ⚠ **Their hypotheses are on
    ///   `sim q e = ⟪q, e.1⟫`, a RAW INNER PRODUCT** — `hτ : τ ≤ ⟪q,k⟫`, `hmax : ∀ e ∈ s, … ⟪q,e.1⟫
    ///   < ⟪q,k⟫`, `hlow : ∀ e ∈ s, ⟪q,e.1⟫ < τ` — and `best` is `argmax (sim q)`. This function
    ///   picks and thresholds on the **CSLS** score `2·cos(q,k) − r(q) − r(k)`. CSLS is not a
    ///   monotone transform of cosine — REORDERING is its entire purpose (`[AC2-FUZZY]`, ±4–5 pts)
    ///   — so this argmax is not the theorem's `best` and this `tau` is not the theorem's `τ`.
    ///   ⚠ `gate_key_independent_retrieves`/`_silent` do not close the gap either: they transport
    ///   along a per-item map `φ : X → E` read by the SAME inner product, and CSLS's `−r(k)` is a
    ///   per-ENTRY additive offset no such `φ` produces.
    /// * **Asserted (not proved):** that the CSLS score admits a τ-gap at all on this key space,
    ///   and that `margin` is the strictness the correctness argument would need. Both are dials
    ///   here, measured nowhere in this file's citations.
    /// * **Retired:** the reading that made this function's gate an INSTANCE of the two theorems.
    ///   Recovering it needs either the score on bare `⟪q,k⟫` or a corpus theorem stated over the
    ///   CSLS score. Neither exists today, and ⚠ **this function has no switch for the first**: the
    ///   CSLS terms are computed inline here, unlike `SemStore`'s, which `SERVEFOLD_HUB` gates.
    ///   Adding one is a CODE change and is not made here, and the head of this doc says why it
    ///   would not be worth making. Context: `[AC2-FUZZY]` measured hubness at +4–5 pts offline,
    ///   and `STATE.md` 2026-08-03 records CSLS in the SERVED address as CLOSED (0.5B 8/12 → 5/12).
    // `resonance_span`, `spinor_fold_values`, `spinor_read_h`, and `generate_spinor_h` — the
    // hidden-valued/literal span-paste reads modes 5,6,7,8,11 in `servefold session` were the only
    // callers of — removed 2026-08-11 alongside those arms. `STATE.md`'s CLOSED table: "all five
    // lose to the no-paste carried arm" (`[AC-PRODUCT-1]`, `[FRONTIER-3]`); `resonance_span` itself
    // is "BENCH-ONLY by decision". `SPRAWL.md` item 1. `generate_spinor_h` wasn't SPRAWL.md's named
    // list but became genuinely dead the moment mode 8 (its only caller) was removed — verified via
    // grep before deletion, not assumed. `generate_spinor` (mode 7's decode call) is NOT in this
    // list: `bin/servefold/rp.rs:2399` still calls it independently.
    ///
    /// **THE SPINOR READ — superpose, never select.** The store is read the way
    /// `AttentionSpinor.softmax_attention_is_online_spinor` says a store IS read: an online-softmax
    /// fold whose two null coordinates are the running max `M` and running sum `S`. Every stored key
    /// contributes, weighted; nothing is picked.
    ///
    /// **This replaces `resonance_span`, it does not tune it.** That read took an ARGMAX over the
    /// index, yanked a span of TOKENS, and pasted it in front of the window. Three things wrong with
    /// that shape, all named in the corpus: an argmax is the DECAY regime that provably locks
    /// (`SpinorRecall.decay_recall_settles` — and it names "the discrete-argmax / count-table recall"
    /// as exactly that object); a node read in isolation is a blur because the identity is in the
    /// EDGES (`WebOfNodes`); and materializing retrieved text and re-encoding it is what derailed a
    /// 0.5B into an 80% loop. Superposition has none of those: no winner, no span, no text.
    ///
    /// The value at a stored key is its CONTINUATION token, so the superposed read is a DISTRIBUTION
    /// over continuations — `ResonanceRecall`'s fuzzy far-recall done as a fold instead of a lookup.
    /// It needs no model pass, only the token stream.
    ///
    /// **τ and the dominance margin disappear**: there is no gate to threshold when nothing is being
    /// selected. That the dials vanish is how this is checked to be the right shape.
    pub fn spinor_read(
        &self,
        sess: &Session,
        query: &[usize],
        toks: &[usize],
        beta: f32,
    ) -> Vec<(usize, f32)> {
        let Some(se) = self.spectral.as_ref() else {
            return Vec::new();
        };
        if sess.res.is_empty() {
            return Vec::new();
        }
        let w = query.len().min(32).max(4);
        let qw: Vec<u32> = query[query.len() - w..].iter().map(|&t| t as u32).collect();
        let qv = se.pool(&qw);
        let qn = qv.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        let q: Vec<f32> = qv.iter().map(|x| (x / qn) as f32).collect();
        // CSLS-corrected scores: whitening isotropizes the axes, the hub term removes the residual
        // per-key bias in the SCORE (`SpectralEmbed::sim_hub`).
        let ent: Vec<(Option<usize>, f32, f32)> = sess
            .res
            .iter()
            .map(|(k, i, h)| {
                (
                    toks.get(*i).copied(),
                    k.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>(),
                    *h,
                )
            })
            .collect();
        spinor_fold(&ent, beta, SPINOR_TOP)
    }

    /// Greedy decode with a carried SPINOR bias mixed into every step. The mixture is LINEAR in
    /// probability space — `CountLMFloor.mixDist` — because `[SETTLE]` established log-linear pooling
    /// cannot work here: it multiplies the two opinions, so no weight below 1 rescues a token the
    /// base scores ≈0, which is exactly what recalling an unfamiliar name requires.
    ///
    /// `carry` is the Law 3 contraction: the read is folded into a carried state at rate `1−lam`
    /// rather than re-derived per token, so the cue persists across the utterance instead of being a
    /// one-shot paste. `lam ≲ 1` is the live regime (`TrajectoryCoherence`: too much contraction
    /// collapses to repetition, none at all never settles).
    pub fn generate_spinor(
        &self,
        prompt: &[usize],
        p: &GenParams,
        read: &[(usize, f32)],
        alpha: f32,
        lam: f32,
    ) -> Vec<usize> {
        let mut st = self.fresh_decode_state(p);
        // the contracting carry is `insert_with(t, (1-lam)*v, |new, old| lam*old + new)` — the
        // decay lives in the COMBINER, which is what makes it a fold rather than a read-modify-write.
        let mut carry: apeiron::map::hashtrinity::CoordMap<usize, f32> =
            apeiron::map::hashtrinity::CoordMap::coordinate();
        let mut out = Vec::new();
        let mut pos = 0usize;
        let (mut logits, _) = self.prefill(&mut st, prompt);
        pos = prompt.len();
        for _ in 0..p.max_tokens {
            // carry ← lam·carry + (1−lam)·read   (the contracting fold, not a re-derivation)
            spinor_carry(&mut carry, read, lam);
            // mixDist: (1−α)·p_base + α·p_carry, in PROBABILITY space
            let pm = spinor_mix(&logits, &carry, alpha);
            let mut best = (0usize, f32::NEG_INFINITY);
            for (i, &v) in pm.iter().enumerate() {
                if v > best.1 {
                    best = (i, v);
                }
            }
            out.push(best.0);
            if Some(best.0) == p.eos {
                break;
            }
            logits = self.advance(&mut st, pos, best.0);
            pos += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{spinor_bias, spinor_carry, spinor_mix};

    /// **The boost is a BOOST: it never zeroes a channel, so the cone is unreachable.**
    ///
    /// `docs/NULLCELL-DERIVATION.md` §0's Absorption Lemma is the whole reason this lane exists — a
    /// projection puts the state on `N = 0` and no later multiplication leaves it. The mixture
    /// `(1−α)·p_base + α·carry` cannot: `p_base` is a softmax (strictly positive everywhere) and
    /// `α < 1`, so every one of the `V` channels stays `> 0` whatever the read says. This test is
    /// that sentence as an assertion, plus the two boundary facts the A/B rests on: `α = 0`
    /// reproduces the base field EXACTLY (so the arm degrades to the baseline), and the result is a
    /// probability distribution (so `ln` of it is a logit vector the sampler can read).
    #[test]
    fn the_boost_never_lands_on_the_null_cone() {
        let logits = [3.0f32, -40.0, 0.5, -100.0];
        let mut carry: apeiron::map::hashtrinity::CoordMap<usize, f32> =
            apeiron::map::hashtrinity::CoordMap::coordinate();
        // a read that puts ALL its mass on one continuation — the most projection-shaped input there is
        spinor_carry(&mut carry, &[(1usize, 1.0f32)], 0.0);
        let m = spinor_mix(&logits, &carry, 0.35);
        assert!(
            m.iter().all(|&x| x > 0.0),
            "a channel was zeroed: {m:?} — that is the cone, not a boost"
        );
        let z: f32 = m.iter().sum();
        assert!(
            (z - 1.0).abs() < 1e-5,
            "the mix is not a distribution: sums to {z}"
        );
        // α = 0 is the null control, and it must be the base softmax bit-for-bit.
        let base = spinor_mix(&logits, &carry, 0.0);
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let bz: f32 = logits.iter().map(|v| (v - mx).exp()).sum();
        for (i, &l) in logits.iter().enumerate() {
            assert_eq!(
                base[i],
                (l - mx).exp() / bz,
                "α = 0 must reproduce the base field exactly at {i}"
            );
        }
        // and the mass actually moved onto the read's continuation, by exactly α
        assert!(
            m[1] - base[1] > 0.34,
            "the boost did not move mass: {} → {}",
            base[1],
            m[1]
        );
    }

    /// **The carry CONTRACTS to the read, and it starts short of it.** `carry ← lam·carry + (1−lam)·read`
    /// with a fixed read is `(1 − lam^k)·read` — Law 3's `L < 1`, the cue ramping in over an utterance
    /// rather than being pasted at step 0. Pinned because the whole difference between this lane and a
    /// paste is that the read arrives as a rate.
    #[test]
    fn the_spinor_carry_ramps_to_the_read_and_never_past_it() {
        let read = [(5usize, 0.8f32)];
        let mut c: apeiron::map::hashtrinity::CoordMap<usize, f32> =
            apeiron::map::hashtrinity::CoordMap::coordinate();
        let (lam, mut prev) = (0.9f32, 0.0f32);
        for k in 1..=64 {
            spinor_carry(&mut c, &read, lam);
            let v = c.get(&5).copied().unwrap();
            assert!(v > prev, "step {k} did not advance: {prev} → {v}");
            assert!(v <= 0.8 + 1e-6, "step {k} overshot the read: {v} > 0.8");
            assert!(
                (v - (1.0 - lam.powi(k)) * 0.8).abs() < 1e-4,
                "step {k}: not (1 − lam^k)·read"
            );
            prev = v;
        }
    }

    /// **The lane is OFF unless asked, and a garbage flag REFUSES rather than no-opping.** `AGENTS.md`
    /// — flags are the real API; `STATE.md` § DISCIPLINE — a silent no-op reports a number.
    #[test]
    fn the_boost_lane_is_off_by_default() {
        // the test binary sets no env, which is the product default
        assert!(std::env::var_os("SERVEFOLD_SPINOR_BIAS").is_none() || spinor_bias().is_some());
        if std::env::var_os("SERVEFOLD_SPINOR_BIAS").is_none() {
            assert_eq!(spinor_bias(), None, "the boost lane must default OFF");
        }
    }
}
