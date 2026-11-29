//! **THE ROUTED READS** — the `κ = id` substrate vote (`route_recall`) and its `κ ≠ id` twin
//! (`route_resonance`), the D1 trigger that decides whether either fires, and the two CONSTRUCTED
//! indexes the walker can gather over instead (the column track and the SimHash lane).

use super::*;
use std::sync::atomic::Ordering;

/// **D1's signal, as the D2 trigger** (`SERVEFOLD_D1`).
///
/// The law is `LeverClassification.realizable_gate_helps_iff` (`LeverClassification.lean:153`):
/// a trigger helps **iff** `∑_{c∈G} w_c·(CE_far − CE_local) ≤ 0` over its own firing set, with
/// `oracle_gate_is_the_min` (`:161`) the ceiling any realizable gate is measured against. And the
/// reason an ENTROPY trigger is admissible at all is `WalkerServing.entropy_router_is_not_the_oracle`
/// (`WalkerServing.lean:192`): it rules entropy out as an ORACLE, not as a calibrated TRIGGER —
/// which is exactly the distinction AUROC 0.8084 is worth. `margin` (default) is the incumbent
/// top1−top2 cut and reproduces every recorded number; `entropy` is `H_local`, the measured-best
/// D1 signal (AUROC **0.8084** vs margin's 0.7731, n = 1499); `rate` is the RATE-MATCHED NULL —
/// fire on a fixed fraction of boundaries regardless of the field, which is the only comparison
/// that separates *"this trigger is calibrated"* from *"looking less is better"*.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum D1Signal {
    Margin,
    Entropy,
    Rate,
}

/// `SERVEFOLD_D1=margin|entropy|rate`. Unset ⇒ `Margin` ⇒ byte-identical to the pre-D1 path.
pub fn d1_signal() -> D1Signal {
    match std::env::var("SERVEFOLD_D1").ok().as_deref() {
        None | Some("") | Some("margin") => D1Signal::Margin,
        Some("entropy") => D1Signal::Entropy,
        Some("rate") => D1Signal::Rate,
        Some(v) => panic!("SERVEFOLD_D1={v}: expected `margin`, `entropy` or `rate`"),
    }
}

/// The trigger threshold. For `entropy` it is `H_local` in NATS, default **3.0** — the pre-lookup
/// candidate D2's λ band selected (54% firing, 1.33× a rate-matched null). For `rate` it is the
/// firing FRACTION in `[0,1]`, which is how a null is matched to a treatment's measured rate.
pub fn d1_tau() -> f32 {
    std::env::var("SERVEFOLD_D1_TAU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3.0)
}

/// Shannon entropy of the local field in NATS — `H_local`, D1's measured-best signal, and the
/// quantity `entropy_router_is_not_the_oracle` scopes (an oracle it is not; a trigger it may be).
/// Log-sum-exp form so a peaked field cannot
/// underflow. This is `H_local` — the quantity `servefold router` scored at AUROC 0.8084, computed
/// here on the SAME object (`Session::last_logits`) so the served trigger and the offline AUROC
/// are not two different signals wearing one name.
pub fn local_entropy(logits: &[f32]) -> f32 {
    if logits.is_empty() {
        return 0.0;
    }
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut z = 0.0f64;
    for &l in logits {
        z += ((l - mx) as f64).exp();
    }
    if z <= 0.0 {
        return 0.0;
    }
    let lse = z.ln() + mx as f64;
    let mut h = 0.0f64;
    for &l in logits {
        let lp = l as f64 - lse;
        let pr = lp.exp();
        if pr > 0.0 {
            h -= pr * lp;
        }
    }
    h as f32
}

impl Engine {
    /// Fold the just-folded token into the substrate, then ROUTE its exact continuations into the
    /// boundary logits — gated to where the local model is uncertain (`routing_dominates`). Shallow
    /// fusion: a continuation seen `c` times gains `λ·ln(1+c)`. The substrate is the lossless accumulator
    /// of the same fold the decode state runs compressed (`attention-is-the-unwound-fold`), so this is
    /// the fold's far-recall, exact and untrained — the induction head, for free.
    pub(crate) fn route_recall(&self, sess: &mut Session, p: &GenParams, mine: bool) {
        if !p.recall || sess.last_logits.is_empty() || sess.toks.is_empty() {
            return;
        }
        RECALL_STATS[0].fetch_add(1, Ordering::Relaxed);
        // Fold the newest token into the substrate (append-only, O(1)/token), with its AUTHOR:
        // `mine` is true only at the decode loop's own call site, false at the six prefill/scoring
        // ones. This is the cheapest provenance in the system — the caller already knows.
        if let Some(sub) = &mut sess.sub {
            let t = *sess.toks.last().unwrap() as u32;
            sub.fold_marked(&[t], mine);
        }
        // The FOLD above is unconditional and stays that way — it is how the substrate grows. What
        // follows is the VOTE.
        //
        // ⚠ THIS COMMENT USED TO SAY "and the vote is off by default". IT IS ON BY DEFAULT.
        // [`route_votes`] is `env("SERVEFOLD_ROUTE") != "off"`, so unset ⇒ true, and `STATE.md`
        // agrees from the other side: switching the lane off is described as an ACTION that costs
        // `[SUB-BITS]` (2.2537 → 2.0824). A default stated backwards in the one comment a reader
        // checks is the `AGENTS.md` § *flags are the real API* trap — and it matters here more than
        // most, because everything below is the D1 trigger: if the vote were really off, all three
        // `SERVEFOLD_D1` modes would be bit-identical and a three-way A/B over them would be three
        // runs of the same code printing a difference of zero.
        if !route_votes() {
            return;
        }
        // ── D1 → D2: THE PRE-LOOKUP TRIGGER ─────────────────────────────────────────────────
        // The default is the top1−top2 MARGIN: confident local model ⇒ leave it alone. That is
        // `−loc_margin`, D1's SECOND-best signal (AUROC 0.7731), and at `recall_gate = 4.0` it
        // passes **90.3% of boundaries** — `STATE.md`: *"a trigger at 90.3% is not a trigger."*
        //
        // `H_local` is the measured-best D1 signal (**AUROC 0.8084**, `servefold router`, n = 1499)
        // and had never been wired anywhere, so D2's *"look up only THEN"* has only ever been
        // graded in the always-on regime. `SERVEFOLD_D1=entropy` selects it; `SERVEFOLD_D1_TAU`
        // sets the threshold, default **3.0** — the pre-lookup candidate scored inside D2's λ band
        // (0.154…0.548) at **54% firing, 1.33× a rate-matched null**. Not a tuned constant: it is
        // the value that band selected, quoted from the sweep that produced it.
        //
        // ⚠ Default is `margin`, so with the env unset this branch is byte-for-byte the previous
        // code and every recorded number reproduces — D3's standing requirement.
        let fire = match d1_signal() {
            D1Signal::Margin => {
                let (mut m1, mut m2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                for &l in &sess.last_logits {
                    if l > m1 {
                        m2 = m1;
                        m1 = l;
                    } else if l > m2 {
                        m2 = l;
                    }
                }
                m1 - m2 < p.recall_gate
            }
            // Shannon entropy of the local field, in NATS, computed in the log-sum-exp form so a
            // peaked field cannot underflow the sum. High entropy ⇒ the model does not know ⇒ look.
            D1Signal::Entropy => local_entropy(&sess.last_logits) >= d1_tau(),
            // The ablation the band's own null needs: fire at a FIXED RATE, ignoring the field.
            // Without it, "the trigger helps" cannot be separated from "looking less helps"
            // (`STATE.md`: the pre-lookup candidates beat a RATE-MATCHED null by 1.33×/1.60×, and
            // that null is the comparison, not the always-on arm).
            D1Signal::Rate => {
                let n = D1_STATS[3].fetch_add(1, Ordering::Relaxed) as f64;
                let r = (d1_tau() as f64).clamp(0.0, 1.0);
                ((n + 1.0) * r).floor() > (n * r).floor()
            }
        };
        D1_STATS[0].fetch_add(1, Ordering::Relaxed);
        if !fire {
            return;
        }
        D1_STATS[1].fetch_add(1, Ordering::Relaxed);
        RECALL_STATS[1].fetch_add(1, Ordering::Relaxed);
        // ── THE VOTE AS A BOOSTING ROUND (`SERVEFOLD_NEWTON=1`) ──────────────────────────────
        // `INDEX.md` has no row for this: it is not a new mechanism but a different MAGNITUDE for
        // the existing `route_recall` mix, so nothing is added to the wiring census.
        //
        // Shallow fusion adds `λ·ln(1+c)` with `recall_lambda` = 3.0 — a tuned constant with no
        // derivation, which `AGENTS.md` § *Derive, don't guess* calls a red flag. `boostfold` has the
        // derived form and it is the same object: gradient boosting's round is
        // `F_m = F_{m−1} + γ·h_m` (its own header: *"`boost_round`, `SpinorLoop`-shaped:
        // `preds_t = U(preds_{t−1})`"*) — an ADDITIVE correction that never replaces, which is `N=1`
        // invertible, i.e. `NULLCELL-DERIVATION` §7's BOOST. Same operation, two vocabularies; I had
        // dismissed the crate as unrelated on the strength of the word "gradient".
        //
        // The leaf is `LeafStat::value(λ) = −Σg/(Σh+λ)`, a Newton step. For cross-entropy at the
        // softmax, `g = p_model(t) − q_evidence(t)` and `h = p(1−p)`, so the correction is
        // **fitted to the RESIDUAL**: where the model already agrees with the evidence `g → 0` and
        // it vanishes; where the model is confidently wrong `h → 0` and it grows. A blanket
        // `λ·ln(1+c)` cannot do either, and firing where it should not is the poisoning measured on
        // D0 clause (c).
        let newton = std::env::var_os("SERVEFOLD_NEWTON").is_some();
        if newton && !sess.last_logits.is_empty() {
            let votes: Vec<(u32, i32)> = sess.recall_votes(p.recall_order);
            let tot: f64 = votes.iter().map(|(_, c)| *c as f64).sum::<f64>().max(1.0);
            let mx = sess
                .last_logits
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max) as f64;
            let z: f64 = sess
                .last_logits
                .iter()
                .map(|&l| ((l as f64) - mx).exp())
                .sum::<f64>()
                .max(1e-30);
            for (t, c) in &votes {
                let Some(l) = sess.last_logits.get_mut(*t as usize) else {
                    continue;
                };
                let pm = (((*l as f64) - mx).exp() / z).clamp(1e-9, 1.0 - 1e-9);
                let q = *c as f64 / tot;
                // one row's ledger: the residual and its curvature, in boostfold's own type.
                let leaf = modelfold::boost::LeafStat {
                    grad: pm - q,
                    hess: pm * (1.0 - pm),
                };
                *l += leaf.value(p.recall_lambda as f64) as f32;
            }
        }
        for (t, c) in sess.recall_votes(p.recall_order) {
            if newton {
                break;
            }
            RECALL_STATS[2].fetch_add(1, Ordering::Relaxed);
            if let Some(l) = sess.last_logits.get_mut(t as usize) {
                *l += p.recall_lambda * (1.0 + c as f32).ln();
                RECALL_STATS[3].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// [`Self::route_recall`] at a PREFILL site, where the author is [`self_mask`]'s answer rather
    /// than a constant. `apply` is the lane switch (`SERVEFOLD_SELFVOTE=allow` ⇒ false); the meter is
    /// read off `mine` either way, so the null control prints the same counters as the lane.
    pub(crate) fn route_prefill(&self, sess: &mut Session, p: &GenParams, mine: bool, apply: bool) {
        if p.recall {
            GATHER_STATS[5].fetch_add(1, Ordering::Relaxed);
            if mine {
                GATHER_STATS[6].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.route_recall(sess, p, mine && apply);
    }

    /// **`route_recall`'s `κ ≠ id` twin.** Fold the newest token into the vote lane, then route the
    /// lane's continuations into the boundary logits — same shallow fusion `λ·ln(1+c)`, same place in
    /// the loop, different key and a different gate.
    ///
    /// Two things distinguish it, and both are the point:
    ///
    /// **The key is fuzzy.** `route_recall` reads a store whose hit condition is exact token equality
    /// on an `order_h`-gram, and Law 1 proves that lane is INERT on a context never seen verbatim.
    /// This one reads the pooled whitened spectral key through independent SimHash tables, which is
    /// the lane `ResonanceRecall.fuzzy_recall` covers and the only one that can fire on a paraphrase.
    ///
    /// **The gate is COVERAGE, not confidence.** `recall_gate` asks whether the BASE model is
    /// unsure — a property of the predictor, not of the ledger — and `entropy_router_is_not_the_oracle`
    /// rules out that whole family (its witness reduces to `16 < 27`: a memory can be sharp about the
    /// wrong token). `agree` asks how many independent tables place this token in the query's bucket,
    /// i.e. whether the ledger holds evidence bearing on THIS input. ⚠ **`LSHRecall.clean_recall`
    /// proves recall ⟺ `agree ≥ 1` on a store built by `madd κ c y memptyStore` — ONE binding, no
    /// distractors** (plus `[Nontrivial Sym]`). The served ledger holds thousands, so what carries
    /// over unconditionally is the ⟸ direction's shape, not the biconditional: **Proved (riding)**
    /// for the single-binding store, **Interpreted (bridge)** for this one. `needle_beats_iff` makes
    /// the margin `agree − max distractor vote` an exact integer bounded by the table count, and
    /// that is the form the served store actually needs. Nothing is tuned, and no distribution is
    /// inspected.
    ///
    /// `LeverClassification.realizable_gate_helps_iff` is what this must eventually satisfy: a gate
    /// beats the pure-local read iff `∑_{c∈G} w_c·(CE_far − CE_local) ≤ 0` over its own firing set.
    /// Raising `vote_agree` SHRINKS `G`, which is the only direction that can lower that sum — the
    /// measured served gate costs +14.18 nats where it currently fires.
    pub(crate) fn route_resonance(&self, sess: &mut Session, p: &GenParams) {
        if !p.vote_lane || sess.last_logits.is_empty() || sess.toks.is_empty() {
            return;
        }
        let Some(w) = sess.vlane.as_ref().map(|l| l.w) else {
            return;
        };
        if sess.toks.len() < w {
            return;
        }
        RESONANCE_STATS[0].fetch_add(1, Ordering::Relaxed);

        // FOLD FIRST, UNCONDITIONALLY. This was a self-sustaining no-op when the fold sat below the
        // read's early return: an empty lane returns `None`, the early return skips the fold, so the
        // lane stays empty and returns `None` forever. Measured on the first smoke run — 624
        // boundaries, 0 votes returned — and it is exactly the failure the counters exist to make
        // visible rather than to hide behind a plausible arm score.
        //
        // Folding first is still honest about self-votes: the pair written is
        // (window ending at n-1) → toks[n-1], entirely in the past, while the query below is the
        // window ending at n, predicting a token that does not exist yet. Different window, and the
        // label being predicted is never the label just written.
        let n = sess.toks.len();
        if n > w {
            let win: Vec<u32> = sess.toks[n - w - 1..n - 1]
                .iter()
                .map(|&t| t as u32)
                .collect();
            let label = sess.toks[n - 1] as u32;
            if let Some(lane) = sess.vlane.as_mut() {
                lane.fold_one(&win, label);
            }
        }

        // The query is the trailing `w`-token window — the same shape the lane was folded on.
        let q: Vec<u32> = sess.toks[n - w..].iter().map(|&t| t as u32).collect();
        let Some(votes) = sess.vlane.as_ref().and_then(|l| l.vote_counts(&q)) else {
            return;
        };
        RESONANCE_STATS[1].fetch_add(1, Ordering::Relaxed);
        for (t, agree) in votes {
            if (agree as u32) < p.vote_agree {
                continue; // below coverage: the ledger has nothing bearing on this input
            }
            RESONANCE_STATS[2].fetch_add(1, Ordering::Relaxed);
            if let Some(l) = sess.last_logits.get_mut(t as usize) {
                *l += p.vote_lambda * (1.0 + agree as f32).ln();
                RESONANCE_STATS[3].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Lay the constructed track over `toks` starting at stream position `from`: one key per GIST of
    /// tokens, pooled from the model's own embedding rows, whitened and projected. Cheap because it
    /// runs once per gist rather than once per token, and it touches no model forward — the track is
    /// laid at store speed, exactly like the substrate.
    pub(crate) fn extend_track(&self, sess: &mut Session, toks: &[usize], from: usize) {
        let Some(tr) = sess.track.as_mut() else {
            return;
        };
        let h = self.model.cfg.hidden;
        let row = |t: usize| -> &[f32] { &self.model.embed.cpu[t * h..t * h + h] };
        if !tr.key.ready() {
            // Whitening statistics from the rows actually seen (Law 4). Until they exist the space is
            // anisotropic and clustering it would measure the shared frame, not the content.
            let sample: Vec<&[f32]> = toks.iter().take(4096).map(|&t| row(t)).collect();
            let stats: Vec<&'static [f32]> = sample
                .iter()
                .map(|r| unsafe { std::mem::transmute::<&[f32], &'static [f32]>(*r) })
                .collect();
            tr.key.calibrate(stats.into_iter());
            if !tr.key.ready() {
                return;
            }
        }
        let mut i = 0;
        while i + poskey::GIST <= toks.len() {
            let rows: Vec<&[f32]> = toks[i..i + poskey::GIST].iter().map(|&t| row(t)).collect();
            let mut buf = std::mem::take(&mut tr.buf);
            tr.key.key_into(&rows, &mut buf);
            tr.field.absorb(&buf, (from + i) as u32);
            tr.buf = buf;
            i += poskey::GIST;
        }
    }

    /// Index `toks` into the SimHash lane, payload = stream position. One window per token step so a
    /// cue is findable wherever it starts; the lane's tables make that cheap.
    pub(crate) fn extend_lane(&self, sess: &mut Session, toks: &[usize], from: usize) {
        let Some(lane) = sess.lane.as_mut() else {
            return;
        };
        let w = lane.w;
        if toks.len() < w {
            return;
        }
        let u: Vec<u32> = toks.iter().map(|&t| t as u32).collect();
        for i in 0..=u.len() - w {
            lane.fold_one(&u[i..i + w], (from + i) as u32);
        }
    }

    /// Index `toks` into the VOTE lane, payload = **the observed next token**. Same key space, same
    /// tables, same cost as [`Self::extend_lane`]; only the payload differs, and that is the whole
    /// difference between a span read and a distribution read.
    ///
    /// This is `SpectralLane::fold`'s own semantics ("bump each table's bucket of the window's κ with
    /// the observed next token"), lifted to the session so it can run incrementally on absorbed
    /// history rather than over a corpus in one shot. A window ending at `i` predicts `u[i]`, so the
    /// last window has no label and is skipped.
    pub(crate) fn extend_vlane(&self, sess: &mut Session, toks: &[usize]) {
        let Some(lane) = sess.vlane.as_mut() else {
            return;
        };
        let w = lane.w;
        if toks.len() <= w {
            return;
        }
        let u: Vec<u32> = toks.iter().map(|&t| t as u32).collect();
        for i in w..u.len() {
            lane.fold_one(&u[i - w..i], u[i]);
        }
    }

    /// **Retrieval through the proven lane.** The query's pooled window is hashed under every table;
    /// positions that collide vote, and the vote count IS the near-twin evidence
    /// (`CosineRecall.cosine_near_twin_recall` gives the per-hyperplane certificate — ⚠ under its
    /// hypothesis `∀ u ∈ us, ‖u‖·‖node q − node c‖ < |⟪u, node q⟫|`, which nothing here checks;
    /// `LSHRecall.clean_recall` fires at `agree ≥ 1` on a SINGLE-binding store, see
    /// [`Engine::route_resonance`] for what that does and does not transport).
    /// Positions are kept in vote order down to the participation-ratio width of the vote
    /// distribution — so how much gets pulled is still answered by the query, not by a constant.
    pub(crate) fn gather_lane(&self, sess: &Session, query: &[usize]) -> Vec<Vec<usize>> {
        let Some(lane) = sess.lane.as_ref() else {
            return Vec::new();
        };
        let w = lane.w;
        if query.len() < w {
            return Vec::new();
        }
        // Query with EVERY window of the question, not the last `w` tokens. A chat prompt's tail is
        // `<|im_end|>\n<|im_start|>assistant\n` — pure template — so a tail slice asks the lane "what
        // resembles a turn marker", which is why the needle never surfaced. The lane is
        // content-addressed: slide over the question and let every content window vote, then sum. A
        // cue that matches on any window is found regardless of where in the question it sits.
        let u: Vec<u32> = query.iter().map(|&t| t as u32).collect();
        // summing per-window votes across every offset of the question is `insertWith(+)` — the
        // same fold `vote_counts` runs one level down, so the two compose as one commutative
        // monoid rather than two hash tables talking through a Vec.
        let mut tally: apeiron::map::hashtrinity::CoordMap<u32, i32> =
            apeiron::map::hashtrinity::CoordMap::coordinate();
        for i in 0..=u.len().saturating_sub(w) {
            let Some(v) = lane.vote_counts(&u[i..i + w]) else {
                continue;
            };
            for (p, c) in v {
                tally.insert_with(p, c, |new, old| new + old);
            }
        }
        if tally.is_empty() {
            return Vec::new();
        }
        let mut votes: Vec<(u32, i32)> = tally.iter().map(|(k, &v)| (k, v)).collect();
        votes.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        // the derived width again: PR of the vote distribution, not a top-k constant.
        let tot: f64 = votes.iter().map(|&(_, c)| c.max(0) as f64).sum();
        let take = if tot > 0.0 {
            let pr = 1.0
                / votes
                    .iter()
                    .map(|&(_, c)| {
                        let p = c.max(0) as f64 / tot;
                        p * p
                    })
                    .sum::<f64>();
            ((pr - 1e-6).ceil() as usize).clamp(1, votes.len())
        } else {
            1
        };
        let mut ps: Vec<u32> = votes.into_iter().take(take).map(|(p, _)| p).collect();
        ps.sort_unstable();
        if std::env::var_os("SERVEFOLD_WALK_DEBUG").is_some() {
            eprintln!("  [lane] vote -> {} position(s) kept", ps.len());
        }
        poskey::runs(&ps, w)
            .into_iter()
            .map(|(lo, hi)| sess.history_span(lo, hi))
            .collect()
    }

    /// Gather the track for `query` and return the yanked spans, in stream order. **No span width and
    /// no span count appear here**: the columns say which positions belong together, the participation
    /// ratio says how many columns this query needs, and contiguous positions merge into one run.
    pub(crate) fn gather_track(&self, sess: &Session, query: &[usize]) -> Vec<Vec<usize>> {
        let Some(tr) = sess.track.as_ref() else {
            return Vec::new();
        };
        if !tr.key.ready() || tr.field.is_empty() {
            return Vec::new();
        }
        let h = self.model.cfg.hidden;
        let tail = &query[query.len().saturating_sub(poskey::GIST)..];
        let rows: Vec<&[f32]> = tail
            .iter()
            .map(|&t| &self.model.embed.cpu[t * h..t * h + h])
            .collect();
        let mut k = vec![0.0f32; poskey::DIM];
        tr.key.key_into(&rows, &mut k);
        let ps = tr.field.gather_positions(&k);
        if std::env::var_os("SERVEFOLD_WALK_DEBUG").is_some() {
            eprintln!(
                "  [track] {} columns over {} keys | query PR {:.2} -> {} column(s), {} position(s)",
                tr.field.len(),
                tr.field.total_members(),
                tr.field.participation(&k),
                tr.field.gather(&k).len(),
                ps.len()
            );
        }
        poskey::runs(&ps, poskey::GIST)
            .into_iter()
            .map(|(lo, hi)| sess.history_span(lo, hi))
            .collect()
    }
}

/// **`SERVEFOLD_ROUTE=off` — the κ = id substrate VOTE lane. It stays ON by default; `off` is the
/// null control and is the configuration measured below.**
///
/// ⚠ **The default is ON deliberately.** Switching this lane off is the cheapest way to kill walk's
/// residual echo, but it would give up a measured win: `[SUB-BITS]` (`docs/STATE-ARCHIVE.md:3100`) is
/// **bits/tok 2.2537 → 2.0824, −7.6%, "only the gated vote differs"** — this lane is exactly what
/// bought that. Owner's call, 2026-07-31: keep it on and fix the root cause instead.
///
/// **The root cause was AUTHORSHIP, and it is fixed** ([`self_mask`],
/// [`pgn_models::ColdStore::skip_self_votes`], null control `SERVEFOLD_SELFVOTE=allow`). The prefill
/// re-folded the reassembled window into `sub` with a constant `mine = false`, so the model's own
/// replies sat in the store marked as READ text 2–3× over, and `retrieve` — which never learned the
/// bit `589cdc9` gave `find`/`occurrences` — voted every copy back. Filtering `retrieve` alone would
/// have dropped only the decode-time copy, which is why the order was authorship first.
///
/// [`Engine::route_recall`]'s second half adds `λ·ln(1+c)` to the logit of every exact continuation
/// of the current `recall_order`-token suffix found in the substrate. `[SUB-BITS]` is untouched by
/// the fix by construction: that harness absorbs a document and teacher-forces held-out text, so its
/// emission queue is empty and its store carries zero self-authored positions.
///
/// Measured on `rp` (0.5B-instruct, 20 turns × 1 persona × 3 seeds, window 640, one binary,
/// `SERVEFOLD_ROUTE` the only difference): the lane fired at **16149 of 17874 boundaries (90.3 %)**
/// and added **10936** logit votes; switching it off took walk turn echo **2.9 % → 0.2 %** (below
/// `trunc`'s 0.8 %) and verbatim self-copies **3 → 0**, at **MEMORY 3/12 → 3/10** (the same three
/// hits; two probes moved in-window), ANTI-LEAK 0/12, PERSONA 0/5 and DoD-4 100 % abstain / 0 %
/// confab all unmoved. Nothing it was supposed to buy was measurable, and `rank_continuations`
/// builds a fresh state, so the lane cannot reach the graded axes except through the transcript it
/// degrades.
///
/// A trigger at 90.3 % is not a trigger; it is the dense interference `ROADMAP.md` DoD 3 already
/// falsified in this lane's `κ ≠ id` twin, and `realizable_gate_helps_iff`'s scalar has **never been
/// computed for it** — that scalar, over the `AC2` store and with the rate term in it (`6f9597a`), is
/// what should decide this lane's firing set rather than a default flip. `[WALK-3]` is respected
/// either way: nothing the walker RETRIEVED is suppressed, the yank hands the evidence over intact.
fn route_votes() -> bool {
    std::env::var("SERVEFOLD_ROUTE").map(|v| v == "off") != Ok(true)
}
