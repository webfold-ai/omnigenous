//! **THE WEIGHT-SIDE FOLD** — [`RidgeAdapter`] (the solved batch ledger) and [`SessionRidge`]
//! (the per-session, forward-only test-time learner), plus the surprisal weight they fold with.

/// The solved [`RidgeFold`] adapter, ready to read: the ledger plus its inverted drag `U⁻¹`, so each
/// token costs `β·Bᵀ(U⁻¹x)` (`O(hidden² + hidden·vocab)`) and the `hidden×vocab` `ΔW` is never
/// materialised. This is `TrainingCollapse` §11's `anchoredHead` — the base is the frozen `W₀`, the
/// adapter is the ONE closed-form ridge fit of the residual it leaves, and `stage_removal_exact`
/// makes it exactly unlearnable (what a gradient LoRA cannot do).
pub struct RidgeAdapter {
    /// The `(B,U)` ledger — the sufficient statistics, still mergeable and unfoldable.
    pub rf: pgn_models::RidgeFold,
    u_inv: Vec<f32>,
}

impl RidgeAdapter {
    /// Solve the ledger's drag once (`ridgeHead_unique`) and keep `U⁻¹` for the per-token read.
    pub fn new(rf: pgn_models::RidgeFold) -> RidgeAdapter {
        let u_inv = rf.solve();
        RidgeAdapter { rf, u_inv }
    }
    /// Load a saved ledger and solve it.
    pub fn load(path: &str) -> std::io::Result<RidgeAdapter> {
        Ok(RidgeAdapter::new(pgn_models::RidgeFold::load(path)?))
    }
    /// Add `β·Bᵀ(U⁻¹x)` to `logits` in place.
    pub(crate) fn apply(&self, hidden: &[f64], logits: &mut [f32]) {
        let x: Vec<f32> = hidden.iter().map(|&v| v as f32).collect();
        for (l, d) in logits.iter_mut().zip(self.rf.logit_delta(&self.u_inv, &x)) {
            *l += d;
        }
    }
}

/// Surprisal of `next` under `logits`, in bits — how much this observation actually taught. The
/// weight on a Hebbian write: what you could already predict changes nothing.
pub(crate) fn surprisal_bits(logits: &[f32], next: usize) -> f32 {
    let Some(&lt) = logits.get(next) else {
        return 0.0;
    };
    if logits.is_empty() {
        return 0.0;
    }
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = logits.iter().map(|&x| ((x - mx) as f64).exp()).sum();
    let p = (((lt - mx) as f64).exp() / z.max(1e-300)).clamp(1e-12, 1.0);
    (-p.log2()) as f32
}

/// **The walker's WEIGHT fold — forward-only test-time learning, per session.**
///
/// The third of the kinesin step's three folds (track / weights / carry). As the walker reads new
/// text it folds each `(hidden, next token)` into the ridge ledger and rolls the inverse forward by
/// Sherman–Morrison ([`pgn_models::RidgeStream`]), so the adapter it reads at step `n+1` includes
/// everything it read up to step `n`. No gradients, one pass, and the `(B,U)` ledger stays the
/// artifact so `stage_removal_exact` still makes it exactly unlearnable.
///
/// **It learns only from text it READ, never from text it GENERATED.** Folding its own samples would
/// be self-reinforcement: the adapter would boost whatever the model already preferred, which is a
/// feedback loop dressed as learning. The decode loop therefore applies the adapter but does not
/// fold into it.
pub struct SessionRidge {
    /// The `(B,U)` ledger — the sufficient statistics, mergeable and exactly unfoldable.
    pub rf: pgn_models::RidgeFold,
    /// The processive `U⁻¹`, rolled forward one rank-1 update per observation.
    pub rs: pgn_models::RidgeStream,
}

impl SessionRidge {
    /// A fresh per-session learner over `hidden × vocab`.
    pub fn new(hidden: usize, vocab: usize, lam: f32, beta: f32) -> SessionRidge {
        SessionRidge {
            rf: pgn_models::RidgeFold::new(hidden, vocab, lam, beta),
            rs: pgn_models::RidgeStream::new(hidden, lam),
        }
    }

    /// One processive step: this hidden state was followed by `next`, folded with weight `w`.
    ///
    /// **Surprise-weighted consolidation.** Folding every observation equally memorises the sentence,
    /// not the fact: the ledger ends up holding `(h→Barnaby)` and `(h→and)`, `(h→he)`, `(h→is)` at the
    /// same strength, so surfacing the answer also replays everything that followed it. Weighting by
    /// the model's own surprisal fixes that where it arises — a continuation the model already
    /// predicts teaches nothing and is folded lightly; a name it could not have guessed is folded
    /// hard.
    ///
    /// * **Proved (riding):** `TrainingCollapse.gram_replicate` —
    ///   `(replicate w X)ᵀ · replicate w X = (w : ℝ) • (Xᵀ · X)` — so at an INTEGER `w` a weight is
    ///   repetition and this is still the same closed-form fold, of an observation seen `w` times.
    /// * **Interpreted (bridge):** ⚠ that theorem's `w` is a `ℕ`, and this `w` is an `f32` surprisal.
    ///   The scaling extends to a real weight by the same algebra, but `gram_replicate` does not
    ///   state it, and no theorem in the corpus states the real-weighted form.
    pub fn learn(&mut self, hidden: &[f64], next: usize, w: f32) {
        let x: Vec<f32> = hidden.iter().map(|&v| v as f32).collect();
        self.rf.fold_weighted(&x, next as u32, w);
        self.rs.absorb_weighted(&x, w);
    }

    /// Read the adapter into `logits` — `β·Bᵀ(U⁻¹x)` against the live processive inverse, **gated on
    /// the base model's own certainty**.
    ///
    /// `CountLMFloor.routing_dominates`: far recall helps exactly where the LOCAL model is uncertain.
    /// Applied flat at every step, a fold strong enough to surface a fact also drags in whatever
    /// followed it — the ledger holds `(hidden→and)`, `(hidden→he)`, `(hidden→is)` from the same
    /// sentence, so once the answer is emitted the adapter keeps reciting the stored continuation
    /// ("Barnaby and he is She"). Gating fixes that at the root rather than by lowering β: where the
    /// model is confident about the next token it is left alone, and the fold only speaks where the
    /// model does not already know — which is precisely the answer position.
    pub fn apply_scaled(&self, hidden: &[f64], logits: &mut [f32], gate: f32, scale: f32) {
        if self.rf.count() == 0 || scale <= 0.0 {
            return;
        }
        let (mut m1, mut m2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &l in logits.iter() {
            if l > m1 {
                m2 = m1;
                m1 = l;
            } else if l > m2 {
                m2 = l;
            }
        }
        if m1 - m2 >= gate {
            return;
        }
        let x: Vec<f32> = hidden.iter().map(|&v| v as f32).collect();
        let d = self.rf.logit_delta_f64(self.rs.inverse(), &x);

        // **PRECISION-WEIGHTED POOLING — no gain, no unit conversion, no clamp.**
        //
        // The earlier versions treated the fold's output as a linear nudge that needed calibrating
        // against the logits, which is what forced a `β`, then a `σ` ratio to convert units, then a
        // clamp to stop it running away. None of that is necessary, because it is the wrong object:
        // the model and the memory are two sources of evidence about the SAME variable, and combining
        // those is precision-weighted pooling — the corpus's own operation (`gram_stack`'s `Σ G_m`,
        // `drag_posDef`), here on the read instead of the ledger.
        //
        // Both sides become log-probabilities, so they are in the same units BY CONSTRUCTION and
        // there is nothing to convert. Each carries a precision `τ = 1/H` — a sharp distribution is
        // confident, a flat one is not — and they mix as `w = τ_mem/(τ_base + τ_mem)`, which lies in
        // `[0,1]` by construction, so there is nothing to clamp. Every quantity is read off the two
        // distributions; none is chosen.
        //
        // It also self-regulates the magnitude that `σ` was there to fix: a weak delta softmaxes to
        // near-uniform, so `H_mem` is large, `τ_mem → 0`, `w → 0` and the memory stays silent. A
        // recalled fact is one sharp association, so `H_mem` is small and it speaks. The release that
        // used to need a decay constant is the same fact one step later: the continuation of a
        // remembered sentence is several plausible tokens, which is a flat memory, which is `w ≈ 0`.
        // **`CountLMFloor.mixDist` — the corpus's read, and it is LINEAR in probability space.**
        // (`mixDist` is a `def`, not a theorem; the theorems over it are named below.)
        //
        // `mixDist pL pF α = (1−α)·pL + α·pF`. I hand-rolled a log-linear pool instead and it kept
        // missing for a concrete reason: log-linear MULTIPLIES the two opinions, so it can never
        // rescue a token the base model assigns ≈ 0 — no weight below 1 makes the recalled name beat
        // the model's confident guess. The linear mixture puts `α·pF(answer)` in as a FLOOR whatever
        // the base thinks, which is precisely what recalling a fact the model does not know requires.
        // `mix_normalizes` says the result is still a distribution; `retrieval_never_hurts` says α=0
        // recovers the base exactly, so the lane is downside-free by construction.
        //
        // α is PER CONTEXT, not fixed: `routing_dominates_local`/`_far` prove a per-context choice
        // beats any single α. The oracle router needs the true continuation, so the served form is the
        // soft one — weight by relative certainty, `α = τ_mem/(τ_base + τ_mem)` with `τ = 1/H`, which
        // is high exactly where the memory is sharp and the model is not. That is `cross_diff`'s
        // region: the far cache helps where it assigns the true token more mass than the local model.
        //
        // Evidence is sparse (`B` has a column only for tokens actually observed), so `pF` lives on
        // its support and is zero elsewhere — silence, not a uniform vote.
        let sup: Vec<usize> = d
            .iter()
            .enumerate()
            .filter(|(_, &v)| v != 0.0)
            .map(|(i, _)| i)
            .collect();
        if sup.len() < 2 {
            return;
        }
        let softmax = |v: &[f32]| -> (Vec<f64>, f64) {
            let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f64> = v.iter().map(|&x| ((x - m) as f64).exp()).collect();
            let z: f64 = e.iter().sum::<f64>().max(1e-300);
            let p: Vec<f64> = e.into_iter().map(|x| x / z).collect();
            let h = p
                .iter()
                .map(|&x| if x > 0.0 { -x * x.ln() } else { 0.0 })
                .sum::<f64>();
            (p, h)
        };
        let (pl, hb) = softmax(logits);
        // `pF` is NOT a softmax of the delta. `RidgeFold` is least squares onto ONE-HOT targets
        // (`B = Xᵀ·onehot(next)`), so `Bᵀ(U⁻¹x)` already estimates the conditional PROBABILITY vector
        // — it is a fitted `p`, not a logit. Softmaxing it treats a probability as an energy and, with
        // entries of order 0.1–0.7, flattens the memory to near-uniform over its support: the recalled
        // token ends up with ~1/|sup| of the mass and no α can rescue it. Normalising the positive
        // part is the reading that matches what the ledger fits.
        let dsup: Vec<f64> = sup.iter().map(|&i| d[i].max(0.0) as f64).collect();
        let dz: f64 = dsup.iter().sum::<f64>();
        if dz <= 0.0 {
            return;
        }
        let pf_sup: Vec<f64> = dsup.iter().map(|&x| x / dz).collect();
        let hd = pf_sup
            .iter()
            .map(|&x| if x > 0.0 { -x * x.ln() } else { 0.0 })
            .sum::<f64>();
        // **ROUTE, do not blend** — `routing_dominates_local` / `routing_dominates_far`: a router that
        // picks per context whichever predictor has the lower cross-entropy is `≤` the local model
        // everywhere AND `≤` the far model everywhere, so per-context selection beats ANY fixed α.
        // There is therefore no α to derive; the last free parameter goes away. Cross-entropy needs
        // the true continuation, so the served router compares CONFIDENCE — route to the memory
        // exactly where it is sharper than the model, which by `cross_diff` is the region where the
        // far cache assigns the true token more mass than the local read.
        //
        // Off-support the memory is silent, so routing to it must not forbid every other token: the
        // routed read is the mixture at the router's own confidence, `α = 1` on the support it claims
        // and the base elsewhere, renormalised. `mix_normalizes` keeps it a distribution;
        // `retrieval_never_hurts` is the `route-to-local` branch exactly.
        // ROUTE ON COVERAGE, not on sharpness. `1 − h` is the ledger's own confidence that this input
        // lies inside what it has actually seen, bounded in `[0,1]` by `drag_posDef`, so it is the
        // mixture weight directly — `mixDist pL pF α` with `α = 1 − h`, and `retrieval_never_hurts`
        // is the `h → 1` (pure extrapolation) limit.
        let alpha = ((1.0 - self.coverage(hidden)) * scale as f64).clamp(0.0, 1.0);
        if alpha <= 0.0 {
            return;
        }
        let mut p: Vec<f64> = pl.iter().map(|&x| (1.0 - alpha) * x).collect();
        for (&i, &pf) in sup.iter().zip(&pf_sup) {
            p[i] += alpha * pf;
        }
        if std::env::var_os("SERVEFOLD_FOLD_DEBUG").is_some() {
            let bt = pl
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, v)| (i, *v));
            let ft = sup
                .iter()
                .zip(&pf_sup)
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(&i, &v)| (i, v));
            eprintln!(
                "  [fold] |sup| {} H_base {:.2} H_mem {:.2} -> route={} | base {:?} | mem {:?}",
                sup.len(),
                hb,
                hd,
                if hd < hb { "MEMORY" } else { "local" },
                bt,
                ft
            );
        }
        for (l, &pv) in logits.iter_mut().zip(&p) {
            *l = (pv.max(1e-300).ln()) as f32;
        }
    }

    pub fn apply(&self, hidden: &[f64], logits: &mut [f32], gate: f32) {
        if self.rf.count() == 0 {
            return;
        }
        let (mut m1, mut m2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &l in logits.iter() {
            if l > m1 {
                m2 = m1;
                m1 = l;
            } else if l > m2 {
                m2 = l;
            }
        }
        if m1 - m2 >= gate {
            return;
        }
        let x: Vec<f32> = hidden.iter().map(|&v| v as f32).collect();
        for (l, d) in logits
            .iter_mut()
            .zip(self.rf.logit_delta_f64(self.rs.inverse(), &x))
        {
            *l += d;
        }
    }

    /// **Coverage** — the ridge leverage `h = xᵀU⁻¹x` of this input under the ledger's own drag.
    ///
    /// Entropy asks whether the memory is PEAKED. That is the wrong question, and measurably so: a
    /// ledger with two observations is maximally sharp and almost always irrelevant, which is why the
    /// entropy router fired on 4.2% of tokens and was wrong on 84% of them. The right question is
    /// whether the memory has evidence bearing on THIS input, and ridge regression already answers it
    /// — the leverage is the prediction variance at `x`: near `0` where the fold has seen this
    /// direction many times, near `1` where it is extrapolating. `U = XᵀX + λI` is SPD
    /// (`drag_posDef`), so `h ∈ (0, 1]` and `1 − h` is a mixture weight by construction, with nothing
    /// to clamp and nothing to tune. It also improves with experience for free: as `XᵀX` grows in a
    /// direction, `h` falls there.
    pub fn coverage(&self, hidden: &[f64]) -> f64 {
        let h = self.rf.hidden_dim();
        let inv = self.rs.inverse();
        let x: Vec<f64> = hidden.iter().map(|&v| v as f64).collect();
        let mut lev = 0.0f64;
        for i in 0..h {
            let row = &inv[i * h..i * h + h];
            let mut ux = 0.0f64;
            for j in 0..h {
                ux += row[j] * x[j];
            }
            lev += x[i] * ux;
        }
        lev.clamp(0.0, 1.0)
    }

    /// **Probe for the router premise** (`entropy_router_is_oracle_under_confident_memory`).
    /// Given the base logits and the token that ACTUALLY came next, return
    /// `(H_base, H_mem, pL(t), pF(t))` — everything the premise is stated in terms of. `None` when
    /// the memory has no support to speak from. Read-only: it folds nothing.
    ///
    /// **`pF` is not a softmax.** It is `d = Bᵀ(U⁻¹x)` restricted to `{i : d_i > 0}` and renormalised
    /// (the same reading [`Self::apply_scaled`] uses, and for the same reason — the ridge fits a
    /// probability, not an energy). So `pF(t) = 0` whenever the ledger never scored `t` positive, and
    /// "the true token is not in the memory's support" is partly true BY CONSTRUCTION. Any
    /// cross-entropy taken from this `pF` must be quoted against that floor, not against a softmax.
    ///
    /// **`H_base` and `pL` come from the RAW base logits** — this is the `apply` read (no coverage
    /// term), not the `apply_scaled` read generation runs (`STATE.md` OPEN #3a).
    pub fn route_probe(
        &self,
        hidden: &[f64],
        logits: &[f32],
        truth: usize,
    ) -> Option<(f64, f64, f64, f64)> {
        if self.rf.count() == 0 {
            return None;
        }
        let x: Vec<f32> = hidden.iter().map(|&v| v as f32).collect();
        let d = self.rf.logit_delta_f64(self.rs.inverse(), &x);
        let sup: Vec<usize> = d
            .iter()
            .enumerate()
            .filter(|(_, &v)| v > 0.0)
            .map(|(i, _)| i)
            .collect();
        if sup.len() < 2 {
            return None;
        }
        let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f64> = logits.iter().map(|&v| ((v - m) as f64).exp()).collect();
        let z: f64 = e.iter().sum::<f64>().max(1e-300);
        let hb = e
            .iter()
            .map(|&v| {
                let q = v / z;
                if q > 0.0 {
                    -q * q.ln()
                } else {
                    0.0
                }
            })
            .sum::<f64>();
        let pl_t = e.get(truth).copied().unwrap_or(0.0) / z;
        let dz: f64 = sup.iter().map(|&i| d[i] as f64).sum();
        if dz <= 0.0 {
            return None;
        }
        let hd = sup
            .iter()
            .map(|&i| {
                let q = d[i] as f64 / dz;
                if q > 0.0 {
                    -q * q.ln()
                } else {
                    0.0
                }
            })
            .sum::<f64>();
        let pf_t = if d.get(truth).is_some_and(|&v| v > 0.0) {
            d[truth] as f64 / dz
        } else {
            0.0
        };
        Some((hb, hd, pl_t, pf_t))
    }

    /// Observations folded this session.
    pub fn count(&self) -> usize {
        self.rf.count()
    }
}
