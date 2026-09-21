//! **THE DERIVED INVERSE TEMPERATURE** — [`BetaFold`], the Lagrange multiplier the READ stream
//! settles by Newton on its own stationarity, plus the two flags that say where it may be read
//! (every read of the FIELD) and where it may not (the draw).

/// `SERVEFOLD_FIELD=1` — print the decode field's shape per turn. Off by default; it costs one extra
/// O(vocab) pass per token.
pub(crate) fn field_probe() -> bool {
    std::env::var("SERVEFOLD_FIELD")
        .map(|v| v != "0")
        .unwrap_or(false)
}

/// The first two moments of the ENERGY under the tempered field — `E_{p_β}[z]` and `Var_{p_β}(z)`
/// with `p_β = softmax(β·z)` and the energy `E = −z` (`ThermalStatistics.boltzmannWeight`, sign
/// absorbed: `e^{-βE} = e^{βz}`). One max-shifted pass; `β > 0` so the shift cannot overflow.
///
/// These are exactly `−dℓ/dβ` and `d²ℓ/dβ²` of the tempered log-likelihood, which is why the settle
/// below is a Newton step and not a search.
fn beta_moments(logits: &[f32], beta: f64) -> (f64, f64) {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let (mut z, mut s1, mut s2) = (0.0f64, 0.0f64, 0.0f64);
    for &l in logits {
        let x = l as f64;
        let w = (beta * (x - mx)).exp();
        z += w;
        s1 += w * x;
        s2 += w * x * x;
    }
    let m = s1 / z.max(1e-300);
    (m, (s2 / z.max(1e-300) - m * m).max(0.0))
}

/// **The sampling temperature, DERIVED — `T = 1/β`, and `β` is the Lagrange multiplier the stream
/// fixes.** No dial: this object is settled from observed text and read by the decode loop.
///
/// **What `T` IS.**
/// * **Proved (riding):** `ThermalStatistics.maxent_forces_boltzmann`
///   (`Substrate/Algebra/Matter/ThermalStatistics.lean:120`) — for real `β, E, p` with `0 < p`,
///   `deriv (fun q => −(q·ln q) − β·E·q) p = 0 ↔ p = e^{−1−βE}`. The exponential SHAPE is the
///   unique stationary point of the constrained entropy density; it is not a modelling choice, and
///   `β` is the constraint's multiplier (`Substrate/StationaryPhase/Selection`, δS = 0).
/// * **Interpreted (bridge):** that this makes the DECODE FIELD `softmax(β·z)`. The theorem is
///   per-state and carries the normalisation multiplier folded into its own fixed point; taking the
///   step to a normalised distribution over a 151936-token vocabulary, and identifying the logits
///   with the energy as `E = −z`, are readings of it onto this sampler.
///
/// `β` is the same class of object as `Seed.freeEnergy`'s `lam` — a multiplier on a term, not a
/// preference — and `ROADMAP.md`'s rule for that class is that the operating point is SELECTED.
///
/// **What selects it.** The constraint value is the stream's own mean energy. Stationarity of the
/// tempered negative log-likelihood of the observed tokens,
/// `ℓ(β) = Σ_t [logsumexp(β·z_t) − β·z_{t,y_t}]`, is
///
/// ```text
///     Σ_t E_{p_β}[z_t]  =  Σ_t z_{t,y_t}        (predicted energy = realised energy)
/// ```
///
/// which is verbatim the maxent constraint `⟨E⟩_p = ⟨E⟩_obs`. So the CALIBRATION reading and the
/// δS = 0 reading are the same equation, not two candidates — that coincidence is the derivation.
/// `ℓ''(β) = Σ_t Var_{p_β}(z_t) ≥ 0`, so `ℓ` is convex in `β` and the root is unique.
///
/// **How it is solved.** Newton on `β`: `β ← β − g/h` with `g = Σ(E_{p_β}[z] − z_obs)` and
/// `h = Σ Var_{p_β}(z)`. State is three scalars; cost is one extra vocabulary pass per OBSERVED
/// token, none per emitted token. ⚠ Reading that step as `fe_descent_is_loop` /
/// `fe_rest_is_minimizer` is a BRIDGE, not an instance: those are stated for `constantStep (1−η·a)
/// (η·a·m)` — a FIXED affine map on a scalar QUADRATIC — whereas `h = ℓ''(β)` here is re-read every
/// batch and `ℓ` is convex but not quadratic, so the map is not constant and no `A`, `B` are pinned.
/// Uniqueness needs no citation and is stated two paragraphs up: `ℓ'' = Σ Var_{p_β}(z) ≥ 0` makes
/// `ℓ` convex, so the root is unique and the bracket below is sound.
///
/// **Why it may only read observed text.** If `y_t ~ p_β` then `E[z_{t,y_t}] = E_{p_β}[z_t]` by
/// definition, so the residual of self-generated text is zero in expectation at the `β` that drew
/// it — **every `β` is a fixed point of its own output**, and greedy (`β = ∞`) drives it to the
/// bracket's end instead. Measured by the `beta` harness on this box (0.5B-instruct, tern3, 96
/// self-authored greedy positions): residual **−2.098 / −2.379 / −1.084 nats/position** on
/// c4 / chat / Rust against **−9e−13 / −3e−7 / −2e−11** for the read text at its own root. The
/// model's own stream cannot select `β`; only text the session READ can. Hence `fold` is called
/// from the teacher-forced prefill paths and never from the decode loop.
///
/// **What it measures, on this box** (0.5B-instruct, tern3, 192–224 observed positions): the root
/// is `β* = 0.9266 / 0.8589 / 0.8068` ⇒ `T* = 1.079 / 1.164 / 1.239` on c4 / a 5-turn character
/// chat / Rust source. The 0.5B is mildly OVER-confident and the calibrated field is FLATTER than
/// the one it emits. An exact corollary of stationarity, and it holds to printed precision in all
/// three: at `β*`, `H(p_β*) = ℓ(β*)` — mean predicted entropy equals mean realised surprise
/// (3.5588 = 3.558846, 3.7578 = 3.757819, 1.0476 = 1.047608 nats). That is the lane's third reading
/// (calibration, `surprise_eq_info`) landing on the same equation as the first two.
///
/// ⚠ **This is the ESTIMATION multiplier, and it is NOT the sampler's operating point.** Measured
/// on the served surface, `fn`-level Rust graded by `rustc`, 20 tasks, one binary, one tree:
/// greedy **7/20** · `T = 1.0, top_p 0.95` **1/20** · this estimator settled at `T = 1.5495`
/// **0/20**, with the 5-turn character conversation coherent under greedy and word salad under the
/// derived `T`. The emission side's `δF = 0` is elsewhere: with `D = E_q[−log p]` and the rate
/// `R = H(q) ≥ 0` — the residual bits `Seed.lean` §1's three arms trade — BOTH terms are minimised
/// at `q = δ_argmax`, so **no `λ ≥ 0` selects `T > 0`** and greedy is the stationary point. The one
/// thing entropy ever bought the decode loop was the asymmetry that keeps an unmoved field from
/// making the pick the identity, and `034ef69` supplies that from [`penalty_support`] instead
/// (`select_is_two_paths_past_the_monad` is that reading's bridge, not its proof — its object is
/// `selectStep : ℕ → ℕ → ℕ`). Read this `β` for anything that reads
/// the FIELD (`mode_mass`, `H_local`, `H_base − H_mem`, an abstention `τ`), where `β = 1` understates
/// the entropy by 15.3 % / 35.2 % / 77.3 %; do not read it for the draw.
#[derive(Clone, Copy, Debug)]
pub struct BetaFold {
    /// The settled inverse temperature `β = 1/T`. Starts at the untempered field, `β = 1`.
    pub beta: f64,
    /// `Σ (E_{p_β}[z] − z_obs)` over the un-settled batch — `ℓ'(β)`.
    g: f64,
    /// `Σ Var_{p_β}(z)` over the un-settled batch — `ℓ''(β) ≥ 0`.
    h: f64,
    /// Positions in the un-settled batch.
    n: usize,
    /// The BRACKET `(lo, hi)` on the root. `ℓ'` is increasing in `β` (`ℓ'' ≥ 0`), so a batch with
    /// `ℓ' > 0` proves `β > β*` and one with `ℓ' < 0` proves `β < β*`; the bracket is that evidence
    /// carried. Undamped Newton off a 20-token turn overshoots to the clamp and back — measured,
    /// `β 0.1250 → 1.9779 → 0.1250` on served requests — because a short batch's `ℓ''` is small
    /// where the field is peaked. Safeguarding is the standard cure and costs no constant.
    lo: f64,
    hi: f64,
    /// Observed positions folded in total.
    pub seen: usize,
    /// Newton steps taken.
    pub steps: usize,
}

/// Positions per Newton step. Not a tuned constant: `h` is a sum of variances and the step is
/// `g/h`, so the batch only has to be large enough that `h > 0` is not one position's rounding —
/// convexity makes any batch size converge to the same root, and the trajectory is reported by the
/// `beta` harness.
const BETA_BATCH: usize = 64;

/// The bracket's initial ends. Not an operating point: `softmax(β·z)` over a 0.5B's ±25-nat logit
/// spread is already a point mass at `β = 8` and already uniform at `β = 1/8`, so outside this the
/// equation has no distribution left to solve for. Every measured root sits at `β ≈ 0.81…0.93`.
const BETA_LO: f64 = 0.125;
const BETA_HI: f64 = 8.0;

impl Default for BetaFold {
    fn default() -> Self {
        BetaFold::new()
    }
}

impl BetaFold {
    /// A fresh fold at the untempered field, `β = 1` (`T = 1`) — the OpenAI default, so an
    /// unsettled session reproduces the served baseline exactly.
    pub fn new() -> BetaFold {
        BetaFold {
            beta: 1.0,
            g: 0.0,
            h: 0.0,
            n: 0,
            lo: BETA_LO,
            hi: BETA_HI,
            seen: 0,
            steps: 0,
        }
    }

    /// Fold one OBSERVED `(logits, token)` pair: accumulate `ℓ'` and `ℓ''` at the current `β`, and
    /// take the Newton step once the batch is full.
    pub fn fold(&mut self, logits: &[f32], obs: usize) {
        let Some(&zo) = logits.get(obs) else { return };
        let (m, v) = beta_moments(logits, self.beta);
        self.g += m - zo as f64;
        self.h += v;
        self.n += 1;
        self.seen += 1;
        if self.n >= BETA_BATCH {
            self.settle();
        }
    }

    /// One **safeguarded** Newton step, then clear the batch: take `β − ℓ'/ℓ''` when it lands inside
    /// the bracket, else the geometric midpoint `√(lo·hi)` (geometric because `β` is a scale —
    /// `boltzmann_kB_is_units`: only the product `k_B·T` is physical, so the ruler bisects in ratio,
    /// not in difference). Bracket-plus-Newton is the textbook safeguard and introduces no constant:
    /// the bisection fallback alone already converges, Newton only makes it fast.
    pub fn settle(&mut self) {
        if self.h > 0.0 {
            // ℓ' is increasing in β, so the sign of this batch's ℓ' places β against the root.
            if self.g > 0.0 {
                self.hi = self.hi.min(self.beta);
            } else {
                self.lo = self.lo.max(self.beta);
            }
            let step = self.beta - self.g / self.h;
            self.beta = if step > self.lo && step < self.hi {
                step
            } else {
                (self.lo * self.hi).sqrt()
            };
            self.steps += 1;
        }
        self.g = 0.0;
        self.h = 0.0;
        self.n = 0;
    }

    /// The derived temperature `T = 1/β`.
    pub fn temperature(&self) -> f64 {
        1.0 / self.beta
    }

    /// The stationarity residual of the un-settled batch, `ℓ'(β)/n` in nats per position — zero at
    /// the derived operating point. This is the gate: a `β` that does not null it is not settled.
    pub fn residual(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.g / self.n as f64
        }
    }
}

/// `SERVEFOLD_TEMP=derive` — the decode loop reads [`BetaFold`] instead of `GenParams::temperature`.
/// Default OFF: the dial is untouched and the served output is bit-for-bit the baseline (`ROADMAP.md`
/// D3, the standing null control).
pub(crate) fn derived_temp() -> bool {
    std::env::var("SERVEFOLD_TEMP").map(|v| v == "derive") == Ok(true)
}

/// `SERVEFOLD_BETA=off` — the null control for the CALIBRATED READS. Default ON, and it is the
/// opposite default from [`derived_temp`] on purpose: `β` is measured to belong on everything that
/// READS the field and measured NOT to belong on the draw (greedy 7/20 vs the derived `T` 0/20).
/// With it off, every read falls back to `β = 1` and every recorded number reproduces exactly.
pub fn beta_reads() -> bool {
    std::env::var("SERVEFOLD_BETA").map(|v| v != "off") != Ok(false)
}

/// Whether the served session's estimator runs at all. The extra cost is one vocabulary pass per
/// OBSERVED token, so it is paid only by a path that reads `β`: the derived draw, or the field
/// probe. Both are off by default, so the default served path is bit-for-bit unchanged.
pub(crate) fn beta_folds() -> bool {
    derived_temp() || (field_probe() && beta_reads())
}

#[cfg(test)]
mod tests {
    use super::{beta_moments, derived_temp, BetaFold};

    /// **The derived `β` solves the maxent constraint, and the constant is CHECKED against a closed
    /// form, not tuned.** Two-symbol field `z = (a, 0)`: `E_{p_β}[z] = a·σ(βa)`, so stationarity
    /// `E_{p_β}[z] = mean z_obs = a·k/N` has the exact root `β* = ln(k/(N−k))/a`. At `a = 2` and
    /// `k/N = 0.8` that is `ln 4 / 2 = 0.6931…`, and [`BetaFold`] must find it from the stream alone.
    #[test]
    fn beta_settles_on_the_closed_form_root() {
        let z = [2.0f32, 0.0];
        let root = (0.8f64 / 0.2).ln() / 2.0;
        let mut bf = BetaFold::new();
        // 1000 observations, 80 % on symbol 0 — the only input is (field, observed token)
        for i in 0..1000usize {
            bf.fold(&z, usize::from(i % 5 == 4));
        }
        bf.settle();
        assert!(
            (bf.beta - root).abs() < 0.02,
            "β̂ {} vs closed form {root}",
            bf.beta
        );
        assert!((bf.temperature() - 1.0 / root).abs() < 0.05);
        assert!(bf.seen == 1000 && bf.steps > 0);
    }

    /// `beta_moments` IS the first two moments of `z` under `softmax(β·z)` — checked against the
    /// hand-computed two-symbol case at `β = 1`, `z = (1, 0)`: `p = (e/(1+e), 1/(1+e))`.
    #[test]
    fn beta_moments_are_the_tempered_moments() {
        let (m, v) = beta_moments(&[1.0f32, 0.0], 1.0);
        let p = 1.0f64.exp() / (1.0 + 1.0f64.exp());
        assert!((m - p).abs() < 1e-12, "{m} vs {p}");
        assert!((v - p * (1.0 - p)).abs() < 1e-12);
        // β → 0 is the uniform field: mean = the plain average of the logits
        let (m0, _) = beta_moments(&[4.0f32, 0.0], 1e-9);
        assert!((m0 - 2.0).abs() < 1e-6, "{m0}");
    }

    /// **D3, the standing null control.** `SERVEFOLD_TEMP` unset ⇒ the lane is off ⇒ the decode loop
    /// reads `GenParams::temperature` exactly as before. A lane that cannot be switched off did not
    /// ship a null control.
    #[test]
    fn derived_temperature_is_off_unless_asked() {
        assert!(!derived_temp());
        assert_eq!(BetaFold::new().beta, 1.0); // and an unsettled fold is the OpenAI default T = 1
    }
}
