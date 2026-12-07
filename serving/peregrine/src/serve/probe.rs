//! **THE MEASURING INSTRUMENTS** — everything here GRADES rather than serves: the comparability
//! gate a control must pass before it may be quoted, the cloze ranking, the echo readout, session
//! bits/token, the per-boundary router record ([`RouteRec`]) and the rank statistic ([`auroc`])
//! that reads DoD 1's outcome off it.
//!
//! They live apart from the serving path on purpose: an instrument that shares a code path with
//! the thing it measures cannot be a control for it.

use super::*;
use std::sync::atomic::Ordering;

/// `(calibrated ranks, untempered ranks, β*)` — what the rank bodies return.
type RankedConts = (Vec<(f64, usize)>, Vec<(f64, usize)>, f64);

/// **A CONTROL MUST DIFFER FROM ITS TREATMENT IN THE DECLARED VARIABLE AND NOTHING ELSE.**
///
/// Returns `Err(explanation)` when a control and the arm it is quoted against disagree on a
/// dimension that is NOT the thing under test — here, the size of the context each was scored on.
/// `tol` is the fraction by which they may differ (0.25 = 25%).
///
/// WHY THIS EXISTS. Three separate defects on 2026-07-31/08-01 were all this one class, and each
/// printed a clean number that a human then reasoned from:
///
/// 1. **`rp`'s MEMORY exclusion** (`b9b40f9`) decided "was this fact still on screen?" on `active`,
///    which for the walk arm CONTAINS THE RETRIEVED EVIDENCE — so the control included the
///    treatment, and every probe the gather succeeded on was deleted from its own denominator. A
///    perfect gather scored 0/0.
/// 2. **`scripts/d0_work.py`'s peer** was given a 16k context on a 1247-token transcript, so the
///    arm meant to be under retention pressure had nothing to forget. Both arms scored exactly
///    their own floor and the run measured raw capability, not retention.
/// 3. **`rp`'s reveal-absent floor** (`2d87025`) was scored on the system prompt alone (~50 tok) and
///    quoted against arms scored on 300–640 tokens. The floor came out inflated ~2× (33% vs the
///    corrected 17%), which read as "both arms are below chance" when the arms were fine.
///
/// The instances are fixed. This closes the CLASS, because `ROADMAP.md` method rule 2 is that
/// patching the instance without closing the class is failure: a harness that quotes a control
/// against an arm must now PROVE they are comparable, or refuse to quote it.
pub fn control_is_comparable(
    arm_label: &str,
    arm_ctx: usize,
    ctl_label: &str,
    ctl_ctx: usize,
    tol: f64,
) -> Result<(), String> {
    let (a, c) = (arm_ctx as f64, ctl_ctx as f64);
    let big = a.max(c).max(1.0);
    let rel = (a - c).abs() / big;
    if rel <= tol {
        return Ok(());
    }
    Err(format!(
        "INCOMPARABLE CONTROL: `{ctl_label}` was scored on {ctl_ctx} tok, `{arm_label}` on {arm_ctx} tok \
         — {:.0}% apart, tolerance {:.0}%. A control must differ from its treatment in the DECLARED \
         variable and nothing else; context size is not that variable here. Pad the control to the \
         arm's shape (or truncate the arm to the control's) before quoting one against the other.",
        rel * 100.0,
        tol * 100.0
    ))
}

/// One probed boundary, kept WHOLE — every quantity any candidate gate is a function of
/// ([`Engine::router_probe`]).
///
/// `LeverClassification.realizable_gate_helps_iff` scores a gate `G` by `∑_{c∈G} w c (cf c − cl c)`,
/// a sum over the contexts `G` fires on. Collapsing that sum inside the probe loop fixes `G` at probe
/// time and makes every other `G` unrecoverable, so the probe emits the per-context record and the
/// sum is taken offline, once per candidate.
///
/// `cl c = −ln pL(t)`, `cf c = −ln pF(t)` — the two cross-entropies at the token that actually came
/// next. `w c ≡ 1` (the empirical context measure over probed boundaries).
#[derive(Clone, Copy, Debug)]
pub struct RouteRec {
    /// Ridge leverage `xᵀU⁻¹x` (`SessionRidge::coverage`), `∈ [0,1]` by `drag_posDef`.
    pub coverage: f64,
    /// `LSHRecall.agree` — how many of the lane's tables place the best candidate in the query's
    /// bucket (`SpectralLane::vote_counts`, max over payloads). Exact integer in `[0, tables]`;
    /// `clean_recall` fires at `≥ 1`. `0` for every record when no spectral key is loaded.
    pub agree: u32,
    /// `m1 − m2` over the RAW base logits — the quantity `apply`/`apply_scaled` actually gate on.
    pub base_margin: f32,
    pub h_base: f64,
    pub h_mem: f64,
    /// `ln pL(t)` — the base model's log-probability of the realised token.
    pub ln_pl: f64,
    /// `ln pF(t)` — the memory's, on the renormalised positive support (NOT a softmax).
    pub ln_pf: f64,
    // ── the `AC2` lane. Same boundary, same realised token, a DIFFERENT memory ────────────────
    // `[RIDGE-CAP]` scoped the ridge to adaptation/style/preference and gave FACTS to `AC2`, and
    // `RidgeFiltration.over_capacity_crosstalk` puts a `d = hidden` ridge fed `n > d` observations
    // in the null space of EVERY linear readout — `pF = Bᵀ(U⁻¹x)` is one, so `ln_pf` cannot decide
    // DoD 2 for lookup. These four are the same two branches taken over the store `AC2` owns, and
    // both are GENUINE softmaxes, so neither carries `pF`'s off-support floor.
    /// `ln pLOC(t)` — the TRUNCATED/local read (`cl` for the `AC2` lane).
    pub ln_loc: f64,
    /// `ln pCOLD(t)` — the cold tier ON, whole history (`cf` for the `AC2` lane).
    pub ln_cold: f64,
    /// `m1 − m2` over the LOCAL logits — the uncertainty signal a truncated walker actually holds
    /// at decision time (`base_margin` is a full-context read the walker does not have).
    pub loc_margin: f32,
    pub h_loc: f64,
    pub h_cold: f64,
    /// Tokens of context the local read conditioned on at this boundary (window + carry).
    pub loc_ctx: u32,
    // ── PRE-LOOKUP signals. `h_cold`/`ln_cold`/`ln_pf` are readable only AFTER the gather is paid
    // for, so a gate on them is keep-or-discard, not a trigger. These two are the walker's own
    // LAGGED surprise, known at the boundary BEFORE any far branch runs: `surprise_eq_info` says the
    // fold's update magnitude `∇ℓ` IS `−log p` (`STATE.md` ORIGIN, operative consequence 1), so
    // "the local read was just surprised" is the same quantity a Titans-style write gate uses, taken
    // one step earlier where it is still causal.
    /// `−ln pLOC` at the PREVIOUS probed boundary, on the token that then actually arrived. `0.0`
    /// at the first boundary (no predecessor).
    pub prev_loc_ce: f64,
    /// The same, exponentially averaged over the local branch's history with half-life 8 boundaries,
    /// recorded BEFORE this boundary's own term is folded in (so it never sees its own token).
    pub ema_loc_ce: f64,
    // ── the RATE term. `realizable_gate_helps_iff` is stated on ARBITRARY `cl`/`cf`, so nothing
    // stops instantiating them at `F = D + λR` (`Substrate/Seed.lean:323`) instead of at `D` alone;
    // these are `R` for the two branches, in the SAME unit (bytes), measured per boundary.
    //
    // `unit = 2·hd + 8` bytes per (layer, kv-head, position): `hd` int8 K codes + `hd` int8 V codes
    // + an f32 K scale + an f32 V scale (`kv_bytes_per_tok` = `layers·nkv·unit`).
    /// WORKING SET, local branch: `cpu_hidden` rescans the whole window's K and V for every
    /// (layer, kv-head), so it touches `loc_ctx · layers · nkv · unit` bytes at this boundary.
    pub r_loc: u64,
    /// WORKING SET, cold branch: the survivor keys the bounded gather actually scored plus the ball
    /// index it ranked on. `ColdStats::gathered` counts positions per QUERY head, so distinct
    /// (layer, kv-head, position) units are `gathered / group` (`group = nh/nkv`); the LIVE index is
    /// `layers · nkv · ⌈len/block⌉ · (hd+1) · 4` (centroid + radius per sealed ball).
    pub r_cold: u64,
    /// RESIDENT bytes the local branch needs to exist: `loc_ctx · kv_bytes_per_tok`.
    pub res_loc: u64,
    /// RESIDENT bytes the cold branch needs to exist: the whole int8 KV plus the live ball index.
    pub res_cold: u64,
    // ── THE CALIBRATED FIELD READ. Every field above is taken at `β = 1`, which is not a neutral
    // choice: `ThermalStatistics.maxent_forces_boltzmann` fixes the exponential SHAPE as the unique
    // δS = 0 point of the constrained entropy density (the step to this vocabulary softmax is the
    // bridge `BetaFold` names), and `β = 1` asserts a constraint value the
    // stream never supplied. [`BetaFold`] settles the one it did, causally and per BRANCH — the
    // local read and the cold read are different fields and calibrate apart. Zero when
    // `SERVEFOLD_BETA=off` (the null control), and `β = 1` reproduces the columns above exactly.
    /// The settled `β` of each branch AT THIS BOUNDARY (never having seen this boundary's token).
    pub b_loc: f64,
    pub b_cold: f64,
    pub b_base: f64,
    /// `ln p_β(t)` and `H(p_β)` for the two `AC2` branches, at their own `β`.
    pub ln_loc_b: f64,
    pub ln_cold_b: f64,
    pub h_loc_b: f64,
    pub h_cold_b: f64,
    /// The full-context base read, at its own `β` — lane 1's `cl` arm. Lane 1's `cf` arm (`ln_pf`)
    /// is NOT a softmax (positive support, renormalised), so `p = e^{-βE}/Z` does not name it and it
    /// is deliberately left uncalibrated rather than given a number the theorem does not license.
    pub ln_pl_b: f64,
    pub h_base_b: f64,
    /// The lagged local surprise at the LOCAL branch's `β` — `−ln p_β` at the previous boundary and
    /// its EMA, the same causal construction as [`RouteRec::prev_loc_ce`].
    pub prev_loc_ce_b: f64,
    pub ema_loc_ce_b: f64,
    // ── THE CORRECTNESS LABEL. `ROADMAP.md` DoD 1 asks whether the uncertainty signal predicts its
    // OWN ERROR, and its status line said *"one offline pass over the existing records gives the
    // AUROC"*. That was FALSE and this field is why: every column above is a property of a
    // DISTRIBUTION, and an AUROC needs a per-position BINARY OUTCOME. The realised token `w[1]` was
    // used to compute the `ln_*` columns and then dropped, so no record carried whether the read was
    // right — a calibration curve cannot be recovered from cross-entropies alone (they are the
    // signal's own scale, not an independent outcome). One bool per branch closes it, and the probe
    // costs a full teacher-forced walk, so it is recorded rather than re-derived.
    //
    // `argmax` is the decision the greedy decoder would actually have made at this boundary, so the
    // label grades the read on what it EMITS — failure mode 7 (`RANKING ≠ PRODUCING`) one notch
    // toward producing.
    /// `argmax(local logits) == w[1]` — the TRUNCATED window's greedy pick was the token that came.
    /// The `!loc_correct` positives are DoD 1's event: the boundaries the walker gets wrong.
    /// Invariant under `β`: `softmax(β·z)` is monotone in `z` for `β > 0`, so the calibrated read has
    /// the SAME argmax and this one label grades both the `β = 1` and the `β*` columns.
    pub loc_correct: bool,
    /// `argmax(full-context base logits) == w[1]` — the same, for the read that has everything. It is
    /// the reference the local read's error rate must be quoted against: a base rate with no ceiling
    /// beside it cannot say whether the window or the model is what failed.
    pub base_correct: bool,
}

impl RouteRec {
    /// `m1 − m2` in the CALIBRATED field is `β·(z1 − z2)`: tempering is a scale on the logits, so
    /// the margin scales exactly and needs no second pass.
    pub fn loc_margin_b(&self) -> f32 {
        (self.b_loc * self.loc_margin as f64) as f32
    }
    pub fn base_margin_b(&self) -> f32 {
        (self.b_base * self.base_margin as f64) as f32
    }
}

/// **AUROC by the rank form of the Mann–Whitney U statistic, ties given their average rank.**
///
/// `ROADMAP.md` DoD 1 — *"the uncertainty signal predicts its own error"* — is exactly the
/// probability that a randomly drawn positive outranks a randomly drawn negative, and
/// `U / (n₊·n₋)` is that probability computed in one sort instead of `n₊·n₋` comparisons. Ties
/// contribute ½ each, which the average-rank assignment produces without a special case: a constant
/// score gives every position the same rank and the statistic is exactly 0.5, so a signal that was
/// never computed (`agree` with no key space) reads as *uninformative* rather than as a finding.
///
/// `None` when either class is empty — an AUROC over one class is undefined, not 0.5.
///
/// Orientation is the CALLER's: `auroc(−s, l) = 1 − auroc(s, l)`, so pass the score already oriented
/// so that higher means more likely positive, and say which way you oriented it.
pub fn auroc(scores: &[f64], labels: &[bool]) -> Option<f64> {
    assert_eq!(scores.len(), labels.len(), "auroc: one label per score");
    let npos = labels.iter().filter(|&&l| l).count();
    let nneg = labels.len() - npos;
    if npos == 0 || nneg == 0 {
        return None;
    }
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let mut rank = vec![0f64; scores.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i + 1;
        while j < idx.len() && scores[idx[j]].total_cmp(&scores[idx[i]]).is_eq() {
            j += 1;
        }
        // ranks are 1-based: the block spans i+1 ..= j, whose mean is (i+1+j)/2.
        let avg = (i + 1 + j) as f64 / 2.0;
        for &k in &idx[i..j] {
            rank[k] = avg;
        }
        i = j;
    }
    let s_pos: f64 = (0..labels.len())
        .filter(|&k| labels[k])
        .map(|k| rank[k])
        .sum();
    let u = s_pos - (npos * (npos + 1)) as f64 / 2.0;
    Some(u / (npos as f64 * nneg as f64))
}

/// One `router_probe` pass: the records plus the counters that tell "the cold tier answered" apart
/// from "the cold tier was empty and still printed a number" (`STATE.md` § DISCIPLINE).
#[derive(Clone, Debug, Default)]
pub struct RouteProbe {
    pub recs: Vec<RouteRec>,
    /// `ColdStats::gathered` — survivor keys the cold read actually scored.
    pub gathered: u64,
    /// `ColdStats::total` — the full scan it replaces (Σ len over head-steps).
    pub total: u64,
    /// `ColdStats::certified` / `headsteps` — head-steps where the bounded gather PROVABLY kept the
    /// argmax (`score_anchored_gather_keeps_argmax`), and the denominator.
    pub certified: u64,
    pub headsteps: u64,
    /// Positions the cold tier held when the probe finished.
    pub cold_ctx: usize,
    /// Resident bytes: the cold tier's int8 KV + its ball index, and the local window's KV.
    pub cold_bytes: usize,
    pub loc_bytes: usize,
    /// The ball index alone, and the int8 KV's per-position cost.
    pub index_bytes: usize,
    pub kv_per_tok: usize,
    /// `SessionRidge::count()` — folded observations, the `n` in `over_capacity_crosstalk`'s `d < n`.
    pub folded: usize,
    /// The local window and its rebuild stride, as run.
    pub win: usize,
    pub stride: usize,
    /// `keep_blocks` — the cold read's per-query block budget (arm (j) serves 8).
    pub keep_blocks: usize,
    /// The three branches' FINAL settled multipliers (tail batch included) and the estimator's own
    /// counters, so "calibrated" can be told from "never folded a position" (`STATE.md` §DISCIPLINE).
    /// All `1.0` / `0` under `SERVEFOLD_BETA=off`.
    pub b_loc: f64,
    pub b_cold: f64,
    pub b_base: f64,
    pub beta_seen: usize,
    pub beta_steps: usize,
    /// `ℓ'(β)/n` of each branch's final un-settled batch — the gate on the estimator: a `β` that
    /// does not null its own stationarity residual is not settled (`BetaFold::residual`).
    pub res_beta: (f64, f64, f64),
}

/// Bytes one position occupies in a `CpuState`: per layer per kv-head, `hd` int8 key codes + `hd`
/// int8 value codes + an f32 key scale + an f32 value scale. 6528 B/tok on qwen2.5-0.5b — the
/// scales are what the old 6144 omitted (`STATE.md`, THE PRODUCT ARM note 4).
fn kv_bytes_per_tok(c: &Config) -> usize {
    c.layers * c.nkv * (2 * c.hd + 8)
}

/// The token a greedy decode would emit from `l` — the decision [`RouteRec::loc_correct`] grades.
/// `total_cmp` rather than `partial_cmp().unwrap()` so a NaN logit gives a defined answer instead of
/// a panic inside a measurement pass.
fn argmax_f32(l: &[f32]) -> usize {
    l.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

/// `m1 − m2` over `l` — the top-two logit margin `apply`/`apply_scaled` gate on.
fn top2_margin(l: &[f32]) -> f32 {
    let (mut m1, mut m2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &v in l {
        if v > m1 {
            m2 = m1;
            m1 = v;
        } else if v > m2 {
            m2 = v;
        }
    }
    m1 - m2
}

/// `(ln p_β(t), H(p_β))` of the TEMPERED softmax `p_β = softmax(β·z)`. A genuine distribution: no
/// positive-support restriction, so `ln p(t)` has no `1e-12` floor to quote against — unlike
/// `SessionRidge::route_probe`'s `pF`.
///
/// `β` is not a knob here either: `ThermalStatistics.maxent_forces_boltzmann` proves the exponential
/// SHAPE is the unique `δS = 0` point of the constrained entropy density (**Proved (riding)**; that
/// this makes the decode field `softmax(β·z)` with `E = −z` is **Interpreted (bridge)** — see
/// [`BetaFold`]), and [`BetaFold`] settles the
/// multiplier from the stream. Reading the field at `β = 1` is reading it at an ARBITRARY constraint
/// value; on this box the settled root is `β* ≈ 0.81…0.93`, so a `β = 1` entropy UNDERSTATES.
///
/// `β = 1` is bit-for-bit the untempered read: every use of `beta` below is a multiply by `1.0`
/// (exact in IEEE-754) on the same f32-subtract-then-widen the untempered form used — pinned by
/// [`tests::beta_one_is_the_untempered_read`].
fn logsoftmax_at_beta(l: &[f32], t: usize, beta: f64) -> (f64, f64) {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = l
        .iter()
        .map(|&v| (beta * ((v - m) as f64)).exp())
        .sum::<f64>()
        .max(1e-300);
    let lnz = z.ln() + beta * m as f64;
    let mut h = 0f64;
    for &v in l {
        let lp = beta * v as f64 - lnz;
        let q = lp.exp();
        if q > 0.0 {
            h -= q * lp;
        }
    }
    (
        l.get(t)
            .map_or(f64::NEG_INFINITY, |&v| beta * v as f64 - lnz),
        h,
    )
}

/// The untempered read, `β = 1`.
fn logsoftmax_at(l: &[f32], t: usize) -> (f64, f64) {
    logsoftmax_at_beta(l, t, 1.0)
}

impl Engine {
    /// Held-out bits/token through a carried SESSION — so the walker's substrate and its routed
    /// far-recall vote (`GenParams::recall`) are part of the measurement. This is the honesty check the
    /// recall tier owes: gated far recall must not be net-negative on ordinary text
    /// (`GenerationCoherenceLaws` law 1 — uniform/raw recall IS net-negative; selective is the win).
    /// Teacher-forces `toks` into the session (state and substrate both advance) and averages
    /// −log₂ P(next) over the BOOSTED boundary logits.
    pub fn bits_per_token_session(&self, sess: &mut Session, toks: &[usize], p: &GenParams) -> f64 {
        let (mut bits, mut n) = (0.0f64, 0usize);
        for w in toks.windows(2) {
            // Same order as the prefill loop, and the order matters for honesty: the pair
            // `(hidden_i, w[1])` is folded only on the NEXT iteration, AFTER `w[1]` has been scored.
            // Folding it first would let the adapter see the token it is about to be graded on.
            let sw = surprisal_bits(&sess.last_logits, w[0]) / p.ttl_surprise.max(1e-6);
            if let (Some(r), Some(h)) = (sess.ridge.as_mut(), sess.last_hidden.as_ref()) {
                r.learn(h, w[0], sw);
            }
            let (mut lg, h) = self.advance_h(&mut sess.st, sess.pos, w[0]);
            if let (Some(r), Some(hh)) = (sess.ridge.as_ref(), h.as_ref()) {
                r.apply(hh, &mut lg, p.ttl_gate);
            }
            sess.last_hidden = h;
            sess.last_logits = lg;
            sess.pos += 1;
            sess.toks.push(w[0]);
            self.route_recall(sess, p, false);
            self.route_resonance(sess, p);
            let l = &sess.last_logits;
            let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let z: f64 = l.iter().map(|&x| ((x - mx) as f64).exp()).sum();
            let pr = ((l[w[1]] - mx) as f64).exp() / z;
            bits += -pr.max(1e-12).log2();
            n += 1;
        }
        bits / n.max(1) as f64
    }

    /// One position of an [`Engine::echo_logprobs`] readout: the token that actually appeared, the
    /// log-probability the model gave it **given everything before it**, and the top alternatives at
    /// that position. `logprob` is `None` at position 0 — there is no preceding context to condition
    /// on (OpenAI's `echo` semantics, and what `lm_eval`'s `local-completions` parser expects).
    pub fn echo_logprobs(
        &self,
        toks: &[usize],
        p: &GenParams,
        top_k: usize,
        gen: usize,
    ) -> Vec<TokenLogprob> {
        let mut sess = self.new_session(p);
        let mut out = Vec::with_capacity(toks.len() + gen);
        for (i, &t) in toks.iter().enumerate() {
            // the boundary logits AFTER folding toks[..i] are the distribution over toks[i]
            let entry = if i == 0 {
                TokenLogprob {
                    token: t,
                    logprob: None,
                    top: Vec::new(),
                }
            } else {
                let (lp, top) = score_from(&sess.last_logits, t, top_k);
                TokenLogprob {
                    token: t,
                    logprob: Some(lp),
                    top,
                }
            };
            out.push(entry);
            sess.last_logits = self.advance(&mut sess.st, sess.pos, t);
            sess.pos += 1;
            sess.toks.push(t);
            self.route_recall(&mut sess, p, false);
            self.route_resonance(&mut sess, p);
        }
        // `gen` further greedy tokens — `lm_eval` asks for exactly one and then DROPS it
        // (`token_logprobs[ctxlen:-1]`); it exists so the echoed slice is not the last element.
        for _ in 0..gen {
            if sess.last_logits.is_empty() {
                break;
            }
            let t = sess
                .last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap();
            let (lp, top) = score_from(&sess.last_logits, t, top_k);
            out.push(TokenLogprob {
                token: t,
                logprob: Some(lp),
                top,
            });
            sess.last_logits = self.advance(&mut sess.st, sess.pos, t);
            sess.pos += 1;
            sess.toks.push(t);
            self.route_recall(&mut sess, p, false);
            self.route_resonance(&mut sess, p);
        }
        out
    }

    /// **Cloze RANKING over a shared prefix** — the `lm-evaluation-harness` multiple-choice protocol
    /// (`loglikelihood` of each continuation given the same context, argmax over the set), with the
    /// prefix folded ONCE instead of once per candidate.
    ///
    /// Why it exists: free generation scored by `output.contains(answer)` conflates two failures. A
    /// small model that HAS the evidence in its window and still cannot emit a 30-character file path
    /// verbatim scores zero, and the zero reads as a memory failure when it is a decoding failure —
    /// the same confusion `GenParams::rep_pen` was added to fix, one level up. Ranking asks only
    /// whether the context moved probability mass onto the right string, which is what a retrieval
    /// claim is actually about, and it has an explicit chance level (`1/candidates`).
    ///
    /// The state is the FULL-softmax `Kv` one regardless of `p`: this is a measuring instrument, so it
    /// is the exact reference read, not whichever compressed read the arm under test is using. After
    /// each candidate the position counter rewinds to the end of the prefix — exact, by the same
    /// argument `Session::rewind_floor` makes for `Kv` (attention reads only `0..=pos`, every write
    /// targets `pos`, so a later candidate overwriting an earlier one's slots is invisible).
    ///
    /// Returns `(sum ln P(continuation | prefix), continuation length in tokens)` per candidate;
    /// dividing gives the length-normalised score (`acc_norm`), which is the right comparison when the
    /// candidates tokenise to different lengths.
    pub fn rank_continuations(&self, prefix: &[usize], conts: &[Vec<usize>]) -> Vec<(f64, usize)> {
        self.rank_conts(prefix, conts, false).0
    }

    /// [`Engine::rank_continuations`] and THE SAME RANKING AT THE CALIBRATED MULTIPLIER, from one
    /// forward pass. `((β = 1 scores), (β* scores), β*)`.
    ///
    /// **Why a cloze read needs `β` at all.** The comparator is `Σ_t ln p(c_t)/|c|` and every term is
    /// a read of the same tempered field `ThermalStatistics.maxent_forces_boltzmann` fixes the SHAPE
    /// of (the bridge to this vocabulary softmax is named in [`BetaFold`]); `β = 1`
    /// is one arbitrary point on it, and the model measured OVER-confident (`β* ≈ 0.81…0.93`). The
    /// tempering does NOT cancel across candidates: the log-normaliser `logsumexp(β·z)` is a
    /// different function of `β` at every step, and after the first token the candidates condition on
    /// different contexts, so the ranking is genuinely `β`-dependent.
    ///
    /// `β*` is settled by [`BetaFold`] on the PREFIX alone — read text, teacher-forced, never the
    /// candidate tokens (folding those would let the estimator see the string it is grading, and
    /// `BetaFold`'s own note says self-authored text cannot select `β` at all). The tail batch is
    /// settled so a prefix shorter than `BETA_BATCH` still moves it. `SERVEFOLD_BETA=off` ⇒ `β* = 1`
    /// and the second vector IS the first, bit-for-bit.
    pub fn rank_continuations_calibrated(
        &self,
        prefix: &[usize],
        conts: &[Vec<usize>],
    ) -> RankedConts {
        self.rank_conts(prefix, conts, beta_reads())
    }

    /// The one ranking body. `cal = false` skips the estimator and the second read entirely and
    /// returns the untempered vector TWICE — so `SERVEFOLD_BETA=off` is not "recomputed and equal",
    /// it is the same numbers, and the null control cannot drift.
    fn rank_conts(
        &self,
        prefix: &[usize],
        conts: &[Vec<usize>],
        cal: bool,
    ) -> RankedConts {
        // `SERVEFOLD_CLOZE_GPU=1` — the whole probe on the prefill stack: prefix chunks batched on
        // the device, and every CANDIDATE as one device chunk instead of per-token CPU decode steps
        // (at 8B a CPU step is the full ~5 GB row stream — candidates alone were seconds per probe).
        // Falls back to the CPU body whenever the stack is absent or refuses. Default OFF: unset,
        // this function is byte-identical to the pre-flag code (the lane's D3 null).
        #[cfg(feature = "gpu")]
        if crate::serve::gpu::cloze_gpu_on() {
            if let Some(r) = self.rank_conts_stack(prefix, conts, cal) {
                return r;
            }
        }
        self.rank_conts_cpu(prefix, conts, cal)
    }

    /// The probe on the GPU prefill stack — same protocol, device forwards. `None` = caller runs the
    /// CPU body. The candidates REWIND to the shared prefix per candidate; the stack's re-seed rule
    /// (`dev_len < pos0`, exact for a per-position cache) makes that free rather than an O(context)
    /// re-seed per candidate. ⚠ This is NOT bit-identical to the CPU reference read (the stack's f32
    /// association and device lm head) — it is a flagged instrument arm, and the gate that matters
    /// for a RANKING instrument is rank agreement, measured before trusting any run that mixes arms.
    #[cfg(feature = "gpu")]
    fn rank_conts_stack(
        &self,
        prefix: &[usize],
        conts: &[Vec<usize>],
        cal: bool,
    ) -> Option<(Vec<(f64, usize)>, Vec<(f64, usize)>, f64)> {
        use crate::serve::gpu::LogitRows;
        let bw = crate::serve::engine::prefill_batch().max(1);
        let m = self.prefill_stack_ctx(bw)?;
        let mut g = m.lock().unwrap();
        let maxc = conts.iter().map(Vec::len).max().unwrap_or(0);
        if prefix.is_empty() || maxc == 0 || maxc > bw || prefix.len() + maxc > g.tmax() {
            return None;
        }
        let mut cs = CpuState::new(&self.model.cfg);
        let mut bf = BetaFold::new();
        let mut boundary: Vec<f32> = Vec::new();
        // the prefix, chunked; `All` only when the estimator needs the interior rows
        let want = if cal { LogitRows::All } else { LogitRows::Last };
        let mut i = 0usize;
        while i < prefix.len() {
            let n = bw.min(prefix.len() - i);
            g.run(&self.model, &mut cs, i, &prefix[i..i + n], 0, want, None)?;
            if cal {
                let rows = g.logits(n);
                let head = m_head(&self.model);
                for j in 0..n {
                    if i + j + 1 < prefix.len() {
                        // row j predicts prefix[i+j+1]; the cross-chunk boundary row folds too
                        let nx = prefix[i + j + 1];
                        bf.fold(&rows[j * head..j * head + head], nx);
                    }
                }
                boundary.clear();
                boundary.extend_from_slice(&rows[(n - 1) * head..n * head]);
            } else {
                boundary.clear();
                boundary.extend_from_slice(g.last_logits());
            }
            i += n;
        }
        if cal {
            bf.settle();
        }
        let beta = if cal { bf.beta } else { 1.0 };
        let base = prefix.len();
        let head = m_head(&self.model);
        let (mut one, mut cb) = (
            Vec::with_capacity(conts.len()),
            Vec::with_capacity(conts.len()),
        );
        for c in conts {
            // one device chunk per candidate: rows[j] is the distribution AFTER c[..=j], so token
            // c[0] scores off the prefix boundary and c[j] off row j−1 — the CPU loop, unrolled.
            g.run(&self.model, &mut cs, base, c, 0, LogitRows::All, None)?;
            let rows = g.logits(c.len());
            let (mut tot, mut tb) = (0.0f64, 0.0f64);
            for (j, &t) in c.iter().enumerate() {
                let l: &[f32] = if j == 0 {
                    &boundary
                } else {
                    &rows[(j - 1) * head..j * head]
                };
                let s = score_from(l, t, 0).0;
                tot += s;
                tb += if cal {
                    logsoftmax_at_beta(l, t, beta).0
                } else {
                    s
                };
            }
            one.push((tot, c.len()));
            cb.push((tb, c.len()));
        }
        Some((one, cb, beta))
    }

    /// **Cloze ranking off the session's already-folded mirror** — `rp`'s cloze lever (`RP_FAST`).
    ///
    /// [`Engine::rank_conts_stack`] re-prefills the probe's whole prefix from a fresh state, and at
    /// 8B that prefix is the arm's ~640-token active window — KV the session's own refold produced
    /// seconds earlier, through the SAME stack kernels, still sitting in `DecodeState::Gpu`'s
    /// mirror at the watermark. This scores the probe from a PREFIX COPY of that mirror
    /// (`CpuState::clone_prefix`, so the session is never mutated by a probe), folding only
    /// `prefix[wm..]` — the question, ~20 tokens — plus the candidates, instead of ~660 tokens.
    ///
    /// `None` whenever the reuse is not sound, and the caller falls back to the fresh-state path:
    /// no Gpu mirror, watermark zero, or `prefix[..wm] != sess.toks[..wm]` (the mirror is checked
    /// against the actual prefix token-for-token, never assumed).
    ///
    /// ⚠ The stack's device caches are `invalidate()`d first: `owner` is a raw address, the
    /// previous probe's state was just dropped, and the allocator reusing that address would alias
    /// `owner` and silently skip the seed — serving the PREVIOUS probe's KV. The explicit
    /// invalidation makes the O(wm) seed unconditional, which is the correctness the ~5 ms costs.
    ///
    /// ⚠ NOT bit-identical to the fresh-state read: the mirror's KV was folded in the session's
    /// chunk alignment, the fresh path folds from position 0, and the f32 combine order differs at
    /// chunk seams. Same class as `SERVEFOLD_CLOZE_GPU` itself (flagged instrument arm); the gate
    /// that matters for a RANKING instrument is rank agreement, measured per `rp`'s A/B before a
    /// mixed run is trusted.
    #[cfg(feature = "gpu")]
    pub fn rank_conts_mirror(
        &self,
        sess: &Session,
        prefix: &[usize],
        conts: &[Vec<usize>],
    ) -> Option<Vec<(f64, usize)>> {
        let DecodeState::Gpu(mirror, wm) = &sess.st else {
            return None;
        };
        let wm = *wm;
        if wm == 0 || sess.toks.len() < wm || prefix.len() <= wm || prefix[..wm] != sess.toks[..wm]
        {
            return None;
        }
        self.rank_conts_from_state(mirror, wm, prefix, conts)
    }

    /// The shared core: score `conts` on `prefix`, whose first `folded` positions' KV is already in
    /// `src` (folded by these same stack kernels). Copies the prefix out of `src`
    /// (`clone_prefix` — the caller's state is never mutated by a probe), seeds the device from the
    /// copy, folds only `prefix[folded..]`, then the candidates. Also the null control's lever
    /// ([`Engine::fold_prefix_state`]): its 48 padded probes share a per-persona (system + pad)
    /// prefix that the fresh-state path refolds 12 times per persona.
    #[cfg(feature = "gpu")]
    pub fn rank_conts_from_state(
        &self,
        src: &CpuState,
        folded: usize,
        prefix: &[usize],
        conts: &[Vec<usize>],
    ) -> Option<Vec<(f64, usize)>> {
        use crate::serve::gpu::LogitRows;
        if !crate::serve::gpu::cloze_gpu_on() || folded == 0 || prefix.len() <= folded {
            return None;
        }
        let bw = crate::serve::engine::prefill_batch().max(1);
        let m = self.prefill_stack_ctx(bw)?;
        let mut g = m.lock().unwrap();
        let maxc = conts.iter().map(Vec::len).max().unwrap_or(0);
        if maxc == 0 || maxc > bw || prefix.len() + maxc > g.tmax() {
            return None;
        }
        let mut cs = src.clone_prefix(&self.model.cfg, folded);
        g.invalidate();
        let head = m_head(&self.model);
        let mut boundary: Vec<f32> = Vec::new();
        let mut i = folded;
        while i < prefix.len() {
            let n = bw.min(prefix.len() - i);
            g.run(
                &self.model,
                &mut cs,
                i,
                &prefix[i..i + n],
                0,
                LogitRows::Last,
                None,
            )?;
            boundary.clear();
            boundary.extend_from_slice(g.last_logits());
            i += n;
        }
        // the candidates, exactly as `rank_conts_stack`'s tail at β = 1: one device chunk per
        // candidate, rewinds to the shared prefix free under the `dev_len < pos0` re-seed rule.
        let base = prefix.len();
        let mut one = Vec::with_capacity(conts.len());
        for c in conts {
            g.run(&self.model, &mut cs, base, c, 0, LogitRows::All, None)?;
            let rows = g.logits(c.len());
            let mut tot = 0.0f64;
            for (j, &t) in c.iter().enumerate() {
                let l: &[f32] = if j == 0 {
                    &boundary
                } else {
                    &rows[(j - 1) * head..j * head]
                };
                tot += score_from(l, t, 0).0;
            }
            one.push((tot, c.len()));
        }
        Some(one)
    }

    /// Fold `toks` into a fresh KV state on the prefill stack — the shared-prefix half of
    /// [`Engine::rank_conts_from_state`]. `None` when the stack is absent or refuses (caller keeps
    /// the fresh-state path). The state is exactly what `rank_conts_stack`'s own prefix loop would
    /// have produced for these tokens, because it IS that loop, stopped at the boundary.
    #[cfg(feature = "gpu")]
    pub fn fold_prefix_state(&self, toks: &[usize]) -> Option<CpuState> {
        use crate::serve::gpu::LogitRows;
        if !crate::serve::gpu::cloze_gpu_on() || toks.is_empty() {
            return None;
        }
        let bw = crate::serve::engine::prefill_batch().max(1);
        let m = self.prefill_stack_ctx(bw)?;
        let mut g = m.lock().unwrap();
        if toks.len() >= g.tmax() {
            return None;
        }
        let mut cs = CpuState::new(&self.model.cfg);
        g.invalidate();
        let mut i = 0usize;
        while i < toks.len() {
            let n = bw.min(toks.len() - i);
            g.run(
                &self.model,
                &mut cs,
                i,
                &toks[i..i + n],
                0,
                LogitRows::Last,
                None,
            )?;
            i += n;
        }
        Some(cs)
    }

    /// The CPU reference body, exactly as it was before the stack arm existed.
    fn rank_conts_cpu(
        &self,
        prefix: &[usize],
        conts: &[Vec<usize>],
        cal: bool,
    ) -> RankedConts {
        let mut st = DecodeState::Kv(CpuState::new(&self.model.cfg));
        let mut logits: Vec<f32> = Vec::new();
        let mut pos = 0usize;
        let mut bf = BetaFold::new();
        // `advance_h`'s tail, replicated exactly: head THEN adapter, on the same hidden.
        let head = |h: &[f64]| -> Vec<f32> {
            let mut l = apply_lm_f32(&self.model, h);
            if let Some(a) = &self.adapter {
                a.apply(h, &mut l);
            }
            l
        };
        // ── THE PROBE PREFIX, ALWAYS BATCHED ────────────────────────────────────────────────
        // Cloze scoring is ~half of an `rp` run (ROADMAP: 902.7 s of 938 s is generation + cloze),
        // and every probe was re-prefilling its 300–640 token context ONE TOKEN AT A TIME through
        // the decode path while `cpu_prefill_batched` sat in the same crate. Measured by the gate
        // that already exists for this, `servefold prefill <model> 640`: **seq 128.8 tok/s vs bat
        // 443.9 tok/s = 3.45×, with `hidden ≠ 0` and `logits ≠ 0` over ALL positions** — the
        // batched path IS the sequential path, not an approximation of it.
        //
        // Uncalibrated (`cal = false`, what `rank_continuations` uses) takes a second win the
        // batched signature is explicit about: it returns the hidden per position with the lm head
        // SEPARATE, so a caller needing only the boundary logits skips 639 of 640 head applications.
        // THE PREFIX IS ALWAYS BATCHED. `cpu_prefill_batched` is bit-exact against the token loop
        // over ALL positions (`servefold prefill <model> 640`: seq 128.8 vs bat 443.9 tok/s, 3.45x,
        // `hidden != 0`, `logits != 0`), so there was never an accuracy reason to step — only an
        // unmeasured 3.45x tax on half of every `rp` run. There is no flag: a slow path that can be
        // selected is a slow path that will be selected.
        //
        // Uncalibrated takes a second win the batched signature is explicit about: hidden per
        // position with the lm head SEPARATE, so only the boundary needs a head application.
        if let DecodeState::Kv(cs) = &mut st {
            let hs = crate::serve::model::cpu_prefill_batched(&self.model, cs, 0, prefix, 0);
            if cal {
                // beta is settled on the PREFIX alone, teacher-forced: logits at i predict
                // `prefix[i+1]` — the sequential loop's `fold(prev_logits, t)`, unrolled.
                for (i, h) in hs.iter().enumerate() {
                    if i + 1 < prefix.len() {
                        bf.fold(&head(h), prefix[i + 1]);
                    }
                }
            }
            if let Some(h) = hs.last() {
                logits = head(h);
            }
            pos = prefix.len();
        }
        if cal {
            bf.settle();
        }
        let beta = if cal { bf.beta } else { 1.0 };
        let (base_pos, base_logits) = (pos, logits);
        let mut one = Vec::with_capacity(conts.len());
        let mut cb = Vec::with_capacity(conts.len());
        for c in conts {
            let (mut l, mut p2, mut tot, mut tb) = (base_logits.clone(), base_pos, 0.0f64, 0.0f64);
            for &t in c {
                let s = score_from(&l, t, 0).0;
                tot += s;
                tb += if cal {
                    logsoftmax_at_beta(&l, t, beta).0
                } else {
                    s
                };
                l = self.advance(&mut st, p2, t);
                p2 += 1;
            }
            one.push((tot, c.len()));
            cb.push((tb, c.len()));
        }
        (one, cb, beta)
    }

    /// **Rank continuations on the LIVE session — the only way the learning update is VISIBLE.**
    ///
    /// [`Engine::rank_continuations`] scores against a FRESH reference state with recall and ttl off.
    /// That is correct for measuring what the GATHER put in front of the model, and it is structurally
    /// blind to `AC3`: the adapter is a per-session object that only ever touches live logits
    /// (`SessionRidge::apply`), so a clean state cannot see it by construction. `[WALK-3]` reported
    /// `walk+ttl ≡ walk` on every cell for exactly this reason — that was an instrument property, not
    /// a result about TTL.
    ///
    /// This scores through the SESSION: the adapter is applied to every step's logits, so a fact the
    /// model READ and then lost from its window can only score here through the weights. With
    /// retrieval off (`trunc+ttl` vs `trunc`) that is `AC3`'s claim, stated as a measurable.
    ///
    /// **It rewinds instead of cloning** (`CpuState` is not `Clone` and copying a full KV per option
    /// would dominate the run): the continuation occupies positions `pos..pos+len`, which the next
    /// real fold overwrites, so restoring the cursor is sufficient. **It must not `learn`** — folding
    /// the option tokens would teach the adapter the very answer it is being graded on, and every
    /// option would score alike.
    pub fn rank_continuations_live(
        &self,
        sess: &mut Session,
        conts: &[Vec<usize>],
        p: &GenParams,
    ) -> Vec<(f64, usize)> {
        let (base_pos, base_len) = (sess.pos, sess.toks.len());
        let base_logits = sess.last_logits.clone();
        let base_hidden = sess.last_hidden.clone();
        let out: Vec<(f64, usize)> = conts
            .iter()
            .map(|c| {
                let (mut l, mut pos, mut tot) = (base_logits.clone(), base_pos, 0.0f64);
                for &t in c {
                    if l.is_empty() {
                        break;
                    }
                    tot += score_from(&l, t, 0).0;
                    let (mut l2, h) = self.advance_h(&mut sess.st, pos, t);
                    // the adapter, at the same gain the decode loop uses — this IS the measurement
                    if let (Some(r), Some(hh)) = (sess.ridge.as_ref(), h.as_ref()) {
                        r.apply(hh, &mut l2, p.ttl_gate);
                    }
                    l = l2;
                    pos += 1;
                }
                (tot, c.len())
            })
            .collect();
        sess.pos = base_pos;
        sess.toks.truncate(base_len);
        sess.last_logits = base_logits;
        sess.last_hidden = base_hidden;
        out
    }

    /// **Measure the router premise on real text, per position.** Teacher-force `toks`: at every
    /// boundary record the model and the memory on the token that actually came next, then fold that
    /// observation and step on (so the memory is always the one the walker would really have had).
    /// Returns one [`RouteRec`] per boundary where the memory had support to speak from.
    ///
    /// **What read this measures.** The record is taken from `SessionRidge::route_probe` on the raw
    /// base logits: no coverage term, no mixture — i.e. the `apply` read (`STATE.md` OPEN #3a), not
    /// the `apply_scaled` read generation runs. `coverage` and `base_margin` are recorded ALONGSIDE
    /// so `apply_scaled`'s firing condition is scoreable offline; they are not applied here.
    ///
    /// No gate fires in this function. `entropy_router_is_not_the_oracle` proves the entropy proxy
    /// unsound and `gate_can_hurt` proves an arbitrary gate strictly hurts, so which `G` (if any) is
    /// worth wiring is decided by `realizable_gate_helps_iff`'s scalar over these records, offline.
    ///
    /// **The `AC2` lane rides the same pass.** Two further reads are walked beside the ridge's, so
    /// `realizable_gate_helps_iff`'s scalar can be taken over the store `AC2` owns instead of over a
    /// linear readout of the weight ridge:
    /// * `ln_cold` — the cold tier ON: full int8 KV in the cold tier, the `keep_blocks` heaviest
    ///   blocks per query (`cpu_hidden_cold_live`, the FLAT scan — `cpu_hidden_cold_tree` is proven
    ///   (`SparseSelection.child_in_parent_ball`, `tree_gather_complete`) but UNWIRED). This is arm
    ///   (j)'s served read. It is prefilled over `sess.toks` first, so it holds the history the
    ///   session already walked rather than grading an empty store.
    /// * `ln_loc` — the same model on a TRUNCATED window (`SESS_WIN_CTRL`'s shape, `ROUTER_WIN`
    ///   tokens, rebuilt every `ROUTER_STRIDE` boundaries), i.e. what the walker has WITHOUT looking
    ///   up. `ROADMAP.md` DoD 5 puts the target active window at 5–50 tokens.
    pub fn router_probe(&self, sess: &mut Session, toks: &[usize], p: &GenParams) -> RouteProbe {
        let mut recs: Vec<RouteRec> = Vec::with_capacity(toks.len());
        let ev = |k: &str, d: usize| {
            std::env::var(k)
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(d)
        };
        let (win, stride) = (ev("ROUTER_WIN", 64).max(1), ev("ROUTER_STRIDE", 32).max(1));
        // `fresh_decode_state`'s own rule for the cold budget, now shared rather than copied.
        let mut cold = ColdDecode::new(&self.model.cfg, p.block, p.keep_blocks());
        for (i, &t) in sess.toks.iter().enumerate() {
            cpu_hidden_cold_live(&self.model, &mut cold, i, t);
        }
        let mut cpos = sess.toks.len();
        let mut loc = self.new_state();
        let mut lpos = 0usize;
        // the walker's LAGGED surprise — see `RouteRec::prev_loc_ce`. Updated at the END of every
        // boundary, read at the START of the next, so neither term can see its own token.
        let (mut prev_ce, mut ema_ce) = (0f64, 0f64);
        // ONE `BetaFold` PER BRANCH. The three reads are three different fields — a 64-token window,
        // a bounded gather over the whole history, and the full-context base — so they settle at
        // three different multipliers, and calibrating them with one shared `β` would import the
        // local branch's over-confidence into the cold branch's entropy. Folded AFTER the record is
        // taken (`fold` reads the realised token), so every `β` a record carries was settled from
        // strictly earlier boundaries: the estimator is causal, exactly as the served one is.
        let cal = beta_reads();
        let (mut bf_loc, mut bf_cold, mut bf_base) =
            (BetaFold::new(), BetaFold::new(), BetaFold::new());
        let (mut prev_ce_b, mut ema_ce_b) = (0f64, 0f64);
        const EMA_DECAY: f64 = 0.917_004_043_204_671_2; // 0.5^(1/8) — half-life 8 boundaries
                                                        // The `agree` lane — same geometry as `Session::lane` (window 8, tbits 8, 8 tables) so the
                                                        // integer means the same thing here as in the vote arm. Payload = stream position. It is
                                                        // QUERIED before the current window is folded, so `agree` never counts the window against
                                                        // itself; `0` for every record when `SERVEFOLD_SPECTRAL` is unset (the lane cannot exist).
        let mut lane = self
            .spectral
            .as_ref()
            .map(|se| modelfold::SpectralLane::new(se.clone(), 8, 8, 8));
        if let Some(l) = lane.as_mut() {
            let (u, w) = (
                sess.toks.iter().map(|&t| t as u32).collect::<Vec<u32>>(),
                l.w,
            );
            for i in 0..u.len().saturating_sub(w.saturating_sub(1)) {
                l.fold_one(&u[i..i + w], i as u32);
            }
        }
        for (bi, w) in toks.windows(2).enumerate() {
            // LOCAL: re-prefill the truncated window from the history the walker has seen, BEFORE
            // `w[0]` is appended. Context therefore runs `win + 1 ..= win + stride` tokens.
            if bi % stride == 0 {
                let lo = sess.toks.len().saturating_sub(win);
                loc = self.new_state();
                for (j, &t) in sess.toks[lo..].iter().enumerate() {
                    cpu_hidden(&self.model, &mut loc, j, t, 0);
                }
                lpos = sess.toks.len() - lo;
            }
            // `advance_h`'s own tail, so all three reads differ ONLY in the attention context: raw
            // base logits, adapter if one is loaded, and NO ridge apply on any of them (the ridge is
            // lane 1's memory, not lane 2's).
            let head = |h: &[f64]| {
                let mut l = apply_lm_f32(&self.model, h);
                if let Some(a) = &self.adapter {
                    a.apply(h, &mut l);
                }
                l
            };
            let lg_loc = head(&cpu_hidden(&self.model, &mut loc, lpos, w[0], 0));
            lpos += 1;
            let g0 = cold.stats.gathered.load(Ordering::Relaxed);
            let lg_cold = head(&cpu_hidden_cold_live(&self.model, &mut cold, cpos, w[0]));
            cpos += 1;
            // the RATE term, both branches in bytes — see `RouteRec::r_loc`/`r_cold`.
            let c = &self.model.cfg;
            let (unit, group) = (2 * c.hd + 8, (c.nh / c.nkv).max(1));
            let idx_live = c.layers * c.nkv * cpos.div_ceil(p.block.max(1)) * (c.hd + 1) * 4;
            let r_cold = ((cold.stats.gathered.load(Ordering::Relaxed) - g0) as usize / group)
                * unit
                + idx_live;
            let r_loc = lpos * kv_bytes_per_tok(c);
            let res_cold = cpos * kv_bytes_per_tok(c) + idx_live;
            let (logits, h) = self.advance_h(&mut sess.st, sess.pos, w[0]);
            sess.pos += 1;
            sess.toks.push(w[0]);
            // hoisted out of the record so the lagged surprise advances on EVERY boundary, not only
            // on the ones the ridge had support to speak at — a gap in the lag would make
            // `prev_loc_ce` a different quantity at different positions.
            let (ln_loc, h_loc) = logsoftmax_at(&lg_loc, w[1]);
            let (ln_cold, h_cold) = logsoftmax_at(&lg_cold, w[1]);
            // the SAME two reads at the settled multiplier. `β = 1` is the untempered read
            // bit-for-bit, so with `cal` off these are the columns above and nothing has moved.
            let (b_loc, b_cold, b_base) = if cal {
                (bf_loc.beta, bf_cold.beta, bf_base.beta)
            } else {
                (1.0, 1.0, 1.0)
            };
            let (ln_loc_b, h_loc_b) = if cal {
                logsoftmax_at_beta(&lg_loc, w[1], b_loc)
            } else {
                (ln_loc, h_loc)
            };
            let (ln_cold_b, h_cold_b) = if cal {
                logsoftmax_at_beta(&lg_cold, w[1], b_cold)
            } else {
                (ln_cold, h_cold)
            };
            let (ln_pl_b, h_base_b) = if cal {
                logsoftmax_at_beta(&logits, w[1], b_base)
            } else {
                (0.0, 0.0)
            };
            if let (Some(r), Some(hh)) = (sess.ridge.as_ref(), h.as_ref()) {
                if let Some((hb, hd, pl, pf)) = r.route_probe(hh, &logits, w[1]) {
                    let (m, lm) = (top2_margin(&logits), top2_margin(&lg_loc));
                    let agree = lane.as_ref().map_or(0, |l| {
                        let n = sess.toks.len();
                        if n < l.w {
                            return 0;
                        }
                        let q: Vec<u32> = sess.toks[n - l.w..].iter().map(|&t| t as u32).collect();
                        l.vote_counts(&q).map_or(0, |v| {
                            v.iter().map(|&(_, c)| c.max(0) as u32).max().unwrap_or(0)
                        })
                    });
                    recs.push(RouteRec {
                        coverage: r.coverage(hh),
                        agree,
                        base_margin: m,
                        h_base: hb,
                        h_mem: hd,
                        ln_pl: pl.max(1e-12).ln(),
                        ln_pf: pf.max(1e-12).ln(),
                        ln_loc,
                        ln_cold,
                        loc_margin: lm,
                        h_loc,
                        h_cold,
                        loc_ctx: lpos as u32,
                        prev_loc_ce: prev_ce,
                        ema_loc_ce: ema_ce,
                        r_loc: r_loc as u64,
                        r_cold: r_cold as u64,
                        res_loc: r_loc as u64,
                        res_cold: res_cold as u64,
                        b_loc,
                        b_cold,
                        b_base,
                        ln_loc_b,
                        ln_cold_b,
                        h_loc_b,
                        h_cold_b,
                        ln_pl_b,
                        h_base_b,
                        prev_loc_ce_b: prev_ce_b,
                        ema_loc_ce_b: ema_ce_b,
                        // DoD 1's outcome, taken on the SAME logits the columns above were taken
                        // on and against the SAME realised token `w[1]`, before it is folded.
                        loc_correct: argmax_f32(&lg_loc) == w[1],
                        base_correct: argmax_f32(&logits) == w[1],
                    });
                }
            }
            // FOLD the three estimators, after the record and on the token the record was taken at
            // — `BetaFold::fold`'s own rule: only text the session READ may select `β`, and never
            // before that text has been scored.
            if cal {
                bf_loc.fold(&lg_loc, w[1]);
                bf_cold.fold(&lg_cold, w[1]);
                bf_base.fold(&logits, w[1]);
            }
            // advance the lag AFTER the record is taken: the next boundary reads this boundary's
            // local surprise, and no boundary ever reads its own.
            prev_ce = -ln_loc;
            ema_ce = EMA_DECAY * ema_ce + (1.0 - EMA_DECAY) * prev_ce;
            prev_ce_b = -ln_loc_b;
            ema_ce_b = EMA_DECAY * ema_ce_b + (1.0 - EMA_DECAY) * prev_ce_b;
            // index the window AFTER querying it, so the lane never votes for the position it is at.
            if let Some(l) = lane.as_mut() {
                let n = sess.toks.len();
                if n >= l.w {
                    let q: Vec<u32> = sess.toks[n - l.w..].iter().map(|&t| t as u32).collect();
                    l.fold_one(&q, (n - l.w) as u32);
                }
            }
            // fold AFTER probing, so the memory never saw the token it was just graded on.
            if let (Some(r), Some(hh)) = (sess.ridge.as_mut(), h.as_ref()) {
                let sw = surprisal_bits(&logits, w[1]) / p.ttl_surprise.max(1e-6);
                r.learn(hh, w[1], sw);
            }
            sess.last_hidden = h;
            sess.last_logits = logits;
        }
        let g = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        // the residual BEFORE the tail settle — `residual()` is defined on the un-settled batch, and
        // settling first would zero the very quantity that gates the estimate.
        let res_beta = (bf_loc.residual(), bf_cold.residual(), bf_base.residual());
        for b in [&mut bf_loc, &mut bf_cold, &mut bf_base] {
            b.settle();
        }
        RouteProbe {
            recs,
            gathered: g(&cold.stats.gathered),
            total: g(&cold.stats.total),
            certified: g(&cold.stats.certified),
            headsteps: g(&cold.stats.headsteps),
            cold_ctx: cpos,
            cold_bytes: cpos * kv_bytes_per_tok(&self.model.cfg) + cold.index_bytes(),
            loc_bytes: lpos * kv_bytes_per_tok(&self.model.cfg),
            index_bytes: cold.index_bytes(),
            kv_per_tok: kv_bytes_per_tok(&self.model.cfg),
            folded: sess.ridge.as_ref().map_or(0, |r| r.count()),
            win,
            stride,
            keep_blocks: p.keep_blocks(),
            b_loc: bf_loc.beta,
            b_cold: bf_cold.beta,
            b_base: bf_base.beta,
            beta_seen: bf_loc.seen,
            beta_steps: bf_loc.steps,
            res_beta,
        }
    }
}

/// One position of an echo readout — the token, its conditional log-probability (natural log, `None`
/// at position 0), and the top-`k` `(token, logprob)` alternatives at that position.
#[derive(Clone, Debug)]
pub struct TokenLogprob {
    /// The token id at this position.
    pub token: usize,
    /// `ln P(token | everything before it)`; `None` at position 0.
    pub logprob: Option<f64>,
    /// The `k` highest-probability tokens at this position, `(id, ln p)`, descending.
    pub top: Vec<(usize, f64)>,
}

/// Log-softmax `logits` once and read off `tok`'s log-probability plus the top-`k` alternatives.
/// One max + one exp-sum pass; `k` is tiny (`lm_eval` asks for 1), so the top-k is a linear scan.
fn score_from(logits: &[f32], tok: usize, top_k: usize) -> (f64, Vec<(usize, f64)>) {
    if logits.is_empty() {
        return (f64::NEG_INFINITY, Vec::new());
    }
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = mx
        + logits
            .iter()
            .map(|&l| (l as f64 - mx).exp())
            .sum::<f64>()
            .ln();
    let lp = logits
        .get(tok)
        .map_or(f64::NEG_INFINITY, |&l| l as f64 - lse);
    let mut top: Vec<(usize, f64)> = Vec::new();
    if top_k > 0 {
        // partial selection: keep a sorted top-k window, never sort the whole vocab
        for (i, &l) in logits.iter().enumerate() {
            let v = l as f64;
            if top.len() < top_k {
                top.push((i, v));
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
            } else if v > top[top_k - 1].1 {
                top[top_k - 1] = (i, v);
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
        }
        for e in top.iter_mut() {
            e.1 -= lse;
        }
    }
    (lp, top)
}

#[cfg(test)]
mod tests_control {
    use super::control_is_comparable;

    /// **THE THREE DEFECTS THIS GATE EXISTS FOR, as the numbers they actually had.**
    #[test]
    fn the_three_incomparable_controls_are_all_caught() {
        // `rp`'s floor: system prompt alone vs the arms' window. Read as "both arms below chance".
        assert!(control_is_comparable("arms", 640, "floor", 50, 0.25).is_err());
        // `d0_work`'s peer: 16k of context on a 1.2k transcript — nothing to forget.
        assert!(control_is_comparable("walk", 240, "peer", 16384, 0.25).is_err());
        // the padded fix must PASS, or the gate would block the corrected control too.
        assert!(control_is_comparable("arms", 640, "floor", 540, 0.25).is_ok());
    }

    /// The gate is symmetric and scale-free: which side is larger cannot change the verdict.
    #[test]
    fn comparability_is_symmetric_and_relative() {
        assert_eq!(
            control_is_comparable("a", 100, "b", 400, 0.25).is_err(),
            control_is_comparable("a", 400, "b", 100, 0.25).is_err()
        );
        // 10% apart passes at both scales; 60% apart fails at both.
        assert!(control_is_comparable("a", 1000, "b", 900, 0.25).is_ok());
        assert!(control_is_comparable("a", 10, "b", 9, 0.25).is_ok());
        assert!(control_is_comparable("a", 1000, "b", 400, 0.25).is_err());
        assert!(control_is_comparable("a", 10, "b", 4, 0.25).is_err());
    }

    /// Degenerate inputs must not divide by zero or pass silently.
    #[test]
    fn a_zero_context_control_is_not_comparable_to_anything() {
        assert!(control_is_comparable("arms", 640, "ctl", 0, 0.25).is_err());
        assert!(control_is_comparable("arms", 0, "ctl", 0, 0.25).is_ok()); // both empty: vacuous, not a lie
    }
}

#[cfg(test)]
mod tests_auroc {
    use super::auroc;

    /// The three answers a rank statistic is pinned by, and the reason DoD 1 needs it: an AUROC is
    /// only readable if 1.0, 0.0 and 0.5 mean what they are quoted to mean.
    ///
    /// The CONSTANT case is the load-bearing one here. `agree` is identically `0` without a spectral
    /// key (`STATE.md` § DISCIPLINE — *"a silent no-op reports a number"*), so a tie rule that broke
    /// ties by index would hand an uncomputed signal a spurious AUROC. Average ranks make it exactly
    /// 0.5, which is then reported as VACUOUS rather than as chance-level evidence.
    #[test]
    fn auroc_pins_separation_reversal_and_chance() {
        let lab = [true, true, false, false];
        // perfect separation: every positive strictly above every negative.
        assert_eq!(auroc(&[3.0, 4.0, 1.0, 2.0], &lab), Some(1.0));
        // the same score reversed is the perfect ANTI-predictor: auroc(−s) = 1 − auroc(s).
        assert_eq!(auroc(&[-3.0, -4.0, -1.0, -2.0], &lab), Some(0.0));
        // a constant carries no information; all ties, all average rank.
        assert_eq!(auroc(&[7.0, 7.0, 7.0, 7.0], &lab), Some(0.5));
        // one tied pair straddling the boundary contributes exactly ½.
        assert_eq!(auroc(&[2.0, 1.0, 1.0, 0.0], &lab), Some(0.875));
        // a class with no members has no AUROC — not 0.5.
        assert_eq!(auroc(&[1.0, 2.0], &[true, true]), None);
        assert_eq!(auroc(&[1.0, 2.0], &[false, false]), None);
    }
}

#[cfg(test)]
mod tests {
    use super::{logsoftmax_at, logsoftmax_at_beta, top2_margin};
    use crate::serve::beta_reads;

    /// **THE NULL CONTROL FOR THE CALIBRATED READ, as an identity rather than a tolerance.** Every
    /// use of `beta` in [`logsoftmax_at_beta`] is a multiply by `1.0` on the same f32-subtract-then-
    /// widen the untempered form used, and `x * 1.0 == x` is exact in IEEE-754 ⇒ `β = 1` is not
    /// "close to" the old read, it IS the old read. Without this the whole lane is unfalsifiable:
    /// any change in the numbers could be the recalibration or could be a rewrite.
    #[test]
    fn beta_one_is_the_untempered_read() {
        let f = [3.5f32, -1.25, 0.0, 9.75, 2.5, -7.0, 0.125];
        for t in 0..f.len() {
            let (a, ha) = logsoftmax_at(&f, t);
            let (b, hb) = logsoftmax_at_beta(&f, t, 1.0);
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "ln p at β=1 must be bit-identical"
            );
            assert_eq!(ha.to_bits(), hb.to_bits(), "H at β=1 must be bit-identical");
        }
        assert!(
            beta_reads(),
            "the calibrated read is the default; `SERVEFOLD_BETA=off` is the control"
        );
    }

    /// **`β < 1` FLATTENS, and that is the whole claim: a `β = 1` entropy UNDERSTATES.** Tempering by
    /// `β` is a scale on the logits (`ThermalStatistics.boltzmannWeight`, `e^{βz}`), so `H(p_β)` is
    /// decreasing in `β` — the measured roots `β* = 0.9266 / 0.8589 / 0.8068` therefore put the true
    /// entropy strictly ABOVE every number this repo recorded at `β = 1`. Also pins the margin
    /// identity `m_β = β·(z1 − z2)` that [`RouteRec::loc_margin_b`] uses instead of a second pass.
    #[test]
    fn tempering_below_one_raises_the_entropy_and_scales_the_margin() {
        let f = [6.0f32, 4.0, 1.0, 0.0, -3.0];
        let h = |b: f64| logsoftmax_at_beta(&f, 0, b).1;
        assert!(
            h(0.8068) > h(0.8589) && h(0.8589) > h(0.9266) && h(0.9266) > h(1.0),
            "H must be decreasing in β"
        );
        // the understatement, in the direction the lane claims: β = 1 reports LESS entropy than β*.
        assert!(h(0.9266) / h(1.0) > 1.0);
        // margin: top1 − top2 under softmax(β·z) is exactly β·(top1 − top2) over the raw logits.
        let m = top2_margin(&f);
        let scaled: Vec<f32> = f.iter().map(|&v| (0.8589 * v as f64) as f32).collect();
        assert!((top2_margin(&scaled) as f64 - 0.8589 * m as f64).abs() < 1e-5);
    }
}
