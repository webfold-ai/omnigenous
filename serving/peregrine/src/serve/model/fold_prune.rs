//! **THE `"pruned"` EXPERT FORMAT AND THE ε-BISECTION** — law C (`apeiron::engine::choose_format`)
//! and law P (`apeiron::engine::plan_tiers`) over a format table with one more, zero-byte row.
//!
//! # Law Cp — the pruned row
//!
//! The format table of one expert has the five rows `[f16, q8, q4, q2, pruned]`. The first four
//! carry the carrier reconstruction errors `c[0..4)` (ppm, the cold analysis's Lloyd distortion)
//! and byte sizes `b[0..4)` ([`super::tiers::expert_plan_bytes`]); the fifth carries the expert's
//! **pruning error** `p_e` — its share of the layer's total signal in parts per million,
//! `p_e = floor(S_e · 10^6 / Σ_e' S_e')` — and `0` bytes. Law C's C2 (least bytes) admits the
//! pruned row whenever it is admissible: a single five-row call returns `pruned` exactly when
//! `p_e ≤ bound`, otherwise the least-byte carrier with `c_j ≤ bound`. [`choose_with_pruned`]
//! makes the same decision from two budgets — `ε` for the pruned row, `cold_bound` for the
//! carriers — as two law-C calls; with equal budgets it is the five-row call exactly, which
//! `two_step_choice_equals_the_five_row_call` checks over every small integer table.
//!
//! The signal `S_e` is either the expert's exact REAP saliency `Σ_t round_shift_32(ŵ_t · ‖y_t‖)`
//! ([`super::fold_profile::ReapAcc::saliency_q32`], the "real" arm) or its routed count `n_e`
//! (fold `T1`, the naive usage-count arm the Unsloth-simple one-pass collects). Nothing is
//! rounded twice: the share is one floor division per expert.
//!
//! # Law B — ε-bisection
//!
//! `pruned(ε) = |{ e : p_e ≤ ε }|` is non-decreasing in `ε` on `[0, 10^6]`. The smallest integer
//! `ε*` with `pruned(ε*) ≥ target` is found by bisection in at most `⌈log2(10^6 + 1)⌉ = 20` steps
//! (`lo = 0`, `hi = 10^6`, `mid = (lo + hi) / 2`, `hi = mid` on success else `lo = mid + 1`), so
//! `pruned(ε*) ≥ target` and, for `ε* > 0`, `pruned(ε* − 1) < target`. Ties in `p_e` (every
//! never-routed expert has `p_e = 0`) make `pruned(ε*)` jump past `target`; the plan reports the
//! count it reached, never a count it did not.
//!
//! # Law P over the retained experts
//!
//! A zero-byte expert has `+∞` density under law P and would take tier 0; so the plan runs
//! `plan_tiers` over the RETAINED experts alone, with each one's chosen carrier bytes, and the
//! pruned experts take [`PRUNED_TIER`] — no tier, no fetch, no bytes.

use super::fold_profile::ReapObservation;
use super::tiers::plan_expert_tiers;
use apeiron::engine::{choose_format, tally_routes, PlannerError};

/// The index of the `"pruned"` row in the five-row format table, after `[f16, q8, q4, q2]`.
pub const PRUNED_FORMAT: usize = 4;
/// The tier of a pruned expert: none. Above every real tier index (`caps.len() ≤ u32::MAX`).
pub const PRUNED_TIER: u32 = u32::MAX;
/// The pruning fractions the comparison table reports, in percent of the layer's experts.
pub const PRUNE_FRACTIONS: [u32; 3] = [25, 50, 75];
/// The share scale: parts per million of the layer's total signal.
pub const PPM: i128 = 1_000_000;
/// The largest budget: every share is at most [`PPM`], so `ε = PPM` prunes every expert.
pub const EPSILON_MAX: i64 = 1_000_000;

/// Which per-expert signal the pruning error `p_e` is a share of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PruneSignal {
    /// The exact REAP saliency `Σ_t round_shift_32(ŵ_t · ‖y_t‖)` — the real arm.
    ReapSaliency,
    /// The routed count `n_e` of fold `T1` — the naive usage-count arm.
    UsageCount,
}

impl PruneSignal {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "saliency" | "reap" => Ok(Self::ReapSaliency),
            "count" | "t1" | "usage" => Ok(Self::UsageCount),
            _ => Err(format!(
                "unknown prune signal {s:?} (expected saliency|count)"
            )),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::ReapSaliency => "reap_saliency",
            Self::UsageCount => "usage_count",
        }
    }
}

/// The per-expert shares `p_e = floor(x_e · 10^6 / Σ x)` in ppm. A zero total gives all zeros.
pub fn shares_ppm(signal: &[i128]) -> Vec<i64> {
    let total: i128 = signal.iter().map(|&v| v.max(0)).sum();
    if total <= 0 {
        return vec![0; signal.len()];
    }
    signal
        .iter()
        .map(|&v| ((v.max(0) * PPM) / total) as i64)
        .collect()
}

/// `pruned(ε) = |{ e : p_e ≤ ε }|` — law B's monotone count.
pub fn pruned_at(share_ppm: &[i64], epsilon: i64) -> usize {
    share_ppm.iter().filter(|&&p| p <= epsilon).count()
}

/// Law B: the smallest integer `ε*` in `[0, EPSILON_MAX]` with `pruned(ε*) ≥ target`, and the
/// count reached. A `target` of `0` returns `(0, pruned_at(0))` — the never-routed experts.
pub fn epsilon_bisect(share_ppm: &[i64], target: usize) -> (i64, usize) {
    let (mut lo, mut hi) = (0i64, EPSILON_MAX);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if pruned_at(share_ppm, mid) >= target {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    (lo, pruned_at(share_ppm, lo))
}

/// The format of expert `e` under two budgets: `PRUNED_FORMAT` when `p_e ≤ ε`, else law C over
/// the carrier table at `cold_bound` (four carriers' errors and byte sizes), which refuses with
/// [`PlannerError::NoAdmissibleFormat`] when no carrier fits that budget.
pub fn choose_with_pruned(
    p_e: i64,
    epsilon: i64,
    carrier_err: &[i64],
    carrier_bytes: &[u64],
    cold_bound: i64,
) -> Result<usize, PlannerError> {
    if choose_format(&[p_e], &[0], epsilon).is_ok() {
        return Ok(PRUNED_FORMAT);
    }
    choose_format(carrier_err, carrier_bytes, cold_bound)
}

/// A refused pruning plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PruneError {
    /// The layer produced none of the signal (every expert unrouted on it): a pruning share
    /// would be `0/0`, so no plan is made rather than one that prunes everything.
    EmptySignal,
    /// `target` exceeds the expert count.
    TargetTooLarge { target: usize, n_experts: usize },
    /// A table of the wrong length: the carrier table (`what = "carrier"`), or the other-arm
    /// signal / the tier traffic (`what = "expert"`).
    LengthMismatch { what: &'static str, got: usize },
    /// `plan_tiers` / `choose_format` refused; the planner's own error, verbatim.
    Planner(PlannerError),
}

impl std::fmt::Display for PruneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptySignal => write!(f, "layer produced none of the pruning signal"),
            Self::TargetTooLarge { target, n_experts } => {
                write!(f, "target {target} exceeds {n_experts} experts")
            }
            Self::LengthMismatch { what, got } => {
                write!(f, "{what} table has {got} entries")
            }
            Self::Planner(e) => write!(f, "planner refused: {e:?}"),
        }
    }
}

impl From<PlannerError> for PruneError {
    fn from(e: PlannerError) -> Self {
        Self::Planner(e)
    }
}

/// One layer's plan at one target fraction under one signal.
#[derive(Clone, Debug)]
pub struct LayerPrunePlan {
    pub layer: usize,
    pub target_pct: u32,
    pub signal: PruneSignal,
    /// The smallest budget `ε*` (ppm) reaching the target count (law B).
    pub epsilon_ppm: i64,
    /// The count reached: `pruned(ε*) ≥ target`, past it on ties.
    pub pruned: usize,
    /// Per expert: the carrier index `0..=3`, or [`PRUNED_FORMAT`] as `u8`.
    pub formats: Vec<u8>,
    /// Per expert: the tier law P gave a retained expert, or [`PRUNED_TIER`].
    pub tiers: Vec<u32>,
    /// `Σ_{retained} S_e · 10^6 / Σ_e S_e` over the SAME signal the plan was made on.
    pub retained_signal_ppm: i64,
    /// `Σ_{retained} S_e · 10^6 / Σ_e S_e` over the OTHER signal (what the arm gives up
    /// without measuring it): saliency retained by a count-pruned plan, count retained by a
    /// saliency-pruned plan.
    pub retained_other_ppm: i64,
    /// The bytes the pruned experts would have occupied at the least-byte admissible carrier
    /// (`cold_bound`), had they been kept.
    pub pruned_bytes: u64,
    /// The bytes the plan keeps resident (tiers below the last, "disk" tier).
    pub resident_bytes: u64,
}

/// Plan one layer: law B for `ε*`, law Cp per expert, law P over the retained experts.
///
/// `signal` is the arm's per-expert total (`saliency_q32` or `T1`), `other` the other arm's;
/// `traffic` is what law P orders the retained experts by; `caps` the tier capacities, hottest
/// first, the last one the unbounded disk tier.
#[allow(clippy::too_many_arguments)]
pub fn plan_layer(
    layer: usize,
    signal: &[i128],
    other: &[i128],
    traffic: &[u64],
    target_pct: u32,
    signal_kind: PruneSignal,
    carrier_err: &[i64],
    carrier_bytes: &[u64],
    cold_bound: i64,
    caps: &[u64],
) -> Result<LayerPrunePlan, PruneError> {
    let n = signal.len();
    if carrier_err.len() != 4 || carrier_bytes.len() != 4 {
        return Err(PruneError::LengthMismatch {
            what: "carrier",
            got: carrier_err.len(),
        });
    }
    if other.len() != n {
        return Err(PruneError::LengthMismatch {
            what: "other-signal",
            got: other.len(),
        });
    }
    if traffic.len() != n {
        return Err(PruneError::LengthMismatch {
            what: "traffic",
            got: traffic.len(),
        });
    }
    if signal.iter().all(|&s| s <= 0) {
        return Err(PruneError::EmptySignal);
    }
    let target = ((n as u64 * u64::from(target_pct.min(100))) / 100) as usize;
    let share = shares_ppm(signal);
    let (epsilon_ppm, pruned) = epsilon_bisect(&share, target);

    let keep_bytes = choose_format(carrier_err, carrier_bytes, cold_bound)
        .ok()
        .map_or(0, |at| carrier_bytes[at]);

    let mut formats = vec![0u8; n];
    let mut tiers = vec![PRUNED_TIER; n];
    let (mut ret_traffic, mut ret_bytes, mut ret_idx) = (Vec::new(), Vec::new(), Vec::new());
    let mut pruned_bytes = 0u64;
    for e in 0..n {
        let f = choose_with_pruned(
            share[e],
            epsilon_ppm,
            carrier_err,
            carrier_bytes,
            cold_bound,
        )?;
        formats[e] = f as u8;
        if f == PRUNED_FORMAT {
            pruned_bytes += keep_bytes;
            continue;
        }
        ret_traffic.push(traffic[e]);
        ret_bytes.push(carrier_bytes[f]);
        ret_idx.push(e);
    }
    let plan = plan_expert_tiers(&ret_traffic, &ret_bytes, caps)?;
    let mut resident_bytes = 0u64;
    for (slot, &t) in plan.iter().enumerate() {
        tiers[ret_idx[slot]] = t;
        if (t as usize) + 1 < caps.len() {
            resident_bytes += ret_bytes[slot];
        }
    }

    let sig_total: i128 = signal.iter().map(|&v| v.max(0)).sum();
    let oth_total: i128 = other.iter().map(|&v| v.max(0)).sum();
    let (mut sig_ret, mut oth_ret) = (0i128, 0i128);
    for e in 0..n {
        if formats[e] != PRUNED_FORMAT as u8 {
            sig_ret += signal[e].max(0);
            oth_ret += other[e].max(0);
        }
    }
    Ok(LayerPrunePlan {
        layer,
        target_pct,
        signal: signal_kind,
        epsilon_ppm,
        pruned,
        formats,
        tiers,
        retained_signal_ppm: if sig_total > 0 {
            ((sig_ret * PPM) / sig_total) as i64
        } else {
            0
        },
        retained_other_ppm: if oth_total > 0 {
            ((oth_ret * PPM) / oth_total) as i64
        } else {
            0
        },
        pruned_bytes,
        resident_bytes,
    })
}

/// `|A ∩ B| / |A ∪ B|` of two pruned sets as `0..=1`; two empty sets are equal (`1`).
pub fn jaccard(pruned_a: &[bool], pruned_b: &[bool]) -> f64 {
    debug_assert_eq!(pruned_a.len(), pruned_b.len());
    let (mut inter, mut union) = (0usize, 0usize);
    for (&a, &b) in pruned_a.iter().zip(pruned_b) {
        match (a, b) {
            (true, true) => {
                inter += 1;
                union += 1;
            }
            (true, false) | (false, true) => union += 1,
            (false, false) => {}
        }
    }
    if union == 0 {
        1.0
    } else {
        inter as f64 / union as f64
    }
}

impl LayerPrunePlan {
    pub fn pruned_mask(&self) -> Vec<bool> {
        self.formats
            .iter()
            .map(|&f| usize::from(f) == PRUNED_FORMAT)
            .collect()
    }

    pub fn is_pruned(&self, e: usize) -> bool {
        self.formats
            .get(e)
            .is_some_and(|&f| usize::from(f) == PRUNED_FORMAT)
    }
}

/// One line of the 25/50/75 comparison: what one arm gave up at one layer and fraction.
#[derive(Clone, Debug)]
pub struct PruneTableRow {
    pub layer: usize,
    pub target_pct: u32,
    pub signal: PruneSignal,
    pub epsilon_ppm: i64,
    pub pruned: usize,
    pub n_experts: usize,
    /// percent of the layer's REAP saliency kept
    pub retained_saliency_pct: f64,
    /// percent of the layer's routed uses kept
    pub retained_count_pct: f64,
    /// Jaccard overlap of this arm's pruned set with the other arm's at the same (layer, pct).
    pub overlap_with_other_arm: f64,
    pub pruned_bytes: u64,
    pub resident_bytes: u64,
}

/// The comparison's rows and both arms' plans: `(rows, plans[arm][layer][frac])` with
/// `arm 0 = REAP saliency, arm 1 = usage count`.
pub type PruneTable = (Vec<PruneTableRow>, Vec<Vec<Vec<LayerPrunePlan>>>);

/// Build the comparison for both arms from one calibration shard: the rows, and the plans as
/// `plans[arm][layer][frac]` with `arm 0 = REAP saliency, arm 1 = usage count`.
/// `carrier_err[j][l]` is carrier `j`'s reconstruction error (ppm) at layer `l`, `carrier_bytes`
/// the matching byte sizes; `caps` law P's tier capacities; `fracs` the target percentages.
#[allow(clippy::too_many_arguments)]
pub fn comparison_table(
    saliency: &[Vec<i128>],
    counts: &[Vec<i64>],
    traffic_for_tiers: &[Vec<u64>],
    carrier_err: &[Vec<i64>; 4],
    carrier_bytes: &[u64; 4],
    cold_bound: i64,
    caps: &[u64],
    fracs: &[u32],
) -> Result<PruneTable, PruneError> {
    let n_layers = saliency.len();
    let counts_i128: Vec<Vec<i128>> = counts
        .iter()
        .map(|row| row.iter().map(|&c| i128::from(c)).collect())
        .collect();
    let mut all_plans = Vec::with_capacity(2);
    for kind in [PruneSignal::ReapSaliency, PruneSignal::UsageCount] {
        let (sig, oth) = match kind {
            PruneSignal::ReapSaliency => (saliency, counts_i128.as_slice()),
            PruneSignal::UsageCount => (counts_i128.as_slice(), saliency),
        };
        let mut per_layer = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let cerr: Vec<i64> = carrier_err.iter().map(|row| row[l]).collect();
            let mut row = Vec::with_capacity(fracs.len());
            for &pct in fracs {
                row.push(plan_layer(
                    l,
                    &sig[l],
                    &oth[l],
                    &traffic_for_tiers[l],
                    pct,
                    kind,
                    &cerr,
                    carrier_bytes,
                    cold_bound,
                    caps,
                )?);
            }
            per_layer.push(row);
        }
        all_plans.push(per_layer);
    }
    let mut rows = Vec::new();
    for (arm, per_layer) in all_plans.iter().enumerate() {
        for row in per_layer {
            for (fi, p) in row.iter().enumerate() {
                let (sal_ret, cnt_ret) = match p.signal {
                    PruneSignal::ReapSaliency => (p.retained_signal_ppm, p.retained_other_ppm),
                    PruneSignal::UsageCount => (p.retained_other_ppm, p.retained_signal_ppm),
                };
                let other = &all_plans[1 - arm][p.layer][fi];
                rows.push(PruneTableRow {
                    layer: p.layer,
                    target_pct: p.target_pct,
                    signal: p.signal,
                    epsilon_ppm: p.epsilon_ppm,
                    pruned: p.pruned,
                    n_experts: p.formats.len(),
                    retained_saliency_pct: sal_ret as f64 / 10_000.0,
                    retained_count_pct: cnt_ret as f64 / 10_000.0,
                    overlap_with_other_arm: jaccard(&p.pruned_mask(), &other.pruned_mask()),
                    pruned_bytes: p.pruned_bytes,
                    resident_bytes: p.resident_bytes,
                });
            }
        }
    }
    Ok((rows, all_plans))
}

/// The measured impact of one arm's per-layer prune plans on held-out routing records: exact
/// integer sums over every routed observation, so every rate is a ratio of two sums, never a
/// mean of per-token rates.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeldoutPruneStats {
    /// `(token, layer)` routing events scored.
    pub events: i64,
    /// events whose top-k touched at least one pruned expert.
    pub events_hit: i64,
    /// routed observations `(token, layer, expert)`.
    pub observations: i64,
    /// observations landing on a pruned expert.
    pub observations_hit: i64,
    /// Σ ŵ over every routed observation (Q32.32).
    pub gate_mass_q32: i128,
    /// Σ ŵ over the pruned observations (Q32.32) — the gate mass a pruned server drops.
    pub gate_mass_dropped_q32: i128,
    /// Σ saliency (Q32.32) over every observation, and over the pruned ones.
    pub saliency_q32: i128,
    pub saliency_dropped_q32: i128,
}

impl HeldoutPruneStats {
    pub fn event_hit_pct(&self) -> f64 {
        pct(self.events_hit, self.events)
    }
    pub fn observation_hit_pct(&self) -> f64 {
        pct(self.observations_hit, self.observations)
    }
    pub fn gate_mass_dropped_pct(&self) -> f64 {
        ratio_pct(self.gate_mass_dropped_q32, self.gate_mass_q32)
    }
    pub fn saliency_dropped_pct(&self) -> f64 {
        ratio_pct(self.saliency_dropped_q32, self.saliency_q32)
    }
}

fn pct(a: i64, b: i64) -> f64 {
    if b <= 0 {
        0.0
    } else {
        100.0 * a as f64 / b as f64
    }
}

fn ratio_pct(a: i128, b: i128) -> f64 {
    if b <= 0 {
        0.0
    } else {
        100.0 * (a as f64) / (b as f64)
    }
}

/// Law T over a routing window: `apeiron::engine::tally_routes` verbatim — `counts[e]` is the
/// number of `sel[i] = e`; an index at or past `n_experts` refuses. The first step of the
/// unified loop `tally_routes → choose_format → plan_tiers` the pruning plans run.
pub fn tally_window(sel: &[u32], n_experts: usize) -> Result<Vec<u64>, PlannerError> {
    tally_routes(sel, n_experts)
}

/// The per-layer held-out routing window of records `records[l][t]` (each token's routed
/// observations at layer `l`), tallied by law T: `[layer][expert]` counts.
pub fn heldout_count_tally(
    records: &[Vec<Vec<ReapObservation>>],
    n_experts: usize,
) -> Vec<Vec<u64>> {
    records
        .iter()
        .map(|toks| {
            let sel: Vec<u32> = toks
                .iter()
                .flat_map(|s| s.iter().map(|o| o.expert as u32))
                .collect();
            tally_window(&sel, n_experts)
                .unwrap_or_else(|e| panic!("held-out tally refused: {e:?}"))
        })
        .collect()
}

/// Score held-out routing records against per-layer plans: `records[l][t]` is expert `sel` of
/// layer `l` at token `t`, `plans[l]` the plan for layer `l`. Records of a layer without a plan
/// are skipped.
pub fn measure_heldout(
    records: &[Vec<Vec<ReapObservation>>],
    plans: &[LayerPrunePlan],
) -> HeldoutPruneStats {
    let mut s = HeldoutPruneStats::default();
    for (l, toks) in records.iter().enumerate() {
        let Some(plan) = plans.get(l) else {
            continue;
        };
        for sel in toks {
            let mut hit = false;
            for o in sel {
                let sal = o.saliency_q32();
                s.observations += 1;
                s.gate_mass_q32 += i128::from(o.gate_q32);
                s.saliency_q32 += sal;
                if plan.is_pruned(o.expert) {
                    hit = true;
                    s.observations_hit += 1;
                    s.gate_mass_dropped_q32 += i128::from(o.gate_q32);
                    s.saliency_dropped_q32 += sal;
                }
            }
            s.events += 1;
            s.events_hit += i64::from(hit);
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_sum_to_at_most_ppm_and_keep_the_order() {
        let sig = [3i128, 1, 0, 4, 2];
        let sh = shares_ppm(&sig);
        assert_eq!(sh, vec![300_000, 100_000, 0, 400_000, 200_000]);
        assert!(sh.iter().sum::<i64>() <= 1_000_000);
        // order-preserving: a smaller signal never takes a larger share
        for (i, &a) in sig.iter().enumerate() {
            for (j, &b) in sig.iter().enumerate() {
                if a < b {
                    assert!(sh[i] <= sh[j]);
                }
            }
        }
        assert_eq!(shares_ppm(&[0, 0]), vec![0, 0]);
        assert_eq!(shares_ppm(&[-5, 5]), vec![0, 1_000_000]);
    }

    #[test]
    fn bisect_finds_the_smallest_budget_reaching_the_target() {
        let mut st = 0x1234_5678u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st % 3_000
        };
        for _ in 0..40 {
            let n = 8 + (next() % 20) as usize;
            let sh: Vec<i64> = (0..n).map(|_| next() as i64).collect();
            for target in 0..=n {
                let (eps, got) = epsilon_bisect(&sh, target);
                assert!(
                    got >= target,
                    "target {target}: got {got} at eps {eps} in {sh:?}"
                );
                assert_eq!(got, pruned_at(&sh, eps));
                if eps > 0 {
                    assert!(
                        pruned_at(&sh, eps - 1) < target,
                        "target {target}: eps-1={} already reaches {} in {sh:?}",
                        eps - 1,
                        pruned_at(&sh, eps - 1)
                    );
                }
            }
        }
        // the always-take-the-upper-half walk from 0 to 10^6 halves 19 or 20 times
        // (⌈log2(10^6 + 1)⌉ = 20 is the bound on the real bisection's iterations)
        let mut steps = 0usize;
        let (mut lo, hi) = (0i64, EPSILON_MAX);
        while lo < hi {
            let mid = (lo + hi) / 2;
            lo = mid + 1;
            steps += 1;
        }
        assert!(
            (19..=20).contains(&steps),
            "the bisection depth on 10^6 is {steps}"
        );
        assert_eq!(epsilon_bisect(&[1_000_000], 1), (1_000_000, 1));
        assert_eq!(
            epsilon_bisect(&[5, 5, 5], 2),
            (5, 3),
            "ties jump past the target"
        );
    }

    #[test]
    fn two_step_choice_equals_the_five_row_call() {
        let carriers_err = [0i64, 1, 2, 3];
        let carriers_bytes = [400u64, 200, 100, 50];
        for p in 0..6i64 {
            for bound in 0..6i64 {
                let mut err = carriers_err.to_vec();
                err.push(p);
                let mut bytes = carriers_bytes.to_vec();
                bytes.push(0);
                let five = choose_format(&err, &bytes, bound);
                let two = choose_with_pruned(p, bound, &carriers_err, &carriers_bytes, bound);
                assert_eq!(five, two, "p={p} bound={bound}");
                if p <= bound {
                    assert_eq!(two, Ok(PRUNED_FORMAT));
                }
            }
        }
        // unequal budgets decide per row-group
        assert_eq!(
            choose_with_pruned(5, 4, &carriers_err, &carriers_bytes, 3),
            Ok(3)
        );
        assert_eq!(
            choose_with_pruned(1, 1, &carriers_err, &carriers_bytes, 0),
            Ok(PRUNED_FORMAT)
        );
        assert_eq!(
            choose_with_pruned(5, 4, &[9, 9, 9, 9], &carriers_bytes, 3),
            Err(PlannerError::NoAdmissibleFormat)
        );
    }

    #[test]
    fn plan_layer_prunes_the_smallest_shares_and_keeps_law_p_on_the_rest() {
        // 8 experts; saliency 1..=8 (total 36); every expert routed 10x
        let sal: Vec<i128> = (1..=8).map(i128::from).collect();
        let cnt: Vec<i128> = vec![10; 8];
        let traffic: Vec<u64> = sal.iter().map(|&v| v as u64).collect();
        let caps = [0u64, 120, u64::MAX]; // two 50 B experts fit the CPU tier
        let bytes = [400u64, 200, 100, 50];
        let p = plan_layer(
            0,
            &sal,
            &cnt,
            &traffic,
            50,
            PruneSignal::ReapSaliency,
            &[9, 9, 0, 1],
            &bytes,
            1,
            &caps,
        )
        .expect("plan");
        assert_eq!(p.pruned, 4);
        assert_eq!(p.epsilon_ppm, (4 * PPM / 36) as i64);
        for e in 0..8 {
            assert_eq!(p.is_pruned(e), e < 4, "expert {e}");
            if e < 4 {
                assert_eq!(p.tiers[e], PRUNED_TIER);
            } else {
                assert_eq!(
                    p.formats[e], 3,
                    "q2 (err 1 <= bound 1) is the least-byte carrier"
                );
            }
        }
        // law P over the four retained 50 B experts by traffic 5,6,7,8: the two hottest take
        // the CPU tier (100 <= 120), the third would make 150 > 120, so it and the fourth sit on disk
        assert_eq!(&p.tiers[4..], &[2, 2, 1, 1]);
        assert_eq!(p.resident_bytes, 100);
        assert_eq!(p.pruned_bytes, 4 * 50);
        assert_eq!(p.retained_signal_ppm, (26 * PPM / 36) as i64);
        assert_eq!(p.retained_other_ppm, 500_000);

        // the count arm sees eight-way ties at 125_000 ppm: the target count prunes the layer
        let pc = plan_layer(
            0,
            &cnt,
            &sal,
            &traffic,
            50,
            PruneSignal::UsageCount,
            &[9, 9, 0, 1],
            &bytes,
            1,
            &caps,
        )
        .expect("plan");
        assert_eq!(pc.pruned, 8);
        assert_eq!(pc.epsilon_ppm, 125_000);
        assert_eq!(pc.retained_signal_ppm, 0);
        let j = jaccard(&p.pruned_mask(), &pc.pruned_mask());
        assert!((j - 0.5).abs() < 1e-12);
        assert_eq!(jaccard(&[], &[]), 1.0);

        // refusals
        assert_eq!(
            plan_layer(
                0,
                &vec![0i128; 8],
                &sal,
                &traffic,
                25,
                PruneSignal::ReapSaliency,
                &[9, 9, 0, 1],
                &bytes,
                1,
                &caps,
            )
            .unwrap_err(),
            PruneError::EmptySignal
        );
        assert!(matches!(
            plan_layer(
                0,
                &sal,
                &cnt[..3],
                &traffic,
                25,
                PruneSignal::ReapSaliency,
                &[9, 9, 0, 1],
                &bytes,
                1,
                &caps,
            )
            .unwrap_err(),
            PruneError::LengthMismatch {
                what: "other-signal",
                got: 3
            }
        ));
    }

    #[test]
    fn comparison_table_covers_both_arms_every_layer_and_fraction() {
        let n_layers = 2;
        let saliency: Vec<Vec<i128>> = (0..n_layers)
            .map(|l| (0..16).map(|e| (e + 1 + l) as i128).collect())
            .collect();
        let counts: Vec<Vec<i64>> = (0..n_layers)
            .map(|l| (0..16).map(|e| (e + 1 + l) as i64).collect())
            .collect();
        let traffic: Vec<Vec<u64>> = saliency
            .iter()
            .map(|row| row.iter().map(|&v| v as u64).collect())
            .collect();
        let carrier_err = [
            vec![0i64; n_layers],
            vec![1; n_layers],
            vec![2; n_layers],
            vec![3; n_layers],
        ];
        let bytes = [400u64, 200, 100, 50];
        let (rows, plans) = comparison_table(
            &saliency,
            &counts,
            &traffic,
            &carrier_err,
            &bytes,
            3,
            &[0, u64::MAX, u64::MAX],
            &PRUNE_FRACTIONS,
        )
        .expect("table");
        assert_eq!(rows.len(), 2 * n_layers * PRUNE_FRACTIONS.len());
        assert_eq!(plans.len(), 2);
        assert_eq!(plans[0][0].len(), PRUNE_FRACTIONS.len());
        for (i, r) in rows.iter().enumerate() {
            let target = (16 * r.target_pct as usize) / 100;
            assert!(
                r.pruned >= target,
                "row {i}: pruned {} < target {target}",
                r.pruned
            );
            assert_eq!(r.n_experts, 16);
            assert!((0.0..=100.0).contains(&r.retained_saliency_pct));
            assert!((0.0..=1.0).contains(&r.overlap_with_other_arm));
        }
        // arm-major, layer, fraction order
        assert_eq!(
            rows.iter().map(|r| r.signal).collect::<Vec<_>>(),
            vec![PruneSignal::ReapSaliency; 6]
                .into_iter()
                .chain(vec![PruneSignal::UsageCount; 6])
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn heldout_stats_are_exact_ratios_of_integer_sums() {
        let s = HeldoutPruneStats {
            events: 10,
            events_hit: 3,
            observations: 80,
            observations_hit: 5,
            gate_mass_q32: 8 << 32,
            gate_mass_dropped_q32: 1 << 32,
            saliency_q32: 40 << 32,
            saliency_dropped_q32: 10 << 32,
        };
        assert_eq!(s.event_hit_pct(), 30.0);
        assert_eq!(s.observation_hit_pct(), 6.25);
        assert_eq!(s.gate_mass_dropped_pct(), 12.5);
        assert_eq!(s.saliency_dropped_pct(), 25.0);
        assert_eq!(HeldoutPruneStats::default().event_hit_pct(), 0.0);
    }
}
