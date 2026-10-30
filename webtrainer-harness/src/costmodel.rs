//! Cost model: price a run before it starts, meter it after, compare arms.
//!
//! 1. Estimate. A time [`Estimate`] (what the spec declares, or a later estimator) is priced on the arm's substrate by
//!    `compute_catalog::price`: serverless, rental, VM, owned or CPU, each a pure function with its formula written in
//!    docs/substrates.md. Money is integer minor units. Unknown rates stay unknown.
//! 2. Guard. [`check_budget_with`] refuses a job whose worst-case bound could exceed the budget left, refuses any arm
//!    that is unpriced, and refuses a rate that is weak (`low`, `unverified`) or stale unless told otherwise. The bound
//!    is the estimate's own upper end when that end is earned (calibrated or measured); an uncalibrated estimate has
//!    not earned its band, so the bound falls back to the central cost times [`SAFETY_FACTOR`].
//! 3. Compare. [`compare`] turns records into dollars, seconds and quality per arm, and says whether a fold arm
//!    matched the best baseline before reporting any ratio. A cheaper run at worse quality is a different product.
//! 4. Across substrates. [`compare_substrates`] ranks every price row that could run the same job, with bounds and the
//!    reason each other row was excluded.
//!
//! [`roofline_ceiling_seconds`] reuses the nominal GPU table and the max(memory, compute) form from the
//! ptyktos-gpumode hardware model. It gives a ceiling for a kernel, not a prediction.

use crate::pricing::PriceBook;
use crate::record::RunRecord;
use crate::spec::{Arm, Direction, Hardware, Job, Kind, Profile, Training};
use crate::Res;
use compute_catalog::{price, rank, worst_case_bound, Gate, PriceRow, Ranking, Request, Shape, SpotAssumption, SpotPolicy};
use cost_estimate::{Asset, CostBand, Declared, EnergyRecord, Estimate, Estimator, Minor, Query, Subject};
use hashtrinity::Table;

/// The fallback multiplier for an estimate whose band has not been calibrated.
pub const SAFETY_FACTOR: f64 = 1.5;

pub fn safety_milli(factor: f64) -> i128 {
    (factor * 1000.0).round() as i128
}

#[derive(Clone, Debug)]
pub struct ArmEstimate {
    pub arm: String,
    pub runs: usize,
    /// Productive seconds of one run, as declared.
    pub run_seconds: f64,
    /// Wall seconds of one run including startup, idle and expected restarts (the priced estimate's central value).
    pub billed_seconds: f64,
    pub usd_per_run: Option<f64>,
    pub usd_total: Option<f64>,
    /// All runs, in minor units. `None` when unpriced.
    pub cost_total: Option<CostBand>,
    /// One run, priced (or carrying why it could not be).
    pub estimate: Estimate,
    pub row: Option<PriceRow>,
    pub notes: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct JobEstimate {
    pub arms: Vec<ArmEstimate>,
    pub asset: Asset,
    pub usd_total: Option<f64>,
    pub cost_total: Option<CostBand>,
    pub unpriced: Vec<String>,
}

/// What the guard checks and how it bounds the cost.
#[derive(Clone, Debug)]
pub struct GuardPolicy {
    pub safety_milli: i128,
    pub gate: Gate,
}

impl Default for GuardPolicy {
    fn default() -> Self {
        GuardPolicy { safety_milli: safety_milli(SAFETY_FACTOR), gate: Gate::default() }
    }
}

fn subject_of(arm: &Arm, hw: &Hardware) -> Subject {
    Subject {
        substrate: None,
        provider: arm.cloud.clone(),
        sku: hw.gpu.clone().unwrap_or_else(|| "cpu".into()),
        hardware: hw.gpu.clone().unwrap_or_else(|| "cpu".into()),
        count: hw.count,
    }
}

/// The declared time of a run: `est_seconds`, or `total_steps x sec_per_step`.
pub fn declared_time(est_seconds: Option<f64>, training: Option<&Training>, subject: Subject) -> Estimate {
    let q = Query {
        subject: Some(subject),
        est_seconds,
        total_steps: training.map(|t| t.total_steps),
        sec_per_step: training.map(|t| t.sec_per_step),
        tokens: None,
    };
    // Declared never fails on spec-validated numbers; if it ever does, the estimate below has no duration and prices to unknown.
    Declared.estimate(&q).unwrap_or_else(|e| {
        let mut x = Estimate::empty(q.subject.clone().unwrap_or(subject_default()), "declared@0.1.0", cost_estimate::Method::Declared);
        x.provenance.assumptions.push(format!("duration refused: {e}"));
        x
    })
}

fn subject_default() -> Subject {
    Subject { substrate: None, provider: String::new(), sku: String::new(), hardware: "cpu".into(), count: 1 }
}

/// The shape of the hardware an arm asks for.
pub fn shape_for(arm: &Arm, hw: &Hardware) -> Shape {
    let mut sh = if hw.profile == Profile::Cpu { Shape::cpu(hw.vcpus) } else { Shape::gpus(hw.count) };
    sh.vcpus = hw.vcpus;
    sh.mem_gb = hw.mem_gb;
    sh.startup_override_s = arm.startup_s;
    sh.egress_bytes = arm.egress_gb.map(|g| (g * 1e9).round() as u64);
    sh.spot = hw.spot.then(|| arm.preemption.unwrap_or(SpotAssumption::LABELLED_DEFAULT));
    sh
}

fn unpriced(mut time: Estimate, why: &str) -> Estimate {
    time.provenance.assumptions.push(format!("COST UNKNOWN: {why}"));
    time
}

pub fn estimate_arm_in(arm: &Arm, prices: &PriceBook, asset: &Asset) -> ArmEstimate {
    let hw = &arm.hardware;
    let time = declared_time(arm.est_seconds, arm.training.as_ref(), subject_of(arm, hw));
    let run_seconds = time.total_s.map_or(0.0, |b| b.p50);
    let (estimate, row) = match prices.row_for(arm) {
        Err(why) => (unpriced(time, &why), None),
        Ok(row) if row.asset != *asset => {
            let why = format!("priced in {}, the job budget is in {} (no FX conversion here)", row.asset.label(), asset.label());
            (unpriced(time, &why), Some(row))
        }
        Ok(row) => (price(&row, &time, &shape_for(arm, hw)), Some(row)),
    };
    let runs = arm.seeds.len();
    let n = u64::try_from(runs).unwrap_or(u64::MAX);
    let cost_total = estimate.cost.as_ref().and_then(|c| c.times(n).ok());
    let mut notes: Vec<String> = estimate.provenance.assumptions.clone();
    for r in &estimate.provenance.rates {
        notes.push(format!("rate {} [{}], {}, as of {}", r.rate_id, r.confidence.label(), r.source, r.as_of));
    }
    ArmEstimate {
        arm: arm.name.clone(),
        runs,
        run_seconds,
        billed_seconds: estimate.total_s.map_or(run_seconds, |b| b.p50),
        usd_per_run: estimate.cost.as_ref().map(CostBand::p50_units),
        usd_total: cost_total.as_ref().map(CostBand::p50_units),
        cost_total,
        estimate,
        row,
        notes,
    }
}

pub fn estimate_arm(arm: &Arm, prices: &PriceBook) -> ArmEstimate {
    estimate_arm_in(arm, prices, &Asset::usd_micro())
}

pub fn estimate_job(job: &Job, prices: &PriceBook) -> JobEstimate {
    let asset = job.budget.asset.clone();
    let arms: Vec<ArmEstimate> = job.arms.iter().map(|a| estimate_arm_in(a, prices, &asset)).collect();
    let unpriced: Vec<String> = arms.iter().filter(|a| a.cost_total.is_none()).map(|a| a.arm.clone()).collect();
    let zero = CostBand::new(asset.clone(), Minor::ZERO, Minor::ZERO, Minor::ZERO).ok();
    let cost_total = match (unpriced.is_empty(), zero) {
        (true, Some(z)) => arms.iter().filter_map(|a| a.cost_total.clone()).try_fold(z, |acc, c| acc.add(&c).ok()),
        _ => None,
    };
    JobEstimate { arms, usd_total: cost_total.as_ref().map(CostBand::p50_units), cost_total, asset, unpriced }
}

/// The money to reserve for all runs of one arm, or `None` when unpriced.
pub fn arm_bound(a: &ArmEstimate, safety_milli: i128) -> Option<Minor> {
    worst_case_bound(&a.estimate, safety_milli)?.checked_mul_count(i128::try_from(a.runs).ok()?)
}

fn units(m: Minor, asset: &Asset) -> f64 {
    m.to_f64_lossy() / asset.unit_f64()
}

/// The guard. Refuses an unpriced arm, a weak or stale rate, and a worst case that exceeds the budget left.
pub fn check_budget_with(job: &Job, prices: &PriceBook, spent: Minor, policy: &GuardPolicy) -> Res<JobEstimate> {
    let est = estimate_job(job, prices);
    if !est.unpriced.is_empty() {
        let why: Vec<String> = est
            .arms
            .iter()
            .filter(|a| est.unpriced.contains(&a.arm))
            .map(|a| a.notes.iter().rev().find_map(|n| n.strip_prefix("COST UNKNOWN: ")).unwrap_or("unknown").to_string())
            .collect();
        return Err(format!("cannot price arm(s) {:?}: {}; supply a rate in a price file (--prices)", est.unpriced, why.join("; ")));
    }
    for a in &est.arms {
        policy.gate.check_all(&a.estimate.provenance.rates).map_err(|e| format!("arm '{}': {e}", a.arm))?;
    }
    let mut bound = Minor::ZERO;
    for a in &est.arms {
        let b = arm_bound(a, policy.safety_milli).ok_or_else(|| format!("arm '{}': no worst-case bound", a.arm))?;
        bound = bound.checked_add(b).ok_or("cost overflow")?;
    }
    let left = job.budget.amount.checked_add(Minor::new(-spent.minor())).ok_or("cost overflow")?;
    if bound > left {
        return Err(format!(
            "worst case {:.2} {} exceeds the {:.2} left of the {:.2} budget",
            units(bound, &est.asset),
            est.asset.code(),
            units(left, &est.asset),
            job.budget_units()
        ));
    }
    Ok(est)
}

/// The original signature: spent in whole USD as a float, a safety factor, the default gate (no clock).
pub fn check_budget(job: &Job, prices: &PriceBook, spent_usd: f64, safety: f64) -> Res<JobEstimate> {
    let spent = Minor::from_f64_half_even(spent_usd * job.budget.asset.unit_f64())?;
    check_budget_with(job, prices, spent, &GuardPolicy { safety_milli: safety_milli(safety), gate: Gate::default() })
}

/// Prices a MEASURED run: the same substrate model with the measured seconds as a point duration, so the metered
/// figure and the prediction differ only in the duration (and in energy when a meter reading exists). A spot arm is
/// priced at the spot rate with no extra expected preemptions, because the measured time already contains them.
pub fn meter_arm(arm: &Arm, prices: &PriceBook, seconds: f64, energy: Option<&EnergyRecord>) -> Estimate {
    let hw = &arm.hardware;
    let time = declared_time(Some(seconds.max(f64::MIN_POSITIVE)), None, subject_of(arm, hw));
    let mut shape = shape_for(arm, hw);
    shape.spot = hw.spot.then_some(SpotAssumption { preempt_per_h: 0.0, restart_s: 0.0, lost_work_s: 0.0 });
    shape.energy = energy.cloned();
    match prices.row_for(arm) {
        Ok(row) => price(&row, &time, &shape),
        Err(why) => unpriced(time, &why),
    }
}

/// Dollars for one run from measured in-container seconds under a flat rate. Kept for the flat view; the harness meters
/// through [`meter_arm`].
pub fn metered_usd(rate: &crate::pricing::Rate, in_container_seconds: f64) -> Option<f64> {
    rate.usd_per_s.map(|r| (in_container_seconds + rate.startup_s + rate.idle_s) * r)
}

// ---- across substrates ---------------------------------------------------------------------------

/// One priced comparison: the arm itself, or one of its `candidates`.
pub struct Section {
    pub name: String,
    pub what: String,
    pub ranking: Ranking,
}

fn describe(hw: &Hardware, secs: f64) -> String {
    match &hw.gpu {
        Some(g) => format!("{g} x{}{}, {secs:.0} s", hw.count, if hw.spot { " (spot requested)" } else { "" }),
        None => format!("cpu{}, {secs:.0} s", hw.vcpus.map_or(String::new(), |v| format!(" {v} vCPU"))),
    }
}

/// Ranks every row of the price book that could run the arm, and each of its candidates, across all substrates.
pub fn compare_substrates(arm: &Arm, job: &Job, prices: &PriceBook, policy: &GuardPolicy) -> Vec<Section> {
    struct Variant {
        name: String,
        hw: Hardware,
        est: Option<f64>,
        training: Option<Training>,
        substrates: Vec<compute_catalog::Substrate>,
        providers: Vec<String>,
    }
    // The arm itself is priced against every substrate in the price book; a candidate may narrow that.
    let mut variants = vec![Variant {
        name: arm.name.clone(),
        hw: arm.hardware.clone(),
        est: arm.est_seconds,
        training: arm.training.clone(),
        substrates: vec![],
        providers: vec![],
    }];
    for c in &arm.candidates {
        let own = c.est_seconds.is_some() || c.training.is_some();
        variants.push(Variant {
            name: c.name.clone(),
            hw: c.hardware.clone().unwrap_or_else(|| arm.hardware.clone()),
            est: if own { c.est_seconds } else { arm.est_seconds },
            training: if own { c.training.clone() } else { arm.training.clone() },
            substrates: c.substrate.into_iter().collect(),
            providers: c.cloud.iter().cloned().collect(),
        });
    }
    variants
        .into_iter()
        .map(|v| {
            let Variant { name, hw, est, training, substrates: subs, providers: provs } = v;
            let mut time = declared_time(est, training.as_ref(), subject_of(arm, &hw));
            let secs = time.total_s.map_or(0.0, |b| b.p50);
            time.provenance.assumptions.push(if name == arm.name {
                "duration as declared by the arm".into()
            } else {
                "duration as declared by the candidate, or the arm's if the candidate gives none: NOT rescaled for different hardware"
                    .into()
            });
            let mut shape = shape_for(arm, &hw);
            shape.spot = None;
            let req = Request {
                time,
                shape,
                gpu: hw.gpu.clone(),
                asset: job.budget.asset.clone(),
                runs: arm.seeds.len().max(1) as u64,
                deadline_s: None,
                budget: None,
                allowed_substrates: subs,
                allowed_providers: provs,
                spot: SpotPolicy::Either,
                spot_assumption: arm.preemption.unwrap_or(SpotAssumption::LABELLED_DEFAULT),
                residency: None,
                gate: policy.gate.clone(),
                safety_milli: policy.safety_milli,
            };
            Section { what: describe(&hw, secs), ranking: rank(&req, prices.catalog()), name }
        })
        .collect()
}

fn money_cell(m: Option<Minor>, asset: &Asset) -> String {
    m.map_or("n/a".to_string(), |x| format!("{:.4}", units(x, asset)))
}

/// A fixed-width table per section. `explain` lists every excluded row with its reason.
pub fn render_comparison(sections: &[Section], job: &Job, explain: bool) -> String {
    let mut out = String::new();
    let asset = &job.budget.asset;
    for s in sections {
        out.push_str(&format!("\ncomparison: {} ({}); money per run in {}, bound is for all runs\n", s.name, s.what, asset.label()));
        out.push_str(&format!(
            "{:<4}{:<36}{:>11}{:>11}{:>11}{:>13}{:>9}  {}\n",
            "#", "substrate/provider/sku", "$/run p50", "lo", "hi", "bound (all)", "wall s", "fidelity | rate"
        ));
        for (n, r) in s.ranking.ranked.iter().enumerate() {
            let c = r.estimate.cost.as_ref();
            out.push_str(&format!(
                "{:<4}{:<36}{:>11}{:>11}{:>11}{:>13}{:>9.0}  {} | {}\n",
                n + 1,
                format!("{}{}", r.label, if r.spot { " [spot]" } else { "" }),
                money_cell(c.map(|c| c.p50), asset),
                money_cell(c.map(|c| c.lo), asset),
                money_cell(c.map(|c| c.hi), asset),
                money_cell(Some(r.bound), asset),
                r.estimate.total_s.map_or(0.0, |b| b.p50),
                r.estimate.provenance.fidelity.label(),
                r.estimate.provenance.rates.last().map_or("?".to_string(), |x| format!("{} [{}]", x.rate_id, x.confidence.label())),
            ));
        }
        if s.ranking.ranked.is_empty() {
            out.push_str("    no priced candidate (all excluded)\n");
        }
        out.push_str(&format!(
            "    {} excluded{}\n",
            s.ranking.excluded.len(),
            if explain { ":" } else { " (--explain lists the reasons)" }
        ));
        if explain {
            for e in &s.ranking.excluded {
                out.push_str(&format!("      - {}{}: {}\n", e.label, if e.spot { " [spot]" } else { "" }, e.reason));
            }
        }
    }
    out
}

// ---- roofline ceiling ----------------------------------------------------------------------------

/// (name, HBM GB/s, bf16/fp16 TFLOPS, fp8 TFLOPS, launch overhead us), nominal figures from the gpumode hardware model.
const HW: [(&str, f64, f64, f64, f64); 6] = [
    ("L4", 300.0, 60.0, 120.0, 10.0),
    ("T4", 320.0, 65.0, 0.0, 12.0),
    ("A100-80GB", 2039.0, 312.0, 0.0, 5.0),
    ("H100", 3350.0, 989.0, 1979.0, 4.0),
    ("B200", 8000.0, 1800.0, 3600.0, 3.0),
    ("MI300X", 5300.0, 1307.0, 2614.0, 4.0),
];

/// max(memory time, compute time) plus launch overhead at the given efficiencies. With efficiency 1.0 this is the
/// physical ceiling. Real kernels reach a fraction of it, so use this to sanity-check an `est_seconds`.
pub fn roofline_ceiling_seconds(gpu: &str, bytes_moved: f64, flops: f64, fp8: bool, mem_eff: f64, cmp_eff: f64) -> Res<f64> {
    let (_, hbm, tf16, tf8, launch_us) =
        HW.iter().find(|h| h.0 == gpu).copied().ok_or_else(|| format!("no nominal figures for '{gpu}'; known: {:?}", HW.map(|h| h.0)))?;
    let tflops = if fp8 { tf8 } else { tf16 };
    if tflops <= 0.0 {
        return Err(format!("{gpu} has no fp8 figure"));
    }
    let t_mem = bytes_moved / (hbm * 1e9 * mem_eff);
    let t_cmp = flops / (tflops * 1e12 * cmp_eff);
    Ok(t_mem.max(t_cmp) + launch_us * 1e-6)
}

// ---- comparison ----------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ArmSummary {
    pub name: String,
    pub kind: Kind,
    pub runs: usize,
    pub quality_mean: Option<f64>,
    pub quality_min: Option<f64>,
    pub quality_max: Option<f64>,
    pub seconds_per_run: Option<f64>,
    pub usd_per_run: Option<f64>,
    pub usd_total: Option<f64>,
    pub unpriced: bool,
}

#[derive(Clone, Debug)]
pub struct Cmp {
    pub fold_arm: String,
    pub baseline_arm: String,
    pub matched_quality: bool,
    pub quality_gap: f64,
    pub usd_ratio: Option<f64>,
    pub time_ratio: Option<f64>,
    /// Set when the two arms recorded different held-out contracts: the quality figures are on different text, so no
    /// match is claimed and no ratio is printed. The string says why.
    pub refused: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Comparison {
    pub metric: String,
    pub direction: Direction,
    pub arms: Vec<ArmSummary>,
    pub comparisons: Vec<Cmp>,
}

fn mean(v: &[f64]) -> Option<f64> {
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

pub fn summarize(job: &Job, records: &[RunRecord]) -> Vec<ArmSummary> {
    // Group record indices by arm in one Table pass; `insert_with` is called f(new, old).
    let mut by_arm: Table<String, Vec<usize>> = Table::new();
    for (n, r) in records.iter().enumerate() {
        if r.exit_code == 0 {
            by_arm.insert_with(r.arm.clone(), vec![n], |new, mut old| {
                old.extend(new);
                old
            });
        }
    }
    job.arms
        .iter()
        .map(|arm| {
            let idx: &[usize] = by_arm.get(&arm.name).map_or(&[], |v| v.as_slice());
            let rs: Vec<&RunRecord> = idx.iter().map(|&n| &records[n]).collect();
            let q: Vec<f64> = rs.iter().filter_map(|r| r.metric(&job.quality.metric)).collect();
            let secs: Vec<f64> = rs.iter().map(|r| r.in_container_s).collect();
            let usd: Vec<f64> = rs.iter().filter_map(|r| r.usd_metered).collect();
            let all_priced = !rs.is_empty() && usd.len() == rs.len();
            ArmSummary {
                name: arm.name.clone(),
                kind: arm.kind,
                runs: rs.len(),
                quality_mean: mean(&q),
                quality_min: q.iter().copied().reduce(f64::min),
                quality_max: q.iter().copied().reduce(f64::max),
                seconds_per_run: mean(&secs),
                usd_per_run: if all_priced { mean(&usd) } else { None },
                usd_total: if all_priced { Some(usd.iter().sum()) } else { None },
                unpriced: !rs.is_empty() && !all_priced,
            }
        })
        .collect()
}

/// The held-out contract the successful runs of one arm recorded in their env, as one string; `Ok(None)` when none of them
/// recorded one, `Err` when the arm's own runs disagree.
fn arm_heldout(records: &[RunRecord], arm: &str) -> Result<Option<String>, String> {
    let mut seen: Vec<Option<String>> = Vec::new();
    for r in records.iter().filter(|r| r.arm == arm && r.exit_code == 0) {
        let parts: Vec<&str> = ["heldout.file", "heldout.bytes_from_end", "heldout.sha256"].iter().filter_map(|k| r.env_get(k)).collect();
        let c = (parts.len() == 3).then(|| format!("{} last {} bytes sha256 {}", parts[0], parts[1], parts[2]));
        if !seen.contains(&c) {
            seen.push(c);
        }
    }
    match seen.len() {
        0 => Ok(None),
        1 => Ok(seen.remove(0)),
        _ => Err(format!("arm '{arm}' recorded different held-out contracts across its own runs")),
    }
}

/// The dataset (`ref@revision`) the successful runs of one arm recorded; `Ok(None)` when none of them recorded one, `Err` when the
/// arm's own runs disagree.
fn arm_dataset(records: &[RunRecord], arm: &str) -> Result<Option<String>, String> {
    let mut seen: Vec<Option<String>> = Vec::new();
    for r in records.iter().filter(|r| r.arm == arm && r.exit_code == 0) {
        let k = r.dataset.as_ref().map(|d| d.key());
        if !seen.contains(&k) {
            seen.push(k);
        }
    }
    match seen.len() {
        0 => Ok(None),
        1 => Ok(seen.remove(0)),
        _ => Err(format!("arm '{arm}' recorded different dataset revisions across its own runs")),
    }
}

fn better(a: f64, b: f64, d: Direction) -> bool {
    match d {
        Direction::Lower => a < b,
        Direction::Higher => a > b,
    }
}

/// Compares every fold arm with the best non-fold arm that has results. A ratio is reported only when the fold
/// arm's mean quality is within the tolerance of that baseline's.
pub fn compare(job: &Job, records: &[RunRecord]) -> Comparison {
    let arms = summarize(job, records);
    let d = job.quality.direction;
    let mut best: Option<&ArmSummary> = None;
    for a in arms.iter().filter(|a| a.kind != Kind::Fold && a.quality_mean.is_some()) {
        if best.is_none_or(|b| better(a.quality_mean.unwrap_or(f64::NAN), b.quality_mean.unwrap_or(f64::NAN), d)) {
            best = Some(a);
        }
    }
    let mut comparisons = Vec::new();
    if let Some(b) = best {
        for a in arms.iter().filter(|a| a.kind == Kind::Fold) {
            let (Some(fq), Some(bq)) = (a.quality_mean, b.quality_mean) else { continue };
            let refused = match (arm_heldout(records, &a.name), arm_heldout(records, &b.name)) {
                (Err(e), _) | (_, Err(e)) => Some(e),
                (Ok(x), Ok(y)) if x != y => Some(format!(
                    "arms scored different held-out text: '{}' recorded {}, '{}' recorded {}",
                    a.name,
                    x.as_deref().unwrap_or("no held-out contract"),
                    b.name,
                    y.as_deref().unwrap_or("no held-out contract")
                )),
                _ => None,
            };
            let refused = refused.or_else(|| match (arm_dataset(records, &a.name), arm_dataset(records, &b.name)) {
                (Err(e), _) | (_, Err(e)) => Some(e),
                (Ok(x), Ok(y)) if x != y => Some(format!(
                    "arms read different dataset revisions: '{}' recorded {}, '{}' recorded {}",
                    a.name,
                    x.as_deref().unwrap_or("no dataset provenance"),
                    b.name,
                    y.as_deref().unwrap_or("no dataset provenance")
                )),
                _ => None,
            });
            let gap = fq - bq;
            let matched = refused.is_none()
                && match d {
                    Direction::Lower => gap <= job.quality.tolerance,
                    Direction::Higher => -gap <= job.quality.tolerance,
                };
            let ratio = |num: Option<f64>, den: Option<f64>| match (matched, num, den) {
                (true, Some(n), Some(m)) if n > 0.0 && m > 0.0 => Some(n / m),
                _ => None,
            };
            comparisons.push(Cmp {
                fold_arm: a.name.clone(),
                baseline_arm: b.name.clone(),
                matched_quality: matched,
                quality_gap: gap,
                usd_ratio: ratio(b.usd_per_run, a.usd_per_run),
                time_ratio: ratio(b.seconds_per_run, a.seconds_per_run),
                refused,
            });
        }
    }
    Comparison { metric: job.quality.metric.clone(), direction: d, arms, comparisons }
}

pub fn render_report(job: &Job, c: &Comparison) -> String {
    let fx = |x: Option<f64>, p: usize| x.map_or("n/a".to_string(), |v| format!("{v:.p$}"));
    let mut out = format!(
        "job: {}   metric: {} ({} is better)\n{:<18}{:<10}{:>5}{:>12}{:>11}{:>11}{:>11}\n",
        job.name,
        c.metric,
        if c.direction == Direction::Lower { "lower" } else { "higher" },
        "arm",
        "kind",
        "runs",
        "quality",
        "sec/run",
        "$/run",
        "$ total"
    );
    for a in &c.arms {
        out.push_str(&format!(
            "{:<18}{:<10}{:>5}{:>12}{:>11}{:>11}{:>11}{}\n",
            a.name,
            a.kind.name(),
            a.runs,
            fx(a.quality_mean, 4),
            fx(a.seconds_per_run, 1),
            fx(a.usd_per_run, 4),
            fx(a.usd_total, 4),
            if a.unpriced { "  (unpriced)" } else { "" }
        ));
    }
    for m in &c.comparisons {
        if let Some(why) = &m.refused {
            out.push_str(&format!("{} vs {}: REFUSED, {why}; no ratio reported\n", m.fold_arm, m.baseline_arm));
            continue;
        }
        if m.matched_quality {
            let dollars = m.usd_ratio.map_or("not comparable (unpriced or $0)".to_string(), |r| format!("{r:.1}x cheaper"));
            let speed = m.time_ratio.map_or("n/a".to_string(), |r| format!("{r:.1}x faster"));
            out.push_str(&format!(
                "{} matches {} within tolerance (gap {:+.4}): dollars {dollars}, time {speed}\n",
                m.fold_arm, m.baseline_arm, m.quality_gap
            ));
        } else {
            out.push_str(&format!(
                "{} does NOT match {} (gap {:+.4} beyond tolerance): no ratio reported\n",
                m.fold_arm, m.baseline_arm, m.quality_gap
            ));
        }
    }
    if c.comparisons.is_empty() {
        out.push_str("no fold-versus-baseline comparison yet (need results for both)\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::tests::sample;
    use crate::spec::parse_job;

    const JOB: &str = "\
name: j
budget_usd: 10
quality: {metric: bits_per_byte, direction: lower, tolerance: 0.01}
arms:
  - name: grad
    kind: gradient
    provider: ssh
    host: h
    cloud: verda
    hardware: {profile: cuda, gpu: H100}
    est_seconds: 1000
    seeds: [0, 1]
    command: [./g]
  - name: fold
    kind: fold
    hardware: {profile: cpu}
    est_seconds: 60
    seeds: [0, 1]
    command: [./f]
";

    fn job() -> Job {
        parse_job(JOB).unwrap()
    }

    #[test]
    fn estimate_prices_seconds_times_rate_per_seed() {
        let est = estimate_job(&job(), &PriceBook::default());
        let grad = &est.arms[0];
        // The unit of account is the micro-dollar: a price is rounded once, half to even, so the float view is within half of one.
        let expected = 1000.0 * (3.93 / 3600.0);
        assert!((grad.usd_per_run.unwrap() - expected).abs() < 5e-7);
        assert!((grad.usd_total.unwrap() - 2.0 * expected).abs() < 1e-6, "two seeds, two roundings");
        assert_eq!(est.arms[1].usd_total, Some(0.0), "local at 0 USD/h is free");
        assert!(est.unpriced.is_empty());
    }

    #[test]
    fn training_block_prices_from_steps() {
        let j = parse_job(&JOB.replace("est_seconds: 1000", "training: {total_steps: 500, sec_per_step: 2}")).unwrap();
        assert_eq!(estimate_job(&j, &PriceBook::default()).arms[0].run_seconds, 1000.0);
    }

    #[test]
    fn guard_refuses_over_budget_and_unpriced() {
        let j = job();
        let p = PriceBook::default();
        assert!(check_budget(&j, &p, 0.0, SAFETY_FACTOR).is_ok());
        let e = check_budget(&j, &p, 9.9, SAFETY_FACTOR).unwrap_err();
        assert!(e.contains("exceeds"), "{e}");
        let unpriced = parse_job(&JOB.replace("cloud: verda", "cloud: nowhere")).unwrap();
        assert!(check_budget(&unpriced, &p, 0.0, SAFETY_FACTOR).unwrap_err().contains("cannot price"));
    }

    #[test]
    fn metered_cost_includes_startup_and_idle() {
        let p = PriceBook::default();
        let r = p.gpu_rate("modal", "H100", 1, false, None);
        let usd = metered_usd(&r, 100.0).unwrap();
        assert!((usd - (100.0 + 30.0 + 2.0) * 0.001097).abs() < 1e-12);
        assert_eq!(metered_usd(&p.gpu_rate("x", "y", 1, false, None), 1.0), None);
    }

    #[test]
    fn roofline_is_memory_bound_for_a_stream_and_compute_bound_for_a_gemm() {
        // 1 GiB read-write stream on H100: memory term dominates.
        let t = roofline_ceiling_seconds("H100", 2.0 * 1073741824.0, 1.0e9, false, 1.0, 1.0).unwrap();
        assert!((t - (2.0 * 1073741824.0 / 3350e9 + 4e-6)).abs() < 1e-9);
        // 8192^3 GEMM: compute term dominates.
        let n = 8192.0_f64;
        let t = roofline_ceiling_seconds("H100", 3.0 * n * n * 2.0, 2.0 * n * n * n, false, 1.0, 1.0).unwrap();
        assert!((t - (2.0 * n * n * n / 989e12 + 4e-6)).abs() < 1e-9);
        assert!(roofline_ceiling_seconds("T4", 1.0, 1.0, true, 1.0, 1.0).is_err());
        assert!(roofline_ceiling_seconds("nope", 1.0, 1.0, false, 1.0, 1.0).is_err());
    }

    fn records(fold_bpb: f64) -> Vec<RunRecord> {
        vec![
            sample("grad", "gradient", 0, 1000.0, Some(1.0), 2.20),
            sample("grad", "gradient", 1, 1000.0, Some(1.0), 2.22),
            sample("fold", "fold", 0, 10.0, Some(0.02), fold_bpb),
            sample("fold", "fold", 1, 10.0, Some(0.02), fold_bpb),
        ]
    }

    #[test]
    fn ratios_are_reported_only_at_matched_quality() {
        let c = compare(&job(), &records(2.205));
        assert_eq!(c.comparisons.len(), 1);
        let m = &c.comparisons[0];
        assert!(m.matched_quality);
        assert!((m.usd_ratio.unwrap() - 50.0).abs() < 1e-9);
        assert!((m.time_ratio.unwrap() - 100.0).abs() < 1e-9);
        let worse = compare(&job(), &records(2.30));
        assert!(!worse.comparisons[0].matched_quality);
        assert_eq!(worse.comparisons[0].usd_ratio, None);
        assert!(render_report(&job(), &worse).contains("does NOT match"));
    }

    #[test]
    fn failed_runs_are_ignored_and_missing_arms_give_no_comparison() {
        let mut rs = records(2.2);
        rs[2].exit_code = 1;
        rs[3].exit_code = 1;
        let c = compare(&job(), &rs);
        assert!(c.comparisons.is_empty());
        assert_eq!(c.arms[1].runs, 0);
        assert!(render_report(&job(), &c).contains("no fold-versus-baseline comparison yet"));
    }

    fn with_heldout(mut rs: Vec<RunRecord>, arm: &str, sha: &str) -> Vec<RunRecord> {
        for r in rs.iter_mut().filter(|r| r.arm == arm) {
            for (k, v) in [("heldout.file", "enwik8"), ("heldout.bytes_from_end", "4000000"), ("heldout.sha256", sha)] {
                r.set_env(k, v);
            }
            *r = r.clone().seal("log");
        }
        rs
    }

    #[test]
    fn a_ratio_is_refused_when_the_arms_scored_different_heldout_text() {
        let a = "a".repeat(64);
        let b = "b".repeat(64);
        // Same contract on both arms: the ratio stands.
        let same = with_heldout(with_heldout(records(2.205), "fold", &a), "grad", &a);
        let c = compare(&job(), &same);
        assert!(c.comparisons[0].refused.is_none() && c.comparisons[0].usd_ratio.is_some());
        // Neither arm names one (old records): nothing to refuse.
        assert!(compare(&job(), &records(2.205)).comparisons[0].refused.is_none());
        // Different sha256: refused, quality "matched" numerically but no ratio and no claim of a match.
        let diff = with_heldout(with_heldout(records(2.205), "fold", &a), "grad", &b);
        let c = compare(&job(), &diff);
        let m = &c.comparisons[0];
        assert!(m.refused.as_ref().unwrap().contains("different held-out text"));
        assert!(!m.matched_quality && m.usd_ratio.is_none() && m.time_ratio.is_none());
        let text = render_report(&job(), &c);
        assert!(text.contains("REFUSED") && text.contains("no ratio reported") && !text.contains("cheaper"), "{text}");
        // One arm recorded a contract and the other did not.
        let one = with_heldout(records(2.205), "fold", &a);
        assert!(compare(&job(), &one).comparisons[0].refused.as_ref().unwrap().contains("no held-out contract"));
        // An arm whose own seeds disagree.
        let mut mixed = with_heldout(with_heldout(records(2.205), "fold", &a), "grad", &a);
        mixed[0].set_env("heldout.sha256", b.as_str());
        mixed[0] = mixed[0].clone().seal("log");
        assert!(compare(&job(), &mixed).comparisons[0].refused.as_ref().unwrap().contains("across its own runs"));
    }

    fn with_dataset(mut rs: Vec<RunRecord>, arm: &str, revision: &str) -> Vec<RunRecord> {
        for r in rs.iter_mut().filter(|r| r.arm == arm) {
            r.dataset = Some(crate::dataset::DatasetProv {
                id: "hf:gvlassis/ClimbMix".into(),
                revision: revision.into(),
                source: None,
                licence: None,
                access: None,
                files_sha256: None,
                sources_sha256: None,
                retrieved_at: None,
            });
            *r = r.clone().seal("log");
        }
        rs
    }

    #[test]
    fn a_ratio_is_refused_when_the_arms_read_different_dataset_revisions() {
        let (a, b) = ("a".repeat(40), "b".repeat(40));
        let same = with_dataset(with_dataset(records(2.205), "fold", &a), "grad", &a);
        let c = compare(&job(), &same);
        assert!(c.comparisons[0].refused.is_none() && c.comparisons[0].usd_ratio.is_some());
        // Old records name no dataset on either arm: nothing to refuse.
        assert!(compare(&job(), &records(2.205)).comparisons[0].refused.is_none());
        let diff = with_dataset(with_dataset(records(2.205), "fold", &a), "grad", &b);
        let c = compare(&job(), &diff);
        let m = &c.comparisons[0];
        let why = m.refused.as_ref().unwrap();
        assert!(
            why.contains("different dataset revisions")
                && why.contains(&format!("hf:gvlassis/ClimbMix@{a}"))
                && why.contains(&format!("@{b}")),
            "{why}"
        );
        assert!(!m.matched_quality && m.usd_ratio.is_none() && m.time_ratio.is_none());
        let text = render_report(&job(), &c);
        assert!(text.contains("REFUSED") && text.contains("no ratio reported") && !text.contains("cheaper"), "{text}");
        // One arm with provenance and one without is a difference too.
        let one = with_dataset(records(2.205), "fold", &a);
        assert!(compare(&job(), &one).comparisons[0].refused.as_ref().unwrap().contains("no dataset provenance"));
        // An arm whose own seeds disagree.
        let mut mixed = with_dataset(with_dataset(records(2.205), "fold", &a), "grad", &a);
        mixed[0].dataset.as_mut().unwrap().revision = b.clone();
        mixed[0] = mixed[0].clone().seal("log");
        assert!(compare(&job(), &mixed).comparisons[0].refused.as_ref().unwrap().contains("across its own runs"));
    }

    #[test]
    fn higher_is_better_flips_the_match_test() {
        let j = parse_job(&JOB.replace("direction: lower", "direction: higher")).unwrap();
        let mut rs = records(2.30);
        rs[0].metrics = vec![("bits_per_byte".into(), 2.2)];
        let c = compare(&j, &rs);
        assert!(c.comparisons[0].matched_quality, "2.30 is higher than the 2.21 baseline mean");
    }

    // ---- guard, gate, substrates ----

    use compute_catalog::Gate;
    use cost_estimate::Fidelity;

    fn policy(allow: bool, today: Option<&str>) -> GuardPolicy {
        GuardPolicy {
            safety_milli: safety_milli(SAFETY_FACTOR),
            gate: Gate { allow_unverified: allow, today: today.map(String::from), max_age_days: 60 },
        }
    }

    /// The book is read "on" 2026-10-24, the day the policies below pin as today. `from_yaml` would stamp the implicit local
    /// rows (the fold arm is priced from one) with the real clock, and the gate refuses a rate dated after today, so the test
    /// passed only on 2026-10-24 itself.
    fn lab_prices(confidence: &str, as_of: &str) -> PriceBook {
        PriceBook::from_yaml_as_of(
            &format!(
            "providers:\n  - name: matildha\n    substrate: rental\n    sku: H100\n    gpu: H100\n    rate_id: matildha/1\n    source: https://example.test\n    as_of: {as_of}\n    confidence: {confidence}\n    per_hour: 2\n"
            ),
            "2026-10-24",
        )
        .unwrap()
    }

    fn matildha_job() -> Job {
        parse_job(&JOB.replace("cloud: verda", "cloud: matildha")).unwrap()
    }

    #[test]
    fn the_guard_refuses_weak_rates_unless_allowed_and_names_the_rate() {
        let j = matildha_job();
        for weak in ["low", "unverified"] {
            let p = lab_prices(weak, "2026-10-24");
            let e = check_budget_with(&j, &p, Minor::ZERO, &policy(false, Some("2026-10-24"))).unwrap_err();
            assert!(e.contains("matildha/1") && e.contains(weak) && e.contains("--allow-unverified"), "{e}");
            assert!(check_budget_with(&j, &p, Minor::ZERO, &policy(true, Some("2026-10-24"))).is_ok(), "{weak} with --allow-unverified");
        }
        assert!(check_budget_with(&j, &lab_prices("medium", "2026-10-24"), Minor::ZERO, &policy(false, Some("2026-10-24"))).is_ok());
        assert!(check_budget_with(&j, &lab_prices("high", "2026-10-24"), Minor::ZERO, &policy(false, Some("2026-10-24"))).is_ok());
    }

    #[test]
    fn the_guard_refuses_stale_rates_even_with_allow_unverified() {
        let j = matildha_job();
        let p = lab_prices("high", "2026-01-01");
        let e = check_budget_with(&j, &p, Minor::ZERO, &policy(false, Some("2026-10-24"))).unwrap_err();
        assert!(e.contains("days old"), "{e}");
        assert!(check_budget_with(&j, &p, Minor::ZERO, &policy(true, Some("2026-10-24"))).is_err());
        assert!(
            check_budget_with(&j, &p, Minor::ZERO, &policy(false, None)).is_ok(),
            "no clock, no staleness check (library default only)"
        );
    }

    #[test]
    fn the_guard_refuses_an_unpriced_arm_and_says_why_and_a_foreign_asset() {
        let p = PriceBook::default();
        let nowhere = parse_job(&JOB.replace("cloud: verda", "cloud: nowhere")).unwrap();
        let e = check_budget_with(&nowhere, &p, Minor::ZERO, &policy(false, None)).unwrap_err();
        assert!(e.contains("cannot price") && e.contains("no rate for nowhere/H100"), "{e}");
        // The owned-hardware seed is AUD; a USD job cannot use it.
        let mut own = parse_job(
            &JOB.replace("hardware: {profile: cuda, gpu: H100}", "hardware: {profile: cpu, vcpus: 4, mem_gb: 8}")
                .replace("cloud: verda", "cloud: proxmox-tas\n    substrate: owned"),
        )
        .unwrap();
        own.arms.truncate(1);
        let e = check_budget_with(&own, &p, Minor::ZERO, &policy(true, None)).unwrap_err();
        assert!(e.contains("AUD/6") && e.contains("no FX"), "{e}");
        // In an AUD job it prices, and its low confidence is refused until allowed.
        let mut aud = parse_job(
            &JOB.replace("budget_usd: 10", "budget: {amount: 10, asset: AUD/6}")
                .replace("hardware: {profile: cuda, gpu: H100}", "hardware: {profile: cpu, vcpus: 4, mem_gb: 8}")
                .replace("cloud: verda", "cloud: proxmox-tas\n    substrate: owned"),
        )
        .unwrap();
        aud.arms.truncate(1);
        let strict = check_budget_with(&aud, &p, Minor::ZERO, &policy(false, None)).unwrap_err();
        assert!(strict.contains("low") && strict.contains("ue-2026-05-06/proxmox_primary_vcpu"), "{strict}");
        let e = check_budget_with(&aud, &p, Minor::ZERO, &policy(true, None)).unwrap();
        assert!(e.arms[0].cost_total.is_some() && e.asset.label() == "AUD/6");
    }

    #[test]
    fn the_guard_bound_is_the_central_cost_times_the_factor_when_uncalibrated_and_the_band_when_earned() {
        let p = PriceBook::default();
        let mut est = estimate_job(&job(), &p);
        let a = &mut est.arms[0];
        let c = a.estimate.cost.clone().unwrap();
        // Uncalibrated: max(hi, ceil(p50 * 1.5)) per run, two runs.
        assert_eq!(arm_bound(a, 1500).unwrap().minor(), 2 * (c.p50.minor() * 3 + 1) / 2);
        // A calibrated band is believed: its hi, which here is above the p50 by 20%.
        a.estimate.provenance.fidelity = Fidelity::Calibrated { n: 30, mape: 0.1, bias: 0.0 };
        let widened = cost_estimate::CostBand::new(c.asset.clone(), c.lo, c.p50, Minor::new(c.p50.minor() * 12 / 10)).unwrap();
        a.estimate.cost = Some(widened.clone());
        assert_eq!(arm_bound(a, 1500).unwrap().minor(), 2 * widened.hi.minor());
        // Unknown cost: no bound at all.
        a.estimate.cost = None;
        assert_eq!(arm_bound(a, 1500), None);
    }

    #[test]
    fn mutation_guard_uses_the_bound_not_the_central_value() {
        // Budget 10; the verda H100 arm costs about 2.18 for two runs, so the bound 3.27 passes, but a bound of 10 / 1.5
        // worth would not: pin the exact edge so a guard that compared the central value, or dropped the factor, fails.
        let p = PriceBook::default();
        let j = job();
        let est = estimate_job(&j, &p);
        let bound = est.arms.iter().map(|a| arm_bound(a, 1500).unwrap().minor()).sum::<i128>();
        let central = est.cost_total.as_ref().unwrap().p50.minor();
        assert!(bound > central, "the bound exceeds the central cost");
        let at = |left: i128| check_budget_with(&j, &p, Minor::new(10_000_000 - left), &policy(false, None));
        assert!(at(bound).is_ok(), "exactly the bound is enough");
        assert!(at(bound - 1).is_err(), "one micro-dollar short of the bound is refused");
        assert!(at(central).is_err(), "the central value alone is not enough: that would ignore the bound");
        // And spending already recorded counts.
        assert!(check_budget_with(&j, &p, Minor::new(10_000_000), &policy(false, None)).is_err());
    }

    #[test]
    fn mutation_unpriced_arms_never_count_as_free() {
        let j = parse_job(&JOB.replace("cloud: verda", "cloud: nowhere")).unwrap();
        let est = estimate_job(&j, &PriceBook::default());
        assert!(est.cost_total.is_none() && est.usd_total.is_none(), "one unpriced arm makes the total unknown, not the sum of the others");
        assert_eq!(est.unpriced, vec!["grad".to_string()]);
        assert_eq!(arm_bound(&est.arms[0], 1500), None);
    }

    #[test]
    fn metering_uses_the_same_model_as_the_prediction() {
        let p = PriceBook::default();
        let arm = &job().arms[0];
        let predicted = estimate_arm(arm, &p).estimate.cost.unwrap();
        let metered = meter_arm(arm, &p, 1000.0, None).cost.unwrap();
        assert_eq!(predicted.p50, metered.p50, "same duration, same price");
        let longer = meter_arm(arm, &p, 2000.0, None).cost.unwrap();
        assert!(longer.p50 > metered.p50);
        // Modal's cold start and idle tail are in the metered figure, as they always were.
        let modal = parse_job(&JOB.replace("cloud: verda", "cloud: modal")).unwrap();
        let m = meter_arm(&modal.arms[0], &p, 100.0, None);
        assert_eq!(m.cost.unwrap().p50.minor(), (100 + 30 + 2) * 1097);
        // A spot arm is metered at the spot rate with no extra expected preemptions.
        let spot =
            parse_job(&JOB.replace("hardware: {profile: cuda, gpu: H100}", "hardware: {profile: cuda, gpu: H100, spot: true}")).unwrap();
        let s = meter_arm(&spot.arms[0], &p, 3600.0, None);
        assert_eq!(s.cost.unwrap().p50.minor(), 1_960_000);
    }

    #[test]
    fn a_spot_arm_is_estimated_with_a_labelled_synthetic_preemption_assumption() {
        let spot =
            parse_job(&JOB.replace("hardware: {profile: cuda, gpu: H100}", "hardware: {profile: cuda, gpu: H100, spot: true}")).unwrap();
        let e = estimate_arm(&spot.arms[0], &PriceBook::default());
        assert!(e.estimate.tainted());
        assert!(e.notes.iter().any(|n| n.contains("SPOT ASSUMPTION (not sourced)")), "{:?}", e.notes);
        let on_demand = estimate_arm(&job().arms[0], &PriceBook::default());
        assert!(
            e.estimate.cost.as_ref().unwrap().p50 < on_demand.estimate.cost.as_ref().unwrap().p50,
            "the verda spot price is half; the assumed preemptions do not undo that"
        );
        // An explicit preemption block replaces the default.
        let explicit = parse_job(&JOB.replace(
            "hardware: {profile: cuda, gpu: H100}",
            "hardware: {profile: cuda, gpu: H100, spot: true}\n    preemption: {per_hour: 0, restart_s: 0, lost_work_s: 0}",
        ))
        .unwrap();
        let z = estimate_arm(&explicit.arms[0], &PriceBook::default());
        assert_eq!(
            z.estimate.cost.unwrap().p50.minor(),
            1_000_000 * 1_960_000 / 1_000_000 * 1000 / 3600 + 1 - 1,
            "no preemption: 1000 s at 1.96/h"
        );
    }

    #[test]
    fn plan_compares_every_substrate_in_the_price_book_for_the_same_job() {
        let p = PriceBook::from_yaml(
            "providers:
  - name: lab
    substrate: owned
    sku: node
    gpu: H100
    gpus: 4
    rate_id: lab/1
    source: s
    as_of: 2026-10-24
    confidence: medium
    flat_per_hour: 1.0
  - name: box
    substrate: cpu
    sku: cpu
    rate_id: box/1
    source: s
    as_of: 2026-10-24
    confidence: medium
    per_hour: 0.05
",
        )
        .unwrap();
        let j = job();
        let sections = compare_substrates(&j.arms[0], &j, &p, &policy(false, Some("2026-10-24")));
        let ranked: Vec<&str> = sections[0].ranking.ranked.iter().map(|r| r.label.as_str()).collect();
        // The H100 job: owned flat 1.0/h < verda spot < verda on-demand < modal serverless. CPU rows are excluded as cpu-only.
        assert_eq!(ranked[0], "owned/lab/node");
        assert!(ranked.contains(&"rental/verda/H100") && ranked.contains(&"serverless/modal/H100"), "{ranked:?}");
        assert!(sections[0].ranking.excluded.iter().any(|e| e.label == "cpu/box/cpu" && e.reason.contains("cpu-only row")));
        let text = render_comparison(&sections, &j, true);
        assert!(text.contains("owned/lab/node") && text.contains("excluded:") && text.contains("cpu-only row"), "{text}");
    }

    #[test]
    fn candidates_are_priced_alongside_the_arm_and_never_run() {
        let j = parse_job(&JOB.replace(
            "    est_seconds: 1000\n    seeds: [0, 1]\n    command: [./g]",
            "    est_seconds: 1000\n    seeds: [0, 1]\n    command: [./g]\n    candidates:\n      - name: cpu-fallback\n        substrate: cpu\n        hardware: {profile: cpu, vcpus: 8}\n        est_seconds: 86400",
        ))
        .unwrap();
        let p = PriceBook::from_yaml("providers:\n  - name: box\n    substrate: cpu\n    sku: cpu\n    rate_id: box/1\n    source: s\n    as_of: 2026-10-24\n    confidence: medium\n    per_hour: 0.05\n").unwrap();
        let sections = compare_substrates(&j.arms[0], &j, &p, &policy(false, Some("2026-10-24")));
        assert_eq!(sections.len(), 2);
        assert_eq!(sections[1].name, "cpu-fallback");
        let cpu = &sections[1].ranking.ranked;
        assert!(cpu.iter().any(|r| r.label == "cpu/box/cpu"), "{:?}", sections[1].ranking.excluded);
        let t = cpu.iter().find(|r| r.label == "cpu/box/cpu").unwrap();
        assert_eq!(t.estimate.cost.as_ref().unwrap().p50.minor(), 8 * 24 * 50_000, "8 vCPUs for a day at 0.05 per vCPU-hour");
        assert!(sections[1].what.contains("86400"));
    }
}
