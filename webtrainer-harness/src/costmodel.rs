//! Cost model: price a run before it starts, meter it after, compare arms.
//!
//! 1. Estimate. seconds x rate, where seconds is `est_seconds` or a webtrainer-style `training` block
//!    (total_steps x sec_per_step), plus the provider's startup and idle billing. Unknown rates stay unknown.
//! 2. Guard. [`check_budget`] refuses a job whose estimate, times a safety factor, could exceed the budget left,
//!    and refuses any job with an unpriced arm.
//! 3. Compare. [`compare`] turns records into dollars, seconds and quality per arm, and says whether a fold arm
//!    matched the best baseline before reporting any ratio. A cheaper run at worse quality is a different product.
//!
//! [`roofline_ceiling_seconds`] reuses the nominal GPU table and the max(memory, compute) form from the
//! ptyktos-gpumode hardware model. It gives a ceiling for a kernel, not a prediction.

use crate::pricing::{PriceBook, Rate};
use crate::record::RunRecord;
use crate::spec::{Arm, Direction, Job, Kind, Profile};
use crate::Res;
use hashtrinity::Table;

pub const SAFETY_FACTOR: f64 = 1.5;

#[derive(Clone, Debug)]
pub struct ArmEstimate {
    pub arm: String,
    pub runs: usize,
    pub run_seconds: f64,
    pub billed_seconds: f64,
    pub usd_per_run: Option<f64>,
    pub usd_total: Option<f64>,
    pub rate: Rate,
    pub notes: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct JobEstimate {
    pub arms: Vec<ArmEstimate>,
    pub usd_total: Option<f64>,
    pub unpriced: Vec<String>,
}

pub fn arm_rate(arm: &Arm, prices: &PriceBook) -> Rate {
    let hw = &arm.hardware;
    if hw.profile == Profile::Cpu {
        prices.cpu_rate(&arm.cloud, hw.vcpus, arm.startup_s)
    } else {
        prices.gpu_rate(&arm.cloud, hw.gpu.as_deref().unwrap_or(""), hw.count, hw.spot, arm.startup_s)
    }
}

fn arm_seconds(arm: &Arm) -> (f64, String) {
    match (arm.est_seconds, &arm.training) {
        (Some(s), _) => (s, format!("est_seconds={s} from the spec")),
        (None, Some(t)) => (t.total_steps as f64 * t.sec_per_step, format!("training: {} steps x {} s/step", t.total_steps, t.sec_per_step)),
        (None, None) => (0.0, "no time estimate".to_string()),
    }
}

pub fn estimate_arm(arm: &Arm, prices: &PriceBook) -> ArmEstimate {
    let (secs, why) = arm_seconds(arm);
    let rate = arm_rate(arm, prices);
    let billed = secs + rate.startup_s + rate.idle_s;
    let mut notes = vec![why, format!("rate source: {}", rate.source)];
    if rate.startup_s > 0.0 {
        notes.push(format!("+{} s startup billed (ESTIMATE until the first metered run)", rate.startup_s));
    }
    if rate.idle_s > 0.0 {
        notes.push(format!("+{} s idle billed", rate.idle_s));
    }
    let per_run = rate.usd_per_s.map(|r| billed * r);
    let runs = arm.seeds.len();
    ArmEstimate {
        arm: arm.name.clone(),
        runs,
        run_seconds: secs,
        billed_seconds: billed,
        usd_per_run: per_run,
        usd_total: per_run.map(|p| p * runs as f64),
        rate,
        notes,
    }
}

pub fn estimate_job(job: &Job, prices: &PriceBook) -> JobEstimate {
    let arms: Vec<ArmEstimate> = job.arms.iter().map(|a| estimate_arm(a, prices)).collect();
    let unpriced: Vec<String> = arms.iter().filter(|a| a.usd_total.is_none()).map(|a| a.arm.clone()).collect();
    let usd_total = if unpriced.is_empty() { Some(arms.iter().filter_map(|a| a.usd_total).sum()) } else { None };
    JobEstimate { arms, usd_total, unpriced }
}

pub fn check_budget(job: &Job, prices: &PriceBook, spent_usd: f64, safety: f64) -> Res<JobEstimate> {
    let est = estimate_job(job, prices);
    if !est.unpriced.is_empty() {
        return Err(format!("cannot price arm(s) {:?}: supply a rate in a price file (--prices)", est.unpriced));
    }
    let total = est.usd_total.unwrap_or(0.0);
    let left = job.budget_usd - spent_usd;
    if total * safety > left {
        return Err(format!(
            "estimate ${total:.2} x safety {safety} = ${:.2} exceeds the ${left:.2} left of the ${:.2} budget",
            total * safety,
            job.budget_usd
        ));
    }
    Ok(est)
}

/// Dollars for one run from measured in-container seconds. An approximation of the provider's bill: startup is
/// whatever the price book assumes, and the provider's usage page is authoritative. Reconcile against it.
pub fn metered_usd(rate: &Rate, in_container_seconds: f64) -> Option<f64> {
    rate.usd_per_s.map(|r| (in_container_seconds + rate.startup_s + rate.idle_s) * r)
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
    let (_, hbm, tf16, tf8, launch_us) = HW
        .iter()
        .find(|h| h.0 == gpu)
        .copied()
        .ok_or_else(|| format!("no nominal figures for '{gpu}'; known: {:?}", HW.map(|h| h.0)))?;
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
            let gap = fq - bq;
            let matched = match d {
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
        let expected = 1000.0 * (3.93 / 3600.0);
        assert!((grad.usd_per_run.unwrap() - expected).abs() < 1e-9);
        assert!((grad.usd_total.unwrap() - 2.0 * expected).abs() < 1e-9);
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

    #[test]
    fn higher_is_better_flips_the_match_test() {
        let j = parse_job(&JOB.replace("direction: lower", "direction: higher")).unwrap();
        let mut rs = records(2.30);
        rs[0].metrics = vec![("bits_per_byte".into(), 2.2)];
        let c = compare(&j, &rs);
        assert!(c.comparisons[0].matched_quality, "2.30 is higher than the 2.21 baseline mean");
    }
}
