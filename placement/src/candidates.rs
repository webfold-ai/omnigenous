//! Per-task candidate resources from the catalog, priced through an injected time estimator.
//!
//! Adapted from SkyPilot (Apache-2.0) `sky/optimizer.py` `_estimate_nodes_cost_or_time` and
//! `_fill_in_launchable_resources`, commit f73b735cb1c062f2d95531d9327803362a5ca084 (2026-10-23). Rust port, modified:
//! SkyPilot's `Task.set_time_estimator(resources -> seconds)` is the [`TimeEstimator`] trait returning a
//! `cost_estimate::Estimate` (a band, with provenance); launchable resources come from `compute_catalog` rows, each
//! filtered and priced by `compute_catalog::rank` (gate, residency, hardware match, unknown cost excluded with a
//! reason). The estimated cost of a task is `num_nodes * cost per node`, as upstream. The default runtime is one hour
//! (`estimated_runtime = 1 * 3600`) when nothing says otherwise.

use crate::recovery::{RecoveryModel, Strategy};
use crate::task::{ResourceSpec, SetKind, Task};
use compute_catalog::{rank, Catalog, Gate, PriceRow, Request, Residency, Shape, SpotPolicy, Substrate};
use cost_estimate::{Asset, Declared, Estimate, Estimator, Minor, Query, Res, Subject};

/// Default productive seconds when a task states none: SkyPilot's `1 * 3600`.
pub const DEFAULT_RUNTIME_S: f64 = 3600.0;

/// The injected time source. Returns the PRODUCTIVE time of one run on one node as a band (`total_s`), for this task on
/// this resource spec priced by this row. It never sees money.
pub trait TimeEstimator {
    fn estimate(&self, task: &Task, spec: &ResourceSpec, row: &PriceRow) -> Res<Estimate>;
}

impl<F> TimeEstimator for F
where
    F: Fn(&Task, &ResourceSpec, &PriceRow) -> Res<Estimate>,
{
    fn estimate(&self, task: &Task, spec: &ResourceSpec, row: &PriceRow) -> Res<Estimate> {
        self(task, spec, row)
    }
}

/// The task's own `est_seconds`, else one hour, as a declared point (uncalibrated, so the guard adds its safety factor).
pub struct DeclaredTime;

impl TimeEstimator for DeclaredTime {
    fn estimate(&self, task: &Task, _: &ResourceSpec, _: &PriceRow) -> Res<Estimate> {
        let mut e = Declared.estimate(&Query { est_seconds: Some(task.est_seconds.unwrap_or(DEFAULT_RUNTIME_S)), ..Query::default() })?;
        if task.est_seconds.is_none() {
            e.provenance
                .assumptions
                .push(format!("no est_seconds: the default runtime of {DEFAULT_RUNTIME_S} s (SkyPilot's one hour) is used"));
        }
        Ok(e)
    }
}

/// Adapts any `cost_estimate::Estimator` (the performance model of a later phase): the query carries the row as the
/// subject and the task's `est_seconds` if it has one.
pub struct EstimatorTime<E: Estimator>(pub E);

impl<E: Estimator> TimeEstimator for EstimatorTime<E> {
    fn estimate(&self, task: &Task, spec: &ResourceSpec, row: &PriceRow) -> Res<Estimate> {
        let subject = Subject {
            substrate: Some(row.substrate().name().to_string()),
            provider: row.provider.clone(),
            sku: row.sku.clone(),
            hardware: row.gpu.clone().unwrap_or_else(|| "cpu".into()),
            count: spec.gpus.max(1),
        };
        self.0.estimate(&Query { subject: Some(subject), est_seconds: task.est_seconds, ..Query::default() })
    }
}

/// What the candidate search needs besides the task and the catalog.
#[derive(Clone, Debug)]
pub struct Settings {
    pub asset: Asset,
    pub gate: Gate,
    pub recovery: RecoveryModel,
    pub residency: Option<Residency>,
    /// Wall-clock limit for one run, compared with the upper bound of its time band.
    pub deadline_s: Option<f64>,
    /// Thousandths: 1500 is the 1.5x fallback on an uncalibrated estimate (the guard's `SAFETY_FACTOR`).
    pub safety_milli: i128,
}

impl Settings {
    /// USD micro, strict gate on `today` (None disables the staleness check), the labelled recovery assumptions.
    pub fn new(today: Option<String>, allow_unverified: bool) -> Settings {
        Settings {
            asset: Asset::usd_micro(),
            gate: Gate { allow_unverified, today, ..Gate::default() },
            recovery: RecoveryModel::LABELLED_DEFAULT,
            residency: None,
            deadline_s: None,
            safety_milli: 1500,
        }
    }
}

/// One way to run a task: a catalog row (spot or on demand) with its price and time.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub label: String,
    pub substrate: Substrate,
    /// The cloud, for egress and `is_same_cloud`.
    pub provider: String,
    pub sku: String,
    pub region: Option<String>,
    pub spot: bool,
    /// Which item of the task's resource set produced it.
    pub spec_index: usize,
    pub strategy: Strategy,
    /// One node, one run, priced (`total_s` is wall time including expected restarts).
    pub estimate: Estimate,
    /// All nodes: `num_nodes` times the per-node central cost.
    pub cost: Minor,
    /// All nodes, worst case (the guard's bound).
    pub bound: Minor,
    /// Wall seconds, central value.
    pub time_s: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skipped {
    pub spec: String,
    pub label: String,
    pub reason: String,
}

#[derive(Clone, Debug, Default)]
pub struct TaskCandidates {
    /// Cheapest first, ties by label then on-demand before spot.
    pub candidates: Vec<Candidate>,
    pub skipped: Vec<Skipped>,
}

impl TaskCandidates {
    /// The "does not contain any instances satisfying the request" message with the reasons, for an empty set.
    pub fn explain_empty(&self, task: &Task) -> String {
        let mut reasons: Vec<String> = self.skipped.iter().map(|s| format!("  [{}] {}: {}", s.spec, s.label, s.reason)).collect();
        reasons.truncate(12);
        format!(
            "task '{}': the catalog has no launchable candidate for {} node(s) of {}\n{}",
            task.name,
            task.num_nodes,
            task.resources.items.iter().map(ResourceSpec::describe).collect::<Vec<_>>().join(" | "),
            reasons.join("\n")
        )
    }
}

fn prefilter(spec: &ResourceSpec, row: &PriceRow) -> Option<String> {
    if let Some(p) = &spec.provider {
        if &row.provider != p {
            return Some(format!("cloud {} is not {p}", row.provider));
        }
    }
    if let Some(r) = &spec.region {
        if row.region.as_deref() != Some(r.as_str()) {
            return Some(format!("region {} is not {r}", row.region.as_deref().unwrap_or("unstated")));
        }
    }
    if let Some(i) = &spec.instance_type {
        if &row.sku != i {
            return Some(format!("instance type {} is not {i}", row.sku));
        }
    }
    if let (Some(want), Some(have)) = (spec.min_vcpus, row.vcpus) {
        if have < want {
            return Some(format!("offers {have} vCPUs, the task needs {want}"));
        }
    }
    None
}

/// The catalog's spelling of the requested accelerator (`h100` finds `H100`), or the request as given.
fn canonical_gpu(want: &str, row: &PriceRow) -> String {
    match &row.gpu {
        Some(have) if have.eq_ignore_ascii_case(want) => have.clone(),
        _ => want.to_string(),
    }
}

fn candidates_for_spec(
    task: &Task,
    spec: &ResourceSpec,
    index: usize,
    catalog: &Catalog,
    est: &dyn TimeEstimator,
    s: &Settings,
) -> Res<TaskCandidates> {
    let strategy = spec.job_recovery.as_ref().map_or(Strategy::DEFAULT, |j| j.strategy);
    s.recovery.validate()?;
    let spot_assumption = s.recovery.spot_assumption(strategy);
    let desc = spec.describe();
    let mut out = TaskCandidates::default();
    for row in catalog.rows() {
        if let Some(why) = prefilter(spec, row) {
            out.skipped.push(Skipped { spec: desc.clone(), label: row.label(), reason: why });
            continue;
        }
        let time = est.estimate(task, spec, row)?;
        let mut one = Catalog::new();
        one.insert(row.clone());
        let mut shape = if spec.gpus > 0 { Shape::gpus(spec.gpus) } else { Shape::cpu(spec.min_vcpus) };
        shape.vcpus = spec.min_vcpus;
        shape.mem_gb = spec.min_mem_gb;
        let req = Request {
            time,
            shape,
            gpu: spec.gpu.as_deref().map(|g| canonical_gpu(g, row)),
            asset: s.asset.clone(),
            runs: 1,
            deadline_s: s.deadline_s,
            budget: None,
            allowed_substrates: vec![],
            allowed_providers: vec![],
            residency: s.residency.clone(),
            spot: if spec.use_spot { SpotPolicy::Yes } else { SpotPolicy::No },
            spot_assumption,
            gate: s.gate.clone(),
            safety_milli: s.safety_milli,
        };
        let ranking = rank(&req, &one);
        for x in ranking.excluded {
            out.skipped.push(Skipped { spec: desc.clone(), label: x.label, reason: x.reason });
        }
        for r in ranking.ranked {
            let (Some(cost), Some(t)) = (r.estimate.cost.as_ref(), r.estimate.total_s) else { continue };
            let nodes = i128::from(task.num_nodes);
            let (Some(total), Some(bound)) = (cost.p50.checked_mul_count(nodes), r.bound.checked_mul_count(nodes)) else {
                out.skipped.push(Skipped { spec: desc.clone(), label: r.label, reason: "cost overflow".into() });
                continue;
            };
            let mut estimate = r.estimate;
            if spec.min_mem_gb.is_some() {
                estimate.provenance.assumptions.push("memory requirement not checked: catalog rows carry no memory size".into());
            }
            if spec.min_vcpus.is_some() && row.vcpus.is_none() {
                estimate.provenance.assumptions.push("vCPU requirement not checked: the row states no vCPU count".into());
            }
            out.candidates.push(Candidate {
                label: r.label,
                substrate: r.substrate,
                provider: r.provider,
                sku: r.sku,
                region: row.region.clone(),
                spot: r.spot,
                spec_index: index,
                strategy,
                estimate,
                cost: total,
                bound,
                time_s: t.p50,
            });
        }
    }
    Ok(out)
}

fn sort_key(c: &Candidate) -> (Minor, &str, bool) {
    (c.cost, c.label.as_str(), c.spot)
}

/// Every launchable candidate of a task. `any_of` takes the union over the resource items (the cheaper of two equal
/// rows wins); `ordered` takes the first item that has any candidate and skips the rest, as SkyPilot's ordered resources.
pub fn candidates_for(task: &Task, catalog: &Catalog, est: &dyn TimeEstimator, s: &Settings) -> Res<TaskCandidates> {
    let mut all = TaskCandidates::default();
    for (i, spec) in task.resources.items.iter().enumerate() {
        let part = candidates_for_spec(task, spec, i, catalog, est, s)?;
        all.skipped.extend(part.skipped);
        let found = !part.candidates.is_empty();
        if task.resources.kind == SetKind::Ordered && !all.candidates.is_empty() {
            all.skipped.push(Skipped {
                spec: spec.describe(),
                label: "(all)".into(),
                reason: "an earlier ordered resource is launchable".into(),
            });
            continue;
        }
        for c in part.candidates {
            match all.candidates.iter().position(|o| o.label == c.label && o.spot == c.spot) {
                Some(p) if sort_key(&c) < sort_key(&all.candidates[p]) => all.candidates[p] = c,
                Some(_) => {}
                None => all.candidates.push(c),
            }
        }
        if task.resources.kind == SetKind::Ordered && found {
            continue;
        }
    }
    all.candidates.sort_by(|a, b| sort_key(a).cmp(&sort_key(b)));
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::parse_task;
    use compute_catalog::seed::{builtin, modal_row};

    fn settings() -> Settings {
        Settings::new(Some("2026-10-24".into()), false)
    }

    fn cat() -> Catalog {
        builtin()
    }

    #[test]
    fn default_runtime_is_one_hour_and_labelled() {
        let t = parse_task("resources:\n  accelerators: H100\n").unwrap();
        let spec = &t.resources.items[0];
        let row = modal_row("H100", 1097);
        let e = DeclaredTime.estimate(&t, spec, &row).unwrap();
        assert_eq!(e.total_s.unwrap().p50, 3600.0);
        assert!(e.provenance.assumptions.iter().any(|a| a.contains("default runtime")));
        let t2 = parse_task("est_seconds: 90\n").unwrap();
        assert_eq!(DeclaredTime.estimate(&t2, spec, &row).unwrap().total_s.unwrap().p50, 90.0);
    }

    #[test]
    fn h100_candidates_are_the_priced_catalog_rows_cheapest_first() {
        let t = parse_task("resources:\n  accelerators: h100\n").unwrap();
        let c = candidates_for(&t, &cat(), &DeclaredTime, &settings()).unwrap();
        let labels: Vec<_> = c.candidates.iter().map(|x| (x.label.as_str(), x.spot)).collect();
        assert_eq!(labels.len(), 2, "{labels:?}");
        assert!(labels.contains(&("serverless/modal/H100", false)) && labels.contains(&("rental/verda/H100", false)));
        assert!(c.candidates[0].cost <= c.candidates[1].cost);
        assert!(c.skipped.iter().any(|s| s.label.contains("L4")), "other GPUs are reported, not silently dropped");
        // The Verda H100 seed is 3,930,000 micro-USD/h; one declared hour plus its 0 s startup bills exactly that.
        let v = c.candidates.iter().find(|x| x.provider == "verda").unwrap();
        assert_eq!(v.cost, Minor::new(3_930_000));
        assert_eq!(v.time_s, 3600.0);
    }

    #[test]
    fn num_nodes_multiplies_cost_but_not_time() {
        let one = parse_task("resources:\n  accelerators: H100\n  cloud: verda\n").unwrap();
        let four = parse_task("num_nodes: 4\nresources:\n  accelerators: H100\n  cloud: verda\n").unwrap();
        let (a, b) = (
            candidates_for(&one, &cat(), &DeclaredTime, &settings()).unwrap(),
            candidates_for(&four, &cat(), &DeclaredTime, &settings()).unwrap(),
        );
        assert_eq!(b.candidates[0].cost.minor(), 4 * a.candidates[0].cost.minor());
        assert_eq!(b.candidates[0].bound.minor(), 4 * a.candidates[0].bound.minor());
        assert_eq!(b.candidates[0].time_s, a.candidates[0].time_s);
    }

    #[test]
    fn spot_uses_the_recovery_strategy_and_costs_more_time_but_less_money() {
        let od = parse_task("est_seconds: 7200\nresources:\n  accelerators: H100\n  cloud: verda\n").unwrap();
        let spot = parse_task("est_seconds: 7200\nresources:\n  accelerators: H100\n  cloud: verda\n  use_spot: true\n").unwrap();
        let (a, b) = (
            &candidates_for(&od, &cat(), &DeclaredTime, &settings()).unwrap().candidates[0].clone(),
            &candidates_for(&spot, &cat(), &DeclaredTime, &settings()).unwrap().candidates[0].clone(),
        );
        assert!(b.spot && !a.spot);
        assert!(b.time_s > a.time_s, "expected restarts lengthen the wall time");
        assert!(b.cost < a.cost, "half price still wins at 0.1 preemptions per hour");
        // Failover waits longer to relaunch than eager-next-region, so it runs longer.
        let fo =
            parse_task("est_seconds: 7200\nresources:\n  accelerators: H100\n  cloud: verda\n  use_spot: true\n  job_recovery: FAILOVER\n")
                .unwrap();
        let f = &candidates_for(&fo, &cat(), &DeclaredTime, &settings()).unwrap().candidates[0].clone();
        assert!(f.time_s > b.time_s && f.strategy == Strategy::Failover);
        // The folded wall time equals the closed form: r / (1 - l*C) with the strategy's C.
        let m = RecoveryModel::LABELLED_DEFAULT.spot_assumption(Strategy::EagerNextRegion);
        assert!((b.time_s - 7200.0 * crate::recovery::expected_restart_factor(&m).unwrap()).abs() < 1e-6);
    }

    #[test]
    fn filters_report_reasons_and_an_empty_set_explains_itself() {
        let t = parse_task("resources:\n  accelerators: H100:8\n  cloud: nowhere\n").unwrap();
        let c = candidates_for(&t, &cat(), &DeclaredTime, &settings()).unwrap();
        assert!(c.candidates.is_empty());
        assert!(c.explain_empty(&t).contains("cloud modal is not nowhere"));
        let t = parse_task("resources:\n  accelerators: H100\n  region: au-syd\n").unwrap();
        assert!(candidates_for(&t, &cat(), &DeclaredTime, &settings()).unwrap().candidates.is_empty(), "seed rows state no region");
        let t = parse_task("resources:\n  accelerators: H100\n  instance_type: H100\n  cloud: verda\n").unwrap();
        assert_eq!(candidates_for(&t, &cat(), &DeclaredTime, &settings()).unwrap().candidates.len(), 1);
    }

    #[test]
    fn stale_or_weak_rates_are_excluded_by_the_gate_with_a_reason() {
        let t = parse_task("resources:\n  accelerators: H100\n  cloud: verda\n").unwrap();
        let late = Settings::new(Some("2027-03-01".into()), false);
        let c = candidates_for(&t, &cat(), &DeclaredTime, &late).unwrap();
        assert!(c.candidates.is_empty());
        assert!(c.skipped.iter().any(|s| s.reason.contains("days old")));
    }

    #[test]
    fn any_of_unions_and_ordered_stops_at_the_first_launchable() {
        let any = parse_task(
            "resources:\n  any_of:\n    - accelerators: H100\n      cloud: verda\n    - accelerators: A100-80GB\n      cloud: verda\n",
        )
        .unwrap();
        assert_eq!(candidates_for(&any, &cat(), &DeclaredTime, &settings()).unwrap().candidates.len(), 2);
        let ord = parse_task(
            "resources:\n  ordered:\n    - accelerators: H100\n      cloud: verda\n    - accelerators: A100-80GB\n      cloud: verda\n",
        )
        .unwrap();
        let c = candidates_for(&ord, &cat(), &DeclaredTime, &settings()).unwrap();
        assert_eq!(c.candidates.len(), 1);
        assert_eq!(c.candidates[0].sku, "H100", "the cheaper A100 is not tried because the first item is launchable");
        let fallback =
            parse_task("resources:\n  ordered:\n    - accelerators: H200\n    - accelerators: A100-80GB\n      cloud: verda\n").unwrap();
        assert_eq!(candidates_for(&fallback, &cat(), &DeclaredTime, &settings()).unwrap().candidates[0].sku, "A100-80GB");
    }

    #[test]
    fn a_closure_is_a_time_estimator_and_an_unknown_time_is_excluded() {
        let t = parse_task("resources:\n  accelerators: H100\n  cloud: verda\n").unwrap();
        // Twice as fast on Verda: the injected estimator sees the row.
        let fast = |_: &Task, _: &ResourceSpec, row: &PriceRow| -> Res<Estimate> {
            Declared.estimate(&Query { est_seconds: Some(if row.provider == "verda" { 1800.0 } else { 3600.0 }), ..Query::default() })
        };
        let c = candidates_for(&t, &cat(), &fast, &settings()).unwrap();
        assert_eq!((c.candidates[0].time_s, c.candidates[0].cost), (1800.0, Minor::new(1_965_000)));
        let none = |_: &Task, _: &ResourceSpec, _: &PriceRow| -> Res<Estimate> { Declared.estimate(&Query::default()) };
        let c = candidates_for(&t, &cat(), &none, &settings()).unwrap();
        assert!(c.candidates.is_empty() && c.skipped.iter().any(|s| s.reason.contains("no duration")), "{:?}", c.skipped);
        let wrapped = EstimatorTime(Declared);
        assert_eq!(
            candidates_for(
                &parse_task("est_seconds: 600\nresources:\n  accelerators: H100\n  cloud: verda\n").unwrap(),
                &cat(),
                &wrapped,
                &settings()
            )
            .unwrap()
            .candidates[0]
                .time_s,
            600.0
        );
    }
}
