//! The Phillips-Dessouky time-cost trade-off solver: crawl up the time-energy Pareto frontier of a computation DAG by
//! repeatedly shortening the critical paths by one unit at minimum cost, using a minimum cut.
//!
//! Rust port, modified, of `lowtime/lowtime/solver.py` (`PhillipsDessouky.run`, `reduce_durations`,
//! `annotate_capacities`) and `lowtime/src/phillips_dessouky.rs` (ml-energy/lowtime, Apache-2.0, commit adf48b6; see
//! NOTICE). Perseus paper (arXiv:2312.06902): Algorithm 1 (iteratively discovering the frontier, Section 4.2),
//! Algorithm 2 (GetNextSchedule, Section 4.3), Appendix E (capacities, Eq. 8 and the lower-bound max flow of Algorithm 3,
//! in [`crate::maxflow`]). The underlying algorithm is Phillips and Dessouky, "Solving the project time/cost tradeoff
//! problem using the minimal cut concept", Management Science 1977 (cited by the paper as [64]).
//!
//! Differences from the Python/Rust upstream:
//! - Capacities that mean "cannot be sped up" are a true infinity, and a cut that would have to cross one ends the
//!   iteration ([`crate::maxflow::CutError::Unbounded`]); upstream used the finite stand-in `10000.0` and noted ("XXX(JW):
//!   Is this always large enough?") that a cost change near it breaks the result.
//! - The starting schedule is returned as the first frontier point (Algorithm 1 line 2 puts it in the set `S`); upstream's
//!   generator only yields after each reduction.
//! - Durations are changed on a copy and committed only if the whole step is feasible, so an aborted step leaves the last
//!   returned point intact.
//! - The loop also stops if a step fails to shorten the DAG (upstream would continue; the paper's argument that every
//!   critical path shrinks by one does not bound paths that were not critical) and after a generous iteration bound.
//! - Everything is deterministic: no hash maps, ties in the cut resolved by the arc order of the AOA graph.

use crate::dag::{Aoa, AonDag};
use crate::maxflow::{min_cut_with_bounds, BoundedEdge, CutError};
use crate::profile::OpProfile;
use crate::Res;

/// Upstream's `FP_ERROR`: capacities are floored to multiples of it and a cost change below it ends the search. It makes
/// the solver sensitive to the scale of the cost: a total step cost under 1e-6 is read as "nothing left to trade", so
/// costs should be in joules, not megajoules.
pub const FP_ERROR: f64 = 1e-6;

#[derive(Clone, Debug)]
pub struct PdProblem {
    pub dag: AonDag,
    /// Per AON node: index into `profiles` for a computation, `None` for a dummy.
    pub node_profile: Vec<Option<usize>>,
    pub profiles: Vec<OpProfile>,
}

impl PdProblem {
    pub fn validate(&self) -> Res<()> {
        self.dag.validate()?;
        if self.node_profile.len() != self.dag.len() {
            return Err("pd: node_profile length != node count".into());
        }
        for (i, p) in self.node_profile.iter().enumerate() {
            match (p, self.dag.real[i]) {
                (Some(k), true) if *k < self.profiles.len() => {}
                (None, false) => {}
                _ => return Err(format!("pd: node {i}: a real node needs a valid profile, a dummy node none")),
            }
        }
        if self.profiles.is_empty() {
            return Err("pd: no operations".into());
        }
        let u0 = self.profiles[0].unit_time_s;
        if self.profiles.iter().any(|p| (p.unit_time_s - u0).abs() > 1e-12 * u0.abs()) {
            return Err("pd: every operation must share one unit_time (upstream asserts the same)".into());
        }
        Ok(())
    }

    pub fn unit_time_s(&self) -> f64 {
        self.profiles[0].unit_time_s
    }

    fn durations_at(&self, pick: impl Fn(&OpProfile) -> i64) -> Vec<i64> {
        self.node_profile.iter().map(|p| p.map_or(0, |k| pick(&self.profiles[k]))).collect()
    }

    /// Total modelled cost of the computations at the given durations.
    pub fn model_cost(&self, dur: &[i64]) -> f64 {
        self.node_profile.iter().zip(dur).filter_map(|(p, &d)| p.map(|k| self.profiles[k].cost_at(d))).sum()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PdConfig {
    pub fp_error: f64,
}

impl Default for PdConfig {
    fn default() -> PdConfig {
        PdConfig { fp_error: FP_ERROR }
    }
}

/// One schedule on the frontier.
#[derive(Clone, Debug, PartialEq)]
pub struct FrontierPoint {
    /// 0 is the all-slowest (minimum-cost) schedule; each reduction adds one.
    pub iteration: usize,
    /// Critical-path length in quantised units.
    pub quant_time: i64,
    pub time_s: f64,
    /// Total modelled cost of the computations at these durations.
    pub model_cost: f64,
    /// Increase in cost from the previous point (0 for the first).
    pub cost_change: f64,
    /// Planned duration of every AON node (0 for dummies).
    pub durations: Vec<i64>,
}

#[derive(Clone, Debug)]
pub struct Frontier {
    pub unit_time_s: f64,
    /// Slowest (cheapest) first, strictly decreasing `quant_time`.
    pub points: Vec<FrontierPoint>,
    /// Critical-path length with every computation at its fastest / slowest option.
    pub min_quant_time: i64,
    pub max_quant_time: i64,
}

impl Frontier {
    /// Slowest point: T* in the paper, every computation at its least-cost option.
    pub fn slowest(&self) -> &FrontierPoint {
        &self.points[0]
    }

    /// Fastest point reached.
    pub fn fastest(&self) -> &FrontierPoint {
        &self.points[self.points.len() - 1]
    }
}

fn capacities(p: &OpProfile, d: i64, fp: f64) -> (f64, f64) {
    let inf = f64::INFINITY;
    let (lb, ub) = if d == p.min_duration() && d == p.max_duration() {
        (0.0, inf)
    } else if d - 1 < p.min_duration() {
        ((p.cost_at(d) - p.cost_at(d + 1)).abs(), inf)
    } else if d + 1 > p.max_duration() {
        (0.0, (p.cost_at(d - 1) - p.cost_at(d)).abs())
    } else {
        ((p.cost_at(d) - p.cost_at(d + 1)).abs(), (p.cost_at(d - 1) - p.cost_at(d)).abs() + fp)
    };
    // `lb // FP_ERROR * FP_ERROR` upstream.
    let floor = |x: f64| if x.is_finite() { (x / fp).floor() * fp } else { x };
    (floor(lb), floor(ub))
}

/// Algorithm 1: returns every energy schedule on the frontier, slowest first.
pub fn solve(problem: &PdProblem, cfg: &PdConfig) -> Res<Frontier> {
    problem.validate()?;
    let aoa: Aoa = problem.dag.to_aoa()?;
    let unit = problem.unit_time_s();
    let min_q = aoa.total_time(&problem.durations_at(|p| p.min_duration()));
    let mut dur = problem.durations_at(|p| p.max_duration());
    let max_q = aoa.total_time(&dur);
    let bound = ((max_q - min_q + 1).max(1) as usize) * 4 + 16;

    let mut points = vec![FrontierPoint {
        iteration: 0,
        quant_time: max_q,
        time_s: max_q as f64 * unit,
        model_cost: problem.model_cost(&dur),
        cost_change: 0.0,
        durations: dur.clone(),
    }];
    let mut total = max_q;
    for iteration in 1..=bound {
        let arc_dur = aoa.arc_durations(&dur);
        let cpm = aoa.cpm(&arc_dur);
        let crit = aoa.critical_arcs(&arc_dur, &cpm, 0);
        let edges: Vec<BoundedEdge> = crit
            .iter()
            .map(|&k| {
                let a = aoa.arcs[k];
                let (lb, ub) = match a.op.and_then(|i| problem.node_profile[i].map(|p| (i, p))) {
                    Some((i, pi)) => capacities(&problem.profiles[pi], dur[i], cfg.fp_error),
                    None => (0.0, f64::INFINITY), // dummies never constrain the flow
                };
                BoundedEdge { from: a.from, to: a.to, lb, ub }
            })
            .collect();
        let cut = match min_cut_with_bounds(aoa.n_nodes, &edges, aoa.source, aoa.sink, cfg.fp_error) {
            Ok(c) => c,
            Err(CutError::Infeasible(_)) | Err(CutError::Unbounded) => break,
            Err(e @ CutError::Invalid(_)) => return Err(format!("pd: {e}")),
        };
        // reduce_durations: speed up S->T arcs by one, slow down T->S arcs by one.
        let mut next = dur.clone();
        let mut cost_change = 0.0;
        let mut feasible = true;
        let mut sped_any = false;
        for (k, e) in crit.iter().zip(&edges) {
            let a = aoa.arcs[*k];
            let (s_from, s_to) = (cut.source_side[e.from], cut.source_side[e.to]);
            if s_from && !s_to {
                sped_any = true;
                match a.op.and_then(|i| problem.node_profile[i].map(|p| (i, p))) {
                    None => {
                        feasible = false; // cannot speed up a dummy
                        break;
                    }
                    Some((i, pi)) => {
                        let p = &problem.profiles[pi];
                        if next[i] - 1 < p.min_duration() {
                            feasible = false;
                            break;
                        }
                        cost_change += (p.cost_at(next[i] - 1) - p.cost_at(next[i])).abs();
                        next[i] -= 1;
                    }
                }
            } else if !s_from && s_to {
                if let Some((i, pi)) = a.op.and_then(|i| problem.node_profile[i].map(|p| (i, p))) {
                    let p = &problem.profiles[pi];
                    if next[i] + 1 > p.max_duration() {
                        feasible = false;
                        break;
                    }
                    cost_change -= (p.cost_at(next[i]) - p.cost_at(next[i] + 1)).abs();
                    next[i] += 1;
                } // dummies can always be slowed down
            }
        }
        if !feasible || !sped_any || cost_change.abs() < cfg.fp_error {
            break;
        }
        let new_total = aoa.total_time(&next);
        if new_total >= total {
            break;
        }
        dur = next;
        total = new_total;
        points.push(FrontierPoint {
            iteration,
            quant_time: total,
            time_s: total as f64 * unit,
            model_cost: problem.model_cost(&dur),
            cost_change,
            durations: dur.clone(),
        });
    }
    Ok(Frontier { unit_time_s: unit, points, min_quant_time: min_q, max_quant_time: max_q })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maxflow::testutil::Rng;
    use crate::profile::{CostModel, ExecOption};

    /// A profile whose options lie exactly on `a * exp(b (t - t0)) + c`, so the fitted model is that function.
    pub(crate) fn exp_profile(name: &str, t_min: i64, t_max: i64, a: f64, b: f64, c: f64) -> OpProfile {
        let opts: Vec<ExecOption> =
            (t_min..=t_max).map(|t| ExecOption::new(2000 - t as u32, t as f64, a * (b * (t - t_min) as f64).exp() + c).unwrap()).collect();
        OpProfile::build(name, &opts, 1.0, 0.0, 1.0).unwrap()
    }

    fn problem(profiles: Vec<OpProfile>, deps: &[(usize, usize)]) -> PdProblem {
        let n = profiles.len();
        let dag = AonDag::with_source_and_sink(n, deps).unwrap();
        let mut node_profile: Vec<Option<usize>> = (0..n).map(Some).collect();
        node_profile.push(None);
        node_profile.push(None);
        PdProblem { dag, node_profile, profiles }
    }

    /// Brute force over every integer duration vector: minimum cost with critical path <= T.
    fn brute(problem: &PdProblem, aoa: &Aoa, t_limit: i64) -> f64 {
        let ops: Vec<usize> = (0..problem.dag.len()).filter(|&i| problem.dag.real[i]).collect();
        let mut best = f64::INFINITY;
        let mut dur = vec![0i64; problem.dag.len()];
        fn rec(k: usize, ops: &[usize], p: &PdProblem, aoa: &Aoa, dur: &mut Vec<i64>, t_limit: i64, best: &mut f64) {
            if k == ops.len() {
                if aoa.total_time(dur) <= t_limit {
                    *best = best.min(p.model_cost(dur));
                }
                return;
            }
            let prof = &p.profiles[p.node_profile[ops[k]].unwrap()];
            for d in prof.min_duration()..=prof.max_duration() {
                dur[ops[k]] = d;
                rec(k + 1, ops, p, aoa, dur, t_limit, best);
            }
        }
        rec(0, &ops, problem, aoa, &mut dur, t_limit, &mut best);
        best
    }

    #[test]
    fn single_chain_is_a_greedy_fastest_first() {
        // Two ops in series; speeding up the cheaper-to-accelerate one first.
        let a = exp_profile("a", 2, 6, 10.0, -0.5, 1.0);
        let b = exp_profile("b", 2, 6, 40.0, -0.5, 1.0);
        let p = problem(vec![a, b], &[(0, 1)]);
        let f = solve(&p, &PdConfig::default()).unwrap();
        assert_eq!(f.max_quant_time, 12);
        assert_eq!(f.min_quant_time, 4);
        assert_eq!(f.points.len(), 9, "12 down to 4 in unit steps");
        // The first step speeds up the cheaper op (a).
        assert_eq!(f.points[1].durations[0], 5);
        assert_eq!(f.points[1].durations[1], 6);
    }

    #[test]
    fn frontier_is_monotone_and_costs_add_up() {
        let a = exp_profile("a", 3, 9, 30.0, -0.4, 5.0);
        let b = exp_profile("b", 4, 8, 20.0, -0.6, 2.0);
        let c = exp_profile("c", 2, 7, 25.0, -0.3, 3.0);
        let p = problem(vec![a, b, c], &[(0, 1), (0, 2)]);
        let f = solve(&p, &PdConfig::default()).unwrap();
        for w in f.points.windows(2) {
            assert!(w[1].quant_time < w[0].quant_time, "time strictly decreases");
            assert!(w[1].model_cost >= w[0].model_cost - 1e-9, "cost never decreases as time shrinks");
            assert!((w[1].model_cost - w[0].model_cost - w[1].cost_change).abs() < 1e-6);
        }
        assert_eq!(f.fastest().quant_time, f.min_quant_time, "the whole range is traced");
    }

    /// The headline check: on small random DAGs with exact convex costs the frontier cost at every time equals the
    /// brute-force optimum over all integer duration assignments (Phillips-Dessouky is exact for convex piecewise-linear
    /// costs).
    #[test]
    fn frontier_matches_brute_force_on_random_small_dags() {
        let mut rng = Rng(0xA0761D6478BD642F);
        let mut compared = 0;
        for _ in 0..150 {
            let n = 4 + rng.below(3) as usize; // 4..6 ops
            let mut deps = Vec::new();
            for u in 0..n {
                for v in u + 1..n {
                    if rng.below(100) < 40 {
                        deps.push((u, v));
                    }
                }
            }
            let profiles: Vec<OpProfile> = (0..n)
                .map(|i| {
                    let t_min = 1 + rng.below(3) as i64;
                    let t_max = t_min + 1 + rng.below(3) as i64;
                    let a = 5.0 + 40.0 * rng.unit();
                    let b = -(0.15 + 0.7 * rng.unit());
                    exp_profile(&format!("op{i}"), t_min, t_max, a, b, 1.0 + 4.0 * rng.unit())
                })
                .collect();
            let p = problem(profiles, &deps);
            let aoa = p.dag.to_aoa().unwrap();
            let f = solve(&p, &PdConfig::default()).unwrap();
            for w in f.points.windows(2) {
                assert!(
                    (w[1].model_cost - w[0].model_cost - w[1].cost_change).abs() < 1e-6,
                    "reported cost_change must equal the cost difference"
                );
            }
            for pt in &f.points {
                let opt = brute(&p, &aoa, pt.quant_time);
                assert!((pt.model_cost - opt).abs() < 1e-4 * opt.max(1.0), "T={} pd {} brute {}", pt.quant_time, pt.model_cost, opt);
                compared += 1;
            }
            // And the endpoints are the true extremes.
            assert_eq!(f.fastest().quant_time, f.min_quant_time);
        }
        assert!(compared > 1000, "compared {compared} frontier points");
    }

    /// Slow-downs (the T->S arcs of the cut, Perseus Appendix E: "we always take such slowdown opportunity") are rare in random
    /// DAGs, about 1 in 1,000, so the random test above barely exercises them. These three DAGs were found by a search over
    /// 40,000 random ones (4 to 7 operations; the last three, where the slowed computation was strictly inside its range,
    /// from 150,000 more) as cases where a step must lengthen some computation while shortening
    /// others; they are pinned here with their exact parameters. Each is checked to contain a slow-down step and to match the
    /// brute-force optimum at every point.
    #[test]
    fn dags_that_need_slow_downs_match_brute_force() {
        type Case = (Vec<(usize, usize)>, Vec<(i64, i64, f64, f64)>);
        let cases: Vec<Case> = vec![
            (
                vec![(0, 1), (0, 3), (0, 4), (1, 4), (2, 4)],
                vec![(3, 6, 21.84, -0.77), (2, 5, 18.43, -0.33), (4, 6, 169.01, -0.85), (4, 7, 78.13, -0.69), (2, 5, 115.67, -0.93)],
            ),
            (
                vec![(0, 1), (0, 2), (1, 4), (3, 4)],
                vec![(3, 7, 21.51, -0.92), (2, 7, 15.27, -0.35), (3, 7, 97.25, -0.17), (4, 6, 91.76, -0.98), (4, 8, 39.05, -0.76)],
            ),
            (
                vec![(0, 4), (1, 2), (1, 3), (1, 4), (2, 4)],
                vec![(4, 8, 164.35, -0.73), (2, 7, 115.43, -0.73), (2, 4, 85.56, -0.18), (3, 6, 137.94, -0.2), (3, 6, 64.85, -0.83)],
            ),
            // slow-downs of a computation that was strictly inside its range (not at its fastest option):
            (
                vec![(0, 3), (1, 2), (1, 4), (2, 3)],
                vec![(3, 9, 182.21, -1.0), (2, 8, 5.44, -0.17), (2, 6, 5.9, -0.68), (3, 7, 34.1, -0.14), (4, 8, 85.67, -0.69)],
            ),
            (
                vec![(0, 2), (0, 4), (1, 3), (2, 3)],
                vec![(3, 7, 22.75, -0.59), (3, 7, 46.84, -0.41), (2, 5, 10.87, -0.8), (2, 5, 30.03, -0.99), (2, 7, 181.44, -0.55)],
            ),
            (
                vec![(0, 2), (0, 3), (1, 4), (2, 4)],
                vec![(2, 6, 3.85, -0.86), (2, 6, 41.49, -0.12), (2, 7, 2.57, -0.32), (2, 6, 76.88, -0.2), (2, 6, 7.26, -0.28)],
            ),
        ];
        for (deps, params) in cases {
            let profiles: Vec<OpProfile> =
                params.iter().enumerate().map(|(k, &(lo, hi, a, b))| exp_profile(&format!("op{k}"), lo, hi, a, b, 1.0)).collect();
            let p = problem(profiles, &deps);
            let aoa = p.dag.to_aoa().unwrap();
            let f = solve(&p, &PdConfig::default()).unwrap();
            let slowed = f.points.windows(2).any(|w| w[1].durations.iter().zip(&w[0].durations).any(|(later, earlier)| later > earlier));
            assert!(slowed, "this case must exercise a slow-down step");
            for pt in &f.points {
                let opt = brute(&p, &aoa, pt.quant_time);
                assert!((pt.model_cost - opt).abs() < 1e-4 * opt.max(1.0), "T={} pd {} brute {}", pt.quant_time, pt.model_cost, opt);
            }
            for w in f.points.windows(2) {
                assert!((w[1].model_cost - w[0].model_cost - w[1].cost_change).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn parallel_critical_paths_need_a_cut_across_both() {
        // 0 -> {1, 2} -> 3, with 1 and 2 equally long: only speeding up both (or 0 / 3) shortens the DAG.
        let mk = |n: &str, a: f64| exp_profile(n, 4, 8, a, -0.5, 1.0);
        let p = problem(vec![mk("s", 100.0), mk("l", 6.0), mk("r", 7.0), mk("t", 100.0)], &[(0, 1), (0, 2), (1, 3), (2, 3)]);
        let f = solve(&p, &PdConfig::default()).unwrap();
        let first = &f.points[1];
        // Cheapest first step: both parallel ops shrink together (cheap), not the expensive source/sink.
        assert_eq!(first.durations[1], 7);
        assert_eq!(first.durations[2], 7);
        assert_eq!(first.durations[0], 8);
    }

    #[test]
    fn a_dag_that_cannot_be_sped_up_has_one_point() {
        let fixed = OpProfile::build("x", &[ExecOption::new(1200, 5.0, 20.0).unwrap()], 1.0, 0.0, 1.0).unwrap();
        let p = problem(vec![fixed.clone(), fixed], &[(0, 1)]);
        let f = solve(&p, &PdConfig::default()).unwrap();
        assert_eq!(f.points.len(), 1);
        assert_eq!(f.max_quant_time, f.min_quant_time);
    }

    #[test]
    fn validation_catches_mismatches() {
        let a = exp_profile("a", 2, 4, 5.0, -0.5, 1.0);
        let mut p = problem(vec![a.clone()], &[]);
        p.node_profile[0] = None;
        assert!(solve(&p, &PdConfig::default()).is_err());
        let mut p = problem(vec![a.clone()], &[]);
        p.profiles[0].unit_time_s = 1.0;
        let b = OpProfile { unit_time_s: 2.0, ..a.clone() };
        let mut q = problem(vec![a.clone(), b], &[(0, 1)]);
        q.profiles[1].unit_time_s = 2.0;
        assert!(solve(&q, &PdConfig::default()).unwrap_err().contains("unit_time"));
        let _ = p;
    }

    #[test]
    fn cost_model_kind_is_exposed() {
        let a = exp_profile("a", 2, 6, 5.0, -0.5, 1.0);
        assert!(matches!(a.model, CostModel::Exponential { .. }));
    }
}
