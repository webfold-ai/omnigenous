//! The optimizer: pick one candidate per task so that total cost, or total time, is minimal.
//!
//! Adapted from SkyPilot (Apache-2.0) `sky/optimizer.py` (`_optimize_by_dp` line 428, `_optimize_by_ilp` line 489,
//! `_compute_total_cost`, `_compute_total_time`), commit f73b735cb1c062f2d95531d9327803362a5ca084 (2026-10-23). Rust
//! port, modified: the general-DAG ILP (pulp + CBC) is replaced by an EXACT branch and bound written here and tested
//! against exhaustive search; the chain DP is the same recurrence.
//!
//! Model (the docstring of `_optimize_by_ilp`). `c[v]` is the chosen candidate of task `v`, `k[v][c]` its cost (all
//! nodes) or time, `F[u][v][a][b]` the egress cost or time of moving `u`'s output from candidate `a` to candidate `b`:
//!
//! * cost:  minimize  sum_v k[v][c_v] + sum_{(u,v) in E} F[u][v][c_u][c_v] (+ input egress into source tasks);
//! * time:  minimize  finish[sink] with  finish[v] = k[v][c_v] + max(0, max_{u->v} finish[u] + F[u][v][c_u][c_v]).
//!
//! A task with no predecessor reads its `inputs` (SkyPilot's dummy source); the plan ends at the latest finish (the
//! dummy sink). Egress weights are never negative, which makes the bounds below admissible:
//!
//! * cost: `partial + sum of the cheapest remaining node costs` can only under-estimate the completion;
//! * time: `max over placed v of (finish[v] + longest chain of cheapest times below v)`, and the longest cheapest-time
//!   chain through the whole graph, can only under-estimate the makespan.
//!
//! Ties: a candidate order by (weight, index) and a strict-improvement test make every solver deterministic. Solvers
//! may return different plans of equal value; they never return different values (see the tests).
//!
//! An egress edge whose cost is unknown (the source cloud has no schedule) enters the search as 0 and is REPORTED on
//! the plan (`unknown_egress`), so the total is a lower bound there, never a silent zero.

use crate::candidates::Candidate;
use crate::dag::Dag;
use crate::egress::EgressTable;
use cost_estimate::{Minor, Res};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objective {
    Cost,
    Time,
}

impl Objective {
    pub fn name(self) -> &'static str {
        match self {
            Objective::Cost => "cost",
            Objective::Time => "time",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    /// The dynamic program, valid on chains.
    ChainDp,
    /// Exact depth-first branch and bound, valid on any DAG.
    BranchAndBound,
    /// Every combination, the reference the other two are tested against.
    Exhaustive,
}

impl Solver {
    pub fn name(self) -> &'static str {
        match self {
            Solver::ChainDp => "chain-dp",
            Solver::BranchAndBound => "branch-and-bound",
            Solver::Exhaustive => "exhaustive",
        }
    }
}

/// Weights of an edge `u -> v`, indexed `[candidate of u][candidate of v]`.
#[derive(Clone, Debug)]
pub struct Edge {
    pub u: usize,
    pub v: usize,
    pub cost: Vec<Vec<i128>>,
    pub time: Vec<Vec<f64>>,
    pub known: Vec<Vec<bool>>,
}

/// The optimisation problem: node and edge weights, detached from where they came from.
#[derive(Clone, Debug)]
pub struct Problem {
    pub n: usize,
    pub topo: Vec<usize>,
    pub chain: bool,
    pub exec_cost: Vec<Vec<i128>>,
    pub exec_time: Vec<Vec<f64>>,
    pub edges: Vec<Edge>,
    /// Input egress into each task `[task][candidate]`; zeros for tasks that have predecessors.
    pub src_cost: Vec<Vec<i128>>,
    pub src_time: Vec<Vec<f64>>,
    pub src_known: Vec<Vec<bool>>,
}

impl Problem {
    /// Weights from candidates and the egress table. `cands[i]` are the candidates of task `i` (non-empty).
    pub fn build(dag: &Dag, cands: &[Vec<Candidate>], egress: &EgressTable) -> Res<Problem> {
        let n = dag.tasks().len();
        if cands.len() != n {
            return Err(format!("optimizer: {} candidate lists for {n} tasks", cands.len()));
        }
        if let Some(i) = cands.iter().position(Vec::is_empty) {
            return Err(format!("optimizer: task '{}' has no candidate", dag.tasks()[i].name));
        }
        let exec_cost = cands.iter().map(|c| c.iter().map(|x| x.cost.minor()).collect()).collect();
        let exec_time = cands.iter().map(|c| c.iter().map(|x| x.time_s).collect()).collect();
        let mut src_cost: Vec<Vec<i128>> = cands.iter().map(|c| vec![0; c.len()]).collect();
        let mut src_time: Vec<Vec<f64>> = cands.iter().map(|c| vec![0.0; c.len()]).collect();
        let mut src_known: Vec<Vec<bool>> = cands.iter().map(|c| vec![true; c.len()]).collect();
        for v in 0..n {
            if !dag.preds(v).is_empty() {
                continue;
            }
            if let Some(d) = &dag.tasks()[v].inputs {
                for (a, c) in cands[v].iter().enumerate() {
                    let cost = egress.cost(&d.provider, &c.provider, d.size_gb);
                    src_cost[v][a] = cost.map_or(0, Minor::minor);
                    src_known[v][a] = cost.is_some();
                    src_time[v][a] = egress.time_s(&d.provider, &c.provider, d.size_gb);
                }
            }
        }
        let edges = dag
            .edges()
            .iter()
            .map(|&(u, v)| {
                let gb = dag.tasks()[u].outputs.as_ref().map_or(0.0, |d| d.size_gb);
                let (mut cost, mut time, mut known) = (vec![], vec![], vec![]);
                for a in &cands[u] {
                    let (mut cr, mut tr, mut kr) = (vec![], vec![], vec![]);
                    for b in &cands[v] {
                        let c = egress.cost(&a.provider, &b.provider, gb);
                        cr.push(c.map_or(0, Minor::minor));
                        kr.push(c.is_some());
                        tr.push(egress.time_s(&a.provider, &b.provider, gb));
                    }
                    cost.push(cr);
                    time.push(tr);
                    known.push(kr);
                }
                Edge { u, v, cost, time, known }
            })
            .collect();
        Ok(Problem {
            n,
            topo: dag.topo_order().to_vec(),
            chain: dag.is_chain(),
            exec_cost,
            exec_time,
            edges,
            src_cost,
            src_time,
            src_known,
        })
    }

    fn k(&self, obj: Objective, v: usize, a: usize) -> f64 {
        match obj {
            Objective::Cost => self.exec_cost[v][a] as f64,
            Objective::Time => self.exec_time[v][a],
        }
    }

    fn src(&self, obj: Objective, v: usize, a: usize) -> f64 {
        match obj {
            Objective::Cost => self.src_cost[v][a] as f64,
            Objective::Time => self.src_time[v][a],
        }
    }

    fn f(&self, obj: Objective, e: &Edge, a: usize, b: usize) -> f64 {
        match obj {
            Objective::Cost => e.cost[a][b] as f64,
            Objective::Time => e.time[a][b],
        }
    }

    fn in_edges(&self, v: usize) -> impl Iterator<Item = &Edge> {
        self.edges.iter().filter(move |e| e.v == v)
    }

    /// The objective value of a complete assignment (`choice[task]`), by the model above.
    pub fn value(&self, obj: Objective, choice: &[usize]) -> f64 {
        match obj {
            Objective::Cost => {
                let nodes: f64 = (0..self.n).map(|v| self.k(obj, v, choice[v]) + self.src(obj, v, choice[v])).sum();
                nodes + self.edges.iter().map(|e| self.f(obj, e, choice[e.u], choice[e.v])).sum::<f64>()
            }
            Objective::Time => {
                let mut finish = vec![0.0_f64; self.n];
                for &v in &self.topo {
                    let ready = self
                        .in_edges(v)
                        .map(|e| finish[e.u] + self.f(obj, e, choice[e.u], choice[v]))
                        .fold(self.src(obj, v, choice[v]), f64::max);
                    finish[v] = self.k(obj, v, choice[v]) + ready;
                }
                finish.into_iter().fold(0.0, f64::max)
            }
        }
    }

    /// Exact totals of an assignment: money in integers, time by the finish-time recurrence, and the egress transfers
    /// whose cost was unknown (`(None, task)` = the task's inputs).
    pub fn totals(&self, choice: &[usize]) -> (Minor, f64, Vec<(Option<usize>, usize)>) {
        let mut cost: i128 = 0;
        let mut unknown = vec![];
        for (v, &a) in choice.iter().enumerate() {
            cost += self.exec_cost[v][a] + self.src_cost[v][a];
            if !self.src_known[v][a] {
                unknown.push((None, v));
            }
        }
        for e in &self.edges {
            cost += e.cost[choice[e.u]][choice[e.v]];
            if !e.known[choice[e.u]][choice[e.v]] {
                unknown.push((Some(e.u), e.v));
            }
        }
        (Minor::new(cost), self.value(Objective::Time, choice), unknown)
    }
}

#[derive(Clone, Debug)]
pub struct Plan {
    /// Chosen candidate index per task.
    pub choice: Vec<usize>,
    pub objective: Objective,
    pub value: f64,
    pub cost: Minor,
    pub time_s: f64,
    pub solver: Solver,
    pub unknown_egress: Vec<(Option<usize>, usize)>,
}

fn finish(p: &Problem, obj: Objective, solver: Solver, choice: Vec<usize>) -> Plan {
    let (cost, time_s, unknown_egress) = p.totals(&choice);
    Plan { value: p.value(obj, &choice), choice, objective: obj, cost, time_s, solver, unknown_egress }
}

/// The chain recurrence of `_optimize_by_dp`:
/// `best[v][a] = k[v][a] + min_b (best[prev][b] + F[prev][v][b][a])`. On a chain the time objective is also a sum.
pub fn solve_chain_dp(p: &Problem, obj: Objective) -> Res<Plan> {
    if !p.chain {
        return Err("chain-dp: the DAG is not a chain".into());
    }
    let mut best: Vec<Vec<f64>> = vec![vec![]; p.n];
    let mut back: Vec<Vec<usize>> = vec![vec![]; p.n];
    for (i, &v) in p.topo.iter().enumerate() {
        let m = p.exec_cost[v].len();
        if i == 0 {
            best[v] = (0..m).map(|a| p.k(obj, v, a) + p.src(obj, v, a)).collect();
            back[v] = vec![0; m];
            continue;
        }
        let prev = p.topo[i - 1];
        let e = p.in_edges(v).next().ok_or("chain-dp: a link is missing")?;
        for a in 0..m {
            let (mut arg, mut val) = (0, f64::INFINITY);
            for (b, &prior) in best[prev].iter().enumerate() {
                let x = prior + p.f(obj, e, b, a);
                if x < val {
                    (arg, val) = (b, x);
                }
            }
            best[v].push(p.k(obj, v, a) + val);
            back[v].push(arg);
        }
    }
    let last = *p.topo.last().ok_or("chain-dp: no tasks")?;
    let (mut a, _) = best[last].iter().enumerate().fold((0, f64::INFINITY), |acc, (i, &x)| if x < acc.1 { (i, x) } else { acc });
    let mut choice = vec![0; p.n];
    for &v in p.topo.iter().rev() {
        choice[v] = a;
        a = back[v][a];
    }
    Ok(finish(p, obj, Solver::ChainDp, choice))
}

struct Search<'a> {
    p: &'a Problem,
    obj: Objective,
    /// Candidate indices of each task, best local weight first.
    order: Vec<Vec<usize>>,
    /// cost: sum of the cheapest remaining local weights from topo position i on. time: unused.
    suffix_min: Vec<f64>,
    /// time: longest chain of cheapest times strictly below each task.
    tail: Vec<f64>,
    /// time: longest chain of cheapest times in the whole graph.
    lb0: f64,
    choice: Vec<usize>,
    finish: Vec<f64>,
    best: f64,
    best_choice: Vec<usize>,
}

impl Search<'_> {
    fn new(p: &Problem, obj: Objective) -> Search<'_> {
        let local = |v: usize, a: usize| p.k(obj, v, a) + p.src(obj, v, a);
        let order: Vec<Vec<usize>> = (0..p.n)
            .map(|v| {
                let mut o: Vec<usize> = (0..p.exec_cost[v].len()).collect();
                o.sort_by(|&a, &b| local(v, a).total_cmp(&local(v, b)).then(a.cmp(&b)));
                o
            })
            .collect();
        let min_local = |v: usize| local(v, order[v][0]);
        let mut suffix_min = vec![0.0; p.n + 1];
        for i in (0..p.n).rev() {
            suffix_min[i] = suffix_min[i + 1] + min_local(p.topo[i]);
        }
        let mut tail = vec![0.0_f64; p.n];
        for &u in p.topo.iter().rev() {
            tail[u] = p.edges.iter().filter(|e| e.u == u).map(|e| min_local(e.v) + tail[e.v]).fold(0.0, f64::max);
        }
        let mut lbf = vec![0.0_f64; p.n];
        for &v in &p.topo {
            lbf[v] = min_local(v) + p.in_edges(v).map(|e| lbf[e.u]).fold(0.0, f64::max);
        }
        let lb0 = lbf.into_iter().fold(0.0, f64::max);
        Search {
            p,
            obj,
            order,
            suffix_min,
            tail,
            lb0,
            choice: vec![0; p.n],
            finish: vec![0.0; p.n],
            best: f64::INFINITY,
            best_choice: vec![0; p.n],
        }
    }

    /// `acc`: cost = partial sum so far; time = max over placed tasks of finish + tail.
    fn dfs(&mut self, i: usize, acc: f64) {
        if i == self.p.n {
            if acc < self.best {
                self.best = acc;
                self.best_choice.clone_from(&self.choice);
            }
            return;
        }
        let v = self.p.topo[i];
        for oi in 0..self.order[v].len() {
            let a = self.order[v][oi];
            let (next_acc, fin) = match self.obj {
                Objective::Cost => {
                    let w = self.p.k(self.obj, v, a)
                        + self.p.src(self.obj, v, a)
                        + self.p.in_edges(v).map(|e| self.p.f(self.obj, e, self.choice[e.u], a)).sum::<f64>();
                    (acc + w, 0.0)
                }
                Objective::Time => {
                    let ready = self
                        .p
                        .in_edges(v)
                        .map(|e| self.finish[e.u] + self.p.f(self.obj, e, self.choice[e.u], a))
                        .fold(self.p.src(self.obj, v, a), f64::max);
                    let f = self.p.k(self.obj, v, a) + ready;
                    (acc.max(f + self.tail[v]), f)
                }
            };
            let bound = match self.obj {
                Objective::Cost => next_acc + self.suffix_min[i + 1],
                Objective::Time => next_acc.max(self.lb0),
            };
            if bound >= self.best {
                continue;
            }
            self.choice[v] = a;
            self.finish[v] = fin;
            self.dfs(i + 1, next_acc);
        }
    }
}

/// Exact search on any DAG: depth-first in topological order, candidates tried best-local-weight first, pruned by the
/// admissible bounds in the module docs.
pub fn solve_branch_and_bound(p: &Problem, obj: Objective) -> Res<Plan> {
    let mut s = Search::new(p, obj);
    s.dfs(0, 0.0);
    if !s.best.is_finite() {
        return Err("branch-and-bound: no assignment found".into());
    }
    Ok(finish(p, obj, Solver::BranchAndBound, s.best_choice))
}

/// The largest product of candidate counts [`solve_exhaustive`] will enumerate.
pub const EXHAUSTIVE_LIMIT: u128 = 5_000_000;

/// Every combination, in lexicographic order of candidate indices; the first minimum wins.
pub fn solve_exhaustive(p: &Problem, obj: Objective) -> Res<Plan> {
    let total = p.exec_cost.iter().fold(1u128, |acc, c| acc.saturating_mul(c.len() as u128));
    if total > EXHAUSTIVE_LIMIT {
        return Err(format!("exhaustive: {total} combinations exceed the limit of {EXHAUSTIVE_LIMIT}"));
    }
    let mut choice = vec![0usize; p.n];
    let (mut best, mut best_choice) = (f64::INFINITY, choice.clone());
    loop {
        let v = p.value(obj, &choice);
        if v < best {
            (best, best_choice) = (v, choice.clone());
        }
        // Odometer, last task fastest.
        let mut i = p.n;
        loop {
            if i == 0 {
                return Ok(finish(p, obj, Solver::Exhaustive, best_choice));
            }
            i -= 1;
            choice[i] += 1;
            if choice[i] < p.exec_cost[i].len() {
                break;
            }
            choice[i] = 0;
        }
    }
}

/// SkyPilot's dispatch: the DP on a chain, the general solver otherwise.
pub fn optimize(p: &Problem, obj: Objective) -> Res<Plan> {
    if p.chain {
        solve_chain_dp(p, obj)
    } else {
        solve_branch_and_bound(p, obj)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// A random problem on a random DAG (edges only from lower to higher index, so it is acyclic) with `k` candidates.
    fn random_problem(rng: &mut Lcg, n: usize, max_cands: u64, chain: bool) -> Problem {
        let m: Vec<usize> = (0..n).map(|_| 1 + rng.below(max_cands) as usize).collect();
        let mut edges_uv: Vec<(usize, usize)> = vec![];
        for v in 1..n {
            if chain {
                edges_uv.push((v - 1, v));
                continue;
            }
            for u in 0..v {
                if rng.below(3) == 0 {
                    edges_uv.push((u, v));
                }
            }
        }
        let exec_cost: Vec<Vec<i128>> = m.iter().map(|&k| (0..k).map(|_| 1 + rng.below(500) as i128).collect()).collect();
        let exec_time: Vec<Vec<f64>> = m.iter().map(|&k| (0..k).map(|_| 1.0 + rng.below(300) as f64).collect()).collect();
        let edges = edges_uv
            .iter()
            .map(|&(u, v)| {
                let cost: Vec<Vec<i128>> = (0..m[u]).map(|_| (0..m[v]).map(|_| rng.below(200) as i128).collect()).collect();
                let time = (0..m[u]).map(|_| (0..m[v]).map(|_| rng.below(100) as f64).collect()).collect();
                let known = (0..m[u]).map(|_| vec![true; m[v]]).collect();
                Edge { u, v, cost, time, known }
            })
            .collect();
        let src_cost = m.iter().map(|&k| (0..k).map(|_| rng.below(50) as i128).collect()).collect();
        let src_time = m.iter().map(|&k| (0..k).map(|_| rng.below(30) as f64).collect()).collect();
        let src_known = m.iter().map(|&k| vec![true; k]).collect();
        // Sources only read inputs; the generator's src weights on non-sources are zeroed to match `build`.
        let (mut sc, mut st): (Vec<Vec<i128>>, Vec<Vec<f64>>) = (src_cost, src_time);
        for v in 0..n {
            if edges_uv.iter().any(|e| e.1 == v) {
                sc[v] = vec![0; m[v]];
                st[v] = vec![0.0; m[v]];
            }
        }
        // Kahn on index order is the identity here.
        Problem { n, topo: (0..n).collect(), chain, exec_cost, exec_time, edges, src_cost: sc, src_time: st, src_known }
    }

    #[test]
    fn branch_and_bound_matches_exhaustive_search_on_random_dags() {
        let mut rng = Lcg(0xC0FFEE);
        let mut checked = 0;
        for round in 0..400 {
            let n = 1 + (round % 7);
            let p = random_problem(&mut rng, n, 5, false);
            for obj in [Objective::Cost, Objective::Time] {
                let bb = solve_branch_and_bound(&p, obj).unwrap();
                let ex = solve_exhaustive(&p, obj).unwrap();
                assert!(
                    (bb.value - ex.value).abs() <= 1e-9 * ex.value.max(1.0),
                    "round {round} {obj:?}: bb {} vs exhaustive {}",
                    bb.value,
                    ex.value
                );
                // And the plan it returns really achieves the value it claims.
                assert!((p.value(obj, &bb.choice) - bb.value).abs() < 1e-9);
                checked += 1;
            }
        }
        assert_eq!(checked, 800);
    }

    #[test]
    fn chain_dp_matches_exhaustive_search_and_branch_and_bound_on_chains() {
        let mut rng = Lcg(0xBADC0DE);
        for round in 0..300 {
            let p = random_problem(&mut rng, 1 + (round % 7), 6, true);
            for obj in [Objective::Cost, Objective::Time] {
                let dp = solve_chain_dp(&p, obj).unwrap();
                let ex = solve_exhaustive(&p, obj).unwrap();
                let bb = solve_branch_and_bound(&p, obj).unwrap();
                assert!((dp.value - ex.value).abs() <= 1e-9 * ex.value.max(1.0), "round {round} {obj:?}: dp {} vs {}", dp.value, ex.value);
                assert!((bb.value - ex.value).abs() <= 1e-9 * ex.value.max(1.0));
            }
        }
    }

    #[test]
    fn the_cost_value_is_exact_in_integers_and_the_time_value_is_the_makespan() {
        let mut rng = Lcg(7);
        let p = random_problem(&mut rng, 5, 4, false);
        let plan = optimize(&p, Objective::Cost).unwrap();
        assert_eq!(plan.cost.minor() as f64, plan.value, "the f64 search value is an exact integer sum");
        let t = optimize(&p, Objective::Time).unwrap();
        assert_eq!(t.time_s, t.value);
        assert!(t.time_s <= plan.time_s + 1e-9, "the time-optimal plan is no slower than the cost-optimal one");
        assert!(plan.cost <= t.cost, "and the cost-optimal plan is no dearer");
    }

    #[test]
    fn dp_refuses_a_non_chain_and_exhaustive_refuses_a_huge_space() {
        let mut rng = Lcg(3);
        let mut p = random_problem(&mut rng, 4, 3, false);
        p.chain = false;
        assert!(solve_chain_dp(&p, Objective::Cost).is_err());
        let big = Problem {
            n: 20,
            topo: (0..20).collect(),
            chain: false,
            exec_cost: vec![vec![1; 4]; 20],
            exec_time: vec![vec![1.0; 4]; 20],
            edges: vec![],
            src_cost: vec![vec![0; 4]; 20],
            src_time: vec![vec![0.0; 4]; 20],
            src_known: vec![vec![true; 4]; 20],
        };
        assert!(solve_exhaustive(&big, Objective::Cost).unwrap_err().contains("exceed the limit"));
        // Independent tasks decouple: branch and bound still solves it instantly.
        assert_eq!(solve_branch_and_bound(&big, Objective::Cost).unwrap().value, 20.0);
    }

    #[test]
    fn egress_can_make_the_locally_cheapest_choice_wrong() {
        // Two tasks. a: candidate 0 costs 10 (cloud X), candidate 1 costs 14 (cloud Y). b: candidate 0 costs 10 (cloud X),
        // 1 costs 11 (cloud Y). Moving a's output X->Y costs 20, Y->X costs 20. Independently cheapest: a0, b0 = 20,
        // no egress. Make b cheaper only on Y: b0 = 30 (X), b1 = 11 (Y): a0+b1 = 10+11+20 = 41, a1+b1 = 14+11 = 25.
        let edge = Edge {
            u: 0,
            v: 1,
            cost: vec![vec![0, 20], vec![20, 0]],
            time: vec![vec![0.0, 0.0], vec![0.0, 0.0]],
            known: vec![vec![true; 2]; 2],
        };
        let p = Problem {
            n: 2,
            topo: vec![0, 1],
            chain: true,
            exec_cost: vec![vec![10, 14], vec![30, 11]],
            exec_time: vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            edges: vec![edge],
            src_cost: vec![vec![0, 0], vec![0, 0]],
            src_time: vec![vec![0.0, 0.0], vec![0.0, 0.0]],
            src_known: vec![vec![true; 2]; 2],
        };
        for plan in [
            solve_chain_dp(&p, Objective::Cost).unwrap(),
            solve_branch_and_bound(&p, Objective::Cost).unwrap(),
            solve_exhaustive(&p, Objective::Cost).unwrap(),
        ] {
            assert_eq!(plan.choice, vec![1, 1], "{:?}", plan.solver);
            assert_eq!(plan.cost, Minor::new(25));
        }
    }

    #[test]
    fn time_objective_is_a_makespan_with_parallel_branches() {
        // a and b run in parallel into c. Times: a 100, b 40, c 10; no egress. Makespan = max(100, 40) + 10 = 110.
        let e = |u, v| Edge { u, v, cost: vec![vec![0]], time: vec![vec![0.0]], known: vec![vec![true]] };
        let p = Problem {
            n: 3,
            topo: vec![0, 1, 2],
            chain: false,
            exec_cost: vec![vec![1], vec![1], vec![1]],
            exec_time: vec![vec![100.0], vec![40.0], vec![10.0]],
            edges: vec![e(0, 2), e(1, 2)],
            src_cost: vec![vec![0]; 3],
            src_time: vec![vec![0.0]; 3],
            src_known: vec![vec![true]; 3],
        };
        let t = optimize(&p, Objective::Time).unwrap();
        assert_eq!(t.value, 110.0);
        assert_eq!(optimize(&p, Objective::Cost).unwrap().value, 3.0, "cost adds, time overlaps");
    }

    #[test]
    fn mutating_the_bound_breaks_exactness_negative_control() {
        // The cost bound is admissible only because egress is >= 0. A search that over-prunes (adding the cheapest
        // remaining local weight TWICE) must disagree with exhaustive search on some instance; if it never did, the
        // random instances would not be exercising the bound at all.
        let mut rng = Lcg(0xFEED);
        let mut differs = 0;
        for round in 0..200 {
            let p = random_problem(&mut rng, 2 + (round % 5), 4, false);
            let ex = solve_exhaustive(&p, Objective::Cost).unwrap().value;
            let mut s = Search::new(&p, Objective::Cost);
            for x in &mut s.suffix_min {
                *x *= 2.0;
            }
            s.dfs(0, 0.0);
            if s.best.is_finite() && s.best > ex + 1e-9 {
                differs += 1;
            }
        }
        assert!(differs > 0, "the mutated bound never changed an answer: the test instances do not exercise pruning");
    }
}
