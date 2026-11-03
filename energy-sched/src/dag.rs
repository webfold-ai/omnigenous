//! Computation DAGs: activity-on-node (AON) as the caller writes it, activity-on-arc (AOA) as the solver needs it,
//! earliest/latest times and the critical DAG.
//!
//! Rust port, modified, of `lowtime/lowtime/graph_utils.py` (`aon_dag_to_aoa_dag`, `aoa_to_critical_dag`,
//! `get_critical_aoa_dag_total_time`; ml-energy/lowtime, Apache-2.0, commit adf48b6; see NOTICE). Perseus paper
//! Section 4.3, "Node- and Edge-Centric Computation DAGs" and "Removing Non-Critical Computations" (arXiv:2312.06902):
//! split every node in two joined by an arc that carries the computation, so that dependencies become nodes; the critical
//! DAG keeps only the arcs on a longest path.
//!
//! Differences: node ids are `2i` (left) and `2i + 1` (right) instead of BFS-relabelled integers; earliest/latest
//! times are the standard critical-path-method node times over a Kahn topological order (which is what the Python's
//! forward/backward passes compute, arc by arc); the checks are returned as `Result`.

use std::collections::VecDeque;
use std::ops::{Add, Sub};

/// Durations are `i64` quantised units in the solver and `f64` seconds when a plan is timed.
pub trait Dur: Copy + PartialOrd + Add<Output = Self> + Sub<Output = Self> {
    const ZERO: Self;
}
impl Dur for i64 {
    const ZERO: i64 = 0;
}
impl Dur for f64 {
    const ZERO: f64 = 0.0;
}

/// Activity-on-node DAG. A node is a computation (`real == true`) or a dummy (the source and the sink, which take no
/// time). Edges are dependencies: `(a, b)` means `b` starts after `a` finishes.
#[derive(Clone, Debug, PartialEq)]
pub struct AonDag {
    pub real: Vec<bool>,
    pub edges: Vec<(usize, usize)>,
    pub source: usize,
    pub sink: usize,
}

impl AonDag {
    /// Adds a dummy source joined to every node without a predecessor and a dummy sink joined from every node without a
    /// successor (lowtime's `add_source_node` / `add_sink_node`). `n_ops` real nodes are `0..n_ops`; the source is
    /// `n_ops` and the sink `n_ops + 1`.
    pub fn with_source_and_sink(n_ops: usize, deps: &[(usize, usize)]) -> Result<AonDag, String> {
        if n_ops == 0 {
            return Err("dag: no operations".into());
        }
        let mut has_pred = vec![false; n_ops];
        let mut has_succ = vec![false; n_ops];
        for &(a, b) in deps {
            if a >= n_ops || b >= n_ops {
                return Err(format!("dag: dependency ({a}, {b}) out of range for {n_ops} operations"));
            }
            has_succ[a] = true;
            has_pred[b] = true;
        }
        let (source, sink) = (n_ops, n_ops + 1);
        let mut edges: Vec<(usize, usize)> = deps.to_vec();
        for v in 0..n_ops {
            if !has_pred[v] {
                edges.push((source, v));
            }
            if !has_succ[v] {
                edges.push((v, sink));
            }
        }
        let mut real = vec![true; n_ops];
        real.push(false);
        real.push(false);
        let dag = AonDag { real, edges, source, sink };
        dag.validate()?;
        Ok(dag)
    }

    pub fn len(&self) -> usize {
        self.real.len()
    }

    pub fn is_empty(&self) -> bool {
        self.real.is_empty()
    }

    /// One source (in-degree 0), one sink (out-degree 0), acyclic, no duplicate edges, both dummies.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.real.len();
        if self.source >= n || self.sink >= n || self.source == self.sink {
            return Err("dag: source and sink must be two distinct nodes".into());
        }
        if self.real[self.source] || self.real[self.sink] {
            return Err("dag: source and sink must be dummy nodes".into());
        }
        let mut indeg = vec![0usize; n];
        let mut outdeg = vec![0usize; n];
        let mut seen = std::collections::BTreeSet::new();
        for &(a, b) in &self.edges {
            if a >= n || b >= n || a == b {
                return Err(format!("dag: bad edge ({a}, {b})"));
            }
            if !seen.insert((a, b)) {
                return Err(format!("dag: duplicate edge ({a}, {b})"));
            }
            outdeg[a] += 1;
            indeg[b] += 1;
        }
        let sources: Vec<usize> = (0..n).filter(|&v| indeg[v] == 0).collect();
        let sinks: Vec<usize> = (0..n).filter(|&v| outdeg[v] == 0).collect();
        if sources != [self.source] {
            return Err(format!("dag: expected the single source {}, found in-degree-0 nodes {sources:?}", self.source));
        }
        if sinks != [self.sink] {
            return Err(format!("dag: expected the single sink {}, found out-degree-0 nodes {sinks:?}", self.sink));
        }
        topo_order(n, &self.edges).map(|_| ()).ok_or_else(|| "dag: not acyclic".to_string())
    }

    /// Activity-on-arc form: node `i` becomes `2i -> 2i+1` carrying it; edge `(a, b)` becomes a dummy arc `2a+1 -> 2b`.
    pub fn to_aoa(&self) -> Result<Aoa, String> {
        self.validate()?;
        let mut arcs = Vec::with_capacity(self.real.len() + self.edges.len());
        for i in 0..self.real.len() {
            arcs.push(Arc { from: 2 * i, to: 2 * i + 1, op: Some(i) });
        }
        for &(a, b) in &self.edges {
            arcs.push(Arc { from: 2 * a + 1, to: 2 * b, op: None });
        }
        let aoa = Aoa { n_nodes: 2 * self.real.len(), arcs, source: 2 * self.source, sink: 2 * self.sink + 1, real: self.real.clone() };
        // lowtime's sanity checks: n nodes doubled, n_edges + n_nodes arcs, one piece, still a DAG.
        if aoa.n_nodes != 2 * self.real.len() || aoa.arcs.len() != self.edges.len() + self.real.len() {
            return Err("aoa: node or arc count wrong".into());
        }
        Ok(aoa)
    }
}

/// An arc of the activity-on-arc DAG: carries AON node `op` (a computation or a dummy node's zero duration), or `None`
/// for a pure dependency arc (zero duration).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arc {
    pub from: usize,
    pub to: usize,
    pub op: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Aoa {
    pub n_nodes: usize,
    pub arcs: Vec<Arc>,
    pub source: usize,
    pub sink: usize,
    /// Per AON node: is it a real computation (as opposed to a dummy).
    pub real: Vec<bool>,
}

/// Kahn's algorithm, smallest ready node first, so the order is deterministic. `None` if there is a cycle.
pub fn topo_order(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>> {
    let mut indeg = vec![0usize; n];
    let mut out: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(a, b) in edges {
        indeg[b] += 1;
        out[a].push(b);
    }
    let mut ready: std::collections::BTreeSet<usize> = (0..n).filter(|&v| indeg[v] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(&v) = ready.iter().next() {
        ready.remove(&v);
        order.push(v);
        for &w in &out[v] {
            indeg[w] -= 1;
            if indeg[w] == 0 {
                ready.insert(w);
            }
        }
    }
    (order.len() == n).then_some(order)
}

/// Critical-path-method times.
#[derive(Clone, Debug, PartialEq)]
pub struct Cpm<D> {
    /// Earliest time each AOA node can be reached.
    pub earliest: Vec<D>,
    /// Latest time each AOA node can be reached without lengthening the whole DAG.
    pub latest: Vec<D>,
    pub total: D,
}

impl Aoa {
    fn topo(&self) -> Vec<usize> {
        let e: Vec<(usize, usize)> = self.arcs.iter().map(|a| (a.from, a.to)).collect();
        topo_order(self.n_nodes, &e).expect("aoa is acyclic by construction")
    }

    /// Duration of every arc given a duration per AON node (`dur[i]` is read only for arcs that carry node `i`).
    pub fn arc_durations<D: Dur>(&self, node_dur: &[D]) -> Vec<D> {
        self.arcs.iter().map(|a| a.op.map_or(D::ZERO, |i| node_dur[i])).collect()
    }

    /// Earliest/latest node times for the given arc durations. This is the forward pass (`earliest_start`,
    /// `earliest_finish`) and backward pass (`latest_start`, `latest_finish`) of `aoa_to_critical_dag`.
    pub fn cpm<D: Dur>(&self, arc_dur: &[D]) -> Cpm<D> {
        let order = self.topo();
        let mut out: Vec<Vec<usize>> = vec![Vec::new(); self.n_nodes];
        let mut inn: Vec<Vec<usize>> = vec![Vec::new(); self.n_nodes];
        for (k, a) in self.arcs.iter().enumerate() {
            out[a.from].push(k);
            inn[a.to].push(k);
        }
        let mut earliest = vec![D::ZERO; self.n_nodes];
        for &v in &order {
            for &k in &inn[v] {
                let cand = earliest[self.arcs[k].from] + arc_dur[k];
                if cand > earliest[v] {
                    earliest[v] = cand;
                }
            }
        }
        let total = earliest[self.sink];
        let mut latest = vec![total; self.n_nodes];
        for &v in order.iter().rev() {
            for &k in &out[v] {
                let cand = latest[self.arcs[k].to] - arc_dur[k];
                if cand < latest[v] {
                    latest[v] = cand;
                }
            }
        }
        Cpm { earliest, latest, total }
    }

    /// Arcs with zero slack (`earliest_finish == latest_finish`): the critical DAG. `tol` is 0 for integer durations.
    pub fn critical_arcs<D: Dur>(&self, arc_dur: &[D], cpm: &Cpm<D>, tol: D) -> Vec<usize> {
        (0..self.arcs.len())
            .filter(|&k| {
                let a = &self.arcs[k];
                let slack = cpm.latest[a.to] - (cpm.earliest[a.from] + arc_dur[k]);
                slack <= tol && slack >= D::ZERO - tol
            })
            .collect()
    }

    /// Length of the longest path for the given AON node durations.
    pub fn total_time<D: Dur>(&self, node_dur: &[D]) -> D {
        self.cpm(&self.arc_durations(node_dur)).total
    }

    /// Connected-from-source check used by tests: every node reachable from the source along arcs.
    pub fn all_reachable_from_source(&self) -> bool {
        let mut seen = vec![false; self.n_nodes];
        let mut q = VecDeque::from([self.source]);
        seen[self.source] = true;
        while let Some(u) = q.pop_front() {
            for a in self.arcs.iter().filter(|a| a.from == u) {
                if !seen[a.to] {
                    seen[a.to] = true;
                    q.push_back(a.to);
                }
            }
        }
        seen.iter().all(|&b| b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diamond() -> AonDag {
        // 0 -> 1 -> 3, 0 -> 2 -> 3 with node durations 2, 5, 1, 3.
        AonDag::with_source_and_sink(4, &[(0, 1), (0, 2), (1, 3), (2, 3)]).unwrap()
    }

    #[test]
    fn source_and_sink_are_added_to_roots_and_leaves() {
        let d = diamond();
        assert_eq!((d.source, d.sink), (4, 5));
        assert!(d.edges.contains(&(4, 0)) && d.edges.contains(&(3, 5)));
        assert_eq!(d.edges.len(), 6);
    }

    #[test]
    fn aoa_has_double_the_nodes_and_edges_plus_nodes_arcs() {
        let d = diamond();
        let a = d.to_aoa().unwrap();
        assert_eq!(a.n_nodes, 2 * d.len());
        assert_eq!(a.arcs.len(), d.edges.len() + d.len());
        assert!(a.all_reachable_from_source());
    }

    #[test]
    fn longest_path_and_critical_arcs_of_the_diamond() {
        let d = diamond();
        let a = d.to_aoa().unwrap();
        let dur: Vec<i64> = vec![2, 5, 1, 3, 0, 0];
        assert_eq!(a.total_time(&dur), 10);
        let ad = a.arc_durations(&dur);
        let cpm = a.cpm(&ad);
        let crit: Vec<usize> = a.critical_arcs(&ad, &cpm, 0).into_iter().filter_map(|k| a.arcs[k].op).collect();
        // Nodes 0, 1, 3 and both dummies are critical; node 2 (duration 1 against 5) has slack 4.
        assert!(crit.contains(&0) && crit.contains(&1) && crit.contains(&3));
        assert!(!crit.contains(&2));
    }

    #[test]
    fn two_equal_parallel_paths_are_both_critical() {
        let d = diamond();
        let a = d.to_aoa().unwrap();
        let dur: Vec<i64> = vec![2, 5, 5, 3, 0, 0];
        let ad = a.arc_durations(&dur);
        let cpm = a.cpm(&ad);
        let crit: Vec<usize> = a.critical_arcs(&ad, &cpm, 0).into_iter().filter_map(|k| a.arcs[k].op).collect();
        assert!(crit.contains(&1) && crit.contains(&2));
    }

    #[test]
    fn rejects_cycles_dangling_and_duplicate_structure() {
        assert!(AonDag::with_source_and_sink(0, &[]).is_err());
        assert!(AonDag::with_source_and_sink(2, &[(0, 1), (1, 0)]).is_err());
        assert!(AonDag::with_source_and_sink(2, &[(0, 5)]).is_err());
        assert!(AonDag::with_source_and_sink(2, &[(0, 1), (0, 1)]).is_err());
        assert!(topo_order(2, &[(0, 1), (1, 0)]).is_none());
        let mut d = diamond();
        d.source = d.sink;
        assert!(d.validate().is_err());
    }

    #[test]
    fn f64_durations_work_too() {
        let a = diamond().to_aoa().unwrap();
        assert_eq!(a.total_time(&[2.0, 5.0, 1.0, 3.0, 0.0, 0.0]), 10.0);
    }
}
