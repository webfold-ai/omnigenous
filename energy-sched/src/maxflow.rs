//! Maximum flow (Edmonds-Karp) and the minimum cut of a network whose edges carry lower and upper flow bounds.
//!
//! Rust port, modified, of `lowtime/src/phillips_dessouky.rs::find_min_cut` and `lowtime/lowtime/solver.py::find_min_cut`
//! (ml-energy/lowtime, Apache-2.0, commit adf48b6; see NOTICE), which implement Algorithm 3 ("Maximum Flow with Lower
//! Bounds") of the Perseus paper, Appendix E.2 (arXiv:2312.06902). Differences: written from scratch over index arrays
//! (no `pathfinding` crate, no hash maps, so the result never depends on hash order); capacities may be a true
//! `f64::INFINITY`, and a flow that is unbounded is reported as [`FlowError::Unbounded`] instead of being cut off at a
//! finite stand-in; Edmonds-Karp is the same algorithm the paper names (Section 4.4, O(V E^2)).
//!
//! The Max-Flow Min-Cut theorem holds with non-zero lower bounds (Ford and Fulkerson, cited by the paper at E.2): the
//! value of a maximum feasible flow equals the minimum, over s-t cuts (S, T), of
//! `sum(ub of S->T edges) - sum(lb of T->S edges)`. [`min_cut_with_bounds`] returns such a cut and that value; the tests
//! check both against a brute force over every cut of small random networks.

/// An unbounded flow: there is an augmenting path of infinite residual capacity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlowError {
    Unbounded,
}

/// Why no minimum cut came back.
#[derive(Clone, Debug, PartialEq)]
pub enum CutError {
    /// The lower bounds cannot all be met (Algorithm 3, line 9: the flow on G' does not saturate).
    Infeasible(String),
    /// A path of infinite capacity joins source and sink: the flow, and the cut's cost, is unbounded.
    Unbounded,
    /// The network is malformed (index out of range, `lb > ub`, NaN, `s == t`).
    Invalid(String),
}

impl std::fmt::Display for CutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CutError::Infeasible(m) => write!(f, "infeasible lower bounds: {m}"),
            CutError::Unbounded => write!(f, "unbounded flow"),
            CutError::Invalid(m) => write!(f, "invalid network: {m}"),
        }
    }
}

/// A residual network. Edge `2k` is the forward arc, `2k + 1` its reverse.
#[derive(Clone, Debug)]
pub struct FlowNet {
    adj: Vec<Vec<usize>>,
    to: Vec<usize>,
    cap: Vec<f64>,
    init: Vec<f64>,
    eps: f64,
}

impl FlowNet {
    /// `eps`: residual capacities at or below it count as saturated (0.0 for exact arithmetic).
    pub fn new(n: usize, eps: f64) -> FlowNet {
        FlowNet { adj: vec![Vec::new(); n], to: Vec::new(), cap: Vec::new(), init: Vec::new(), eps }
    }

    pub fn len(&self) -> usize {
        self.adj.len()
    }

    pub fn is_empty(&self) -> bool {
        self.adj.is_empty()
    }

    /// Adds `u -> v` with capacity `cap`; returns the edge id to read the flow back with [`FlowNet::flow_on`].
    pub fn add_edge(&mut self, u: usize, v: usize, cap: f64) -> usize {
        self.add_edge_with_reverse(u, v, cap, 0.0)
    }

    /// As [`FlowNet::add_edge`] with an initial residual capacity on the reverse arc (flow that may be cancelled).
    pub fn add_edge_with_reverse(&mut self, u: usize, v: usize, cap: f64, rev_cap: f64) -> usize {
        let id = self.to.len();
        self.to.push(v);
        self.cap.push(cap);
        self.init.push(cap);
        self.adj[u].push(id);
        self.to.push(u);
        self.cap.push(rev_cap);
        self.init.push(rev_cap);
        self.adj[v].push(id + 1);
        id
    }

    /// Net flow pushed along forward edge `id` since it was added.
    pub fn flow_on(&self, id: usize) -> f64 {
        self.cap[id + 1] - self.init[id + 1]
    }

    /// Residual capacity of edge or reverse arc `id`.
    pub fn residual(&self, id: usize) -> f64 {
        self.cap[id]
    }

    /// Edmonds-Karp: repeatedly augments along a shortest (fewest edges) residual path.
    pub fn max_flow(&mut self, s: usize, t: usize) -> Result<f64, FlowError> {
        let n = self.adj.len();
        let mut total = 0.0;
        loop {
            let mut parent: Vec<Option<usize>> = vec![None; n];
            let mut seen = vec![false; n];
            let mut queue = std::collections::VecDeque::new();
            seen[s] = true;
            queue.push_back(s);
            'bfs: while let Some(u) = queue.pop_front() {
                for &e in &self.adj[u] {
                    let v = self.to[e];
                    if !seen[v] && self.cap[e] > self.eps {
                        seen[v] = true;
                        parent[v] = Some(e);
                        if v == t {
                            break 'bfs;
                        }
                        queue.push_back(v);
                    }
                }
            }
            if !seen[t] {
                return Ok(total);
            }
            let mut bottleneck = f64::INFINITY;
            let mut v = t;
            while v != s {
                let e = parent[v].expect("path");
                bottleneck = bottleneck.min(self.cap[e]);
                v = self.to[e ^ 1];
            }
            if !bottleneck.is_finite() {
                return Err(FlowError::Unbounded);
            }
            let mut v = t;
            while v != s {
                let e = parent[v].expect("path");
                self.cap[e] -= bottleneck;
                self.cap[e ^ 1] += bottleneck;
                v = self.to[e ^ 1];
            }
            total += bottleneck;
        }
    }

    /// Nodes reachable from `s` through edges with residual capacity above `eps`: the source side of a minimum cut once
    /// the flow is maximal.
    pub fn reachable(&self, s: usize) -> Vec<bool> {
        let mut seen = vec![false; self.adj.len()];
        let mut stack = vec![s];
        seen[s] = true;
        while let Some(u) = stack.pop() {
            for &e in &self.adj[u] {
                let v = self.to[e];
                if !seen[v] && self.cap[e] > self.eps {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
        seen
    }
}

/// Plain minimum s-t cut: value and the source side. Capacities are upper bounds, lower bounds are zero.
pub fn min_cut(n: usize, edges: &[(usize, usize, f64)], s: usize, t: usize, eps: f64) -> Result<(f64, Vec<bool>), FlowError> {
    let mut net = FlowNet::new(n, eps);
    for &(u, v, c) in edges {
        net.add_edge(u, v, c);
    }
    let value = net.max_flow(s, t)?;
    Ok((value, net.reachable(s)))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundedEdge {
    pub from: usize,
    pub to: usize,
    pub lb: f64,
    pub ub: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BoundedCut {
    /// `true` for nodes on the source side S. The source is always in S and the sink never is.
    pub source_side: Vec<bool>,
    /// A maximum feasible flow, one entry per input edge (lower bound included).
    pub flow: Vec<f64>,
    /// Value of that flow, which is the capacity of the cut.
    pub value: f64,
}

impl BoundedCut {
    /// `sum(ub of S->T) - sum(lb of T->S)` for this cut: the quantity the Max-Flow Min-Cut theorem equates to `value`.
    pub fn capacity(&self, edges: &[BoundedEdge]) -> f64 {
        cut_capacity(edges, &self.source_side)
    }
}

/// `sum(ub of S->T edges) - sum(lb of T->S edges)`.
pub fn cut_capacity(edges: &[BoundedEdge], source_side: &[bool]) -> f64 {
    let mut c = 0.0;
    for e in edges {
        if source_side[e.from] && !source_side[e.to] {
            c += e.ub;
        } else if !source_side[e.from] && source_side[e.to] {
            c -= e.lb;
        }
    }
    c
}

/// Algorithm 3 of the Perseus paper plus the cut extraction of the lowtime solver.
///
/// 1. Build G': capacity `ub - lb` on every edge, a super source s' with an edge to each node `v` of capacity
///    `sum(lb of edges into v)`, a super sink t' with an edge from each node `v` of capacity `sum(lb of edges out of v)`,
///    and an edge t -> s of infinite capacity.
/// 2. Max flow s' -> t'. A feasible flow exists iff every s' and t' edge saturates, otherwise [`CutError::Infeasible`].
/// 3. Feasible flow `f = f' + lb`. Residual network on the original nodes: forward `ub - f`, backward `f - lb`.
/// 4. Max flow s -> t on that residual network improves `f` to a maximum flow ([`CutError::Unbounded`] if infinite).
/// 5. The nodes still reachable from s through positive residual capacity are S; the rest are T.
pub fn min_cut_with_bounds(n: usize, edges: &[BoundedEdge], s: usize, t: usize, eps: f64) -> Result<BoundedCut, CutError> {
    if s >= n || t >= n || s == t {
        return Err(CutError::Invalid(format!("source {s} / sink {t} not two distinct nodes of {n}")));
    }
    for (k, e) in edges.iter().enumerate() {
        if e.from >= n || e.to >= n {
            return Err(CutError::Invalid(format!("edge {k}: endpoint out of range")));
        }
        if e.lb.is_nan() || e.ub.is_nan() || e.lb < 0.0 || !e.lb.is_finite() || e.lb > e.ub + eps {
            return Err(CutError::Invalid(format!("edge {k}: need finite 0 <= lb <= ub, got lb {} ub {}", e.lb, e.ub)));
        }
    }
    let tol = eps.max(1e-9);
    let (sp, tp) = (n, n + 1);
    let mut g = FlowNet::new(n + 2, eps);
    let ids: Vec<usize> = edges.iter().map(|e| g.add_edge(e.from, e.to, (e.ub - e.lb).max(0.0))).collect();
    let mut inflow_lb = vec![0.0; n];
    let mut outflow_lb = vec![0.0; n];
    for e in edges {
        inflow_lb[e.to] += e.lb;
        outflow_lb[e.from] += e.lb;
    }
    let mut src_edges = Vec::with_capacity(n);
    let mut snk_edges = Vec::with_capacity(n);
    for v in 0..n {
        src_edges.push((g.add_edge(sp, v, inflow_lb[v]), inflow_lb[v]));
        snk_edges.push((g.add_edge(v, tp, outflow_lb[v]), outflow_lb[v]));
    }
    g.add_edge(t, s, f64::INFINITY);
    g.max_flow(sp, tp).map_err(|_| CutError::Unbounded)?;
    for (v, &(id, cap)) in src_edges.iter().enumerate() {
        if (g.flow_on(id) - cap).abs() > tol {
            return Err(CutError::Infeasible(format!("source edge to node {v}: flow {} of {cap}", g.flow_on(id))));
        }
    }
    for (v, &(id, cap)) in snk_edges.iter().enumerate() {
        if (g.flow_on(id) - cap).abs() > tol {
            return Err(CutError::Infeasible(format!("sink edge from node {v}: flow {} of {cap}", g.flow_on(id))));
        }
    }
    let feasible: Vec<f64> = edges.iter().zip(&ids).map(|(e, &id)| g.flow_on(id) + e.lb).collect();

    let mut r = FlowNet::new(n, eps);
    let rids: Vec<usize> = edges
        .iter()
        .zip(&feasible)
        .map(|(e, &f)| {
            let fwd = if e.ub.is_infinite() { f64::INFINITY } else { (e.ub - f).max(0.0) };
            let bwd = (f - e.lb).max(0.0);
            r.add_edge_with_reverse(e.from, e.to, fwd, bwd)
        })
        .collect();
    r.max_flow(s, t).map_err(|_| CutError::Unbounded)?;
    let flow: Vec<f64> = feasible.iter().zip(&rids).map(|(&f, &id)| f + r.flow_on(id)).collect();
    let mut value = 0.0;
    for (e, f) in edges.iter().zip(&flow) {
        if e.from == s {
            value += f;
        }
        if e.to == s {
            value -= f;
        }
    }
    Ok(BoundedCut { source_side: r.reachable(s), flow, value })
}

#[cfg(test)]
pub(crate) mod testutil {
    /// xorshift64*: deterministic, no dependency.
    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }
        pub fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        pub fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::Rng;
    use super::*;

    /// Brute force: minimum over every subset S with s in S, t not in S.
    fn brute_min_cut(n: usize, edges: &[BoundedEdge], s: usize, t: usize) -> f64 {
        let mut best = f64::INFINITY;
        for mask in 0u32..(1 << n) {
            if mask >> s & 1 == 0 || mask >> t & 1 == 1 {
                continue;
            }
            let side: Vec<bool> = (0..n).map(|i| mask >> i & 1 == 1).collect();
            best = best.min(cut_capacity(edges, &side));
        }
        best
    }

    fn random_dag(rng: &mut Rng, n: usize) -> Vec<(usize, usize, f64)> {
        let mut edges = Vec::new();
        for u in 0..n {
            for v in u + 1..n {
                if rng.below(100) < 45 || v == u + 1 {
                    edges.push((u, v, (1 + rng.below(9)) as f64));
                }
            }
        }
        edges
    }

    #[test]
    fn textbook_network() {
        // CLRS figure 26.1 style: max flow 23.
        let e = [
            (0, 1, 16.0),
            (0, 2, 13.0),
            (1, 2, 10.0),
            (2, 1, 4.0),
            (1, 3, 12.0),
            (3, 2, 9.0),
            (2, 4, 14.0),
            (4, 3, 7.0),
            (3, 5, 20.0),
            (4, 5, 4.0),
        ];
        let (v, side) = min_cut(6, &e, 0, 5, 0.0).unwrap();
        assert_eq!(v, 23.0);
        assert!(side[0] && !side[5]);
    }

    #[test]
    fn max_flow_equals_min_cut_equals_brute_force_on_random_dags() {
        let mut rng = Rng(0x9E3779B97F4A7C15);
        for _ in 0..300 {
            let n = 3 + rng.below(8) as usize;
            let edges = random_dag(&mut rng, n);
            let be: Vec<BoundedEdge> = edges.iter().map(|&(u, v, c)| BoundedEdge { from: u, to: v, lb: 0.0, ub: c }).collect();
            let (value, side) = min_cut(n, &edges, 0, n - 1, 0.0).unwrap();
            let brute = brute_min_cut(n, &be, 0, n - 1);
            assert_eq!(value, brute, "max flow != brute-force min cut");
            assert_eq!(cut_capacity(&be, &side), value, "returned side is not a minimum cut");
        }
    }

    #[test]
    fn unbounded_when_an_infinite_path_exists() {
        let e = [(0, 1, f64::INFINITY), (1, 2, f64::INFINITY)];
        assert_eq!(min_cut(3, &e, 0, 2, 0.0), Err(FlowError::Unbounded));
    }

    /// A random feasible bounded network: push random s-t path flows, then set lb below and ub at or above the flow.
    fn random_bounded(rng: &mut Rng, n: usize) -> Vec<BoundedEdge> {
        let base = random_dag(rng, n);
        let mut f = vec![0.0f64; base.len()];
        for _ in 0..(2 + rng.below(4)) {
            let mut u = 0;
            let amount = (1 + rng.below(3)) as f64;
            while u != n - 1 {
                let out: Vec<usize> = (0..base.len()).filter(|&k| base[k].0 == u).collect();
                let k = out[rng.below(out.len() as u64) as usize];
                f[k] += amount;
                u = base[k].1;
            }
        }
        base.iter()
            .zip(&f)
            .map(|(&(u, v, _), &fl)| BoundedEdge { from: u, to: v, lb: (fl * rng.unit()).floor(), ub: fl + rng.below(4) as f64 })
            .collect()
    }

    #[test]
    fn bounded_min_cut_agrees_with_brute_force() {
        let mut rng = Rng(0xD1B54A32D192ED03);
        let mut checked = 0;
        for _ in 0..400 {
            let n = 3 + rng.below(7) as usize;
            let edges = random_bounded(&mut rng, n);
            let cut = min_cut_with_bounds(n, &edges, 0, n - 1, 0.0).expect("constructed feasible");
            let brute = brute_min_cut(n, &edges, 0, n - 1);
            assert_eq!(cut.value, brute, "flow value != brute-force min cut with bounds");
            assert_eq!(cut.capacity(&edges), brute, "returned cut is not minimal");
            assert!(cut.source_side[0] && !cut.source_side[n - 1]);
            // The flow itself is feasible: bounds and conservation.
            for (e, f) in edges.iter().zip(&cut.flow) {
                assert!(*f >= e.lb - 1e-9 && *f <= e.ub + 1e-9);
            }
            for v in 1..n - 1 {
                let inn: f64 = edges.iter().zip(&cut.flow).filter(|(e, _)| e.to == v).map(|(_, f)| f).sum();
                let out: f64 = edges.iter().zip(&cut.flow).filter(|(e, _)| e.from == v).map(|(_, f)| f).sum();
                assert!((inn - out).abs() < 1e-9, "conservation at {v}");
            }
            checked += 1;
        }
        assert_eq!(checked, 400);
    }

    #[test]
    fn infeasible_lower_bounds_are_reported() {
        // 0 -> 1 -> 2 but 1 -> 2 can carry at most 1 while 0 -> 1 must carry at least 2.
        let e = [BoundedEdge { from: 0, to: 1, lb: 2.0, ub: 5.0 }, BoundedEdge { from: 1, to: 2, lb: 0.0, ub: 1.0 }];
        assert!(matches!(min_cut_with_bounds(3, &e, 0, 2, 0.0), Err(CutError::Infeasible(_))));
    }

    #[test]
    fn invalid_networks_are_rejected() {
        let e = [BoundedEdge { from: 0, to: 1, lb: 3.0, ub: 2.0 }];
        assert!(matches!(min_cut_with_bounds(2, &e, 0, 1, 0.0), Err(CutError::Invalid(_))));
        assert!(matches!(min_cut_with_bounds(2, &[], 0, 0, 0.0), Err(CutError::Invalid(_))));
        let e = [BoundedEdge { from: 0, to: 5, lb: 0.0, ub: 2.0 }];
        assert!(matches!(min_cut_with_bounds(2, &e, 0, 1, 0.0), Err(CutError::Invalid(_))));
    }

    #[test]
    fn a_lower_bound_on_the_only_edge_forces_its_flow() {
        let e = [BoundedEdge { from: 0, to: 1, lb: 3.0, ub: 7.0 }];
        let c = min_cut_with_bounds(2, &e, 0, 1, 0.0).unwrap();
        assert_eq!(c.value, 7.0);
        assert_eq!(c.flow, vec![7.0]);
    }
}
