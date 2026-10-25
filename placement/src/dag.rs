//! A DAG of tasks.
//!
//! Adapted from SkyPilot (Apache-2.0) `sky/dag.py` and the dummy source/sink handling in `sky/optimizer.py`
//! (`_add_dummy_source_sink_nodes`) at commit f73b735cb1c062f2d95531d9327803362a5ca084 (2026-10-23). Rust port,
//! modified: nodes are indices, and instead of inserting dummy tasks the optimizer treats a node with no predecessor as
//! reading from its task's `inputs` and a node with no successor as ending the plan, which is what the dummies encode.

use crate::task::Task;
use cost_estimate::Res;

#[derive(Clone, Debug)]
pub struct Dag {
    tasks: Vec<Task>,
    edges: Vec<(usize, usize)>,
    topo: Vec<usize>,
}

impl Dag {
    /// Validates indices, duplicate names, self-loops, duplicate edges and cycles.
    pub fn new(tasks: Vec<Task>, edges: Vec<(usize, usize)>) -> Res<Dag> {
        if tasks.is_empty() {
            return Err("dag: no tasks".into());
        }
        for (i, t) in tasks.iter().enumerate() {
            if tasks[..i].iter().any(|p| p.name == t.name) {
                return Err(format!("dag: two tasks are named '{}'", t.name));
            }
        }
        let n = tasks.len();
        for (k, &(u, v)) in edges.iter().enumerate() {
            if u >= n || v >= n {
                return Err(format!("dag: edge ({u}, {v}) names a task that does not exist"));
            }
            if u == v {
                return Err(format!("dag: task '{}' depends on itself", tasks[u].name));
            }
            if edges[..k].contains(&(u, v)) {
                return Err(format!("dag: duplicate edge '{}' -> '{}'", tasks[u].name, tasks[v].name));
            }
        }
        // Kahn's algorithm, always taking the lowest ready index, so the order is deterministic.
        let mut indeg = vec![0usize; n];
        for &(_, v) in &edges {
            indeg[v] += 1;
        }
        let mut topo = Vec::with_capacity(n);
        let mut done = vec![false; n];
        while topo.len() < n {
            let Some(next) = (0..n).find(|&i| !done[i] && indeg[i] == 0) else {
                return Err("dag: the dependencies contain a cycle".into());
            };
            done[next] = true;
            topo.push(next);
            for &(u, v) in &edges {
                if u == next {
                    indeg[v] -= 1;
                }
            }
        }
        Ok(Dag { tasks, edges, topo })
    }

    /// The tasks in order, each depending on the one before.
    pub fn chain(tasks: Vec<Task>) -> Res<Dag> {
        let edges = (1..tasks.len()).map(|i| (i - 1, i)).collect();
        Dag::new(tasks, edges)
    }

    pub fn tasks(&self) -> &[Task] {
        &self.tasks
    }

    pub fn take_tasks(&mut self) -> Vec<Task> {
        std::mem::take(&mut self.tasks)
    }

    pub fn edges(&self) -> &[(usize, usize)] {
        &self.edges
    }

    pub fn topo_order(&self) -> &[usize] {
        &self.topo
    }

    pub fn preds(&self, v: usize) -> Vec<usize> {
        self.edges.iter().filter(|e| e.1 == v).map(|e| e.0).collect()
    }

    pub fn succs(&self, u: usize) -> Vec<usize> {
        self.edges.iter().filter(|e| e.0 == u).map(|e| e.1).collect()
    }

    /// `Dag.is_chain`: one path through every task (in and out degree at most one, and connected). The optimizer runs
    /// its dynamic program only on chains. A single task is a chain; independent tasks are not.
    pub fn is_chain(&self) -> bool {
        self.edges.len() + 1 == self.tasks.len() && (0..self.tasks.len()).all(|i| self.preds(i).len() <= 1 && self.succs(i).len() <= 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::parse_task;

    fn t(name: &str) -> Task {
        parse_task(&format!("name: {name}\n")).unwrap()
    }

    #[test]
    fn topological_order_is_deterministic_and_respects_edges() {
        let d = Dag::new(vec![t("a"), t("b"), t("c"), t("d")], vec![(3, 0), (0, 2), (1, 2)]).unwrap();
        assert_eq!(d.topo_order(), &[1, 3, 0, 2]);
        assert_eq!(d.preds(2), vec![0, 1]);
        assert_eq!(d.succs(3), vec![0]);
        assert!(!d.is_chain());
    }

    #[test]
    fn chain_detection() {
        assert!(Dag::chain(vec![t("a")]).unwrap().is_chain());
        assert!(Dag::chain(vec![t("a"), t("b"), t("c")]).unwrap().is_chain());
        assert!(!Dag::new(vec![t("a"), t("b")], vec![]).unwrap().is_chain(), "independent tasks need the general solver");
        assert!(!Dag::new(vec![t("a"), t("b"), t("c")], vec![(0, 1), (0, 2)]).unwrap().is_chain(), "a fork");
        assert!(Dag::new(vec![t("a"), t("b"), t("c")], vec![(2, 0), (0, 1)]).unwrap().is_chain(), "order of listing is irrelevant");
    }

    #[test]
    fn invalid_graphs_are_refused() {
        assert!(Dag::new(vec![], vec![]).is_err());
        assert!(Dag::new(vec![t("a"), t("a")], vec![]).unwrap_err().contains("two tasks"));
        assert!(Dag::new(vec![t("a")], vec![(0, 0)]).unwrap_err().contains("itself"));
        assert!(Dag::new(vec![t("a")], vec![(0, 1)]).is_err());
        assert!(Dag::new(vec![t("a"), t("b")], vec![(0, 1), (0, 1)]).unwrap_err().contains("duplicate"));
        assert!(Dag::new(vec![t("a"), t("b"), t("c")], vec![(0, 1), (1, 2), (2, 0)]).unwrap_err().contains("cycle"));
    }
}
