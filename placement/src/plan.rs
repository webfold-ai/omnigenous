//! From a task DAG to a placement plan: candidates, optimizer, the idle and recovery facts, and a report.
//!
//! This is the glue of `sky/optimizer.py` `Optimizer.optimize` + `print_optimized_plan` (Apache-2.0, commit
//! f73b735cb1c062f2d95531d9327803362a5ca084), Rust port, modified: the report is a plain table and canonical JSON, and
//! every number says what priced it.

use crate::autostop::AutostopPolicy;
use crate::candidates::{candidates_for, Candidate, Settings, Skipped, TimeEstimator};
use crate::dag::Dag;
use crate::egress::EgressTable;
use crate::optimizer::{optimize, solve_exhaustive, Objective, Plan, Problem, Solver};
use compute_catalog::Catalog;
use cost_estimate::wire::{arr, b, canonical, f, i, obj, opt_f, s, TermExt, T};
use cost_estimate::{Minor, Res};

/// Everything a plan needs besides the DAG.
pub struct Inputs<'a> {
    pub catalog: &'a Catalog,
    pub settings: &'a Settings,
    pub egress: &'a EgressTable,
    pub estimator: &'a dyn TimeEstimator,
    pub objective: Objective,
    /// Money available for the worst case of the whole plan.
    pub budget: Option<Minor>,
    /// Also run exhaustive search (when the space is small enough) and compare.
    pub verify: bool,
}

#[derive(Clone, Debug)]
pub struct TaskPlan {
    pub task: String,
    pub num_nodes: u32,
    pub chosen: Candidate,
    /// The next cheapest candidates (up to 3), for the reader to see what was passed over.
    pub alternatives: Vec<Candidate>,
    pub considered: usize,
    pub skipped: Vec<Skipped>,
    pub autostop: Option<AutostopPolicy>,
    /// Worst-case money billed while the cluster idles under the autostop policy. `None` = unbounded or unknown.
    pub idle_cost: Option<Minor>,
}

#[derive(Clone, Debug)]
pub struct PlanReport {
    pub objective: Objective,
    pub solver: Solver,
    pub tasks: Vec<TaskPlan>,
    /// Central cost of all tasks plus egress.
    pub total_cost: Minor,
    /// Worst case: the candidates' bounds plus egress.
    pub total_bound: Minor,
    pub total_time_s: f64,
    /// Egress transfers whose cost is unknown: the totals are lower bounds there.
    pub unknown_egress: Vec<String>,
    pub within_budget: Option<bool>,
    /// `Some(true)` when exhaustive search found the same value; `None` when not asked or too large.
    pub verified: Option<bool>,
    pub notes: Vec<String>,
}

fn usd(m: Minor) -> String {
    let v = m.minor();
    format!("{}${}.{:06}", if v < 0 { "-" } else { "" }, v.abs() / 1_000_000, v.abs() % 1_000_000)
}

fn hours(sec: f64) -> String {
    format!("{:.2} h", sec / 3600.0)
}

pub fn plan(dag: &Dag, inp: &Inputs) -> Res<PlanReport> {
    let mut sets = Vec::new();
    for task in dag.tasks() {
        let c = candidates_for(task, inp.catalog, inp.estimator, inp.settings)?;
        if c.candidates.is_empty() {
            return Err(c.explain_empty(task));
        }
        sets.push(c);
    }
    let lists: Vec<Vec<Candidate>> = sets.iter().map(|c| c.candidates.clone()).collect();
    let problem = Problem::build(dag, &lists, inp.egress)?;
    let best: Plan = optimize(&problem, inp.objective)?;
    let verified = if inp.verify {
        match solve_exhaustive(&problem, inp.objective) {
            Ok(ex) => Some((ex.value - best.value).abs() <= 1e-9 * ex.value.max(1.0)),
            Err(_) => None,
        }
    } else {
        None
    };
    let mut tasks = Vec::new();
    let mut egress_bound = best.cost.minor();
    for (v, task) in dag.tasks().iter().enumerate() {
        let chosen = lists[v][best.choice[v]].clone();
        egress_bound -= chosen.cost.minor();
        let alternatives = lists[v].iter().enumerate().filter(|(k, _)| *k != best.choice[v]).map(|(_, c)| c.clone()).take(3).collect();
        let autostop = task.autostop();
        let idle_cost = autostop.and_then(|p| {
            let hourly = Minor::from_f64_half_even(chosen.cost.to_f64_lossy() / (chosen.time_s / 3600.0)).ok()?;
            p.idle_cost(hourly)
        });
        tasks.push(TaskPlan {
            task: task.name.clone(),
            num_nodes: task.num_nodes,
            chosen,
            alternatives,
            considered: lists[v].len(),
            skipped: sets[v].skipped.clone(),
            autostop,
            idle_cost,
        });
    }
    let bound_sum: i128 = tasks.iter().map(|t| t.chosen.bound.minor()).sum::<i128>() + egress_bound;
    let total_bound = Minor::new(bound_sum);
    let unknown_egress = best
        .unknown_egress
        .iter()
        .map(|(from, to)| match from {
            Some(u) => format!("{} -> {}", dag.tasks()[*u].name, dag.tasks()[*to].name),
            None => format!("inputs -> {}", dag.tasks()[*to].name),
        })
        .collect::<Vec<_>>();
    let mut notes = vec![];
    if !unknown_egress.is_empty() {
        notes.push("EGRESS UNKNOWN on the transfers listed: their cost is not in the totals, which are lower bounds".to_string());
    }
    if tasks.iter().any(|t| t.chosen.estimate.tainted()) {
        notes.push("SYNTHETIC inputs: at least one chosen candidate is priced from named placeholders (see its estimate)".to_string());
    }
    if tasks.iter().any(|t| t.autostop.is_none()) {
        notes.push("a task has no autostop policy: idle time after it finishes is unbounded and billed".to_string());
    }
    Ok(PlanReport {
        objective: inp.objective,
        solver: best.solver,
        within_budget: inp.budget.map(|bud| total_bound <= bud),
        total_cost: best.cost,
        total_bound,
        total_time_s: best.time_s,
        tasks,
        unknown_egress,
        verified,
        notes,
    })
}

impl PlanReport {
    pub fn render(&self) -> String {
        let mut o = String::new();
        o.push_str(&format!(
            "placement plan: minimize {} with {}\n  total cost {}  worst case {}  total time {} ({:.0} s)\n",
            self.objective.name(),
            self.solver.name(),
            usd(self.total_cost),
            usd(self.total_bound),
            hours(self.total_time_s),
            self.total_time_s
        ));
        if let Some(ok) = self.within_budget {
            o.push_str(&format!("  budget: {}\n", if ok { "worst case fits" } else { "WORST CASE EXCEEDS THE BUDGET" }));
        }
        if let Some(v) = self.verified {
            o.push_str(&format!("  exhaustive check: {}\n", if v { "same optimum" } else { "DISAGREES" }));
        }
        for t in &self.tasks {
            let c = &t.chosen;
            o.push_str(&format!(
                "\ntask {} ({} node{})\n  run on   {}{}  region {}\n  cost     {}  (worst case {})\n  time     {}\n  recovery {}\n",
                t.task,
                t.num_nodes,
                if t.num_nodes == 1 { "" } else { "s" },
                c.label,
                if c.spot { " [spot]" } else { "" },
                c.region.as_deref().unwrap_or("unstated"),
                usd(c.cost),
                usd(c.bound),
                hours(c.time_s),
                if c.spot { c.strategy.name() } else { "n/a (on demand)" },
            ));
            o.push_str(&match (&t.autostop, t.idle_cost) {
                (Some(p), Some(m)) if p.enabled() => format!(
                    "  autostop {} after {} idle min, idle exposure at most {}\n",
                    if p.down { "down" } else { "stop" },
                    p.idle_minutes.unwrap_or(0),
                    usd(m)
                ),
                (Some(_), _) => "  autostop off: idle time is unbounded\n".to_string(),
                (None, _) => "  autostop not set: idle time is unbounded\n".to_string(),
            });
            for a in &t.alternatives {
                o.push_str(&format!(
                    "  also     {}{}  {}  {}\n",
                    a.label,
                    if a.spot { " [spot]" } else { "" },
                    usd(a.cost),
                    hours(a.time_s)
                ));
            }
            o.push_str(&format!("  ({} candidate(s) considered, {} row(s) excluded)\n", t.considered, t.skipped.len()));
        }
        for u in &self.unknown_egress {
            o.push_str(&format!("\negress UNKNOWN: {u}\n"));
        }
        for n in &self.notes {
            o.push_str(&format!("note: {n}\n"));
        }
        o
    }

    /// Canonical JSON (keys sorted, no whitespace): money as integer micro-USD.
    pub fn to_json(&self) -> String {
        let cand = |c: &Candidate| {
            obj()
                .with("label", s(&c.label))
                .with("provider", s(&c.provider))
                .with("sku", s(&c.sku))
                .with("spot", b(c.spot))
                .with("cost_micro_usd", s(c.cost.minor().to_string()))
                .with("bound_micro_usd", s(c.bound.minor().to_string()))
                .with("time_s", f(c.time_s))
                .with("strategy", s(c.strategy.name()))
        };
        let tasks = self
            .tasks
            .iter()
            .map(|t| {
                obj()
                    .with("task", s(&t.task))
                    .with("num_nodes", i(i64::from(t.num_nodes)))
                    .with("chosen", cand(&t.chosen))
                    .with("alternatives", arr(t.alternatives.iter().map(&cand).collect()))
                    .with("autostop_idle_minutes", opt_f(t.autostop.and_then(|p| p.idle_minutes).map(f64::from)))
                    .with("idle_cost_micro_usd", t.idle_cost.map_or(T::Nb, |m| s(m.minor().to_string())))
            })
            .collect();
        let doc = obj()
            .with("objective", s(self.objective.name()))
            .with("solver", s(self.solver.name()))
            .with("total_cost_micro_usd", s(self.total_cost.minor().to_string()))
            .with("total_bound_micro_usd", s(self.total_bound.minor().to_string()))
            .with("total_time_s", f(self.total_time_s))
            .with("within_budget", self.within_budget.map_or(T::Nb, b))
            .with("verified", self.verified.map_or(T::Nb, b))
            .with("unknown_egress", arr(self.unknown_egress.iter().map(|x| s(x.as_str())).collect()))
            .with("notes", arr(self.notes.iter().map(|x| s(x.as_str())).collect()))
            .with("tasks", arr(tasks));
        canonical(&doc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candidates::DeclaredTime;
    use crate::task::parse_dag;
    use compute_catalog::seed::builtin;
    use compute_catalog::Gate;
    use cost_estimate::wire::parse_json;

    fn run(src: &str, obj: Objective) -> Res<PlanReport> {
        let dag = parse_dag(src)?;
        let cat = builtin();
        let settings = Settings { gate: Gate { today: Some("2026-10-24".into()), ..Gate::default() }, ..Settings::new(None, false) };
        let egress = EgressTable::default();
        plan(
            &dag,
            &Inputs {
                catalog: &cat,
                settings: &settings,
                egress: &egress,
                estimator: &DeclaredTime,
                objective: obj,
                budget: None,
                verify: true,
            },
        )
    }

    #[test]
    fn a_single_task_picks_the_cheapest_h100_and_says_so() {
        let r = run("est_seconds: 3600\nresources:\n  accelerators: H100\n", Objective::Cost).unwrap();
        assert_eq!(r.tasks[0].chosen.provider, "verda");
        assert_eq!(r.total_cost, Minor::new(3_930_000));
        assert_eq!(r.verified, Some(true));
        let text = r.render();
        assert!(text.contains("rental/verda/H100") && text.contains("$3.930000") && text.contains("autostop not set"), "{text}");
        assert!(text.contains("note: SYNTHETIC") || r.notes.iter().any(|n| n.contains("autostop")));
    }

    #[test]
    fn a_chain_with_a_data_dependency_trades_egress_against_price() {
        // prep reads 500 GB on aws; train follows. Verda is cheaper per hour than Modal for an H100 but is unlisted for
        // egress (no schedule): the transfer out of the INPUT cloud (aws) is priced from aws's schedule, so it is known.
        let src = "tasks:\n  - name: prep\n    est_seconds: 1800\n    inputs:\n      s3://d/raw: 500\n    outputs:\n      s3://d/clean: 100\n    resources:\n      accelerators: L4\n      cloud: modal\n  - name: train\n    est_seconds: 3600\n    resources:\n      accelerators: H100\n";
        let r = run(src, Objective::Cost).unwrap();
        // prep's input egress aws -> modal: (500 - 1) x 0.09 = 44.91. Output 100 GB modal -> verda: modal has no schedule.
        assert!(r.total_cost.minor() >= 44_910_000, "{}", r.total_cost.minor());
        let want_unknown = r.tasks[1].chosen.provider != "modal";
        assert_eq!(!r.unknown_egress.is_empty(), want_unknown, "{:?}", r.unknown_egress);
        if want_unknown {
            assert!(r.render().contains("egress UNKNOWN: prep -> train") && r.notes.iter().any(|n| n.contains("lower bounds")));
        }
        assert_eq!(r.verified, Some(true));
    }

    #[test]
    fn the_time_objective_prefers_the_faster_candidate() {
        let r = run("est_seconds: 3600\nresources:\n  accelerators: H100\n", Objective::Time).unwrap();
        // Verda starts instantly; Modal bills a 30 s cold start and 2 s idle on top of the hour.
        assert_eq!(r.tasks[0].chosen.provider, "verda");
        assert_eq!(r.total_time_s, 3600.0);
        assert_eq!(r.objective, Objective::Time);
    }

    #[test]
    fn autostop_bounds_idle_money_and_budget_is_checked_on_the_worst_case() {
        let dag =
            parse_dag("est_seconds: 3600\nresources:\n  accelerators: H100\n  cloud: verda\n  autostop: {idle_minutes: 5, down: true}\n")
                .unwrap();
        let cat = builtin();
        let settings = Settings { gate: Gate { today: Some("2026-10-24".into()), ..Gate::default() }, ..Settings::new(None, false) };
        let egress = EgressTable::default();
        let mk = |budget| Inputs {
            catalog: &cat,
            settings: &settings,
            egress: &egress,
            estimator: &DeclaredTime,
            objective: Objective::Cost,
            budget,
            verify: false,
        };
        let r = plan(&dag, &mk(Some(Minor::new(100_000_000)))).unwrap();
        // 3,930,000 micro-USD/h x 360 s idle exposure (5 min + one 60 s tick) = 393,000.
        assert_eq!(r.tasks[0].idle_cost, Some(Minor::new(393_000)));
        assert_eq!(r.within_budget, Some(true));
        assert!(r.render().contains("autostop down after 5 idle min, idle exposure at most $0.393000"));
        // Uncalibrated declared time: the bound is 1.5x the central cost, so a budget between the two fails.
        assert!(r.total_bound > r.total_cost);
        let tight = plan(&dag, &mk(Some(r.total_cost))).unwrap();
        assert_eq!(tight.within_budget, Some(false));
        assert_eq!(tight.verified, None, "verify was not requested");
    }

    #[test]
    fn an_unsatisfiable_task_fails_with_the_reasons() {
        let e = run("resources:\n  accelerators: H100:8\n  cloud: nowhere\n", Objective::Cost).unwrap_err();
        assert!(e.contains("no launchable candidate") && e.contains("cloud modal is not nowhere"), "{e}");
    }

    #[test]
    fn json_is_canonical_and_round_trips_the_money() {
        let r = run("est_seconds: 3600\nresources:\n  accelerators: H100\n  cloud: verda\n", Objective::Cost).unwrap();
        let j = r.to_json();
        assert_eq!(canonical(&parse_json(&j).unwrap()), j, "already canonical");
        let t = parse_json(&j).unwrap();
        assert_eq!(t.get("total_cost_micro_usd").and_then(|v| v.as_str()), Some("3930000"));
        assert_eq!(t.get("solver").and_then(|v| v.as_str()), Some("chain-dp"));
        assert_eq!(t.get("tasks").and_then(|v| v.as_arr()).map(<[T]>::len), Some(1));
    }
}
