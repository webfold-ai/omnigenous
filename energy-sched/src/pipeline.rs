//! Perseus: the pipeline-schedule DAG, per-stage profiles, the time-energy frontier, and choosing a frequency plan for a
//! target iteration time (intrinsic and extrinsic energy bloat).
//!
//! Perseus paper (Chung et al., "Reducing Energy Bloat in Large Model Training", SOSP 2024, arXiv:2312.06902):
//! - Section 2.2 / 2.3: intrinsic bloat (stage imbalance, computations off the critical path run at full speed) and
//!   extrinsic bloat (a straggler pipeline makes the others wait).
//! - Section 3.1, Eq. 1 and Eq. 2: minimise `Energy(F)` subject to `Time(F) <= T'`; the energy-optimal iteration time of a
//!   non-straggler is `T_opt = min(T*, T')` where `T*` is the iteration time of the minimum-energy end of the frontier.
//! - Section 4.1, Eq. 3 and Eq. 4: `Energy = sum_i [e_i(f_i) - P_blocking t_i(f_i)] + P_blocking N T'` for `N` stages, so the
//!   frontier of `sum(e_i - P_blocking t_i)` against time is shifted up by a term that depends only on `T'`.
//! - Section 4.2 / 4.3, Algorithms 1 and 2: the frontier by iterated minimum cuts ([`crate::pd`]).
//! - Section 4.4: the same DAG machinery handles any pipeline schedule that can be written as a DAG.
//!
//! Rust port, modified, of `lowtime/lowtime/perseus/schedule.py` (`Synchronous1F1B`, adapted there from DeepSpeed's
//! `TrainSchedule`) and `lowtime/lowtime/perseus/instruction.py` (`forward_dep`, `backward_dep`) (ml-energy/lowtime,
//! Apache-2.0, commit adf48b6; see NOTICE). Ported: the 1F1B instruction order and the two dependency rules. Written new:
//! GPipe (all forwards then all backwards in reverse, per the GPipe paper cited by Perseus as [34]), the plan lookup, the
//! Eq. 3 accounting and the bloat report. NOT ported: `EarlyRecomputation1F1B` (it needs `ForwardBackward` and
//! `Recomputation` instructions whose dependency rules are not in the lowtime repository, UNVERIFIED), and the Perseus
//! client/server (profiling and NVML frequency locking are `energy-meter`'s job).

use crate::dag::{Aoa, AonDag};
use crate::pd::{solve, Frontier, FrontierPoint, PdConfig, PdProblem};
use crate::profile::{Candidate, OpProfile};
use crate::Res;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum InstKind {
    Forward,
    Backward,
}

impl InstKind {
    pub fn label(self) -> &'static str {
        match self {
            InstKind::Forward => "forward",
            InstKind::Backward => "backward",
        }
    }
}

/// One forward or backward computation of one microbatch on one stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Instruction {
    pub kind: InstKind,
    pub stage: usize,
    pub micro_batch: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleKind {
    /// Synchronous 1F1B (Perseus Figure 1; DeepSpeed's `TrainSchedule`).
    Sync1F1B,
    /// All forwards, then all backwards in reverse microbatch order.
    GPipe,
}

impl ScheduleKind {
    pub fn parse(x: &str) -> Res<ScheduleKind> {
        match x {
            "1f1b" | "sync-1f1b" => Ok(ScheduleKind::Sync1F1B),
            "gpipe" => Ok(ScheduleKind::GPipe),
            other => Err(format!("unknown schedule '{other}' (1f1b, gpipe)")),
        }
    }
}

/// The instructions of one stage in execution order.
pub fn stage_instructions(kind: ScheduleKind, num_stages: usize, num_micro_batches: usize, stage: usize) -> Vec<Instruction> {
    let (n, m, s) = (num_stages as i64, num_micro_batches as i64, stage as i64);
    let mk = |kind, mb: i64| Instruction { kind, stage, micro_batch: mb as usize };
    match kind {
        ScheduleKind::GPipe => {
            let mut v: Vec<Instruction> = (0..m).map(|j| mk(InstKind::Forward, j)).collect();
            v.extend((0..m).rev().map(|j| mk(InstKind::Backward, j)));
            v
        }
        ScheduleKind::Sync1F1B => {
            // schedule.py: Synchronous1F1B._step_to_micro_batch and friends.
            let total_steps = 2 * (m + n - 1);
            let mut v = Vec::new();
            for step in 0..total_steps {
                let (mb, is_forward) = match (step % 2 == 0, s % 2 == 0) {
                    (true, true) => (step / 2 - s / 2, true),
                    (false, false) => ((step - 1) / 2 - s / 2, true),
                    (true, false) => (step / 2 - n + (s + 1) / 2, false),
                    (false, true) => ((step - 1) / 2 - n + 1 + s / 2, false),
                };
                if (0..m).contains(&mb) {
                    v.push(mk(if is_forward { InstKind::Forward } else { InstKind::Backward }, mb));
                }
            }
            v
        }
    }
}

/// The computation DAG of one training iteration.
#[derive(Clone, Debug)]
pub struct PipelineDag {
    pub kind: ScheduleKind,
    pub num_stages: usize,
    pub num_micro_batches: usize,
    /// Node `i` of the AON DAG is `instructions[i]`; the source is `len()`, the sink `len() + 1`.
    pub instructions: Vec<Instruction>,
    pub dag: AonDag,
}

/// Builds the DAG: consecutive instructions on a stage, `forward_dep` (F stage i mb j -> F stage i+1 mb j) and
/// `backward_dep` (B stage i+1 mb j -> B stage i mb j), then a dummy source and sink.
pub fn build_dag(kind: ScheduleKind, num_stages: usize, num_micro_batches: usize) -> Res<PipelineDag> {
    if num_stages == 0 || num_micro_batches == 0 {
        return Err("pipeline: stages and microbatches must be >= 1".into());
    }
    let mut instructions = Vec::new();
    let mut stage_ranges = Vec::new();
    for s in 0..num_stages {
        let start = instructions.len();
        instructions.extend(stage_instructions(kind, num_stages, num_micro_batches, s));
        stage_ranges.push(start..instructions.len());
    }
    let index: std::collections::BTreeMap<Instruction, usize> = instructions.iter().enumerate().map(|(i, x)| (*x, i)).collect();
    if index.len() != instructions.len() || instructions.len() != 2 * num_stages * num_micro_batches {
        return Err("pipeline: schedule did not produce one forward and one backward per stage and microbatch".into());
    }
    let mut deps = Vec::new();
    for r in &stage_ranges {
        for i in r.start..r.end.saturating_sub(1) {
            deps.push((i, i + 1));
        }
    }
    for (i, x) in instructions.iter().enumerate() {
        match x.kind {
            InstKind::Forward => {
                if let Some(&j) = index.get(&Instruction { kind: InstKind::Forward, stage: x.stage + 1, micro_batch: x.micro_batch }) {
                    deps.push((i, j));
                }
            }
            InstKind::Backward if x.stage > 0 => {
                if let Some(&j) = index.get(&Instruction { kind: InstKind::Backward, stage: x.stage - 1, micro_batch: x.micro_batch }) {
                    deps.push((i, j));
                }
            }
            InstKind::Backward => {}
        }
    }
    deps.sort_unstable();
    deps.dedup();
    let dag = AonDag::with_source_and_sink(instructions.len(), &deps)?;
    Ok(PipelineDag { kind, num_stages, num_micro_batches, instructions, dag })
}

/// The forward and backward profiles of one stage (Perseus profiles one GPU per stage and replicates, Section 4.4).
#[derive(Clone, Debug)]
pub struct StageProfile {
    pub forward: OpProfile,
    pub backward: OpProfile,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StragglerCase {
    /// No straggler, or one no slower than `T_min`: Figure 3a, only intrinsic bloat is removed.
    None,
    /// `T_min < T' <= T*`: Figure 3b, slow down to `T'`.
    Moderate,
    /// `T' > T*`: Figure 3c, stop at `T*`; going further would raise energy.
    BeyondOptimum,
}

impl StragglerCase {
    pub fn label(self) -> &'static str {
        match self {
            StragglerCase::None => "none",
            StragglerCase::Moderate => "moderate",
            StragglerCase::BeyondOptimum => "beyond_optimum",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct InstructionPlan {
    pub instruction: Instruction,
    pub freq_mhz: u32,
    /// Duration planned by the solver, in quantised units.
    pub planned_quant_time: i64,
    /// Measured time and energy of the chosen frequency.
    pub time_s: f64,
    pub energy_j: f64,
}

/// A frequency plan: one frequency per instruction, with its time and energy accounting.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub case: StragglerCase,
    /// `T_opt = min(T*, T')`, never below `T_min` (Eq. 2).
    pub t_opt_s: f64,
    pub frontier_iteration: usize,
    pub instructions: Vec<InstructionPlan>,
    /// Critical-path length of the chosen frequencies' measured times. It can exceed the planned time by less than one
    /// `unit_time` per critical instruction, because planned times are quantised (floor).
    pub iteration_time_s: f64,
    /// `sum e_i`: computation energy only.
    pub compute_energy_j: f64,
    /// `sum (e_i - P_blocking t_i)`: Eq. 4, the quantity the frontier is drawn over.
    pub eq4_energy_j: f64,
    /// Eq. 3: computation + blocking inside the iteration + blocking until the straggler finishes.
    pub iteration_energy_j: f64,
}

#[derive(Clone, Debug)]
pub struct PipelineFrontier {
    pub dag: PipelineDag,
    pub stages: Vec<StageProfile>,
    pub p_blocking_w: f64,
    pub frontier: Frontier,
    aoa: Aoa,
}

/// `Time(F)` and `Energy(F)` ingredients of Eq. 3 for chosen per-instruction options.
fn account(dag: &PipelineDag, aoa: &Aoa, chosen: &[Candidate], t_prime_s: f64, p_blocking_w: f64) -> (f64, f64, f64, f64) {
    let mut times: Vec<f64> = chosen.iter().map(|c| c.opt.time_s).collect();
    times.push(0.0);
    times.push(0.0);
    let t = aoa.total_time(&times);
    let sum_e: f64 = chosen.iter().map(|c| c.opt.energy_j).sum();
    let sum_t: f64 = chosen.iter().map(|c| c.opt.time_s).sum();
    let n = dag.num_stages as f64;
    let t_prime = t_prime_s.max(t);
    // computation + blocking inside the iteration (N T - sum t) + blocking until the straggler (N (T' - T))
    let iteration = sum_e + p_blocking_w * (n * t - sum_t) + p_blocking_w * n * (t_prime - t);
    (t, sum_e, sum_e - p_blocking_w * sum_t, iteration)
}

impl PipelineFrontier {
    /// Characterises the whole frontier (Algorithm 1) for `stages.len()` stages.
    pub fn characterise(
        kind: ScheduleKind,
        num_micro_batches: usize,
        stages: Vec<StageProfile>,
        p_blocking_w: f64,
        cfg: &PdConfig,
    ) -> Res<PipelineFrontier> {
        let dag = build_dag(kind, stages.len(), num_micro_batches)?;
        let mut profiles = Vec::with_capacity(2 * stages.len());
        for s in &stages {
            profiles.push(s.forward.clone());
            profiles.push(s.backward.clone());
        }
        let mut node_profile: Vec<Option<usize>> =
            dag.instructions.iter().map(|x| Some(2 * x.stage + if x.kind == InstKind::Backward { 1 } else { 0 })).collect();
        node_profile.push(None);
        node_profile.push(None);
        let problem = PdProblem { dag: dag.dag.clone(), node_profile, profiles };
        let frontier = solve(&problem, cfg)?;
        let aoa = dag.dag.to_aoa()?;
        Ok(PipelineFrontier { dag, stages, p_blocking_w, frontier, aoa })
    }

    fn profile_of(&self, x: &Instruction) -> &OpProfile {
        let s = &self.stages[x.stage];
        match x.kind {
            InstKind::Forward => &s.forward,
            InstKind::Backward => &s.backward,
        }
    }

    /// `T_min` and `T*` in seconds: the planned iteration times of the fastest and slowest frontier points.
    pub fn time_range_s(&self) -> (f64, f64) {
        (self.frontier.fastest().time_s, self.frontier.slowest().time_s)
    }

    fn plan_from_point(&self, pt: &FrontierPoint, case: StragglerCase, t_opt_s: f64, t_prime_s: f64) -> Plan {
        let chosen: Vec<Candidate> =
            self.dag.instructions.iter().enumerate().map(|(i, x)| *self.profile_of(x).option_for(pt.durations[i])).collect();
        let (t, sum_e, eq4, iter_e) = account(&self.dag, &self.aoa, &chosen, t_prime_s, self.p_blocking_w);
        let instructions = self
            .dag
            .instructions
            .iter()
            .zip(&chosen)
            .enumerate()
            .map(|(i, (x, c))| InstructionPlan {
                instruction: *x,
                freq_mhz: c.opt.freq_mhz,
                planned_quant_time: pt.durations[i],
                time_s: c.opt.time_s,
                energy_j: c.opt.energy_j,
            })
            .collect();
        Plan {
            case,
            t_opt_s,
            frontier_iteration: pt.iteration,
            instructions,
            iteration_time_s: t,
            compute_energy_j: sum_e,
            eq4_energy_j: eq4,
            iteration_energy_j: iter_e,
        }
    }

    /// The frequency plan for a straggler of iteration time `t_prime_s` (`None`: no straggler). Eq. 2: `T_opt = min(T*, T')`,
    /// then the slowest frontier point no slower than `T_opt` (the fastest point if `T_opt < T_min`).
    pub fn plan_for(&self, t_prime_s: Option<f64>) -> Res<Plan> {
        if let Some(t) = t_prime_s {
            if !(t.is_finite() && t > 0.0) {
                return Err(format!("straggler iteration time must be finite and > 0, got {t}"));
            }
        }
        let (t_min, t_star) = self.time_range_s();
        let (case, t_opt) = match t_prime_s {
            None => (StragglerCase::None, t_min),
            Some(t) if t <= t_min => (StragglerCase::None, t_min),
            Some(t) if t <= t_star => (StragglerCase::Moderate, t),
            Some(_) => (StragglerCase::BeyondOptimum, t_star),
        };
        let pt = self.frontier.points.iter().find(|p| p.time_s <= t_opt * (1.0 + 1e-12)).unwrap_or_else(|| self.frontier.fastest());
        Ok(self.plan_from_point(pt, case, t_opt, t_prime_s.unwrap_or(0.0)))
    }

    /// Every computation at its fastest option: "run as fast as possible", the baseline the paper measures savings against.
    pub fn baseline_plan(&self, t_prime_s: Option<f64>) -> Plan {
        let chosen: Vec<Candidate> = self.dag.instructions.iter().map(|x| *self.profile_of(x).fastest()).collect();
        let durations: Vec<i64> = chosen.iter().map(|c| c.quant_time).collect();
        let (t, sum_e, eq4, iter_e) = account(&self.dag, &self.aoa, &chosen, t_prime_s.unwrap_or(0.0), self.p_blocking_w);
        let instructions = self
            .dag
            .instructions
            .iter()
            .zip(&chosen)
            .zip(&durations)
            .map(|((x, c), &d)| InstructionPlan {
                instruction: *x,
                freq_mhz: c.opt.freq_mhz,
                planned_quant_time: d,
                time_s: c.opt.time_s,
                energy_j: c.opt.energy_j,
            })
            .collect();
        Plan {
            case: StragglerCase::None,
            t_opt_s: t,
            frontier_iteration: 0,
            instructions,
            iteration_time_s: t,
            compute_energy_j: sum_e,
            eq4_energy_j: eq4,
            iteration_energy_j: iter_e,
        }
    }

    /// Splits the energy saved against the baseline into intrinsic bloat (removed at the same iteration time) and extrinsic
    /// bloat (removed by also slowing down to wait for the straggler), Eq. 3 energies throughout.
    pub fn bloat_report(&self, t_prime_s: Option<f64>) -> Res<BloatReport> {
        let baseline = self.baseline_plan(t_prime_s);
        let intrinsic_only = self.plan_for(None)?;
        let intrinsic_only = self.reaccount(intrinsic_only, t_prime_s);
        let optimal = self.plan_for(t_prime_s)?;
        let b = baseline.iteration_energy_j;
        Ok(BloatReport {
            baseline_energy_j: b,
            intrinsic_only_energy_j: intrinsic_only.iteration_energy_j,
            optimal_energy_j: optimal.iteration_energy_j,
            intrinsic_saving_j: b - intrinsic_only.iteration_energy_j,
            extrinsic_saving_j: intrinsic_only.iteration_energy_j - optimal.iteration_energy_j,
            baseline_time_s: baseline.iteration_time_s,
            optimal_time_s: optimal.iteration_time_s,
            case: optimal.case,
        })
    }

    /// The same frequencies, accounted against a different straggler time (only the `P_blocking N T'` term moves).
    fn reaccount(&self, mut plan: Plan, t_prime_s: Option<f64>) -> Plan {
        let chosen: Vec<Candidate> = plan
            .instructions
            .iter()
            .map(|ip| {
                *self
                    .profile_of(&ip.instruction)
                    .candidates
                    .iter()
                    .find(|c| c.opt.freq_mhz == ip.freq_mhz)
                    .expect("plan frequency comes from the profile")
            })
            .collect();
        let (_, _, _, e) = account(&self.dag, &self.aoa, &chosen, t_prime_s.unwrap_or(0.0), self.p_blocking_w);
        plan.iteration_energy_j = e;
        plan
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BloatReport {
    pub baseline_energy_j: f64,
    pub intrinsic_only_energy_j: f64,
    pub optimal_energy_j: f64,
    pub intrinsic_saving_j: f64,
    pub extrinsic_saving_j: f64,
    pub baseline_time_s: f64,
    pub optimal_time_s: f64,
    pub case: StragglerCase,
}

impl BloatReport {
    /// Total saving as a fraction of the baseline.
    pub fn saving_fraction(&self) -> f64 {
        if self.baseline_energy_j > 0.0 {
            (self.baseline_energy_j - self.optimal_energy_j) / self.baseline_energy_j
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::ExecOption;

    fn names(v: &[Instruction]) -> String {
        v.iter()
            .map(|x| format!("{}{}", if x.kind == InstKind::Forward { 'F' } else { 'B' }, x.micro_batch + 1))
            .collect::<Vec<_>>()
            .join(" ")
    }

    // Perseus Figure 6 (arXiv:2312.06902, page 7), ①: a 1F1B pipeline with 2 stages and 3 microbatches.
    #[test]
    fn one_f_one_b_order_matches_perseus_figure_6() {
        assert_eq!(names(&stage_instructions(ScheduleKind::Sync1F1B, 2, 3, 0)), "F1 F2 B1 F3 B2 B3");
        assert_eq!(names(&stage_instructions(ScheduleKind::Sync1F1B, 2, 3, 1)), "F1 B1 F2 B2 F3 B3");
    }

    // Perseus Figure 1a (4 stages, 6 microbatches): the warm-up forwards are 4, 3, 2, 1 for stages S1..S4.
    #[test]
    fn warmup_forwards_match_perseus_figure_1() {
        for (s, warm) in [(0usize, 4usize), (1, 3), (2, 2), (3, 1)] {
            let v = stage_instructions(ScheduleKind::Sync1F1B, 4, 6, s);
            let lead = v.iter().take_while(|x| x.kind == InstKind::Forward).count();
            assert_eq!(lead, warm, "stage {s}");
            assert_eq!(v.len(), 12);
        }
    }

    #[test]
    fn every_schedule_has_one_forward_and_one_backward_per_microbatch() {
        for kind in [ScheduleKind::Sync1F1B, ScheduleKind::GPipe] {
            for n in 1..6 {
                for m in 1..9 {
                    let d = build_dag(kind, n, m).unwrap();
                    assert_eq!(d.instructions.len(), 2 * n * m);
                    for s in 0..n {
                        for mb in 0..m {
                            for k in [InstKind::Forward, InstKind::Backward] {
                                assert_eq!(
                                    d.instructions.iter().filter(|x| **x == Instruction { kind: k, stage: s, micro_batch: mb }).count(),
                                    1,
                                    "{kind:?} {n}x{m}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn forward_before_backward_on_every_stage_and_microbatch() {
        let d = build_dag(ScheduleKind::Sync1F1B, 4, 8).unwrap();
        for s in 0..4 {
            let v = stage_instructions(ScheduleKind::Sync1F1B, 4, 8, s);
            for mb in 0..8 {
                let f = v.iter().position(|x| x.kind == InstKind::Forward && x.micro_batch == mb).unwrap();
                let b = v.iter().position(|x| x.kind == InstKind::Backward && x.micro_batch == mb).unwrap();
                assert!(f < b);
            }
        }
        assert!(d.dag.validate().is_ok());
    }

    // The durations of Perseus Figure 6 ① (page 7), read off the figure: stage 1 runs 2, 4, 6, 5, 4, 3 tau and stage 2 runs
    // 2, 3, 4, 7, 2, 3 tau in schedule order. The caption describes Cut A (3 tau -> 2 tau, one computation) and Cut B
    // (5 tau -> 4 tau and 7 tau -> 6 tau, two parallel computations). The total of 26 tau and the fact that both parallel
    // critical paths exist are derived here from those durations and the 1F1B dependencies.
    fn fig6_durations() -> Vec<i64> {
        // node order = stage 0 instructions then stage 1: F1 F2 B1 F3 B2 B3 | F1 B1 F2 B2 F3 B3
        vec![2, 4, 6, 5, 4, 3, 2, 3, 4, 7, 2, 3]
    }

    #[test]
    fn figure_6_critical_path_is_26_tau_with_two_parallel_critical_paths() {
        let d = build_dag(ScheduleKind::Sync1F1B, 2, 3).unwrap();
        let aoa = d.dag.to_aoa().unwrap();
        let mut dur = fig6_durations();
        dur.push(0);
        dur.push(0);
        assert_eq!(aoa.total_time(&dur), 26);
        let ad = aoa.arc_durations(&dur);
        let cpm = aoa.cpm(&ad);
        let crit: Vec<usize> = aoa.critical_arcs(&ad, &cpm, 0).into_iter().filter_map(|k| aoa.arcs[k].op).filter(|&i| i < 12).collect();
        let at = |s: usize, k: InstKind, mb: usize| {
            d.instructions.iter().position(|x| *x == Instruction { kind: k, stage: s, micro_batch: mb }).unwrap()
        };
        // Cut A's computation is S2 B1 (3 tau): on every critical path.
        assert!(crit.contains(&at(1, InstKind::Backward, 0)));
        // Cut B's two computations, S1 F3 (5 tau) and S2 B2 (7 tau), sit on the two parallel branches.
        assert!(crit.contains(&at(0, InstKind::Forward, 2)));
        assert!(crit.contains(&at(1, InstKind::Backward, 1)));
        // Shortening only S2 B1 by one tau shortens the iteration by one; shortening only S1 F3 does not.
        let mut a = dur.clone();
        a[at(1, InstKind::Backward, 0)] -= 1;
        assert_eq!(aoa.total_time(&a), 25);
        let mut b = dur.clone();
        b[at(0, InstKind::Forward, 2)] -= 1;
        assert_eq!(aoa.total_time(&b), 26);
        b[at(1, InstKind::Backward, 1)] -= 1;
        assert_eq!(aoa.total_time(&b), 25, "Cut B: both together shorten the iteration by one tau");
    }

    /// Profiles shaped like a GPU: higher frequency is faster and costs more energy, and the imbalance between stages
    /// leaves non-critical computations slack.
    fn stage(f_scale: f64, b_scale: f64, unit: f64, pb: f64) -> StageProfile {
        let mk = |name: &str, base_t: f64, base_e: f64| {
            let opts: Vec<ExecOption> = (0..8)
                .map(|k| {
                    let freq = 1400 - 100 * k as u32;
                    let slow = 1.0 + 0.09 * k as f64; // lower frequency, longer time
                    let t = base_t * slow;
                    // energy has a U shape: very low frequency wastes static power
                    let e = base_e * (0.62 + 0.38 * (freq as f64 / 1400.0).powi(2) + 0.012 * (k as f64 - 0.0).powi(2) * 0.6);
                    ExecOption::new(freq, t, e).unwrap()
                })
                .collect();
            OpProfile::build(name, &opts, unit, pb, 1.0).unwrap()
        };
        StageProfile { forward: mk("f", 0.040 * f_scale, 11.0 * f_scale), backward: mk("b", 0.080 * b_scale, 23.0 * b_scale) }
    }

    fn frontier(kind: ScheduleKind, m: usize) -> PipelineFrontier {
        let stages =
            vec![stage(1.0, 1.0, 0.002, 70.0), stage(1.25, 1.25, 0.002, 70.0), stage(1.0, 1.0, 0.002, 70.0), stage(0.8, 0.8, 0.002, 70.0)];
        PipelineFrontier::characterise(kind, m, stages, 70.0, &PdConfig::default()).unwrap()
    }

    #[test]
    fn imbalanced_pipeline_has_intrinsic_bloat_removed_at_t_min() {
        let f = frontier(ScheduleKind::Sync1F1B, 6);
        let base = f.baseline_plan(None);
        let plan = f.plan_for(None).unwrap();
        assert_eq!(plan.case, StragglerCase::None);
        assert!(
            plan.iteration_energy_j < base.iteration_energy_j,
            "intrinsic bloat: {} !< {}",
            plan.iteration_energy_j,
            base.iteration_energy_j
        );
        // ... without slowing down beyond quantisation: less than one unit per critical instruction.
        assert!(plan.iteration_time_s <= base.iteration_time_s * 1.03 + 1e-9, "{} vs {}", plan.iteration_time_s, base.iteration_time_s);
    }

    #[test]
    fn frontier_points_are_monotone_in_time_and_model_cost() {
        let f = frontier(ScheduleKind::Sync1F1B, 6);
        let pts = &f.frontier.points;
        assert!(pts.len() > 10);
        for w in pts.windows(2) {
            assert!(w[1].time_s < w[0].time_s);
            assert!(w[1].model_cost >= w[0].model_cost - 1e-9);
        }
    }

    #[test]
    fn t_opt_is_min_of_t_star_and_t_prime_three_cases() {
        let f = frontier(ScheduleKind::Sync1F1B, 6);
        let (t_min, t_star) = f.time_range_s();
        let a = f.plan_for(None).unwrap();
        assert_eq!((a.case, a.t_opt_s), (StragglerCase::None, t_min));
        let mid = 0.5 * (t_min + t_star);
        let b = f.plan_for(Some(mid)).unwrap();
        assert_eq!((b.case, b.t_opt_s), (StragglerCase::Moderate, mid));
        let c = f.plan_for(Some(t_star * 3.0)).unwrap();
        assert_eq!((c.case, c.t_opt_s), (StragglerCase::BeyondOptimum, t_star));
        let d = f.plan_for(Some(t_min * 0.5)).unwrap();
        assert_eq!((d.case, d.t_opt_s), (StragglerCase::None, t_min));
        assert!(f.plan_for(Some(f64::NAN)).is_err() && f.plan_for(Some(-1.0)).is_err());
    }

    #[test]
    fn plan_time_respects_t_opt_up_to_quantisation() {
        let f = frontier(ScheduleKind::Sync1F1B, 6);
        let (t_min, t_star) = f.time_range_s();
        let unit = f.frontier.unit_time_s;
        for k in 0..=10 {
            let t = t_min + (t_star - t_min) * k as f64 / 10.0;
            let p = f.plan_for(Some(t)).unwrap();
            let critical_len = (p.instructions.len() as f64).min(60.0);
            assert!(p.iteration_time_s <= p.t_opt_s + unit * critical_len, "T={t}");
            assert!(p.t_opt_s <= t + 1e-12);
        }
    }

    #[test]
    fn slowing_toward_a_straggler_never_raises_eq4_energy_until_t_star() {
        // Eq. 4 energy (the frontier's y axis) is non-increasing as the iteration time grows, up to T*.
        let f = frontier(ScheduleKind::Sync1F1B, 6);
        let (t_min, t_star) = f.time_range_s();
        let mut prev = f64::INFINITY;
        for k in 0..=12 {
            let t = t_min + (t_star - t_min) * k as f64 / 12.0;
            let p = f.plan_for(Some(t)).unwrap();
            assert!(p.eq4_energy_j <= prev * (1.0 + 2e-3), "k={k}: {} > {prev}", p.eq4_energy_j);
            prev = prev.min(p.eq4_energy_j);
        }
    }

    // Eq. 3 identity: sum e + P_blocking (N T - sum t) + P_blocking N (T' - T) == sum (e - P_blocking t) + P_blocking N T'.
    #[test]
    fn equation_3_identity_holds() {
        let f = frontier(ScheduleKind::Sync1F1B, 6);
        let (_, t_star) = f.time_range_s();
        for tp in [None, Some(t_star * 0.8), Some(t_star * 2.0)] {
            let p = f.plan_for(tp).unwrap();
            let t_prime = tp.unwrap_or(0.0).max(p.iteration_time_s);
            let lhs = p.iteration_energy_j;
            let rhs = p.eq4_energy_j + 70.0 * 4.0 * t_prime;
            assert!((lhs - rhs).abs() < 1e-6 * lhs.abs(), "{lhs} vs {rhs}");
        }
    }

    #[test]
    fn bloat_report_splits_intrinsic_and_extrinsic() {
        let f = frontier(ScheduleKind::Sync1F1B, 6);
        let (t_min, t_star) = f.time_range_s();
        let none = f.bloat_report(None).unwrap();
        assert!(none.intrinsic_saving_j > 0.0);
        assert!(none.extrinsic_saving_j.abs() < 1e-9, "no straggler: nothing extrinsic to remove");
        let mid = f.bloat_report(Some(0.5 * (t_min + t_star))).unwrap();
        assert!(mid.extrinsic_saving_j > 0.0, "a moderate straggler leaves room to slow down");
        assert!((mid.intrinsic_saving_j + mid.extrinsic_saving_j - (mid.baseline_energy_j - mid.optimal_energy_j)).abs() < 1e-6);
        assert!(mid.saving_fraction() > none.saving_fraction() - 1e-9);
        assert_eq!(mid.case, StragglerCase::Moderate);
    }

    #[test]
    fn gpipe_also_characterises() {
        let f = frontier(ScheduleKind::GPipe, 4);
        assert!(f.frontier.points.len() > 5);
        let p = f.plan_for(None).unwrap();
        assert_eq!(p.instructions.len(), 2 * 4 * 4);
    }

    #[test]
    fn rejects_empty_pipelines_and_unknown_schedules() {
        assert!(build_dag(ScheduleKind::Sync1F1B, 0, 3).is_err());
        assert!(build_dag(ScheduleKind::Sync1F1B, 3, 0).is_err());
        assert!(ScheduleKind::parse("zigzag").is_err());
        assert_eq!(ScheduleKind::parse("1f1b").unwrap(), ScheduleKind::Sync1F1B);
    }
}
