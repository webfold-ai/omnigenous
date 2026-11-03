//! The batch-size optimiser for recurring jobs: pruning exploration, then Gaussian Thompson sampling, with early
//! stopping (paper section 4.3 and 4.4, Algorithm 3).
//!
//! Rust port, modified, of `zeus/optimizer/batch_size/{common.py, server/optimizer.py, server/services/service.py}`
//! (Apache-2.0, ml-energy/zeus). The Python is a FastAPI server over a database; this is the same decision logic as an
//! in-memory, single-owner value with the same three calls: [`BatchSizeOptimizer::predict`] (`/jobs/batch_size`),
//! [`BatchSizeOptimizer::report`] (`/report`, called after every epoch with cumulative time and energy) and
//! [`BatchSizeOptimizer::end_trial`] (`/trials`). Persistence is the caller's: all state is plain data
//! ([`BatchSizeOptimizer::trials`], [`BatchSizeOptimizer::arms`], the RNG state).
//!
//! Defaults (`JobParams` in `common.py`): `eta_knob 0.5`, `beta_knob 2.0` (paper section 4.4: "By default, we choose
//! beta = 2"), `target_metric 0.50`, `higher_is_better_metric true`, `max_epochs 100`, `num_pruning_rounds 2`,
//! `window_size 0` (keep all history), `mab_prior_mean 0`, `mab_prior_precision 0` (flat prior), `mab_num_explorations 2`.
//!
//! Early stopping: a run is stopped once its cumulative cost exceeds `beta * min_cost`, `min_cost` being the lowest final
//! cost over all finished trials; the run then counts as not converged (its cost still feeds the bandit, which is how an
//! obviously bad batch size is learned quickly). Stop also on reaching the target metric or `max_epochs`.
//!
//! Differences: our own RNG; `seed` is always explicit (Zeus seeds from the clock when unset); one `mab_seed` also seeds
//! the exploration order.

use crate::bandit::{fit_arm, predict as mab_predict, windowed_rewards, ArmState};
use crate::cost::{check_eta, zeus_cost, Res};
use crate::pruning::{next_batch_size, PruneStep};
use crate::rng::Xoshiro256pp;
use crate::trial::{Trial, TrialId, TrialKind, TrialStatus};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub struct JobParams {
    pub job_id: String,
    /// Sorted ascending, non-empty, contains `default_batch_size`.
    pub batch_sizes: Vec<u32>,
    pub default_batch_size: u32,
    pub eta_knob: f64,
    /// `None` disables early stopping.
    pub beta_knob: Option<f64>,
    pub target_metric: f64,
    pub higher_is_better_metric: bool,
    pub max_epochs: u32,
    pub num_pruning_rounds: u32,
    pub window_size: usize,
    pub mab_prior_mean: f64,
    pub mab_prior_precision: f64,
    pub mab_num_explorations: usize,
    pub seed: u64,
}

impl JobParams {
    /// Zeus defaults for everything but the identity of the job and its batch sizes.
    pub fn new(job_id: &str, batch_sizes: &[u32], default_batch_size: u32) -> Res<JobParams> {
        let mut bs = batch_sizes.to_vec();
        bs.sort_unstable();
        let p = JobParams {
            job_id: job_id.to_string(),
            batch_sizes: bs,
            default_batch_size,
            eta_knob: 0.5,
            beta_knob: Some(2.0),
            target_metric: 0.50,
            higher_is_better_metric: true,
            max_epochs: 100,
            num_pruning_rounds: 2,
            window_size: 0,
            mab_prior_mean: 0.0,
            mab_prior_precision: 0.0,
            mab_num_explorations: 2,
            seed: 0,
        };
        p.validate()?;
        Ok(p)
    }

    pub fn validate(&self) -> Res<()> {
        if self.batch_sizes.is_empty() {
            return Err("Batch Sizes = [] is empty".into());
        }
        if self.batch_sizes.contains(&0) || self.default_batch_size == 0 {
            return Err("batch sizes must be positive".into());
        }
        if !self.batch_sizes.contains(&self.default_batch_size) {
            return Err(format!("Default BS({}) not in batch_sizes({:?}).", self.default_batch_size, self.batch_sizes));
        }
        check_eta(self.eta_knob)?;
        if let Some(b) = self.beta_knob {
            if !(b.is_finite() && b > 0.0) {
                return Err(format!("Invalid beta_knob({b}). To disable early stop, set beta_knob = None or a positive value."));
            }
        }
        if self.max_epochs == 0 {
            return Err("max_epochs must be positive".into());
        }
        if !self.target_metric.is_finite()
            || !self.mab_prior_mean.is_finite()
            || self.mab_prior_precision.is_nan()
            || self.mab_prior_precision < 0.0
        {
            return Err("target_metric and the prior must be finite, prior precision >= 0".into());
        }
        Ok(())
    }
}

/// What the training job reports after an epoch: totals so far for this trial.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainingResult {
    pub trial: TrialId,
    pub time_s: f64,
    pub energy_j: f64,
    pub metric: f64,
    pub current_epoch: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReportResponse {
    pub stop_train: bool,
    pub converged: bool,
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Pruning,
    Mab,
}

pub struct BatchSizeOptimizer {
    params: JobParams,
    /// `MAXPOWER` of the whole job: the per-GPU maximum power limit times the number of GPUs.
    max_power_w: f64,
    rng: Xoshiro256pp,
    stage: Stage,
    trials: Vec<Trial>,
    arms: Vec<ArmState>,
    min_cost: Option<f64>,
    min_cost_batch_size: u32,
}

impl BatchSizeOptimizer {
    pub fn new(params: JobParams, max_power_w: f64) -> Res<BatchSizeOptimizer> {
        params.validate()?;
        if !(max_power_w.is_finite() && max_power_w > 0.0) {
            return Err("max_power must be positive".into());
        }
        let min_cost_batch_size = params.default_batch_size;
        let rng = Xoshiro256pp::from_seed(params.seed);
        Ok(BatchSizeOptimizer {
            params,
            max_power_w,
            rng,
            stage: Stage::Pruning,
            trials: vec![],
            arms: vec![],
            min_cost: None,
            min_cost_batch_size,
        })
    }

    pub fn params(&self) -> &JobParams {
        &self.params
    }

    pub fn stage(&self) -> Stage {
        self.stage
    }

    pub fn trials(&self) -> &[Trial] {
        &self.trials
    }

    pub fn arms(&self) -> &[ArmState] {
        &self.arms
    }

    pub fn min_cost(&self) -> Option<(f64, u32)> {
        self.min_cost.map(|c| (c, self.min_cost_batch_size))
    }

    pub fn rng_state(&self) -> [u64; 4] {
        self.rng.state()
    }

    pub fn cost(&self, energy_j: f64, time_s: f64) -> f64 {
        zeus_cost(energy_j, time_s, self.params.eta_knob, self.max_power_w)
    }

    fn new_trial(&mut self, batch_size: u32, kind: TrialKind) -> TrialId {
        let number = self.trials.len() as u64 + 1;
        self.trials.push(Trial {
            number,
            batch_size,
            kind,
            status: TrialStatus::Dispatched,
            time_s: None,
            energy_j: None,
            converged: None,
        });
        TrialId { batch_size, number }
    }

    fn explorations(&self) -> BTreeMap<u32, Vec<Trial>> {
        let mut m: BTreeMap<u32, Vec<Trial>> = BTreeMap::new();
        for t in self.trials.iter().filter(|t| t.kind == TrialKind::Exploration && t.status != TrialStatus::Failed) {
            m.entry(t.batch_size).or_default().push(t.clone());
        }
        m
    }

    /// The batch size for the next run of the job.
    pub fn predict(&mut self) -> Res<TrialId> {
        if self.stage == Stage::Pruning {
            let ex = self.explorations();
            let p = &self.params;
            match next_batch_size(&p.batch_sizes, p.default_batch_size, p.num_pruning_rounds, p.eta_knob, self.max_power_w, &ex)? {
                PruneStep::Explore(bs) => return Ok(self.new_trial(bs, TrialKind::Exploration)),
                PruneStep::Concurrent => {
                    let bs = self.min_cost_batch_size;
                    return Ok(self.new_trial(bs, TrialKind::Concurrent));
                }
                PruneStep::Done(good) => self.construct_mab(&good, &ex)?,
            }
        }
        let bs = mab_predict(&mut self.rng, &self.arms, self.params.mab_num_explorations)?;
        Ok(self.new_trial(bs, TrialKind::Mab))
    }

    /// Build one arm per surviving batch size from every pruning exploration of it (no window here, as in Zeus).
    fn construct_mab(&mut self, good: &[u32], ex: &BTreeMap<u32, Vec<Trial>>) -> Res<()> {
        if good.is_empty() {
            return Err("While creating arms, no batch size is selected".into());
        }
        let mut arms = Vec::new();
        for &bs in good {
            let mut rewards = Vec::new();
            for t in ex.get(&bs).map(Vec::as_slice).unwrap_or(&[]) {
                let (e, time) = t.energy_j.zip(t.time_s).ok_or_else(|| format!("Trial {} has no energy or time set.", t.number))?;
                rewards.push(-self.cost(e, time));
            }
            arms.push(fit_arm(bs, self.params.mab_prior_mean, self.params.mab_prior_precision, &rewards)?);
        }
        self.arms = arms;
        self.stage = Stage::Mab;
        Ok(())
    }

    fn trial_index(&self, id: &TrialId) -> Option<usize> {
        self.trials.iter().position(|t| t.number == id.number && t.batch_size == id.batch_size)
    }

    /// Report cumulative results after an epoch. Tells the job whether to stop.
    pub fn report(&mut self, r: &TrainingResult) -> Res<ReportResponse> {
        if !(r.time_s.is_finite() && r.energy_j.is_finite() && r.time_s >= 0.0 && r.energy_j >= 0.0 && r.metric.is_finite()) {
            return Err("time, energy and metric must be finite, time and energy non-negative".into());
        }
        let idx = self.trial_index(&r.trial).ok_or_else(|| format!("Unknown trial {:?}", r.trial))?;
        if self.trials[idx].status != TrialStatus::Dispatched {
            return Ok(ReportResponse {
                stop_train: true,
                converged: self.trials[idx].converged.ok_or("Trial is already reported but converged is not set.")?,
                message: format!("Result for this trial({}) is already reported.", r.trial.number),
            });
        }
        let p = &self.params;
        let cost_ub = match (p.beta_knob, self.min_cost) {
            (Some(beta), Some(m)) => beta * m,
            _ => f64::INFINITY,
        };
        let reported_cost = self.cost(r.energy_j, r.time_s);
        let within = cost_ub >= reported_cost;
        let converged = if p.higher_is_better_metric { p.target_metric <= r.metric } else { p.target_metric >= r.metric };
        if within && r.current_epoch < p.max_epochs && !converged {
            return Ok(ReportResponse { stop_train: false, converged: false, message: "Stop condition not met, keep training".into() });
        }
        let message = if converged && within {
            "Train succeeded".to_string()
        } else if !within {
            format!(
                "Batch Size({}) exceeded the cost upper bound: current cost({}) > beta_knob({:?})*min_cost({:?})",
                r.trial.batch_size, reported_cost, p.beta_knob, self.min_cost
            )
        } else {
            format!("Train failed to converge within max_epoch({})", p.max_epochs)
        };
        let ok = converged && within;
        if self.stage == Stage::Mab {
            self.mab_report(r, reported_cost)?;
        }
        let t = &mut self.trials[idx];
        t.status = TrialStatus::Succeeded;
        t.time_s = Some(r.time_s);
        t.energy_j = Some(r.energy_j);
        t.converged = Some(ok);
        if self.min_cost.is_none_or(|m| m > reported_cost) {
            self.min_cost = Some(reported_cost);
            self.min_cost_batch_size = r.trial.batch_size;
        }
        Ok(ReportResponse { stop_train: true, converged: ok, message })
    }

    /// Zeus `GaussianTS.report`: refit the arm of this batch size from its (windowed) reward history plus this result.
    fn mab_report(&mut self, r: &TrainingResult, cost: f64) -> Res<()> {
        let history: Vec<f64> = self
            .trials
            .iter()
            .filter(|t| t.batch_size == r.trial.batch_size && t.status == TrialStatus::Succeeded)
            .filter_map(|t| t.energy_j.zip(t.time_s).map(|(e, time)| -zeus_cost(e, time, self.params.eta_knob, self.max_power_w)))
            .collect();
        let rewards = windowed_rewards(&history, -cost, self.params.window_size);
        let arm = self
            .arms
            .iter_mut()
            .find(|a| a.batch_size == r.trial.batch_size)
            .ok_or_else(|| format!("MAB stage but Arm for batch size({}) is not found.", r.trial.batch_size))?;
        *arm = fit_arm(r.trial.batch_size, self.params.mab_prior_mean, self.params.mab_prior_precision, &rewards)?;
        Ok(())
    }

    /// Mark a trial finished. A trial still dispatched (the job crashed, was preempted) becomes failed and is ignored.
    pub fn end_trial(&mut self, id: &TrialId) -> Res<()> {
        let idx = self.trial_index(id).ok_or_else(|| format!("Could not find the trial: {id:?}"))?;
        if self.trials[idx].status == TrialStatus::Dispatched {
            self.trials[idx].status = TrialStatus::Failed;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAXP: f64 = 3000.0;

    fn opt(default_bs: u32, tweak: impl FnOnce(&mut JobParams)) -> BatchSizeOptimizer {
        let mut p = JobParams::new("job", &[8, 16, 32, 64, 128, 256], default_bs).unwrap();
        p.beta_knob = None;
        tweak(&mut p);
        BatchSizeOptimizer::new(p, MAXP).unwrap()
    }

    /// Finish a trial in one report with cost `c` (energy 1 J, time chosen to hit it), converged or not.
    fn finish(o: &mut BatchSizeOptimizer, id: TrialId, cost: f64, converged: bool) -> ReportResponse {
        o.report(&TrainingResult {
            trial: id,
            time_s: (2.0 * cost - 1.0) / MAXP,
            energy_j: 1.0,
            metric: if converged { 0.55 } else { 0.4 },
            current_epoch: 100,
        })
        .unwrap()
    }

    #[test]
    fn defaults_match_the_zeus_job_params() {
        let p = JobParams::new("j", &[64, 32], 32).unwrap();
        assert_eq!(p.batch_sizes, [32, 64]);
        assert_eq!((p.eta_knob, p.beta_knob, p.target_metric, p.higher_is_better_metric), (0.5, Some(2.0), 0.5, true));
        assert_eq!((p.max_epochs, p.num_pruning_rounds, p.window_size), (100, 2, 0));
        assert_eq!((p.mab_prior_mean, p.mab_prior_precision, p.mab_num_explorations), (0.0, 0.0, 2));
    }

    #[test]
    fn param_validation() {
        assert!(JobParams::new("j", &[], 1).is_err());
        assert!(JobParams::new("j", &[8, 16], 32).is_err());
        assert!(JobParams::new("j", &[0, 16], 16).is_err());
        let mut p = JobParams::new("j", &[8], 8).unwrap();
        p.eta_knob = 1.5;
        assert!(p.validate().is_err());
        p.eta_knob = 0.5;
        p.beta_knob = Some(0.0);
        assert!(p.validate().is_err());
        p.beta_knob = None;
        assert!(p.validate().is_ok());
        assert!(BatchSizeOptimizer::new(p, 0.0).is_err());
    }

    #[test]
    fn full_flow_pruning_then_bandit_with_the_zeus_test_normal_script() {
        let mut o = opt(128, |p| p.mab_num_explorations = 2);
        let script = [
            (128, 10.0, true),
            (64, 9.0, true),
            (32, 8.0, true),
            (16, 12.0, true),
            (8, 21.0, false),
            (256, 15.0, true),
            (32, 8.0, true),
            (16, 12.0, false),
            (64, 9.0, true),
            (128, 10.0, true),
            (256, 17.0, false),
        ];
        for (bs, c, ok) in script {
            let id = o.predict().unwrap();
            assert_eq!(id.batch_size, bs);
            assert_eq!(o.stage(), Stage::Pruning);
            let resp = finish(&mut o, id, c, ok);
            assert!(resp.stop_train);
            assert_eq!(resp.converged, ok, "{}", resp.message);
        }
        // Next predict builds the MAB over [32, 64, 128] from the pruning data.
        let id = o.predict().unwrap();
        assert_eq!(o.stage(), Stage::Mab);
        let arms: Vec<u32> = o.arms().iter().map(|a| a.batch_size).collect();
        assert_eq!(arms, [32, 64, 128]);
        // Each arm saw two explorations of equal cost (8,8), (9,9), (10,10): zero variance, infinite precision, exact means.
        let means: Vec<f64> = o.arms().iter().map(|a| a.param_mean).collect();
        for (m, want) in means.iter().zip([-8.0, -9.0, -10.0]) {
            assert!((m - want).abs() < 1e-9, "{means:?}");
        }
        assert!(o.arms().iter().all(|a| a.num_observations == 2 && a.param_precision.is_infinite()));
        // All arms have >= 2 observations, so Thompson sampling with exact means always picks the cheapest: 32.
        assert_eq!(id.batch_size, 32);
        assert_eq!(id.number, 12);
        assert_eq!(o.min_cost().map(|(c, b)| (c.round(), b)), Some((8.0, 32)));
    }

    #[test]
    fn early_stopping_cuts_a_run_whose_cost_exceeds_beta_times_the_minimum() {
        let mut o = opt(32, |p| p.beta_knob = Some(2.0));
        let a = o.predict().unwrap();
        // First run: no minimum yet, so no cut. It converges at cost 10.
        assert!(finish(&mut o, a, 10.0, true).converged);
        let b = o.predict().unwrap();
        assert_eq!(b.batch_size, 16);
        // Mid-run report: cost 15 <= 2 * 10, keep training.
        let mid = o
            .report(&TrainingResult { trial: b, time_s: (2.0 * 15.0 - 1.0) / MAXP, energy_j: 1.0, metric: 0.1, current_epoch: 5 })
            .unwrap();
        assert!(!mid.stop_train && !mid.converged);
        // Later: cost 21 > 20, stop, not converged, and the message says why.
        let late = o
            .report(&TrainingResult { trial: b, time_s: (2.0 * 21.0 - 1.0) / MAXP, energy_j: 1.0, metric: 0.2, current_epoch: 9 })
            .unwrap();
        assert!(late.stop_train && !late.converged);
        assert!(late.message.contains("exceeded the cost upper bound"), "{}", late.message);
        // A stopped trial is final: a second report echoes the verdict instead of changing state.
        let again = finish(&mut o, b, 1.0, true);
        assert!(again.stop_train && !again.converged && again.message.contains("already reported"));
        // min cost is still the first run's.
        assert_eq!(o.min_cost().map(|(c, b)| (c.round(), b)), Some((10.0, 32)));
    }

    #[test]
    fn early_stop_boundary_is_inclusive_like_zeus() {
        let mut o = opt(32, |p| p.beta_knob = Some(2.0));
        let a = o.predict().unwrap();
        finish(&mut o, a, 10.0, true);
        let b = o.predict().unwrap();
        // cost exactly 20 = beta * min: within range (cost_ub >= cost), converging counts as success.
        let r = finish(&mut o, b, 20.0, true);
        assert!(r.converged, "{}", r.message);
    }

    #[test]
    fn max_epochs_without_the_target_is_a_failure_to_converge() {
        let mut o = opt(32, |p| p.max_epochs = 3);
        let a = o.predict().unwrap();
        let r = o.report(&TrainingResult { trial: a, time_s: 1.0, energy_j: 1.0, metric: 0.1, current_epoch: 3 }).unwrap();
        assert!(r.stop_train && !r.converged && r.message.contains("failed to converge within max_epoch(3)"));
    }

    #[test]
    fn lower_is_better_metrics_converge_below_the_target() {
        let mut o = opt(32, |p| {
            p.higher_is_better_metric = false;
            p.target_metric = 0.4; // e.g. word error rate
        });
        let a = o.predict().unwrap();
        let r = o.report(&TrainingResult { trial: a, time_s: 1.0, energy_j: 1.0, metric: 0.39, current_epoch: 2 }).unwrap();
        assert!(r.converged);
    }

    #[test]
    fn failed_trials_are_ignored_and_the_batch_size_is_retried() {
        let mut o = opt(32, |_| {});
        let a = o.predict().unwrap();
        o.end_trial(&a).unwrap(); // crashed: Dispatched -> Failed
        let again = o.predict().unwrap();
        assert_eq!(again.batch_size, 32, "failed exploration does not count");
        assert!(again.number > a.number);
        finish(&mut o, again, 5.0, true);
        o.end_trial(&again).unwrap(); // ending a finished trial is a no-op
        assert_eq!(o.trials()[1].status, TrialStatus::Succeeded);
        assert!(o.end_trial(&TrialId { batch_size: 1, number: 99 }).is_err());
    }

    #[test]
    fn concurrent_submission_during_pruning_gets_the_best_known_batch_size() {
        let mut o = opt(64, |_| {});
        let a = o.predict().unwrap(); // 64 running
        finish(&mut o, a, 9.0, true);
        let b = o.predict().unwrap(); // 32, left running
        assert_eq!(b.batch_size, 32);
        let c = o.predict().unwrap(); // a second job arrives while 32 is dispatched
        assert_eq!(c.batch_size, 64, "best-known (min cost) batch size, as a Concurrent trial");
        assert_eq!(o.trials()[2].kind, TrialKind::Concurrent);
        // Concurrent results update the minimum but are not exploration evidence.
        finish(&mut o, c, 7.0, true);
        assert_eq!(o.min_cost().map(|(x, b)| (x.round(), b)), Some((7.0, 64)));
        assert_eq!(o.explorations().get(&64).map(Vec::len), Some(1));
    }

    #[test]
    fn mab_report_refits_the_arm_with_a_sliding_window() {
        let mut o = opt(16, |p| {
            p.batch_sizes = vec![16];
            p.num_pruning_rounds = 1;
            p.window_size = 3;
            p.mab_num_explorations = 1;
        });
        let a = o.predict().unwrap(); // pruning exploration of 16
        finish(&mut o, a, 10.0, true);
        let mut costs = vec![10.0];
        for c in [12.0, 14.0, 20.0, 30.0] {
            let id = o.predict().unwrap();
            assert_eq!(o.stage(), Stage::Mab);
            finish(&mut o, id, c, true);
            costs.push(c);
        }
        // Window 3 = the three newest rewards (-14, -20, -30), refit from the flat prior.
        let arm = &o.arms()[0];
        let last3 = [-14.0, -20.0, -30.0];
        let mean = last3.iter().sum::<f64>() / 3.0;
        let var = last3.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 3.0;
        assert!((arm.param_mean - mean).abs() < 1e-9 && (arm.reward_precision - 1.0 / var).abs() < 1e-9);
        assert_eq!(arm.num_observations, 3);
    }

    #[test]
    fn same_seed_gives_the_same_trial_sequence() {
        let run = |seed: u64| {
            let mut o = opt(32, |p| {
                p.seed = seed;
                p.num_pruning_rounds = 1;
            });
            let mut seq = vec![];
            for i in 0..30 {
                let id = o.predict().unwrap();
                seq.push(id.batch_size);
                let cost = 10.0 + (id.batch_size as f64 - 32.0).abs() / 4.0 + (i % 3) as f64 * 0.3;
                finish(&mut o, id, cost, true);
            }
            seq
        };
        assert_eq!(run(5), run(5));
    }

    #[test]
    fn report_validation() {
        let mut o = opt(32, |_| {});
        let a = o.predict().unwrap();
        let bad = TrainingResult { trial: a, time_s: f64::NAN, energy_j: 1.0, metric: 0.1, current_epoch: 1 };
        assert!(o.report(&bad).is_err());
        let unknown =
            TrainingResult { trial: TrialId { batch_size: 32, number: 77 }, time_s: 1.0, energy_j: 1.0, metric: 0.1, current_epoch: 1 };
        assert!(o.report(&unknown).is_err());
    }
}
