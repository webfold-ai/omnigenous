//! The recurring-job state machine: one object that carries a recurring training job through its recurrences, joining
//! the batch-size bandit (section 4.3) to the per-batch-size power limit (section 4.2).
//!
//! Paper, section 4.1: the problem decouples into two levels (Equation 6 and 7). "When a job arrives, Zeus will first
//! decide which batch size to use based on Equation 6. Then, based on the batch size, Zeus will pick the optimal power
//! limit based on Equation 7." The power limit of a batch size is found once, by JIT profiling in the first epoch of
//! the first run at that batch size ([`crate::power_limit::PowerLimitOptimizer`]), and reused by every later run at that
//! batch size, because `Epochs(b)` does not depend on `p`.
//!
//! States: `Idle -> Planned -> Training -> Finished -> Idle ...`. Calls out of order are errors, never silent.
//!
//! ```text
//! begin_recurrence()        Idle|Finished -> Planned   asks the bandit for a batch size; says whether to profile
//! set_profile(measurements) Planned|Training          stores the JIT profile for this batch size, returns its optimum
//! epoch_done(report)        Planned|Training -> Training | Finished
//! abort()                   Planned|Training -> Finished   the run died; trial marked failed
//! ```

use crate::batch_size::{BatchSizeOptimizer, JobParams, ReportResponse, TrainingResult};
use crate::cost::Res;
use crate::power_limit::{PowerLimitMeasurement, Selector};
use crate::trial::TrialId;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerPlan {
    /// This batch size was profiled in an earlier recurrence: run at this limit (W) from the start.
    Cached { power_limit_w: u32 },
    /// First time at this batch size: JIT-profile the limits during the first epoch.
    ProfileFirstEpoch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub trial: TrialId,
    pub power: PowerPlan,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpochReport {
    /// Time (s) and energy (J, summed over GPUs) of this epoch only.
    pub time_s: f64,
    pub energy_j: f64,
    pub metric: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Decision {
    Continue,
    Stop(ReportResponse),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Phase {
    Idle,
    Planned { trial: TrialId },
    Training { trial: TrialId, epoch: u32, time_s: f64, energy_j: f64 },
    Finished,
}

/// What one finished recurrence cost, for logs and for tests.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub trial: TrialId,
    pub converged: bool,
    pub epochs: u32,
    pub time_s: f64,
    pub energy_j: f64,
    pub cost: f64,
    pub power_limit_w: Option<u32>,
    pub message: String,
}

pub struct RecurringJob {
    bso: BatchSizeOptimizer,
    selector: Selector,
    optimal_power_limit: BTreeMap<u32, u32>,
    profiles: BTreeMap<u32, Vec<PowerLimitMeasurement>>,
    phase: Phase,
    pub outcomes: Vec<Outcome>,
}

impl RecurringJob {
    /// `gpu_max_power_w` is one GPU's maximum power limit; `n_gpus` the data-parallel width. `MAXPOWER` of the cost is
    /// their product, as in the repo's multi-GPU handling.
    pub fn new(params: JobParams, gpu_max_power_w: f64, n_gpus: u32) -> Res<RecurringJob> {
        if n_gpus == 0 {
            return Err("number_of_gpus must be positive".into());
        }
        let selector = Selector::ZeusCost { eta: params.eta_knob, world_size: n_gpus };
        Ok(RecurringJob {
            bso: BatchSizeOptimizer::new(params, gpu_max_power_w * n_gpus as f64)?,
            selector,
            optimal_power_limit: BTreeMap::new(),
            profiles: BTreeMap::new(),
            phase: Phase::Idle,
            outcomes: vec![],
        })
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn optimizer(&self) -> &BatchSizeOptimizer {
        &self.bso
    }

    pub fn optimal_power_limit_w(&self, batch_size: u32) -> Option<u32> {
        self.optimal_power_limit.get(&batch_size).copied()
    }

    pub fn begin_recurrence(&mut self) -> Res<Plan> {
        if !matches!(self.phase, Phase::Idle | Phase::Finished) {
            return Err(format!("cannot begin a recurrence while {:?}", self.phase));
        }
        let trial = self.bso.predict()?;
        self.phase = Phase::Planned { trial };
        let power = match self.optimal_power_limit.get(&trial.batch_size) {
            Some(&w) => PowerPlan::Cached { power_limit_w: w },
            None => PowerPlan::ProfileFirstEpoch,
        };
        Ok(Plan { trial, power })
    }

    fn current_trial(&self) -> Res<TrialId> {
        match self.phase {
            Phase::Planned { trial } | Phase::Training { trial, .. } => Ok(trial),
            p => Err(format!("no recurrence is running ({p:?})")),
        }
    }

    /// Store the JIT profile of the running trial's batch size and return the optimal limit (W).
    pub fn set_profile(&mut self, measurements: Vec<PowerLimitMeasurement>) -> Res<u32> {
        let bs = self.current_trial()?.batch_size;
        let w = self.selector.select(&measurements)?;
        self.optimal_power_limit.insert(bs, w);
        self.profiles.insert(bs, measurements);
        Ok(w)
    }

    pub fn profile(&self, batch_size: u32) -> Option<&[PowerLimitMeasurement]> {
        self.profiles.get(&batch_size).map(Vec::as_slice)
    }

    pub fn epoch_done(&mut self, e: EpochReport) -> Res<Decision> {
        let (trial, epoch, time_s, energy_j) = match self.phase {
            Phase::Planned { trial } => (trial, 0, 0.0, 0.0),
            Phase::Training { trial, epoch, time_s, energy_j } => (trial, epoch, time_s, energy_j),
            p => return Err(format!("no recurrence is running ({p:?})")),
        };
        let (epoch, time_s, energy_j) = (epoch + 1, time_s + e.time_s, energy_j + e.energy_j);
        let resp = self.bso.report(&TrainingResult { trial, time_s, energy_j, metric: e.metric, current_epoch: epoch })?;
        if !resp.stop_train {
            self.phase = Phase::Training { trial, epoch, time_s, energy_j };
            return Ok(Decision::Continue);
        }
        self.outcomes.push(Outcome {
            trial,
            converged: resp.converged,
            epochs: epoch,
            time_s,
            energy_j,
            cost: self.bso.cost(energy_j, time_s),
            power_limit_w: self.optimal_power_limit.get(&trial.batch_size).copied(),
            message: resp.message.clone(),
        });
        self.phase = Phase::Finished;
        Ok(Decision::Stop(resp))
    }

    /// The run died before reporting a final result.
    pub fn abort(&mut self) -> Res<()> {
        let trial = self.current_trial()?;
        self.bso.end_trial(&trial)?;
        self.phase = Phase::Finished;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job() -> RecurringJob {
        let mut p = JobParams::new("j", &[16, 32, 64], 32).unwrap();
        p.num_pruning_rounds = 1;
        p.max_epochs = 5;
        RecurringJob::new(p, 250.0, 2).unwrap()
    }

    fn profile() -> Vec<PowerLimitMeasurement> {
        vec![PowerLimitMeasurement::new(250, 1000.0, 10.0).unwrap(), PowerLimitMeasurement::new(150, 700.0, 10.5).unwrap()]
    }

    #[test]
    fn first_run_at_a_batch_size_profiles_later_runs_reuse_the_limit() {
        let mut j = job();
        let plan = j.begin_recurrence().unwrap();
        assert_eq!((plan.trial.batch_size, plan.power), (32, PowerPlan::ProfileFirstEpoch));
        let w = j.set_profile(profile()).unwrap();
        assert_eq!(w, 150, "eta 0.5, 2 GPUs: 0.5*700 + 0.5*500*10.5 = 2975 < 0.5*1000 + 0.5*500*10 = 3000");
        // converge in epoch 1
        let d = j.epoch_done(EpochReport { time_s: 10.5, energy_j: 700.0, metric: 0.9 }).unwrap();
        assert!(matches!(d, Decision::Stop(ref r) if r.converged));
        assert_eq!(j.phase(), Phase::Finished);
        // Run the remaining explorations (16 and 64) to get back to 32 in the bandit stage.
        let mut saw_cached = false;
        for _ in 0..8 {
            let plan = j.begin_recurrence().unwrap();
            if plan.trial.batch_size == 32 {
                assert_eq!(plan.power, PowerPlan::Cached { power_limit_w: 150 });
                saw_cached = true;
            } else if let PowerPlan::ProfileFirstEpoch = plan.power {
                j.set_profile(profile()).unwrap();
            }
            j.epoch_done(EpochReport { time_s: 10.0, energy_j: 800.0, metric: 0.9 }).unwrap();
        }
        assert!(saw_cached);
        assert!(j.outcomes.iter().all(|o| o.epochs == 1 && o.power_limit_w.is_some()));
    }

    #[test]
    fn out_of_order_calls_are_errors() {
        let mut j = job();
        assert!(j.epoch_done(EpochReport { time_s: 1.0, energy_j: 1.0, metric: 0.0 }).is_err());
        assert!(j.set_profile(profile()).is_err());
        assert!(j.abort().is_err());
        j.begin_recurrence().unwrap();
        assert!(j.begin_recurrence().is_err(), "a recurrence is already running");
        assert!(RecurringJob::new(JobParams::new("j", &[8], 8).unwrap(), 250.0, 0).is_err());
    }

    #[test]
    fn epochs_accumulate_until_the_target_or_max_epochs() {
        let mut j = job();
        j.begin_recurrence().unwrap();
        for _ in 0..4 {
            assert_eq!(j.epoch_done(EpochReport { time_s: 10.0, energy_j: 500.0, metric: 0.1 }).unwrap(), Decision::Continue);
        }
        let Decision::Stop(r) = j.epoch_done(EpochReport { time_s: 10.0, energy_j: 500.0, metric: 0.1 }).unwrap() else {
            panic!("must stop at max_epochs")
        };
        assert!(!r.converged && r.message.contains("max_epoch(5)"));
        let o = &j.outcomes[0];
        assert_eq!((o.epochs, o.time_s, o.energy_j), (5, 50.0, 2500.0));
        // cost = 0.5 * 2500 + 0.5 * (250*2) * 50 = 1250 + 12500
        assert!((o.cost - 13750.0).abs() < 1e-9);
    }

    #[test]
    fn abort_marks_the_trial_failed_so_the_batch_size_is_retried() {
        let mut j = job();
        let a = j.begin_recurrence().unwrap();
        j.abort().unwrap();
        let b = j.begin_recurrence().unwrap();
        assert_eq!(b.trial.batch_size, a.trial.batch_size);
        assert_ne!(b.trial.number, a.trial.number);
    }
}
