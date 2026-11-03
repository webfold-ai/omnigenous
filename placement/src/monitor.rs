//! Managed-job status machine and the preemption-detection decision.
//!
//! Adapted from SkyPilot (Apache-2.0), commit f73b735cb1c062f2d95531d9327803362a5ca084 (2026-10-23):
//! `sky/jobs/state.py` (`ManagedJobStatus`), `sky/jobs/README.md` (the state diagram), `sky/skylet/job_lib.py`
//! (`JobStatus`), `sky/jobs/controller.py` (the monitor loop around lines 1640 to 2030) and `sky/jobs/utils.py`
//! (`TransientStatusCheckWindow`, `JOB_STATUS_FETCH_MIN_ELAPSED_SECONDS = 60`, `JOB_STATUS_FETCH_MIN_RETRIES = 5`).
//! Rust port, modified: one pure `step` per observation instead of an asyncio loop; no cluster, database or log
//! download. Left out (UNVERIFIED against upstream behaviour, not needed for planning): pools, runtimes, HA controller
//! restart, emergency recovery, external failure sources.

use crate::recovery::{Backoff, JobRecovery, RestartBudget};

/// `ManagedJobStatus` (the user-facing status; the deprecated SUBMITTED and the batch-only WINDING_DOWN are omitted).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum JobStatus {
    Pending,
    Starting,
    Running,
    Recovering,
    Cancelling,
    Succeeded,
    Cancelled,
    Failed,
    FailedSetup,
    FailedPrechecks,
    FailedNoResource,
    FailedController,
}

impl JobStatus {
    pub fn name(self) -> &'static str {
        match self {
            JobStatus::Pending => "PENDING",
            JobStatus::Starting => "STARTING",
            JobStatus::Running => "RUNNING",
            JobStatus::Recovering => "RECOVERING",
            JobStatus::Cancelling => "CANCELLING",
            JobStatus::Succeeded => "SUCCEEDED",
            JobStatus::Cancelled => "CANCELLED",
            JobStatus::Failed => "FAILED",
            JobStatus::FailedSetup => "FAILED_SETUP",
            JobStatus::FailedPrechecks => "FAILED_PRECHECKS",
            JobStatus::FailedNoResource => "FAILED_NO_RESOURCE",
            JobStatus::FailedController => "FAILED_CONTROLLER",
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            JobStatus::Succeeded
                | JobStatus::Cancelled
                | JobStatus::Failed
                | JobStatus::FailedSetup
                | JobStatus::FailedPrechecks
                | JobStatus::FailedNoResource
                | JobStatus::FailedController
        )
    }

    pub fn is_failed(self) -> bool {
        self.is_terminal() && !matches!(self, JobStatus::Succeeded | JobStatus::Cancelled)
    }

    /// The README diagram. Any status may go to FAILED_CONTROLLER ("even another terminal status"). A user cancel is
    /// legal from any non-terminal status; CANCELLING ends in CANCELLED (or in a terminal the job reached first).
    pub fn can_go_to(self, to: JobStatus) -> bool {
        use JobStatus::*;
        if to == FailedController {
            return true;
        }
        match (self, to) {
            (Pending, Starting | Running | Recovering) => true,
            (Starting, Pending | Running | FailedNoResource | FailedPrechecks) => true,
            (Running, Recovering | Succeeded | Failed | FailedSetup) => true,
            (Recovering, Pending | Running | FailedNoResource | FailedPrechecks) => true,
            (Cancelling, Cancelled | Succeeded | Failed | FailedSetup) => true,
            (from, Cancelling) => !from.is_terminal(),
            _ => false,
        }
    }
}

/// `job_lib.JobStatus` as the cluster reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClusterJob {
    Init,
    Pending,
    SettingUp,
    Running,
    FailedDriver,
    Succeeded,
    Failed,
    FailedSetup,
    Cancelled,
}

impl ClusterJob {
    pub fn is_terminal(self) -> bool {
        !matches!(self, ClusterJob::Init | ClusterJob::Pending | ClusterJob::SettingUp | ClusterJob::Running)
    }

    /// `user_code_failure_states()`.
    pub fn is_user_code_failure(self) -> bool {
        matches!(self, ClusterJob::Failed | ClusterJob::FailedSetup)
    }
}

/// Seconds the controller waits after seeing a user-code failure before it asks the cloud about the cluster, so a
/// preemption that killed the job is not mistaken for a program bug (`await asyncio.sleep(5)`).
pub const USER_FAILURE_GRACE_S: f64 = 5.0;
/// `JOB_STATUS_CHECK_GAP_SECONDS`: how often the controller polls.
pub const POLL_GAP_S: f64 = 15.0;
pub const TRANSIENT_MIN_ELAPSED_S: f64 = 60.0;
pub const TRANSIENT_MIN_RETRIES: u32 = 5;

/// What the cloud says about the cluster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cluster {
    Up,
    /// Provisioned but unhealthy or partially gone.
    Init,
    Stopped,
    /// No such cluster (terminated by the provider).
    Gone,
    /// The status query itself failed: says nothing about the cluster.
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observation {
    /// The job's status on the cluster, `None` when it could not be fetched.
    pub job: Option<ClusterJob>,
    /// Read after [`USER_FAILURE_GRACE_S`] when `job` is a user-code failure.
    pub cluster: Cluster,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// The cluster is not UP: preempted or failed.
    Preempted(Cluster),
    /// The cluster is UP and the user program exited non-zero, and the restart budget allows another try.
    UserFailure,
    /// The cluster is UP but the job status stayed unreadable past both transient budgets.
    StatusUnavailable,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    /// Keep polling after [`POLL_GAP_S`].
    Continue,
    /// A transient failure: poll again after this many seconds (do not recover yet).
    Retry { after_s: f64 },
    /// Tear down what is left and relaunch with the strategy.
    Recover(Cause),
    /// The job is finished in this terminal status.
    Done(JobStatus),
}

/// `TransientStatusCheckWindow`: recovery is only triggered once BOTH the elapsed-time and the retry budgets are spent.
#[derive(Clone, Debug)]
struct Window {
    start_s: Option<f64>,
    retries: u32,
    backoff: Option<Backoff>,
}

impl Window {
    fn new() -> Window {
        Window { start_s: None, retries: 0, backoff: None }
    }

    fn reset(&mut self) {
        *self = Window::new();
    }

    fn record_failure(&mut self, now_s: f64) {
        if self.start_s.is_none() {
            self.start_s = Some(now_s);
            self.backoff = Some(Backoff::new(1.0, 5));
        }
    }

    fn exhausted(&self, now_s: f64) -> bool {
        self.start_s.is_some_and(|s| now_s - s >= TRANSIENT_MIN_ELAPSED_S) && self.retries >= TRANSIENT_MIN_RETRIES
    }

    /// Records a retry; the wait never sleeps past the elapsed-time budget (`min(backoff, remaining)`).
    fn next_backoff(&mut self, now_s: f64) -> f64 {
        self.retries += 1;
        let b = self.backoff.as_mut().map_or(1.0, |b| b.next(0.0));
        let remaining = TRANSIENT_MIN_ELAPSED_S - (now_s - self.start_s.unwrap_or(now_s));
        if remaining > 0.0 {
            b.min(remaining)
        } else {
            b
        }
    }
}

/// One managed job (one task) under the controller's eye.
#[derive(Clone, Debug)]
pub struct Monitor {
    num_nodes: u32,
    cfg: JobRecovery,
    budget: RestartBudget,
    window: Window,
    status: JobStatus,
    recoveries: u32,
    history: Vec<JobStatus>,
}

impl Monitor {
    pub fn new(num_nodes: u32, cfg: JobRecovery) -> Monitor {
        Monitor {
            num_nodes,
            cfg,
            budget: RestartBudget::default(),
            window: Window::new(),
            status: JobStatus::Pending,
            recoveries: 0,
            history: vec![JobStatus::Pending],
        }
    }

    pub fn status(&self) -> JobStatus {
        self.status
    }

    pub fn recoveries(&self) -> u32 {
        self.recoveries
    }

    pub fn history(&self) -> &[JobStatus] {
        &self.history
    }

    /// Moves to `to` if the diagram allows it.
    pub fn transition(&mut self, to: JobStatus) -> Result<(), String> {
        if !self.status.can_go_to(to) {
            return Err(format!("managed job: {} -> {} is not a legal transition", self.status.name(), to.name()));
        }
        self.status = to;
        self.history.push(to);
        Ok(())
    }

    /// The controller picked the job up and is launching a cluster.
    pub fn launching(&mut self) -> Result<(), String> {
        self.transition(JobStatus::Starting)
    }

    /// The job is submitted and running on the cluster. After a recovery this completes it and counts it.
    pub fn launched(&mut self) -> Result<(), String> {
        let was_recovering = self.status == JobStatus::Recovering;
        self.transition(JobStatus::Running)?;
        if was_recovering {
            self.recoveries += 1;
        }
        self.window.reset();
        Ok(())
    }

    /// No resources anywhere (STARTING or RECOVERING -> FAILED_NO_RESOURCE).
    pub fn launch_failed(&mut self, prechecks: bool) -> Result<(), String> {
        self.transition(if prechecks { JobStatus::FailedPrechecks } else { JobStatus::FailedNoResource })
    }

    pub fn cancel(&mut self) -> Result<(), String> {
        self.transition(JobStatus::Cancelling)?;
        self.transition(JobStatus::Cancelled)
    }

    /// The preemption-detection state machine: one observation in, one action out, mirroring the controller's loop.
    ///
    /// 1. The job SUCCEEDED: done.
    /// 2. A single-node job whose status is non-terminal is healthy; the cluster is not even asked.
    /// 3. Otherwise the cluster status decides. A failed query is transient and retried until both budgets are spent.
    /// 4. A cluster that is not UP is preempted or failed: recover (job status RECOVERING).
    /// 5. A cluster that is UP: a non-terminal job is fine (multi-node); a user-code failure is retried only while
    ///    `should_restart_on_failure` allows, else FAILED or FAILED_SETUP; an unreadable status is retried and then
    ///    recovered; anything else is FAILED_CONTROLLER.
    pub fn step(&mut self, now_s: f64, obs: &Observation, exit_codes: &[i32]) -> Result<Action, String> {
        if self.status != JobStatus::Running {
            return Err(format!("monitor.step: the job is {}, only a RUNNING job is monitored", self.status.name()));
        }
        if obs.job == Some(ClusterJob::Succeeded) {
            self.window.reset();
            self.transition(JobStatus::Succeeded)?;
            return Ok(Action::Done(JobStatus::Succeeded));
        }
        if let Some(j) = obs.job {
            if !j.is_terminal() && self.num_nodes == 1 {
                self.window.reset();
                return Ok(Action::Continue);
            }
        }
        match obs.cluster {
            Cluster::Unknown => {
                self.window.record_failure(now_s);
                if self.window.exhausted(now_s) {
                    self.transition(JobStatus::FailedController)?;
                    return Ok(Action::Done(JobStatus::FailedController));
                }
                Ok(Action::Retry { after_s: self.window.next_backoff(now_s) })
            }
            Cluster::Up => self.cluster_up(now_s, obs.job, exit_codes),
            gone_or_sick => {
                self.window.reset();
                self.transition(JobStatus::Recovering)?;
                Ok(Action::Recover(Cause::Preempted(gone_or_sick)))
            }
        }
    }

    fn cluster_up(&mut self, now_s: f64, job: Option<ClusterJob>, exit_codes: &[i32]) -> Result<Action, String> {
        match job {
            Some(j) if !j.is_terminal() => {
                self.window.reset();
                Ok(Action::Continue)
            }
            Some(j) if j.is_user_code_failure() || j == ClusterJob::FailedDriver => {
                self.window.reset();
                if self.budget.should_restart(&self.cfg, exit_codes) {
                    self.transition(JobStatus::Recovering)?;
                    return Ok(Action::Recover(Cause::UserFailure));
                }
                let to = if j == ClusterJob::FailedSetup { JobStatus::FailedSetup } else { JobStatus::Failed };
                self.transition(to)?;
                Ok(Action::Done(to))
            }
            Some(_) => {
                self.transition(JobStatus::FailedController)?;
                Ok(Action::Done(JobStatus::FailedController))
            }
            None => {
                self.window.record_failure(now_s);
                if self.window.exhausted(now_s) {
                    self.window.reset();
                    self.transition(JobStatus::Recovering)?;
                    return Ok(Action::Recover(Cause::StatusUnavailable));
                }
                Ok(Action::Retry { after_s: self.window.next_backoff(now_s) })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recovery::Strategy;

    fn running(nodes: u32, max_restarts: u32) -> Monitor {
        let mut m = Monitor::new(
            nodes,
            JobRecovery { strategy: Strategy::Failover, max_restarts_on_errors: max_restarts, recover_on_exit_codes: vec![33] },
        );
        m.launching().unwrap();
        m.launched().unwrap();
        m
    }

    fn obs(job: Option<ClusterJob>, cluster: Cluster) -> Observation {
        Observation { job, cluster }
    }

    #[test]
    fn the_readme_diagram_is_the_transition_table() {
        use JobStatus::*;
        for (a, b) in [
            (Pending, Starting),
            (Starting, Running),
            (Running, Recovering),
            (Recovering, Running),
            (Running, Succeeded),
            (Starting, FailedNoResource),
            (Recovering, FailedPrechecks),
            (Running, Cancelling),
            (Cancelling, Cancelled),
        ] {
            assert!(a.can_go_to(b), "{a:?} -> {b:?}");
        }
        for (a, b) in [(Running, Pending), (Succeeded, Running), (Cancelled, Cancelling), (Pending, Succeeded), (Succeeded, Failed)] {
            assert!(!a.can_go_to(b), "{a:?} -> {b:?}");
        }
        assert!(Succeeded.can_go_to(FailedController), "any status can reach FAILED_CONTROLLER");
        assert!(Failed.is_failed() && !Succeeded.is_failed() && !Cancelled.is_failed() && !Running.is_terminal());
    }

    #[test]
    fn a_vanished_cluster_is_a_preemption_and_recovery_completes_it() {
        let mut m = running(1, 0);
        assert_eq!(m.step(15.0, &obs(Some(ClusterJob::Running), Cluster::Up), &[]).unwrap(), Action::Continue);
        // The single-node shortcut: a live job status means the cluster is not asked about at all.
        assert_eq!(m.step(30.0, &obs(Some(ClusterJob::Running), Cluster::Gone), &[]).unwrap(), Action::Continue);
        // The job status is unreadable and the cluster is gone: preempted.
        let a = m.step(45.0, &obs(None, Cluster::Gone), &[]).unwrap();
        assert_eq!(a, Action::Recover(Cause::Preempted(Cluster::Gone)));
        assert_eq!(m.status(), JobStatus::Recovering);
        assert!(m.step(60.0, &obs(None, Cluster::Up), &[]).is_err(), "only RUNNING jobs are monitored");
        m.launched().unwrap();
        assert_eq!((m.status(), m.recoveries()), (JobStatus::Running, 1));
        assert_eq!(m.history(), &[JobStatus::Pending, JobStatus::Starting, JobStatus::Running, JobStatus::Recovering, JobStatus::Running]);
    }

    #[test]
    fn stopped_or_init_clusters_are_preempted_too() {
        for c in [Cluster::Init, Cluster::Stopped] {
            let mut m = running(1, 0);
            assert_eq!(m.step(0.0, &obs(None, c), &[]).unwrap(), Action::Recover(Cause::Preempted(c)));
        }
    }

    #[test]
    fn multi_node_jobs_are_checked_against_the_cluster_even_when_the_job_looks_alive() {
        let mut m = running(2, 0);
        assert_eq!(
            m.step(0.0, &obs(Some(ClusterJob::Running), Cluster::Init), &[]).unwrap(),
            Action::Recover(Cause::Preempted(Cluster::Init))
        );
        let mut ok = running(2, 0);
        assert_eq!(ok.step(0.0, &obs(Some(ClusterJob::Running), Cluster::Up), &[]).unwrap(), Action::Continue);
    }

    #[test]
    fn user_failures_follow_the_restart_budget_and_exit_codes() {
        let mut m = running(1, 1);
        let fail = obs(Some(ClusterJob::Failed), Cluster::Up);
        assert_eq!(
            m.step(0.0, &fail, &[1]).unwrap(),
            Action::Recover(Cause::UserFailure),
            "first failure is within max_restarts_on_errors = 1"
        );
        m.launched().unwrap();
        assert_eq!(m.step(0.0, &fail, &[1]).unwrap(), Action::Done(JobStatus::Failed), "second exceeds it");
        let mut setup = running(1, 0);
        assert_eq!(setup.step(0.0, &obs(Some(ClusterJob::FailedSetup), Cluster::Up), &[2]).unwrap(), Action::Done(JobStatus::FailedSetup));
        let mut coded = running(1, 0);
        assert_eq!(coded.step(0.0, &fail, &[33]).unwrap(), Action::Recover(Cause::UserFailure), "recover_on_exit_codes: 33");
        // A user failure on a cluster that is actually gone is a preemption, not a program bug.
        let mut gone = running(1, 0);
        assert_eq!(
            gone.step(0.0, &obs(Some(ClusterJob::Failed), Cluster::Gone), &[]).unwrap(),
            Action::Recover(Cause::Preempted(Cluster::Gone))
        );
    }

    #[test]
    fn success_cancel_and_unexpected_statuses() {
        let mut m = running(1, 0);
        assert_eq!(m.step(0.0, &obs(Some(ClusterJob::Succeeded), Cluster::Up), &[]).unwrap(), Action::Done(JobStatus::Succeeded));
        assert!(m.status().is_terminal());
        let mut c = running(1, 0);
        c.cancel().unwrap();
        assert_eq!(c.status(), JobStatus::Cancelled);
        assert!(c.cancel().is_err(), "a terminal job cannot be cancelled again");
        let mut odd = running(1, 0);
        assert_eq!(odd.step(0.0, &obs(Some(ClusterJob::Cancelled), Cluster::Up), &[]).unwrap(), Action::Done(JobStatus::FailedController));
        let mut nr = Monitor::new(1, JobRecovery::default());
        nr.launching().unwrap();
        nr.launch_failed(false).unwrap();
        assert_eq!(nr.status(), JobStatus::FailedNoResource);
    }

    #[test]
    fn an_unreadable_status_needs_both_budgets_before_it_recovers() {
        let mut m = running(1, 0);
        let blind = obs(None, Cluster::Up);
        // Retries are cheap: five of them in a few seconds do not recover, because 60 s have not passed.
        let mut t = 0.0;
        for _ in 0..6 {
            assert!(matches!(m.step(t, &blind, &[]).unwrap(), Action::Retry { .. }), "t = {t}");
            t += 2.0;
        }
        // 60 s elapsed and >= 5 retries: recover, and the cluster is not torn down for a blip before that.
        assert_eq!(m.step(61.0, &blind, &[]).unwrap(), Action::Recover(Cause::StatusUnavailable));
        // Time alone is not enough: one retry only, 100 s later.
        let mut slow = running(1, 0);
        assert!(matches!(slow.step(0.0, &blind, &[]).unwrap(), Action::Retry { .. }));
        assert!(matches!(slow.step(100.0, &blind, &[]).unwrap(), Action::Retry { .. }), "retries = 1 < 5");
    }

    #[test]
    fn a_failing_cloud_query_is_retried_and_a_good_read_resets_the_window() {
        let mut m = running(1, 0);
        let q = obs(None, Cluster::Unknown);
        let Action::Retry { after_s } = m.step(0.0, &q, &[]).unwrap() else { panic!() };
        assert_eq!(after_s, 1.0, "Backoff(1) first gap");
        assert!(matches!(m.step(10.0, &q, &[]).unwrap(), Action::Retry { .. }));
        assert_eq!(m.step(15.0, &obs(Some(ClusterJob::Running), Cluster::Up), &[]).unwrap(), Action::Continue);
        let Action::Retry { after_s } = m.step(500.0, &q, &[]).unwrap() else { panic!() };
        assert_eq!(after_s, 1.0, "a fresh window after the reset");
        // Never recovers (and never kills a healthy cluster) on an unknown cluster: it escalates to the controller.
        let mut e = running(1, 0);
        for i in 0..5 {
            e.step(f64::from(i), &q, &[]).unwrap();
        }
        assert_eq!(e.step(70.0, &q, &[]).unwrap(), Action::Done(JobStatus::FailedController));
    }
}
