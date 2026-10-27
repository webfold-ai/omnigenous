//! The execution boundary: how a run is started on a place, watched and stopped, and its result collected.
//!
//! [`ProviderRunner`] is the seam a live Modal, RunPod or DigitalOcean client would implement. None is written here: there
//! are no credentials in this repository, and in the platform outbound HTTP goes through `safe-fetch` in a hosting-runtime
//! job, never from this crate. What exists:
//!
//! * [`ProcessRunner`]: `local` and `ssh`, the two providers that go through this trait. It runs the argv to completion at launch
//!   (the process is synchronous), so `poll` reports a terminal state at once. `slurm`, `k8s` and `primeintellect` are not behind
//!   this trait: each is a run function in [`crate::providers`] called from [`crate::runner`], tested against fakes only.
//! * [`FakeProvider`]: a deterministic in-memory runner with a scripted timeline, including preemption, so the control flow
//!   around a provider (poll loop, timeout and stop, preemption) is tested without a network. It has no clock: time passes
//!   by polls.
//! * [`drive`]: the poll loop, the timeout-then-stop rule and the preemption report, written once against the trait.
//!
//! What each live client would need is in docs/substrates.md, "Provider clients: what each would call".

use crate::runner::{run_over_transport, RunResult};
use crate::transport::{RusshTransport, SshTarget};
use crate::Res;
use std::path::PathBuf;

#[derive(Clone, Debug, PartialEq)]
pub struct LaunchSpec {
    pub arm: String,
    pub seed: i64,
    /// Already expanded (`{seed}`, `${VAR}`).
    pub argv: Vec<String>,
    /// `Some` = run over ssh on this host.
    pub host: Option<String>,
    pub timeout_s: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RunHandle(pub String);

#[derive(Clone, Debug, PartialEq)]
pub enum RunStatus {
    Pending,
    Running {
        elapsed_s: f64,
    },
    Succeeded,
    Failed {
        exit_code: i64,
    },
    /// The place took the machine back (spot). The run did not finish; the caller decides whether to relaunch.
    Preempted,
    /// Stopped on request.
    Stopped,
}

impl RunStatus {
    pub fn is_terminal(&self) -> bool {
        !matches!(self, RunStatus::Pending | RunStatus::Running { .. })
    }
}

pub trait ProviderRunner {
    fn name(&self) -> &str;
    fn launch(&mut self, spec: &LaunchSpec) -> Res<RunHandle>;
    fn poll(&mut self, h: &RunHandle) -> Res<RunStatus>;
    /// Idempotent: stopping a finished run is not an error.
    fn stop(&mut self, h: &RunHandle) -> Res<()>;
    /// Valid once the status is terminal.
    fn collect(&mut self, h: &RunHandle) -> Res<RunResult>;
}

// ---- local and ssh ----------------------------------------------------------------------------------

pub struct ProcessRunner {
    cwd: PathBuf,
    /// The ssh target for launches with a `host` (see [`ProcessRunner::with_ssh`]).
    ssh: Option<(SshTarget, bool)>,
    done: Vec<(RunHandle, RunResult)>,
    next: u64,
}

impl ProcessRunner {
    pub fn new(cwd: PathBuf) -> ProcessRunner {
        ProcessRunner { cwd, ssh: None, done: vec![], next: 0 }
    }

    /// Launches with a `host` run over ssh on this target (its host is replaced by the spec's `[user@]host`); `insecure` accepts an unpinned host key.
    pub fn with_ssh(mut self, target: SshTarget, insecure: bool) -> ProcessRunner {
        self.ssh = Some((target, insecure));
        self
    }
}

impl ProviderRunner for ProcessRunner {
    fn name(&self) -> &str {
        "process"
    }

    fn launch(&mut self, spec: &LaunchSpec) -> Res<RunHandle> {
        let timeout = std::time::Duration::from_secs(spec.timeout_s);
        let res = match &spec.host {
            Some(h) => {
                let (base, insecure) =
                    self.ssh.as_ref().ok_or("a launch with a host needs ProcessRunner::with_ssh (user, auth, host key)")?;
                let (user, host) = crate::spec::host_parts(h);
                let mut target = base.clone();
                target.host = host.to_string();
                if let Some(u) = user {
                    target.user = u.to_string();
                }
                run_over_transport(&RusshTransport::new(*insecure), &target, &spec.argv, spec.seed, timeout)
            }
            None => {
                let mut r = crate::runner::spawn_and_wait(&spec.argv, spec.seed, &self.cwd, timeout);
                r.argv = spec.argv.clone();
                r
            }
        };
        self.next += 1;
        let h = RunHandle(format!("process-{}", self.next));
        self.done.push((h.clone(), res));
        Ok(h)
    }

    fn poll(&mut self, h: &RunHandle) -> Res<RunStatus> {
        let r = self.done.iter().find(|(x, _)| x == h).map(|(_, r)| r).ok_or("unknown handle")?;
        Ok(if r.exit_code == 0 { RunStatus::Succeeded } else { RunStatus::Failed { exit_code: r.exit_code } })
    }

    fn stop(&mut self, _: &RunHandle) -> Res<()> {
        Ok(())
    }

    fn collect(&mut self, h: &RunHandle) -> Res<RunResult> {
        self.done.iter().find(|(x, _)| x == h).map(|(_, r)| r.clone()).ok_or_else(|| "unknown handle".to_string())
    }
}

// ---- the fake ---------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum FakeOutcome {
    Success {
        stdout: String,
    },
    Fail {
        exit_code: i64,
    },
    /// The machine is taken back after this many `Running` polls.
    Preempt {
        after_running_polls: u32,
    },
}

/// A scripted timeline: `pending_polls` polls say Pending, then `running_polls` say Running (each advancing
/// `step_s` of elapsed time), then the outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct FakeScript {
    pub pending_polls: u32,
    pub running_polls: u32,
    pub step_s: f64,
    pub outcome: FakeOutcome,
}

struct FakeRun {
    script: FakeScript,
    polls: u32,
    stopped: bool,
    spec: LaunchSpec,
}

pub struct FakeProvider {
    scripts: Vec<FakeScript>,
    runs: Vec<(RunHandle, FakeRun)>,
    /// Every call, in order, as `"launch arm"`, `"poll h"`, `"stop h"`, `"collect h"`.
    pub calls: Vec<String>,
}

impl FakeProvider {
    /// Each launch takes the next script; the last one repeats.
    pub fn new(scripts: Vec<FakeScript>) -> FakeProvider {
        FakeProvider { scripts, runs: vec![], calls: vec![] }
    }

    fn run(&mut self, h: &RunHandle) -> Res<&mut FakeRun> {
        self.runs.iter_mut().find(|(x, _)| x == h).map(|(_, r)| r).ok_or_else(|| format!("unknown handle {}", h.0))
    }
}

impl ProviderRunner for FakeProvider {
    fn name(&self) -> &str {
        "fake"
    }

    fn launch(&mut self, spec: &LaunchSpec) -> Res<RunHandle> {
        self.calls.push(format!("launch {}", spec.arm));
        let n = self.runs.len();
        let script = self.scripts.get(n).or(self.scripts.last()).cloned().ok_or("no script")?;
        let h = RunHandle(format!("fake-{}", n + 1));
        self.runs.push((h.clone(), FakeRun { script, polls: 0, stopped: false, spec: spec.clone() }));
        Ok(h)
    }

    fn poll(&mut self, h: &RunHandle) -> Res<RunStatus> {
        self.calls.push(format!("poll {}", h.0));
        let r = self.run(h)?;
        if r.stopped {
            return Ok(RunStatus::Stopped);
        }
        r.polls += 1;
        let (p, run) = (r.script.pending_polls, r.script.running_polls);
        Ok(if r.polls <= p {
            RunStatus::Pending
        } else if r.polls <= p + run {
            let k = r.polls - p;
            if let FakeOutcome::Preempt { after_running_polls } = r.script.outcome {
                if k > after_running_polls {
                    return Ok(RunStatus::Preempted);
                }
            }
            RunStatus::Running { elapsed_s: f64::from(k) * r.script.step_s }
        } else {
            match &r.script.outcome {
                FakeOutcome::Success { .. } => RunStatus::Succeeded,
                FakeOutcome::Fail { exit_code } => RunStatus::Failed { exit_code: *exit_code },
                FakeOutcome::Preempt { .. } => RunStatus::Preempted,
            }
        })
    }

    fn stop(&mut self, h: &RunHandle) -> Res<()> {
        self.calls.push(format!("stop {}", h.0));
        self.run(h)?.stopped = true;
        Ok(())
    }

    fn collect(&mut self, h: &RunHandle) -> Res<RunResult> {
        self.calls.push(format!("collect {}", h.0));
        let r = self.run(h)?;
        let seconds = f64::from(r.polls.saturating_sub(r.script.pending_polls).min(r.script.running_polls)) * r.script.step_s;
        let (exit_code, stdout) = if r.stopped {
            (124, String::new())
        } else {
            match &r.script.outcome {
                FakeOutcome::Success { stdout } => (0, stdout.clone()),
                FakeOutcome::Fail { exit_code } => (*exit_code, String::new()),
                FakeOutcome::Preempt { .. } => (143, String::new()),
            }
        };
        Ok(RunResult { exit_code, stdout, stderr: String::new(), seconds, argv: r.spec.argv.clone() })
    }
}

// ---- the loop ---------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Driven {
    pub result: RunResult,
    pub preempted: bool,
    pub timed_out: bool,
    pub polls: u32,
}

/// Launches, polls until a terminal status, stops the run if it outlives `timeout_s` (exit code 124, as the process
/// runner does), and collects. `sleep` is called between polls with the interval, so a real client sleeps and a test
/// does nothing. `max_polls` bounds the loop whatever the provider says.
pub fn drive(
    r: &mut dyn ProviderRunner,
    spec: &LaunchSpec,
    poll_interval_s: f64,
    max_polls: u32,
    sleep: &mut dyn FnMut(f64),
) -> Res<Driven> {
    let h = r.launch(spec)?;
    let (mut polls, mut timed_out) = (0, false);
    let status = loop {
        polls += 1;
        let st = r.poll(&h)?;
        if st.is_terminal() {
            break st;
        }
        let over = matches!(st, RunStatus::Running { elapsed_s } if elapsed_s > spec.timeout_s as f64) || polls >= max_polls;
        if over {
            timed_out = true;
            r.stop(&h)?;
            break RunStatus::Stopped;
        }
        sleep(poll_interval_s);
    };
    let mut result = r.collect(&h)?;
    if timed_out {
        result.exit_code = 124;
        result.stderr.push_str("\ntimeout\n");
    }
    Ok(Driven { result, preempted: status == RunStatus::Preempted, timed_out, polls })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(timeout_s: u64) -> LaunchSpec {
        LaunchSpec { arm: "a".into(), seed: 1, argv: vec!["x".into()], host: None, timeout_s }
    }

    fn script(pending: u32, running: u32, outcome: FakeOutcome) -> FakeScript {
        FakeScript { pending_polls: pending, running_polls: running, step_s: 10.0, outcome }
    }

    #[test]
    fn a_successful_run_is_launched_polled_and_collected_in_order() {
        let mut f = FakeProvider::new(vec![script(2, 3, FakeOutcome::Success { stdout: "PTYK_METRICS {\"m\": 1}".into() })]);
        let mut slept = Vec::new();
        let d = drive(&mut f, &spec(3600), 5.0, 100, &mut |s| slept.push(s)).unwrap();
        assert_eq!((d.result.exit_code, d.preempted, d.timed_out), (0, false, false));
        assert_eq!(d.result.seconds, 30.0, "three running polls of 10 s");
        assert_eq!(d.polls, 6);
        assert_eq!(f.calls[0], "launch a");
        assert_eq!(f.calls.last().unwrap(), "collect fake-1");
        assert!(!f.calls.iter().any(|c| c.starts_with("stop")));
        assert_eq!(slept, vec![5.0; 5], "sleeps between polls only, not after the terminal one");
    }

    #[test]
    fn a_failing_run_reports_its_exit_code() {
        let mut f = FakeProvider::new(vec![script(0, 1, FakeOutcome::Fail { exit_code: 3 })]);
        let d = drive(&mut f, &spec(3600), 1.0, 100, &mut |_| {}).unwrap();
        assert_eq!(d.result.exit_code, 3);
    }

    #[test]
    fn a_run_that_outlives_its_timeout_is_stopped_and_reports_124() {
        let mut f = FakeProvider::new(vec![script(0, 1000, FakeOutcome::Success { stdout: String::new() })]);
        let d = drive(&mut f, &spec(35), 1.0, 1000, &mut |_| {}).unwrap();
        assert!(d.timed_out);
        assert_eq!(d.result.exit_code, 124);
        assert!(d.result.stderr.contains("timeout"));
        assert!(f.calls.iter().any(|c| c == "stop fake-1"), "{:?}", f.calls);
        // And a provider that never says anything terminal is bounded by max_polls.
        let mut g = FakeProvider::new(vec![script(1000, 0, FakeOutcome::Success { stdout: String::new() })]);
        let d = drive(&mut g, &spec(3600), 1.0, 7, &mut |_| {}).unwrap();
        assert!(d.timed_out && d.polls == 7);
    }

    #[test]
    fn preemption_is_reported_not_retried_and_a_relaunch_takes_the_next_script() {
        let mut f = FakeProvider::new(vec![
            script(0, 10, FakeOutcome::Preempt { after_running_polls: 2 }),
            script(0, 3, FakeOutcome::Success { stdout: "ok".into() }),
        ]);
        let first = drive(&mut f, &spec(3600), 1.0, 100, &mut |_| {}).unwrap();
        assert!(first.preempted && !first.timed_out);
        assert_ne!(first.result.exit_code, 0);
        let second = drive(&mut f, &spec(3600), 1.0, 100, &mut |_| {}).unwrap();
        assert!(!second.preempted);
        assert_eq!((second.result.exit_code, second.result.stdout.as_str()), (0, "ok"));
        assert_eq!(f.calls.iter().filter(|c| c.starts_with("launch")).count(), 2);
    }

    #[test]
    fn the_fake_is_deterministic() {
        let run = || {
            let mut f = FakeProvider::new(vec![script(1, 4, FakeOutcome::Success { stdout: "x".into() })]);
            let d = drive(&mut f, &spec(3600), 1.0, 100, &mut |_| {}).unwrap();
            (d, f.calls)
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn the_process_runner_runs_local_commands() {
        let mut p = ProcessRunner::new(PathBuf::from("/"));
        let s = LaunchSpec {
            arm: "a".into(),
            seed: 7,
            argv: vec!["/bin/sh".into(), "-c".into(), "echo hi; echo seed=$PTYK_SEED; exit 2".into()],
            host: None,
            timeout_s: 10,
        };
        let d = drive(&mut p, &s, 0.0, 10, &mut |_| {}).unwrap();
        assert_eq!(d.result.exit_code, 2);
        assert_eq!(d.result.stdout, "hi\nseed=7\n");
        let ok = LaunchSpec { argv: vec!["/bin/sh".into(), "-c".into(), "exit 0".into()], ..s.clone() };
        assert_eq!(drive(&mut p, &ok, 0.0, 10, &mut |_| {}).unwrap().result.exit_code, 0);
    }
}
