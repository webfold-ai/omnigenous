//! Slurm over a login node. Renders an sbatch script, submits it with `sbatch --parsable`, polls `squeue` and `sacct` until the job is
//! in a terminal state, fetches the job log, and maps the Slurm state to the harness exit codes. Everything goes through a
//! [`Transport`] (ssh to the login node), so the control flow is tested with a scripted fake and a fake clock.
//!
//! Billing: the seconds are sacct's `Elapsed` (what the scheduler accounted for the allocation), not the harness's wall clock. Queue
//! time is not in it. If sacct has nothing for the job the wall time since submission is used and the report says so.
//!
//! Exit codes: COMPLETED 0; FAILED the job's own exit code (a signal `0:S` is 128+S, `0:0` is 1); TIMEOUT and DEADLINE 124 (the code the
//! local runner uses for its own timeout); CANCELLED [`EXIT_CANCELLED`]; NODE_FAIL [`EXIT_NODE_FAIL`]; OUT_OF_MEMORY [`EXIT_OOM`];
//! BOOT_FAIL [`EXIT_BOOT_FAIL`]; PREEMPTED [`EXIT_PREEMPTED`]; a state this code does not know [`EXIT_UNKNOWN`]; a job that could
//! not be submitted 127 (the runner's "cannot start"). 140 to 146 are chosen to collide with neither shell codes (126 to 128) nor signal codes (129 to 159 as
//! 128+S are only produced for `FAILED` rows), and they are documented in docs/PROVIDERS.md.

use super::Clock;
use crate::runner::{shell_quote, RunResult};
use crate::transport::{ExecOutput, SshTarget, Transport};
use crate::Res;
use std::time::Duration;

pub const EXIT_TIMEOUT: i64 = 124;
pub const EXIT_CANCELLED: i64 = 140;
pub const EXIT_NODE_FAIL: i64 = 141;
pub const EXIT_OOM: i64 = 142;
pub const EXIT_BOOT_FAIL: i64 = 143;
pub const EXIT_PREEMPTED: i64 = 144;
pub const EXIT_UNKNOWN: i64 = 145;
/// The poll loop gave up: the job vanished from squeue and sacct never reported a terminal state.
pub const EXIT_LOST: i64 = 146;

#[derive(Clone, Debug, PartialEq)]
pub struct SlurmJob {
    pub name: String,
    pub partition: String,
    /// `gpu:H100:1`, or the AMD form `gpu:mi300x:1`. `None` for a CPU job.
    pub gres: Option<String>,
    /// `HH:MM:SS`, `D-HH:MM:SS` or minutes.
    pub time_limit: String,
    pub cpus: u32,
    /// `64G`, `512M`, or a plain number of megabytes.
    pub mem: Option<String>,
    pub account: Option<String>,
    pub command: Vec<String>,
    pub seed: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SlurmConfig {
    pub poll_s: f64,
    /// The harness's own limit on how long it waits for a terminal state, queue time included. On expiry the job is `scancel`led.
    pub harness_timeout_s: f64,
    /// How many polls in a row may find the job in neither squeue nor a terminal sacct row before it is declared lost.
    pub lost_polls: u32,
    /// Consecutive transport failures tolerated while polling.
    pub max_transport_errors: u32,
    pub log_tail_bytes: u64,
}

impl Default for SlurmConfig {
    fn default() -> Self {
        SlurmConfig { poll_s: 15.0, harness_timeout_s: 3600.0, lost_polls: 8, max_transport_errors: 5, log_tail_bytes: 4 * 1024 * 1024 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SlurmOutcome {
    pub run: RunResult,
    pub job_id: Option<String>,
    /// The terminal Slurm state, as sacct or squeue gave it (`COMPLETED`, `FAILED`, ...).
    pub state: Option<String>,
    /// sacct's Elapsed in seconds, when sacct reported one. `run.seconds` is this, else the wall time.
    pub elapsed_s: Option<f64>,
}

// ---- script rendering --------------------------------------------------------------------------------------

/// A value that ends up raw on a `#SBATCH` line. Slurm reads these lines itself, not a shell, but a newline would end the directive and
/// start a new line the shell then runs, so only a conservative character set is accepted.
fn directive(what: &str, v: &str, extra: &str) -> Res<String> {
    if v.is_empty() || !v.bytes().all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c) || extra.as_bytes().contains(&c)) {
        return Err(format!("slurm {what} '{v}': only letters, digits and _ . - {extra} are allowed"));
    }
    Ok(v.to_string())
}

pub fn log_name(job_id: &str) -> String {
    format!("ptyk-slurm-{job_id}.log")
}

/// The sbatch script. The arm's argv is quoted word by word with POSIX single quotes; `PTYK_SEED` is exported before it runs.
pub fn render_script(job: &SlurmJob) -> Res<String> {
    if job.command.is_empty() {
        return Err("slurm job without a command".into());
    }
    if job.cpus == 0 {
        return Err("slurm cpus must be >= 1".into());
    }
    let mut s = String::from("#!/bin/bash\n");
    let mut d = |flag: &str, val: String| s.push_str(&format!("#SBATCH --{flag}={val}\n"));
    d("job-name", directive("job name", &job.name, "")?);
    d("partition", directive("partition", &job.partition, ",")?);
    if let Some(g) = &job.gres {
        d("gres", directive("gres", g, ":,=")?);
    }
    d("time", directive("time limit", &job.time_limit, ":")?);
    d("cpus-per-task", job.cpus.to_string());
    if let Some(m) = &job.mem {
        d("mem", directive("mem", m, "")?);
    }
    if let Some(a) = &job.account {
        d("account", directive("account", a, "")?);
    }
    d("output", "ptyk-slurm-%j.log".to_string());
    d("open-mode", "truncate".to_string());
    s.push_str("set -u\n");
    s.push_str(&format!("export PTYK_SEED={}\n", job.seed));
    s.push_str(&format!("exec {}\n", job.command.iter().map(|a| shell_quote(a)).collect::<Vec<_>>().join(" ")));
    Ok(s)
}

/// The command that submits `script`: the script is one single-quoted word fed to sbatch on stdin, so nothing in it is interpreted by the
/// login shell.
pub fn submit_command(script: &str) -> String {
    format!("printf '%s' {} | sbatch --parsable", shell_quote(script))
}

// ---- parsing -----------------------------------------------------------------------------------------------

/// `sbatch --parsable` prints `ID` or `ID;cluster`.
pub fn parse_job_id(stdout: &str) -> Res<String> {
    let first = stdout.lines().map(str::trim).find(|l| !l.is_empty()).ok_or("sbatch printed nothing")?;
    let id = first.split(';').next().unwrap_or("");
    if id.is_empty() || !id.bytes().all(|c| c.is_ascii_digit()) {
        return Err(format!("cannot read a job id from sbatch output '{first}'"));
    }
    Ok(id.to_string())
}

/// `[D-][HH:]MM:SS[.fff]` or plain seconds, as sacct prints Elapsed.
pub fn parse_elapsed(s: &str) -> Option<f64> {
    let s = s.trim();
    let (days, rest) = match s.split_once('-') {
        Some((d, r)) => (d.parse::<f64>().ok()?, r),
        None => (0.0, s),
    };
    let parts: Vec<f64> = rest.split(':').map(|p| p.parse::<f64>().ok()).collect::<Option<_>>()?;
    let secs = match parts.as_slice() {
        [s] => *s,
        [m, s] => m * 60.0 + s,
        [h, m, s] => h * 3600.0 + m * 60.0 + s,
        _ => return None,
    };
    (secs >= 0.0 && days >= 0.0).then_some(days * 86400.0 + secs)
}

#[derive(Clone, Debug, PartialEq)]
pub struct SacctRow {
    pub state: String,
    /// `N:S` as printed.
    pub exit_code: String,
    pub elapsed_s: Option<f64>,
}

/// The first row of `sacct -j ID -n -P -X -o State,ExitCode,Elapsed` (`-X`: the allocation only, not its steps). State may carry a suffix
/// (`CANCELLED by 1000`); only the first word is kept.
pub fn parse_sacct(stdout: &str) -> Option<SacctRow> {
    let line = stdout.lines().map(str::trim).find(|l| !l.is_empty())?;
    let mut f = line.split('|');
    let state = f.next()?.split_whitespace().next()?.to_string();
    let exit_code = f.next().unwrap_or("").trim().to_string();
    let elapsed_s = f.next().and_then(parse_elapsed);
    Some(SacctRow { state, exit_code, elapsed_s })
}

/// States after which the job will not run again.
pub fn is_terminal(state: &str) -> bool {
    matches!(
        state,
        "COMPLETED" | "FAILED" | "TIMEOUT" | "CANCELLED" | "NODE_FAIL" | "OUT_OF_MEMORY" | "BOOT_FAIL" | "DEADLINE" | "PREEMPTED"
    )
}

/// `N:S` to the exit code a FAILED job gets.
fn failed_code(exit: &str) -> i64 {
    let (n, sig) = exit.split_once(':').map_or((exit, "0"), |(a, b)| (a, b));
    let n: i64 = n.trim().parse().unwrap_or(0);
    let sig: i64 = sig.trim().parse().unwrap_or(0);
    if n > 0 {
        n
    } else if sig > 0 {
        128 + sig
    } else {
        1
    }
}

/// Slurm state (and its `N:S` exit code) to the harness exit code.
pub fn map_state(state: &str, exit: &str) -> i64 {
    match state {
        "COMPLETED" => 0,
        "FAILED" => failed_code(exit),
        "TIMEOUT" | "DEADLINE" => EXIT_TIMEOUT,
        "CANCELLED" => EXIT_CANCELLED,
        "NODE_FAIL" => EXIT_NODE_FAIL,
        "OUT_OF_MEMORY" => EXIT_OOM,
        "BOOT_FAIL" => EXIT_BOOT_FAIL,
        "PREEMPTED" => EXIT_PREEMPTED,
        _ => EXIT_UNKNOWN,
    }
}

/// `HH:MM:SS` for a limit in seconds, rounded up to whole minutes (Slurm resolves to the minute).
pub fn time_limit_of(seconds: u64) -> String {
    let m = seconds.div_ceil(60).max(1);
    format!("{:02}:{:02}:00", m / 60, m % 60)
}

/// The job an arm describes: the `slurm:` block, with `gres`, `cpus`, `mem` and the time limit defaulted from `hardware` and `timeout_s`.
pub fn job_for_arm(arm: &crate::spec::Arm, argv: &[String], seed: i64) -> Res<SlurmJob> {
    let o = arm.slurm.as_ref().ok_or("slurm arm without a slurm block")?;
    let hw = &arm.hardware;
    let gres = o.gres.clone().or_else(|| hw.gpu.as_ref().map(|g| format!("gpu:{g}:{}", hw.count)));
    let mem = o.mem.clone().or_else(|| hw.mem_gb.map(|m| format!("{}G", m.ceil() as u64)));
    let name: String = arm.name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).collect();
    Ok(SlurmJob {
        name,
        partition: o.partition.clone(),
        gres,
        time_limit: o.time_limit.clone().unwrap_or_else(|| time_limit_of(arm.timeout_s)),
        cpus: o.cpus.or(hw.vcpus).unwrap_or(1),
        mem,
        account: o.account.clone(),
        command: argv.to_vec(),
        seed,
    })
}

/// The polling configuration of an arm: its `timeout_s` bounds the wait, `slurm.poll_s` the poll interval.
pub fn config_for_arm(arm: &crate::spec::Arm) -> SlurmConfig {
    let d = SlurmConfig::default();
    SlurmConfig { poll_s: arm.slurm.as_ref().and_then(|o| o.poll_s).unwrap_or(d.poll_s), harness_timeout_s: arm.timeout_s as f64, ..d }
}

// ---- the run -----------------------------------------------------------------------------------------------

const CONTROL_TIMEOUT: Duration = Duration::from_secs(60);

fn control(t: &dyn Transport, target: &SshTarget, cmd: &str) -> Result<ExecOutput, String> {
    t.exec(target, cmd, &[], CONTROL_TIMEOUT)
}

fn failed_start(msg: String, wall: f64, argv: &[String]) -> SlurmOutcome {
    SlurmOutcome {
        run: RunResult { exit_code: 127, stdout: String::new(), stderr: msg, seconds: wall, argv: argv.to_vec() },
        job_id: None,
        state: None,
        elapsed_s: None,
    }
}

/// Submits `job`, waits for it, returns its log and its accounted time. `Err` only for a malformed job; every runtime failure is a
/// [`SlurmOutcome`] with a nonzero exit code and the reason in `run.stderr`, so the caller always has something to record.
pub fn run_slurm(t: &dyn Transport, target: &SshTarget, job: &SlurmJob, cfg: &SlurmConfig, clock: &dyn Clock) -> Res<SlurmOutcome> {
    let script = render_script(job)?;
    let t0 = clock.now_s();
    let sub = match control(t, target, &submit_command(&script)) {
        Ok(o) => o,
        Err(e) => return Ok(failed_start(format!("sbatch could not be run: {e}"), clock.now_s() - t0, &job.command)),
    };
    let id = match (sub.exit_code, parse_job_id(&sub.stdout)) {
        (0, Ok(id)) => id,
        (0, Err(e)) => return Ok(failed_start(e, clock.now_s() - t0, &job.command)),
        (c, _) => return Ok(failed_start(format!("sbatch exited {c}: {}", sub.stderr.trim()), clock.now_s() - t0, &job.command)),
    };

    let mut notes: Vec<String> = vec![];
    let mut transport_errors = 0u32;
    let mut unseen = 0u32;
    let mut harness_timed_out = false;
    let mut last_squeue_state: Option<String> = None;
    let final_row: Option<SacctRow> = loop {
        let mut running = false;
        match control(t, target, &format!("squeue -h -j {id} -o %T")) {
            Ok(o) => {
                transport_errors = 0;
                // A nonzero exit is "Invalid job id": the job has aged out of squeue's memory. Ask sacct.
                let state = o.stdout.lines().map(str::trim).find(|l| !l.is_empty()).map(str::to_string);
                if o.exit_code == 0 {
                    if let Some(s) = &state {
                        last_squeue_state = Some(s.clone());
                        running = !is_terminal(s);
                    }
                }
            }
            Err(e) => {
                transport_errors += 1;
                if transport_errors > cfg.max_transport_errors {
                    let _ = control(t, target, &format!("scancel {id}"));
                    notes.push(format!("lost the login node while polling ({e}); scancel attempted"));
                    break None;
                }
                running = true; // unknown: keep waiting
            }
        }
        if running {
            if clock.now_s() - t0 > cfg.harness_timeout_s && !harness_timed_out {
                harness_timed_out = true;
                let r = control(t, target, &format!("scancel {id}"));
                notes.push(format!(
                    "harness timeout after {:.0} s; scancel {id}: {}",
                    cfg.harness_timeout_s,
                    r.map_or_else(|e| e, |o| format!("exit {}", o.exit_code))
                ));
            }
            if harness_timed_out {
                unseen += 1;
                if unseen > cfg.lost_polls {
                    notes.push("job still not terminal after scancel".into());
                    break None;
                }
            }
            clock.sleep_s(cfg.poll_s);
            continue;
        }
        match control(t, target, &format!("sacct -j {id} -n -P -X -o State,ExitCode,Elapsed")) {
            Ok(o) if o.exit_code == 0 => match parse_sacct(&o.stdout) {
                Some(row) if is_terminal(&row.state) => break Some(row),
                _ => {}
            },
            _ => {}
        }
        unseen += 1;
        if unseen > cfg.lost_polls {
            // squeue showed a terminal state but sacct has nothing: use squeue's, without an exit code or an elapsed time.
            break last_squeue_state.clone().filter(|s| is_terminal(s)).map(|state| SacctRow {
                state,
                exit_code: String::new(),
                elapsed_s: None,
            });
        }
        clock.sleep_s(cfg.poll_s);
    };

    let wall = clock.now_s() - t0;
    let log = match control(t, target, &format!("tail -c {} {}", cfg.log_tail_bytes, log_name(&id))) {
        Ok(o) if o.exit_code == 0 => o.stdout,
        Ok(o) => {
            notes.push(format!("log not readable (exit {}): {}", o.exit_code, o.stderr.trim()));
            String::new()
        }
        Err(e) => {
            notes.push(format!("log fetch failed: {e}"));
            String::new()
        }
    };
    let (exit_code, state, elapsed_s) = match &final_row {
        Some(row) => {
            let code = if harness_timed_out { EXIT_TIMEOUT } else { map_state(&row.state, &row.exit_code) };
            (code, Some(row.state.clone()), row.elapsed_s)
        }
        None => {
            notes.push("no terminal state was ever observed".into());
            (if harness_timed_out { EXIT_TIMEOUT } else { EXIT_LOST }, None, None)
        }
    };
    let seconds = match elapsed_s {
        Some(e) => e,
        None => {
            notes.push(format!("sacct gave no Elapsed: billed seconds are the wall time since submission ({wall:.1} s, queue included)"));
            wall
        }
    };
    let mut stderr = format!(
        "slurm job {id}: state {} exit {} elapsed {}",
        state.as_deref().unwrap_or("unknown"),
        final_row.as_ref().map_or("", |r| r.exit_code.as_str()),
        elapsed_s.map_or("unknown".to_string(), |e| format!("{e:.0} s"))
    );
    for n in &notes {
        stderr.push('\n');
        stderr.push_str(n);
    }
    stderr.push('\n');
    Ok(SlurmOutcome {
        run: RunResult { exit_code, stdout: log, stderr, seconds, argv: job.command.clone() },
        job_id: Some(id),
        state,
        elapsed_s,
    })
}

#[cfg(test)]
mod tests {
    use super::super::testutil::{FakeClock, FakeTransport};
    use super::*;
    use crate::transport::SshAuth;

    fn job() -> SlurmJob {
        SlurmJob {
            name: "fold-arm".into(),
            partition: "gpu".into(),
            gres: Some("gpu:H100:1".into()),
            time_limit: "01:30:00".into(),
            cpus: 8,
            mem: Some("64G".into()),
            account: Some("proj123".into()),
            command: vec!["./arm".into(), "--note".into(), "it's a; rm -rf / $(x)".into(), "plain".into()],
            seed: 7,
        }
    }

    fn target() -> SshTarget {
        SshTarget { host: "login".into(), port: 22, user: "u".into(), auth: SshAuth::Agent, host_key_sha256: None, warpgate_target: None }
    }

    fn ok(stdout: &str) -> Result<ExecOutput, String> {
        Ok(ExecOutput { exit_code: 0, stdout: stdout.into(), stderr: String::new(), seconds: 0.1 })
    }

    fn cfg() -> SlurmConfig {
        SlurmConfig { poll_s: 10.0, harness_timeout_s: 100.0, lost_polls: 3, max_transport_errors: 2, log_tail_bytes: 1000 }
    }

    #[test]
    fn script_has_the_directives_the_seed_and_a_safely_quoted_command() {
        let s = render_script(&job()).unwrap();
        assert!(s.starts_with(
            "#!/bin/bash\n#SBATCH --job-name=fold-arm\n#SBATCH --partition=gpu\n#SBATCH --gres=gpu:H100:1\n#SBATCH --time=01:30:00\n"
        ));
        assert!(s.contains("#SBATCH --cpus-per-task=8\n#SBATCH --mem=64G\n#SBATCH --account=proj123\n#SBATCH --output=ptyk-slurm-%j.log\n"));
        assert!(s.contains("export PTYK_SEED=7\n"));
        assert!(s.ends_with("exec ./arm --note 'it'\\''s a; rm -rf / $(x)' plain\n"), "{s}");
        let mut amd = job();
        amd.gres = Some("gpu:mi300x:1".into());
        assert!(render_script(&amd).unwrap().contains("--gres=gpu:mi300x:1\n"));
        let mut cpu = job();
        cpu.gres = None;
        cpu.mem = None;
        cpu.account = None;
        let s = render_script(&cpu).unwrap();
        assert!(!s.contains("gres") && !s.contains("--mem") && !s.contains("account"));
    }

    #[test]
    fn directive_values_cannot_inject_a_line() {
        for (f, v) in [
            ("name", "a\nrm -rf /"),
            ("partition", "gpu; x"),
            ("gres", "gpu:1 --wrap=x"),
            ("time", "1:00\n#SBATCH --x"),
            ("mem", "1G$(x)"),
            ("account", ""),
        ] {
            let mut j = job();
            match f {
                "name" => j.name = v.into(),
                "partition" => j.partition = v.into(),
                "gres" => j.gres = Some(v.into()),
                "time" => j.time_limit = v.into(),
                "mem" => j.mem = Some(v.into()),
                _ => j.account = Some(v.into()),
            }
            assert!(render_script(&j).is_err(), "{f}={v:?}");
        }
        let mut j = job();
        j.command = vec![];
        assert!(render_script(&j).is_err());
        j = job();
        j.cpus = 0;
        assert!(render_script(&j).is_err());
    }

    #[test]
    fn the_script_travels_as_one_quoted_word() {
        let c = submit_command("echo 'x'\nexit\n");
        assert_eq!(c, "printf '%s' 'echo '\\''x'\\''\nexit\n' | sbatch --parsable");
    }

    #[test]
    fn parses_ids_elapsed_and_sacct_rows() {
        assert_eq!(parse_job_id("12345\n").unwrap(), "12345");
        assert_eq!(parse_job_id("12345;cluster2\n").unwrap(), "12345");
        assert!(parse_job_id("").is_err());
        assert!(parse_job_id("Submitted batch job 5").is_err());
        assert_eq!(parse_elapsed("00:01:30"), Some(90.0));
        assert_eq!(parse_elapsed("1-02:00:00"), Some(86400.0 + 7200.0));
        assert_eq!(parse_elapsed("05:07"), Some(307.0));
        assert_eq!(parse_elapsed("00:00:02.500"), Some(2.5));
        assert_eq!(parse_elapsed("Unknown"), None);
        assert_eq!(
            parse_sacct("COMPLETED|0:0|00:02:03\n"),
            Some(SacctRow { state: "COMPLETED".into(), exit_code: "0:0".into(), elapsed_s: Some(123.0) })
        );
        assert_eq!(parse_sacct("CANCELLED by 1000|0:0|00:00:05\n").unwrap().state, "CANCELLED");
        assert_eq!(parse_sacct("\n"), None);
    }

    #[test]
    fn states_map_to_distinct_harness_exit_codes() {
        assert_eq!(map_state("COMPLETED", "0:0"), 0);
        assert_eq!(map_state("FAILED", "3:0"), 3);
        assert_eq!(map_state("FAILED", "0:9"), 137);
        assert_eq!(map_state("FAILED", "0:0"), 1);
        assert_eq!(map_state("TIMEOUT", "0:0"), 124);
        assert_eq!(map_state("DEADLINE", ""), 124);
        let distinct = [
            map_state("CANCELLED", ""),
            map_state("NODE_FAIL", ""),
            map_state("OUT_OF_MEMORY", ""),
            map_state("BOOT_FAIL", ""),
            map_state("PREEMPTED", ""),
            map_state("WEIRD", ""),
            EXIT_LOST,
            124,
        ];
        for (n, a) in distinct.iter().enumerate() {
            assert!(*a != 0);
            assert!(distinct[..n].iter().all(|b| b != a), "{distinct:?}");
        }
    }

    #[test]
    fn a_successful_job_is_submitted_polled_and_billed_by_sacct_elapsed() {
        let tr = FakeTransport::new(|cmd, n| {
            if cmd.contains("sbatch --parsable") {
                ok("4242\n")
            } else if cmd.starts_with("squeue") {
                ok(["PENDING\n", "RUNNING\n", "RUNNING\n", ""][n.min(3)])
            } else if cmd.starts_with("sacct") {
                ok("COMPLETED|0:0|00:05:30\n")
            } else if cmd.starts_with("tail") {
                ok("epoch 1\nPTYK_METRICS {\"m\": 1}\n")
            } else {
                Err(format!("unexpected {cmd}"))
            }
        });
        let clock = FakeClock::new();
        let o = run_slurm(&tr, &target(), &job(), &cfg(), &clock).unwrap();
        assert_eq!(o.run.exit_code, 0);
        assert_eq!(o.job_id.as_deref(), Some("4242"));
        assert_eq!(o.state.as_deref(), Some("COMPLETED"));
        assert_eq!(o.run.seconds, 330.0, "billed from Elapsed, not from the 30 s of polling");
        assert!(o.run.stdout.contains("PTYK_METRICS"));
        let log = tr.log();
        assert!(log[0].starts_with("printf '%s' '#!/bin/bash"));
        assert_eq!(log[1], "squeue -h -j 4242 -o %T");
        assert_eq!(log.iter().filter(|c| c.starts_with("squeue")).count(), 4);
        assert_eq!(log[log.len() - 2], "sacct -j 4242 -n -P -X -o State,ExitCode,Elapsed");
        assert_eq!(log[log.len() - 1], "tail -c 1000 ptyk-slurm-4242.log");
        assert!((clock.now_s() - 30.0).abs() < 1e-9, "three sleeps of 10 s");
    }

    #[test]
    fn failure_timeout_and_cancel_states_come_through() {
        for (sacct, code) in [
            ("FAILED|2:0|00:00:09", 2),
            ("TIMEOUT|0:0|01:30:00", 124),
            ("CANCELLED by 5|0:0|00:00:03", EXIT_CANCELLED),
            ("NODE_FAIL|0:0|00:10:00", EXIT_NODE_FAIL),
        ] {
            let tr = FakeTransport::new(move |cmd, _| {
                if cmd.contains("sbatch") {
                    ok("9\n")
                } else if cmd.starts_with("squeue") {
                    ok("")
                } else if cmd.starts_with("sacct") {
                    ok(&format!("{sacct}\n"))
                } else {
                    ok("log")
                }
            });
            let o = run_slurm(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
            assert_eq!(o.run.exit_code, code, "{sacct}");
            assert!(o.run.stderr.contains("slurm job 9"));
        }
    }

    #[test]
    fn sacct_lag_is_retried_and_then_the_job_is_declared_lost() {
        // sacct knows nothing for two polls, then answers.
        let tr = FakeTransport::new(|cmd, n| {
            if cmd.contains("sbatch") {
                ok("1\n")
            } else if cmd.starts_with("squeue") {
                Ok(ExecOutput {
                    exit_code: 1,
                    stdout: String::new(),
                    stderr: "slurm_load_jobs error: Invalid job id specified".into(),
                    seconds: 0.0,
                })
            } else if cmd.starts_with("sacct") {
                ok(if n < 2 { "" } else { "COMPLETED|0:0|00:00:42\n" })
            } else {
                ok("")
            }
        });
        let o = run_slurm(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
        assert_eq!((o.run.exit_code, o.run.seconds), (0, 42.0));
        // sacct never answers.
        let tr = FakeTransport::new(|cmd, _| if cmd.contains("sbatch") { ok("1\n") } else { ok("") });
        let clock = FakeClock::new();
        let o = run_slurm(&tr, &target(), &job(), &cfg(), &clock).unwrap();
        assert_eq!(o.run.exit_code, EXIT_LOST);
        assert!(o.run.stderr.contains("no terminal state"));
        assert!(o.run.stderr.contains("wall time"));
        assert!(clock.now_s() > 0.0);
    }

    #[test]
    fn the_harness_timeout_cancels_the_job_and_reports_124() {
        let tr = FakeTransport::new(|cmd, _| {
            if cmd.contains("sbatch") {
                ok("77\n")
            } else if cmd.starts_with("squeue") {
                ok("RUNNING\n")
            } else if cmd.starts_with("scancel") {
                ok("")
            } else {
                ok("partial log")
            }
        });
        let clock = FakeClock::new();
        let o = run_slurm(&tr, &target(), &job(), &cfg(), &clock).unwrap();
        assert_eq!(o.run.exit_code, 124);
        assert_eq!(tr.log().iter().filter(|c| c.as_str() == "scancel 77").count(), 1, "cancelled exactly once");
        assert!(o.run.stderr.contains("harness timeout after 100 s"));
        assert_eq!(o.run.stdout, "partial log");
        assert!(clock.now_s() >= 100.0);
    }

    #[test]
    fn a_job_that_cannot_be_submitted_is_a_127_with_the_reason() {
        let tr = FakeTransport::new(|_, _| {
            Ok(ExecOutput { exit_code: 1, stdout: String::new(), stderr: "sbatch: error: invalid partition".into(), seconds: 0.0 })
        });
        let o = run_slurm(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
        assert_eq!(o.run.exit_code, 127);
        assert!(o.run.stderr.contains("invalid partition"));
        assert_eq!(o.job_id, None);
        let tr = FakeTransport::new(|_, _| Err("connection refused".into()));
        let o = run_slurm(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
        assert_eq!(o.run.exit_code, 127);
        assert!(o.run.stderr.contains("connection refused"));
        let tr = FakeTransport::new(|_, _| ok("Submitted batch job 5\n"));
        assert_eq!(run_slurm(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap().run.exit_code, 127);
    }

    #[test]
    fn a_dead_login_node_cancels_and_gives_up() {
        let tr = FakeTransport::new(|cmd, _| if cmd.contains("sbatch") { ok("5\n") } else { Err("connection reset".into()) });
        let o = run_slurm(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
        assert_eq!(o.run.exit_code, EXIT_LOST);
        assert!(o.run.stderr.contains("lost the login node"));
        assert!(tr.log().iter().any(|c| c == "scancel 5"));
    }
}
