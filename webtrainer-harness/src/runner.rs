//! Runs one arm for one seed. No shell: the command is an argv. `local` runs it here, `ssh` runs it on any
//! machine you can reach with ssh (in-process, through [`crate::transport`]; no `ssh` binary), which covers a RunPod pod (including the AMD ones), a DigitalOcean droplet,
//! a Verda instance, a Slurm login node or a kubectl host without a provider SDK. `slurm`, `k8s` and `primeintellect` have their own
//! runners in [`crate::providers`]. `modal` has no runner (no Rust SDK). None of them has run against a live account (docs/PROVIDERS.md).
//!
//! `{seed}` in an argument is replaced by the seed. `${VAR}` is expanded from the environment of the machine
//! that runs the harness, before the command is sent, so a spec can say `${FOLD_BIN}`.

use crate::energy;
use crate::spec::{host_parts, Arm, Provider};
use crate::transport::{RusshTransport, SshTarget, Transport, TIMEOUT_EXIT_CODE};
use crate::Res;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq)]
pub struct RunResult {
    pub exit_code: i64,
    pub stdout: String,
    pub stderr: String,
    pub seconds: f64,
    pub argv: Vec<String>,
}

/// `{seed}` and `${VAR}` expansion. An unset variable expands to the empty string and the arm will then fail
/// loudly on its own, so a missing binary path is visible in the log rather than guessed at here.
pub fn expand(argv: &[String], seed: i64, env: &dyn Fn(&str) -> Option<String>) -> Vec<String> {
    argv.iter()
        .map(|a| {
            let a = a.replace("{seed}", &seed.to_string());
            let mut out = String::new();
            let mut rest = a.as_str();
            while let Some(start) = rest.find("${") {
                out.push_str(&rest[..start]);
                match rest[start + 2..].find('}') {
                    Some(end) => {
                        out.push_str(&env(&rest[start + 2..start + 2 + end]).unwrap_or_default());
                        rest = &rest[start + 2 + end + 1..];
                    }
                    None => {
                        out.push_str(&rest[start..]);
                        rest = "";
                    }
                }
            }
            out.push_str(rest);
            out
        })
        .collect()
}

/// POSIX single-quote quoting for one argument of the remote command line.
pub fn shell_quote(a: &str) -> String {
    if !a.is_empty() && a.bytes().all(|c| c.is_ascii_alphanumeric() || b"_./:=@%+,-".contains(&c)) {
        a.to_string()
    } else {
        format!("'{}'", a.replace('\'', "'\\''"))
    }
}

/// The remote command line for `argv`: each argument quoted for the remote shell.
pub fn remote_command(argv: &[String]) -> String {
    argv.iter().map(|a| shell_quote(a)).collect::<Vec<_>>().join(" ")
}

/// The ssh target of an ssh arm. `host` is `[user@]host`; a priced-only spec may omit user and host key, running it may not.
pub fn ssh_target(arm: &Arm) -> Res<SshTarget> {
    let host = arm.host.as_deref().ok_or("ssh arm without a host")?;
    let o = arm.ssh.as_ref().ok_or("ssh arm without ssh options")?;
    let user = o.user.clone().ok_or_else(|| format!("arm {}: running over ssh needs a user: 'user' or host: user@host", arm.name))?;
    if o.host_key_sha256.is_none() && !o.insecure_accept_any_host_key {
        return Err(format!(
            "arm {}: running over ssh needs 'host_key_sha256' (the server's `ssh-keygen -lf` fingerprint) or an explicit 'insecure_accept_any_host_key: true'",
            arm.name
        ));
    }
    Ok(SshTarget {
        host: host_parts(host).1.to_string(),
        port: o.port,
        user,
        auth: o.auth.clone(),
        host_key_sha256: o.host_key_sha256.clone(),
        warpgate_target: o.warpgate_target.clone(),
    })
}

/// Runs `argv` on `target` through `transport` with `PTYK_SEED` set remotely. A transport failure (connect, host key,
/// authentication) is exit code 255, as `ssh` reports it; a timeout is 124 with `timeout` on stderr, as for a local run.
pub fn run_over_transport(transport: &dyn Transport, target: &SshTarget, argv: &[String], seed: i64, timeout: Duration) -> RunResult {
    let env = vec![("PTYK_SEED".to_string(), seed.to_string())];
    match transport.exec(target, &remote_command(argv), &env, timeout) {
        Ok(o) => {
            let mut stderr = o.stderr;
            if o.exit_code == TIMEOUT_EXIT_CODE {
                stderr.push_str("\ntimeout\n");
            }
            RunResult { exit_code: o.exit_code, stdout: o.stdout, stderr, seconds: o.seconds, argv: argv.to_vec() }
        }
        Err(e) => RunResult { exit_code: 255, stdout: String::new(), stderr: format!("ssh: {e}"), seconds: 0.0, argv: argv.to_vec() },
    }
}

pub fn spawn_and_wait(argv: &[String], seed: i64, cwd: &Path, timeout: Duration) -> RunResult {
    let started = Instant::now();
    let fail = |code: i64, msg: String| RunResult {
        exit_code: code,
        stdout: String::new(),
        stderr: msg,
        seconds: started.elapsed().as_secs_f64(),
        argv: argv.to_vec(),
    };
    let Some(program) = argv.first() else { return fail(127, "empty command".into()) };
    let mut child = match Command::new(program)
        .args(&argv[1..])
        .env("PTYK_SEED", seed.to_string())
        .current_dir(cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return fail(127, format!("cannot start '{program}': {e}")),
    };
    let drain = |mut pipe: Box<dyn Read + Send>| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            String::from_utf8_lossy(&buf).into_owned()
        })
    };
    let out = child.stdout.take().map(|p| drain(Box::new(p)));
    let err = child.stderr.take().map(|p| drain(Box::new(p)));
    let code = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st.code().map_or(128, i64::from),
            Ok(None) if started.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                break 124;
            }
            Ok(None) => thread::sleep(Duration::from_millis(10)),
            Err(_) => break 126,
        }
    };
    let seconds = started.elapsed().as_secs_f64();
    let stdout = out.map(|h| h.join().unwrap_or_default()).unwrap_or_default();
    let mut stderr = err.map(|h| h.join().unwrap_or_default()).unwrap_or_default();
    if code == 124 {
        stderr.push_str("\ntimeout\n");
    }
    RunResult { exit_code: code, stdout, stderr, seconds, argv: argv.to_vec() }
}

pub fn run(arm: &Arm, seed: i64, cwd: &Path) -> Res<RunResult> {
    let argv = expand(&arm.command, seed, &|k| std::env::var(k).ok());
    let timeout = Duration::from_secs(arm.timeout_s);
    match arm.provider {
        Provider::Local => Ok(spawn_and_wait(&argv, seed, cwd, timeout)),
        Provider::Ssh => {
            let target = ssh_target(arm)?;
            let insecure = arm.ssh.as_ref().is_some_and(|o| o.insecure_accept_any_host_key);
            Ok(run_over_transport(&RusshTransport::new(insecure), &target, &argv, seed, timeout))
        }
        Provider::Slurm => {
            let target = ssh_target(arm)?;
            let insecure = arm.ssh.as_ref().is_some_and(|o| o.insecure_accept_any_host_key);
            let job = crate::providers::slurm::job_for_arm(arm, &argv, seed)?;
            let out = crate::providers::slurm::run_slurm(
                &RusshTransport::new(insecure),
                &target,
                &job,
                &crate::providers::slurm::config_for_arm(arm),
                &crate::providers::SystemClock::new(),
            )?;
            Ok(out.run)
        }
        Provider::K8s => {
            let target = ssh_target(arm)?;
            let insecure = arm.ssh.as_ref().is_some_and(|o| o.insecure_accept_any_host_key);
            let job = crate::providers::k8s::job_for_arm(arm, &argv, seed)?;
            let out = crate::providers::k8s::run_k8s(
                &RusshTransport::new(insecure),
                &target,
                &job,
                &crate::providers::k8s::config_for_arm(arm),
                &crate::providers::SystemClock::new(),
            )?;
            Ok(out.run)
        }
        Provider::PrimeIntellect => {
            let (cfg, key_env) = crate::providers::primeintellect::config_for_arm(arm)?;
            let key = std::env::var(&key_env).map_err(|_| format!("arm {}: the API key variable {key_env} is not set", arm.name))?;
            let insecure = arm.prime.as_ref().is_some_and(|o| o.insecure_accept_any_host_key);
            let out = crate::providers::primeintellect::run_pod(
                &crate::providers::CurlHttp,
                &RusshTransport::new(insecure),
                &crate::providers::SystemClock::new(),
                &key,
                &cfg,
                &argv,
                seed,
                timeout,
            );
            Ok(out.run)
        }
        Provider::Modal => Err("provider modal has no runner: Modal has no Rust SDK. Run this arm over ssh on a GPU host instead".into()),
    }
}

/// [`run`] with the arm bracketed by the energy sources of the machine it runs on: this host for `local`, the remote host
/// through the transport for `ssh`. Any other provider has no bracket (the arm runs where this process cannot read a
/// counter), so its outcome has no record. See [`crate::energy`].
pub fn run_metered(arm: &Arm, seed: i64, cwd: &Path) -> Res<(RunResult, energy::Outcome)> {
    let none = |why: &str| energy::Outcome { record: None, kind: None, notes: vec![why.to_string()] };
    match arm.provider {
        Provider::Local => {
            let (r, o) = energy::bracket(energy::local_groups(), || run(arm, seed, cwd));
            Ok((r?, o))
        }
        Provider::Ssh => {
            let target = ssh_target(arm)?;
            let insecure = arm.ssh.as_ref().is_some_and(|o| o.insecure_accept_any_host_key);
            let (r, o) = energy::bracket(energy::remote_groups(RusshTransport::new(insecure), target), || run(arm, seed, cwd));
            Ok((r?, o))
        }
        _ => Ok((run(arm, seed, cwd)?, none("provider has no energy bracket"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(k: &str) -> Option<String> {
        (k == "BIN").then(|| "/opt/fold".to_string())
    }

    #[test]
    fn expands_seed_and_environment() {
        let a: Vec<String> = ["${BIN}", "--seed", "{seed}", "--x=${NOPE}y", "${BIN}/${BIN}", "${unterminated"].map(String::from).to_vec();
        assert_eq!(expand(&a, 7, &env), vec!["/opt/fold", "--seed", "7", "--x=y", "/opt/fold//opt/fold", "${unterminated"]);
    }

    #[test]
    fn shell_quote_is_safe() {
        assert_eq!(shell_quote("plain-arg_1.0/x"), "plain-arg_1.0/x");
        assert_eq!(shell_quote("has space"), "'has space'");
        assert_eq!(shell_quote("it's"), "'it'\\''s'");
        assert_eq!(shell_quote(""), "''");
        assert_eq!(shell_quote("a;rm -rf /"), "'a;rm -rf /'");
    }

    use crate::transport::{ExecOutput, SshAuth};
    use std::cell::RefCell;

    struct Fake {
        reply: Result<ExecOutput, String>,
        seen: RefCell<Vec<(String, Vec<(String, String)>, Duration)>>,
    }

    impl Transport for Fake {
        fn exec(&self, _: &SshTarget, command: &str, env: &[(String, String)], timeout: Duration) -> Result<ExecOutput, String> {
            self.seen.borrow_mut().push((command.to_string(), env.to_vec(), timeout));
            self.reply.clone()
        }
    }

    fn target() -> SshTarget {
        SshTarget { host: "h".into(), port: 22, user: "root".into(), auth: SshAuth::Agent, host_key_sha256: None, warpgate_target: None }
    }

    #[test]
    fn ssh_runs_the_quoted_command_with_the_seed_in_the_remote_environment() {
        let ok = ExecOutput { exit_code: 3, stdout: "o".into(), stderr: "e".into(), seconds: 1.5 };
        let f = Fake { reply: Ok(ok), seen: RefCell::new(vec![]) };
        let argv = ["./arm".to_string(), "a b".to_string()];
        let r = run_over_transport(&f, &target(), &argv, 3, Duration::from_secs(9));
        assert_eq!((r.exit_code, r.stdout.as_str(), r.stderr.as_str(), r.seconds, &r.argv[..]), (3, "o", "e", 1.5, &argv[..]));
        let seen = f.seen.borrow();
        assert_eq!(seen[0].0, "./arm 'a b'");
        assert_eq!(seen[0].1, vec![("PTYK_SEED".to_string(), "3".to_string())]);
        assert_eq!(seen[0].2, Duration::from_secs(9));
    }

    #[test]
    fn ssh_timeout_is_124_with_the_timeout_note_and_transport_failure_is_255() {
        let t = ExecOutput { exit_code: 124, stdout: String::new(), stderr: "x".into(), seconds: 2.0 };
        let r = run_over_transport(
            &Fake { reply: Ok(t), seen: RefCell::new(vec![]) },
            &target(),
            &["x".to_string()],
            0,
            Duration::from_secs(1),
        );
        assert_eq!(r.exit_code, 124);
        assert!(r.stderr.ends_with("\ntimeout\n"));
        let r = run_over_transport(
            &Fake { reply: Err("host key mismatch".into()), seen: RefCell::new(vec![]) },
            &target(),
            &["x".to_string()],
            0,
            Duration::from_secs(1),
        );
        assert_eq!((r.exit_code, r.stderr.as_str()), (255, "ssh: host key mismatch"));
    }

    #[test]
    fn running_over_ssh_needs_a_user_and_a_pinned_or_explicitly_insecure_host_key() {
        let job = |extra: &str, host: &str| {
            crate::spec::parse_job(&format!(
                "name: j\nbudget_usd: 1\nquality: {{metric: m, direction: lower}}\narms:\n  - name: a\n    kind: fold\n    provider: ssh\n    host: {host}\n    cloud: c\n{extra}    hardware: {{profile: cpu}}\n    est_seconds: 1\n    command: [x]\n"
            ))
            .unwrap()
        };
        let pin = "SHA256:uNiVztksCsDhcc0u9e8BujQXVUpKZIDTMczCvj3tD2s";
        let a = job("", "h");
        assert!(ssh_target(&a.arms[0]).unwrap_err().contains("needs a user"));
        let a = job("", "root@h");
        assert!(ssh_target(&a.arms[0]).unwrap_err().contains("host_key_sha256"));
        let a = job(&format!("    host_key_sha256: {pin}\n    port: 2222\n    warpgate_target: box\n"), "root@h");
        let t = ssh_target(&a.arms[0]).unwrap();
        assert_eq!(
            (t.host.as_str(), t.port, t.user.as_str(), t.warpgate_target.as_deref(), t.host_key_sha256.as_deref()),
            ("h", 2222, "root", Some("box"), Some(pin))
        );
        let a = job("    insecure_accept_any_host_key: true\n    user: bob\n", "h");
        assert_eq!(ssh_target(&a.arms[0]).unwrap().user, "bob");
    }

    fn sh(script: &str) -> Vec<String> {
        vec!["/bin/sh".into(), "-c".into(), script.into()]
    }

    #[test]
    fn captures_output_exit_code_and_seed_env() {
        let r = spawn_and_wait(&sh("echo out; echo err >&2; echo seed=$PTYK_SEED; exit 3"), 9, Path::new("/"), Duration::from_secs(10));
        assert_eq!(r.exit_code, 3);
        assert_eq!(r.stdout, "out\nseed=9\n");
        assert_eq!(r.stderr, "err\n");
    }

    #[test]
    fn kills_on_timeout_and_reports_missing_commands() {
        let r = spawn_and_wait(&sh("sleep 5"), 0, Path::new("/"), Duration::from_millis(100));
        assert_eq!(r.exit_code, 124);
        assert!(r.seconds < 2.0);
        let r = spawn_and_wait(&["/no/such/binary".to_string()], 0, Path::new("/"), Duration::from_secs(1));
        assert_eq!(r.exit_code, 127);
        assert!(r.stderr.contains("cannot start"));
    }

    #[test]
    fn modal_is_refused_with_a_reason() {
        let job = crate::spec::parse_job(
            "name: j\nbudget_usd: 1\nquality: {metric: m, direction: lower}\narms:\n  - name: a\n    kind: fold\n    provider: modal\n    hardware: {profile: cuda, gpu: H100}\n    est_seconds: 1\n    command: [x]\n",
        )
        .unwrap();
        assert!(run(&job.arms[0], 0, Path::new("/")).unwrap_err().contains("no Rust SDK"));
    }
}
