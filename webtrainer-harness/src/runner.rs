//! Runs one arm for one seed. No shell: the command is an argv. `local` runs it here, `ssh` runs it on any
//! machine you can reach with ssh, which covers a RunPod pod (including the AMD ones), a DigitalOcean droplet,
//! a Verda instance or a Slurm login node without a provider SDK. `modal` has no runner (no Rust SDK).
//!
//! `{seed}` in an argument is replaced by the seed. `${VAR}` is expanded from the environment of the machine
//! that runs the harness, before the command is sent, so a spec can say `${FOLD_BIN}`.

use crate::spec::{Arm, Provider};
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

/// The argv that runs `argv` on `host` with `PTYK_SEED` set remotely.
pub fn ssh_argv(host: &str, argv: &[String], seed: i64) -> Vec<String> {
    let remote = format!("PTYK_SEED={seed} {}", argv.iter().map(|a| shell_quote(a)).collect::<Vec<_>>().join(" "));
    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", host, &remote].iter().map(|s| s.to_string()).collect()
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
            let host = arm.host.as_deref().ok_or("ssh arm without a host")?;
            let mut r = spawn_and_wait(&ssh_argv(host, &argv, seed), seed, cwd, timeout);
            r.argv = argv;
            Ok(r)
        }
        Provider::Modal => Err("provider modal has no runner: Modal has no Rust SDK. Run this arm over ssh on a GPU host instead".into()),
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

    #[test]
    fn ssh_argv_sets_the_seed_remotely_and_quotes() {
        let v = ssh_argv("root@h", &["./arm".to_string(), "a b".to_string()], 3);
        assert_eq!(&v[..6], ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "root@h"]);
        assert_eq!(v[6], "PTYK_SEED=3 ./arm 'a b'");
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
