//! How a command reaches a remote machine: the [`Transport`] seam and [`RusshTransport`], an in-process SSH client
//! built on `russh` (pure Rust). No `ssh` binary is spawned.
//!
//! Why `russh` directly and not `bedrock`'s `bindings::russh` wrapper: `bedrock` has no way to be built here without its
//! private git dependencies (guardfold and others) and is under a different licence, while this harness depends on `russh`
//! and a minimal tokio only. The wrapper is also narrower than this needs: it accepts every host key, returns stdout and
//! stderr interleaved, and has no timeout and no environment. The authentication logic (password, private key with an
//! optional passphrase, every identity of an ssh-agent with the SHA-256 hash for RSA keys) mirrors that wrapper.
//!
//! Host keys are never trusted blindly. With `host_key_sha256` set (the `SHA256:...` text `ssh-keygen -lf` prints) the
//! connection is refused unless the server's key has exactly that fingerprint. Without it the connection is refused unless
//! the transport was built with `insecure_accept_any_host_key`, and then every output carries a warning line on stderr,
//! so the run's log says the server was not verified, and names the fingerprint it presented.
//!
//! A [Warpgate](https://github.com/warp-tech/warpgate) bastion needs no special client: it selects the target from the
//! SSH username, `user:target`. Set `warpgate_target` and the username sent on the wire is `user:target`.

use crate::runner::shell_quote;
use russh::client::{self, Handle};
use russh::keys::agent::client::AgentClient;
use russh::keys::{Algorithm, HashAlg, PrivateKeyWithHashAlg};
use russh::{ChannelMsg, Disconnect, Sig};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Where to connect and how to authenticate. Secrets are never held here: `PasswordEnv` and `passphrase_env` name
/// environment variables that are read when the connection is made.
#[derive(Clone, Debug, PartialEq)]
pub struct SshTarget {
    pub host: String,
    pub port: u16,
    pub user: String,
    pub auth: SshAuth,
    /// `SHA256:<base64>` fingerprint of the server's host key (the bare base64 is accepted too).
    pub host_key_sha256: Option<String>,
    /// When the host is a Warpgate bastion: the target name, sent as the username `user:target`.
    pub warpgate_target: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SshAuth {
    /// Every identity of the running ssh-agent (`$SSH_AUTH_SOCK`), tried in order.
    Agent,
    /// An OpenSSH private key file; the passphrase, if the key has one, is read from the named environment variable.
    KeyFile { path: String, passphrase_env: Option<String> },
    /// Password authentication; the password is read from the named environment variable.
    PasswordEnv(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExecOutput {
    pub exit_code: i64,
    pub stdout: String,
    pub stderr: String,
    pub seconds: f64,
}

/// Exit code when the timeout expired and the remote command was told to stop (the same code as the local runner and `timeout(1)`).
pub const TIMEOUT_EXIT_CODE: i64 = 124;

pub trait Transport {
    /// Runs `command` (already quoted for the remote shell) with `env` set, and waits at most `timeout`.
    /// `Err` is a transport failure (connect, host key, authentication). A command that ran and failed is `Ok` with its exit code,
    /// and a command that outlived `timeout` is `Ok` with [`TIMEOUT_EXIT_CODE`] and the output so far.
    fn exec(&self, target: &SshTarget, command: &str, env: &[(String, String)], timeout: Duration) -> Result<ExecOutput, String>;
}

/// `russh` client. One connection per command, closed afterwards.
#[derive(Clone, Debug, Default)]
pub struct RusshTransport {
    /// Accept a server key that is not pinned. Off by default: with it off, a target with no `host_key_sha256` is refused.
    pub insecure_accept_any_host_key: bool,
}

impl RusshTransport {
    pub fn new(insecure_accept_any_host_key: bool) -> RusshTransport {
        RusshTransport { insecure_accept_any_host_key }
    }
}

/// `SHA256:abc=` and `abc` name the same fingerprint.
fn norm_fp(s: &str) -> String {
    s.trim().trim_start_matches("SHA256:").trim_end_matches('=').to_string()
}

/// Whether `s` looks like an OpenSSH SHA-256 fingerprint: optional `SHA256:` then 43 base64 characters.
pub fn valid_fingerprint(s: &str) -> bool {
    let n = norm_fp(s);
    n.len() == 43 && n.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'+' || c == b'/')
}

/// The command with `export NAME='value'; ` in front, so the variables are set for it, and for any `$NAME` in it, in any POSIX shell
/// (a bare `NAME=v cmd` prefix would not reach a `$NAME` expanded in `cmd` itself). SSH `env`
/// requests are dropped by most sshd configurations (`AcceptEnv`), so they are not relied on.
pub fn with_env(command: &str, env: &[(String, String)]) -> Result<String, String> {
    let mut out = String::new();
    if !env.is_empty() {
        out.push_str("export ");
    }
    for (k, v) in env {
        let ok = k.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !ok {
            return Err(format!("environment variable name {k:?} is not a valid shell name"));
        }
        out.push_str(&format!("{k}={} ", shell_quote(v)));
    }
    if !env.is_empty() {
        out.truncate(out.trim_end().len());
        out.push_str("; ");
    }
    out.push_str(command);
    Ok(out)
}

/// The username on the wire: `user`, or `user:target` for a Warpgate bastion.
pub fn wire_user(t: &SshTarget) -> String {
    match &t.warpgate_target {
        Some(w) => format!("{}:{w}", t.user),
        None => t.user.clone(),
    }
}

struct Verify {
    pinned: Option<String>,
    insecure: bool,
    seen: Arc<Mutex<Option<String>>>,
}

impl client::Handler for Verify {
    type Error = russh::Error;

    async fn check_server_key(&mut self, key: &russh::keys::ssh_key::PublicKey) -> Result<bool, Self::Error> {
        let fp = key.fingerprint(HashAlg::Sha256).to_string();
        if let Ok(mut s) = self.seen.lock() {
            *s = Some(fp.clone());
        }
        Ok(match &self.pinned {
            Some(p) => norm_fp(p) == norm_fp(&fp),
            None => self.insecure,
        })
    }
}

fn env_var(name: &str, what: &str) -> Result<String, String> {
    std::env::var(name).map_err(|_| format!("{what}: environment variable {name} is not set"))
}

type Seen = Arc<Mutex<Option<String>>>;

struct Collected {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    exit: Option<i64>,
    timed_out: bool,
}

async fn authenticate(session: &mut Handle<Verify>, t: &SshTarget) -> Result<(), String> {
    let user = wire_user(t);
    let failed = || format!("authentication failed for {user}@{}:{}", t.host, t.port);
    match &t.auth {
        SshAuth::PasswordEnv(var) => {
            let pw = env_var(var, "ssh password")?;
            let r = session.authenticate_password(user.clone(), pw).await.map_err(|e| format!("ssh authentication error: {e}"))?;
            if r.success() {
                Ok(())
            } else {
                Err(failed())
            }
        }
        SshAuth::KeyFile { path, passphrase_env } => {
            let pass = passphrase_env.as_deref().map(|v| env_var(v, "ssh key passphrase")).transpose()?;
            let key = russh::keys::load_secret_key(path, pass.as_deref()).map_err(|e| format!("cannot load ssh key {path}: {e}"))?;
            let hash = matches!(key.algorithm(), Algorithm::Rsa { .. }).then_some(HashAlg::Sha256);
            let key = PrivateKeyWithHashAlg::new(Arc::new(key), hash);
            let r = session.authenticate_publickey(user.clone(), key).await.map_err(|e| format!("ssh authentication error: {e}"))?;
            if r.success() {
                Ok(())
            } else {
                Err(failed())
            }
        }
        SshAuth::Agent => {
            let mut agent = AgentClient::connect_env().await.map_err(|e| format!("cannot reach ssh-agent ($SSH_AUTH_SOCK): {e}"))?;
            let ids = agent.request_identities().await.map_err(|e| format!("ssh-agent: {e}"))?;
            if ids.is_empty() {
                return Err("ssh-agent holds no identity".into());
            }
            for id in ids {
                let public = id.public_key().into_owned();
                let hash = matches!(public.algorithm(), Algorithm::Rsa { .. }).then_some(HashAlg::Sha256);
                if let Ok(r) = session.authenticate_publickey_with(user.clone(), public, hash, &mut agent).await {
                    if r.success() {
                        return Ok(());
                    }
                }
            }
            Err(failed())
        }
    }
}

async fn run_remote(
    t: &SshTarget,
    command: &str,
    insecure: bool,
    deadline: Instant,
    seen: Seen,
    out: &mut Collected,
) -> Result<(), String> {
    let left = |d: Instant| d.saturating_duration_since(Instant::now());
    let config = Arc::new(client::Config::default());
    let handler = Verify { pinned: t.host_key_sha256.clone(), insecure, seen };
    let setup = async {
        let mut session = client::connect(config, (t.host.as_str(), t.port), handler).await.map_err(|e| e.to_string())?;
        authenticate(&mut session, t).await?;
        let channel = session.channel_open_session().await.map_err(|e| format!("cannot open an ssh session: {e}"))?;
        channel.exec(true, command).await.map_err(|e| format!("cannot start the command: {e}"))?;
        Ok::<_, String>((session, channel))
    };
    let (session, mut channel) = match tokio::time::timeout(left(deadline), setup).await {
        Ok(r) => r?,
        Err(_) => return Err("timed out connecting".into()),
    };
    loop {
        match tokio::time::timeout(left(deadline), channel.wait()).await {
            Err(_) => {
                out.timed_out = true;
                let _ = channel.signal(Sig::KILL).await;
                let _ = channel.close().await;
                // let the server acknowledge the close before the connection goes away
                let _ = tokio::time::timeout(Duration::from_secs(2), async { while channel.wait().await.is_some() {} }).await;
                break;
            }
            Ok(None) => break,
            Ok(Some(ChannelMsg::Data { data })) => out.stdout.extend_from_slice(&data),
            Ok(Some(ChannelMsg::ExtendedData { data, .. })) => out.stderr.extend_from_slice(&data),
            Ok(Some(ChannelMsg::ExitStatus { exit_status })) => out.exit = Some(i64::from(exit_status)),
            Ok(Some(ChannelMsg::ExitSignal { signal_name, .. })) => {
                out.stderr.extend_from_slice(format!("\nremote command killed by signal {signal_name:?}\n").as_bytes());
                out.exit.get_or_insert(255);
            }
            Ok(Some(_)) => {}
        }
    }
    let _ = session.disconnect(Disconnect::ByApplication, "", "en").await;
    Ok(())
}

impl Transport for RusshTransport {
    fn exec(&self, target: &SshTarget, command: &str, env: &[(String, String)], timeout: Duration) -> Result<ExecOutput, String> {
        let started = Instant::now();
        let command = with_env(command, env)?;
        if let Some(p) = &target.host_key_sha256 {
            if !valid_fingerprint(p) {
                return Err(format!("host_key_sha256 {p:?} is not an OpenSSH SHA-256 fingerprint (SHA256: and 43 base64 characters)"));
            }
        }
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("cannot start the async runtime: {e}"))?;
        let seen: Seen = Arc::new(Mutex::new(None));
        let mut out = Collected { stdout: vec![], stderr: vec![], exit: None, timed_out: false };
        let deadline = started + timeout;
        let r = rt.block_on(run_remote(target, &command, self.insecure_accept_any_host_key, deadline, seen.clone(), &mut out));
        let presented = seen.lock().ok().and_then(|s| s.clone());
        if let Err(e) = r {
            let host = format!("{}:{}", target.host, target.port);
            return Err(match (&target.host_key_sha256, &presented) {
                (Some(p), Some(f)) if norm_fp(p) != norm_fp(f) => {
                    format!("host key mismatch for {host}: the server presented {f} but {p} is pinned; refusing to connect")
                }
                (None, Some(f)) if !self.insecure_accept_any_host_key => format!(
                    "refusing {host}: no host_key_sha256 is pinned and insecure_accept_any_host_key is off. The server presented {f}; pin it with host_key_sha256: {f}"
                ),
                _ => e,
            });
        }
        let mut stderr = String::new();
        if target.host_key_sha256.is_none() {
            stderr.push_str(&format!(
                "WARNING: ssh host key NOT verified (insecure_accept_any_host_key); {}:{} presented {}\n",
                target.host,
                target.port,
                presented.as_deref().unwrap_or("an unknown key")
            ));
        }
        stderr.push_str(&String::from_utf8_lossy(&out.stderr));
        let exit_code = if out.timed_out { TIMEOUT_EXIT_CODE } else { out.exit.unwrap_or(255) };
        Ok(ExecOutput {
            exit_code,
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr,
            seconds: started.elapsed().as_secs_f64(),
        })
    }
}

#[cfg(test)]
mod tests {
    //! No sshd: a real russh server runs in this process on 127.0.0.1:0, executes the command with `/bin/sh -c` the way
    //! sshd does, and records the usernames it saw and the channels the client closed.
    use super::*;
    use russh::keys::ssh_key::private::{Ed25519Keypair, KeypairData};
    use russh::keys::{PrivateKey, PublicKey};
    use russh::server::{Auth, Msg, Server as _, Session};
    use russh::{Channel, ChannelId};

    #[derive(Default)]
    struct Log {
        users: Vec<String>,
        closed: usize,
        commands: Vec<String>,
    }

    #[derive(Clone)]
    struct Fake {
        password: Option<String>,
        client_key: Option<PublicKey>,
        log: Arc<Mutex<Log>>,
        tasks: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>>,
    }

    impl russh::server::Server for Fake {
        type Handler = Fake;
        fn new_client(&mut self, _: Option<std::net::SocketAddr>) -> Fake {
            self.clone()
        }
    }

    impl russh::server::Handler for Fake {
        type Error = russh::Error;

        async fn auth_password(&mut self, user: &str, password: &str) -> Result<Auth, Self::Error> {
            self.log.lock().unwrap().users.push(user.to_string());
            Ok(if self.password.as_deref() == Some(password) { Auth::Accept } else { Auth::reject() })
        }

        async fn auth_publickey(&mut self, user: &str, key: &PublicKey) -> Result<Auth, Self::Error> {
            self.log.lock().unwrap().users.push(user.to_string());
            Ok(if self.client_key.as_ref().map(|k| k.key_data()) == Some(key.key_data()) { Auth::Accept } else { Auth::reject() })
        }

        async fn channel_open_session(&mut self, _: Channel<Msg>, _: &mut Session) -> Result<bool, Self::Error> {
            Ok(true)
        }

        async fn exec_request(&mut self, channel: ChannelId, data: &[u8], session: &mut Session) -> Result<(), Self::Error> {
            session.channel_success(channel)?;
            let cmd = String::from_utf8_lossy(data).into_owned();
            self.log.lock().unwrap().commands.push(cmd.clone());
            let handle = session.handle();
            let task = tokio::spawn(async move {
                let child = tokio::process::Command::new("/bin/sh")
                    .arg("-c")
                    .arg(&cmd)
                    .kill_on_drop(true)
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                    .unwrap();
                let o = child.wait_with_output().await.unwrap();
                let _ = handle.data(channel, o.stdout).await;
                let _ = handle.extended_data(channel, 1, o.stderr).await;
                let _ = handle.exit_status_request(channel, o.status.code().unwrap_or(255) as u32).await;
                let _ = handle.eof(channel).await;
                let _ = handle.close(channel).await;
            });
            self.tasks.lock().unwrap().push(task);
            Ok(())
        }

        async fn channel_close(&mut self, _: ChannelId, _: &mut Session) -> Result<(), Self::Error> {
            self.log.lock().unwrap().closed += 1;
            for t in self.tasks.lock().unwrap().drain(..) {
                t.abort(); // drops the child, which kill_on_drop then kills
            }
            Ok(())
        }
    }

    fn key(seed: u8) -> PrivateKey {
        PrivateKey::new(KeypairData::Ed25519(Ed25519Keypair::from_seed(&[seed; 32])), "test").unwrap()
    }

    fn fp(k: &PrivateKey) -> String {
        k.public_key().fingerprint(HashAlg::Sha256).to_string()
    }

    struct Srv {
        port: u16,
        log: Arc<Mutex<Log>>,
        fp: String,
    }

    fn start(password: Option<&str>, client_key: Option<&PrivateKey>) -> Srv {
        let host_key = key(7);
        let log = Arc::new(Mutex::new(Log::default()));
        let std_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        std_listener.set_nonblocking(true).unwrap();
        let port = std_listener.local_addr().unwrap().port();
        let mut fake = Fake {
            password: password.map(String::from),
            client_key: client_key.map(|k| k.public_key().clone()),
            log: log.clone(),
            tasks: Arc::new(Mutex::new(vec![])),
        };
        let config = Arc::new(russh::server::Config {
            keys: vec![host_key.clone()],
            auth_rejection_time: Duration::from_millis(0),
            auth_rejection_time_initial: Some(Duration::from_millis(0)),
            ..Default::default()
        });
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            rt.block_on(async move {
                let listener = tokio::net::TcpListener::from_std(std_listener).unwrap();
                let _ = fake.run_on_socket(config, &listener).await;
            });
        });
        Srv { port, log, fp: fp(&host_key) }
    }

    fn pw_target(s: &Srv, var: &str) -> SshTarget {
        SshTarget {
            host: "127.0.0.1".into(),
            port: s.port,
            user: "alice".into(),
            auth: SshAuth::PasswordEnv(var.into()),
            host_key_sha256: Some(s.fp.clone()),
            warpgate_target: None,
        }
    }

    fn pw_env(var: &str, val: &str) {
        std::env::set_var(var, val);
    }

    const T: Duration = Duration::from_secs(20);

    #[test]
    fn captures_stdout_and_stderr_separately_with_exit_zero() {
        pw_env("WT_PW_A", "pw");
        let s = start(Some("pw"), None);
        let o = RusshTransport::default().exec(&pw_target(&s, "WT_PW_A"), "echo out; echo err >&2", &[], T).unwrap();
        assert_eq!((o.exit_code, o.stdout.as_str(), o.stderr.as_str()), (0, "out\n", "err\n"));
        assert!(o.seconds < 10.0);
    }

    #[test]
    fn reports_a_nonzero_exit_code() {
        pw_env("WT_PW_B", "pw");
        let s = start(Some("pw"), None);
        let o = RusshTransport::default().exec(&pw_target(&s, "WT_PW_B"), "echo before; exit 3", &[], T).unwrap();
        assert_eq!((o.exit_code, o.stdout.as_str()), (3, "before\n"));
    }

    #[test]
    fn passes_the_environment_to_the_command() {
        pw_env("WT_PW_C", "pw");
        let s = start(Some("pw"), None);
        let env = vec![("FOO".to_string(), "a b'c".to_string()), ("PTYK_SEED".to_string(), "42".to_string())];
        let o = RusshTransport::default().exec(&pw_target(&s, "WT_PW_C"), "echo \"[$FOO] seed=$PTYK_SEED\"", &env, T).unwrap();
        assert_eq!(o.stdout, "[a b'c] seed=42\n");
        assert!(RusshTransport::default()
            .exec(&pw_target(&s, "WT_PW_C"), "true", &[("A B".into(), "x".into())], T)
            .unwrap_err()
            .contains("not a valid shell name"));
    }

    #[test]
    fn timeout_kills_the_command_and_exits_124_and_closes_the_channel() {
        pw_env("WT_PW_D", "pw");
        let s = start(Some("pw"), None);
        let o =
            RusshTransport::default().exec(&pw_target(&s, "WT_PW_D"), "echo started; sleep 30", &[], Duration::from_millis(800)).unwrap();
        assert_eq!(o.exit_code, TIMEOUT_EXIT_CODE);
        assert!(o.seconds < 10.0, "took {}", o.seconds);
        // the server saw the channel closed, which is what stops the remote command
        for _ in 0..100 {
            if s.log.lock().unwrap().closed > 0 {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("the server never saw the channel close");
    }

    #[test]
    fn a_pinned_host_key_is_accepted_with_or_without_the_prefix() {
        pw_env("WT_PW_E", "pw");
        let s = start(Some("pw"), None);
        let mut t = pw_target(&s, "WT_PW_E");
        t.host_key_sha256 = Some(s.fp.trim_start_matches("SHA256:").to_string());
        assert_eq!(RusshTransport::default().exec(&t, "true", &[], T).unwrap().exit_code, 0);
    }

    #[test]
    fn a_wrong_pinned_host_key_is_rejected_and_nothing_runs() {
        pw_env("WT_PW_F", "pw");
        let s = start(Some("pw"), None);
        let mut t = pw_target(&s, "WT_PW_F");
        t.host_key_sha256 = Some(fp(&key(9)));
        let e = RusshTransport::new(true).exec(&t, "echo ran", &[], T).unwrap_err();
        assert!(e.contains("host key mismatch") && e.contains(&s.fp), "{e}");
        assert!(s.log.lock().unwrap().commands.is_empty());
        t.host_key_sha256 = Some("not-a-fingerprint".into());
        assert!(RusshTransport::default().exec(&t, "true", &[], T).unwrap_err().contains("not an OpenSSH SHA-256 fingerprint"));
    }

    #[test]
    fn without_a_pin_the_connection_is_refused_unless_insecure_is_set_and_then_it_is_logged() {
        pw_env("WT_PW_G", "pw");
        let s = start(Some("pw"), None);
        let mut t = pw_target(&s, "WT_PW_G");
        t.host_key_sha256 = None;
        let e = RusshTransport::default().exec(&t, "echo ran", &[], T).unwrap_err();
        assert!(e.contains("no host_key_sha256 is pinned") && e.contains(&s.fp), "{e}");
        assert!(s.log.lock().unwrap().commands.is_empty());
        let o = RusshTransport::new(true).exec(&t, "echo ran", &[], T).unwrap();
        assert_eq!(o.stdout, "ran\n");
        assert!(o.stderr.starts_with("WARNING: ssh host key NOT verified") && o.stderr.contains(&s.fp), "{}", o.stderr);
    }

    #[test]
    fn a_wrong_password_is_an_authentication_error() {
        pw_env("WT_PW_H", "wrong");
        let s = start(Some("right"), None);
        let e = RusshTransport::default().exec(&pw_target(&s, "WT_PW_H"), "true", &[], T).unwrap_err();
        assert!(e.contains("authentication failed for alice@127.0.0.1"), "{e}");
        let mut t = pw_target(&s, "WT_PW_UNSET_VARIABLE");
        t.auth = SshAuth::PasswordEnv("WT_PW_UNSET_VARIABLE".into());
        let e = RusshTransport::default().exec(&t, "true", &[], T).unwrap_err();
        assert!(e.contains("WT_PW_UNSET_VARIABLE is not set"), "{e}");
    }

    #[test]
    fn key_file_auth_works_and_a_wrong_key_fails() {
        let client = key(21);
        let s = start(None, Some(&client));
        let dir = std::env::temp_dir().join(format!("wt-transport-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("id_good");
        let bad = dir.join("id_bad");
        std::fs::write(&good, client.to_openssh(russh::keys::ssh_key::LineEnding::LF).unwrap().as_bytes()).unwrap();
        std::fs::write(&bad, key(22).to_openssh(russh::keys::ssh_key::LineEnding::LF).unwrap().as_bytes()).unwrap();
        let mut t = pw_target(&s, "x");
        t.auth = SshAuth::KeyFile { path: good.to_string_lossy().into_owned(), passphrase_env: None };
        let o = RusshTransport::default().exec(&t, "echo keyed", &[], T).unwrap();
        assert_eq!((o.exit_code, o.stdout.as_str()), (0, "keyed\n"));
        t.auth = SshAuth::KeyFile { path: bad.to_string_lossy().into_owned(), passphrase_env: None };
        assert!(RusshTransport::default().exec(&t, "true", &[], T).unwrap_err().contains("authentication failed"));
        t.auth = SshAuth::KeyFile { path: dir.join("missing").to_string_lossy().into_owned(), passphrase_env: None };
        assert!(RusshTransport::default().exec(&t, "true", &[], T).unwrap_err().contains("cannot load ssh key"));
    }

    #[test]
    fn the_warpgate_username_form_is_what_the_server_sees() {
        pw_env("WT_PW_W", "pw");
        let s = start(Some("pw"), None);
        let mut t = pw_target(&s, "WT_PW_W");
        t.warpgate_target = Some("gpu-box".into());
        assert_eq!(wire_user(&t), "alice:gpu-box");
        RusshTransport::default().exec(&t, "true", &[], T).unwrap();
        assert_eq!(s.log.lock().unwrap().users, vec!["alice:gpu-box".to_string()]);
    }

    #[test]
    fn a_closed_port_is_a_transport_error() {
        let mut t = pw_target(&start(Some("pw"), None), "WT_PW_A");
        t.port = 1;
        assert!(RusshTransport::default().exec(&t, "true", &[], Duration::from_secs(5)).is_err());
    }

    #[test]
    fn with_env_quotes_values_and_orders_assignments_before_the_command() {
        let c = with_env("./arm 'a b'", &[("PTYK_SEED".into(), "3".into()), ("X".into(), "it's".into())]).unwrap();
        assert_eq!(c, "export PTYK_SEED=3 X='it'\\''s'; ./arm 'a b'");
        assert!(valid_fingerprint("SHA256:uNiVztksCsDhcc0u9e8BujQXVUpKZIDTMczCvj3tD2s"));
        assert!(!valid_fingerprint("SHA256:short"));
    }
}
