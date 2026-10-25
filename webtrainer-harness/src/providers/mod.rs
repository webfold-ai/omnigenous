//! Live provider clients that need no SDK: [`slurm`] (sbatch, squeue and sacct over a [`crate::transport::Transport`]), [`k8s`] (a batch/v1 Job through
//! kubectl over the same transport) and [`primeintellect`] (a pod over the Prime Intellect REST API, then the arm over the same transport). What each one verified
//! against its source and what it inferred is in docs/PROVIDERS.md. Modal has no client here, and the reason is in that file.
//!
//! HTTPS goes through the `curl` binary, spawned with an argv (never a shell string). Secrets (the API key) are passed to curl
//! on stdin as a config file, so they never appear in the process list or in an argv a log could capture. The seam is
//! [`HttpClient`]; tests use a scripted fake.

pub mod k8s;
pub mod primeintellect;
pub mod slurm;

use crate::Res;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// One HTTPS request. `headers` may hold secrets and are therefore never put on an argv.
#[derive(Clone, Debug, PartialEq)]
pub struct HttpRequest {
    pub method: String,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<String>,
    pub timeout_s: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HttpResponse {
    pub status: u16,
    pub body: String,
}

impl HttpResponse {
    pub fn ok(&self) -> bool {
        (200..300).contains(&self.status)
    }
}

pub trait HttpClient {
    /// Transport-level failures (curl could not connect, timed out) are `Err`; any HTTP status is `Ok`.
    fn send(&self, req: &HttpRequest) -> Res<HttpResponse>;
}

/// Time, injected so polling loops are tested without sleeping.
pub trait Clock {
    fn now_s(&self) -> f64;
    fn sleep_s(&self, secs: f64);
}

pub struct SystemClock {
    start: Instant,
}

impl SystemClock {
    pub fn new() -> SystemClock {
        SystemClock { start: Instant::now() }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        SystemClock::new()
    }
}

impl Clock for SystemClock {
    fn now_s(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
    fn sleep_s(&self, secs: f64) {
        std::thread::sleep(Duration::from_secs_f64(secs.max(0.0)));
    }
}

/// A value inside a double-quoted curl config string: curl's config parser honours `\\ \" \t \n \r \v`. Newlines in a
/// header would be header injection, so they are refused rather than escaped.
pub fn curl_config_quote(v: &str) -> Res<String> {
    if v.contains('\n') || v.contains('\r') || v.contains('\0') {
        return Err("a header value may not contain a newline or NUL".into());
    }
    let mut out = String::with_capacity(v.len() + 2);
    out.push('"');
    for c in v.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    Ok(out)
}

/// The curl config fed on stdin: headers and the request body. The URL and the method are on the argv.
pub fn curl_config(req: &HttpRequest) -> Res<String> {
    let mut cfg = String::new();
    for (k, v) in &req.headers {
        if k.is_empty() || k.contains([':', '\n', '\r']) {
            return Err(format!("bad header name '{k}'"));
        }
        cfg.push_str(&format!("header = {}\n", curl_config_quote(&format!("{k}: {v}"))?));
    }
    if let Some(b) = &req.body {
        // Compact JSON has no raw newlines (a newline inside a string is the two characters backslash-n), so a raw one is refused.
        cfg.push_str(&format!("data-raw = {}\n", curl_config_quote(b)?));
    }
    Ok(cfg)
}

/// The argv of the curl process for `req`. The URL is checked to be https so a spec cannot send a key in clear text.
pub fn curl_argv(req: &HttpRequest) -> Res<Vec<String>> {
    if !req.url.starts_with("https://") {
        return Err(format!("refusing a non-https url: {}", req.url));
    }
    Ok([
        "curl",
        "-sS",
        "--proto",
        "=https",
        "-L",
        "--proto-redir",
        "=https",
        "--max-redirs",
        "3",
        "--max-time",
        &req.timeout_s.to_string(),
        "-X",
        &req.method,
        "-K",
        "-",
        "-w",
        "\n%{http_code}",
        &req.url,
    ]
    .iter()
    .map(|s| s.to_string())
    .collect())
}

/// Splits curl's stdout (body, then `\n` and the `-w` status code) into a response.
pub fn parse_curl_output(out: &str) -> Res<HttpResponse> {
    let (body, code) = out.rsplit_once('\n').ok_or("curl produced no status line")?;
    let status: u16 = code.trim().parse().map_err(|_| format!("curl status line is not a number: '{}'", code.trim()))?;
    if status == 0 {
        return Err("curl got no HTTP response".into());
    }
    Ok(HttpResponse { status, body: body.to_string() })
}

/// The real client: spawns `curl`.
pub struct CurlHttp;

impl HttpClient for CurlHttp {
    fn send(&self, req: &HttpRequest) -> Res<HttpResponse> {
        let argv = curl_argv(req)?;
        let cfg = curl_config(req)?;
        let mut child = Command::new(&argv[0])
            .args(&argv[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start curl: {e}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(cfg.as_bytes()).map_err(|e| format!("curl stdin: {e}"))?;
        }
        let out = child.wait_with_output().map_err(|e| format!("curl: {e}"))?;
        if !out.status.success() {
            return Err(format!("curl failed ({}): {}", out.status, String::from_utf8_lossy(&out.stderr).trim()));
        }
        parse_curl_output(&String::from_utf8_lossy(&out.stdout))
    }
}

/// Percent-encodes a query-string component (RFC 3986 unreserved characters stay).
pub fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(body: Option<&str>) -> HttpRequest {
        HttpRequest {
            method: "POST".into(),
            url: "https://api.example.test/x".into(),
            headers: vec![("Authorization".into(), "Bearer sk-secret".into()), ("Content-Type".into(), "application/json".into())],
            body: body.map(String::from),
            timeout_s: 30,
        }
    }

    #[test]
    fn the_secret_is_on_stdin_and_never_on_the_argv() {
        let r = req(Some("{\"a\":\"q\\\"uote\"}"));
        let argv = curl_argv(&r).unwrap();
        assert!(argv.iter().all(|a| !a.contains("sk-secret")), "{argv:?}");
        assert_eq!(argv[0], "curl");
        assert!(argv.contains(&"https://api.example.test/x".to_string()));
        let cfg = curl_config(&r).unwrap();
        assert!(cfg.contains("header = \"Authorization: Bearer sk-secret\"\n"));
        assert!(cfg.contains("data-raw = \"{\\\"a\\\":\\\"q\\\\\\\"uote\\\"}\"\n"), "{cfg}");
    }

    #[test]
    fn header_injection_and_clear_text_are_refused() {
        let mut r = req(None);
        r.headers[0].1 = "x\nHost: evil".into();
        assert!(curl_config(&r).is_err());
        r.headers[0] = ("Bad:Name".into(), "v".into());
        assert!(curl_config(&r).is_err());
        let mut r = req(None);
        r.url = "http://api.example.test/".into();
        assert!(curl_argv(&r).unwrap_err().contains("non-https"));
        assert_eq!(curl_config_quote("a\\b\"c").unwrap(), "\"a\\\\b\\\"c\"");
    }

    #[test]
    fn parses_curls_status_suffix() {
        assert_eq!(parse_curl_output("{\"x\":1}\n200").unwrap(), HttpResponse { status: 200, body: "{\"x\":1}".into() });
        assert_eq!(parse_curl_output("\n204").unwrap().body, "");
        assert!(parse_curl_output("nothing").is_err());
        assert!(parse_curl_output("body\n000").is_err());
        assert!(parse_curl_output("body\nxyz").is_err());
        assert!(HttpResponse { status: 204, body: String::new() }.ok());
        assert!(!HttpResponse { status: 404, body: String::new() }.ok());
    }

    /// Network smoke test: the real curl against the real API with a bogus key. `cargo test -- --ignored live_`.
    #[test]
    #[ignore]
    fn live_curl_gets_an_auth_refusal_from_the_real_api() {
        let r = HttpRequest {
            method: "GET".into(),
            url: "https://api.primeintellect.ai/api/v1/pods/status?pod_ids=x".into(),
            headers: vec![("Authorization".into(), "Bearer not-a-real-key".into())],
            body: None,
            timeout_s: 20,
        };
        let got = CurlHttp.send(&r).unwrap();
        assert!(got.status == 401 || got.status == 403, "{got:?}");
        let redirected = CurlHttp.send(&HttpRequest { url: "https://api.primeintellect.ai/api/v1/pods".into(), ..r }).unwrap();
        assert!(redirected.status == 401 || redirected.status == 403, "the trailing-slash redirect is followed: {redirected:?}");
    }

    #[test]
    fn url_encoding_keeps_unreserved_only() {
        assert_eq!(url_encode("H100_80GB"), "H100_80GB");
        assert_eq!(url_encode("a b&c=d/é"), "a%20b%26c%3Dd%2F%C3%A9");
    }
}

/// Fakes shared by the provider tests: a clock that advances on sleep, a transport and an HTTP client driven by closures that also
/// record every call.
#[cfg(test)]
pub(crate) mod testutil {
    use super::*;
    use crate::transport::{ExecOutput, SshTarget, Transport};
    use std::cell::{Cell, RefCell};

    pub struct FakeClock(Cell<f64>);

    impl FakeClock {
        pub fn new() -> FakeClock {
            FakeClock(Cell::new(0.0))
        }
    }

    impl Clock for FakeClock {
        fn now_s(&self) -> f64 {
            self.0.get()
        }
        fn sleep_s(&self, secs: f64) {
            self.0.set(self.0.get() + secs);
        }
    }

    type ExecFn = Box<dyn Fn(&str, usize) -> Result<ExecOutput, String>>;

    /// `f(command, n)`: `n` counts the earlier commands that began with the same first word.
    pub struct FakeTransport {
        f: ExecFn,
        log: RefCell<Vec<String>>,
        pub targets: RefCell<Vec<SshTarget>>,
        pub envs: RefCell<Vec<Vec<(String, String)>>>,
    }

    impl FakeTransport {
        pub fn new(f: impl Fn(&str, usize) -> Result<ExecOutput, String> + 'static) -> FakeTransport {
            FakeTransport { f: Box::new(f), log: RefCell::new(vec![]), targets: RefCell::new(vec![]), envs: RefCell::new(vec![]) }
        }
        pub fn log(&self) -> Vec<String> {
            self.log.borrow().clone()
        }
    }

    impl Transport for FakeTransport {
        fn exec(&self, target: &SshTarget, command: &str, env: &[(String, String)], _timeout: Duration) -> Result<ExecOutput, String> {
            let word = command.split_whitespace().next().unwrap_or("");
            let n = self.log.borrow().iter().filter(|c| c.split_whitespace().next().unwrap_or("") == word).count();
            self.log.borrow_mut().push(command.to_string());
            self.targets.borrow_mut().push(target.clone());
            self.envs.borrow_mut().push(env.to_vec());
            (self.f)(command, n)
        }
    }

    type HttpFn = Box<dyn Fn(&HttpRequest, usize) -> Res<HttpResponse>>;

    /// `f(request, n)`: `n` counts the earlier requests with the same method and path (query string ignored).
    pub struct FakeHttp {
        f: HttpFn,
        pub reqs: RefCell<Vec<HttpRequest>>,
    }

    impl FakeHttp {
        pub fn new(f: impl Fn(&HttpRequest, usize) -> Res<HttpResponse> + 'static) -> FakeHttp {
            FakeHttp { f: Box::new(f), reqs: RefCell::new(vec![]) }
        }
        pub fn calls(&self) -> Vec<String> {
            self.reqs.borrow().iter().map(|r| format!("{} {}", r.method, r.url)).collect()
        }
    }

    fn key(r: &HttpRequest) -> String {
        format!("{} {}", r.method, r.url.split('?').next().unwrap_or(""))
    }

    impl HttpClient for FakeHttp {
        fn send(&self, req: &HttpRequest) -> Res<HttpResponse> {
            let n = self.reqs.borrow().iter().filter(|r| key(r) == key(req)).count();
            self.reqs.borrow_mut().push(req.clone());
            (self.f)(req, n)
        }
    }

    pub fn resp(status: u16, body: &str) -> Res<HttpResponse> {
        Ok(HttpResponse { status, body: body.to_string() })
    }
}
