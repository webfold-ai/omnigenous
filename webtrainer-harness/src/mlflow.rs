//! Export run records to an MLflow tracking server over its REST API. No MLflow client, no Python, no new dependency:
//! plain `http://` goes over `std::net::TcpStream` (HTTP/1.1, `Content-Length`, `Connection: close`), `https://` goes
//! through the `curl` binary (argv, the token and the body never on the command line). Request bodies are built as
//! terms and written by the harness's own canonical JSON writer, so every string is escaped by one implementation.
//!
//! Endpoints and field names were read from MLflow's `mlflow/protos/service.proto` and `mlflow/server/handlers.py`
//! (see docs/RECORD-V2.md, "MLflow"): `GET experiments/get-by-name?experiment_name=`, `POST experiments/create`,
//! `POST runs/search`, `POST runs/create`, `POST runs/log-batch`, `POST runs/update`, all under `/api/2.0/mlflow/`.
//!
//! Idempotence: a run is exported with the tag `record_id` (the record's content id) and a marker tag
//! `webtrain_export` that is `partial` at creation and `complete` once every batch has landed. Before exporting,
//! `runs/search` looks for `tags.record_id = '<id>' and tags.webtrain_export = 'complete'`; a hit skips the record.
//! A run that failed half-way is marked FAILED (best effort) and is not counted as exported, so a re-run exports it again.

use crate::record::{load_records, RunRecord};
use crate::runner::shell_quote;
use crate::term::{arr, canonical, f, i, obj, parse_json, s, TermExt, T};
use crate::Res;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

pub const API_PREFIX: &str = "/api/2.0";
/// MLflow's limits for one `runs/log-batch` call (`mlflow/utils/validation.py`).
pub const MAX_METRICS_PER_BATCH: usize = 1000;
pub const MAX_PARAMS_PER_BATCH: usize = 100;
pub const MAX_TAGS_PER_BATCH: usize = 100;
pub const MAX_ENTITIES_PER_BATCH: usize = 1000;
/// Value length limits, in characters (`MAX_PARAM_VAL_LENGTH`, `MAX_TAG_VAL_LENGTH`) and key length.
pub const MAX_PARAM_VALUE_CHARS: usize = 6000;
pub const MAX_TAG_VALUE_CHARS: usize = 8000;
pub const MAX_KEY_CHARS: usize = 250;
pub const DEFAULT_EXPERIMENT: &str = "webtrain-harness";

// ---- transport -------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Endpoint {
    pub https: bool,
    pub host: String,
    pub port: u16,
    /// Path prefix of the server (a reverse proxy mount), without a trailing slash; usually empty.
    pub base: String,
}

pub fn parse_uri(uri: &str) -> Res<Endpoint> {
    let (https, rest) = if let Some(r) = uri.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = uri.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(format!("--tracking-uri {uri:?}: expected http://HOST:PORT or https://HOST:PORT"));
    };
    let (authority, path) = match rest.find('/') {
        Some(n) => (&rest[..n], &rest[n..]),
        None => (rest, ""),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(format!("--tracking-uri {uri:?}: expected HOST[:PORT] with no credentials in the URL"));
    }
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) if !p.is_empty() && p.bytes().all(|c| c.is_ascii_digit()) => {
            (h.to_string(), p.parse::<u16>().map_err(|_| format!("--tracking-uri {uri:?}: bad port {p:?}"))?)
        }
        _ => (authority.to_string(), if https { 443 } else { 80 }),
    };
    Ok(Endpoint { https, host, port, base: path.trim_end_matches('/').to_string() })
}

/// A failed call: an HTTP status of 400 or more with MLflow's `error_code` and `message` when the body had them, or no
/// status at all when the connection itself failed.
#[derive(Clone, Debug, PartialEq)]
pub struct ApiError {
    pub status: Option<u16>,
    pub code: String,
    pub message: String,
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, fm: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.status {
            Some(st) => write!(fm, "HTTP {st} {}: {}", self.code, self.message),
            None => write!(fm, "{}", self.message),
        }
    }
}

fn net_err(m: impl Into<String>) -> ApiError {
    ApiError { status: None, code: String::new(), message: m.into() }
}

pub struct Client {
    pub endpoint: Endpoint,
    token: Option<String>,
    /// Use the curl binary even for `http://` (how the curl path is tested against a local server).
    pub force_curl: bool,
}

struct Raw {
    status: u16,
    body: String,
}

impl Client {
    pub fn new(uri: &str, token: Option<String>) -> Res<Client> {
        Ok(Client { endpoint: parse_uri(uri)?, token, force_curl: false })
    }

    fn target(&self, path: &str, query: Option<&str>) -> String {
        format!("{}{API_PREFIX}/mlflow/{path}{}", self.endpoint.base, query.map_or(String::new(), |q| format!("?{q}")))
    }

    /// One call. `body` is a term written by the canonical writer; `None` sends no body (GET).
    pub fn call(&self, method: &str, path: &str, query: Option<&str>, body: Option<&T>) -> Result<T, ApiError> {
        let target = self.target(path, query);
        let text = body.map(canonical);
        let raw = if self.endpoint.https || self.force_curl {
            self.curl(method, &target, text.as_deref())?
        } else {
            self.plain(method, &target, text.as_deref())?
        };
        if raw.status >= 400 {
            let parsed = parse_json(&raw.body).ok();
            let field = |k: &str| parsed.as_ref().and_then(|t| t.get(k)).and_then(|v| v.as_str()).map(str::to_string);
            return Err(ApiError {
                status: Some(raw.status),
                code: field("error_code").unwrap_or_default(),
                message: field("message").unwrap_or_else(|| raw.body.chars().take(300).collect()),
            });
        }
        if raw.body.trim().is_empty() {
            return Ok(obj());
        }
        parse_json(&raw.body).map_err(|e| net_err(format!("{method} {target}: unreadable response: {e}")))
    }

    fn plain(&self, method: &str, target: &str, body: Option<&str>) -> Result<Raw, ApiError> {
        let ep = &self.endpoint;
        let addr = (ep.host.as_str(), ep.port)
            .to_socket_addrs()
            .map_err(|e| net_err(format!("{}:{}: {e}", ep.host, ep.port)))?
            .next()
            .ok_or_else(|| net_err(format!("{}:{}: no address", ep.host, ep.port)))?;
        let mut sock = TcpStream::connect_timeout(&addr, Duration::from_secs(10)).map_err(|e| net_err(format!("connect {addr}: {e}")))?;
        let _ = sock.set_read_timeout(Some(Duration::from_secs(60)));
        let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));
        let mut req =
            format!("{method} {target} HTTP/1.1\r\nHost: {}:{}\r\nAccept: application/json\r\nConnection: close\r\n", ep.host, ep.port);
        if let Some(t) = &self.token {
            req.push_str(&format!("Authorization: Bearer {t}\r\n"));
        }
        if let Some(bd) = body {
            req.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", bd.len()));
        }
        req.push_str("\r\n");
        sock.write_all(req.as_bytes()).map_err(|e| net_err(format!("send: {e}")))?;
        if let Some(bd) = body {
            sock.write_all(bd.as_bytes()).map_err(|e| net_err(format!("send: {e}")))?;
        }
        let mut buf = Vec::new();
        sock.read_to_end(&mut buf).map_err(|e| net_err(format!("receive: {e}")))?;
        parse_response(&buf)
    }

    fn curl(&self, method: &str, target: &str, body: Option<&str>) -> Result<Raw, ApiError> {
        let ep = &self.endpoint;
        let url = format!("{}://{}:{}{target}", if ep.https { "https" } else { "http" }, ep.host, ep.port);
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let body_file = body.map(|bd| -> Result<std::path::PathBuf, ApiError> {
            let p = std::env::temp_dir().join(format!(
                "webtrain-mlflow-{}-{}.json",
                std::process::id(),
                COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            std::fs::write(&p, bd).map_err(|e| net_err(format!("{}: {e}", p.display())))?;
            Ok(p)
        });
        let body_file = match body_file {
            Some(r) => Some(r?),
            None => None,
        };
        let (argv, config) = curl_argv(method, &url, body_file.as_deref(), self.token.as_deref(), is_loopback(&ep.host));
        let out = (|| -> Result<std::process::Output, ApiError> {
            let mut child = Command::new(&argv[0])
                .args(&argv[1..])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| net_err(format!("curl: {e} (https:// needs the curl binary on the PATH)")))?;
            child
                .stdin
                .take()
                .ok_or_else(|| net_err("curl: no stdin"))?
                .write_all(config.as_bytes())
                .map_err(|e| net_err(format!("curl: {e}")))?;
            child.wait_with_output().map_err(|e| net_err(format!("curl: {e}")))
        })();
        if let Some(p) = &body_file {
            let _ = std::fs::remove_file(p);
        }
        let out = out?;
        if !out.status.success() {
            return Err(net_err(format!("curl failed ({}): {}", out.status, String::from_utf8_lossy(&out.stderr).trim())));
        }
        let text = String::from_utf8_lossy(&out.stdout).to_string();
        let (body, code) = text.rsplit_once('\n').ok_or_else(|| net_err("curl: no status line"))?;
        let status = code.trim().parse::<u16>().map_err(|_| net_err(format!("curl: bad status {code:?}")))?;
        Ok(Raw { status, body: body.to_string() })
    }
}

fn is_loopback(host: &str) -> bool {
    host == "localhost" || host == "127.0.0.1" || host == "[::1]"
}

/// The curl argv, and the config text to feed on stdin (`-K -`) which carries the headers, so the token never shows in
/// `ps`. The body is a file given as `--data-binary @file`; the response ends with `\n<status>`.
pub fn curl_argv(method: &str, url: &str, body_file: Option<&Path>, token: Option<&str>, loopback: bool) -> (Vec<String>, String) {
    let mut argv: Vec<String> = ["curl", "-sS", "--max-time", "120", "-X", method, "-o", "-", "-w", "\n%{http_code}", "-K", "-"]
        .iter()
        .map(|x| x.to_string())
        .collect();
    if loopback {
        argv.extend(["--noproxy".to_string(), "*".to_string()]);
    }
    if let Some(p) = body_file {
        argv.extend(["--data-binary".to_string(), format!("@{}", p.display())]);
    }
    argv.push(url.to_string());
    let esc = |x: &str| x.replace('\\', "\\\\").replace('"', "\\\"");
    let mut cfg = String::from("header = \"Accept: application/json\"\n");
    if body_file.is_some() {
        cfg.push_str("header = \"Content-Type: application/json\"\n");
    }
    if let Some(t) = token {
        cfg.push_str(&format!("header = \"Authorization: Bearer {}\"\n", esc(t)));
    }
    (argv, cfg)
}

fn parse_response(buf: &[u8]) -> Result<Raw, ApiError> {
    let end = buf.windows(4).position(|w| w == b"\r\n\r\n").ok_or_else(|| net_err("receive: truncated response (no header end)"))?;
    let head = String::from_utf8_lossy(&buf[..end]).to_string();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .filter(|_| status_line.starts_with("HTTP/1."))
        .ok_or_else(|| net_err(format!("receive: bad status line {status_line:?}")))?;
    let mut chunked = false;
    let mut length: Option<usize> = None;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            match k.trim().to_ascii_lowercase().as_str() {
                "transfer-encoding" if v.to_ascii_lowercase().contains("chunked") => chunked = true,
                "content-length" => length = v.trim().parse().ok(),
                _ => {}
            }
        }
    }
    let rest = &buf[end + 4..];
    let body = if chunked {
        dechunk(rest)?
    } else if let Some(n) = length {
        if rest.len() < n {
            return Err(net_err("receive: body shorter than Content-Length"));
        }
        rest[..n].to_vec()
    } else {
        rest.to_vec()
    };
    Ok(Raw { status, body: String::from_utf8_lossy(&body).to_string() })
}

fn dechunk(mut rest: &[u8]) -> Result<Vec<u8>, ApiError> {
    let mut out = Vec::new();
    loop {
        let nl = rest.windows(2).position(|w| w == b"\r\n").ok_or_else(|| net_err("receive: bad chunked body"))?;
        let size_txt = String::from_utf8_lossy(&rest[..nl]).to_string();
        let size =
            usize::from_str_radix(size_txt.split(';').next().unwrap_or("").trim(), 16).map_err(|_| net_err("receive: bad chunk size"))?;
        rest = &rest[nl + 2..];
        if size == 0 {
            return Ok(out);
        }
        if rest.len() < size + 2 {
            return Err(net_err("receive: truncated chunk"));
        }
        out.extend_from_slice(&rest[..size]);
        rest = &rest[size + 2..];
    }
}

// ---- record -> run -----------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct RunPayload {
    pub start_ms: i64,
    pub end_ms: i64,
    pub finished: bool,
    pub metrics: Vec<(String, f64)>,
    pub params: Vec<(String, String)>,
    pub tags: Vec<(String, String)>,
}

/// Days since 1970-01-01 of a civil date (Howard Hinnant's algorithm, the inverse of `record::rfc3339_micros`).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Milliseconds since the epoch of `YYYY-MM-DDTHH:MM:SS[.ffffff]Z`; `None` for anything else.
pub fn rfc3339_to_ms(t: &str) -> Option<i64> {
    let t = t.strip_suffix('Z')?;
    let (date, time) = t.split_once('T')?;
    let mut d = date.split('-');
    let (y, mo, da) = (d.next()?.parse::<i64>().ok()?, d.next()?.parse::<i64>().ok()?, d.next()?.parse::<i64>().ok()?);
    let (hms, frac) = time.split_once('.').unwrap_or((time, ""));
    let mut h = hms.split(':');
    let (hh, mm, ss) = (h.next()?.parse::<i64>().ok()?, h.next()?.parse::<i64>().ok()?, h.next()?.parse::<i64>().ok()?);
    if d.next().is_some() || h.next().is_some() || !(1..=12).contains(&mo) || !(1..=31).contains(&da) || hh > 23 || mm > 59 || ss > 60 {
        return None;
    }
    let ms: i64 = format!("{frac:0<3}")[..3].parse().ok()?;
    Some(((days_from_civil(y, mo, da) * 86_400 + hh * 3600 + mm * 60 + ss) * 1000) + ms)
}

fn truncate_chars(x: &str, n: usize) -> String {
    x.chars().take(n).collect()
}

/// MLflow keys may hold alphanumerics, `_ - . : /` and space (`validate_param_and_metric_name`, non-Windows); anything
/// else becomes `_`, and a key is cut to 250 characters.
pub fn clean_key(k: &str) -> String {
    truncate_chars(&k.chars().map(|c| if c.is_alphanumeric() || "_-.:/ ".contains(c) { c } else { '_' }).collect::<String>(), MAX_KEY_CHARS)
}

pub fn payload(r: &RunRecord) -> RunPayload {
    let start_ms = rfc3339_to_ms(&r.started_at).unwrap_or(0);
    let end_ms = start_ms + (r.client_elapsed_s.max(r.in_container_s) * 1000.0).round() as i64;
    let mut metrics: Vec<(String, f64)> = Vec::new();
    let mut push = |k: &str, v: Option<f64>| {
        if let Some(x) = v.filter(|x| x.is_finite()) {
            metrics.push((clean_key(k), x));
        }
    };
    push("usd_metered", r.usd_metered);
    push("in_container_s", Some(r.in_container_s));
    push("client_elapsed_s", Some(r.client_elapsed_s));
    push("idle_s", Some(r.idle_s));
    push("startup_s", Some(r.startup_s));
    push("usd_per_s", r.usd_per_s);
    for (k, v) in &r.metrics {
        push(k, Some(*v));
    }
    let command = r.command.iter().map(|a| shell_quote(a)).collect::<Vec<_>>().join(" ");
    let mut params: Vec<(String, String)> = vec![("arm".into(), r.arm.clone()), ("kind".into(), r.kind.clone())];
    if let Some(sd) = r.seed {
        params.push(("seed".into(), sd.to_string()));
    }
    params.push(("provider".into(), r.provider.clone()));
    params.push(("cloud".into(), r.cloud.clone()));
    params.push(("profile".into(), r.profile.clone()));
    if let Some(g) = &r.gpu {
        params.push(("gpu".into(), g.clone()));
    }
    params.push(("gpu_count".into(), r.gpu_count.to_string()));
    params.push(("rate_source".into(), r.rate_source.clone()));
    params.push(("command".into(), truncate_chars(&command, MAX_PARAM_VALUE_CHARS)));
    for (k, v) in &r.labels {
        params.push((clean_key(&format!("label.{k}")), v.clone()));
    }
    let params = params.into_iter().map(|(k, v)| (k, truncate_chars(&v, MAX_PARAM_VALUE_CHARS))).collect();
    let mut tags: Vec<(String, String)> = vec![
        ("mlflow.runName".into(), format!("{}.{}", r.arm, r.seed.map_or("noseed".to_string(), |n| format!("seed{n}")))),
        ("record_id".into(), r.id.clone()),
        ("job".into(), r.job.clone()),
        ("log_sha256".into(), r.log_sha256.clone()),
        ("schema".into(), r.schema.to_string()),
    ];
    if let Some(sha) = r.git_sha() {
        tags.push(("git_sha".into(), sha.to_string()));
    }
    if let Some(d) = r.git_dirty() {
        tags.push(("git_dirty".into(), d.to_string()));
    }
    for g in r.git.iter().skip(1) {
        if let Some(sha) = &g.sha {
            tags.push((clean_key(&format!("git.{}.sha", g.repo)), sha.clone()));
        }
        if let Some(d) = g.dirty {
            tags.push((clean_key(&format!("git.{}.dirty", g.repo)), d.to_string()));
        }
    }
    if let Some(it) = &r.items {
        tags.push(("items_sha256".into(), it.sha256.clone()));
        tags.push(("items_rows".into(), it.rows.to_string()));
    }
    if command.chars().count() > MAX_PARAM_VALUE_CHARS {
        tags.push(("command_full".into(), command));
    }
    for (k, v) in &r.env {
        tags.push((clean_key(&format!("env.{k}")), v.clone()));
    }
    let tags = tags.into_iter().map(|(k, v)| (k, truncate_chars(&v, MAX_TAG_VALUE_CHARS))).collect();
    RunPayload { start_ms, end_ms, finished: r.exit_code == 0, metrics, params, tags }
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Batch {
    pub metrics: Vec<(String, f64)>,
    pub params: Vec<(String, String)>,
    pub tags: Vec<(String, String)>,
}

/// Splits into `runs/log-batch` calls within MLflow's limits: at most 1000 metrics, 100 params, 100 tags and 1000 of
/// all three together per call. Params and tags fill a call first, metrics take the room that is left.
pub fn batches(metrics: &[(String, f64)], params: &[(String, String)], tags: &[(String, String)]) -> Vec<Batch> {
    let (mut m, mut p, mut t) = (0, 0, 0);
    let mut out = Vec::new();
    while m < metrics.len() || p < params.len() || t < tags.len() {
        let np = (params.len() - p).min(MAX_PARAMS_PER_BATCH);
        let nt = (tags.len() - t).min(MAX_TAGS_PER_BATCH);
        let nm = (metrics.len() - m).min(MAX_METRICS_PER_BATCH).min(MAX_ENTITIES_PER_BATCH - np - nt);
        out.push(Batch { metrics: metrics[m..m + nm].to_vec(), params: params[p..p + np].to_vec(), tags: tags[t..t + nt].to_vec() });
        (m, p, t) = (m + nm, p + np, t + nt);
    }
    out
}

fn kv(k: &str, v: &str) -> T {
    obj().with("key", s(k)).with("value", s(v))
}

fn batch_body(run_id: &str, ts: i64, bt: &Batch) -> T {
    obj()
        .with("run_id", s(run_id))
        .with(
            "metrics",
            arr(bt
                .metrics
                .iter()
                .map(|(k, v)| obj().with("key", s(k)).with("value", f(*v)).with("timestamp", i(ts)).with("step", i(0)))
                .collect()),
        )
        .with("params", arr(bt.params.iter().map(|(k, v)| kv(k, v)).collect()))
        .with("tags", arr(bt.tags.iter().map(|(k, v)| kv(k, v)).collect()))
}

// ---- the export --------------------------------------------------------------------------------------------

pub fn experiment_id(c: &Client, name: &str) -> Res<String> {
    let id_of = |t: &T| t.get("experiment").and_then(|e| e.get("experiment_id")).and_then(|v| v.as_str()).map(str::to_string);
    let q = format!("experiment_name={}", percent_encode(name));
    match c.call("GET", "experiments/get-by-name", Some(&q), None) {
        Ok(t) => return id_of(&t).ok_or_else(|| "experiments/get-by-name: response has no experiment_id".to_string()),
        Err(e) if e.status == Some(404) && e.code == "RESOURCE_DOES_NOT_EXIST" => {}
        Err(e) => return Err(format!("experiments/get-by-name: {e}")),
    }
    match c.call("POST", "experiments/create", None, Some(&obj().with("name", s(name)))) {
        Ok(t) => t
            .get("experiment_id")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .ok_or_else(|| "experiments/create: response has no experiment_id".into()),
        // Someone created it between our two calls.
        Err(e) if e.code == "RESOURCE_ALREADY_EXISTS" => {
            let t = c.call("GET", "experiments/get-by-name", Some(&q), None).map_err(|e| format!("experiments/get-by-name: {e}"))?;
            id_of(&t).ok_or_else(|| "experiments/get-by-name: response has no experiment_id".to_string())
        }
        Err(e) => Err(format!("experiments/create: {e}")),
    }
}

pub fn percent_encode(x: &str) -> String {
    x.bytes()
        .map(|c| if c.is_ascii_alphanumeric() || b"-_.~".contains(&c) { (c as char).to_string() } else { format!("%{c:02X}") })
        .collect()
}

/// True when a complete export of this record id already exists in the experiment.
pub fn already_exported(c: &Client, experiment: &str, record_id: &str) -> Res<bool> {
    if record_id.len() != 64 || !record_id.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("record id {record_id:?} is not a sha256 hex digest"));
    }
    let body = obj()
        .with("experiment_ids", arr(vec![s(experiment)]))
        .with("filter", s(format!("tags.record_id = '{record_id}' and tags.webtrain_export = 'complete'")))
        .with("max_results", i(1));
    let t = c.call("POST", "runs/search", None, Some(&body)).map_err(|e| format!("runs/search: {e}"))?;
    Ok(t.get("runs").and_then(|r| r.as_arr()).is_some_and(|r| !r.is_empty()))
}

/// Creates the run, logs everything, marks it complete and finished (or failed). Returns the MLflow run id.
pub fn export_record(c: &Client, experiment: &str, r: &RunRecord) -> Res<String> {
    let p = payload(r);
    let mut create_tags: Vec<T> =
        vec![kv("mlflow.runName", &format!("{}.{}", r.arm, r.seed.map_or("noseed".to_string(), |n| format!("seed{n}"))))];
    create_tags.push(kv("record_id", &r.id));
    create_tags.push(kv("webtrain_export", "partial"));
    let created = c
        .call(
            "POST",
            "runs/create",
            None,
            Some(&obj().with("experiment_id", s(experiment)).with("start_time", i(p.start_ms)).with("tags", arr(create_tags))),
        )
        .map_err(|e| format!("runs/create: {e}"))?;
    let run_id = created
        .get("run")
        .and_then(|r| r.get("info"))
        .and_then(|i| i.get("run_id"))
        .and_then(|v| v.as_str())
        .ok_or("runs/create: response has no run.info.run_id")?
        .to_string();
    let rest = (|| -> Res<()> {
        for bt in batches(&p.metrics, &p.params, &p.tags) {
            c.call("POST", "runs/log-batch", None, Some(&batch_body(&run_id, p.end_ms, &bt)))
                .map_err(|e| format!("runs/log-batch: {e}"))?;
        }
        let done = Batch { tags: vec![("webtrain_export".into(), "complete".into())], ..Batch::default() };
        c.call("POST", "runs/log-batch", None, Some(&batch_body(&run_id, p.end_ms, &done))).map_err(|e| format!("runs/log-batch: {e}"))?;
        let upd = obj()
            .with("run_id", s(&run_id))
            .with("status", s(if p.finished { "FINISHED" } else { "FAILED" }))
            .with("end_time", i(p.end_ms));
        c.call("POST", "runs/update", None, Some(&upd)).map_err(|e| format!("runs/update: {e}"))?;
        Ok(())
    })();
    if let Err(e) = rest {
        // Best effort: leave the half-made run visibly FAILED and unmarked, so a re-run exports the record again.
        let upd = obj().with("run_id", s(&run_id)).with("status", s("FAILED")).with("end_time", i(p.end_ms));
        let _ = c.call("POST", "runs/update", None, Some(&upd));
        return Err(format!("record {}: run {run_id} left incomplete: {e}", &r.id[..12]));
    }
    Ok(run_id)
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Summary {
    /// `(record id, MLflow run id)`
    pub exported: Vec<(String, String)>,
    pub skipped: Vec<String>,
}

/// Exports every record in `dir` (ids and item tables verified by `load_records`). Stops at the first error.
pub fn export_dir(c: &Client, dir: &Path, experiment_name: &str, mut say: impl FnMut(&str)) -> Res<Summary> {
    let recs = load_records(dir)?;
    let exp = experiment_id(c, experiment_name)?;
    let mut sum = Summary::default();
    for r in &recs {
        let label = format!("{} {}", r.arm, crate::record::seed_label(r.seed));
        if already_exported(c, &exp, &r.id)? {
            say(&format!("{label} ({}): already exported, skipped", &r.id[..12]));
            sum.skipped.push(r.id.clone());
            continue;
        }
        let run_id = export_record(c, &exp, r)?;
        say(&format!("{label} ({}): exported as run {run_id}", &r.id[..12]));
        sum.exported.push((r.id.clone(), run_id));
    }
    Ok(sum)
}
