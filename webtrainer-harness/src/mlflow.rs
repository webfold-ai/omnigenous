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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::tests::sample;
    use crate::record::{write_record, GitRef};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Debug)]
    struct Req {
        method: String,
        target: String,
        headers: Vec<(String, String)>,
        body: String,
    }

    impl Req {
        fn header(&self, k: &str) -> Option<&str> {
            self.headers.iter().find(|(h, _)| h.eq_ignore_ascii_case(k)).map(|(_, v)| v.as_str())
        }
        fn json(&self) -> T {
            parse_json(&self.body).unwrap()
        }
    }

    /// `(status, body, chunked)` for one request; the second argument is the 0-based index of the request.
    type Handler = Box<dyn Fn(&Req, usize) -> (u16, String) + Send>;

    struct Mock {
        port: u16,
        reqs: Arc<Mutex<Vec<Req>>>,
    }

    impl Mock {
        fn start(handler: Handler, chunked: bool) -> Mock {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            let reqs: Arc<Mutex<Vec<Req>>> = Arc::default();
            let seen = reqs.clone();
            std::thread::spawn(move || {
                for conn in l.incoming() {
                    let Ok(mut sock) = conn else { continue };
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let head_end = loop {
                        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break p;
                        }
                        match sock.read(&mut chunk) {
                            Ok(0) | Err(_) => break usize::MAX,
                            Ok(n) => buf.extend_from_slice(&chunk[..n]),
                        }
                    };
                    if head_end == usize::MAX {
                        continue;
                    }
                    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                    let mut lines = head.split("\r\n");
                    let mut first = lines.next().unwrap().split(' ');
                    let (method, target) = (first.next().unwrap().to_string(), first.next().unwrap().to_string());
                    assert_eq!(first.next(), Some("HTTP/1.1"));
                    let headers: Vec<(String, String)> =
                        lines.filter_map(|l| l.split_once(':').map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))).collect();
                    let len = headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("content-length")).map_or(0, |(_, v)| v.parse().unwrap());
                    while buf.len() < head_end + 4 + len {
                        let n = sock.read(&mut chunk).unwrap();
                        buf.extend_from_slice(&chunk[..n]);
                    }
                    let body = String::from_utf8(buf[head_end + 4..head_end + 4 + len].to_vec()).unwrap();
                    let req = Req { method, target, headers, body };
                    let idx = {
                        let mut g = seen.lock().unwrap();
                        g.push(req.clone());
                        g.len() - 1
                    };
                    let (status, out) = handler(&req, idx);
                    let resp = if chunked {
                        let (a, b) = out.split_at(out.len() / 2);
                        format!("HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{a}\r\n{:x}\r\n{b}\r\n0\r\n\r\n", a.len(), b.len())
                    } else {
                        format!(
                            "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out}",
                            out.len()
                        )
                    };
                    let _ = sock.write_all(resp.as_bytes());
                }
            });
            Mock { port, reqs }
        }
        fn uri(&self) -> String {
            format!("http://127.0.0.1:{}", self.port)
        }
        fn requests(&self) -> Vec<Req> {
            self.reqs.lock().unwrap().clone()
        }
    }

    const NO_EXP: &str = r#"{"error_code":"RESOURCE_DOES_NOT_EXIST","message":"Could not find experiment with name 'exp'"}"#;

    /// A well-behaved MLflow: no experiment yet, no run exported yet, run ids r0, r1, ...
    fn server(extra: impl Fn(&Req) -> Option<(u16, String)> + Send + 'static) -> Handler {
        let runs = Arc::new(Mutex::new(0usize));
        Box::new(move |r, _| {
            if let Some(x) = extra(r) {
                return x;
            }
            let path = r.target.split('?').next().unwrap().to_string();
            match path.as_str() {
                "/api/2.0/mlflow/experiments/get-by-name" => (404, NO_EXP.into()),
                "/api/2.0/mlflow/experiments/create" => (200, r#"{"experiment_id":"7"}"#.into()),
                "/api/2.0/mlflow/runs/search" => (200, "{}".into()),
                "/api/2.0/mlflow/runs/create" => {
                    let mut n = runs.lock().unwrap();
                    *n += 1;
                    (200, format!(r#"{{"run":{{"info":{{"run_id":"r{}","experiment_id":"7"}}}}}}"#, *n - 1))
                }
                "/api/2.0/mlflow/runs/log-batch" => (200, "{}".into()),
                "/api/2.0/mlflow/runs/update" => (200, r#"{"run_info":{}}"#.into()),
                other => (404, format!(r#"{{"error_code":"ENDPOINT_NOT_FOUND","message":"{other}"}}"#)),
            }
        })
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("webtrain-mlflow-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn two_records(dir: &Path) -> (RunRecord, RunRecord) {
        let mut a = sample("grad", "gradient", 0, 100.0, Some(1.0), 2.2);
        a.set_env("cpu.model", "Test CPU");
        let a = a.seal("log");
        let mut b = sample("fold", "fold", 1, 10.0, Some(0.02), 2.25);
        b.exit_code = 1;
        let b = b.seal("log");
        write_record(dir, &a, "log").unwrap();
        write_record(dir, &b, "log").unwrap();
        (a, b)
    }

    fn client(m: &Mock, token: Option<&str>) -> Client {
        Client::new(&m.uri(), token.map(str::to_string)).unwrap()
    }

    fn paths(reqs: &[Req]) -> Vec<String> {
        reqs.iter().map(|r| format!("{} {}", r.method, r.target.replace("/api/2.0/mlflow/", ""))).collect()
    }

    fn field<'a>(t: &'a T, k: &str) -> &'a T {
        t.get(k).unwrap_or_else(|| panic!("no {k} in {}", canonical(t)))
    }

    #[test]
    fn exports_every_record_with_exact_paths_methods_headers_and_bodies() {
        let dir = scratch("flow");
        let (a, b) = two_records(&dir);
        let m = Mock::start(server(|_| None), false);
        let c = client(&m, Some("s3cret"));
        let mut lines = Vec::new();
        let sum = export_dir(&c, &dir, "exp", |l| lines.push(l.to_string())).unwrap();
        assert_eq!(sum.exported.len(), 2);
        assert!(sum.skipped.is_empty());
        let reqs = m.requests();
        assert_eq!(
            paths(&reqs),
            [
                "GET experiments/get-by-name?experiment_name=exp",
                "POST experiments/create",
                // load_records sorts by file name: fold.* then grad.*
                "POST runs/search",
                "POST runs/create",
                "POST runs/log-batch",
                "POST runs/log-batch",
                "POST runs/update",
                "POST runs/search",
                "POST runs/create",
                "POST runs/log-batch",
                "POST runs/log-batch",
                "POST runs/update",
            ]
        );
        // headers
        for r in &reqs {
            assert_eq!(r.header("Authorization"), Some("Bearer s3cret"));
            assert_eq!(r.header("Connection"), Some("close"));
            assert_eq!(r.header("Host"), Some(format!("127.0.0.1:{}", m.port).as_str()));
            if r.method == "POST" {
                assert_eq!(r.header("Content-Type"), Some("application/json"));
                assert_eq!(r.header("Content-Length"), Some(r.body.len().to_string().as_str()));
            } else {
                assert!(r.header("Content-Length").is_none() && r.body.is_empty());
            }
        }
        // exact bodies
        assert_eq!(reqs[1].body, r#"{"name":"exp"}"#);
        assert_eq!(
            reqs[2].body,
            format!(
                r#"{{"experiment_ids":["7"],"filter":"tags.record_id = '{}' and tags.webtrain_export = 'complete'","max_results":1}}"#,
                b.id
            )
        );
        assert_eq!(
            reqs[3].body,
            format!(
                r#"{{"experiment_id":"7","start_time":1792713600000,"tags":[{{"key":"mlflow.runName","value":"fold.seed1"}},{{"key":"record_id","value":"{}"}},{{"key":"webtrain_export","value":"partial"}}]}}"#,
                b.id
            )
        );
        assert_eq!(reqs[6].body, r#"{"end_time":1792713610000,"run_id":"r0","status":"FAILED"}"#, "exit code 1 is FAILED");
        assert_eq!(reqs[11].body, r#"{"end_time":1792713700000,"run_id":"r1","status":"FINISHED"}"#);
        // the log-batch of the successful grad record
        let t = reqs[9].json();
        assert_eq!(field(&t, "run_id").as_str(), Some("r1"));
        let metrics: Vec<(String, f64, i64, i64)> = field(&t, "metrics")
            .as_arr()
            .unwrap()
            .iter()
            .map(|x| {
                (
                    field(x, "key").as_str().unwrap().to_string(),
                    field(x, "value").as_f64().unwrap(),
                    field(x, "timestamp").as_i64().unwrap(),
                    field(x, "step").as_i64().unwrap(),
                )
            })
            .collect();
        let names: Vec<&str> = metrics.iter().map(|x| x.0.as_str()).collect();
        assert_eq!(names, ["usd_metered", "in_container_s", "client_elapsed_s", "idle_s", "startup_s", "bits_per_byte"]);
        assert_eq!(metrics[0].1, 1.0);
        assert!(metrics.iter().all(|x| x.2 == 1792713700000 && x.3 == 0));
        let kvs = |k: &str| -> Vec<(String, String)> {
            field(&t, k)
                .as_arr()
                .unwrap()
                .iter()
                .map(|x| (field(x, "key").as_str().unwrap().to_string(), field(x, "value").as_str().unwrap().to_string()))
                .collect()
        };
        let params = kvs("params");
        for (k, v) in [
            ("arm", "grad"),
            ("kind", "gradient"),
            ("seed", "0"),
            ("provider", "local"),
            ("cloud", "local"),
            ("profile", "cpu"),
            ("gpu_count", "1"),
            ("rate_source", "test"),
            ("command", "./x --seed 0"),
        ] {
            assert!(params.contains(&(k.to_string(), v.to_string())), "param {k}={v} in {params:?}");
        }
        let tags = kvs("tags");
        for (k, v) in [
            ("record_id", a.id.as_str()),
            ("git_sha", "abc"),
            ("git_dirty", "false"),
            ("log_sha256", a.log_sha256.as_str()),
            ("job", "j"),
            ("env.cpu.model", "Test CPU"),
        ] {
            assert!(tags.contains(&(k.to_string(), v.to_string())), "tag {k}={v} in {tags:?}");
        }
        assert_eq!(field(&reqs[10].json(), "tags").as_arr().unwrap().len(), 1);
        assert_eq!(
            canonical(&reqs[10].json()),
            r#"{"metrics":[],"params":[],"run_id":"r1","tags":[{"key":"webtrain_export","value":"complete"}]}"#
        );
        assert!(lines.iter().any(|l| l.contains("exported as run r1")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_already_exported_is_skipped_and_rerunning_does_not_duplicate() {
        let dir = scratch("skip");
        let (_a, b) = two_records(&dir);
        let bid = b.id.clone();
        let m = Mock::start(
            server(move |r| {
                (r.target.ends_with("runs/search") && r.body.contains(&bid))
                    .then(|| (200, r#"{"runs":[{"info":{"run_id":"old"}}]}"#.to_string()))
            }),
            false,
        );
        let c = client(&m, None);
        let sum = export_dir(&c, &dir, "exp", |_| {}).unwrap();
        assert_eq!(sum.skipped, vec![b.id.clone()]);
        assert_eq!(sum.exported.len(), 1);
        let reqs = m.requests();
        assert_eq!(reqs.iter().filter(|r| r.target.ends_with("runs/create")).count(), 1, "only the other record is created");
        assert!(reqs.iter().all(|r| r.header("Authorization").is_none()), "no token flag, no header");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_existing_experiment_is_reused_and_a_create_race_is_resolved() {
        let m = Mock::start(
            server(|r| {
                r.target.contains("get-by-name").then(|| (200, r#"{"experiment":{"experiment_id":"42","name":"exp"}}"#.to_string()))
            }),
            true,
        );
        assert_eq!(experiment_id(&client(&m, None), "exp").unwrap(), "42", "also through a chunked response");
        assert_eq!(paths(&m.requests()), ["GET experiments/get-by-name?experiment_name=exp"]);
        // get 404, create says ALREADY_EXISTS, the second get finds it.
        let seen = Arc::new(Mutex::new(0));
        let m = Mock::start(
            server(move |r| {
                let mut n = seen.lock().unwrap();
                if r.target.contains("get-by-name") {
                    *n += 1;
                    return Some(if *n == 1 {
                        (404, NO_EXP.to_string())
                    } else {
                        (200, r#"{"experiment":{"experiment_id":"9"}}"#.to_string())
                    });
                }
                r.target
                    .ends_with("experiments/create")
                    .then(|| (400, r#"{"error_code":"RESOURCE_ALREADY_EXISTS","message":"exists"}"#.to_string()))
            }),
            false,
        );
        assert_eq!(experiment_id(&client(&m, None), "exp").unwrap(), "9");
        // names with spaces and unicode are percent-encoded.
        assert_eq!(percent_encode("a b/é"), "a%20b%2F%C3%A9");
    }

    #[test]
    fn log_batches_respect_every_mlflow_limit() {
        let metrics: Vec<(String, f64)> = (0..2500).map(|n| (format!("m{n}"), n as f64)).collect();
        let params: Vec<(String, String)> = (0..250).map(|n| (format!("p{n}"), "v".into())).collect();
        let tags: Vec<(String, String)> = (0..130).map(|n| (format!("t{n}"), "v".into())).collect();
        let bs = batches(&metrics, &params, &tags);
        let shape: Vec<(usize, usize, usize)> = bs.iter().map(|x| (x.metrics.len(), x.params.len(), x.tags.len())).collect();
        assert_eq!(shape, [(800, 100, 100), (870, 100, 30), (830, 50, 0)]);
        assert!(bs.iter().all(|x| x.metrics.len() <= 1000
            && x.params.len() <= 100
            && x.tags.len() <= 100
            && x.metrics.len() + x.params.len() + x.tags.len() <= 1000));
        // nothing lost, nothing repeated, order kept
        let all: Vec<&str> = bs.iter().flat_map(|x| x.metrics.iter().map(|m| m.0.as_str())).collect();
        assert_eq!(all.len(), 2500);
        assert!(all.iter().enumerate().all(|(n, k)| *k == format!("m{n}")));
        // exactly at and just over the metric limit
        let only = |n: usize| batches(&metrics[..n], &[], &[]).iter().map(|x| x.metrics.len()).collect::<Vec<_>>();
        assert_eq!(only(1000), [1000]);
        assert_eq!(only(1001), [1000, 1]);
        assert_eq!(only(2500), [1000, 1000, 500]);
        assert!(batches(&[], &[], &[]).is_empty());
        let p = |n: usize| batches(&[], &params[..n], &[]).iter().map(|x| x.params.len()).collect::<Vec<_>>();
        assert_eq!((p(100), p(101)), (vec![100], vec![100, 1]));
        // 1000 metrics next to 1 tag: the total limit pushes one metric into a second call.
        let split: Vec<(usize, usize)> =
            batches(&metrics[..1000], &[], &tags[..1]).iter().map(|x| (x.metrics.len(), x.tags.len())).collect();
        assert_eq!(split, [(999, 1), (1, 0)]);
    }

    #[test]
    fn a_record_with_many_metrics_is_sent_in_several_log_batch_calls() {
        let dir = scratch("many");
        let mut r = sample("grad", "gradient", 0, 1.0, Some(0.5), 2.0);
        r.metrics = (0..1500).map(|n| (format!("k{n}"), n as f64)).collect();
        write_record(&dir, &r.seal("log"), "log").unwrap();
        let m = Mock::start(server(|_| None), false);
        export_dir(&client(&m, None), &dir, "exp", |_| {}).unwrap();
        let sizes: Vec<(usize, usize, usize)> = m
            .requests()
            .iter()
            .filter(|r| r.target.ends_with("log-batch"))
            .map(|r| {
                let t = r.json();
                (
                    field(&t, "metrics").as_arr().unwrap().len(),
                    field(&t, "params").as_arr().unwrap().len(),
                    field(&t, "tags").as_arr().unwrap().len(),
                )
            })
            .collect();
        // 5 fixed metrics + 1500: the first call is full (1000 entities), the second carries the rest, the third the marker.
        assert_eq!(sizes.len(), 3);
        assert_eq!(sizes[0].0 + sizes[0].1 + sizes[0].2, 1000);
        assert_eq!(sizes[0].0 + sizes[1].0, 1505, "all 5 + 1500 metrics arrive: {sizes:?}");
        assert_eq!(sizes[2], (0, 0, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn http_errors_and_a_dead_server_are_reported_not_swallowed() {
        let dir = scratch("err");
        two_records(&dir);
        // 4xx on experiment creation.
        let m = Mock::start(
            server(|r| {
                r.target
                    .ends_with("experiments/create")
                    .then(|| (400, r#"{"error_code":"INVALID_PARAMETER_VALUE","message":"bad name"}"#.to_string()))
            }),
            false,
        );
        let e = export_dir(&client(&m, None), &dir, "exp", |_| {}).unwrap_err();
        assert!(e.contains("experiments/create") && e.contains("HTTP 400 INVALID_PARAMETER_VALUE: bad name"), "{e}");
        // 403 from the get: an auth failure is not "experiment missing".
        let m = Mock::start(
            server(|r| r.target.contains("get-by-name").then(|| (403, r#"{"error_code":"PERMISSION_DENIED","message":"no"}"#.to_string()))),
            false,
        );
        assert!(export_dir(&client(&m, None), &dir, "exp", |_| {}).unwrap_err().contains("HTTP 403"));
        // 5xx in the middle of a run: the run is marked FAILED, the error names it, and the export stops.
        let m = Mock::start(server(|r| r.target.ends_with("log-batch").then(|| (500, "internal error, not json".to_string()))), false);
        let e = export_dir(&client(&m, None), &dir, "exp", |_| {}).unwrap_err();
        assert!(e.contains("run r0 left incomplete") && e.contains("HTTP 500") && e.contains("internal error"), "{e}");
        let reqs = m.requests();
        let last = reqs.last().unwrap();
        assert!(last.target.ends_with("runs/update") && last.body.contains("FAILED"), "{:?}", paths(&reqs));
        assert_eq!(reqs.iter().filter(|r| r.target.ends_with("runs/create")).count(), 1, "stops at the first failure");
        // Connection refused.
        let dead = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let c = Client::new(&format!("http://127.0.0.1:{dead}"), None).unwrap();
        let e = c.call("GET", "experiments/get-by-name", Some("experiment_name=x"), None).unwrap_err();
        assert!(e.status.is_none() && e.message.contains("connect"), "{e}");
        assert!(export_dir(&c, &dir, "exp", |_| {}).unwrap_err().contains("connect"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_tampered_record_directory_is_refused_before_any_request() {
        let dir = scratch("tamper");
        let (a, _) = two_records(&dir);
        let p = dir.join(format!("{}.json", crate::record::file_stem(&a)));
        std::fs::write(&p, std::fs::read_to_string(&p).unwrap().replace("\"metered\":\"1000000\"", "\"metered\":\"1\"")).unwrap();
        let m = Mock::start(server(|_| None), false);
        let e = export_dir(&client(&m, None), &dir, "exp", |_| {}).unwrap_err();
        assert!(e.contains("id does not match"), "{e}");
        assert!(m.requests().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_curl_path_sends_the_same_requests_and_keeps_the_token_off_the_command_line() {
        if Command::new("curl").arg("--version").output().is_err() {
            eprintln!("curl is not installed: skipping");
            return;
        }
        let m = Mock::start(server(|_| None), false);
        let mut c = client(&m, Some("tok\"en"));
        c.force_curl = true;
        let t = c.call("POST", "experiments/create", None, Some(&obj().with("name", s("é \"x\"")))).unwrap();
        assert_eq!(field(&t, "experiment_id").as_str(), Some("7"));
        let e = c.call("GET", "experiments/get-by-name", Some("experiment_name=exp"), None).unwrap_err();
        assert_eq!((e.status, e.code.as_str()), (Some(404), "RESOURCE_DOES_NOT_EXIST"));
        let reqs = m.requests();
        assert_eq!(paths(&reqs), ["POST experiments/create", "GET experiments/get-by-name?experiment_name=exp"]);
        assert_eq!(reqs[0].body, "{\"name\":\"é \\\"x\\\"\"}");
        assert_eq!(reqs[0].header("Authorization"), Some("Bearer tok\"en"));
        assert_eq!(reqs[0].header("Content-Type"), Some("application/json"));
        // The argv itself: body by file, headers and token by stdin config.
        let (argv, cfg) =
            curl_argv("POST", "https://h:5000/api/2.0/mlflow/runs/create", Some(Path::new("/tmp/b.json")), Some("T0KEN"), false);
        assert!(argv.iter().all(|a| !a.contains("T0KEN")) && cfg.contains("Authorization: Bearer T0KEN"));
        assert!(argv.windows(2).any(|w| w == ["--data-binary", "@/tmp/b.json"]) && argv.last().unwrap().starts_with("https://h:5000/"));
        assert!(!argv.contains(&"--noproxy".to_string()));
    }

    #[test]
    fn uris_parse_and_bad_ones_are_refused() {
        let e = parse_uri("http://127.0.0.1:5000").unwrap();
        assert_eq!((e.https, e.host.as_str(), e.port, e.base.as_str()), (false, "127.0.0.1", 5000, ""));
        let e = parse_uri("https://mlflow.example.org/prefix/").unwrap();
        assert_eq!((e.https, e.host.as_str(), e.port, e.base.as_str()), (true, "mlflow.example.org", 443, "/prefix"));
        assert_eq!(parse_uri("http://h").unwrap().port, 80);
        for bad in ["ftp://h", "h:5000", "http://", "http://user:pw@h:1", "http://h:99999"] {
            assert!(parse_uri(bad).is_err(), "{bad}");
        }
        let m = Mock::start(server(|r| r.target.starts_with("/pre/api/2.0/mlflow/runs/search").then(|| (200, "{}".to_string()))), false);
        let c = Client::new(&format!("{}/pre/", m.uri()), None).unwrap();
        c.call("POST", "runs/search", None, Some(&obj())).unwrap();
        assert_eq!(m.requests()[0].target, "/pre/api/2.0/mlflow/runs/search");
    }

    #[test]
    fn rfc3339_converts_to_milliseconds_and_keys_are_cleaned() {
        assert_eq!(rfc3339_to_ms("2001-09-09T01:46:40.123456Z"), Some(1_000_000_000_123));
        assert_eq!(rfc3339_to_ms("1970-01-01T00:00:00.000000Z"), Some(0));
        assert_eq!(rfc3339_to_ms("2000-02-29T00:00:00Z"), Some(951_782_400_000));
        assert_eq!(rfc3339_to_ms("2026-10-23T00:00:00.000000Z"), Some(1_792_713_600_000));
        assert_eq!(rfc3339_to_ms("yesterday"), None);
        assert_eq!(rfc3339_to_ms("2026-13-01T00:00:00Z"), None);
        // and it is the inverse of what the harness writes
        let t = std::time::UNIX_EPOCH + std::time::Duration::new(1_700_000_000, 987_654_000);
        assert_eq!(rfc3339_to_ms(&crate::record::rfc3339_micros(t)), Some(1_700_000_000_987));
        assert_eq!(clean_key("a b/c:d.e-f_g"), "a b/c:d.e-f_g");
        assert_eq!(clean_key("loss[0]=é?"), "loss_0__é_");
        assert_eq!(clean_key(&"k".repeat(400)).len(), 250);
    }

    #[test]
    fn payload_maps_labels_git_list_items_long_commands_and_missing_seed() {
        let mut r = RunRecord::current("job", "arm", "fold", None);
        r.provider = "local".into();
        r.started_at = "2026-10-23T00:00:00.000000Z".into();
        r.in_container_s = 2.0;
        r.client_elapsed_s = 3.0;
        r.git = vec![
            GitRef { repo: ".".into(), sha: Some("aaa".into()), dirty: Some(false) },
            GitRef { repo: "fold lib".into(), sha: Some("bbb".into()), dirty: Some(true) },
        ];
        r.labels = vec![("verdict".into(), "pass".into())];
        r.command = vec!["./run".into(), "x".repeat(7000), "it's".into()];
        r.metrics = vec![("nan".into(), f64::NAN), ("bad key[1]".into(), 1.5)];
        r.set_items("{\"i\":0}\n").unwrap();
        let r = r.seal("log");
        let p = payload(&r);
        assert_eq!(p.end_ms - p.start_ms, 3000);
        assert!(p.finished);
        let names: Vec<&str> = p.metrics.iter().map(|x| x.0.as_str()).collect();
        assert_eq!(names, ["in_container_s", "client_elapsed_s", "idle_s", "startup_s", "bad key_1_"], "no usd, no NaN");
        assert!(!p.params.iter().any(|x| x.0 == "seed" || x.0 == "gpu"));
        assert!(p.params.contains(&("label.verdict".to_string(), "pass".to_string())));
        let cmd = &p.params.iter().find(|x| x.0 == "command").unwrap().1;
        assert_eq!(cmd.chars().count(), MAX_PARAM_VALUE_CHARS, "truncated to MLflow's param limit");
        let full = &p.tags.iter().find(|x| x.0 == "command_full").unwrap().1;
        assert!(
            full.chars().count() <= MAX_TAG_VALUE_CHARS && full.starts_with("./run xxxx"),
            "the full command goes to a tag, itself capped"
        );
        let tag = |k: &str| p.tags.iter().find(|x| x.0 == k).map(|x| x.1.as_str());
        assert_eq!(tag("git_sha"), Some("aaa"));
        assert_eq!(tag("git_dirty"), Some("true"));
        assert_eq!(tag("git.fold lib.sha"), Some("bbb"));
        assert_eq!(tag("mlflow.runName"), Some("arm.noseed"));
        assert_eq!(tag("items_rows"), Some("1"));
        assert_eq!(tag("record_id"), Some(r.id.as_str()));
        // a short command keeps its shell quoting and has no command_full tag
        let mut s2 = sample("a", "fold", 0, 1.0, None, 2.0);
        s2.command = vec!["./x".into(), "it's".into()];
        let p2 = payload(&s2.seal("log"));
        assert_eq!(p2.params.iter().find(|x| x.0 == "command").unwrap().1, "./x 'it'\\''s'");
        assert!(!p2.tags.iter().any(|x| x.0 == "command_full"));
        assert!(!p2.metrics.iter().any(|x| x.0 == "usd_metered"));
    }
}
