//! Prime Intellect pods. Create a pod, wait for it, run the arm over ssh through a [`Transport`], and always terminate the pod.
//!
//! The REST calls are the ones the official CLI makes (github.com/PrimeIntellect-ai/prime, packages/prime/src/prime_cli, read at commit
//! cb493d5; the list of what was read and what is inferred is in docs/PROVIDERS.md). Base URL `https://api.primeintellect.ai`, every path
//! under `/api/v1`, header `Authorization: Bearer <key>`:
//!
//! * `GET  /availability/gpus?gpu_type=&gpu_count=&page=&page_size=`  offers: `cloudId`, `gpuType`, `socket`, `provider`, `dataCenter`,
//!   `gpuCount`, `disk`, `vcpu`, `memory`, `stockStatus`, `prices{onDemand,communityPrice,currency}`, `images`, `isSpot`;
//! * `POST /pods`  body `{pod:{...}, provider:{type}, disks:[], team:null}`, answers a pod with its `id`;
//! * `GET  /pods/status?pod_ids=ID`  `{data:[{podId,status,sshConnection,priceHr,installationProgress,installationFailure}]}`;
//! * `DELETE /pods/ID`  terminate;
//! * `GET  /pods/history?offset=&limit=`  `{data:[{id,priceHr,totalBilledPrice,terminatedAt}]}`, used only to print a reconciliation line.
//!
//! The pod is held by a [`PodGuard`]: its `Drop` terminates the pod if it is still alive, so an early return, an `Err` or a panic cannot
//! leave a pod billing. The API key is read by the caller from the environment variable the spec names; it is a function argument here
//! and is never written to a record.
//!
//! Billing: per minute. Cost is `ceil(minutes) x hourly / 60`, with `hourly` the `priceHr` the API returned for the pod (the offer's
//! price if the pod did not carry one), from just before the create call to the moment the terminate call returned. The rate source
//! recorded says which of the two it was.

use super::{url_encode, Clock, HttpClient, HttpRequest};
use crate::runner::{shell_quote, RunResult};
use crate::term::{arr, obj, parse_json, s, TermExt, T};
use crate::transport::{SshAuth, SshTarget, Transport};
use crate::Res;
use cost_estimate::{parse_decimal_minor, Asset};
use std::cell::{Cell, RefCell};
use std::time::Duration;

pub const DEFAULT_BASE_URL: &str = "https://api.primeintellect.ai";
/// No offer matched, the create call was refused, or the API could not be reached: the arm never started (the runner's "cannot start").
pub const EXIT_NOT_STARTED: i64 = 127;
/// The pod was created but never became ready (error status, installation failure, or the ready timeout).
pub const EXIT_NOT_READY: i64 = 150;
pub const EXIT_TIMEOUT: i64 = 124;
/// The ssh transport failed (the command did not run to an exit code).
pub const EXIT_TRANSPORT: i64 = 255;

#[derive(Clone, Debug, PartialEq)]
pub struct PiConfig {
    pub base_url: String,
    /// The pod's name on the dashboard.
    pub name: String,
    /// The API's own spelling, e.g. `H100_80GB`; the spec's `hardware.gpu` is the default.
    pub gpu_type: String,
    pub gpu_count: u32,
    pub image: Option<String>,
    pub disk_gb: Option<u32>,
    pub spot: bool,
    pub data_center: Option<String>,
    pub provider: Option<String>,
    /// Refuse an offer dearer than this (USD per hour for the whole pod).
    pub max_price_hr: Option<f64>,
    pub ssh_auth: SshAuth,
    pub host_key_sha256: Option<String>,
    pub poll_s: f64,
    pub ready_timeout_s: f64,
    pub terminate_retries: u32,
    pub http_timeout_s: u64,
}

impl PiConfig {
    pub fn new(name: &str, gpu_type: &str, gpu_count: u32, ssh_auth: SshAuth) -> PiConfig {
        PiConfig {
            base_url: DEFAULT_BASE_URL.into(),
            name: name.into(),
            gpu_type: gpu_type.into(),
            gpu_count,
            image: None,
            disk_gb: None,
            spot: false,
            data_center: None,
            provider: None,
            max_price_hr: None,
            ssh_auth,
            host_key_sha256: None,
            poll_s: 10.0,
            ready_timeout_s: 900.0,
            terminate_retries: 4,
            http_timeout_s: 30,
        }
    }
}

/// One entry of `/availability/gpus` that can be ordered.
#[derive(Clone, Debug, PartialEq)]
pub struct Offer {
    pub cloud_id: String,
    pub gpu_type: String,
    pub socket: Option<String>,
    pub provider: Option<String>,
    pub data_center: Option<String>,
    pub gpu_count: u32,
    pub disk: Range,
    pub vcpus: Option<i64>,
    pub memory: Option<i64>,
    pub images: Vec<String>,
    /// USD per hour for the whole pod: `communityPrice` if the offer has one, else `onDemand` (the CLI's `Prices.price`).
    pub price_hr: f64,
    /// The price as the API's decimal text, so money is not read through a float.
    pub price_text: String,
    pub is_spot: bool,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Range {
    pub min: Option<i64>,
    pub default: Option<i64>,
    pub max: Option<i64>,
}

fn range(t: Option<&T>) -> Range {
    let g = |k: &str| t.and_then(|x| x.get(k)).and_then(|v| v.as_i64());
    Range { min: g("minCount"), default: g("defaultCount"), max: g("maxCount") }
}

fn opt_str(t: &T, k: &str) -> Option<String> {
    t.get(k).and_then(|v| v.as_str()).map(str::to_string)
}

/// The offer's price and its exact text: communityPrice when present, else onDemand.
fn offer_price(item: &T) -> Option<(f64, String)> {
    let p = item.get("prices")?;
    let text = [p.get("communityPrice"), p.get("onDemand")].into_iter().flatten().find_map(|v| v.as_num_text())?;
    let v: f64 = text.parse().ok()?;
    (v.is_finite() && v >= 0.0).then(|| (v, text.to_string()))
}

/// Stock labels the CLI knows (`STOCK_STATUS_COLORS`): High, Medium, Low. Anything else (an out-of-stock label) is not orderable.
fn in_stock(item: &T) -> bool {
    matches!(item.get("stockStatus").and_then(|v| v.as_str()), Some("High" | "Medium" | "Low"))
}

pub fn parse_offers(body: &str) -> Res<Vec<Offer>> {
    let t = parse_json(body)?;
    let items = t.get("items").and_then(|i| i.as_arr()).ok_or("availability: no 'items' list in the response")?;
    let mut out = vec![];
    for it in items {
        if !in_stock(it) {
            continue;
        }
        let (Some(cloud_id), Some(gpu_type), Some(count), Some((price_hr, price_text))) =
            (opt_str(it, "cloudId"), opt_str(it, "gpuType"), it.get("gpuCount").and_then(|v| v.as_i64()), offer_price(it))
        else {
            continue;
        };
        out.push(Offer {
            cloud_id,
            gpu_type,
            socket: opt_str(it, "socket"),
            provider: opt_str(it, "provider"),
            data_center: opt_str(it, "dataCenter"),
            gpu_count: count.max(0) as u32,
            disk: range(it.get("disk")),
            vcpus: range(it.get("vcpu")).default,
            memory: range(it.get("memory")).default,
            images: it
                .get("images")
                .and_then(|i| i.as_arr())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                .unwrap_or_default(),
            price_hr,
            price_text,
            is_spot: it.get("isSpot").and_then(|v| v.as_bool()).unwrap_or(false),
        });
    }
    Ok(out)
}

/// The cheapest offer that matches the config, or why there is none.
pub fn choose_offer(offers: &[Offer], cfg: &PiConfig) -> Res<Offer> {
    let mut ok: Vec<&Offer> = offers
        .iter()
        .filter(|o| o.gpu_type == cfg.gpu_type && o.gpu_count == cfg.gpu_count && o.is_spot == cfg.spot)
        .filter(|o| cfg.data_center.as_ref().is_none_or(|d| o.data_center.as_ref() == Some(d)))
        .filter(|o| cfg.provider.as_ref().is_none_or(|p| o.provider.as_ref() == Some(p)))
        .collect();
    if ok.is_empty() {
        return Err(format!(
            "no in-stock offer for {}x {} (spot: {}{}{}) among {} listed",
            cfg.gpu_count,
            cfg.gpu_type,
            cfg.spot,
            cfg.data_center.as_ref().map_or(String::new(), |d| format!(", data center {d}")),
            cfg.provider.as_ref().map_or(String::new(), |p| format!(", provider {p}")),
            offers.len()
        ));
    }
    ok.sort_by(|a, b| a.price_hr.total_cmp(&b.price_hr));
    let best = ok[0].clone();
    if let Some(cap) = cfg.max_price_hr {
        if best.price_hr > cap {
            return Err(format!("cheapest offer is ${:.4}/h, above the cap of ${cap:.4}/h", best.price_hr));
        }
    }
    Ok(best)
}

/// The body of `POST /pods`, the shape `prime pods create` sends.
pub fn create_body(cfg: &PiConfig, offer: &Offer) -> Res<String> {
    let disk = match (cfg.disk_gb, offer.disk.default) {
        (Some(d), _) => {
            let d = i64::from(d);
            if offer.disk.min.is_some_and(|m| d < m) || offer.disk.max.is_some_and(|m| d > m) {
                return Err(format!("disk {d} GB is outside the offer's range {:?}..{:?}", offer.disk.min, offer.disk.max));
            }
            Some(d)
        }
        (None, d) => d,
    };
    let num = |v: Option<i64>| v.map_or(T::Nb, |x| crate::term::i(x));
    let image = cfg.image.clone().or_else(|| offer.images.first().cloned());
    let pod = obj()
        .with("name", s(&cfg.name))
        .with("cloudId", s(&offer.cloud_id))
        .with("gpuType", s(&offer.gpu_type))
        .with("socket", offer.socket.as_deref().map_or(T::Nb, s))
        .with("gpuCount", crate::term::i(i64::from(offer.gpu_count)))
        .with("diskSize", num(disk))
        .with("vcpus", num(offer.vcpus))
        .with("memory", num(offer.memory))
        .with("image", image.as_deref().map_or(T::Nb, s))
        .with("dataCenterId", offer.data_center.as_deref().map_or(T::Nb, s))
        .with("maxPrice", T::Nb)
        .with("country", T::Nb)
        .with("security", T::Nb)
        .with("jupyterPassword", T::Nb)
        .with("autoRestart", crate::term::b(false))
        .with("customTemplateId", T::Nb)
        .with("envVars", arr(vec![]));
    let provider = match &offer.provider {
        Some(p) => obj().with("type", s(p)),
        None => obj(),
    };
    Ok(crate::term::canonical(&obj().with("pod", pod).with("provider", provider).with("disks", arr(vec![])).with("team", T::Nb)))
}

/// What the status endpoint says about one pod.
#[derive(Clone, Debug, PartialEq)]
pub struct PodState {
    pub status: String,
    pub ssh: Option<String>,
    pub price_hr: Option<(f64, String)>,
    pub install_progress: Option<i64>,
    pub install_failure: Option<String>,
}

/// `sshConnection` is a string or a list of strings with possible nulls (`[null]` means none yet). The first connection is taken.
fn first_conn(t: Option<&T>) -> Option<String> {
    let t = t?;
    match t.as_arr() {
        Some(a) => a.iter().find_map(|x| x.as_str().map(str::to_string)),
        None => t.as_str().map(str::to_string),
    }
}

pub fn parse_status(body: &str, pod_id: &str) -> Res<PodState> {
    let t = parse_json(body)?;
    let row = t
        .get("data")
        .and_then(|d| d.as_arr())
        .and_then(|a| a.iter().find(|r| r.get("podId").and_then(|v| v.as_str()) == Some(pod_id)).or_else(|| a.first()))
        .ok_or_else(|| format!("status: no entry for pod {pod_id}"))?;
    Ok(PodState {
        status: opt_str(row, "status").ok_or("status: entry without a 'status'")?,
        ssh: first_conn(row.get("sshConnection")),
        price_hr: row.get("priceHr").and_then(|v| v.as_num_text()).and_then(|x| x.parse().ok().map(|f| (f, x.to_string()))),
        install_progress: row.get("installationProgress").and_then(|v| v.as_i64()),
        install_failure: opt_str(row, "installationFailure"),
    })
}

/// `user@host -p 2222` (the CLI splits on ` -p `) or `user@host`.
pub fn parse_ssh_connection(c: &str) -> Res<(String, String, u16)> {
    let (dest, port) = match c.split_once(" -p ") {
        Some((d, p)) => (d.trim(), p.trim().parse::<u16>().map_err(|_| format!("ssh port '{}' is not a number", p.trim()))?),
        None => (c.trim(), 22),
    };
    let (user, host) = dest.split_once('@').ok_or_else(|| format!("ssh connection '{c}' has no user@host"))?;
    if user.is_empty() || host.is_empty() || host.contains(char::is_whitespace) || user.contains(char::is_whitespace) {
        return Err(format!("ssh connection '{c}' is not user@host"));
    }
    Ok((user.to_string(), host.to_string(), port))
}

pub fn pod_ready(p: &PodState) -> bool {
    p.status == "ACTIVE" && p.ssh.is_some() && p.install_progress.is_none_or(|n| n >= 100) && p.install_failure.is_none()
}

/// Statuses after which a pod will never become ready. `ERROR` is the CLI's; the others are inferred names.
fn pod_dead(p: &PodState) -> bool {
    p.install_failure.is_some() || matches!(p.status.as_str(), "ERROR" | "TERMINATED" | "STOPPED" | "FAILED")
}

// ---- billing -----------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Billing {
    pub minutes: u64,
    /// Whole micro-dollars (USD/6), rounded up.
    pub usd_micro: i64,
    pub seconds_billed: f64,
}

/// Dollars-per-hour text to micro-dollars per hour, exactly when the text has at most six decimals, else rounded up.
fn per_h_micro(text: &str, v: f64) -> i64 {
    match parse_decimal_minor(text, Asset::usd_micro().scale()) {
        Ok(m) => m.minor() as i64,
        Err(_) => (v * 1e6).ceil() as i64,
    }
}

/// Per-minute billing: `ceil(minutes) x hourly / 60`, at least one minute. The division by 60 rounds up, never under-reports.
pub fn bill(wall_s: f64, price_text: &str, price_hr: f64) -> Billing {
    let minutes = ((wall_s.max(0.0) / 60.0) - 1e-9).ceil().max(1.0) as u64;
    let h = per_h_micro(price_text, price_hr);
    let usd_micro = (i128::from(minutes as i64) * i128::from(h) + 59) / 60;
    Billing { minutes, usd_micro: usd_micro as i64, seconds_billed: minutes as f64 * 60.0 }
}

// ---- the guard ---------------------------------------------------------------------------------------------

fn req(cfg_timeout: u64, method: &str, base: &str, path: &str, key: &str, body: Option<String>) -> HttpRequest {
    let mut headers = vec![("Authorization".to_string(), format!("Bearer {key}"))];
    if body.is_some() {
        headers.push(("Content-Type".to_string(), "application/json".to_string()));
    }
    HttpRequest {
        method: method.into(),
        url: format!("{}/api/v1{path}", base.trim_end_matches('/')),
        headers,
        body,
        timeout_s: cfg_timeout,
    }
}

/// Owns a live pod. [`PodGuard::terminate`] ends it; `Drop` ends it if nobody did, with the same retries.
pub struct PodGuard<'a> {
    http: &'a dyn HttpClient,
    clock: &'a dyn Clock,
    key: &'a str,
    base: &'a str,
    pub pod_id: String,
    retries: u32,
    timeout_s: u64,
    done: Cell<bool>,
    /// Failures of terminate attempts, for the report.
    pub errors: RefCell<Vec<String>>,
}

impl<'a> PodGuard<'a> {
    pub fn new(http: &'a dyn HttpClient, clock: &'a dyn Clock, key: &'a str, cfg: &'a PiConfig, pod_id: &str) -> PodGuard<'a> {
        PodGuard {
            http,
            clock,
            key,
            base: &cfg.base_url,
            pod_id: pod_id.to_string(),
            retries: cfg.terminate_retries.max(1),
            timeout_s: cfg.http_timeout_s,
            done: Cell::new(false),
            errors: RefCell::new(vec![]),
        }
    }

    pub fn is_terminated(&self) -> bool {
        self.done.get()
    }

    /// `DELETE /pods/ID`, retried. A 404 means the pod is already gone and counts as terminated.
    pub fn terminate(&self) -> Res<()> {
        if self.done.get() {
            return Ok(());
        }
        let mut last = String::new();
        for attempt in 0..self.retries {
            if attempt > 0 {
                self.clock.sleep_s(2.0 * f64::from(attempt));
            }
            match self.http.send(&req(self.timeout_s, "DELETE", self.base, &format!("/pods/{}", url_encode(&self.pod_id)), self.key, None))
            {
                Ok(r) if r.ok() || r.status == 404 => {
                    self.done.set(true);
                    return Ok(());
                }
                Ok(r) => last = format!("HTTP {}: {}", r.status, r.body.chars().take(300).collect::<String>()),
                Err(e) => last = e,
            }
            self.errors.borrow_mut().push(last.clone());
        }
        Err(format!(
            "pod {} NOT terminated after {} attempts ({last}): terminate it by hand, it is still billing",
            self.pod_id, self.retries
        ))
    }
}

impl Drop for PodGuard<'_> {
    fn drop(&mut self) {
        if !self.done.get() {
            if let Err(e) = self.terminate() {
                eprintln!("{e}");
            }
        }
    }
}

// ---- the run -----------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct PiOutcome {
    /// `run.seconds` is the BILLED seconds (whole minutes), so `seconds x rate` is the bill; the wall time is in `wall_s`.
    pub run: RunResult,
    pub pod_id: Option<String>,
    pub wall_s: f64,
    pub billing: Option<Billing>,
    pub price_hr: Option<f64>,
    /// Where the hourly rate came from, for the record's rate source.
    pub rate_source: String,
    pub terminated: bool,
    /// `totalBilledPrice` from `/pods/history`, if it could be read: a cross-check, never used for cost.
    pub api_billed: Option<String>,
}

fn not_started(msg: String, code: i64, argv: &[String], pod: Option<String>, wall: f64) -> PiOutcome {
    PiOutcome {
        run: RunResult { exit_code: code, stdout: String::new(), stderr: msg, seconds: 0.0, argv: argv.to_vec() },
        pod_id: pod,
        wall_s: wall,
        billing: None,
        price_hr: None,
        rate_source: "none: no pod was billed".into(),
        terminated: true,
        api_billed: None,
    }
}

fn api_error(what: &str, r: &super::HttpResponse) -> String {
    format!("{what}: HTTP {}: {}", r.status, r.body.chars().take(400).collect::<String>())
}

fn fetch_offers(http: &dyn HttpClient, key: &str, cfg: &PiConfig) -> Res<Vec<Offer>> {
    let path = format!("/availability/gpus?gpu_type={}&gpu_count={}&page=1&page_size=100", url_encode(&cfg.gpu_type), cfg.gpu_count);
    let r = http.send(&req(cfg.http_timeout_s, "GET", &cfg.base_url, &path, key, None))?;
    if !r.ok() {
        return Err(api_error("availability", &r));
    }
    parse_offers(&r.body)
}

/// The whole life of one arm run: offer, create, ready, run, terminate. `timeout` bounds the arm command itself.
#[allow(clippy::too_many_arguments)]
pub fn run_pod(
    http: &dyn HttpClient,
    transport: &dyn Transport,
    clock: &dyn Clock,
    api_key: &str,
    cfg: &PiConfig,
    command: &[String],
    seed: i64,
    timeout: Duration,
) -> PiOutcome {
    let t0 = clock.now_s();
    let offer = match fetch_offers(http, api_key, cfg).and_then(|o| choose_offer(&o, cfg)) {
        Ok(o) => o,
        Err(e) => return not_started(format!("primeintellect: {e}"), EXIT_NOT_STARTED, command, None, clock.now_s() - t0),
    };
    let body = match create_body(cfg, &offer) {
        Ok(b) => b,
        Err(e) => return not_started(format!("primeintellect: {e}"), EXIT_NOT_STARTED, command, None, clock.now_s() - t0),
    };
    // Billing is assumed to start at the create call (inferred; docs/PROVIDERS.md), so the clock starts here.
    let t_create = clock.now_s();
    let created = http.send(&req(cfg.http_timeout_s, "POST", &cfg.base_url, "/pods", api_key, Some(body)));
    let pod_id = match created {
        Ok(r) if r.ok() => match parse_json(&r.body).ok().and_then(|t| opt_str(&t, "id")) {
            Some(id) => id,
            None => {
                return not_started(
                    format!("primeintellect: create answered {} without a pod id, so no pod can be terminated from here: check the dashboard. Body: {}", r.status, r.body.chars().take(300).collect::<String>()),
                    EXIT_NOT_STARTED,
                    command,
                    None,
                    clock.now_s() - t0,
                )
            }
        },
        Ok(r) => return not_started(format!("primeintellect: {}", api_error("create pod", &r)), EXIT_NOT_STARTED, command, None, clock.now_s() - t0),
        Err(e) => {
            // The request may or may not have reached the API: say so, because a pod could exist.
            return not_started(format!("primeintellect: create pod request failed ({e}); a pod may exist, check the dashboard"), EXIT_NOT_STARTED, command, None, clock.now_s() - t0);
        }
    };
    let guard = PodGuard::new(http, clock, api_key, cfg, &pod_id);

    let mut price: (f64, String) = (offer.price_hr, offer.price_text.clone());
    let mut rate_source =
        format!("primeintellect offer price ${}/h (availability, cloudId {}); pod priceHr not seen", offer.price_text, offer.cloud_id);
    let mut notes: Vec<String> = vec![];
    let mut http_errors = 0;
    let mut ready: Option<PodState> = None;
    let mut not_ready_why = String::new();
    while clock.now_s() - t_create <= cfg.ready_timeout_s {
        match http.send(&req(
            cfg.http_timeout_s,
            "GET",
            &cfg.base_url,
            &format!("/pods/status?pod_ids={}", url_encode(&pod_id)),
            api_key,
            None,
        )) {
            Ok(r) if r.ok() => {
                http_errors = 0;
                match parse_status(&r.body, &pod_id) {
                    Ok(p) => {
                        if let Some(pr) = &p.price_hr {
                            price = pr.clone();
                            rate_source = format!("primeintellect API priceHr ${}/h for pod {pod_id}", pr.1);
                        }
                        if pod_dead(&p) {
                            not_ready_why = format!("pod {pod_id} status {} {}", p.status, p.install_failure.clone().unwrap_or_default());
                            break;
                        }
                        if pod_ready(&p) {
                            ready = Some(p);
                            break;
                        }
                    }
                    Err(e) => not_ready_why = e,
                }
            }
            Ok(r) => {
                http_errors += 1;
                not_ready_why = api_error("pod status", &r);
            }
            Err(e) => {
                http_errors += 1;
                not_ready_why = e;
            }
        }
        if http_errors >= 5 {
            break;
        }
        clock.sleep_s(cfg.poll_s);
    }

    let (exit_code, stdout, mut stderr) = match &ready {
        None => {
            if not_ready_why.is_empty() {
                not_ready_why = format!("not ready after {:.0} s", cfg.ready_timeout_s);
            }
            (EXIT_NOT_READY, String::new(), format!("primeintellect: pod {pod_id} never became ready: {not_ready_why}\n"))
        }
        Some(p) => match p.ssh.as_deref().map(parse_ssh_connection) {
            Some(Ok((user, host, port))) => {
                let target = SshTarget {
                    host,
                    port,
                    user,
                    auth: cfg.ssh_auth.clone(),
                    host_key_sha256: cfg.host_key_sha256.clone(),
                    warpgate_target: None,
                };
                let remote = format!("PTYK_SEED={seed} {}", command.iter().map(|a| shell_quote(a)).collect::<Vec<_>>().join(" "));
                let started = clock.now_s();
                match transport.exec(&target, &remote, &[("PTYK_SEED".to_string(), seed.to_string())], timeout) {
                    Ok(o) => (o.exit_code, o.stdout, o.stderr),
                    Err(e) => {
                        let timed_out = clock.now_s() - started >= timeout.as_secs_f64() || e.to_lowercase().contains("timeout");
                        (if timed_out { EXIT_TIMEOUT } else { EXIT_TRANSPORT }, String::new(), format!("ssh to the pod failed: {e}\n"))
                    }
                }
            }
            Some(Err(e)) => (EXIT_NOT_READY, String::new(), format!("primeintellect: {e}\n")),
            None => (EXIT_NOT_READY, String::new(), "primeintellect: ready pod without an ssh connection\n".to_string()),
        },
    };

    // Terminate before reading the clock for billing: billing stops when the delete returns.
    let term = guard.terminate();
    let wall_s = clock.now_s() - t_create;
    let bill = bill(wall_s, &price.1, price.0);
    let terminated = term.is_ok();
    if let Err(e) = &term {
        stderr.push_str(&format!("{e}\n"));
    }
    stderr.push_str(&format!(
        "primeintellect: pod {pod_id}, {:.0} s wall, {} billed minutes at ${}/h = ${:.6} (rate source: {rate_source})\n",
        wall_s,
        bill.minutes,
        price.1,
        bill.usd_micro as f64 / 1e6
    ));
    for n in &notes {
        stderr.push_str(n);
        stderr.push('\n');
    }
    let api_billed = if terminated { history_billed(http, api_key, cfg, &pod_id) } else { None };
    if let Some(b) = &api_billed {
        stderr.push_str(&format!("primeintellect: /pods/history totalBilledPrice for {pod_id}: {b} (cross-check only)\n"));
    }
    notes.clear();
    PiOutcome {
        run: RunResult { exit_code, stdout, stderr, seconds: bill.seconds_billed, argv: command.to_vec() },
        pod_id: Some(pod_id),
        wall_s,
        price_hr: Some(price.0),
        billing: Some(bill),
        rate_source,
        terminated,
        api_billed,
    }
}

/// The pod configuration an arm describes, and the name of the environment variable that holds the API key.
pub fn config_for_arm(arm: &crate::spec::Arm) -> Res<(PiConfig, String)> {
    let o = arm.prime.as_ref().ok_or("primeintellect arm without a primeintellect block")?;
    let gpu = o
        .gpu_type
        .clone()
        .or_else(|| arm.hardware.gpu.clone())
        .ok_or("primeintellect needs a GPU: hardware.gpu or primeintellect.gpu_type")?;
    let name: String = format!("ptyk-{}", arm.name).chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '-' }).collect();
    let mut c = PiConfig::new(&name, &gpu, arm.hardware.count, o.auth.clone());
    c.image = o.image.clone();
    c.disk_gb = o.disk_gb;
    c.spot = arm.hardware.spot;
    c.data_center = o.data_center.clone();
    c.provider = o.provider.clone();
    c.max_price_hr = o.max_price_hr;
    c.host_key_sha256 = o.host_key_sha256.clone();
    if let Some(t) = o.ready_timeout_s {
        c.ready_timeout_s = t;
    }
    Ok((c, o.api_key_env.clone()))
}

/// `totalBilledPrice` of the pod from the history endpoint, as text. Best effort: the history may lag the termination.
fn history_billed(http: &dyn HttpClient, key: &str, cfg: &PiConfig, pod_id: &str) -> Option<String> {
    let r = http.send(&req(cfg.http_timeout_s, "GET", &cfg.base_url, "/pods/history?offset=0&limit=100", key, None)).ok()?;
    if !r.ok() {
        return None;
    }
    let t = parse_json(&r.body).ok()?;
    let row = t.get("data")?.as_arr()?.iter().find(|r| r.get("id").and_then(|v| v.as_str()) == Some(pod_id))?;
    row.get("totalBilledPrice")?.as_num_text().map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::super::testutil::{resp, FakeClock, FakeHttp, FakeTransport};
    use super::*;
    use crate::transport::ExecOutput;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::rc::Rc;

    const OFFERS: &str = r#"{"totalCount":4,"items":[
      {"cloudId":"cid-dear","gpuType":"H100_80GB","socket":"PCIe","provider":"datacrunch","dataCenter":"FIN-01","country":"FI","gpuCount":1,"gpuMemory":80,
       "disk":{"minCount":50,"defaultCount":100,"maxCount":500},"vcpu":{"defaultCount":16},"memory":{"defaultCount":120},"stockStatus":"High",
       "prices":{"onDemand":2.99,"communityPrice":null,"currency":"USD"},"images":["ubuntu_22_cuda_12","pytorch"],"isSpot":false},
      {"cloudId":"cid-cheap","gpuType":"H100_80GB","socket":"SXM5","provider":"runpod","dataCenter":"US-1","gpuCount":1,
       "disk":{"minCount":20,"defaultCount":80,"maxCount":200},"vcpu":{"defaultCount":8},"memory":{"defaultCount":64},"stockStatus":"Low",
       "prices":{"onDemand":2.5,"communityPrice":2.4,"currency":"USD"},"images":["ubuntu_22_cuda_12"],"isSpot":false},
      {"cloudId":"cid-out","gpuType":"H100_80GB","provider":"x","gpuCount":1,"stockStatus":"Unavailable","prices":{"onDemand":0.5,"currency":"USD"},"isSpot":false},
      {"cloudId":"cid-spot","gpuType":"H100_80GB","provider":"y","gpuCount":1,"stockStatus":"High","prices":{"onDemand":1.1,"currency":"USD"},"isSpot":true},
      {"cloudId":"cid-2x","gpuType":"H100_80GB","provider":"z","gpuCount":2,"stockStatus":"High","prices":{"onDemand":1.0,"currency":"USD"},"isSpot":false}]}"#;

    fn cfg() -> PiConfig {
        let mut c = PiConfig::new("harness-arm", "H100_80GB", 1, SshAuth::KeyFile { path: "/k".into(), passphrase_env: None });
        c.poll_s = 5.0;
        c.ready_timeout_s = 60.0;
        c.terminate_retries = 3;
        c
    }

    fn cmd() -> Vec<String> {
        vec!["./arm".into(), "--note".into(), "a b".into()]
    }

    fn status_body(status: &str, ssh: &str, progress: &str) -> String {
        format!(
            r#"{{"data":[{{"podId":"pod-1","providerType":"runpod","status":"{status}","sshConnection":{ssh},"priceHr":2.4,"installationProgress":{progress},"installationFailure":null}}]}}"#
        )
    }

    /// An API that works: offers, create, one pending poll, then ready, delete 204, history.
    fn good_api() -> FakeHttp {
        FakeHttp::new(|r, n| {
            let path = r.url.split("/api/v1").nth(1).unwrap();
            match (r.method.as_str(), path.split('?').next().unwrap()) {
                ("GET", "/availability/gpus") => resp(200, OFFERS),
                ("POST", "/pods") => resp(200, r#"{"id":"pod-1","status":"PENDING","gpuName":"H100_80GB","gpuCount":1}"#),
                ("GET", "/pods/status") => {
                    if n == 0 {
                        resp(200, &status_body("PENDING", "[null]", "null"))
                    } else if n == 1 {
                        resp(200, &status_body("ACTIVE", "\"root@10.0.0.9 -p 2222\"", "40"))
                    } else {
                        resp(200, &status_body("ACTIVE", "[\"root@10.0.0.9 -p 2222\"]", "100"))
                    }
                }
                ("DELETE", "/pods/pod-1") => resp(204, ""),
                ("GET", "/pods/history") => {
                    resp(200, r#"{"total_count":1,"offset":0,"limit":100,"data":[{"id":"pod-1","priceHr":2.4,"totalBilledPrice":0.08}]}"#)
                }
                other => Err(format!("unexpected {other:?}")),
            }
        })
    }

    fn ssh_ok() -> FakeTransport {
        FakeTransport::new(|_, _| {
            Ok(ExecOutput { exit_code: 0, stdout: "PTYK_METRICS {\"m\": 1}\n".into(), stderr: String::new(), seconds: 3.0 })
        })
    }

    #[test]
    fn picks_the_cheapest_in_stock_offer_of_the_right_shape() {
        let offers = parse_offers(OFFERS).unwrap();
        assert_eq!(offers.len(), 4, "the unavailable one is dropped");
        let o = choose_offer(&offers, &cfg()).unwrap();
        assert_eq!((o.cloud_id.as_str(), o.price_text.as_str()), ("cid-cheap", "2.4"), "communityPrice wins over onDemand");
        let mut c = cfg();
        c.spot = true;
        assert_eq!(choose_offer(&offers, &c).unwrap().cloud_id, "cid-spot");
        c = cfg();
        c.gpu_count = 2;
        assert_eq!(choose_offer(&offers, &c).unwrap().cloud_id, "cid-2x");
        c = cfg();
        c.provider = Some("datacrunch".into());
        assert_eq!(choose_offer(&offers, &c).unwrap().cloud_id, "cid-dear");
        c.data_center = Some("nowhere".into());
        assert!(choose_offer(&offers, &c).unwrap_err().contains("no in-stock offer"));
        c = cfg();
        c.max_price_hr = Some(2.0);
        assert!(choose_offer(&offers, &c).unwrap_err().contains("above the cap"));
        c = cfg();
        c.gpu_type = "B200".into();
        assert!(choose_offer(&offers, &c).is_err());
        assert!(parse_offers("{}").is_err());
    }

    #[test]
    fn the_create_body_is_the_clis_shape_and_checks_the_disk_range() {
        let offers = parse_offers(OFFERS).unwrap();
        let o = choose_offer(&offers, &cfg()).unwrap();
        let b = parse_json(&create_body(&cfg(), &o).unwrap()).unwrap();
        let pod = b.get("pod").unwrap();
        assert_eq!(pod.get("cloudId").unwrap().as_str(), Some("cid-cheap"));
        assert_eq!(pod.get("gpuType").unwrap().as_str(), Some("H100_80GB"));
        assert_eq!(pod.get("socket").unwrap().as_str(), Some("SXM5"));
        assert_eq!(pod.get("diskSize").unwrap().as_i64(), Some(80), "the offer's default");
        assert_eq!(pod.get("vcpus").unwrap().as_i64(), Some(8));
        assert_eq!(pod.get("image").unwrap().as_str(), Some("ubuntu_22_cuda_12"));
        assert_eq!(pod.get("name").unwrap().as_str(), Some("harness-arm"));
        assert_eq!(pod.get("autoRestart").unwrap().as_bool(), Some(false));
        assert_eq!(b.get("provider").unwrap().get("type").unwrap().as_str(), Some("runpod"));
        assert!(b.get("team").is_some() && b.get("disks").unwrap().as_arr().unwrap().is_empty());
        let mut c = cfg();
        c.disk_gb = Some(150);
        c.image = Some("mine/img:1".into());
        let b = parse_json(&create_body(&c, &o).unwrap()).unwrap();
        assert_eq!(b.get("pod").unwrap().get("diskSize").unwrap().as_i64(), Some(150));
        assert_eq!(b.get("pod").unwrap().get("image").unwrap().as_str(), Some("mine/img:1"));
        c.disk_gb = Some(500);
        assert!(create_body(&c, &o).unwrap_err().contains("outside"));
    }

    #[test]
    fn ssh_connection_strings_and_pod_readiness() {
        assert_eq!(parse_ssh_connection("root@10.0.0.9 -p 2222").unwrap(), ("root".into(), "10.0.0.9".into(), 2222));
        assert_eq!(parse_ssh_connection("ubuntu@h.example").unwrap(), ("ubuntu".into(), "h.example".into(), 22));
        for bad in ["host-only", "@h", "u@", "u@h -p x", "u@h x"] {
            assert!(parse_ssh_connection(bad).is_err(), "{bad}");
        }
        let ready = parse_status(&status_body("ACTIVE", "\"u@h\"", "100"), "pod-1").unwrap();
        assert!(pod_ready(&ready));
        assert!(!pod_ready(&parse_status(&status_body("ACTIVE", "\"u@h\"", "60"), "pod-1").unwrap()), "still installing");
        assert!(!pod_ready(&parse_status(&status_body("ACTIVE", "[null]", "null"), "pod-1").unwrap()), "no ssh yet");
        assert!(!pod_ready(&parse_status(&status_body("PENDING", "\"u@h\"", "null"), "pod-1").unwrap()));
        assert!(parse_status("{\"data\":[]}", "pod-1").is_err());
    }

    #[test]
    fn billing_is_ceil_minutes_times_hourly_over_sixty_in_exact_micro_dollars() {
        let b = bill(61.0, "2.4", 2.4);
        assert_eq!((b.minutes, b.usd_micro, b.seconds_billed), (2, 80_000, 120.0));
        assert_eq!(bill(60.0, "2.4", 2.4).minutes, 1);
        assert_eq!(bill(3600.0, "2.4", 2.4).usd_micro, 2_400_000);
        assert_eq!(bill(3601.0, "2.4", 2.4).minutes, 61);
        assert_eq!(bill(0.2, "2.4", 2.4).minutes, 1, "at least one minute");
        // 1 minute at $0.01/h is 166.67 micro-dollars: rounded up, never under-reported.
        assert_eq!(bill(10.0, "0.01", 0.01).usd_micro, 167);
        // More than six decimals falls back to a rounded-up float.
        assert_eq!(bill(60.0, "0.1234567", 0.1234567).usd_micro, (123_457 + 59) / 60);
    }

    #[test]
    fn the_happy_path_creates_waits_runs_terminates_and_bills_per_minute() {
        let http = good_api();
        let tr = ssh_ok();
        let clock = FakeClock::new();
        let o = run_pod(&http, &tr, &clock, "pi-secret-key", &cfg(), &cmd(), 3, Duration::from_secs(600));
        assert_eq!(o.run.exit_code, 0, "{}", o.run.stderr);
        assert!(o.terminated);
        assert_eq!(o.pod_id.as_deref(), Some("pod-1"));
        let calls = http.calls();
        assert!(calls[0].starts_with("GET https://api.primeintellect.ai/api/v1/availability/gpus?gpu_type=H100_80GB&gpu_count=1"));
        assert_eq!(calls[1], "POST https://api.primeintellect.ai/api/v1/pods");
        assert_eq!(calls.iter().filter(|c| c.starts_with("GET") && c.contains("/pods/status?pod_ids=pod-1")).count(), 3);
        assert_eq!(calls.iter().filter(|c| c.starts_with("DELETE")).count(), 1);
        assert!(http.reqs.borrow().iter().all(|r| r.headers[0] == ("Authorization".into(), "Bearer pi-secret-key".into())));
        // The command ran on the host from sshConnection, with the seed, quoted.
        assert_eq!(tr.log(), vec!["PTYK_SEED=3 ./arm --note 'a b'"]);
        let t = &tr.targets.borrow()[0];
        assert_eq!((t.host.as_str(), t.port, t.user.as_str()), ("10.0.0.9", 2222, "root"));
        assert_eq!(tr.envs.borrow()[0], vec![("PTYK_SEED".to_string(), "3".to_string())]);
        // Two status polls slept 5 s each: 10 s wall, one billed minute at the API's priceHr of 2.4.
        let b = o.billing.unwrap();
        assert_eq!((b.minutes, b.usd_micro), (1, 40_000));
        assert_eq!(o.run.seconds, 60.0);
        assert!(o.rate_source.contains("API priceHr $2.4/h"), "{}", o.rate_source);
        assert_eq!(o.api_billed.as_deref(), Some("0.08"));
        assert!(!o.run.stderr.contains("pi-secret-key"));
    }

    #[test]
    fn the_pod_is_terminated_when_the_command_fails_and_when_ssh_fails() {
        for ssh in [
            FakeTransport::new(|_, _| Ok(ExecOutput { exit_code: 9, stdout: String::new(), stderr: "boom".into(), seconds: 1.0 })),
            FakeTransport::new(|_, _| Err("connection refused".into())),
        ] {
            let http = good_api();
            let o = run_pod(&http, &ssh, &FakeClock::new(), "k", &cfg(), &cmd(), 0, Duration::from_secs(60));
            assert!(o.run.exit_code == 9 || o.run.exit_code == EXIT_TRANSPORT, "{}", o.run.exit_code);
            assert!(o.terminated);
            assert_eq!(http.calls().iter().filter(|c| c.starts_with("DELETE")).count(), 1);
        }
    }

    #[test]
    fn an_ssh_timeout_is_a_124_and_still_terminates() {
        let http = good_api();
        let ssh = FakeTransport::new(|_, _| Err("command timeout after 60 s".into()));
        let o = run_pod(&http, &ssh, &FakeClock::new(), "k", &cfg(), &cmd(), 0, Duration::from_secs(60));
        assert_eq!(o.run.exit_code, 124);
        assert!(http.calls().iter().any(|c| c.starts_with("DELETE")));
    }

    #[test]
    fn a_pod_that_never_becomes_ready_is_terminated_and_reported() {
        let http = FakeHttp::new(|r, _| {
            let path = r.url.split("/api/v1").nth(1).unwrap().split('?').next().unwrap().to_string();
            match (r.method.as_str(), path.as_str()) {
                ("GET", "/availability/gpus") => resp(200, OFFERS),
                ("POST", "/pods") => resp(201, r#"{"id":"pod-1"}"#),
                ("GET", "/pods/status") => resp(200, &status_body("PENDING", "[null]", "null")),
                ("DELETE", _) => resp(200, "{}"),
                _ => resp(200, "{\"data\":[]}"),
            }
        });
        let tr = ssh_ok();
        let clock = FakeClock::new();
        let o = run_pod(&http, &tr, &clock, "k", &cfg(), &cmd(), 0, Duration::from_secs(60));
        assert_eq!(o.run.exit_code, EXIT_NOT_READY);
        assert!(o.terminated && tr.log().is_empty(), "the command never ran");
        assert!(o.run.stderr.contains("not ready after 60 s"));
        assert!(http.calls().iter().any(|c| c.starts_with("DELETE")));
        assert!(clock.now_s() > 60.0 && clock.now_s() < 70.0);
        // An ERROR status stops the wait at once.
        let http = FakeHttp::new(|r, _| {
            let path = r.url.split("/api/v1").nth(1).unwrap().split('?').next().unwrap().to_string();
            match (r.method.as_str(), path.as_str()) {
                ("GET", "/availability/gpus") => resp(200, OFFERS),
                ("POST", "/pods") => resp(200, r#"{"id":"pod-1"}"#),
                ("GET", "/pods/status") => resp(200, &status_body("ERROR", "null", "null")),
                _ => resp(200, "{\"data\":[]}"),
            }
        });
        let o = run_pod(&http, &tr, &FakeClock::new(), "k", &cfg(), &cmd(), 0, Duration::from_secs(60));
        assert_eq!(o.run.exit_code, EXIT_NOT_READY);
        assert!(o.run.stderr.contains("status ERROR"));
        assert!(http.calls().iter().any(|c| c.starts_with("DELETE")));
    }

    #[test]
    fn a_failed_creation_starts_nothing_and_has_nothing_to_terminate() {
        let http =
            FakeHttp::new(|r, _| if r.method == "GET" { resp(200, OFFERS) } else { resp(402, r#"{"detail":"insufficient balance"}"#) });
        let tr = ssh_ok();
        let o = run_pod(&http, &tr, &FakeClock::new(), "k", &cfg(), &cmd(), 0, Duration::from_secs(60));
        assert_eq!(o.run.exit_code, EXIT_NOT_STARTED);
        assert!(o.run.stderr.contains("402") && o.run.stderr.contains("insufficient balance"));
        assert_eq!((o.pod_id, o.billing, o.run.seconds), (None, None, 0.0));
        assert!(http.calls().iter().all(|c| !c.starts_with("DELETE")));
        assert!(tr.log().is_empty());
        // No offer at all: nothing is created.
        let http = FakeHttp::new(|_, _| resp(200, r#"{"items":[]}"#));
        let o = run_pod(&http, &tr, &FakeClock::new(), "k", &cfg(), &cmd(), 0, Duration::from_secs(60));
        assert_eq!(o.run.exit_code, EXIT_NOT_STARTED);
        assert_eq!(http.calls().len(), 1);
        // A create answered with 200 but no id cannot be cleaned up from here: the message says to check the dashboard.
        let http = FakeHttp::new(|r, _| if r.method == "GET" { resp(200, OFFERS) } else { resp(200, "{}") });
        let o = run_pod(&http, &tr, &FakeClock::new(), "k", &cfg(), &cmd(), 0, Duration::from_secs(60));
        assert!(o.run.stderr.contains("without a pod id") && o.run.stderr.contains("dashboard"));
        // A transport error on create: a pod may exist.
        let http = FakeHttp::new(|r, _| if r.method == "GET" { resp(200, OFFERS) } else { Err("curl failed (28)".into()) });
        let o = run_pod(&http, &tr, &FakeClock::new(), "k", &cfg(), &cmd(), 0, Duration::from_secs(60));
        assert!(o.run.stderr.contains("a pod may exist"));
    }

    #[test]
    fn terminate_retries_and_says_loudly_when_it_cannot() {
        let http = FakeHttp::new(|r, n| {
            if r.method == "DELETE" {
                if n < 2 {
                    resp(500, "oops")
                } else {
                    resp(200, "{}")
                }
            } else {
                resp(200, "{}")
            }
        });
        let clock = FakeClock::new();
        let c = cfg();
        let g = PodGuard::new(&http, &clock, "k", &c, "p9");
        g.terminate().unwrap();
        assert!(g.is_terminated());
        assert_eq!(g.errors.borrow().len(), 2);
        assert_eq!(http.calls().iter().filter(|c| c.starts_with("DELETE")).count(), 3);
        g.terminate().unwrap();
        assert_eq!(http.calls().iter().filter(|c| c.starts_with("DELETE")).count(), 3, "an ended pod is not deleted twice");
        drop(g);
        assert_eq!(http.calls().iter().filter(|c| c.starts_with("DELETE")).count(), 3, "Drop does nothing after a clean terminate");
        // A 404 means it is already gone.
        let http404 = FakeHttp::new(|_, _| resp(404, "{}"));
        let g = PodGuard::new(&http404, &clock, "k", &c, "p9");
        assert!(g.terminate().is_ok());
        // Always failing: an error that names the pod and says it is still billing; the run reports terminated = false.
        let bad = FakeHttp::new(|r, _| match (r.method.as_str(), r.url.split("/api/v1").nth(1).unwrap().split('?').next().unwrap()) {
            ("GET", "/availability/gpus") => resp(200, OFFERS),
            ("POST", "/pods") => resp(200, r#"{"id":"pod-1"}"#),
            ("GET", "/pods/status") => resp(200, &status_body("ACTIVE", "\"u@h\"", "100")),
            _ => resp(503, "down"),
        });
        let o = run_pod(&bad, &ssh_ok(), &FakeClock::new(), "k", &cfg(), &cmd(), 0, Duration::from_secs(60));
        assert!(!o.terminated);
        assert!(o.run.stderr.contains("NOT terminated") && o.run.stderr.contains("still billing"));
    }

    #[test]
    fn dropping_the_guard_terminates_the_pod_even_on_a_panic() {
        let http = Rc::new(FakeHttp::new(|_, _| resp(204, "")));
        let clock = FakeClock::new();
        let c = cfg();
        {
            let _g = PodGuard::new(&*http, &clock, "k", &c, "pod-drop");
        }
        assert_eq!(http.calls(), vec!["DELETE https://api.primeintellect.ai/api/v1/pods/pod-drop"]);
        let http2 = FakeHttp::new(|_, _| resp(204, ""));
        let r = catch_unwind(AssertUnwindSafe(|| {
            let _g = PodGuard::new(&http2, &clock, "k", &c, "pod-panic");
            panic!("the arm runner blew up");
        }));
        assert!(r.is_err());
        assert_eq!(http2.calls(), vec!["DELETE https://api.primeintellect.ai/api/v1/pods/pod-panic"]);
    }

    #[test]
    fn a_panicking_transport_still_terminates_the_pod() {
        let http = good_api();
        let ssh = FakeTransport::new(|_, _| panic!("transport bug"));
        let clock = FakeClock::new();
        let r = catch_unwind(AssertUnwindSafe(|| run_pod(&http, &ssh, &clock, "k", &cfg(), &cmd(), 0, Duration::from_secs(60))));
        assert!(r.is_err());
        assert_eq!(http.calls().iter().filter(|c| c.starts_with("DELETE")).count(), 1, "{:?}", http.calls());
    }
}
