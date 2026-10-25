//! Kubernetes through a host that has `kubectl` configured (an ssh host, or a Warpgate `user:target`). Renders a `batch/v1` Job as compact
//! JSON, applies it with `kubectl apply -f -`, polls `kubectl get job` and `kubectl get pods -l job-name=NAME`, fetches the pod log with
//! `kubectl logs`, maps the Job and pod state to the harness exit codes, and always deletes the Job. Everything goes through a
//! [`Transport`], so the control flow is tested with a scripted fake and a fake clock; no kube client crate, no curl, nothing run locally.
//! It targets any cluster the host's kubeconfig reaches: DigitalOcean DOKS, a bare cluster, an NVIDIA Run:ai / KAI-Scheduler cluster.
//!
//! The Job is held by a [`JobGuard`]: its `Drop` deletes the Job if it is still there, so an early return, an `Err` or a panic cannot leave a
//! GPU pod running. The delete runs on every path: terminal state, harness timeout, boot failure, lost control host.
//!
//! Billing: the seconds are the container accounting (the pod's `startedAt` to `finishedAt`, summed over the Job's pods), not the harness's
//! wall clock. Queue time is not in it. If no pod has both timestamps the wall time since submission is used and the report says so.
//!
//! Exit codes, reusing slurm's where the meaning is the same: Complete 0; Failed with a container exit code, that code; OOMKilled [`EXIT_OOM`];
//! Job reason DeadlineExceeded, and a harness timeout (the pod never scheduled, say) 124; an evicted or preempted pod (reason Evicted or
//! Preempted, or a true `DisruptionTarget` condition) [`EXIT_PREEMPTED`]; an image that will not pull or a container that will not be
//! configured for more than `boot_fail_polls` polls in a row [`EXIT_BOOT_FAIL`]; a Job that vanished or a control host that stayed
//! unreachable [`EXIT_LOST`]; a failure no pod explains [`EXIT_UNKNOWN`]; a Job that could not be applied 127.

use super::slurm::{EXIT_BOOT_FAIL, EXIT_LOST, EXIT_OOM, EXIT_PREEMPTED, EXIT_TIMEOUT, EXIT_UNKNOWN};
use super::Clock;
use crate::runner::{shell_quote, RunResult};
use crate::spec::K8sToleration;
use crate::term::{arr, canonical, i, obj, parse_json, s, TermExt, T};
use crate::transport::{ExecOutput, SshTarget, Transport};
use crate::Res;
use std::cell::{Cell, RefCell};
use std::time::Duration;

/// The container's name in the Job; `kubectl logs -c` names it.
pub const CONTAINER: &str = "arm";
const MANAGED_BY: &str = "webtrain-harness";
/// The scheduler name KAI-Scheduler's quickstart tells a pod to use for `scheduler: kai`.
pub const KAI_SCHEDULER_NAME: &str = "kai-scheduler";
pub const KAI_QUEUE_LABEL: &str = "kai.scheduler/queue";
/// Waiting reasons that mean the container will not start unless somebody changes the spec.
const BOOT_REASONS: [&str; 4] = ["ImagePullBackOff", "ErrImagePull", "CreateContainerConfigError", "InvalidImageName"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
}

impl GpuVendor {
    pub fn parse(v: &str) -> Option<GpuVendor> {
        match v {
            "nvidia" => Some(GpuVendor::Nvidia),
            "amd" => Some(GpuVendor::Amd),
            _ => None,
        }
    }
    /// The extended resource the vendor's device plugin advertises.
    pub fn resource_key(self) -> &'static str {
        match self {
            GpuVendor::Nvidia => "nvidia.com/gpu",
            GpuVendor::Amd => "amd.com/gpu",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct K8sJob {
    /// The Job's name: DNS-1123, at most 63 characters.
    pub name: String,
    pub namespace: String,
    pub image: String,
    pub command: Vec<String>,
    pub seed: i64,
    pub gpu_vendor: GpuVendor,
    /// 0 asks for no GPU resource at all.
    pub gpus: u32,
    /// A Kubernetes quantity: `4`, `500m`.
    pub cpu: Option<String>,
    /// A Kubernetes quantity: `64Gi`, `512M`.
    pub memory: Option<String>,
    pub node_selector: Vec<(String, String)>,
    pub tolerations: Vec<K8sToleration>,
    /// `kai` (`kai-scheduler`, with the queue label), `default` (the cluster's own, nothing set), or a scheduler's own name.
    pub scheduler: Option<String>,
    /// Required with `scheduler: kai`: the `kai.scheduler/queue` label.
    pub queue: Option<String>,
    pub priority_class: Option<String>,
    /// With KAI and no `priority_class`: `train` (preemptible) or `build` (not). Always recorded as an annotation.
    pub preemptible: Option<bool>,
    /// Recorded in an annotation only. KAI's min-guaranteed-runtime is not enforced from here.
    pub min_runtime_s: Option<u64>,
    pub backoff_limit: u32,
    pub ttl_after_finished: Option<u64>,
    /// `spec.activeDeadlineSeconds`: the cluster ends the Job (reason DeadlineExceeded) after this long.
    pub active_deadline_s: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct K8sConfig {
    pub poll_s: f64,
    /// The harness's own limit on how long it waits for a terminal state, queue time included. On expiry the Job is deleted.
    pub harness_timeout_s: f64,
    /// How many polls in a row may find a pod unable to pull its image or be configured before the run is declared a boot failure.
    pub boot_fail_polls: u32,
    /// How many polls in a row may find the Job missing before it is declared lost.
    pub lost_polls: u32,
    /// Consecutive failed control commands tolerated while polling.
    pub max_transport_errors: u32,
    pub log_tail_bytes: u64,
    pub delete_retries: u32,
}

impl Default for K8sConfig {
    fn default() -> Self {
        K8sConfig {
            poll_s: 15.0,
            harness_timeout_s: 3600.0,
            boot_fail_polls: 4,
            lost_polls: 8,
            max_transport_errors: 5,
            log_tail_bytes: 4 * 1024 * 1024,
            delete_retries: 3,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct K8sOutcome {
    pub run: RunResult,
    pub job_name: String,
    /// `Complete`, `Failed (reason)`, `HarnessTimeout`, `BootFail (reason)`; `None` when no terminal state was observed.
    pub state: Option<String>,
    /// Container accounting in seconds, when a pod reported it. `run.seconds` is this, else the wall time.
    pub elapsed_s: Option<f64>,
    /// Whether `kubectl delete` of the Job succeeded. `false` means the Job may still be running: stderr says so.
    pub deleted: bool,
}

// ---- validation --------------------------------------------------------------------------------------------

/// A value that ends up in the manifest or on an argv. The manifest is JSON, so quoting is not the risk; the risk is a name that is not
/// the object the harness thinks it is (a path, a flag, another resource), so only a conservative character set is accepted.
fn charset<'a>(what: &str, v: &'a str, extra: &str, max: usize) -> Res<&'a str> {
    if v.is_empty() || v.len() > max || !v.bytes().all(|c| c.is_ascii_alphanumeric() || extra.as_bytes().contains(&c)) {
        return Err(format!("k8s {what} '{v}': 1 to {max} characters, letters, digits and {extra} only"));
    }
    Ok(v)
}

fn edge_alnum(what: &str, v: &str) -> Res<()> {
    let ok = |c: Option<u8>| c.is_some_and(|c| c.is_ascii_alphanumeric());
    if ok(v.bytes().next()) && ok(v.bytes().last()) {
        Ok(())
    } else {
        Err(format!("k8s {what} '{v}': must start and end with a letter or digit"))
    }
}

/// A DNS-1123 label: lowercase letters, digits and `-`, at most 63 characters, alphanumeric at both ends.
pub fn dns1123<'a>(what: &str, v: &'a str) -> Res<&'a str> {
    if v.bytes().any(|c| c.is_ascii_uppercase()) {
        return Err(format!("k8s {what} '{v}': lowercase only"));
    }
    charset(what, v, "-", 63)?;
    edge_alnum(what, v)?;
    Ok(v)
}

/// A DNS-1123 subdomain (scheduler and priority class names): labels joined by `.`, at most 253 characters.
fn subdomain<'a>(what: &str, v: &'a str) -> Res<&'a str> {
    if v.bytes().any(|c| c.is_ascii_uppercase()) {
        return Err(format!("k8s {what} '{v}': lowercase only"));
    }
    charset(what, v, "-.", 253)?;
    edge_alnum(what, v)?;
    Ok(v)
}

/// A label value or the name part of a label key: at most 63 characters of letters, digits and `- _ .`, alphanumeric at both ends. An
/// empty value is allowed only where `empty_ok` (a node selector may match a label with no value).
fn label_part<'a>(what: &str, v: &'a str, empty_ok: bool) -> Res<&'a str> {
    if v.is_empty() && empty_ok {
        return Ok(v);
    }
    charset(what, v, "-_.", 63)?;
    edge_alnum(what, v)?;
    Ok(v)
}

/// A label key: `name` or `prefix/name`, the prefix a DNS subdomain.
fn label_key<'a>(what: &str, k: &'a str) -> Res<&'a str> {
    match k.split_once('/') {
        Some((p, n)) => {
            subdomain(what, p)?;
            label_part(what, n, false)?;
        }
        None => {
            label_part(what, k, false)?;
        }
    }
    Ok(k)
}

/// A Kubernetes quantity as the spec writes it: digits with an optional fraction and an optional suffix (`m`, `k`, `M`, `Gi`, ...).
fn quantity<'a>(what: &str, v: &'a str) -> Res<&'a str> {
    let digits = v.bytes().take_while(|c| c.is_ascii_digit() || *c == b'.').count();
    let (num, suffix) = v.split_at(digits);
    let ok = !num.is_empty()
        && num.matches('.').count() <= 1
        && !num.starts_with('.')
        && !num.ends_with('.')
        && ["", "m", "k", "M", "G", "T", "P", "E", "Ki", "Mi", "Gi", "Ti", "Pi", "Ei"].contains(&suffix);
    if ok {
        Ok(v)
    } else {
        Err(format!("k8s {what} '{v}': expected a quantity such as 4, 500m, 64Gi"))
    }
}

pub fn job_name_of(arm: &str, seed: i64) -> String {
    // The seed is in the name so the arm's seeds never collide; a minus sign becomes an `n`. Pod names add a hash, so the base stays short.
    let tail = if seed < 0 { format!("-sn{}", seed.unsigned_abs()) } else { format!("-s{seed}") };
    let base: String = arm.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect();
    let base = base.trim_matches('-');
    let base = if base.is_empty() { "arm" } else { base };
    let room = 52usize.saturating_sub(tail.len());
    format!("{}{tail}", base[..base.len().min(room)].trim_end_matches('-'))
}

// ---- manifest rendering ------------------------------------------------------------------------------------

fn map_of(pairs: &[(&str, &str)]) -> T {
    pairs.iter().fold(obj(), |o, (k, v)| o.with(k, s(*v)))
}

fn num(n: u64) -> T {
    i(n as i64)
}

/// The Job as compact JSON (sorted keys, no whitespace, so no raw newline: it is one line). The argv goes in the container's `command`,
/// each word its own JSON string, so nothing in it is interpreted by a shell on the cluster either.
pub fn render_manifest(job: &K8sJob) -> Res<String> {
    if job.command.is_empty() || job.command.iter().any(|a| a.contains('\0')) {
        return Err("k8s job needs a non-empty command without NUL bytes".into());
    }
    let name = dns1123("job name", &job.name)?;
    let ns = dns1123("namespace", &job.namespace)?;
    charset("image", &job.image, "._/:@-", 255)?;
    edge_alnum("image", &job.image)?;
    let kai = job.scheduler.as_deref() == Some("kai");
    match (&job.queue, kai) {
        (None, true) => return Err("k8s scheduler kai needs a queue (the kai.scheduler/queue label)".into()),
        (Some(_), false) => return Err("k8s queue only applies to scheduler kai".into()),
        _ => {}
    }
    let scheduler_name = match job.scheduler.as_deref() {
        None | Some("default") => None,
        Some("kai") => Some(KAI_SCHEDULER_NAME),
        Some(other) => Some(subdomain("scheduler", other)?),
    };
    let priority = match (&job.priority_class, kai, job.preemptible) {
        (Some(p), _, _) => Some(subdomain("priority class", p)?),
        (None, true, Some(true)) => Some("train"),
        (None, true, Some(false)) => Some("build"),
        _ => None,
    };

    let mut labels = obj().with("app.kubernetes.io/managed-by", s(MANAGED_BY));
    if let Some(q) = &job.queue {
        labels = labels.with(KAI_QUEUE_LABEL, s(label_part("queue", q, false)?));
    }
    let mut annotations = obj();
    if let Some(p) = job.preemptible {
        annotations = annotations.with("webtrain-harness/preemptible", s(p.to_string()));
    }
    if let Some(m) = job.min_runtime_s {
        annotations = annotations.with("webtrain-harness/min-runtime-s", s(m.to_string()));
    }
    let meta = |extra_name: bool| {
        let mut m = obj().with("labels", labels.clone());
        if extra_name {
            m = m.with("name", s(name)).with("namespace", s(ns));
        }
        if annotations.as_fields().is_some_and(|f| !f.is_empty()) {
            m = m.with("annotations", annotations.clone());
        }
        m
    };

    let mut limits = obj();
    if let Some(c) = &job.cpu {
        limits = limits.with("cpu", s(quantity("cpu", c)?));
    }
    if let Some(m) = &job.memory {
        limits = limits.with("memory", s(quantity("memory", m)?));
    }
    if job.gpus > 0 {
        limits = limits.with(job.gpu_vendor.resource_key(), s(job.gpus.to_string()));
    }
    let mut container = obj()
        .with("name", s(CONTAINER))
        .with("image", s(&job.image))
        .with("command", arr(job.command.iter().map(|a| s(a.as_str())).collect()))
        .with("env", arr(vec![map_of(&[("name", "PTYK_SEED"), ("value", &job.seed.to_string())])]));
    if limits.as_fields().is_some_and(|f| !f.is_empty()) {
        container = container.with("resources", obj().with("limits", limits));
    }

    let mut pod = obj().with("restartPolicy", s("Never")).with("containers", arr(vec![container]));
    if let Some(n) = scheduler_name {
        pod = pod.with("schedulerName", s(n));
    }
    if let Some(p) = priority {
        pod = pod.with("priorityClassName", s(p));
    }
    if !job.node_selector.is_empty() {
        let mut sel = obj();
        for (k, v) in &job.node_selector {
            sel = sel.with(label_key("node selector key", k)?, s(label_part("node selector value", v, true)?));
        }
        pod = pod.with("nodeSelector", sel);
    }
    if !job.tolerations.is_empty() {
        pod = pod.with("tolerations", arr(job.tolerations.iter().map(toleration).collect::<Res<_>>()?));
    }

    let mut spec =
        obj().with("backoffLimit", num(job.backoff_limit as u64)).with("template", obj().with("metadata", meta(false)).with("spec", pod));
    if let Some(t) = job.ttl_after_finished {
        spec = spec.with("ttlSecondsAfterFinished", num(t));
    }
    if let Some(d) = job.active_deadline_s {
        if d == 0 {
            return Err("k8s active deadline must be >= 1 s".into());
        }
        spec = spec.with("activeDeadlineSeconds", num(d));
    }
    let manifest = obj().with("apiVersion", s("batch/v1")).with("kind", s("Job")).with("metadata", meta(true)).with("spec", spec);
    Ok(canonical(&manifest))
}

fn toleration(t: &K8sToleration) -> Res<T> {
    let mut o = obj();
    if let Some(k) = &t.key {
        o = o.with("key", s(label_key("toleration key", k)?));
    }
    let op = t.operator.as_deref().unwrap_or("Equal");
    if !["Exists", "Equal"].contains(&op) {
        return Err(format!("k8s toleration operator '{op}': Exists or Equal"));
    }
    if t.operator.is_some() {
        o = o.with("operator", s(op));
    }
    match (&t.value, op) {
        (Some(_), "Exists") => return Err("k8s toleration: an Exists operator takes no value".into()),
        (Some(v), _) => o = o.with("value", s(label_part("toleration value", v, true)?)),
        _ => {}
    }
    if let Some(e) = &t.effect {
        if !["NoSchedule", "PreferNoSchedule", "NoExecute"].contains(&e.as_str()) {
            return Err(format!("k8s toleration effect '{e}': NoSchedule, PreferNoSchedule or NoExecute"));
        }
        o = o.with("effect", s(e.as_str()));
    }
    Ok(o)
}

/// The command that applies `manifest`: it is one single-quoted word fed to kubectl on stdin, so the host's shell interprets none of it.
pub fn apply_command(manifest: &str) -> String {
    format!("printf '%s' {} | kubectl apply -f -", shell_quote(manifest))
}

pub fn get_job_command(job: &K8sJob) -> String {
    format!("kubectl get job {} -n {} -o json", job.name, job.namespace)
}

pub fn get_pods_command(job: &K8sJob) -> String {
    format!("kubectl get pods -l job-name={} -n {} -o json", job.name, job.namespace)
}

pub fn delete_command(name: &str, ns: &str) -> String {
    format!("kubectl delete job {name} -n {ns} --ignore-not-found")
}

pub fn logs_command(pod: &str, ns: &str, tail_bytes: u64) -> String {
    format!("kubectl logs {pod} -n {ns} -c {CONTAINER} | tail -c {tail_bytes}")
}

// ---- parsing -----------------------------------------------------------------------------------------------

/// The terminal conditions of a Job, from `status.conditions`.
#[derive(Clone, Debug, PartialEq)]
pub struct JobStatus {
    pub complete: bool,
    /// `Some(reason)` when the `Failed` condition is true (`DeadlineExceeded`, `BackoffLimitExceeded`, ...).
    pub failed: Option<String>,
}

impl JobStatus {
    pub fn is_terminal(&self) -> bool {
        self.complete || self.failed.is_some()
    }
}

fn condition_true(t: &T, kind: &str) -> Option<String> {
    let c = t
        .get("status")?
        .get("conditions")?
        .as_arr()?
        .iter()
        .find(|c| c.get("type").and_then(|v| v.as_str()) == Some(kind) && c.get("status").and_then(|v| v.as_str()) == Some("True"))?;
    Some(c.get("reason").and_then(|v| v.as_str()).unwrap_or("").to_string())
}

/// `kubectl get job NAME -o json`.
pub fn parse_job_status(body: &str) -> Res<JobStatus> {
    let t = parse_json(body)?;
    if t.get("kind").and_then(|k| k.as_str()) != Some("Job") {
        return Err("kubectl get job: the answer is not a Job object".into());
    }
    Ok(JobStatus {
        complete: condition_true(&t, "Complete").is_some(),
        failed: condition_true(&t, "Failed").map(|r| if r.is_empty() { "Failed".to_string() } else { r }),
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct Terminated {
    pub exit_code: i64,
    pub reason: Option<String>,
    /// Seconds since the epoch.
    pub started_s: Option<f64>,
    pub finished_s: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PodInfo {
    pub name: String,
    /// `metadata.creationTimestamp` as printed (RFC 3339 in UTC sorts as text).
    pub created: String,
    pub phase: String,
    /// `status.reason`: `Evicted` for a node-pressure eviction.
    pub reason: Option<String>,
    /// A `DisruptionTarget` condition with status True.
    pub disrupted: bool,
    /// The message of a `PodScheduled` condition that is False with reason Unschedulable.
    pub unschedulable: Option<String>,
    /// The waiting reason of the arm's container (`ContainerCreating`, `ImagePullBackOff`, ...).
    pub waiting: Option<String>,
    pub running: bool,
    pub terminated: Option<Terminated>,
}

impl PodInfo {
    /// Why the pod is not running yet, for the report.
    pub fn pending_reason(&self) -> Option<String> {
        let parts: Vec<String> =
            [self.waiting.clone(), self.unschedulable.as_ref().map(|m| format!("Unschedulable: {m}"))].into_iter().flatten().collect();
        (!parts.is_empty()).then(|| parts.join("; "))
    }
    fn started(&self) -> bool {
        self.running || self.terminated.is_some()
    }
}

fn pod_info(p: &T) -> Option<PodInfo> {
    let meta = p.get("metadata")?;
    let st = p.get("status");
    let text = |t: Option<&T>, k: &str| t.and_then(|x| x.get(k)).and_then(|v| v.as_str()).map(str::to_string);
    let conds = st.and_then(|s| s.get("conditions")).and_then(|c| c.as_arr()).unwrap_or(&[]);
    let cond = |kind: &str| conds.iter().find(|c| c.get("type").and_then(|v| v.as_str()) == Some(kind));
    let is_true = |c: &T| c.get("status").and_then(|v| v.as_str()) == Some("True");
    let unschedulable = cond("PodScheduled")
        .filter(|c| {
            c.get("status").and_then(|v| v.as_str()) == Some("False") && c.get("reason").and_then(|v| v.as_str()) == Some("Unschedulable")
        })
        .map(|c| c.get("message").and_then(|v| v.as_str()).unwrap_or("").to_string());
    let statuses = st.and_then(|s| s.get("containerStatuses")).and_then(|c| c.as_arr()).unwrap_or(&[]);
    let cs = statuses.iter().find(|c| c.get("name").and_then(|v| v.as_str()) == Some(CONTAINER)).or_else(|| statuses.first());
    let state = cs.and_then(|c| c.get("state"));
    let terminated = state.and_then(|s| s.get("terminated")).map(|t| Terminated {
        exit_code: t.get("exitCode").and_then(|v| v.as_i64()).unwrap_or(0),
        reason: text(Some(t), "reason"),
        started_s: t.get("startedAt").and_then(|v| v.as_str()).and_then(parse_rfc3339),
        finished_s: t.get("finishedAt").and_then(|v| v.as_str()).and_then(parse_rfc3339),
    });
    Some(PodInfo {
        name: text(Some(meta), "name")?,
        created: text(Some(meta), "creationTimestamp").unwrap_or_default(),
        phase: text(st, "phase").unwrap_or_default(),
        reason: text(st, "reason"),
        disrupted: cond("DisruptionTarget").is_some_and(is_true),
        unschedulable,
        waiting: text(state.and_then(|s| s.get("waiting")), "reason"),
        running: state.and_then(|s| s.get("running")).is_some(),
        terminated,
    })
}

/// `kubectl get pods -l ... -o json`: a `List`. The pods come oldest first.
pub fn parse_pods(body: &str) -> Res<Vec<PodInfo>> {
    let t = parse_json(body)?;
    let items = t.get("items").and_then(|i| i.as_arr()).ok_or("kubectl get pods: no 'items' list in the answer")?;
    let mut pods: Vec<PodInfo> = items.iter().filter_map(pod_info).collect();
    pods.sort_by(|a, b| a.created.cmp(&b.created));
    Ok(pods)
}

/// `2024-05-01T12:30:45Z` (also with a fraction or a `+HH:MM` offset) as seconds since the epoch, as the API server prints timestamps.
pub fn parse_rfc3339(text: &str) -> Option<f64> {
    let (date, rest) = text.trim().split_once('T')?;
    let mut d = date.split('-');
    let (y, m, day): (i64, i64, i64) = (d.next()?.parse().ok()?, d.next()?.parse().ok()?, d.next()?.parse().ok()?);
    if d.next().is_some() || !(1..=12).contains(&m) || !(1..=31).contains(&day) {
        return None;
    }
    let (clock, offset) = match rest.strip_suffix('Z') {
        Some(c) => (c, 0.0),
        None => {
            let i = rest.rfind(['+', '-'])?;
            let (h, mm) = rest[i + 1..].split_once(':')?;
            let secs = h.parse::<f64>().ok()? * 3600.0 + mm.parse::<f64>().ok()? * 60.0;
            (&rest[..i], if rest.as_bytes()[i] == b'+' { secs } else { -secs })
        }
    };
    let mut c = clock.split(':');
    let (h, mi, sec): (f64, f64, f64) = (c.next()?.parse().ok()?, c.next()?.parse().ok()?, c.next()?.parse().ok()?);
    if c.next().is_some() || !(0.0..24.0).contains(&h) || !(0.0..60.0).contains(&mi) || !(0.0..61.0).contains(&sec) {
        return None;
    }
    // Days from the civil date (Howard Hinnant's algorithm).
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day - 1;
    let days = era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468;
    Some(days as f64 * 86400.0 + h * 3600.0 + mi * 60.0 + sec - offset)
}

/// The exit code of a Failed Job: its own reason first, then what the newest pod says.
pub fn map_failure(job_reason: &str, pod: Option<&PodInfo>) -> i64 {
    if job_reason == "DeadlineExceeded" {
        return EXIT_TIMEOUT;
    }
    let Some(p) = pod else { return EXIT_UNKNOWN };
    let reason = p.reason.as_deref();
    if p.terminated.as_ref().and_then(|t| t.reason.as_deref()) == Some("OOMKilled") {
        EXIT_OOM
    } else if p.disrupted || matches!(reason, Some("Evicted" | "Preempted")) {
        // Checked before the exit code: a preempted container dies of SIGTERM and would otherwise read as 143.
        EXIT_PREEMPTED
    } else if reason == Some("DeadlineExceeded") {
        EXIT_TIMEOUT
    } else if let Some(t) = &p.terminated {
        if t.exit_code > 0 {
            t.exit_code
        } else {
            1
        }
    } else {
        EXIT_UNKNOWN
    }
}

/// Container accounting: the sum over the pods of `finishedAt - startedAt`. `None` if no pod has both.
pub fn container_seconds(pods: &[PodInfo]) -> Option<f64> {
    let spans: Vec<f64> = pods
        .iter()
        .filter_map(|p| p.terminated.as_ref())
        .filter_map(|t| Some(t.finished_s? - t.started_s?))
        .filter(|d| *d >= 0.0)
        .collect();
    (!spans.is_empty()).then(|| spans.iter().sum())
}

/// The defaults an arm gives its Job: the `k8s:` block, with the name from the arm and seed, `cpu` and `memory` from `hardware`, and the
/// cluster-side deadline from `timeout_s`. `gpus` is not taken from `hardware`: it is 0 unless the block says so.
pub fn job_for_arm(arm: &crate::spec::Arm, argv: &[String], seed: i64) -> Res<K8sJob> {
    let o = arm.k8s.as_ref().ok_or("k8s arm without a k8s block")?;
    let hw = &arm.hardware;
    let vendor = match o.gpu_vendor.as_deref() {
        None => GpuVendor::Nvidia,
        Some(v) => GpuVendor::parse(v).ok_or_else(|| format!("k8s gpu_vendor '{v}': nvidia or amd"))?,
    };
    Ok(K8sJob {
        name: job_name_of(&arm.name, seed),
        namespace: o.namespace.clone().unwrap_or_else(|| "default".into()),
        image: o.image.clone(),
        command: argv.to_vec(),
        seed,
        gpu_vendor: vendor,
        gpus: o.gpus.unwrap_or(0),
        cpu: o.cpu.clone().or_else(|| hw.vcpus.map(|c| c.to_string())),
        memory: o.memory.clone().or_else(|| hw.mem_gb.map(|m| format!("{}G", m.ceil() as u64))),
        node_selector: o.node_selector.clone(),
        tolerations: o.tolerations.clone(),
        scheduler: o.scheduler.clone(),
        queue: o.queue.clone(),
        priority_class: o.priority_class.clone(),
        preemptible: o.preemptible,
        min_runtime_s: o.min_runtime_s,
        backoff_limit: o.backoff_limit.unwrap_or(0),
        ttl_after_finished: o.ttl_after_finished,
        active_deadline_s: Some(arm.timeout_s),
    })
}

/// The polling configuration of an arm: its `timeout_s` bounds the wait, `k8s.poll_s` the poll interval.
pub fn config_for_arm(arm: &crate::spec::Arm) -> K8sConfig {
    let d = K8sConfig::default();
    K8sConfig { poll_s: arm.k8s.as_ref().and_then(|o| o.poll_s).unwrap_or(d.poll_s), harness_timeout_s: arm.timeout_s as f64, ..d }
}

// ---- the run -----------------------------------------------------------------------------------------------

const CONTROL_TIMEOUT: Duration = Duration::from_secs(60);

fn control(t: &dyn Transport, target: &SshTarget, cmd: &str) -> Result<ExecOutput, String> {
    t.exec(target, cmd, &[], CONTROL_TIMEOUT)
}

fn failed_start(msg: String, wall: f64, argv: &[String], job: &K8sJob) -> K8sOutcome {
    K8sOutcome {
        run: RunResult { exit_code: 127, stdout: String::new(), stderr: msg, seconds: wall, argv: argv.to_vec() },
        job_name: job.name.clone(),
        state: None,
        elapsed_s: None,
        deleted: true,
    }
}

/// Owns a live Job. [`JobGuard::delete`] ends it; `Drop` ends it if nobody did, with the same retries.
struct JobGuard<'a> {
    t: &'a dyn Transport,
    target: &'a SshTarget,
    clock: &'a dyn Clock,
    name: String,
    namespace: String,
    retries: u32,
    done: Cell<bool>,
    /// An explicit [`JobGuard::delete`] ran (and perhaps failed): `Drop` does not run the retries a second time.
    attempted: Cell<bool>,
    failures: RefCell<Vec<String>>,
}

impl JobGuard<'_> {
    /// `kubectl delete job NAME --ignore-not-found`, retried. A Job that is already gone counts as deleted.
    fn delete(&self) -> bool {
        if self.done.get() {
            return true;
        }
        self.attempted.set(true);
        for attempt in 0..self.retries.max(1) {
            match control(self.t, self.target, &delete_command(&self.name, &self.namespace)) {
                Ok(o) if o.exit_code == 0 => {
                    self.done.set(true);
                    return true;
                }
                Ok(o) => self.failures.borrow_mut().push(format!("delete exited {}: {}", o.exit_code, o.stderr.trim())),
                Err(e) => self.failures.borrow_mut().push(format!("delete failed: {e}")),
            }
            if attempt + 1 < self.retries.max(1) {
                self.clock.sleep_s(2.0);
            }
        }
        false
    }
}

impl Drop for JobGuard<'_> {
    fn drop(&mut self) {
        if !self.done.get() && !self.attempted.get() {
            self.delete();
        }
    }
}

enum Poll {
    Status(JobStatus),
    /// kubectl answered NotFound.
    Gone,
    /// kubectl or the transport failed, or the answer was not a Job.
    Error(String),
}

fn poll_job(t: &dyn Transport, target: &SshTarget, job: &K8sJob) -> Poll {
    match control(t, target, &get_job_command(job)) {
        Err(e) => Poll::Error(e),
        Ok(o) if o.exit_code == 0 => parse_job_status(&o.stdout).map_or_else(Poll::Error, Poll::Status),
        Ok(o) if o.stderr.to_ascii_lowercase().contains("notfound") || o.stderr.to_ascii_lowercase().contains("not found") => Poll::Gone,
        Ok(o) => Poll::Error(format!("kubectl exited {}: {}", o.exit_code, o.stderr.trim())),
    }
}

enum End {
    Done(JobStatus),
    Timeout,
    BootFail(String),
    Lost(String),
}

/// Applies `job`, waits for it, returns its log and its accounted time, and deletes it. `Err` only for a malformed job; every runtime failure
/// is a [`K8sOutcome`] with a nonzero exit code and the reason in `run.stderr`, so the caller always has something to record.
pub fn run_k8s(t: &dyn Transport, target: &SshTarget, job: &K8sJob, cfg: &K8sConfig, clock: &dyn Clock) -> Res<K8sOutcome> {
    let manifest = render_manifest(job)?;
    let t0 = clock.now_s();
    let guard = JobGuard {
        t,
        target,
        clock,
        name: job.name.clone(),
        namespace: job.namespace.clone(),
        retries: cfg.delete_retries,
        attempted: Cell::new(false),
        done: Cell::new(true), // armed only once the apply may have created the Job
        failures: RefCell::new(vec![]),
    };
    match control(t, target, &apply_command(&manifest)) {
        Ok(o) if o.exit_code == 0 => guard.done.set(false),
        Ok(o) => {
            // A refused apply created nothing; deleting here could remove a Job of the same name that is not ours.
            return Ok(failed_start(
                format!("kubectl apply exited {}: {}", o.exit_code, o.stderr.trim()),
                clock.now_s() - t0,
                &job.command,
                job,
            ));
        }
        Err(e) => {
            guard.done.set(false); // unknown whether the Job was created: delete it
            return Ok(failed_start(format!("kubectl apply could not be run: {e}"), clock.now_s() - t0, &job.command, job));
        }
    }

    let mut notes: Vec<String> = vec![];
    let mut transport_errors = 0u32;
    let mut unseen = 0u32;
    let mut bad_polls = 0u32;
    let mut pods: Vec<PodInfo> = vec![];
    let end = loop {
        match poll_job(t, target, job) {
            Poll::Status(js) => {
                transport_errors = 0;
                unseen = 0;
                match control(t, target, &get_pods_command(job)) {
                    Ok(o) if o.exit_code == 0 => match parse_pods(&o.stdout) {
                        Ok(p) => pods = p,
                        Err(e) => notes.push(format!("pods not readable: {e}")),
                    },
                    Ok(o) => notes.push(format!("kubectl get pods exited {}: {}", o.exit_code, o.stderr.trim())),
                    Err(e) => notes.push(format!("kubectl get pods failed: {e}")),
                }
                if js.is_terminal() {
                    break End::Done(js);
                }
                match pods.last().and_then(|p| p.waiting.clone()).filter(|w| BOOT_REASONS.contains(&w.as_str())) {
                    Some(w) => {
                        bad_polls += 1;
                        if bad_polls > cfg.boot_fail_polls {
                            break End::BootFail(w);
                        }
                    }
                    None => bad_polls = 0,
                }
            }
            Poll::Gone => {
                unseen += 1;
                if unseen > cfg.lost_polls {
                    break End::Lost("the Job is gone (NotFound) and never reported a terminal state".into());
                }
            }
            Poll::Error(e) => {
                transport_errors += 1;
                if transport_errors > cfg.max_transport_errors {
                    break End::Lost(format!("lost the control host while polling ({e})"));
                }
            }
        }
        if clock.now_s() - t0 > cfg.harness_timeout_s {
            break End::Timeout;
        }
        clock.sleep_s(cfg.poll_s);
    };

    let wall = clock.now_s() - t0;
    // The log first: deleting the Job deletes its pods and their logs.
    let log_pod = pods.iter().rev().find(|p| p.started());
    let log = match log_pod {
        Some(p) => match control(t, target, &logs_command(&p.name, &job.namespace, cfg.log_tail_bytes)) {
            Ok(o) if o.exit_code == 0 && (!o.stdout.is_empty() || o.stderr.trim().is_empty()) => o.stdout,
            Ok(o) => {
                notes.push(format!("log not readable (exit {}): {}", o.exit_code, o.stderr.trim()));
                o.stdout
            }
            Err(e) => {
                notes.push(format!("log fetch failed: {e}"));
                String::new()
            }
        },
        None => {
            notes.push("no pod had started, so there is no log".into());
            String::new()
        }
    };
    if let Some(r) = pods.last().filter(|p| !p.started()).and_then(|p| p.pending_reason()) {
        notes.push(format!("newest pod never started: {r}"));
    }
    let deleted = guard.delete();
    for f in guard.failures.borrow().iter() {
        notes.push(f.clone());
    }
    if !deleted {
        notes.push(format!(
            "job {} NOT deleted: delete it by hand (kubectl delete job {} -n {}), it may still hold a GPU",
            job.name, job.name, job.namespace
        ));
    }

    let last = pods.last();
    let (exit_code, state) = match &end {
        End::Done(js) if js.complete => (0, Some("Complete".to_string())),
        End::Done(js) => {
            let reason = js.failed.clone().unwrap_or_default();
            (map_failure(&reason, last), Some(format!("Failed ({reason})")))
        }
        End::Timeout => {
            notes.push(format!("harness timeout after {:.0} s; job deleted", cfg.harness_timeout_s));
            (EXIT_TIMEOUT, Some("HarnessTimeout".to_string()))
        }
        End::BootFail(w) => {
            notes.push(format!("the container could not start ({w}) for more than {} polls", cfg.boot_fail_polls));
            (EXIT_BOOT_FAIL, Some(format!("BootFail ({w})")))
        }
        End::Lost(why) => {
            notes.push(why.clone());
            notes.push("no terminal state was ever observed".into());
            (EXIT_LOST, None)
        }
    };
    let elapsed_s = container_seconds(&pods);
    let seconds = match elapsed_s {
        Some(e) => e,
        None => {
            notes.push(format!(
                "no pod reported startedAt and finishedAt: billed seconds are the wall time since apply ({wall:.1} s, queue included)"
            ));
            wall
        }
    };
    let mut stderr = format!(
        "k8s job {} (namespace {}): state {} exit {exit_code} elapsed {}",
        job.name,
        job.namespace,
        state.as_deref().unwrap_or("unknown"),
        elapsed_s.map_or("unknown".to_string(), |e| format!("{e:.0} s"))
    );
    for n in &notes {
        stderr.push('\n');
        stderr.push_str(n);
    }
    stderr.push('\n');
    Ok(K8sOutcome {
        run: RunResult { exit_code, stdout: log, stderr, seconds, argv: job.command.clone() },
        job_name: job.name.clone(),
        state,
        elapsed_s,
        deleted,
    })
}

#[cfg(test)]
mod tests {
    use super::super::testutil::{FakeClock, FakeTransport};
    use super::*;
    use crate::transport::SshAuth;

    fn job() -> K8sJob {
        K8sJob {
            name: "fold-arm-s7".into(),
            namespace: "ml".into(),
            image: "ghcr.io/acme/fold:1.2@sha256:abc".into(),
            command: vec!["./arm".into(), "--note".into(), "it's a; rm -rf / $(x)\n\"q\"".into(), "plain".into()],
            seed: 7,
            gpu_vendor: GpuVendor::Nvidia,
            gpus: 2,
            cpu: Some("8".into()),
            memory: Some("64Gi".into()),
            node_selector: vec![("nvidia.com/gpu.product".into(), "NVIDIA-H100-80GB-HBM3".into())],
            tolerations: vec![K8sToleration {
                key: Some("nvidia.com/gpu".into()),
                operator: Some("Exists".into()),
                value: None,
                effect: Some("NoSchedule".into()),
            }],
            scheduler: None,
            queue: None,
            priority_class: None,
            preemptible: None,
            min_runtime_s: None,
            backoff_limit: 0,
            ttl_after_finished: Some(600),
            active_deadline_s: Some(3600),
        }
    }

    fn kai_job() -> K8sJob {
        K8sJob { scheduler: Some("kai".into()), queue: Some("team-a".into()), preemptible: Some(true), min_runtime_s: Some(300), ..job() }
    }

    fn target() -> SshTarget {
        SshTarget {
            host: "bastion".into(),
            port: 22,
            user: "u".into(),
            auth: SshAuth::Agent,
            host_key_sha256: None,
            warpgate_target: Some("k8s-admin".into()),
        }
    }

    fn ok(stdout: &str) -> Result<ExecOutput, String> {
        Ok(ExecOutput { exit_code: 0, stdout: stdout.into(), stderr: String::new(), seconds: 0.1 })
    }

    fn fail(code: i64, stderr: &str) -> Result<ExecOutput, String> {
        Ok(ExecOutput { exit_code: code, stdout: String::new(), stderr: stderr.into(), seconds: 0.1 })
    }

    fn cfg() -> K8sConfig {
        K8sConfig {
            poll_s: 10.0,
            harness_timeout_s: 100.0,
            boot_fail_polls: 2,
            lost_polls: 3,
            max_transport_errors: 2,
            log_tail_bytes: 1000,
            delete_retries: 3,
        }
    }

    fn job_json(cond: Option<(&str, &str)>) -> String {
        let conds = match cond {
            Some((kind, reason)) => format!("[{{\"type\":\"{kind}\",\"status\":\"True\",\"reason\":\"{reason}\"}}]"),
            None => "[]".into(),
        };
        format!("{{\"kind\":\"Job\",\"status\":{{\"conditions\":{conds},\"active\":1}}}}")
    }

    /// One pod in a List. `state` is the container state object, `extra_cond` a pod condition, `reason` the pod's status.reason.
    fn pods_json(name: &str, created: &str, phase: &str, reason: &str, state: &str, extra_cond: &str) -> String {
        let r = if reason.is_empty() { String::new() } else { format!("\"reason\":\"{reason}\",") };
        format!(
            "{{\"kind\":\"List\",\"items\":[{{\"metadata\":{{\"name\":\"{name}\",\"creationTimestamp\":\"{created}\"}},\"status\":{{\"phase\":\"{phase}\",{r}\"conditions\":[{extra_cond}],\"containerStatuses\":[{{\"name\":\"arm\",\"state\":{state}}}]}}}}]}}"
        )
    }

    fn terminated(code: i64, reason: &str, start: &str, end: &str) -> String {
        format!("{{\"terminated\":{{\"exitCode\":{code},\"reason\":\"{reason}\",\"startedAt\":\"{start}\",\"finishedAt\":\"{end}\"}}}}")
    }

    const RUNNING: &str = "{\"running\":{\"startedAt\":\"2025-01-01T00:00:10Z\"}}";

    #[test]
    fn manifest_has_the_job_shape_the_seed_gpus_and_an_argv_not_a_shell_string() {
        let m = parse_json(&render_manifest(&job()).unwrap()).unwrap();
        assert_eq!((m.get("apiVersion").unwrap().as_str(), m.get("kind").unwrap().as_str()), (Some("batch/v1"), Some("Job")));
        let meta = m.get("metadata").unwrap();
        assert_eq!((meta.get("name").unwrap().as_str(), meta.get("namespace").unwrap().as_str()), (Some("fold-arm-s7"), Some("ml")));
        let spec = m.get("spec").unwrap();
        assert_eq!(spec.get("backoffLimit").unwrap().as_i64(), Some(0));
        assert_eq!(spec.get("ttlSecondsAfterFinished").unwrap().as_i64(), Some(600));
        assert_eq!(spec.get("activeDeadlineSeconds").unwrap().as_i64(), Some(3600));
        let pod = spec.get("template").unwrap().get("spec").unwrap();
        assert_eq!(pod.get("restartPolicy").unwrap().as_str(), Some("Never"));
        assert!(pod.get("schedulerName").is_none() && pod.get("priorityClassName").is_none());
        let c = &pod.get("containers").unwrap().as_arr().unwrap()[0];
        assert_eq!(
            (c.get("name").unwrap().as_str(), c.get("image").unwrap().as_str()),
            (Some("arm"), Some("ghcr.io/acme/fold:1.2@sha256:abc"))
        );
        let argv: Vec<&str> = c.get("command").unwrap().as_arr().unwrap().iter().filter_map(|a| a.as_str()).collect();
        assert_eq!(argv, ["./arm", "--note", "it's a; rm -rf / $(x)\n\"q\"", "plain"], "the awkward word survives the JSON round trip");
        let env = &c.get("env").unwrap().as_arr().unwrap()[0];
        assert_eq!((env.get("name").unwrap().as_str(), env.get("value").unwrap().as_str()), (Some("PTYK_SEED"), Some("7")));
        let lim = c.get("resources").unwrap().get("limits").unwrap();
        assert_eq!(
            (lim.get("nvidia.com/gpu").unwrap().as_str(), lim.get("cpu").unwrap().as_str(), lim.get("memory").unwrap().as_str()),
            (Some("2"), Some("8"), Some("64Gi"))
        );
        assert_eq!(pod.get("nodeSelector").unwrap().get("nvidia.com/gpu.product").unwrap().as_str(), Some("NVIDIA-H100-80GB-HBM3"));
        let tol = &pod.get("tolerations").unwrap().as_arr().unwrap()[0];
        assert_eq!((tol.get("operator").unwrap().as_str(), tol.get("effect").unwrap().as_str()), (Some("Exists"), Some("NoSchedule")));
        assert!(!render_manifest(&job()).unwrap().contains('\n'), "compact: one line");
        // AMD key, and no GPU, cpu or memory keys when none is asked for.
        let amd = K8sJob { gpu_vendor: GpuVendor::Amd, gpus: 1, ..job() };
        assert!(
            render_manifest(&amd).unwrap().contains("\"amd.com/gpu\":\"1\"")
                && !render_manifest(&amd).unwrap().contains("nvidia.com/gpu\":")
        );
        let bare =
            K8sJob { gpus: 0, cpu: None, memory: None, node_selector: vec![], tolerations: vec![], ttl_after_finished: None, ..job() };
        let m = render_manifest(&bare).unwrap();
        assert!(!m.contains("resources") && !m.contains("nodeSelector") && !m.contains("tolerations") && !m.contains("ttlSeconds"), "{m}");
    }

    #[test]
    fn kai_sets_the_scheduler_name_the_queue_label_and_a_priority_but_never_a_runtime_guarantee() {
        let m = render_manifest(&kai_job()).unwrap();
        let t = parse_json(&m).unwrap();
        let pod = t.get("spec").unwrap().get("template").unwrap();
        assert_eq!(pod.get("spec").unwrap().get("schedulerName").unwrap().as_str(), Some("kai-scheduler"));
        assert_eq!(pod.get("spec").unwrap().get("priorityClassName").unwrap().as_str(), Some("train"));
        assert_eq!(pod.get("metadata").unwrap().get("labels").unwrap().get("kai.scheduler/queue").unwrap().as_str(), Some("team-a"));
        assert_eq!(t.get("metadata").unwrap().get("labels").unwrap().get("kai.scheduler/queue").unwrap().as_str(), Some("team-a"));
        let ann = pod.get("metadata").unwrap().get("annotations").unwrap();
        assert_eq!(
            (ann.get("webtrain-harness/min-runtime-s").unwrap().as_str(), ann.get("webtrain-harness/preemptible").unwrap().as_str()),
            (Some("300"), Some("true"))
        );
        // preemptible false picks the non-preemptible class; an explicit class wins; other schedulers get their name and no queue.
        let build = render_manifest(&K8sJob { preemptible: Some(false), ..kai_job() }).unwrap();
        assert!(build.contains("\"priorityClassName\":\"build\""));
        let own = render_manifest(&K8sJob { priority_class: Some("inference".into()), ..kai_job() }).unwrap();
        assert!(own.contains("\"priorityClassName\":\"inference\"") && !own.contains("\"train\""));
        let volcano = render_manifest(&K8sJob { scheduler: Some("volcano".into()), preemptible: Some(true), ..job() }).unwrap();
        assert!(
            volcano.contains("\"schedulerName\":\"volcano\"")
                && !volcano.contains("priorityClassName")
                && !volcano.contains("kai.scheduler")
        );
        assert!(!render_manifest(&K8sJob { scheduler: Some("default".into()), ..job() }).unwrap().contains("schedulerName"));
        // The queue is mandatory for kai and meaningless elsewhere.
        assert!(render_manifest(&K8sJob { queue: None, ..kai_job() }).unwrap_err().contains("needs a queue"));
        assert!(render_manifest(&K8sJob { queue: Some("q".into()), ..job() }).unwrap_err().contains("only applies to scheduler kai"));
    }

    #[test]
    fn every_value_that_lands_in_the_manifest_or_an_argv_is_checked() {
        let bad: Vec<(&str, K8sJob)> = vec![
            ("name upper", K8sJob { name: "Fold".into(), ..job() }),
            ("name slash", K8sJob { name: "a/b".into(), ..job() }),
            ("name long", K8sJob { name: "a".repeat(64), ..job() }),
            ("name edge", K8sJob { name: "-a".into(), ..job() }),
            ("name flag", K8sJob { name: "x -n kube-system".into(), ..job() }),
            ("name empty", K8sJob { name: "".into(), ..job() }),
            ("namespace", K8sJob { namespace: "ml; rm".into(), ..job() }),
            ("namespace dot", K8sJob { namespace: "a.b".into(), ..job() }),
            ("image space", K8sJob { image: "img --privileged".into(), ..job() }),
            ("image dash", K8sJob { image: "-img".into(), ..job() }),
            ("cpu", K8sJob { cpu: Some("4\"}".into()), ..job() }),
            ("cpu unit", K8sJob { cpu: Some("4cores".into()), ..job() }),
            ("memory", K8sJob { memory: Some("Gi".into()), ..job() }),
            ("memory dots", K8sJob { memory: Some("1.2.3G".into()), ..job() }),
            ("selector key", K8sJob { node_selector: vec![("a b".into(), "v".into())], ..job() }),
            ("selector value", K8sJob { node_selector: vec![("k".into(), "v\n".into())], ..job() }),
            ("scheduler", K8sJob { scheduler: Some("Bad_Name".into()), ..job() }),
            ("priority", K8sJob { priority_class: Some("a b".into()), ..job() }),
            ("queue", K8sJob { queue: Some("q\"x".into()), ..kai_job() }),
            (
                "toleration op",
                K8sJob { tolerations: vec![K8sToleration { key: None, operator: Some("Any".into()), value: None, effect: None }], ..job() },
            ),
            (
                "toleration effect",
                K8sJob {
                    tolerations: vec![K8sToleration { key: None, operator: None, value: None, effect: Some("Never".into()) }],
                    ..job()
                },
            ),
            (
                "toleration value",
                K8sJob {
                    tolerations: vec![K8sToleration { key: None, operator: Some("Exists".into()), value: Some("x".into()), effect: None }],
                    ..job()
                },
            ),
            ("no command", K8sJob { command: vec![], ..job() }),
            ("nul", K8sJob { command: vec!["a\0b".into()], ..job() }),
            ("deadline", K8sJob { active_deadline_s: Some(0), ..job() }),
        ];
        for (what, j) in bad {
            assert!(render_manifest(&j).is_err(), "{what}");
        }
        assert!(render_manifest(&K8sJob { cpu: Some("500m".into()), memory: Some("1.5Gi".into()), ..job() }).is_ok());
        assert!(
            render_manifest(&K8sJob { node_selector: vec![("k".into(), "".into())], ..job() }).is_ok(),
            "an empty selector value is legal"
        );
    }

    #[test]
    fn job_names_are_dns_labels_with_the_seed_in_them() {
        assert_eq!(job_name_of("Fold ARM_1", 7), "fold-arm-1-s7");
        assert_eq!(job_name_of("x", -3), "x-sn3");
        assert_eq!(job_name_of("___", 0), "arm-s0");
        let long = job_name_of(&"a".repeat(100), 12345);
        assert!(long.len() <= 52 && long.ends_with("-s12345"), "{long}");
        for n in [job_name_of("Weird/Name!", i64::MIN), long, job_name_of("é", 1)] {
            assert!(dns1123("n", &n).is_ok(), "{n}");
        }
    }

    #[test]
    fn the_manifest_travels_as_one_quoted_word_and_the_commands_name_namespace_and_job() {
        let c = apply_command("{\"a\":\"it's\"}");
        assert_eq!(c, "printf '%s' '{\"a\":\"it'\\''s\"}' | kubectl apply -f -");
        let m = render_manifest(&job()).unwrap();
        let c = apply_command(&m);
        assert!(c.starts_with("printf '%s' '{") && c.ends_with("}' | kubectl apply -f -") && c.contains("'\\''"), "{c}");
        assert_eq!(get_job_command(&job()), "kubectl get job fold-arm-s7 -n ml -o json");
        assert_eq!(get_pods_command(&job()), "kubectl get pods -l job-name=fold-arm-s7 -n ml -o json");
        assert_eq!(delete_command("fold-arm-s7", "ml"), "kubectl delete job fold-arm-s7 -n ml --ignore-not-found");
        assert_eq!(logs_command("p-abc", "ml", 99), "kubectl logs p-abc -n ml -c arm | tail -c 99");
    }

    #[test]
    fn parses_job_conditions_pods_and_timestamps() {
        assert_eq!(parse_job_status(&job_json(Some(("Complete", "")))).unwrap(), JobStatus { complete: true, failed: None });
        assert_eq!(parse_job_status(&job_json(Some(("Failed", "DeadlineExceeded")))).unwrap().failed.as_deref(), Some("DeadlineExceeded"));
        assert_eq!(parse_job_status(&job_json(Some(("Failed", "")))).unwrap().failed.as_deref(), Some("Failed"));
        let running = parse_job_status(&job_json(None)).unwrap();
        assert!(!running.is_terminal());
        // FailureTarget alone is not terminal; a False condition is not a condition.
        assert!(!parse_job_status(&job_json(Some(("FailureTarget", "x")))).unwrap().is_terminal());
        assert!(!parse_job_status("{\"kind\":\"Job\",\"status\":{\"conditions\":[{\"type\":\"Failed\",\"status\":\"False\"}]}}")
            .unwrap()
            .is_terminal());
        assert!(parse_job_status("{\"kind\":\"Pod\"}").is_err());
        assert!(parse_job_status("not json").is_err());

        let p = parse_pods(&pods_json(
            "p1",
            "2025-01-01T00:00:00Z",
            "Failed",
            "",
            &terminated(3, "Error", "2025-01-01T00:00:10Z", "2025-01-01T00:01:10Z"),
            "",
        ))
        .unwrap();
        assert_eq!(
            p[0].terminated,
            Some(Terminated { exit_code: 3, reason: Some("Error".into()), started_s: Some(1735689610.0), finished_s: Some(1735689670.0) })
        );
        let pending = parse_pods(&pods_json(
            "p2",
            "2025-01-01T00:00:00Z",
            "Pending",
            "",
            "{\"waiting\":{\"reason\":\"ImagePullBackOff\"}}",
            "{\"type\":\"PodScheduled\",\"status\":\"False\",\"reason\":\"Unschedulable\",\"message\":\"0/3 nodes have gpu\"}",
        ))
        .unwrap();
        assert_eq!(pending[0].waiting.as_deref(), Some("ImagePullBackOff"));
        assert_eq!(pending[0].unschedulable.as_deref(), Some("0/3 nodes have gpu"));
        assert_eq!(pending[0].pending_reason().as_deref(), Some("ImagePullBackOff; Unschedulable: 0/3 nodes have gpu"));
        let dis = parse_pods(&pods_json(
            "p3",
            "x",
            "Failed",
            "",
            RUNNING,
            "{\"type\":\"DisruptionTarget\",\"status\":\"True\",\"reason\":\"PreemptionByScheduler\"}",
        ))
        .unwrap();
        assert!(dis[0].disrupted && dis[0].running);
        assert!(parse_pods("{\"kind\":\"List\",\"items\":[]}").unwrap().is_empty());
        assert!(parse_pods("{}").is_err());
        // Oldest first.
        let two = "{\"items\":[{\"metadata\":{\"name\":\"b\",\"creationTimestamp\":\"2025-01-02T00:00:00Z\"}},{\"metadata\":{\"name\":\"a\",\"creationTimestamp\":\"2025-01-01T00:00:00Z\"}}]}";
        assert_eq!(parse_pods(two).unwrap().iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);

        assert_eq!(parse_rfc3339("1970-01-01T00:00:00Z"), Some(0.0));
        assert_eq!(parse_rfc3339("2000-03-01T00:00:00Z"), Some(951868800.0));
        assert_eq!(parse_rfc3339("2024-02-29T12:00:00.5Z"), Some(1709208000.5));
        assert_eq!(parse_rfc3339("2025-01-01T02:00:00+02:00"), parse_rfc3339("2025-01-01T00:00:00Z"));
        assert_eq!(parse_rfc3339("2025-01-01T00:00:00-01:30"), Some(1735689600.0 + 5400.0));
        for bad in ["", "2025-01-01", "2025-13-01T00:00:00Z", "2025-01-01T25:00:00Z", "yesterday", "2025-01-01T00:00:00"] {
            assert_eq!(parse_rfc3339(bad), None, "{bad}");
        }
    }

    fn pod(reason: Option<&str>, disrupted: bool, t: Option<(i64, &str)>) -> PodInfo {
        PodInfo {
            name: "p".into(),
            created: String::new(),
            phase: "Failed".into(),
            reason: reason.map(String::from),
            disrupted,
            unschedulable: None,
            waiting: None,
            running: false,
            terminated: t.map(|(c, r)| Terminated { exit_code: c, reason: Some(r.into()), started_s: None, finished_s: None }),
        }
    }

    #[test]
    fn failures_map_to_distinct_harness_exit_codes() {
        assert_eq!(map_failure("BackoffLimitExceeded", Some(&pod(None, false, Some((3, "Error"))))), 3);
        assert_eq!(map_failure("BackoffLimitExceeded", Some(&pod(None, false, Some((0, "Error"))))), 1);
        assert_eq!(map_failure("DeadlineExceeded", Some(&pod(None, false, Some((143, "Error"))))), 124);
        assert_eq!(map_failure("BackoffLimitExceeded", Some(&pod(Some("DeadlineExceeded"), false, None))), 124);
        assert_eq!(map_failure("BackoffLimitExceeded", Some(&pod(None, false, Some((137, "OOMKilled"))))), EXIT_OOM);
        assert_eq!(map_failure("BackoffLimitExceeded", Some(&pod(Some("Evicted"), false, None))), EXIT_PREEMPTED);
        assert_eq!(map_failure("BackoffLimitExceeded", Some(&pod(Some("Preempted"), false, None))), EXIT_PREEMPTED);
        assert_eq!(
            map_failure("BackoffLimitExceeded", Some(&pod(None, true, Some((143, "Error"))))),
            EXIT_PREEMPTED,
            "SIGTERM from a preemption is not 143"
        );
        assert_eq!(map_failure("BackoffLimitExceeded", Some(&pod(None, false, None))), EXIT_UNKNOWN);
        assert_eq!(map_failure("BackoffLimitExceeded", None), EXIT_UNKNOWN);
        let distinct = [EXIT_OOM, EXIT_PREEMPTED, EXIT_UNKNOWN, EXIT_BOOT_FAIL, EXIT_LOST, EXIT_TIMEOUT];
        for (n, a) in distinct.iter().enumerate() {
            assert!(distinct[..n].iter().all(|b| b != a), "{distinct:?}");
        }
    }

    #[test]
    fn container_seconds_sum_the_pods_that_have_both_timestamps() {
        let mut a = pod(None, false, Some((0, "Completed")));
        a.terminated.as_mut().unwrap().started_s = Some(100.0);
        a.terminated.as_mut().unwrap().finished_s = Some(160.5);
        let mut b = a.clone();
        b.terminated.as_mut().unwrap().finished_s = Some(110.0);
        let mut c = a.clone();
        c.terminated.as_mut().unwrap().finished_s = None;
        let mut backwards = a.clone();
        backwards.terminated.as_mut().unwrap().finished_s = Some(50.0);
        assert_eq!(container_seconds(&[a.clone()]), Some(60.5));
        assert_eq!(container_seconds(&[a, b, c, backwards]), Some(70.5));
        assert_eq!(container_seconds(&[pod(None, false, None)]), None);
        assert_eq!(container_seconds(&[]), None);
    }

    /// A cluster that answers `polls` Job polls as running, then `end`, with `pods` for every pod query.
    fn cluster(running_polls: usize, end: Option<(&'static str, &'static str)>, pods: String, delete_exit: i64) -> FakeTransport {
        let seen = Cell::new(0usize);
        FakeTransport::new(move |cmd, _| {
            if cmd.contains("kubectl apply") {
                ok("job.batch/fold-arm-s7 created\n")
            } else if cmd.starts_with("kubectl get job") {
                let n = seen.get();
                seen.set(n + 1);
                ok(&job_json(if n < running_polls { None } else { end }))
            } else if cmd.starts_with("kubectl get pods") {
                ok(&pods)
            } else if cmd.starts_with("kubectl logs") {
                ok("epoch 1\nPTYK_METRICS {\"m\": 1}\n")
            } else if cmd.starts_with("kubectl delete") {
                if delete_exit == 0 {
                    ok("job.batch \"fold-arm-s7\" deleted\n")
                } else {
                    fail(delete_exit, "forbidden")
                }
            } else {
                Err(format!("unexpected {cmd}"))
            }
        })
    }

    fn deletes(tr: &FakeTransport) -> usize {
        tr.log().iter().filter(|c| c.starts_with("kubectl delete")).count()
    }

    #[test]
    fn a_successful_job_is_applied_polled_logged_deleted_and_billed_by_container_time() {
        let pods = pods_json(
            "fold-arm-s7-abc",
            "2025-01-01T00:00:00Z",
            "Succeeded",
            "",
            &terminated(0, "Completed", "2025-01-01T00:02:00Z", "2025-01-01T00:07:30Z"),
            "",
        );
        let tr = cluster(2, Some(("Complete", "")), pods, 0);
        let clock = FakeClock::new();
        let o = run_k8s(&tr, &target(), &job(), &cfg(), &clock).unwrap();
        assert_eq!(o.run.exit_code, 0);
        assert_eq!(o.state.as_deref(), Some("Complete"));
        assert_eq!(o.run.seconds, 330.0, "billed from startedAt to finishedAt, not from the 20 s of polling");
        assert_eq!(o.elapsed_s, Some(330.0));
        assert!(o.run.stdout.contains("PTYK_METRICS") && o.deleted);
        let log = tr.log();
        assert!(log[0].starts_with("printf '%s' '{") && log[0].ends_with("| kubectl apply -f -"));
        assert_eq!(log[1], "kubectl get job fold-arm-s7 -n ml -o json");
        assert_eq!(log[2], "kubectl get pods -l job-name=fold-arm-s7 -n ml -o json");
        let tail = &log[log.len() - 2..];
        assert_eq!(
            tail,
            ["kubectl logs fold-arm-s7-abc -n ml -c arm | tail -c 1000", "kubectl delete job fold-arm-s7 -n ml --ignore-not-found"]
        );
        assert_eq!(deletes(&tr), 1);
        assert!((clock.now_s() - 20.0).abs() < 1e-9, "two sleeps of 10 s");
        assert!(
            tr.targets.borrow().iter().all(|t| t.warpgate_target.as_deref() == Some("k8s-admin")),
            "every command goes through the target"
        );
    }

    #[test]
    fn failure_oom_deadline_and_eviction_states_come_through_and_the_job_is_always_deleted() {
        let t = |c: i64, r: &str| terminated(c, r, "2025-01-01T00:00:10Z", "2025-01-01T00:00:40Z");
        let cases: Vec<(String, Option<(&'static str, &'static str)>, i64)> = vec![
            (pods_json("p", "a", "Failed", "", &t(2, "Error"), ""), Some(("Failed", "BackoffLimitExceeded")), 2),
            (pods_json("p", "a", "Failed", "", &t(137, "OOMKilled"), ""), Some(("Failed", "BackoffLimitExceeded")), EXIT_OOM),
            (pods_json("p", "a", "Failed", "", &t(143, "Error"), ""), Some(("Failed", "DeadlineExceeded")), 124),
            (pods_json("p", "a", "Failed", "Evicted", "{}", ""), Some(("Failed", "BackoffLimitExceeded")), EXIT_PREEMPTED),
            (
                pods_json("p", "a", "Failed", "", &t(143, "Error"), "{\"type\":\"DisruptionTarget\",\"status\":\"True\"}"),
                Some(("Failed", "BackoffLimitExceeded")),
                EXIT_PREEMPTED,
            ),
        ];
        for (pods, end, code) in cases {
            let tr = cluster(0, end, pods, 0);
            let o = run_k8s(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
            assert_eq!(o.run.exit_code, code, "{:?}", o.state);
            assert!(o.run.stderr.contains("k8s job fold-arm-s7"));
            assert_eq!(deletes(&tr), 1);
        }
        // A pod that never started has no log and no container time: wall time, said so.
        let tr = cluster(0, Some(("Failed", "BackoffLimitExceeded")), pods_json("p", "a", "Failed", "Evicted", "{}", ""), 0);
        let o = run_k8s(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
        assert!(o.run.stderr.contains("wall time since apply") && o.run.stderr.contains("no pod had started"));
        assert!(!tr.log().iter().any(|c| c.starts_with("kubectl logs")));
    }

    #[test]
    fn an_unschedulable_pod_waits_for_the_harness_timeout_then_the_job_is_deleted_and_it_is_a_124() {
        let pending = pods_json(
            "p",
            "a",
            "Pending",
            "",
            "{\"waiting\":{\"reason\":\"ContainerCreating\"}}",
            "{\"type\":\"PodScheduled\",\"status\":\"False\",\"reason\":\"Unschedulable\",\"message\":\"0/3 nodes: insufficient nvidia.com/gpu\"}",
        );
        let tr = cluster(usize::MAX, None, pending, 0);
        let clock = FakeClock::new();
        let o = run_k8s(&tr, &target(), &job(), &cfg(), &clock).unwrap();
        assert_eq!(o.run.exit_code, 124);
        assert_eq!(o.state.as_deref(), Some("HarnessTimeout"));
        assert!(
            o.run.stderr.contains("harness timeout after 100 s") && o.run.stderr.contains("insufficient nvidia.com/gpu"),
            "{}",
            o.run.stderr
        );
        assert!(o.run.stderr.contains("queue included"));
        assert_eq!(deletes(&tr), 1);
        assert!(clock.now_s() >= 100.0);
        // The delete is after the last poll.
        assert!(tr.log().last().unwrap().starts_with("kubectl delete"));
    }

    #[test]
    fn an_image_that_will_not_pull_is_a_boot_failure_only_after_it_persists() {
        let bad = pods_json("p", "a", "Pending", "", "{\"waiting\":{\"reason\":\"ImagePullBackOff\"}}", "");
        let tr = cluster(usize::MAX, None, bad, 0);
        let clock = FakeClock::new();
        let o = run_k8s(&tr, &target(), &job(), &cfg(), &clock).unwrap();
        assert_eq!(o.run.exit_code, EXIT_BOOT_FAIL);
        assert_eq!(o.state.as_deref(), Some("BootFail (ImagePullBackOff)"));
        assert_eq!(
            tr.log().iter().filter(|c| c.starts_with("kubectl get job")).count(),
            3,
            "boot_fail_polls 2: the third bad poll decides"
        );
        assert!(clock.now_s() < 100.0 && deletes(&tr) == 1);
        // A flicker (ErrImagePull, then Running) resets the count, and the job then completes.
        let seen = Cell::new(0usize);
        let tr = FakeTransport::new(move |cmd, _| {
            if cmd.contains("kubectl apply") {
                ok("created")
            } else if cmd.starts_with("kubectl get job") {
                ok(&job_json(if seen.get() < 4 { None } else { Some(("Complete", "")) }))
            } else if cmd.starts_with("kubectl get pods") {
                let n = seen.get();
                seen.set(n + 1);
                let state = [
                    "{\"waiting\":{\"reason\":\"ErrImagePull\"}}",
                    "{\"waiting\":{\"reason\":\"ErrImagePull\"}}",
                    RUNNING,
                    "{\"waiting\":{\"reason\":\"ImagePullBackOff\"}}",
                ];
                ok(&pods_json("p", "a", "Running", "", state.get(n).copied().unwrap_or(RUNNING), ""))
            } else {
                ok("")
            }
        });
        let o = run_k8s(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
        assert_eq!(o.run.exit_code, 0, "{}", o.run.stderr);
    }

    #[test]
    fn a_vanished_job_is_lost_after_retries_and_still_deleted() {
        let tr = FakeTransport::new(|cmd, _| {
            if cmd.contains("kubectl apply") {
                ok("created")
            } else if cmd.starts_with("kubectl get job") {
                fail(1, "Error from server (NotFound): jobs.batch \"fold-arm-s7\" not found")
            } else {
                ok("")
            }
        });
        let o = run_k8s(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
        assert_eq!(o.run.exit_code, EXIT_LOST);
        assert!(o.state.is_none() && o.run.stderr.contains("no terminal state") && o.run.stderr.contains("NotFound"));
        assert_eq!(tr.log().iter().filter(|c| c.starts_with("kubectl get job")).count(), 4, "lost_polls 3: the fourth miss decides");
        assert_eq!(deletes(&tr), 1);
    }

    #[test]
    fn a_dead_control_host_gives_up_and_tries_the_delete_anyway() {
        let tr = FakeTransport::new(|cmd, _| if cmd.contains("kubectl apply") { ok("created") } else { Err("connection reset".into()) });
        let o = run_k8s(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
        assert_eq!(o.run.exit_code, EXIT_LOST);
        assert!(o.run.stderr.contains("lost the control host") && o.run.stderr.contains("connection reset"));
        assert!(!o.deleted && o.run.stderr.contains("NOT deleted"));
        assert_eq!(deletes(&tr), 3, "delete_retries 3, and the guard's Drop does not retry a second time after run_k8s reported it");
        // One failing poll followed by recovery is tolerated.
        let seen = Cell::new(0usize);
        let tr = FakeTransport::new(move |cmd, _| {
            if cmd.contains("kubectl apply") {
                ok("created")
            } else if cmd.starts_with("kubectl get job") {
                let n = seen.get();
                seen.set(n + 1);
                if n == 0 {
                    fail(1, "Unable to connect to the server")
                } else {
                    ok(&job_json(Some(("Complete", ""))))
                }
            } else {
                ok("[]")
            }
        });
        assert_eq!(run_k8s(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap().run.exit_code, 0);
    }

    #[test]
    fn a_delete_that_fails_is_retried_and_reported_loudly() {
        let pods = pods_json("p", "a", "Succeeded", "", &terminated(0, "Completed", "2025-01-01T00:00:00Z", "2025-01-01T00:00:05Z"), "");
        let tr = cluster(0, Some(("Complete", "")), pods, 1);
        let o = run_k8s(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
        assert_eq!(o.run.exit_code, 0);
        assert!(
            !o.deleted
                && o.run.stderr.contains("delete exited 1: forbidden")
                && o.run.stderr.contains("kubectl delete job fold-arm-s7 -n ml")
        );
        assert_eq!(deletes(&tr), 3);
    }

    #[test]
    fn the_guard_deletes_on_drop_but_not_twice_and_not_before_an_apply() {
        let tr = FakeTransport::new(|_, _| ok(""));
        let clock = FakeClock::new();
        let tg = target();
        let mk = |done: bool| JobGuard {
            t: &tr,
            target: &tg,
            clock: &clock,
            name: "j".into(),
            namespace: "ns".into(),
            retries: 2,
            done: Cell::new(done),
            attempted: Cell::new(false),
            failures: RefCell::new(vec![]),
        };
        drop(mk(false));
        assert_eq!(tr.log(), ["kubectl delete job j -n ns --ignore-not-found"]);
        let g = mk(false);
        assert!(g.delete());
        drop(g);
        assert_eq!(deletes(&tr), 2, "an explicit delete disarms the guard");
        drop(mk(true));
        assert_eq!(deletes(&tr), 2, "a guard that never saw an apply does nothing");
    }

    #[test]
    fn a_job_that_cannot_be_applied_is_a_127_with_the_reason_and_nothing_is_deleted() {
        let tr = FakeTransport::new(|_, _| fail(1, "error: the Job is invalid: spec.template.spec.containers[0].image: Required value"));
        let o = run_k8s(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
        assert_eq!(o.run.exit_code, 127);
        assert!(o.run.stderr.contains("Required value") && o.state.is_none());
        assert_eq!(deletes(&tr), 0, "a refused apply created nothing");
        // A transport failure during apply leaves it unknown whether the Job exists, so the delete is tried.
        let tr = FakeTransport::new(|cmd, _| if cmd.contains("kubectl apply") { Err("connection refused".into()) } else { ok("") });
        let o = run_k8s(&tr, &target(), &job(), &cfg(), &FakeClock::new()).unwrap();
        assert_eq!(o.run.exit_code, 127);
        assert!(o.run.stderr.contains("connection refused"));
        assert_eq!(deletes(&tr), 1);
        // A malformed job never reaches the transport.
        let tr = FakeTransport::new(|_, _| ok(""));
        assert!(run_k8s(&tr, &target(), &K8sJob { name: "Bad".into(), ..job() }, &cfg(), &FakeClock::new()).is_err());
        assert!(tr.log().is_empty());
    }
}
