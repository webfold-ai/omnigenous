//! Job spec: YAML in, strict validation. Unknown keys are rejected at load, so a typo never silently changes
//! what runs. The shape follows webtrainer's `state.toml` (a `training` block of `total_steps` and
//! `sec_per_step` prices a run from its step count) and Higgsfield's rule that a run is identified by the git
//! commit it came from (see [`crate::record`]).
//!
//! ```yaml
//! name: adapter-vs-lora
//! budget_usd: 15
//! quality: {metric: bits_per_byte, direction: lower, tolerance: 0.0}
//! # optional: the held-out contract all arms score on (recorded into each run; compare refuses mismatches)
//! #   heldout: {file: data/enwik8, bytes_from_end: 4000000, sha256: "<64 hex digits of the whole file>"}
//! # optional: the dataset the arms read (also per arm; `run` refuses a ref without a 40-hex revision; docs/DATASETS.md)
//! #   dataset: {ref: "hf:gvlassis/ClimbMix", revision: "<40 hex>", sources: sources.json}
//! arms:
//!   - name: lora-r16
//!     kind: gradient
//!     provider: ssh
//!     host: root@203.0.113.7
//!     cloud: runpod
//!     hardware: {profile: cuda, gpu: H100, count: 1}
//!     est_seconds: 300
//!     seeds: [0, 1, 2]
//!     command: [./gradient-arm, --seed, "{seed}"]
//! ```
//!
//! Providers (`provider:`, default `local`): `local`, `ssh`, `slurm`, `k8s`, `primeintellect` and `modal`. `modal` is accepted and refused at
//! run time (no runner exists, see docs/PROVIDERS.md); the other five have runners, none of which has run against a live account.
//!
//! Additive keys on an arm: `substrate` (serverless, rental, vm, owned or cpu: which cost model prices it; inferred
//! from the price book when omitted), `egress_gb`, `preemption` (the spot assumption), `hardware.mem_gb`, and
//! `candidates`: other places the same job could run, priced side by side in `plan` (never run). The budget is
//! `budget_usd: 15` or `budget: {amount: 15, asset: AUD/6}`; money is read as exact decimal text into minor units.

use crate::dataset::{self, Dataset};
use crate::term::{only, parse_yaml_text, TermExt, T};
use crate::transport::{valid_fingerprint, SshAuth};
use crate::Res;
use compute_catalog::{SpotAssumption, Substrate};
use cost_estimate::{parse_decimal_minor, Asset, Money};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Cpu,
    Vulkan,
    Cuda,
    Rocm,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Profile::Cpu => "cpu",
            Profile::Vulkan => "vulkan",
            Profile::Cuda => "cuda",
            Profile::Rocm => "rocm",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Fold,
    Gradient,
    Reference,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Fold => "fold",
            Kind::Gradient => "gradient",
            Kind::Reference => "reference",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    Local,
    /// Any machine reachable over ssh: a RunPod pod, a DigitalOcean droplet, a Verda instance, a Slurm login node, a kubectl host.
    Ssh,
    /// A Slurm cluster reached through its login node over ssh: sbatch, squeue, sacct (providers::slurm).
    Slurm,
    /// A Kubernetes cluster reached through a host that has kubectl configured, over ssh: a batch/v1 Job (providers::k8s).
    K8s,
    /// A Prime Intellect pod created over their REST API and run over ssh, always terminated (providers::primeintellect).
    PrimeIntellect,
    /// Named so a spec can say it, but there is no runner: Modal has no Rust SDK (docs: README).
    Modal,
}

impl Provider {
    pub fn name(self) -> &'static str {
        match self {
            Provider::Local => "local",
            Provider::Ssh => "ssh",
            Provider::Slurm => "slurm",
            Provider::K8s => "k8s",
            Provider::PrimeIntellect => "primeintellect",
            Provider::Modal => "modal",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Lower,
    Higher,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hardware {
    pub profile: Profile,
    pub gpu: Option<String>,
    pub count: u32,
    pub vcpus: Option<u32>,
    /// Memory in GB. Needed only by the owned-hardware chargeback, which bills CPU and memory (cost-esg).
    pub mem_gb: Option<f64>,
    pub spot: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Training {
    pub total_steps: u64,
    pub sec_per_step: f64,
}

/// Another place the same job could run, priced in `plan` and never executed. Omitted keys take the arm's values.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub name: String,
    pub substrate: Option<Substrate>,
    pub cloud: Option<String>,
    pub hardware: Option<Hardware>,
    pub est_seconds: Option<f64>,
    pub training: Option<Training>,
}

/// How an `ssh` arm connects (see [`crate::transport`]). `host` on the arm is `[user@]host`.
#[derive(Clone, Debug, PartialEq)]
pub struct SshOpts {
    pub port: u16,
    /// From `user:` or the `user@` in `host`. Priced runs need neither; running needs one (the runner says so).
    pub user: Option<String>,
    pub auth: SshAuth,
    /// `SHA256:...` fingerprint of the server host key.
    pub host_key_sha256: Option<String>,
    /// Warpgate bastion: the target name, sent as the username `user:target`.
    pub warpgate_target: Option<String>,
    /// Accept an unpinned host key (logged in the run record). Off unless the spec says so.
    pub insecure_accept_any_host_key: bool,
}

/// The `slurm:` block of a slurm arm. Everything but `partition` has a default taken from the arm (`hardware`, `timeout_s`).
#[derive(Clone, Debug, PartialEq)]
pub struct SlurmOpts {
    pub partition: String,
    /// Default `gpu:<gpu>:<count>` from `hardware`; the AMD form is written by the spec, e.g. `gpu:mi300x:1`.
    pub gres: Option<String>,
    pub time_limit: Option<String>,
    pub cpus: Option<u32>,
    pub mem: Option<String>,
    pub account: Option<String>,
    pub poll_s: Option<f64>,
}

/// One entry of `k8s.tolerations`: the fields of a Kubernetes toleration, all optional here, checked when the Job is rendered.
#[derive(Clone, Debug, PartialEq)]
pub struct K8sToleration {
    pub key: Option<String>,
    /// `Exists` or `Equal` (the cluster's default is Equal).
    pub operator: Option<String>,
    pub value: Option<String>,
    pub effect: Option<String>,
}

/// The `k8s:` block of a k8s arm. Only `image` is required; `cpu` and `memory` default from `hardware`, the cluster-side deadline from
/// `timeout_s`. `gpus` is 0 unless given. Values are checked when the Job is rendered (providers::k8s).
#[derive(Clone, Debug, PartialEq)]
pub struct K8sOpts {
    /// Default `default`.
    pub namespace: Option<String>,
    pub image: String,
    /// `nvidia` (resource `nvidia.com/gpu`, the default) or `amd` (`amd.com/gpu`).
    pub gpu_vendor: Option<String>,
    pub gpus: Option<u32>,
    pub cpu: Option<String>,
    pub memory: Option<String>,
    pub node_selector: Vec<(String, String)>,
    pub tolerations: Vec<K8sToleration>,
    /// `default`, `kai`, or a scheduler's own name (`spec.schedulerName`).
    pub scheduler: Option<String>,
    /// The KAI queue (`kai.scheduler/queue` label); required with `scheduler: kai`.
    pub queue: Option<String>,
    pub priority_class: Option<String>,
    pub preemptible: Option<bool>,
    /// Recorded in an annotation only: KAI's min-guaranteed-runtime is not enforced from here.
    pub min_runtime_s: Option<u64>,
    pub backoff_limit: Option<u32>,
    pub ttl_after_finished: Option<u64>,
    pub poll_s: Option<f64>,
}

/// The `primeintellect:` block of a primeintellect arm. The API key is never in the spec: `api_key_env` names the variable.
#[derive(Clone, Debug, PartialEq)]
pub struct PrimeOpts {
    pub api_key_env: String,
    /// The API's gpu type spelling (`H100_80GB`); default `hardware.gpu`.
    pub gpu_type: Option<String>,
    pub image: Option<String>,
    pub disk_gb: Option<u32>,
    pub data_center: Option<String>,
    pub provider: Option<String>,
    pub max_price_hr: Option<f64>,
    pub ready_timeout_s: Option<f64>,
    pub auth: SshAuth,
    pub host_key_sha256: Option<String>,
    pub insecure_accept_any_host_key: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Arm {
    pub name: String,
    pub kind: Kind,
    pub provider: Provider,
    pub host: Option<String>,
    /// `Some` when the provider is ssh, slurm or k8s (the login node, or the host with kubectl).
    pub ssh: Option<SshOpts>,
    /// `Some` exactly when the provider is slurm.
    pub slurm: Option<SlurmOpts>,
    /// `Some` exactly when the provider is k8s.
    pub k8s: Option<K8sOpts>,
    /// `Some` exactly when the provider is primeintellect.
    pub prime: Option<PrimeOpts>,
    /// Who bills the run: the key into the price book ("local", "modal", "verda", "runpod", ...).
    pub cloud: String,
    pub hardware: Hardware,
    pub command: Vec<String>,
    pub seeds: Vec<i64>,
    pub est_seconds: Option<f64>,
    pub training: Option<Training>,
    pub timeout_s: u64,
    pub startup_s: Option<f64>,
    /// Which cost model prices the arm. `None` = whatever the price book holds for (cloud, hardware).
    pub substrate: Option<Substrate>,
    /// Bytes leaving the provider per run, in GB (10^9). `None` = not stated, and egress is then not in the estimate.
    pub egress_gb: Option<f64>,
    /// The spot preemption assumption. `None` with `hardware.spot` uses the labelled default.
    pub preemption: Option<SpotAssumption>,
    pub candidates: Vec<Candidate>,
    /// Arms that must finish before this one starts. Read by `laws path` (critical path); `run` executes arms in the listed
    /// order, which is why an arm may only need arms listed before it.
    pub needs: Vec<String>,
    /// The arm's own dataset, which replaces the job's (see [`Job::dataset_for`]).
    pub dataset: Option<Dataset>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Quality {
    pub metric: String,
    pub direction: Direction,
    pub tolerance: f64,
    /// The held-out text every arm must score on. Recorded into each run's env; `compare` refuses a ratio between arms
    /// whose recorded contracts differ.
    pub heldout: Option<Heldout>,
}

/// The held-out contract: which file, how many bytes from its end, and the sha256 of the whole file.
#[derive(Clone, Debug, PartialEq)]
pub struct Heldout {
    pub file: String,
    pub bytes_from_end: u64,
    pub sha256: String,
}

impl Heldout {
    /// The `(key, value)` pairs written into a record's env, so two records can be checked for the same contract.
    pub fn env_pairs(&self) -> Vec<(String, String)> {
        vec![
            ("heldout.file".into(), self.file.clone()),
            ("heldout.bytes_from_end".into(), self.bytes_from_end.to_string()),
            ("heldout.sha256".into(), self.sha256.clone()),
        ]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    pub name: String,
    pub description: String,
    /// The money available, in one asset (USD/6 for `budget_usd`).
    pub budget: Money,
    pub quality: Quality,
    /// The dataset every arm reads unless it names its own. Pins and checks: [`crate::dataset`], docs/DATASETS.md.
    pub dataset: Option<Dataset>,
    pub arms: Vec<Arm>,
}

impl Job {
    /// The budget in whole units of its asset, for display. Never feed it back into money.
    pub fn budget_units(&self) -> f64 {
        self.budget.amount.to_f64_lossy() / self.budget.asset.unit_f64()
    }

    /// The dataset an arm reads: its own block, else the job's.
    pub fn dataset_for<'a>(&'a self, arm: &'a Arm) -> Option<&'a Dataset> {
        arm.dataset.as_ref().or(self.dataset.as_ref())
    }
}

fn need<'a>(t: &'a T, key: &str, where_: &str) -> Res<&'a T> {
    t.get(key).ok_or_else(|| format!("{where_}: missing required key '{key}'"))
}

fn num(t: &T, where_: &str) -> Res<f64> {
    t.as_f64().ok_or_else(|| format!("{where_}: expected a number"))
}

fn pos(t: &T, where_: &str) -> Res<f64> {
    let v = num(t, where_)?;
    if v > 0.0 {
        Ok(v)
    } else {
        Err(format!("{where_}: must be > 0"))
    }
}

fn nonneg(t: &T, where_: &str) -> Res<f64> {
    let v = num(t, where_)?;
    if v >= 0.0 {
        Ok(v)
    } else {
        Err(format!("{where_}: must be >= 0"))
    }
}

fn text(t: &T, where_: &str) -> Res<String> {
    t.as_str().map(str::to_string).ok_or_else(|| format!("{where_}: expected a string"))
}

fn heldout(t: &T) -> Res<Heldout> {
    only(t, &["file", "bytes_from_end", "sha256"], "heldout")?;
    let file = text(need(t, "file", "heldout")?, "heldout.file")?;
    let n = need(t, "bytes_from_end", "heldout")?.as_num_text().and_then(|x| x.parse::<u64>().ok()).filter(|n| *n > 0);
    let n = n.ok_or("heldout.bytes_from_end: expected a whole number > 0")?;
    let h = need(t, "sha256", "heldout")?;
    let sha = h.as_str().or_else(|| h.as_num_text()).unwrap_or("").to_ascii_lowercase();
    if sha.len() != 64 || !sha.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("heldout.sha256: expected 64 hex digits (the sha256 of the whole file)".into());
    }
    Ok(Heldout { file, bytes_from_end: n, sha256: sha })
}

fn hardware(t: &T, where_: &str) -> Res<Hardware> {
    only(t, &["profile", "gpu", "count", "vcpus", "mem_gb", "spot"], where_)?;
    let profile = match need(t, "profile", where_)?.as_str() {
        Some("cpu") => Profile::Cpu,
        Some("vulkan") => Profile::Vulkan,
        Some("cuda") => Profile::Cuda,
        Some("rocm") => Profile::Rocm,
        other => return Err(format!("{where_}.profile: {other:?} is not one of cpu, vulkan, cuda, rocm")),
    };
    let gpu = t.get("gpu").map(|g| text(g, &format!("{where_}.gpu"))).transpose()?;
    match (profile, &gpu) {
        (Profile::Cpu, Some(_)) => return Err(format!("{where_}: a cpu profile cannot name a gpu")),
        (p, None) if p != Profile::Cpu => return Err(format!("{where_}: profile '{}' needs a 'gpu' name", p.name())),
        _ => {}
    }
    let count = match t.get("count") {
        Some(c) => pos(c, &format!("{where_}.count"))? as u32,
        None => 1,
    };
    let vcpus = t.get("vcpus").map(|v| pos(v, &format!("{where_}.vcpus")).map(|x| x as u32)).transpose()?;
    let mem_gb = t.get("mem_gb").map(|v| pos(v, &format!("{where_}.mem_gb"))).transpose()?;
    let spot = match t.get("spot") {
        Some(s) => s.as_bool().ok_or_else(|| format!("{where_}.spot: expected true or false"))?,
        None => false,
    };
    Ok(Hardware { profile, gpu, count, vcpus, mem_gb, spot })
}

fn training(t: &T, where_: &str) -> Res<Option<Training>> {
    match t.get("training") {
        None => Ok(None),
        Some(tr) => {
            let w = format!("{where_}.training");
            only(tr, &["total_steps", "sec_per_step"], &w)?;
            Ok(Some(Training {
                total_steps: pos(need(tr, "total_steps", &w)?, &format!("{w}.total_steps"))? as u64,
                sec_per_step: pos(need(tr, "sec_per_step", &w)?, &format!("{w}.sec_per_step"))?,
            }))
        }
    }
}

fn substrate_of(t: &T, where_: &str) -> Res<Option<Substrate>> {
    t.get("substrate")
        .map(|v| {
            Substrate::parse(v.as_str().ok_or_else(|| format!("{where_}.substrate: expected a string"))?)
                .map_err(|e| format!("{where_}.substrate: {e}"))
        })
        .transpose()
}

fn candidate(t: &T, where_: &str, n: usize) -> Res<Candidate> {
    only(t, &["name", "substrate", "cloud", "hardware", "est_seconds", "training"], where_)?;
    Ok(Candidate {
        name: match t.get("name") {
            Some(x) => text(x, &format!("{where_}.name"))?,
            None => format!("candidate-{}", n + 1),
        },
        substrate: substrate_of(t, where_)?,
        cloud: t.get("cloud").map(|c| text(c, &format!("{where_}.cloud"))).transpose()?,
        hardware: t.get("hardware").map(|h| hardware(h, &format!("{where_}.hardware"))).transpose()?,
        est_seconds: t.get("est_seconds").map(|e| pos(e, &format!("{where_}.est_seconds"))).transpose()?,
        training: training(t, where_)?,
    })
}

fn preemption(t: &T, where_: &str) -> Res<SpotAssumption> {
    only(t, &["per_hour", "restart_s", "lost_work_s"], where_)?;
    let g = |k: &str| nonneg(need(t, k, where_)?, &format!("{where_}.{k}"));
    Ok(SpotAssumption { preempt_per_h: g("per_hour")?, restart_s: g("restart_s")?, lost_work_s: g("lost_work_s")? })
}

/// `host` is `[user@]host`: the part before the last `@`, if any, and the rest.
pub fn host_parts(host: &str) -> (Option<&str>, &str) {
    match host.rsplit_once('@') {
        Some((u, h)) => (Some(u), h),
        None => (None, host),
    }
}

fn ssh_opts(t: &T, host: &str, where_: &str) -> Res<SshOpts> {
    let (host_user, bare) = host_parts(host);
    if bare.is_empty() || host_user == Some("") {
        return Err(format!("{where_}.host: expected [user@]host"));
    }
    let user = match (t.get("user"), host_user) {
        (Some(_), Some(_)) => return Err(format!("{where_}: give the user in 'user' or as user@host, not both")),
        (Some(u), None) => Some(text(u, &format!("{where_}.user"))?),
        (None, Some(u)) => Some(u.to_string()),
        (None, None) => None,
    };
    let port = match t.get("port") {
        None => 22,
        Some(p) => {
            let n = pos(p, &format!("{where_}.port"))?;
            if n.fract() != 0.0 || n > 65535.0 {
                return Err(format!("{where_}.port: expected an integer from 1 to 65535"));
            }
            n as u16
        }
    };
    let w = format!("{where_}.auth");
    let auth = match t.get("auth") {
        None => SshAuth::Agent,
        Some(a) if a.as_str() == Some("agent") => SshAuth::Agent,
        Some(a) if a.as_str().is_some() => {
            return Err(format!("{w}: {:?} is not 'agent', {{key_file: PATH}} or {{password_env: VAR}}", a.as_str().unwrap_or_default()))
        }
        Some(a) => {
            only(a, &["key_file", "passphrase_env", "password_env"], &w)?;
            match (a.get("key_file"), a.get("password_env")) {
                (Some(k), None) => SshAuth::KeyFile {
                    path: text(k, &format!("{w}.key_file"))?,
                    passphrase_env: a.get("passphrase_env").map(|p| text(p, &format!("{w}.passphrase_env"))).transpose()?,
                },
                (None, Some(p)) if a.get("passphrase_env").is_none() => SshAuth::PasswordEnv(text(p, &format!("{w}.password_env"))?),
                (None, Some(_)) => return Err(format!("{w}: 'passphrase_env' goes with 'key_file', not 'password_env'")),
                (Some(_), Some(_)) => return Err(format!("{w}: give key_file or password_env, not both")),
                (None, None) => return Err(format!("{w}: expected 'agent', {{key_file: PATH}} or {{password_env: VAR}}")),
            }
        }
    };
    let host_key_sha256 = t.get("host_key_sha256").map(|h| text(h, &format!("{where_}.host_key_sha256"))).transpose()?;
    if let Some(h) = &host_key_sha256 {
        if !valid_fingerprint(h) {
            return Err(format!("{where_}.host_key_sha256: {h:?} is not an OpenSSH SHA-256 fingerprint (SHA256: and 43 base64 characters; `ssh-keygen -lf`)"));
        }
    }
    let warpgate_target = t.get("warpgate_target").map(|h| text(h, &format!("{where_}.warpgate_target"))).transpose()?;
    if warpgate_target.as_deref().is_some_and(|w| w.is_empty()) {
        return Err(format!("{where_}.warpgate_target: must not be empty"));
    }
    let insecure_accept_any_host_key = match t.get("insecure_accept_any_host_key") {
        Some(b) => b.as_bool().ok_or_else(|| format!("{where_}.insecure_accept_any_host_key: expected true or false"))?,
        None => false,
    };
    if host_key_sha256.is_some() && insecure_accept_any_host_key {
        return Err(format!("{where_}: 'insecure_accept_any_host_key' contradicts 'host_key_sha256'; give one"));
    }
    Ok(SshOpts { port, user, auth, host_key_sha256, warpgate_target, insecure_accept_any_host_key })
}

fn ident(t: &T, where_: &str) -> Res<String> {
    let v = text(t, where_)?;
    if v.is_empty() {
        return Err(format!("{where_}: must not be empty"));
    }
    Ok(v)
}

fn slurm_opts(t: &T, where_: &str) -> Res<SlurmOpts> {
    only(t, &["partition", "gres", "time_limit", "cpus", "mem", "account", "poll_s"], where_)?;
    let opt = |k: &str| t.get(k).map(|v| ident(v, &format!("{where_}.{k}"))).transpose();
    Ok(SlurmOpts {
        partition: ident(need(t, "partition", where_)?, &format!("{where_}.partition"))?,
        gres: opt("gres")?,
        time_limit: opt("time_limit")?,
        cpus: t.get("cpus").map(|v| pos(v, &format!("{where_}.cpus")).map(|x| x as u32)).transpose()?,
        mem: opt("mem")?,
        account: opt("account")?,
        poll_s: t.get("poll_s").map(|v| pos(v, &format!("{where_}.poll_s"))).transpose()?,
    })
}

/// A scalar the spec may write as a string or a bare number (`cpu: 4`, `value: 8`), as its text.
fn scalar_text(t: &T, where_: &str) -> Res<String> {
    let v = t.as_str().or_else(|| t.as_num_text()).ok_or_else(|| format!("{where_}: expected a string or a number"))?;
    if v.is_empty() {
        return Err(format!("{where_}: must not be empty"));
    }
    Ok(v.to_string())
}

fn whole(t: &T, where_: &str) -> Res<u64> {
    let v = pos(t, where_)?;
    if v.fract() != 0.0 {
        return Err(format!("{where_}: expected a whole number"));
    }
    Ok(v as u64)
}

fn k8s_opts(t: &T, where_: &str) -> Res<K8sOpts> {
    only(
        t,
        &[
            "namespace",
            "image",
            "gpu_vendor",
            "gpus",
            "cpu",
            "memory",
            "node_selector",
            "tolerations",
            "scheduler",
            "queue",
            "priority_class",
            "preemptible",
            "min_runtime_s",
            "backoff_limit",
            "ttl_after_finished",
            "poll_s",
        ],
        where_,
    )?;
    let opt = |k: &str| t.get(k).map(|v| ident(v, &format!("{where_}.{k}"))).transpose();
    let scalar = |k: &str| t.get(k).map(|v| scalar_text(v, &format!("{where_}.{k}"))).transpose();
    let gpu_vendor = opt("gpu_vendor")?;
    if let Some(v) = &gpu_vendor {
        if !["nvidia", "amd"].contains(&v.as_str()) {
            return Err(format!("{where_}.gpu_vendor: {v:?} is not one of nvidia, amd"));
        }
    }
    let mut node_selector: Vec<(String, String)> = vec![];
    if let Some(n) = t.get("node_selector") {
        let w = format!("{where_}.node_selector");
        for (k, v) in n.as_fields().ok_or_else(|| format!("{w}: expected a mapping of label to value"))? {
            if node_selector.iter().any(|(p, _)| p == k) {
                return Err(format!("{w}: duplicate key '{k}'"));
            }
            // An empty value is a legal label value, so it is not refused here as `scalar_text` would.
            let val = match v.as_str() {
                Some(x) => x.to_string(),
                None => scalar_text(v, &format!("{w}.{k}"))?,
            };
            node_selector.push((k.clone(), val));
        }
    }
    let mut tolerations = vec![];
    if let Some(l) = t.get("tolerations") {
        let w = format!("{where_}.tolerations");
        for (n, e) in l.as_arr().filter(|a| !a.is_empty()).ok_or_else(|| format!("{w}: expected a non-empty list"))?.iter().enumerate() {
            let w = format!("{w}[{n}]");
            only(e, &["key", "operator", "value", "effect"], &w)?;
            let f = |k: &str| e.get(k).map(|v| scalar_text(v, &format!("{w}.{k}"))).transpose();
            tolerations.push(K8sToleration { key: f("key")?, operator: f("operator")?, value: f("value")?, effect: f("effect")? });
        }
    }
    Ok(K8sOpts {
        namespace: opt("namespace")?,
        image: ident(need(t, "image", where_)?, &format!("{where_}.image"))?,
        gpu_vendor,
        gpus: t
            .get("gpus")
            .map(|v| {
                nonneg(v, &format!("{where_}.gpus")).and_then(|x| {
                    if x.fract() == 0.0 {
                        Ok(x as u32)
                    } else {
                        Err(format!("{where_}.gpus: expected a whole number"))
                    }
                })
            })
            .transpose()?,
        cpu: scalar("cpu")?,
        memory: scalar("memory")?,
        node_selector,
        tolerations,
        scheduler: opt("scheduler")?,
        queue: opt("queue")?,
        priority_class: opt("priority_class")?,
        preemptible: t
            .get("preemptible")
            .map(|v| v.as_bool().ok_or_else(|| format!("{where_}.preemptible: expected true or false")))
            .transpose()?,
        min_runtime_s: t.get("min_runtime_s").map(|v| whole(v, &format!("{where_}.min_runtime_s"))).transpose()?,
        backoff_limit: t
            .get("backoff_limit")
            .map(|v| {
                nonneg(v, &format!("{where_}.backoff_limit")).and_then(|x| {
                    if x.fract() == 0.0 {
                        Ok(x as u32)
                    } else {
                        Err(format!("{where_}.backoff_limit: expected a whole number"))
                    }
                })
            })
            .transpose()?,
        ttl_after_finished: t
            .get("ttl_after_finished")
            .map(|v| nonneg(v, &format!("{where_}.ttl_after_finished")).map(|x| x as u64))
            .transpose()?,
        poll_s: t.get("poll_s").map(|v| pos(v, &format!("{where_}.poll_s"))).transpose()?,
    })
}

fn prime_opts(t: &T, where_: &str) -> Res<PrimeOpts> {
    only(
        t,
        &[
            "api_key_env",
            "gpu_type",
            "image",
            "disk_gb",
            "data_center",
            "provider",
            "max_price_hr",
            "ready_timeout_s",
            "auth",
            "host_key_sha256",
            "insecure_accept_any_host_key",
        ],
        where_,
    )?;
    // The pod's user, host and port come from the API, so only the authentication half of the ssh options applies.
    let ssh = ssh_opts(t, "pod@pod", where_)?;
    let opt = |k: &str| t.get(k).map(|v| ident(v, &format!("{where_}.{k}"))).transpose();
    Ok(PrimeOpts {
        api_key_env: ident(need(t, "api_key_env", where_)?, &format!("{where_}.api_key_env"))?,
        gpu_type: opt("gpu_type")?,
        image: opt("image")?,
        disk_gb: t.get("disk_gb").map(|v| pos(v, &format!("{where_}.disk_gb")).map(|x| x as u32)).transpose()?,
        data_center: opt("data_center")?,
        provider: opt("provider")?,
        max_price_hr: t.get("max_price_hr").map(|v| pos(v, &format!("{where_}.max_price_hr"))).transpose()?,
        ready_timeout_s: t.get("ready_timeout_s").map(|v| pos(v, &format!("{where_}.ready_timeout_s"))).transpose()?,
        auth: ssh.auth,
        host_key_sha256: ssh.host_key_sha256,
        insecure_accept_any_host_key: ssh.insecure_accept_any_host_key,
    })
}

fn arm(t: &T, where_: &str) -> Res<Arm> {
    only(
        t,
        &[
            "name",
            "kind",
            "provider",
            "host",
            "port",
            "user",
            "auth",
            "host_key_sha256",
            "warpgate_target",
            "insecure_accept_any_host_key",
            "slurm",
            "k8s",
            "primeintellect",
            "cloud",
            "hardware",
            "command",
            "seeds",
            "est_seconds",
            "training",
            "timeout_s",
            "startup_s",
            "substrate",
            "egress_gb",
            "preemption",
            "candidates",
            "needs",
            "dataset",
        ],
        where_,
    )?;
    let name = text(need(t, "name", where_)?, &format!("{where_}.name"))?;
    let kind = match need(t, "kind", where_)?.as_str() {
        Some("fold") => Kind::Fold,
        Some("gradient") => Kind::Gradient,
        Some("reference") => Kind::Reference,
        other => return Err(format!("{where_}.kind: {other:?} is not one of fold, gradient, reference")),
    };
    let provider = match t.get("provider").map(|p| p.as_str()) {
        None | Some(Some("local")) => Provider::Local,
        Some(Some("ssh")) => Provider::Ssh,
        Some(Some("modal")) => Provider::Modal,
        Some(Some("slurm")) => Provider::Slurm,
        Some(Some("k8s")) => Provider::K8s,
        Some(Some("primeintellect")) => Provider::PrimeIntellect,
        Some(other) => return Err(format!("{where_}.provider: {other:?} is not one of local, ssh, slurm, k8s, primeintellect, modal")),
    };
    let host = t.get("host").map(|h| text(h, &format!("{where_}.host"))).transpose()?;
    let over_ssh = matches!(provider, Provider::Ssh | Provider::Slurm | Provider::K8s);
    if over_ssh && host.is_none() {
        return Err(format!("{where_}: provider {} needs a 'host'", provider.name()));
    }
    if !over_ssh && host.is_some() {
        return Err(format!("{where_}: 'host' only applies to provider ssh, slurm or k8s"));
    }
    let ssh = if over_ssh { Some(ssh_opts(t, host.as_deref().unwrap_or_default(), where_)?) } else { None };
    for k in ["port", "user", "auth", "host_key_sha256", "warpgate_target", "insecure_accept_any_host_key"] {
        if !over_ssh && t.get(k).is_some() {
            return Err(format!("{where_}: '{k}' only applies to provider ssh, slurm or k8s"));
        }
    }
    let cloud = match t.get("cloud") {
        Some(c) => text(c, &format!("{where_}.cloud"))?,
        None => match provider {
            Provider::Local => "local".to_string(),
            Provider::Modal => "modal".to_string(),
            Provider::PrimeIntellect => "primeintellect".to_string(),
            Provider::Ssh | Provider::Slurm | Provider::K8s => {
                return Err(format!(
                    "{where_}: provider {} needs a 'cloud' (who bills it: runpod, verda, a cluster name ...)",
                    provider.name()
                ))
            }
        },
    };
    let slurm = match (provider, t.get("slurm")) {
        (Provider::Slurm, Some(b)) => Some(slurm_opts(b, &format!("{where_}.slurm"))?),
        (Provider::Slurm, None) => return Err(format!("{where_}: provider slurm needs a 'slurm' block (at least a partition)")),
        (_, Some(_)) => return Err(format!("{where_}: 'slurm' only applies to provider slurm")),
        (_, None) => None,
    };
    let k8s = match (provider, t.get("k8s")) {
        (Provider::K8s, Some(b)) => Some(k8s_opts(b, &format!("{where_}.k8s"))?),
        (Provider::K8s, None) => return Err(format!("{where_}: provider k8s needs a 'k8s' block (at least an image)")),
        (_, Some(_)) => return Err(format!("{where_}: 'k8s' only applies to provider k8s")),
        (_, None) => None,
    };
    let prime = match (provider, t.get("primeintellect")) {
        (Provider::PrimeIntellect, Some(b)) => Some(prime_opts(b, &format!("{where_}.primeintellect"))?),
        (Provider::PrimeIntellect, None) => {
            return Err(format!("{where_}: provider primeintellect needs a 'primeintellect' block (at least api_key_env)"))
        }
        (_, Some(_)) => return Err(format!("{where_}: 'primeintellect' only applies to provider primeintellect")),
        (_, None) => None,
    };
    let command: Vec<String> = need(t, "command", where_)?
        .as_arr()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| format!("{where_}.command: expected a non-empty list (an argv, never a shell string)"))?
        .iter()
        .map(|c| match c {
            T::B(_) => c_to_string(c).ok_or_else(|| format!("{where_}.command: items must be scalars")),
            _ => Err(format!("{where_}.command: items must be scalars")),
        })
        .collect::<Res<_>>()?;
    let seeds: Vec<i64> = match t.get("seeds") {
        None => vec![0],
        Some(s) => s
            .as_arr()
            .filter(|a| !a.is_empty())
            .ok_or_else(|| format!("{where_}.seeds: expected a non-empty list of integers"))?
            .iter()
            .map(|x| x.as_i64().ok_or_else(|| format!("{where_}.seeds: expected integers")))
            .collect::<Res<_>>()?,
    };
    let training = training(t, where_)?;
    let est_seconds = t.get("est_seconds").map(|e| pos(e, &format!("{where_}.est_seconds"))).transpose()?;
    if est_seconds.is_none() && training.is_none() {
        return Err(format!("{where_}: give 'est_seconds' or a 'training' block so the run can be priced first"));
    }
    let timeout_s = match t.get("timeout_s") {
        Some(x) => pos(x, &format!("{where_}.timeout_s"))? as u64,
        None => 3600,
    };
    let startup_s = t.get("startup_s").map(|x| nonneg(x, &format!("{where_}.startup_s"))).transpose()?;
    let egress_gb = t.get("egress_gb").map(|x| nonneg(x, &format!("{where_}.egress_gb"))).transpose()?;
    let preemption = t.get("preemption").map(|p| preemption(p, &format!("{where_}.preemption"))).transpose()?;
    let candidates = match t.get("candidates") {
        None => vec![],
        Some(c) => c
            .as_arr()
            .filter(|a| !a.is_empty())
            .ok_or_else(|| format!("{where_}.candidates: expected a non-empty list"))?
            .iter()
            .enumerate()
            .map(|(n, c)| candidate(c, &format!("{where_}.candidates[{n}]"), n))
            .collect::<Res<Vec<_>>>()?,
    };
    let needs: Vec<String> = match t.get("needs") {
        None => vec![],
        Some(n) => n
            .as_arr()
            .filter(|a| !a.is_empty())
            .ok_or_else(|| format!("{where_}.needs: expected a non-empty list of arm names"))?
            .iter()
            .map(|x| text(x, &format!("{where_}.needs")))
            .collect::<Res<_>>()?,
    };
    if let Some(i) = (0..needs.len()).find(|&i| needs[..i].contains(&needs[i])) {
        return Err(format!("{where_}.needs: '{}' is listed twice", needs[i]));
    }
    Ok(Arm {
        name,
        kind,
        provider,
        host,
        ssh,
        slurm,
        k8s,
        prime,
        cloud,
        hardware: hardware(need(t, "hardware", where_)?, &format!("{where_}.hardware"))?,
        command,
        seeds,
        est_seconds,
        training,
        timeout_s,
        startup_s,
        substrate: substrate_of(t, where_)?,
        egress_gb,
        preemption,
        candidates,
        needs,
        dataset: t.get("dataset").map(|d| dataset::parse_block(d, &format!("{where_}.dataset"))).transpose()?,
    })
}

/// A command item as the string it will be passed as. Numbers and booleans in YAML (`--rank, 16`) are
/// accepted and passed as their source text.
fn c_to_string(t: &T) -> Option<String> {
    use hashtrinity::codec::syntax::Atom;
    match t {
        T::B(Atom::Str(x)) | T::B(Atom::Num(x)) => Some(x.clone()),
        T::B(Atom::Bool(x)) => Some(x.to_string()),
        _ => None,
    }
}

/// `budget_usd: 15` (USD/6) or `budget: {amount: 15, asset: AUD/6}`. Read as exact decimal text, never through a float.
fn budget(t: &T) -> Res<Money> {
    let (amount, asset, w) = match (t.get("budget_usd"), t.get("budget")) {
        (Some(_), Some(_)) => return Err("job: give budget_usd or budget, not both".into()),
        (None, None) => return Err("job: missing required key 'budget_usd' (or 'budget')".into()),
        (Some(u), None) => (u, Asset::usd_micro(), "budget_usd"),
        (None, Some(b)) => {
            only(b, &["amount", "asset"], "budget")?;
            (need(b, "amount", "budget")?, Asset::parse(&text(need(b, "asset", "budget")?, "budget.asset")?)?, "budget.amount")
        }
    };
    pos(amount, w)?;
    let txt = amount.as_num_text().ok_or_else(|| format!("{w}: expected a plain decimal number"))?;
    let minor = parse_decimal_minor(txt, asset.scale()).map_err(|e| format!("{w}: {e}"))?;
    Ok(Money { asset, amount: minor })
}

pub fn parse_job(src: &str) -> Res<Job> {
    let t = parse_yaml_text(src)?;
    only(&t, &["name", "description", "budget_usd", "budget", "quality", "heldout", "dataset", "arms"], "job")?;
    let q = need(&t, "quality", "job")?;
    only(q, &["metric", "direction", "tolerance", "heldout"], "quality")?;
    let direction = match need(q, "direction", "quality")?.as_str() {
        Some("lower") => Direction::Lower,
        Some("higher") => Direction::Higher,
        other => return Err(format!("quality.direction: {other:?} is not one of lower, higher")),
    };
    let quality = Quality {
        metric: text(need(q, "metric", "quality")?, "quality.metric")?,
        direction,
        tolerance: match q.get("tolerance") {
            Some(x) => nonneg(x, "quality.tolerance")?,
            None => 0.0,
        },
        heldout: match (q.get("heldout"), t.get("heldout")) {
            (Some(_), Some(_)) => return Err("heldout: given both under quality and at the top level; give it once".into()),
            (Some(h), None) | (None, Some(h)) => Some(heldout(h)?),
            (None, None) => None,
        },
    };
    let arms_t = need(&t, "arms", "job")?.as_arr().filter(|a| !a.is_empty()).ok_or("arms: expected a non-empty list")?;
    let arms: Vec<Arm> = arms_t.iter().enumerate().map(|(n, a)| arm(a, &format!("arms[{n}]"))).collect::<Res<_>>()?;
    for (n, a) in arms.iter().enumerate() {
        if arms[..n].iter().any(|p| p.name == a.name) {
            return Err(format!("arms: duplicate name '{}'", a.name));
        }
    }
    // `needs`: every name is an arm, no arm needs itself, no cycle, and (because `run` goes in listed order) only earlier arms.
    let names: Vec<String> = arms.iter().map(|a| a.name.clone()).collect();
    let needs: Vec<Vec<String>> = arms.iter().map(|a| a.needs.clone()).collect();
    crate::laws::topo_order(&names, &needs).map_err(|e| format!("arms: needs: {e}"))?;
    for (n, a) in arms.iter().enumerate() {
        if let Some(late) = a.needs.iter().find(|d| names[n..].contains(d)) {
            return Err(format!("arms[{n}].needs: '{late}' is listed after '{}'; list an arm after the arms it needs", a.name));
        }
    }
    Ok(Job {
        name: text(need(&t, "name", "job")?, "name")?,
        description: t.get("description").and_then(|d| d.as_str()).unwrap_or("").to_string(),
        budget: budget(&t)?,
        quality,
        dataset: t.get("dataset").map(|d| dataset::parse_block(d, "dataset")).transpose()?,
        arms,
    })
}

pub fn load_job(path: &str) -> Res<Job> {
    let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    parse_job(&src).map_err(|e| format!("{path}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use compute_catalog::Substrate;

    const OK: &str = "\
name: t
budget_usd: 15
quality: {metric: bpb, direction: lower, tolerance: 0.01}
arms:
  - name: g
    kind: gradient
    provider: ssh
    host: root@h

    cloud: runpod
    hardware: {profile: cuda, gpu: H100, count: 2}
    est_seconds: 300
    seeds: [0, 1]
    command: [./g, --seed, \"{seed}\", --rank, 16]
  - name: f
    kind: fold
    hardware: {profile: cpu, vcpus: 8}
    training: {total_steps: 100, sec_per_step: 0.5}
    command: [./f]
";

    #[test]
    fn parses_a_valid_job() {
        let j = parse_job(OK).unwrap();
        assert_eq!(j.name, "t");
        assert_eq!(j.arms.len(), 2);
        assert_eq!(j.arms[0].provider, Provider::Ssh);
        assert_eq!(j.arms[0].cloud, "runpod");
        assert_eq!(j.arms[0].hardware.count, 2);
        assert_eq!(j.arms[0].command, vec!["./g", "--seed", "{seed}", "--rank", "16"]);
        assert_eq!(j.arms[1].provider, Provider::Local);
        assert_eq!(j.arms[1].cloud, "local");
        assert_eq!(j.arms[1].training, Some(Training { total_steps: 100, sec_per_step: 0.5 }));
        assert_eq!(j.quality.direction, Direction::Lower);
    }

    fn err(src: &str) -> String {
        parse_job(src).unwrap_err()
    }

    #[test]
    fn rejects_unknown_keys_anywhere() {
        assert!(err(&format!("{OK}extra: 1\n")).contains("unknown key 'extra'"));
        assert!(err(&OK.replace("est_seconds: 300", "est_seconds: 300\n    typo: 1")).contains("unknown key 'typo'"));
        assert!(err(&OK.replace("count: 2", "count: 2, bogus: 1")).contains("unknown key 'bogus'"));
    }

    #[test]
    fn the_dataset_block_goes_on_the_job_or_an_arm_is_strict_and_the_arm_one_wins() {
        let rev = "15905979e830dc1a9dc91ce2587a9c2b8fa62424";
        let job_level = OK.replace("arms:\n", &format!("dataset: {{ref: \"hf:a/b\", revision: {rev}}}\narms:\n"));
        let j = parse_job(&job_level).unwrap();
        assert!(j.arms.iter().all(|a| j.dataset_for(a).map(|d| d.id()) == Some("hf:a/b".to_string())));
        let arm_level = job_level.replace(
            "    kind: fold\n",
            &format!("    kind: fold\n    dataset: {{local: {{file: data/x, sha256: \"{}\"}}}}\n", "ab".repeat(32)),
        );
        let j = parse_job(&arm_level).unwrap();
        assert_eq!(j.dataset_for(&j.arms[1]).map(|d| d.id()), Some("local:data/x".to_string()));
        assert_eq!(j.dataset_for(&j.arms[0]).map(|d| d.id()), Some("hf:a/b".to_string()));
        assert!(parse_job(OK).unwrap().dataset.is_none() && parse_job(OK).unwrap().arms[0].dataset.is_none());
        assert!(err(&job_level.replace("revision:", "revison:")).contains("unknown key 'revison'"));
        assert!(err(&job_level.replace(rev, "main")).contains("not a 40-hex commit sha"));
        assert!(err(&OK.replace("    kind: fold\n", "    kind: fold\n    dataset: {revision: abc}\n"))
            .contains("arms[1].dataset: missing required key 'ref'"));
        assert!(err(&format!("{OK}dataset: {{ref: hf:a/b}}\ndataset: {{ref: hf:c/d}}\n")).contains("duplicate key 'dataset'"));
    }

    #[test]
    fn ssh_connection_keys_are_strict() {
        let pin = "SHA256:uNiVztksCsDhcc0u9e8BujQXVUpKZIDTMczCvj3tD2s";
        let with = |extra: &str| OK.replace("    host: root@h\n", &format!("    host: root@h\n{extra}"));
        let j = parse_job(&with(&format!(
            "    port: 2222\n    host_key_sha256: {pin}\n    warpgate_target: gpu-box\n    auth: {{key_file: /k, passphrase_env: P}}\n"
        )))
        .unwrap();
        let o = j.arms[0].ssh.clone().unwrap();
        assert_eq!(
            (o.port, o.user.as_deref(), o.host_key_sha256.as_deref(), o.warpgate_target.as_deref()),
            (2222, Some("root"), Some(pin), Some("gpu-box"))
        );
        assert_eq!(o.auth, SshAuth::KeyFile { path: "/k".into(), passphrase_env: Some("P".into()) });
        assert_eq!(parse_job(OK).unwrap().arms[0].ssh.clone().unwrap().auth, SshAuth::Agent);
        assert_eq!(
            parse_job(&with("    auth: {password_env: PW}\n")).unwrap().arms[0].ssh.clone().unwrap().auth,
            SshAuth::PasswordEnv("PW".into())
        );
        assert!(parse_job(OK).unwrap().arms[1].ssh.is_none());
        assert!(err(&with("    auth: {key_file: /k, bogus: 1}\n")).contains("unknown key 'bogus'"));
        assert!(err(&with("    auth: {key_file: /k, password_env: P}\n")).contains("not both"));
        assert!(err(&with("    auth: {passphrase_env: P}\n")).contains("expected 'agent'"));
        assert!(err(&with("    auth: telnet\n")).contains("not 'agent'"));
        assert!(err(&with("    port: 70000\n")).contains("1 to 65535"));
        assert!(err(&with("    user: bob\n")).contains("not both"));
        assert!(err(&with("    host_key_sha256: nope\n")).contains("not an OpenSSH SHA-256 fingerprint"));
        assert!(err(&with(&format!("    host_key_sha256: {pin}\n    insecure_accept_any_host_key: true\n"))).contains("contradicts"));
        assert!(err(&with("    insecure_accept_any_host_key: maybe\n")).contains("true or false"));
        assert!(err(&OK.replace("    hardware: {profile: cpu, vcpus: 8}", "    port: 22\n    hardware: {profile: cpu, vcpus: 8}"))
            .contains("only applies to provider ssh"));
    }
    #[test]
    fn rejects_unpriceable_and_inconsistent_arms() {
        assert!(err(&OK.replace("    est_seconds: 300\n", "")).contains("est_seconds"));
        assert!(err(&OK.replace("    host: root@h\n", "")).contains("needs a 'host'"));
        assert!(err(&OK.replace("    cloud: runpod\n", "")).contains("needs a 'cloud'"));
        assert!(err(&OK.replace("profile: cuda, gpu: H100, ", "profile: cuda, ")).contains("needs a 'gpu'"));
        assert!(err(&OK.replace("profile: cpu, vcpus: 8", "profile: cpu, gpu: L4")).contains("cannot name a gpu"));
        assert!(err(&OK.replace("name: f\n", "name: g\n")).contains("duplicate name"));
        assert!(err(&OK.replace("budget_usd: 15", "budget_usd: 0")).contains("must be > 0"));
        assert!(err(&OK.replace("kind: fold", "kind: magic")).contains("kind"));
    }

    #[test]
    fn substrate_candidates_egress_preemption_and_memory_are_additive_and_strict() {
        let src = OK.replace(
            "    est_seconds: 300\n",
            "    est_seconds: 300\n    substrate: rental\n    egress_gb: 2.5\n    preemption: {per_hour: 0.2, restart_s: 60, lost_work_s: 120}\n    candidates:\n      - name: cheap-cpu\n        substrate: cpu\n        cloud: box\n        hardware: {profile: cpu, vcpus: 16, mem_gb: 64}\n        est_seconds: 7200\n      - hardware: {profile: cuda, gpu: A100-80GB}\n",
        );
        let j = parse_job(&src).unwrap();
        let a = &j.arms[0];
        assert_eq!(a.substrate, Some(Substrate::Rental));
        assert_eq!(a.egress_gb, Some(2.5));
        assert_eq!(a.preemption, Some(SpotAssumption { preempt_per_h: 0.2, restart_s: 60.0, lost_work_s: 120.0 }));
        assert_eq!(a.candidates.len(), 2);
        assert_eq!(
            (a.candidates[0].name.as_str(), a.candidates[0].substrate, a.candidates[0].cloud.as_deref()),
            ("cheap-cpu", Some(Substrate::Cpu), Some("box"))
        );
        assert_eq!(a.candidates[0].hardware.as_ref().unwrap().mem_gb, Some(64.0));
        assert_eq!(a.candidates[1].name, "candidate-2", "an unnamed candidate gets a stable name");
        // Arms without the new keys parse as before.
        assert_eq!(parse_job(OK).unwrap().arms[1].candidates, vec![]);
        assert_eq!(parse_job(OK).unwrap().arms[0].substrate, None);
        // Strictness holds inside the new blocks.
        for bad in [
            src.replace("substrate: rental", "substrate: cloud"),
            src.replace("per_hour: 0.2", "per_hour: 0.2, surprise: 1"),
            src.replace("restart_s: 60, ", ""),
            src.replace("name: cheap-cpu", "name: cheap-cpu\n        typo: 1"),
            src.replace("candidates:\n", "candidates: []\n").replace("      - name: cheap-cpu", "#").replace("        substrate: cpu\n        cloud: box\n        hardware: {profile: cpu, vcpus: 16, mem_gb: 64}\n        est_seconds: 7200\n      - hardware: {profile: cuda, gpu: A100-80GB}\n", ""),
            src.replace("egress_gb: 2.5", "egress_gb: -1"),
        ] {
            assert!(parse_job(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn needs_is_optional_strict_acyclic_and_only_looks_backwards() {
        let j = parse_job(&OK.replace("    command: [./f]\n", "    command: [./f]\n    needs: [g]\n")).unwrap();
        assert_eq!((j.arms[0].needs.clone(), j.arms[1].needs.clone()), (vec![], vec!["g".to_string()]));
        assert_eq!(parse_job(OK).unwrap().arms[1].needs, Vec::<String>::new(), "absent means no dependency");
        let with = |extra: &str| OK.replace("    command: [./f]\n", &format!("    command: [./f]\n    {extra}\n"));
        for (bad, why) in [
            (with("needs: [nope]"), "not defined"),
            (with("needs: [f]"), "needs itself"),
            (with("needs: [g, g]"), "listed twice"),
            (with("needs: []"), "non-empty"),
            (with("needs: g"), "non-empty"),
            (with("needs: [1]"), "needs"),
            (OK.replace("    cloud: runpod\n", "    cloud: runpod\n    needs: [f]\n"), "listed after"),
            (with("needz: [g]"), "needz"),
        ] {
            let e = parse_job(&bad).unwrap_err();
            assert!(e.contains(why), "{e} should mention {why}");
        }
        // A cycle needs a forward edge to close, so it is refused as such first.
        let cyc = OK
            .replace("    cloud: runpod\n", "    cloud: runpod\n    needs: [f]\n")
            .replace("    command: [./f]\n", "    command: [./f]\n    needs: [g]\n");
        assert!(parse_job(&cyc).unwrap_err().contains("cycle"));
    }

    const SLURM: &str ="name: t\nbudget_usd: 5\nquality: {metric: m, direction: lower}\narms:\n  - name: a\n    kind: fold\n    provider: slurm\n    host: me@login.hpc\n    cloud: hpc\n    host_key_sha256: \"SHA256:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopq\"\n    slurm: {partition: gpu, gres: \"gpu:mi300x:1\", cpus: 4}\n    hardware: {profile: rocm, gpu: MI300X}\n    est_seconds: 60\n    command: [x]\n";
    const PRIME: &str = "name: t\nbudget_usd: 5\nquality: {metric: m, direction: lower}\narms:\n  - name: a\n    kind: gradient\n    provider: primeintellect\n    primeintellect: {api_key_env: PI_KEY, gpu_type: H100_80GB, disk_gb: 100, insecure_accept_any_host_key: true, auth: {key_file: /k}}\n    hardware: {profile: cuda, gpu: H100}\n    est_seconds: 60\n    command: [x]\n";

    #[test]
    fn slurm_and_primeintellect_arms_parse_and_stay_strict() {
        let s = parse_job(SLURM).unwrap();
        let a = &s.arms[0];
        assert_eq!((a.provider, a.cloud.as_str()), (Provider::Slurm, "hpc"));
        assert_eq!(a.ssh.as_ref().unwrap().user.as_deref(), Some("me"));
        assert_eq!(a.slurm.as_ref().unwrap().gres.as_deref(), Some("gpu:mi300x:1"));
        assert_eq!(a.slurm.as_ref().unwrap().cpus, Some(4));
        assert!(a.prime.is_none());
        let p = parse_job(PRIME).unwrap();
        let a = &p.arms[0];
        assert_eq!((a.provider, a.cloud.as_str()), (Provider::PrimeIntellect, "primeintellect"));
        let o = a.prime.as_ref().unwrap();
        assert_eq!((o.api_key_env.as_str(), o.gpu_type.as_deref(), o.disk_gb), ("PI_KEY", Some("H100_80GB"), Some(100)));
        assert_eq!(o.auth, SshAuth::KeyFile { path: "/k".into(), passphrase_env: None });
        assert!(o.insecure_accept_any_host_key && a.host.is_none() && a.ssh.is_none() && a.slurm.is_none());
        for bad in [
            SLURM.replace("partition: gpu, ", "partition: \"\", "),
            SLURM.replace("slurm: {partition: gpu, gres: \"gpu:mi300x:1\", cpus: 4}", "slurm: {gres: x}"),
            SLURM.replace("cpus: 4", "cpus: 4, typo: 1"),
            SLURM.replace("    slurm: {partition: gpu, gres: \"gpu:mi300x:1\", cpus: 4}\n", ""),
            SLURM.replace("    host: me@login.hpc\n", ""),
            SLURM.replace("    cloud: hpc\n", ""),
            SLURM.replace("provider: slurm", "provider: ssh"),
            PRIME.replace("api_key_env: PI_KEY, ", ""),
            PRIME.replace("disk_gb: 100", "disk_gb: 100, bogus: 1"),
            PRIME.replace("disk_gb: 100", "disk_gb: 100, user: root"),
            PRIME.replace("    provider: primeintellect\n", "    provider: primeintellect\n    host: h\n"),
            PRIME.replace("    provider: primeintellect\n", "    provider: primeintellect\n    user: root\n"),
            PRIME.replace("disk_gb: 100", "disk_gb: 0"),
            PRIME.replace("provider: primeintellect", "provider: local"),
            PRIME.replace(
                "insecure_accept_any_host_key: true",
                "insecure_accept_any_host_key: true, host_key_sha256: \"SHA256:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopq\"",
            ),
        ] {
            assert!(parse_job(&bad).is_err(), "{bad}");
        }
        assert!(parse_job(&PRIME.replace("provider: primeintellect", "provider: nope")).unwrap_err().contains("k8s, primeintellect"));
    }

    #[test]
    fn arm_defaults_for_slurm_and_pod_come_from_hardware_and_timeout() {
        let a = parse_job(SLURM).unwrap().arms[0].clone();
        let j = crate::providers::slurm::job_for_arm(&a, &["x".to_string()], 4).unwrap();
        assert_eq!(
            (j.gres.as_deref(), j.cpus, j.time_limit.as_str(), j.name.as_str(), j.seed),
            (Some("gpu:mi300x:1"), 4, "01:00:00", "a", 4)
        );
        let mut b = a.clone();
        b.slurm.as_mut().unwrap().gres = None;
        b.hardware.count = 2;
        assert_eq!(crate::providers::slurm::job_for_arm(&b, &[], 0).unwrap().gres.as_deref(), Some("gpu:MI300X:2"));
        let p = parse_job(PRIME).unwrap().arms[0].clone();
        let (c, env) = crate::providers::primeintellect::config_for_arm(&p).unwrap();
        assert_eq!((c.gpu_type.as_str(), c.gpu_count, c.disk_gb, env.as_str()), ("H100_80GB", 1, Some(100), "PI_KEY"));
    }

    const K8S: &str = "name: t\nbudget_usd: 5\nquality: {metric: m, direction: lower}\narms:\n  - name: Fold Arm\n    kind: fold\n    provider: k8s\n    host: me@bastion\n    warpgate_target: k8s-admin\n    cloud: doks\n    host_key_sha256: \"SHA256:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopq\"\n    k8s:\n      namespace: ml\n      image: ghcr.io/acme/fold:1.2\n      gpu_vendor: amd\n      gpus: 2\n      cpu: 8\n      memory: 64Gi\n      node_selector: {gpu.product: mi300x, count: 8}\n      tolerations: [{key: amd.com/gpu, operator: Exists, effect: NoSchedule}]\n      scheduler: kai\n      queue: team-a\n      priority_class: train\n      preemptible: true\n      min_runtime_s: 300\n      backoff_limit: 1\n      ttl_after_finished: 600\n      poll_s: 5\n    hardware: {profile: rocm, gpu: MI300X, count: 2, vcpus: 4, mem_gb: 32}\n    est_seconds: 60\n    timeout_s: 900\n    command: [x]\n";

    #[test]
    fn k8s_arms_parse_and_stay_strict() {
        let j = parse_job(K8S).unwrap();
        let a = &j.arms[0];
        assert_eq!((a.provider, a.cloud.as_str(), a.provider.name()), (Provider::K8s, "doks", "k8s"));
        let s = a.ssh.as_ref().unwrap();
        assert_eq!((s.user.as_deref(), s.warpgate_target.as_deref()), (Some("me"), Some("k8s-admin")));
        let o = a.k8s.as_ref().unwrap();
        assert_eq!(
            (o.namespace.as_deref(), o.image.as_str(), o.gpu_vendor.as_deref(), o.gpus),
            (Some("ml"), "ghcr.io/acme/fold:1.2", Some("amd"), Some(2))
        );
        assert_eq!((o.cpu.as_deref(), o.memory.as_deref()), (Some("8"), Some("64Gi")), "a bare number is read as its text");
        assert_eq!(o.node_selector, vec![("gpu.product".to_string(), "mi300x".to_string()), ("count".to_string(), "8".to_string())]);
        assert_eq!(
            o.tolerations,
            vec![K8sToleration {
                key: Some("amd.com/gpu".into()),
                operator: Some("Exists".into()),
                value: None,
                effect: Some("NoSchedule".into())
            }]
        );
        assert_eq!(
            (o.scheduler.as_deref(), o.queue.as_deref(), o.priority_class.as_deref(), o.preemptible),
            (Some("kai"), Some("team-a"), Some("train"), Some(true))
        );
        assert_eq!((o.min_runtime_s, o.backoff_limit, o.ttl_after_finished, o.poll_s), (Some(300), Some(1), Some(600), Some(5.0)));
        assert!(a.slurm.is_none() && a.prime.is_none());
        let minimal = K8S.lines().filter(|l| !l.starts_with("      ") || l.contains("image:")).collect::<Vec<_>>().join("\n") + "\n";
        let m = parse_job(&minimal).unwrap().arms[0].k8s.clone().unwrap();
        assert_eq!((m.namespace, m.gpus, m.scheduler, m.node_selector.len(), m.tolerations.len()), (None, None, None, 0, 0));
        for bad in [
            K8S.replace("      image: ghcr.io/acme/fold:1.2\n", ""),
            K8S.replace("image: ghcr.io/acme/fold:1.2", "image: \"\""),
            K8S.replace("gpu_vendor: amd", "gpu_vendor: intel"),
            K8S.replace("gpus: 2", "gpus: 1.5"),
            K8S.replace("gpus: 2", "gpus: -1"),
            K8S.replace("preemptible: true", "preemptible: maybe"),
            K8S.replace("min_runtime_s: 300", "min_runtime_s: 0"),
            K8S.replace("poll_s: 5", "poll_s: 0"),
            K8S.replace("poll_s: 5", "poll_s: 5\n      typo: 1"),
            K8S.replace("effect: NoSchedule", "effect: NoSchedule, bogus: 1"),
            K8S.replace("tolerations: [{key: amd.com/gpu, operator: Exists, effect: NoSchedule}]", "tolerations: []"),
            K8S.replace("node_selector: {gpu.product: mi300x, count: 8}", "node_selector: [a]"),
            K8S.replace("node_selector: {gpu.product: mi300x, count: 8}", "node_selector: {a: x, a: y}"),
            K8S.replace("    host: me@bastion\n", ""),
            K8S.replace("    cloud: doks\n", ""),
            K8S.replace("provider: k8s", "provider: ssh"),
            K8S.replace("provider: k8s", "provider: slurm"),
            K8S.replace("provider: k8s", "provider: local")
                .replace("    host: me@bastion\n    warpgate_target: k8s-admin\n", "")
                .replace("    host_key_sha256: \"SHA256:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopq\"\n", ""),
            SLURM.replace("provider: slurm", "provider: slurm\n    k8s: {image: x}"),
            PRIME.replace("provider: primeintellect", "provider: primeintellect\n    k8s: {image: x}"),
        ] {
            assert!(parse_job(&bad).is_err(), "{bad}");
        }
        // The k8s block is only for provider k8s, with a message that says so; the block is mandatory for it.
        assert!(parse_job(&SLURM.replace("provider: slurm", "provider: slurm\n    k8s: {image: x}"))
            .unwrap_err()
            .contains("'k8s' only applies to provider k8s"));
        assert!(parse_job(
            &K8S.replace("provider: k8s", "provider: local").replace("    host: me@bastion\n    warpgate_target: k8s-admin\n", "")
        )
        .is_err());
        let no_block: String = K8S.lines().filter(|l| !l.starts_with("      ") && l.trim() != "k8s:").collect::<Vec<_>>().join("\n") + "\n";
        assert!(parse_job(&no_block).unwrap_err().contains("needs a 'k8s' block"));
    }

    #[test]
    fn arm_defaults_for_k8s_come_from_hardware_and_timeout() {
        let a = parse_job(K8S).unwrap().arms[0].clone();
        let j = crate::providers::k8s::job_for_arm(&a, &["x".to_string()], 4).unwrap();
        assert_eq!(
            (
                j.name.as_str(),
                j.namespace.as_str(),
                j.gpus,
                j.gpu_vendor.resource_key(),
                j.cpu.as_deref(),
                j.memory.as_deref(),
                j.active_deadline_s,
                j.backoff_limit
            ),
            ("fold-arm-s4", "ml", 2, "amd.com/gpu", Some("8"), Some("64Gi"), Some(900), 1)
        );
        assert_eq!(crate::providers::k8s::config_for_arm(&a).poll_s, 5.0);
        assert_eq!(crate::providers::k8s::config_for_arm(&a).harness_timeout_s, 900.0);
        let mut b = a.clone();
        {
            let o = b.k8s.as_mut().unwrap();
            (o.namespace, o.gpus, o.gpu_vendor, o.cpu, o.memory, o.poll_s) = (None, None, None, None, None, None);
        }
        let j = crate::providers::k8s::job_for_arm(&b, &[], 0).unwrap();
        assert_eq!(
            (j.namespace.as_str(), j.gpus, j.gpu_vendor.resource_key(), j.cpu.as_deref(), j.memory.as_deref()),
            ("default", 0, "nvidia.com/gpu", Some("4"), Some("32G")),
            "gpus is not taken from hardware.count"
        );
        assert_eq!(crate::providers::k8s::config_for_arm(&b).poll_s, 15.0);
        // The whole chain: spec to manifest.
        let m = crate::providers::k8s::render_manifest(&crate::providers::k8s::job_for_arm(&a, &["x".to_string()], 4).unwrap()).unwrap();
        assert!(
            m.contains("\"schedulerName\":\"kai-scheduler\"")
                && m.contains("\"kai.scheduler/queue\":\"team-a\"")
                && m.contains("\"amd.com/gpu\":\"2\"")
        );
    }

    #[test]
    fn budgets_are_exact_minor_units_in_one_asset() {
        let j = parse_job(OK).unwrap();
        assert_eq!((j.budget.amount.minor(), j.budget.asset.label()), (15_000_000, "USD/6".to_string()));
        let d = parse_job(&OK.replace("budget_usd: 15", "budget_usd: 12.345678")).unwrap();
        assert_eq!(d.budget.amount.minor(), 12_345_678);
        let aud = parse_job(&OK.replace("budget_usd: 15", "budget: {amount: 99.5, asset: AUD/6}")).unwrap();
        assert_eq!((aud.budget.amount.minor(), aud.budget.asset.label()), (99_500_000, "AUD/6".to_string()));
        assert!((aud.budget_units() - 99.5).abs() < 1e-12);
        for bad in [
            OK.replace("budget_usd: 15", "budget_usd: 1.0000001"),
            OK.replace("budget_usd: 15", "budget_usd: 1e1"),
            OK.replace("budget_usd: 15", "budget_usd: 15\nbudget: {amount: 1, asset: USD/6}"),
            OK.replace("budget_usd: 15\n", ""),
            OK.replace("budget_usd: 15", "budget: {amount: 5, asset: usd}"),
            OK.replace("budget_usd: 15", "budget: {amount: 5}"),
        ] {
            assert!(parse_job(&bad).is_err(), "{bad}");
        }
    }

    const HELDOUT: &str =
        "{file: data/enwik8, bytes_from_end: 4000000, sha256: \"2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8\"}";

    fn with_heldout(placement: &str) -> String {
        let job = "name: j\nbudget_usd: 1\nquality: {metric: m, direction: lower}\narms:\n  - name: a\n    kind: fold\n    provider: local\n    cloud: local\n    hardware: {profile: cpu}\n    est_seconds: 1\n    command: [x]\n";
        match placement {
            "quality" => job.replace("direction: lower}", &format!("direction: lower, heldout: {HELDOUT}}}")),
            _ => format!("{job}heldout: {HELDOUT}\n"),
        }
    }

    #[test]
    fn the_heldout_contract_is_optional_strict_and_accepted_under_quality_or_at_the_top() {
        assert_eq!(parse_job(&with_heldout("none")).unwrap().quality.heldout.unwrap().bytes_from_end, 4_000_000);
        let h = parse_job(&with_heldout("quality")).unwrap().quality.heldout.unwrap();
        assert_eq!((h.file.as_str(), h.bytes_from_end), ("data/enwik8", 4_000_000));
        assert_eq!(h.env_pairs()[1], ("heldout.bytes_from_end".to_string(), "4000000".to_string()));
        let plain = with_heldout("none").replace(&format!("heldout: {HELDOUT}\n"), "");
        assert!(parse_job(&plain).unwrap().quality.heldout.is_none());
        for bad in [
            with_heldout("quality").replace("bytes_from_end: 4000000", "bytes_from_end: 0"),
            with_heldout("quality").replace("bytes_from_end: 4000000", "bytes_from_end: 1.5"),
            with_heldout("quality").replace("sha256: \"2b49", "sha256: \"zz49"),
            with_heldout("quality").replace(", sha256", ", sha: 1, sha256"),
            with_heldout("quality").replace("file: data/enwik8, ", ""),
        ] {
            assert!(parse_job(&bad).is_err(), "{bad}");
        }
        let both = format!("{}heldout: {HELDOUT}\n", with_heldout("quality"));
        assert!(parse_job(&both).unwrap_err().contains("given both"));
    }
}
