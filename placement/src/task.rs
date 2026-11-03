//! The task spec: a typed struct and a strict YAML reader.
//!
//! Adapted from SkyPilot (Apache-2.0) `sky/utils/schemas.py` (`get_task_schema` line 1269, the resources schema,
//! `_AUTOSTOP_SCHEMA`) at commit f73b735cb1c062f2d95531d9327803362a5ca084 (2026-10-23). Rust port, modified: strict
//! (an unknown or duplicate key is an error), read through hashtrinity's YAML surface via `cost_estimate::wire`, and
//! reduced to what a placement decision needs. Not supported, and refused by name rather than ignored: `service`,
//! `pool`, `job`, `volumes`, `secrets`, `config`, `event_callback`, docker images, ports, disk fields.
//!
//! ```yaml
//! name: train
//! num_nodes: 2
//! est_seconds: 7200            # EXTENSION (SkyPilot has a Python time estimator instead); default 1 hour as upstream
//! resources:
//!   accelerators: H100:8       # or {H100: 8}, or H100
//!   cpus: 32+                  # minimum vCPUs
//!   memory: 128+               # minimum GB
//!   cloud: verda               # a provider name from the catalog ("infra: verda/region" also works)
//!   use_spot: true
//!   job_recovery: {strategy: EAGER_NEXT_REGION, max_restarts_on_errors: 2}
//!   autostop: {idle_minutes: 10, down: true}
//!   any_of:                    # or `ordered:`; keys of an item override the base
//!     - accelerators: H100:8
//!     - accelerators: A100-80GB:8
//! file_mounts:
//!   /data: s3://bucket/data
//!   /ckpt: {name: ckpt, store: s3, mode: MOUNT_CACHED}
//! inputs:                      # estimated GB, used for egress (one entry; block form, hashtrinity's flow
//!   s3://bucket/data: 70       # mappings split URL keys at the scheme colon)
//! outputs:
//!   gs://bucket/model: 5
//! setup: |
//!   pip install -r requirements.txt
//! run: python train.py
//! ```
//!
//! A pipeline or DAG is `{name, tasks: [task, ...]}`; tasks form a chain in order unless any task has `after: [names]`.
//! Task items must be block mappings (`- name: a`): hashtrinity's YAML reads `- {name: a}` as a key named `{name`.

use crate::autostop::AutostopPolicy;
use crate::dag::Dag;
use crate::recovery::JobRecovery;
use cost_estimate::wire::{only, parse_yaml_text, TermExt, T};
use cost_estimate::Res;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetKind {
    /// The optimizer chooses among the items (`any_of`, or a single item).
    AnyOf,
    /// Try the items in the listed order and take the first that has a launchable candidate (`ordered`).
    Ordered,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResourceSpec {
    pub gpu: Option<String>,
    pub gpus: u32,
    pub min_vcpus: Option<u32>,
    pub min_mem_gb: Option<f64>,
    pub provider: Option<String>,
    pub region: Option<String>,
    pub instance_type: Option<String>,
    pub use_spot: bool,
    pub job_recovery: Option<JobRecovery>,
    pub autostop: Option<AutostopPolicy>,
}

impl ResourceSpec {
    pub fn cpu_only() -> ResourceSpec {
        ResourceSpec {
            gpu: None,
            gpus: 0,
            min_vcpus: None,
            min_mem_gb: None,
            provider: None,
            region: None,
            instance_type: None,
            use_spot: false,
            job_recovery: None,
            autostop: None,
        }
    }

    pub fn describe(&self) -> String {
        let mut parts = vec![match &self.gpu {
            Some(g) => format!("{g}:{}", self.gpus),
            None => "cpu".to_string(),
        }];
        if let Some(p) = &self.provider {
            parts.push(format!("cloud={p}"));
        }
        if let Some(r) = &self.region {
            parts.push(format!("region={r}"));
        }
        if self.use_spot {
            parts.push("spot".into());
        }
        parts.join(" ")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResourceSet {
    pub kind: SetKind,
    pub items: Vec<ResourceSpec>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MountMode {
    Mount,
    Copy,
    MountCached,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FileMount {
    /// `dest: source` (a local path, or a bucket URI that is copied).
    Path { dest: String, source: String },
    /// `dest: {name | source, store, mode, persistent}`.
    Storage { dest: String, name: Option<String>, source: Option<String>, store: Option<String>, mode: MountMode, persistent: bool },
}

/// An estimated dataset: where it lives and how big it is, for egress.
#[derive(Clone, Debug, PartialEq)]
pub struct DataRef {
    pub uri: String,
    /// The cloud the URI lives on: `s3` is `aws`, `gs` is `gcp`, otherwise the scheme.
    pub provider: String,
    pub size_gb: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Task {
    pub name: String,
    pub num_nodes: u32,
    pub resources: ResourceSet,
    pub file_mounts: Vec<FileMount>,
    pub workdir: Option<String>,
    pub setup: Option<String>,
    pub run: Option<String>,
    pub envs: Vec<(String, Option<String>)>,
    pub inputs: Option<DataRef>,
    pub outputs: Option<DataRef>,
    /// Productive seconds of one run on a node; `None` = the estimator decides (default one hour).
    pub est_seconds: Option<f64>,
    /// DAG form only: names of the tasks that must finish first.
    pub after: Vec<String>,
}

const TASK_KEYS: [&str; 13] = [
    "name",
    "num_nodes",
    "resources",
    "file_mounts",
    "workdir",
    "setup",
    "run",
    "envs",
    "inputs",
    "outputs",
    "est_seconds",
    "after",
    "tasks",
];
const UNSUPPORTED: [&str; 8] = ["service", "pool", "job", "volumes", "volume_mounts", "secrets", "config", "event_callback"];
const RES_KEYS: [&str; 10] =
    ["accelerators", "cpus", "memory", "cloud", "region", "infra", "instance_type", "use_spot", "job_recovery", "autostop"];

fn num_u32(v: &T, w: &str) -> Res<u32> {
    v.as_num_text().and_then(|n| n.parse().ok()).ok_or(format!("{w}: expected a whole number"))
}

fn nonneg_f64(v: &T, w: &str) -> Res<f64> {
    match v.as_f64() {
        Some(x) if x.is_finite() && x >= 0.0 => Ok(x),
        _ => Err(format!("{w}: expected a number >= 0")),
    }
}

fn text(v: &T, w: &str) -> Res<String> {
    v.as_str().map(str::to_string).or_else(|| v.as_num_text().map(str::to_string)).ok_or(format!("{w}: expected text"))
}

/// `H100:8`, `H100`, or `{H100: 8}`.
fn parse_accelerators(v: &T, w: &str) -> Res<(String, u32)> {
    let bad = || format!("{w}: expected NAME, NAME:COUNT or a one-entry mapping {{NAME: COUNT}} with COUNT >= 1");
    let (name, count) = if let Some(f) = v.as_fields() {
        let [(k, c)] = f else { return Err(bad()) };
        (k.clone(), num_u32(c, w)?)
    } else {
        let s = v.as_str().ok_or_else(bad)?;
        match s.split_once(':') {
            Some((n, c)) => (n.to_string(), c.parse().map_err(|_| bad())?),
            None => (s.to_string(), 1),
        }
    };
    if name.is_empty() || count == 0 {
        return Err(bad());
    }
    Ok((name, count))
}

/// `8`, `"8"`, `"8+"`: a minimum. The `+` is accepted and means the same as no sign, since the catalog only filters by "at least".
fn parse_min_number(v: &T, w: &str, unit_suffixes: &[&str]) -> Res<f64> {
    let raw = text(v, w)?;
    let mut s = raw.trim().trim_end_matches('+').to_ascii_lowercase();
    for u in unit_suffixes {
        if let Some(rest) = s.strip_suffix(u) {
            s = rest.trim().to_string();
            break;
        }
    }
    s.parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0).ok_or(format!("{w}: '{raw}' is not a positive number with an optional '+'"))
}

fn parse_spec(t: &T, w: &str) -> Res<ResourceSpec> {
    let mut r = ResourceSpec::cpu_only();
    if let Some(v) = t.get("accelerators") {
        let (g, n) = parse_accelerators(v, &format!("{w}.accelerators"))?;
        r.gpu = Some(g);
        r.gpus = n;
    }
    if let Some(v) = t.get("cpus") {
        let x = parse_min_number(v, &format!("{w}.cpus"), &["vcpus", "cpus"])?;
        r.min_vcpus = Some(x.ceil() as u32);
    }
    if let Some(v) = t.get("memory") {
        r.min_mem_gb = Some(parse_min_number(v, &format!("{w}.memory"), &["gb", "gib"])?);
    }
    let wild = |s: String| (s != "*").then_some(s);
    if let Some(v) = t.get("infra") {
        let s = text(v, &format!("{w}.infra"))?;
        let parts: Vec<&str> = s.split('/').collect();
        if parts.len() > 2 || parts[0].is_empty() {
            return Err(format!("{w}.infra: expected cloud or cloud/region (zones are not modelled), got '{s}'"));
        }
        r.provider = wild(parts[0].to_string());
        r.region = parts.get(1).and_then(|p| wild((*p).to_string()));
    }
    for (key, slot) in [("cloud", &mut r.provider), ("region", &mut r.region)] {
        if let Some(v) = t.get(key) {
            if slot.is_some() && t.get("infra").is_some() {
                return Err(format!("{w}: '{key}' and 'infra' both set it"));
            }
            *slot = wild(text(v, &format!("{w}.{key}"))?);
        }
    }
    if let Some(v) = t.get("instance_type") {
        r.instance_type = Some(text(v, &format!("{w}.instance_type"))?);
    }
    if let Some(v) = t.get("use_spot") {
        r.use_spot = v.as_bool().ok_or(format!("{w}.use_spot: expected true or false"))?;
    }
    if let Some(v) = t.get("job_recovery") {
        r.job_recovery = Some(JobRecovery::from_term(v, &format!("{w}.job_recovery"))?);
    }
    if let Some(v) = t.get("autostop") {
        r.autostop = Some(AutostopPolicy::from_term(v, &format!("{w}.autostop"))?);
    }
    Ok(r)
}

fn parse_resources(t: &T, w: &str) -> Res<ResourceSet> {
    let mut allowed = RES_KEYS.to_vec();
    allowed.extend(["any_of", "ordered"]);
    only(t, &allowed, w)?;
    let (any_of, ordered) = (t.get("any_of"), t.get("ordered"));
    if any_of.is_some() && ordered.is_some() {
        return Err(format!("{w}: 'any_of' and 'ordered' are mutually exclusive"));
    }
    let Some((list, kind)) = any_of.map(|l| (l, SetKind::AnyOf)).or(ordered.map(|l| (l, SetKind::Ordered))) else {
        return Ok(ResourceSet { kind: SetKind::AnyOf, items: vec![parse_spec(t, w)?] });
    };
    let items = list.as_arr().filter(|a| !a.is_empty()).ok_or(format!("{w}: expected a non-empty list"))?;
    let base: Vec<(String, T)> = t.as_fields().unwrap_or(&[]).iter().filter(|(k, _)| k != "any_of" && k != "ordered").cloned().collect();
    let mut out = Vec::new();
    for (n, item) in items.iter().enumerate() {
        let iw = format!("{w}.{}[{n}]", if kind == SetKind::AnyOf { "any_of" } else { "ordered" });
        only(item, &RES_KEYS, &iw)?;
        let mut merged = T::Bu(base.clone());
        for (k, v) in item.as_fields().unwrap_or(&[]) {
            merged = merged.with(k, v.clone());
        }
        out.push(parse_spec(&merged, &iw)?);
    }
    Ok(ResourceSet { kind, items: out })
}

fn parse_mount(dest: &str, v: &T, w: &str) -> Res<FileMount> {
    if dest.is_empty() {
        return Err(format!("{w}: empty mount destination"));
    }
    if let Some(s) = v.as_str() {
        return Ok(FileMount::Path { dest: dest.into(), source: s.into() });
    }
    only(v, &["name", "source", "store", "mode", "persistent"], &format!("{w}.{dest}"))?;
    let opt = |k: &str| v.get(k).map(|x| text(x, &format!("{w}.{dest}.{k}"))).transpose();
    let mode = match opt("mode")?.map(|m| m.to_ascii_uppercase()).as_deref() {
        None | Some("MOUNT") => MountMode::Mount,
        Some("COPY") => MountMode::Copy,
        Some("MOUNT_CACHED") => MountMode::MountCached,
        Some(other) => return Err(format!("{w}.{dest}.mode: '{other}' is not one of MOUNT, COPY, MOUNT_CACHED")),
    };
    let persistent = match v.get("persistent") {
        None => true,
        Some(p) => p.as_bool().ok_or(format!("{w}.{dest}.persistent: expected true or false"))?,
    };
    let (name, source) = (opt("name")?, opt("source")?);
    if name.is_none() && source.is_none() {
        return Err(format!("{w}.{dest}: a storage mount needs 'name' or 'source'"));
    }
    Ok(FileMount::Storage { dest: dest.into(), name, source, store: opt("store")?, mode, persistent })
}

/// `{uri: gigabytes}` with exactly one entry, as `inputs`/`outputs` in the task schema.
fn parse_data(v: &T, w: &str) -> Res<DataRef> {
    let f = v.as_fields().filter(|f| f.len() == 1).ok_or(format!("{w}: expected exactly one entry {{URI: ESTIMATED_GB}}"))?;
    let (uri, size) = &f[0];
    let size_gb = nonneg_f64(size, &format!("{w}.{uri}"))?;
    let scheme = uri.split_once("://").map(|(s, _)| s).ok_or(format!("{w}: '{uri}' has no scheme (s3://, gs://, r2://, ...)"))?;
    let provider = match scheme {
        "s3" => "aws",
        "gs" => "gcp",
        other => other,
    };
    Ok(DataRef { uri: uri.clone(), provider: provider.into(), size_gb })
}

impl Task {
    pub fn from_term(t: &T, w: &str) -> Res<Task> {
        for u in UNSUPPORTED {
            if t.get(u).is_some() {
                return Err(format!("{w}: '{u}' is a SkyPilot feature this crate does not model"));
            }
        }
        only(t, &TASK_KEYS, w)?;
        if t.get("tasks").is_some() {
            return Err(format!("{w}: a 'tasks' list belongs at the top level of a DAG document, not inside a task"));
        }
        let name = t.get("name").map(|v| text(v, &format!("{w}.name"))).transpose()?.unwrap_or_else(|| "task".into());
        let num_nodes = match t.get("num_nodes") {
            None => 1,
            Some(v) => num_u32(v, &format!("{w}.num_nodes"))
                .ok()
                .filter(|n| *n >= 1)
                .ok_or(format!("{w}.num_nodes: expected a whole number >= 1"))?,
        };
        let resources = match t.get("resources") {
            None => ResourceSet { kind: SetKind::AnyOf, items: vec![ResourceSpec::cpu_only()] },
            Some(r) => parse_resources(r, &format!("{w}.resources"))?,
        };
        let file_mounts = match t.get("file_mounts") {
            None => vec![],
            Some(m) => m
                .as_fields()
                .ok_or(format!("{w}.file_mounts: expected a mapping of destination to source"))?
                .iter()
                .map(|(d, v)| parse_mount(d, v, &format!("{w}.file_mounts")))
                .collect::<Res<_>>()?,
        };
        let envs = match t.get("envs") {
            None => vec![],
            Some(e) => e
                .as_fields()
                .ok_or(format!("{w}.envs: expected a mapping"))?
                .iter()
                .map(|(k, v)| {
                    let valid = k.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                        && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
                    if !valid {
                        return Err(format!("{w}.envs: '{k}' is not a valid environment variable name"));
                    }
                    Ok((k.clone(), if matches!(v, T::Nb) { None } else { Some(text(v, &format!("{w}.envs.{k}"))?) }))
                })
                .collect::<Res<_>>()?,
        };
        let opt_text = |k: &str| t.get(k).filter(|v| !matches!(v, T::Nb)).map(|v| text(v, &format!("{w}.{k}"))).transpose();
        let after = match t.get("after") {
            None => vec![],
            Some(a) => a
                .as_arr()
                .ok_or(format!("{w}.after: expected a list of task names"))?
                .iter()
                .map(|n| text(n, &format!("{w}.after")))
                .collect::<Res<_>>()?,
        };
        Ok(Task {
            name,
            num_nodes,
            resources,
            file_mounts,
            workdir: opt_text("workdir")?,
            setup: opt_text("setup")?,
            run: opt_text("run")?,
            envs,
            inputs: t.get("inputs").map(|v| parse_data(v, &format!("{w}.inputs"))).transpose()?,
            outputs: t.get("outputs").map(|v| parse_data(v, &format!("{w}.outputs"))).transpose()?,
            est_seconds: t
                .get("est_seconds")
                .map(|v| {
                    nonneg_f64(v, &format!("{w}.est_seconds")).and_then(|x| {
                        if x > 0.0 {
                            Ok(x)
                        } else {
                            Err(format!("{w}.est_seconds: must be > 0"))
                        }
                    })
                })
                .transpose()?,
            after,
        })
    }

    /// The autostop policy of the first resource item that states one (they are normally the same across items).
    pub fn autostop(&self) -> Option<AutostopPolicy> {
        self.resources.items.iter().find_map(|r| r.autostop)
    }
}

/// Reads a task or a `tasks:` document into a validated [`Dag`].
pub fn parse_dag(src: &str) -> Res<Dag> {
    let t = parse_yaml_text(src)?;
    if t.as_fields().is_none() {
        return Err("task document: expected a mapping".into());
    }
    let Some(list) = t.get("tasks") else {
        return Dag::chain(vec![Task::from_term(&t, "task")?]);
    };
    only(&t, &["name", "tasks"], "dag")?;
    let items = list.as_arr().filter(|a| !a.is_empty()).ok_or("dag.tasks: expected a non-empty list of tasks")?;
    let tasks: Vec<Task> = items.iter().enumerate().map(|(n, i)| Task::from_term(i, &format!("dag.tasks[{n}]"))).collect::<Res<_>>()?;
    if tasks.iter().all(|k| k.after.is_empty()) {
        return Dag::chain(tasks);
    }
    let mut edges = Vec::new();
    for (v, task) in tasks.iter().enumerate() {
        for dep in &task.after {
            let u = tasks.iter().position(|k| &k.name == dep).ok_or(format!("task '{}': after '{dep}' names no task", task.name))?;
            edges.push((u, v));
        }
    }
    Dag::new(tasks, edges)
}

/// Reads a document that must hold exactly one task.
pub fn parse_task(src: &str) -> Res<Task> {
    let mut d = parse_dag(src)?;
    if d.tasks().len() != 1 {
        return Err(format!("expected one task, the document has {}", d.tasks().len()));
    }
    Ok(d.take_tasks().remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: &str = "\
name: train
num_nodes: 2
est_seconds: 7200
resources:
  accelerators: H100:8
  cpus: 32+
  memory: 128GB
  cloud: verda
  use_spot: true
  job_recovery:
    strategy: failover
    max_restarts_on_errors: 2
  autostop:
    idle_minutes: 10
    down: true
file_mounts:
  /data: s3://bucket/data
  /ckpt:
    name: ckpt
    store: s3
    mode: mount_cached
inputs:
  s3://bucket/data: 70
outputs:
  gs://bucket/model: 5
envs:
  LR: 0.001
  EMPTY: ~
setup: |
  pip install -r requirements.txt
  echo done
run: python train.py
";

    #[test]
    fn a_full_task_reads_into_the_typed_struct() {
        let t = parse_task(FULL).unwrap();
        assert_eq!((t.name.as_str(), t.num_nodes, t.est_seconds), ("train", 2, Some(7200.0)));
        let r = &t.resources.items[0];
        assert_eq!((r.gpu.as_deref(), r.gpus, r.min_vcpus, r.min_mem_gb), (Some("H100"), 8, Some(32), Some(128.0)));
        assert_eq!((r.provider.as_deref(), r.use_spot), (Some("verda"), true));
        assert_eq!(r.job_recovery.as_ref().unwrap().max_restarts_on_errors, 2);
        assert_eq!(r.autostop, Some(AutostopPolicy::after_minutes(10, true)));
        assert_eq!(t.file_mounts.len(), 2);
        assert!(matches!(&t.file_mounts[0], FileMount::Path { dest, source } if dest == "/data" && source == "s3://bucket/data"));
        assert!(matches!(&t.file_mounts[1], FileMount::Storage { mode: MountMode::MountCached, persistent: true, .. }));
        assert_eq!(t.inputs.as_ref().map(|d| (d.provider.as_str(), d.size_gb)), Some(("aws", 70.0)));
        assert_eq!(t.outputs.as_ref().map(|d| d.provider.as_str()), Some("gcp"));
        assert_eq!(t.envs, vec![("LR".to_string(), Some("0.001".to_string())), ("EMPTY".to_string(), None)]);
        assert_eq!(t.setup.as_deref(), Some("pip install -r requirements.txt\necho done\n"));
        assert_eq!(t.run.as_deref(), Some("python train.py"));
    }

    #[test]
    fn defaults_are_one_node_cpu_only() {
        let t = parse_task("run: echo hi\n").unwrap();
        assert_eq!((t.num_nodes, t.resources.items.len(), t.est_seconds), (1, 1, None));
        assert_eq!(t.resources.items[0], ResourceSpec::cpu_only());
    }

    #[test]
    fn accelerator_forms_and_infra() {
        for (src, want) in [("H100", ("H100", 1)), ("A100-80GB:4", ("A100-80GB", 4)), ("{L4: 2}", ("L4", 2))] {
            let t = parse_task(&format!("resources:\n  accelerators: {src}\n")).unwrap();
            let r = &t.resources.items[0];
            assert_eq!((r.gpu.as_deref(), r.gpus), (Some(want.0), want.1), "{src}");
        }
        let t = parse_task("resources:\n  infra: verda/fin-02\n").unwrap();
        assert_eq!((t.resources.items[0].provider.as_deref(), t.resources.items[0].region.as_deref()), (Some("verda"), Some("fin-02")));
        let any = parse_task("resources:\n  infra: '*/au-syd'\n").unwrap();
        assert_eq!((any.resources.items[0].provider.clone(), any.resources.items[0].region.as_deref()), (None, Some("au-syd")));
        for bad in [
            "accelerators: H100:0",
            "accelerators: H100:x",
            "accelerators: {A: 1, B: 2}",
            "infra: a/b/c",
            "cpus: lots",
            "memory: 0",
            "use_spot: maybe",
        ] {
            assert!(parse_task(&format!("resources:\n  {bad}\n")).is_err(), "{bad}");
        }
        assert!(parse_task("resources:\n  infra: verda\n  cloud: modal\n").is_err());
    }

    #[test]
    fn any_of_and_ordered_override_the_base() {
        let src = "resources:\n  use_spot: true\n  cloud: verda\n  any_of:\n    - accelerators: H100:8\n    - accelerators: A100-80GB:8\n      cloud: modal\n";
        let t = parse_task(src).unwrap();
        assert_eq!(t.resources.kind, SetKind::AnyOf);
        assert_eq!(t.resources.items.len(), 2);
        assert_eq!(
            (t.resources.items[0].gpu.as_deref(), t.resources.items[0].provider.as_deref(), t.resources.items[0].use_spot),
            (Some("H100"), Some("verda"), true)
        );
        assert_eq!(t.resources.items[1].provider.as_deref(), Some("modal"), "an item key overrides the base");
        let o = parse_task("resources:\n  ordered:\n    - accelerators: H100\n    - accelerators: L4\n").unwrap();
        assert_eq!(o.resources.kind, SetKind::Ordered);
        assert!(parse_task("resources:\n  any_of:\n    - accelerators: L4\n  ordered:\n    - accelerators: L4\n").is_err());
        assert!(parse_task("resources:\n  any_of: []\n").is_err());
        assert!(parse_task("resources:\n  any_of:\n    - typo: 1\n").is_err());
    }

    #[test]
    fn strictness_and_unsupported_features_are_named() {
        assert!(parse_task("nmae: x\n").unwrap_err().contains("unknown key 'nmae'"));
        assert!(parse_task("service: {}\n").unwrap_err().contains("does not model"));
        assert!(parse_task("num_nodes: 0\n").is_err());
        assert!(parse_task("num_nodes: 1.5\n").is_err());
        assert!(parse_task("envs: {1BAD: x}\n").is_err());
        assert!(parse_task("file_mounts: {/a: {mode: weird, name: n}}\n").is_err());
        assert!(parse_task("file_mounts: {/a: {store: s3}}\n").unwrap_err().contains("needs 'name' or 'source'"));
        assert!(parse_task("inputs: {nowhere: 5}\n").unwrap_err().contains("no scheme"));
        assert!(parse_task("inputs: {s3://a: 1, s3://b: 2}\n").is_err());
        assert!(parse_task("est_seconds: 0\n").is_err());
        assert!(parse_task("- a\n- b\n").is_err());
        assert!(parse_task("name: a\nname: b\n").unwrap_err().contains("duplicate key"));
    }

    #[test]
    fn dags_chain_by_order_or_by_after() {
        // hashtrinity's YAML reads a flow mapping as a sequence item wrongly ("- {name: a}"), so items are block mappings.
        let chain = parse_dag("name: p\ntasks:\n  - name: prep\n  - name: train\n  - name: eval\n").unwrap();
        assert_eq!(chain.edges(), &[(0, 1), (1, 2)]);
        assert!(chain.is_chain());
        let g = parse_dag("tasks:\n  - name: a\n  - name: b\n  - name: c\n    after: [a, b]\n").unwrap();
        assert_eq!(g.edges(), &[(0, 2), (1, 2)]);
        assert!(!g.is_chain());
        assert!(parse_dag("tasks:\n  - name: a\n    after: [zzz]\n").is_err());
        assert!(parse_dag("tasks:\n  - name: a\n    after: [b]\n  - name: b\n    after: [a]\n").unwrap_err().contains("cycle"));
        assert!(parse_dag("tasks: []\n").is_err());
        assert!(parse_task("tasks:\n  - name: a\n  - name: b\n").is_err(), "parse_task wants exactly one");
    }
}
