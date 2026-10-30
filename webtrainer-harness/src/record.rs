//! Result records: one JSON file per run, content-addressed.
//!
//! A run is identified by the git commit of the harness (Higgsfield's rule), the arm, the seed and the
//! hardware. The record id is the sha256 of the canonical JSON of the record body, so a record cannot be edited
//! without changing its id, and [`load_records`] refuses one whose id no longer matches.

use crate::dataset::DatasetProv;
use crate::hash::{hex, sha256};
use crate::term::{arr, b, canonical, f, i, obj, opt_f, opt_s, parse_json, s, TermExt, T};
use crate::{Res, SCHEMA_VERSION};
use cost_estimate::{Asset, EnergyRecord, Estimate, Minor, Money};
use hashtrinity::codec::syntax::Atom;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

pub const METRICS_PREFIX: &str = "PTYK_METRICS ";

/// The first schema, kept readable: dollars as a float, no prediction. A v1 record's id is the sha256 of exactly the
/// body v1 wrote, so it still verifies.
pub const SCHEMA_V1: i64 = 1;

/// The second schema (integer minor units, frozen prediction, operation id), kept readable: one `git` object, a
/// required integer seed, no labels, no env, no items table. A v2 record verifies against its own old id.
pub const SCHEMA_V2: i64 = 2;

/// One repository the run depended on: where (a label such as `.` or `fold-lib`), at which commit, and whether the
/// working tree had uncommitted changes.
#[derive(Clone, Debug, PartialEq)]
pub struct GitRef {
    pub repo: String,
    pub sha: Option<String>,
    pub dirty: Option<bool>,
}

/// The per-item rows of a run live in a separate table (`ARM.seedN.ID12.items.jsonl`); the record carries only its
/// digest and row count, so the record stays small and the table cannot change without the id changing.
#[derive(Clone, Debug, PartialEq)]
pub struct ItemsRef {
    pub sha256: String,
    pub rows: i64,
}

/// The prediction frozen before a run: the estimate exactly as it was when the run was allowed to start. Its digest is
/// the sha256 of the estimate's canonical bytes, and the whole thing sits inside the sealed body of the record.
#[derive(Clone, Debug, PartialEq)]
pub struct Prediction {
    pub estimate: Estimate,
    /// RFC 3339, taken when the prediction file was written, before the arm was started.
    pub frozen_at: String,
}

impl Prediction {
    pub fn digest(&self) -> Res<String> {
        self.estimate.digest()
    }

    pub fn to_term(&self) -> Res<T> {
        Ok(obj().with("digest", s(self.digest()?)).with("frozen_at", s(&self.frozen_at)).with("estimate", self.estimate.to_term()?))
    }

    pub fn from_term(t: &T) -> Res<Prediction> {
        let estimate = Estimate::from_term(t.get("estimate").ok_or("prediction: missing estimate")?)?;
        let p = Prediction {
            estimate,
            frozen_at: t.get("frozen_at").and_then(|v| v.as_str()).ok_or("prediction: missing frozen_at")?.to_string(),
        };
        let stored = t.get("digest").and_then(|v| v.as_str()).ok_or("prediction: missing digest")?;
        if p.digest()? != stored {
            return Err("prediction: digest does not match the estimate".into());
        }
        Ok(p)
    }
}

/// An operation is one (job, arm, seed) of one harness commit. A retry has the same id, so the same billable keys.
pub fn operation_id(job: &str, arm: &str, seed: i64, git_sha: Option<&str>) -> String {
    hex(&sha256(format!("ptyk-webtrain-op:v1\0{job}\0{arm}\0{seed}\0{}", git_sha.unwrap_or("")).as_bytes()))
}

#[derive(Clone, Debug, PartialEq)]
pub struct RunRecord {
    /// 1 and 2 (legacy, readable) or 3 (this build writes 3).
    pub schema: i64,
    pub job: String,
    pub arm: String,
    pub kind: String,
    /// `None` for a run that has no seed (a deterministic fold build, a one-shot evaluation). v1 and v2 always had one.
    pub seed: Option<i64>,
    pub provider: String,
    pub cloud: String,
    pub profile: String,
    pub gpu: Option<String>,
    pub gpu_count: i64,
    pub command: Vec<String>,
    /// Every repository the run depended on (v3). A v1 or v2 record's single `git` object loads as one entry with repo ".".
    pub git: Vec<GitRef>,
    pub started_at: String,
    pub exit_code: i64,
    pub in_container_s: f64,
    pub client_elapsed_s: f64,
    /// Dollars as a float: v1's stored figure, and for v2 the display value derived from `metered`.
    pub usd_metered: Option<f64>,
    pub usd_per_s: Option<f64>,
    pub startup_s: f64,
    pub idle_s: f64,
    pub rate_source: String,
    pub metrics: Vec<(String, f64)>,
    pub log_sha256: String,
    pub id: String,
    // ---- v2 ----
    /// Stable across retries of the same operation (see [`operation_id`]); the usage events' billable keys derive from it.
    pub operation_id: Option<String>,
    pub substrate: Option<String>,
    pub region: Option<String>,
    /// The versioned rates that priced the run, so a past figure reproduces.
    pub rate_ids: Vec<String>,
    /// Integer minor units with the asset; the authority for v2.
    pub metered: Option<Money>,
    pub prediction: Option<Prediction>,
    pub energy: Option<EnergyRecord>,
    /// The PUE the prediction applied, so a measured reading compares like with like.
    pub energy_pue: Option<f64>,
    // ---- v3 ----
    /// String-valued outcomes, in the order the arm reported them: grades, verdicts, signal classes. Numbers go in
    /// `metrics`; anything a comparison would otherwise have to parse out of the log goes here.
    pub labels: Vec<(String, String)>,
    /// The machine and the inputs: cpu model, cores, ram, kernel, tool versions, input file digests, the held-out
    /// contract. Kept sorted by key, so a loaded record equals the one that was written.
    pub env: Vec<(String, String)>,
    /// Digest and row count of the per-item table that sits beside the record, if the run produced one.
    pub items: Option<ItemsRef>,
    // ---- additive, still schema 3 ----
    /// The dataset the run was entitled to read (`dataset:` in the job). Sealed into the body only when present, so a record
    /// written before this field existed keeps the id it had; see docs/DATASETS.md.
    pub dataset: Option<DatasetProv>,
}

/// Schemas 1 and 2 hold one `{sha, dirty}` object (an empty list when both are null); schema 3 holds a list.
fn git_from_term(g: Option<&T>, schema: i64) -> Res<Vec<GitRef>> {
    let g = g.ok_or("record: missing 'git'")?;
    if schema <= SCHEMA_V2 {
        let sha = g.get("sha").and_then(|v| v.as_str()).map(str::to_string);
        let dirty = g.get("dirty").and_then(|v| v.as_bool());
        return Ok(if sha.is_none() && dirty.is_none() { vec![] } else { vec![GitRef { repo: ".".into(), sha, dirty }] });
    }
    g.as_arr()
        .ok_or("record: 'git' must be a list")?
        .iter()
        .map(|x| {
            Ok(GitRef {
                repo: x.get("repo").and_then(|v| v.as_str()).ok_or("record: git entry without a string 'repo'")?.to_string(),
                sha: x.get("sha").and_then(|v| v.as_str()).map(str::to_string),
                dirty: x.get("dirty").and_then(|v| v.as_bool()),
            })
        })
        .collect()
}

fn money_term(m: &Option<Money>) -> (T, T) {
    match m {
        None => (T::Nb, T::Nb),
        Some(m) => (s(m.amount.minor().to_string()), s(m.asset.label())),
    }
}

impl RunRecord {
    /// A current-schema record with a seed and every optional field empty (the name predates schema 3 and is kept so
    /// callers do not churn). Fill what is known, then [`RunRecord::seal`].
    pub fn v2(job: &str, arm: &str, kind: &str, seed: i64) -> RunRecord {
        RunRecord::current(job, arm, kind, Some(seed))
    }

    /// A current-schema record, seeded or not, with every optional field empty.
    pub fn current(job: &str, arm: &str, kind: &str, seed: Option<i64>) -> RunRecord {
        RunRecord {
            schema: SCHEMA_VERSION,
            job: job.into(),
            arm: arm.into(),
            kind: kind.into(),
            seed,
            provider: String::new(),
            cloud: String::new(),
            profile: String::new(),
            gpu: None,
            gpu_count: 1,
            command: vec![],
            git: vec![],
            started_at: String::new(),
            exit_code: 0,
            in_container_s: 0.0,
            client_elapsed_s: 0.0,
            usd_metered: None,
            usd_per_s: None,
            startup_s: 0.0,
            idle_s: 0.0,
            rate_source: String::new(),
            metrics: vec![],
            log_sha256: String::new(),
            id: String::new(),
            operation_id: None,
            substrate: None,
            region: None,
            rate_ids: vec![],
            metered: None,
            prediction: None,
            energy: None,
            energy_pue: None,
            labels: vec![],
            env: vec![],
            items: None,
            dataset: None,
        }
    }

    /// This record as the current schema: the same facts, a new id. A v1 record's float dollars become integer minor
    /// units (half to even, at USD/6) so the money survives the move; `log_sha256` is kept, the log is not re-read.
    pub fn upgraded(mut self) -> RunRecord {
        self.schema = SCHEMA_VERSION;
        if self.metered.is_none() {
            let m = self.metered_money();
            self.set_metered(m);
        }
        self.usd_per_s = None; // schema 2 and 3 do not carry it
        self.id = self.compute_id();
        self
    }

    /// The first repository's commit, if any: what [`operation_id`] and the MLflow `git_sha` tag use.
    pub fn git_sha(&self) -> Option<&str> {
        self.git.first().and_then(|g| g.sha.as_deref())
    }

    /// True when any recorded repository had uncommitted changes; `None` when no repository reported either way.
    pub fn git_dirty(&self) -> Option<bool> {
        let known: Vec<bool> = self.git.iter().filter_map(|g| g.dirty).collect();
        (!known.is_empty()).then(|| known.contains(&true))
    }

    /// Sets one env entry, replacing an earlier value of the same key and keeping the list sorted.
    pub fn set_env(&mut self, key: &str, value: impl Into<String>) {
        let value = value.into();
        match self.env.binary_search_by(|(k, _)| k.as_str().cmp(key)) {
            Ok(n) => self.env[n].1 = value,
            Err(n) => self.env.insert(n, (key.to_string(), value)),
        }
    }

    pub fn env_get(&self, key: &str) -> Option<&str> {
        self.env.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    pub fn label(&self, name: &str) -> Option<&str> {
        self.labels.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }

    /// Records the digest and row count of a per-item table (JSON Lines, one object per line). Call before
    /// [`RunRecord::seal`]; write the file itself with [`write_items`] once the record is sealed and has its id.
    pub fn set_items(&mut self, jsonl: &str) -> Res<()> {
        let mut rows = 0i64;
        for (n, line) in jsonl.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            let t = parse_json(line).map_err(|e| format!("items row {}: {e}", n + 1))?;
            if t.as_fields().is_none() {
                return Err(format!("items row {}: expected a JSON object", n + 1));
            }
            rows += 1;
        }
        self.items = Some(ItemsRef { sha256: hex(&sha256(jsonl.as_bytes())), rows });
        Ok(())
    }

    /// Sets the authoritative minor-unit figure and the display float derived from it.
    pub fn set_metered(&mut self, m: Option<Money>) {
        self.usd_metered = m.as_ref().map(|m| m.amount.to_f64_lossy() / m.asset.unit_f64());
        self.metered = m;
    }

    fn body(&self) -> T {
        // Schemas 1 and 2 are re-encoded exactly as they were written, so their ids keep verifying.
        let legacy = self.schema <= SCHEMA_V2;
        let git_term = if legacy {
            let g = self.git.first();
            obj().with("sha", opt_s(g.and_then(|g| g.sha.as_deref()))).with("dirty", g.and_then(|g| g.dirty).map_or(T::Nb, b))
        } else {
            arr(self
                .git
                .iter()
                .map(|g| obj().with("repo", s(&g.repo)).with("sha", opt_s(g.sha.as_deref())).with("dirty", g.dirty.map_or(T::Nb, b)))
                .collect())
        };
        let hardware = obj().with("profile", s(&self.profile)).with("gpu", opt_s(self.gpu.as_deref())).with("count", i(self.gpu_count));
        let base = obj()
            .with("schema", i(self.schema))
            .with("job", s(&self.job))
            .with("arm", s(&self.arm))
            .with("kind", s(&self.kind))
            .with("seed", if legacy { i(self.seed.unwrap_or(0)) } else { self.seed.map_or(T::Nb, i) })
            .with("provider", s(&self.provider))
            .with("cloud", s(&self.cloud))
            .with("hardware", hardware)
            .with("command", arr(self.command.iter().map(s).collect()))
            .with("git", git_term)
            .with("started_at", s(&self.started_at))
            .with("exit_code", i(self.exit_code))
            .with("seconds", obj().with("in_container", f(self.in_container_s)).with("client_elapsed", f(self.client_elapsed_s)))
            .with("metrics", T::Bu(self.metrics.iter().map(|(k, v)| (k.clone(), f(*v))).collect()))
            .with("log_sha256", s(&self.log_sha256));
        if self.schema == SCHEMA_V1 {
            return base.with(
                "usd",
                obj()
                    .with("metered", opt_f(self.usd_metered))
                    .with("usd_per_s", opt_f(self.usd_per_s))
                    .with("startup_s", f(self.startup_s))
                    .with("idle_s", f(self.idle_s))
                    .with("rate_source", s(&self.rate_source))
                    .with("basis", s("in_container_seconds + startup + idle; reconcile with the provider's usage page")),
            );
        }
        let (minor, asset) = money_term(&self.metered);
        let v2 = base
            .with(
                "usd",
                obj()
                    .with("metered", minor)
                    .with("asset", asset)
                    .with("startup_s", f(self.startup_s))
                    .with("idle_s", f(self.idle_s))
                    .with("rate_source", s(&self.rate_source))
                    .with(
                        "basis",
                        s("the substrate model priced at the measured in-container seconds; reconcile with the provider's usage page"),
                    ),
            )
            .with("operation_id", opt_s(self.operation_id.as_deref()))
            .with("substrate", opt_s(self.substrate.as_deref()))
            .with("region", opt_s(self.region.as_deref()))
            .with("rate_ids", arr(self.rate_ids.iter().map(s).collect()))
            .with("prediction", self.prediction.as_ref().and_then(|p| p.to_term().ok()).unwrap_or(T::Nb))
            .with("energy", self.energy.as_ref().map_or(T::Nb, |e| e.to_term().with("pue", opt_f(self.energy_pue))));
        if self.schema == SCHEMA_V2 {
            return v2;
        }
        let v3 = v2
            .with("labels", arr(self.labels.iter().map(|(k, v)| obj().with("name", s(k)).with("value", s(v))).collect()))
            .with("env", T::Bu(self.env.iter().map(|(k, v)| (k.clone(), s(v))).collect()))
            .with("items", self.items.as_ref().map_or(T::Nb, |x| obj().with("sha256", s(&x.sha256)).with("rows", i(x.rows))));
        // Additive: no `dataset` key at all when there is none, so a record without one hashes exactly as it did before the field.
        match &self.dataset {
            Some(d) => v3.with("dataset", d.to_term()),
            None => v3,
        }
    }

    fn compute_id(&self) -> String {
        hex(&sha256(canonical(&self.body()).as_bytes()))
    }

    /// Fills in `log_sha256` and `id`. Call once the run is finished.
    pub fn seal(mut self, log: &str) -> RunRecord {
        self.log_sha256 = hex(&sha256(log.as_bytes()));
        self.id = self.compute_id();
        self
    }

    pub fn verify(&self) -> bool {
        self.id == self.compute_id()
    }

    pub fn to_term(&self) -> T {
        self.body().with("id", s(&self.id))
    }

    pub fn from_term(t: &T) -> Res<RunRecord> {
        let schema = t.get("schema").and_then(|v| v.as_i64()).ok_or("record: missing 'schema'")?;
        if ![SCHEMA_V1, SCHEMA_V2, SCHEMA_VERSION].contains(&schema) {
            return Err(format!(
                "record: schema {schema} is not readable by this build (reads {SCHEMA_V1}, {SCHEMA_V2} and {SCHEMA_VERSION})"
            ));
        }
        let st = |k: &str| t.get(k).and_then(|v| v.as_str()).map(str::to_string).ok_or(format!("record: missing string '{k}'"));
        let nested = |outer: &str, k: &str| t.get(outer).and_then(|o| o.get(k));
        let metrics = t
            .get("metrics")
            .and_then(|m| m.as_fields())
            .map(|fs| fs.iter().filter_map(|(k, v)| v.as_f64().map(|x| (k.clone(), x))).collect())
            .unwrap_or_default();
        let mut r = RunRecord {
            schema,
            job: st("job")?,
            arm: st("arm")?,
            kind: st("kind")?,
            seed: match t.get("seed") {
                Some(T::Nb) if schema == SCHEMA_VERSION => None,
                Some(v) => Some(v.as_i64().ok_or("record: 'seed' must be an integer (or null in schema 3)")?),
                None => return Err("record: missing 'seed'".into()),
            },
            provider: st("provider")?,
            cloud: st("cloud")?,
            profile: nested("hardware", "profile").and_then(|v| v.as_str()).ok_or("record: missing hardware.profile")?.to_string(),
            gpu: nested("hardware", "gpu").and_then(|v| v.as_str()).map(str::to_string),
            gpu_count: nested("hardware", "count").and_then(|v| v.as_i64()).unwrap_or(1),
            command: t
                .get("command")
                .and_then(|c| c.as_arr())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                .unwrap_or_default(),
            git: git_from_term(t.get("git"), schema)?,
            started_at: st("started_at")?,
            exit_code: t.get("exit_code").and_then(|v| v.as_i64()).ok_or("record: missing 'exit_code'")?,
            in_container_s: nested("seconds", "in_container").and_then(|v| v.as_f64()).ok_or("record: missing seconds.in_container")?,
            client_elapsed_s: nested("seconds", "client_elapsed").and_then(|v| v.as_f64()).unwrap_or(0.0),
            usd_metered: None,
            usd_per_s: nested("usd", "usd_per_s").and_then(|v| v.as_f64()),
            startup_s: nested("usd", "startup_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
            idle_s: nested("usd", "idle_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
            rate_source: nested("usd", "rate_source").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            metrics,
            log_sha256: st("log_sha256")?,
            id: st("id")?,
            operation_id: None,
            substrate: None,
            region: None,
            rate_ids: vec![],
            metered: None,
            prediction: None,
            energy: None,
            energy_pue: None,
            labels: vec![],
            env: vec![],
            items: None,
            dataset: None,
        };
        if schema == SCHEMA_V1 {
            r.usd_metered = nested("usd", "metered").and_then(|v| v.as_f64());
            return Ok(r);
        }
        r.usd_per_s = None;
        let metered = match (nested("usd", "metered").and_then(|v| v.as_str()), nested("usd", "asset").and_then(|v| v.as_str())) {
            (Some(m), Some(a)) => Some(Money { asset: Asset::parse(a)?, amount: Minor::parse_minor_units(m)? }),
            (None, None) => None,
            _ => return Err("record: usd.metered and usd.asset must be given together".into()),
        };
        r.set_metered(metered);
        r.operation_id = t.get("operation_id").and_then(|v| v.as_str()).map(str::to_string);
        r.substrate = t.get("substrate").and_then(|v| v.as_str()).map(str::to_string);
        r.region = t.get("region").and_then(|v| v.as_str()).map(str::to_string);
        r.rate_ids = t
            .get("rate_ids")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        r.prediction = match t.get("prediction") {
            None | Some(T::Nb) => None,
            Some(p) => Some(Prediction::from_term(p)?),
        };
        if let Some(e) = t.get("energy").filter(|e| **e != T::Nb) {
            r.energy = Some(EnergyRecord::from_term(e)?);
            r.energy_pue = e.get("pue").and_then(|v| v.as_f64());
        }
        if schema == SCHEMA_V2 {
            return Ok(r);
        }
        for l in t.get("labels").and_then(|v| v.as_arr()).ok_or("record: missing 'labels'")? {
            let name = l.get("name").and_then(|v| v.as_str()).ok_or("record: label without a string 'name'")?;
            let value = l.get("value").and_then(|v| v.as_str()).ok_or("record: label without a string 'value'")?;
            r.labels.push((name.to_string(), value.to_string()));
        }
        for (k, v) in t.get("env").and_then(|v| v.as_fields()).ok_or("record: missing 'env'")? {
            r.set_env(k, v.as_str().ok_or(format!("record: env '{k}' must be a string"))?);
        }
        r.items = match t.get("items") {
            None => return Err("record: missing 'items'".into()),
            Some(T::Nb) => None,
            Some(x) => Some(ItemsRef {
                sha256: x.get("sha256").and_then(|v| v.as_str()).ok_or("record: items.sha256 missing")?.to_string(),
                rows: x.get("rows").and_then(|v| v.as_i64()).ok_or("record: items.rows missing")?,
            }),
        };
        r.dataset = match t.get("dataset") {
            None => None,
            Some(d) => Some(DatasetProv::from_term(d)?),
        };
        Ok(r)
    }

    pub fn metric(&self, name: &str) -> Option<f64> {
        self.metrics.iter().find(|(k, _)| k == name).map(|(_, v)| *v)
    }

    /// The metered money in minor units. A v1 record's float is converted once, half to even, at USD/6.
    pub fn metered_money(&self) -> Option<Money> {
        self.metered.clone().or_else(|| {
            let u = self.usd_metered?;
            let asset = Asset::usd_micro();
            Some(Money { amount: Minor::from_f64_half_even(u * asset.unit_f64()).ok()?, asset })
        })
    }
}

/// The last `PTYK_METRICS {json}` line wins. Numbers are kept as they are and a JSON boolean is kept as 1 (true) or 0 (false), so a
/// flag such as `merge_exact` reaches the record and the monitor; strings and other values are ignored. Arms print exactly one, at the end.
pub fn parse_metrics(stdout: &str) -> Vec<(String, f64)> {
    let mut found = Vec::new();
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix(METRICS_PREFIX) {
            if let Ok(t) = parse_json(rest) {
                if let Some(fields) = t.as_fields() {
                    found = fields
                        .iter()
                        .filter_map(|(k, v)| match v {
                            T::B(Atom::Num(_)) => v.as_f64().map(|x| (k.clone(), x)),
                            T::B(Atom::Bool(b)) => Some((k.clone(), if *b { 1.0 } else { 0.0 })),
                            _ => None,
                        })
                        .collect();
                }
            }
        }
    }
    found
}

/// `seed 3`, or `no seed`: how a report names a run's seed.
pub fn seed_label(seed: Option<i64>) -> String {
    seed.map_or("no seed".to_string(), |n| format!("seed {n}"))
}

/// `ARM.seedN.ID12`, or `ARM.noseed.ID12` for a record without a seed: the stem of every file that belongs to a record.
pub fn file_stem(rec: &RunRecord) -> String {
    let seed = rec.seed.map_or("noseed".to_string(), |n| format!("seed{n}"));
    format!("{}.{seed}.{}", rec.arm, &rec.id[..12])
}

/// The name of a record's per-item table, beside its `.json`.
pub fn items_file_name(rec: &RunRecord) -> String {
    format!("{}.items.jsonl", file_stem(rec))
}

/// One canonical JSON object per line, each ending in a newline: the bytes [`RunRecord::set_items`] digests.
pub fn items_jsonl(rows: &[T]) -> String {
    rows.iter().map(|r| format!("{}\n", canonical(r))).collect()
}

pub fn write_record(dir: &Path, rec: &RunRecord, log: &str) -> Res<PathBuf> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let stem = file_stem(rec);
    let json = dir.join(format!("{stem}.json"));
    std::fs::write(&json, format!("{}\n", canonical(&rec.to_term()))).map_err(|e| format!("{}: {e}", json.display()))?;
    std::fs::write(dir.join(format!("{stem}.log")), log).map_err(|e| e.to_string())?;
    Ok(json)
}

/// Writes the per-item table beside a sealed record. Refuses a table whose digest is not the one the record sealed.
pub fn write_items(dir: &Path, rec: &RunRecord, jsonl: &str) -> Res<PathBuf> {
    let want = rec.items.as_ref().ok_or("record has no items table (call set_items before seal)")?;
    if hex(&sha256(jsonl.as_bytes())) != want.sha256 {
        return Err("items table does not match the digest sealed in the record".into());
    }
    let path = dir.join(items_file_name(rec));
    std::fs::write(&path, jsonl).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// Checks a record's items table on disk against the digest and row count sealed in the record. A record without a
/// table passes; a record whose table is missing, edited or the wrong length does not.
pub fn verify_items(dir: &Path, rec: &RunRecord) -> Res<()> {
    let Some(want) = &rec.items else { return Ok(()) };
    let path = dir.join(items_file_name(rec));
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: items table unreadable: {e}", path.display()))?;
    if hex(&sha256(&bytes)) != want.sha256 {
        return Err(format!("{}: items table does not match the digest in the record; edited after writing?", path.display()));
    }
    let rows = bytes.split(|c| *c == b'\n').filter(|l| !l.iter().all(u8::is_ascii_whitespace)).count() as i64;
    if rows != want.rows {
        return Err(format!("{}: items table has {rows} rows, the record says {}", path.display(), want.rows));
    }
    Ok(())
}

/// Writes the prediction BEFORE the arm starts, beside where its record will go. The extension is `.pred`, not `.json`,
/// so [`load_records`] never mistakes it for a record. The record later embeds the same estimate under the same digest.
pub fn write_prediction(dir: &Path, arm: &str, seed: i64, operation_id: &str, p: &Prediction) -> Res<PathBuf> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(format!("{arm}.seed{seed}.{}.pred", &p.digest()?[..12]));
    let body = obj().with("arm", s(arm)).with("seed", i(seed)).with("operation_id", s(operation_id)).with("prediction", p.to_term()?);
    std::fs::write(&path, format!("{}\n", canonical(&body))).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// `(arm, seed, digest)` of every `.pred` file in a directory, so a report can say whether a record's prediction also
/// exists as a file written before the run.
pub fn load_prediction_digests(dir: &Path) -> Res<Vec<(String, i64, String)>> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Ok(vec![]) };
    let mut out = Vec::new();
    for e in rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "pred")) {
        let text = std::fs::read_to_string(&e).map_err(|x| format!("{}: {x}", e.display()))?;
        let t = parse_json(&text).map_err(|x| format!("{}: {x}", e.display()))?;
        let p = Prediction::from_term(t.get("prediction").ok_or(format!("{}: no prediction", e.display()))?)
            .map_err(|x| format!("{}: {x}", e.display()))?;
        out.push((
            t.get("arm").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            t.get("seed").and_then(|v| v.as_i64()).unwrap_or(0),
            p.digest()?,
        ));
    }
    out.sort();
    Ok(out)
}

// ---- environment capture ----------------------------------------------------------------------------

/// Largest input file `capture_env` will digest. Larger files are listed as skipped, never silently left out.
pub const INPUT_HASH_CAP_BYTES: u64 = 256 * 1024 * 1024;

/// `(model name of the first processor, number of processors)` from the text of /proc/cpuinfo.
pub fn parse_cpuinfo(text: &str) -> (Option<String>, usize) {
    let model = text.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        (k.trim() == "model name").then(|| v.trim().to_string())
    });
    (model, text.lines().filter(|l| l.split_once(':').is_some_and(|(k, _)| k.trim() == "processor")).count())
}

/// `MemTotal` in kB from the text of /proc/meminfo.
pub fn parse_meminfo_kb(text: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        (k.trim() == "MemTotal").then(|| v.trim().trim_end_matches("kB").trim().parse().ok()).flatten()
    })
}

/// What the machine and the invocation looked like, as sorted string pairs for [`RunRecord::env`]: cpu model and
/// core count, RAM, kernel, `rustc --version` when rustc is on the PATH, this harness's version, and the sha256 of
/// every argument after the program name that names an existing regular file of at most [`INPUT_HASH_CAP_BYTES`]
/// (`input.sha256:<arg>`; a larger file reads `skipped:<bytes> bytes`). Missing sources are omitted, not guessed.
/// Arguments that are output paths from an earlier run will be hashed too: the digest is of the file as it was before
/// this run, which is what an input digest means, and for an output path it is just noise.
pub fn capture_env(argv: &[String]) -> Vec<(String, String)> {
    let mut r = RunRecord::current("", "", "", None);
    let read = |p: &str| std::fs::read_to_string(p).ok();
    if let Some(txt) = read("/proc/cpuinfo") {
        let (model, cores) = parse_cpuinfo(&txt);
        if let Some(m) = model {
            r.set_env("cpu.model", m);
        }
        if cores > 0 {
            r.set_env("cpu.cores", cores.to_string());
        }
    }
    if let Some(kb) = read("/proc/meminfo").and_then(|t| parse_meminfo_kb(&t)) {
        r.set_env("mem.total_kb", kb.to_string());
    }
    if let Some(k) = read("/proc/sys/kernel/osrelease") {
        r.set_env("kernel", k.trim());
    }
    if let Ok(o) = Command::new("rustc").arg("--version").output() {
        if o.status.success() {
            r.set_env("rustc", String::from_utf8_lossy(&o.stdout).trim());
        }
    }
    r.set_env("harness.version", env!("CARGO_PKG_VERSION"));
    for a in argv.iter().skip(1) {
        let p = Path::new(a);
        let Ok(md) = std::fs::metadata(p) else { continue };
        if !md.is_file() {
            continue;
        }
        let v = if md.len() > INPUT_HASH_CAP_BYTES {
            format!("skipped:{} bytes", md.len())
        } else {
            match std::fs::read(p) {
                Ok(bytes) => hex(&sha256(&bytes)),
                Err(_) => continue,
            }
        };
        r.set_env(&format!("input.sha256:{a}"), v);
    }
    r.env
}

pub fn load_records(dir: &Path) -> Res<Vec<RunRecord>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    let mut out = Vec::new();
    for p in paths {
        let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let rec = RunRecord::from_term(&parse_json(&text).map_err(|e| format!("{}: {e}", p.display()))?)
            .map_err(|e| format!("{}: {e}", p.display()))?;
        if !rec.verify() {
            return Err(format!("{}: id does not match the content; edited after writing?", p.display()));
        }
        verify_items(dir, &rec)?;
        out.push(rec);
    }
    Ok(out)
}

pub fn git_info(dir: &Path) -> (Option<String>, Option<bool>) {
    let run = |args: &[&str]| -> Option<String> {
        let o = Command::new("git").arg("-C").arg(dir).args(args).output().ok()?;
        o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    (run(&["rev-parse", "HEAD"]), run(&["status", "--porcelain"]).map(|s| !s.is_empty()))
}

/// RFC 3339 UTC with microseconds, from the system clock. Civil-from-days is Howard Hinnant's algorithm.
pub fn rfc3339_micros(t: SystemTime) -> String {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let (secs, micros) = (d.as_secs() as i64, d.subsec_micros());
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{micros:06}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::term::parse_json;
    use cost_estimate::{Declared, Estimator, Query};

    /// A schema-2 record. `usd` is in whole dollars and becomes integer micro-USD.
    pub fn sample(arm: &str, kind: &str, seed: i64, secs: f64, usd: Option<f64>, bpb: f64) -> RunRecord {
        let mut r = RunRecord::v2("j", arm, kind, seed);
        r.provider = "local".into();
        r.cloud = "local".into();
        r.profile = "cpu".into();
        r.command = vec!["./x".into(), "--seed".into(), seed.to_string()];
        r.git = vec![GitRef { repo: ".".into(), sha: Some("abc".into()), dirty: Some(false) }];
        r.started_at = "2026-10-23T00:00:00.000000Z".into();
        r.in_container_s = secs;
        r.client_elapsed_s = secs;
        r.rate_source = "test".into();
        r.metrics = vec![("bits_per_byte".into(), bpb)];
        r.operation_id = Some(operation_id("j", arm, seed, Some("abc")));
        r.set_metered(usd.map(|u| Money { amount: Minor::from_f64_half_even(u * 1e6).unwrap(), asset: Asset::usd_micro() }));
        r.seal("log")
    }

    fn est(secs: f64) -> Estimate {
        Declared.estimate(&Query { est_seconds: Some(secs), ..Query::default() }).unwrap()
    }

    /// The exact bytes the schema-1 build wrote for `sample("fold-a", "fold", 3, 12.5, Some(0.0125), 2.25)`.
    pub const V1_FIXTURE: &str = r#"{"arm":"fold-a","cloud":"local","command":["./x","--seed","3"],"exit_code":0,"git":{"dirty":false,"sha":"abc"},"hardware":{"count":1,"gpu":null,"profile":"cpu"},"id":"dbfe0b573d08f7e3be1c145153353827d18875958b36f91f1c067a9a655467db","job":"j","kind":"fold","log_sha256":"836ff184e7b41b1e13cb5fd89fa1de98dbbab99e9d2918913ff43b86a5c7c213","metrics":{"bits_per_byte":2.25},"provider":"local","schema":1,"seconds":{"client_elapsed":12.5,"in_container":12.5},"seed":3,"started_at":"2026-10-23T00:00:00.000000Z","usd":{"basis":"in_container_seconds + startup + idle; reconcile with the provider's usage page","idle_s":0,"metered":0.0125,"rate_source":"test","startup_s":0,"usd_per_s":0.001}}"#;

    #[test]
    fn a_schema_1_record_still_loads_verifies_and_converts_its_dollars() {
        let r = RunRecord::from_term(&parse_json(V1_FIXTURE).unwrap()).unwrap();
        assert_eq!(r.schema, 1);
        assert!(r.verify(), "a v1 id is the hash of exactly the v1 body");
        assert_eq!(r.usd_metered, Some(0.0125));
        assert!(r.prediction.is_none() && r.metered.is_none() && r.operation_id.is_none());
        let m = r.metered_money().unwrap();
        assert_eq!((m.amount.minor(), m.asset.label()), (12_500, "USD/6".to_string()));
        // Re-encoding gives the same bytes, so the file is untouched by a load.
        assert_eq!(canonical(&r.to_term()), V1_FIXTURE);
    }

    #[test]
    fn id_is_stable_and_detects_edits() {
        let r = sample("a", "fold", 0, 1.5, Some(0.01), 2.2);
        assert!(r.verify());
        assert_eq!(r.id.len(), 64);
        let mut edited = r.clone();
        edited.metered = Some(Money { amount: Minor::new(1), asset: Asset::usd_micro() });
        assert!(!edited.verify(), "editing the money must break the id");
        assert_eq!(r.id, sample("a", "fold", 0, 1.5, Some(0.01), 2.2).id);
    }

    #[test]
    fn round_trips_through_json_with_a_prediction_and_energy() {
        let mut r = sample("a", "fold", 3, 1.5, Some(0.01), 2.25);
        r.prediction = Some(Prediction { estimate: est(100.0), frozen_at: "2026-10-23T00:00:00.000000Z".into() });
        r.energy = Some(EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 1.5, 120.0).unwrap());
        r.energy_pue = Some(1.5);
        r.substrate = Some("rental".into());
        r.rate_ids = vec!["verda/2026-10-10/H100".into()];
        let r = r.seal("log");
        let t = parse_json(&canonical(&r.to_term())).unwrap();
        let back = RunRecord::from_term(&t).unwrap();
        assert_eq!(back, r);
        assert!(back.verify());
        assert_eq!(back.metered.as_ref().map(|m| m.amount.minor()), Some(10_000));
    }

    #[test]
    fn the_frozen_prediction_is_inside_the_sealed_body() {
        let mut r = sample("a", "fold", 0, 1.5, Some(0.01), 2.2);
        let plain_id = r.id.clone();
        r.prediction = Some(Prediction { estimate: est(100.0), frozen_at: "2026-10-23T00:00:00.000000Z".into() });
        let with = r.clone().seal("log");
        assert_ne!(with.id, plain_id, "adding a prediction changes the id");
        // Rewriting the predicted figure after the fact breaks the record's id ...
        let mut cooked = with.clone();
        cooked.prediction = Some(Prediction { estimate: est(101.0), frozen_at: "2026-10-23T00:00:00.000000Z".into() });
        assert!(!cooked.verify());
        // ... and a file whose stored digest does not match its estimate does not load.
        let text = canonical(&with.to_term());
        let digest = with.prediction.as_ref().unwrap().digest().unwrap();
        let forged = text.replace(&digest, &"0".repeat(64));
        assert!(RunRecord::from_term(&parse_json(&forged).unwrap()).unwrap_err().contains("digest does not match"));
    }

    #[test]
    fn operation_ids_are_stable_across_retries_and_distinguish_the_operation() {
        let a = operation_id("j", "arm", 1, Some("abc"));
        assert_eq!(a, operation_id("j", "arm", 1, Some("abc")));
        assert_ne!(a, operation_id("j", "arm", 2, Some("abc")));
        assert_ne!(a, operation_id("j", "other", 1, Some("abc")));
        assert_ne!(a, operation_id("j", "arm", 1, Some("abd")));
        assert_ne!(a, operation_id("k", "arm", 1, Some("abc")));
    }

    #[test]
    fn unknown_schemas_are_refused() {
        let t = parse_json(&V1_FIXTURE.replace("\"schema\":1", "\"schema\":4")).unwrap();
        assert!(RunRecord::from_term(&t).unwrap_err().contains("schema 4"));
    }

    #[test]
    fn metrics_line_last_wins_and_ignores_non_numbers() {
        let out = "noise\nPTYK_METRICS {\"x\": 1}\nmore\nPTYK_METRICS {\"bits_per_byte\": 2.2, \"model\": \"q\", \"n\": 7}\n";
        let m = parse_metrics(out);
        assert_eq!(m, vec![("bits_per_byte".to_string(), 2.2), ("n".to_string(), 7.0)]);
        let b = parse_metrics("PTYK_METRICS {\"merge_exact\": true, \"frozen\": false, \"model\": \"q\"}");
        assert_eq!(b, vec![("merge_exact".to_string(), 1.0), ("frozen".to_string(), 0.0)]);
        assert!(parse_metrics("nothing here").is_empty());
        assert!(parse_metrics("PTYK_METRICS not json").is_empty());
    }

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("webtrain-harness-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn write_then_load_and_reject_tampering() {
        let dir = scratch("rec");
        let r = sample("a", "fold", 0, 1.0, Some(0.5), 2.0);
        let p = write_record(&dir, &r, "log").unwrap();
        assert_eq!(load_records(&dir).unwrap(), vec![r.clone()]);
        let text = std::fs::read_to_string(&p).unwrap().replace("\"metered\":\"500000\"", "\"metered\":\"0\"");
        std::fs::write(&p, text).unwrap();
        assert!(load_records(&dir).unwrap_err().contains("id does not match"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prediction_files_are_written_before_and_never_loaded_as_records() {
        let dir = scratch("pred");
        let p = Prediction { estimate: est(100.0), frozen_at: "2026-10-23T00:00:00.000000Z".into() };
        let path = write_prediction(&dir, "a", 4, "op", &p).unwrap();
        assert!(path.extension().is_some_and(|x| x == "pred"));
        assert!(load_records(&dir).unwrap().is_empty(), "a .pred file is not a record");
        assert_eq!(load_prediction_digests(&dir).unwrap(), vec![("a".to_string(), 4, p.digest().unwrap())]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rfc3339_known_instants() {
        let t = UNIX_EPOCH + std::time::Duration::new(1_000_000_000, 123_456_000);
        assert_eq!(rfc3339_micros(t), "2001-09-09T01:46:40.123456Z");
        assert_eq!(rfc3339_micros(UNIX_EPOCH), "1970-01-01T00:00:00.000000Z");
        let leap = UNIX_EPOCH + std::time::Duration::from_secs(951_782_400); // 2000-02-29
        assert_eq!(rfc3339_micros(leap), "2000-02-29T00:00:00.000000Z");
    }

    /// The exact bytes the schema-2 build wrote for `sample("fold-a", "fold", 3, 12.5, Some(0.0125), 2.25)` with region "eu".
    pub const V2_FIXTURE: &str = r#"{"arm":"fold-a","cloud":"local","command":["./x","--seed","3"],"energy":null,"exit_code":0,"git":{"dirty":false,"sha":"abc"},"hardware":{"count":1,"gpu":null,"profile":"cpu"},"id":"769669930b45d98fb3daf76c1af3a57aa7fbae0b35bbb1db7e1a0ae4d5add4bd","job":"j","kind":"fold","log_sha256":"836ff184e7b41b1e13cb5fd89fa1de98dbbab99e9d2918913ff43b86a5c7c213","metrics":{"bits_per_byte":2.25},"operation_id":"ead6e8606716f152fa2aa74cfc31e8b50c495a6e6563e9fa7df31695330121df","prediction":null,"provider":"local","rate_ids":[],"region":"eu","schema":2,"seconds":{"client_elapsed":12.5,"in_container":12.5},"seed":3,"started_at":"2026-10-23T00:00:00.000000Z","substrate":null,"usd":{"asset":"USD/6","basis":"the substrate model priced at the measured in-container seconds; reconcile with the provider's usage page","idle_s":0,"metered":"12500","rate_source":"test","startup_s":0}}"#;

    #[test]
    fn a_schema_2_record_still_loads_verifies_and_reencodes_byte_for_byte() {
        let r = RunRecord::from_term(&parse_json(V2_FIXTURE).unwrap()).unwrap();
        assert_eq!(r.schema, 2);
        assert!(r.verify(), "a v2 id is the hash of exactly the v2 body");
        assert_eq!(r.seed, Some(3));
        assert_eq!(r.git, vec![GitRef { repo: ".".into(), sha: Some("abc".into()), dirty: Some(false) }]);
        assert_eq!((r.git_sha(), r.git_dirty()), (Some("abc"), Some(false)));
        assert!(r.labels.is_empty() && r.env.is_empty() && r.items.is_none());
        assert_eq!(r.metered.as_ref().map(|m| m.amount.minor()), Some(12_500));
        assert_eq!(canonical(&r.to_term()), V2_FIXTURE);
    }

    #[test]
    fn v1_and_v2_records_load_into_the_current_struct_and_resealing_them_as_v3_changes_the_id() {
        for fixture in [V1_FIXTURE, V2_FIXTURE] {
            let old = RunRecord::from_term(&parse_json(fixture).unwrap()).unwrap();
            assert!(old.verify());
            let up = old.clone().upgraded();
            assert_ne!(up.id, old.id, "the content id covers the body, so a schema bump changes it");
            assert!(up.verify());
            let back = RunRecord::from_term(&parse_json(&canonical(&up.to_term())).unwrap()).unwrap();
            assert_eq!(back, up);
            assert_eq!(back.seed, Some(3));
            assert_eq!(back.git_sha(), Some("abc"));
            assert_eq!(back.metered_money().map(|m| m.amount.minor()), Some(12_500), "the dollars survive the upgrade");
        }
    }

    #[test]
    fn a_schema_3_record_with_labels_env_git_list_items_and_no_seed_round_trips() {
        let mut r = RunRecord::current("j", "fold", "fold", None);
        r.started_at = "2026-10-23T00:00:00.000000Z".into();
        r.git = vec![
            GitRef { repo: ".".into(), sha: Some("aaa".into()), dirty: Some(false) },
            GitRef { repo: "fold-lib".into(), sha: Some("bbb".into()), dirty: Some(true) },
        ];
        r.labels =
            vec![("verdict".into(), "pass".into()), ("grade".into(), "B+".into()), ("signal".into(), "weak \"quoted\" \u{e9}".into())];
        r.set_env("rustc", "rustc 1.90.0");
        r.set_env("cpu.model", "Test CPU");
        r.set_env("cpu.model", "Test CPU 2");
        r.set_items("{\"i\":0,\"ok\":true}\n{\"i\":1,\"ok\":false}\n").unwrap();
        let r = r.seal("log");
        assert_eq!(r.env, vec![("cpu.model".to_string(), "Test CPU 2".to_string()), ("rustc".to_string(), "rustc 1.90.0".to_string())]);
        assert_eq!(r.items.as_ref().map(|x| x.rows), Some(2));
        assert_eq!((r.git_sha(), r.git_dirty()), (Some("aaa"), Some(true)));
        let text = canonical(&r.to_term());
        assert!(text.contains("\"seed\":null") && text.contains("\"labels\":[{\"name\":\"verdict\",\"value\":\"pass\"}"));
        let back = RunRecord::from_term(&parse_json(&text).unwrap()).unwrap();
        assert_eq!(back, r);
        assert!(back.verify());
        assert_eq!(back.label("grade"), Some("B+"));
        assert!(file_stem(&r).starts_with("fold.noseed."));
        // Label order is part of the sealed body.
        let mut swapped = r.clone();
        swapped.labels.swap(0, 1);
        assert!(!swapped.verify());
    }

    #[test]
    fn canonical_json_of_a_v3_record_is_stable() {
        let mut r = RunRecord::current("j", "a", "fold", Some(1));
        r.started_at = "2026-10-23T00:00:00.000000Z".into();
        r.git = vec![GitRef { repo: ".".into(), sha: Some("abc".into()), dirty: Some(false) }];
        r.labels = vec![("verdict".into(), "pass".into())];
        r.set_env("kernel", "6.1");
        r.set_items("{\"i\":0}\n").unwrap();
        let r = r.seal("log");
        let again = r.clone().seal("log");
        assert_eq!(canonical(&r.to_term()), canonical(&again.to_term()));
        assert_eq!(canonical(&r.to_term()), V3_GOLDEN, "the v3 wire form changed: bump the schema instead of editing this");
    }

    const V3_GOLDEN: &str = r#"{"arm":"a","cloud":"","command":[],"energy":null,"env":{"kernel":"6.1"},"exit_code":0,"git":[{"dirty":false,"repo":".","sha":"abc"}],"hardware":{"count":1,"gpu":null,"profile":""},"id":"c4e11e4984a49574d5596d8b998fb6525f71366cec800926149104d774f90891","items":{"rows":1,"sha256":"84e565a30726aafc1dedb7a71488b988eec00a76c4a8c5d2da88f9ceacf6875b"},"job":"j","kind":"fold","labels":[{"name":"verdict","value":"pass"}],"log_sha256":"836ff184e7b41b1e13cb5fd89fa1de98dbbab99e9d2918913ff43b86a5c7c213","metrics":{},"operation_id":null,"prediction":null,"provider":"","rate_ids":[],"region":null,"schema":3,"seconds":{"client_elapsed":0,"in_container":0},"seed":1,"started_at":"2026-10-23T00:00:00.000000Z","substrate":null,"usd":{"asset":null,"basis":"the substrate model priced at the measured in-container seconds; reconcile with the provider's usage page","idle_s":0,"metered":null,"rate_source":"","startup_s":0}}"#;

    fn prov() -> DatasetProv {
        DatasetProv {
            id: "hf:gvlassis/ClimbMix".into(),
            revision: "15905979e830dc1a9dc91ce2587a9c2b8fa62424".into(),
            source: Some("huggingface".into()),
            licence: Some(("odc-by".into(), "open".into())),
            access: Some("gated=false auth_required=false".into()),
            files_sha256: Some("a".repeat(64)),
            sources_sha256: Some("b".repeat(64)),
            retrieved_at: Some("2026-10-28T12:00:00.000000Z".into()),
        }
    }

    #[test]
    fn a_schema_3_record_written_before_the_dataset_field_keeps_its_id_and_bytes() {
        // V3_GOLDEN is the wire form of a schema-3 record from before `dataset` existed: it must still load, verify against the
        // id it carries, and re-encode to the same bytes, with no `dataset` key invented.
        let old = RunRecord::from_term(&parse_json(V3_GOLDEN).unwrap()).unwrap();
        assert!(old.dataset.is_none() && old.verify(), "an additive field must not move an existing id");
        assert_eq!(old.id, "c4e11e4984a49574d5596d8b998fb6525f71366cec800926149104d774f90891");
        assert_eq!(canonical(&old.to_term()), V3_GOLDEN);
        assert!(!V3_GOLDEN.contains("\"dataset\""));
        // The same facts with a dataset are a different record, and the field is covered by the id.
        let mut with = old.clone();
        with.dataset = Some(prov());
        let with = with.seal("log");
        assert_ne!(with.id, old.id);
        assert!(with.verify());
        let text = canonical(&with.to_term());
        assert!(text.contains("\"dataset\":{\"access\":\"gated=false auth_required=false\",\"files_sha256\":"));
        let back = RunRecord::from_term(&parse_json(&text).unwrap()).unwrap();
        assert_eq!(back, with);
        assert!(back.verify());
        let mut moved = with.clone();
        moved.dataset.as_mut().unwrap().revision = "c".repeat(40);
        assert!(!moved.verify(), "editing the revision after the run breaks the id");
        // A `dataset: null` that was not sealed is refused as an edit, and so is an unknown key inside the block.
        assert!(load_dataset_edit(&old, "\"dataset\":null,").is_err());
        assert!(RunRecord::from_term(&parse_json(&text.replace("\"access\"", "\"acess\"")).unwrap()).unwrap_err().contains("unknown key"));
        // Schemas 1 and 2 never carried it, whatever the struct holds.
        for fixture in [V1_FIXTURE, V2_FIXTURE] {
            let mut r = RunRecord::from_term(&parse_json(fixture).unwrap()).unwrap();
            r.dataset = Some(prov());
            assert!(r.verify() && canonical(&r.to_term()) == fixture, "a legacy body is re-encoded exactly as written");
        }
    }

    fn load_dataset_edit(r: &RunRecord, extra: &str) -> Res<bool> {
        let text = canonical(&r.to_term()).replacen('{', &format!("{{{extra}"), 1);
        let rec = RunRecord::from_term(&parse_json(&text)?)?;
        if rec.verify() {
            Ok(true)
        } else {
            Err("id does not match the content".into())
        }
    }

    #[test]
    fn the_items_table_is_sealed_written_beside_the_record_and_tamper_checked() {
        let dir = scratch("items");
        let mut r = sample("a", "fold", 0, 1.0, Some(0.5), 2.0);
        let rows = items_jsonl(&[obj().with("i", i(0)).with("grade", s("A")), obj().with("i", i(1)).with("grade", s("C"))]);
        r.set_items(&rows).unwrap();
        let r = r.seal("log");
        assert_eq!(write_items(&dir, &r, "other\n").unwrap_err(), "items table does not match the digest sealed in the record");
        write_record(&dir, &r, "log").unwrap();
        let table = write_items(&dir, &r, &rows).unwrap();
        assert!(table.file_name().unwrap().to_string_lossy().ends_with(".items.jsonl"));
        assert!(table.file_name().unwrap().to_string_lossy().contains(&r.id[..12]), "keyed by the record id");
        assert_eq!(load_records(&dir).unwrap(), vec![r.clone()], "an items file is not a record");
        // Edit one grade: the record id is untouched, the table no longer matches the digest in it.
        std::fs::write(&table, rows.replace("\"C\"", "\"A\"")).unwrap();
        assert!(load_records(&dir).unwrap_err().contains("items table does not match the digest"));
        // Remove it: also refused.
        std::fs::remove_file(&table).unwrap();
        assert!(load_records(&dir).unwrap_err().contains("items table unreadable"));
        // A table with a row appended and the digest recomputed would need a new record id: the record's row count says no.
        let mut longer = r.clone();
        longer.set_items(&format!("{rows}{{\"i\":2}}\n")).unwrap();
        assert!(!longer.verify(), "changing the items digest changes the body, so the old id fails");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn env_parsers_read_proc_text() {
        let cpu = "processor\t: 0\nmodel name\t: Fancy CPU @ 3GHz\n\nprocessor\t: 1\nmodel name\t: Fancy CPU @ 3GHz\n";
        assert_eq!(parse_cpuinfo(cpu), (Some("Fancy CPU @ 3GHz".to_string()), 2));
        assert_eq!(parse_cpuinfo(""), (None, 0));
        assert_eq!(parse_meminfo_kb("MemFree: 5 kB\nMemTotal:       16384 kB\n"), Some(16384));
        assert_eq!(parse_meminfo_kb("nothing"), None);
    }

    #[test]
    fn capture_env_hashes_existing_input_files_and_skips_the_program_and_missing_paths() {
        let dir = scratch("env");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("in.txt");
        std::fs::write(&file, "abc").unwrap();
        let argv =
            vec![file.to_string_lossy().to_string(), file.to_string_lossy().to_string(), "/no/such/file".to_string(), "--flag".to_string()];
        let env = capture_env(&argv);
        let key = format!("input.sha256:{}", file.display());
        assert_eq!(
            env.iter().filter(|(k, _)| k.starts_with("input.sha256:")).count(),
            1,
            "argv[0] is not an input; missing paths are omitted"
        );
        assert_eq!(
            env.iter().find(|(k, _)| *k == key).map(|(_, v)| v.as_str()),
            Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        );
        assert!(env.iter().any(|(k, _)| k == "harness.version"));
        assert!(env.windows(2).all(|w| w[0].0 < w[1].0), "sorted");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
