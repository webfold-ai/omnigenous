//! Result records: one JSON file per run, content-addressed.
//!
//! A run is identified by the git commit of the harness (Higgsfield's rule), the arm, the seed and the
//! hardware. The record id is the sha256 of the canonical JSON of the record body, so a record cannot be edited
//! without changing its id, and [`load_records`] refuses one whose id no longer matches.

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
    /// 1 (legacy) or 2 (this build writes 2).
    pub schema: i64,
    pub job: String,
    pub arm: String,
    pub kind: String,
    pub seed: i64,
    pub provider: String,
    pub cloud: String,
    pub profile: String,
    pub gpu: Option<String>,
    pub gpu_count: i64,
    pub command: Vec<String>,
    pub git_sha: Option<String>,
    pub git_dirty: Option<bool>,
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
}

fn money_term(m: &Option<Money>) -> (T, T) {
    match m {
        None => (T::Nb, T::Nb),
        Some(m) => (s(m.amount.minor().to_string()), s(m.asset.label())),
    }
}

impl RunRecord {
    /// A schema-2 record with every v2 field empty. Fill what is known, then [`RunRecord::seal`].
    pub fn v2(job: &str, arm: &str, kind: &str, seed: i64) -> RunRecord {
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
            git_sha: None,
            git_dirty: None,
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
        }
    }

    /// Sets the authoritative minor-unit figure and the display float derived from it.
    pub fn set_metered(&mut self, m: Option<Money>) {
        self.usd_metered = m.as_ref().map(|m| m.amount.to_f64_lossy() / m.asset.unit_f64());
        self.metered = m;
    }

    fn body(&self) -> T {
        let hardware = obj().with("profile", s(&self.profile)).with("gpu", opt_s(self.gpu.as_deref())).with("count", i(self.gpu_count));
        let base = obj()
            .with("schema", i(self.schema))
            .with("job", s(&self.job))
            .with("arm", s(&self.arm))
            .with("kind", s(&self.kind))
            .with("seed", i(self.seed))
            .with("provider", s(&self.provider))
            .with("cloud", s(&self.cloud))
            .with("hardware", hardware)
            .with("command", arr(self.command.iter().map(s).collect()))
            .with("git", obj().with("sha", opt_s(self.git_sha.as_deref())).with("dirty", self.git_dirty.map_or(T::Nb, b)))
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
        base.with(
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
        .with("energy", self.energy.as_ref().map_or(T::Nb, |e| e.to_term().with("pue", opt_f(self.energy_pue))))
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
        if schema != SCHEMA_V1 && schema != SCHEMA_VERSION {
            return Err(format!("record: schema {schema} is not readable by this build (reads {SCHEMA_V1} and {SCHEMA_VERSION})"));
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
            seed: t.get("seed").and_then(|v| v.as_i64()).ok_or("record: missing 'seed'")?,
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
            git_sha: nested("git", "sha").and_then(|v| v.as_str()).map(str::to_string),
            git_dirty: nested("git", "dirty").and_then(|v| v.as_bool()),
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

/// The last `PTYK_METRICS {json}` line wins; non-numeric values are ignored. Arms print exactly one, at the end.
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
                            _ => None,
                        })
                        .collect();
                }
            }
        }
    }
    found
}

/// The prefix of the energy line an arm (or `energy-bracket`) prints next to `PTYK_METRICS`. The same string as
/// `energy_meter::record::ENERGY_LINE_PREFIX`; a test checks the two agree.
pub const ENERGY_PREFIX: &str = "PTYK_ENERGY ";

/// What a `PTYK_ENERGY {json}` line said, validated.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedEnergy {
    pub record: EnergyRecord,
    /// `exclusive_device` or `shared_unattributed` (a shared device's energy is the device's, not the job's), as printed.
    pub attribution: Option<String>,
    /// Why this reading is weaker than a clean meter reading, in words. Empty for a clean one.
    pub caveats: Vec<String>,
}

/// The method labels a meter can honestly print (`energy_meter::device::Method`, `docs/research/zeus.md` 6.3), plus
/// `model` (a value no meter produced) and `none`. Combinations are `+`-joined. Anything else is refused, so an arm
/// cannot make a reading "measured" by inventing a method name; `fake_device`, the meter crate's test double,
/// is not in the list for the same reason.
const METHODS: [&str; 8] =
    ["nvml_total_energy", "nvml_power_integral", "amdsmi_energy", "amdsmi_power_integral", "rapl_energy_uj", "ipmi_dcmi", "model", "none"];

/// The last `PTYK_ENERGY {json}` line of an arm's stdout as an [`EnergyRecord`], or `Ok(None)` when there is none.
///
/// Honesty rules: `method` and `coverage` are carried exactly as printed and never upgraded; a `model` or `none` record
/// is kept (so the report can say the arm printed one) but [`EnergyRecord::is_measured`] is false for it, so no pricing,
/// usage event or calibration counts it as measured; a measured method with an empty `coverage`, a negative or
/// non-finite joule figure, or an unknown method is an error, not a reading. A shared-device attribution is a caveat.
pub fn parse_energy(stdout: &str) -> Res<Option<ParsedEnergy>> {
    let Some(rest) = stdout.lines().rev().find_map(|l| l.strip_prefix(ENERGY_PREFIX)) else { return Ok(None) };
    let t = parse_json(rest).map_err(|e| format!("PTYK_ENERGY line is not JSON: {e}"))?;
    let method = t.get("method").and_then(|v| v.as_str()).ok_or("PTYK_ENERGY: missing string 'method'")?;
    if method.is_empty() || !method.split('+').all(|m| METHODS.contains(&m)) {
        return Err(format!("PTYK_ENERGY: method '{method}' is not a known meter ({METHODS:?}, joined with '+')"));
    }
    let coverage: Vec<String> = t
        .get("coverage")
        .and_then(|v| v.as_arr())
        .ok_or("PTYK_ENERGY: missing list 'coverage'")?
        .iter()
        .map(|x| x.as_str().map(str::to_string).ok_or("PTYK_ENERGY: coverage items must be strings"))
        .collect::<Result<_, _>>()?;
    let wall_s = t.get("window").and_then(|w| w.get("wall_s")).and_then(|v| v.as_f64()).ok_or("PTYK_ENERGY: missing window.wall_s")?;
    let joules = t.get("total_joules").and_then(|v| v.as_f64()).ok_or("PTYK_ENERGY: missing total_joules")?;
    let record = EnergyRecord::new(method, coverage, wall_s, joules).map_err(|e| format!("PTYK_ENERGY: {e}"))?;
    let mut caveats = Vec::new();
    if record.is_measured() && record.coverage.is_empty() {
        return Err("PTYK_ENERGY: a measured reading must say what it covered (coverage is empty)".into());
    }
    if !record.is_measured() {
        caveats.push(format!("method '{method}' is not a meter reading: it does not count as measured energy"));
    }
    let attribution = t.get("attribution").and_then(|v| v.as_str()).map(str::to_string);
    if attribution.as_deref() == Some("shared_unattributed") {
        caveats.push("a measured device is shared: the figure is the device's energy, not this job's alone".into());
    }
    if let Some(notes) = t.get("notes").and_then(|v| v.as_arr()) {
        caveats.extend(notes.iter().filter_map(|n| n.as_str()).map(|n| format!("meter note: {n}")));
    }
    Ok(Some(ParsedEnergy { record, attribution, caveats }))
}

pub fn write_record(dir: &Path, rec: &RunRecord, log: &str) -> Res<PathBuf> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let stem = format!("{}.seed{}.{}", rec.arm, rec.seed, &rec.id[..12]);
    let json = dir.join(format!("{stem}.json"));
    std::fs::write(&json, format!("{}\n", canonical(&rec.to_term()))).map_err(|e| format!("{}: {e}", json.display()))?;
    std::fs::write(dir.join(format!("{stem}.log")), log).map_err(|e| e.to_string())?;
    Ok(json)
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
        r.git_sha = Some("abc".into());
        r.git_dirty = Some(false);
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
        let t = parse_json(&V1_FIXTURE.replace("\"schema\":1", "\"schema\":3")).unwrap();
        assert!(RunRecord::from_term(&t).unwrap_err().contains("schema 3"));
    }

    #[test]
    fn metrics_line_last_wins_and_ignores_non_numbers() {
        let out = "noise\nPTYK_METRICS {\"x\": 1}\nmore\nPTYK_METRICS {\"bits_per_byte\": 2.2, \"model\": \"q\", \"n\": 7}\n";
        let m = parse_metrics(out);
        assert_eq!(m, vec![("bits_per_byte".to_string(), 2.2), ("n".to_string(), 7.0)]);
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
}
