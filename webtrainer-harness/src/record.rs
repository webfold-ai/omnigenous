//! Result records: one JSON file per run, content-addressed.
//!
//! A run is identified by the git commit of the harness (Higgsfield's rule), the arm, the seed and the
//! hardware. The record id is the sha256 of the canonical JSON of the record body, so a record cannot be edited
//! without changing its id, and [`load_records`] refuses one whose id no longer matches.

use crate::hash::{hex, sha256};
use crate::term::{arr, b, canonical, f, i, obj, opt_f, opt_s, parse_json, s, TermExt, T};
use crate::{Res, SCHEMA_VERSION};
use hashtrinity::codec::syntax::Atom;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

pub const METRICS_PREFIX: &str = "PTYK_METRICS ";

#[derive(Clone, Debug, PartialEq)]
pub struct RunRecord {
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
    pub usd_metered: Option<f64>,
    pub usd_per_s: Option<f64>,
    pub startup_s: f64,
    pub idle_s: f64,
    pub rate_source: String,
    pub metrics: Vec<(String, f64)>,
    pub log_sha256: String,
    pub id: String,
}

impl RunRecord {
    fn body(&self) -> T {
        obj()
            .with("schema", i(SCHEMA_VERSION))
            .with("job", s(&self.job))
            .with("arm", s(&self.arm))
            .with("kind", s(&self.kind))
            .with("seed", i(self.seed))
            .with("provider", s(&self.provider))
            .with("cloud", s(&self.cloud))
            .with(
                "hardware",
                obj().with("profile", s(&self.profile)).with("gpu", opt_s(self.gpu.as_deref())).with("count", i(self.gpu_count)),
            )
            .with("command", arr(self.command.iter().map(s).collect()))
            .with(
                "git",
                obj().with("sha", opt_s(self.git_sha.as_deref())).with("dirty", self.git_dirty.map_or(T::Nb, b)),
            )
            .with("started_at", s(&self.started_at))
            .with("exit_code", i(self.exit_code))
            .with("seconds", obj().with("in_container", f(self.in_container_s)).with("client_elapsed", f(self.client_elapsed_s)))
            .with(
                "usd",
                obj()
                    .with("metered", opt_f(self.usd_metered))
                    .with("usd_per_s", opt_f(self.usd_per_s))
                    .with("startup_s", f(self.startup_s))
                    .with("idle_s", f(self.idle_s))
                    .with("rate_source", s(&self.rate_source))
                    .with("basis", s("in_container_seconds + startup + idle; reconcile with the provider's usage page")),
            )
            .with("metrics", T::Bu(self.metrics.iter().map(|(k, v)| (k.clone(), f(*v))).collect()))
            .with("log_sha256", s(&self.log_sha256))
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
        let st = |k: &str| t.get(k).and_then(|v| v.as_str()).map(str::to_string).ok_or(format!("record: missing string '{k}'"));
        let nested = |outer: &str, k: &str| t.get(outer).and_then(|o| o.get(k));
        let metrics = t
            .get("metrics")
            .and_then(|m| m.as_fields())
            .map(|fs| fs.iter().filter_map(|(k, v)| v.as_f64().map(|x| (k.clone(), x))).collect())
            .unwrap_or_default();
        Ok(RunRecord {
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
            usd_metered: nested("usd", "metered").and_then(|v| v.as_f64()),
            usd_per_s: nested("usd", "usd_per_s").and_then(|v| v.as_f64()),
            startup_s: nested("usd", "startup_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
            idle_s: nested("usd", "idle_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
            rate_source: nested("usd", "rate_source").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            metrics,
            log_sha256: st("log_sha256")?,
            id: st("id")?,
        })
    }

    pub fn metric(&self, name: &str) -> Option<f64> {
        self.metrics.iter().find(|(k, _)| k == name).map(|(_, v)| *v)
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

pub fn write_record(dir: &Path, rec: &RunRecord, log: &str) -> Res<PathBuf> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let stem = format!("{}.seed{}.{}", rec.arm, rec.seed, &rec.id[..12]);
    let json = dir.join(format!("{stem}.json"));
    std::fs::write(&json, format!("{}\n", canonical(&rec.to_term()))).map_err(|e| format!("{}: {e}", json.display()))?;
    std::fs::write(dir.join(format!("{stem}.log")), log).map_err(|e| e.to_string())?;
    Ok(json)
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

    pub fn sample(arm: &str, kind: &str, seed: i64, secs: f64, usd: Option<f64>, bpb: f64) -> RunRecord {
        RunRecord {
            job: "j".into(),
            arm: arm.into(),
            kind: kind.into(),
            seed,
            provider: "local".into(),
            cloud: "local".into(),
            profile: "cpu".into(),
            gpu: None,
            gpu_count: 1,
            command: vec!["./x".into(), "--seed".into(), seed.to_string()],
            git_sha: Some("abc".into()),
            git_dirty: Some(false),
            started_at: "2026-10-23T00:00:00.000000Z".into(),
            exit_code: 0,
            in_container_s: secs,
            client_elapsed_s: secs,
            usd_metered: usd,
            usd_per_s: usd.map(|u| u / secs),
            startup_s: 0.0,
            idle_s: 0.0,
            rate_source: "test".into(),
            metrics: vec![("bits_per_byte".into(), bpb)],
            log_sha256: String::new(),
            id: String::new(),
        }
        .seal("log")
    }

    #[test]
    fn id_is_stable_and_detects_edits() {
        let r = sample("a", "fold", 0, 1.5, Some(0.01), 2.2);
        assert!(r.verify());
        assert_eq!(r.id.len(), 64);
        let mut edited = r.clone();
        edited.usd_metered = Some(0.0);
        assert!(!edited.verify(), "editing a field must break the id");
        assert_eq!(r.id, sample("a", "fold", 0, 1.5, Some(0.01), 2.2).id);
    }

    #[test]
    fn round_trips_through_json() {
        let r = sample("a", "fold", 3, 1.5, Some(0.01), 2.25);
        let t = parse_json(&canonical(&r.to_term())).unwrap();
        assert_eq!(RunRecord::from_term(&t).unwrap(), r);
    }

    #[test]
    fn metrics_line_last_wins_and_ignores_non_numbers() {
        let out = "noise\nPTYK_METRICS {\"x\": 1}\nmore\nPTYK_METRICS {\"bits_per_byte\": 2.2, \"model\": \"q\", \"n\": 7}\n";
        let m = parse_metrics(out);
        assert_eq!(m, vec![("bits_per_byte".to_string(), 2.2), ("n".to_string(), 7.0)]);
        assert!(parse_metrics("nothing here").is_empty());
        assert!(parse_metrics("PTYK_METRICS not json").is_empty());
    }

    #[test]
    fn write_then_load_and_reject_tampering() {
        let dir = std::env::temp_dir().join(format!("webtrain-harness-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let r = sample("a", "fold", 0, 1.0, Some(0.5), 2.0);
        let p = write_record(&dir, &r, "log").unwrap();
        assert_eq!(load_records(&dir).unwrap(), vec![r.clone()]);
        let text = std::fs::read_to_string(&p).unwrap().replace("\"metered\":0.5", "\"metered\":0.0");
        std::fs::write(&p, text).unwrap();
        assert!(load_records(&dir).unwrap_err().contains("id does not match"));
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
