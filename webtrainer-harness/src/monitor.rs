//! The lifecycle monitor: the ten alarms of `docs/DESIGN-LAWS.md` section 6 as pure functions over parsed inputs, the frozen
//! baseline they are judged against, and the exports of the same records to the stack the repository already has. Docs:
//! `docs/MONITOR.md`.
//!
//! Rules that hold for every alarm here. An alarm returns an [`Outcome`], never a bare boolean: `Fired` with its evidence
//! and the noise it was judged against, `Quiet` with what it was judged against, or `InsufficientEvidence` naming what is
//! missing. Each alarm has the minimum evidence DESIGN-LAWS.md gives it (or, where that text states none, the one named in
//! its function), and below it the answer is `InsufficientEvidence`, never `Quiet`: a monitor that cannot see must not look
//! healthy. The fits and statistics are `laws`' and `calibrate`'s (`fit_scaling`, `ledger`, `signature`, `calibrate`,
//! tcofold's `refit_decision` and `MIN_SAMPLE`); nothing is re-implemented, and no band is invented (a band the text calls
//! "stated" comes from the caller or the baseline file, and without one the alarm says so).
//!
//! Nothing here reads a network or sends anything. `check` reads files, `export` writes text that node_exporter's textfile
//! collector or the OTLP/HTTP receiver of `telemetry/otel-collector-config.yaml` would ingest; the operator moves the file.
//!
//! Caveat that no number here removes: the runs of one arm differ only in seed or timing, so they are not independent
//! samples; alarms 1 to 6 read such runs and the report prints the caveat with them.

use crate::calibrate;
use crate::laws::{self, Per, Width, MIN_POINTS, NOT_INDEPENDENT, Z95};
use crate::record::{self, rfc3339_micros, RunRecord};
use crate::spec::{load_job, Direction, Job};
use crate::term::{arr, b, canonical, f, i, obj, opt_f, parse_json, parse_yaml_text, s, TermExt, T};
use crate::usage;
use crate::Res;
use std::path::Path;
use std::time::SystemTime;
use tcofold::calibration::{Refit, MIN_SAMPLE};

/// The format tag of a baseline file; a file with another tag is refused rather than read as something it is not.
pub const BASELINE_FORMAT: &str = "webtrain-monitor-baseline/1";
/// Spend over budget above which alarm 3 fires: the 0.9 edge of `laws`' Parkinson histogram (its last bin below the budget).
pub const PRESSURE_BAND: f64 = 0.9;
/// Relative difference in bits per byte beyond which two paths that must agree no longer do (alarm 5): float rounding of a
/// reordered sum is about 1e-16 per operation, so this is generous to rounding and nothing else.
pub const EXACT_REL: f64 = 1e-12;
/// Float noise on a zero-width baseline interval (an exact fit): a current value inside this of the interval is inside it.
const EDGE: f64 = 1e-6;

// ---- what an alarm says ---------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Fired { evidence: String, noise_judged_against: String },
    Quiet { noise_judged_against: String },
    InsufficientEvidence { need: String },
}

impl Outcome {
    fn need(x: impl Into<String>) -> Outcome {
        Outcome::InsufficientEvidence { need: x.into() }
    }
    fn quiet(x: impl Into<String>) -> Outcome {
        Outcome::Quiet { noise_judged_against: x.into() }
    }
    fn fired(evidence: impl Into<String>, noise: impl Into<String>) -> Outcome {
        Outcome::Fired { evidence: evidence.into(), noise_judged_against: noise.into() }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Alarm {
    pub id: u8,
    pub name: &'static str,
    pub outcome: Outcome,
    /// Subjects that could not be judged although others could: printed under "could not evaluate", never dropped.
    pub notes: Vec<String>,
    /// True for the alarms that read runs of one arm (alarms 1 to 6): the report prints the seed-independence caveat with them.
    pub seeds_caveat: bool,
}

/// Combines per-subject outcomes into one alarm: fired when any subject fired, quiet when at least one was judged and none
/// fired, insufficient when none could be judged (`none_need` when there was nothing to judge at all). A subject that could
/// not be judged beside one that could is kept in `notes`.
fn settle(id: u8, name: &'static str, seeds_caveat: bool, parts: Vec<(String, Outcome)>, none_need: &str) -> Alarm {
    let tag = |subject: &str, x: &str| if subject.is_empty() { x.to_string() } else { format!("{subject}: {x}") };
    let (mut fired, mut noise, mut quiet, mut insufficient) = (vec![], vec![], vec![], vec![]);
    for (subject, o) in parts {
        match o {
            Outcome::Fired { evidence, noise_judged_against } => {
                fired.push(tag(&subject, &evidence));
                noise.push(tag(&subject, &noise_judged_against));
            }
            Outcome::Quiet { noise_judged_against } => quiet.push(tag(&subject, &noise_judged_against)),
            Outcome::InsufficientEvidence { need } => insufficient.push(tag(&subject, &need)),
        }
    }
    let outcome = if !fired.is_empty() {
        Outcome::fired(fired.join("\n"), noise.join("\n"))
    } else if !quiet.is_empty() {
        Outcome::quiet(quiet.join("\n"))
    } else if insufficient.is_empty() {
        Outcome::need(none_need)
    } else {
        Outcome::need(std::mem::take(&mut insufficient).join("\n"))
    };
    let notes = if matches!(outcome, Outcome::InsufficientEvidence { .. }) { vec![] } else { insufficient };
    Alarm { id, name, outcome, notes, seeds_caveat }
}

fn alarm(id: u8, name: &'static str, seeds_caveat: bool, outcome: Outcome) -> Alarm {
    Alarm { id, name, outcome, notes: vec![], seeds_caveat }
}

fn mean(x: &[f64]) -> f64 {
    laws::mean(x)
}

/// The hardware a record ran on: its GPU model, else its profile.
fn hw_of(r: &RunRecord) -> String {
    r.gpu.clone().unwrap_or_else(|| if r.profile.is_empty() { "unknown".into() } else { r.profile.clone() })
}

/// The held-out contract a record scored on, as one string, or `None` when the record does not carry all three keys.
fn contract_of(r: &RunRecord) -> Option<String> {
    let v: Vec<&str> = ["heldout.file", "heldout.bytes_from_end", "heldout.sha256"].iter().filter_map(|k| r.env_get(k)).collect();
    (v.len() == 3).then(|| v.join("|"))
}

/// Groups `(key, value)` pairs by key, keeping first-seen order.
fn group<K: PartialEq, V>(items: impl IntoIterator<Item = (K, V)>) -> Vec<(K, Vec<V>)> {
    let mut out: Vec<(K, Vec<V>)> = Vec::new();
    for (k, v) in items {
        match out.iter_mut().find(|(g, _)| *g == k) {
            Some((_, vs)) => vs.push(v),
            None => out.push((k, vec![v])),
        }
    }
    out
}

// ---- the frozen baseline --------------------------------------------------------------------------------

/// The band a router or coordinator alarm is judged against. Stated by the operator; there is no default.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bands {
    /// Largest share of the work one worker may take (alarm 7).
    pub max_share: Option<f64>,
    /// Largest Gini coefficient of the work across workers (alarm 7).
    pub max_gini: Option<f64>,
    /// Largest share of time, tokens, joules or dollars the coordinator may take (alarm 8).
    pub coordinator_share: Option<f64>,
}

impl Bands {
    fn validated(self) -> Res<Bands> {
        for (name, v) in [("max_share", self.max_share), ("max_gini", self.max_gini), ("coordinator_share", self.coordinator_share)] {
            if let Some(x) = v {
                if !(x > 0.0 && x <= 1.0) {
                    return Err(format!("band {name} = {x}: expected a number in (0, 1]"));
                }
            }
        }
        Ok(self)
    }
    /// `self` where it states a band, else `other`'s.
    fn or(self, other: Bands) -> Bands {
        Bands {
            max_share: self.max_share.or(other.max_share),
            max_gini: self.max_gini.or(other.max_gini),
            coordinator_share: self.coordinator_share.or(other.coordinator_share),
        }
    }
    fn to_term(self) -> T {
        obj()
            .with("max_share", opt_f(self.max_share))
            .with("max_gini", opt_f(self.max_gini))
            .with("coordinator_share", opt_f(self.coordinator_share))
    }
    fn from_term(t: &T) -> Res<Bands> {
        let g = |k: &str| {
            t.get(k).filter(|v| **v != T::Nb).map(|v| v.as_f64().ok_or(format!("baseline bands.{k}: expected a number"))).transpose()
        };
        Bands { max_share: g("max_share")?, max_gini: g("max_gini")?, coordinator_share: g("coordinator_share")? }.validated()
    }
}

/// A scaling fit frozen for one job on one hardware: the interval alarm 1 judges a later fit against.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalingBase {
    pub job: String,
    pub hardware: String,
    pub counts: Vec<u32>,
    pub min_replicates: usize,
    pub s: f64,
    pub lo: f64,
    pub hi: f64,
    pub method: String,
}

/// Quality of one arm on one held-out contract.
#[derive(Clone, Debug, PartialEq)]
pub struct QualityBase {
    pub job: String,
    pub arm: String,
    pub contract: String,
    pub metric: String,
    pub n: usize,
    pub mean: f64,
    pub sd: Option<f64>,
}

/// One calibration cell and metric as it stood when frozen.
#[derive(Clone, Debug, PartialEq)]
pub struct CalBase {
    pub substrate: String,
    pub hardware: String,
    pub metric: String,
    pub n: usize,
    pub bias: f64,
    pub mape: f64,
    pub refit: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CapBase {
    pub capability: String,
    pub context_tokens: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Baseline {
    pub created: String,
    /// Records the baseline was frozen from.
    pub records: usize,
    pub scaling: Vec<ScalingBase>,
    pub quality: Vec<QualityBase>,
    pub calibration: Vec<CalBase>,
    /// `None` when no manifest was given at freeze time (alarm 10 then has no baseline to compare with).
    pub capabilities: Option<Vec<CapBase>>,
    pub bands: Bands,
}

fn str_of(t: &T, k: &str, w: &str) -> Res<String> {
    t.get(k).and_then(|v| v.as_str()).map(str::to_string).ok_or(format!("{w}: missing string '{k}'"))
}

fn f64_of(t: &T, k: &str, w: &str) -> Res<f64> {
    t.get(k).and_then(|v| v.as_f64()).filter(|x| x.is_finite()).ok_or(format!("{w}: missing number '{k}'"))
}

fn list<'a>(t: &'a T, k: &str) -> Res<&'a [T]> {
    t.get(k).and_then(|v| v.as_arr()).ok_or(format!("baseline: missing list '{k}'"))
}

impl Baseline {
    pub fn to_term(&self) -> T {
        let scaling = self.scaling.iter().map(|x| {
            obj()
                .with("job", s(&x.job))
                .with("hardware", s(&x.hardware))
                .with("counts", arr(x.counts.iter().map(|c| i(i64::from(*c))).collect()))
                .with("min_replicates", i(x.min_replicates as i64))
                .with("s", f(x.s))
                .with("lo", f(x.lo))
                .with("hi", f(x.hi))
                .with("method", s(&x.method))
        });
        let quality = self.quality.iter().map(|x| {
            obj()
                .with("job", s(&x.job))
                .with("arm", s(&x.arm))
                .with("contract", s(&x.contract))
                .with("metric", s(&x.metric))
                .with("n", i(x.n as i64))
                .with("mean", f(x.mean))
                .with("sd", opt_f(x.sd))
        });
        let calibration = self.calibration.iter().map(|x| {
            obj()
                .with("substrate", s(&x.substrate))
                .with("hardware", s(&x.hardware))
                .with("metric", s(&x.metric))
                .with("n", i(x.n as i64))
                .with("bias", f(x.bias))
                .with("mape", f(x.mape))
                .with("refit", b(x.refit))
        });
        let caps = self.capabilities.as_ref().map_or(T::Nb, |c| {
            arr(c.iter().map(|x| obj().with("capability", s(&x.capability)).with("context_tokens", opt_f(x.context_tokens))).collect())
        });
        obj()
            .with("format", s(BASELINE_FORMAT))
            .with("created", s(&self.created))
            .with("records", i(self.records as i64))
            .with("scaling", arr(scaling.collect()))
            .with("quality", arr(quality.collect()))
            .with("calibration", arr(calibration.collect()))
            .with("capabilities", caps)
            .with("bands", self.bands.to_term())
    }

    pub fn from_term(t: &T) -> Res<Baseline> {
        let fmt = t.get("format").and_then(|v| v.as_str()).ok_or("baseline: missing 'format'")?;
        if fmt != BASELINE_FORMAT {
            return Err(format!("baseline: format '{fmt}' is not '{BASELINE_FORMAT}'"));
        }
        let mut scaling = vec![];
        for x in list(t, "scaling")? {
            let counts = x.get("counts").and_then(|v| v.as_arr()).ok_or("baseline scaling: missing 'counts'")?;
            scaling.push(ScalingBase {
                job: str_of(x, "job", "baseline scaling")?,
                hardware: str_of(x, "hardware", "baseline scaling")?,
                counts: counts.iter().filter_map(|c| c.as_u64().map(|n| n as u32)).collect(),
                min_replicates: f64_of(x, "min_replicates", "baseline scaling")? as usize,
                s: f64_of(x, "s", "baseline scaling")?,
                lo: f64_of(x, "lo", "baseline scaling")?,
                hi: f64_of(x, "hi", "baseline scaling")?,
                method: str_of(x, "method", "baseline scaling")?,
            });
        }
        let mut quality = vec![];
        for x in list(t, "quality")? {
            quality.push(QualityBase {
                job: str_of(x, "job", "baseline quality")?,
                arm: str_of(x, "arm", "baseline quality")?,
                contract: str_of(x, "contract", "baseline quality")?,
                metric: str_of(x, "metric", "baseline quality")?,
                n: f64_of(x, "n", "baseline quality")? as usize,
                mean: f64_of(x, "mean", "baseline quality")?,
                sd: x.get("sd").and_then(|v| v.as_f64()),
            });
        }
        let mut calibration = vec![];
        for x in list(t, "calibration")? {
            calibration.push(CalBase {
                substrate: str_of(x, "substrate", "baseline calibration")?,
                hardware: str_of(x, "hardware", "baseline calibration")?,
                metric: str_of(x, "metric", "baseline calibration")?,
                n: f64_of(x, "n", "baseline calibration")? as usize,
                bias: f64_of(x, "bias", "baseline calibration")?,
                mape: f64_of(x, "mape", "baseline calibration")?,
                refit: x.get("refit").and_then(|v| v.as_bool()).ok_or("baseline calibration: missing bool 'refit'")?,
            });
        }
        let capabilities = match t.get("capabilities") {
            None | Some(T::Nb) => None,
            Some(c) => Some(
                c.as_arr()
                    .ok_or("baseline: 'capabilities' must be a list or null")?
                    .iter()
                    .map(|x| {
                        Ok(CapBase {
                            capability: str_of(x, "capability", "baseline capabilities")?,
                            context_tokens: x.get("context_tokens").and_then(|v| v.as_f64()),
                        })
                    })
                    .collect::<Res<Vec<_>>>()?,
            ),
        };
        Ok(Baseline {
            created: str_of(t, "created", "baseline")?,
            records: f64_of(t, "records", "baseline")? as usize,
            scaling,
            quality,
            calibration,
            capabilities,
            bands: t.get("bands").map_or(Ok(Bands::default()), Bands::from_term)?,
        })
    }

    pub fn load(path: &str) -> Res<Baseline> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        Baseline::from_term(&parse_json(&text).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))
    }
}

/// Successful runs with a worker count, grouped by (job, hardware): `(workers, in-container seconds)`.
fn scaling_groups(records: &[RunRecord]) -> Vec<((String, String), Vec<(u32, f64)>)> {
    group(
        records
            .iter()
            .filter(|r| r.exit_code == 0 && r.in_container_s > 0.0)
            .filter_map(|r| laws::workers_of(r).map(|w| ((r.job.clone(), hw_of(r)), (w, r.in_container_s)))),
    )
}

fn fewest_replicates(pts: &[(u32, f64)]) -> usize {
    laws::Curve::new(pts).map_or(0, |c| c.points.iter().map(|(_, v)| v.len()).min().unwrap_or(0))
}

/// Quality metric values of successful runs on a known contract, grouped by (job, arm, contract), each group time ordered.
fn quality_groups(records: &[RunRecord], metric: &str) -> Vec<((String, String, String), Vec<(String, f64)>)> {
    let mut v: Vec<(String, (String, String, String), f64)> = records
        .iter()
        .filter(|r| r.exit_code == 0)
        .filter_map(|r| Some((r.started_at.clone(), (r.job.clone(), r.arm.clone(), contract_of(r)?), r.metric(metric)?)))
        .collect();
    v.sort_by(|a, c| a.0.cmp(&c.0));
    group(v.into_iter().map(|(t, k, x)| (k, (t, x))))
}

fn spread(x: &[f64]) -> Option<f64> {
    (x.len() >= 2).then(|| laws::sd(x))
}

/// Freezes what the alarms judge later runs against: a scaling fit per (job, hardware), quality per (job, arm, contract),
/// the calibration cells, and the capability names of `manifest`. Returns the baseline and what could NOT be frozen, with
/// the reason (a fit needs `MIN_POINTS` worker counts; a calibration cell `MIN_SAMPLE` observations).
pub fn freeze(records: &[RunRecord], metric: &str, manifest: Option<&Manifest>, bands: Bands) -> Res<(Baseline, Vec<String>)> {
    let mut skipped = vec![];
    let mut scaling = vec![];
    for ((job, hardware), pts) in scaling_groups(records) {
        match laws::fit_scaling(&pts) {
            Ok(sc) => scaling.push(ScalingBase {
                job,
                hardware,
                counts: sc.curve.points.iter().map(|(w, _)| *w).collect(),
                min_replicates: fewest_replicates(&pts),
                s: sc.amdahl.s,
                lo: sc.amdahl.lo,
                hi: sc.amdahl.hi,
                method: sc.amdahl.method.to_string(),
            }),
            Err(e) => skipped.push(format!("scaling {job}/{hardware}: not frozen: {e}")),
        }
    }
    let mut quality = vec![];
    for ((job, arm, contract), runs) in quality_groups(records, metric) {
        let vals: Vec<f64> = runs.iter().map(|(_, x)| *x).collect();
        quality.push(QualityBase { job, arm, contract, metric: metric.to_string(), n: vals.len(), mean: mean(&vals), sd: spread(&vals) });
    }
    if records.iter().any(|r| r.exit_code == 0 && r.metric(metric).is_some() && contract_of(r).is_none()) {
        skipped.push(format!(
            "quality: runs carrying '{metric}' but no held-out contract were not frozen (a score is comparable only on one contract)"
        ));
    }
    let mut calibration = vec![];
    for c in calibrate::calibrate(records, MIN_SAMPLE)? {
        for (m, present, st) in &c.stats {
            match st {
                Some(st) => calibration.push(CalBase {
                    substrate: c.substrate.clone(),
                    hardware: c.hardware.clone(),
                    metric: m.name().to_string(),
                    n: st.n,
                    bias: st.bias,
                    mape: st.mape,
                    refit: matches!(st.decision, Refit::Refit { .. }),
                }),
                None if *present > 0 => skipped.push(format!(
                    "calibration {}/{} {}: not frozen: n={present}, needs {MIN_SAMPLE}",
                    c.substrate,
                    c.hardware,
                    m.name()
                )),
                None => {}
            }
        }
    }
    let capabilities = manifest
        .map(|m| m.capabilities.iter().map(|c| CapBase { capability: c.capability.clone(), context_tokens: c.context_tokens }).collect());
    let base = Baseline {
        created: rfc3339_micros(SystemTime::now()),
        records: records.len(),
        scaling,
        quality,
        calibration,
        capabilities,
        bands: bands.validated()?,
    };
    Ok((base, skipped))
}

pub fn render_freeze(base: &Baseline, skipped: &[String], out: &str) -> String {
    let mut t = format!(
        "baseline frozen from {} record(s) -> {out}\n  scaling fits {}, quality groups {}, calibration cells {}, capabilities {}\n",
        base.records,
        base.scaling.len(),
        base.quality.len(),
        base.calibration.len(),
        base.capabilities.as_ref().map_or("not frozen (no --manifest)".to_string(), |c| c.len().to_string())
    );
    for x in skipped {
        t.push_str(&format!("  could not freeze: {x}\n"));
    }
    t.push_str(&format!("  caveat: {NOT_INDEPENDENT}\n"));
    t
}

// ---- alarms 1 to 6: records ----------------------------------------------------------------------------

/// Alarm 1, scaling regression: the Amdahl `s` fitted to the current runs of a (job, hardware) is above the baseline's 95%
/// interval for the same pair. Minimum evidence: the baseline fit has at least `MIN_POINTS` worker counts, and the current
/// runs fit too (`fit_scaling` refuses below `MIN_POINTS` counts or without a one-worker measurement). A fit below the
/// interval is an improvement, not a regression: it is reported in the noise line and does not fire. The evidence names the
/// interval it was judged against and warns when the replicates are too few to trust its width.
pub fn scaling_regression(records: &[RunRecord], base: Option<&Baseline>) -> Alarm {
    let name = "scaling regression";
    let Some(base) = base else {
        return alarm(1, name, true, Outcome::need("--baseline FILE holding a frozen scaling fit (monitor baseline)"));
    };
    let now = scaling_groups(records);
    let mut parts = vec![];
    for bs in &base.scaling {
        let subject = format!("{}/{}", bs.job, bs.hardware);
        if bs.counts.len() < MIN_POINTS {
            parts.push((
                subject,
                Outcome::need(format!("the baseline fit has {} worker count(s); needs at least {MIN_POINTS}", bs.counts.len())),
            ));
            continue;
        }
        let Some((_, pts)) = now.iter().find(|((j, h), _)| *j == bs.job && *h == bs.hardware) else {
            parts.push((subject, Outcome::need("no successful run with a worker count for this job on this hardware")));
            continue;
        };
        let sc = match laws::fit_scaling(pts) {
            Ok(sc) => sc,
            Err(e) => {
                parts.push((subject, Outcome::need(format!("current runs: {e}"))));
                continue;
            }
        };
        let counts: Vec<u32> = sc.curve.points.iter().map(|(w, _)| *w).collect();
        let (now_s, am) = (sc.amdahl.s, &sc.amdahl);
        let noise = format!(
            "baseline s = {:.4}, 95% interval [{:.4}, {:.4}] ({}; fewest replicates {}, worker counts {:?}); current s = {now_s:.4}, interval [{:.4}, {:.4}] ({}; fewest replicates {}, worker counts {counts:?}){}",
            bs.s,
            bs.lo,
            bs.hi,
            bs.method,
            bs.min_replicates,
            bs.counts,
            am.lo,
            am.hi,
            am.method,
            fewest_replicates(pts),
            if bs.min_replicates.min(fewest_replicates(pts)) < 5 { "; an interval from fewer than 5 replicates per count is optimistic" } else { "" }
        );
        parts.push((
            subject,
            if now_s > bs.hi + EDGE {
                let ceiling = am.asymptote().map_or("no finite ceiling".to_string(), |x| format!("{x:.2}"));
                Outcome::fired(
                    format!(
                        "Amdahl s = {now_s:.4} is above the baseline interval [{:.4}, {:.4}]; asymptotic speedup now {ceiling}",
                        bs.lo, bs.hi
                    ),
                    noise,
                )
            } else if now_s < bs.lo - EDGE {
                Outcome::quiet(format!("{noise}; s is BELOW the baseline interval: faster scaling than frozen, not a regression"))
            } else {
                Outcome::quiet(noise)
            },
        ));
    }
    for ((j, h), _) in &now {
        if !base.scaling.iter().any(|x| x.job == *j && x.hardware == *h) {
            parts.push((format!("{j}/{h}"), Outcome::need("no frozen scaling fit for this job and hardware in the baseline")));
        }
    }
    settle(1, name, true, parts, "no scaling fit in the baseline and no run with a worker count")
}

/// Alarm 2, calibration drift: tcofold's `refit_decision` on each (substrate, hardware) cell of the ledger and metric. The
/// minimum is tcofold's `MIN_SAMPLE` usable observations per cell and metric. With a baseline the evidence says whether the
/// cell already needed a refit when frozen (persisting) or not (new).
pub fn calibration_drift(records: &[RunRecord], base: Option<&Baseline>) -> Alarm {
    let name = "calibration drift";
    let cells = match calibrate::calibrate(records, MIN_SAMPLE) {
        Ok(c) => c,
        Err(e) => return alarm(2, name, true, Outcome::need(e)),
    };
    let mut parts = vec![];
    for c in &cells {
        for (m, present, st) in &c.stats {
            let subject = format!("{}/{} {}", c.substrate, c.hardware, m.name());
            let Some(st) = st else {
                if *present > 0 {
                    parts.push((
                        subject,
                        Outcome::need(format!("n={present} usable observations; needs at least {MIN_SAMPLE} (tcofold MIN_SAMPLE)")),
                    ));
                }
                continue;
            };
            let unit = m.unit();
            let half = Z95 * st.family.mae_price / (st.n as f64).sqrt();
            let noise = format!(
                "tcofold refit_decision: |mean error| must exceed the half-width 1.96 * mae / sqrt(n) = {half:.4} {unit} (mae {:.4} {unit}, n={}, {} distinct arm(s) in the cell)",
                st.family.mae_price, st.n, c.arms
            );
            let was = base
                .and_then(|b| b.calibration.iter().find(|x| x.substrate == c.substrate && x.hardware == c.hardware && x.metric == m.name()))
                .map_or(String::new(), |x| {
                    format!(
                        "; the frozen baseline cell {} (n={}, bias {:+.1}%)",
                        if x.refit { "already needed a refit: persisting" } else { "did not: new since the baseline" },
                        x.n,
                        x.bias * 100.0
                    )
                });
            parts.push((
                subject,
                match &st.decision {
                    Refit::Refit { suggested_shift, n } => Outcome::fired(
                        format!("mean error {:+.4} {unit} (predicted - actual), relative {:+.1}%, n={n}, suggested shift {suggested_shift:+.4} {unit}{was}", st.family.bias_price, st.bias * 100.0),
                        noise,
                    ),
                    Refit::NoChange { reason } => Outcome::quiet(format!("{reason}; {noise}")),
                    Refit::NotReady { n } => Outcome::need(format!("tcofold: not ready (n={n})")),
                },
            ));
        }
    }
    settle(
        2,
        name,
        true,
        parts,
        &format!("records with a frozen prediction and a measurement: at least {MIN_SAMPLE} per (substrate, hardware) cell and metric"),
    )
}

/// Alarm 3, budget pressure, two checks. Spend: metered money of the job's runs over the job's budget (the whole job, since
/// a budget is per job), above `PRESSURE_BAND`; needs the job file, and an unmetered run makes the total a lower bound, so
/// that can fire but never be quiet. Jevons: `laws::signature` over the daily ledger (unit cost per run falling while the
/// total rises, for money and for measured energy), needs `laws::MIN_PERIODS` periods with every run metered.
pub fn budget_pressure(records: &[RunRecord], job: Option<&Job>, width: Width) -> Alarm {
    let name = "budget pressure";
    let mut parts = vec![];
    match job {
        None => parts.push(("spend".to_string(), Outcome::need("--spec JOB.yaml: the budget the spend is judged against"))),
        Some(j) => {
            let (mut spent, mut unmetered, mut other) = (0.0, 0usize, 0usize);
            for r in records.iter().filter(|r| r.job == j.name) {
                match r.metered_money() {
                    Some(m) if m.asset == j.budget.asset => spent += m.amount.to_f64_lossy(),
                    Some(_) => other += 1,
                    None => unmetered += 1,
                }
            }
            let budget = j.budget.amount.to_f64_lossy();
            let ratio = spent / budget;
            let unit = j.budget.asset.unit_f64();
            let judged = format!(
                "stated band: spend over budget at most {PRESSURE_BAND}; spent {:.4} of {:.4} {} ({:.1}%){}",
                spent / unit,
                budget / unit,
                j.budget.asset.code(),
                ratio * 100.0,
                if unmetered + other > 0 {
                    format!("; {unmetered} run(s) unmetered and {other} in another asset are NOT in the total, so it is a lower bound")
                } else {
                    String::new()
                }
            );
            parts.push((
                "spend".to_string(),
                if ratio > PRESSURE_BAND {
                    Outcome::fired(format!("job '{}' has spent {:.1}% of its budget", j.name, ratio * 100.0), judged)
                } else if unmetered + other > 0 {
                    Outcome::need(format!("every run of '{}' metered in {}: {unmetered} unmetered and {other} in another asset, so the total is only a lower bound ({judged})", j.name, j.budget.asset.code()))
                } else {
                    Outcome::quiet(judged)
                },
            ));
        }
    }
    let l = laws::ledger(records, width, &Per::Run);
    for (what, get) in
        [("money", (&|p: &laws::Period| p.spend) as &dyn Fn(&laws::Period) -> Option<f64>), ("energy", &|p: &laws::Period| p.joules)]
    {
        let (labels, unit, total) = laws::series(&l, get);
        let subject = format!("jevons {what}");
        parts.push((
            subject,
            match laws::signature(&labels, &unit, &total) {
                None => Outcome::need(format!("{} usable period(s); a trend needs at least {} (periods with an unmetered run are left out)", labels.len(), laws::MIN_PERIODS)),
                Some(sig) => {
                    let n = sig.unit.len();
                    let change = |v: &[f64]| (v[n - 1] / v[0] - 1.0) * 100.0;
                    let judged = format!(
                        "periods [{}]: unit cost {:+.1}% and total {:+.1}% first to last; unit cost fell and the total rose in {} of {} steps; an observation over these periods, not a law",
                        sig.periods.join(", "),
                        change(&sig.unit),
                        change(&sig.total),
                        sig.pairs,
                        n - 1
                    );
                    if sig.flagged {
                        Outcome::fired("unit cost falling while the total rises", judged)
                    } else {
                        Outcome::quiet(judged)
                    }
                }
            },
        ));
    }
    settle(3, name, true, parts, "a job file and records")
}

/// Alarm 4, critical-path slip: a stage on the critical path of the job's `needs` graph (`laws::cpm`) whose measured seconds
/// exceed its frozen estimate band. A stage is an arm; its measured seconds are the sum over its seeds (the latest successful
/// run of each, every seed required), against the sum of the runs' frozen `[lo, hi]` bands (a sum of bands assumes the seeds
/// miss together, so it is wider than an independent one: conservative). The slack of the other stages is shown.
pub fn critical_path_slip(records: &[RunRecord], job: Option<&Job>) -> Alarm {
    let name = "critical-path slip";
    let Some(job) = job else { return alarm(4, name, true, Outcome::need("--spec JOB.yaml: the arms and their needs edges")) };
    let cpm = match laws::cpm(&laws::tasks_of(job)) {
        Ok(c) => c,
        Err(e) => return alarm(4, name, true, Outcome::need(format!("the job's graph: {e}"))),
    };
    let others: Vec<String> = cpm.nodes.iter().filter(|n| !n.critical).map(|n| format!("{} slack {:.1} s", n.name, n.slack)).collect();
    let others = if others.is_empty() { "no stage has slack".to_string() } else { others.join(", ") };
    let mut parts = vec![];
    for node in cpm.nodes.iter().filter(|n| n.critical) {
        let Some(arm) = job.arms.iter().find(|a| a.name == node.name) else { continue };
        let mut runs = vec![];
        for seed in &arm.seeds {
            let latest = records
                .iter()
                .filter(|r| r.exit_code == 0 && r.job == job.name && r.arm == arm.name && r.seed == Some(*seed))
                .max_by(|a, c| a.started_at.cmp(&c.started_at));
            runs.push(latest.and_then(|r| calibrate::pair(r)?.time));
        }
        let have = runs.iter().flatten().count();
        if have < arm.seeds.len() {
            parts.push((
                node.name.clone(),
                Outcome::need(format!("a successful run with a frozen time band for every seed: {have} of {}", arm.seeds.len())),
            ));
            continue;
        }
        let obs: Vec<calibrate::Obs> = runs.into_iter().flatten().collect();
        let (actual, lo, p50, hi) = (
            obs.iter().map(|o| o.actual).sum::<f64>(),
            obs.iter().map(|o| o.lo).sum::<f64>(),
            obs.iter().map(|o| o.predicted).sum::<f64>(),
            obs.iter().map(|o| o.hi).sum::<f64>(),
        );
        let judged = format!(
            "frozen estimate band [{lo:.1}, {hi:.1}] s (p50 {p50:.1}) summed over {} seed(s); slack of the other stages: {others}",
            obs.len()
        );
        parts.push((
            node.name.clone(),
            if actual > hi {
                Outcome::fired(
                    format!(
                        "on the critical path (L = {:.1} s), measured {actual:.1} s is above the band's upper end {hi:.1} s",
                        cpm.length
                    ),
                    judged,
                )
            } else {
                Outcome::quiet(format!("measured {actual:.1} s; {judged}"))
            },
        ));
    }
    settle(4, name, true, parts, "no critical-path stage in the job")
}

/// The `N` after `--check-merge` in a run's command, when it asked for the merge gate (more than one shard).
fn check_merge_of(r: &RunRecord) -> Option<u64> {
    r.command.windows(2).find(|w| w[0] == "--check-merge").and_then(|w| w[1].parse().ok()).filter(|n| *n > 1)
}

/// `merge_exact` as the run reported it: a numeric metric (nonzero is true) or a label "true"/"false". `fold_scale` prints
/// it as a JSON boolean, which `record::parse_metrics` keeps as 1 or 0, so a record made after that change carries it;
/// an older record carries it only if the arm also reported it as a number or the harness labelled it.
fn merge_exact_of(r: &RunRecord) -> Option<bool> {
    r.metric("merge_exact").map(|v| v != 0.0).or_else(|| r.label("merge_exact").and_then(|v| v.parse().ok()))
}

/// Alarm 5, exactness: a run that asked for the merge gate (`--check-merge N`, N > 1) and reports `merge_exact` false, or a
/// run labelled `reference_arm = X` whose bits per byte differs from arm X's on the same seed and held-out contract by more
/// than `EXACT_REL` (relative). Minimum evidence: at least one such run with a value to judge; a run that asked for the gate
/// and does not report the result is insufficient, not quiet.
pub fn exactness(records: &[RunRecord]) -> Alarm {
    let name = "exactness";
    let mut parts = vec![];
    let asked =
        group(records.iter().filter(|r| r.exit_code == 0 && check_merge_of(r).is_some()).map(|r| ((r.job.clone(), r.arm.clone()), r)));
    for ((job, arm), runs) in asked {
        let (mut yes, mut no, mut unknown) = (0, vec![], 0);
        for r in &runs {
            match merge_exact_of(r) {
                Some(true) => yes += 1,
                Some(false) => no.push(record::seed_label(r.seed)),
                None => unknown += 1,
            }
        }
        let subject = format!("{job}/{arm} merge gate");
        let judged = format!("the run's own gate: shards merged in reverse order must equal one pass bit for bit ({yes} exact, {} not, {unknown} not reported)", no.len());
        parts.push((
            subject,
            if !no.is_empty() {
                Outcome::fired(format!("merge_exact is false in {} of {} run(s): {}", no.len(), runs.len(), no.join(", ")), judged)
            } else if yes > 0 {
                Outcome::quiet(judged)
            } else {
                Outcome::need("merge_exact in the record (numeric metric or label): a record made before parse_metrics kept JSON booleans (as 1 or 0) does not have it")
            },
        ));
    }
    for r in records.iter().filter(|r| r.exit_code == 0) {
        let Some(refname) = r.label("reference_arm") else { continue };
        let subject = format!("{}/{} {} against {refname}", r.job, r.arm, record::seed_label(r.seed));
        let Some(mine) = r.metric("bits_per_byte") else {
            parts.push((subject, Outcome::need("a bits_per_byte metric in the record")));
            continue;
        };
        let theirs = records
            .iter()
            .find(|x| x.exit_code == 0 && x.job == r.job && x.arm == refname && x.seed == r.seed && contract_of(x) == contract_of(r))
            .and_then(|x| x.metric("bits_per_byte"));
        let Some(theirs) = theirs else {
            parts.push((subject, Outcome::need(format!("a successful run of arm '{refname}' with the same seed and held-out contract"))));
            continue;
        };
        let rel = (mine - theirs).abs() / mine.abs().max(theirs.abs()).max(f64::MIN_POSITIVE);
        let judged = format!("f64 rounding: relative difference of bits per byte allowed up to {EXACT_REL:e}; observed {rel:e}");
        parts.push((
            subject,
            if rel > EXACT_REL {
                Outcome::fired(format!("bits per byte {mine} differs from the reference path's {theirs}"), judged)
            } else {
                Outcome::quiet(judged)
            },
        ));
    }
    settle(5, name, true, parts, "a run with --check-merge N (N > 1), or a run labelled reference_arm")
}

/// Alarm 6, quality: the latest run of an arm on a held-out contract against the baseline for the same (job, arm, contract),
/// else against the earlier runs of that arm on that contract. Records on another contract are never compared (nor a baseline
/// frozen on another). The noise it is judged against is the job's `quality.tolerance` when stated (> 0), else the spread of
/// the reference runs (`Z95 * sd * sqrt(1 + 1/n)`, needing `MIN_SAMPLE` of them); with neither the alarm is insufficient.
pub fn quality(records: &[RunRecord], base: Option<&Baseline>, job: Option<&Job>, metric: &str) -> Alarm {
    let name = "quality";
    let direction = job.map_or(Direction::Lower, |j| j.quality.direction);
    let tolerance = job.map(|j| j.quality.tolerance).filter(|t| *t > 0.0);
    let mut parts = vec![];
    for ((j, arm, contract), runs) in quality_groups(records, metric) {
        let subject = format!("{j}/{arm}");
        let Some(((_, latest), earlier)) = runs.split_last().map(|(l, e)| (l.clone(), e.to_vec())) else { continue };
        let frozen =
            base.and_then(|b| b.quality.iter().find(|x| x.job == j && x.arm == arm && x.contract == contract && x.metric == metric));
        let other_contract =
            base.is_some_and(|b| frozen.is_none() && b.quality.iter().any(|x| x.job == j && x.arm == arm && x.metric == metric));
        let vals: Vec<f64> = earlier.iter().map(|(_, x)| *x).collect();
        let (reference, n_ref, sd_ref, source) = match (frozen, vals.is_empty()) {
            (Some(x), _) => (x.mean, x.n, x.sd, "the frozen baseline"),
            (None, false) => (mean(&vals), vals.len(), spread(&vals), "the earlier runs"),
            (None, true) => {
                parts.push((
                    subject,
                    Outcome::need(format!(
                        "a baseline or an earlier run of this arm on the same held-out contract{}",
                        if other_contract {
                            " (the baseline was frozen on a different contract and is not compared across contracts)"
                        } else {
                            ""
                        }
                    )),
                ));
                continue;
            }
        };
        let (noise, how) = match (tolerance, sd_ref) {
            (Some(t), _) => (t, format!("the job's quality.tolerance {t}")),
            (None, Some(sd)) if n_ref >= MIN_SAMPLE => (
                Z95 * sd * (1.0 + 1.0 / n_ref as f64).sqrt(),
                format!("the spread of {n_ref} reference runs (95%, sd {sd:.5}); seeds of one arm are not independent samples"),
            ),
            _ => {
                parts.push((
                    subject,
                    Outcome::need(format!(
                        "a quality.tolerance > 0 in --spec, or at least {MIN_SAMPLE} reference runs for a spread (have {n_ref})"
                    )),
                ));
                continue;
            }
        };
        let worse = match direction {
            Direction::Lower => latest - reference,
            Direction::Higher => reference - latest,
        };
        let judged = format!(
            "{metric} on one held-out contract; reference {reference:.5} from {source} (n={n_ref}); allowed worsening {noise:.5} = {how}"
        );
        parts.push((
            subject,
            if worse > noise {
                Outcome::fired(format!("latest {metric} {latest:.5} is worse than the reference {reference:.5} by {worse:.5}"), judged)
            } else {
                Outcome::quiet(format!("latest {latest:.5}; {judged}"))
            },
        ));
    }
    let skipped = records.iter().filter(|r| r.exit_code == 0 && r.metric(metric).is_some() && contract_of(r).is_none()).count();
    let mut a = settle(
        6,
        name,
        true,
        parts,
        &format!("successful runs reporting '{metric}' that carry a held-out contract (quality.heldout in the job)"),
    );
    if skipped > 0 {
        a.notes.push(format!("{skipped} run(s) report '{metric}' with no held-out contract and were not compared (a score is comparable only on one contract)"));
    }
    a
}

// ---- the router trace (alarms 7 and 8) ------------------------------------------------------------------

fn ndjson(text: &str, what: &str) -> Res<Vec<(usize, T)>> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(n, l)| Ok((n + 1, parse_json(l).map_err(|e| format!("{what} line {}: {e}", n + 1))?)))
        .collect()
}

fn nonneg(t: &T, k: &str, w: &str) -> Res<f64> {
    t.get(k).and_then(|v| v.as_f64()).filter(|x| x.is_finite() && *x >= 0.0).ok_or(format!("{w}: '{k}' must be a number >= 0"))
}

fn opt_nonneg(t: &T, k: &str, w: &str) -> Res<Option<f64>> {
    match t.get(k) {
        None | Some(T::Nb) => Ok(None),
        Some(_) => nonneg(t, k, w).map(Some),
    }
}

/// One sample of a worker's load: the fields of `pgn-kv-score`'s worker snapshot (`types.rs`).
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub ts: f64,
    pub worker: String,
    pub active_requests: f64,
    pub active_prefill_tokens: f64,
    pub active_decode_blocks: f64,
}

/// One routing decision: which worker the coordinator chose, what deciding cost, and what the worker then did. The
/// worker-side and the joule and dollar fields are optional: a trace that lacks one leaves that share unevaluated.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub ts: f64,
    pub request: Option<String>,
    pub worker: String,
    pub router_us: f64,
    pub worker_us: Option<f64>,
    pub coordinator_tokens: Option<f64>,
    pub worker_tokens: Option<f64>,
    pub coordinator_joules: Option<f64>,
    pub worker_joules: Option<f64>,
    pub coordinator_usd: Option<f64>,
    pub worker_usd: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trace {
    pub snapshots: Vec<Snapshot>,
    pub decisions: Vec<Decision>,
}

impl Trace {
    /// Parses the router-trace NDJSON (format in `docs/MONITOR.md`). Strict: an unknown `kind` or key, a missing field or a
    /// negative or non-finite number refuses the whole file with its line number.
    pub fn parse(text: &str) -> Res<Trace> {
        let mut tr = Trace::default();
        for (n, t) in ndjson(text, "router trace")? {
            let w = format!("router trace line {n}");
            let kind = t.get("kind").and_then(|v| v.as_str()).ok_or(format!("{w}: missing string 'kind'"))?;
            let worker = str_of(&t, "worker", &w)?;
            match kind {
                "snapshot" => {
                    crate::term::only(
                        &t,
                        &["kind", "ts", "worker", "active_requests", "active_prefill_tokens", "active_decode_blocks"],
                        &w,
                    )?;
                    tr.snapshots.push(Snapshot {
                        ts: nonneg(&t, "ts", &w)?,
                        worker,
                        active_requests: nonneg(&t, "active_requests", &w)?,
                        active_prefill_tokens: nonneg(&t, "active_prefill_tokens", &w)?,
                        active_decode_blocks: nonneg(&t, "active_decode_blocks", &w)?,
                    });
                }
                "decision" => {
                    crate::term::only(
                        &t,
                        &[
                            "kind",
                            "ts",
                            "request",
                            "worker",
                            "router_us",
                            "worker_us",
                            "coordinator_tokens",
                            "worker_tokens",
                            "coordinator_joules",
                            "worker_joules",
                            "coordinator_usd",
                            "worker_usd",
                        ],
                        &w,
                    )?;
                    tr.decisions.push(Decision {
                        ts: nonneg(&t, "ts", &w)?,
                        request: t.get("request").and_then(|v| v.as_str()).map(str::to_string),
                        worker,
                        router_us: nonneg(&t, "router_us", &w)?,
                        worker_us: opt_nonneg(&t, "worker_us", &w)?,
                        coordinator_tokens: opt_nonneg(&t, "coordinator_tokens", &w)?,
                        worker_tokens: opt_nonneg(&t, "worker_tokens", &w)?,
                        coordinator_joules: opt_nonneg(&t, "coordinator_joules", &w)?,
                        worker_joules: opt_nonneg(&t, "worker_joules", &w)?,
                        coordinator_usd: opt_nonneg(&t, "coordinator_usd", &w)?,
                        worker_usd: opt_nonneg(&t, "worker_usd", &w)?,
                    });
                }
                other => return Err(format!("{w}: kind '{other}' is not 'snapshot' or 'decision'")),
            }
        }
        Ok(tr)
    }

    /// Every worker named by a snapshot or a decision, in first-seen order: a worker that was never chosen still counts.
    fn workers(&self) -> Vec<String> {
        let mut v: Vec<String> = Vec::new();
        for w in self.snapshots.iter().map(|x| &x.worker).chain(self.decisions.iter().map(|x| &x.worker)) {
            if !v.contains(w) {
                v.push(w.clone());
            }
        }
        v
    }
}

/// Gini coefficient of non-negative loads (0 equal, `(n-1)/n` when one takes everything); `None` when they sum to zero.
pub fn gini(x: &[f64]) -> Option<f64> {
    let total: f64 = x.iter().sum();
    if x.is_empty() || total <= 0.0 {
        return None;
    }
    let mut v = x.to_vec();
    v.sort_by(|a, c| a.total_cmp(c));
    let n = v.len() as f64;
    let weighted: f64 = v.iter().enumerate().map(|(k, w)| (k as f64 + 1.0) * w).sum();
    Some(2.0 * weighted / (n * total) - (n + 1.0) / n)
}

/// Largest share of the total and the index of the worker holding it; `None` when the loads sum to zero.
pub fn max_share(x: &[f64]) -> Option<(f64, usize)> {
    let total: f64 = x.iter().sum();
    let (k, m) = x.iter().enumerate().max_by(|a, c| a.1.total_cmp(c.1))?;
    (total > 0.0).then(|| (m / total, k))
}

/// Alarm 7, load concentration (Peter): the largest share and the Gini coefficient of the work across workers, above the
/// stated band. Measures: decisions routed per worker (a worker never chosen counts as zero), and the per-worker mean of
/// each snapshot field. Minimum evidence per measure: at least 2 workers and `MIN_SAMPLE` observations, and a band above
/// the floor `1/N` (a band at or under it would fire on perfect balance). The band is `--max-share` / `--max-gini` or the
/// baseline's; there is no default. Sampling noise is not a gate; for decisions it is printed: under uniform random
/// assignment a share varies by about `Z95 * sqrt((1/N)(1 - 1/N)/n)`.
pub fn load_concentration(trace: Option<&Trace>, bands: Bands) -> Alarm {
    let name = "load concentration";
    let Some(tr) = trace else {
        return alarm(7, name, false, Outcome::need("--router-trace FILE (the router's per-worker snapshots and decisions)"));
    };
    if bands.max_share.is_none() && bands.max_gini.is_none() {
        return alarm(
            7,
            name,
            false,
            Outcome::need("a stated band: --max-share and/or --max-gini (or `bands` in the baseline); no default is assumed"),
        );
    }
    let workers = tr.workers();
    let mut measures: Vec<(String, Vec<String>, Vec<f64>, usize)> = vec![];
    let counts: Vec<f64> = workers.iter().map(|w| tr.decisions.iter().filter(|d| d.worker == *w).count() as f64).collect();
    measures.push(("decisions routed".into(), workers.clone(), counts, tr.decisions.len()));
    let snap_workers: Vec<String> = workers.iter().filter(|w| tr.snapshots.iter().any(|x| x.worker == **w)).cloned().collect();
    type Field = fn(&Snapshot) -> f64;
    let fields: [(&str, Field); 3] = [
        ("mean active_requests", |x| x.active_requests),
        ("mean active_prefill_tokens", |x| x.active_prefill_tokens),
        ("mean active_decode_blocks", |x| x.active_decode_blocks),
    ];
    for (label, get) in fields {
        let loads =
            snap_workers.iter().map(|w| mean(&tr.snapshots.iter().filter(|x| x.worker == *w).map(get).collect::<Vec<_>>())).collect();
        measures.push((label.into(), snap_workers.clone(), loads, tr.snapshots.len()));
    }
    let mut parts = vec![];
    for (label, ws, loads, n_obs) in measures {
        let nw = ws.len();
        let floor = 1.0 / nw.max(1) as f64;
        if nw < 2 {
            parts.push((label, Outcome::need(format!("at least 2 workers; the trace has {nw} for this measure"))));
        } else if n_obs < MIN_SAMPLE {
            parts.push((label, Outcome::need(format!("at least {MIN_SAMPLE} observations; the trace has {n_obs}"))));
        } else if bands.max_share.is_some_and(|b| b <= floor) {
            parts.push((
                label,
                Outcome::need(format!(
                    "a max-share band above 1/N = {floor:.4} for N = {nw} workers; a band at or below it fires on perfect balance"
                )),
            ));
        } else if let (Some((share, k)), Some(g)) = (max_share(&loads), gini(&loads)) {
            let sd = (floor * (1.0 - floor) / n_obs as f64).sqrt();
            let judged = format!(
                "stated band: max share <= {}, Gini <= {}; N = {nw} workers, floor 1/N = {floor:.4}, Gini ceiling {:.4}, {n_obs} observation(s){}",
                bands.max_share.map_or("unstated".into(), |b| format!("{b}")),
                bands.max_gini.map_or("unstated".into(), |b| format!("{b}")),
                (nw as f64 - 1.0) / nw as f64,
                if label == "decisions routed" { format!("; under uniform random assignment a share varies by about +-{:.4}", Z95 * sd) } else { String::new() }
            );
            let (over_share, over_gini) = (bands.max_share.is_some_and(|b| share > b), bands.max_gini.is_some_and(|b| g > b));
            parts.push((
                label,
                if over_share || over_gini {
                    Outcome::fired(format!("worker '{}' holds {:.1}% of the work, Gini {g:.4}", ws[k], share * 100.0), judged)
                } else {
                    Outcome::quiet(format!("largest share {:.1}%, Gini {g:.4}; {judged}", share * 100.0))
                },
            ));
        } else {
            parts.push((label, Outcome::need("a nonzero total load")));
        }
    }
    settle(7, name, false, parts, "no workers in the trace")
}

/// Alarm 8, coordinator overhead (Dilbert): the coordinator's share of `coordinator / (coordinator + workers)` for time
/// (`router_us` against `worker_us`), tokens, joules and dollars, above the stated band `--coordinator-share`. Each share is
/// judged only from decisions that carry both sides, and needs `MIN_SAMPLE` of them; a trace without a side leaves that
/// share unevaluated, named. Replaying the trace through `pgn-mocker` against the best fixed assignment is not done here.
pub fn coordinator_overhead(trace: Option<&Trace>, bands: Bands) -> Alarm {
    let name = "coordinator overhead";
    let Some(tr) = trace else {
        return alarm(8, name, false, Outcome::need("--router-trace FILE (decisions with the coordinator's and the workers' side)"));
    };
    let Some(band) = bands.coordinator_share else {
        return alarm(
            8,
            name,
            false,
            Outcome::need("a stated band: --coordinator-share (or `bands` in the baseline); no default is assumed"),
        );
    };
    type Dim = fn(&Decision) -> Option<(f64, f64)>;
    let dims: [(&str, &str, Dim); 4] = [
        ("time", "router_us and worker_us", |d| Some((d.router_us, d.worker_us?))),
        ("tokens", "coordinator_tokens and worker_tokens", |d| Some((d.coordinator_tokens?, d.worker_tokens?))),
        ("joules", "coordinator_joules and worker_joules", |d| Some((d.coordinator_joules?, d.worker_joules?))),
        ("dollars", "coordinator_usd and worker_usd", |d| Some((d.coordinator_usd?, d.worker_usd?))),
    ];
    let mut parts = vec![];
    for (label, fields, get) in dims {
        let pairs: Vec<(f64, f64)> = tr.decisions.iter().filter_map(get).collect();
        if pairs.len() < MIN_SAMPLE {
            parts.push((
                label.to_string(),
                Outcome::need(format!("at least {MIN_SAMPLE} decisions carrying {fields}; the trace has {}", pairs.len())),
            ));
            continue;
        }
        let (c, w) = (pairs.iter().map(|p| p.0).sum::<f64>(), pairs.iter().map(|p| p.1).sum::<f64>());
        if c + w <= 0.0 {
            parts.push((label.to_string(), Outcome::need("a nonzero total")));
            continue;
        }
        let share = c / (c + w);
        let judged = format!(
            "stated band: coordinator share <= {band}; {} decision(s) with both sides; coordinator {c} against workers {w}",
            pairs.len()
        );
        parts.push((
            label.to_string(),
            if share > band {
                Outcome::fired(format!("the coordinator takes {:.1}% of {label}", share * 100.0), judged)
            } else {
                Outcome::quiet(format!("coordinator share {:.1}%; {judged}", share * 100.0))
            },
        ));
    }
    settle(8, name, false, parts, "no decisions in the trace")
}

// ---- promotions (alarm 9) -------------------------------------------------------------------------------

/// The held-out evidence a promotion cites at its new level.
#[derive(Clone, Debug, PartialEq)]
pub enum Evidence {
    /// `evidence_level_heldout` absent or null.
    Absent,
    /// A bare assertion: true means "there is such evidence", false that there is none.
    Asserted(bool),
    /// Ids of held-out items or runs at the new level.
    Ids(Vec<String>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Promotion {
    /// An arm, worker, expert or claim, as the producer names it (`arm:fold-a`, `worker:w3`).
    pub subject: String,
    pub from_level: String,
    pub to_level: String,
    pub evidence: Evidence,
    /// The level the evidence was gathered at, when stated: evidence at the old level is inherited, not earned.
    pub evidence_level: Option<String>,
    pub ts: Option<String>,
}

fn level_of(t: &T, k: &str, w: &str) -> Res<String> {
    match t.get(k) {
        Some(v) if v.as_str().is_some() => Ok(v.as_str().unwrap_or_default().to_string()),
        Some(v) if v.as_num_text().is_some() => Ok(v.as_num_text().unwrap_or_default().to_string()),
        _ => Err(format!("{w}: '{k}' must be a string or a number")),
    }
}

/// Parses the promotions NDJSON (format in `docs/MONITOR.md`), strict like the router trace.
pub fn parse_promotions(text: &str) -> Res<Vec<Promotion>> {
    let mut out = vec![];
    for (n, t) in ndjson(text, "promotions")? {
        let w = format!("promotions line {n}");
        crate::term::only(&t, &["subject", "from_level", "to_level", "evidence_level_heldout", "evidence_level", "ts"], &w)?;
        let evidence = match t.get("evidence_level_heldout") {
            None | Some(T::Nb) => Evidence::Absent,
            Some(v) if v.as_bool().is_some() => Evidence::Asserted(v.as_bool().unwrap_or(false)),
            Some(v) => Evidence::Ids(
                v.as_arr()
                    .ok_or(format!("{w}: 'evidence_level_heldout' must be a bool, a list of ids or null"))?
                    .iter()
                    .map(|x| x.as_str().map(str::to_string).ok_or(format!("{w}: evidence ids must be strings")))
                    .collect::<Res<Vec<_>>>()?,
            ),
        };
        out.push(Promotion {
            subject: str_of(&t, "subject", &w)?,
            from_level: level_of(&t, "from_level", &w)?,
            to_level: level_of(&t, "to_level", &w)?,
            evidence,
            evidence_level: t.get("evidence_level").filter(|v| **v != T::Nb).map(|_| level_of(&t, "evidence_level", &w)).transpose()?,
            ts: t.get("ts").and_then(|v| v.as_str()).map(str::to_string),
        });
    }
    Ok(out)
}

/// Alarm 9, unearned promotion (Peter): a promotion whose held-out evidence at the NEW level is absent: no
/// `evidence_level_heldout`, `false`, an empty id list, or an `evidence_level` that is not the `to_level` (evidence from the
/// old level is inherited, which is the mistake the rule exists to stop). Minimum evidence: the promotions file. It is a rule
/// over each record, not a statistic, so there is no noise; an asserted `true` or a list of ids is taken as stated and is
/// not resolved against any held-out store.
pub fn unearned_promotion(promotions: Option<&[Promotion]>) -> Alarm {
    let name = "unearned promotion";
    let Some(ps) = promotions else { return alarm(9, name, false, Outcome::need("--promotions FILE (one promotion per line)")) };
    let judged = format!("a rule over each of {} promotion record(s), no noise: held-out evidence at the new level must be present; an asserted true or listed ids are taken as stated, not resolved", ps.len());
    let bad: Vec<String> = ps
        .iter()
        .filter_map(|p| {
            let why = match (&p.evidence, &p.evidence_level) {
                (_, Some(l)) if *l != p.to_level => {
                    format!("its evidence is from level '{l}', not the new level '{}': inherited", p.to_level)
                }
                (Evidence::Absent, _) => "no evidence_level_heldout".into(),
                (Evidence::Asserted(false), _) => "evidence_level_heldout is false".into(),
                (Evidence::Ids(v), _) if v.is_empty() => "evidence_level_heldout lists no ids".into(),
                _ => return None,
            };
            Some(format!(
                "{}: {} -> {}{}: {why}",
                p.subject,
                p.from_level,
                p.to_level,
                p.ts.as_ref().map_or(String::new(), |t| format!(" at {t}"))
            ))
        })
        .collect();
    alarm(9, name, false, if bad.is_empty() { Outcome::quiet(judged) } else { Outcome::fired(bad.join("\n"), judged) })
}

// ---- the capability manifest (alarm 10) -----------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Capability {
    pub capability: String,
    pub budget_line: Option<String>,
    pub meter: Option<String>,
    pub eval: Option<String>,
    /// Tokens the capability's description adds to every context, when stated.
    pub context_tokens: Option<f64>,
}

impl Capability {
    /// The names of the three things a capability must have (DESIGN-LAWS.md section 4) that this entry lacks or leaves empty.
    fn missing(&self) -> Vec<&'static str> {
        let blank = |x: &Option<String>| x.as_ref().map_or(true, |v| v.trim().is_empty());
        [("budget_line", blank(&self.budget_line)), ("meter", blank(&self.meter)), ("eval", blank(&self.eval))]
            .into_iter()
            .filter(|(_, m)| *m)
            .map(|(k, _)| k)
            .collect()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Manifest {
    pub capabilities: Vec<Capability>,
}

impl Manifest {
    /// Parses the capability manifest YAML (format in `docs/MONITOR.md`): `capabilities:` a list of mappings with
    /// `capability` (required) and `budget_line`, `meter`, `eval`, `context_tokens`. An entry may omit the three guards (that
    /// is what alarm 10 reports); a duplicate name or an unknown key is refused.
    pub fn parse(text: &str) -> Res<Manifest> {
        let t = parse_yaml_text(text)?;
        crate::term::only(&t, &["capabilities"], "manifest")?;
        let mut out: Vec<Capability> = vec![];
        for (n, c) in t.get("capabilities").and_then(|v| v.as_arr()).ok_or("manifest: 'capabilities' must be a list")?.iter().enumerate() {
            let w = format!("manifest capability #{}", n + 1);
            crate::term::only(c, &["capability", "budget_line", "meter", "eval", "context_tokens"], &w)?;
            let text = |k: &str| match c.get(k) {
                None | Some(T::Nb) => Ok(None),
                Some(v) => v.as_str().map(|x| Some(x.to_string())).ok_or(format!("{w}: '{k}' must be a string")),
            };
            let cap = Capability {
                capability: str_of(c, "capability", &w)?,
                budget_line: text("budget_line")?,
                meter: text("meter")?,
                eval: text("eval")?,
                context_tokens: opt_nonneg(c, "context_tokens", &w)?,
            };
            if out.iter().any(|x| x.capability == cap.capability) {
                return Err(format!("manifest: capability '{}' is listed twice", cap.capability));
            }
            out.push(cap);
        }
        Ok(Manifest { capabilities: out })
    }
}

/// Alarm 10, capability creep (Zawinski): the manifest grew against the baseline without a matching entry. Fires for a
/// capability that is new since the baseline, or whose `context_tokens` rose, while its entry lacks a `budget_line`, a `meter`
/// or an `eval`. Minimum evidence: the manifest, and a baseline that froze a manifest (`monitor baseline --manifest`); without
/// the baseline growth cannot be seen. The eval is checked to be named, not to exist or to pass. Growth that has all three is
/// not an alarm; the sizes are printed so the Jevons observation of alarm 3 can be read next to them.
pub fn capability_creep(manifest: Option<&Manifest>, base: Option<&Baseline>) -> Alarm {
    let name = "capability creep";
    let Some(m) = manifest else { return alarm(10, name, false, Outcome::need("--manifest FILE (the capability manifest)")) };
    let Some(frozen) = base.and_then(|b| b.capabilities.as_ref()) else {
        return alarm(
            10,
            name,
            false,
            Outcome::need("--baseline FILE that froze a manifest (monitor baseline --manifest FILE): growth is measured against it"),
        );
    };
    let tokens = |v: &mut dyn Iterator<Item = Option<f64>>| v.map(|x| x.unwrap_or(0.0)).sum::<f64>();
    let (before, after) =
        (tokens(&mut frozen.iter().map(|c| c.context_tokens)), tokens(&mut m.capabilities.iter().map(|c| c.context_tokens)));
    let judged = format!(
        "baseline manifest: {} capabilit{}, {before} description token(s); now {}, {after}; every new or larger capability must name a budget_line, a meter and an eval (named, not run)",
        frozen.len(),
        if frozen.len() == 1 { "y" } else { "ies" },
        m.capabilities.len()
    );
    let mut bad = vec![];
    for c in &m.capabilities {
        let was = frozen.iter().find(|x| x.capability == c.capability);
        let grew = match was {
            None => Some("new since the baseline".to_string()),
            Some(x) if c.context_tokens.unwrap_or(0.0) > x.context_tokens.unwrap_or(0.0) => {
                Some(format!("context cost up from {} to {} tokens", x.context_tokens.unwrap_or(0.0), c.context_tokens.unwrap_or(0.0)))
            }
            Some(_) => None,
        };
        let missing = c.missing();
        if let (Some(g), false) = (grew, missing.is_empty()) {
            bad.push(format!("{}: {g}, with no {}", c.capability, missing.join(", no ")));
        }
    }
    alarm(10, name, false, if bad.is_empty() { Outcome::quiet(judged) } else { Outcome::fired(bad.join("\n"), judged) })
}

// ---- running all ten, and the report --------------------------------------------------------------------

/// Everything `check` can read. A missing input leaves its alarms `InsufficientEvidence` naming it.
pub struct Inputs<'a> {
    pub records: &'a [RunRecord],
    pub baseline: Option<&'a Baseline>,
    pub trace: Option<&'a Trace>,
    pub job: Option<&'a Job>,
    pub manifest: Option<&'a Manifest>,
    pub promotions: Option<&'a [Promotion]>,
    /// Bands stated on the command line; they win over the baseline's.
    pub bands: Bands,
    /// The quality metric (alarm 6).
    pub metric: &'a str,
    pub width: Width,
}

/// The ten alarms, in the order of DESIGN-LAWS.md section 6.
pub fn check(inp: &Inputs) -> Vec<Alarm> {
    let bands = inp.bands.or(inp.baseline.map_or(Bands::default(), |b| b.bands));
    vec![
        scaling_regression(inp.records, inp.baseline),
        calibration_drift(inp.records, inp.baseline),
        budget_pressure(inp.records, inp.job, inp.width),
        critical_path_slip(inp.records, inp.job),
        exactness(inp.records),
        quality(inp.records, inp.baseline, inp.job, inp.metric),
        load_concentration(inp.trace, bands),
        coordinator_overhead(inp.trace, bands),
        unearned_promotion(inp.promotions),
        capability_creep(inp.manifest, inp.baseline),
    ]
}

/// 2 when any alarm fired; else 3 when `strict` and anything could not be evaluated (an alarm with insufficient evidence, or
/// a subject left in its notes); else 0. Without `strict`, insufficient evidence is reported and does not change the code.
pub fn exit_code(alarms: &[Alarm], strict: bool) -> i32 {
    if alarms.iter().any(|a| matches!(a.outcome, Outcome::Fired { .. })) {
        2
    } else if strict && alarms.iter().any(|a| matches!(a.outcome, Outcome::InsufficientEvidence { .. }) || !a.notes.is_empty()) {
        3
    } else {
        0
    }
}

fn indent(x: &str) -> String {
    x.lines().map(|l| format!("    {l}\n")).collect()
}

pub fn render_report(alarms: &[Alarm], records: usize, given: &[(&str, bool)]) -> String {
    let have: Vec<&str> = given.iter().filter(|g| g.1).map(|g| g.0).collect();
    let lack: Vec<&str> = given.iter().filter(|g| !g.1).map(|g| g.0).collect();
    let mut out = format!(
        "monitor check: {records} record(s); inputs given: {}; not given: {}\n\n",
        if have.is_empty() { "records only".to_string() } else { have.join(", ") },
        if lack.is_empty() { "none".to_string() } else { lack.join(", ") }
    );
    for a in alarms {
        match &a.outcome {
            Outcome::Fired { evidence, noise_judged_against } => out.push_str(&format!(
                "alarm {:>2} {}: FIRED\n  evidence:\n{}  judged against:\n{}",
                a.id,
                a.name,
                indent(evidence),
                indent(noise_judged_against)
            )),
            Outcome::Quiet { noise_judged_against } => {
                out.push_str(&format!("alarm {:>2} {}: quiet\n  judged against:\n{}", a.id, a.name, indent(noise_judged_against)))
            }
            Outcome::InsufficientEvidence { need } => {
                out.push_str(&format!("alarm {:>2} {}: INSUFFICIENT EVIDENCE\n  need:\n{}", a.id, a.name, indent(need)))
            }
        }
    }
    let count = |p: fn(&Outcome) -> bool| alarms.iter().filter(|a| p(&a.outcome)).count();
    out.push_str(&format!(
        "\nsummary: {} fired, {} quiet, {} insufficient evidence\n",
        count(|o| matches!(o, Outcome::Fired { .. })),
        count(|o| matches!(o, Outcome::Quiet { .. })),
        count(|o| matches!(o, Outcome::InsufficientEvidence { .. }))
    ));
    let carried: Vec<String> = alarms.iter().filter(|a| a.seeds_caveat).map(|a| a.id.to_string()).collect();
    out.push_str(&format!("caveat (alarms {}, which read runs of one arm): {NOT_INDEPENDENT}\n", carried.join(", ")));
    let mut unseen = vec![];
    for a in alarms {
        if let Outcome::InsufficientEvidence { need } = &a.outcome {
            unseen.push(format!("alarm {} {} (whole alarm): {}", a.id, a.name, need.replace('\n', "; ")));
        }
        unseen.extend(a.notes.iter().map(|n| format!("alarm {} {}: {}", a.id, a.name, n.replace('\n', "; "))));
    }
    if unseen.is_empty() {
        out.push_str("could not evaluate: nothing\n");
    } else {
        out.push_str("could not evaluate:\n");
        for u in unseen {
            out.push_str(&format!("  {u}\n"));
        }
    }
    out
}

fn state(a: &Alarm) -> &'static str {
    match a.outcome {
        Outcome::Fired { .. } => "fired",
        Outcome::Quiet { .. } => "quiet",
        Outcome::InsufficientEvidence { .. } => "insufficient",
    }
}

/// The alarms as one JSON document: state, evidence, what it was judged against, what it needs, and its notes.
pub fn alarms_json(alarms: &[Alarm], code: i32) -> String {
    let rows = alarms.iter().map(|a| {
        let base = obj().with("id", i(i64::from(a.id))).with("name", s(a.name)).with("state", s(state(a)));
        let base = match &a.outcome {
            Outcome::Fired { evidence, noise_judged_against } => {
                base.with("evidence", s(evidence)).with("noise_judged_against", s(noise_judged_against))
            }
            Outcome::Quiet { noise_judged_against } => base.with("noise_judged_against", s(noise_judged_against)),
            Outcome::InsufficientEvidence { need } => base.with("need", s(need)),
        };
        base.with("notes", arr(a.notes.iter().map(s).collect()))
    });
    format!("{}\n", canonical(&obj().with("exit_code", i(i64::from(code))).with("alarms", arr(rows.collect()))))
}

// ---- exports: Prometheus text exposition, OTLP/HTTP JSON, usage events ----------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Gauge,
    Counter,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub labels: Vec<(String, String)>,
    pub value: f64,
    /// When the reading was taken (unix nanoseconds), where the record says; OTLP falls back to the export time.
    pub ts_ns: Option<i128>,
}

/// One metric family: every sample of a name, so the text format can keep them together under one HELP and TYPE.
#[derive(Clone, Debug, PartialEq)]
pub struct Family {
    pub name: String,
    pub help: String,
    pub kind: Kind,
    /// UCUM unit for OTLP ("s", "J", or empty when dimensionless: "1" would make Prometheus's OTLP receiver append `_ratio`).
    pub unit: &'static str,
    pub samples: Vec<Sample>,
}

fn valid_metric_name(n: &str) -> bool {
    let mut c = n.chars();
    c.next().is_some_and(|x| x.is_ascii_alphabetic() || x == '_' || x == ':')
        && c.all(|x| x.is_ascii_alphanumeric() || x == '_' || x == ':')
}

fn valid_label_name(n: &str) -> bool {
    let mut c = n.chars();
    c.next().is_some_and(|x| x.is_ascii_alphabetic() || x == '_')
        && c.all(|x| x.is_ascii_alphanumeric() || x == '_')
        && !n.starts_with("__")
}

/// Label values escape backslash, double quote and newline; HELP text escapes backslash and newline.
fn escape_label(v: &str) -> String {
    v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

fn escape_help(v: &str) -> String {
    v.replace('\\', "\\\\").replace('\n', "\\n")
}

fn prom_value(x: f64) -> String {
    if x.is_nan() {
        "NaN".into()
    } else if x.is_infinite() {
        (if x > 0.0 { "+Inf" } else { "-Inf" }).into()
    } else {
        format!("{x}")
    }
}

/// The Prometheus text exposition format (version 0.0.4) of `families`: one `# HELP` and `# TYPE` per family, then one
/// sample per line, a family's samples together. Refuses a metric or label name the format does not allow.
pub fn render_prometheus(families: &[Family]) -> Res<String> {
    let mut out = String::new();
    for fam in families {
        if !valid_metric_name(&fam.name) {
            return Err(format!("metric name '{}' is not [a-zA-Z_:][a-zA-Z0-9_:]*", fam.name));
        }
        out.push_str(&format!(
            "# HELP {} {}\n# TYPE {} {}\n",
            fam.name,
            escape_help(&fam.help),
            fam.name,
            if fam.kind == Kind::Counter { "counter" } else { "gauge" }
        ));
        for sm in &fam.samples {
            let labels: Res<Vec<String>> = sm
                .labels
                .iter()
                .map(|(k, v)| {
                    if valid_label_name(k) {
                        Ok(format!("{k}=\"{}\"", escape_label(v)))
                    } else {
                        Err(format!("label name '{k}' is not allowed"))
                    }
                })
                .collect();
            let labels = labels?;
            if labels.is_empty() {
                out.push_str(&format!("{} {}\n", fam.name, prom_value(sm.value)));
            } else {
                out.push_str(&format!("{}{{{}}} {}\n", fam.name, labels.join(","), prom_value(sm.value)));
            }
        }
    }
    Ok(out)
}

/// Days since 1970-01-01 of a civil date (Howard Hinnant's algorithm, the inverse of `record::rfc3339_micros`').
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// Unix nanoseconds of `YYYY-MM-DDTHH:MM:SS[.fraction]Z`; `None` for anything else (the harness writes this form only).
pub fn epoch_nanos(ts: &str) -> Option<i128> {
    let (date, rest) = ts.split_once('T')?;
    let rest = rest.strip_suffix('Z')?;
    let mut d = date.split('-').map(|x| x.parse::<i64>().ok());
    let (y, m, day) = (d.next()??, d.next()??, d.next()??);
    let (hms, frac) = rest.split_once('.').unwrap_or((rest, ""));
    let mut t = hms.split(':').map(|x| x.parse::<i64>().ok());
    let (hh, mm, ss) = (t.next()??, t.next()??, t.next()??);
    if !(1..=12).contains(&m) || !(1..=31).contains(&day) || hh > 23 || mm > 59 || ss > 60 || d.next().is_some() || t.next().is_some() {
        return None;
    }
    let digits: String = frac.chars().take(9).collect();
    if !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let nanos: i128 = format!("{digits:0<9}").parse().ok()?;
    Some((i128::from(days_from_civil(y, m, day)) * 86_400 + i128::from(hh * 3600 + mm * 60 + ss)) * 1_000_000_000 + nanos)
}

/// Adds a sample to the family of that name, creating the family at its first sample.
fn push(
    fams: &mut Vec<Family>,
    (name, help, kind, unit): (&str, &str, Kind, &'static str),
    labels: Vec<(String, String)>,
    value: f64,
    ts_ns: Option<i128>,
) {
    let sample = Sample { labels, value, ts_ns };
    match fams.iter_mut().find(|f| f.name == name) {
        Some(f) => f.samples.push(sample),
        None => fams.push(Family { name: name.into(), help: help.into(), kind, unit, samples: vec![sample] }),
    }
}

/// The run records as metric families: one sample per record (labelled job, arm, seed, cloud, hardware) for seconds, exit
/// code, measured joules, metered cost in minor units and every numeric metric, and a counter of runs per outcome. A reading
/// the record does not have produces no sample, never a zero.
pub fn record_families(records: &[RunRecord]) -> Vec<Family> {
    let mut fams: Vec<Family> = vec![];
    for r in records {
        let ts = epoch_nanos(&r.started_at);
        let l = vec![
            ("job".to_string(), r.job.clone()),
            ("arm".to_string(), r.arm.clone()),
            ("seed".to_string(), r.seed.map_or("none".to_string(), |n| n.to_string())),
            ("cloud".to_string(), r.cloud.clone()),
            ("hardware".to_string(), hw_of(r)),
        ];
        let g = |fams: &mut Vec<Family>, name: &str, help: &str, unit: &'static str, v: f64| {
            push(fams, (name, help, Kind::Gauge, unit), l.clone(), v, ts)
        };
        g(&mut fams, "webtrain_run_in_container_seconds", "Seconds the arm ran in its container or process.", "s", r.in_container_s);
        g(&mut fams, "webtrain_run_startup_seconds", "Billed startup seconds of the run.", "s", r.startup_s);
        g(&mut fams, "webtrain_run_idle_seconds", "Billed idle seconds of the run.", "s", r.idle_s);
        g(&mut fams, "webtrain_run_exit_code", "Exit code of the arm (0 is success).", "", r.exit_code as f64);
        if let Some(t) = ts {
            g(&mut fams, "webtrain_run_started_timestamp_seconds", "Unix time the run started.", "s", (t / 1_000_000_000) as f64);
        }
        if let Some(e) = r.energy.as_ref().filter(|e| e.is_measured()) {
            g(
                &mut fams,
                "webtrain_run_energy_joules",
                "Measured energy of the run in joules (a reading, before PUE).",
                "J",
                e.total_joules,
            );
        }
        if let Some(m) = r.metered_money() {
            let mut ml = l.clone();
            ml.push(("asset".into(), m.asset.label()));
            let help = "Metered cost of the run in minor units of the labelled asset (a cost, never a meter).";
            push(&mut fams, ("webtrain_run_cost_minor_units", help, Kind::Gauge, ""), ml, m.amount.to_f64_lossy(), ts);
        }
        for (k, v) in &r.metrics {
            let mut ml = l.clone();
            ml.push(("metric".into(), k.clone()));
            let help = "A numeric metric the arm reported (PTYK_METRICS), named by the metric label.";
            push(&mut fams, ("webtrain_run_metric", help, Kind::Gauge, ""), ml, *v, ts);
        }
        // The dataset provenance as an info gauge (value 1, the facts in the labels), only for a run whose record carries one.
        if let Some(d) = &r.dataset {
            let mut dl = l.clone();
            dl.push(("dataset_ref".into(), d.id.clone()));
            dl.push(("dataset_revision".into(), d.revision.clone()));
            for (k, v) in [
                ("licence_class", d.licence.as_ref().map(|(_, c)| c.as_str())),
                ("dataset_source", d.source.as_deref()),
                ("sources_sha256", d.sources_sha256.as_deref()),
            ] {
                dl.extend(v.map(|v| (k.to_string(), v.to_string())));
            }
            let help = "The dataset a run was entitled to read, as labels (ref, pinned revision, licence class, source, sources.json hash); always 1.";
            push(&mut fams, ("webtrain_run_dataset_info", help, Kind::Gauge, ""), dl, 1.0, ts);
        }
        let outcome = if r.exit_code == 0 { "ok" } else { "failed" };
        let ol = vec![("job".to_string(), r.job.clone()), ("arm".to_string(), r.arm.clone()), ("outcome".to_string(), outcome.to_string())];
        let seen = fams.iter_mut().find(|f| f.name == "webtrain_runs_total").and_then(|f| f.samples.iter_mut().find(|x| x.labels == ol));
        match seen {
            Some(x) => x.value += 1.0,
            None => push(
                &mut fams,
                ("webtrain_runs_total", "Runs in the record directory, by job, arm and outcome.", Kind::Counter, ""),
                ol,
                1.0,
                None,
            ),
        }
    }
    fams
}

/// The alarms as gauges for the same textfile: `webtrain_monitor_alarm_fired` (1 when fired) and
/// `webtrain_monitor_alarm_evaluated` (0 when the evidence was insufficient, so a silent alarm is not read as a quiet one).
pub fn alarm_families(alarms: &[Alarm]) -> Vec<Family> {
    let mk = |name: &str, help: &str, pick: fn(&Alarm) -> f64| Family {
        name: name.into(),
        help: help.into(),
        kind: Kind::Gauge,
        unit: "",
        samples: alarms
            .iter()
            .map(|a| Sample {
                labels: vec![("alarm".into(), a.id.to_string()), ("name".into(), a.name.replace(' ', "_"))],
                value: pick(a),
                ts_ns: None,
            })
            .collect(),
    };
    vec![
        mk("webtrain_monitor_alarm_fired", "1 when the lifecycle monitor alarm fired in the last check.", |a| {
            f64::from(u8::from(matches!(a.outcome, Outcome::Fired { .. })))
        }),
        mk(
            "webtrain_monitor_alarm_evaluated",
            "0 when the alarm had insufficient evidence in the last check, so quiet is not implied.",
            |a| f64::from(u8::from(!matches!(a.outcome, Outcome::InsufficientEvidence { .. }))),
        ),
    ]
}

/// The families as an OTLP/HTTP JSON `ExportMetricsServiceRequest` (the body for `POST /v1/metrics` of the collector in
/// `telemetry/otel-collector-config.yaml`): int64 fields as strings, `asDouble` values, gauges and monotonic cumulative sums.
/// Samples with a non-finite value are left out (proto JSON spells them as strings the collector's parser may refuse).
/// `now_ns` stamps the samples that carry no time of their own.
pub fn render_otlp(families: &[Family], now_ns: i128) -> String {
    let attr = |k: &str, v: &str| obj().with("key", s(k)).with("value", obj().with("stringValue", s(v)));
    let metrics = families.iter().map(|fam| {
        let points = fam.samples.iter().filter(|x| x.value.is_finite()).map(|x| {
            obj()
                .with("attributes", arr(x.labels.iter().map(|(k, v)| attr(k, v)).collect()))
                .with("timeUnixNano", s(x.ts_ns.unwrap_or(now_ns).to_string()))
                .with("asDouble", f(x.value))
        });
        let points = arr(points.collect());
        let body = match fam.kind {
            Kind::Gauge => obj().with("gauge", obj().with("dataPoints", points)),
            Kind::Counter => {
                obj().with("sum", obj().with("aggregationTemporality", i(2)).with("isMonotonic", b(true)).with("dataPoints", points))
            }
        };
        body.with("name", s(&fam.name)).with("description", s(&fam.help)).with("unit", s(fam.unit))
    });
    let scope = obj()
        .with("scope", obj().with("name", s("webtrain-harness.monitor")).with("version", s(env!("CARGO_PKG_VERSION"))))
        .with("metrics", arr(metrics.collect()));
    let resource = obj().with("attributes", arr(vec![attr("service.name", "webtrain-harness")]));
    format!(
        "{}\n",
        canonical(&obj().with("resourceMetrics", arr(vec![obj().with("resource", resource).with("scopeMetrics", arr(vec![scope]))])))
    )
}

/// One usage record per run as NDJSON (`usage::usage_for`, the shape OpenMeter would ingest), and the runs it could not key.
/// Nothing is sent: this is the file the metering path would be handed. `vcpus` and `kg_co2e_per_kwh` are what the caller
/// states; without them a CPU run has no seconds event and no carbon event is made (an unknown reading is no event).
pub fn export_usage(records: &[RunRecord], tenant: &str, vcpus: Option<u32>, kg_co2e_per_kwh: Option<f64>) -> (String, Vec<String>) {
    let (mut out, mut skipped) = (String::new(), vec![]);
    for r in records {
        match usage::usage_for(r, tenant, vcpus, None, kg_co2e_per_kwh) {
            Ok(u) => out.push_str(&format!("{}\n", canonical(&u.to_term()))),
            Err(e) => skipped.push(format!("{} {}: {e}", r.arm, record::seed_label(r.seed))),
        }
    }
    (out, skipped)
}

// ---- the command line -----------------------------------------------------------------------------------

fn flag_band(flag: &dyn Fn(&str) -> Option<String>, name: &str) -> Res<Option<f64>> {
    flag(name).map(|v| v.parse::<f64>().map_err(|_| format!("--{name}: expected a number in (0, 1], got '{v}'"))).transpose()
}

fn bands_from(flag: &dyn Fn(&str) -> Option<String>) -> Res<Bands> {
    Bands {
        max_share: flag_band(flag, "max-share")?,
        max_gini: flag_band(flag, "max-gini")?,
        coordinator_share: flag_band(flag, "coordinator-share")?,
    }
    .validated()
}

fn read(path: &str) -> Res<String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

/// Writes `text` to `dir/name` through a temporary file and a rename, so a collector never reads half a file.
fn write_atomic(dir: &Path, name: &str, text: &str) -> Res<()> {
    let (tmp, dest) = (dir.join(format!(".{name}.tmp")), dir.join(name));
    std::fs::write(&tmp, text).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &dest).map_err(|e| format!("{}: {e}", dest.display()))
}

/// `monitor check|baseline|export`: the flags are read through `flag` (the last value of `--name`) and `has` (a switch).
/// Returns the exit code: for `check` 0, 2 or 3 (see [`exit_code`]); for the others 0. An unreadable input is an `Err`.
pub fn run(sub: &str, flag: &dyn Fn(&str) -> Option<String>, has: &dyn Fn(&str) -> bool) -> Res<i32> {
    let need = |name: &str| flag(name).ok_or(format!("--{name} is required"));
    let job = flag("spec").map(|p| load_job(&p)).transpose()?;
    let metric = flag("metric").or_else(|| job.as_ref().map(|j| j.quality.metric.clone())).unwrap_or_else(|| "bits_per_byte".into());
    match sub {
        "check" => {
            let records = record::load_records(Path::new(&need("records")?))?;
            let baseline = flag("baseline").map(|p| Baseline::load(&p)).transpose()?;
            let trace = flag("router-trace").map(|p| Trace::parse(&read(&p)?)).transpose()?;
            let manifest = flag("manifest").map(|p| Manifest::parse(&read(&p)?)).transpose()?;
            let promotions = flag("promotions").map(|p| parse_promotions(&read(&p)?)).transpose()?;
            let width = match flag("period").as_deref().unwrap_or("day") {
                "day" => Width::Day,
                "month" => Width::Month,
                other => return Err(format!("--period: '{other}' is not day or month")),
            };
            let alarms = check(&Inputs {
                records: &records,
                baseline: baseline.as_ref(),
                trace: trace.as_ref(),
                job: job.as_ref(),
                manifest: manifest.as_ref(),
                promotions: promotions.as_deref(),
                bands: bands_from(flag)?,
                metric: &metric,
                width,
            });
            let code = exit_code(&alarms, has("strict"));
            let given = [
                ("baseline", baseline.is_some()),
                ("spec", job.is_some()),
                ("router-trace", trace.is_some()),
                ("manifest", manifest.is_some()),
                ("promotions", promotions.is_some()),
            ];
            let report = render_report(&alarms, records.len(), &given);
            print!("{report}");
            if let Some(out) = flag("out") {
                let dir = Path::new(&out);
                std::fs::create_dir_all(dir).map_err(|e| format!("{out}: {e}"))?;
                write_atomic(dir, "monitor-report.txt", &report)?;
                write_atomic(dir, "monitor-alarms.json", &alarms_json(&alarms, code))?;
                write_atomic(dir, "monitor-alarms.prom", &render_prometheus(&alarm_families(&alarms))?)?;
            }
            Ok(code)
        }
        "baseline" => {
            let records = record::load_records(Path::new(&need("records")?))?;
            let out = need("out")?;
            if Path::new(&out).exists() {
                return Err(format!(
                    "{out} exists: a baseline is a deliberate reference, so it is never overwritten; move or delete it first"
                ));
            }
            let manifest = flag("manifest").map(|p| Manifest::parse(&read(&p)?)).transpose()?;
            let (base, skipped) = freeze(&records, &metric, manifest.as_ref(), bands_from(flag)?)?;
            std::fs::write(&out, format!("{}\n", canonical(&base.to_term()))).map_err(|e| format!("{out}: {e}"))?;
            print!("{}", render_freeze(&base, &skipped, &out));
            Ok(0)
        }
        "export" => {
            let records = record::load_records(Path::new(&need("records")?))?;
            match need("format")?.as_str() {
                "prometheus" => print!("{}", render_prometheus(&record_families(&records))?),
                "otlp-json" => {
                    let unreadable = records.iter().filter(|r| epoch_nanos(&r.started_at).is_none()).count();
                    if unreadable > 0 {
                        eprintln!("note: {unreadable} record(s) have no readable started_at; their samples carry the export time");
                    }
                    let now = epoch_nanos(&rfc3339_micros(SystemTime::now())).unwrap_or(0);
                    print!("{}", render_otlp(&record_families(&records), now));
                }
                "usage" => {
                    let tenant = need("tenant")?;
                    let vcpus = flag("vcpus")
                        .map(|v| v.parse::<u32>().map_err(|_| format!("--vcpus: expected a whole number, got '{v}'")))
                        .transpose()?;
                    let grid = flag("kg-co2e-per-kwh")
                        .map(|v| v.parse::<f64>().map_err(|_| format!("--kg-co2e-per-kwh: expected a number, got '{v}'")))
                        .transpose()?;
                    let (text, skipped) = export_usage(&records, &tenant, vcpus, grid);
                    print!("{text}");
                    for x in skipped {
                        eprintln!("note: no usage record for {x}");
                    }
                }
                other => return Err(format!("--format: '{other}' is not prometheus, otlp-json or usage")),
            }
            Ok(0)
        }
        other => Err(format!("monitor: unknown subcommand '{other}' (check, baseline, export)")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::laws::{amdahl_speedup, usl_capacity};
    use crate::record::{operation_id, Prediction};
    use crate::spec::parse_job;
    use cost_estimate::{Asset, Band, EnergyRecord, Minor, Money};

    const DAY: &str = "2026-10-24";

    /// A successful run of job `j` on 4-core CPU hardware that used `workers` workers for `secs` seconds.
    fn scal(job: &str, workers: u32, secs: f64, n: usize) -> RunRecord {
        let mut r = RunRecord::v2(job, "fold", "fold", n as i64);
        r.profile = "cpu".into();
        r.started_at = format!("{DAY}T00:00:{:02}.000000Z", n % 60);
        r.in_container_s = secs;
        r.labels.push(("workers".into(), workers.to_string()));
        r.seal("log")
    }

    /// Replicated Amdahl runs of known `s` over `ns`, `reps` each, with a small deterministic spread.
    fn amdahl_runs(job: &str, s: f64, ns: &[u32], reps: usize) -> Vec<RunRecord> {
        let mut out = vec![];
        for (k, &w) in ns.iter().enumerate() {
            for rep in 0..reps {
                let t = 100.0 / amdahl_speedup(s, f64::from(w));
                out.push(scal(job, w, t * (1.0 + 0.02 * (rep as f64 - 1.0) * if k % 2 == 0 { 1.0 } else { -1.0 }), out.len()));
            }
        }
        out
    }

    const NS: [u32; 6] = [1, 2, 4, 8, 16, 32];

    fn frozen(records: &[RunRecord]) -> Baseline {
        freeze(records, "bits_per_byte", None, Bands::default()).unwrap().0
    }

    fn fired(a: &Alarm) -> bool {
        matches!(a.outcome, Outcome::Fired { .. })
    }
    fn quiet(a: &Alarm) -> bool {
        matches!(a.outcome, Outcome::Quiet { .. })
    }
    fn insufficient(a: &Alarm) -> Option<&str> {
        match &a.outcome {
            Outcome::InsufficientEvidence { need } => Some(need),
            _ => None,
        }
    }
    fn evidence(a: &Alarm) -> String {
        match &a.outcome {
            Outcome::Fired { evidence, noise_judged_against } => format!("{evidence}\n{noise_judged_against}"),
            Outcome::Quiet { noise_judged_against } => noise_judged_against.clone(),
            Outcome::InsufficientEvidence { need } => need.clone(),
        }
    }

    // ---- alarm 1 ----

    #[test]
    fn scaling_regression_fires_when_s_leaves_the_baseline_interval_and_names_the_noise() {
        let base = frozen(&amdahl_runs("j", 0.1, &NS, 3));
        assert_eq!(base.scaling.len(), 1);
        assert!(base.scaling[0].hi < 0.2 && base.scaling[0].counts.len() == 6);
        let a = scaling_regression(&amdahl_runs("j", 0.5, &NS, 3), Some(&base));
        assert!(fired(&a), "{:?}", a.outcome);
        let t = evidence(&a);
        assert!(
            t.contains("above the baseline interval")
                && t.contains("baseline s = ")
                && t.contains("fewest replicates 3")
                && t.contains("optimistic"),
            "{t}"
        );
    }

    #[test]
    fn scaling_regression_is_quiet_on_the_same_curve_and_on_an_improvement() {
        let base = frozen(&amdahl_runs("j", 0.3, &NS, 3));
        assert!(quiet(&scaling_regression(&amdahl_runs("j", 0.3, &NS, 3), Some(&base))));
        let better = scaling_regression(&amdahl_runs("j", 0.02, &NS, 3), Some(&base));
        assert!(quiet(&better) && evidence(&better).contains("BELOW the baseline interval"), "{:?}", better.outcome);
    }

    #[test]
    fn scaling_regression_needs_a_baseline_four_counts_and_the_same_job() {
        let runs = amdahl_runs("j", 0.1, &NS, 3);
        assert!(insufficient(&scaling_regression(&runs, None)).unwrap().contains("--baseline"));
        let base = frozen(&runs);
        // Three worker counts now: fit_scaling refuses, so no verdict, however bad the numbers.
        let few = amdahl_runs("j", 0.9, &[1, 2, 4], 3);
        assert!(insufficient(&scaling_regression(&few, Some(&base))).unwrap().contains("need at least 4"));
        // A baseline fit with only three counts is refused when it is frozen, and a hand-made one is refused when judged.
        let (thin, skipped) = freeze(&few, "bits_per_byte", None, Bands::default()).unwrap();
        assert!(thin.scaling.is_empty() && skipped.iter().any(|x| x.contains("not frozen")), "{skipped:?}");
        let mut hand = base.clone();
        hand.scaling[0].counts = vec![1, 2, 4];
        assert!(insufficient(&scaling_regression(&runs, Some(&hand))).unwrap().contains("baseline fit has 3"));
        // Another job: the baseline's job has no runs, the current job has no baseline.
        let other = amdahl_runs("k", 0.9, &NS, 3);
        let a = scaling_regression(&other, Some(&base));
        assert!(
            insufficient(&a).unwrap().contains("no successful run") && insufficient(&a).unwrap().contains("no frozen scaling fit"),
            "{a:?}"
        );
    }

    #[test]
    fn a_baseline_survives_a_round_trip_and_refuses_another_format() {
        let (mut base, _) =
            freeze(&amdahl_runs("j", 0.1, &NS, 3), "bits_per_byte", None, Bands { max_share: Some(0.5), ..Bands::default() }).unwrap();
        base.capabilities = Some(vec![CapBase { capability: "a".into(), context_tokens: Some(10.0) }]);
        let back = Baseline::from_term(&parse_json(&canonical(&base.to_term())).unwrap()).unwrap();
        assert_eq!(back, base);
        let bad = canonical(&base.to_term()).replace(BASELINE_FORMAT, "other/9");
        assert!(Baseline::from_term(&parse_json(&bad).unwrap()).unwrap_err().contains("other/9"));
    }

    // ---- alarm 2 ----

    fn predicted(arm: &str, seed: i64, pred_s: f64, meas_s: f64) -> RunRecord {
        let mut est = crate::costmodel::declared_time(
            Some(pred_s),
            None,
            cost_estimate::Subject {
                substrate: Some("rental".into()),
                provider: "verda".into(),
                sku: "H100".into(),
                hardware: "H100".into(),
                count: 1,
            },
        );
        est.total_s = Some(Band::new(pred_s * 0.9, pred_s, pred_s * 1.1).unwrap());
        let mut r = RunRecord::v2("j", arm, "gradient", seed);
        r.started_at = format!("{DAY}T00:01:{:02}.000000Z", seed % 60);
        r.in_container_s = meas_s;
        r.operation_id = Some(operation_id("j", arm, seed, None));
        r.prediction = Some(Prediction { estimate: est, frozen_at: format!("{DAY}T00:00:00.000000Z") });
        r.seal("log")
    }

    #[test]
    fn calibration_drift_fires_beyond_the_half_width_is_quiet_inside_it_and_needs_eight() {
        // tcofold's own hand computation: predicted 100, measured 80 (x4) and 100 (x4): mae 10, bias +10, half-width 6.93.
        let biased: Vec<RunRecord> =
            (0..8).map(|k| predicted(&format!("a{}", k % 2), k, 100.0, if k < 4 { 80.0 } else { 100.0 })).collect();
        let a = calibration_drift(&biased, None);
        assert!(fired(&a), "{:?}", a.outcome);
        let t = evidence(&a);
        assert!(
            t.contains("rental/H100x1 time")
                && t.contains("suggested shift -10.0000 s")
                && t.contains("half-width 1.96 * mae / sqrt(n) = 6.9296 s"),
            "{t}"
        );
        let exact: Vec<RunRecord> = (0..8).map(|k| predicted("a", k, 100.0, 100.0)).collect();
        assert!(quiet(&calibration_drift(&exact, None)));
        let seven = &biased[..7];
        assert!(
            insufficient(&calibration_drift(seven, None)).unwrap().contains("n=7")
                && insufficient(&calibration_drift(seven, None)).unwrap().contains("at least 8")
        );
        assert!(insufficient(&calibration_drift(&[], None)).unwrap().contains("at least 8"));
    }

    #[test]
    fn calibration_drift_says_whether_the_baseline_cell_already_drifted() {
        let biased: Vec<RunRecord> = (0..8).map(|k| predicted("a", k, 100.0, if k < 4 { 80.0 } else { 100.0 })).collect();
        let exact: Vec<RunRecord> = (0..8).map(|k| predicted("a", k, 100.0, 100.0)).collect();
        let new = calibration_drift(&biased, Some(&frozen(&exact)));
        assert!(evidence(&new).contains("did not: new since the baseline"), "{}", evidence(&new));
        let persisting = calibration_drift(&biased, Some(&frozen(&biased)));
        assert!(evidence(&persisting).contains("already needed a refit: persisting"), "{}", evidence(&persisting));
    }

    // ---- alarm 3 ----

    fn job(budget: u32, arms: &str, tol: &str) -> Job {
        parse_job(&format!("name: j\nbudget_usd: {budget}\nquality: {{metric: bits_per_byte, direction: lower{tol}}}\narms:\n{arms}"))
            .unwrap()
    }

    const ONE_ARM: &str =
        "  - name: a\n    kind: fold\n    hardware: {profile: cpu}\n    est_seconds: 10\n    seeds: [0]\n    command: [x]\n";

    fn spent(day: u32, seed: i64, usd: f64) -> RunRecord {
        let mut r = RunRecord::v2("j", "a", "fold", seed);
        r.started_at = format!("2026-10-{day:02}T01:00:00.000000Z");
        r.set_metered(Some(Money { asset: Asset::usd_micro(), amount: Minor::from_f64_half_even(usd * 1e6).unwrap() }));
        r.seal("log")
    }

    #[test]
    fn budget_pressure_fires_on_spend_near_the_budget_and_never_calls_a_lower_bound_quiet() {
        let j = job(15, ONE_ARM, "");
        let a = budget_pressure(&[spent(1, 0, 14.0)], Some(&j), Width::Day);
        assert!(fired(&a) && evidence(&a).contains("93.3%") && evidence(&a).contains("at most 0.9"), "{:?}", a.outcome);
        let low = budget_pressure(&[spent(1, 0, 1.0)], Some(&j), Width::Day);
        assert!(quiet(&low), "{:?}", low.outcome);
        let mut unmetered = RunRecord::v2("j", "a", "fold", 9);
        unmetered.started_at = format!("{DAY}T02:00:00.000000Z");
        let lower = budget_pressure(&[spent(1, 0, 1.0), unmetered.seal("log")], Some(&j), Width::Day);
        assert!(insufficient(&lower).unwrap().contains("lower bound"), "{:?}", lower.outcome);
        assert!(insufficient(&budget_pressure(&[spent(1, 0, 1.0)], None, Width::Day)).unwrap().contains("--spec"));
    }

    #[test]
    fn budget_pressure_fires_on_a_jevons_signature_and_lists_the_periods() {
        // Four days: unit cost 10, 8, 6, 5 per run while runs go 1, 2, 3, 4: the total rises 10, 16, 18, 20.
        let mut recs = vec![];
        for (d, (n, c)) in [(1, 10.0), (2, 8.0), (3, 6.0), (4, 5.0)].into_iter().enumerate() {
            for k in 0..n {
                recs.push(spent(d as u32 + 1, (d * 10 + k) as i64, c));
            }
        }
        let j = job(1000, ONE_ARM, "");
        let a = budget_pressure(&recs, Some(&j), Width::Day);
        assert!(fired(&a), "{:?}", a.outcome);
        let t = evidence(&a);
        assert!(
            t.contains("jevons money") && t.contains("2026-10-01, 2026-10-02, 2026-10-03, 2026-10-04") && t.contains("not a law"),
            "{t}"
        );
        assert!(!evidence(&a).contains("jevons energy: unit cost falling"), "no measured energy, so no energy claim");
        // Three periods are below the minimum: the trend part is insufficient, and with a quiet spend part the alarm is quiet with a note.
        let three: Vec<RunRecord> = recs.iter().filter(|r| !r.started_at.contains("-04T")).cloned().collect();
        let q = budget_pressure(&three, Some(&j), Width::Day);
        assert!(quiet(&q) && q.notes.iter().any(|n| n.contains("jevons money") && n.contains("at least 4")), "{q:?}");
    }

    // ---- alarm 4 ----

    const CHAIN: &str = "  - name: a\n    kind: fold\n    hardware: {profile: cpu}\n    est_seconds: 10\n    seeds: [0]\n    command: [x]\n  - name: b\n    kind: fold\n    hardware: {profile: cpu}\n    est_seconds: 5\n    seeds: [0]\n    needs: [a]\n    command: [x]\n  - name: c\n    kind: fold\n    hardware: {profile: cpu}\n    est_seconds: 2\n    seeds: [0]\n    command: [x]\n";

    #[test]
    fn critical_path_slip_fires_only_for_a_critical_stage_beyond_its_band_and_shows_slack() {
        let j = job(15, CHAIN, "");
        let slow = [predicted("a", 0, 10.0, 15.0), predicted("b", 0, 5.0, 5.0), predicted("c", 0, 2.0, 50.0)];
        let slow: Vec<RunRecord> = slow.into_iter().collect();
        let a = critical_path_slip(&slow, Some(&j));
        assert!(fired(&a), "{:?}", a.outcome);
        let t = evidence(&a);
        assert!(
            t.contains("a: on the critical path (L = 15.0 s), measured 15.0 s is above the band's upper end 11.0 s")
                && t.contains("c slack 13.0 s"),
            "{t}"
        );
        assert!(!t.contains("c: on the critical path"), "c is far over its own band but has slack: it is not on the critical path\n{t}");
        let ok: Vec<RunRecord> = [predicted("a", 0, 10.0, 10.5), predicted("b", 0, 5.0, 5.0)].into_iter().collect();
        assert!(quiet(&critical_path_slip(&ok, Some(&j))));
    }

    #[test]
    fn critical_path_slip_needs_the_spec_and_a_run_with_a_band_for_every_seed() {
        assert!(insufficient(&critical_path_slip(&[], None)).unwrap().contains("--spec"));
        let j = job(15, CHAIN, "");
        let only_a: Vec<RunRecord> = vec![predicted("a", 0, 10.0, 99.0)];
        let a = critical_path_slip(&only_a, Some(&j));
        assert!(fired(&a) && a.notes.iter().any(|n| n.starts_with("b:") && n.contains("0 of 1")), "{a:?}");
        assert!(insufficient(&critical_path_slip(&[], Some(&j))).unwrap().contains("0 of 1"));
    }

    // ---- alarm 5 ----

    fn gated(seed: i64, exact: Option<f64>) -> RunRecord {
        let mut r = RunRecord::v2("j", "fold", "fold", seed);
        r.command = vec!["fold_scale".into(), "--check-merge".into(), "4".into()];
        r.metrics = exact.map(|v| ("merge_exact".to_string(), v)).into_iter().collect();
        r.seal("log")
    }

    #[test]
    fn exactness_fires_on_a_false_merge_gate_is_quiet_on_true_and_insufficient_without_the_value() {
        let a = exactness(&[gated(0, Some(1.0)), gated(1, Some(0.0))]);
        assert!(fired(&a) && evidence(&a).contains("1 of 2 run(s): seed 1"), "{:?}", a.outcome);
        assert!(quiet(&exactness(&[gated(0, Some(1.0))])));
        let none = exactness(&[gated(0, None)]);
        assert!(insufficient(&none).unwrap().contains("before parse_metrics kept"), "{none:?}");
        let not_asked = RunRecord::v2("j", "fold", "fold", 0).seal("log");
        assert!(insufficient(&exactness(&[not_asked])).unwrap().contains("--check-merge"));
        // The gate was not requested (one shard): a false value does not count against a run that never asked.
        let mut one = gated(0, Some(0.0));
        one.command = vec!["fold_scale".into(), "--check-merge".into(), "1".into()];
        assert!(insufficient(&exactness(&[one.seal("log")])).is_some());
    }

    #[test]
    fn exactness_compares_a_labelled_path_with_its_reference_to_f64_rounding() {
        let bpb = |arm: &str, v: f64, reference: Option<&str>| {
            let mut r = RunRecord::v2("j", arm, "fold", 0);
            r.metrics = vec![("bits_per_byte".into(), v)];
            if let Some(x) = reference {
                r.labels.push(("reference_arm".into(), x.into()));
            }
            r.seal("log")
        };
        let same = exactness(&[bpb("serial", 2.25, None), bpb("merged", 2.25 + 1e-15, Some("serial"))]);
        assert!(quiet(&same), "{:?}", same.outcome);
        let off = exactness(&[bpb("serial", 2.25, None), bpb("merged", 2.2501, Some("serial"))]);
        assert!(fired(&off) && evidence(&off).contains("differs from the reference path"), "{:?}", off.outcome);
        let lone = exactness(&[bpb("merged", 2.25, Some("serial"))]);
        assert!(insufficient(&lone).unwrap().contains("arm 'serial'"));
    }

    // ---- alarm 6 ----

    fn scored(seed: i64, bpb: f64, sha: &str) -> RunRecord {
        let mut r = RunRecord::v2("j", "fold", "fold", seed);
        r.started_at = format!("{DAY}T03:00:{:02}.000000Z", seed % 60);
        r.metrics = vec![("bits_per_byte".into(), bpb)];
        for (k, v) in [("heldout.file", "enwik8"), ("heldout.bytes_from_end", "5000000"), ("heldout.sha256", sha)] {
            r.set_env(k, v);
        }
        r.seal("log")
    }

    fn series_of(sha: &str, n: usize, last: f64) -> Vec<RunRecord> {
        let mut v: Vec<RunRecord> = (0..n).map(|k| scored(k as i64, 2.0 + 0.002 * (k % 3) as f64, sha)).collect();
        v.push(scored(n as i64, last, sha));
        v
    }

    #[test]
    fn quality_fires_on_a_worse_score_beyond_the_spread_and_is_quiet_within_it() {
        let a = quality(&series_of("aa", 8, 2.3), None, None, "bits_per_byte");
        assert!(
            fired(&a) && evidence(&a).contains("worse than the reference") && evidence(&a).contains("spread of 8 reference runs"),
            "{:?}",
            a.outcome
        );
        assert!(quiet(&quality(&series_of("aa", 8, 2.002), None, None, "bits_per_byte")));
        let better = quality(&series_of("aa", 8, 1.5), None, None, "bits_per_byte");
        assert!(quiet(&better), "an improvement is not an alarm: {:?}", better.outcome);
    }

    #[test]
    fn quality_uses_the_jobs_tolerance_when_few_runs_cannot_size_a_spread() {
        let few = series_of("aa", 3, 2.3);
        let a = quality(&few, None, None, "bits_per_byte");
        assert!(insufficient(&a).unwrap().contains("at least 8 reference runs") && insufficient(&a).unwrap().contains("have 3"), "{a:?}");
        let j = job(15, ONE_ARM, ", tolerance: 0.05");
        assert!(fired(&quality(&few, None, Some(&j), "bits_per_byte")));
        assert!(quiet(&quality(&series_of("aa", 3, 2.02), None, Some(&j), "bits_per_byte")));
    }

    #[test]
    fn quality_refuses_to_compare_across_held_out_contracts() {
        let old = series_of("aa", 8, 2.0);
        let base = frozen(&old);
        // The latest run scored on different held-out text: the baseline (contract aa) is not its reference.
        let mut now = vec![scored(99, 2.9, "bb")];
        let a = quality(&now, Some(&base), None, "bits_per_byte");
        assert!(insufficient(&a).unwrap().contains("different contract"), "{a:?}");
        // Mixing contracts in one record set never compares one with the other: 'bb' has one run, 'aa' is quiet.
        now.extend(old);
        let mixed = quality(&now, Some(&base), None, "bits_per_byte");
        assert!(quiet(&mixed) && mixed.notes.iter().any(|n| n.contains("different contract")), "{mixed:?}");
        // A run with no contract at all cannot be compared.
        let mut bare = RunRecord::v2("j", "fold", "fold", 0);
        bare.metrics = vec![("bits_per_byte".into(), 2.0)];
        let b = quality(&[bare.seal("log")], None, None, "bits_per_byte");
        assert!(
            insufficient(&b).unwrap().contains("held-out contract") && b.notes.iter().any(|n| n.contains("no held-out contract")),
            "{b:?}"
        );
    }

    // ---- alarms 7 and 8 ----

    fn trace_text(choices: &[&str], snap_each: Option<(f64, f64)>, router_us: f64, worker_us: f64) -> String {
        let mut t = String::new();
        for (k, w) in choices.iter().enumerate() {
            t.push_str(&format!(
                "{{\"kind\":\"decision\",\"ts\":{k},\"request\":\"r{k}\",\"worker\":\"{w}\",\"router_us\":{router_us},\"worker_us\":{worker_us},\"coordinator_tokens\":10,\"worker_tokens\":90}}\n"
            ));
        }
        if let Some((a, b)) = snap_each {
            for (k, w) in ["w0", "w1", "w2", "w3"].iter().enumerate() {
                let load = if k == 0 { a } else { b };
                t.push_str(&format!(
                    "{{\"kind\":\"snapshot\",\"ts\":{k},\"worker\":\"{w}\",\"active_requests\":{load},\"active_prefill_tokens\":{load},\"active_decode_blocks\":{load}}}\n"
                ));
            }
        }
        t
    }

    fn mix(counts: [usize; 4]) -> Vec<&'static str> {
        ["w0", "w1", "w2", "w3"].iter().zip(counts).flat_map(|(w, n)| std::iter::repeat(*w).take(n)).collect()
    }

    #[test]
    fn the_gini_and_the_max_share_have_known_answers() {
        assert_eq!(gini(&[1.0, 1.0, 1.0, 1.0]), Some(0.0));
        assert_eq!(gini(&[0.0, 0.0, 0.0, 4.0]), Some(0.75));
        assert!((gini(&[1.0, 2.0, 3.0, 4.0]).unwrap() - 0.25).abs() < 1e-12);
        assert_eq!(gini(&[0.0, 0.0]), None);
        assert_eq!(max_share(&[1.0, 3.0]), Some((0.75, 1)));
        assert_eq!(max_share(&[0.0]), None);
    }

    #[test]
    fn load_concentration_fires_above_the_band_is_quiet_when_balanced_and_never_invents_a_band() {
        let band = Bands { max_share: Some(0.5), max_gini: Some(0.4), coordinator_share: None };
        let skew = Trace::parse(&trace_text(&mix([30, 4, 3, 3]), Some((9.0, 1.0)), 10.0, 90.0)).unwrap();
        let a = load_concentration(Some(&skew), band);
        assert!(fired(&a), "{:?}", a.outcome);
        let t = evidence(&a);
        assert!(t.contains("decisions routed: worker 'w0' holds 75.0%") && t.contains("Gini") && t.contains("floor 1/N = 0.2500"), "{t}");
        let even = Trace::parse(&trace_text(&mix([10, 10, 10, 10]), None, 10.0, 90.0)).unwrap();
        let q = load_concentration(Some(&even), band);
        assert!(quiet(&q), "{:?}", q.outcome);
        assert!(
            q.notes.iter().any(|n| n.contains("mean active_requests") && n.contains("at least 2 workers")),
            "no snapshots: that measure is named, not dropped: {q:?}"
        );
        assert!(insufficient(&load_concentration(Some(&even), Bands::default())).unwrap().contains("no default is assumed"));
        assert!(insufficient(&load_concentration(None, band)).unwrap().contains("--router-trace"));
    }

    #[test]
    fn load_concentration_needs_enough_observations_workers_and_a_band_above_the_floor() {
        let band = Bands { max_share: Some(0.5), ..Bands::default() };
        let few = Trace::parse(&trace_text(&mix([4, 1, 1, 1]), None, 10.0, 90.0)).unwrap();
        assert!(insufficient(&load_concentration(Some(&few), band)).unwrap().contains("at least 8 observations; the trace has 7"));
        let one = Trace::parse(&trace_text(&vec!["w0"; 20], None, 10.0, 90.0)).unwrap();
        assert!(insufficient(&load_concentration(Some(&one), band)).unwrap().contains("at least 2 workers"));
        let even = Trace::parse(&trace_text(&mix([10, 10, 10, 10]), None, 10.0, 90.0)).unwrap();
        let low = load_concentration(Some(&even), Bands { max_share: Some(0.25), ..Bands::default() });
        assert!(insufficient(&low).unwrap().contains("above 1/N = 0.2500"), "a band at the floor would fire on perfect balance: {low:?}");
        // A worker that appears only in the snapshots was never chosen: its zero counts.
        let starved = format!("{}{}", trace_text(&mix([14, 13, 13, 0]), None, 10.0, 90.0), "{\"kind\":\"snapshot\",\"ts\":0,\"worker\":\"w3\",\"active_requests\":0,\"active_prefill_tokens\":0,\"active_decode_blocks\":0}\n");
        let s = load_concentration(Some(&Trace::parse(&starved).unwrap()), Bands { max_gini: Some(0.2), ..Bands::default() });
        assert!(fired(&s) && evidence(&s).contains("Gini"), "{s:?}");
    }

    #[test]
    fn coordinator_overhead_fires_above_the_band_per_dimension_and_names_a_missing_side() {
        let heavy = Trace::parse(&trace_text(&mix([5, 5, 5, 5]), None, 30.0, 70.0)).unwrap();
        let a = coordinator_overhead(Some(&heavy), Bands { coordinator_share: Some(0.2), ..Bands::default() });
        assert!(fired(&a) && evidence(&a).contains("time: the coordinator takes 30.0% of time"), "{:?}", a.outcome);
        assert!(!evidence(&a).contains("of tokens"), "tokens: 10 against 90 is 10%, under the band\n{}", evidence(&a));
        assert!(a.notes.iter().any(|n| n.starts_with("joules:") && n.contains("coordinator_joules")), "{a:?}");
        let light = Trace::parse(&trace_text(&mix([5, 5, 5, 5]), None, 5.0, 95.0)).unwrap();
        assert!(quiet(&coordinator_overhead(Some(&light), Bands { coordinator_share: Some(0.2), ..Bands::default() })));
        let few = Trace::parse(&trace_text(&mix([2, 2, 2, 1]), None, 90.0, 10.0)).unwrap();
        assert!(insufficient(&coordinator_overhead(Some(&few), Bands { coordinator_share: Some(0.2), ..Bands::default() }))
            .unwrap()
            .contains("at least 8"));
        assert!(insufficient(&coordinator_overhead(Some(&heavy), Bands::default())).unwrap().contains("--coordinator-share"));
    }

    #[test]
    fn the_router_trace_parser_is_strict_and_keeps_the_snapshot_fields_of_pgn_kv_score() {
        let t = Trace::parse("{\"kind\":\"snapshot\",\"ts\":1.5,\"worker\":\"w0\",\"active_requests\":3,\"active_prefill_tokens\":1200,\"active_decode_blocks\":40}\n\n{\"kind\":\"decision\",\"ts\":2,\"worker\":\"w0\",\"router_us\":120,\"coordinator_tokens\":300}\n").unwrap();
        assert_eq!((t.snapshots.len(), t.decisions.len()), (1, 1));
        assert_eq!((t.snapshots[0].active_prefill_tokens, t.snapshots[0].active_decode_blocks), (1200.0, 40.0));
        assert_eq!((t.decisions[0].router_us, t.decisions[0].coordinator_tokens, t.decisions[0].worker_tokens), (120.0, Some(300.0), None));
        for (bad, why) in [
            ("{\"kind\":\"other\",\"worker\":\"w\"}", "kind 'other'"),
            ("{\"kind\":\"decision\",\"ts\":1,\"worker\":\"w\",\"router_us\":-1}", "router_us"),
            ("{\"kind\":\"decision\",\"ts\":1,\"worker\":\"w\",\"router_us\":1,\"extra\":1}", "unknown key 'extra'"),
            ("{\"kind\":\"snapshot\",\"ts\":1,\"worker\":\"w\",\"active_requests\":1}", "active_prefill_tokens"),
            ("not json", "line 1"),
        ] {
            assert!(Trace::parse(bad).unwrap_err().contains(why), "{bad}");
        }
    }

    // ---- alarm 9 ----

    #[test]
    fn unearned_promotion_fires_when_evidence_at_the_new_level_is_absent_or_inherited() {
        let text = "\
{\"subject\":\"arm:a\",\"from_level\":\"easy\",\"to_level\":\"hard\"}
{\"subject\":\"arm:b\",\"from_level\":\"easy\",\"to_level\":\"hard\",\"evidence_level_heldout\":false}
{\"subject\":\"worker:c\",\"from_level\":1,\"to_level\":2,\"evidence_level_heldout\":[]}
{\"subject\":\"arm:d\",\"from_level\":\"easy\",\"to_level\":\"hard\",\"evidence_level_heldout\":[\"h1\"],\"evidence_level\":\"easy\"}
{\"subject\":\"arm:ok1\",\"from_level\":\"easy\",\"to_level\":\"hard\",\"evidence_level_heldout\":[\"h1\",\"h2\"],\"evidence_level\":\"hard\"}
{\"subject\":\"arm:ok2\",\"from_level\":\"easy\",\"to_level\":\"hard\",\"evidence_level_heldout\":true,\"ts\":\"2026-10-24T00:00:00Z\"}
";
        let ps = parse_promotions(text).unwrap();
        assert_eq!(ps.len(), 6);
        let a = unearned_promotion(Some(&ps));
        assert!(fired(&a), "{:?}", a.outcome);
        let t = evidence(&a);
        for want in [
            "arm:a: easy -> hard: no evidence_level_heldout",
            "arm:b: easy -> hard: evidence_level_heldout is false",
            "worker:c: 1 -> 2: evidence_level_heldout lists no ids",
            "arm:d: easy -> hard: its evidence is from level 'easy'",
        ] {
            assert!(t.contains(want), "missing {want}\n{t}");
        }
        assert!(!t.contains("arm:ok1") && !t.contains("arm:ok2"), "{t}");
        assert!(t.contains("taken as stated, not resolved"), "{t}");
    }

    #[test]
    fn unearned_promotion_is_quiet_when_every_promotion_is_earned_and_needs_the_file() {
        let ok =
            parse_promotions("{\"subject\":\"arm:a\",\"from_level\":\"e\",\"to_level\":\"h\",\"evidence_level_heldout\":[\"x\"]}").unwrap();
        assert!(quiet(&unearned_promotion(Some(&ok))));
        assert!(quiet(&unearned_promotion(Some(&[]))), "a file with no promotions has nothing to fire on");
        assert!(insufficient(&unearned_promotion(None)).unwrap().contains("--promotions"));
        assert!(parse_promotions("{\"subject\":\"a\",\"from_level\":\"e\",\"to_level\":\"h\",\"surprise\":1}")
            .unwrap_err()
            .contains("unknown key"));
        assert!(parse_promotions("{\"subject\":\"a\",\"from_level\":\"e\",\"to_level\":\"h\",\"evidence_level_heldout\":\"yes\"}").is_err());
    }

    // ---- alarm 10 ----

    const BASE_MANIFEST: &str = "capabilities:\n  - capability: search\n    budget_line: tools/search\n    meter: tokens\n    eval: evals/search.yaml\n    context_tokens: 100\n";

    fn base_with(manifest: &str) -> Baseline {
        let mut b = frozen(&[]);
        b.capabilities = Some(
            Manifest::parse(manifest)
                .unwrap()
                .capabilities
                .iter()
                .map(|c| CapBase { capability: c.capability.clone(), context_tokens: c.context_tokens })
                .collect(),
        );
        b
    }

    #[test]
    fn capability_creep_fires_on_growth_without_a_budget_line_a_meter_and_an_eval() {
        let grown = format!("{BASE_MANIFEST}  - capability: browse\n    budget_line: tools/browse\n    meter: tokens\n    eval: evals/browse.yaml\n  - capability: shell\n    budget_line: tools/shell\n  - capability: mail\n    meter: \"\"\n    eval: evals/mail.yaml\n");
        let a = capability_creep(Some(&Manifest::parse(&grown).unwrap()), Some(&base_with(BASE_MANIFEST)));
        assert!(fired(&a), "{:?}", a.outcome);
        let t = evidence(&a);
        assert!(
            t.contains("shell: new since the baseline, with no meter, no eval")
                && t.contains("mail: new since the baseline, with no budget_line, no meter"),
            "{t}"
        );
        assert!(!t.contains("browse: new"), "a complete entry is not an alarm: {t}");
        assert!(t.contains("1 capability, 100 description token(s); now 4"), "sizes are printed with the verdict: {t}");
    }

    #[test]
    fn capability_creep_watches_context_cost_and_is_quiet_for_earned_growth() {
        let base = base_with(BASE_MANIFEST);
        // The same capability, its description grown, entry still complete: growth with a matching entry.
        let bigger = BASE_MANIFEST.replace("100", "400");
        assert!(quiet(&capability_creep(Some(&Manifest::parse(&bigger).unwrap()), Some(&base))));
        // Grown and its eval dropped: fires on the context cost.
        let unguarded =
            "capabilities:\n  - capability: search\n    budget_line: tools/search\n    meter: tokens\n    context_tokens: 400\n";
        let a = capability_creep(Some(&Manifest::parse(unguarded).unwrap()), Some(&base));
        assert!(fired(&a) && evidence(&a).contains("search: context cost up from 100 to 400 tokens, with no eval"), "{:?}", a.outcome);
        // Not grown, entry incomplete: legacy, not growth.
        let legacy = base_with(unguarded);
        assert!(quiet(&capability_creep(Some(&Manifest::parse(unguarded).unwrap()), Some(&legacy))));
    }

    #[test]
    fn capability_creep_needs_the_manifest_and_a_baseline_that_froze_one() {
        let m = Manifest::parse(BASE_MANIFEST).unwrap();
        assert!(insufficient(&capability_creep(None, None)).unwrap().contains("--manifest"));
        assert!(insufficient(&capability_creep(Some(&m), None)).unwrap().contains("--baseline"));
        assert!(insufficient(&capability_creep(Some(&m), Some(&frozen(&[])))).unwrap().contains("froze a manifest"));
        assert!(Manifest::parse("capabilities:\n  - capability: a\n  - capability: a\n").unwrap_err().contains("listed twice"));
        assert!(Manifest::parse("capabilities:\n  - capability: a\n    cost: 1\n").unwrap_err().contains("unknown key 'cost'"));
        assert!(Manifest::parse("tools: []\n").unwrap_err().contains("unknown key"));
    }

    // ---- the report and the exit codes ----

    #[test]
    fn exit_codes_distinguish_fired_insufficient_under_strict_and_quiet() {
        let q = alarm(1, "x", true, Outcome::quiet("q"));
        let i = alarm(2, "y", true, Outcome::need("n"));
        let f = alarm(3, "z", false, Outcome::fired("e", "j"));
        assert_eq!(exit_code(&[q.clone()], false), 0);
        assert_eq!(exit_code(&[q.clone(), i.clone()], false), 0, "insufficient is reported, and only --strict makes it an exit code");
        assert_eq!(exit_code(&[q.clone(), i.clone()], true), 3);
        assert_eq!(exit_code(&[q.clone(), i.clone(), f.clone()], true), 2, "a fired alarm wins");
        assert_eq!(exit_code(&[q.clone()], true), 0);
        let mut noted = q;
        noted.notes.push("one subject unjudged".into());
        assert_eq!(exit_code(&[noted], true), 3, "a quiet alarm that left a subject unjudged is not fully quiet under --strict");
    }

    #[test]
    fn a_report_prints_the_caveat_and_what_it_could_not_evaluate_and_why() {
        let alarms = check(&Inputs {
            records: &amdahl_runs("j", 0.1, &NS, 3),
            baseline: None,
            trace: None,
            job: None,
            manifest: None,
            promotions: None,
            bands: Bands::default(),
            metric: "bits_per_byte",
            width: Width::Day,
        });
        assert_eq!(alarms.len(), 10);
        assert_eq!(alarms.iter().map(|a| a.id).collect::<Vec<_>>(), (1..=10).collect::<Vec<u8>>());
        let r = render_report(&alarms, 18, &[("baseline", false), ("spec", false)]);
        assert!(r.contains("not given: baseline, spec") && r.contains(NOT_INDEPENDENT) && r.contains("alarms 1, 2, 3, 4, 5, 6"), "{r}");
        assert!(r.contains("could not evaluate:") && r.contains("alarm 1 scaling regression (whole alarm): --baseline FILE"), "{r}");
        assert!(r.contains("alarm 10 capability creep: INSUFFICIENT EVIDENCE"), "{r}");
        let json = alarms_json(&alarms, 0);
        let t = parse_json(&json).unwrap();
        assert_eq!(t.get("alarms").and_then(|a| a.as_arr()).map(|a| a.len()), Some(10));
        assert!(json.contains("\"state\":\"insufficient\""));
    }

    // ---- exports ----

    /// A strict reader of the Prometheus text exposition format: HELP and TYPE once per family and before its samples, a
    /// family's samples together, valid names, escaped label values, one sample per line, a parseable value.
    fn validate_prometheus(text: &str) -> Result<usize, String> {
        let (mut samples, mut seen, mut current): (usize, Vec<String>, Option<String>) = (0, vec![], None);
        let (mut helped, mut typed): (Vec<String>, Vec<String>) = (vec![], vec![]);
        if !text.is_empty() && !text.ends_with('\n') {
            return Err("no trailing newline".into());
        }
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("# HELP ") {
                let name = rest.split(' ').next().unwrap_or("");
                if !valid_metric_name(name) || helped.contains(&name.to_string()) {
                    return Err(format!("bad or repeated HELP: {line}"));
                }
                helped.push(name.to_string());
            } else if let Some(rest) = line.strip_prefix("# TYPE ") {
                let (name, kind) = rest.split_once(' ').ok_or("TYPE without a kind")?;
                if !valid_metric_name(name)
                    || typed.contains(&name.to_string())
                    || !["gauge", "counter", "untyped", "histogram", "summary"].contains(&kind)
                {
                    return Err(format!("bad or repeated TYPE: {line}"));
                }
                typed.push(name.to_string());
            } else if line.starts_with('#') || line.is_empty() {
                return Err(format!("unexpected line: {line:?}"));
            } else {
                let name_end = line.find(|c| c == '{' || c == ' ').ok_or("sample without a value")?;
                let name = &line[..name_end];
                if !valid_metric_name(name) {
                    return Err(format!("metric name {name}"));
                }
                if !typed.contains(&name.to_string()) || !helped.contains(&name.to_string()) {
                    return Err(format!("sample of {name} before its HELP and TYPE"));
                }
                if current.as_deref() != Some(name) {
                    if seen.contains(&name.to_string()) {
                        return Err(format!("family {name} is split"));
                    }
                    seen.push(name.to_string());
                    current = Some(name.to_string());
                }
                let mut rest = &line[name_end..];
                if let Some(body) = rest.strip_prefix('{') {
                    let mut chars = body.char_indices().peekable();
                    loop {
                        let start = chars.peek().map(|c| c.0).ok_or("unterminated labels")?;
                        let eq = body[start..].find('=').ok_or("label without =")? + start;
                        if !valid_label_name(&body[start..eq]) {
                            return Err(format!("label name {}", &body[start..eq]));
                        }
                        if body.as_bytes().get(eq + 1) != Some(&b'"') {
                            return Err("label value not quoted".into());
                        }
                        let mut k = eq + 2;
                        loop {
                            match body.as_bytes().get(k) {
                                Some(b'\\') if matches!(body.as_bytes().get(k + 1), Some(b'\\' | b'"' | b'n')) => k += 2,
                                Some(b'\\') | Some(b'\n') | None => return Err("bad escape or raw newline in a label value".into()),
                                Some(b'"') => break,
                                Some(_) => k += 1,
                            }
                        }
                        match body.as_bytes().get(k + 1) {
                            Some(b',') => {
                                while chars.peek().is_some_and(|c| c.0 <= k + 1) {
                                    chars.next();
                                }
                            }
                            Some(b'}') => {
                                rest = &body[k + 2..];
                                break;
                            }
                            _ => return Err("label list not closed".into()),
                        }
                    }
                }
                let value = rest.strip_prefix(' ').ok_or("no space before the value")?;
                if value.parse::<f64>().is_err() && !["NaN", "+Inf", "-Inf"].contains(&value) {
                    return Err(format!("value {value:?}"));
                }
                samples += 1;
            }
        }
        if helped != typed {
            return Err("HELP and TYPE families differ".into());
        }
        Ok(samples)
    }

    fn fam(name: &str, kind: Kind, samples: Vec<(Vec<(&str, &str)>, f64)>) -> Family {
        Family {
            name: name.into(),
            help: "Help with a \\ backslash\nand a newline.".into(),
            kind,
            unit: "s",
            samples: samples
                .into_iter()
                .map(|(l, value)| Sample {
                    labels: l.into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
                    value,
                    ts_ns: Some(1_700_000_000_000_000_000),
                })
                .collect(),
        }
    }

    #[test]
    fn the_prometheus_text_is_the_golden_one_with_escaped_labels_help_and_type() {
        let fams = vec![
            fam("webtrain_demo_seconds", Kind::Gauge, vec![(vec![("job", "j"), ("arm", "say \"hi\"\\ok\nnext")], 1.5), (vec![], 2.0)]),
            fam(
                "webtrain_demo_total",
                Kind::Counter,
                vec![(vec![("outcome", "ok")], 3.0), (vec![("outcome", "failed")], f64::NAN), (vec![("outcome", "x")], f64::INFINITY)],
            ),
        ];
        let text = render_prometheus(&fams).unwrap();
        let golden = "\
# HELP webtrain_demo_seconds Help with a \\\\ backslash\\nand a newline.
# TYPE webtrain_demo_seconds gauge
webtrain_demo_seconds{job=\"j\",arm=\"say \\\"hi\\\"\\\\ok\\nnext\"} 1.5
webtrain_demo_seconds 2
# HELP webtrain_demo_total Help with a \\\\ backslash\\nand a newline.
# TYPE webtrain_demo_total counter
webtrain_demo_total{outcome=\"ok\"} 3
webtrain_demo_total{outcome=\"failed\"} NaN
webtrain_demo_total{outcome=\"x\"} +Inf
";
        assert_eq!(text, golden);
        assert_eq!(validate_prometheus(&text), Ok(5));
        // The validator is not a rubber stamp.
        for bad in [
            "m 1\n",
            "# HELP m h\n# TYPE m gauge\nm{a=\"x\ny\"} 1\n",
            "# HELP m h\n# TYPE m gauge\nm{a=\"x\"} one\n",
            "# HELP 1m h\n# TYPE 1m gauge\n1m 1\n",
            "# HELP m h\n# TYPE m gauge\nm{a=\"\\x\"} 1\n",
        ] {
            assert!(validate_prometheus(bad).is_err(), "{bad:?}");
        }
        assert!(render_prometheus(&[fam("bad-name", Kind::Gauge, vec![])]).is_err());
        assert!(render_prometheus(&[fam("ok", Kind::Gauge, vec![(vec![("__reserved", "v")], 1.0)])]).is_err());
        assert!(render_prometheus(&[fam("ok", Kind::Gauge, vec![(vec![("bad label", "v")], 1.0)])]).is_err());
    }

    fn export_records() -> Vec<RunRecord> {
        let mut a = RunRecord::v2("job \"x\"", "fold", "fold", 3);
        a.cloud = "local".into();
        a.profile = "cpu".into();
        a.started_at = "2026-10-24T00:00:10.500000Z".into();
        a.in_container_s = 12.5;
        a.startup_s = 1.0;
        a.metrics = vec![("bits_per_byte".into(), 2.25), ("train_seconds".into(), 12.0)];
        a.operation_id = Some(operation_id("job", "fold", 3, None));
        a.set_metered(Some(Money { asset: Asset::usd_micro(), amount: Minor::new(12_500) }));
        a.energy = Some(EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 10.0, 3600.0).unwrap());
        let mut b = RunRecord::current("job \"x\"", "fold", "fold", None);
        b.profile = "cpu".into();
        b.started_at = "2026-10-24T00:00:20.000000Z".into();
        b.exit_code = 1;
        vec![a.seal("log"), b.seal("log")]
    }

    #[test]
    fn exported_records_are_valid_prometheus_with_one_sample_per_reading_and_no_invented_zeros() {
        let text = render_prometheus(&record_families(&export_records())).unwrap();
        assert!(validate_prometheus(&text).is_ok(), "{text}");
        for want in [
            "webtrain_run_in_container_seconds{job=\"job \\\"x\\\"\",arm=\"fold\",seed=\"3\",cloud=\"local\",hardware=\"cpu\"} 12.5",
            "webtrain_run_metric{job=\"job \\\"x\\\"\",arm=\"fold\",seed=\"3\",cloud=\"local\",hardware=\"cpu\",metric=\"bits_per_byte\"} 2.25",
            "webtrain_run_cost_minor_units{job=\"job \\\"x\\\"\",arm=\"fold\",seed=\"3\",cloud=\"local\",hardware=\"cpu\",asset=\"USD/6\"} 12500",
            "webtrain_run_energy_joules{job=\"job \\\"x\\\"\",arm=\"fold\",seed=\"3\",cloud=\"local\",hardware=\"cpu\"} 3600",
            "webtrain_run_exit_code{job=\"job \\\"x\\\"\",arm=\"fold\",seed=\"none\",cloud=\"\",hardware=\"cpu\"} 1",
            "webtrain_run_started_timestamp_seconds{job=\"job \\\"x\\\"\",arm=\"fold\",seed=\"3\",cloud=\"local\",hardware=\"cpu\"} 1792800010",
            "webtrain_runs_total{job=\"job \\\"x\\\"\",arm=\"fold\",outcome=\"ok\"} 1",
            "webtrain_runs_total{job=\"job \\\"x\\\"\",arm=\"fold\",outcome=\"failed\"} 1",
        ] {
            assert!(text.contains(want), "missing {want}\n{text}");
        }
        assert_eq!(text.matches("webtrain_run_cost_minor_units{").count(), 1, "the unmetered second record has no cost sample");
        assert_eq!(text.matches("webtrain_run_energy_joules{").count(), 1);
        assert_eq!(text.matches("# TYPE webtrain_run_exit_code").count(), 1);
        let alarms = render_prometheus(&alarm_families(&check(&Inputs {
            records: &[],
            baseline: None,
            trace: None,
            job: None,
            manifest: None,
            promotions: None,
            bands: Bands::default(),
            metric: "bits_per_byte",
            width: Width::Day,
        })))
        .unwrap();
        assert!(
            validate_prometheus(&alarms).is_ok()
                && alarms.contains("webtrain_monitor_alarm_evaluated{alarm=\"7\",name=\"load_concentration\"} 0"),
            "{alarms}"
        );
    }

    #[test]
    fn dataset_provenance_is_an_info_gauge_in_prometheus_and_otlp_and_absent_without_it() {
        let mut recs = export_records();
        assert!(!render_prometheus(&record_families(&recs)).unwrap().contains("webtrain_run_dataset_info"), "no dataset, no sample");
        recs[0].dataset = Some(crate::dataset::DatasetProv {
            id: "hf:gvlassis/ClimbMix".into(),
            revision: "15905979e830dc1a9dc91ce2587a9c2b8fa62424".into(),
            source: Some("huggingface".into()),
            licence: Some(("odc-by".into(), "open".into())),
            access: None,
            files_sha256: None,
            sources_sha256: Some("e".repeat(64)),
            retrieved_at: None,
        });
        recs[0] = recs[0].clone().seal("log");
        let text = render_prometheus(&record_families(&recs)).unwrap();
        assert!(validate_prometheus(&text).is_ok(), "{text}");
        let want = format!("webtrain_run_dataset_info{{job=\"job \\\"x\\\"\",arm=\"fold\",seed=\"3\",cloud=\"local\",hardware=\"cpu\",dataset_ref=\"hf:gvlassis/ClimbMix\",dataset_revision=\"15905979e830dc1a9dc91ce2587a9c2b8fa62424\",licence_class=\"open\",dataset_source=\"huggingface\",sources_sha256=\"{}\"}} 1", "e".repeat(64));
        assert!(text.contains(&want), "missing {want}\n{text}");
        assert_eq!(text.matches("webtrain_run_dataset_info{").count(), 1, "the second record has none");
        let otlp = render_otlp(&record_families(&recs), 5);
        assert!(otlp.contains("webtrain_run_dataset_info") && otlp.contains("15905979e830dc1a9dc91ce2587a9c2b8fa62424"), "{otlp}");
    }

    #[test]
    fn epoch_nanos_inverts_the_harnesss_own_timestamp() {
        assert_eq!(epoch_nanos("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(epoch_nanos("1970-01-02T00:00:01.5Z"), Some(86_401_500_000_000));
        for secs in [0u64, 951_782_400, 1_700_000_000, 4_102_444_800] {
            let t = std::time::UNIX_EPOCH + std::time::Duration::new(secs, 123_456_000);
            assert_eq!(epoch_nanos(&rfc3339_micros(t)), Some(i128::from(secs) * 1_000_000_000 + 123_456_000), "{secs}");
        }
        for bad in ["", "2026-10-24", "2026-13-01T00:00:00Z", "2026-10-24T25:00:00Z", "2026-10-24T00:00:00", "x-y-zT00:00:00Z"] {
            assert_eq!(epoch_nanos(bad), None, "{bad}");
        }
    }

    #[test]
    fn otlp_json_is_the_golden_request_the_collector_would_accept() {
        let fams = vec![
            Family {
                name: "m_gauge".into(),
                help: "g".into(),
                kind: Kind::Gauge,
                unit: "s",
                samples: vec![
                    Sample { labels: vec![("a".into(), "x\"y".into())], value: 1.5, ts_ns: Some(7) },
                    Sample { labels: vec![], value: f64::NAN, ts_ns: None },
                ],
            },
            Family {
                name: "m_total".into(),
                help: "c".into(),
                kind: Kind::Counter,
                unit: "",
                samples: vec![Sample { labels: vec![], value: 3.0, ts_ns: None }],
            },
        ];
        let text = render_otlp(&fams, 99);
        let golden = format!(
            "{{\"resourceMetrics\":[{{\"resource\":{{\"attributes\":[{{\"key\":\"service.name\",\"value\":{{\"stringValue\":\"webtrain-harness\"}}}}]}},\"scopeMetrics\":[{{\"metrics\":[{{\"description\":\"g\",\"gauge\":{{\"dataPoints\":[{{\"asDouble\":1.5,\"attributes\":[{{\"key\":\"a\",\"value\":{{\"stringValue\":\"x\\\"y\"}}}}],\"timeUnixNano\":\"7\"}}]}},\"name\":\"m_gauge\",\"unit\":\"s\"}},{{\"description\":\"c\",\"name\":\"m_total\",\"sum\":{{\"aggregationTemporality\":2,\"dataPoints\":[{{\"asDouble\":3,\"attributes\":[],\"timeUnixNano\":\"99\"}}],\"isMonotonic\":true}},\"unit\":\"\"}}],\"scope\":{{\"name\":\"webtrain-harness.monitor\",\"version\":\"{}\"}}}}]}}]}}\n",
            env!("CARGO_PKG_VERSION")
        );
        assert_eq!(text, golden, "the NaN sample is left out; int64 times are strings");
        let t = parse_json(&text).unwrap();
        let metrics = t.get("resourceMetrics").and_then(|r| r.as_arr()).unwrap()[0].get("scopeMetrics").and_then(|r| r.as_arr()).unwrap()
            [0]
        .get("metrics")
        .and_then(|m| m.as_arr())
        .unwrap()
        .len();
        assert_eq!(metrics, 2);
        let real = render_otlp(&record_families(&export_records()), 5);
        assert!(parse_json(&real).is_ok() && real.contains("\"timeUnixNano\":\"1792800010500000000\""), "{real}");
    }

    #[test]
    fn usage_export_is_one_usage_record_per_keyed_run_and_names_the_runs_it_could_not_key() {
        let mut recs = export_records();
        let (text, skipped) = export_usage(&recs, "tenant-1", Some(4), Some(0.1));
        assert_eq!(text.lines().count(), 1);
        let t = parse_json(text.lines().next().unwrap()).unwrap();
        assert_eq!(t.get("subject").and_then(|v| v.as_str()), Some("tenant-1"));
        let events = t.get("events").and_then(|e| e.as_arr()).unwrap();
        let meters: Vec<&str> = events.iter().filter_map(|e| e.get("meter").and_then(|m| m.as_str())).collect();
        assert_eq!(meters, ["compute.cpu_seconds", "energy.kwh_milli", "carbon.g_co2e"], "{meters:?}");
        assert_eq!(skipped.len(), 1, "the record with no operation id: {skipped:?}");
        assert!(skipped[0].contains("operation id"));
        recs.clear();
        assert_eq!(export_usage(&recs, "t", None, None).0, "");
    }
}
