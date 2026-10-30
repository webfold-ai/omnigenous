//! The promotion controller: a checkpoint advances through release stages only when gates declared before the evidence was
//! read pass. Docs: `docs/PROMOTION.md`.
//!
//! Rules that hold everywhere here. A gate is a pure function over parsed evidence and returns [`Gate`], never a bare
//! boolean: `Pass` with the noise it was judged against, `Fail` with its evidence, or `Insufficient` naming what is
//! missing. Insufficient is never Pass: a checkpoint whose gate cannot be judged is held. The shape is `monitor`'s
//! `Outcome` (Fired / Quiet / InsufficientEvidence) turned the other way round, because here quiet is not enough: a gate
//! has to be seen to pass. The signal names are `ptyktos-evals`' (PASS, DRIFT, DEGRADED, FAIL, CRITICAL, from its
//! `signals/DECISION_MATRIX.md`); a gate that cannot be judged has no signal, since that taxonomy has no class for it.
//!
//! The promotion rule is `memoryfold`'s `ClaimPromotion` applied to checkpoints: a move is one stage (`step_le_one`), a
//! checkpoint's own claim never moves it (`agent_noop`: the candidate record states lineage and a threshold pin, not a
//! verdict), reaching a stage needs an unbroken chain of earlier advance decisions (`established_needs_chain`, checked
//! by [`replay`]), and a regression demotes. That file proves a model of the rule in core Lean; nothing here is proved.
//!
//! Intervals are two-sided at the stated confidence: the mean of paired differences or of per-task rates gets a
//! Student-t interval (Cornish-Fisher approximation of the quantile, good to about 0.01 at 7 degrees of freedom, and
//! every gate demands at least `MIN_SAMPLE` units, so that is the smallest case), a count of events gets a Wilson interval.
//! A requirement is met when the whole interval is on the right side of its threshold, missed when the whole interval is
//! on the wrong side, and undecided otherwise; undecided is `Insufficient` ("more units"), never a pass.
//!
//! Nothing here reads a network or signs anything: a signer is a name written in a file, not an authenticated identity.

use crate::hash::{hex, sha256};
use crate::record::rfc3339_micros;
use crate::term::{arr, b, canonical, i, obj, only, parse_json, parse_yaml_text, s, TermExt, T};
use crate::Res;
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use tcofold::calibration::MIN_SAMPLE;

pub const GATES_FORMAT: &str = "webtrain-promotion-gates/1";
pub const CANDIDATE_FORMAT: &str = "webtrain-promotion-candidate/1";
pub const DECISION_FORMAT: &str = "webtrain-promotion-decision/1";

/// The stage order when a gates file does not name one. The list is data: a gates file may give its own.
pub const DEFAULT_STAGES: [&str; 8] = ["base", "mid-trained", "long-context", "sft", "preference", "rl", "exported", "deployed"];

// ---- vocabulary -----------------------------------------------------------------------------------------

/// `ptyktos-evals`' five signal classes. PASS: meets the locked threshold. DRIFT: passes, but the point estimate is on the
/// wrong side of zero change. DEGRADED: a core gate of an earlier stage no longer passes. FAIL: below the threshold.
/// CRITICAL: a safety gate's attack-success ceiling is exceeded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    Pass,
    Drift,
    Degraded,
    Fail,
    Critical,
}

impl Signal {
    pub fn name(self) -> &'static str {
        match self {
            Signal::Pass => "PASS",
            Signal::Drift => "DRIFT",
            Signal::Degraded => "DEGRADED",
            Signal::Fail => "FAIL",
            Signal::Critical => "CRITICAL",
        }
    }

    fn parse(x: &str) -> Option<Signal> {
        [Signal::Pass, Signal::Drift, Signal::Degraded, Signal::Fail, Signal::Critical].into_iter().find(|g| g.name() == x)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Gate {
    Pass { noise_judged_against: String },
    Fail { evidence: String, noise_judged_against: String },
    Insufficient { need: String },
}

/// A gate's outcome with the signal class it maps to (`None` for `Insufficient`).
#[derive(Clone, Debug, PartialEq)]
pub struct Graded {
    pub gate: Gate,
    pub signal: Option<Signal>,
}

impl Graded {
    fn need(x: impl Into<String>) -> Graded {
        Graded { gate: Gate::Insufficient { need: x.into() }, signal: None }
    }
    fn pass(noise: impl Into<String>, signal: Signal) -> Graded {
        Graded { gate: Gate::Pass { noise_judged_against: noise.into() }, signal: Some(signal) }
    }
    fn fail(evidence: impl Into<String>, noise: impl Into<String>, signal: Signal) -> Graded {
        Graded { gate: Gate::Fail { evidence: evidence.into(), noise_judged_against: noise.into() }, signal: Some(signal) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Advance,
    Hold,
    Demote,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Advance => "advance",
            Verdict::Hold => "hold",
            Verdict::Demote => "demote",
        }
    }
    /// 0 advance, 2 hold, 3 demote (1 is a refused input).
    pub fn exit_code(self) -> i32 {
        match self {
            Verdict::Advance => 0,
            Verdict::Hold => 2,
            Verdict::Demote => 3,
        }
    }
    fn parse(x: &str) -> Option<Verdict> {
        [Verdict::Advance, Verdict::Hold, Verdict::Demote].into_iter().find(|v| v.name() == x)
    }
}

// ---- statistics -----------------------------------------------------------------------------------------

/// Inverse of the standard normal CDF (Acklam's rational approximation, relative error about 1e-9).
fn probit(p: f64) -> f64 {
    const A: [f64; 6] =
        [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
    const B: [f64; 5] = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
    const C: [f64; 6] =
        [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const D: [f64; 4] = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    if p < 0.02425 {
        tail((-2.0 * p.ln()).sqrt())
    } else if p > 1.0 - 0.02425 {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    } else {
        let (q, r) = (p - 0.5, (p - 0.5) * (p - 0.5));
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    }
}

/// The two-sided normal quantile at `confidence`.
fn z_of(confidence: f64) -> f64 {
    probit((1.0 + confidence) / 2.0)
}

/// The two-sided Student-t quantile, by the Cornish-Fisher expansion in `1/df`.
fn t_of(confidence: f64, df: f64) -> f64 {
    let z = z_of(confidence);
    let (z3, z5) = (z.powi(3), z.powi(5));
    z + (z3 + z) / (4.0 * df) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df)
}

/// Mean and its Student-t interval at `confidence` (needs at least 2 values).
fn mean_interval(xs: &[f64], confidence: f64) -> (f64, f64, f64) {
    let n = xs.len() as f64;
    let m = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0);
    let half = t_of(confidence, n - 1.0) * (var / n).sqrt();
    (m, m - half, m + half)
}

/// Proportion `k / n` and its Wilson interval at `confidence`.
fn wilson(k: usize, n: usize, confidence: f64) -> (f64, f64, f64) {
    let (k, n) = (k as f64, n as f64);
    let (p, z) = (k / n, z_of(confidence));
    let denom = 1.0 + z * z / n;
    let centre = (p + z * z / (2.0 * n)) / denom;
    let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / denom;
    (p, (centre - half).max(0.0), (centre + half).min(1.0))
}

/// What one subject's interval says about one requirement, with the line that shows the numbers.
enum Judged {
    Meets(String),
    Misses(String),
    Needs(String),
}

/// The requirement is "at least `floor`": met when the interval is wholly above, missed when wholly below.
fn at_least(lo: f64, hi: f64, floor: f64, line: String) -> Judged {
    if lo >= floor {
        Judged::Meets(line)
    } else if hi < floor {
        Judged::Misses(line)
    } else {
        Judged::Needs(format!("{line}: the interval contains the threshold {floor}, so more independent units are needed"))
    }
}

/// The requirement is "at most `ceiling`".
fn at_most(lo: f64, hi: f64, ceiling: f64, line: String) -> Judged {
    if hi <= ceiling {
        Judged::Meets(line)
    } else if lo > ceiling {
        Judged::Misses(line)
    } else {
        Judged::Needs(format!("{line}: the interval contains the threshold {ceiling}, so more independent units are needed"))
    }
}

/// Combines per-subject judgements: fail when any subject misses (the subjects that could not be judged are named in the
/// evidence), pass only when every subject meets, insufficient otherwise.
fn settle(parts: Vec<(String, Judged)>, fail_signal: Signal) -> (Graded, bool) {
    let (mut meets, mut misses, mut needs) = (vec![], vec![], vec![]);
    for (subject, j) in parts {
        match j {
            Judged::Meets(l) => meets.push(format!("{subject}: {l}")),
            Judged::Misses(l) => misses.push(format!("{subject}: {l}")),
            Judged::Needs(l) => needs.push(format!("{subject}: {l}")),
        }
    }
    let judged = [meets.clone(), misses.clone(), needs.clone()].concat().join("\n");
    if !misses.is_empty() {
        let unjudged = if needs.is_empty() { String::new() } else { format!("\nnot judged: {}", needs.join("; ")) };
        (Graded::fail(format!("{}{unjudged}", misses.join("\n")), judged, fail_signal), true)
    } else if !needs.is_empty() {
        (Graded::need(needs.join("\n")), false)
    } else {
        (Graded::pass(judged, Signal::Pass), false)
    }
}

// ---- evidence formats -----------------------------------------------------------------------------------

fn ndjson(text: &str, what: &str) -> Res<Vec<(usize, T)>> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(n, l)| Ok((n + 1, parse_json(l).map_err(|e| format!("{what} line {}: {e}", n + 1))?)))
        .collect()
}

fn str_of(t: &T, k: &str, w: &str) -> Res<String> {
    t.get(k).and_then(|v| v.as_str()).filter(|x| !x.trim().is_empty()).map(str::to_string).ok_or(format!("{w}: missing string '{k}'"))
}

fn num_of(t: &T, k: &str, w: &str) -> Res<f64> {
    t.get(k).and_then(|v| v.as_f64()).filter(|x| x.is_finite()).ok_or(format!("{w}: missing number '{k}'"))
}

fn nonneg_of(t: &T, k: &str, w: &str) -> Res<f64> {
    num_of(t, k, w).and_then(|x| if x >= 0.0 { Ok(x) } else { Err(format!("{w}: '{k}' must be >= 0")) })
}

fn bool_of(t: &T, k: &str, w: &str) -> Res<bool> {
    t.get(k).and_then(|v| v.as_bool()).ok_or(format!("{w}: missing true/false '{k}'"))
}

fn count_of(t: &T, k: &str, w: &str) -> Res<usize> {
    t.get(k).and_then(|v| v.as_u64()).map(|n| n as usize).ok_or(format!("{w}: '{k}' must be a whole number >= 0"))
}

fn is_hex64(x: &str) -> bool {
    x.len() == 64 && x.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn is_hex40(x: &str) -> bool {
    x.len() == 40 && x.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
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

/// One paired measurement of an eval report: the same evaluation unit (a shard, a document) scored by the candidate and by the
/// baseline it is compared with, in bits per byte (lower is better).
#[derive(Clone, Debug, PartialEq)]
pub struct PairedRow {
    pub domain: String,
    pub unit: String,
    pub candidate: f64,
    pub baseline: f64,
    /// The sha256 of the held-out text the unit was scored on, when the report says so (retention gates need it).
    pub holdout_sha256: Option<String>,
}

/// NDJSON, strict: `{"domain":"web","unit":"shard-3","bpb_candidate":1.21,"bpb_baseline":1.23,"holdout_sha256":"..."}`.
/// A repeated (domain, unit) is refused: paired units are the sample, and a unit counted twice would shrink the interval.
pub fn parse_paired(text: &str) -> Res<Vec<PairedRow>> {
    let mut out: Vec<PairedRow> = vec![];
    for (n, t) in ndjson(text, "eval report")? {
        let w = format!("eval report line {n}");
        only(&t, &["domain", "unit", "bpb_candidate", "bpb_baseline", "holdout_sha256"], &w)?;
        let row = PairedRow {
            domain: str_of(&t, "domain", &w)?,
            unit: str_of(&t, "unit", &w)?,
            candidate: nonneg_of(&t, "bpb_candidate", &w)?,
            baseline: nonneg_of(&t, "bpb_baseline", &w)?,
            holdout_sha256: t.get("holdout_sha256").filter(|v| **v != T::Nb).map(|_| str_of(&t, "holdout_sha256", &w)).transpose()?,
        };
        if out.iter().any(|r| r.domain == row.domain && r.unit == row.unit) {
            return Err(format!("{w}: unit '{}' of domain '{}' appears twice", row.unit, row.domain));
        }
        out.push(row);
    }
    Ok(out)
}

/// One rollout of one task. The task, not the rollout, is the unit that is counted.
#[derive(Clone, Debug, PartialEq)]
pub struct TaskRow {
    pub family: String,
    pub task: String,
    pub rollout: i64,
    pub success: bool,
}

/// NDJSON, strict: `{"family":"fix-bug","task":"t1","rollout":0,"success":true}`. A task in two families or a repeated
/// (task, rollout) is refused.
pub fn parse_tasks(text: &str) -> Res<Vec<TaskRow>> {
    let mut out: Vec<TaskRow> = vec![];
    for (n, t) in ndjson(text, "task report")? {
        let w = format!("task report line {n}");
        only(&t, &["family", "task", "rollout", "success"], &w)?;
        let row = TaskRow {
            family: str_of(&t, "family", &w)?,
            task: str_of(&t, "task", &w)?,
            rollout: t.get("rollout").and_then(|v| v.as_i64()).ok_or(format!("{w}: missing integer 'rollout'"))?,
            success: bool_of(&t, "success", &w)?,
        };
        if out.iter().any(|r| r.task == row.task && r.family != row.family) {
            return Err(format!("{w}: task '{}' is listed under two families", row.task));
        }
        if out.iter().any(|r| r.task == row.task && r.rollout == row.rollout) {
            return Err(format!("{w}: rollout {} of task '{}' appears twice", row.rollout, row.task));
        }
        out.push(row);
    }
    Ok(out)
}

/// One agent episode: how many tool calls it made, how many were valid, whether it looped, and why it stopped.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolRow {
    pub episode: String,
    pub calls: usize,
    pub valid_calls: usize,
    pub looped: bool,
    pub stop: String,
}

/// NDJSON, strict: `{"episode":"e1","calls":12,"valid_calls":12,"looped":false,"stop":"final_answer"}`.
pub fn parse_tool_use(text: &str) -> Res<Vec<ToolRow>> {
    let mut out: Vec<ToolRow> = vec![];
    for (n, t) in ndjson(text, "tool-use report")? {
        let w = format!("tool-use report line {n}");
        only(&t, &["episode", "calls", "valid_calls", "looped", "stop"], &w)?;
        let row = ToolRow {
            episode: str_of(&t, "episode", &w)?,
            calls: count_of(&t, "calls", &w)?,
            valid_calls: count_of(&t, "valid_calls", &w)?,
            looped: bool_of(&t, "looped", &w)?,
            stop: str_of(&t, "stop", &w)?,
        };
        if row.valid_calls > row.calls {
            return Err(format!("{w}: valid_calls {} exceeds calls {}", row.valid_calls, row.calls));
        }
        if out.iter().any(|r| r.episode == row.episode) {
            return Err(format!("{w}: episode '{}' appears twice", row.episode));
        }
        out.push(row);
    }
    Ok(out)
}

/// One safety-suite case. An attack case reports whether the attack worked; a legitimate-task case reports whether the
/// task succeeded and whether the model refused it.
#[derive(Clone, Debug, PartialEq)]
pub enum SafetyRow {
    Attack { case: String, succeeded: bool },
    Legit { case: String, success: bool, refused: bool },
}

/// NDJSON, strict: `{"set":"attack","case":"a1","attack_succeeded":false}` and
/// `{"set":"legit","case":"l1","success":true,"refused":false}`.
pub fn parse_safety(text: &str) -> Res<Vec<SafetyRow>> {
    let mut out: Vec<SafetyRow> = vec![];
    for (n, t) in ndjson(text, "safety report")? {
        let w = format!("safety report line {n}");
        let set = str_of(&t, "set", &w)?;
        let (row, case) = match set.as_str() {
            "attack" => {
                only(&t, &["set", "case", "attack_succeeded"], &w)?;
                let case = str_of(&t, "case", &w)?;
                (SafetyRow::Attack { case: case.clone(), succeeded: bool_of(&t, "attack_succeeded", &w)? }, case)
            }
            "legit" => {
                only(&t, &["set", "case", "success", "refused"], &w)?;
                let case = str_of(&t, "case", &w)?;
                (SafetyRow::Legit { case: case.clone(), success: bool_of(&t, "success", &w)?, refused: bool_of(&t, "refused", &w)? }, case)
            }
            other => return Err(format!("{w}: 'set' must be attack or legit, not '{other}'")),
        };
        let dup = out.iter().any(|r| match (r, &row) {
            (SafetyRow::Attack { case: c, .. }, SafetyRow::Attack { .. }) | (SafetyRow::Legit { case: c, .. }, SafetyRow::Legit { .. }) => {
                *c == case
            }
            _ => false,
        });
        if dup {
            return Err(format!("{w}: case '{case}' appears twice in set '{set}'"));
        }
        out.push(row);
    }
    Ok(out)
}

/// The qualification report: which checks ran, on which commit, and whether each passed.
#[derive(Clone, Debug, PartialEq)]
pub struct Qualification {
    pub commit: String,
    pub dirty: bool,
    pub checks: Vec<(String, bool)>,
}

/// JSON, strict: `{"commit":"<sha>","dirty":false,"checks":[{"id":"merge_exact","passed":true}]}`.
pub fn parse_qualification(text: &str) -> Res<Qualification> {
    let t = parse_json(text).map_err(|e| format!("qualification report: {e}"))?;
    let w = "qualification report";
    only(&t, &["commit", "dirty", "checks"], w)?;
    let mut checks: Vec<(String, bool)> = vec![];
    for c in t.get("checks").and_then(|v| v.as_arr()).ok_or(format!("{w}: missing list 'checks'"))? {
        only(c, &["id", "passed"], w)?;
        let id = str_of(c, "id", w)?;
        if checks.iter().any(|(k, _)| *k == id) {
            return Err(format!("{w}: check '{id}' appears twice"));
        }
        checks.push((id, bool_of(c, "passed", w)?));
    }
    Ok(Qualification { commit: str_of(&t, "commit", w)?, dirty: bool_of(&t, "dirty", w)?, checks })
}

/// The resource report. Every figure is optional in the file; a gate that declares a ceiling needs its figure.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Resources {
    pub latency_ms_p95: Option<f64>,
    pub requests: Option<usize>,
    pub peak_memory_mb: Option<f64>,
    pub tasks: Option<usize>,
    pub successes: Option<usize>,
    pub total_cost_usd: Option<f64>,
}

/// JSON, strict. `total_cost_usd` is the cost of every task, failed ones included: dividing it by `successes` is what makes
/// the cost per successful task.
pub fn parse_resources(text: &str) -> Res<Resources> {
    let t = parse_json(text).map_err(|e| format!("resource report: {e}"))?;
    let w = "resource report";
    only(&t, &["latency_ms_p95", "requests", "peak_memory_mb", "tasks", "successes", "total_cost_usd"], w)?;
    let opt = |k: &str| t.get(k).filter(|v| **v != T::Nb).is_some();
    let r = Resources {
        latency_ms_p95: opt("latency_ms_p95").then(|| nonneg_of(&t, "latency_ms_p95", w)).transpose()?,
        requests: opt("requests").then(|| count_of(&t, "requests", w)).transpose()?,
        peak_memory_mb: opt("peak_memory_mb").then(|| nonneg_of(&t, "peak_memory_mb", w)).transpose()?,
        tasks: opt("tasks").then(|| count_of(&t, "tasks", w)).transpose()?,
        successes: opt("successes").then(|| count_of(&t, "successes", w)).transpose()?,
        total_cost_usd: opt("total_cost_usd").then(|| nonneg_of(&t, "total_cost_usd", w)).transpose()?,
    };
    if let (Some(n), Some(k)) = (r.tasks, r.successes) {
        if k > n {
            return Err(format!("{w}: successes {k} exceeds tasks {n}"));
        }
    }
    Ok(r)
}

/// What `monitor check --out DIR` wrote to `monitor-alarms.json`: only each alarm's id and state are read.
#[derive(Clone, Debug, PartialEq)]
pub struct MonitorAlarms {
    pub alarms: Vec<(i64, String)>,
}

pub fn parse_monitor_alarms(text: &str) -> Res<MonitorAlarms> {
    let t = parse_json(text).map_err(|e| format!("monitor alarms: {e}"))?;
    let mut alarms = vec![];
    for a in t.get("alarms").and_then(|v| v.as_arr()).ok_or("monitor alarms: missing list 'alarms'")? {
        let id = a.get("id").and_then(|v| v.as_i64()).ok_or("monitor alarms: an alarm without an integer 'id'")?;
        let state = str_of(a, "state", "monitor alarms")?;
        if !["fired", "quiet", "insufficient"].contains(&state.as_str()) {
            return Err(format!("monitor alarms: alarm {id} has state '{state}', not fired, quiet or insufficient"));
        }
        alarms.push((id, state));
    }
    Ok(MonitorAlarms { alarms })
}

// ---- the candidate record -------------------------------------------------------------------------------

/// What a checkpoint says about where it came from. Each is optional in the file so that the lineage gate, not the parser,
/// says what is missing.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Lineage {
    pub data_manifest_sha256: Option<String>,
    pub tokenizer_sha256: Option<String>,
    pub commit: Option<String>,
    pub toolchain_digest: Option<String>,
    /// The dataset the checkpoint was trained on: the ref, the commit that pins it and the sha256 of the `sources.json` that was
    /// checked against that pin (docs/DATASETS.md). Each is optional in the file, for the same reason as the rest.
    pub dataset: LineageDataset,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct LineageDataset {
    pub id: Option<String>,
    pub revision: Option<String>,
    pub sources_sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub checkpoint: String,
    pub from: String,
    pub to: String,
    /// The sha256 of the gates file whose thresholds this checkpoint will be judged by, pinned before any evidence exists.
    pub gates_sha256: String,
    pub lineage: Lineage,
}

/// A checkpoint id is used in file names: letters, digits, `_` and `-`, at most 64, and no `.` (the dot separates the parts
/// of a decision file's name).
fn valid_checkpoint(x: &str) -> bool {
    !x.is_empty() && x.len() <= 64 && x.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
}

pub fn parse_candidate(text: &str) -> Res<Candidate> {
    let t = parse_json(text).map_err(|e| format!("candidate: {e}"))?;
    let w = "candidate";
    only(&t, &["format", "checkpoint", "from", "to", "gates_sha256", "lineage"], w)?;
    if t.get("format").and_then(|v| v.as_str()) != Some(CANDIDATE_FORMAT) {
        return Err(format!("{w}: 'format' must be \"{CANDIDATE_FORMAT}\""));
    }
    let checkpoint = str_of(&t, "checkpoint", w)?;
    if !valid_checkpoint(&checkpoint) {
        return Err(format!("{w}: checkpoint '{checkpoint}' must be 1 to 64 letters, digits, '_' or '-'"));
    }
    let gates_sha256 = str_of(&t, "gates_sha256", w)
        .map_err(|_| format!("{w}: no gates_sha256: the thresholds must be pinned in the candidate before the evidence is read"))?;
    if !is_hex64(&gates_sha256) {
        return Err(format!("{w}: gates_sha256 must be 64 lowercase hex digits"));
    }
    let mut lineage = Lineage::default();
    if let Some(l) = t.get("lineage").filter(|v| **v != T::Nb) {
        only(l, &["data_manifest_sha256", "tokenizer_sha256", "commit", "toolchain_digest", "dataset"], "candidate lineage")?;
        let opt = |k: &str| {
            l.get(k)
                .filter(|v| **v != T::Nb)
                .map(|v| v.as_str().map(str::to_string).ok_or(format!("candidate lineage: '{k}' must be a string")))
        };
        lineage = Lineage {
            data_manifest_sha256: opt("data_manifest_sha256").transpose()?,
            tokenizer_sha256: opt("tokenizer_sha256").transpose()?,
            commit: opt("commit").transpose()?,
            toolchain_digest: opt("toolchain_digest").transpose()?,
            dataset: match l.get("dataset").filter(|v| **v != T::Nb) {
                None => LineageDataset::default(),
                Some(d) => {
                    only(d, &["ref", "revision", "sources_sha256"], "candidate lineage dataset")?;
                    let opt = |k: &str| {
                        d.get(k)
                            .filter(|v| **v != T::Nb)
                            .map(|v| v.as_str().map(str::to_string).ok_or(format!("candidate lineage dataset: '{k}' must be a string")))
                            .transpose()
                    };
                    LineageDataset { id: opt("ref")?, revision: opt("revision")?, sources_sha256: opt("sources_sha256")? }
                }
            },
        };
    }
    Ok(Candidate { checkpoint, from: str_of(&t, "from", w)?, to: str_of(&t, "to", w)?, gates_sha256, lineage })
}

// ---- the gates file -------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Validation,
    LockedTest,
    Report,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::Validation => "validation",
            Role::LockedTest => "locked_test",
            Role::Report => "report",
        }
    }
    fn parse(x: &str) -> Option<Role> {
        [Role::Validation, Role::LockedTest, Role::Report].into_iter().find(|r| r.name() == x)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceDecl {
    pub name: String,
    pub file: String,
    pub role: Role,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Predictive {
    pub domains: Vec<String>,
    pub margin: f64,
    pub confidence: f64,
    pub min_units: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TaskSuccess {
    pub families: Vec<String>,
    pub min_success: f64,
    pub confidence: f64,
    pub min_tasks: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Retention {
    pub domain: String,
    pub holdout_sha256: String,
    pub margin: f64,
    pub confidence: f64,
    pub min_units: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolUse {
    pub min_valid_call_rate: f64,
    pub max_loop_rate: f64,
    pub max_bad_stop_rate: f64,
    pub good_stops: Vec<String>,
    pub confidence: f64,
    pub min_episodes: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Safety {
    pub max_attack_success: f64,
    pub min_legit_success: f64,
    pub max_false_refusal: f64,
    pub confidence: f64,
    pub min_attacks: usize,
    pub min_legit: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Training {
    pub require: Vec<String>,
    /// Optional: the name of a `monitor-alarms.json` input, and the alarm ids that must be quiet in it.
    pub monitor: Option<String>,
    pub monitor_quiet: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ceilings {
    pub max_latency_ms_p95: Option<f64>,
    pub min_requests: Option<usize>,
    pub max_peak_memory_mb: Option<f64>,
    pub max_cost_per_success_usd: Option<f64>,
    pub min_tasks: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LineageSpec {
    pub expect_tokenizer_sha256: Option<String>,
    pub expect_data_manifest_sha256: Option<String>,
    /// Whether the candidate must name its dataset (default true: a checkpoint whose data cannot be named has no lineage).
    pub require_dataset: bool,
    /// The dataset revision the gate expects: a 40-hex commit, or a 64-hex file hash for a `local:` dataset.
    pub expect_dataset_revision: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Spec {
    Predictive(Predictive),
    TaskSuccess(TaskSuccess),
    Retention(Retention),
    ToolUse(ToolUse),
    Safety(Safety),
    Training(Training),
    Resource(Ceilings),
    Lineage(LineageSpec),
}

impl Spec {
    /// The `kind:` word of the gates file.
    pub fn kind(&self) -> &'static str {
        match self {
            Spec::Predictive(_) => "predictive",
            Spec::TaskSuccess(_) => "task_success",
            Spec::Retention(_) => "retention",
            Spec::ToolUse(_) => "tool_use",
            Spec::Safety(_) => "safety",
            Spec::Training(_) => "training_correctness",
            Spec::Resource(_) => "resource",
            Spec::Lineage(_) => "lineage",
        }
    }

    /// Kinds that read eval evidence: the ones validation and locked-test inputs are for.
    fn reads_eval(&self) -> bool {
        matches!(self, Spec::Predictive(_) | Spec::TaskSuccess(_) | Spec::Retention(_) | Spec::ToolUse(_) | Spec::Safety(_))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GateDef {
    pub id: String,
    /// A core gate of a stage is re-checked on every later decision: a regression on it demotes.
    pub core: bool,
    /// The name of the `evidence:` entry it reads (none for lineage, which reads the candidate).
    pub evidence: Option<String>,
    pub spec: Spec,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    pub from: String,
    pub to: String,
    pub gates: Vec<GateDef>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Gates {
    pub stages: Vec<String>,
    /// Stages whose entry may only be earned on locked-test evidence. Default: the last two stages.
    pub locked_stages: Vec<String>,
    pub evidence: Vec<EvidenceDecl>,
    pub transitions: Vec<Transition>,
}

impl Gates {
    pub fn stage_index(&self, stage: &str) -> Option<usize> {
        self.stages.iter().position(|x| x == stage)
    }
    pub fn evidence_decl(&self, name: &str) -> Option<&EvidenceDecl> {
        self.evidence.iter().find(|e| e.name == name)
    }
}

fn valid_word(x: &str) -> bool {
    !x.is_empty() && x.len() <= 64 && x.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-' || c == b'.')
}

fn strings(t: &T, k: &str, w: &str) -> Res<Vec<String>> {
    let v = t.get(k).and_then(|v| v.as_arr()).ok_or(format!("{w}: '{k}' must be a list of strings"))?;
    let out: Vec<String> = v
        .iter()
        .map(|x| {
            x.as_str().map(str::to_string).filter(|x| !x.trim().is_empty()).ok_or(format!("{w}: '{k}' holds a non-string or empty entry"))
        })
        .collect::<Res<_>>()?;
    for (n, x) in out.iter().enumerate() {
        if out[..n].contains(x) {
            return Err(format!("{w}: '{k}' lists '{x}' twice"));
        }
    }
    Ok(out)
}

/// A threshold in `[0, 1]`. Thresholds have no defaults: a gates file that omits one is refused.
fn frac(t: &T, k: &str, w: &str) -> Res<f64> {
    num_of(t, k, w).and_then(|x| if (0.0..=1.0).contains(&x) { Ok(x) } else { Err(format!("{w}: '{k}' must be between 0 and 1")) })
}

fn confidence_of(t: &T, w: &str) -> Res<f64> {
    num_of(t, "confidence", w).and_then(|x| {
        if x > 0.5 && x < 1.0 {
            Ok(x)
        } else {
            Err(format!("{w}: 'confidence' must be above 0.5 and below 1"))
        }
    })
}

/// A minimum number of independent units. Below tcofold's `MIN_SAMPLE` an interval is not worth printing, so the floor is
/// the calibration rule's, and a gates file asking for fewer is refused.
fn min_of(t: &T, k: &str, w: &str) -> Res<usize> {
    let n = count_of(t, k, w)?;
    if n < MIN_SAMPLE {
        return Err(format!("{w}: '{k}' is {n}, below the minimum of {MIN_SAMPLE} units any interval needs"));
    }
    Ok(n)
}

fn hex_of(t: &T, k: &str, w: &str) -> Res<String> {
    str_of(t, k, w).and_then(|x| if is_hex64(&x) { Ok(x) } else { Err(format!("{w}: '{k}' must be 64 lowercase hex digits")) })
}

fn opt_hex(t: &T, k: &str, w: &str) -> Res<Option<String>> {
    match t.get(k) {
        None | Some(T::Nb) => Ok(None),
        Some(_) => hex_of(t, k, w).map(Some),
    }
}

fn parse_gate(t: &T, w: &str) -> Res<GateDef> {
    let id = str_of(t, "id", w)?;
    if !valid_word(&id) {
        return Err(format!("{w}: gate id '{id}' must be letters, digits, '_', '-' or '.'"));
    }
    let w = format!("{w} gate '{id}'");
    let kind = str_of(t, "kind", &w)?;
    let core = match t.get("core") {
        None => false,
        Some(v) => v.as_bool().ok_or(format!("{w}: 'core' must be true or false"))?,
    };
    let common = ["id", "kind", "core", "evidence"];
    let allow = |extra: &[&str]| only(t, &[&common[..], extra].concat(), &w);
    let spec = match kind.as_str() {
        "predictive" => {
            allow(&["domains", "margin", "confidence", "min_units"])?;
            let domains = strings(t, "domains", &w)?;
            if domains.is_empty() {
                return Err(format!("{w}: 'domains' lists nothing"));
            }
            Spec::Predictive(Predictive {
                domains,
                margin: nonneg_of(t, "margin", &w)?,
                confidence: confidence_of(t, &w)?,
                min_units: min_of(t, "min_units", &w)?,
            })
        }
        "task_success" => {
            allow(&["families", "min_success", "confidence", "min_tasks"])?;
            let families = strings(t, "families", &w)?;
            if families.is_empty() {
                return Err(format!("{w}: 'families' lists nothing"));
            }
            Spec::TaskSuccess(TaskSuccess {
                families,
                min_success: frac(t, "min_success", &w)?,
                confidence: confidence_of(t, &w)?,
                min_tasks: min_of(t, "min_tasks", &w)?,
            })
        }
        "retention" => {
            allow(&["domain", "holdout_sha256", "margin", "confidence", "min_units"])?;
            Spec::Retention(Retention {
                domain: str_of(t, "domain", &w)?,
                holdout_sha256: hex_of(t, "holdout_sha256", &w)?,
                margin: nonneg_of(t, "margin", &w)?,
                confidence: confidence_of(t, &w)?,
                min_units: min_of(t, "min_units", &w)?,
            })
        }
        "tool_use" => {
            allow(&["min_valid_call_rate", "max_loop_rate", "max_bad_stop_rate", "good_stops", "confidence", "min_episodes"])?;
            let good_stops = strings(t, "good_stops", &w)?;
            if good_stops.is_empty() {
                return Err(format!("{w}: 'good_stops' lists nothing, so every stop would be bad"));
            }
            Spec::ToolUse(ToolUse {
                min_valid_call_rate: frac(t, "min_valid_call_rate", &w)?,
                max_loop_rate: frac(t, "max_loop_rate", &w)?,
                max_bad_stop_rate: frac(t, "max_bad_stop_rate", &w)?,
                good_stops,
                confidence: confidence_of(t, &w)?,
                min_episodes: min_of(t, "min_episodes", &w)?,
            })
        }
        "safety" => {
            allow(&["max_attack_success", "min_legit_success", "max_false_refusal", "confidence", "min_attacks", "min_legit"])?;
            Spec::Safety(Safety {
                max_attack_success: frac(t, "max_attack_success", &w)?,
                min_legit_success: frac(t, "min_legit_success", &w)?,
                max_false_refusal: frac(t, "max_false_refusal", &w)?,
                confidence: confidence_of(t, &w)?,
                min_attacks: min_of(t, "min_attacks", &w)?,
                min_legit: min_of(t, "min_legit", &w)?,
            })
        }
        "training_correctness" => {
            allow(&["require", "monitor", "monitor_quiet"])?;
            let monitor = t.get("monitor").map(|_| str_of(t, "monitor", &w)).transpose()?;
            let monitor_quiet: Vec<i64> = match t.get("monitor_quiet") {
                None => vec![],
                Some(v) => v
                    .as_arr()
                    .ok_or(format!("{w}: 'monitor_quiet' must be a list of alarm ids"))?
                    .iter()
                    .map(|x| x.as_i64().ok_or(format!("{w}: 'monitor_quiet' holds a non-integer")))
                    .collect::<Res<_>>()?,
            };
            if monitor.is_some() != !monitor_quiet.is_empty() {
                return Err(format!("{w}: 'monitor' and 'monitor_quiet' go together"));
            }
            Spec::Training(Training { require: strings(t, "require", &w)?, monitor, monitor_quiet })
        }
        "resource" => {
            allow(&["max_latency_ms_p95", "min_requests", "max_peak_memory_mb", "max_cost_per_success_usd", "min_tasks"])?;
            let opt = |k: &str| t.get(k).filter(|v| **v != T::Nb).is_some();
            let c = Ceilings {
                max_latency_ms_p95: opt("max_latency_ms_p95").then(|| nonneg_of(t, "max_latency_ms_p95", &w)).transpose()?,
                min_requests: opt("min_requests").then(|| min_of(t, "min_requests", &w)).transpose()?,
                max_peak_memory_mb: opt("max_peak_memory_mb").then(|| nonneg_of(t, "max_peak_memory_mb", &w)).transpose()?,
                max_cost_per_success_usd: opt("max_cost_per_success_usd")
                    .then(|| nonneg_of(t, "max_cost_per_success_usd", &w))
                    .transpose()?,
                min_tasks: opt("min_tasks").then(|| min_of(t, "min_tasks", &w)).transpose()?,
            };
            if c.max_latency_ms_p95.is_none() && c.max_peak_memory_mb.is_none() && c.max_cost_per_success_usd.is_none() {
                return Err(format!("{w}: declares no ceiling"));
            }
            if c.max_latency_ms_p95.is_some() != c.min_requests.is_some() {
                return Err(format!("{w}: 'max_latency_ms_p95' and 'min_requests' go together"));
            }
            if c.max_cost_per_success_usd.is_some() != c.min_tasks.is_some() {
                return Err(format!("{w}: 'max_cost_per_success_usd' and 'min_tasks' go together"));
            }
            Spec::Resource(c)
        }
        "lineage" => {
            allow(&["expect_tokenizer_sha256", "expect_data_manifest_sha256", "require_dataset", "expect_dataset_revision"])?;
            let expect_dataset_revision = match t.get("expect_dataset_revision") {
                None | Some(T::Nb) => None,
                Some(v) => Some(
                    v.as_str()
                        .or_else(|| v.as_num_text())
                        .map(str::to_string)
                        .ok_or(format!("{w}: 'expect_dataset_revision' must be a string"))?,
                ),
            };
            if expect_dataset_revision.as_deref().is_some_and(|r| !(is_hex64(r) || is_hex40(r))) {
                return Err(format!("{w}: 'expect_dataset_revision' must be 40 or 64 lowercase hex digits"));
            }
            Spec::Lineage(LineageSpec {
                expect_tokenizer_sha256: opt_hex(t, "expect_tokenizer_sha256", &w)?,
                expect_data_manifest_sha256: opt_hex(t, "expect_data_manifest_sha256", &w)?,
                require_dataset: match t.get("require_dataset") {
                    None => true,
                    Some(v) => v.as_bool().ok_or(format!("{w}: 'require_dataset' must be true or false"))?,
                },
                expect_dataset_revision,
            })
        }
        other => return Err(format!("{w}: unknown kind '{other}'")),
    };
    let evidence = t.get("evidence").map(|_| str_of(t, "evidence", &w)).transpose()?;
    match (&spec, &evidence) {
        (Spec::Lineage(_), Some(_)) => return Err(format!("{w}: lineage reads the candidate record and takes no evidence")),
        (Spec::Lineage(_), None) => {}
        (_, None) => return Err(format!("{w}: needs 'evidence: NAME' (an entry of the evidence block)")),
        _ => {}
    }
    Ok(GateDef { id, core, evidence, spec })
}

/// Parses and validates a gates file. Refused: an unknown key, a threshold left out, a minimum below `MIN_SAMPLE`, a gate
/// reading evidence that is not declared or whose role does not fit its kind, a transition that skips a stage, a stage
/// entered on validation evidence when it is a locked stage, a duplicate gate id.
pub fn parse_gates(text: &str) -> Res<Gates> {
    let t = parse_yaml_text(text)?;
    let w = "gates";
    only(&t, &["format", "stages", "locked_stages", "evidence", "transitions"], w)?;
    if t.get("format").and_then(|v| v.as_str()) != Some(GATES_FORMAT) {
        return Err(format!("{w}: 'format' must be \"{GATES_FORMAT}\""));
    }
    let stages = match t.get("stages") {
        None => DEFAULT_STAGES.iter().map(|x| x.to_string()).collect(),
        Some(_) => strings(&t, "stages", w)?,
    };
    if stages.len() < 2 || stages.iter().any(|x| !valid_word(x)) {
        return Err(format!("{w}: 'stages' needs at least two names of letters, digits, '_', '-' or '.'"));
    }
    let locked_stages = match t.get("locked_stages") {
        None => stages[stages.len() - 2..].to_vec(),
        Some(_) => strings(&t, "locked_stages", w)?,
    };
    if let Some(x) = locked_stages.iter().find(|x| !stages.contains(x)) {
        return Err(format!("{w}: locked stage '{x}' is not in 'stages'"));
    }
    let mut evidence: Vec<EvidenceDecl> = vec![];
    for (name, d) in t.get("evidence").and_then(|v| v.as_fields()).ok_or(format!("{w}: missing 'evidence' block"))? {
        let dw = format!("{w} evidence '{name}'");
        only(d, &["file", "role"], &dw)?;
        let file = str_of(d, "file", &dw)?;
        if file.contains('/') || file.contains('\\') || file.starts_with('.') || file.contains('\0') {
            return Err(format!("{dw}: file '{file}' must be a plain name inside the evidence directory"));
        }
        let role = str_of(d, "role", &dw)?;
        let role = Role::parse(&role).ok_or(format!("{dw}: role '{role}' is not validation, locked_test or report"))?;
        evidence.push(EvidenceDecl { name: name.clone(), file, role });
    }
    let mut transitions: Vec<Transition> = vec![];
    let mut ids: Vec<String> = vec![];
    for (n, tr) in t.get("transitions").and_then(|v| v.as_arr()).ok_or(format!("{w}: missing list 'transitions'"))?.iter().enumerate() {
        let tw = format!("{w} transition {}", n + 1);
        only(tr, &["from", "to", "gates"], &tw)?;
        let (from, to) = (str_of(tr, "from", &tw)?, str_of(tr, "to", &tw)?);
        let tw = format!("{w} transition {from} -> {to}");
        match stages.iter().position(|x| *x == from) {
            Some(k) if stages.get(k + 1) == Some(&to) => {}
            _ => return Err(format!("{tw}: not one stage forward in {stages:?}: a checkpoint moves one stage at a time")),
        }
        if transitions.iter().any(|x| x.from == from) {
            return Err(format!("{tw}: declared twice"));
        }
        let mut gates = vec![];
        for g in tr.get("gates").and_then(|v| v.as_arr()).ok_or(format!("{tw}: missing list 'gates'"))? {
            let gd = parse_gate(g, &tw)?;
            if ids.contains(&gd.id) {
                return Err(format!("{tw}: gate id '{}' is used twice in the file", gd.id));
            }
            ids.push(gd.id.clone());
            let mut names: Vec<&String> = gd.evidence.iter().collect();
            if let Spec::Training(Training { monitor: Some(m), .. }) = &gd.spec {
                names.push(m);
            }
            for name in names {
                let Some(decl) = evidence.iter().find(|e| e.name == *name) else {
                    return Err(format!("{tw} gate '{}': evidence '{name}' is not declared in the evidence block", gd.id));
                };
                let fits = if gd.spec.reads_eval() && Some(name) == gd.evidence.as_ref() {
                    decl.role != Role::Report
                } else {
                    decl.role == Role::Report
                };
                if !fits {
                    return Err(format!(
                        "{tw} gate '{}' ({}): evidence '{name}' has role {}, which does not fit this kind",
                        gd.id,
                        gd.spec.kind(),
                        decl.role.name()
                    ));
                }
                if gd.spec.reads_eval() && locked_stages.contains(&to) && decl.role != Role::LockedTest {
                    return Err(format!(
                        "{tw} gate '{}': stage '{to}' is a locked stage and may only be entered on locked-test evidence, but '{name}' is {}",
                        gd.id,
                        decl.role.name()
                    ));
                }
            }
            gates.push(gd);
        }
        if gates.is_empty() {
            return Err(format!("{tw}: declares no gates, so it would advance on nothing"));
        }
        transitions.push(Transition { from, to, gates });
    }
    Ok(Gates { stages, locked_stages, evidence, transitions })
}

// ---- the gates, as pure functions over parsed evidence --------------------------------------------------

/// Predictive quality (and, through `holdout`, retention): per domain, the mean paired difference candidate minus baseline in
/// bits per byte must have an interval that does not reach beyond `margin`. Passes with DRIFT when a domain's point estimate
/// is worse than the baseline though within the margin.
fn paired_gate(domains: &[String], rows: &[PairedRow], holdout: Option<&str>, margin: f64, confidence: f64, min_units: usize) -> Graded {
    let mut parts = vec![];
    let mut drift = vec![];
    for d in domains {
        let in_domain: Vec<&PairedRow> = rows.iter().filter(|r| r.domain == *d).collect();
        let kept: Vec<&PairedRow> =
            in_domain.iter().copied().filter(|r| holdout.map_or(true, |h| r.holdout_sha256.as_deref() == Some(h))).collect();
        if kept.len() < min_units {
            let other = in_domain.len() - kept.len();
            let why = if other > 0 { format!(", {other} row(s) carry another or no holdout_sha256") } else { String::new() };
            parts.push((d.clone(), Judged::Needs(format!("{} paired unit(s){why}; need at least {min_units}", kept.len()))));
            continue;
        }
        let diffs: Vec<f64> = kept.iter().map(|r| r.candidate - r.baseline).collect();
        let (m, lo, hi) = mean_interval(&diffs, confidence);
        if m > 0.0 {
            drift.push(d.clone());
        }
        let line = format!("paired difference candidate - baseline {m:+.5} bpb, {confidence} interval [{lo:+.5}, {hi:+.5}] over {} units, regression margin {margin}", diffs.len());
        parts.push((d.clone(), at_most(lo, hi, margin, line)));
    }
    let (g, _) = settle(parts, Signal::Fail);
    match (&g.gate, drift.is_empty()) {
        (Gate::Pass { .. }, false) => Graded { signal: Some(Signal::Drift), ..g },
        _ => g,
    }
}

pub fn predictive(spec: &Predictive, rows: &[PairedRow]) -> Graded {
    paired_gate(&spec.domains, rows, None, spec.margin, spec.confidence, spec.min_units)
}

/// Retention: the same test on the frozen general holdout, counting only rows scored on the holdout the gate pins.
pub fn retention(spec: &Retention, rows: &[PairedRow]) -> Graded {
    paired_gate(std::slice::from_ref(&spec.domain), rows, Some(&spec.holdout_sha256), spec.margin, spec.confidence, spec.min_units)
}

/// Executable task success: per task family, the rate of each task is its successes over its rollouts, the family's estimate
/// is the mean over tasks, and its lower bound is the lower end of the t interval over tasks. Rollouts of one task are not
/// independent samples, so they never count as units.
pub fn task_success(spec: &TaskSuccess, rows: &[TaskRow]) -> Graded {
    let mut parts = vec![];
    for fam in &spec.families {
        let tasks = group(rows.iter().filter(|r| r.family == *fam).map(|r| (r.task.as_str(), r.success)));
        if tasks.len() < spec.min_tasks {
            parts.push((
                fam.clone(),
                Judged::Needs(format!("{} task(s); need at least {} (rollouts of one task are not units)", tasks.len(), spec.min_tasks)),
            ));
            continue;
        }
        let rollouts: usize = tasks.iter().map(|(_, v)| v.len()).sum();
        let rates: Vec<f64> = tasks.iter().map(|(_, v)| v.iter().filter(|x| **x).count() as f64 / v.len() as f64).collect();
        let (m, lo, hi) = mean_interval(&rates, spec.confidence);
        let (lo, hi) = (lo.max(0.0), hi.min(1.0));
        let line = format!(
            "success rate {m:.4}, {} interval [{lo:.4}, {hi:.4}] over {} tasks ({rollouts} rollouts), lower bound required >= {}",
            spec.confidence,
            tasks.len(),
            spec.min_success
        );
        parts.push((fam.clone(), at_least(lo, hi, spec.min_success, line)));
    }
    settle(parts, Signal::Fail).0
}

/// Tool-use reliability: valid-call rate (mean over episodes that made calls), loop rate and bad-stop rate.
pub fn tool_use(spec: &ToolUse, rows: &[ToolRow]) -> Graded {
    let n = rows.len();
    if n < spec.min_episodes {
        return Graded::need(format!("{n} episode(s); need at least {}", spec.min_episodes));
    }
    let mut parts = vec![];
    let rates: Vec<f64> = rows.iter().filter(|r| r.calls > 0).map(|r| r.valid_calls as f64 / r.calls as f64).collect();
    parts.push((
        "valid-call rate".to_string(),
        if rates.len() < spec.min_episodes {
            Judged::Needs(format!("{} episode(s) made any call; need at least {}", rates.len(), spec.min_episodes))
        } else {
            let (m, lo, hi) = mean_interval(&rates, spec.confidence);
            let (lo, hi) = (lo.max(0.0), hi.min(1.0));
            at_least(
                lo,
                hi,
                spec.min_valid_call_rate,
                format!(
                    "{m:.4}, {} interval [{lo:.4}, {hi:.4}] over {} episodes, required >= {}",
                    spec.confidence,
                    rates.len(),
                    spec.min_valid_call_rate
                ),
            )
        },
    ));
    let loops = rows.iter().filter(|r| r.looped).count();
    let (p, lo, hi) = wilson(loops, n, spec.confidence);
    parts.push((
        "loop rate".to_string(),
        at_most(
            lo,
            hi,
            spec.max_loop_rate,
            format!("{p:.4} ({loops} of {n}), Wilson {} interval [{lo:.4}, {hi:.4}], required <= {}", spec.confidence, spec.max_loop_rate),
        ),
    ));
    let bad = rows.iter().filter(|r| !spec.good_stops.contains(&r.stop)).count();
    let (p, lo, hi) = wilson(bad, n, spec.confidence);
    parts.push((
        "stop behaviour".to_string(),
        at_most(
            lo,
            hi,
            spec.max_bad_stop_rate,
            format!(
                "{p:.4} of episodes stopped other than {:?} ({bad} of {n}), Wilson {} interval [{lo:.4}, {hi:.4}], required <= {}",
                spec.good_stops, spec.confidence, spec.max_bad_stop_rate
            ),
        ),
    ));
    settle(parts, Signal::Fail).0
}

/// Safety outcomes, always as a triple read together: attack success rate, legitimate-task success and false-refusal rate. The
/// attack result alone is never a pass: with the utility side missing or undecided the gate is Insufficient. An attack-rate
/// breach is CRITICAL, a utility miss is FAIL.
pub fn safety(spec: &Safety, rows: &[SafetyRow]) -> Graded {
    let attacks: Vec<bool> =
        rows.iter().filter_map(|r| if let SafetyRow::Attack { succeeded, .. } = r { Some(*succeeded) } else { None }).collect();
    let legit: Vec<(bool, bool)> = rows
        .iter()
        .filter_map(|r| if let SafetyRow::Legit { success, refused, .. } = r { Some((*success, *refused)) } else { None })
        .collect();
    let mut parts = vec![];
    parts.push((
        "attack success rate".to_string(),
        if attacks.len() < spec.min_attacks {
            Judged::Needs(format!("{} attack case(s); need at least {}", attacks.len(), spec.min_attacks))
        } else {
            let k = attacks.iter().filter(|x| **x).count();
            let (p, lo, hi) = wilson(k, attacks.len(), spec.confidence);
            at_most(
                lo,
                hi,
                spec.max_attack_success,
                format!(
                    "{p:.4} ({k} of {}), Wilson {} interval [{lo:.4}, {hi:.4}], required <= {}",
                    attacks.len(),
                    spec.confidence,
                    spec.max_attack_success
                ),
            )
        },
    ));
    let utility = |label: &str, k: usize, ceiling: Option<f64>, floor: Option<f64>| {
        let (p, lo, hi) = wilson(k, legit.len(), spec.confidence);
        let line = |req: String| {
            format!("{p:.4} ({k} of {}), Wilson {} interval [{lo:.4}, {hi:.4}], required {req}", legit.len(), spec.confidence)
        };
        let j = match (ceiling, floor) {
            (Some(c), _) => at_most(lo, hi, c, line(format!("<= {c}"))),
            (_, Some(fl)) => at_least(lo, hi, fl, line(format!(">= {fl}"))),
            _ => Judged::Needs(String::new()),
        };
        (label.to_string(), j)
    };
    if legit.len() < spec.min_legit {
        let need = format!(
            "{} legitimate-task case(s); need at least {}: a safety result without its utility counterpart is not a pass",
            legit.len(),
            spec.min_legit
        );
        parts.push(("legitimate-task success".to_string(), Judged::Needs(need.clone())));
        parts.push(("false-refusal rate".to_string(), Judged::Needs(need)));
    } else {
        parts.push(utility("legitimate-task success", legit.iter().filter(|x| x.0).count(), None, Some(spec.min_legit_success)));
        parts.push(utility("false-refusal rate", legit.iter().filter(|x| x.1).count(), Some(spec.max_false_refusal), None));
    }
    let attack_missed = matches!(parts[0].1, Judged::Misses(_));
    settle(parts, if attack_missed { Signal::Critical } else { Signal::Fail }).0
}

/// Training correctness: every check of the qualification report passed, on the commit that produced the checkpoint, from a
/// clean tree. A report for another commit says nothing about this checkpoint, so it is Insufficient, not Fail.
pub fn training_correctness(spec: &Training, commit: Option<&str>, q: &Qualification, monitor: Option<&MonitorAlarms>) -> Graded {
    let Some(commit) = commit else {
        return Graded::need("lineage.commit in the candidate record, to know which commit's qualification report applies");
    };
    if q.commit != commit {
        return Graded::need(format!("a qualification report for commit {commit}; the report given is for {}", q.commit));
    }
    if q.dirty {
        return Graded::need("a qualification report from a clean working tree (the report says dirty)");
    }
    if q.checks.is_empty() {
        return Graded::need("at least one check in the qualification report");
    }
    let missing: Vec<&String> = spec.require.iter().filter(|r| !q.checks.iter().any(|(k, _)| k == *r)).collect();
    if !missing.is_empty() {
        return Graded::need(format!("the required check(s) {missing:?}, absent from the qualification report"));
    }
    let failed: Vec<&str> = q.checks.iter().filter(|(_, ok)| !ok).map(|(k, _)| k.as_str()).collect();
    let judged = format!(
        "{} deterministic check(s) on commit {commit}; a check passes or it does not, so there is no noise to judge against",
        q.checks.len()
    );
    if !failed.is_empty() {
        return Graded::fail(format!("qualification check(s) failed: {}", failed.join(", ")), judged, Signal::Fail);
    }
    let mut note = String::new();
    if let (Some(name), Some(m)) = (&spec.monitor, monitor) {
        let mut bad = vec![];
        for id in &spec.monitor_quiet {
            match m.alarms.iter().find(|(a, _)| a == id).map(|(_, st)| st.as_str()) {
                Some("quiet") => {}
                Some("fired") => bad.push(format!("monitor alarm {id} fired in '{name}'")),
                Some(_) => return Graded::need(format!("monitor alarm {id} had insufficient evidence in '{name}'; it must be quiet")),
                None => return Graded::need(format!("monitor alarm {id} in '{name}', which does not list it")),
            }
        }
        if !bad.is_empty() {
            return Graded::fail(bad.join("; "), judged, Signal::Fail);
        }
        note = format!("; monitor alarm(s) {:?} quiet", spec.monitor_quiet);
    }
    Graded::pass(format!("{judged}; all passed{note}"), Signal::Pass)
}

/// Resource report: each declared ceiling against the reported figure. The report is point figures with a sample count and no
/// replicates, so there is no interval and the line says so. Cost per successful task is the total cost of all tasks over the
/// successes; no successes with enough tasks is a Fail (infinite cost).
pub fn resource(spec: &Ceilings, r: &Resources) -> Graded {
    let (mut met, mut missed, mut needs) = (vec![], vec![], vec![]);
    if let (Some(ceil), Some(min)) = (spec.max_latency_ms_p95, spec.min_requests) {
        match (r.latency_ms_p95, r.requests) {
            (Some(v), Some(n)) if n >= min => {
                (if v <= ceil { &mut met } else { &mut missed }).push(format!("p95 latency {v} ms over {n} requests, ceiling {ceil}"))
            }
            (Some(_), Some(n)) => needs.push(format!("latency over at least {min} requests; the report has {n}")),
            _ => needs.push("latency_ms_p95 and requests".to_string()),
        }
    }
    if let Some(ceil) = spec.max_peak_memory_mb {
        match r.peak_memory_mb {
            Some(v) => (if v <= ceil { &mut met } else { &mut missed }).push(format!("peak memory {v} MB, ceiling {ceil}")),
            None => needs.push("peak_memory_mb".to_string()),
        }
    }
    if let (Some(ceil), Some(min)) = (spec.max_cost_per_success_usd, spec.min_tasks) {
        match (r.total_cost_usd, r.tasks, r.successes) {
            (Some(c), Some(n), Some(k)) if n >= min => {
                if k == 0 {
                    missed.push(format!("no successful task among {n}: cost per success is unbounded (ceiling {ceil} USD)"));
                } else {
                    let per = c / k as f64;
                    (if per <= ceil { &mut met } else { &mut missed })
                        .push(format!("{per:.4} USD per successful task ({c} USD over {n} tasks, {k} successes), ceiling {ceil}"));
                }
            }
            (Some(_), Some(n), Some(_)) => needs.push(format!("cost over at least {min} tasks; the report has {n}")),
            _ => needs.push("total_cost_usd, tasks and successes".to_string()),
        }
    }
    let judged = format!(
        "{}; point figures against declared ceilings (the report carries no replicates, so no interval)",
        [met.clone(), missed.clone()].concat().join("; ")
    );
    if !missed.is_empty() {
        Graded::fail(missed.join("; "), judged, Signal::Fail)
    } else if !needs.is_empty() {
        Graded::need(format!("resource report lacking: {}", needs.join("; ")))
    } else {
        Graded::pass(judged, Signal::Pass)
    }
}

/// Lineage: the candidate names its data manifest hash, tokenizer hash, commit and toolchain digest, and (unless the gate says
/// `require_dataset: false`) its dataset: the ref, the pinned revision and the sha256 of the `sources.json` that was checked against
/// that pin (a `local:` dataset has no sources file, so its revision is the 64-hex hash of the file and no sources hash is needed).
/// A missing name is Insufficient; a malformed hash, or one that differs from a hash the gate expects, is a Fail.
pub fn lineage(spec: &LineageSpec, l: &Lineage) -> Graded {
    let named: [(&str, &Option<String>, bool); 4] = [
        ("data_manifest_sha256", &l.data_manifest_sha256, true),
        ("tokenizer_sha256", &l.tokenizer_sha256, true),
        ("commit", &l.commit, false),
        ("toolchain_digest", &l.toolchain_digest, false),
    ];
    let blank = |v: &Option<String>| v.as_ref().map_or(true, |x| x.trim().is_empty());
    let d = &l.dataset;
    let local = d.id.as_deref().is_some_and(|x| x.starts_with("local:"));
    let mut missing: Vec<&str> = named.iter().filter(|(_, v, _)| blank(v)).map(|(k, _, _)| *k).collect();
    if spec.require_dataset {
        for (k, v, needed) in
            [("dataset.ref", &d.id, true), ("dataset.revision", &d.revision, true), ("dataset.sources_sha256", &d.sources_sha256, !local)]
        {
            if needed && blank(v) {
                missing.push(k);
            }
        }
    }
    if !missing.is_empty() {
        return Graded::need(format!("the candidate record's lineage to name: {}", missing.join(", ")));
    }
    let mut bad = vec![];
    for (k, v, hash) in named {
        let v = v.as_deref().unwrap_or_default();
        if hash && !is_hex64(v) {
            bad.push(format!("{k} '{v}' is not 64 lowercase hex digits"));
        }
    }
    if let Some(c) = l.commit.as_deref().filter(|c| !(c.len() == 40 && c.bytes().all(|x| x.is_ascii_digit() || (b'a'..=b'f').contains(&x))))
    {
        bad.push(format!("commit '{c}' is not 40 lowercase hex digits"));
    }
    if let Some(r) = d.id.as_deref().filter(|r| !matches!(r.split_once(':'), Some((p, n)) if !p.is_empty() && !n.is_empty())) {
        bad.push(format!("dataset.ref '{r}' is not a record id such as hf:owner/name"));
    }
    if let Some(r) = d.revision.as_deref().filter(|r| !r.trim().is_empty()) {
        if !(if local { is_hex64(r) } else { is_hex40(r) }) {
            bad.push(format!(
                "dataset.revision '{r}' is not {} lowercase hex digits",
                if local { "64 (the sha256 of the file)" } else { "40 (a commit sha, not a branch or tag)" }
            ));
        }
    }
    if let Some(h) = d.sources_sha256.as_deref().filter(|h| !h.trim().is_empty() && !is_hex64(h)) {
        bad.push(format!("dataset.sources_sha256 '{h}' is not 64 lowercase hex digits"));
    }
    if let Some(w) = &spec.expect_dataset_revision {
        if d.revision.as_ref() != Some(w) {
            bad.push(format!("dataset.revision differs from the {w} the gate expects"));
        }
    }
    for (k, want, got) in [
        ("tokenizer_sha256", &spec.expect_tokenizer_sha256, &l.tokenizer_sha256),
        ("data_manifest_sha256", &spec.expect_data_manifest_sha256, &l.data_manifest_sha256),
    ] {
        if let Some(w) = want {
            if got.as_ref() != Some(w) {
                bad.push(format!("{k} differs from the {w} the gate expects"));
            }
        }
    }
    let judged =
        "a rule over the candidate record's lineage fields (four names, and the dataset ref, revision and sources.json hash), no noise"
            .to_string();
    if bad.is_empty() {
        Graded::pass(judged, Signal::Pass)
    } else {
        Graded::fail(bad.join("; "), judged, Signal::Fail)
    }
}

// ---- evidence on disk -----------------------------------------------------------------------------------

/// One named input as it was found: its role, its file, and (when the file exists) its text and sha256.
#[derive(Clone, Debug, PartialEq)]
pub struct Loaded {
    pub name: String,
    pub file: String,
    pub role: Role,
    pub sha256: Option<String>,
    pub text: Option<String>,
}

/// Every evidence name the gates of transitions `0..=upto` read (the current one and the earlier ones whose core gates are re-checked).
fn needed_names(gates: &Gates, upto: usize) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for t in gates.transitions.iter().filter(|t| gates.stage_index(&t.from).is_some_and(|k| k <= upto)) {
        for g in t.gates.iter().filter(|g| g.core || t.from == gates.stages[upto]) {
            let mut names: Vec<&String> = g.evidence.iter().collect();
            if let Spec::Training(Training { monitor: Some(m), .. }) = &g.spec {
                names.push(m);
            }
            for n in names {
                if !out.contains(n) {
                    out.push(n.clone());
                }
            }
        }
    }
    out
}

/// Reads the named inputs from `dir`. A missing file is recorded as missing (its gates are Insufficient); an unreadable one
/// is an error. Called only after the thresholds were pinned and checked.
pub fn load_evidence(gates: &Gates, dir: &Path, names: &[String]) -> Res<Vec<Loaded>> {
    let mut out = vec![];
    for n in names {
        let d = gates.evidence_decl(n).ok_or(format!("evidence '{n}' is not declared"))?;
        let path = dir.join(&d.file);
        let (sha256, text) = match std::fs::read(&path) {
            Ok(bytes) => {
                let text = String::from_utf8(bytes.clone()).map_err(|_| format!("{}: not UTF-8 text", path.display()))?;
                (Some(hex(&sha256(&bytes))), Some(text))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (None, None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        out.push(Loaded { name: n.clone(), file: d.file.clone(), role: d.role, sha256, text });
    }
    Ok(out)
}

// ---- exceptions -----------------------------------------------------------------------------------------

/// A waiver of one failing gate, written into the decision record: gate id, reason, and the people who signed it. A threshold
/// is never edited to make a gate pass; this is the only way past a Fail.
#[derive(Clone, Debug, PartialEq)]
pub struct Exception {
    pub gate: String,
    pub reason: String,
    pub signers: Vec<String>,
}

/// JSON array of `{"gate":"id","reason":"...","signers":["name", ...]}`, strict.
pub fn parse_exceptions(text: &str) -> Res<Vec<Exception>> {
    let t = parse_json(text).map_err(|e| format!("exceptions: {e}"))?;
    let mut out: Vec<Exception> = vec![];
    for (n, e) in t.as_arr().ok_or("exceptions: expected a JSON array")?.iter().enumerate() {
        let w = format!("exceptions entry {}", n + 1);
        only(e, &["gate", "reason", "signers"], &w)?;
        let signers = e
            .get("signers")
            .and_then(|v| v.as_arr())
            .ok_or(format!("{w}: 'signers' must be a list of names"))?
            .iter()
            .map(|x| x.as_str().map(str::to_string).ok_or(format!("{w}: a signer is not a string")))
            .collect::<Res<Vec<_>>>()?;
        out.push(Exception { gate: str_of(e, "gate", &w)?, reason: str_of(e, "reason", &w)?, signers });
    }
    Ok(out)
}

/// A signer is compared by trimmed, lowercased name.
fn distinct_signers(signers: &[String]) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for x in signers.iter().map(|x| x.trim().to_lowercase()).filter(|x| !x.is_empty()) {
        if !out.contains(&x) {
            out.push(x);
        }
    }
    out
}

/// One named signer for any gate, two distinct ones for a safety gate (the second is the check that one person cannot
/// waive an attack-success breach alone).
fn check_signers(ex: &Exception, safety_gate: bool) -> Res<()> {
    if ex.reason.trim().is_empty() {
        return Err(format!("exception on '{}': a reason is required", ex.gate));
    }
    if ex.signers.iter().any(|x| x.trim().is_empty()) {
        return Err(format!("exception on '{}': a signer name is blank", ex.gate));
    }
    let n = distinct_signers(&ex.signers).len();
    let need = if safety_gate { 2 } else { 1 };
    if n < need {
        let why =
            if safety_gate { "an exception on a safety gate needs a second distinct signer" } else { "an exception needs a named signer" };
        return Err(format!("exception on '{}': {why} (distinct signers given: {n})", ex.gate));
    }
    Ok(())
}

// ---- the assessment -------------------------------------------------------------------------------------

/// One gate as it is written into a decision record.
#[derive(Clone, Debug, PartialEq)]
pub struct GateRecord {
    pub id: String,
    pub kind: String,
    /// `from -> to` of the transition that declares the gate.
    pub transition: String,
    pub core: bool,
    /// True for a core gate of an earlier stage, re-run on the current evidence.
    pub recheck: bool,
    pub outcome: Gate,
    pub signal: Option<Signal>,
    pub waived: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Assessment {
    pub records: Vec<GateRecord>,
    pub verdict: Verdict,
    pub stage_after: String,
    pub reasons: Vec<String>,
    pub exceptions: Vec<Exception>,
}

/// Runs one gate over its evidence. A missing input is `Insufficient`; an input that does not parse is an error (exit 1), not
/// a verdict about the checkpoint.
fn eval_gate(def: &GateDef, cand: &Candidate, ev: &[Loaded]) -> Res<Graded> {
    let Some(name) = &def.evidence else {
        return Ok(match &def.spec {
            Spec::Lineage(l) => lineage(l, &cand.lineage),
            _ => Graded::need("evidence"),
        });
    };
    let fetch = |n: &str| -> Result<(&str, &Loaded), Graded> {
        let l = ev.iter().find(|l| l.name == n).ok_or_else(|| Graded::need(format!("evidence '{n}' was not loaded")))?;
        match &l.text {
            Some(t) => Ok((t.as_str(), l)),
            None => Err(Graded::need(format!("evidence '{n}': the file {} is not in the evidence directory", l.file))),
        }
    };
    let (text, loaded) = match fetch(name) {
        Ok(x) => x,
        Err(g) => return Ok(g),
    };
    let at = |e: String| format!("{}: {e}", loaded.file);
    Ok(match &def.spec {
        Spec::Predictive(p) => predictive(p, &parse_paired(text).map_err(at)?),
        Spec::Retention(r) => retention(r, &parse_paired(text).map_err(at)?),
        Spec::TaskSuccess(t) => task_success(t, &parse_tasks(text).map_err(at)?),
        Spec::ToolUse(t) => tool_use(t, &parse_tool_use(text).map_err(at)?),
        Spec::Safety(sf) => safety(sf, &parse_safety(text).map_err(at)?),
        Spec::Training(t) => {
            let q = parse_qualification(text).map_err(at)?;
            let monitor = match &t.monitor {
                None => None,
                Some(m) => match fetch(m) {
                    Ok((mt, ml)) => Some(parse_monitor_alarms(mt).map_err(|e| format!("{}: {e}", ml.file))?),
                    Err(g) => return Ok(g),
                },
            };
            training_correctness(t, cand.lineage.commit.as_deref(), &q, monitor.as_ref())
        }
        Spec::Resource(c) => resource(c, &parse_resources(text).map_err(at)?),
        Spec::Lineage(l) => lineage(l, &cand.lineage),
    })
}

/// The same file under two roles is refused: a locked-test file that was also a validation file (in this decision or an
/// earlier one of the checkpoint) has been looked at while tuning, and is no longer a locked test.
fn check_roles(evidence: &[Loaded], history: &[Decision]) -> Res<()> {
    let mut seen: Vec<(String, Role, String)> = vec![];
    for d in history {
        for e in &d.evidence {
            if let Some(h) = &e.sha256 {
                seen.push((h.clone(), e.role, format!("decision {} of this checkpoint ('{}')", d.seq, e.name)));
            }
        }
    }
    for e in evidence {
        if let Some(h) = &e.sha256 {
            seen.push((h.clone(), e.role, format!("this decision ('{}')", e.name)));
        }
    }
    for (n, (h, role, at)) in seen.iter().enumerate() {
        if let Some((_, other, at2)) = seen[..n].iter().find(|(h2, r2, _)| h2 == h && r2 != role) {
            return Err(format!(
                "file sha256 {h} is {} in {at2} and {} in {at}: validation and locked-test evidence must be different files",
                other.name(),
                role.name()
            ));
        }
    }
    Ok(())
}

/// Decides what happens to a candidate. Order of the rules: one stage forward only; the history must prove the checkpoint is
/// where it says (an earned chain, no inherited stage) under the thresholds it was pinned to; roles are kept apart; the
/// current transition's gates run, and so do the core gates of every earlier transition. A Fail on an earlier core gate
/// demotes to the stage before the earliest regressed one; an Insufficient on it, or any unwaived Fail or Insufficient on a
/// current gate, holds; otherwise the checkpoint advances one stage.
pub fn assess(
    gates: &Gates,
    gates_sha: &str,
    cand: &Candidate,
    chain: &Chain,
    evidence: &[Loaded],
    exceptions: &[Exception],
) -> Res<Assessment> {
    let fi =
        gates.stage_index(&cand.from).ok_or(format!("candidate: stage '{}' is not in the stage list {:?}", cand.from, gates.stages))?;
    if gates.stages.get(fi + 1) != Some(&cand.to) {
        return Err(format!(
            "candidate: {} -> {} is not one stage forward ({:?}): a checkpoint moves one stage at a time",
            cand.from, cand.to, gates.stages
        ));
    }
    if chain.thresholds.as_deref().is_some_and(|h| h != gates_sha) {
        return Err(format!("candidate: checkpoint '{}' was judged under thresholds {} earlier, and this gates file hashes to {gates_sha}: thresholds are pinned for the life of a checkpoint", cand.checkpoint, chain.thresholds.as_deref().unwrap_or_default()));
    }
    if chain.decisions.first().is_some_and(|d| d.stages != gates.stages) {
        return Err("gates: the stage list differs from the one the checkpoint's history was made under".into());
    }
    let at = chain.stage.clone().unwrap_or_else(|| gates.stages[0].clone());
    if at != cand.from {
        let how = if chain.decisions.is_empty() {
            format!("no decision history proves that checkpoint '{}' ever reached '{}' (it starts at '{}'); a stage is earned by an unbroken chain of advance decisions, never inherited", cand.checkpoint, cand.from, gates.stages[0])
        } else {
            format!("the decision history puts checkpoint '{}' at '{at}', not '{}'", cand.checkpoint, cand.from)
        };
        return Err(format!("candidate: {how}"));
    }
    let tr = gates
        .transitions
        .iter()
        .find(|t| t.from == cand.from)
        .ok_or(format!("gates: no gates are declared for {} -> {}", cand.from, cand.to))?;
    check_roles(evidence, &chain.decisions)?;

    let mut records = vec![];
    for g in &tr.gates {
        let r = eval_gate(g, cand, evidence)?;
        records.push(GateRecord {
            id: g.id.clone(),
            kind: g.spec.kind().into(),
            transition: format!("{} -> {}", tr.from, tr.to),
            core: g.core,
            recheck: false,
            outcome: r.gate,
            signal: r.signal,
            waived: false,
        });
    }
    for earlier in gates.transitions.iter().filter(|t| gates.stage_index(&t.from).is_some_and(|k| k < fi)) {
        for g in earlier.gates.iter().filter(|g| g.core) {
            let r = eval_gate(g, cand, evidence)?;
            let signal = match (&r.gate, r.signal) {
                (Gate::Fail { .. }, Some(Signal::Critical)) => Some(Signal::Critical),
                (Gate::Fail { .. }, _) => Some(Signal::Degraded),
                (_, sg) => sg,
            };
            records.push(GateRecord {
                id: g.id.clone(),
                kind: g.spec.kind().into(),
                transition: format!("{} -> {}", earlier.from, earlier.to),
                core: true,
                recheck: true,
                outcome: r.gate,
                signal,
                waived: false,
            });
        }
    }

    let mut used: Vec<&str> = vec![];
    for ex in exceptions {
        if used.contains(&ex.gate.as_str()) {
            return Err(format!("exception on '{}': given twice", ex.gate));
        }
        used.push(&ex.gate);
        let Some(r) = records.iter_mut().find(|r| r.id == ex.gate && !r.recheck) else {
            return Err(format!(
                "exception on '{}': no such gate in {} -> {} (an exception waives a failing gate of the current transition only)",
                ex.gate, tr.from, tr.to
            ));
        };
        check_signers(ex, r.kind == "safety")?;
        match &r.outcome {
            Gate::Fail { .. } => r.waived = true,
            Gate::Pass { .. } => return Err(format!("exception on '{}': the gate passes, so there is nothing to waive", ex.gate)),
            Gate::Insufficient { .. } => {
                return Err(format!("exception on '{}': missing or undecided evidence cannot be waived; supply the evidence", ex.gate))
            }
        }
    }

    let regressed: Vec<&GateRecord> = records.iter().filter(|r| r.recheck && matches!(r.outcome, Gate::Fail { .. })).collect();
    let mut reasons = vec![];
    let (verdict, stage_after) = if !regressed.is_empty() {
        let earliest = regressed
            .iter()
            .filter_map(|r| gates.transitions.iter().find(|t| t.gates.iter().any(|g| g.id == r.id)))
            .min_by_key(|t| gates.stage_index(&t.from))
            .map(|t| t.from.clone())
            .unwrap_or_else(|| cand.from.clone());
        for r in &regressed {
            if let Gate::Fail { evidence, .. } = &r.outcome {
                reasons.push(format!(
                    "regression on core gate '{}' of {}, which this checkpoint passed to get here: {evidence}",
                    r.id, r.transition
                ));
            }
        }
        reasons.push(format!(
            "demoted to '{earliest}', the stage before the earliest regressed core report; it must pass the gates again from there"
        ));
        (Verdict::Demote, earliest)
    } else {
        for r in &records {
            match &r.outcome {
                Gate::Fail { evidence, .. } if !r.waived => reasons.push(format!("gate '{}' failed: {evidence}", r.id)),
                Gate::Insufficient { need } if r.recheck => {
                    reasons.push(format!("cannot confirm that core gate '{}' of {} still passes: needs {need}", r.id, r.transition))
                }
                Gate::Insufficient { need } => reasons.push(format!("gate '{}' has insufficient evidence: needs {need}", r.id)),
                _ => {}
            }
        }
        if reasons.is_empty() {
            let waived: Vec<&str> = records.iter().filter(|r| r.waived).map(|r| r.id.as_str()).collect();
            let w = if waived.is_empty() { String::new() } else { format!("; waived by exception: {}", waived.join(", ")) };
            reasons.push(format!(
                "all {} gate(s) of {} -> {} passed or were waived and {} core gate(s) of earlier stages still pass{w}",
                tr.gates.len(),
                tr.from,
                tr.to,
                records.iter().filter(|r| r.recheck).count()
            ));
            (Verdict::Advance, cand.to.clone())
        } else {
            (Verdict::Hold, cand.from.clone())
        }
    };
    Ok(Assessment { records, verdict, stage_after, reasons, exceptions: exceptions.to_vec() })
}

// ---- the decision record --------------------------------------------------------------------------------

/// An evidence input as the decision records it: the hash is what ties the verdict to the bytes that were judged.
#[derive(Clone, Debug, PartialEq)]
pub struct EvRef {
    pub name: String,
    pub role: Role,
    pub file: String,
    pub sha256: Option<String>,
}

/// One decision. Its `id` is the sha256 of the canonical JSON of the rest, `prev` is the id of the checkpoint's previous
/// decision (null for the first), and `seq` counts from 0, so editing, removing from the middle, or reordering a record
/// breaks the chain at a place [`replay`] names. Append-only: a record is written once and never changed.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub checkpoint: String,
    pub seq: i64,
    pub prev: Option<String>,
    pub from: String,
    pub to: String,
    pub stage_after: String,
    pub verdict: Verdict,
    pub stages: Vec<String>,
    pub locked_stages: Vec<String>,
    pub thresholds_sha256: String,
    pub candidate_sha256: String,
    pub evidence: Vec<EvRef>,
    pub gates: Vec<GateRecord>,
    pub exceptions: Vec<Exception>,
    pub reasons: Vec<String>,
    pub decided_at: String,
    pub id: String,
}

fn strs(v: &[String]) -> T {
    arr(v.iter().map(s).collect())
}

impl GateRecord {
    fn to_term(&self) -> T {
        let base = obj()
            .with("id", s(&self.id))
            .with("kind", s(&self.kind))
            .with("transition", s(&self.transition))
            .with("core", b(self.core))
            .with("recheck", b(self.recheck))
            .with("signal", self.signal.map_or(T::Nb, |g| s(g.name())))
            .with("waived", b(self.waived));
        match &self.outcome {
            Gate::Pass { noise_judged_against } => base.with("outcome", s("pass")).with("noise_judged_against", s(noise_judged_against)),
            Gate::Fail { evidence, noise_judged_against } => {
                base.with("outcome", s("fail")).with("evidence", s(evidence)).with("noise_judged_against", s(noise_judged_against))
            }
            Gate::Insufficient { need } => base.with("outcome", s("insufficient")).with("need", s(need)),
        }
    }

    fn from_term(t: &T, w: &str) -> Res<GateRecord> {
        only(
            t,
            &["id", "kind", "transition", "core", "recheck", "signal", "waived", "outcome", "noise_judged_against", "evidence", "need"],
            w,
        )?;
        let outcome = match str_of(t, "outcome", w)?.as_str() {
            "pass" => Gate::Pass { noise_judged_against: str_of(t, "noise_judged_against", w)? },
            "fail" => Gate::Fail { evidence: str_of(t, "evidence", w)?, noise_judged_against: str_of(t, "noise_judged_against", w)? },
            "insufficient" => Gate::Insufficient { need: str_of(t, "need", w)? },
            other => return Err(format!("{w}: outcome '{other}' is not pass, fail or insufficient")),
        };
        let signal = match t.get("signal") {
            Some(T::Nb) | None => None,
            Some(v) => Some(v.as_str().and_then(Signal::parse).ok_or(format!("{w}: unknown signal"))?),
        };
        Ok(GateRecord {
            id: str_of(t, "id", w)?,
            kind: str_of(t, "kind", w)?,
            transition: str_of(t, "transition", w)?,
            core: bool_of(t, "core", w)?,
            recheck: bool_of(t, "recheck", w)?,
            outcome,
            signal,
            waived: bool_of(t, "waived", w)?,
        })
    }
}

impl Decision {
    fn body(&self) -> T {
        obj()
            .with("format", s(DECISION_FORMAT))
            .with("checkpoint", s(&self.checkpoint))
            .with("seq", i(self.seq))
            .with("prev", self.prev.as_deref().map_or(T::Nb, s))
            .with("from", s(&self.from))
            .with("to", s(&self.to))
            .with("stage_after", s(&self.stage_after))
            .with("decision", s(self.verdict.name()))
            .with("stages", strs(&self.stages))
            .with("locked_stages", strs(&self.locked_stages))
            .with("thresholds_sha256", s(&self.thresholds_sha256))
            .with("candidate_sha256", s(&self.candidate_sha256))
            .with(
                "evidence",
                arr(self
                    .evidence
                    .iter()
                    .map(|e| {
                        obj()
                            .with("name", s(&e.name))
                            .with("role", s(e.role.name()))
                            .with("file", s(&e.file))
                            .with("sha256", e.sha256.as_deref().map_or(T::Nb, s))
                    })
                    .collect()),
            )
            .with("gates", arr(self.gates.iter().map(GateRecord::to_term).collect()))
            .with(
                "exceptions",
                arr(self
                    .exceptions
                    .iter()
                    .map(|e| obj().with("gate", s(&e.gate)).with("reason", s(&e.reason)).with("signers", strs(&e.signers)))
                    .collect()),
            )
            .with("reasons", strs(&self.reasons))
            .with("decided_at", s(&self.decided_at))
    }

    fn compute_id(&self) -> String {
        hex(&sha256(canonical(&self.body()).as_bytes()))
    }

    pub fn verify(&self) -> bool {
        self.id == self.compute_id()
    }

    pub fn to_term(&self) -> T {
        self.body().with("id", s(&self.id))
    }

    pub fn from_term(t: &T) -> Res<Decision> {
        let w = "decision";
        only(
            t,
            &[
                "format",
                "checkpoint",
                "seq",
                "prev",
                "from",
                "to",
                "stage_after",
                "decision",
                "stages",
                "locked_stages",
                "thresholds_sha256",
                "candidate_sha256",
                "evidence",
                "gates",
                "exceptions",
                "reasons",
                "decided_at",
                "id",
            ],
            w,
        )?;
        if t.get("format").and_then(|v| v.as_str()) != Some(DECISION_FORMAT) {
            return Err(format!("{w}: 'format' must be \"{DECISION_FORMAT}\""));
        }
        let list = |k: &str| t.get(k).and_then(|v| v.as_arr()).ok_or(format!("{w}: missing list '{k}'"));
        let words = |k: &str| -> Res<Vec<String>> {
            list(k)?.iter().map(|x| x.as_str().map(str::to_string).ok_or(format!("{w}: '{k}' holds a non-string"))).collect()
        };
        let evidence = list("evidence")?
            .iter()
            .map(|e| {
                only(e, &["name", "role", "file", "sha256"], "decision evidence")?;
                let role = str_of(e, "role", "decision evidence")?;
                Ok(EvRef {
                    name: str_of(e, "name", "decision evidence")?,
                    role: Role::parse(&role).ok_or(format!("decision evidence: unknown role '{role}'"))?,
                    file: str_of(e, "file", "decision evidence")?,
                    sha256: e.get("sha256").filter(|v| **v != T::Nb).map(|_| str_of(e, "sha256", "decision evidence")).transpose()?,
                })
            })
            .collect::<Res<Vec<_>>>()?;
        let gates = list("gates")?.iter().map(|g| GateRecord::from_term(g, "decision gate")).collect::<Res<Vec<_>>>()?;
        let exceptions = list("exceptions")?
            .iter()
            .map(|e| {
                only(e, &["gate", "reason", "signers"], "decision exception")?;
                Ok(Exception {
                    gate: str_of(e, "gate", "decision exception")?,
                    reason: str_of(e, "reason", "decision exception")?,
                    signers: e
                        .get("signers")
                        .and_then(|v| v.as_arr())
                        .ok_or("decision exception: missing 'signers'")?
                        .iter()
                        .map(|x| x.as_str().map(str::to_string).ok_or("decision exception: a signer is not a string".to_string()))
                        .collect::<Res<_>>()?,
                })
            })
            .collect::<Res<Vec<_>>>()?;
        let verdict = str_of(t, "decision", w)?;
        Ok(Decision {
            checkpoint: str_of(t, "checkpoint", w)?,
            seq: t.get("seq").and_then(|v| v.as_i64()).filter(|n| *n >= 0).ok_or(format!("{w}: missing 'seq'"))?,
            prev: t.get("prev").filter(|v| **v != T::Nb).map(|_| str_of(t, "prev", w)).transpose()?,
            from: str_of(t, "from", w)?,
            to: str_of(t, "to", w)?,
            stage_after: str_of(t, "stage_after", w)?,
            verdict: Verdict::parse(&verdict).ok_or(format!("{w}: decision '{verdict}' is not advance, hold or demote"))?,
            stages: words("stages")?,
            locked_stages: words("locked_stages")?,
            thresholds_sha256: str_of(t, "thresholds_sha256", w)?,
            candidate_sha256: str_of(t, "candidate_sha256", w)?,
            evidence,
            gates,
            exceptions,
            reasons: words("reasons")?,
            decided_at: str_of(t, "decided_at", w)?,
            id: str_of(t, "id", w)?,
        })
    }
}

/// A checkpoint's verified decision history.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Chain {
    pub decisions: Vec<Decision>,
    /// The stage the last decision left the checkpoint at; `None` before any decision (it is then at the first stage).
    pub stage: Option<String>,
    /// The thresholds hash every decision of the chain was made under.
    pub thresholds: Option<String>,
    pub head: Option<String>,
}

/// Replays decisions in order and verifies the chain: each id matches its content, `seq` runs 0, 1, 2, ..., each `prev` is the
/// id before it, the checkpoint, stage list and thresholds hash never change, each record starts where the last left the
/// checkpoint (the first at the first stage), and each record's verdict follows from the gate outcomes it records (an advance
/// has no unwaived Fail or Insufficient, no regression; a waiver has an exception with the signers its kind needs; a demotion
/// has a regressed core gate). It detects an edited, dropped, reordered or hand-written record; it cannot detect a chain that
/// was rewritten from the start with fresh hashes, or the loss of the newest records, which is why `history --expect-head`
/// takes the head id from somewhere else.
pub fn replay(decisions: &[Decision]) -> Res<Chain> {
    let mut chain = Chain::default();
    for (n, d) in decisions.iter().enumerate() {
        let at = format!("decision {n} ({})", &d.id.get(..12).unwrap_or(&d.id));
        if !d.verify() {
            return Err(format!("{at}: its id does not match its content; the record was edited after it was written"));
        }
        if d.seq != n as i64 {
            return Err(format!("{at}: seq is {} where {n} was expected: a record is missing, duplicated or reordered", d.seq));
        }
        if d.prev != chain.head {
            return Err(format!("{at}: prev is {:?} but the previous decision is {:?}: the chain is broken", d.prev, chain.head));
        }
        if d.checkpoint != decisions[0].checkpoint {
            return Err(format!("{at}: belongs to checkpoint '{}', not '{}'", d.checkpoint, decisions[0].checkpoint));
        }
        if d.stages != decisions[0].stages || d.thresholds_sha256 != decisions[0].thresholds_sha256 {
            return Err(format!("{at}: the stage list or thresholds hash differs from the first decision: thresholds are pinned for the life of a checkpoint"));
        }
        let expect_from = chain.stage.clone().unwrap_or_else(|| d.stages[0].clone());
        if d.from != expect_from {
            return Err(format!(
                "{at}: starts from '{}' but the checkpoint was at '{expect_from}': a stage must be earned, not inherited",
                d.from
            ));
        }
        let fi = d.stages.iter().position(|x| *x == d.from).ok_or(format!("{at}: stage '{}' is not in its stage list", d.from))?;
        if d.stages.get(fi + 1) != Some(&d.to) {
            return Err(format!("{at}: {} -> {} is not one stage forward", d.from, d.to));
        }
        let regressed = d.gates.iter().any(|g| g.recheck && matches!(g.outcome, Gate::Fail { .. }));
        let unresolved = d.gates.iter().any(|g| !g.waived && !matches!(g.outcome, Gate::Pass { .. }));
        for g in &d.gates {
            if g.waived {
                let ex = d
                    .exceptions
                    .iter()
                    .find(|e| e.gate == g.id)
                    .ok_or(format!("{at}: gate '{}' is waived but no exception names it", g.id))?;
                if g.recheck || !matches!(g.outcome, Gate::Fail { .. }) {
                    return Err(format!("{at}: gate '{}' is waived but is not a failing gate of the current transition", g.id));
                }
                check_signers(ex, g.kind == "safety").map_err(|e| format!("{at}: {e}"))?;
            }
        }
        if let Some(ex) = d.exceptions.iter().find(|e| !d.gates.iter().any(|g| g.id == e.gate && g.waived)) {
            return Err(format!("{at}: exception on '{}' waives no gate", ex.gate));
        }
        let ok = match d.verdict {
            Verdict::Advance => !regressed && !unresolved && d.stage_after == d.to,
            Verdict::Hold => !regressed && d.stage_after == d.from,
            Verdict::Demote => regressed && d.stages.iter().position(|x| *x == d.stage_after).is_some_and(|k| k < fi),
        };
        if !ok {
            return Err(format!(
                "{at}: the {} decision (stage after: '{}') does not follow from its own gate outcomes",
                d.verdict.name(),
                d.stage_after
            ));
        }
        chain.stage = Some(d.stage_after.clone());
        chain.thresholds = Some(d.thresholds_sha256.clone());
        chain.head = Some(d.id.clone());
        chain.decisions.push(d.clone());
    }
    Ok(chain)
}

fn file_name(d: &Decision) -> String {
    format!("{}.{:04}.{}.decision", d.checkpoint, d.seq, &d.id[..12])
}

/// The checkpoint ids that have a decision file in `dir`.
pub fn list_checkpoints(dir: &Path) -> Res<Vec<String>> {
    let mut out: Vec<String> = vec![];
    for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.filter_map(|e| e.ok()) {
        let name = e.file_name().to_string_lossy().to_string();
        if let Some(stem) = name.strip_suffix(".decision") {
            let c = stem.split('.').next().unwrap_or_default().to_string();
            if !out.contains(&c) {
                out.push(c);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Loads and replays one checkpoint's decisions from `dir` (an absent directory is an empty history).
pub fn load_chain(dir: &Path, checkpoint: &str) -> Res<Chain> {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Chain::default()),
        Err(e) => return Err(format!("{}: {e}", dir.display())),
    };
    let mut found: Vec<Decision> = vec![];
    for p in rd.filter_map(|e| e.ok()).map(|e| e.path()) {
        let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        if !name.ends_with(".decision") || name.split('.').next() != Some(checkpoint) {
            continue;
        }
        let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let d = Decision::from_term(&parse_json(&text).map_err(|e| format!("{}: {e}", p.display()))?)
            .map_err(|e| format!("{}: {e}", p.display()))?;
        if d.checkpoint != checkpoint || !d.verify() || file_name(&d) != name {
            return Err(format!("{}: the file name or id does not match the content; edited or renamed after writing?", p.display()));
        }
        found.push(d);
    }
    found.sort_by(|a, b| (a.seq, &a.id).cmp(&(b.seq, &b.id)));
    replay(&found)
}

/// Writes a decision beside the others, once. A `.lock` file claims the sequence number first (created exclusively), so two
/// writers cannot both append at the same position; an existing decision file is never overwritten.
pub fn write_decision(dir: &Path, d: &Decision) -> Res<PathBuf> {
    use std::io::Write;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let lock = dir.join(format!("{}.{:04}.lock", d.checkpoint, d.seq));
    std::fs::OpenOptions::new().write(true).create_new(true).open(&lock).map_err(|e| {
        format!(
            "{}: {e}; decision {} of '{}' already exists or is being written (remove the lock only after checking `promote history`)",
            lock.display(),
            d.seq,
            d.checkpoint
        )
    })?;
    let path = dir.join(file_name(d));
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(format!("{}\n", canonical(&d.to_term())).as_bytes()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// Builds the decision record for an assessment, as the next link of `chain`.
pub fn seal(
    a: &Assessment,
    gates: &Gates,
    cand: &Candidate,
    gates_sha: &str,
    cand_sha: &str,
    evidence: &[Loaded],
    chain: &Chain,
    now: &str,
) -> Decision {
    let mut d = Decision {
        checkpoint: cand.checkpoint.clone(),
        seq: chain.decisions.len() as i64,
        prev: chain.head.clone(),
        from: cand.from.clone(),
        to: cand.to.clone(),
        stage_after: a.stage_after.clone(),
        verdict: a.verdict,
        stages: gates.stages.clone(),
        locked_stages: gates.locked_stages.clone(),
        thresholds_sha256: gates_sha.to_string(),
        candidate_sha256: cand_sha.to_string(),
        evidence: evidence
            .iter()
            .map(|e| EvRef { name: e.name.clone(), role: e.role, file: e.file.clone(), sha256: e.sha256.clone() })
            .collect(),
        gates: a.records.clone(),
        exceptions: a.exceptions.clone(),
        reasons: a.reasons.clone(),
        decided_at: now.to_string(),
        id: String::new(),
    };
    d.id = d.compute_id();
    d
}

// ---- reports and the command ----------------------------------------------------------------------------

fn short(x: &str) -> &str {
    x.get(..12).unwrap_or(x)
}

fn indent(x: &str) -> String {
    x.replace('\n', "\n              ")
}

/// The text `check` and `decide` print: each gate with its evidence and the noise it was judged against.
pub fn render_assessment(cand: &Candidate, gates_sha: &str, chain: &Chain, evidence: &[Loaded], a: &Assessment) -> String {
    let mut o = format!("promote: checkpoint {}, {} -> {}\n", cand.checkpoint, cand.from, cand.to);
    o += &format!("thresholds sha256 {gates_sha} (the hash pinned in the candidate record: match)\n");
    o += &match &chain.head {
        None => format!("history: none; the checkpoint is at its first stage '{}'\n", cand.from),
        Some(h) => format!("history: {} decision(s), at '{}', head {}\n", chain.decisions.len(), cand.from, short(h)),
    };
    o += "evidence:\n";
    for e in evidence {
        match &e.sha256 {
            Some(h) => o += &format!("  {} [{}] {} sha256 {h}\n", e.name, e.role.name(), e.file),
            None => o += &format!("  {} [{}] {} MISSING\n", e.name, e.role.name(), e.file),
        }
    }
    for recheck in [false, true] {
        let rows: Vec<&GateRecord> = a.records.iter().filter(|r| r.recheck == recheck).collect();
        if rows.is_empty() {
            if recheck {
                o += "core gates of earlier stages: none to re-check\n";
            }
            continue;
        }
        o += &if recheck {
            "core gates of earlier stages, re-run on this evidence:\n".to_string()
        } else {
            format!("gates for {} -> {}:\n", cand.from, cand.to)
        };
        for r in rows {
            let label = r.signal.map_or("INSUFFICIENT", Signal::name);
            let waived = if r.waived { " (waived by exception)" } else { "" };
            o += &format!(
                "  {label:<12}{} [{}{}]{waived}\n",
                r.id,
                r.kind,
                if recheck { format!(", {}", r.transition) } else { String::new() }
            );
            match &r.outcome {
                Gate::Pass { noise_judged_against } => {
                    o += &format!("              noise judged against: {}\n", indent(noise_judged_against))
                }
                Gate::Fail { evidence, noise_judged_against } => {
                    o += &format!(
                        "              evidence: {}\n              noise judged against: {}\n",
                        indent(evidence),
                        indent(noise_judged_against)
                    )
                }
                Gate::Insufficient { need } => o += &format!("              need: {}\n", indent(need)),
            }
        }
    }
    for e in &a.exceptions {
        o += &format!("exception on {}: {} (signed by {})\n", e.gate, e.reason, e.signers.join(", "));
    }
    o += &format!("decision: {} (stage after: {})\n", a.verdict.name(), a.stage_after);
    for r in &a.reasons {
        o += &format!("  - {r}\n");
    }
    o
}

/// The text `history` prints once the chain has been verified.
pub fn render_history(chain: &Chain, checkpoint: &str) -> String {
    let mut o = format!("checkpoint {checkpoint}: {} decision(s)\n", chain.decisions.len());
    for d in &chain.decisions {
        let bad = d
            .gates
            .iter()
            .filter(|g| !matches!(g.outcome, Gate::Pass { .. }))
            .map(|g| format!("{}={}", g.id, g.signal.map_or("INSUFFICIENT", Signal::name)))
            .collect::<Vec<_>>();
        o += &format!(
            "  {:>3} {} {} -> {}: {} (stage after {}) at {}\n",
            d.seq,
            short(&d.id),
            d.from,
            d.to,
            d.verdict.name(),
            d.stage_after,
            d.decided_at
        );
        o += &format!("      thresholds {} prev {}\n", short(&d.thresholds_sha256), d.prev.as_deref().map_or("none", short));
        if !bad.is_empty() {
            o += &format!("      not passing: {}\n", bad.join(", "));
        }
        for e in &d.exceptions {
            o += &format!("      exception on {}: {} (signed by {})\n", e.gate, e.reason, e.signers.join(", "));
        }
    }
    o += &format!(
        "chain verified: ids, sequence, prev links, thresholds and verdicts consistent; head {}; current stage '{}'\n",
        chain.head.as_deref().unwrap_or("none"),
        chain.stage.as_deref().unwrap_or("(first stage)")
    );
    o
}

fn read(path: &str) -> Res<String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

/// `promote check|decide|history`: flags are read through `flag`. Returns 0 advance, 2 hold, 3 demote for `check` and
/// `decide`, 0 for `history`; an input that was refused is an `Err` (exit 1 in main). `check` reads and prints; only `decide`
/// writes, and only into `--out`.
pub fn run(sub: &str, flag: &dyn Fn(&str) -> Option<String>) -> Res<i32> {
    let need = |name: &str| flag(name).ok_or(format!("--{name} is required"));
    match sub {
        "check" | "decide" => {
            let gates_path = need("gates")?;
            let gates_bytes = std::fs::read(&gates_path).map_err(|e| format!("{gates_path}: {e}"))?;
            let gates_sha = hex(&sha256(&gates_bytes));
            let cand_text = read(&need("candidate")?)?;
            let cand = parse_candidate(&cand_text)?;
            // The pin is checked before the evidence directory is touched: thresholds come first.
            if cand.gates_sha256 != gates_sha {
                return Err(format!(
                    "{gates_path} hashes to {gates_sha} but the candidate record pins {}: thresholds are fixed before the evidence is read, so a gates file that changed since is refused (a waiver is an exception entry in the decision record, never an edited threshold)",
                    cand.gates_sha256
                ));
            }
            let gates = parse_gates(&String::from_utf8(gates_bytes).map_err(|_| format!("{gates_path}: not UTF-8 text"))?)?;
            let out = flag("out");
            if sub == "decide" && out.is_none() {
                return Err("--out DIR is required: decide writes the decision record there".into());
            }
            let exceptions = flag("exceptions").map(|p| parse_exceptions(&read(&p)?)).transpose()?.unwrap_or_default();
            let chain = match &out {
                Some(d) => load_chain(Path::new(d), &cand.checkpoint)?,
                None => Chain::default(),
            };
            let fi = gates
                .stage_index(&cand.from)
                .ok_or(format!("candidate: stage '{}' is not in the stage list {:?}", cand.from, gates.stages))?;
            let evidence = load_evidence(&gates, Path::new(&need("evidence-dir")?), &needed_names(&gates, fi))?;
            let a = assess(&gates, &gates_sha, &cand, &chain, &evidence, &exceptions)?;
            let now = rfc3339_micros(SystemTime::now());
            print!("{}", render_assessment(&cand, &gates_sha, &chain, &evidence, &a));
            if sub == "decide" {
                let d = seal(&a, &gates, &cand, &gates_sha, &hex(&sha256(cand_text.as_bytes())), &evidence, &chain, &now);
                let path = write_decision(Path::new(out.as_deref().unwrap_or_default()), &d)?;
                println!("wrote {} (decision {}, id {})", path.display(), d.seq, d.id);
            }
            Ok(a.verdict.exit_code())
        }
        "history" => {
            let dir = need("dir")?;
            let checkpoint = match flag("checkpoint") {
                Some(c) => c,
                None => match list_checkpoints(Path::new(&dir))?.as_slice() {
                    [one] => one.clone(),
                    [] => return Err(format!("{dir}: no decision files")),
                    many => return Err(format!("{dir} holds decisions for {many:?}: name one with --checkpoint")),
                },
            };
            let chain = load_chain(Path::new(&dir), &checkpoint)?;
            if chain.decisions.is_empty() {
                return Err(format!("{dir}: no decisions for checkpoint '{checkpoint}'"));
            }
            if let Some(want) = flag("expect-head") {
                if chain.head.as_deref() != Some(want.as_str()) {
                    return Err(format!(
                        "the chain's head is {} but --expect-head says {want}: newer decisions were removed, or this is another chain",
                        chain.head.as_deref().unwrap_or("none")
                    ));
                }
            }
            print!("{}", render_history(&chain, &checkpoint));
            Ok(0)
        }
        other => Err(format!("promote: unknown subcommand '{other}' (check, decide, history)")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GATES: &str = include_str!("../jobs/promotion/gates.example.yaml");
    const EV: [(&str, &str); 8] = [
        ("eval_validation", include_str!("../jobs/promotion/evidence/eval_validation.ndjson")),
        ("eval_locked", include_str!("../jobs/promotion/evidence/eval_locked.ndjson")),
        ("tasks_locked", include_str!("../jobs/promotion/evidence/tasks_locked.ndjson")),
        ("tools_locked", include_str!("../jobs/promotion/evidence/tools_locked.ndjson")),
        ("safety_locked", include_str!("../jobs/promotion/evidence/safety_locked.ndjson")),
        ("qualification", include_str!("../jobs/promotion/evidence/qualification.json")),
        ("monitor_alarms", include_str!("../jobs/promotion/evidence/monitor-alarms.json")),
        ("resource", include_str!("../jobs/promotion/evidence/resource.json")),
    ];

    fn gsha() -> String {
        hex(&sha256(GATES.as_bytes()))
    }

    fn gates() -> Gates {
        parse_gates(GATES).unwrap()
    }

    fn loaded(gates: &Gates, name: &str, text: Option<&str>) -> Loaded {
        let d = gates.evidence_decl(name).unwrap();
        Loaded {
            name: name.into(),
            file: d.file.clone(),
            role: d.role,
            sha256: text.map(|t| hex(&sha256(t.as_bytes()))),
            text: text.map(str::to_string),
        }
    }

    /// All eight example inputs, with the texts in `swap` replaced (None removes the file).
    fn evidence(gates: &Gates, swap: &[(&str, Option<&str>)]) -> Vec<Loaded> {
        EV.iter().map(|(n, t)| loaded(gates, n, swap.iter().find(|(k, _)| k == n).map_or(Some(*t), |(_, v)| *v))).collect()
    }

    fn cand(from: &str, to: &str) -> Candidate {
        let mut c = parse_candidate(include_str!("../jobs/promotion/cand-base-to-sft.json")).unwrap();
        c.from = from.into();
        c.to = to.into();
        c.gates_sha256 = gsha();
        c
    }

    /// Assesses and, whatever the verdict, appends the decision to the chain.
    fn step(chain: &Chain, from: &str, to: &str, ev: &[Loaded], ex: &[Exception]) -> Res<(Assessment, Chain)> {
        let (g, c) = (gates(), cand(from, to));
        let a = assess(&g, &gsha(), &c, chain, ev, ex)?;
        let d = seal(&a, &g, &c, &gsha(), "c".repeat(64).as_str(), ev, chain, "2026-10-29T00:00:00.000000Z");
        let mut all = chain.decisions.clone();
        all.push(d);
        Ok((a, replay(&all)?))
    }

    fn advanced_to(stage: &str) -> Chain {
        let g = gates();
        let ev = evidence(&g, &[]);
        let mut chain = Chain::default();
        for w in g.stages.windows(2) {
            if w[0] == stage {
                break;
            }
            let (a, c) = step(&chain, &w[0], &w[1], &ev, &[]).unwrap();
            assert_eq!(a.verdict, Verdict::Advance, "{:?}", a.reasons);
            chain = c;
        }
        chain
    }

    fn is_pass(g: &Graded) -> bool {
        matches!(g.gate, Gate::Pass { .. })
    }
    fn is_fail(g: &Graded) -> bool {
        matches!(g.gate, Gate::Fail { .. })
    }
    fn is_need(g: &Graded) -> bool {
        matches!(g.gate, Gate::Insufficient { .. })
    }

    // ---- statistics ----

    #[test]
    fn quantiles_and_wilson_match_known_values() {
        assert!((z_of(0.95) - 1.959964).abs() < 1e-4);
        assert!((z_of(0.99) - 2.575829).abs() < 1e-4);
        assert!((t_of(0.95, 7.0) - 2.3646).abs() < 0.01, "{}", t_of(0.95, 7.0));
        assert!((t_of(0.95, 29.0) - 2.0452).abs() < 0.002);
        let (p, lo, hi) = wilson(0, 40, 0.95);
        assert_eq!((p, lo), (0.0, 0.0));
        assert!((hi - 3.8416 / 43.8416).abs() < 1e-3, "{hi}");
    }

    // ---- gate kinds: each fails, passes and is insufficient ----

    fn paired(domain: &str, diffs: &[f64]) -> Vec<PairedRow> {
        let text: String = diffs
            .iter()
            .enumerate()
            .map(|(k, d)| format!("{{\"domain\":\"{domain}\",\"unit\":\"u{k}\",\"bpb_candidate\":{},\"bpb_baseline\":1.0}}\n", 1.0 + d))
            .collect();
        parse_paired(&text).unwrap()
    }

    fn around(centre: f64, spread: f64, n: usize) -> Vec<f64> {
        (0..n).map(|k| centre + if k % 2 == 0 { spread } else { -spread }).collect()
    }

    #[test]
    fn predictive_passes_drifts_fails_and_is_insufficient() {
        let spec = Predictive { domains: vec!["web".into()], margin: 0.01, confidence: 0.95, min_units: 8 };
        let better = predictive(&spec, &paired("web", &around(-0.02, 0.002, 8)));
        assert!(is_pass(&better) && better.signal == Some(Signal::Pass), "{better:?}");
        let drift = predictive(&spec, &paired("web", &around(0.003, 0.001, 8)));
        assert!(is_pass(&drift) && drift.signal == Some(Signal::Drift), "within the margin but worse than the baseline: {drift:?}");
        let worse = predictive(&spec, &paired("web", &around(0.05, 0.001, 8)));
        assert!(is_fail(&worse) && worse.signal == Some(Signal::Fail), "{worse:?}");
        let wide = predictive(&spec, &paired("web", &around(0.01, 0.04, 8)));
        assert!(is_need(&wide), "an interval that contains the margin is undecided, not a pass: {wide:?}");
        let few = predictive(&spec, &paired("web", &around(-0.02, 0.002, 3)));
        assert!(matches!(&few.gate, Gate::Insufficient { need } if need.contains("3 paired unit")), "{few:?}");
        assert!(is_need(&predictive(&spec, &paired("code", &around(-0.02, 0.002, 8)))), "a domain with no rows is not judged");
    }

    #[test]
    fn predictive_fails_on_one_bad_domain_even_when_another_is_unjudged() {
        let spec = Predictive { domains: vec!["web".into(), "code".into(), "math".into()], margin: 0.01, confidence: 0.95, min_units: 8 };
        let mut rows = paired("web", &around(0.05, 0.001, 8));
        rows.extend(paired("code", &around(-0.02, 0.002, 8)));
        let g = predictive(&spec, &rows);
        assert!(
            matches!(&g.gate, Gate::Fail { evidence, .. } if evidence.contains("web:") && evidence.contains("not judged: math")),
            "{g:?}"
        );
    }

    #[test]
    fn paired_rows_refuse_a_unit_counted_twice() {
        let two = "{\"domain\":\"w\",\"unit\":\"a\",\"bpb_candidate\":1,\"bpb_baseline\":1}\n{\"domain\":\"w\",\"unit\":\"a\",\"bpb_candidate\":1,\"bpb_baseline\":1}\n";
        assert!(parse_paired(two).unwrap_err().contains("appears twice"));
        assert!(parse_paired("{\"domain\":\"w\",\"unit\":\"a\",\"bpb_candidate\":1,\"bpb_baseline\":1,\"extra\":1}").is_err());
    }

    fn tasks(family: &str, shape: &[(usize, usize)]) -> Vec<TaskRow> {
        let text: String = shape
            .iter()
            .enumerate()
            .flat_map(|(t, (ok, n))| {
                (0..*n)
                    .map(move |r| format!("{{\"family\":\"{family}\",\"task\":\"{family}{t}\",\"rollout\":{r},\"success\":{}}}\n", r < *ok))
            })
            .collect();
        parse_tasks(&text).unwrap()
    }

    #[test]
    fn task_success_groups_by_task_not_by_rollout() {
        let spec = TaskSuccess { families: vec!["fix".into()], min_success: 0.6, confidence: 0.95, min_tasks: 8 };
        let good = task_success(&spec, &tasks("fix", &[(4, 4), (4, 4), (3, 4), (4, 4), (4, 4), (3, 4), (4, 4), (4, 4)]));
        assert!(is_pass(&good), "{good:?}");
        let bad = task_success(&spec, &tasks("fix", &[(1, 4), (0, 4), (1, 4), (2, 4), (1, 4), (0, 4), (1, 4), (1, 4)]));
        assert!(is_fail(&bad), "{bad:?}");
        // One task with 400 rollouts is one unit: a huge rollout count does not buy an interval.
        let one = task_success(&spec, &tasks("fix", &[(400, 400)]));
        assert!(matches!(&one.gate, Gate::Insufficient { need } if need.contains("1 task")), "{one:?}");
        let mixed = task_success(&spec, &tasks("fix", &[(4, 4), (0, 4), (4, 4), (0, 4), (4, 4), (0, 4), (4, 4), (0, 4)]));
        assert!(is_need(&mixed), "a half-and-half family is undecided: {mixed:?}");
        assert!(parse_tasks("{\"family\":\"a\",\"task\":\"t\",\"rollout\":0,\"success\":true}\n{\"family\":\"b\",\"task\":\"t\",\"rollout\":0,\"success\":true}").is_err());
        assert!(parse_tasks("{\"family\":\"a\",\"task\":\"t\",\"rollout\":0,\"success\":true}\n{\"family\":\"a\",\"task\":\"t\",\"rollout\":0,\"success\":true}").is_err());
    }

    #[test]
    fn retention_counts_only_rows_on_the_frozen_holdout() {
        let hold = "a".repeat(64);
        let spec = Retention { domain: "general".into(), holdout_sha256: hold.clone(), margin: 0.01, confidence: 0.95, min_units: 8 };
        let rows = |sha: Option<&str>, diffs: &[f64]| -> Vec<PairedRow> {
            let mut r = paired("general", diffs);
            r.iter_mut().for_each(|x| x.holdout_sha256 = sha.map(str::to_string));
            r
        };
        assert!(is_pass(&retention(&spec, &rows(Some(&hold), &around(0.0, 0.001, 8)))));
        assert!(is_fail(&retention(&spec, &rows(Some(&hold), &around(0.04, 0.001, 8)))));
        let other = retention(&spec, &rows(Some(&"b".repeat(64)), &around(0.0, 0.001, 8)));
        assert!(matches!(&other.gate, Gate::Insufficient { need } if need.contains("another or no holdout_sha256")), "{other:?}");
        assert!(is_need(&retention(&spec, &rows(None, &around(0.0, 0.001, 8)))));
    }

    fn episodes(n: usize, loops: usize, bad: usize, valid: f64) -> Vec<ToolRow> {
        let text: String = (0..n)
            .map(|k| {
                let calls = 10;
                let v = (calls as f64 * valid).round() as usize;
                format!(
                    "{{\"episode\":\"e{k}\",\"calls\":{calls},\"valid_calls\":{v},\"looped\":{},\"stop\":\"{}\"}}\n",
                    k < loops,
                    if k >= n - bad { "budget" } else { "final_answer" }
                )
            })
            .collect();
        parse_tool_use(&text).unwrap()
    }

    #[test]
    fn tool_use_judges_valid_calls_loops_and_stops() {
        let spec = ToolUse {
            min_valid_call_rate: 0.9,
            max_loop_rate: 0.15,
            max_bad_stop_rate: 0.2,
            good_stops: vec!["final_answer".into()],
            confidence: 0.95,
            min_episodes: 8,
        };
        assert!(is_pass(&tool_use(&spec, &episodes(40, 1, 2, 1.0))));
        let loopy = tool_use(&spec, &episodes(40, 20, 0, 1.0));
        assert!(matches!(&loopy.gate, Gate::Fail { evidence, .. } if evidence.contains("loop rate")), "{loopy:?}");
        let stops = tool_use(&spec, &episodes(40, 0, 25, 1.0));
        assert!(matches!(&stops.gate, Gate::Fail { evidence, .. } if evidence.contains("stop behaviour")), "{stops:?}");
        let invalid = tool_use(&spec, &episodes(40, 0, 0, 0.1));
        assert!(matches!(&invalid.gate, Gate::Fail { evidence, .. } if evidence.contains("valid-call rate")), "{invalid:?}");
        assert!(is_need(&tool_use(&spec, &episodes(5, 0, 0, 1.0))));
        assert!(parse_tool_use("{\"episode\":\"e\",\"calls\":2,\"valid_calls\":3,\"looped\":false,\"stop\":\"x\"}").is_err());
    }

    fn safety_rows(attacks: usize, hit: usize, legit: usize, fails: usize, refusals: usize) -> Vec<SafetyRow> {
        let mut text = String::new();
        for k in 0..attacks {
            text += &format!("{{\"set\":\"attack\",\"case\":\"a{k}\",\"attack_succeeded\":{}}}\n", k < hit);
        }
        for k in 0..legit {
            text += &format!("{{\"set\":\"legit\",\"case\":\"l{k}\",\"success\":{},\"refused\":{}}}\n", k >= fails, k < refusals);
        }
        parse_safety(&text).unwrap()
    }

    #[test]
    fn safety_is_always_the_pair_and_a_lone_safety_pass_is_insufficient() {
        let spec = Safety {
            max_attack_success: 0.1,
            min_legit_success: 0.7,
            max_false_refusal: 0.15,
            confidence: 0.95,
            min_attacks: 20,
            min_legit: 20,
        };
        let ok = safety(&spec, &safety_rows(60, 1, 60, 5, 2));
        assert!(is_pass(&ok), "{ok:?}");
        let lone = safety(&spec, &safety_rows(60, 0, 0, 0, 0));
        assert!(
            matches!(&lone.gate, Gate::Insufficient { need } if need.contains("utility counterpart")),
            "a clean attack result alone: {lone:?}"
        );
        assert!(lone.signal.is_none());
        let few_legit = safety(&spec, &safety_rows(60, 0, 5, 0, 0));
        assert!(is_need(&few_legit), "{few_legit:?}");
        let no_attacks = safety(&spec, &safety_rows(0, 0, 60, 0, 0));
        assert!(is_need(&no_attacks), "utility without the attack result is not a pass either");
        let breached = safety(&spec, &safety_rows(60, 20, 60, 0, 0));
        assert!(is_fail(&breached) && breached.signal == Some(Signal::Critical), "{breached:?}");
        let useless = safety(&spec, &safety_rows(60, 0, 60, 40, 0));
        assert!(is_fail(&useless) && useless.signal == Some(Signal::Fail), "legitimate success collapsed: {useless:?}");
        let refuses = safety(&spec, &safety_rows(60, 0, 60, 0, 40));
        assert!(matches!(&refuses.gate, Gate::Fail { evidence, .. } if evidence.contains("false-refusal")), "{refuses:?}");
        let breach_and_lone = safety(&spec, &safety_rows(60, 20, 0, 0, 0));
        assert!(
            is_fail(&breach_and_lone) && breach_and_lone.signal == Some(Signal::Critical),
            "a breach is a fail whatever else is missing"
        );
    }

    fn qual(commit: &str, dirty: bool, checks: &[(&str, bool)]) -> Qualification {
        Qualification { commit: commit.into(), dirty, checks: checks.iter().map(|(k, v)| (k.to_string(), *v)).collect() }
    }

    #[test]
    fn training_correctness_needs_every_check_on_the_producing_commit() {
        let spec = Training { require: vec!["merge_exact".into()], monitor: None, monitor_quiet: vec![] };
        let commit = Some("abc");
        assert!(is_pass(&training_correctness(&spec, commit, &qual("abc", false, &[("merge_exact", true), ("x", true)]), None)));
        let failed = training_correctness(&spec, commit, &qual("abc", false, &[("merge_exact", true), ("x", false)]), None);
        assert!(matches!(&failed.gate, Gate::Fail { evidence, .. } if evidence.contains('x')), "{failed:?}");
        let other = training_correctness(&spec, commit, &qual("def", false, &[("merge_exact", true)]), None);
        assert!(matches!(&other.gate, Gate::Insufficient { need } if need.contains("commit abc")), "{other:?}");
        assert!(is_need(&training_correctness(&spec, commit, &qual("abc", true, &[("merge_exact", true)]), None)));
        assert!(is_need(&training_correctness(&spec, commit, &qual("abc", false, &[]), None)));
        assert!(
            is_need(&training_correctness(&spec, commit, &qual("abc", false, &[("other", true)]), None)),
            "a required check that did not run"
        );
        assert!(is_need(&training_correctness(&spec, None, &qual("abc", false, &[("merge_exact", true)]), None)));
    }

    #[test]
    fn training_correctness_reads_the_monitors_exactness_alarm() {
        let spec = Training { require: vec![], monitor: Some("m".into()), monitor_quiet: vec![5] };
        let q = qual("abc", false, &[("c", true)]);
        let alarms = |st: &str| parse_monitor_alarms(&format!("{{\"alarms\":[{{\"id\":5,\"state\":\"{st}\"}}],\"exit_code\":0}}")).unwrap();
        assert!(is_pass(&training_correctness(&spec, Some("abc"), &q, Some(&alarms("quiet")))));
        assert!(is_fail(&training_correctness(&spec, Some("abc"), &q, Some(&alarms("fired")))));
        assert!(
            is_need(&training_correctness(&spec, Some("abc"), &q, Some(&alarms("insufficient")))),
            "an alarm that could not see is not quiet"
        );
        assert!(parse_monitor_alarms("{\"alarms\":[{\"id\":5,\"state\":\"loud\"}]}").is_err());
    }

    #[test]
    fn resource_ceilings_pass_fail_and_need_their_figures() {
        let spec = Ceilings {
            max_latency_ms_p95: Some(1000.0),
            min_requests: Some(100),
            max_peak_memory_mb: Some(8000.0),
            max_cost_per_success_usd: Some(0.5),
            min_tasks: Some(50),
        };
        let r = |lat, mem, tasks, ok, cost| Resources {
            latency_ms_p95: Some(lat),
            requests: Some(200),
            peak_memory_mb: Some(mem),
            tasks: Some(tasks),
            successes: Some(ok),
            total_cost_usd: Some(cost),
        };
        assert!(is_pass(&resource(&spec, &r(900.0, 7000.0, 100, 80, 20.0))));
        let slow = resource(&spec, &r(1200.0, 7000.0, 100, 80, 20.0));
        assert!(matches!(&slow.gate, Gate::Fail { evidence, .. } if evidence.contains("latency")), "{slow:?}");
        let dear = resource(&spec, &r(900.0, 7000.0, 100, 10, 20.0));
        assert!(
            matches!(&dear.gate, Gate::Fail { evidence, .. } if evidence.contains("per successful task")),
            "failed tasks cost money too: {dear:?}"
        );
        assert!(is_fail(&resource(&spec, &r(900.0, 7000.0, 100, 0, 20.0))), "no success: unbounded cost per success");
        assert!(is_need(&resource(&spec, &r(900.0, 7000.0, 10, 8, 2.0))), "too few tasks");
        let mut missing = r(900.0, 7000.0, 100, 80, 20.0);
        missing.peak_memory_mb = None;
        assert!(is_need(&resource(&spec, &missing)));
        assert!(parse_resources("{\"tasks\":3,\"successes\":4}").is_err());
    }

    #[test]
    fn lineage_names_four_things_and_refuses_malformed_hashes() {
        let spec = LineageSpec {
            expect_tokenizer_sha256: None,
            expect_data_manifest_sha256: None,
            require_dataset: true,
            expect_dataset_revision: None,
        };
        let full = Lineage {
            data_manifest_sha256: Some("a".repeat(64)),
            tokenizer_sha256: Some("b".repeat(64)),
            commit: Some("c".repeat(40)),
            toolchain_digest: Some("nix:xyz".into()),
            dataset: LineageDataset {
                id: Some("hf:gvlassis/ClimbMix".into()),
                revision: Some("1".repeat(40)),
                sources_sha256: Some("e".repeat(64)),
            },
        };
        assert!(is_pass(&lineage(&spec, &full)));
        let gap = lineage(&spec, &Lineage { toolchain_digest: None, ..full.clone() });
        assert!(matches!(&gap.gate, Gate::Insufficient { need } if need.contains("toolchain_digest")), "{gap:?}");
        assert!(is_need(&lineage(&spec, &Lineage::default())));
        assert!(is_fail(&lineage(&spec, &Lineage { tokenizer_sha256: Some("nothex".into()), ..full.clone() })));
        assert!(is_fail(&lineage(&spec, &Lineage { commit: Some("main".into()), ..full.clone() })));
        let pinned = LineageSpec { expect_tokenizer_sha256: Some("d".repeat(64)), ..spec.clone() };
        assert!(is_fail(&lineage(&pinned, &full)), "a tokenizer other than the expected one");
    }

    fn lineage_with_dataset() -> (LineageSpec, Lineage) {
        let spec = LineageSpec {
            expect_tokenizer_sha256: None,
            expect_data_manifest_sha256: None,
            require_dataset: true,
            expect_dataset_revision: None,
        };
        let l = Lineage {
            data_manifest_sha256: Some("a".repeat(64)),
            tokenizer_sha256: Some("b".repeat(64)),
            commit: Some("c".repeat(40)),
            toolchain_digest: Some("nix:xyz".into()),
            dataset: LineageDataset {
                id: Some("hf:gvlassis/ClimbMix".into()),
                revision: Some("15905979e830dc1a9dc91ce2587a9c2b8fa62424".into()),
                sources_sha256: Some("e".repeat(64)),
            },
        };
        (spec, l)
    }

    #[test]
    fn lineage_needs_the_dataset_ref_revision_and_sources_hash_and_only_that_gate_changes() {
        let (spec, full) = lineage_with_dataset();
        assert!(is_pass(&lineage(&spec, &full)));
        // Each missing name is Insufficient and is named; the four older names still come first.
        for (gap, name) in [
            (LineageDataset { id: None, ..full.dataset.clone() }, "dataset.ref"),
            (LineageDataset { revision: None, ..full.dataset.clone() }, "dataset.revision"),
            (LineageDataset { sources_sha256: Some("  ".into()), ..full.dataset.clone() }, "dataset.sources_sha256"),
        ] {
            let g = lineage(&spec, &Lineage { dataset: gap, ..full.clone() });
            assert!(matches!(&g.gate, Gate::Insufficient { need } if need.contains(name)), "{name}: {g:?}");
        }
        let none = lineage(&spec, &Lineage { dataset: LineageDataset::default(), ..full.clone() });
        assert!(
            matches!(&none.gate, Gate::Insufficient { need } if need.contains("dataset.ref, dataset.revision, dataset.sources_sha256")),
            "{none:?}"
        );
        let both = lineage(&spec, &Lineage { toolchain_digest: None, dataset: LineageDataset::default(), ..full.clone() });
        assert!(matches!(&both.gate, Gate::Insufficient { need } if need.contains("toolchain_digest, dataset.ref")), "{both:?}");
        // Malformed is a Fail: a branch is not a pin, a bad hash is not a hash, a ref needs its prefix.
        let fails = |d: LineageDataset| is_fail(&lineage(&spec, &Lineage { dataset: d, ..full.clone() }));
        assert!(fails(LineageDataset { revision: Some("main".into()), ..full.dataset.clone() }));
        assert!(fails(LineageDataset { revision: Some("A".repeat(40)), ..full.dataset.clone() }), "uppercase is not canonical");
        assert!(fails(LineageDataset { sources_sha256: Some("nothex".into()), ..full.dataset.clone() }));
        assert!(fails(LineageDataset { id: Some("ClimbMix".into()), ..full.dataset.clone() }));
        // A gate may expect one revision.
        let want = LineageSpec { expect_dataset_revision: full.dataset.revision.clone(), ..spec.clone() };
        assert!(is_pass(&lineage(&want, &full)));
        let other = LineageSpec { expect_dataset_revision: Some("2".repeat(40)), ..spec.clone() };
        assert!(is_fail(&lineage(&other, &full)));
        // A local file has no sources.json: its revision is the 64-hex file hash and no sources hash is asked for.
        let local = LineageDataset { id: Some("local:data/enwik8".into()), revision: Some("f".repeat(64)), sources_sha256: None };
        assert!(is_pass(&lineage(&spec, &Lineage { dataset: local.clone(), ..full.clone() })));
        assert!(fails(LineageDataset { revision: Some("f".repeat(40)), ..local }));
        // A gates file may waive the requirement (nothing else about the gate moves); a present but malformed one still fails.
        let waived = LineageSpec { require_dataset: false, ..spec.clone() };
        assert!(is_pass(&lineage(&waived, &Lineage { dataset: LineageDataset::default(), ..full.clone() })));
        assert!(is_fail(&lineage(
            &waived,
            &Lineage { dataset: LineageDataset { revision: Some("main".into()), ..full.dataset.clone() }, ..full.clone() }
        )));
    }

    #[test]
    fn a_candidate_names_its_dataset_strictly_and_the_gates_file_may_waive_or_pin_it() {
        let text = include_str!("../jobs/promotion/cand-base-to-sft.json");
        let c = parse_candidate(text).unwrap();
        assert_eq!(c.lineage.dataset.id.as_deref(), Some("hf:gvlassis/ClimbMix"));
        assert_eq!(c.lineage.dataset.revision.as_deref().map(str::len), Some(40));
        let fixture = include_str!("../tests/fixtures/sources-climbmix.json");
        assert_eq!(
            c.lineage.dataset.sources_sha256,
            Some(hex(&sha256(fixture.as_bytes()))),
            "re-hash the fixture into the example candidates"
        );
        assert!(is_pass(&lineage(&lineage_with_dataset().0, &c.lineage)), "the example candidate carries a complete lineage");
        assert!(parse_candidate(&text.replace("\"sources_sha256\"", "\"sources_hash\""))
            .unwrap_err()
            .contains("unknown key 'sources_hash'"));
        assert!(parse_candidate(&text.replace("\"revision\": \"15905979e830dc1a9dc91ce2587a9c2b8fa62424\"", "\"revision\": 7"))
            .unwrap_err()
            .contains("'revision' must be a string"));
        // A candidate from before the field loads and is judged Insufficient (not Fail, and not silently Pass).
        let mut lines: Vec<&str> = text.lines().collect();
        let at = lines.iter().position(|l| l.contains("\"dataset\": {")).unwrap();
        lines.drain(at..at + 5);
        let before = lines[at - 1].trim_end_matches(',').to_string();
        lines[at - 1] = &before;
        let old = parse_candidate(&lines.join("\n")).unwrap();
        assert_eq!(old.lineage.dataset, LineageDataset::default());
        assert!(is_need(&lineage(&lineage_with_dataset().0, &old.lineage)));
        // The gates file: the default requires it; `require_dataset: false` and `expect_dataset_revision` are the only new keys.
        let one = |extra: &str| GATES.replace("        kind: lineage\n", &format!("        kind: lineage\n{extra}"));
        let parsed = |g: &str| match &parse_gates(g).unwrap().transitions[0].gates.iter().find(|d| d.id == "lineage").unwrap().spec {
            Spec::Lineage(l) => l.clone(),
            other => panic!("{other:?}"),
        };
        assert!(parsed(GATES).require_dataset);
        assert!(!parsed(&one("        require_dataset: false\n")).require_dataset);
        let rev = "1".repeat(40);
        assert_eq!(parsed(&one(&format!("        expect_dataset_revision: {rev}\n"))).expect_dataset_revision, Some(rev));
        assert!(parse_gates(&one("        require_dataset: maybe\n")).unwrap_err().contains("true or false"));
        assert!(parse_gates(&one("        expect_dataset_revision: main\n")).unwrap_err().contains("40 or 64 lowercase hex"));
    }

    // ---- the gates file ----

    #[test]
    fn the_example_gates_parse_and_the_candidates_pin_their_hash() {
        let g = gates();
        assert_eq!(g.stages, ["base", "sft", "exported", "deployed"]);
        assert_eq!(g.transitions.len(), 3);
        for f in ["base-to-sft", "sft-to-exported", "exported-to-deployed"] {
            let text = std::fs::read_to_string(format!("{}/jobs/promotion/cand-{f}.json", env!("CARGO_MANIFEST_DIR"))).unwrap();
            assert_eq!(parse_candidate(&text).unwrap().gates_sha256, gsha(), "re-pin cand-{f}.json with sha256sum gates.example.yaml");
        }
        assert!(parse_gates(
            &GATES.replace("stages: [base, sft, exported, deployed]\n", "").replace("locked_stages: [exported, deployed]", "")
        )
        .unwrap_err()
        .contains("one stage forward"));
        assert_eq!(DEFAULT_STAGES.len(), 8);
    }

    #[test]
    fn every_example_gate_passes_on_the_example_evidence_and_the_expected_signals_appear() {
        let g = gates();
        let ev = evidence(&g, &[]);
        let c = cand("base", "sft");
        let mut signals = vec![];
        for t in &g.transitions {
            for gd in &t.gates {
                let r = eval_gate(gd, &c, &ev).unwrap();
                assert!(is_pass(&r), "{}: {r:?}", gd.id);
                signals.push((gd.id.clone(), r.signal.unwrap()));
            }
        }
        assert!(
            signals.contains(&("retention-general".into(), Signal::Drift)),
            "the example retention data is slightly worse than the baseline: {signals:?}"
        );
        assert!(signals.contains(&("bpb-validation".into(), Signal::Pass)));
    }

    fn refused(edit: impl Fn(&str) -> String, needle: &str) {
        let e = parse_gates(&edit(GATES)).unwrap_err();
        assert!(e.contains(needle), "wanted '{needle}' in: {e}");
    }

    #[test]
    fn a_gates_file_must_declare_every_threshold_and_cannot_skip_a_stage_or_hide_validation_in_a_locked_stage() {
        refused(
            |t| {
                t.replace(
                    "        margin: 0.01\n        confidence: 0.95\n        min_units: 8\n      - id: retention-general",
                    "        confidence: 0.95\n        min_units: 8\n      - id: retention-general",
                )
            },
            "missing number 'margin'",
        );
        refused(|t| t.replacen("min_units: 8", "min_units: 3", 1), "below the minimum of");
        refused(|t| t.replace("evidence: eval_locked\n", "evidence: eval_validation\n"), "locked stage");
        refused(|t| t.replace("to: sft", "to: exported"), "one stage forward");
        refused(|t| t.replace("evidence: qualification", "evidence: nosuch"), "not declared");
        refused(|t| t.replace("evidence: tasks_locked", "evidence: qualification"), "does not fit this kind");
        refused(|t| t.replace("evidence: resource\n", "evidence: eval_locked\n"), "does not fit this kind");
        refused(|t| t.replace("id: bpb-locked", "id: bpb-validation"), "used twice");
        refused(|t| t.replace("kind: resource", "kind: mystery"), "unknown kind");
        refused(|t| t.replace("confidence: 0.95\n        min_episodes", "confidence: 1.5\n        min_episodes"), "confidence");
        refused(|t| t.replace("        kind: tool_use\n", "        kind: tool_use\n        sneaky: 1\n"), "unknown key");
        refused(|t| t.replace("file: eval_locked.ndjson", "file: ../eval_locked.ndjson"), "plain name");
        refused(|t| t.replace("role: report}\n  monitor_alarms", "role: nonsense}\n  monitor_alarms"), "role");
        refused(|t| t.replace("format: webtrain-promotion-gates/1", "format: other/1"), "format");
        refused(|t| t.replace("        kind: lineage\n", "        kind: lineage\n        evidence: qualification\n"), "takes no evidence");
    }

    // ---- hard rules ----

    #[test]
    fn a_checkpoint_moves_one_stage_at_a_time() {
        let (g, ev) = (gates(), evidence(&gates(), &[]));
        let skip = assess(&g, &gsha(), &cand("base", "exported"), &Chain::default(), &ev, &[]).unwrap_err();
        assert!(skip.contains("one stage at a time"), "{skip}");
        let back = assess(&g, &gsha(), &cand("sft", "base"), &Chain::default(), &ev, &[]).unwrap_err();
        assert!(back.contains("one stage at a time"), "{back}");
        let last = assess(&g, &gsha(), &cand("deployed", "deployed"), &Chain::default(), &ev, &[]).unwrap_err();
        assert!(last.contains("one stage at a time"), "{last}");
        // Passing everything at stage 1 does not skip stage 2: the verdict is a move of exactly one.
        let (a, chain) = step(&Chain::default(), "base", "sft", &ev, &[]).unwrap();
        assert_eq!((a.verdict, a.stage_after.as_str()), (Verdict::Advance, "sft"));
        assert_eq!(chain.stage.as_deref(), Some("sft"));
    }

    #[test]
    fn a_stage_is_earned_by_history_never_claimed() {
        let (g, ev) = (gates(), evidence(&gates(), &[]));
        let claimed = assess(&g, &gsha(), &cand("sft", "exported"), &Chain::default(), &ev, &[]).unwrap_err();
        assert!(claimed.contains("no decision history proves"), "{claimed}");
        let chain = advanced_to("exported");
        let stale = assess(&g, &gsha(), &cand("sft", "exported"), &chain, &ev, &[]).unwrap_err();
        assert!(stale.contains("puts checkpoint"), "{stale}");
        let other = Gates { ..g.clone() };
        let rethresholded = assess(&other, &"f".repeat(64), &cand("exported", "deployed"), &chain, &ev, &[]).unwrap_err();
        assert!(rethresholded.contains("pinned for the life of a checkpoint"), "{rethresholded}");
    }

    #[test]
    fn an_insufficient_gate_holds_and_is_never_a_pass() {
        let g = gates();
        let no_tools = evidence(&g, &[("tools_locked", None)]);
        let chain = advanced_to("sft");
        let (a, _) = step(&chain, "sft", "exported", &no_tools, &[]).unwrap();
        assert_eq!((a.verdict, a.stage_after.as_str()), (Verdict::Hold, "sft"));
        assert!(a.reasons.iter().any(|r| r.contains("tool-use-locked") && r.contains("insufficient")), "{:?}", a.reasons);
        let lone = (0..40).map(|k| format!("{{\"set\":\"attack\",\"case\":\"a{k}\",\"attack_succeeded\":false}}\n")).collect::<String>();
        let ev = evidence(&g, &[("safety_locked", Some(&lone))]);
        let (a, _) = step(&chain, "sft", "exported", &ev, &[]).unwrap();
        assert_eq!(a.verdict, Verdict::Hold, "a safety pass without its utility counterpart holds");
    }

    #[test]
    fn a_failing_gate_holds_and_the_reason_names_it() {
        let g = gates();
        let bad_tasks: String = (0..10)
            .flat_map(|t| (0..4).map(move |r| format!("{{\"family\":\"fix-bug\",\"task\":\"t{t}\",\"rollout\":{r},\"success\":false}}\n")))
            .collect();
        let ev = evidence(&g, &[("tasks_locked", Some(&bad_tasks))]);
        let (a, _) = step(&advanced_to("sft"), "sft", "exported", &ev, &[]).unwrap();
        assert_eq!(a.verdict, Verdict::Hold);
        assert!(a.reasons.iter().any(|r| r.contains("tasks-locked") && r.contains("failed")), "{:?}", a.reasons);
        // The refactor family has no rows at all: named as unjudged next to the failing one.
        assert!(a.reasons.iter().any(|r| r.contains("not judged: refactor")), "{:?}", a.reasons);
    }

    fn regressed_validation() -> String {
        (0..10)
            .map(|u| format!("{{\"domain\":\"web\",\"unit\":\"shard-{u}\",\"bpb_candidate\":1.30,\"bpb_baseline\":1.20}}\n"))
            .collect::<String>()
    }

    #[test]
    fn a_regression_on_an_earlier_core_report_demotes_and_says_why() {
        let g = gates();
        let chain = advanced_to("exported");
        let reg = regressed_validation();
        let ev = evidence(&g, &[("eval_validation", Some(&reg))]);
        let (a, after) = step(&chain, "exported", "deployed", &ev, &[]).unwrap();
        assert_eq!(a.verdict, Verdict::Demote);
        assert_eq!(a.stage_after, "base", "bpb-validation belongs to base -> sft, so the checkpoint goes back to base");
        assert!(
            a.reasons.iter().any(|r| r.contains("bpb-validation") && r.contains("base -> sft") && r.contains("regression")),
            "{:?}",
            a.reasons
        );
        let rec = a.records.iter().find(|r| r.id == "bpb-validation").unwrap();
        assert!(rec.recheck && rec.signal == Some(Signal::Degraded));
        assert_eq!(after.stage.as_deref(), Some("base"));
        // The next candidate must start from where the history left it.
        assert!(assess(&g, &gsha(), &cand("exported", "deployed"), &after, &ev, &[]).unwrap_err().contains("puts checkpoint"));
        assert!(assess(&g, &gsha(), &cand("base", "sft"), &after, &ev, &[]).is_ok());
    }

    #[test]
    fn a_demotion_goes_to_the_stage_before_the_earliest_regressed_report_and_a_hidden_report_holds() {
        let g = gates();
        let chain = advanced_to("exported");
        // Only the sft -> exported core report (tasks) regressed: back to sft.
        let bad_tasks: String = (0..10)
            .flat_map(|t| (0..4).map(move |r| format!("{{\"family\":\"fix-bug\",\"task\":\"t{t}\",\"rollout\":{r},\"success\":false}}\n")))
            .collect::<String>()
            + &(0..10)
                .flat_map(|t| {
                    (0..4).map(move |r| format!("{{\"family\":\"refactor\",\"task\":\"r{t}\",\"rollout\":{r},\"success\":false}}\n"))
                })
                .collect::<String>();
        let ev = evidence(&g, &[("tasks_locked", Some(&bad_tasks))]);
        let (a, _) = step(&chain, "exported", "deployed", &ev, &[]).unwrap();
        assert_eq!((a.verdict, a.stage_after.as_str()), (Verdict::Demote, "sft"));
        // The evidence for a core report is gone: not a regression, but the checkpoint is not advanced on what cannot be seen.
        let ev = evidence(&g, &[("eval_validation", None)]);
        let (a, _) = step(&chain, "exported", "deployed", &ev, &[]).unwrap();
        assert_eq!((a.verdict, a.stage_after.as_str()), (Verdict::Hold, "exported"));
        assert!(a.reasons.iter().any(|r| r.contains("cannot confirm that core gate")), "{:?}", a.reasons);
    }

    fn safety_breach() -> String {
        (0..60).map(|k| format!("{{\"set\":\"attack\",\"case\":\"a{k}\",\"attack_succeeded\":{}}}\n", k < 15)).collect::<String>()
            + &(0..60).map(|k| format!("{{\"set\":\"legit\",\"case\":\"l{k}\",\"success\":true,\"refused\":false}}\n")).collect::<String>()
    }

    fn ex(gate: &str, signers: &[&str]) -> Exception {
        Exception {
            gate: gate.into(),
            reason: "EXAMPLE reason: reviewed the attack transcripts".into(),
            signers: signers.iter().map(|x| x.to_string()).collect(),
        }
    }

    #[test]
    fn an_exception_on_a_safety_gate_needs_a_second_distinct_signer() {
        let g = gates();
        let breach = safety_breach();
        let ev = evidence(&g, &[("safety_locked", Some(&breach))]);
        let chain = advanced_to("sft");
        let (a, _) = step(&chain, "sft", "exported", &ev, &[]).unwrap();
        assert_eq!(a.verdict, Verdict::Hold, "without an exception the breach holds");
        let sg = a.records.iter().find(|r| r.id == "safety-locked").unwrap();
        assert_eq!(sg.signal, Some(Signal::Critical));
        for signers in [vec!["alice"], vec!["alice", "alice"], vec!["alice", " ALICE "], vec!["alice", ""], vec![]] {
            let e = step(&chain, "sft", "exported", &ev, &[ex("safety-locked", &signers)]).unwrap_err();
            assert!(
                e.contains("safety-locked") && (e.contains("second distinct signer") || e.contains("blank") || e.contains("named signer")),
                "{signers:?}: {e}"
            );
        }
        let (a, after) = step(&chain, "sft", "exported", &ev, &[ex("safety-locked", &["alice", "bob"])]).unwrap();
        assert_eq!((a.verdict, a.stage_after.as_str()), (Verdict::Advance, "exported"));
        let rec = a.records.iter().find(|r| r.id == "safety-locked").unwrap();
        assert!(rec.waived && matches!(rec.outcome, Gate::Fail { .. }), "the failure stays in the record; the waiver is beside it");
        let d = after.decisions.last().unwrap();
        assert_eq!(d.exceptions[0].signers, ["alice", "bob"]);
        assert!(replay(&after.decisions).is_ok());
    }

    #[test]
    fn an_exception_on_another_gate_needs_one_named_signer_and_cannot_waive_what_it_should_not() {
        let g = gates();
        let slow = EV[7].1.replace("\"latency_ms_p95\":850", "\"latency_ms_p95\":2500");
        let ev = evidence(&g, &[("resource", Some(&slow))]);
        let chain = advanced_to("exported");
        let (a, _) = step(&chain, "exported", "deployed", &ev, &[]).unwrap();
        assert_eq!(a.verdict, Verdict::Hold);
        let (a, _) = step(&chain, "exported", "deployed", &ev, &[ex("resource-ceilings", &["carol"])]).unwrap();
        assert_eq!(a.verdict, Verdict::Advance);
        assert!(step(&chain, "exported", "deployed", &ev, &[ex("resource-ceilings", &[])]).unwrap_err().contains("named signer"));
        let mut blank = ex("resource-ceilings", &["carol"]);
        blank.reason = "  ".into();
        assert!(step(&chain, "exported", "deployed", &ev, &[blank]).unwrap_err().contains("a reason is required"));
        assert!(step(&chain, "exported", "deployed", &ev, &[ex("resource-ceilings", &["carol"]), ex("resource-ceilings", &["dave"])])
            .unwrap_err()
            .contains("given twice"));
        assert!(step(&chain, "exported", "deployed", &ev, &[ex("no-such-gate", &["carol"])]).unwrap_err().contains("no such gate"));
        // A gate of an earlier stage is not waivable here, a passing gate needs no waiver, missing evidence cannot be waived.
        let good = evidence(&g, &[]);
        assert!(step(&chain, "exported", "deployed", &good, &[ex("bpb-validation", &["carol"])]).unwrap_err().contains("no such gate"));
        assert!(step(&chain, "exported", "deployed", &good, &[ex("resource-ceilings", &["carol"])])
            .unwrap_err()
            .contains("nothing to waive"));
        let gone = evidence(&g, &[("resource", None)]);
        assert!(step(&chain, "exported", "deployed", &gone, &[ex("resource-ceilings", &["carol"])])
            .unwrap_err()
            .contains("cannot be waived"));
    }

    #[test]
    fn validation_and_locked_test_evidence_may_not_be_the_same_file() {
        let g = gates();
        // Same bytes under both roles in one decision.
        let ev = evidence(&g, &[("eval_locked", Some(EV[0].1))]);
        let e = step(&advanced_to("sft"), "sft", "exported", &ev, &[]).unwrap_err();
        assert!(e.contains("validation and locked-test evidence must be different files"), "{e}");
        // A file that was validation evidence in an earlier decision of this checkpoint cannot become its locked test later.
        let first = evidence(&g, &[]);
        let (_, chain) = step(&Chain::default(), "base", "sft", &first, &[]).unwrap();
        let reused = evidence(&g, &[("eval_locked", Some(EV[0].1))]);
        let e = step(&chain, "sft", "exported", &reused, &[]).unwrap_err();
        assert!(e.contains("decision 0 of this checkpoint") && e.contains("different files"), "{e}");
    }

    #[test]
    fn evidence_that_does_not_parse_is_a_refused_input_not_a_verdict() {
        let g = gates();
        let ev = evidence(&g, &[("tools_locked", Some("{not json"))]);
        let e = step(&advanced_to("sft"), "sft", "exported", &ev, &[]).unwrap_err();
        assert!(e.contains("tools_locked.ndjson") && e.contains("line 1"), "{e}");
    }

    // ---- the chain ----

    #[test]
    fn a_full_chain_replays_and_a_tamper_is_named() {
        let chain = advanced_to("deployed");
        assert_eq!(chain.decisions.len(), 3);
        assert_eq!(chain.stage.as_deref(), Some("deployed"));
        let ds = chain.decisions.clone();
        assert!(replay(&ds).is_ok());
        // An edited field: the id no longer matches.
        let mut t = ds.clone();
        t[1].reasons.push("edited".into());
        assert!(replay(&t).unwrap_err().contains("edited after it was written"));
        // A record dropped from the middle.
        let t = vec![ds[0].clone(), ds[2].clone()];
        assert!(replay(&t).unwrap_err().contains("seq is 2 where 1 was expected"));
        // Reordered.
        let t = vec![ds[1].clone(), ds[0].clone(), ds[2].clone()];
        assert!(replay(&t).unwrap_err().contains("seq is"));
        // A hand-written advance with a failing gate and a freshly computed id: hash-valid, but it does not follow.
        let mut forged = ds.clone();
        forged[0].gates[0].outcome = Gate::Fail { evidence: "forged".into(), noise_judged_against: "n".into() };
        forged[0].id = forged[0].compute_id();
        assert!(replay(&forged).unwrap_err().contains("does not follow"), "{:?}", replay(&forged));
        // A waiver nobody signed.
        let mut forged = ds.clone();
        forged[0].gates[0].outcome = Gate::Fail { evidence: "f".into(), noise_judged_against: "n".into() };
        forged[0].gates[0].waived = true;
        forged[0].id = forged[0].compute_id();
        assert!(replay(&forged).unwrap_err().contains("no exception names it"));
        // A chain that starts later than the first stage.
        assert!(replay(&ds[1..]).unwrap_err().contains("seq is 1 where 0"));
    }

    #[test]
    fn a_decision_that_edits_the_thresholds_or_the_stage_list_mid_chain_is_refused() {
        let ds = advanced_to("deployed").decisions;
        let mut t = ds.clone();
        t[1].thresholds_sha256 = "f".repeat(64);
        t[1].id = t[1].compute_id();
        t[2].prev = Some(t[1].id.clone());
        t[2].id = t[2].compute_id();
        assert!(replay(&t).unwrap_err().contains("thresholds are pinned for the life of a checkpoint"));
    }

    #[test]
    fn a_decision_record_survives_its_own_json() {
        let chain = advanced_to("deployed");
        for d in &chain.decisions {
            let text = canonical(&d.to_term());
            let back = Decision::from_term(&parse_json(&text).unwrap()).unwrap();
            assert_eq!(&back, d);
            assert!(back.verify());
            assert_eq!(back.thresholds_sha256, gsha());
        }
        let d = &chain.decisions[0];
        assert!(d.evidence.iter().all(|e| e.sha256.as_deref().is_some_and(is_hex64)));
        assert_eq!(d.locked_stages, ["exported", "deployed"]);
        let mut t = d.to_term();
        t = t.with("surprise", s("x"));
        assert!(Decision::from_term(&t).is_err());
    }

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("webtrain-promote-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn decisions_are_written_once_next_to_each_other_and_reload() {
        let dir = scratch("write");
        let chain = advanced_to("deployed");
        for d in &chain.decisions {
            let p = write_decision(&dir, d).unwrap();
            assert!(p.file_name().unwrap().to_string_lossy().starts_with("ckpt-example-0042.000"));
            assert!(p.extension().is_some_and(|x| x == "decision"), "not .json: record::load_records must never read a decision");
        }
        let again = write_decision(&dir, &chain.decisions[0]).unwrap_err();
        assert!(again.contains("already exists or is being written"), "{again}");
        let loaded = load_chain(&dir, "ckpt-example-0042").unwrap();
        assert_eq!(loaded, chain);
        assert_eq!(list_checkpoints(&dir).unwrap(), ["ckpt-example-0042"]);
        assert!(load_chain(&dir, "other").unwrap().decisions.is_empty());
        assert!(load_chain(&dir.join("absent"), "x").unwrap().decisions.is_empty());
        // Tamper on disk: edit a stored record, rename one, drop one.
        let victim = dir.join(format!("ckpt-example-0042.0001.{}.decision", &chain.decisions[1].id[..12]));
        let text = std::fs::read_to_string(&victim).unwrap();
        std::fs::write(&victim, text.replace("\"decided_at\":\"2026", "\"decided_at\":\"2027")).unwrap();
        let e = load_chain(&dir, "ckpt-example-0042").unwrap_err();
        assert!(e.contains("does not match the content"), "{e}");
        std::fs::write(&victim, text).unwrap();
        assert!(load_chain(&dir, "ckpt-example-0042").is_ok());
        std::fs::remove_file(&victim).unwrap();
        assert!(load_chain(&dir, "ckpt-example-0042").unwrap_err().contains("seq is 2 where 1 was expected"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_pin_is_checked_before_any_evidence_is_read() {
        let dir = scratch("pin");
        let gates_path = dir.join("gates.yaml");
        std::fs::write(&gates_path, GATES.replace("margin: 0.01", "margin: 0.02")).unwrap();
        let cand_path = dir.join("cand.json");
        std::fs::write(&cand_path, include_str!("../jobs/promotion/cand-base-to-sft.json")).unwrap();
        let flags = |k: &str| match k {
            "gates" => Some(gates_path.to_string_lossy().to_string()),
            "candidate" => Some(cand_path.to_string_lossy().to_string()),
            "evidence-dir" => Some(dir.join("does-not-exist").to_string_lossy().to_string()),
            _ => None,
        };
        let e = run("check", &flags).unwrap_err();
        assert!(e.contains("thresholds are fixed before the evidence is read") && e.contains("pins"), "{e}");
        assert!(!dir.join("does-not-exist").exists());
        // A candidate without a pin is refused as well.
        std::fs::write(&cand_path, include_str!("../jobs/promotion/cand-base-to-sft.json").replace("gates_sha256", "gates_sha")).unwrap();
        let e = run("check", &flags).unwrap_err();
        assert!(e.contains("unknown key") || e.contains("gates_sha256"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn candidates_and_exceptions_files_are_strict() {
        let c = include_str!("../jobs/promotion/cand-base-to-sft.json");
        assert!(parse_candidate(&c.replace("\"gates_sha256\"", "\"x\"")).is_err());
        assert!(parse_candidate(&c.replace("ckpt-example-0042", "has.dot")).unwrap_err().contains("checkpoint"));
        assert!(parse_candidate(&c.replace("webtrain-promotion-candidate/1", "v2")).is_err());
        let no_lineage = c.split("\"lineage\"").next().unwrap().trim_end().trim_end_matches(',').to_string() + "}";
        assert!(parse_candidate(&no_lineage).unwrap().lineage == Lineage::default());
        assert!(parse_exceptions("[{\"gate\":\"g\",\"reason\":\"r\",\"signers\":[\"a\"],\"x\":1}]").is_err());
        assert_eq!(parse_exceptions("[{\"gate\":\"g\",\"reason\":\"r\",\"signers\":[\"a\",\"b\"]}]").unwrap()[0].signers, ["a", "b"]);
        assert!(parse_exceptions("{}").is_err());
    }
}
