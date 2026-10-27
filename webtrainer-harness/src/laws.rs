//! The classic scaling and planning laws as measurements over what the harness already records: Amdahl, Gustafson and
//! Gunther's Universal Scalability Law fitted to (workers, seconds) points; seconds, joules and money against worker count;
//! Jevons' observation over a ledger of finished runs; Hofstadter's and Parkinson's over the calibration ledger; and the
//! critical path method over a job's `needs` graph. Docs: `docs/LAWS.md`.
//!
//! Rules that hold for every function here. Numbers come from measured records or from values the caller states; nothing is
//! invented (no watts, no prices, no serial fractions). Below the minimum number of points a function returns an error or a
//! `None` that names the minimum, and the renderers print no estimate in that case. A model is never extrapolated when the
//! data cannot choose between the models. The calibration statistics are tcofold's and `calibrate`'s: `MIN_SAMPLE`, the
//! `1.96 * mae / sqrt(n)` half-width, `refit_decision`, `Obs` and `calibrate::stats`.
//!
//! Caveat that no number here removes: the runs of one arm differ only in seed or timing, so they are not independent
//! samples of anything beyond that job on that machine. `n` counts runs; intervals are narrower than the truth about other
//! jobs, machines or days.

use crate::calibrate::{self, Metric, Obs};
use crate::costmodel::{safety_milli, SAFETY_FACTOR};
use crate::record::RunRecord;
use crate::spec::Job;
use crate::Res;
use compute_catalog::worst_case_bound;
use tcofold::calibration::{Refit, MIN_SAMPLE};

/// Distinct worker counts (the single-worker one included) below which no scaling model is fitted at all.
pub const MIN_POINTS: usize = 4;
/// Distinct worker counts below which the two models are never ranked: the USL has two parameters, and its fit to the
/// speedups of `k` counts leaves `k - 1 - 2` degrees of freedom (the single-worker speedup is 1 by construction).
pub const DISTINGUISH_POINTS: usize = 6;
/// Distinct worker counts below which the USL peak is withheld (fewer than two residual degrees of freedom).
pub const PEAK_POINTS: usize = 5;
/// Periods a Jevons observation needs before a trend in either direction is stated.
pub const MIN_PERIODS: usize = 4;
/// Bootstrap resamples and the fixed seed that makes the interval reproducible.
const RESAMPLES: usize = 2000;
const SEED: u64 = 0x5eed_1a35;
/// The SSE ratio the better model must beat, when no replicate noise is available to judge the residuals against.
const SSE_RATIO: f64 = 2.0;
/// An Amdahl residual rms below this is float noise on an exact fit, not a lack of fit the USL could repair.
const EXACT: f64 = 1e-6;
/// Two-sided 95% normal quantile, the one tcofold's half-width uses.
pub const Z95: f64 = 1.96;

pub const NOT_INDEPENDENT: &str =
    "runs of one job on one machine differ only in seed or timing; they are not independent samples, so intervals understate the truth about other jobs or machines";

/// SplitMix64: a fixed, dependency-free generator, so a bootstrap interval is the same on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

pub(crate) fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len().max(1) as f64
}

/// Sample standard deviation; 0 for fewer than two values.
pub(crate) fn sd(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return 0.0;
    }
    let m = mean(x);
    (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len() - 1) as f64).sqrt()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let at = p * (sorted.len() - 1) as f64;
    let (i, f) = (at.floor() as usize, at - at.floor());
    sorted[i] * (1.0 - f) + sorted[(i + 1).min(sorted.len() - 1)] * f
}

/// Minimises a one-variable `f` on `[lo0, hi0]` by repeated grid refinement: a 21-point grid, the interval shrinking to two
/// steps around the best point each round. Deterministic, bound constrained by construction, and exact to float resolution
/// for a function that is unimodal near its minimum. Two parameters are fitted by nesting it (the inner one solved exactly
/// for each outer value), which follows a curved valley that a 2-D grid refinement loses.
fn zoom(f: &dyn Fn(f64) -> f64, lo0: f64, hi0: f64) -> (f64, f64) {
    const G: usize = 21;
    let (mut lo, mut hi) = (lo0, hi0);
    let mut best = (lo0, f64::INFINITY);
    for _ in 0..40 {
        let step = (hi - lo) / (G - 1) as f64;
        for i in 0..G {
            let x = lo + step * i as f64;
            let v = f(x);
            if v < best.1 {
                best = (x, v);
            }
        }
        lo = (best.0 - 2.0 * step).max(lo0);
        hi = (best.0 + 2.0 * step).min(hi0);
    }
    best
}

/// Amdahl's speedup on `n` workers for serial fraction `s`: `1 / (s + (1 - s) / n)`.
pub fn amdahl_speedup(s: f64, n: f64) -> f64 {
    1.0 / (s + (1.0 - s) / n)
}

/// Gustafson's scaled speedup on `n` workers when a fraction `s` of the time ON THE PARALLEL SYSTEM is serial and the
/// workload grows with `n`: `n - s (n - 1)`. `s` here is a different quantity from Amdahl's (it is measured on `n`
/// workers, not on one), so it is an input, never taken from the Amdahl fit without saying so.
pub fn gustafson_speedup(s: f64, n: f64) -> Res<f64> {
    if !(0.0..=1.0).contains(&s) || !s.is_finite() || !(n >= 1.0) {
        return Err(format!("gustafson: need 0 <= s <= 1 and n >= 1, got s={s}, n={n}"));
    }
    Ok(n - s * (n - 1.0))
}

/// Gunther's Universal Scalability Law: relative capacity `N / (1 + a (N - 1) + b N (N - 1))`. With `b = 0` it is Amdahl
/// with `s = a`, so the USL can never fit worse than Amdahl.
pub fn usl_capacity(a: f64, b: f64, n: f64) -> f64 {
    n / (1.0 + a * (n - 1.0) + b * n * (n - 1.0))
}

/// Replicate timings per worker count, ascending by workers.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub points: Vec<(u32, Vec<f64>)>,
}

impl Curve {
    /// Groups `(workers, seconds)` measurements. Refuses a non-positive count or a seconds value that is not finite and > 0.
    pub fn new(raw: &[(u32, f64)]) -> Res<Curve> {
        let mut points: Vec<(u32, Vec<f64>)> = Vec::new();
        for &(w, s) in raw {
            if w == 0 || !s.is_finite() || s <= 0.0 {
                return Err(format!("scaling point (workers {w}, seconds {s}): workers must be >= 1 and seconds finite and > 0"));
            }
            match points.iter_mut().find(|(k, _)| *k == w) {
                Some((_, v)) => v.push(s),
                None => points.push((w, vec![s])),
            }
        }
        points.sort_by_key(|(w, _)| *w);
        Ok(Curve { points })
    }

    /// `(workers, mean seconds)`.
    pub fn means(&self) -> Vec<(u32, f64)> {
        self.points.iter().map(|(w, v)| (*w, mean(v))).collect()
    }

    fn t1(&self) -> Option<f64> {
        self.points.iter().find(|(w, _)| *w == 1).map(|(_, v)| mean(v))
    }

    /// `(workers, speedup)` against the one-worker mean, for every count above one.
    fn speedups(&self) -> Option<Vec<(f64, f64)>> {
        let t1 = self.t1()?;
        Some(self.means().into_iter().filter(|(w, _)| *w > 1).map(|(w, t)| (f64::from(w), t1 / t)).collect())
    }

    /// The standard error of each non-baseline speedup, from the replicates (first-order, T1 and Tn independent). `None`
    /// unless every count has at least two replicates.
    fn noise_rms(&self) -> Option<f64> {
        if self.points.iter().any(|(_, v)| v.len() < 2) {
            return None;
        }
        let rel = |v: &[f64]| sd(v) / (v.len() as f64).sqrt() / mean(v);
        let base = &self.points.iter().find(|(w, _)| *w == 1)?.1;
        let (t1, r1) = (mean(base), rel(base));
        let sq: Vec<f64> =
            self.points.iter().filter(|(w, _)| *w > 1).map(|(_, v)| (t1 / mean(v) * (rel(v).powi(2) + r1 * r1).sqrt()).powi(2)).collect();
        Some(mean(&sq).sqrt())
    }
}

fn sse(pts: &[(f64, f64)], model: &dyn Fn(f64) -> f64) -> f64 {
    pts.iter().map(|(n, s)| (s - model(*n)).powi(2)).sum()
}

fn fit_amdahl_s(pts: &[(f64, f64)]) -> (f64, f64) {
    zoom(&|s| sse(pts, &|n| amdahl_speedup(s, n)), 0.0, 1.0)
}

fn fit_usl_ab(pts: &[(f64, f64)]) -> (f64, f64, f64) {
    let inner = |b: f64| zoom(&|a| sse(pts, &|n| usl_capacity(a, b, n)), 0.0, 1.0);
    let (b, _) = zoom(&|b| inner(b).1, 0.0, 1.0);
    let (a, v) = inner(b);
    (a, b, v)
}

#[derive(Clone, Debug, PartialEq)]
pub struct AmdahlFit {
    /// Serial fraction, least squares on the speedups, `0 <= s <= 1`.
    pub s: f64,
    pub lo: f64,
    pub hi: f64,
    pub sse: f64,
    pub method: &'static str,
}

impl AmdahlFit {
    /// The asymptotic speedup `1/s`; `None` when `s` is zero (no finite ceiling in the fit).
    pub fn asymptote(&self) -> Option<f64> {
        (self.s > 0.0).then(|| 1.0 / self.s)
    }
    /// The interval of the asymptote, `(from the high s, to the low s)`; the upper end is `None` when the low end of `s` is zero.
    pub fn asymptote_interval(&self) -> (f64, Option<f64>) {
        (1.0 / self.hi.max(f64::MIN_POSITIVE), (self.lo > 0.0).then(|| 1.0 / self.lo))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct UslFit {
    pub a: f64,
    pub b: f64,
    pub sse: f64,
    /// `sqrt((1 - a) / b)`, only for `b > 0` and `a < 1`, and `None` when the data are too few to support it.
    pub peak: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    Amdahl,
    Usl,
    /// The data cannot tell the models apart; the string says why.
    Indistinguishable(String),
}

#[derive(Clone, Debug)]
pub struct Scaling {
    pub curve: Curve,
    pub amdahl: AmdahlFit,
    pub usl: UslFit,
    pub verdict: Verdict,
    /// The measured counts `(from, to)` where the mean seconds rise as workers are added: the data are already past retrograde.
    pub retrograde: Option<(u32, u32)>,
    pub noise_rms: Option<f64>,
    pub rms: (f64, f64),
}

/// Bootstrap interval for Amdahl's `s`. When every worker count has at least two replicates, replicates are resampled within
/// each count; otherwise the residuals of the fit are resampled (and the method says so). The percentile interval of the refits.
fn bootstrap_s(curve: &Curve, fit_s: f64) -> (f64, f64, &'static str) {
    let mut rng = Rng(SEED);
    let mut out = Vec::with_capacity(RESAMPLES);
    let t1 = curve.points.iter().find(|(w, _)| *w == 1).map(|(_, v)| v.clone()).unwrap_or_default();
    let replicated = curve.points.iter().all(|(_, v)| v.len() >= 2);
    let base = curve.speedups().unwrap_or_default();
    let resid: Vec<f64> = base.iter().map(|(n, s)| s - amdahl_speedup(fit_s, *n)).collect();
    for _ in 0..RESAMPLES {
        let pts: Vec<(f64, f64)> = if replicated {
            let draw = |v: &[f64], rng: &mut Rng| mean(&(0..v.len()).map(|_| v[rng.below(v.len())]).collect::<Vec<_>>());
            let t1s = draw(&t1, &mut rng);
            curve.points.iter().filter(|(w, _)| *w > 1).map(|(w, v)| (f64::from(*w), t1s / draw(v, &mut rng))).collect()
        } else {
            base.iter().map(|(n, _)| (*n, amdahl_speedup(fit_s, *n) + resid[rng.below(resid.len())])).collect()
        };
        out.push(fit_amdahl_s(&pts).0);
    }
    out.sort_by(|a, b| a.total_cmp(b));
    let method =
        if replicated { "bootstrap of replicates within each worker count" } else { "bootstrap of the fit's residuals (no replicates)" };
    (percentile(&out, 0.025), percentile(&out, 0.975), method)
}

/// Fits Amdahl and the USL to a scaling curve. Refuses below `MIN_POINTS` distinct worker counts and without a one-worker
/// measurement (a speedup needs its baseline).
pub fn fit_scaling(raw: &[(u32, f64)]) -> Res<Scaling> {
    let curve = Curve::new(raw)?;
    let k = curve.points.len();
    if k < MIN_POINTS {
        return Err(format!("{k} distinct worker count(s); need at least {MIN_POINTS} to fit a scaling law, so no fit is made"));
    }
    let pts = curve.speedups().ok_or("no measurement at 1 worker: the speedup S(n) = T1/Tn has no baseline, so no fit is made")?;
    let (s, amdahl_sse) = fit_amdahl_s(&pts);
    let (lo, hi, method) = bootstrap_s(&curve, s);
    let (a, b, usl_sse) = fit_usl_ab(&pts);
    let peak = (k >= PEAK_POINTS && b > 0.0 && a < 1.0).then(|| ((1.0 - a) / b).sqrt());
    let m = pts.len() as f64;
    let rms = ((amdahl_sse / m).sqrt(), (usl_sse / m).sqrt());
    let noise = curve.noise_rms();
    let verdict = if k < DISTINGUISH_POINTS {
        Verdict::Indistinguishable(format!(
            "{k} distinct worker counts leave the USL {} residual degree(s) of freedom; ranking needs {DISTINGUISH_POINTS} counts",
            k as i64 - 3
        ))
    } else {
        match noise {
            Some(nz) => match (rms.0 <= 2.0 * nz, rms.1 <= 2.0 * nz) {
                (true, true) => Verdict::Indistinguishable(format!(
                    "both residuals (rms {:.3} and {:.3}) are within twice the replicate noise ({nz:.3})",
                    rms.0, rms.1
                )),
                (true, false) => Verdict::Amdahl,
                (false, true) => Verdict::Usl,
                (false, false) if rms.0 > EXACT && usl_sse * SSE_RATIO <= amdahl_sse => Verdict::Usl,
                (false, false) => Verdict::Indistinguishable(
                    "neither model is within the replicate noise and the residuals are within a factor of 2".into(),
                ),
            },
            None if rms.0 > EXACT && usl_sse * SSE_RATIO <= amdahl_sse => Verdict::Usl,
            None => {
                Verdict::Indistinguishable(format!("no replicates to size the noise, and the residuals are within a factor of {SSE_RATIO}"))
            }
        }
    };
    let means = curve.means();
    let retrograde = means.windows(2).find(|w| w[1].1 > w[0].1).map(|w| (w[0].0, w[1].0));
    Ok(Scaling {
        curve,
        amdahl: AmdahlFit { s, lo, hi, sse: amdahl_sse, method },
        usl: UslFit { a, b, sse: usl_sse, peak },
        verdict,
        retrograde,
        noise_rms: noise,
        rms,
    })
}

impl Scaling {
    /// Seconds on `n` workers from the preferred model; `None` when the data could not choose one.
    pub fn model_seconds(&self, n: f64) -> Option<f64> {
        let t1 = self.curve.t1()?;
        match self.verdict {
            Verdict::Amdahl => Some(t1 / amdahl_speedup(self.amdahl.s, n)),
            Verdict::Usl => Some(t1 / usl_capacity(self.usl.a, self.usl.b, n)),
            Verdict::Indistinguishable(_) => None,
        }
    }
}

pub fn render_scaling(sc: &Scaling, gustafson_s: Option<f64>) -> Res<String> {
    let k = sc.curve.points.len();
    let reps: Vec<String> = sc.curve.points.iter().map(|(w, v)| format!("{w}:{}", v.len())).collect();
    let mut out = format!(
        "scaling: {k} distinct worker counts (replicates {})\ncaveat: {NOT_INDEPENDENT}\n\n{:>8}{:>12}{:>10}{:>12}{:>10}{:>10}\n",
        reps.join(" "),
        "workers",
        "mean s",
        "speedup",
        "efficiency",
        "amdahl",
        "usl"
    );
    let t1 = sc.curve.t1().ok_or("no one-worker mean")?;
    for (w, t) in sc.curve.means() {
        let n = f64::from(w);
        out.push_str(&format!(
            "{w:>8}{t:>12.3}{:>10.3}{:>12.3}{:>10.3}{:>10.3}\n",
            t1 / t,
            t1 / t / n,
            amdahl_speedup(sc.amdahl.s, n),
            usl_capacity(sc.usl.a, sc.usl.b, n)
        ));
    }
    let am = &sc.amdahl;
    out.push_str(&format!("\namdahl: serial fraction s = {:.4}, 95% interval [{:.4}, {:.4}] ({})\n", am.s, am.lo, am.hi, am.method));
    let fewest = sc.curve.points.iter().map(|(_, v)| v.len()).min().unwrap_or(0);
    if fewest < 5 {
        out.push_str(&format!(
            "  the interval is optimistic: with {fewest} replicate(s) at the thinnest count a bootstrap cannot show variation the replicates did not (5 or more per count is a minimum for trusting its width)\n"
        ));
    }
    match am.asymptote() {
        Some(x) => {
            let (lo, hi) = am.asymptote_interval();
            let hi = hi.map_or("no finite upper bound".to_string(), |h| format!("{h:.2}"));
            out.push_str(&format!("  asymptotic speedup 1/s = {x:.2}, interval [{lo:.2}, {hi}]\n"));
        }
        None => out.push_str("  asymptotic speedup: no finite ceiling in the fit (s = 0)\n"),
    }
    out.push_str(&format!("  residual sse {:.4}, rms {:.4}\n", am.sse, sc.rms.0));
    out.push_str(&format!(
        "usl: a (contention) = {:.4}, b (coherency) = {:.6}   residual sse {:.4}, rms {:.4}\n",
        sc.usl.a, sc.usl.b, sc.usl.sse, sc.rms.1
    ));
    if sc.usl.b == 0.0 {
        out.push_str("  b = 0: the USL reduces to Amdahl with s = a\n");
    }
    match sc.usl.peak {
        Some(p) => out.push_str(&format!(
            "  peak N* = sqrt((1-a)/b) = {p:.1}{}\n",
            if p > f64::from(sc.curve.points[k - 1].0) {
                "   (beyond the measured range: an extrapolation)"
            } else {
                "   (inside the measured range)"
            }
        )),
        None if sc.usl.b > 0.0 => out.push_str(&format!(
            "  peak N* withheld: {k} worker counts leave fewer than 2 residual degrees of freedom (needs {PEAK_POINTS})\n"
        )),
        None => out.push_str("  no peak: b = 0 means capacity keeps rising\n"),
    }
    out.push_str("  no interval is computed for the USL parameters; the USL contains Amdahl (b = 0), so it cannot fit worse\n");
    match sc.retrograde {
        Some((a, b)) => {
            out.push_str(&format!("retrograde: measured mean seconds RISE from {a} to {b} workers; the data are already past the peak\n"))
        }
        None => out.push_str("retrograde: none in the measured range (mean seconds fall at every added worker count)\n"),
    }
    out.push_str(&match &sc.verdict {
        Verdict::Amdahl => "model: Amdahl fits better by residual, and within the noise\n".to_string(),
        Verdict::Usl => "model: the USL fits better by residual\n".to_string(),
        Verdict::Indistinguishable(why) => format!("model: the data cannot tell Amdahl and the USL apart: {why}\n"),
    });
    if let Some(s) = gustafson_s {
        out.push_str(&format!(
            "\ngustafson with the stated serial fraction s = {s} (scaled workload; the same s in Amdahl's fixed-size law for comparison)\n"
        ));
        for (w, _) in sc.curve.means() {
            let n = f64::from(w);
            out.push_str(&format!("  n={w:<4} scaled {:>8.3}   fixed-size {:>8.3}\n", gustafson_speedup(s, n)?, amdahl_speedup(s, n)));
        }
        out.push_str(
            "  s here is a stated input: Gustafson's s is measured on n workers, Amdahl's on one, and they are not the same number\n",
        );
    }
    Ok(out)
}

/// Mean power per worker, from measured energy readings only, or stated by the caller.
#[derive(Clone, Debug, PartialEq)]
pub struct PowerModel {
    pub watts_per_worker: f64,
    /// Draw that does not scale with workers (host, fans). Zero unless stated: a single reading cannot separate it.
    pub base_watts: f64,
    pub pue: f64,
    pub source: String,
}

/// Money per worker-second and per wall-second, from metered records or stated by the caller.
#[derive(Clone, Debug, PartialEq)]
pub struct PriceModel {
    pub per_worker_s: f64,
    /// Cost that runs by the wall clock whatever the worker count (a coordinator, a node you own, a person waiting).
    pub fixed_s: f64,
    pub unit: String,
    pub source: String,
}

/// Workers of a record: the `workers` label if present, else the GPU count of a GPU arm.
pub fn workers_of(r: &RunRecord) -> Option<u32> {
    r.label("workers").and_then(|v| v.parse::<u32>().ok()).filter(|w| *w >= 1).or_else(|| r.gpu.as_ref().map(|_| r.gpu_count.max(1) as u32))
}

/// `(workers, in_container_s)` of every successful run that names its worker count.
pub fn points_from_records(records: &[RunRecord], job: Option<&str>) -> Vec<(u32, f64)> {
    records
        .iter()
        .filter(|r| r.exit_code == 0 && job.map_or(true, |j| r.job == j))
        .filter_map(|r| workers_of(r).map(|w| (w, r.in_container_s)))
        .filter(|(_, s)| *s > 0.0)
        .collect()
}

/// Reads the lines `### workers=K rep=R` each followed by a `PTYK_METRICS {json}` line, and takes `key` (seconds) from it.
pub fn parse_scaling_log(text: &str, key: &str) -> Res<Vec<(u32, f64)>> {
    let mut out = Vec::new();
    let mut workers: Option<u32> = None;
    for line in text.lines() {
        if let Some(h) = line.strip_prefix("### ") {
            workers = h.split_whitespace().find_map(|t| t.strip_prefix("workers=")).and_then(|v| v.parse().ok());
        } else if line.starts_with(crate::record::METRICS_PREFIX) {
            let w = workers.take().ok_or("a PTYK_METRICS line with no '### workers=K' header before it")?;
            let m = crate::record::parse_metrics(line);
            let s = m.iter().find(|(k, _)| k == key).map(|(_, v)| *v).ok_or(format!("workers={w}: the metrics line has no '{key}'"))?;
            out.push((w, s));
        }
    }
    Ok(out)
}

/// Mean watts per worker from the measured energy readings of successful runs: total joules over total worker-seconds.
pub fn power_from_records(records: &[RunRecord]) -> Option<PowerModel> {
    let mut used = Vec::new();
    for r in records.iter().filter(|r| r.exit_code == 0) {
        if let Some(e) = r.energy.as_ref().filter(|e| e.is_measured() && e.wall_s > 0.0) {
            used.push((e.total_joules, e.wall_s * f64::from(workers_of(r).unwrap_or(1)), r.energy_pue.unwrap_or(1.0), e.method.clone()));
        }
    }
    if used.is_empty() {
        return None;
    }
    let w = used.iter().map(|u| u.0).sum::<f64>() / used.iter().map(|u| u.1).sum::<f64>();
    let pue = mean(&used.iter().map(|u| u.2).collect::<Vec<_>>());
    Some(PowerModel { watts_per_worker: w, base_watts: 0.0, pue, source: format!("measured: {} run(s), method {}", used.len(), used[0].3) })
}

/// Money per worker-second from metered successful runs in one asset (the first run's): metered money over worker-seconds
/// on the same basis the harness bills (in-container plus startup plus idle).
pub fn price_from_records(records: &[RunRecord]) -> Option<PriceModel> {
    let rows: Vec<(cost_estimate::Money, f64)> = records
        .iter()
        .filter(|r| r.exit_code == 0)
        .filter_map(|r| Some((r.metered_money()?, (r.in_container_s + r.startup_s + r.idle_s) * f64::from(workers_of(r).unwrap_or(1)))))
        .collect();
    let asset = rows.first()?.0.asset.clone();
    let rows: Vec<_> = rows.into_iter().filter(|(m, _)| m.asset == asset).collect();
    let (money, secs) = rows.iter().fold((0.0, 0.0), |(m, s), (x, t)| (m + x.amount.to_f64_lossy() / asset.unit_f64(), s + t));
    (secs > 0.0).then(|| PriceModel {
        per_worker_s: money / secs,
        fixed_s: 0.0,
        unit: asset.code().to_string(),
        source: format!("metered: {} run(s)", rows.len()),
    })
}

#[derive(Clone, Debug)]
pub struct Row {
    pub workers: u32,
    pub seconds: f64,
    pub speedup: f64,
    pub efficiency: f64,
    /// `(f + n w) / (n (f + w))`: the efficiency at which `n` workers cost exactly what one does.
    pub break_even: Option<f64>,
    pub joules: Option<f64>,
    pub dollars: Option<f64>,
    /// True when the row comes from a fitted model, not a measurement.
    pub modelled: bool,
}

#[derive(Clone, Debug)]
pub struct Tradeoff {
    pub rows: Vec<Row>,
    pub min_time: u32,
    pub min_dollars: Option<u32>,
    pub min_joules: Option<u32>,
    pub unit: Option<String>,
}

/// Seconds, joules and money against workers. Measured worker counts always; `extend` adds counts from the fitted model, and
/// is refused when the data cannot choose a model. Joules need a power model, money a price model: without one that column
/// and its minimum are absent, never zero.
pub fn tradeoff(sc: &Scaling, power: Option<&PowerModel>, price: Option<&PriceModel>, extend: &[u32]) -> Res<Tradeoff> {
    let t1 = sc.curve.t1().ok_or("no one-worker mean")?;
    let mut raw: Vec<(u32, f64, bool)> = sc.curve.means().into_iter().map(|(w, t)| (w, t, false)).collect();
    for &w in extend {
        if raw.iter().any(|r| r.0 == w) {
            continue;
        }
        let t = sc.model_seconds(f64::from(w)).ok_or_else(|| match &sc.verdict {
            Verdict::Indistinguishable(why) => format!("--extend {w}: refused, the data cannot choose a model ({why})"),
            _ => "--extend: no model".to_string(),
        })?;
        raw.push((w, t, true));
    }
    raw.sort_by_key(|r| r.0);
    let rows: Vec<Row> = raw
        .into_iter()
        .map(|(w, t, modelled)| {
            let n = f64::from(w);
            Row {
                workers: w,
                seconds: t,
                speedup: t1 / t,
                efficiency: t1 / t / n,
                break_even: price
                    .filter(|p| p.per_worker_s + p.fixed_s > 0.0)
                    .map(|p| (p.fixed_s + n * p.per_worker_s) / (n * (p.fixed_s + p.per_worker_s))),
                joules: power.map(|p| (p.base_watts + n * p.watts_per_worker) * t * p.pue),
                dollars: price.map(|p| (p.fixed_s + n * p.per_worker_s) * t),
                modelled,
            }
        })
        .collect();
    let argmin = |f: &dyn Fn(&Row) -> Option<f64>| {
        rows.iter().filter_map(|r| f(r).map(|v| (r.workers, v))).min_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0)
    };
    Ok(Tradeoff {
        min_time: argmin(&|r| Some(r.seconds)).unwrap_or(1),
        min_dollars: argmin(&|r| r.dollars),
        min_joules: argmin(&|r| r.joules),
        unit: price.map(|p| p.unit.clone()),
        rows,
    })
}

pub fn render_tradeoff(t: &Tradeoff, power: Option<&PowerModel>, price: Option<&PriceModel>) -> String {
    let mut out = String::new();
    match price {
        Some(p) => out.push_str(&format!(
            "price: {:.6} {} per worker-second + {:.6} per wall-second ({}); a worker count helps money while efficiency E = S/n exceeds the break-even price ratio (f + n w) / (n (f + w))\n",
            p.per_worker_s, p.unit, p.fixed_s, p.source
        )),
        None => out.push_str("price: none given, so no money column and no money minimum (give --usd-per-worker-hour or run on records with metered money)\n"),
    }
    match power {
        Some(p) => out.push_str(&format!(
            "power: {:.1} W per worker + {:.1} W base, PUE {:.2} ({})\n",
            p.watts_per_worker, p.base_watts, p.pue, p.source
        )),
        None => out.push_str("power: none given, so no joules column and no joules minimum (give --watts-per-worker or run on records with a measured energy reading)\n"),
    }
    out.push_str(&format!(
        "\n{:>8}{:>12}{:>10}{:>8}{:>12}{:>14}{:>14}  basis\n",
        "workers", "seconds", "speedup", "E", "break-even", "joules", "money"
    ));
    for r in &t.rows {
        let cell = |v: Option<f64>, f: &dyn Fn(f64) -> String| v.map_or("n/a".to_string(), f);
        out.push_str(&format!(
            "{:>8}{:>12.3}{:>10.3}{:>8.3}{:>12}{:>14}{:>14}  {}{}\n",
            r.workers,
            r.seconds,
            r.speedup,
            r.efficiency,
            cell(r.break_even, &|x| format!("{x:.3}")),
            cell(r.joules, &|x| format!("{x:.1}")),
            cell(r.dollars, &|x| format!("{x:.6}")),
            if r.modelled { "MODEL (extrapolated)" } else { "measured" },
            match (r.break_even, price) {
                (Some(b), Some(_)) if r.workers > 1 =>
                    if r.efficiency > b {
                        "  helps money"
                    } else {
                        "  costs more than 1 worker"
                    },
                _ => "",
            }
        ));
    }
    let name = |w: Option<u32>| w.map_or("not computable".to_string(), |w| w.to_string());
    out.push_str(&format!(
        "\nminimum seconds at {} workers; minimum money at {}; minimum joules at {}\n",
        t.min_time,
        name(t.min_dollars),
        name(t.min_joules)
    ));
    let mut set = vec![Some(t.min_time), t.min_dollars, t.min_joules];
    set.retain(|x| x.is_some());
    set.dedup();
    if set.len() > 1 {
        out.push_str("these differ: the fastest worker count is not the cheapest or the most frugal one\n");
    } else if t.min_dollars.is_some() || t.min_joules.is_some() {
        out.push_str("the minima coincide over the counts considered\n");
    }
    out.push_str("every figure uses the measured seconds at that count (or is labelled MODEL); no watts or prices were assumed\n");
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    Day,
    Month,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Per {
    Run,
    /// Divide by the sum of this metric (a quantity of work, such as tokens), not a score.
    Metric(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Period {
    pub label: String,
    pub runs: usize,
    /// Total money in the ledger's asset; `None` when any run of the period has no metered money.
    pub spend: Option<f64>,
    /// Total facility joules; `None` unless every run of the period has a measured energy reading.
    pub joules: Option<f64>,
    pub units: f64,
}

#[derive(Clone, Debug)]
pub struct Ledger {
    pub asset: String,
    pub periods: Vec<Period>,
    /// Runs left out: failed, in another asset than the first, or lacking the per-unit metric.
    pub skipped: usize,
}

/// Groups successful runs by the UTC date (or month) of `started_at`, in time order.
pub fn ledger(records: &[RunRecord], width: Width, per: &Per) -> Ledger {
    let cut = if width == Width::Day { 10 } else { 7 };
    let mut runs: Vec<&RunRecord> = records.iter().filter(|r| r.exit_code == 0 && r.started_at.len() >= cut).collect();
    runs.sort_by(|a, b| a.started_at.cmp(&b.started_at));
    let asset = runs.iter().find_map(|r| r.metered_money()).map(|m| m.asset);
    let mut skipped = records.len() - runs.len();
    let mut periods: Vec<Period> = Vec::new();
    for r in runs {
        let units = match per {
            Per::Run => Some(1.0),
            Per::Metric(k) => r.metric(k),
        };
        let Some(units) = units else {
            skipped += 1;
            continue;
        };
        let money = r.metered_money();
        if let (Some(m), Some(a)) = (&money, &asset) {
            if m.asset != *a {
                skipped += 1;
                continue;
            }
        }
        let label = r.started_at[..cut].to_string();
        if periods.last().map_or(true, |p| p.label != label) {
            periods.push(Period { label: label.clone(), runs: 0, spend: Some(0.0), joules: Some(0.0), units: 0.0 });
        }
        let p = periods.last_mut().expect("just pushed");
        p.runs += 1;
        p.units += units;
        p.spend = p.spend.zip(money).map(|(s, m)| s + m.amount.to_f64_lossy() / m.asset.unit_f64());
        p.joules =
            p.joules.zip(r.energy.as_ref().filter(|e| e.is_measured())).map(|(j, e)| j + e.total_joules * r.energy_pue.unwrap_or(1.0));
    }
    Ledger { asset: asset.map_or("?".to_string(), |a| a.code().to_string()), periods, skipped }
}

/// Least-squares slope of `y` against its index.
fn slope(y: &[f64]) -> f64 {
    let n = y.len() as f64;
    let mx = (n - 1.0) / 2.0;
    let my = mean(y);
    let num: f64 = y.iter().enumerate().map(|(i, v)| (i as f64 - mx) * (v - my)).sum();
    let den: f64 = (0..y.len()).map(|i| (i as f64 - mx).powi(2)).sum();
    num / den
}

#[derive(Clone, Debug, PartialEq)]
pub struct Signature {
    pub periods: Vec<String>,
    pub unit: Vec<f64>,
    pub total: Vec<f64>,
    /// Consecutive period pairs in which unit cost fell and the total rose.
    pub pairs: usize,
    /// Falling unit cost with a rising total over the whole series, by slope and by first against last.
    pub flagged: bool,
}

/// Looks for the Jevons signature in one series: unit cost falling while the total rises. `None` below `MIN_PERIODS`.
pub fn signature(periods: &[String], unit: &[f64], total: &[f64]) -> Option<Signature> {
    if periods.len() < MIN_PERIODS || unit.len() != periods.len() || total.len() != periods.len() {
        return None;
    }
    let n = unit.len();
    let pairs = (1..n).filter(|&i| unit[i] < unit[i - 1] && total[i] > total[i - 1]).count();
    let flagged = slope(unit) < 0.0 && slope(total) > 0.0 && unit[n - 1] < unit[0] && total[n - 1] > total[0];
    Some(Signature { periods: periods.to_vec(), unit: unit.to_vec(), total: total.to_vec(), pairs, flagged })
}

pub(crate) fn series(l: &Ledger, get: &dyn Fn(&Period) -> Option<f64>) -> (Vec<String>, Vec<f64>, Vec<f64>) {
    let rows: Vec<(&Period, f64)> = l.periods.iter().filter(|p| p.units > 0.0).filter_map(|p| get(p).map(|t| (p, t))).collect();
    (
        rows.iter().map(|(p, _)| p.label.clone()).collect(),
        rows.iter().map(|(p, t)| t / p.units).collect(),
        rows.iter().map(|(_, t)| *t).collect(),
    )
}

pub fn render_jevons(l: &Ledger, per: &Per) -> String {
    let unit_name = match per {
        Per::Run => "run".to_string(),
        Per::Metric(k) => k.clone(),
    };
    let mut out = format!(
        "jevons: {} period(s) of finished runs, time ordered; unit cost is per {unit_name}; {} run(s) left out (failed, another asset, or no '{unit_name}' metric)\ncaveat: {NOT_INDEPENDENT}\n",
        l.periods.len(),
        l.skipped
    );
    out.push_str(&format!(
        "\n{:<10}{:>6}{:>14}{:>14}{:>14}{:>14}\n",
        "period",
        "runs",
        format!("spend {}", l.asset),
        "per unit",
        "joules",
        "J per unit"
    ));
    for p in &l.periods {
        let f = |v: Option<f64>, d: usize| v.map_or("n/a".to_string(), |x| format!("{x:.d$}"));
        out.push_str(&format!(
            "{:<10}{:>6}{:>14}{:>14}{:>14}{:>14}\n",
            p.label,
            p.runs,
            f(p.spend, 4),
            f(p.spend.map(|s| s / p.units), 6),
            f(p.joules, 1),
            f(p.joules.map(|j| j / p.units), 2)
        ));
    }
    for (name, get) in [("money", (&|p: &Period| p.spend) as &dyn Fn(&Period) -> Option<f64>), ("energy", &|p: &Period| p.joules)] {
        let (labels, unit, total) = series(l, get);
        match signature(&labels, &unit, &total) {
            None => out.push_str(&format!(
                "\n{name}: {} usable period(s); a trend needs at least {MIN_PERIODS} (periods with an unmetered run are left out), so nothing is said\n",
                labels.len()
            )),
            Some(s) => {
                let n = s.unit.len();
                let change = |v: &[f64]| (v[n - 1] / v[0] - 1.0) * 100.0;
                out.push_str(&format!(
                    "\n{name}: {}\n  observation over {n} periods [{}]: unit cost {:+.1}% and total {:+.1}% from the first period to the last; unit cost fell and the total rose in {} of {} consecutive steps\n  this is an observation over these periods, not a law: no demand response was fitted, and task mix, quality and price changes are not controlled\n",
                    if s.flagged { "JEVONS SIGNATURE (unit cost falling while the total rises)" } else { "no Jevons signature" },
                    s.periods.join(", "),
                    change(&s.unit),
                    change(&s.total),
                    s.pairs,
                    n - 1
                ));
            }
        }
    }
    out
}

/// A histogram over fixed bins: counts per upper edge, and the count above the last edge.
#[derive(Clone, Debug, PartialEq)]
pub struct Hist {
    pub edges: Vec<f64>,
    pub counts: Vec<usize>,
    pub over: usize,
}

/// Bin `i` holds `edges[i-1] < x <= edges[i]` (the first bin starts at 0, so a ratio of exactly 1 is in the bin whose edge is 1).
pub fn histogram(x: &[f64], edges: &[f64]) -> Hist {
    let mut h = Hist { edges: edges.to_vec(), counts: vec![0; edges.len()], over: 0 };
    for &v in x {
        match edges.iter().position(|e| v <= *e) {
            Some(i) => h.counts[i] += 1,
            None => h.over += 1,
        }
    }
    h
}

const BUDGET_EDGES: [f64; 5] = [0.25, 0.5, 0.75, 0.9, 1.0];

#[derive(Clone, Debug)]
pub struct Hofstadter {
    pub n: usize,
    pub skipped: usize,
    /// Geometric mean of actual / estimated, with its 95% interval (normal approximation on the log ratios).
    pub ratio: (f64, f64, f64),
    pub over: usize,
    /// First half and second half by time: the first half's tcofold decision, and the second half's after that shift.
    pub persistence: Option<Persistence>,
}

#[derive(Clone, Debug)]
pub struct Persistence {
    pub first: Refit,
    pub shift: Option<f64>,
    pub second_before: f64,
    pub second_after: f64,
    pub after: Refit,
    pub persists: bool,
}

fn time_obs(records: &[RunRecord]) -> Vec<(String, Obs)> {
    let mut v: Vec<(String, Obs)> = records.iter().filter_map(|r| Some((r.started_at.clone(), calibrate::pair(r)?.time?))).collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

/// Actual over estimated seconds across the frozen predictions, and whether the bias survives the refit rule. `None` below
/// tcofold's `MIN_SAMPLE` usable runs. Persistence needs `2 * MIN_SAMPLE` runs: the rule is fitted on the earlier half and
/// judged on the later half, which it has not seen.
pub fn hofstadter(records: &[RunRecord]) -> Option<Hofstadter> {
    let obs = time_obs(records);
    let usable: Vec<&(String, Obs)> = obs.iter().filter(|(_, o)| o.predicted > 0.0 && o.actual > 0.0).collect();
    let n = usable.len();
    if n < MIN_SAMPLE {
        return None;
    }
    let logs: Vec<f64> = usable.iter().map(|(_, o)| (o.actual / o.predicted).ln()).collect();
    let (m, half) = (mean(&logs), Z95 * sd(&logs) / (n as f64).sqrt());
    let persistence = (n >= 2 * MIN_SAMPLE).then(|| {
        let all: Vec<Obs> = usable.iter().map(|(_, o)| *o).collect();
        let (a, b) = all.split_at(n / 2);
        let first = calibrate::stats(Metric::Time, "first half", a);
        let shift = match first.decision {
            Refit::Refit { suggested_shift, .. } => Some(suggested_shift),
            _ => None,
        };
        let moved: Vec<Obs> = b
            .iter()
            .map(|o| Obs {
                predicted: o.predicted + shift.unwrap_or(0.0),
                lo: o.lo + shift.unwrap_or(0.0),
                hi: o.hi + shift.unwrap_or(0.0),
                actual: o.actual,
            })
            .collect();
        let before = calibrate::stats(Metric::Time, "second half", b);
        let after = calibrate::stats(Metric::Time, "second half, shifted", &moved);
        let persists = shift.is_some()
            && matches!(after.decision, Refit::Refit { .. })
            && after.family.bias_price.signum() == first.family.bias_price.signum();
        Persistence {
            first: first.decision,
            shift,
            second_before: before.family.bias_price,
            second_after: after.family.bias_price,
            after: after.decision,
            persists,
        }
    });
    Some(Hofstadter {
        n,
        skipped: obs.len() - n,
        ratio: (m.exp(), (m - half).exp(), (m + half).exp()),
        over: usable.iter().filter(|(_, o)| o.actual > o.predicted).count(),
        persistence,
    })
}

#[derive(Clone, Debug)]
pub struct Parkinson {
    pub what: &'static str,
    pub n: usize,
    pub hist: Hist,
    /// Share of runs in the top two bins below the budget (0.9 to 1.0 of it), once there are `MIN_SAMPLE` runs.
    pub near: Option<f64>,
}

fn parkinson(what: &'static str, ratios: &[f64]) -> Parkinson {
    let hist = histogram(ratios, &BUDGET_EDGES);
    let near = (ratios.len() >= MIN_SAMPLE).then(|| hist.counts[4] as f64 / ratios.len() as f64);
    Parkinson { what, n: ratios.len(), hist, near }
}

/// Actual over budget, two ways. Cost: metered money against the worst-case bound the harness reserved for that run (always
/// available from the frozen prediction). Time: in-container seconds against the arm's `timeout_s` in `job`, when given.
pub fn parkinson_ledgers(records: &[RunRecord], job: Option<&Job>) -> Vec<Parkinson> {
    let cost: Vec<f64> = records
        .iter()
        .filter(|r| r.exit_code == 0)
        .filter_map(|r| {
            let e = &r.prediction.as_ref()?.estimate;
            let bound = worst_case_bound(e, safety_milli(SAFETY_FACTOR))?;
            let c = e.cost.as_ref()?;
            let m = r.metered_money().filter(|m| m.asset == c.asset)?;
            (bound.minor() > 0).then(|| m.amount.to_f64_lossy() / bound.to_f64_lossy())
        })
        .collect();
    let mut out = vec![parkinson("money against the reserved worst-case bound", &cost)];
    if let Some(j) = job {
        let time: Vec<f64> = records
            .iter()
            .filter(|r| r.exit_code == 0 && r.job == j.name)
            .filter_map(|r| j.arms.iter().find(|a| a.name == r.arm).map(|a| r.in_container_s / a.timeout_s as f64))
            .collect();
        out.push(parkinson("seconds against the arm's timeout_s", &time));
    }
    out
}

pub fn render_planning(records: &[RunRecord], job: Option<&Job>) -> String {
    let mut out = format!(
        "planning laws over {} record(s); minimum sample {MIN_SAMPLE} (tcofold MIN_SAMPLE)\ncaveat: {NOT_INDEPENDENT}\n",
        records.len()
    );
    out.push_str("\nhofstadter: actual / estimated seconds (frozen predictions, successful runs)\n");
    match hofstadter(records) {
        None => out.push_str(&format!("  insufficient evidence (fewer than {MIN_SAMPLE} usable runs); no ratio is printed\n")),
        Some(h) => {
            let (g, lo, hi) = h.ratio;
            out.push_str(&format!(
                "  n={}  geometric mean ratio {g:.3}, 95% interval [{lo:.3}, {hi:.3}]; {} of {} runs took longer than estimated{}\n  {}\n",
                h.n,
                h.over,
                h.n,
                if h.skipped > 0 { format!(" ({} skipped: non-positive time)", h.skipped) } else { String::new() },
                if lo > 1.0 {
                    "the interval is above 1: the estimates were too short"
                } else if hi < 1.0 {
                    "the interval is below 1: the estimates were too long"
                } else {
                    "the interval contains 1: no bias is supported"
                }
            ));
            match &h.persistence {
                None => out.push_str(&format!("  persistence after the refit rule: no verdict below {} runs (the rule is fitted on the first half and judged on the second)\n", 2 * MIN_SAMPLE)),
                Some(p) => {
                    out.push_str(&format!(
                        "  refit rule on the first half: {}; second half bias {:+.2} s before, {:+.2} s after applying the shift{}\n  {}\n",
                        calibrate::decision_text(&p.first, "s"),
                        p.second_before,
                        p.second_after,
                        p.shift.map_or(String::new(), |s| format!(" {s:+.2} s")),
                        if p.persists {
                            "hofstadter: the bias persists after the refit (it took longer even when accounted for), on this ledger"
                        } else if p.shift.is_none() {
                            "no bias to correct in the first half, so there is nothing to persist"
                        } else {
                            "the bias did not persist after the refit, on this ledger"
                        }
                    ));
                }
            }
        }
    }
    out.push_str("\nparkinson: actual / budget\n");
    for p in parkinson_ledgers(records, job) {
        out.push_str(&format!("  {} (n={})\n", p.what, p.n));
        let mut lo = 0.0;
        for (e, c) in p.hist.edges.iter().zip(&p.hist.counts) {
            out.push_str(&format!("    ({lo:.2}, {e:.2}]  {c:>4}  {}\n", "#".repeat((*c).min(60))));
            lo = *e;
        }
        out.push_str(&format!(
            "    > {lo:.2}        {:>4}  (over budget; a run killed at its limit lands here or in the last bin)\n",
            p.hist.over
        ));
        match p.near {
            None => out.push_str(&format!("    no verdict below {MIN_SAMPLE} runs\n")),
            Some(near) => out.push_str(&format!(
                "    {:.0}% of runs finished within 10% below the budget; Parkinson's observation predicts a pile-up there, which this either shows or does not (n={}, an observation, not a test)\n",
                near * 100.0,
                p.n
            )),
        }
    }
    if job.is_none() {
        out.push_str("  time against timeout_s: give the job file (the budget is the spec's)\n");
    } else {
        out.push_str("  note: timeout_s defaults to 3600 when the job omits it, and the spec does not record which; treat the time ratios with that in mind\n");
    }
    out
}

/// One unit of work in a dependency graph.
#[derive(Clone, Debug, PartialEq)]
pub struct Task {
    pub name: String,
    pub seconds: f64,
    pub deps: Vec<String>,
}

/// A topological order of the graph (Kahn). Refuses an unknown dependency, a self dependency and a cycle, naming a member.
pub fn topo_order(names: &[String], deps: &[Vec<String>]) -> Res<Vec<usize>> {
    let mut idx: Vec<Vec<usize>> = Vec::new();
    for (i, d) in deps.iter().enumerate() {
        let mut v = Vec::new();
        for x in d {
            let j = names.iter().position(|n| n == x).ok_or_else(|| format!("'{}' needs '{x}', which is not defined", names[i]))?;
            if j == i {
                return Err(format!("'{}' needs itself", names[i]));
            }
            v.push(j);
        }
        idx.push(v);
    }
    let mut indeg: Vec<usize> = idx.iter().map(Vec::len).collect();
    let mut ready: Vec<usize> = (0..names.len()).filter(|&i| indeg[i] == 0).collect();
    let mut order = Vec::new();
    while let Some(i) = ready.pop() {
        order.push(i);
        for (j, d) in idx.iter().enumerate() {
            if d.contains(&i) {
                indeg[j] -= 1;
                if indeg[j] == 0 {
                    ready.push(j);
                }
            }
        }
    }
    if order.len() < names.len() {
        let stuck: Vec<&str> = (0..names.len()).filter(|i| !order.contains(i)).map(|i| names[i].as_str()).collect();
        return Err(format!("dependency cycle among {stuck:?}"));
    }
    Ok(order)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: String,
    pub seconds: f64,
    pub es: f64,
    pub ef: f64,
    pub ls: f64,
    pub lf: f64,
    pub slack: f64,
    pub critical: bool,
}

#[derive(Clone, Debug)]
pub struct Cpm {
    /// In input order.
    pub nodes: Vec<Node>,
    /// Critical path length: the wall time with unlimited workers.
    pub length: f64,
    /// Total work: the wall time on one worker.
    pub work: f64,
    pub path: Vec<String>,
}

/// The critical path method: earliest and latest start and finish, slack, and one longest chain.
pub fn cpm(tasks: &[Task]) -> Res<Cpm> {
    if tasks.is_empty() {
        return Err("no tasks".into());
    }
    for t in tasks {
        if !t.seconds.is_finite() || t.seconds < 0.0 {
            return Err(format!("task '{}': seconds must be finite and >= 0", t.name));
        }
    }
    let names: Vec<String> = tasks.iter().map(|t| t.name.clone()).collect();
    if let Some(i) = (0..names.len()).find(|&i| names[..i].contains(&names[i])) {
        return Err(format!("duplicate task name '{}'", names[i]));
    }
    let deps: Vec<Vec<String>> = tasks.iter().map(|t| t.deps.clone()).collect();
    let order = topo_order(&names, &deps)?;
    let pos = |n: &str| names.iter().position(|x| x == n).expect("checked by topo_order");
    let (mut es, mut ef) = (vec![0.0; tasks.len()], vec![0.0; tasks.len()]);
    for &i in &order {
        es[i] = tasks[i].deps.iter().map(|d| ef[pos(d)]).fold(0.0, f64::max);
        ef[i] = es[i] + tasks[i].seconds;
    }
    let length = ef.iter().copied().fold(0.0, f64::max);
    let (mut ls, mut lf) = (vec![length; tasks.len()], vec![length; tasks.len()]);
    for &i in order.iter().rev() {
        lf[i] = (0..tasks.len()).filter(|&j| tasks[j].deps.contains(&tasks[i].name)).map(|j| ls[j]).fold(length, f64::min);
        ls[i] = lf[i] - tasks[i].seconds;
    }
    let eps = 1e-9 * length.max(1.0);
    let nodes: Vec<Node> = (0..tasks.len())
        .map(|i| Node {
            name: names[i].clone(),
            seconds: tasks[i].seconds,
            es: es[i],
            ef: ef[i],
            ls: ls[i],
            lf: lf[i],
            slack: ls[i] - es[i],
            critical: (ls[i] - es[i]).abs() <= eps,
        })
        .collect();
    let mut path = Vec::new();
    let mut at = (0..tasks.len()).find(|&i| (ef[i] - length).abs() <= eps);
    while let Some(i) = at {
        path.push(names[i].clone());
        at = tasks[i].deps.iter().map(|d| pos(d)).filter(|&j| (ef[j] - es[i]).abs() <= eps).min();
    }
    path.reverse();
    Ok(Cpm { work: tasks.iter().map(|t| t.seconds).sum(), nodes, length, path })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bound {
    pub workers: u32,
    /// No schedule on `workers` finishes sooner than `max(L, W / p)`.
    pub lower: f64,
    /// Graham 1966: any greedy list schedule finishes within `W / p + (1 - 1 / p) L`.
    pub graham_upper: f64,
}

impl Cpm {
    /// The DAG's serial fraction `L / W`: the share of the work no number of workers can overlap.
    pub fn serial_fraction(&self) -> f64 {
        if self.work > 0.0 {
            self.length / self.work
        } else {
            0.0
        }
    }

    /// `W / L`, the average parallelism: Amdahl's `1 / s` ceiling with `s = L / W`.
    pub fn max_speedup(&self) -> Option<f64> {
        (self.length > 0.0).then(|| self.work / self.length)
    }

    pub fn bound(&self, workers: u32) -> Res<Bound> {
        if workers == 0 {
            return Err("a worker limit of 0 runs nothing".into());
        }
        let p = f64::from(workers);
        Ok(Bound { workers, lower: self.length.max(self.work / p), graham_upper: self.work / p + (1.0 - 1.0 / p) * self.length })
    }
}

/// An arm as a task: its declared seconds (`est_seconds`, or steps times seconds per step) times its seeds, because `run`
/// executes an arm's seeds one after another.
pub fn tasks_of(job: &Job) -> Vec<Task> {
    job.arms
        .iter()
        .map(|a| Task {
            name: a.name.clone(),
            seconds: a.est_seconds.or_else(|| a.training.as_ref().map(|t| t.total_steps as f64 * t.sec_per_step)).unwrap_or(0.0)
                * a.seeds.len() as f64,
            deps: a.needs.clone(),
        })
        .collect()
}

pub fn render_cpm(c: &Cpm, workers: Option<u32>) -> Res<String> {
    let mut out = format!(
        "critical path method: {} task(s); a task's seconds are est_seconds times its seeds (an arm's seeds run one after another); estimates, not measurements\n\n{:<18}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}  critical\n",
        c.nodes.len(),
        "task",
        "seconds",
        "ES",
        "EF",
        "LS",
        "LF",
        "slack"
    );
    for n in &c.nodes {
        out.push_str(&format!(
            "{:<18}{:>10.1}{:>10.1}{:>10.1}{:>10.1}{:>10.1}{:>10.1}  {}\n",
            n.name,
            n.seconds,
            n.es,
            n.ef,
            n.ls,
            n.lf,
            n.slack,
            if n.critical { "yes" } else { "" }
        ));
    }
    out.push_str(&format!(
        "\ncritical path: {}  (length L = {:.1} s: the wall time with unlimited workers)\ntotal work W = {:.1} s (one worker)\n",
        c.path.join(" -> "),
        c.length,
        c.work
    ));
    out.push_str(&format!("serial fraction of the DAG s = L / W = {:.4}", c.serial_fraction()));
    match c.max_speedup() {
        Some(x) => out.push_str(&format!("; Amdahl's ceiling 1/s = W / L = {x:.2}\n")),
        None => out.push_str("; no ceiling (L = 0)\n"),
    }
    if let Some(p) = workers {
        let b = c.bound(p)?;
        out.push_str(&format!(
            "with {p} worker(s): wall time >= max(L, W/p) = {:.1} s; a greedy schedule finishes within W/p + (1 - 1/p) L = {:.1} s (Graham), which is Amdahl's time W (s + (1 - s)/p) with s = L / W\n",
            b.lower, b.graham_upper
        ));
    } else {
        out.push_str("no worker limit given (--workers P), so no bound for a limited pool\n");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::operation_id;
    use cost_estimate::{Asset, Band, CostBand, EnergyRecord, Minor, Money};

    const NS: [u32; 6] = [1, 2, 4, 8, 16, 32];

    fn amdahl_points(s: f64, ns: &[u32], t1: f64) -> Vec<(u32, f64)> {
        ns.iter().map(|&n| (n, t1 / amdahl_speedup(s, f64::from(n)))).collect()
    }

    fn usl_points(a: f64, b: f64, ns: &[u32], t1: f64) -> Vec<(u32, f64)> {
        ns.iter().map(|&n| (n, t1 / usl_capacity(a, b, f64::from(n)))).collect()
    }

    #[test]
    fn amdahl_recovers_a_known_serial_fraction_and_its_ceiling() {
        let sc = fit_scaling(&amdahl_points(0.1, &NS, 100.0)).unwrap();
        assert!((sc.amdahl.s - 0.1).abs() < 1e-9, "{}", sc.amdahl.s);
        assert!((sc.amdahl.asymptote().unwrap() - 10.0).abs() < 1e-6);
        assert!(sc.amdahl.sse < 1e-18);
        assert!(sc.amdahl.lo <= 0.1 + 1e-9 && sc.amdahl.hi >= 0.1 - 1e-9);
        assert_eq!(sc.retrograde, None);
    }

    #[test]
    fn a_perfectly_parallel_job_has_no_finite_ceiling() {
        let sc = fit_scaling(&amdahl_points(0.0, &NS, 64.0)).unwrap();
        assert!(sc.amdahl.s < 1e-9 && sc.amdahl.asymptote().is_none());
        let text = render_scaling(&sc, None).unwrap();
        assert!(text.contains("no finite ceiling") || text.contains("no finite upper bound"), "{text}");
    }

    #[test]
    fn the_usl_recovers_known_parameters_and_the_peak_and_flags_retrograde_data() {
        let (a, b) = (0.05, 0.001);
        let sc = fit_scaling(&usl_points(a, b, &NS, 100.0)).unwrap();
        assert!((sc.usl.a - a).abs() < 1e-6 && (sc.usl.b - b).abs() < 1e-8, "{:?}", sc.usl);
        let peak = ((1.0 - a) / b as f64).sqrt();
        assert!((sc.usl.peak.unwrap() - peak).abs() < 1e-3, "{:?} vs {peak}", sc.usl.peak);
        assert_eq!(sc.retrograde, None, "capacity peaks at N* = 30.8, so 32 workers are still no slower than 16");
        // Past the peak inside the measured range: 64 workers are slower than 32.
        let past = fit_scaling(&usl_points(a, b, &[1, 2, 4, 8, 16, 32, 64, 128], 100.0)).unwrap();
        assert_eq!(past.retrograde.map(|r| r.0), Some(32));
        assert!(render_scaling(&past, None).unwrap().contains("already past the peak"));
    }

    #[test]
    fn the_usl_is_constrained_to_non_negative_parameters() {
        // Super-linear speedups would want a < 0; the constraint pins it at 0.
        let pts: Vec<(u32, f64)> = vec![(1, 100.0), (2, 45.0), (4, 22.0), (8, 11.0)];
        let sc = fit_scaling(&pts).unwrap();
        assert!(sc.usl.a >= 0.0 && sc.usl.b >= 0.0 && sc.amdahl.s >= 0.0);
        assert!(sc.usl.a < 1e-6 && sc.usl.b < 1e-6, "{:?}", sc.usl);
    }

    #[test]
    fn no_fit_below_the_minimum_points_or_without_a_baseline() {
        let three = amdahl_points(0.1, &[1, 2, 4], 10.0);
        assert!(fit_scaling(&three).unwrap_err().contains("need at least 4"));
        // Replicates of 3 counts are still 3 counts.
        let mut reps = three.clone();
        reps.extend(three.clone());
        assert!(fit_scaling(&reps).is_err());
        assert!(fit_scaling(&amdahl_points(0.1, &[2, 4, 8, 16], 10.0)).unwrap_err().contains("no measurement at 1 worker"));
        assert!(fit_scaling(&[(0, 1.0), (1, 2.0), (2, 1.0), (3, 1.0)]).is_err());
        assert!(fit_scaling(&[(1, f64::NAN), (2, 1.0), (3, 1.0), (4, 1.0)]).is_err());
    }

    #[test]
    fn four_points_cannot_tell_the_models_apart_and_withhold_the_peak() {
        let sc = fit_scaling(&usl_points(0.05, 0.002, &[1, 2, 4, 8], 100.0)).unwrap();
        assert!(matches!(sc.verdict, Verdict::Indistinguishable(_)), "{:?}", sc.verdict);
        assert_eq!(sc.usl.peak, None, "4 counts leave 1 residual degree of freedom");
        let text = render_scaling(&sc, None).unwrap();
        assert!(text.contains("cannot tell Amdahl and the USL apart") && text.contains("peak N* withheld"), "{text}");
        assert!(sc.model_seconds(16.0).is_none(), "no extrapolation when the data cannot choose");
    }

    #[test]
    fn with_enough_points_the_better_model_is_named() {
        let usl = fit_scaling(&usl_points(0.02, 0.003, &NS, 100.0)).unwrap();
        assert_eq!(usl.verdict, Verdict::Usl, "retrograde data: Amdahl cannot follow it");
        let am = fit_scaling(&amdahl_points(0.2, &NS, 100.0)).unwrap();
        assert!(
            matches!(am.verdict, Verdict::Indistinguishable(_)),
            "exact Amdahl data: the USL fits equally well (b = 0), no ranking: {:?}",
            am.verdict
        );
        assert!(am.usl.b < 1e-9);
    }

    #[test]
    fn replicates_size_the_noise_and_the_interval_is_reproducible() {
        let mut raw = Vec::new();
        for (i, (n, t)) in amdahl_points(0.1, &NS, 100.0).into_iter().enumerate() {
            for rep in 0..3 {
                raw.push((n, t * (1.0 + 0.02 * (rep as f64 - 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 })));
            }
        }
        let a = fit_scaling(&raw).unwrap();
        let b = fit_scaling(&raw).unwrap();
        assert_eq!((a.amdahl.lo, a.amdahl.hi), (b.amdahl.lo, b.amdahl.hi), "fixed seed");
        assert!(a.amdahl.method.contains("replicates"));
        assert!(render_scaling(&a, None).unwrap().contains("interval is optimistic"), "3 replicates is below the 5 a bootstrap needs");
        assert!(a.noise_rms.unwrap() > 0.0);
        assert!(a.amdahl.lo < a.amdahl.s + 1e-9 && a.amdahl.s < a.amdahl.hi + 1e-9 && (a.amdahl.s - 0.1).abs() < 0.03, "{:?}", a.amdahl);
        assert!(matches!(a.verdict, Verdict::Indistinguishable(_)), "{:?}", a.verdict);
        let one = fit_scaling(&amdahl_points(0.1, &NS, 100.0)).unwrap();
        assert!(one.amdahl.method.contains("residuals"));
    }

    #[test]
    fn gustafson_matches_the_formula_and_refuses_bad_input() {
        assert_eq!(gustafson_speedup(0.1, 8.0).unwrap(), 8.0 - 0.1 * 7.0);
        assert_eq!(gustafson_speedup(0.0, 8.0).unwrap(), 8.0);
        assert_eq!(gustafson_speedup(1.0, 8.0).unwrap(), 1.0);
        assert!(gustafson_speedup(1.5, 8.0).is_err() && gustafson_speedup(0.1, 0.5).is_err());
        let sc = fit_scaling(&amdahl_points(0.1, &NS, 100.0)).unwrap();
        let t = render_scaling(&sc, Some(0.1)).unwrap();
        assert!(t.contains("gustafson with the stated serial fraction") && t.contains("not the same number"), "{t}");
        assert!(!render_scaling(&sc, None).unwrap().contains("gustafson"), "no Gustafson number without a stated s");
    }

    #[test]
    fn the_scaling_log_of_the_lead_parses_and_a_dangling_metrics_line_is_refused() {
        let log = "### workers=1 rep=0\nPTYK_METRICS {\"train_seconds\": 10.5, \"bits_per_byte\": 2.1}\n### workers=2 rep=0\nPTYK_METRICS {\"train_seconds\": 6.0, \"bits_per_byte\": 2.1}\nDONE\n";
        assert_eq!(parse_scaling_log(log, "train_seconds").unwrap(), vec![(1, 10.5), (2, 6.0)]);
        assert!(parse_scaling_log(log, "nope").is_err());
        assert!(parse_scaling_log("PTYK_METRICS {\"train_seconds\": 1}\n", "train_seconds").is_err());
    }

    fn sc_for_energy() -> Scaling {
        // Amdahl s = 0.1 exactly, 6 counts: an exact fit, so seconds are 100 / S(n).
        fit_scaling(&amdahl_points(0.1, &NS, 100.0)).unwrap()
    }

    #[test]
    fn money_helps_only_while_efficiency_beats_the_price_ratio_and_the_minima_differ() {
        let sc = sc_for_energy();
        let price = PriceModel { per_worker_s: 1.0, fixed_s: 4.0, unit: "USD".into(), source: "stated".into() };
        let power = PowerModel { watts_per_worker: 50.0, base_watts: 0.0, pue: 1.0, source: "stated".into() };
        let t = tradeoff(&sc, Some(&power), Some(&price), &[]).unwrap();
        let row = |w: u32| t.rows.iter().find(|r| r.workers == w).unwrap();
        // dollars(n) = (4 + n) T(n); at n=1: 5 * 100 = 500.
        assert!((row(1).dollars.unwrap() - 500.0).abs() < 1e-9);
        for r in t.rows.iter().filter(|r| r.workers > 1) {
            let cheaper = r.dollars.unwrap() < row(1).dollars.unwrap() - 1e-9;
            assert_eq!(
                cheaper,
                r.efficiency > r.break_even.unwrap() + 1e-12,
                "n={}: E {} vs break-even {}",
                r.workers,
                r.efficiency,
                r.break_even.unwrap()
            );
        }
        assert_eq!(t.min_dollars, Some(8), "dollars(n) = 100 (1.3 + 3.6/n + 0.1 n), lowest at 8 among the counts");
        // joules(n) = 50 n T(n) = 50 * 100 / E(n): minimal at n = 1 (E is largest there); money has an interior minimum with a fixed cost.
        assert_eq!(t.min_joules, Some(1));
        assert_eq!(t.min_time, 32);
        let text = render_tradeoff(&t, Some(&power), Some(&price));
        assert!(text.contains("these differ"), "{text}");
        // Hand check at n=4: T = 100 / (1/(0.1 + 0.9/4)) = 32.5; dollars (4+4)*32.5 = 260; joules 50*4*32.5 = 6500.
        assert!(
            (row(4).seconds - 32.5).abs() < 1e-9
                && (row(4).dollars.unwrap() - 260.0).abs() < 1e-9
                && (row(4).joules.unwrap() - 6500.0).abs() < 1e-6
        );
    }

    #[test]
    fn without_a_stated_price_or_power_there_is_no_column_and_no_minimum() {
        let t = tradeoff(&sc_for_energy(), None, None, &[]).unwrap();
        assert!(t.rows.iter().all(|r| r.dollars.is_none() && r.joules.is_none() && r.break_even.is_none()));
        assert_eq!((t.min_dollars, t.min_joules), (None, None));
        let text = render_tradeoff(&t, None, None);
        assert!(text.contains("no money column") && text.contains("no joules column") && text.contains("not computable"), "{text}");
    }

    #[test]
    fn with_no_fixed_cost_more_workers_never_save_money_when_scaling_is_sublinear() {
        let price = PriceModel { per_worker_s: 2.0, fixed_s: 0.0, unit: "USD".into(), source: "stated".into() };
        let t = tradeoff(&sc_for_energy(), None, Some(&price), &[]).unwrap();
        assert_eq!(t.min_dollars, Some(1));
        assert!(t.rows.iter().all(|r| (r.break_even.unwrap() - 1.0).abs() < 1e-12));
    }

    #[test]
    fn extension_uses_the_model_only_when_the_data_can_choose_one() {
        let chosen = fit_scaling(&usl_points(0.02, 0.003, &NS, 100.0)).unwrap();
        let t = tradeoff(&chosen, None, None, &[64]).unwrap();
        let r = t.rows.iter().find(|r| r.workers == 64).unwrap();
        assert!(r.modelled && (r.seconds - 100.0 / usl_capacity(0.02, 0.003, 64.0)).abs() < 1e-3);
        assert!(render_tradeoff(&t, None, None).contains("MODEL (extrapolated)"));
        let four = fit_scaling(&usl_points(0.05, 0.002, &[1, 2, 4, 8], 100.0)).unwrap();
        assert!(tradeoff(&four, None, None, &[16]).unwrap_err().contains("cannot choose a model"));
    }

    fn run_at(day: u32, usd: Option<f64>, joules: Option<f64>, tokens: f64) -> RunRecord {
        let mut r = RunRecord::v2("j", "a", "fold", i64::from(day));
        r.started_at = format!("2026-10-{day:02}T01:00:00.000000Z");
        r.in_container_s = 100.0;
        r.metrics = vec![("tokens".into(), tokens)];
        r.set_metered(usd.map(|u| Money { asset: Asset::usd_micro(), amount: Minor::from_f64_half_even(u * 1e6).unwrap() }));
        r.energy = joules.map(|j| EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 100.0, j).unwrap());
        r.seal("log")
    }

    /// `runs_per_day[i]` runs on day i+1, each costing `unit[i]` dollars and `unit[i] * 1000` joules.
    fn ledger_of(runs_per_day: &[usize], unit: &[f64]) -> Vec<RunRecord> {
        let mut v = Vec::new();
        for (d, (&n, &u)) in runs_per_day.iter().zip(unit).enumerate() {
            for _ in 0..n {
                v.push(run_at(d as u32 + 1, Some(u), Some(u * 1000.0), 10.0));
            }
        }
        v
    }

    #[test]
    fn jevons_signature_is_flagged_on_falling_unit_cost_with_rising_totals_and_says_observation() {
        // Unit cost falls 1.0 -> 0.4 while the run count grows 1 -> 8: spend 1.0, 1.5, 2.4, 3.2.
        let recs = ledger_of(&[1, 3, 6, 8], &[1.0, 0.5, 0.4, 0.4]);
        let l = ledger(&recs, Width::Day, &Per::Run);
        assert_eq!(l.periods.len(), 4);
        let spend: Vec<f64> = l.periods.iter().map(|p| p.spend.unwrap()).collect();
        assert!((spend[1] - 1.5).abs() < 1e-9 && (spend[3] - 3.2).abs() < 1e-9);
        let text = render_jevons(&l, &Per::Run);
        assert!(
            text.contains("JEVONS SIGNATURE")
                && text.contains("observation over 4 periods [2026-10-01, 2026-10-02, 2026-10-03, 2026-10-04]"),
            "{text}"
        );
        assert!(text.contains("not a law") && text.contains("energy: JEVONS SIGNATURE"), "{text}");
    }

    #[test]
    fn jevons_is_not_flagged_when_the_total_falls_or_the_series_is_short() {
        let falling = ledger_of(&[4, 4, 3, 2], &[1.0, 0.9, 0.8, 0.7]);
        assert!(render_jevons(&ledger(&falling, Width::Day, &Per::Run), &Per::Run).contains("no Jevons signature"));
        let short = ledger_of(&[1, 3, 6], &[1.0, 0.5, 0.4]);
        let text = render_jevons(&ledger(&short, Width::Day, &Per::Run), &Per::Run);
        assert!(text.contains("3 usable period(s); a trend needs at least 4") && !text.contains("SIGNATURE"), "{text}");
        let flat = ledger_of(&[2, 2, 2, 2], &[1.0, 1.0, 1.0, 1.0]);
        assert!(render_jevons(&ledger(&flat, Width::Day, &Per::Run), &Per::Run).contains("no Jevons signature"));
    }

    #[test]
    fn a_period_with_an_unmetered_run_or_unmeasured_energy_reports_nothing_for_it() {
        let mut recs = ledger_of(&[2, 2, 2, 2], &[1.0, 0.9, 0.8, 0.7]);
        recs[0] = run_at(1, None, Some(1000.0), 10.0);
        let l = ledger(&recs, Width::Day, &Per::Run);
        assert_eq!(l.periods[0].spend, None, "one unmetered run makes the period's total unknown, not smaller");
        assert!(l.periods[1].spend.is_some());
        let text = render_jevons(&l, &Per::Run);
        assert!(text.contains("money: 3 usable period(s)") && text.contains("energy: no Jevons signature"), "{text}");
        let mut recs = ledger_of(&[2, 2, 2, 2], &[1.0, 0.9, 0.8, 0.7]);
        recs[2].energy = None;
        assert_eq!(ledger(&recs, Width::Day, &Per::Run).periods[1].joules, None);
    }

    #[test]
    fn jevons_per_metric_divides_by_the_work_done_and_months_group_days() {
        let recs = ledger_of(&[2, 2], &[1.0, 1.0]);
        let l = ledger(&recs, Width::Day, &Per::Metric("tokens".into()));
        assert_eq!(l.periods[0].units, 20.0);
        let m = ledger(&recs, Width::Month, &Per::Run);
        assert_eq!((m.periods.len(), m.periods[0].runs, m.periods[0].label.as_str()), (1, 4, "2026-10"));
        let none = ledger(&recs, Width::Day, &Per::Metric("absent".into()));
        assert!(none.periods.is_empty() && none.skipped == 4);
    }

    /// A record with a frozen time prediction and, optionally, a cost prediction with `bound_minor` reserved.
    fn planned(i: i64, pred_s: f64, actual_s: f64, usd: f64, pred_usd: f64) -> RunRecord {
        let mut est = crate::costmodel::declared_time(
            Some(pred_s),
            None,
            cost_estimate::Subject {
                substrate: Some("rental".into()),
                provider: "v".into(),
                sku: "H".into(),
                hardware: "H".into(),
                count: 1,
            },
        );
        est.total_s = Some(Band::new(pred_s * 0.9, pred_s, pred_s * 1.1).unwrap());
        let m = |u: f64| Minor::from_f64_half_even(u * 1e6).unwrap();
        est.cost = Some(CostBand::new(Asset::usd_micro(), m(pred_usd * 0.9), m(pred_usd), m(pred_usd * 1.1)).unwrap());
        let mut r = RunRecord::v2("j", "a", "gradient", i);
        r.started_at = format!("2026-10-24T00:{:02}:10.000000Z", i);
        r.in_container_s = actual_s;
        r.operation_id = Some(operation_id("j", "a", i, None));
        r.prediction = Some(crate::record::Prediction { estimate: est, frozen_at: "2026-10-24T00:00:00.000000Z".into() });
        r.set_metered(Some(Money { asset: Asset::usd_micro(), amount: m(usd) }));
        r.seal("log")
    }

    #[test]
    fn hofstadter_ratio_interval_is_exact_for_a_constant_overrun_and_silent_below_the_minimum() {
        let recs: Vec<RunRecord> = (0..10).map(|i| planned(i, 100.0, 150.0, 1.0, 1.0)).collect();
        let h = hofstadter(&recs).unwrap();
        assert_eq!(h.n, 10);
        assert!((h.ratio.0 - 1.5).abs() < 1e-9 && (h.ratio.1 - 1.5).abs() < 1e-9 && (h.ratio.2 - 1.5).abs() < 1e-9, "{:?}", h.ratio);
        assert_eq!(h.over, 10);
        assert!(h.persistence.is_none(), "10 < 16 runs");
        let text = render_planning(&recs, None);
        assert!(
            text.contains("geometric mean ratio 1.500")
                && text.contains("estimates were too short")
                && text.contains("no verdict below 16 runs"),
            "{text}"
        );
        let few: Vec<RunRecord> = recs.into_iter().take(MIN_SAMPLE - 1).collect();
        assert!(hofstadter(&few).is_none());
        let text = render_planning(&few, None);
        assert!(text.contains("insufficient evidence") && !text.contains("geometric mean"), "{text}");
    }

    #[test]
    fn hofstadter_bias_that_survives_the_refit_is_reported_as_persisting_and_one_that_does_not_is_not() {
        // Systematic: the later half is 40% over, the first half 10% over: a shift fitted on the first half leaves a large bias.
        let mut recs: Vec<RunRecord> = (0..8).map(|i| planned(i, 100.0, 110.0, 1.0, 1.0)).collect();
        recs.extend((8..16).map(|i| planned(i, 100.0, 140.0 + (i % 2) as f64, 1.0, 1.0)));
        let p = hofstadter(&recs).unwrap().persistence.unwrap();
        assert!(matches!(p.first, Refit::Refit { .. }) && p.persists, "{p:?}");
        assert!(p.second_before < -30.0 && p.second_after > p.second_before && p.second_after < -20.0, "{p:?}");
        // Stationary: the same 10% over throughout, so the shift fitted early removes it.
        let stat: Vec<RunRecord> = (0..16).map(|i| planned(i, 100.0, 110.0 + (i % 2) as f64, 1.0, 1.0)).collect();
        let q = hofstadter(&stat).unwrap().persistence.unwrap();
        assert!(!q.persists, "{q:?}");
        assert!(render_planning(&stat, None).contains("did not persist"));
        // Unbiased: nothing to refit.
        let fair: Vec<RunRecord> = (0..16).map(|i| planned(i, 100.0, 100.0 + if i % 2 == 0 { 2.0 } else { -2.0 }, 1.0, 1.0)).collect();
        assert!(hofstadter(&fair).unwrap().persistence.unwrap().shift.is_none());
    }

    #[test]
    fn parkinson_histogram_counts_are_exact_and_the_verdict_waits_for_the_minimum() {
        let h = histogram(&[0.1, 0.25, 0.26, 0.5, 0.95, 1.0, 1.0001, 3.0], &BUDGET_EDGES);
        assert_eq!(h.counts, vec![2, 2, 0, 0, 2]);
        assert_eq!(h.over, 2);
        // Ten runs that each cost 95% of the reserved bound (the bound is 1.5 x p50 for an unearned band: p50 = 1, hi = 1.1).
        let piled: Vec<RunRecord> = (0..10).map(|i| planned(i, 100.0, 100.0, 1.425, 1.0)).collect();
        let l = parkinson_ledgers(&piled, None);
        assert_eq!((l[0].n, l[0].hist.counts[4]), (10, 10));
        assert_eq!(l[0].near, Some(1.0));
        let text = render_planning(&piled, None);
        assert!(
            text.contains("100% of runs finished within 10% below the budget") && text.contains("an observation, not a test"),
            "{text}"
        );
        let spread: Vec<RunRecord> = (0..9).map(|i| planned(i, 100.0, 100.0, 0.15 * (i + 1) as f64, 1.0)).collect();
        assert!(parkinson_ledgers(&spread, None)[0].near.unwrap() < 0.5);
        let few: Vec<RunRecord> = (0..3).map(|i| planned(i, 100.0, 100.0, 1.0, 1.0)).collect();
        let p = &parkinson_ledgers(&few, None)[0];
        assert_eq!((p.n, p.near), (3, None));
        let text = render_planning(&few, None);
        assert!(text.contains("no verdict below 8 runs") && !text.contains("% of runs finished within"), "{text}");
    }

    #[test]
    fn parkinson_time_budget_comes_from_the_job_timeout() {
        let job = crate::spec::parse_job(
            "name: j\nbudget_usd: 5\nquality: {metric: bpb, direction: lower}\narms:\n  - name: a\n    kind: fold\n    command: [./x]\n    hardware: {profile: cpu, count: 1}\n    est_seconds: 10\n    timeout_s: 200\n",
        )
        .unwrap();
        let recs: Vec<RunRecord> = (0..8).map(|i| planned(i, 100.0, 100.0, 1.0, 1.0)).collect();
        let l = parkinson_ledgers(&recs, Some(&job));
        assert_eq!(
            (l[1].what, l[1].n, l[1].hist.counts[1]),
            ("seconds against the arm's timeout_s", 8, 8),
            "100 / 200 = 0.5 is in (0.25, 0.5]"
        );
    }

    fn t(name: &str, s: f64, deps: &[&str]) -> Task {
        Task { name: name.into(), seconds: s, deps: deps.iter().map(|d| d.to_string()).collect() }
    }

    fn diamond() -> Vec<Task> {
        vec![t("a", 3.0, &[]), t("b", 2.0, &["a"]), t("c", 4.0, &["a"]), t("d", 1.0, &["b", "c"])]
    }

    #[test]
    fn cpm_on_the_textbook_diamond_gives_the_known_times_slack_and_path() {
        let c = cpm(&diamond()).unwrap();
        assert_eq!((c.length, c.work), (8.0, 10.0));
        assert_eq!(c.path, vec!["a", "c", "d"]);
        let n = |x: &str| c.nodes.iter().find(|n| n.name == x).unwrap().clone();
        assert_eq!((n("b").es, n("b").ef, n("b").ls, n("b").lf, n("b").slack), (3.0, 5.0, 5.0, 7.0, 2.0));
        assert_eq!((n("c").es, n("c").slack, n("c").critical), (3.0, 0.0, true));
        assert!(!n("b").critical && n("a").critical && n("d").critical);
        assert_eq!(c.nodes.iter().map(|n| n.name.as_str()).collect::<Vec<_>>(), ["a", "b", "c", "d"], "input order is kept");
    }

    #[test]
    fn graham_bounds_and_the_amdahl_relation_hold() {
        let c = cpm(&diamond()).unwrap();
        assert!((c.serial_fraction() - 0.8).abs() < 1e-12 && (c.max_speedup().unwrap() - 1.25).abs() < 1e-12);
        let b = c.bound(2).unwrap();
        assert_eq!((b.lower, b.graham_upper), (8.0, 9.0));
        // The greedy guarantee IS Amdahl's time with s = L / W.
        for p in [1u32, 2, 3, 8, 100] {
            let b = c.bound(p).unwrap();
            let amdahl = c.work / amdahl_speedup(c.serial_fraction(), f64::from(p));
            assert!((b.graham_upper - amdahl).abs() < 1e-9, "p={p}");
            assert!(b.lower <= b.graham_upper + 1e-12);
        }
        assert_eq!(c.bound(1).unwrap().lower, 10.0, "one worker does all the work");
        assert_eq!(c.bound(100).unwrap().lower, 8.0, "the path binds");
        assert!(c.bound(0).is_err());
        let wide: Vec<Task> = (0..6).map(|i| t(&format!("w{i}"), 5.0, &[])).collect();
        let w = cpm(&wide).unwrap();
        assert_eq!((w.length, w.bound(3).unwrap().lower, w.serial_fraction()), (5.0, 10.0, 5.0 / 30.0));
        let text = render_cpm(&c, Some(2)).unwrap();
        assert!(text.contains("a -> c -> d") && text.contains("W/p + (1 - 1/p) L = 9.0") && text.contains("1/s = W / L = 1.25"), "{text}");
    }

    #[test]
    fn cpm_refuses_cycles_unknown_dependencies_self_loops_and_duplicates() {
        let cyc = vec![t("a", 1.0, &["c"]), t("b", 1.0, &["a"]), t("c", 1.0, &["b"]), t("d", 1.0, &[])];
        let e = cpm(&cyc).unwrap_err();
        assert!(e.contains("cycle") && e.contains('a') && !e.contains("\"d\""), "{e}");
        assert!(cpm(&[t("a", 1.0, &["zz"])]).unwrap_err().contains("not defined"));
        assert!(cpm(&[t("a", 1.0, &["a"])]).unwrap_err().contains("needs itself"));
        assert!(cpm(&[t("a", 1.0, &[]), t("a", 2.0, &[])]).unwrap_err().contains("duplicate"));
        assert!(cpm(&[t("a", -1.0, &[])]).is_err() && cpm(&[]).is_err());
    }

    #[test]
    fn a_chain_has_serial_fraction_one_and_independent_tasks_have_the_smallest() {
        let chain = cpm(&[t("a", 2.0, &[]), t("b", 3.0, &["a"]), t("c", 5.0, &["b"])]).unwrap();
        assert_eq!((chain.serial_fraction(), chain.max_speedup()), (1.0, Some(1.0)));
        assert!(chain.nodes.iter().all(|n| n.critical && n.slack == 0.0));
    }

    #[test]
    fn the_scaling_points_come_from_records_by_label_or_gpu_count() {
        let mut a = run_at(1, Some(1.0), None, 1.0);
        a.labels = vec![("workers".into(), "4".into())];
        let mut b = run_at(2, Some(1.0), None, 1.0);
        b.gpu = Some("H100".into());
        b.gpu_count = 2;
        let c = run_at(3, Some(1.0), None, 1.0);
        let mut d = a.clone();
        d.exit_code = 1;
        assert_eq!(points_from_records(&[a, b, c, d], None), vec![(4, 100.0), (2, 100.0)]);
    }

    #[test]
    fn power_and_price_come_from_measured_and_metered_records_only() {
        assert!(power_from_records(&[run_at(1, Some(1.0), None, 1.0)]).is_none(), "no reading, no watts");
        let mut r = run_at(1, Some(3.6), Some(30_000.0), 1.0);
        r.energy_pue = Some(1.2);
        let p = power_from_records(&[r.clone()]).unwrap();
        assert!((p.watts_per_worker - 300.0).abs() < 1e-9 && (p.pue - 1.2).abs() < 1e-12 && p.source.contains("measured"), "{p:?}");
        let q = price_from_records(&[r]).unwrap();
        assert!((q.per_worker_s - 3.6 / 100.0).abs() < 1e-12 && q.unit == "USD", "{q:?}");
        assert!(price_from_records(&[run_at(1, None, None, 1.0)]).is_none());
        // Modelled energy is not a reading.
        let mut m = run_at(1, Some(1.0), None, 1.0);
        m.energy = Some(EnergyRecord::new("model", vec![], 100.0, 1.0).unwrap());
        assert!(power_from_records(&[m]).is_none());
    }
}
