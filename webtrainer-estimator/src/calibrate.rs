//! Calibration loop against measured runs: frozen prediction vs measurement, per-cell conformal bands, walk-forward
//! evaluation and the acceptance gate.
//!
//! Not in upstream (its "calibration" was five hand-collected points scored against the minimum batch time). Recreated
//! from docs/research/distributed-training-estimator.md 4.6: ground truth is what a bill sees (median steady-state step
//! time, peak allocated memory), prediction is frozen before the run, evaluation is walk-forward with all seeds of one
//! job kept on the same side of the split, and a cell may relax budget safety only when it passes the gate.
//!
//! A [`Measured`] is the pair of numbers a sealed `RunRecord` will carry (`step_s_p50` and `peak_mem_bytes` from the
//! arm's `PTYK_METRICS` line, plus the frozen prediction); this crate defines no record type of its own.
//!
//! The gate thresholds are the v1 column of the report's table: they are the report author's judgement, not measured.

use std::collections::BTreeMap;

use cost_estimate::sha256_hex;

use crate::Res;

/// One completed run against its frozen prediction.
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    /// Record id (content address in the harness).
    pub id: String,
    /// Seconds since epoch; the walk-forward order.
    pub started_at: u64,
    /// Job/arm identity: all seeds of it fall on the same side of a split.
    pub group: String,
    /// Distinct configuration within the cell (for the "at least 3 distinct configs" rule).
    pub config: String,
    pub cell: String,
    /// Frozen `step_s.p50` from the plan, before the run.
    pub pred_step_s: f64,
    /// Median steady-state step time, warm-up excluded.
    pub meas_step_s: f64,
    /// The plan's memory upper bound and the run's peak allocated bytes, when both are known.
    pub pred_mem_hi: Option<u64>,
    pub meas_mem: Option<u64>,
    /// The "roofline at fixed 40% MFU" baseline the estimator must beat, when computed.
    pub baseline_step_s: Option<f64>,
}

impl Measured {
    pub fn validate(&self) -> Res<()> {
        for (n, v) in [("pred_step_s", self.pred_step_s), ("meas_step_s", self.meas_step_s)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("record {}: {n} = {v} must be finite and > 0", self.id));
            }
        }
        if self.baseline_step_s.is_some_and(|b| !(b.is_finite() && b > 0.0)) {
            return Err(format!("record {}: baseline_step_s must be finite and > 0", self.id));
        }
        Ok(())
    }
}

/// Reads a flat `{"key": number, ...}` object, the payload of a `PTYK_METRICS {json}` line (the harness's existing
/// mechanism, `record.rs::parse_metrics`). Accepts the line with or without the prefix. Non-numeric values are skipped;
/// nested objects and arrays are an error.
pub fn parse_metrics_line(line: &str) -> Res<Vec<(String, f64)>> {
    let body = line.trim().strip_prefix("PTYK_METRICS").unwrap_or(line).trim();
    let inner = body.strip_prefix('{').and_then(|b| b.strip_suffix('}')).ok_or("metrics: not a flat {...} object")?;
    if inner.contains('{') || inner.contains('[') {
        return Err("metrics: nested values are not supported".into());
    }
    let mut out = vec![];
    for part in inner.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (k, v) = part.split_once(':').ok_or(format!("metrics: '{part}' has no ':'"))?;
        if let Ok(x) = v.trim().parse::<f64>() {
            if !x.is_finite() {
                return Err(format!("metrics: '{part}' is not finite"));
            }
            out.push((k.trim().trim_matches('"').to_string(), x));
        }
    }
    Ok(out)
}

/// Calibration cell: (gpu, device-count bucket, parallelism family, sharding).
pub fn cell_key(gpu: &str, world: u64, pp: u64, mp: u64, dp: u64, sharding: &str) -> String {
    let bucket = match world {
        0..=1 => "1",
        2..=8 => "2-8",
        9..=64 => "9-64",
        _ => "65+",
    };
    let family = match (pp > 1, mp > 1, dp > 1) {
        (false, false, false) => "single",
        (false, false, true) => "dp",
        (false, true, false) => "tp",
        (true, false, false) => "pp",
        (false, true, true) => "dp+tp",
        (true, false, true) => "dp+pp",
        (true, true, false) => "tp+pp",
        (true, true, true) => "3d",
    };
    format!("{gpu}|{bucket}|{family}|{sharding}")
}

/// Nearest-rank style quantile of a sorted slice with the split-conformal finite-sample index: the `ceil((n+1)p)`-th
/// smallest for an upper quantile and the `floor((n+1)p)`-th for a lower one (clamped into the sample).
fn conformal(sorted: &[f64], p: f64, upper: bool) -> f64 {
    let n = sorted.len();
    let k = ((n as f64 + 1.0) * p).max(0.0);
    let idx = if upper { k.ceil() } else { k.floor() } as usize;
    sorted[idx.clamp(1, n) - 1]
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Per-cell result of fitting: quantiles of `ln(meas / pred)` and, once gated, the held-out error figures.
#[derive(Clone, Debug, PartialEq)]
pub struct CellCal {
    pub cell: String,
    pub n_train: u32,
    pub q10: f64,
    pub q50: f64,
    pub q90: f64,
    pub n_test: u32,
    pub mape_test: Option<f64>,
    pub bias_test: Option<f64>,
    /// True only if the walk-forward gate passed. An ungated cell is stored for inspection but never applied.
    pub gated: bool,
}

impl CellCal {
    /// (lo, p50, hi) from a raw predicted step time: bias and conformal bounds applied.
    pub fn band(&self, pred: f64) -> (f64, f64, f64) {
        (pred * self.q10.exp(), pred * self.q50.exp(), pred * self.q90.exp())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    pub cells: BTreeMap<String, CellCal>,
    /// `id:cell:pred:meas` of the records it was fit from, sorted.
    pub records: Vec<String>,
    /// sha256 over the canonical text: the content id the estimate carries as `calibration_id`.
    pub id: String,
}

impl Calibration {
    pub fn canonical(&self) -> String {
        let mut s = String::from("webtrainer-estimator calibration v1\n");
        for c in self.cells.values() {
            let opt = |o: Option<f64>| o.map_or("-".to_string(), |v| format!("{v}"));
            s += &format!(
                "cell={} n={} q10={} q50={} q90={} nt={} mape={} bias={} gated={}\n",
                c.cell,
                c.n_train,
                c.q10,
                c.q50,
                c.q90,
                c.n_test,
                opt(c.mape_test),
                opt(c.bias_test),
                c.gated
            );
        }
        for r in &self.records {
            s += &format!("record={r}\n");
        }
        s
    }

    /// Strict inverse of [`Calibration::canonical`]; the id is recomputed from the text, never trusted.
    pub fn parse(text: &str) -> Res<Calibration> {
        let mut lines = text.lines();
        if lines.next() != Some("webtrainer-estimator calibration v1") {
            return Err("calibration: missing 'webtrainer-estimator calibration v1' header".into());
        }
        let mut cells = BTreeMap::new();
        let mut records = vec![];
        for (i, l) in lines.enumerate() {
            if let Some(r) = l.strip_prefix("record=") {
                records.push(r.to_string());
                continue;
            }
            let body = l.strip_prefix("cell=").ok_or(format!("calibration line {}: expected cell= or record=", i + 2))?;
            let mut it = body.split(' ');
            let cell = it.next().ok_or("calibration: empty cell")?.to_string();
            let mut kv = BTreeMap::new();
            for t in it {
                let (k, v) = t.split_once('=').ok_or(format!("calibration line {}: '{t}' is not key=value", i + 2))?;
                kv.insert(k, v);
            }
            let get = |k: &str| kv.get(k).copied().ok_or(format!("calibration line {}: missing {k}", i + 2));
            let f = |k: &str| get(k)?.parse::<f64>().map_err(|e| format!("calibration line {}: {k}: {e}", i + 2));
            let of = |k: &str| -> Res<Option<f64>> {
                if get(k)? == "-" {
                    Ok(None)
                } else {
                    f(k).map(Some)
                }
            };
            cells.insert(
                cell.clone(),
                CellCal {
                    cell,
                    n_train: get("n")?.parse().map_err(|e| format!("calibration line {}: n: {e}", i + 2))?,
                    q10: f("q10")?,
                    q50: f("q50")?,
                    q90: f("q90")?,
                    n_test: get("nt")?.parse().map_err(|e| format!("calibration line {}: nt: {e}", i + 2))?,
                    mape_test: of("mape")?,
                    bias_test: of("bias")?,
                    gated: get("gated")? == "true",
                },
            );
        }
        let mut c = Calibration { cells, records, id: String::new() };
        c.id = sha256_hex(c.canonical().as_bytes());
        Ok(c)
    }

    pub fn applicable(&self, cell: &str) -> Option<&CellCal> {
        self.cells.get(cell).filter(|c| c.gated)
    }
}

/// Smallest number of records in a cell to compute quantiles at all.
pub const MIN_FIT: usize = 5;

fn fit_cell(cell: &str, recs: &[&Measured]) -> CellCal {
    let mut r: Vec<f64> = recs.iter().map(|m| (m.meas_step_s / m.pred_step_s).ln()).collect();
    r.sort_by(f64::total_cmp);
    let mut m = r.clone();
    CellCal {
        cell: cell.to_string(),
        n_train: recs.len() as u32,
        q10: conformal(&r, 0.10, false),
        q50: median(&mut m),
        q90: conformal(&r, 0.90, true),
        n_test: 0,
        mape_test: None,
        bias_test: None,
        gated: false,
    }
}

fn finish(cells: BTreeMap<String, CellCal>, records: &[Measured]) -> Calibration {
    // Each entry carries the numbers, so changing a measurement changes the content id, not only the record set.
    let mut ids: Vec<String> = records.iter().map(|r| format!("{}:{}:{}:{}", r.id, r.cell, r.pred_step_s, r.meas_step_s)).collect();
    ids.sort();
    let mut c = Calibration { cells, records: ids, id: String::new() };
    c.id = sha256_hex(c.canonical().as_bytes());
    c
}

/// Fits every cell with at least [`MIN_FIT`] records. No gating: every cell is `gated = false`.
pub fn fit(records: &[Measured]) -> Res<Calibration> {
    for r in records {
        r.validate()?;
    }
    let mut by: BTreeMap<&str, Vec<&Measured>> = BTreeMap::new();
    for r in records {
        by.entry(&r.cell).or_default().push(r);
    }
    let cells = by.into_iter().filter(|(_, v)| v.len() >= MIN_FIT).map(|(k, v)| (k.to_string(), fit_cell(k, &v))).collect();
    Ok(finish(cells, records))
}

/// Acceptance thresholds (report 4.6, v1 column).
#[derive(Clone, Debug, PartialEq)]
pub struct Gate {
    pub mape: f64,
    pub p90_ape: f64,
    pub abs_bias: f64,
    pub coverage: (f64, f64),
    pub sharpness: f64,
    pub baseline_rel_improvement: f64,
    pub min_test: usize,
    pub min_configs: usize,
    pub require_memory: bool,
}

impl Gate {
    pub fn v1() -> Gate {
        Gate {
            mape: 0.15,
            p90_ape: 0.25,
            abs_bias: 0.05,
            coverage: (0.70, 0.90),
            sharpness: 1.35,
            baseline_rel_improvement: 0.25,
            min_test: 20,
            min_configs: 3,
            require_memory: true,
        }
    }

    pub fn v2() -> Gate {
        Gate {
            mape: 0.10,
            p90_ape: 0.18,
            abs_bias: 0.03,
            coverage: (0.70, 0.90),
            sharpness: 1.25,
            baseline_rel_improvement: 0.25,
            min_test: 50,
            min_configs: 3,
            require_memory: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub cell: String,
    pub n_train: usize,
    pub n_test: usize,
    pub mape: f64,
    pub p90_ape: f64,
    /// Median of `meas / calibrated_p50 - 1` (positive: the estimator ran low).
    pub bias: f64,
    pub coverage: f64,
    pub sharpness: f64,
    pub mem_under_covered: Option<usize>,
    pub baseline_mape: Option<f64>,
    pub passed: bool,
    pub failures: Vec<String>,
}

impl Report {
    pub fn render(&self) -> String {
        format!(
            "{}: {} (train {}, test {}) mape {:.1}% p90-ape {:.1}% bias {:+.1}% coverage {:.0}% sharpness {:.2}{}{}",
            self.cell,
            if self.passed { "PASS" } else { "FAIL" },
            self.n_train,
            self.n_test,
            self.mape * 100.0,
            self.p90_ape * 100.0,
            self.bias * 100.0,
            self.coverage * 100.0,
            self.sharpness,
            self.baseline_mape.map_or(String::new(), |b| format!(" baseline-mape {:.1}%", b * 100.0)),
            if self.failures.is_empty() { String::new() } else { format!(" [{}]", self.failures.join("; ")) }
        )
    }
}

/// Walk-forward split: groups ordered by their earliest start; the last `holdout` fraction of groups is the test side.
/// A group is never split. Returns (train, test) record indices.
pub fn walk_forward_split(records: &[Measured], holdout: f64) -> Res<(Vec<usize>, Vec<usize>)> {
    if !(holdout > 0.0 && holdout < 1.0) {
        return Err(format!("holdout {holdout} must be in (0, 1)"));
    }
    let mut start: BTreeMap<&str, u64> = BTreeMap::new();
    for r in records {
        let e = start.entry(&r.group).or_insert(r.started_at);
        *e = (*e).min(r.started_at);
    }
    let mut groups: Vec<(&str, u64)> = start.into_iter().collect();
    groups.sort_by_key(|g| (g.1, g.0));
    let n_test = ((groups.len() as f64 * holdout).ceil() as usize).min(groups.len().saturating_sub(1)).max(usize::from(groups.len() > 1));
    let cut = groups.len() - n_test;
    let test_groups: std::collections::HashSet<&str> = groups[cut..].iter().map(|g| g.0).collect();
    let (mut tr, mut te) = (vec![], vec![]);
    for (i, r) in records.iter().enumerate() {
        if test_groups.contains(r.group.as_str()) {
            te.push(i);
        } else {
            tr.push(i);
        }
    }
    Ok((tr, te))
}

/// Walk-forward evaluation of every cell against `gate`.
pub fn evaluate(records: &[Measured], holdout: f64, gate: &Gate) -> Res<Vec<Report>> {
    for r in records {
        r.validate()?;
    }
    let (tr, te) = walk_forward_split(records, holdout)?;
    let cells: std::collections::BTreeSet<&str> = records.iter().map(|r| r.cell.as_str()).collect();
    let mut out = vec![];
    for cell in cells {
        let train: Vec<&Measured> = tr.iter().map(|&i| &records[i]).filter(|r| r.cell == cell).collect();
        let test: Vec<&Measured> = te.iter().map(|&i| &records[i]).filter(|r| r.cell == cell).collect();
        let mut failures = vec![];
        if train.len() < MIN_FIT || test.is_empty() {
            out.push(Report {
                cell: cell.to_string(),
                n_train: train.len(),
                n_test: test.len(),
                mape: f64::NAN,
                p90_ape: f64::NAN,
                bias: f64::NAN,
                coverage: f64::NAN,
                sharpness: f64::NAN,
                mem_under_covered: None,
                baseline_mape: None,
                passed: false,
                failures: vec![format!("too few records: train {} (need {MIN_FIT}), test {}", train.len(), test.len())],
            });
            continue;
        }
        let cc = fit_cell(cell, &train);
        let (mut apes, mut signed, mut cov, mut sharp) = (vec![], vec![], 0usize, 0.0);
        let mut under = 0usize;
        let mut mem_seen = 0usize;
        let mut base = vec![];
        for r in &test {
            let (lo, p50, hi) = cc.band(r.pred_step_s);
            apes.push((p50 - r.meas_step_s).abs() / r.meas_step_s);
            signed.push(r.meas_step_s / p50 - 1.0);
            cov += usize::from(lo <= r.meas_step_s && r.meas_step_s <= hi);
            sharp += hi / p50;
            if let (Some(p), Some(m)) = (r.pred_mem_hi, r.meas_mem) {
                mem_seen += 1;
                under += usize::from(m > p);
            }
            if let Some(b) = r.baseline_step_s {
                base.push((b - r.meas_step_s).abs() / r.meas_step_s);
            }
        }
        let n = test.len() as f64;
        let mape = apes.iter().sum::<f64>() / n;
        let mut sorted = apes.clone();
        sorted.sort_by(f64::total_cmp);
        let p90_ape = sorted[(((sorted.len() - 1) as f64) * 0.9).ceil() as usize];
        let bias = median(&mut signed);
        let coverage = cov as f64 / n;
        let sharpness = sharp / n;
        let baseline_mape = if base.len() == test.len() { Some(base.iter().sum::<f64>() / n) } else { None };
        let configs: std::collections::BTreeSet<&str> = test.iter().map(|r| r.config.as_str()).collect();
        if test.len() < gate.min_test {
            failures.push(format!("only {} held-out records (need {})", test.len(), gate.min_test));
        }
        if configs.len() < gate.min_configs {
            failures.push(format!("only {} distinct configs held out (need {})", configs.len(), gate.min_configs));
        }
        if mape > gate.mape {
            failures.push(format!("mape {:.1}% > {:.0}%", mape * 100.0, gate.mape * 100.0));
        }
        if p90_ape > gate.p90_ape {
            failures.push(format!("p90-ape {:.1}% > {:.0}%", p90_ape * 100.0, gate.p90_ape * 100.0));
        }
        if bias.abs() > gate.abs_bias {
            failures.push(format!("|bias| {:.1}% > {:.0}%", bias.abs() * 100.0, gate.abs_bias * 100.0));
        }
        if coverage < gate.coverage.0 || coverage > gate.coverage.1 {
            failures.push(format!(
                "coverage {:.0}% outside [{:.0}%, {:.0}%]",
                coverage * 100.0,
                gate.coverage.0 * 100.0,
                gate.coverage.1 * 100.0
            ));
        }
        if sharpness > gate.sharpness {
            failures.push(format!("sharpness {sharpness:.2} > {}", gate.sharpness));
        }
        match baseline_mape {
            Some(b) if mape > b * (1.0 - gate.baseline_rel_improvement) => {
                failures.push(format!("does not beat the fixed-MFU baseline by {:.0}%", gate.baseline_rel_improvement * 100.0))
            }
            None => failures.push("baseline predictions missing, cannot show it beats the fixed-MFU roofline".into()),
            _ => {}
        }
        let mem_under_covered = if mem_seen == test.len() { Some(under) } else { None };
        if gate.require_memory {
            match mem_under_covered {
                None => failures.push("memory observations missing for some held-out records".into()),
                Some(u) if u > 0 => failures.push(format!("memory upper bound under-covered {u} run(s)")),
                _ => {}
            }
        }
        out.push(Report {
            cell: cell.to_string(),
            n_train: train.len(),
            n_test: test.len(),
            mape,
            p90_ape,
            bias,
            coverage,
            sharpness,
            mem_under_covered,
            baseline_mape,
            passed: failures.is_empty(),
            failures,
        });
    }
    Ok(out)
}

/// Fits on all records and marks each cell `gated` only if its walk-forward report passes. The held-out error figures
/// are stored on the cell so the estimate's `Fidelity::Calibrated` reports out-of-sample numbers, not in-sample ones.
pub fn fit_and_gate(records: &[Measured], holdout: f64, gate: &Gate) -> Res<(Calibration, Vec<Report>)> {
    let mut cal = fit(records)?;
    let reports = evaluate(records, holdout, gate)?;
    for r in &reports {
        if let Some(c) = cal.cells.get_mut(&r.cell) {
            c.n_test = r.n_test as u32;
            if r.mape.is_finite() {
                c.mape_test = Some(r.mape);
                c.bias_test = Some(r.bias);
            }
            c.gated = r.passed;
        }
    }
    let ids = cal.records.clone();
    cal.id = sha256_hex(cal.canonical().as_bytes());
    debug_assert_eq!(ids, cal.records);
    Ok((cal, reports))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic history for one cell: the estimator runs `bias` low, with a deterministic wobble. Memory bound
    /// always covers. `n` runs over `n / 2` jobs (two seeds each) and 4 configs, one job per hour.
    pub(crate) fn history(n: usize, bias: f64, wobble: f64, cell: &str) -> Vec<Measured> {
        (0..n)
            .map(|i| {
                let pred = 2.0 + (i % 4) as f64;
                let w = wobble * (((i * 7919) % 101) as f64 / 50.0 - 1.0);
                Measured {
                    id: format!("r{i:03}"),
                    started_at: 1_000 + (i as u64 / 2) * 3600,
                    group: format!("job{}", i / 2),
                    config: format!("cfg{}", i % 4),
                    cell: cell.into(),
                    pred_step_s: pred,
                    meas_step_s: pred * bias * (1.0 + w),
                    pred_mem_hi: Some(80),
                    meas_mem: Some(60),
                    baseline_step_s: Some(pred * bias * 1.8),
                }
            })
            .collect()
    }

    const CELL: &str = "a100-80gb|9-64|3d|zero1";

    #[test]
    fn a_consistent_bias_is_learned_and_the_gate_passes_with_enough_evidence() {
        let h = history(120, 1.20, 0.04, CELL);
        let (cal, reps) = fit_and_gate(&h, 0.4, &Gate::v1()).unwrap();
        let r = &reps[0];
        assert!(r.passed, "{}", r.render());
        assert!(r.mape < 0.05 && r.bias.abs() < 0.03, "{}", r.render());
        let c = cal.applicable(CELL).unwrap();
        assert!((c.q50.exp() - 1.20).abs() < 0.03);
        let (lo, p50, hi) = c.band(10.0);
        assert!(lo < p50 && p50 < hi && (p50 / 12.0 - 1.0).abs() < 0.03);
        assert!(c.mape_test.unwrap() < 0.05);
    }

    #[test]
    fn too_little_evidence_a_bad_fit_or_missing_memory_keeps_the_cell_ungated() {
        // 14 records: below the 20 held-out minimum
        let (cal, reps) = fit_and_gate(&history(30, 1.2, 0.04, CELL), 0.4, &Gate::v1()).unwrap();
        assert!(!reps[0].passed && reps[0].failures.iter().any(|f| f.contains("held-out")), "{}", reps[0].render());
        assert!(cal.applicable(CELL).is_none());
        // noisy: wobble 0.5 gives a mape far above 15%
        let (_, reps) = fit_and_gate(&history(120, 1.2, 0.5, CELL), 0.4, &Gate::v1()).unwrap();
        assert!(!reps[0].passed && reps[0].failures.iter().any(|f| f.contains("mape")), "{}", reps[0].render());
        // memory bound under-covers once
        let mut h = history(120, 1.2, 0.04, CELL);
        h[110].meas_mem = Some(95);
        let (_, reps) = fit_and_gate(&h, 0.4, &Gate::v1()).unwrap();
        assert!(!reps[0].passed && reps[0].failures.iter().any(|f| f.contains("memory")), "{}", reps[0].render());
        // no memory observations at all
        let mut h = history(120, 1.2, 0.04, CELL);
        h.iter_mut().for_each(|r| r.meas_mem = None);
        assert!(!evaluate(&h, 0.4, &Gate::v1()).unwrap()[0].passed);
        // relaxing the memory requirement is an explicit choice of the caller
        let mut g = Gate::v1();
        g.require_memory = false;
        assert!(evaluate(&h, 0.4, &g).unwrap()[0].passed);
    }

    #[test]
    fn split_is_walk_forward_and_never_separates_a_job() {
        let h = history(40, 1.1, 0.02, CELL);
        let (tr, te) = walk_forward_split(&h, 0.3).unwrap();
        let max_train = tr.iter().map(|&i| h[i].started_at).max().unwrap();
        let min_test = te.iter().map(|&i| h[i].started_at).min().unwrap();
        assert!(max_train < min_test, "train strictly before test");
        let tg: std::collections::HashSet<&str> = te.iter().map(|&i| h[i].group.as_str()).collect();
        assert!(tr.iter().all(|&i| !tg.contains(h[i].group.as_str())), "no job straddles the split");
        assert_eq!(tr.len() + te.len(), 40);
        assert!(walk_forward_split(&h, 0.0).is_err() && walk_forward_split(&h, 1.0).is_err());
    }

    #[test]
    fn calibration_id_is_a_content_address_and_cells_need_enough_records() {
        let h = history(40, 1.1, 0.02, CELL);
        let a = fit(&h).unwrap();
        let b = fit(&h).unwrap();
        assert_eq!(a.id, b.id);
        let mut h2 = h.clone();
        h2[3].meas_step_s *= 1.5;
        assert_ne!(fit(&h2).unwrap().id, a.id);
        assert!(fit(&h[..4]).unwrap().cells.is_empty(), "4 records is below MIN_FIT");
        let mut bad = h.clone();
        bad[0].meas_step_s = 0.0;
        assert!(fit(&bad).is_err());
    }

    #[test]
    fn canonical_text_round_trips_and_garbage_is_refused() {
        let (cal, _) = fit_and_gate(&history(120, 1.2, 0.04, CELL), 0.4, &Gate::v1()).unwrap();
        let back = Calibration::parse(&cal.canonical()).unwrap();
        assert_eq!(back, cal);
        assert!(Calibration::parse("nope").is_err());
        assert!(Calibration::parse("webtrainer-estimator calibration v1\ncell=x n=1").is_err());
        assert!(Calibration::parse("webtrainer-estimator calibration v1\nwhat").is_err());
    }

    #[test]
    fn conformal_quantiles_bracket_the_residuals() {
        let s: Vec<f64> = (1..=9).map(f64::from).collect();
        assert_eq!(conformal(&s, 0.9, true), 9.0); // ceil(10 * 0.9) = 9th
        assert_eq!(conformal(&s, 0.1, false), 1.0); // floor(10 * 0.1) = 1st
        assert_eq!(conformal(&s, 0.5, true), 5.0);
    }

    #[test]
    fn metrics_line_and_cell_key_parse() {
        let m = parse_metrics_line("PTYK_METRICS {\"step_s_p50\": 2.5, \"peak_mem_bytes\": 61000000000, \"note\": \"x\"}").unwrap();
        assert_eq!(m, vec![("step_s_p50".to_string(), 2.5), ("peak_mem_bytes".to_string(), 61e9)]);
        assert!(parse_metrics_line("{\"a\": {\"b\": 1}}").is_err());
        assert!(parse_metrics_line("not json").is_err());
        assert_eq!(cell_key("a100-80gb", 16, 4, 2, 2, "zero1"), CELL);
        assert_eq!(cell_key("h100", 1, 1, 1, 1, "ddp"), "h100|1|single|ddp");
    }
}
